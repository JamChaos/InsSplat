from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal
import os
from functools import cached_property

import numpy as np
import torch
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float, UInt8
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from ..geometry.projection import get_fov
from ..misc.cam_utils import camera_normalization
from .dataset import DatasetCfgCommon
from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_shim import apply_crop_shim
from .types import Stage
from .view_sampler import ViewSampler
import json

@dataclass
class DatasetRe10kCfg(DatasetCfgCommon):
    name: str
    roots: list[Path]
    baseline_min: float
    baseline_max: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    relative_pose: bool
    skip_bad_shape: bool
    avg_pose: bool
    rescale_to_1cube: bool
    intr_augment: bool
    normalize_by_pts3d: bool


@dataclass
class DatasetRe10kCfgWrapper:
    re10k: DatasetRe10kCfg


class DatasetRe10k(Dataset):
    cfg: DatasetRe10kCfg
    stage: Stage
    view_sampler: ViewSampler

    to_tensor: tf.ToTensor
    chunks: list[Path]
    near: float = 0.1
    far: float = 100.0

    def __init__(
        self,
        cfg: DatasetRe10kCfg,
        stage: Stage,
        view_sampler: ViewSampler,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.to_tensor = tf.ToTensor()

        self.data_root = cfg.roots[0]
        scene_names = [
            name
            for name in os.listdir(self.data_root)
            if os.path.isdir(os.path.join(self.data_root, name))
        ]
        scene_names.sort()
        self.data_list = [os.path.join(self.data_root, name) for name in scene_names]

        self.scene_ids = {}
        self.scenes = {}
        index = 0
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(self.load_metadata, scene_path) for scene_path in self.data_list]
            for future in as_completed(futures):
                try:
                    scene_frames, scene_id = future.result()
                except ValueError:
                    continue
                self.scenes[scene_id] = scene_frames
                self.scene_ids[index] = scene_id
                index += 1
        print(f"RE10K: {self.stage}: loaded {len(self.scene_ids)} scenes")

    def normalize_intrinsics(self, intrinsics: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
        height, width = image_size
        intrinsics = intrinsics.astype(np.float32)
        if intrinsics.shape == (4, 4):
            intrinsics = intrinsics[:3, :3]

        if intrinsics[0, 0] > 2.0 or intrinsics[0, 2] > 2.0:
            intrinsics[0, 0] = intrinsics[0, 0] / float(width)
            intrinsics[1, 1] = intrinsics[1, 1] / float(height)
            intrinsics[0, 2] = intrinsics[0, 2] / float(width)
            intrinsics[1, 2] = intrinsics[1, 2] / float(height)
        return intrinsics

    def normalize_intrinsics_batch(
        self,
        intrinsics: np.ndarray,
        image_size: tuple[int, int],
    ) -> np.ndarray:
        height, width = image_size
        intrinsics = intrinsics.astype(np.float32)
        if intrinsics.ndim == 2:
            return self.normalize_intrinsics(intrinsics, image_size)
        if intrinsics.shape[-2:] == (4, 4):
            intrinsics = intrinsics[:, :3, :3]
        if intrinsics[0, 0, 0] > 2.0 or intrinsics[0, 0, 2] > 2.0:
            intrinsics[:, 0, 0] /= float(width)
            intrinsics[:, 1, 1] /= float(height)
            intrinsics[:, 0, 2] /= float(width)
            intrinsics[:, 1, 2] /= float(height)
        return intrinsics

    def load_metadata(self, scene_path: str) -> tuple[list[dict], str]:
        scene_id = os.path.basename(scene_path)
        rgb_dir = os.path.join(scene_path, "rgb")
        ins_dir = os.path.join(scene_path, "refine_ins_ids")
        metadata_path = os.path.join(scene_path, "scene_poses_intrinsics.npz")

        rgb_files = [name for name in os.listdir(rgb_dir) if name.lower().endswith((".png", ".jpg", ".jpeg"))]
        rgb_files.sort()

        # if len(rgb_files) < 12:
        #     raise ValueError(f"Scene {scene_id} has fewer than 12 frames")

        if not rgb_files:
            raise ValueError(f"No RGB images found in {rgb_dir}")

        with Image.open(os.path.join(rgb_dir, rgb_files[0])) as first_image:
            image_size = (first_image.height, first_image.width)

        metadata = np.load(metadata_path, allow_pickle=True)
        intrinsics = metadata["intrinsics"]
        trajectories = metadata["trajectories"]

        intrinsics = self.normalize_intrinsics_batch(intrinsics, image_size)
        trajectories = trajectories.astype(np.float32)

        num_frames = min(len(rgb_files), intrinsics.shape[0], trajectories.shape[0])
        if num_frames == 0:
            raise ValueError(f"No frames found for scene {scene_id}")
        
        scene_frames = []
        for i in range(num_frames):
            file_path = os.path.join(rgb_dir, rgb_files[i])
            instance_path = os.path.join(ins_dir, f"{os.path.splitext(rgb_files[i])[0]}.png.npy")
            if not os.path.exists(instance_path):
                instance_path = None
            scene_frames.append({
                "file_path": file_path,
                "instance_path": instance_path,
                "intrinsics": intrinsics[i],
                "extrinsics": trajectories[i],
            })
        return scene_frames, scene_id

    def load_frames(self, frames):
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures_with_idx = []
            for idx, file_path in enumerate(frames):
                file_path = file_path["file_path"]
                futures_with_idx.append(
                    (
                        idx,
                        executor.submit(
                            lambda p: self.to_tensor(Image.open(p).convert("RGB")),
                            file_path,
                        ),
                    )
                )

            torch_images = [None] * len(frames)
            for idx, future in futures_with_idx:
                torch_images[idx] = future.result()
            sizes = set(img.shape for img in torch_images)
            if len(sizes) == 1:
                torch_images = torch.stack(torch_images)
        return torch_images

    def load_depth(self, frames):
        depth_list = []
        for frame_name in frames:
            depth_path = frame_name.replace("images", "depth").replace("jpg", "npy")
            depth = torch.from_numpy(np.load(depth_path))
            positive_depths = depth[depth > 0]
            if len(positive_depths) > 1000000:  # If more than 1M points, sample randomly
                indices = torch.randperm(len(positive_depths))[:1000000]
                positive_depths = positive_depths[indices]
            percentile_95 = torch.quantile(positive_depths, 0.95)
            # Set depth values greater than the 95th percentile to 0
            depth[depth > percentile_95] = 0
            depth_list.append(depth)

        return torch.stack(depth_list)
    
    def load_ins_ids(self, frames):
        torch_ins_ids = []
        for idx, frame in enumerate(frames):
            if frame["instance_path"] is not None:
                ins_id_map = np.load(frame["instance_path"])
            else:
                # Create placeholder instance IDs if file doesn't exist
                # Use the depth map shape as reference
                image = Image.open(frame["file_path"]).convert("RGB")
                ins_id_map = np.zeros(image.size[::-1], dtype=np.int32)
            torch_ins_ids.append(torch.from_numpy(ins_id_map))
        return torch.stack(torch_ins_ids) # [N, H, W]
        
    def shuffle(self, lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]

    def getitem(self, index: int, num_context_views: int, patchsize: tuple) -> dict:
        scene = self.scene_ids[index]
        example = self.scenes[scene]

        extrinsics = []
        intrinsics = []
        for frame in example:
            extrinsic = frame["extrinsics"]
            intrinsic = frame["intrinsics"]
            extrinsics.append(extrinsic)
            intrinsics.append(intrinsic)

        extrinsics = torch.tensor(np.array(extrinsics), dtype=torch.float32)
        intrinsics = torch.tensor(np.array(intrinsics), dtype=torch.float32)

        try:
            context_indices, target_indices, overlap = self.view_sampler.sample(
                scene,
                num_context_views,
                extrinsics,
                intrinsics,
            )
        except ValueError:
            raise Exception("Not enough frames")

        if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
            raise Exception("Field of view too wide")
        
        # Load the images.
        input_frames = [example[i] for i in context_indices]
        target_frame = [example[i] for i in target_indices]
        
        context_images = self.load_frames(input_frames)
        target_images = self.load_frames(target_frame)

        # context_depth = self.load_depth(input_frames)
        # target_depth = self.load_depth(target_frame)
        context_depth = torch.ones_like(context_images)[:, 0]
        target_depth = torch.ones_like(target_images)[:, 0]

        context_ins_ids = self.load_ins_ids(input_frames)
        target_ins_ids = self.load_ins_ids(target_frame)

        context_image_invalid = context_images.shape[1:] != (3, *self.cfg.original_image_shape)
        target_image_invalid = target_images.shape[1:] != (3, *self.cfg.original_image_shape)
        if self.cfg.skip_bad_shape and (context_image_invalid or target_image_invalid):
            print(
                f"Skipped bad example {scene}. Context shape was "
                f"{context_images.shape} and target shape was "
                f"{target_images.shape}."
            )
            raise Exception("Bad example image shape")

        context_extrinsics = extrinsics[context_indices]
        if self.cfg.make_baseline_1:
            a, b = context_extrinsics[0, :3, 3], context_extrinsics[-1, :3, 3]
            scale = (a - b).norm()
            if scale < self.cfg.baseline_min or scale > self.cfg.baseline_max:
                print(
                    f"Skipped {scene} because of baseline out of range: "
                    f"{scale:.6f}"
                )
                raise Exception("baseline out of range")
            extrinsics[:, :3, 3] /= scale
        else:
            scale = 1

        if self.cfg.relative_pose:
            extrinsics = camera_normalization(extrinsics[context_indices][0:1], extrinsics)

        if self.cfg.rescale_to_1cube:
            scene_scale = torch.max(torch.abs(extrinsics[context_indices][:, :3, 3])) # target pose is not included
            rescale_factor = 1 * scene_scale
            extrinsics[:, :3, 3] /= rescale_factor

        if torch.isnan(extrinsics).any() or torch.isinf(extrinsics).any():
            raise Exception("encounter nan or inf in input poses")

        example = {
            "context": {
                "extrinsics": extrinsics[context_indices],
                "intrinsics": intrinsics[context_indices],
                "image": context_images,
                "depth": context_depth,
                "near": self.get_bound("near", len(context_indices)) / scale,
                "far": self.get_bound("far", len(context_indices)) / scale,
                "index": context_indices,
                "overlap": overlap,
                "ins_ids": context_ins_ids,
            },
            "target": {
                "extrinsics": extrinsics[target_indices],
                "intrinsics": intrinsics[target_indices],
                "image": target_images,
                "depth": target_depth,
                "near": self.get_bound("near", len(target_indices)) / scale,
                "far": self.get_bound("far", len(target_indices)) / scale,
                "index": target_indices,
                "ins_ids": target_ins_ids,
            },
            "scene": "re10k_" + scene,
        }
        if self.stage == "train" and self.cfg.augment:
            example = apply_augmentation_shim(example)

        if self.stage == "train" and self.cfg.intr_augment:
            intr_aug = True
        else:
            intr_aug = False

        example = apply_crop_shim(example, (patchsize[0] * 14, patchsize[1] * 14), intr_aug=intr_aug)

        image_size = example["context"]["image"].shape[2:]
        context_intrinsics = example["context"]["intrinsics"].clone().detach().numpy()
        context_intrinsics[:, 0] = context_intrinsics[:, 0] * image_size[1]
        context_intrinsics[:, 1] = context_intrinsics[:, 1] * image_size[0]

        target_intrinsics = example["target"]["intrinsics"].clone().detach().numpy()
        target_intrinsics[:, 0] = target_intrinsics[:, 0] * image_size[1]
        target_intrinsics[:, 1] = target_intrinsics[:, 1] * image_size[0]

        context_pts3d_list, context_valid_mask_list = [], []    
        target_pts3d_list, target_valid_mask_list = [], []

        # for i in range(len(example["context"]["depth"])):
        #     context_pts3d, context_valid_mask = depthmap_to_absolute_camera_coordinates(example["context"]["depth"][i].numpy(), context_intrinsics[i], example["context"]["extrinsics"][i].numpy())
        #     context_pts3d_list.append(torch.from_numpy(context_pts3d).to(torch.float32))
        #     context_valid_mask_list.append(torch.from_numpy(context_valid_mask))

        # context_pts3d = torch.stack(context_pts3d_list, dim=0)
        # context_valid_mask = torch.stack(context_valid_mask_list, dim=0)

        context_pts3d = torch.ones_like(example["context"]["image"]).permute(0, 2, 3, 1) # [N, H, W, 3]
        context_valid_mask = torch.ones_like(example["context"]["image"])[:, 0].bool() # [N, H, W]

        target_pts3d = torch.ones_like(target_images).permute(0, 2, 3, 1) # [N, H, W, 3]
        target_valid_mask = torch.ones_like(target_images)[:, 0].bool() # [N, H, W]
        
        # normalize by context pts3d
        if self.cfg.normalize_by_pts3d:
            transformed_pts3d = context_pts3d[context_valid_mask]
            scene_factor = transformed_pts3d.norm(dim=-1).mean().clip(min=1e-8)

            context_pts3d /= scene_factor
            example["context"]["depth"] /= scene_factor
            example["context"]["extrinsics"][:, :3, 3] /= scene_factor

            target_pts3d /= scene_factor
            example["target"]["depth"] /= scene_factor
            example["target"]["extrinsics"][:, :3, 3] /= scene_factor
        
        example["context"]["pts3d"] = context_pts3d
        example["target"]["pts3d"] = target_pts3d
        example["context"]["valid_mask"] = context_valid_mask * -1
        example["target"]["valid_mask"] = target_valid_mask * -1

        return example
        
    def __getitem__(self, index_tuple: tuple) -> dict:
        index, num_context_views, patchsize_h = index_tuple
        #patchsize_w = (self.cfg.input_image_shape[1] // 14)
        patchsize_w = (448 // 14)
        try:
            return self.getitem(index, num_context_views, (patchsize_h, patchsize_w))
        except Exception as e:
            print(f"Error: {e}")
            index = np.random.randint(len(self))
            return self.__getitem__((index, num_context_views, patchsize_h))

    def convert_poses(
        self,
        poses: Float[Tensor, "batch 18"],
    ) -> tuple[
        Float[Tensor, "batch 4 4"],  # extrinsics
        Float[Tensor, "batch 3 3"],  # intrinsics
    ]:
        b, _ = poses.shape

        # Convert the intrinsics to a 3x3 normalized K matrix.
        intrinsics = torch.eye(3, dtype=torch.float32)
        intrinsics = repeat(intrinsics, "h w -> b h w", b=b).clone()
        fx, fy, cx, cy = poses[:, :4].T
        intrinsics[:, 0, 0] = fx
        intrinsics[:, 1, 1] = fy
        intrinsics[:, 0, 2] = cx
        intrinsics[:, 1, 2] = cy
        
        # Convert the extrinsics to a 4x4 OpenCV-style W2C matrix.
        w2c = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
        w2c[:, :3] = rearrange(poses[:, 6:], "b (h w) -> b h w", h=3, w=4)
        return w2c.inverse(), intrinsics

    def convert_images(
        self,
        images: list[UInt8[Tensor, "..."]],
    ) -> Float[Tensor, "batch 3 height width"]:
        torch_images = []
        for image in images:
            image = Image.open(BytesIO(image.numpy().tobytes()))
            torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, " view"]:
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    @property
    def data_stage(self) -> Stage:
        if self.cfg.overfit_to_scene is not None:
            return "test"
        if self.stage == "val":
            return "test"
        return self.stage

    @cached_property
    def index(self) -> dict[str, Path]:
        merged_index = {}
        data_stages = [self.data_stage]
        if self.cfg.overfit_to_scene is not None:
            data_stages = ("test", "train")
        for data_stage in data_stages:
            for root in self.cfg.roots:
                # Load the root's index.
                with (root / data_stage / "index.json").open("r") as f:
                    index = json.load(f)
                index = {k: Path(root / data_stage / v) for k, v in index.items()}

                # The constituent datasets should have unique keys.
                assert not (set(merged_index.keys()) & set(index.keys()))

                # Merge the root's index into the main index.
                merged_index = {**merged_index, **index}
        return merged_index

    def __len__(self) -> int:
        return len(self.scene_ids)
