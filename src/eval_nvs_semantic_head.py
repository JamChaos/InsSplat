from __future__ import annotations

import argparse
import colorsys
import csv
import gc
import json
import math
import os
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import (
    compute_lpips,
    compute_psnr,
    compute_ssim,
    get_lpips,
)
from src.misc.cam_utils import rotation_6d_to_matrix
from src.model.model.anysplat import AnySplat, MODEL_PATH_HELP, resolve_release_directory
from src.model.types import Gaussians


UNI3R_MULTIVIEW_IGNORED_SCENES = frozenset({"scene0696_02"})
DEFAULT_DATA_DIR = Path(
    "/data/JamChaos/Scannetpp/scannet/test/data/scannet_test"
)
SEMANTIC_LABELS = [
    "wall",
    "floor",
    "ceiling",
    "chair",
    "table",
    "sofa",
    "bed",
    "other",
]
IGNORE_ID = 0
NEAR_PLANE = 0.01
FAR_PLANE = 100.0
SEMANTIC_COLORS = np.asarray(
    [
        (31, 119, 180),   # None: #1F77B4
        (255, 127, 14),   # Wall: #FF7F0E
        (44, 160, 44),    # Floor: #2CA02C
        (214, 39, 40),    # Ceiling: #D62728
        (140, 86, 75),    # Chair: #8C564B
        (227, 119, 194),  # Table: #E377C2
        (127, 127, 127),  # Sofa: #7F7F7F
        (188, 189, 34),   # Bed: #BCBD22
        (23, 190, 207),   # Others: #17BECF
    ],
    dtype=np.uint8,
)
SEMANTIC_PALETTE_HEX = {
    "None": "#1F77B4",
    "Wall": "#FF7F0E",
    "Floor": "#2CA02C",
    "Ceiling": "#D62728",
    "Chair": "#8C564B",
    "Table": "#E377C2",
    "Sofa": "#7F7F7F",
    "Bed": "#BCBD22",
    "Others": "#17BECF",
}


@dataclass
class FrameData:
    frame_id: str
    image: torch.Tensor
    intrinsic: torch.Tensor
    c2w: torch.Tensor
    semantic: torch.Tensor


@dataclass(frozen=True)
class ViewBatch:
    name: str
    context_ids: tuple[str, ...]
    target_ids: tuple[str, ...]


class SemanticMetric:
    """Dataset-level confusion matrix for labels 1..8 with GT label 0 ignored."""

    def __init__(self, num_classes: int = 8) -> None:
        self.num_classes = int(num_classes)
        self.size = self.num_classes + 1
        self.confusion = torch.zeros(
            (self.size, self.size), dtype=torch.int64
        )

    @torch.no_grad()
    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction = prediction.detach().reshape(-1).cpu().long()
        target = target.detach().reshape(-1).cpu().long()
        valid = (
            (target != IGNORE_ID)
            & (target >= 0)
            & (target < self.size)
        )
        if not valid.any():
            return
        target = target[valid]
        prediction = prediction[valid].clamp(0, self.size - 1)
        indices = target * self.size + prediction
        counts = torch.bincount(indices, minlength=self.size**2)
        self.confusion += counts.reshape(self.size, self.size)

    def merge(self, other: "SemanticMetric") -> None:
        self.confusion += other.confusion

    def compute(self, per_class: bool = True) -> dict[str, Any]:
        confusion = self.confusion.double()
        true_positive = torch.diag(confusion)[1:]

        # Keep prediction column 0 here. Foreground predicted as background is FN.
        gt_count = confusion[1:, :].sum(dim=1)
        pred_count = confusion[:, 1:].sum(dim=0)
        union = gt_count + pred_count - true_positive

        iou = true_positive / union.clamp_min(1.0)
        accuracy = true_positive / gt_count.clamp_min(1.0)
        valid_iou = union > 0
        valid_accuracy = gt_count > 0

        result: dict[str, Any] = {
            "mIoU": _masked_mean(iou, valid_iou),
            "mAcc": _masked_mean(accuracy, valid_accuracy),
            "pAcc": _ratio(true_positive.sum(), gt_count.sum()),
            "valid_iou_classes": int(valid_iou.sum()),
            "valid_acc_classes": int(valid_accuracy.sum()),
            "evaluated_pixels": int(gt_count.sum()),
        }
        if per_class:
            result["per_class"] = {
                name: {
                    "IoU": float(iou[index]) if valid_iou[index] else None,
                    "Acc": (
                        float(accuracy[index])
                        if valid_accuracy[index]
                        else None
                    ),
                    "gt_pixels": int(gt_count[index]),
                    "pred_pixels": int(pred_count[index]),
                }
                for index, name in enumerate(SEMANTIC_LABELS)
            }
        return result


class FramewiseIoU:
    """TorchMetrics MeanIoU-style per-frame, per-class aggregation."""

    def __init__(self, num_classes: int = 8) -> None:
        self.score_sum = torch.zeros(num_classes, dtype=torch.float64)
        self.frame_count = torch.zeros(num_classes, dtype=torch.int64)

    @torch.no_grad()
    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction = prediction.detach().cpu().long()
        target = target.detach().cpu().long()
        valid_gt = target != IGNORE_ID
        for class_index in range(1, len(SEMANTIC_LABELS) + 1):
            pred_class = (prediction == class_index) & valid_gt
            gt_class = target == class_index
            intersection = (pred_class & gt_class).sum().double()
            union = (pred_class | gt_class).sum().double()
            if union > 0:
                self.score_sum[class_index - 1] += intersection / union
                self.frame_count[class_index - 1] += 1

    def compute(self) -> dict[str, Any]:
        valid = self.frame_count > 0
        scores = self.score_sum / self.frame_count.clamp_min(1)
        return {
            "mIoU": _masked_mean(scores, valid),
            "per_class_iou": {
                name: float(scores[index]) if valid[index] else None
                for index, name in enumerate(SEMANTIC_LABELS)
            },
            "per_class_frame_count": {
                name: int(self.frame_count[index])
                for index, name in enumerate(SEMANTIC_LABELS)
            },
        }


class LabelMapper:
    def __init__(self, tsv_path: Path) -> None:
        class_to_id = {
            class_name: index + 1
            for index, class_name in enumerate(SEMANTIC_LABELS)
        }
        other_id = class_to_id["other"]
        raw_to_eval: dict[int, int] = {0: 0}
        with tsv_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file, delimiter="\t")
            for row in reader:
                raw_id = int(row["id"])
                nyu_class = (row.get("nyu40class") or "").strip().lower()
                raw_to_eval[raw_id] = class_to_id.get(nyu_class, other_id)

        max_id = max(raw_to_eval)
        self.lookup = np.full(max_id + 1, other_id, dtype=np.int64)
        self.lookup[0] = 0
        for raw_id, eval_id in raw_to_eval.items():
            self.lookup[raw_id] = eval_id
        self.other_id = other_id

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        raw = raw.astype(np.int64, copy=False)
        mapped = np.full(raw.shape, self.other_id, dtype=np.int64)
        mapped[raw == 0] = 0
        in_range = (raw >= 0) & (raw < len(self.lookup))
        mapped[in_range] = self.lookup[raw[in_range]]
        return mapped


class SceneFrameCache:
    def __init__(
        self,
        scene_dir: Path,
        resolution: int,
        label_mapper: LabelMapper,
    ) -> None:
        self.scene_dir = scene_dir
        self.resolution = int(resolution)
        self.label_mapper = label_mapper
        self.image_paths = {
            path.stem: path
            for path in sorted((scene_dir / "images").iterdir())
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        self.cache: dict[str, FrameData] = {}
        self._valid_frame_ids: Optional[list[str]] = None
        self._invalid_camera_frame_ids: Optional[list[str]] = None

    @property
    def frame_ids(self) -> list[str]:
        if self._valid_frame_ids is None:
            valid: list[str] = []
            invalid: list[str] = []
            for frame_id, image_path in self.image_paths.items():
                metadata_path = image_path.with_suffix(".npz")
                try:
                    with np.load(metadata_path) as metadata:
                        intrinsic = metadata["camera_intrinsics"]
                        c2w = metadata["camera_pose"]
                        is_valid = (
                            np.isfinite(intrinsic).all()
                            and np.isfinite(c2w).all()
                        )
                except Exception:
                    is_valid = False
                (valid if is_valid else invalid).append(frame_id)
            self._valid_frame_ids = sorted(valid)
            self._invalid_camera_frame_ids = sorted(invalid)
        return self._valid_frame_ids

    @property
    def invalid_camera_frame_ids(self) -> list[str]:
        _ = self.frame_ids
        assert self._invalid_camera_frame_ids is not None
        return self._invalid_camera_frame_ids

    def get(self, frame_id: str) -> FrameData:
        if frame_id not in self.cache:
            self.cache[frame_id] = self._load(frame_id)
        return self.cache[frame_id]

    def _load(self, frame_id: str) -> FrameData:
        image_path = self.image_paths.get(frame_id)
        if image_path is None:
            raise FileNotFoundError(
                f"Frame {frame_id} not found in {self.scene_dir / 'images'}"
            )
        metadata_path = image_path.with_suffix(".npz")
        label_path = self.scene_dir / "labels" / f"{frame_id}.png"
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)
        if not label_path.is_file():
            raise FileNotFoundError(label_path)

        image = Image.open(image_path).convert("RGB")
        raw_label = Image.open(label_path)
        width, height = image.size
        if raw_label.size != image.size:
            raise ValueError(
                f"Image/label size mismatch for {image_path}: "
                f"{image.size} vs {raw_label.size}"
            )

        if width > height:
            new_height = self.resolution
            new_width = int(round(width * (new_height / height)))
        else:
            new_width = self.resolution
            new_height = int(round(height * (new_width / width)))
        scale_x = new_width / width
        scale_y = new_height / height
        left = (new_width - self.resolution) // 2
        top = (new_height - self.resolution) // 2
        crop_box = (
            left,
            top,
            left + self.resolution,
            top + self.resolution,
        )

        image = image.resize(
            (new_width, new_height), Image.Resampling.BICUBIC
        ).crop(crop_box)
        raw_label = raw_label.resize(
            (new_width, new_height), Image.Resampling.NEAREST
        ).crop(crop_box)

        metadata = np.load(metadata_path)
        intrinsic = metadata["camera_intrinsics"].astype(np.float32).copy()
        c2w = metadata["camera_pose"].astype(np.float32).copy()
        if not np.isfinite(intrinsic).all() or not np.isfinite(c2w).all():
            raise ValueError(f"Non-finite camera metadata in {metadata_path}")

        intrinsic[0, :] *= scale_x
        intrinsic[1, :] *= scale_y
        intrinsic[0, 2] -= left
        intrinsic[1, 2] -= top
        intrinsic[0, :] /= self.resolution
        intrinsic[1, :] /= self.resolution
        intrinsic[2, :] = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)

        semantic = self.label_mapper(np.asarray(raw_label))
        return FrameData(
            frame_id=frame_id,
            image=to_tensor(image),
            intrinsic=torch.from_numpy(intrinsic),
            c2w=torch.from_numpy(c2w),
            semantic=torch.from_numpy(semantic),
        )


def setup_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate AnySplat novel-view RGB and semantic rendering on ScanNet."
        )
    )
    parser.add_argument(
        "--semantic-mode",
        choices=("direct", "residual"),
        help="Check that the model uses this prediction protocol. Defaults to the mode in its config.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help=MODEL_PATH_HELP)
    source.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Local Lightning checkpoint. Its config must match --semantic-mode.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Local training YAML. Defaults to the sibling train_config.yaml or <run>/.hydra/config.yaml.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help=(
            "Evaluation output directory. Defaults to "
            "outputs/nvs_semantic_head_eval/<semantic-mode>."
        ),
    )
    parser.add_argument(
        "--num-views",
        type=int,
        nargs="+",
        default=[2, 4, 8, 16],
        help="Context-view modes. 32 is also supported.",
    )
    parser.add_argument("--resolution", type=int, default=448)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--max-batches-per-scene", type=int, default=None)
    parser.add_argument(
        "--all-scenes",
        action="store_true",
        help=(
            "Override Uni3R's mode-specific scene selection and use every scene "
            "directory, including its ignored multiview scene."
        ),
    )
    parser.add_argument("--selected-seqs-json", type=Path, default=None)
    parser.add_argument("--label-map-tsv", type=Path, default=None)

    parser.add_argument(
        "--pose-opt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Optimize target camera deltas against target RGB before scoring.",
    )
    parser.add_argument("--pose-align-steps", type=int, default=100)
    parser.add_argument("--rot-opt-lr", type=float, default=0.005)
    parser.add_argument("--trans-opt-lr", type=float, default=0.005)
    parser.add_argument(
        "--pose-lpips-weight",
        type=float,
        default=0.05,
        help=(
            "LPIPS weight in AnySplat's RGB pose-refinement loss "
            "(MSE + weight * LPIPS)."
        ),
    )
    parser.add_argument("--pose-batch-size", type=int, default=4)
    parser.add_argument("--render-batch-size", type=int, default=4)
    parser.add_argument("--near", type=float, default=NEAR_PLANE)
    parser.add_argument("--far", type=float, default=FAR_PLANE)

    parser.add_argument(
        "--instance-semantic-smoothing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Cluster each rendered target insfeature map and average rendered "
            "semantic features inside every predicted instance."
        ),
    )
    parser.add_argument(
        "--instance-cluster-backend",
        choices=("auto", "cuml", "hdbscan"),
        default="auto",
        help="HDBSCAN backend; auto prefers GPU cuML.",
    )
    parser.add_argument("--instance-cluster-eps", type=float, default=0.06)
    parser.add_argument("--instance-cluster-min-samples", type=int, default=100)
    parser.add_argument("--instance-cluster-min-size", type=int, default=500)
    parser.add_argument(
        "--instance-alpha-threshold",
        type=float,
        default=0.05,
        help=(
            "Only cluster pixels whose rendered instance-feature alpha is at "
            "least this value. Unclustered pixels keep their raw semantics."
        ),
    )

    parser.add_argument(
        "--save-images",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--save-image-limit", type=int, default=4)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()
    if args.model and args.config:
        parser.error("--config applies to a local --checkpoint")
    return args


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> Optional[float]:
    if not mask.any():
        return None
    return float(values[mask].mean())


def _ratio(numerator: torch.Tensor, denominator: torch.Tensor) -> Optional[float]:
    if denominator <= 0:
        return None
    return float(numerator / denominator)


def _safe_mean(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    return float(np.mean(values)) if values else None


def _format_metric(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def _write_frame_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _resolve_config_path(checkpoint: Path, explicit: Optional[Path]) -> Path:
    if explicit is not None:
        return explicit
    sibling = checkpoint.with_name("train_config.yaml")
    return sibling if sibling.is_file() else checkpoint.parent.parent / ".hydra" / "config.yaml"


def _semantic_mode_from_config(enc_cfg: Any) -> str:
    prediction_mode = enc_cfg.semantic_prediction_mode
    use_residual = bool(enc_cfg.semantic_use_gaussian_residual)
    if prediction_mode == "direct":
        if use_residual:
            raise ValueError(
                "Invalid semantic config: direct prediction cannot also enable "
                "semantic_use_gaussian_residual."
            )
        return "direct"
    if prediction_mode == "lseg_base":
        return "residual" if use_residual else "lseg_base"
    raise ValueError(f"Unsupported semantic_prediction_mode: {prediction_mode!r}")


def _validate_semantic_config(enc_cfg: Any, expected_semantic_mode: Optional[str]) -> str:
    if not enc_cfg.use_semantic_head:
        raise ValueError("The selected config does not enable use_semantic_head.")
    actual_semantic_mode = _semantic_mode_from_config(enc_cfg)
    if actual_semantic_mode not in {"direct", "residual"}:
        raise ValueError(f"This evaluator requires a direct or residual semantic head, got {actual_semantic_mode!r}.")
    if expected_semantic_mode is not None and actual_semantic_mode != expected_semantic_mode:
        raise ValueError(
            f"--semantic-mode={expected_semantic_mode!r} does not match the "
            f"checkpoint config, which uses {actual_semantic_mode!r} "
            f"(semantic_prediction_mode={enc_cfg.semantic_prediction_mode!r}, "
            "semantic_use_gaussian_residual="
            f"{enc_cfg.semantic_use_gaussian_residual})."
        )

    shared_scale = not (
        enc_cfg.use_boundary_gate
        or enc_cfg.boundary_use_feature_gate
        or enc_cfg.boundary_use_scale_gate
    )
    print(
        "Model protocol: "
        f"semantic_head={enc_cfg.use_semantic_head}, "
        f"semantic_dim={enc_cfg.semantic_dim}, "
        f"semantic_mode={actual_semantic_mode}, "
        f"semantic_prediction_mode={enc_cfg.semantic_prediction_mode}, "
        f"semantic_residual={enc_cfg.semantic_use_gaussian_residual}, "
        f"shared_scale={shared_scale}"
    )
    if not shared_scale:
        raise ValueError(
            "This evaluator was requested for the shared-scale checkpoint, but "
            "the loaded config enables a boundary feature/scale gate."
        )
    return actual_semantic_mode


def load_model(
    checkpoint_path: Path,
    config_path: Path,
    device: torch.device,
    expected_semantic_mode: Optional[str],
) -> tuple[AnySplat, Any]:
    from src.config import load_typed_root_config

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    cfg_raw = OmegaConf.load(config_path)
    cfg_raw.model.encoder.distill = False
    cfg = load_typed_root_config(cfg_raw)
    _validate_semantic_config(cfg.model.encoder, expected_semantic_mode)

    model = AnySplat(cfg.model.encoder, cfg.model.decoder)
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    checkpoint_state = checkpoint.get("state_dict", checkpoint)
    model_state = model.state_dict()
    selected_state: dict[str, torch.Tensor] = {}
    for key, value in checkpoint_state.items():
        name = key[6:] if key.startswith("model.") else key
        if name in model_state and model_state[name].shape == value.shape:
            selected_state[name] = value

    status = model.load_state_dict(selected_state, strict=False)
    semantic_missing = [
        key for key in status.missing_keys if "semantic" in key
    ]
    if semantic_missing:
        raise RuntimeError(
            f"Semantic checkpoint weights are missing: {semantic_missing}"
        )
    non_distill_missing = [
        key for key in status.missing_keys if "distill" not in key
    ]
    if non_distill_missing:
        print(f"Warning: non-distill missing keys: {non_distill_missing}")
    print(
        f"Loaded {len(selected_state)} model tensors from step "
        f"{checkpoint.get('global_step', 'unknown')}; "
        f"semantic missing keys: {len(semantic_missing)}"
    )
    del checkpoint, checkpoint_state, selected_state, model_state
    gc.collect()

    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model, cfg


def load_selected_sequences(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    return {
        str(scene): [str(frame).zfill(6) for frame in frames]
        for scene, frames in raw.items()
        if frames
    }


def select_scenes(
    data_dir: Path,
    selected: dict[str, list[str]],
    scene: Optional[str],
    all_scenes: bool,
    max_scenes: Optional[int],
    num_views: int,
) -> list[Path]:
    if scene is not None:
        scenes = [data_dir / scene]
    elif all_scenes:
        scenes = sorted(
            path
            for path in data_dir.iterdir()
            if path.is_dir() and path.name.startswith("scene")
        )
    elif num_views == 2 and selected:
        scenes = [data_dir / name for name in sorted(selected)]
    else:
        scenes = sorted(
            path
            for path in data_dir.iterdir()
            if path.is_dir() and path.name.startswith("scene")
        )
        if num_views in {4, 8, 16, 32}:
            scenes = [
                path
                for path in scenes
                if path.name not in UNI3R_MULTIVIEW_IGNORED_SCENES
            ]
    scenes = [path for path in scenes if (path / "images").is_dir()]
    if max_scenes is not None:
        scenes = scenes[:max_scenes]
    return scenes


def _scene_set_name(args: argparse.Namespace, num_views: int) -> str:
    if args.scene is not None:
        return "explicit_scene"
    if args.all_scenes:
        return "all_scene_directories"
    if num_views == 2:
        return "uni3r_2view_selected_seqs_test"
    return "uni3r_multiview_all_except_ignored"


def _sampling_description(num_views: int) -> str:
    if num_views == 2:
        return "targets i%8 in {1,4}, adjacent contexts"
    if num_views == 4:
        return (
            "first 2V-1 frames, even contexts, final odd target only "
            "(Uni3R TestLoss target_view[-1] policy)"
        )
    return "first 2V-1 frames, even contexts, all odd targets"


def build_view_batches(
    num_views: int,
    all_frame_ids: list[str],
    selected_frame_ids: Optional[list[str]],
) -> list[ViewBatch]:
    if num_views < 2:
        raise ValueError("num_views must be at least 2")

    if num_views == 2:
        source = selected_frame_ids or all_frame_ids[:30]
        source = [frame_id for frame_id in source if frame_id in all_frame_ids]
        source = source[:30]
        batches = []
        for target_index in range(len(source)):
            if target_index % 8 not in {1, 4}:
                continue
            previous_index = max(target_index - 1, 0)
            next_index = min(target_index + 1, len(source) - 1)
            batches.append(
                ViewBatch(
                    name=f"frame_{source[target_index]}",
                    context_ids=(source[previous_index], source[next_index]),
                    target_ids=(source[target_index],),
                )
            )
        return batches

    needed = 2 * num_views - 1
    if len(all_frame_ids) < needed:
        raise ValueError(
            f"Need {needed} images for {num_views}-view mode, got "
            f"{len(all_frame_ids)}"
        )
    frame_ids = all_frame_ids[:needed]
    target_ids = tuple(frame_ids[1:needed:2])
    if len(target_ids) < 5:
        # Uni3R TestLoss evaluates only target_view[-1] when fewer than five
        # target views are supplied; apply that same policy to 4-view evaluation.
        target_ids = target_ids[-1:]
    return [
        ViewBatch(
            name="sparse",
            context_ids=tuple(frame_ids[0:needed:2]),
            target_ids=target_ids,
        )
    ]


def align_gt_cameras_to_prediction(
    gt_context_c2w: torch.Tensor,
    pred_context_c2w: torch.Tensor,
    gt_target_c2w: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Estimate a positive-scale Sim(3) using context rotations and centers."""

    gt_context_c2w = gt_context_c2w.float()
    pred_context_c2w = pred_context_c2w.float()
    gt_target_c2w = gt_target_c2w.float()

    rotation_products = torch.matmul(
        pred_context_c2w[:, :3, :3],
        gt_context_c2w[:, :3, :3].transpose(-1, -2),
    )
    covariance = rotation_products.sum(dim=0)
    u, _, vh = torch.linalg.svd(covariance)
    correction = torch.eye(3, device=u.device, dtype=u.dtype)
    correction[-1, -1] = torch.sign(torch.linalg.det(u @ vh))
    world_rotation = u @ correction @ vh

    gt_centers = gt_context_c2w[:, :3, 3]
    pred_centers = pred_context_c2w[:, :3, 3]
    gt_mean = gt_centers.mean(dim=0)
    pred_mean = pred_centers.mean(dim=0)
    gt_centered = gt_centers - gt_mean
    pred_centered = pred_centers - pred_mean
    gt_energy = gt_centered.square().sum().clamp_min(1e-8)
    pred_energy = pred_centered.square().sum().clamp_min(1e-8)
    scale = torch.sqrt(pred_energy / gt_energy)
    translation = pred_mean - scale * (world_rotation @ gt_mean)

    def apply(c2w: torch.Tensor) -> torch.Tensor:
        aligned = c2w.clone()
        aligned[:, :3, :3] = torch.matmul(
            world_rotation.unsqueeze(0), c2w[:, :3, :3]
        )
        aligned[:, :3, 3] = (
            scale * torch.matmul(c2w[:, :3, 3], world_rotation.T)
            + translation
        )
        return aligned

    aligned_context = apply(gt_context_c2w)
    aligned_target = apply(gt_target_c2w)
    center_rmse = torch.sqrt(
        (
            aligned_context[:, :3, 3] - pred_context_c2w[:, :3, 3]
        ).square().sum(dim=-1).mean()
    )
    relative_rotation = torch.matmul(
        aligned_context[:, :3, :3].transpose(-1, -2),
        pred_context_c2w[:, :3, :3],
    )
    cosine = (
        relative_rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0
    ) / 2.0
    rotation_error = torch.rad2deg(
        torch.acos(cosine.clamp(-1.0, 1.0))
    ).mean()

    return aligned_target, {
        "sim3_scale_gt_to_pred": float(scale.detach().cpu()),
        "context_center_rmse": float(center_rmse.detach().cpu()),
        "context_rotation_error_deg": float(rotation_error.detach().cpu()),
    }


def _apply_pose_delta(
    base_c2w: torch.Tensor,
    rotation_delta: torch.Tensor,
    translation_delta: torch.Tensor,
) -> torch.Tensor:
    identity_6d = torch.tensor(
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        device=rotation_delta.device,
        dtype=rotation_delta.dtype,
    )
    delta_rotation = rotation_6d_to_matrix(
        rotation_delta + identity_6d
    )
    transform = torch.eye(
        4, device=base_c2w.device, dtype=base_c2w.dtype
    ).expand(*base_c2w.shape[:-2], 4, 4).clone()
    transform[..., :3, :3] = delta_rotation
    transform[..., :3, 3] = translation_delta
    return torch.matmul(base_c2w, transform)


def _rgb_only_gaussians(gaussians: Gaussians) -> Gaussians:
    return replace(
        gaussians,
        insfeatures=None,
        semfeatures=None,
        boundary_score=None,
        feature_gate=None,
        scale_multiplier=None,
    )


def _anysplat_pose_loss(
    rendered: torch.Tensor,
    target: torch.Tensor,
    lpips_model: Optional[torch.nn.Module],
    lpips_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """AnySplat RGB reconstruction objective used for pose refinement."""

    mse = F.mse_loss(rendered, target)
    l1 = F.l1_loss(rendered, target)
    if lpips_model is None or lpips_weight == 0.0:
        lpips_value = mse.new_zeros(())
    else:
        lpips_value = lpips_model.forward(
            rendered.flatten(0, 1),
            target.flatten(0, 1),
            normalize=True,
        ).mean()
    total = mse + lpips_weight * lpips_value
    return total, {"rgb_mse": mse, "rgb_l1": l1, "lpips": lpips_value}


def optimize_target_poses(
    model: AnySplat,
    gaussians: Gaussians,
    initial_c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    target_images: torch.Tensor,
    image_shape: tuple[int, int],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, Any]]:
    steps = args.pose_align_steps if args.pose_opt else 0
    if steps <= 0:
        return initial_c2w, {
            "enabled": False,
            "steps": 0,
            "loss_name": "AnySplat RGB MSE + LPIPS",
            "initial_loss": None,
            "final_loss": None,
            "initial_rgb_mse": None,
            "final_rgb_mse": None,
            "initial_rgb_l1": None,
            "final_rgb_l1": None,
            "initial_lpips": None,
            "final_lpips": None,
            "time_sec": 0.0,
        }

    rgb_gaussians = _rgb_only_gaussians(gaussians)
    optimized = initial_c2w.detach().clone()
    metric_names = ("loss", "rgb_mse", "rgb_l1", "lpips")
    initial_values = {name: [] for name in metric_names}
    final_values = {name: [] for name in metric_names}
    start_time = time.perf_counter()
    batch_size = max(1, int(args.pose_batch_size))
    lpips_model = None
    if args.pose_lpips_weight > 0.0:
        lpips_model = get_lpips(initial_c2w.device)
        lpips_model.eval()
        lpips_model.requires_grad_(False)

    for start in range(0, initial_c2w.shape[1], batch_size):
        end = min(start + batch_size, initial_c2w.shape[1])
        base = initial_c2w[:, start:end].detach()
        intrinsic_chunk = intrinsics[:, start:end]
        target_chunk = target_images[start:end].unsqueeze(0)
        view_count = end - start

        rotation_delta = torch.nn.Parameter(
            torch.zeros(
                (1, view_count, 6),
                device=base.device,
                dtype=torch.float32,
            )
        )
        translation_delta = torch.nn.Parameter(
            torch.zeros(
                (1, view_count, 3),
                device=base.device,
                dtype=torch.float32,
            )
        )
        optimizer = torch.optim.Adam(
            [
                {"params": [rotation_delta], "lr": args.rot_opt_lr},
                {"params": [translation_delta], "lr": args.trans_opt_lr},
            ]
        )
        near = torch.full(
            (1, view_count), args.near, device=base.device
        )
        far = torch.full(
            (1, view_count), args.far, device=base.device
        )

        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            c2w = _apply_pose_delta(
                base, rotation_delta, translation_delta
            )
            rendered = model.decoder.forward(
                rgb_gaussians,
                c2w,
                intrinsic_chunk,
                near,
                far,
                image_shape,
            ).color
            loss, components = _anysplat_pose_loss(
                rendered,
                target_chunk,
                lpips_model,
                args.pose_lpips_weight,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite pose loss at step {step}: {float(loss)}"
                )
            if step == 0:
                initial_values["loss"].extend(
                    [float(loss.detach())] * view_count
                )
                for name, value in components.items():
                    initial_values[name].extend(
                        [float(value.detach())] * view_count
                    )
            loss.backward()
            optimizer.step()

        final_c2w = _apply_pose_delta(
            base, rotation_delta, translation_delta
        ).detach()
        with torch.no_grad():
            final_render = model.decoder.forward(
                rgb_gaussians,
                final_c2w,
                intrinsic_chunk,
                near,
                far,
                image_shape,
            ).color
            final_loss, final_components = _anysplat_pose_loss(
                final_render,
                target_chunk,
                lpips_model,
                args.pose_lpips_weight,
            )
        final_values["loss"].extend([float(final_loss)] * view_count)
        for name, value in final_components.items():
            final_values[name].extend([float(value)] * view_count)
        optimized[:, start:end] = final_c2w

    return optimized, {
        "enabled": True,
        "steps": steps,
        "loss_name": "AnySplat RGB MSE + LPIPS",
        "lpips_weight": args.pose_lpips_weight,
        **{
            f"initial_{name}": _safe_mean(initial_values[name])
            for name in metric_names
        },
        **{
            f"final_{name}": _safe_mean(final_values[name])
            for name in metric_names
        },
        "time_sec": time.perf_counter() - start_time,
    }


def _semantic_logits(
    model: AnySplat,
    rendered_semantic: torch.Tensor,
    target_size: tuple[int, int],
) -> torch.Tensor:
    if rendered_semantic is None:
        raise RuntimeError(
            "Decoder returned no semfeatures. Check use_semantic_head and the "
            "checkpoint semantic weights."
        )
    logits = model.encoder.semantic_feature_head.decode_open_vocabulary(
        rendered_semantic.float(), SEMANTIC_LABELS
    )
    if logits.shape[-2:] != target_size:
        batch, views, channels = logits.shape[:3]
        logits = F.interpolate(
            logits.reshape(batch * views, channels, *logits.shape[-2:]),
            size=target_size,
            mode="bilinear",
            align_corners=False,
        ).reshape(batch, views, channels, *target_size)
    if logits.shape[2] != len(SEMANTIC_LABELS):
        raise RuntimeError(
            f"Semantic decoder returned {logits.shape[2]} classes, expected "
            f"{len(SEMANTIC_LABELS)}."
        )
    if not torch.isfinite(logits).all():
        raise RuntimeError("Semantic decoder returned non-finite logits.")
    return logits


def _as_numpy_labels(labels: Any) -> np.ndarray:
    if hasattr(labels, "to_numpy"):
        labels = labels.to_numpy()
    elif hasattr(labels, "values_host"):
        labels = labels.values_host
    elif hasattr(labels, "get"):
        labels = labels.get()
    return np.asarray(labels, dtype=np.int64).reshape(-1)


def _fit_hdbscan(
    features: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, str]:
    kwargs = {
        "cluster_selection_epsilon": args.instance_cluster_eps,
        "min_samples": args.instance_cluster_min_samples,
        "min_cluster_size": args.instance_cluster_min_size,
        "allow_single_cluster": False,
    }
    errors: list[str] = []
    backends = (
        ("cuml", "hdbscan")
        if args.instance_cluster_backend == "auto"
        else (args.instance_cluster_backend,)
    )
    for backend in backends:
        try:
            if backend == "cuml":
                from cuml.cluster.hdbscan import HDBSCAN

                try:
                    clusterer = HDBSCAN(output_type="numpy", **kwargs)
                except TypeError:
                    clusterer = HDBSCAN(**kwargs)
            else:
                from hdbscan import HDBSCAN

                clusterer = HDBSCAN(**kwargs)
            return _as_numpy_labels(clusterer.fit_predict(features)), backend
        except Exception as error:
            errors.append(f"{backend}: {type(error).__name__}: {error}")
            if args.instance_cluster_backend != "auto":
                break
    raise RuntimeError(
        "Could not run instance-feature HDBSCAN. " + " | ".join(errors)
    )


def _cluster_rendered_instance_features(
    rendered_instance: torch.Tensor,
    rendered_alpha: Optional[torch.Tensor],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Cluster each target image independently in rendered instance space."""

    if rendered_instance.ndim != 4:
        raise ValueError(
            "rendered instance features must be [V,C,H,W], got "
            f"{tuple(rendered_instance.shape)}"
        )
    views, _, height, width = rendered_instance.shape
    if rendered_alpha is not None and rendered_alpha.shape != (
        views,
        height,
        width,
    ):
        raise ValueError(
            "instance alpha must be [V,H,W], got "
            f"{tuple(rendered_alpha.shape)}"
        )

    maps = torch.full(
        (views, height, width),
        -1,
        dtype=torch.long,
        device=rendered_instance.device,
    )
    stats: list[dict[str, Any]] = []
    total_pixels = height * width

    for view_index in range(views):
        feature_flat = (
            rendered_instance[view_index]
            .permute(1, 2, 0)
            .reshape(total_pixels, -1)
            .detach()
            .float()
        )
        norms = torch.linalg.vector_norm(feature_flat, dim=-1)
        valid = torch.isfinite(feature_flat).all(dim=-1) & (norms > 1e-8)
        if rendered_alpha is not None:
            valid &= (
                rendered_alpha[view_index].reshape(-1)
                >= args.instance_alpha_threshold
            )
        valid_indices = torch.where(valid)[0]
        valid_count = int(valid_indices.numel())
        if valid_count < args.instance_cluster_min_size:
            stats.append(
                {
                    "backend": None,
                    "clusters": 0,
                    "valid_pixels": valid_count,
                    "clustered_pixels": 0,
                    "noise_pixels": valid_count,
                    "valid_fraction": valid_count / total_pixels,
                    "clustered_fraction": 0.0,
                    "noise_fraction_of_valid": 1.0 if valid_count else 0.0,
                }
            )
            continue

        feature_valid = feature_flat[valid_indices]
        feature_valid = F.normalize(feature_valid, p=2, dim=-1)
        labels_np, backend = _fit_hdbscan(
            feature_valid.cpu().numpy().astype(np.float32, copy=False),
            args,
        )
        if labels_np.shape[0] != valid_count:
            raise RuntimeError(
                f"HDBSCAN returned {labels_np.shape[0]} labels for "
                f"{valid_count} pixels"
            )
        labels = torch.from_numpy(labels_np).to(
            rendered_instance.device, dtype=torch.long
        )
        maps[view_index].view(-1)[valid_indices] = labels
        clustered = labels >= 0
        clustered_count = int(clustered.sum())
        noise_count = valid_count - clustered_count
        cluster_count = int(torch.unique(labels[clustered]).numel())
        stats.append(
            {
                "backend": backend,
                "clusters": cluster_count,
                "valid_pixels": valid_count,
                "clustered_pixels": clustered_count,
                "noise_pixels": noise_count,
                "valid_fraction": valid_count / total_pixels,
                "clustered_fraction": clustered_count / total_pixels,
                "noise_fraction_of_valid": noise_count / valid_count,
            }
        )
    return maps, stats


def _average_semantic_features_by_instance(
    rendered_semantic: torch.Tensor,
    instance_maps: torch.Tensor,
) -> torch.Tensor:
    """Replace each clustered region with its mean rendered semantic feature."""

    if rendered_semantic.ndim != 4:
        raise ValueError(
            "rendered semantic features must be [V,C,H,W], got "
            f"{tuple(rendered_semantic.shape)}"
        )
    if instance_maps.shape != (
        rendered_semantic.shape[0],
        rendered_semantic.shape[2],
        rendered_semantic.shape[3],
    ):
        raise ValueError(
            "instance maps and semantic features have incompatible shapes: "
            f"{tuple(instance_maps.shape)} vs {tuple(rendered_semantic.shape)}"
        )

    averaged = rendered_semantic.clone()
    for view_index in range(rendered_semantic.shape[0]):
        labels = instance_maps[view_index].reshape(-1)
        clustered = labels >= 0
        if not clustered.any():
            continue
        unique_labels, inverse = torch.unique(
            labels[clustered], sorted=True, return_inverse=True
        )
        features = rendered_semantic[view_index].reshape(
            rendered_semantic.shape[1], -1
        )[:, clustered].transpose(0, 1)
        sums = features.new_zeros((unique_labels.numel(), features.shape[1]))
        sums.index_add_(0, inverse, features)
        counts = torch.bincount(
            inverse, minlength=unique_labels.numel()
        ).to(features.dtype)
        means = sums / counts.unsqueeze(-1).clamp_min(1.0)
        averaged[view_index].reshape(
            rendered_semantic.shape[1], -1
        )[:, clustered] = means[inverse].transpose(0, 1)
    return averaged


def _colorize_instance_map(instance_map: torch.Tensor) -> Image.Image:
    labels = instance_map.detach().cpu().numpy().astype(np.int64, copy=False)
    color = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for label in np.unique(labels[labels >= 0]):
        hue = ((int(label) + 1) * 0.618033988749895) % 1.0
        rgb = colorsys.hsv_to_rgb(hue, 0.9, 1.0)
        color[labels == label] = np.round(np.asarray(rgb) * 255).astype(
            np.uint8
        )
    return Image.fromarray(color)


def _instance_feature_pca_image(
    instance_feature: torch.Tensor,
    instance_alpha: Optional[torch.Tensor],
    alpha_threshold: float,
) -> Image.Image:
    if instance_feature.ndim != 3:
        raise ValueError(
            "instance feature for PCA must be [C,H,W], got "
            f"{tuple(instance_feature.shape)}"
        )
    channels, height, width = instance_feature.shape
    flat = (
        instance_feature.permute(1, 2, 0)
        .reshape(-1, channels)
        .detach()
        .float()
    )
    norms = torch.linalg.vector_norm(flat, dim=-1)
    valid = torch.isfinite(flat).all(dim=-1) & (norms > 1e-8)
    if instance_alpha is not None:
        if instance_alpha.shape != (height, width):
            raise ValueError(
                "instance alpha for PCA must be [H,W], got "
                f"{tuple(instance_alpha.shape)}"
            )
        valid &= instance_alpha.reshape(-1) >= alpha_threshold

    rgb = torch.zeros(
        (height * width, 3), device=flat.device, dtype=torch.float32
    )
    if int(valid.sum()) >= 3:
        values = F.normalize(flat[valid], p=2, dim=-1)
        centered = values - values.mean(dim=0, keepdim=True)
        covariance = centered.transpose(0, 1) @ centered
        covariance /= max(centered.shape[0] - 1, 1)
        _, eigenvectors = torch.linalg.eigh(covariance)
        components = eigenvectors[:, -min(3, channels) :]

        # Fix the arbitrary PCA sign so repeated visualizations are stable.
        component_indices = torch.arange(
            components.shape[1], device=components.device
        )
        max_indices = components.abs().argmax(dim=0)
        signs = components[max_indices, component_indices].sign()
        signs[signs == 0] = 1
        projected = centered @ (components * signs.unsqueeze(0))
        if projected.shape[1] < 3:
            projected = F.pad(projected, (0, 3 - projected.shape[1]))

        low = torch.quantile(projected, 0.01, dim=0)
        high = torch.quantile(projected, 0.99, dim=0)
        projected = (projected - low) / (high - low).clamp_min(1e-6)
        rgb[valid] = projected.clamp(0.0, 1.0)

    array = (
        rgb.reshape(height, width, 3)
        .mul(255.0)
        .round()
        .byte()
        .cpu()
        .numpy()
    )
    return Image.fromarray(array)


def _save_prediction_images(
    output_dir: Path,
    frame_id: str,
    target_rgb: torch.Tensor,
    predicted_rgb: torch.Tensor,
    target_semantic: torch.Tensor,
    predicted_semantic: torch.Tensor,
    predicted_semantic_smoothed: Optional[torch.Tensor] = None,
    instance_map: Optional[torch.Tensor] = None,
    instance_feature: Optional[torch.Tensor] = None,
    instance_alpha: Optional[torch.Tensor] = None,
    instance_alpha_threshold: float = 0.05,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    def rgb_image(tensor: torch.Tensor) -> Image.Image:
        array = (
            tensor.detach()
            .float()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        return Image.fromarray(array)

    rgb_image(target_rgb).save(output_dir / f"{frame_id}_rgb_gt.png")
    rgb_image(predicted_rgb).save(output_dir / f"{frame_id}_rgb_pred.png")
    gt_sem = target_semantic.detach().cpu().numpy().clip(0, 8)
    pred_sem = predicted_semantic.detach().cpu().numpy().clip(0, 8)
    Image.fromarray(SEMANTIC_COLORS[gt_sem]).save(
        output_dir / f"{frame_id}_sem_gt.png"
    )
    Image.fromarray(SEMANTIC_COLORS[pred_sem]).save(
        output_dir / f"{frame_id}_sem_pred.png"
    )
    if predicted_semantic_smoothed is not None:
        pred_smoothed = (
            predicted_semantic_smoothed.detach().cpu().numpy().clip(0, 8)
        )
        Image.fromarray(SEMANTIC_COLORS[pred_smoothed]).save(
            output_dir / f"{frame_id}_sem_pred_instance_smooth.png"
        )
    if instance_map is not None:
        instance_image = _colorize_instance_map(instance_map)
        if instance_image.size != (target_semantic.shape[1], target_semantic.shape[0]):
            instance_image = instance_image.resize(
                (target_semantic.shape[1], target_semantic.shape[0]),
                Image.Resampling.NEAREST,
            )
        instance_image.save(output_dir / f"{frame_id}_instances.png")
    if instance_feature is not None:
        pca_image = _instance_feature_pca_image(
            instance_feature,
            instance_alpha,
            instance_alpha_threshold,
        )
        if pca_image.size != (target_semantic.shape[1], target_semantic.shape[0]):
            pca_image = pca_image.resize(
                (target_semantic.shape[1], target_semantic.shape[0]),
                Image.Resampling.BILINEAR,
            )
        pca_image.save(output_dir / f"{frame_id}_instance_feature_pca.png")


def evaluate_scene(
    model: AnySplat,
    scene_dir: Path,
    selected_frames: Optional[list[str]],
    label_mapper: LabelMapper,
    num_views: int,
    view_output_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
    global_semantic: SemanticMetric,
    global_framewise_iou: FramewiseIoU,
    global_smoothed_semantic: SemanticMetric,
    global_smoothed_framewise_iou: FramewiseIoU,
    global_frame_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    cache = SceneFrameCache(scene_dir, args.resolution, label_mapper)
    if cache.invalid_camera_frame_ids:
        print(
            f"[{scene_dir.name}] skipping "
            f"{len(cache.invalid_camera_frame_ids)} frames with invalid camera metadata"
        )
    batches = build_view_batches(
        num_views,
        cache.frame_ids,
        selected_frames,
    )
    if args.max_batches_per_scene is not None:
        batches = batches[: args.max_batches_per_scene]

    scene_semantic = SemanticMetric()
    scene_framewise_iou = FramewiseIoU()
    scene_smoothed_semantic = SemanticMetric()
    scene_smoothed_framewise_iou = FramewiseIoU()
    rgb_values: dict[str, list[float]] = {
        "psnr": [],
        "ssim": [],
        "lpips": [],
    }
    pose_records: list[dict[str, Any]] = []
    cluster_records: list[dict[str, Any]] = []
    saved_images = 0
    scene_start = time.perf_counter()

    for batch_index, view_batch in enumerate(batches):
        context = [cache.get(frame_id) for frame_id in view_batch.context_ids]
        target = [cache.get(frame_id) for frame_id in view_batch.target_ids]
        context_images = torch.stack(
            [frame.image for frame in context]
        ).unsqueeze(0).to(device)
        target_images = torch.stack(
            [frame.image for frame in target]
        ).to(device)
        gt_context_c2w = torch.stack(
            [frame.c2w for frame in context]
        ).to(device)
        gt_target_c2w = torch.stack(
            [frame.c2w for frame in target]
        ).to(device)
        target_intrinsics = torch.stack(
            [frame.intrinsic for frame in target]
        ).unsqueeze(0).to(device)
        target_semantic = torch.stack(
            [frame.semantic for frame in target]
        )

        encoder_start = time.perf_counter()
        with torch.no_grad():
            encoder_output = model.encoder(
                context_images,
                global_step=0,
                visualization_dump={},
            )
        gaussians = encoder_output.gaussians
        pred_context_c2w = encoder_output.pred_context_pose["extrinsic"][0]
        encoder_time = time.perf_counter() - encoder_start
        del encoder_output
        if gaussians.semfeatures is None:
            raise RuntimeError("Encoder produced no Gaussian semantic features.")
        if args.instance_semantic_smoothing and gaussians.insfeatures is None:
            raise RuntimeError(
                "Instance semantic smoothing was enabled, but the encoder "
                "produced no Gaussian instance features."
            )
        if gaussians.scale_multiplier is not None:
            raise RuntimeError(
                "Expected the shared-scale checkpoint, but scale_multiplier is set."
            )

        initial_target_c2w, alignment = align_gt_cameras_to_prediction(
            gt_context_c2w,
            pred_context_c2w,
            gt_target_c2w,
        )
        initial_target_c2w = initial_target_c2w.unsqueeze(0)
        optimized_c2w, pose_stats = optimize_target_poses(
            model,
            gaussians,
            initial_target_c2w,
            target_intrinsics,
            target_images,
            (args.resolution, args.resolution),
            args,
        )
        pose_record = {
            "batch": view_batch.name,
            "context_ids": list(view_batch.context_ids),
            "target_ids": list(view_batch.target_ids),
            "encoder_time_sec": encoder_time,
            **alignment,
            **pose_stats,
        }
        pose_records.append(pose_record)
        print(
            f"[{scene_dir.name}][V={num_views}][{view_batch.name}] "
            f"AnySplat pose loss {_format_metric(pose_stats['initial_loss'])} "
            f"-> {_format_metric(pose_stats['final_loss'])}; "
            f"context RMSE={alignment['context_center_rmse']:.6f}"
        )

        render_batch_size = max(1, int(args.render_batch_size))
        for start in range(0, len(target), render_batch_size):
            end = min(start + render_batch_size, len(target))
            count = end - start
            near = torch.full((1, count), args.near, device=device)
            far = torch.full((1, count), args.far, device=device)
            with torch.no_grad():
                output = model.decoder.forward(
                    gaussians,
                    optimized_c2w[:, start:end],
                    target_intrinsics[:, start:end],
                    near,
                    far,
                    (args.resolution, args.resolution),
                )
                predicted_rgb = output.color[0].clamp(0.0, 1.0)
                logits = _semantic_logits(
                    model,
                    output.semfeatures,
                    target_size=tuple(target_semantic.shape[-2:]),
                )
                predicted_semantic = logits.argmax(dim=2)[0] + 1
                rendered_instance_alpha = (
                    output.insfeature_alpha[0]
                    if output.insfeature_alpha is not None
                    else (output.alpha[0] if output.alpha is not None else None)
                )
                instance_maps = None
                cluster_stats: list[Optional[dict[str, Any]]] = [None] * count
                smoothed_logits = None
                averaged_semantic = None
                predicted_semantic_smoothed = None
                if args.instance_semantic_smoothing:
                    if output.insfeatures is None:
                        raise RuntimeError(
                            "Decoder returned no rendered instance features."
                        )
                    if output.semfeatures is None:
                        raise RuntimeError(
                            "Decoder returned no rendered semantic features."
                        )
                    instance_maps, cluster_stats = (
                        _cluster_rendered_instance_features(
                            output.insfeatures[0],
                            rendered_instance_alpha,
                            args,
                        )
                    )
                    averaged_semantic = _average_semantic_features_by_instance(
                        output.semfeatures[0], instance_maps
                    ).unsqueeze(0)
                    smoothed_logits = _semantic_logits(
                        model,
                        averaged_semantic,
                        target_size=tuple(target_semantic.shape[-2:]),
                    )
                    predicted_semantic_smoothed = (
                        smoothed_logits.argmax(dim=2)[0] + 1
                    )
                psnr = compute_psnr(
                    target_images[start:end], predicted_rgb
                )
                ssim = compute_ssim(
                    target_images[start:end], predicted_rgb
                )
                lpips = compute_lpips(
                    target_images[start:end], predicted_rgb
                )

            for local_index in range(count):
                target_index = start + local_index
                frame_id = target[target_index].frame_id
                gt_semantic = target_semantic[target_index]
                pred_semantic = predicted_semantic[local_index].cpu()
                frame_metric = SemanticMetric()
                frame_metric.update(pred_semantic, gt_semantic)
                frame_semantic = frame_metric.compute(per_class=False)
                smoothed_frame_semantic = None
                pred_semantic_smoothed = None
                cluster_stat = cluster_stats[local_index]
                if predicted_semantic_smoothed is not None:
                    pred_semantic_smoothed = predicted_semantic_smoothed[
                        local_index
                    ].cpu()
                    smoothed_frame_metric = SemanticMetric()
                    smoothed_frame_metric.update(
                        pred_semantic_smoothed, gt_semantic
                    )
                    smoothed_frame_semantic = smoothed_frame_metric.compute(
                        per_class=False
                    )
                    scene_smoothed_semantic.update(
                        pred_semantic_smoothed, gt_semantic
                    )
                    global_smoothed_semantic.update(
                        pred_semantic_smoothed, gt_semantic
                    )
                    scene_smoothed_framewise_iou.update(
                        pred_semantic_smoothed, gt_semantic
                    )
                    global_smoothed_framewise_iou.update(
                        pred_semantic_smoothed, gt_semantic
                    )
                    cluster_records.append(
                        {
                            "batch": view_batch.name,
                            "target_id": frame_id,
                            **cluster_stat,
                        }
                    )

                scene_semantic.update(pred_semantic, gt_semantic)
                global_semantic.update(pred_semantic, gt_semantic)
                scene_framewise_iou.update(pred_semantic, gt_semantic)
                global_framewise_iou.update(pred_semantic, gt_semantic)

                frame_psnr = float(psnr[local_index])
                frame_ssim = float(ssim[local_index])
                frame_lpips = float(lpips[local_index])
                rgb_values["psnr"].append(frame_psnr)
                rgb_values["ssim"].append(frame_ssim)
                rgb_values["lpips"].append(frame_lpips)
                global_frame_rows.append(
                    {
                        "num_views": num_views,
                        "scene": scene_dir.name,
                        "batch": view_batch.name,
                        "target_id": frame_id,
                        "psnr": frame_psnr,
                        "ssim": frame_ssim,
                        "lpips": frame_lpips,
                        "mIoU_frame": frame_semantic["mIoU"],
                        "mAcc_frame": frame_semantic["mAcc"],
                        "pAcc_frame": frame_semantic["pAcc"],
                        "mIoU_frame_instance_smooth": (
                            smoothed_frame_semantic["mIoU"]
                            if smoothed_frame_semantic is not None
                            else None
                        ),
                        "mAcc_frame_instance_smooth": (
                            smoothed_frame_semantic["mAcc"]
                            if smoothed_frame_semantic is not None
                            else None
                        ),
                        "pAcc_frame_instance_smooth": (
                            smoothed_frame_semantic["pAcc"]
                            if smoothed_frame_semantic is not None
                            else None
                        ),
                        "instance_clusters": (
                            cluster_stat["clusters"]
                            if cluster_stat is not None
                            else None
                        ),
                        "instance_clustered_fraction": (
                            cluster_stat["clustered_fraction"]
                            if cluster_stat is not None
                            else None
                        ),
                        "instance_cluster_backend": (
                            cluster_stat["backend"]
                            if cluster_stat is not None
                            else None
                        ),
                    }
                )

                if (
                    args.save_images
                    and saved_images < args.save_image_limit
                ):
                    _save_prediction_images(
                        view_output_dir / scene_dir.name / "images",
                        frame_id,
                        target_images[target_index],
                        predicted_rgb[local_index],
                        gt_semantic,
                        pred_semantic,
                        predicted_semantic_smoothed=pred_semantic_smoothed,
                        instance_map=(
                            instance_maps[local_index]
                            if instance_maps is not None
                            else None
                        ),
                        instance_feature=(
                            output.insfeatures[0, local_index]
                            if output.insfeatures is not None
                            else None
                        ),
                        instance_alpha=(
                            rendered_instance_alpha[local_index]
                            if rendered_instance_alpha is not None
                            else None
                        ),
                        instance_alpha_threshold=args.instance_alpha_threshold,
                    )
                    saved_images += 1

            del (
                output,
                logits,
                predicted_rgb,
                predicted_semantic,
                rendered_instance_alpha,
                instance_maps,
                smoothed_logits,
                averaged_semantic,
                predicted_semantic_smoothed,
            )

        del gaussians, context_images, target_images
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "scene": scene_dir.name,
        "invalid_camera_frames_skipped": cache.invalid_camera_frame_ids,
        "num_batches": len(batches),
        "num_frames": len(rgb_values["psnr"]),
        "rgb": {
            metric: _safe_mean(values)
            for metric, values in rgb_values.items()
        },
        "semantic_global_confusion": scene_semantic.compute(),
        "semantic_uni3r_framewise": scene_framewise_iou.compute(),
        "semantic_instance_smoothed_global_confusion": (
            scene_smoothed_semantic.compute()
            if args.instance_semantic_smoothing
            else None
        ),
        "semantic_instance_smoothed_uni3r_framewise": (
            scene_smoothed_framewise_iou.compute()
            if args.instance_semantic_smoothing
            else None
        ),
        "instance_smoothing": {
            "enabled": bool(args.instance_semantic_smoothing),
            "frames": cluster_records,
        },
        "pose": pose_records,
        "time_sec": time.perf_counter() - scene_start,
    }


def evaluate_view_mode(
    model: AnySplat,
    scenes: list[Path],
    selected_sequences: dict[str, list[str]],
    label_mapper: LabelMapper,
    num_views: int,
    args: argparse.Namespace,
    device: torch.device,
    config_path: Path,
) -> dict[str, Any]:
    output_dir = args.output_path / f"{num_views}_views"
    output_dir.mkdir(parents=True, exist_ok=True)
    global_semantic = SemanticMetric()
    global_framewise_iou = FramewiseIoU()
    global_smoothed_semantic = SemanticMetric()
    global_smoothed_framewise_iou = FramewiseIoU()
    frame_rows: list[dict[str, Any]] = []
    scene_results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for scene_index, scene_dir in enumerate(scenes):
        print(
            f"\n[{scene_index + 1}/{len(scenes)}] "
            f"Evaluating {scene_dir.name} with {num_views} context views"
        )
        try:
            result = evaluate_scene(
                model,
                scene_dir,
                selected_sequences.get(scene_dir.name),
                label_mapper,
                num_views,
                output_dir,
                args,
                device,
                global_semantic,
                global_framewise_iou,
                global_smoothed_semantic,
                global_smoothed_framewise_iou,
                frame_rows,
            )
            scene_results.append(result)
            _write_json(
                output_dir / scene_dir.name / "metrics.json", result
            )
            print(
                f"{scene_dir.name}: "
                f"PSNR={_format_metric(result['rgb']['psnr'])}, "
                f"SSIM={_format_metric(result['rgb']['ssim'])}, "
                f"LPIPS={_format_metric(result['rgb']['lpips'])}, "
                "raw "
                f"mIoU={_format_metric(result['semantic_global_confusion']['mIoU'])}, "
                f"mAcc={_format_metric(result['semantic_global_confusion']['mAcc'])}"
            )
            if args.instance_semantic_smoothing:
                smoothed = result[
                    "semantic_instance_smoothed_global_confusion"
                ]
                print(
                    f"{scene_dir.name}: instance-smoothed "
                    f"mIoU={_format_metric(smoothed['mIoU'])}, "
                    f"mAcc={_format_metric(smoothed['mAcc'])}"
                )
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"Failed {scene_dir.name}: {message}")
            traceback.print_exc()
            errors.append({"scene": scene_dir.name, "error": message})
            if args.fail_fast:
                raise

        partial = _build_summary(
            args,
            config_path,
            num_views,
            scene_results,
            frame_rows,
            global_semantic,
            global_framewise_iou,
            global_smoothed_semantic,
            global_smoothed_framewise_iou,
            errors,
        )
        _write_json(output_dir / "metrics_summary.json", partial)
        _write_frame_csv(output_dir / "metrics_frames.csv", frame_rows)

    summary = _build_summary(
        args,
        config_path,
        num_views,
        scene_results,
        frame_rows,
        global_semantic,
        global_framewise_iou,
        global_smoothed_semantic,
        global_smoothed_framewise_iou,
        errors,
    )
    _write_json(output_dir / "metrics_summary.json", summary)
    _write_frame_csv(output_dir / "metrics_frames.csv", frame_rows)
    return summary


def _build_summary(
    args: argparse.Namespace,
    config_path: Path,
    num_views: int,
    scene_results: list[dict[str, Any]],
    frame_rows: list[dict[str, Any]],
    global_semantic: SemanticMetric,
    global_framewise_iou: FramewiseIoU,
    global_smoothed_semantic: SemanticMetric,
    global_smoothed_framewise_iou: FramewiseIoU,
    errors: list[dict[str, str]],
) -> dict[str, Any]:
    return {
        "protocol": {
            "num_context_views": num_views,
            "sampling": _sampling_description(num_views),
            "scene_set": _scene_set_name(args, num_views),
            "scene_exclusions": (
                sorted(UNI3R_MULTIVIEW_IGNORED_SCENES)
                if (
                    num_views in {4, 8, 16, 32}
                    and args.scene is None
                    and not args.all_scenes
                )
                else []
            ),
            "resolution": args.resolution,
            "pose_optimization": {
                "enabled": bool(args.pose_opt),
                "steps": args.pose_align_steps if args.pose_opt else 0,
                "implementation": "AnySplat test-time camera refinement",
                "reference": (
                    "src/model/model_wrapper.py:test_step_align and "
                    "src/eval_nvs_semantic_head.py:_anysplat_pose_loss"
                ),
                "parameterization": (
                    "6D rotation + 3D translation delta, right-multiplied to C2W"
                ),
                "loss": "target RGB MSE + pose_lpips_weight * LPIPS",
                "lpips_weight": args.pose_lpips_weight,
                "rotation_lr": args.rot_opt_lr,
                "translation_lr": args.trans_opt_lr,
            },
            "instance_semantic_smoothing": {
                "enabled": bool(args.instance_semantic_smoothing),
                "scope": "per target image",
                "source": "rendered instance features",
                "operation": "mean rendered semantic feature per HDBSCAN cluster",
                "backend": args.instance_cluster_backend,
                "cluster_selection_epsilon": args.instance_cluster_eps,
                "min_samples": args.instance_cluster_min_samples,
                "min_cluster_size": args.instance_cluster_min_size,
                "alpha_threshold": args.instance_alpha_threshold,
                "noise_policy": "retain raw per-pixel semantic feature",
            },
            "semantic_labels": SEMANTIC_LABELS,
            "semantic_palette": SEMANTIC_PALETTE_HEX,
            "ignore_id": IGNORE_ID,
            "semantic_prediction": {
                "mode": args.semantic_mode,
                "gaussian_head_output": (
                    "complete compact semantic feature"
                    if args.semantic_mode == "direct"
                    else "residual added to reduced LSeg base feature"
                ),
                "rendered_feature": (
                    "direct compact semantic feature"
                    if args.semantic_mode == "direct"
                    else "reduced LSeg base feature plus Gaussian residual"
                ),
                "class_decoder": "LSeg open-vocabulary decode_feature",
            },
            "semantic_metric_policy": {
                "mIoU": (
                    "mean over classes present in GT or prediction (union > 0)"
                ),
                "mAcc": "mean over classes with at least one GT pixel",
                "pAcc": "pixel accuracy over all non-ignore GT pixels",
                "gt_absent_prediction": (
                    "included in mIoU as a zero-IoU false-positive class"
                ),
                "uni3r_compatible": True,
            },
        },
        "checkpoint": str(args.checkpoint.absolute()),
        "config": str(config_path.absolute()),
        "num_scenes": len(scene_results),
        "num_frames": len(frame_rows),
        "global": {
            "rgb_frame_mean": {
                metric: _safe_mean(
                    row[metric] for row in frame_rows
                )
                for metric in ("psnr", "ssim", "lpips")
            },
            "semantic_global_confusion": global_semantic.compute(),
            "semantic_uni3r_framewise": global_framewise_iou.compute(),
            "semantic_instance_smoothed_global_confusion": (
                global_smoothed_semantic.compute()
                if args.instance_semantic_smoothing
                else None
            ),
            "semantic_instance_smoothed_uni3r_framewise": (
                global_smoothed_framewise_iou.compute()
                if args.instance_semantic_smoothing
                else None
            ),
        },
        "per_scene": scene_results,
        "errors": errors,
    }


def main() -> None:
    args = setup_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    if args.resolution <= 0:
        raise ValueError("resolution must be positive")
    if args.resolution % 14 != 0:
        raise ValueError(
            "resolution must be a multiple of AnySplat/VGGT patch size 14"
        )
    if args.pose_align_steps < 0:
        raise ValueError("pose_align_steps must be non-negative")
    if args.pose_lpips_weight < 0:
        raise ValueError("pose_lpips_weight must be non-negative")
    if args.pose_batch_size <= 0 or args.render_batch_size <= 0:
        raise ValueError("pose/render batch sizes must be positive")
    if any(num_views not in {2, 4, 8, 16, 32} for num_views in args.num_views):
        raise ValueError("num_views entries must be one of 2, 4, 8, 16, or 32")
    if args.instance_cluster_eps < 0:
        raise ValueError("instance_cluster_eps must be non-negative")
    if args.instance_cluster_min_samples <= 0:
        raise ValueError("instance_cluster_min_samples must be positive")
    if args.instance_cluster_min_size <= 1:
        raise ValueError("instance_cluster_min_size must be greater than one")
    if not 0.0 <= args.instance_alpha_threshold <= 1.0:
        raise ValueError("instance_alpha_threshold must be in [0, 1]")

    args.data_dir = args.data_dir.expanduser().resolve()
    selected_path = (
        args.selected_seqs_json.resolve()
        if args.selected_seqs_json is not None
        else args.data_dir / "selected_seqs_test.json"
    )
    label_map_path = (
        args.label_map_tsv.resolve()
        if args.label_map_tsv is not None
        else args.data_dir / "scannetv2-labels.combined.tsv"
    )
    if not args.data_dir.is_dir():
        raise FileNotFoundError(args.data_dir)
    if not label_map_path.is_file():
        raise FileNotFoundError(label_map_path)

    selected_sequences = load_selected_sequences(selected_path)
    scenes_by_num_views: dict[int, list[Path]] = {}
    for num_views in args.num_views:
        num_views = int(num_views)
        scenes = select_scenes(
            args.data_dir,
            selected_sequences,
            args.scene,
            args.all_scenes,
            args.max_scenes,
            num_views,
        )
        if not scenes:
            raise RuntimeError(
                f"No ScanNet scenes selected for {num_views}-view evaluation."
            )
        scenes_by_num_views[num_views] = scenes
        exclusions = (
            sorted(UNI3R_MULTIVIEW_IGNORED_SCENES)
            if (
                num_views in {4, 8, 16, 32}
                and args.scene is None
                and not args.all_scenes
            )
            else []
        )
        print(
            f"{num_views}-view scene protocol: "
            f"{_scene_set_name(args, num_views)}, scenes={len(scenes)}, "
            f"excluded={exclusions}"
        )

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    if args.model:
        directory = resolve_release_directory(args.model)
        args.checkpoint = directory / "model.safetensors"
        config_path = directory / "config.json"
        args.semantic_mode = _validate_semantic_config(OmegaConf.load(config_path).encoder_cfg, args.semantic_mode)
        print(f"Loading {args.model} on {device} from {directory}")
        model = AnySplat.from_release(str(directory)).to(device).requires_grad_(False)
    else:
        args.checkpoint = args.checkpoint.expanduser().absolute()
        config_path = _resolve_config_path(args.checkpoint, args.config).absolute()
        print(f"Loading model on {device} from {args.checkpoint}")
        model, cfg = load_model(args.checkpoint, config_path, device, expected_semantic_mode=args.semantic_mode)
        args.semantic_mode = _semantic_mode_from_config(cfg.model.encoder)
    if args.output_path is None:
        args.output_path = Path("outputs/nvs_semantic_head_eval") / args.semantic_mode
    args.output_path = args.output_path.expanduser().resolve()
    label_mapper = LabelMapper(label_map_path)
    args.output_path.mkdir(parents=True, exist_ok=True)
    _write_json(
        args.output_path / "semantic_palette.json",
        SEMANTIC_PALETTE_HEX,
    )

    all_summaries = {}
    for num_views in args.num_views:
        num_views = int(num_views)
        summary = evaluate_view_mode(
            model,
            scenes_by_num_views[num_views],
            selected_sequences,
            label_mapper,
            num_views,
            args,
            device,
            config_path,
        )
        all_summaries[str(num_views)] = summary
        global_result = summary["global"]
        print(
            f"\n{num_views}-view final: "
            f"RGB={global_result['rgb_frame_mean']}, "
            f"semantic={global_result['semantic_global_confusion']}"
        )
        if args.instance_semantic_smoothing:
            print(
                f"{num_views}-view instance-smoothed semantic="
                f"{global_result['semantic_instance_smoothed_global_confusion']}"
            )
    _write_json(args.output_path / "all_view_metrics_summary.json", all_summaries)


if __name__ == "__main__":
    main()
