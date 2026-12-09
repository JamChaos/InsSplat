import copy

# VGGT parts
import os
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Literal, Optional

import torch
import torch.nn.functional as F
import torchvision
from einops import rearrange
from huggingface_hub import PyTorchModelHubMixin
from jaxtyping import Float
from src.dataset.shims.bounds_shim import apply_bounds_shim
from src.dataset.shims.normalize_shim import apply_normalize_shim
from src.dataset.shims.patch_shim import apply_patch_shim
from src.dataset.types import BatchedExample, DataShim
from src.geometry.projection import sample_image_grid

from src.model.encoder.heads.vggt_dpt_gs_head import VGGT_DPT_GS_Head
from src.model.encoder.heads.semantic_feature_head import (
    LSegTeacherSpec,
    Uni3RSemanticFeatureHead,
)
from src.model.encoder.vggt.utils.geometry import (
    batchify_unproject_depth_map_to_point_map,
    unproject_depth_map_to_point_map
)
from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.utils.geometry import get_rel_pos  # used for model hub
from torch import nn, Tensor
from torch_scatter import scatter_add, scatter_max

from ..types import Gaussians
from .backbone import Backbone, BackboneCfg, get_backbone

from .backbone.croco.misc import transpose_to_landscape
from .common.gaussian_adapter import (
    GaussianAdapter,
    GaussianAdapterCfg,
    UnifiedGaussianAdapter,
)
from .encoder import Encoder, EncoderOutput
from .heads import head_factory
from .visualization.encoder_visualizer_epipolar_cfg import EncoderVisualizerEpipolarCfg

root_path = os.path.abspath(".")
sys.path.append(root_path)
from src.model.encoder.heads.head_modules import TransformerBlockSelfAttn
from src.model.encoder.vggt.heads.dpt_head import DPTHead
from src.model.encoder.vggt.layers.mlp import Mlp
from src.model.encoder.vggt.models.vggt import VGGT, IGGT
from src.model.encoder.vggt.heads.part_head import PartHead
from src.model.encoder.vggt.heads.adaptor import SamProjector


inf = float("inf")


@dataclass
class OpacityMappingCfg:
    initial: float
    final: float
    warm_up: int


@dataclass
class GSHeadParams:
    dec_depth: int = 23
    patch_size: tuple[int, int] = (14, 14)
    enc_embed_dim: int = 2048
    dec_embed_dim: int = 2048
    feature_dim: int = 256
    depth_mode = ("exp", -inf, inf)
    conf_mode = True


@dataclass
class EncoderAnySplatCfg:
    name: Literal["anysplat"]
    anchor_feat_dim: int
    voxel_size: float
    n_offsets: int
    d_feature: int
    add_view: bool
    num_monocular_samples: int
    backbone: BackboneCfg
    visualizer: EncoderVisualizerEpipolarCfg
    gaussian_adapter: GaussianAdapterCfg
    apply_bounds_shim: bool
    opacity_mapping: OpacityMappingCfg
    gaussians_per_pixel: int
    num_surfaces: int
    gs_params_head_type: str
    input_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    input_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    pretrained_weights: str = ""
    # Complete inference exports already contain the IGGT backbone weights.
    iggt_init_checkpoint: Optional[str] = "/code/IGGT_official/iggt/checkpoint/iggt_checkpoint.pth"
    pose_free: bool = True
    pred_pose: bool = True
    gt_pose_to_pts: bool = False
    gs_prune: bool = False
    opacity_threshold: float = 0.001
    gs_keep_ratio: float = 1.0
    pred_head_type: Literal["depth", "point"] = "point"
    freeze_backbone: bool = False
    freeze_head_type: Literal["depth", "point", "feature"] = "feature"
    freeze_module: Literal[
        "all",
        "global",
        "frame",
        "patch_embed",
        "patch_embed+frame",
        "patch_embed+global",
        "global+frame",
        "None",
    ] = "None"
    distill: bool = False
    render_conf: bool = False
    opacity_conf: bool = False
    conf_threshold: float = 0.1
    instance_feature_dim: int = 8
    intermediate_layer_idx: Optional[List[int]] = None
    voxelize: bool = False
    # --- dense open-vocabulary semantic branch (Uni3R-style) ---
    use_semantic_head: bool = False
    semantic_dim: int = 64
    semantic_teacher_dim: int = 512
    semantic_teacher_checkpoint: str = ""
    semantic_teacher_class_path: str = "uni3r.lseg.LSegFeatureExtractor"
    semantic_teacher_python_paths: List[str] = field(
        default_factory=lambda: ["/code/Uni3R"]
    )
    semantic_teacher_chunk_size: int = 2
    semantic_teacher_input_size_multiple: int = 32
    # lseg_base keeps the legacy reduced-LSeg path (optionally with a
    # Gaussian residual). direct predicts the complete compact semantic
    # feature from the Gaussian DPT head; LSeg is then teacher-only.
    semantic_prediction_mode: Literal["lseg_base", "direct"] = "lseg_base"
    semantic_use_gaussian_residual: bool = False
    # --- shared panoptic boundary score and task-specific render controls ---
    use_boundary_gate: bool = False
    boundary_score_mode: Literal["learned", "feature_cosine"] = "learned"
    boundary_hidden_dim: int = 32
    boundary_feature_threshold: float = 0.15
    boundary_feature_temperature: float = 0.05
    boundary_feature_width: int = 2
    boundary_use_feature_gate: bool = False
    boundary_gate_min: float = 0.05
    boundary_instance_power: float = 2.0
    boundary_semantic_power: float = 1.0
    boundary_use_scale_gate: bool = False
    boundary_scale_rgb_min: float = 0.90
    boundary_scale_instance_min: float = 0.50
    boundary_scale_semantic_min: float = 0.70
    boundary_scale_rgb_max: float = 1.00
    boundary_scale_instance_max: float = 1.25
    boundary_scale_semantic_max: float = 1.15
    boundary_scale_rgb_power: float = 1.0
    boundary_scale_instance_power: float = 2.0
    boundary_scale_semantic_power: float = 1.0


def rearrange_head(feat, patch_size, H, W):
    B = feat.shape[0]
    feat = feat.transpose(-1, -2).view(B, -1, H // patch_size, W // patch_size)
    feat = F.pixel_shuffle(feat, patch_size)  # B,D,H,W
    feat = rearrange(feat, "b d h w -> b (h w) d")
    return feat


class EncoderAnySplat(Encoder[EncoderAnySplatCfg]):
    backbone: nn.Module
    gaussian_adapter: GaussianAdapter

    def __init__(self, cfg: EncoderAnySplatCfg) -> None:
        super().__init__(cfg)
        model_full = IGGT()
        if cfg.iggt_init_checkpoint is not None:
            state_dict = torch.load(cfg.iggt_init_checkpoint, map_location="cpu")
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
            state_dict = self.align_and_update_state_dicts(model_full.state_dict(), state_dict)
            model_full.load_state_dict(state_dict, strict=False)
        # model_full = VGGT().from_pretrained("facebook/VGGT-1B")

        self.aggregator = model_full.aggregator.to(torch.bfloat16)
        self.freeze_backbone = cfg.freeze_backbone  #false
        self.distill = cfg.distill  #true
        self.pred_pose = cfg.pred_pose  #true

        self.camera_head = model_full.camera_head
        self.part_adaptor = model_full.part_adaptor
        self.part_head = model_full.part_head
        if self.cfg.pred_head_type == "depth":
            self.depth_head = model_full.depth_head  #this
        else:
            self.point_head = model_full.point_head  # We need the point head, so we also need point outputs
            self.depth_head = model_full.depth_head

        self.pose_free = cfg.pose_free #true
        if self.pose_free:
            self.gaussian_adapter = UnifiedGaussianAdapter(cfg.gaussian_adapter)
        else:
            self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)
        self.raw_gs_dim = 1 + self.gaussian_adapter.d_in 
        self.voxel_size = cfg.voxel_size
        self.gs_params_head_type = cfg.gs_params_head_type
        if cfg.semantic_prediction_mode not in {"lseg_base", "direct"}:
            raise ValueError(
                "semantic_prediction_mode must be 'lseg_base' or 'direct'."
            )
        if (
            cfg.semantic_prediction_mode == "direct"
            and cfg.semantic_use_gaussian_residual
        ):
            raise ValueError(
                "Direct semantic prediction cannot use the legacy LSeg "
                "Gaussian residual."
            )
        self.semantic_prediction_mode = cfg.semantic_prediction_mode
        # fake backbone for head parameters
        head_params = GSHeadParams()
        self.gaussian_param_head = VGGT_DPT_GS_Head(
            dim_in=2048,
            patch_size=head_params.patch_size,
            output_dim=self.raw_gs_dim + 1, #1 for gaussian confidence; 1 for instance feature confidence
            semantic_residual_dim=(
                cfg.semantic_dim
                if (
                    cfg.use_semantic_head
                    and cfg.semantic_prediction_mode == "lseg_base"
                    and cfg.semantic_use_gaussian_residual
                )
                else 0
            ),
            semantic_feature_dim=(
                cfg.semantic_dim
                if (
                    cfg.use_semantic_head
                    and cfg.semantic_prediction_mode == "direct"
                )
                else 0
            ),
            activation="norm_exp",
            conf_activation="expp1",
            features=head_params.feature_dim,
        )

        self.use_semantic_head = cfg.use_semantic_head
        if self.use_semantic_head:
            for python_path in cfg.semantic_teacher_python_paths:
                if python_path and python_path not in sys.path:
                    sys.path.insert(0, python_path)
            teacher_spec = LSegTeacherSpec(
                checkpoint_path=cfg.semantic_teacher_checkpoint,
                class_path=cfg.semantic_teacher_class_path,
            )
            self.semantic_feature_head = Uni3RSemanticFeatureHead.from_lseg_spec(
                spec=teacher_spec,
                teacher_dim=cfg.semantic_teacher_dim,
                semantic_dim=cfg.semantic_dim,
                # LSeg was trained with mean/std 0.5, i.e. [0,1] -> [-1,1].
                teacher_preprocess=self._preprocess_lseg_images,
                teacher_input_size_multiple=(
                    cfg.semantic_teacher_input_size_multiple
                ),
            )

        self.use_boundary_gate = cfg.use_boundary_gate
        self.boundary_head = None
        if self.use_boundary_gate:
            if cfg.boundary_score_mode not in {"learned", "feature_cosine"}:
                raise ValueError(
                    "boundary_score_mode must be 'learned' or 'feature_cosine'."
                )
            if cfg.boundary_score_mode == "learned" and cfg.boundary_hidden_dim <= 0:
                raise ValueError("boundary_hidden_dim must be positive.")
            if cfg.boundary_score_mode == "feature_cosine":
                if not 0.0 <= cfg.boundary_feature_threshold <= 1.0:
                    raise ValueError(
                        "boundary_feature_threshold must be in [0, 1]."
                    )
                if cfg.boundary_feature_temperature <= 0.0:
                    raise ValueError(
                        "boundary_feature_temperature must be positive."
                    )
                if cfg.boundary_feature_width < 0:
                    raise ValueError("boundary_feature_width must be non-negative.")
            if cfg.boundary_use_feature_gate:
                if not 0.0 < cfg.boundary_gate_min <= 1.0:
                    raise ValueError("boundary_gate_min must be in (0, 1].")
                if (
                    cfg.boundary_instance_power < 0
                    or cfg.boundary_semantic_power < 0
                ):
                    raise ValueError("boundary gate powers must be non-negative.")
            if cfg.boundary_use_scale_gate:
                scale_mins = {
                    "rgb": cfg.boundary_scale_rgb_min,
                    "instance": cfg.boundary_scale_instance_min,
                    "semantic": cfg.boundary_scale_semantic_min,
                }
                for name, value in scale_mins.items():
                    if value <= 0.0:
                        raise ValueError(
                            f"boundary_scale_{name}_min must be positive."
                        )
                scale_maxs = {
                    "rgb": cfg.boundary_scale_rgb_max,
                    "instance": cfg.boundary_scale_instance_max,
                    "semantic": cfg.boundary_scale_semantic_max,
                }
                for name, value in scale_maxs.items():
                    if value < scale_mins[name]:
                        raise ValueError(
                            f"boundary_scale_{name}_max must be greater than "
                            "or equal to its minimum."
                        )
                scale_powers = {
                    "rgb": cfg.boundary_scale_rgb_power,
                    "instance": cfg.boundary_scale_instance_power,
                    "semantic": cfg.boundary_scale_semantic_power,
                }
                for name, value in scale_powers.items():
                    if value < 0:
                        raise ValueError(
                            f"boundary_scale_{name}_power must be non-negative."
                        )
            if cfg.boundary_score_mode == "learned":
                self.boundary_head = nn.Sequential(
                    nn.Conv2d(
                        cfg.instance_feature_dim,
                        cfg.boundary_hidden_dim,
                        3,
                        padding=1,
                    ),
                    nn.GELU(),
                    nn.Conv2d(cfg.boundary_hidden_dim, 1, 1),
                )
                # Start with b ~= 0 so scale responses begin near their configured
                # interior maxima and only shrink once boundary evidence is learned.
                nn.init.zeros_(self.boundary_head[-1].weight)
                nn.init.constant_(self.boundary_head[-1].bias, -4.0)

        if self.distill:
            self.distill_aggregator = copy.deepcopy(self.aggregator)
            self.distill_camera_head = copy.deepcopy(self.camera_head)
            self.distill_depth_head = copy.deepcopy(self.depth_head)
            self.distill_point_head = copy.deepcopy(self.point_head)
            self.distill_part_adaptor = copy.deepcopy(self.part_adaptor)
            self.distill_part_head = copy.deepcopy(self.part_head)

            for module in [
                self.distill_aggregator,
                self.distill_camera_head,
                self.distill_depth_head,
                self.distill_point_head,
                self.distill_part_adaptor,               
                self.distill_part_head,
            ]:
                for param in module.parameters():
                    param.requires_grad = False  # teacher frozen
                    param.data = param.data.cpu()
                    
        if self.freeze_backbone:
            # Freeze backbone components
            if self.cfg.freeze_head_type == "depth":
                for module in [self.aggregator, self.camera_head, self.depth_head]: #, self.part_head, self.part_adaptor
                    for param in module.parameters():
                        param.requires_grad = False
            elif self.cfg.freeze_head_type == "point":
                for module in [self.aggregator, self.camera_head, self.point_head, self.depth_head, self.part_head, self.part_adaptor]: #, 
                    for param in module.parameters():
                        param.requires_grad = False
            else:
                for module in [self.depth_head, self.gaussian_param_head]: #, self.aggregator, self.camera_head, self.point_head,
                    for param in module.parameters():
                        param.requires_grad = False
        else:
            # aggregator freeze
            freeze_module = self.cfg.freeze_module #'patch_embed'
            if freeze_module == "None":
                pass

            elif freeze_module == "all":
                for param in self.aggregator.parameters():
                    param.requires_grad = False

            else:
                module_pairs = {
                    "patch_embed+frame": ["patch_embed", "frame"],
                    "patch_embed+global": ["patch_embed", "global"],
                    "global+frame": ["global", "frame"],
                }

                if freeze_module in module_pairs:
                    for name, param in self.aggregator.named_parameters():
                        if any(m in name for m in module_pairs[freeze_module]):
                            param.requires_grad = False
                else:
                    for name, param in self.named_parameters():
                        param.requires_grad = (
                            freeze_module not in name and "distill" not in name
                        ) #donnot train dino

    @staticmethod
    def _preprocess_lseg_images(images: torch.Tensor) -> torch.Tensor:
        """Convert AnySplat [0,1] RGB to LSeg's training range [-1,1]."""
        return images.float().mul(2.0).sub(1.0)

    @staticmethod
    def _feature_cosine_boundary_scores(
        student_part_feat: torch.Tensor,
        threshold: float,
        temperature: float,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Derive a parameter-free boundary score from local 8D feature jumps."""
        if student_part_feat.ndim != 5:
            raise ValueError(
                "student_part_feat must have shape (B, V, C, H, W)."
            )

        with torch.no_grad():
            feature = F.normalize(
                student_part_feat.detach().float(),
                p=2,
                dim=2,
                eps=1e-6,
            )
            b, v, _, h, w = feature.shape
            distance = feature.new_zeros((b, v, 1, h, w))

            if w > 1:
                horizontal = 1.0 - (
                    feature[..., 1:] * feature[..., :-1]
                ).sum(dim=2, keepdim=True)
                horizontal = horizontal.clamp(0.0, 1.0)
                distance[..., 1:] = torch.maximum(
                    distance[..., 1:], horizontal
                )
                distance[..., :-1] = torch.maximum(
                    distance[..., :-1], horizontal
                )

            if h > 1:
                vertical = 1.0 - (
                    feature[..., 1:, :] * feature[..., :-1, :]
                ).sum(dim=2, keepdim=True)
                vertical = vertical.clamp(0.0, 1.0)
                distance[..., 1:, :] = torch.maximum(
                    distance[..., 1:, :], vertical
                )
                distance[..., :-1, :] = torch.maximum(
                    distance[..., :-1, :], vertical
                )

            if width > 0:
                distance = F.max_pool2d(
                    distance.reshape(b * v, 1, h, w),
                    kernel_size=2 * width + 1,
                    stride=1,
                    padding=width,
                ).view(b, v, 1, h, w)

            score = torch.sigmoid((distance - threshold) / temperature)
            return score, distance

    def train(self, mode: bool = True):
        """Keep every fully-frozen teacher/backbone module deterministic."""
        super().train(mode)
        if self.distill:
            for module in [
                self.distill_aggregator,
                self.distill_camera_head,
                self.distill_depth_head,
                self.distill_point_head,
                self.distill_part_adaptor,
                self.distill_part_head,
            ]:
                module.eval()
        if self.use_semantic_head:
            # The trainable adapters follow mode; the wrapped LSeg teacher
            # restores eval() internally after recursive train(mode).
            self.semantic_feature_head.train(mode)
        for module in [
            self.aggregator,
            self.camera_head,
            self.depth_head,
            getattr(self, "point_head", None),
            self.part_adaptor,
            self.part_head,
            self.gaussian_param_head,
        ]:
            if module is not None and not any(p.requires_grad for p in module.parameters()):
                module.eval()
        return self


    def map_pdf_to_opacity(
        self,
        pdf: Float[Tensor, " *batch"],
        global_step: int,
    ) -> Float[Tensor, " *batch"]:
        # https://www.desmos.com/calculator/opvwti3ba9

        # Figure out the exponent.
        cfg = self.cfg.opacity_mapping
        x = cfg.initial + min(global_step / cfg.warm_up, 1) * (cfg.final - cfg.initial)
        exponent = 2**x

        # Map the probability density to an opacity.
        return 0.5 * (1 - (1 - pdf) ** exponent + pdf ** (1 / exponent))

    def normalize_pts3d(self, pts3ds, valid_masks, original_extrinsics=None):
        # normalize pts_all
        B = pts3ds.shape[0]
        pts3d_norms = []
        scale_factors = []
        for bs in range(B):
            pts3d, valid_mask = pts3ds[bs], valid_masks[bs]
            if original_extrinsics is not None:
                camera_c2w = original_extrinsics[bs]
                first_camera_w2c = (
                    camera_c2w[0].inverse().unsqueeze(0).repeat(pts3d.shape[0], 1, 1)
                )

                pts3d_homo = torch.cat(
                    [pts3d, torch.ones_like(pts3d[:, :, :, :1])], dim=-1
                )
                transformed_pts3d = torch.bmm(
                    first_camera_w2c, pts3d_homo.flatten(1, 2).transpose(1, 2)
                ).transpose(1, 2)[..., :3]
                scene_scale = torch.norm(
                    transformed_pts3d.flatten(0, 1)[valid_mask.flatten(0, 2).bool()],
                    dim=-1,
                ).mean()
            else:
                transformed_pts3d = pts3d[valid_mask]
                dis = transformed_pts3d.norm(dim=-1)
                scene_scale = dis.mean().clip(min=1e-8)
            # pts3d_norm[bs] = pts3d[bs] / scene_scale
            pts3d_norms.append(pts3d / scene_scale)
            scale_factors.append(scene_scale)
        return torch.stack(pts3d_norms, dim=0), torch.stack(scale_factors, dim=0)

    def align_pts_all_with_pts3d(
        self, pts_all, pts3d, valid_mask, original_extrinsics=None
    ):
        # align pts_all with pts3d
        B = pts_all.shape[0]

        # follow vggt's normalization implementation
        pts3d_norm, scale_factor = self.normalize_pts3d(
            pts3d, valid_mask, original_extrinsics
        )  # check if this is correct
        pts_all = pts_all * scale_factor.view(B, 1, 1, 1, 1)

        return pts_all

    def pad_tensor_list(self, tensor_list, pad_shape, value=0.0):
        padded = []
        for t in tensor_list:
            pad_len = pad_shape[0] - t.shape[0]
            if pad_len > 0:
                padding = torch.full(
                    (pad_len, *t.shape[1:]), value, device=t.device, dtype=t.dtype
                )
                t = torch.cat([t, padding], dim=0)
            padded.append(t)
        return torch.stack(padded)

    def voxelizaton_with_fusion(
        self,
        img_feat,
        pts3d,
        voxel_size,
        ins_feats=None,
        sem_feats=None,
        boundary_scores=None,
        conf=None,
    ):
        # img_feat: B*V, C, H, W
        # pts3d: B*V, 3, H, W
        V, C, H, W = img_feat.shape
        pts3d_flatten = pts3d.permute(0, 2, 3, 1).flatten(0, 2) # v 3 h w-> v h w 3-> (B*V*H*W) 3

        voxel_indices = (pts3d_flatten / voxel_size).round().int()  # [B*V*N, 3]
        unique_voxels, inverse_indices, counts = torch.unique(
            voxel_indices, dim=0, return_inverse=True, return_counts=True
        )

        # Flatten confidence scores and features
        conf_flat = conf.flatten()  # [B*V*N]
        anchor_feats_flat = img_feat.permute(0, 2, 3, 1).flatten(0, 2)  # [B*V*N, ...]

        # Compute softmax weights per voxel
        conf_voxel_max, _ = scatter_max(conf_flat, inverse_indices, dim=0)
        conf_exp = torch.exp(conf_flat - conf_voxel_max[inverse_indices]) # Subtract the maximum first to avoid overflow
        voxel_weights = scatter_add(
            conf_exp, inverse_indices, dim=0
        )  # [num_unique_voxels]
        weights = (conf_exp / (voxel_weights[inverse_indices] + 1e-6)).unsqueeze(
            -1
        )  # [B*V*N, 1]

        # Compute weighted average of positions and features
        weighted_pts = pts3d_flatten * weights
        weighted_feats = anchor_feats_flat.squeeze(1) * weights
        
        # Apply the weights before aggregation
        # Aggregate per voxel
        voxel_pts = scatter_add(
            weighted_pts, inverse_indices, dim=0
        )  # [num_unique_voxels, 3]
        voxel_feats = scatter_add(
            weighted_feats, inverse_indices, dim=0
        )  # [num_unique_voxels, feat_dim]
        voxel_ins_feats = None
        if ins_feats is not None:
            ins_feats_flat = ins_feats.permute(0, 2, 3, 1).flatten(0, 2)
            ins_feats_flat = F.normalize(ins_feats_flat,p=2,dim=-1)
            weighted_ins_feats = ins_feats_flat * weights
            voxel_ins_feats = scatter_add(
                weighted_ins_feats, inverse_indices, dim=0
            )  # [num_unique_voxels, d_insfeat]
            voxel_ins_feats = F.normalize(voxel_ins_feats,p=2,dim=-1)
        voxel_sem_feats = None
        if sem_feats is not None:
            sem_feats_flat = sem_feats.permute(0, 2, 3, 1).flatten(0, 2)
            voxel_sem_feats = scatter_add(
                sem_feats_flat * weights, inverse_indices, dim=0
            )

        voxel_boundary_scores = None
        if boundary_scores is not None:
            boundary_flat = boundary_scores.permute(0, 2, 3, 1).flatten(0, 2)
            voxel_boundary_scores = scatter_add(
                boundary_flat * weights, inverse_indices, dim=0
            ).clamp(0.0, 1.0)

        return (
            voxel_pts,
            voxel_feats,
            voxel_ins_feats,
            voxel_sem_feats,
            voxel_boundary_scores,
        )

    def forward(
        self,
        image: torch.Tensor,
        global_step: int = 0,
        visualization_dump: Optional[dict] = None,
    ) -> Gaussians:
        device = image.device
        b, v, _, h, w = image.shape
        distill_infos = {}
        if self.distill:
            distill_image = image.clone().detach()
            for module in [
                self.distill_aggregator,
                self.distill_camera_head,
                self.distill_depth_head,
                self.distill_point_head,
                self.distill_part_adaptor,
                self.distill_part_head,
            ]:
                for param in module.parameters():
                    param.data = param.data.to(device, non_blocking=True)

            with torch.no_grad():
                # Process with bfloat16 precision
                with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                    distill_aggregated_tokens_list, distill_patch_start_idx = (
                        self.distill_aggregator(
                            distill_image.to(torch.bfloat16),
                            intermediate_layer_idx=self.cfg.intermediate_layer_idx,
                        )
                    )

                # Process with default precision
                with torch.amp.autocast("cuda", enabled=False):
                    # Get camera pose information
                    distill_pred_pose_enc_list = self.distill_camera_head(
                        distill_aggregated_tokens_list
                    )
                    last_distill_pred_pose_enc = distill_pred_pose_enc_list[-1]
                    distill_extrinsic, distill_intrinsic = pose_encoding_to_extri_intri(
                        last_distill_pred_pose_enc, image.shape[-2:]
                    )

                    # Get depth information
                    distill_depth_map, distill_depth_conf = self.distill_depth_head(
                        distill_aggregated_tokens_list,
                        images=distill_image,
                        patch_start_idx=distill_patch_start_idx,
                    )

                    # Get point cloud information
                    distill_pts3d, distill_pts_conf, distill_point_feat = self.distill_point_head(
                        distill_aggregated_tokens_list,
                        images=distill_image,
                        patch_start_idx=distill_patch_start_idx,
                    )

                    distill_part_output, distill_pos = self.distill_part_adaptor(
                        distill_aggregated_tokens_list,
                        images=distill_image,
                        patch_start_idx=distill_patch_start_idx,
                    )

                    distill_part_feat = self.distill_part_head(
                        list(distill_part_output.values()),
                        point_feature=distill_point_feat,
                        images=distill_image,
                        patch_start_idx=distill_patch_start_idx,
                    )

                    # # Convert depth to 3D points
                    distill_pts_all = batchify_unproject_depth_map_to_point_map(
                        distill_depth_map, distill_extrinsic, distill_intrinsic
                    )
                # Store results
                distill_infos["pred_pose_enc_list"] = distill_pred_pose_enc_list
                distill_infos["pts_all"] = distill_pts_all
                distill_infos["depth_map"] = distill_depth_map
                distill_infos["part_feat_teacher"] = distill_part_feat
                distill_infos["pts3d_teacher"] = distill_pts3d

                conf_threshold = torch.quantile(
                    distill_depth_conf.flatten(2, 3), 0.3, dim=-1, keepdim=True
                )  # Get threshold for each view
                conf_mask = distill_depth_conf > conf_threshold.unsqueeze(-1)
                distill_infos["conf_mask"] = conf_mask

                for module in [
                    self.distill_aggregator,
                    self.distill_camera_head,
                    self.distill_depth_head,
                    self.distill_point_head,
                    self.distill_part_adaptor,
                    self.distill_part_head,
                ]:
                    for param in module.parameters():
                        param.data = param.data.cpu()
                # Clean up to save memory
                del distill_aggregated_tokens_list, distill_patch_start_idx
                del distill_pred_pose_enc_list, last_distill_pred_pose_enc
                del distill_extrinsic, distill_intrinsic
                del distill_pts3d, distill_pts_conf, distill_point_feat
                del distill_part_output, distill_pos, distill_part_feat
                del distill_depth_map, distill_depth_conf
                torch.cuda.empty_cache()
        # with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            aggregated_tokens_list, patch_start_idx = self.aggregator(
                image.to(torch.bfloat16),
                intermediate_layer_idx=self.cfg.intermediate_layer_idx,
            )

        with torch.amp.autocast("cuda", enabled=False):
            pred_pose_enc_list = self.camera_head(aggregated_tokens_list)
            last_pred_pose_enc = pred_pose_enc_list[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(
                last_pred_pose_enc, image.shape[-2:]
            )  # only for debug

            point_feat = None
            if self.cfg.pred_head_type == "point":
                pts_all_fake, pts_conf, point_feat = self.point_head(
                    aggregated_tokens_list,
                    images=image,
                    patch_start_idx=patch_start_idx,
                )
                depth_map, depth_conf = self.depth_head(
                    aggregated_tokens_list,
                    images=image,
                    patch_start_idx=patch_start_idx,
                )
            elif self.cfg.pred_head_type == "depth":
                depth_map, depth_conf = self.depth_head(
                    aggregated_tokens_list,
                    images=image,
                    patch_start_idx=patch_start_idx,
                )
            else:
                raise ValueError(f"Invalid pred_head_type: {self.cfg.pred_head_type}")
            
            student_part_output, _ = self.part_adaptor(
                aggregated_tokens_list,
                images=image,
                patch_start_idx=patch_start_idx,
            )

            # student part features (for distillation loss)
            student_part_feat = self.part_head(
                list(student_part_output.values()),
                point_feature=point_feat,
                images=image,
                patch_start_idx=patch_start_idx,
            ) # b v 8 h w
            if student_part_feat.shape[2] != self.cfg.instance_feature_dim:
                raise ValueError(
                    f"PartHead produced {student_part_feat.shape[2]} channels, "
                    f"expected instance_feature_dim={self.cfg.instance_feature_dim}."
                )
            # Expose the pixel-aligned, pre-render instance embedding for
            # detached cross-head guidance (for example, boundary-aware RGB).
            # Keeping the detached view prevents auxiliary RGB gradients from
            # reshaping the instance representation.
            distill_infos["student_part_feat"] = student_part_feat.detach()
            semantic_pixel_features = None
            semantic_teacher_features = None
            if self.use_semantic_head:
                if self.semantic_prediction_mode == "direct":
                    semantic_teacher_features = (
                        self.semantic_feature_head.extract_teacher_features(
                            image.float(),
                            view_chunk_size=self.cfg.semantic_teacher_chunk_size,
                        )
                    )
                else:
                    semantic_pixel_features, semantic_teacher_features = (
                        self.semantic_feature_head(
                            images=image.float(),
                            target_size=(h, w),
                            view_chunk_size=self.cfg.semantic_teacher_chunk_size,
                        )
                    )
                # The target is frozen and only needed by the 2D distillation
                # loss, so keep it in fp16 to limit 12-view memory pressure.
                distill_infos["semantic_teacher_features"] = (
                    semantic_teacher_features.detach().to(dtype=torch.float16)
                )

            boundary_logits = None
            boundary_scores = None
            if self.use_boundary_gate:
                if self.cfg.boundary_score_mode == "learned":
                    # The learned branch consumes the instance embedding, but its
                    # BCE must not reshape the 8D instance representation.
                    flat_part = student_part_feat.detach().flatten(0, 1).float()
                    boundary_logits = self.boundary_head(flat_part).view(
                        b, v, 1, h, w
                    )
                    boundary_scores = boundary_logits.sigmoid()
                    distill_infos["boundary_logits"] = boundary_logits
                else:
                    boundary_scores, boundary_distance = (
                        self._feature_cosine_boundary_scores(
                            student_part_feat,
                            threshold=self.cfg.boundary_feature_threshold,
                            temperature=self.cfg.boundary_feature_temperature,
                            width=self.cfg.boundary_feature_width,
                        )
                    )
                    distill_infos["boundary_feature_distance_mean"] = (
                        boundary_distance.mean()
                    )
                distill_infos["boundary_scores"] = boundary_scores


            if self.cfg.render_conf:
                conf_valid = torch.quantile(
                    depth_conf.flatten(0, 1), self.cfg.conf_threshold
                )
                conf_valid_mask = depth_conf > conf_valid
            else:
                conf_valid_mask = torch.ones_like(depth_conf, dtype=torch.bool)

        # dpt style gs_head input format
        out = self.gaussian_param_head(
            aggregated_tokens_list,
            image,
            patch_start_idx=patch_start_idx,
            image_size=(h, w),
        )

        del aggregated_tokens_list, patch_start_idx, pts_conf, student_part_output
        torch.cuda.empty_cache()

        anchor_feats = out[:, :, :self.raw_gs_dim]
        conf = out[:, :, self.raw_gs_dim]
        semantic_gaussian_residual = None
        semantic_gaussian_feature = None
        if self.use_semantic_head and self.semantic_prediction_mode == "direct":
            semantic_gaussian_feature = out[:, :, self.raw_gs_dim + 1:]
            if semantic_gaussian_feature.shape[2] != self.cfg.semantic_dim:
                raise ValueError(
                    "Gaussian semantic feature has "
                    f"{semantic_gaussian_feature.shape[2]} channels, expected "
                    f"semantic_dim={self.cfg.semantic_dim}."
                )
            semantic_pixel_features = semantic_gaussian_feature.float()
            distill_infos["semantic_gaussian_feature_rms"] = (
                semantic_pixel_features.detach().square().mean().sqrt()
            )
        elif self.use_semantic_head and self.cfg.semantic_use_gaussian_residual:
            semantic_gaussian_residual = out[:, :, self.raw_gs_dim + 1:]
            if semantic_gaussian_residual.shape[2] != self.cfg.semantic_dim:
                raise ValueError(
                    "Gaussian semantic residual has "
                    f"{semantic_gaussian_residual.shape[2]} channels, expected "
                    f"semantic_dim={self.cfg.semantic_dim}."
            )
            semantic_gaussian_residual = semantic_gaussian_residual.float()
            semantic_lseg_base = semantic_pixel_features
            semantic_pixel_features = (
                semantic_lseg_base + semantic_gaussian_residual
            )
            distill_infos["semantic_gaussian_residual_rms"] = (
                semantic_gaussian_residual.detach().square().mean().sqrt()
            )
            distill_infos["semantic_lseg_base_rms"] = (
                semantic_lseg_base.detach().square().mean().sqrt()
            )
        part_feat = student_part_feat
        
        pts_all = batchify_unproject_depth_map_to_point_map(
                    depth_map, extrinsic, intrinsic
                )
        pts_flat = pts_all.flatten(2, 3)
        scene_scale = pts_flat.norm(dim=-1).mean().clip(min=1e-8)
        
        neural_feats_list, neural_pts_list = [], []
        neural_ins_feats_list = []
        neural_sem_feats_list = []
        neural_boundary_scores_list = []
        if self.cfg.voxelize:
            for b_i in range(b):
                (
                    neural_pts,
                    neural_feats,
                    neural_ins_feats,
                    neural_sem_feats,
                    neural_boundary_scores,
                ) = self.voxelizaton_with_fusion(
                    anchor_feats[b_i],
                    pts_all[b_i].permute(0, 3, 1, 2).contiguous(),
                    self.voxel_size,
                    conf=conf[b_i],
                    ins_feats=part_feat[b_i],
                    sem_feats=(
                        semantic_pixel_features[b_i]
                        if semantic_pixel_features is not None
                        else None
                    ),
                    boundary_scores=(
                        boundary_scores[b_i] if boundary_scores is not None else None
                    ),
                )
                neural_feats_list.append(neural_feats)
                neural_pts_list.append(neural_pts)
                neural_ins_feats_list.append(neural_ins_feats)
                if neural_sem_feats is not None:
                    neural_sem_feats_list.append(neural_sem_feats)
                if neural_boundary_scores is not None:
                    neural_boundary_scores_list.append(neural_boundary_scores)
        else:
            for b_i in range(b):
                valid = conf_valid_mask[b_i]
                neural_feats_list.append(
                    anchor_feats[b_i].permute(0, 2, 3, 1)[valid]
                )
                neural_pts_list.append(pts_all[b_i][valid])
                neural_ins_feats_list.append(
                    student_part_feat[b_i].permute(0, 2, 3, 1)[valid]
                )
                if semantic_pixel_features is not None:
                    neural_sem_feats_list.append(
                        semantic_pixel_features[b_i].permute(0, 2, 3, 1)[valid]
                    )
                if boundary_scores is not None:
                    neural_boundary_scores_list.append(
                        boundary_scores[b_i].permute(0, 2, 3, 1)[valid]
                    )

        max_voxels = max(f.shape[0] for f in neural_feats_list)
        neural_feats = self.pad_tensor_list(
            neural_feats_list, (max_voxels,), value=-1e10
        )
        neural_pts = self.pad_tensor_list(
            neural_pts_list, (max_voxels,), -1e4
        )
        neural_ins_feats = self.pad_tensor_list(
            neural_ins_feats_list, (max_voxels,), -1e10
        )
        neural_sem_feats = (
            self.pad_tensor_list(neural_sem_feats_list, (max_voxels,), 0.0)
            if neural_sem_feats_list
            else None
        )
        neural_boundary_scores = (
            self.pad_tensor_list(neural_boundary_scores_list, (max_voxels,), 0.0)
            if neural_boundary_scores_list
            else None
        )

        depths = neural_pts[..., -1].unsqueeze(-1)
        densities = neural_feats[..., 0].sigmoid()

        assert len(densities.shape) == 2, "the shape of densities should be (B, N)"
        assert neural_pts.shape[1] > 1, "the number of voxels should be greater than 1"

        opacity = self.map_pdf_to_opacity(densities, global_step).squeeze(-1)
        if self.cfg.opacity_conf:
            shift = torch.quantile(depth_conf, self.cfg.conf_threshold)
            opacity = opacity * torch.sigmoid(depth_conf - shift)[
                conf_valid_mask
            ].unsqueeze(
                0
            )  # little bit hacky

        # GS Prune, but only works when bs = 1
        # if want to support bs > 1, need to random prune gaussians based on the rank of opacity like LongLRM
        # Note: we not prune gaussians here, but we will try it in the future
        if self.cfg.gs_prune and b == 1:
            opacity_threshold = self.cfg.opacity_threshold
            gaussian_usage = opacity > opacity_threshold  # (B, N)

            print(
                f"based on opacity threshold {opacity_threshold}, pruned {gaussian_usage.shape[1] - neural_pts.shape[1]} gaussians out of {gaussian_usage.shape[1]}"
            )

            if (gaussian_usage.sum() / gaussian_usage.numel()) > self.cfg.gs_keep_ratio:
                # rank by opacity
                num_keep = int(gaussian_usage.shape[1] * self.cfg.gs_keep_ratio)
                idx_sort = opacity.argsort(dim=1, descending=True)
                keep_idx = idx_sort[:, :num_keep]
                gaussian_usage = torch.zeros_like(gaussian_usage, dtype=torch.bool)
                gaussian_usage.scatter_(1, keep_idx, True)

            neural_pts = neural_pts[gaussian_usage].view(b, -1, 3).contiguous()
            depths = depths[gaussian_usage].view(b, -1, 1).contiguous()
            neural_feats = (
                neural_feats[gaussian_usage].view(b, -1, self.raw_gs_dim).contiguous()
            )
            opacity = opacity[gaussian_usage].view(b, -1).contiguous()
            neural_ins_feats = neural_ins_feats[gaussian_usage].view(
                b, -1, neural_ins_feats.shape[-1]
            ).contiguous()
            if neural_sem_feats is not None:
                neural_sem_feats = neural_sem_feats[gaussian_usage].view(
                    b, -1, neural_sem_feats.shape[-1]
                ).contiguous()
            if neural_boundary_scores is not None:
                neural_boundary_scores = neural_boundary_scores[
                    gaussian_usage
                ].view(b, -1, 1).contiguous()

            print(
                f"finally pruned {gaussian_usage.shape[1] - neural_pts.shape[1]} gaussians out of {gaussian_usage.shape[1]}"
            )

        gaussians = self.gaussian_adapter.forward(
            neural_pts,
            depths,
            opacity,
            neural_feats[..., 1:].squeeze(2),
        )
        gaussians.insfeatures = neural_ins_feats
        gaussians.semfeatures = neural_sem_feats
        gaussians.boundary_score = neural_boundary_scores
        gaussians.feature_gate = None
        gaussians.scale_multiplier = None
        if neural_boundary_scores is not None:
            boundary = neural_boundary_scores.clamp(0.0, 1.0)
            interior = 1.0 - boundary

            if self.cfg.boundary_use_feature_gate:
                gate_min = self.cfg.boundary_gate_min
                instance_gate = gate_min + (1.0 - gate_min) * interior.pow(
                    self.cfg.boundary_instance_power
                )
                semantic_gate = gate_min + (1.0 - gate_min) * interior.pow(
                    self.cfg.boundary_semantic_power
                )
                gaussians.feature_gate = torch.cat(
                    [instance_gate, semantic_gate], dim=-1
                )

            if self.cfg.boundary_use_scale_gate:
                # Keep boundary-aware scale modulation in the forward pass,
                # while isolating its source from task-rendering gradients.
                # Learned scores use explicit BCE supervision; feature-cosine
                # scores are deterministic and have no trainable parameters.
                scale_interior = interior.detach()

                def scale_response(
                    minimum: float,
                    maximum: float,
                    power: float,
                ) -> torch.Tensor:
                    return minimum + (maximum - minimum) * scale_interior.pow(power)

                rgb_scale = scale_response(
                    self.cfg.boundary_scale_rgb_min,
                    self.cfg.boundary_scale_rgb_max,
                    self.cfg.boundary_scale_rgb_power,
                )
                instance_scale = scale_response(
                    self.cfg.boundary_scale_instance_min,
                    self.cfg.boundary_scale_instance_max,
                    self.cfg.boundary_scale_instance_power,
                )
                semantic_scale = scale_response(
                    self.cfg.boundary_scale_semantic_min,
                    self.cfg.boundary_scale_semantic_max,
                    self.cfg.boundary_scale_semantic_power,
                )
                # The base 3D Gaussian remains shared.  The decoder applies
                # these isotropic multipliers only to the covariance used by
                # the RGB, instance and semantic rasterizers respectively.
                gaussians.scale_multiplier = torch.cat(
                    [rgb_scale, instance_scale, semantic_scale], dim=-1
                )

        if visualization_dump is not None:
            visualization_dump["depth"] = rearrange(
                pts_all[..., -1].flatten(2, 3).unsqueeze(-1).unsqueeze(-1),
                "b v (h w) srf s -> b v h w srf s",
                h=h,
                w=w,
            )

        infos = {}
        infos["scene_scale"] = scene_scale
        infos["voxelize_ratio"] = densities.shape[1] / (h * w * v)

        print(
            f"scene scale: {scene_scale:.3f}, pixel-wise num: {h*w*v}, after voxelize: {neural_pts.shape[1]}, voxelize ratio: {infos['voxelize_ratio']:.3f}"
        )
        print(
            f"Gaussians attributes: \n"
            f"opacities: mean: {gaussians.opacities.mean()}, min: {gaussians.opacities.min()}, max: {gaussians.opacities.max()} \n"
            f"scales: mean: {gaussians.scales.mean()}, min: {gaussians.scales.min()}, max: {gaussians.scales.max()}"
        )

        print("B:", b, "V:", v, "H:", h, "W:", w)
        extrinsic_padding = (
            torch.tensor([0, 0, 0, 1], device=device, dtype=extrinsic.dtype)
            .view(1, 1, 1, 4)
            .repeat(b, v, 1, 1)
        )
        intrinsic = intrinsic.clone()  # Create a new tensor
        intrinsic = torch.stack(
            [intrinsic[:, :, 0] / w, intrinsic[:, :, 1] / h, intrinsic[:, :, 2]], dim=2
        )

        return EncoderOutput(
            gaussians=gaussians,
            pred_pose_enc_list=pred_pose_enc_list,
            pred_context_pose=dict(
                extrinsic=torch.cat([extrinsic, extrinsic_padding], dim=2).inverse(),
                intrinsic=intrinsic,
            ),
            depth_dict=dict(depth=depth_map, conf_valid_mask=conf_valid_mask),
            infos=infos,
            distill_infos={
                **distill_infos,
                "pts_all_fake": pts_all_fake,
                "part_feat_student": student_part_feat
            }   # distill data
        )

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_normalize_shim(  # used with SSIM
                batch,
                self.cfg.input_mean,
                self.cfg.input_std,
            )

            return batch

        return data_shim

    def align_and_update_state_dicts(self, model_state_dict, ckpt_state_dict):
        model_keys = sorted(model_state_dict.keys())
        ckpt_keys = sorted(ckpt_state_dict.keys())
        result_dicts = {}
        
        # Statistics
        unmatched_count = 0
        unloaded_count = 0
        matched_count = 0

        for model_key in model_keys:
            model_weight = model_state_dict[model_key]
            if model_key in ckpt_keys:
                ckpt_weight = ckpt_state_dict[model_key]
                if model_weight.shape == ckpt_weight.shape:
                    result_dicts[model_key] = ckpt_weight
                    matched_count += 1
                    # Remove matched keys from ckpt_keys; the remaining ones are unused
                    ckpt_keys.remove(model_key)
                else:
                    unmatched_count += 1
                    print(
                        f"[WARNING] Shape mismatch: {model_key} "
                        f"(Model: {model_weight.shape} vs Ckpt: {ckpt_weight.shape})"
                    )
            else:
                unloaded_count += 1
                # print(f"[INFO] Model layer not loaded: {model_key}")  # Optional: skip printing if too many layers

        # Print final summary report
        print("-" * 30)
        print("Weight loading summary:")
        print(f"✅ Successfully matched: {matched_count} layers")
        print(f"❌ Shape mismatch: {unmatched_count} layers")
        print(f"⚠️ Not loaded: {unloaded_count} layers")
        print(f"💡 Redundant checkpoint weights: {len(ckpt_keys)} layers (present in ckpt but not needed by model)")
        print("-" * 30)
        
        return result_dicts
