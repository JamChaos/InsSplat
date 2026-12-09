from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor
import torchvision

from ..types import Gaussians
# from .cuda_splatting import DepthRenderingMode, render_cuda
from .decoder import Decoder, DecoderOutput
from math import sqrt 
from gsplat import rasterization

from ...misc.utils import vis_depth_map

DepthRenderingMode = Literal["depth", "disparity", "relative_disparity", "log"]

@dataclass
class DecoderSplattingCUDACfg:
    name: Literal["splatting_cuda"]
    background_color: list[float]
    make_scale_invariant: bool


class DecoderSplattingCUDA(Decoder[DecoderSplattingCUDACfg]):
    background_color: Float[Tensor, "3"]
    
    def __init__(
        self,
        cfg: DecoderSplattingCUDACfg,
    ) -> None:
        super().__init__(cfg)
        self.make_scale_invariant = cfg.make_scale_invariant
        self.register_buffer(
            "background_color",
            torch.tensor(cfg.background_color, dtype=torch.float32),
            persistent=False,
        )

    def rendering_fn(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
        cam_rot_delta: Float[Tensor, "batch view 3"] | None = None,
        cam_trans_delta: Float[Tensor, "batch view 3"] | None = None,
    ) -> DecoderOutput:
        B, V, _, _ = intrinsics.shape
        H, W = image_shape
        rendered_imgs, rendered_depths, rendered_alphas = [], [], []

        xyzs = gaussians.means
        opacitys = gaussians.opacities
        rotations = gaussians.rotations
        scales = gaussians.scales
        features = gaussians.harmonics.permute(0, 1, 3, 2).contiguous()
        covariances = gaussians.covariances

        # getattr keeps objects produced by older checkpoints/code paths usable.
        insfeatures = getattr(gaussians, "insfeatures", None)
        semfeatures = getattr(gaussians, "semfeatures", None)
        feature_gate = getattr(gaussians, "feature_gate", None)
        scale_multiplier = getattr(gaussians, "scale_multiplier", None)
        rendered_ins = [] if insfeatures is not None else None
        rendered_sem = [] if semfeatures is not None else None
        rendered_ins_alpha = [] if insfeatures is not None else None
        rendered_sem_alpha = [] if semfeatures is not None else None

        # Gate denominators are emitted only when an upstream gate is supplied.
        # With feature_gate=None, the instance-only path remains numerically
        # equivalent to the legacy unnormalised raw-feature rendering.
        use_gate_normalization = feature_gate is not None
        use_task_scales = scale_multiplier is not None
        rendered_ins_denominator = (
            [] if use_gate_normalization and insfeatures is not None else None
        )
        rendered_sem_denominator = (
            [] if use_gate_normalization and semfeatures is not None else None
        )

        expected_shape = xyzs.shape[:2]
        for name, tensor in (
            ("insfeatures", insfeatures),
            ("semfeatures", semfeatures),
            ("feature_gate", feature_gate),
            ("scale_multiplier", scale_multiplier),
        ):
            if tensor is not None and tensor.shape[:2] != expected_shape:
                raise ValueError(
                    f"{name} must start with shape {tuple(expected_shape)}, "
                    f"got {tuple(tensor.shape)}"
                )

        for i in range(B):
            xyz_i = xyzs[i].float()
            feature_i = features[i].float()
            covar_i = covariances[i].float()
            scale_i = scales[i].float()
            rotation_i = rotations[i].float()
            opacity_i = opacitys[i].squeeze().float()
            test_w2c_i = extrinsics[i].float().inverse() # (V, 4, 4)
            test_intr_i_normalized = intrinsics[i].float()
            # Denormalize the intrinsics into standred format
            test_intr_i = test_intr_i_normalized.clone()
            test_intr_i[:, 0] = test_intr_i_normalized[:, 0] * W
            test_intr_i[:, 1] = test_intr_i_normalized[:, 1] * H
            sh_degree = (int(sqrt(feature_i.shape[-2])) - 1)

            insfeature_i = insfeatures[i].float() if insfeatures is not None else None
            semfeature_i = semfeatures[i].float() if semfeatures is not None else None
            ins_gate_i = None
            sem_gate_i = None
            if use_gate_normalization:
                gate_i = feature_gate[i].float()
                if gate_i.ndim == 1:
                    gate_i = gate_i.unsqueeze(-1)
                if gate_i.ndim != 2 or gate_i.shape[-1] not in (1, 2):
                    raise ValueError(
                        "feature_gate must have shape (B, N), (B, N, 1), "
                        "or (B, N, 2) with channels [instance, semantic]"
                    )
                gate_i = torch.nan_to_num(
                    gate_i, nan=0.0, posinf=0.0, neginf=0.0
                ).clamp_min(0.0)
                if gate_i.shape[-1] == 1:
                    ins_gate_i = gate_i
                    sem_gate_i = gate_i
                else:
                    ins_gate_i = gate_i[..., 0:1]
                    sem_gate_i = gate_i[..., 1:2]

            rgb_scale_i = scale_i
            ins_scale_i = scale_i
            sem_scale_i = scale_i
            rgb_covar_i = covar_i
            ins_covar_i = covar_i
            sem_covar_i = covar_i
            if use_task_scales:
                multiplier_i = scale_multiplier[i].float()
                if multiplier_i.ndim != 2 or multiplier_i.shape[-1] != 3:
                    raise ValueError(
                        "scale_multiplier must have shape (B, N, 3) with "
                        "channels [RGB, instance, semantic]"
                    )
                multiplier_i = torch.nan_to_num(
                    multiplier_i, nan=1.0, posinf=1.0, neginf=1.0
                ).clamp_min(1e-4)
                rgb_multiplier_i = multiplier_i[..., 0:1]
                ins_multiplier_i = multiplier_i[..., 1:2]
                sem_multiplier_i = multiplier_i[..., 2:3]

                # RGB owns the learned shared base scale.  Instance and
                # semantic rendering must not enlarge the base scale to
                # compensate for their boundary-conditioned multipliers.  The
                # multiplier graph is detached where it is produced, so no
                # rendering loss trains the boundary predictor through scale.
                rgb_scale_i = scale_i * rgb_multiplier_i
                ins_scale_i = scale_i.detach() * ins_multiplier_i
                sem_scale_i = scale_i.detach() * sem_multiplier_i

                # gsplat ignores quaternions/scales whenever covars is passed.
                # An isotropic scale multiplier m changes covariance by m^2,
                # so modify both representations to keep this path explicit
                # and correct if the rasterizer backend changes later.
                rgb_covar_i = covar_i * rgb_multiplier_i[..., None].square()
                ins_covar_i = (
                    covar_i.detach() * ins_multiplier_i[..., None].square()
                )
                sem_covar_i = (
                    covar_i.detach() * sem_multiplier_i[..., None].square()
                )

            # Instance and semantic attributes share exactly one feature
            # rasterization only when task-specific scales are disabled.
            # Different instance/semantic scales require separate rasterizers.
            joint_feature_i = None
            if not use_task_scales:
                feature_parts = []
                if insfeature_i is not None:
                    feature_parts.append(
                        insfeature_i
                        if ins_gate_i is None
                        else insfeature_i * ins_gate_i
                    )
                if semfeature_i is not None:
                    feature_parts.append(
                        semfeature_i
                        if sem_gate_i is None
                        else semfeature_i * sem_gate_i
                    )
                if use_gate_normalization and insfeature_i is not None:
                    feature_parts.append(ins_gate_i)
                if use_gate_normalization and semfeature_i is not None:
                    feature_parts.append(sem_gate_i)
                joint_feature_i = (
                    torch.cat(feature_parts, dim=-1) if feature_parts else None
                )

            def render_task_feature(
                task_feature_i,
                task_gate_i,
                task_scale_i,
                task_covar_i,
                view_idx,
            ):
                feature_dim = task_feature_i.shape[-1]
                raster_feature_i = task_feature_i
                if task_gate_i is not None:
                    raster_feature_i = torch.cat(
                        [task_feature_i * task_gate_i, task_gate_i], dim=-1
                    )
                rendering_feature, task_alpha, _ = rasterization(
                    xyz_i,
                    rotation_i,
                    task_scale_i,
                    opacity_i,
                    raster_feature_i,
                    test_w2c_i[view_idx:view_idx+1],
                    test_intr_i[view_idx:view_idx+1],
                    W,
                    H,
                    sh_degree=None,
                    render_mode="RGB",
                    packed=False,
                    near_plane=1e-10,
                    backgrounds=torch.zeros(
                        (1, raster_feature_i.shape[-1]),
                        device=raster_feature_i.device,
                        dtype=raster_feature_i.dtype,
                    ),
                    radius_clip=0.1,
                    covars=task_covar_i,
                    rasterize_mode='classic',
                    channel_chunk=32,
                )
                feature_view = rendering_feature[..., :feature_dim]
                denominator = None
                if task_gate_i is not None:
                    denominator = rendering_feature[..., feature_dim:feature_dim+1]
                    feature_view = torch.where(
                        denominator > 1e-6,
                        feature_view / denominator.clamp_min(1e-6),
                        torch.zeros_like(feature_view),
                    )
                return (
                    feature_view.permute(0, 3, 1, 2),
                    denominator.permute(0, 3, 1, 2)
                    if denominator is not None
                    else None,
                    task_alpha.permute(0, 3, 1, 2),
                )

            rendering_list = []
            rendering_depth_list = []
            rendering_alpha_list = []
            rendering_ins_list = [] if insfeature_i is not None else None
            rendering_sem_list = [] if semfeature_i is not None else None
            rendering_ins_alpha_list = [] if insfeature_i is not None else None
            rendering_sem_alpha_list = [] if semfeature_i is not None else None
            rendering_ins_denominator_list = (
                [] if use_gate_normalization and insfeature_i is not None else None
            )
            rendering_sem_denominator_list = (
                [] if use_gate_normalization and semfeature_i is not None else None
            )
            for j in range(V):
                rendering, alpha, _ = rasterization(xyz_i, rotation_i, rgb_scale_i, opacity_i, feature_i,
                                                test_w2c_i[j:j+1], test_intr_i[j:j+1], W, H, sh_degree=sh_degree, 
                                                # near_plane=near[i].mean(), far_plane=far[i].mean(),
                                                render_mode="RGB+D", packed=False,
                                                near_plane=1e-10,
                                                backgrounds=self.background_color.unsqueeze(0).repeat(1, 1),
                                                radius_clip=0.1,
                                                covars=rgb_covar_i,
                                                rasterize_mode='classic') # (V, H, W, 3) 
                rendering_img, rendering_depth = torch.split(rendering, [3, 1], dim=-1)
                # rendering_depth = rendering_depth / alpha
                rendering_img = rendering_img.clamp(0.0, 1.0)
                rendering_list.append(rendering_img.permute(0, 3, 1, 2))
                rendering_depth_list.append(rendering_depth)
                rendering_alpha_list.append(alpha)

                if use_task_scales:
                    if insfeature_i is not None:
                        (
                            rendering_ins_view,
                            ins_denominator,
                            ins_alpha,
                        ) = render_task_feature(
                            insfeature_i,
                            ins_gate_i,
                            ins_scale_i,
                            ins_covar_i,
                            j,
                        )
                        rendering_ins_list.append(rendering_ins_view)
                        rendering_ins_alpha_list.append(ins_alpha)
                        if ins_denominator is not None:
                            rendering_ins_denominator_list.append(ins_denominator)
                    if semfeature_i is not None:
                        (
                            rendering_sem_view,
                            sem_denominator,
                            sem_alpha,
                        ) = render_task_feature(
                            semfeature_i,
                            sem_gate_i,
                            sem_scale_i,
                            sem_covar_i,
                            j,
                        )
                        rendering_sem_list.append(rendering_sem_view)
                        rendering_sem_alpha_list.append(sem_alpha)
                        if sem_denominator is not None:
                            rendering_sem_denominator_list.append(sem_denominator)
                elif joint_feature_i is not None:
                    rendering_feature, feature_alpha, _ = rasterization(
                        xyz_i,
                        rotation_i,
                        scale_i,
                        opacity_i,
                        joint_feature_i,
                        test_w2c_i[j:j+1],
                        test_intr_i[j:j+1],
                        W,
                        H,
                        sh_degree=None,
                        render_mode="RGB",
                        packed=False,
                        near_plane=1e-10,
                        backgrounds=torch.zeros(
                            (1, joint_feature_i.shape[-1]),
                            device=joint_feature_i.device,
                            dtype=joint_feature_i.dtype,
                        ),
                        radius_clip=0.1,
                        covars=covar_i,
                        rasterize_mode='classic',
                        channel_chunk=32,
                    )

                    offset = 0
                    rendering_ins_view = None
                    rendering_sem_view = None
                    if insfeature_i is not None:
                        d_ins = insfeature_i.shape[-1]
                        rendering_ins_view = rendering_feature[..., offset:offset+d_ins]
                        offset += d_ins
                    if semfeature_i is not None:
                        d_sem = semfeature_i.shape[-1]
                        rendering_sem_view = rendering_feature[..., offset:offset+d_sem]
                        offset += d_sem

                    if use_gate_normalization and rendering_ins_view is not None:
                        ins_denominator = rendering_feature[..., offset:offset+1]
                        offset += 1
                        rendering_ins_view = torch.where(
                            ins_denominator > 1e-6,
                            rendering_ins_view / ins_denominator.clamp_min(1e-6),
                            torch.zeros_like(rendering_ins_view),
                        )
                        rendering_ins_denominator_list.append(
                            ins_denominator.permute(0, 3, 1, 2)
                        )
                    if use_gate_normalization and rendering_sem_view is not None:
                        sem_denominator = rendering_feature[..., offset:offset+1]
                        offset += 1
                        rendering_sem_view = torch.where(
                            sem_denominator > 1e-6,
                            rendering_sem_view / sem_denominator.clamp_min(1e-6),
                            torch.zeros_like(rendering_sem_view),
                        )
                        rendering_sem_denominator_list.append(
                            sem_denominator.permute(0, 3, 1, 2)
                        )

                    if rendering_ins_view is not None:
                        rendering_ins_list.append(
                            rendering_ins_view.permute(0, 3, 1, 2)
                        )
                        rendering_ins_alpha_list.append(
                            feature_alpha.permute(0, 3, 1, 2)
                        )
                    if rendering_sem_view is not None:
                        rendering_sem_list.append(
                            rendering_sem_view.permute(0, 3, 1, 2)
                        )
                        rendering_sem_alpha_list.append(
                            feature_alpha.permute(0, 3, 1, 2)
                        )

            rendered_depths.append(torch.cat(rendering_depth_list, dim=0).squeeze())
            rendered_imgs.append(torch.cat(rendering_list, dim=0))
            rendered_alphas.append(torch.cat(rendering_alpha_list, dim=0).squeeze())
            if rendering_ins_list is not None:
                rendered_ins.append(torch.cat(rendering_ins_list, dim=0))
            if rendering_sem_list is not None:
                rendered_sem.append(torch.cat(rendering_sem_list, dim=0))
            if rendering_ins_alpha_list is not None:
                rendered_ins_alpha.append(
                    torch.cat(rendering_ins_alpha_list, dim=0).squeeze(1)
                )
            if rendering_sem_alpha_list is not None:
                rendered_sem_alpha.append(
                    torch.cat(rendering_sem_alpha_list, dim=0).squeeze(1)
                )
            if rendering_ins_denominator_list is not None:
                rendered_ins_denominator.append(
                    torch.cat(rendering_ins_denominator_list, dim=0)
                )
            if rendering_sem_denominator_list is not None:
                rendered_sem_denominator.append(
                    torch.cat(rendering_sem_denominator_list, dim=0)
                )

        return DecoderOutput(
            color=torch.stack(rendered_imgs),
            depth=torch.stack(rendered_depths),
            alpha=torch.stack(rendered_alphas),
            insfeatures=(
                torch.stack(rendered_ins) if rendered_ins is not None else None
            ),
            lod_rendering=None,
            semfeatures=(
                torch.stack(rendered_sem) if rendered_sem is not None else None
            ),
            insfeature_alpha=(
                torch.stack(rendered_ins_alpha)
                if rendered_ins_alpha is not None
                else None
            ),
            semfeature_alpha=(
                torch.stack(rendered_sem_alpha)
                if rendered_sem_alpha is not None
                else None
            ),
            insfeature_gate_denominator=(
                torch.stack(rendered_ins_denominator)
                if rendered_ins_denominator is not None
                else None
            ),
            semfeature_gate_denominator=(
                torch.stack(rendered_sem_denominator)
                if rendered_sem_denominator is not None
                else None
            ),
        )

    def forward(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
        cam_rot_delta: Float[Tensor, "batch view 3"] | None = None,
        cam_trans_delta: Float[Tensor, "batch view 3"] | None = None,
    ) -> DecoderOutput:
        
        return self.rendering_fn(gaussians, extrinsics, intrinsics, near, far, image_shape, depth_mode, cam_rot_delta, cam_trans_delta)
