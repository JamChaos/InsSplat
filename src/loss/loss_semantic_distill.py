from dataclasses import dataclass
from math import prod

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DenseSemanticDistillationLossCfg:
    """Configuration for dense open-vocabulary feature distillation."""

    input_dim: int = 64
    target_dim: int = 512
    weight: float = 0.2
    eps: float = 1e-6
    detach_target: bool = True
    alpha_power: float = 1.0
    alpha_threshold: float = 0.0
    resize_mode: str = "bilinear"


@dataclass
class BatchInstanceSemanticPrototypeLossCfg(DenseSemanticDistillationLossCfg):
    """Configuration for context-batch object-level LSeg distillation."""

    min_instance_pixels: int = 16
    ignore_ids: tuple[int, ...] = (0, -1)


class DenseSemanticDistillationLoss(nn.Module):
    """Distill dense LSeg-style features into rendered Gaussian features.

    Both ``rendered_features`` and ``target_features`` may be shaped either as
    ``(B, C, H, W)`` or ``(B, V, C, H, W)``.  A rendered ``input_dim`` feature
    is projected to ``target_dim`` with a learnable 1x1 convolution.  An input
    that is already ``target_dim``-dimensional bypasses that projection.

    The target is detached by default, so a frozen teacher does not receive
    gradients even if its output was not produced under ``torch.no_grad()``.
    ``valid_mask`` is a hard mask, while ``alpha`` is used as a soft pixel
    weight.  Either mask may have a singleton channel dimension and may be at a
    different spatial resolution from the feature tensors.
    """

    def __init__(self, cfg: DenseSemanticDistillationLossCfg | None = None) -> None:
        super().__init__()
        self.cfg = cfg or DenseSemanticDistillationLossCfg()

        if self.cfg.input_dim <= 0 or self.cfg.target_dim <= 0:
            raise ValueError("input_dim and target_dim must be positive")
        if self.cfg.weight < 0:
            raise ValueError("weight must be non-negative")
        if self.cfg.eps <= 0:
            raise ValueError("eps must be positive")
        if self.cfg.alpha_power <= 0:
            raise ValueError("alpha_power must be positive")
        if not 0.0 <= self.cfg.alpha_threshold <= 1.0:
            raise ValueError("alpha_threshold must be in [0, 1]")

        if self.cfg.input_dim == self.cfg.target_dim:
            self.expansion: nn.Module = nn.Identity()
        else:
            self.expansion = nn.Conv2d(
                self.cfg.input_dim,
                self.cfg.target_dim,
                kernel_size=1,
                bias=True,
            )

    @staticmethod
    def _flatten_features(
        features: torch.Tensor,
        name: str,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        if features.ndim not in (4, 5):
            raise ValueError(
                f"{name} must have shape (B,C,H,W) or (B,V,C,H,W), "
                f"got {tuple(features.shape)}"
            )
        if not features.is_floating_point():
            raise TypeError(f"{name} must be floating point, got {features.dtype}")

        leading_shape = tuple(features.shape[:-3])
        channels, height, width = features.shape[-3:]
        flat = features.reshape(prod(leading_shape), channels, height, width)
        return flat, leading_shape

    def _resize(
        self,
        tensor: torch.Tensor,
        size: tuple[int, int],
        mode: str | None = None,
    ) -> torch.Tensor:
        if tensor.shape[-2:] == size:
            return tensor

        mode = mode or self.cfg.resize_mode
        kwargs = {}
        if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
            kwargs["align_corners"] = False
        return F.interpolate(tensor, size=size, mode=mode, **kwargs)

    def _flatten_mask(
        self,
        mask: torch.Tensor,
        leading_shape: tuple[int, ...],
        size: tuple[int, int],
        name: str,
        mode: str,
    ) -> torch.Tensor:
        expected_without_channel = len(leading_shape) + 2
        expected_with_channel = len(leading_shape) + 3

        if mask.ndim == expected_with_channel:
            if mask.shape[-3] != 1:
                raise ValueError(
                    f"{name} may only have a singleton channel dimension, "
                    f"got {tuple(mask.shape)}"
                )
            mask = mask.squeeze(-3)
        elif mask.ndim != expected_without_channel:
            raise ValueError(
                f"{name} has incompatible rank for feature leading shape "
                f"{leading_shape}: got {tuple(mask.shape)}"
            )

        if tuple(mask.shape[:-2]) != leading_shape:
            raise ValueError(
                f"{name} leading dimensions {tuple(mask.shape[:-2])} do not "
                f"match feature leading dimensions {leading_shape}"
            )

        height, width = mask.shape[-2:]
        flat = mask.reshape(prod(leading_shape), 1, height, width).float()
        return self._resize(flat, size=size, mode=mode)

    def expand_features(
        self,
        rendered_features: torch.Tensor,
        target_size: tuple[int, int] | None = None,
        already_expanded: bool | None = None,
    ) -> torch.Tensor:
        """Spatially align and, when needed, expand rendered features."""

        flat, leading_shape = self._flatten_features(
            rendered_features, "rendered_features"
        )
        if target_size is not None:
            # Resize before the 64->512 projection to avoid materializing a
            # full-resolution 512D tensor when the teacher is lower resolution.
            flat = self._resize(flat, target_size)

        channels = flat.shape[1]
        if already_expanded is True:
            if channels != self.cfg.target_dim:
                raise ValueError(
                    "already_expanded=True requires rendered feature channels "
                    f"to equal target_dim={self.cfg.target_dim}, got {channels}"
                )
            expanded = flat
        elif already_expanded is False:
            if channels != self.cfg.input_dim:
                raise ValueError(
                    "already_expanded=False requires rendered feature channels "
                    f"to equal input_dim={self.cfg.input_dim}, got {channels}"
                )
            expanded = self.expansion(flat)
        elif channels == self.cfg.target_dim:
            expanded = flat
        elif channels == self.cfg.input_dim:
            expanded = self.expansion(flat)
        else:
            raise ValueError(
                f"rendered feature channels must be input_dim={self.cfg.input_dim} "
                f"or target_dim={self.cfg.target_dim}, got {channels}"
            )

        return expanded.reshape(*leading_shape, *expanded.shape[-3:])

    def forward(
        self,
        rendered_features: torch.Tensor,
        target_features: torch.Tensor,
        alpha: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        already_expanded: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        target_flat, target_leading_shape = self._flatten_features(
            target_features, "target_features"
        )
        if target_flat.shape[1] != self.cfg.target_dim:
            raise ValueError(
                f"target feature channels must equal target_dim={self.cfg.target_dim}, "
                f"got {target_flat.shape[1]}"
            )

        rendered_flat, rendered_leading_shape = self._flatten_features(
            rendered_features, "rendered_features"
        )
        if rendered_leading_shape != target_leading_shape:
            raise ValueError(
                "rendered and target feature leading dimensions must match, got "
                f"{rendered_leading_shape} and {target_leading_shape}"
            )

        target_size = tuple(target_flat.shape[-2:])
        rendered_flat = self._resize(rendered_flat, target_size)
        channels = rendered_flat.shape[1]
        if already_expanded is True or (
            already_expanded is None and channels == self.cfg.target_dim
        ):
            if channels != self.cfg.target_dim:
                raise ValueError(
                    "already_expanded=True requires rendered feature channels "
                    f"to equal target_dim={self.cfg.target_dim}, got {channels}"
                )
            expanded = rendered_flat
        elif already_expanded is False or (
            already_expanded is None and channels == self.cfg.input_dim
        ):
            if channels != self.cfg.input_dim:
                raise ValueError(
                    "unexpanded rendered feature channels must equal "
                    f"input_dim={self.cfg.input_dim}, got {channels}"
                )
            expanded = self.expansion(rendered_flat)
        else:
            raise ValueError(
                f"rendered feature channels must be input_dim={self.cfg.input_dim} "
                f"or target_dim={self.cfg.target_dim}, got {channels}"
            )

        target = target_flat.detach() if self.cfg.detach_target else target_flat
        # Invalid teacher values are excluded below; replacing them here keeps
        # the cosine computation finite before masking.
        finite_pixels = torch.isfinite(expanded).all(dim=1, keepdim=True)
        finite_pixels = finite_pixels & torch.isfinite(target).all(dim=1, keepdim=True)
        target_nonzero = torch.linalg.vector_norm(target.float(), dim=1, keepdim=True) > self.cfg.eps

        expanded_safe = torch.nan_to_num(expanded, nan=0.0, posinf=0.0, neginf=0.0)
        target_safe = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        cosine = F.cosine_similarity(
            expanded_safe.float(),
            target_safe.float(),
            dim=1,
            eps=self.cfg.eps,
        ).clamp(-1.0, 1.0)
        pixel_loss = torch.nan_to_num(1.0 - cosine, nan=0.0, posinf=2.0, neginf=0.0)

        weights = (finite_pixels & target_nonzero).float()
        if valid_mask is not None:
            valid = self._flatten_mask(
                valid_mask,
                target_leading_shape,
                target_size,
                name="valid_mask",
                mode="nearest",
            )
            weights = weights * (valid > 0.5).float()

        if alpha is not None:
            alpha_weight = self._flatten_mask(
                alpha,
                target_leading_shape,
                target_size,
                name="alpha",
                mode="bilinear",
            )
            alpha_weight = torch.nan_to_num(
                alpha_weight, nan=0.0, posinf=1.0, neginf=0.0
            ).clamp(0.0, 1.0)
            if self.cfg.alpha_threshold > 0:
                alpha_weight = alpha_weight * (
                    alpha_weight >= self.cfg.alpha_threshold
                ).float()
            if self.cfg.alpha_power != 1.0:
                alpha_weight = alpha_weight.pow(self.cfg.alpha_power)
            weights = weights * alpha_weight

        weights_2d = weights.squeeze(1)
        weight_sum = weights_2d.sum()
        safe_denominator = weight_sum.clamp_min(self.cfg.eps)
        unweighted_loss = (pixel_loss * weights_2d).sum() / safe_denominator
        # Preserve a differentiable zero if every pixel is masked out.
        unweighted_loss = unweighted_loss * (weight_sum > 0).to(unweighted_loss.dtype)
        loss = torch.nan_to_num(
            unweighted_loss * self.cfg.weight,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        mean_cosine = (cosine * weights_2d).sum() / safe_denominator
        mean_cosine = mean_cosine * (weight_sum > 0).to(mean_cosine.dtype)
        logs = {
            "loss_semantic": loss.detach(),
            "loss_semantic_unweighted": unweighted_loss.detach(),
            "semantic_cosine": mean_cosine.detach(),
            "semantic_valid_fraction": (weights_2d > 0).float().mean().detach(),
            "semantic_weight_sum": weight_sum.detach(),
        }
        return loss, logs


class BatchInstanceSemanticPrototypeLoss(DenseSemanticDistillationLoss):
    """Distill rendered semantics from per-instance, multi-view LSeg prototypes.

    Prototypes are built online and independently for every batch item.  A
    per-view prototype is computed first, followed by an equal-weight average
    over the context views in which the instance is visible.  The final loss
    gives every scene, instance, and visible view equal weight, so large masks
    do not dominate the object-level semantic objective.
    """

    def __init__(
        self,
        cfg: BatchInstanceSemanticPrototypeLossCfg | None = None,
    ) -> None:
        cfg = cfg or BatchInstanceSemanticPrototypeLossCfg()
        super().__init__(cfg)
        self.cfg = cfg
        if self.cfg.min_instance_pixels <= 0:
            raise ValueError("min_instance_pixels must be positive")

    def _resize_instance_ids(
        self,
        instance_ids: torch.Tensor,
        leading_shape: tuple[int, ...],
        size: tuple[int, int],
    ) -> torch.Tensor:
        expected_without_channel = len(leading_shape) + 2
        expected_with_channel = len(leading_shape) + 3
        if instance_ids.ndim == expected_with_channel:
            if instance_ids.shape[-3] != 1:
                raise ValueError(
                    "instance_ids may only have a singleton channel dimension, "
                    f"got {tuple(instance_ids.shape)}"
                )
            instance_ids = instance_ids.squeeze(-3)
        elif instance_ids.ndim != expected_without_channel:
            raise ValueError(
                "instance_ids has incompatible rank for feature leading shape "
                f"{leading_shape}: got {tuple(instance_ids.shape)}"
            )
        if tuple(instance_ids.shape[:-2]) != leading_shape:
            raise ValueError(
                "instance_ids leading dimensions do not match semantic features: "
                f"{tuple(instance_ids.shape[:-2])} vs. {leading_shape}"
            )

        height, width = instance_ids.shape[-2:]
        flat = instance_ids.reshape(
            prod(leading_shape), 1, height, width
        ).float()
        resized = self._resize(flat, size=size, mode="nearest")
        return resized.reshape(*leading_shape, *size).long()

    def forward(
        self,
        rendered_features: torch.Tensor,
        target_features: torch.Tensor,
        instance_ids: torch.Tensor,
        alpha: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        already_expanded: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if rendered_features.ndim != 5 or target_features.ndim != 5:
            raise ValueError(
                "Batch instance semantic distillation requires feature shapes "
                "(B,V,C,H,W)."
            )

        target_flat, leading_shape = self._flatten_features(
            target_features, "target_features"
        )
        if len(leading_shape) != 2:
            raise ValueError(
                "Expected target leading dimensions (B,V), got "
                f"{leading_shape}."
            )
        if target_flat.shape[1] != self.cfg.target_dim:
            raise ValueError(
                f"target feature channels must equal target_dim={self.cfg.target_dim}, "
                f"got {target_flat.shape[1]}"
            )

        target_size = tuple(target_flat.shape[-2:])
        expanded = self.expand_features(
            rendered_features,
            target_size=target_size,
            already_expanded=already_expanded,
        )
        if tuple(expanded.shape[:2]) != leading_shape:
            raise ValueError(
                "rendered and target feature leading dimensions must match, got "
                f"{tuple(expanded.shape[:2])} and {leading_shape}"
            )

        target = target_features.detach() if self.cfg.detach_target else target_features
        ids = self._resize_instance_ids(
            instance_ids,
            leading_shape=leading_shape,
            size=target_size,
        )

        finite_teacher = torch.isfinite(target).all(dim=2)
        teacher_nonzero = target.abs().sum(dim=2) > self.cfg.eps
        finite_rendered = torch.isfinite(expanded).all(dim=2)

        # Object-level semantics only: negative labels are always invalid;
        # dataset-specific background/ignore labels are removed below.
        valid_instances = ids.ge(0)
        for ignore_id in self.cfg.ignore_ids:
            valid_instances &= ids.ne(ignore_id)

        supervision_valid = finite_rendered & valid_instances
        if valid_mask is not None:
            valid = self._flatten_mask(
                valid_mask,
                leading_shape,
                target_size,
                name="valid_mask",
                mode="nearest",
            ).reshape(*leading_shape, *target_size)
            supervision_valid &= valid > 0.5

        if alpha is None:
            alpha_weight = torch.ones(
                *leading_shape,
                *target_size,
                device=expanded.device,
                dtype=expanded.dtype,
            )
        else:
            alpha_weight = self._flatten_mask(
                alpha,
                leading_shape,
                target_size,
                name="alpha",
                mode="bilinear",
            ).reshape(*leading_shape, *target_size)
            alpha_weight = torch.nan_to_num(
                alpha_weight, nan=0.0, posinf=1.0, neginf=0.0
            ).clamp(0.0, 1.0)
            if self.cfg.alpha_threshold > 0:
                alpha_weight = alpha_weight * (
                    alpha_weight >= self.cfg.alpha_threshold
                ).to(alpha_weight.dtype)
            if self.cfg.alpha_power != 1.0:
                alpha_weight = alpha_weight.pow(self.cfg.alpha_power)

        batch_size, num_views = leading_shape
        batch_losses: list[torch.Tensor] = []
        teacher_consistency: list[torch.Tensor] = []
        valid_instance_count = 0
        valid_instance_view_count = 0
        supervised_pixel_count = 0
        total_weight = expanded.new_zeros(())

        prototype_valid = finite_teacher & teacher_nonzero & valid_instances
        expanded_hwc = expanded.permute(0, 1, 3, 4, 2)
        target_hwc = target.permute(0, 1, 3, 4, 2)

        for batch_idx in range(batch_size):
            candidate_ids = ids[batch_idx][prototype_valid[batch_idx]].unique()
            instance_losses: list[torch.Tensor] = []

            for instance_id in candidate_ids:
                view_prototypes: list[torch.Tensor] = []
                for view_idx in range(num_views):
                    prototype_mask = (
                        ids[batch_idx, view_idx].eq(instance_id)
                        & prototype_valid[batch_idx, view_idx]
                    )
                    if int(prototype_mask.sum()) < self.cfg.min_instance_pixels:
                        continue
                    teacher_pixels = target_hwc[
                        batch_idx, view_idx
                    ][prototype_mask].float()
                    teacher_pixels = F.normalize(
                        torch.nan_to_num(teacher_pixels),
                        dim=-1,
                        eps=self.cfg.eps,
                    )
                    view_prototype = teacher_pixels.mean(dim=0)
                    if view_prototype.norm() <= self.cfg.eps:
                        continue
                    view_prototypes.append(
                        F.normalize(view_prototype, dim=0, eps=self.cfg.eps)
                    )

                if not view_prototypes:
                    continue

                stacked_prototypes = torch.stack(view_prototypes)
                scene_prototype = F.normalize(
                    stacked_prototypes.mean(dim=0),
                    dim=0,
                    eps=self.cfg.eps,
                ).detach()
                teacher_consistency.extend(
                    (stacked_prototypes * scene_prototype).sum(dim=-1).clamp(-1.0, 1.0)
                )

                view_losses: list[torch.Tensor] = []
                for view_idx in range(num_views):
                    loss_mask = (
                        ids[batch_idx, view_idx].eq(instance_id)
                        & supervision_valid[batch_idx, view_idx]
                    )
                    if not bool(loss_mask.any()):
                        continue

                    weights = alpha_weight[batch_idx, view_idx][loss_mask]
                    weight_sum = weights.sum()
                    if weight_sum <= self.cfg.eps:
                        continue

                    rendered_pixels = expanded_hwc[
                        batch_idx, view_idx
                    ][loss_mask].float()
                    rendered_pixels = F.normalize(
                        torch.nan_to_num(rendered_pixels),
                        dim=-1,
                        eps=self.cfg.eps,
                    )
                    cosine = (
                        rendered_pixels * scene_prototype
                    ).sum(dim=-1).clamp(-1.0, 1.0)
                    pixel_loss = 1.0 - cosine
                    view_losses.append(
                        (pixel_loss * weights.float()).sum()
                        / weight_sum.float().clamp_min(self.cfg.eps)
                    )
                    supervised_pixel_count += int(loss_mask.sum())
                    total_weight = total_weight + weight_sum.detach()

                if view_losses:
                    instance_losses.append(torch.stack(view_losses).mean())
                    valid_instance_count += 1
                    valid_instance_view_count += len(view_losses)

            if instance_losses:
                batch_losses.append(torch.stack(instance_losses).mean())

        differentiable_zero = torch.nan_to_num(expanded).sum() * 0.0
        if batch_losses:
            unweighted_loss = torch.stack(batch_losses).mean()
        else:
            unweighted_loss = differentiable_zero
        loss = torch.nan_to_num(
            unweighted_loss * self.cfg.weight,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        if teacher_consistency:
            mean_teacher_consistency = torch.stack(teacher_consistency).mean()
        else:
            mean_teacher_consistency = expanded.new_zeros(())
        total_pixels = ids.numel()
        valid_fraction = expanded.new_tensor(
            supervised_pixel_count / max(total_pixels, 1)
        )
        mean_cosine = (1.0 - unweighted_loss.detach()).clamp(-1.0, 1.0)
        logs = {
            "loss_semantic": loss.detach(),
            "loss_semantic_unweighted": unweighted_loss.detach(),
            "semantic_cosine": mean_cosine,
            "semantic_valid_fraction": valid_fraction,
            "semantic_weight_sum": total_weight.detach(),
            "semantic_instance_count": expanded.new_tensor(
                float(valid_instance_count)
            ),
            "semantic_instance_view_count": expanded.new_tensor(
                float(valid_instance_view_count)
            ),
            "semantic_teacher_cross_view_cosine": (
                mean_teacher_consistency.detach()
            ),
        }
        return loss, logs
