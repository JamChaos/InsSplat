from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


Reduction = Literal["none", "mean", "sum"]


def charbonnier_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-3,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Return the robust, differentiable Charbonnier photometric loss.

    The unreduced loss is ``sqrt((prediction - target)^2 + eps^2)`` and has
    the same shape as the inputs.  RGB tensors are expected to use the [0, 1]
    range, for which ``eps=1e-3`` is a conservative default.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            "prediction and target must have identical shapes, got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError(f"Unsupported reduction: {reduction}")

    loss = torch.sqrt((prediction - target).square() + eps**2)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


@dataclass
class InstanceFeatureBoundaryRgbLossCfg:
    weight: float = 0.05
    charbonnier_eps: float = 1e-3
    alpha_threshold: float = 0.05
    feature_threshold: float = 0.15
    feature_temperature: float = 0.05
    feature_width: int = 2
    feature_eps: float = 1e-6


class InstanceFeatureBoundaryRgbLoss(nn.Module):
    """Weight a robust RGB loss with boundaries from instance features.

    A four-neighbour cosine distance is computed from a pixel-aligned instance
    embedding. The embedding and resulting boundary score are detached, so RGB
    reconstruction gradients update the Gaussian/RGB path but cannot turn the
    instance representation into a color-edge detector.
    """

    def __init__(self, cfg: InstanceFeatureBoundaryRgbLossCfg) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.weight < 0.0:
            raise ValueError("weight must be non-negative")
        if cfg.charbonnier_eps <= 0.0:
            raise ValueError("charbonnier_eps must be positive")
        if not 0.0 <= cfg.alpha_threshold <= 1.0:
            raise ValueError("alpha_threshold must be in [0, 1]")
        if not 0.0 <= cfg.feature_threshold <= 2.0:
            raise ValueError("feature_threshold must be in [0, 2]")
        if cfg.feature_temperature <= 0.0:
            raise ValueError("feature_temperature must be positive")
        if cfg.feature_width < 0:
            raise ValueError("feature_width must be non-negative")
        if cfg.feature_eps <= 0.0:
            raise ValueError("feature_eps must be positive")

    @staticmethod
    def _flatten_optional_mask(
        mask: torch.Tensor,
        leading_shape: tuple[int, int],
        spatial_shape: tuple[int, int],
        name: str,
    ) -> torch.Tensor:
        if mask.ndim == 5:
            if mask.shape[2] != 1:
                raise ValueError(
                    f"{name} may only have a singleton channel dimension, "
                    f"got {tuple(mask.shape)}"
                )
            mask = mask.squeeze(2)
        if mask.ndim != 4:
            raise ValueError(
                f"{name} must have shape (B,V,H,W) or (B,V,1,H,W), "
                f"got {tuple(mask.shape)}"
            )
        if tuple(mask.shape[:2]) != leading_shape or tuple(mask.shape[-2:]) != spatial_shape:
            raise ValueError(
                f"{name} shape {tuple(mask.shape)} does not match expected "
                f"{(*leading_shape, *spatial_shape)}"
            )
        return mask

    @torch.no_grad()
    def boundary_scores(
        self,
        instance_features: torch.Tensor,
        alpha: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return continuous score, cosine distance, and valid-pixel mask.

        Shapes are ``(B,V,1,H,W)``.  The score is zero for a perfectly constant
        feature map and is dilated by ``feature_width`` pixels.
        """
        if instance_features.ndim != 5:
            raise ValueError(
                "instance_features must have shape (B,V,C,H,W), "
                f"got {tuple(instance_features.shape)}"
            )
        if instance_features.shape[2] <= 0:
            raise ValueError("instance feature dimension must be positive")

        raw = instance_features.detach().float()
        b, v, _, h, w = raw.shape
        finite = torch.isfinite(raw).all(dim=2)
        raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        nonzero = torch.linalg.vector_norm(raw, dim=2) > self.cfg.feature_eps
        valid = finite & nonzero

        if alpha is not None:
            alpha = self._flatten_optional_mask(
                alpha,
                leading_shape=(b, v),
                spatial_shape=(h, w),
                name="alpha",
            ).float()
            valid &= torch.isfinite(alpha)
            valid &= torch.nan_to_num(
                alpha, nan=0.0, posinf=0.0, neginf=0.0
            ) >= self.cfg.alpha_threshold

        feature = F.normalize(raw, p=2, dim=2, eps=self.cfg.feature_eps)
        distance = raw.new_zeros((b, v, 1, h, w))

        if w > 1:
            pair_valid = valid[..., 1:] & valid[..., :-1]
            horizontal = 1.0 - (
                feature[..., 1:] * feature[..., :-1]
            ).sum(dim=2, keepdim=True)
            horizontal = torch.where(
                pair_valid.unsqueeze(2),
                horizontal.clamp(0.0, 2.0),
                torch.zeros_like(horizontal),
            )
            distance[..., 1:] = torch.maximum(distance[..., 1:], horizontal)
            distance[..., :-1] = torch.maximum(distance[..., :-1], horizontal)

        if h > 1:
            pair_valid = valid[..., 1:, :] & valid[..., :-1, :]
            vertical = 1.0 - (
                feature[..., 1:, :] * feature[..., :-1, :]
            ).sum(dim=2, keepdim=True)
            vertical = torch.where(
                pair_valid.unsqueeze(2),
                vertical.clamp(0.0, 2.0),
                torch.zeros_like(vertical),
            )
            distance[..., 1:, :] = torch.maximum(
                distance[..., 1:, :], vertical
            )
            distance[..., :-1, :] = torch.maximum(
                distance[..., :-1, :], vertical
            )

        if self.cfg.feature_width > 0:
            distance = F.max_pool2d(
                distance.reshape(b * v, 1, h, w),
                kernel_size=2 * self.cfg.feature_width + 1,
                stride=1,
                padding=self.cfg.feature_width,
            ).reshape(b, v, 1, h, w)

        # Remove sigmoid's non-zero value at distance=0.  Consequently, a
        # perfectly constant feature map contributes no boundary RGB loss.
        baseline = torch.sigmoid(
            distance.new_tensor(
                -self.cfg.feature_threshold / self.cfg.feature_temperature
            )
        )
        score = torch.sigmoid(
            (distance - self.cfg.feature_threshold)
            / self.cfg.feature_temperature
        )
        score = ((score - baseline) / (1.0 - baseline).clamp_min(1e-6)).clamp(
            0.0, 1.0
        )
        valid_5d = valid.unsqueeze(2)
        score = score * valid_5d.float()
        return score.detach(), distance.detach(), valid_5d.detach()

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        instance_features: torch.Tensor,
        alpha: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        if prediction.shape != target.shape or prediction.ndim != 5:
            raise ValueError(
                "prediction and target must both have shape (B,V,C,H,W), got "
                f"{tuple(prediction.shape)} and {tuple(target.shape)}"
            )
        if prediction.shape[2] != 3:
            raise ValueError("RGB prediction must have three channels")
        if tuple(instance_features.shape[:2]) != tuple(prediction.shape[:2]):
            raise ValueError("instance features and RGB must share B,V dimensions")
        if tuple(instance_features.shape[-2:]) != tuple(prediction.shape[-2:]):
            raise ValueError("instance features and RGB must share spatial dimensions")

        score, distance, feature_valid = self.boundary_scores(
            instance_features,
            alpha=alpha,
        )
        b, v, _, h, w = prediction.shape
        rgb_finite = torch.isfinite(prediction).all(dim=2, keepdim=True)
        rgb_finite &= torch.isfinite(target).all(dim=2, keepdim=True)
        rgb_valid = rgb_finite
        if valid_mask is not None:
            valid_mask = self._flatten_optional_mask(
                valid_mask,
                leading_shape=(b, v),
                spatial_shape=(h, w),
                name="valid_mask",
            )
            rgb_valid &= valid_mask.unsqueeze(2) > 0.5

        boundary_valid = feature_valid & rgb_valid
        score = score * boundary_valid.float()
        prediction_safe = torch.nan_to_num(
            prediction.float(), nan=0.0, posinf=1.0, neginf=0.0
        )
        target_safe = torch.nan_to_num(
            target.float(), nan=0.0, posinf=1.0, neginf=0.0
        )
        pixel_loss = charbonnier_loss(
            prediction_safe,
            target_safe,
            eps=self.cfg.charbonnier_eps,
            reduction="none",
        ).mean(dim=2, keepdim=True)

        score_sum = score.sum()
        raw_boundary_loss = (pixel_loss * score).sum() / score_sum.clamp_min(
            self.cfg.feature_eps
        )
        differentiable_zero = prediction_safe.sum() * 0.0
        raw_boundary_loss = torch.where(
            score_sum > self.cfg.feature_eps,
            raw_boundary_loss,
            differentiable_zero,
        )
        loss = torch.nan_to_num(
            raw_boundary_loss * self.cfg.weight,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        rgb_valid_float = rgb_valid.float()
        boundary_valid_float = boundary_valid.float()
        rgb_valid_count = rgb_valid_float.sum().clamp_min(1.0)
        boundary_valid_count = boundary_valid_float.sum().clamp_min(1.0)
        global_charbonnier = (
            pixel_loss.detach() * rgb_valid_float
        ).sum() / rgb_valid_count
        logs = {
            "total": loss.detach(),
            "raw_boundary_charbonnier": raw_boundary_loss.detach(),
            "global_charbonnier": global_charbonnier.detach(),
            "boundary_to_global_ratio": (
                raw_boundary_loss.detach()
                / global_charbonnier.detach().clamp_min(self.cfg.feature_eps)
            ),
            "score_mean": score.detach().sum() / boundary_valid_count,
            "score_over_05_fraction": (
                ((score.detach() > 0.5) & boundary_valid).float().sum()
                / boundary_valid_count
            ),
            "feature_distance_mean": (
                (distance * boundary_valid_float).sum()
                / boundary_valid_count
            ),
            "valid_fraction": boundary_valid_float.sum()
            / max(boundary_valid.numel(), 1),
            "score_weight_sum": score_sum.detach(),
        }
        return loss, logs, score.detach(), boundary_valid.detach()
