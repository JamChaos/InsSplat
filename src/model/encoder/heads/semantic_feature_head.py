"""Optional Uni3R-style open-vocabulary semantic feature branch.

This module intentionally has no hard dependency on Uni3R or LSeg at import
time.  A dense teacher can either be injected as an ``nn.Module`` or loaded
lazily with :func:`load_lseg_teacher` when the optional dependencies and a
checkpoint are available.

The active feature path mirrors Uni3R:

    frozen 512-D dense teacher feature -> learned 64-D reduction

The resulting 64-D feature is suitable for attaching to each Gaussian.  After
feature rasterization, :meth:`Uni3RSemanticFeatureHead.expand_rendered`
projects it back to the teacher space for cosine distillation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


__all__ = [
    "FrozenDenseFeatureTeacher",
    "LSegTeacherSpec",
    "SemanticTeacherUnavailableError",
    "Uni3RSemanticFeatureHead",
    "load_lseg_teacher",
    "semantic_cosine_loss",
]


class SemanticTeacherUnavailableError(RuntimeError):
    """Raised when an optional dense semantic teacher cannot be constructed."""


@dataclass(frozen=True)
class LSegTeacherSpec:
    """Lazy construction information for an Uni3R-compatible LSeg teacher.

    The default class path is the wrapper used by Uni3R.  The package must be
    importable (for example through ``PYTHONPATH``), and its lang-seg submodule
    must be initialized.  No network download is attempted by this module.

    Args:
        checkpoint_path: Local LSeg checkpoint, such as ``demo_e200.ckpt``.
        class_path: Fully qualified teacher class.  It must expose the factory
            named by ``factory_method`` and the resulting module must expose an
            ``extract_features(images)`` method.
        factory_method: Class method used to load the local checkpoint.
        factory_kwargs: Extra keyword arguments passed to the factory.  Uni3R
            commonly uses ``{"half_res": True}``.
        force_offline_backbone_init: Build the timm image backbone with
            pretrained=False before loading the complete local LSeg checkpoint,
            avoiding an unnecessary network download.
    """

    checkpoint_path: str

    class_path: str = "uni3r.lseg.LSegFeatureExtractor"
    factory_method: str = "from_pretrained"
    factory_kwargs: Mapping[str, Any] = field(
        default_factory=lambda: {"half_res": True}
    )

    force_offline_backbone_init: bool = True


def load_lseg_teacher(spec: LSegTeacherSpec) -> nn.Module:
    """Load an optional LSeg teacher without creating an import-time dependency.

    This function deliberately requires a local checkpoint and never downloads
    weights.  It returns an unfrozen module; ``FrozenDenseFeatureTeacher`` (or
    ``Uni3RSemanticFeatureHead``) applies the frozen/eval policy.
    """

    checkpoint = Path(spec.checkpoint_path).expanduser()
    if not checkpoint.is_file():
        raise SemanticTeacherUnavailableError(
            "LSeg teacher checkpoint was not found at "
            f"'{checkpoint}'. Keep the semantic branch disabled, pass an "
            "already constructed teacher, or provide a valid local checkpoint."
        )

    try:
        module_name, class_name = spec.class_path.rsplit(".", 1)
    except ValueError as exc:
        raise SemanticTeacherUnavailableError(
            f"Invalid teacher class path '{spec.class_path}'. Expected "
            "'<python.module>.<ClassName>'."
        ) from exc

    try:
        module = import_module(module_name)
    except Exception as exc:
        raise SemanticTeacherUnavailableError(
            f"Could not import optional LSeg teacher module '{module_name}'. "
            "Install/initialize lang-seg and make the Uni3R package importable, "
            "or inject a compatible teacher module directly. Original error: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    teacher_cls = getattr(module, class_name, None)
    if teacher_cls is None:
        raise SemanticTeacherUnavailableError(
            f"Module '{module_name}' has no class '{class_name}'."
        )

    factory = getattr(teacher_cls, spec.factory_method, None)
    if factory is None or not callable(factory):
        raise SemanticTeacherUnavailableError(
            f"Teacher class '{spec.class_path}' has no callable "
            f"'{spec.factory_method}'."
        )

    original_create_model = None
    timm_module = None
    if spec.force_offline_backbone_init:
        try:
            timm_module = import_module("timm")
            original_create_model = timm_module.create_model

            def create_model_offline(*args: Any, **kwargs: Any):
                kwargs["pretrained"] = False
                return original_create_model(*args, **kwargs)

            timm_module.create_model = create_model_offline
        except Exception as exc:
            raise SemanticTeacherUnavailableError(
                "Could not prepare offline timm initialization for LSeg."
            ) from exc

    try:
        teacher = factory(str(checkpoint), **dict(spec.factory_kwargs))
    except Exception as exc:
        raise SemanticTeacherUnavailableError(
            f"Failed to construct LSeg teacher '{spec.class_path}' from "
            f"'{checkpoint}'. Original error: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        if timm_module is not None and original_create_model is not None:
            timm_module.create_model = original_create_model

    if not isinstance(teacher, nn.Module):
        raise SemanticTeacherUnavailableError(
            f"Teacher factory returned {type(teacher)!r}, expected nn.Module."
        )
    return teacher


class FrozenDenseFeatureTeacher(nn.Module):
    """Frozen wrapper for a dense 2D feature teacher.

    The wrapper keeps the teacher in eval mode even when the enclosing model is
    switched to ``train()``.  Extraction uses ``torch.no_grad`` (rather than
    ``inference_mode``) so the resulting tensor can safely be consumed by a
    trainable reduction convolution.

    Inputs may be ``[B, V, 3, H, W]`` or flattened ``[N, 3, H, W]``.  For 5-D
    inputs, ``view_chunk_size`` limits the number of views processed at once
    while preserving ``[B, V, ...]`` ordering.  The teacher is intentionally
    kept out of this wrapper's ``state_dict`` so a frozen CLIP/LSeg model does
    not silently inflate every AnySplat checkpoint; it is moved with the
    wrapper and must be reconstructed from its own checkpoint at startup.
    """

    def __init__(
        self,
        teacher: nn.Module,
        *,
        feature_dim: int = 512,
        extract_method: str = "extract_features",
        preprocess: Optional[Callable[[Tensor], Tensor]] = None,
        input_size_multiple: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not isinstance(teacher, nn.Module):
            raise TypeError(f"teacher must be nn.Module, got {type(teacher)!r}")
        if not hasattr(teacher, extract_method):
            raise AttributeError(
                f"Teacher {type(teacher).__name__} does not expose "
                f"'{extract_method}(images)'."
            )

        # A frozen teacher is an external training dependency rather than an
        # AnySplat checkpoint payload.  Keep it unregistered so recursive
        # state_dict() and optimizer discovery exclude hundreds of millions of
        # fixed parameters.  _apply() below still follows parent device/dtype
        # moves.
        object.__setattr__(self, "_teacher", teacher)
        self.feature_dim = int(feature_dim)
        self.extract_method = extract_method
        self.preprocess = preprocess
        if input_size_multiple is not None and input_size_multiple <= 0:
            raise ValueError("input_size_multiple must be positive or None.")
        self.input_size_multiple = input_size_multiple
        self._freeze_teacher()

    @property
    def teacher(self) -> nn.Module:
        return self._teacher

    def _apply(
        self,
        fn: Callable[[Tensor], Tensor],
        recurse: bool = True,
    ) -> "FrozenDenseFeatureTeacher":
        super()._apply(fn, recurse=recurse)
        self.teacher._apply(fn, recurse=recurse)
        return self

    def _freeze_teacher(self) -> None:
        self.teacher.eval()
        self.teacher.requires_grad_(False)

    def train(self, mode: bool = True) -> "FrozenDenseFeatureTeacher":
        super().train(mode)
        # super().train(mode) recursively changes child modules, so restore the
        # teacher immediately.  The wrapper itself still reports the requested
        # mode, which is useful when it lives inside a trainable parent module.
        self._freeze_teacher()
        return self

    def _extract_batch(self, images: Tensor) -> Tensor:
        if self.preprocess is not None:
            images = self.preprocess(images)

        original_height, original_width = images.shape[-2:]
        padded_height, padded_width = original_height, original_width
        if self.input_size_multiple is not None:
            multiple = self.input_size_multiple
            pad_height = (-original_height) % multiple
            pad_width = (-original_width) % multiple
            if pad_height or pad_width:
                images = F.pad(
                    images,
                    (0, pad_width, 0, pad_height),
                    mode="replicate",
                )
                padded_height, padded_width = images.shape[-2:]

        extract = getattr(self.teacher, self.extract_method)
        self.teacher.eval()
        with torch.no_grad():
            features = extract(images)

        if not isinstance(features, Tensor):
            raise TypeError(
                f"Teacher '{self.extract_method}' must return a Tensor, got "
                f"{type(features)!r}. Wrap the teacher with an output selector "
                "before passing it here."
            )
        if features.ndim != 4:
            raise ValueError(
                "Dense teacher must return [N, C, H, W], got "
                f"shape {tuple(features.shape)}."
            )
        if features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} teacher channels, got "
                f"{features.shape[1]}."
            )

        # LSeg's ViT/DPT path needs an even patch grid. Only the frozen
        # teacher sees the padded image; crop its dense output back to the
        # original AnySplat field of view so geometry and intrinsics stay put.
        if (padded_height, padded_width) != (original_height, original_width):
            feature_height, feature_width = features.shape[-2:]
            crop_height = (
                original_height * feature_height + padded_height - 1
            ) // padded_height
            crop_width = (
                original_width * feature_width + padded_width - 1
            ) // padded_width
            features = features[..., :crop_height, :crop_width]
        return features.detach()

    def forward(
        self,
        images: Tensor,
        *,
        view_chunk_size: Optional[int] = None,
    ) -> Tensor:
        if images.ndim not in (4, 5):
            raise ValueError(
                "images must be [N,3,H,W] or [B,V,3,H,W], got "
                f"shape {tuple(images.shape)}."
            )
        if images.shape[-3] != 3:
            raise ValueError(
                f"Expected RGB images with 3 channels, got {images.shape[-3]}."
            )
        if view_chunk_size is not None and view_chunk_size <= 0:
            raise ValueError("view_chunk_size must be positive or None.")

        if images.ndim == 4:
            chunk_size = view_chunk_size or images.shape[0]
            chunks = [
                self._extract_batch(images[start : start + chunk_size])
                for start in range(0, images.shape[0], chunk_size)
            ]
            return torch.cat(chunks, dim=0)

        batch, views, channels, height, width = images.shape
        chunk_size = view_chunk_size or views
        outputs = []
        for start in range(0, views, chunk_size):
            end = min(start + chunk_size, views)
            chunk = images[:, start:end].reshape(
                batch * (end - start), channels, height, width
            )
            features = self._extract_batch(chunk)
            outputs.append(
                features.reshape(
                    batch,
                    end - start,
                    self.feature_dim,
                    features.shape[-2],
                    features.shape[-1],
                )
            )
        return torch.cat(outputs, dim=1)


def _flatten_views(features: Tensor) -> Tuple[Tensor, Optional[Tuple[int, int]]]:
    if features.ndim == 4:
        return features, None
    if features.ndim == 5:
        batch, views = features.shape[:2]
        return features.reshape(batch * views, *features.shape[2:]), (batch, views)
    raise ValueError(
        "features must be [N,C,H,W] or [B,V,C,H,W], got "
        f"shape {tuple(features.shape)}."
    )


def _restore_views(
    features: Tensor,
    view_shape: Optional[Tuple[int, int]],
) -> Tensor:
    if view_shape is None:
        return features
    batch, views = view_shape
    return features.reshape(batch, views, *features.shape[1:])


def _resize_2d(
    features: Tensor,
    target_size: Optional[Sequence[int]],
) -> Tensor:
    if target_size is None:
        return features
    if len(target_size) != 2:
        raise ValueError(f"target_size must contain (H,W), got {target_size!r}.")
    size = (int(target_size[0]), int(target_size[1]))
    if features.shape[-2:] == size:
        return features
    return F.interpolate(features, size=size, mode="bilinear", align_corners=False)


class Uni3RSemanticFeatureHead(nn.Module):
    """Trainable 512-D teacher <-> compact Gaussian semantic adapters.

    Args:
        teacher: Optional constructed dense teacher.  If omitted, precomputed
            teacher features may still be supplied to :meth:`forward`.
        teacher_dim: Dense teacher feature dimension (512 for Uni3R LSeg).
        semantic_dim: Compact Gaussian feature dimension (64 in Uni3R).
        teacher_preprocess: Optional callable applied to each 4-D teacher image
            batch.  No image normalization is guessed by default.
    """

    def __init__(
        self,
        *,
        teacher: Optional[nn.Module] = None,
        teacher_dim: int = 512,
        semantic_dim: int = 64,
        teacher_extract_method: str = "extract_features",
        teacher_preprocess: Optional[Callable[[Tensor], Tensor]] = None,
        teacher_input_size_multiple: Optional[int] = None,
    ) -> None:
        super().__init__()
        if teacher_dim <= 0 or semantic_dim <= 0:
            raise ValueError("teacher_dim and semantic_dim must be positive.")

        self.teacher_dim = int(teacher_dim)
        self.semantic_dim = int(semantic_dim)

        self.teacher_encoder: Optional[FrozenDenseFeatureTeacher]
        if teacher is None:
            self.teacher_encoder = None
        else:
            self.teacher_encoder = FrozenDenseFeatureTeacher(
                teacher,
                feature_dim=self.teacher_dim,
                extract_method=teacher_extract_method,
                preprocess=teacher_preprocess,
                input_size_multiple=teacher_input_size_multiple,
            )

        self.teacher_reduction = nn.Conv2d(
            self.teacher_dim, self.semantic_dim, kernel_size=1
        )

        self.feature_expansion = nn.Conv2d(
            self.semantic_dim, self.teacher_dim, kernel_size=1
        )

    @classmethod
    def from_lseg_spec(
        cls,
        spec: LSegTeacherSpec,
        **kwargs: Any,
    ) -> "Uni3RSemanticFeatureHead":
        """Construct the head and lazily load a local Uni3R-style LSeg teacher."""

        return cls(teacher=load_lseg_teacher(spec), **kwargs)

    @property
    def has_teacher(self) -> bool:
        return self.teacher_encoder is not None

    def train(self, mode: bool = True) -> "Uni3RSemanticFeatureHead":
        super().train(mode)
        if self.teacher_encoder is not None:
            self.teacher_encoder.train(mode)
        return self

    def extract_teacher_features(
        self,
        images: Tensor,
        *,
        view_chunk_size: Optional[int] = None,
    ) -> Tensor:
        if self.teacher_encoder is None:
            raise SemanticTeacherUnavailableError(
                "This semantic head has no dense teacher. Construct it with "
                "teacher=<module>, use from_lseg_spec(...), or supply cached "
                "teacher_features directly to forward()."
            )
        return self.teacher_encoder(images, view_chunk_size=view_chunk_size)

    def reduce_teacher_features(
        self,
        teacher_features: Tensor,
        *,
        target_size: Optional[Sequence[int]] = None,
    ) -> Tensor:
        flat, view_shape = _flatten_views(teacher_features)
        if flat.shape[1] != self.teacher_dim:
            raise ValueError(
                f"Expected {self.teacher_dim} teacher channels, got {flat.shape[1]}."
            )
        reduced = self.teacher_reduction(flat)
        reduced = _resize_2d(reduced, target_size)
        return _restore_views(reduced, view_shape)

    def forward(
        self,
        *,
        images: Optional[Tensor] = None,
        teacher_features: Optional[Tensor] = None,
        target_size: Optional[Sequence[int]] = None,
        view_chunk_size: Optional[int] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Build compact per-pixel/per-Gaussian semantic features.

        Returns:
            ``(semantic_features, teacher_features)`` where semantic features
            follow the teacher's 4-D/5-D layout and have ``semantic_dim``
            channels. The second output is useful for caching or logging.
        """

        if teacher_features is None:
            if images is None:
                raise ValueError(
                    "Semantic features require images or precomputed teacher_features."
                )
            teacher_features = self.extract_teacher_features(
                images, view_chunk_size=view_chunk_size
            )

        if target_size is None and images is not None:
            target_size = images.shape[-2:]
        semantic_features = self.reduce_teacher_features(
            teacher_features, target_size=target_size
        )
        return semantic_features, teacher_features

    def expand_rendered(
        self,
        rendered_semantic_features: Tensor,
        *,
        target_size: Optional[Sequence[int]] = None,
        default_scale_factor: float = 0.5,
    ) -> Tensor:
        """Project rendered compact features back to the 512-D teacher space.

        When no target size is supplied, the Uni3R default of half-resolution
        teacher features is used.
        """

        flat, view_shape = _flatten_views(rendered_semantic_features)
        if flat.shape[1] != self.semantic_dim:
            raise ValueError(
                f"Expected {self.semantic_dim} rendered semantic channels, got "
                f"{flat.shape[1]}."
            )
        if target_size is None:
            if default_scale_factor <= 0:
                raise ValueError("default_scale_factor must be positive.")
            flat = F.interpolate(
                flat,
                scale_factor=default_scale_factor,
                mode="bilinear",
                align_corners=False,
                recompute_scale_factor=False,
            )
        else:
            flat = _resize_2d(flat, target_size)
        expanded = self.feature_expansion(flat)
        return _restore_views(expanded, view_shape)

    @torch.no_grad()
    def decode_open_vocabulary(
        self,
        rendered_semantic_features: Tensor,
        labels: Sequence[str] | str,
    ) -> Tensor:
        """Decode rendered semantic features with LSeg's matching text encoder.

        This intentionally delegates text tokenization and logit scaling to the
        loaded Uni3R/LSeg teacher instead of constructing a separate CLIP model.
        The returned logits preserve a possible [B,V,...] layout.
        """

        if self.teacher_encoder is None:
            raise SemanticTeacherUnavailableError(
                "Open-vocabulary decoding requires the configured LSeg teacher."
            )
        teacher = self.teacher_encoder.teacher
        decode = getattr(teacher, "decode_feature", None)
        if decode is None or not callable(decode):
            raise SemanticTeacherUnavailableError(
                f"Teacher {type(teacher).__name__} has no decode_feature method."
            )

        expanded = self.expand_rendered(rendered_semantic_features)
        flat, view_shape = _flatten_views(expanded)
        logits = decode(flat, labelset=labels)
        if not isinstance(logits, Tensor) or logits.ndim != 4:
            raise TypeError(
                "LSeg decode_feature must return [N,C,H,W], got "
                f"{type(logits)!r} with shape "
                f"{getattr(logits, 'shape', None)}."
            )
        return _restore_views(logits, view_shape)

    def distillation_loss(
        self,
        rendered_semantic_features: Tensor,
        target_teacher_features: Tensor,
        *,
        valid_mask: Optional[Tensor] = None,
        reduction: str = "mean",
    ) -> Tensor:
        """Expand a rendered 64-D map and apply target-view cosine distillation."""

        expanded = self.expand_rendered(
            rendered_semantic_features,
            target_size=target_teacher_features.shape[-2:],
        )
        return semantic_cosine_loss(
            expanded,
            target_teacher_features,
            valid_mask=valid_mask,
            reduction=reduction,
        )


def semantic_cosine_loss(
    predicted_features: Tensor,
    target_features: Tensor,
    *,
    valid_mask: Optional[Tensor] = None,
    reduction: str = "mean",
    eps: float = 1e-6,
) -> Tensor:
    """Cosine feature distillation for 4-D or view-aware 5-D feature maps."""

    if predicted_features.shape != target_features.shape:
        raise ValueError(
            "predicted_features and target_features must have identical shapes, "
            f"got {tuple(predicted_features.shape)} and "
            f"{tuple(target_features.shape)}."
        )
    if predicted_features.ndim not in (4, 5):
        raise ValueError(
            "Expected [N,C,H,W] or [B,V,C,H,W], got "
            f"shape {tuple(predicted_features.shape)}."
        )
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("reduction must be 'mean', 'sum', or 'none'.")

    channel_dim = 1 if predicted_features.ndim == 4 else 2
    loss_map = 1.0 - F.cosine_similarity(
        predicted_features.float(),
        target_features.detach().float(),
        dim=channel_dim,
        eps=eps,
    )

    if valid_mask is not None:
        if valid_mask.shape != loss_map.shape:
            raise ValueError(
                f"valid_mask shape {tuple(valid_mask.shape)} must match cosine "
                f"loss map shape {tuple(loss_map.shape)}."
            )
        valid = valid_mask.to(device=loss_map.device, dtype=torch.bool)
        if reduction == "none":
            return loss_map.masked_fill(~valid, 0.0)
        selected = loss_map[valid]
        if selected.numel() == 0:
            return loss_map.sum() * 0.0
        return selected.mean() if reduction == "mean" else selected.sum()

    if reduction == "none":
        return loss_map
    return loss_map.mean() if reduction == "mean" else loss_map.sum()
