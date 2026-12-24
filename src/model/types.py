from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor


@dataclass
class Gaussians:
    means: Float[Tensor, "batch gaussian dim"]
    covariances: Float[Tensor, "batch gaussian dim dim"]
    harmonics: Float[Tensor, "batch gaussian 3 d_sh"]
    opacities: Float[Tensor, "batch gaussian"]
    scales: Float[Tensor, "batch gaussian 3"]
    rotations: Float[Tensor, "batch gaussian 4"]
    # levels: Float[Tensor, "batch gaussian"]
    insfeatures: Float[Tensor, "batch gaussian d_insfeat"] = None
    # Open-vocabulary semantic feature carried by each Gaussian.  The dense
    # panoptic branch uses 64 channels, but the decoder intentionally keeps the
    # annotation symbolic so older checkpoints and ablations remain loadable.
    semfeatures: Float[Tensor, "batch gaussian d_semfeat"] = None
    # Shared panoptic-boundary confidence predicted upstream.  It is kept on
    # the Gaussian object so geometry/feature heads can consume the same signal.
    boundary_score: Float[Tensor, "batch gaussian 1"] = None
    # Activated, non-negative feature gate.  One channel is shared by instance
    # and semantic heads; two channels mean [instance_gate, semantic_gate].
    # None selects the legacy unnormalised feature-rendering behaviour.
    feature_gate: Float[Tensor, "batch gaussian n_feature_gate"] = None
    # Render-time isotropic scale multipliers with channels
    # [RGB, instance, semantic].  The learned base Gaussian scales remain
    # shared; only the covariance used by each task rasterizer is modified.
    scale_multiplier: Float[Tensor, "batch gaussian 3"] = None
