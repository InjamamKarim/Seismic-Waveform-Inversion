"""Models: shared physics-aligned conditioning, Track 1 Spatial cINN, Track 2 Adjoint-Guided CFM."""

from seismic_pi_inn.models.conditioning import PhysicsAlignedConditioner
from seismic_pi_inn.models.coupling import (
    ActNorm2d,
    BoundedLogitBijection,
    ConditionalAffineCoupling2d,
    HaarDownsample2d,
    Invertible1x1Conv2d,
    RationalQuadraticSplineCoupling2d,
)
from seismic_pi_inn.models.flow_matching import ConditionalFlowMatcher, ConditionalVelocityUNet
from seismic_pi_inn.models.spatial_cinn import SpatialConditionalINN

__all__ = [
    "ActNorm2d",
    "BoundedLogitBijection",
    "ConditionalAffineCoupling2d",
    "ConditionalFlowMatcher",
    "ConditionalVelocityUNet",
    "HaarDownsample2d",
    "Invertible1x1Conv2d",
    "PhysicsAlignedConditioner",
    "RationalQuadraticSplineCoupling2d",
    "SpatialConditionalINN",
]
