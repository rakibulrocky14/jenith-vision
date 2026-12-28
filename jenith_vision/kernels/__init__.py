"""Fused Triton & CUDA kernels for Jenith Vision."""

from .patch import get_ops, is_fused, patch_jenith, refresh_weights, set_fused, unpatch_jenith
from .patch3 import patch_jenith33
from .patch4 import patch_jenith34

__all__ = [
    "patch_jenith", "patch_jenith33", "patch_jenith34", "unpatch_jenith",
    "set_fused", "is_fused", "get_ops", "refresh_weights",
    "TrainStep", "AutoGraph", "optimize", "detect",
]


def __getattr__(name):
    if name in ("TrainStep", "AutoGraph", "GraphedInference", "GraphedTrainStep"):
        from . import graph
        return getattr(graph, name)
    if name in ("optimize", "detect", "calibrate", "self_check"):
        from . import auto
        return getattr(auto, name)
    raise AttributeError(name)
