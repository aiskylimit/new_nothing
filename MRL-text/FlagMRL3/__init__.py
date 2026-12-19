"""FlagMRL-3: Relational Self-Distillation on Orthogonal Flag Bases."""

from FlagMRL3.flagmrl_3 import (
    FlagMRL3Basis,
    orthogonal_distance,
    orthogonality_error,
    polar_retraction,
    resolve_dims,
)
from FlagMRL3.model import FlagMRL3TextModel, pool_hidden

__all__ = [
    "FlagMRL3Basis",
    "FlagMRL3TextModel",
    "orthogonal_distance",
    "orthogonality_error",
    "polar_retraction",
    "pool_hidden",
    "resolve_dims",
]
