"""Elliptic 2D curvilinear grid generation (MPI + CPU torch + C++ kernels)."""

from .runner import (
    main,
    run_elliptic,
    run_elliptic_from_file,
    validate_elliptic_config,
)

__all__ = [
    "main",
    "run_elliptic",
    "run_elliptic_from_file",
    "validate_elliptic_config",
]
