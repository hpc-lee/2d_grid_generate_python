"""2D curvilinear grid generation on CPU with Python, PyTorch and C++.

The package implements parabolic, hyperbolic, and elliptic grid generation,
plus post-processing and quality metrics.  Arrays are CPU torch tensors; hot
kernels are implemented in the pybind11 extension :mod:`gridgen._core`.
"""

from __future__ import annotations

__version__ = "0.2.0"
