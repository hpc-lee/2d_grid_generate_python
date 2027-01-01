"""Loader for the compiled pybind11 extension ``gridgen._core``."""

from __future__ import annotations

try:
    from . import _core
except ImportError as exc:  # pragma: no cover - depends on build state
    raise ImportError(
        "gridgen._core is not built. Run `python3 setup.py build_ext "
        "--inplace` from the repository root (or `bash src_cpp/build.sh`)."
    ) from exc

__all__ = ["_core"]
