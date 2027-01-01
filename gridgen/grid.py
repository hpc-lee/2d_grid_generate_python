"""Shared grid container and low-level tensor helpers."""

from __future__ import annotations

from typing import Optional

import torch


class GridData:
    """CPU torch-backed grid coordinates and decomposition metadata.

    Coordinates are stored in ``x2d`` and ``z2d`` with shape ``(nz, nx)`` and
    dtype ``torch.float32``.  The same container is used by the marching
    methods, the MPI elliptic solver, and post-processing.
    """

    def __init__(self, nx: int = 0, nz: int = 0):
        self.nx = int(nx)
        self.nz = int(nz)
        self.ni = self.nx
        self.nk = self.nz

        self.fname_part = "px0_pz0"
        self.gni1 = 0
        self.gnk1 = 0
        self.gni2 = max(self.ni - 1, 0)
        self.gnk2 = max(self.nk - 1, 0)
        self.total_nx = self.ni
        self.total_nz = self.nk

        self.ni1 = 0
        self.ni2 = max(self.ni - 1, 0)
        self.nk1 = 0
        self.nk2 = max(self.nk - 1, 0)

        self.x2d = torch.zeros((self.nz, self.nx), dtype=torch.float32)
        self.z2d = torch.zeros((self.nz, self.nx), dtype=torch.float32)
        self.x2d_tmp: Optional[torch.Tensor] = None
        self.z2d_tmp: Optional[torch.Tensor] = None
        self.step = torch.zeros((max(self.nz - 1, 0),), dtype=torch.float32)

def flip_coord_z(x2d: torch.Tensor, z2d: torch.Tensor) -> None:
    """Reverse the z (row) direction in place."""
    x2d.copy_(x2d.flip(0))
    z2d.copy_(z2d.flip(0))


def flip_step_z(step: torch.Tensor) -> None:
    """Reverse a 1-D step array in place."""
    step.copy_(step.flip(0))


def read_float_lines(path: str, expected: Optional[int], name: str) -> torch.Tensor:
    """Read one float per non-comment line and return an FP32 tensor."""
    try:
        with open(path, "r", encoding="utf-8") as fp:
            values = [
                float(line.strip())
                for line in fp
                if line.strip() and not line.lstrip().startswith("#")
            ]
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{name} file not found: {path}") from exc
    except OSError as exc:
        raise OSError(f"cannot read {name} file {path}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"invalid number in {name} file {path}: {exc}") from exc
    if expected is not None and len(values) != expected:
        raise ValueError(
            f"{name} file {path}: expected {expected} values, got {len(values)}"
        )
    return torch.tensor(values, dtype=torch.float32)


def read_coordinate_table(path: str, expected: int, name: str) -> torch.Tensor:
    """Read non-comment ``x z`` lines into a ``(expected, 2)`` FP32 tensor."""
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as fp:
            for line in fp:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) < 2:
                    raise ValueError(f"expected two numbers, got {stripped!r}")
                rows.append((float(parts[0]), float(parts[1])))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{name} file not found: {path}") from exc
    except OSError as exc:
        raise OSError(f"cannot read {name} file {path}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"invalid coordinate data in {path}: {exc}") from exc
    if len(rows) != expected:
        raise ValueError(
            f"{name} file {path}: expected {expected} coordinates, "
            f"got {len(rows)}"
        )
    return torch.tensor(rows, dtype=torch.float32)
