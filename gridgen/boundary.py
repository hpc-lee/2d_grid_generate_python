"""Boundary preparation and arc-length stretching helpers."""

from __future__ import annotations

from typing import Optional

import torch

from .grid import GridData


def extend_abs_layer(bdry: torch.Tensor, dh: float, npoints: int,
                     num_pml: int) -> torch.Tensor:
    """Extend a boundary by ``num_pml`` geometric-symmetry layers at both ends."""
    if num_pml <= 0:
        return bdry
    if num_pml * 2 >= npoints:
        raise ValueError(
            f"num_pml={num_pml} is too large for {npoints} boundary points"
        )
    if dh == 0:
        raise ValueError("dh must be non-zero")
    coef = 0.7
    for i in range(num_pml - 1, -1, -1):
        dz = bdry[i + 2, 1] - bdry[i + 1, 1]
        slope = coef * dz / dh
        bdry[i, 0] = bdry[i + 1, 0] - dh
        bdry[i, 1] = bdry[i + 1, 1] - slope * dh

    for i in range(npoints - num_pml, npoints):
        dz = bdry[i - 1, 1] - bdry[i - 2, 1]
        slope = coef * dz / dh
        bdry[i, 0] = bdry[i - 1, 0] + dh
        bdry[i, 1] = bdry[i - 1, 1] + slope * dh
    return bdry


def arc_strech(A: float, bdry: torch.Tensor) -> torch.Tensor:
    """Stretch boundary points with an exponential arc-length distribution.

    The name keeps the historical spelling used by the configuration scripts.
    """
    npoints = bdry.shape[0]
    x0 = bdry[:, 0].clone()
    z0 = bdry[:, 1].clone()
    if npoints < 2:
        return bdry

    s = torch.zeros(npoints, dtype=bdry.dtype, device=bdry.device)
    for i in range(1, npoints):
        ds = torch.sqrt((x0[i] - x0[i - 1]) ** 2 +
                        (z0[i] - z0[i - 1]) ** 2)
        s[i] = s[i - 1] + ds
    if float(s[-1]) == 0.0:
        raise ValueError("cannot arc-stretch a zero-length boundary")
    u = s / s[-1]
    if A == 0.0:
        r_values = torch.linspace(0.0, 1.0, npoints, dtype=bdry.dtype)
    else:
        exp_a = torch.exp(torch.as_tensor(A, dtype=bdry.dtype))
        xi = torch.arange(npoints, dtype=bdry.dtype) / (npoints - 1)
        r_values = (torch.exp(A * xi) - 1.0) / (exp_a - 1.0)

    for i in range(1, npoints - 1):
        r = r_values[i]
        # Find the interval containing r, matching the historical search.
        matches = torch.nonzero((r >= u[:-1]) & (r < u[1:]), as_tuple=False)
        n = int(matches[0, 0]) if matches.numel() else 0
        du = u[n + 1] - u[n]
        ratio = (r - u[n]) / du if float(du) != 0.0 else torch.zeros_like(r)
        bdry[i, 0] = x0[n] + (x0[n + 1] - x0[n]) * ratio
        bdry[i, 1] = z0[n] + (z0[n + 1] - z0[n]) * ratio
    return bdry


def _arc_stretch_rows(gdcurv: GridData, arc_len: Optional[torch.Tensor],
                      along: str) -> None:
    if along == "z":
        outer = gdcurv.nx
        total_len = gdcurv.nz
    else:
        outer = gdcurv.nz
        total_len = gdcurv.nx
    if total_len < 2:
        return
    x2d, z2d = gdcurv.x2d, gdcurv.z2d
    if arc_len is None:
        arc_len = torch.linspace(0.0, 1.0, total_len, dtype=x2d.dtype)
    else:
        arc_len = arc_len.to(dtype=x2d.dtype, device=x2d.device).contiguous()
        if arc_len.numel() != total_len:
            raise ValueError(
                f"arc_len length {arc_len.numel()} does not match {total_len}"
            )
    if float(arc_len[-1]) == 0.0:
        raise ValueError("arc_len must not be all zeros")
    targets = arc_len[1:total_len - 1]
    for outer_idx in range(outer):
        if along == "z":
            x_line = x2d[:, outer_idx]
            z_line = z2d[:, outer_idx]
        else:
            x_line = x2d[outer_idx, :]
            z_line = z2d[outer_idx, :]
        dx = torch.diff(x_line)
        dz = torch.diff(z_line)
        s = torch.zeros(total_len, dtype=x_line.dtype, device=x_line.device)
        s[1:] = torch.cumsum(torch.sqrt(dx * dx + dz * dz), dim=0)
        if float(s[-1]) == 0.0:
            raise ValueError("cannot stretch a zero-length grid line")
        u = s / s[-1]
        indices = torch.searchsorted(u, targets, right=True) - 1
        indices = torch.clamp(indices, 0, total_len - 2)
        u_left = u[indices]
        u_right = u[indices + 1]
        du = u_right - u_left
        ratios = torch.where(
            du != 0, (targets - u_left) / du, torch.zeros_like(targets)
        )
        x_interp = x_line[indices] + ratios * (
            x_line[indices + 1] - x_line[indices]
        )
        z_interp = z_line[indices] + ratios * (
            z_line[indices + 1] - z_line[indices]
        )
        if along == "z":
            x2d[1:total_len - 1, outer_idx] = x_interp
            z2d[1:total_len - 1, outer_idx] = z_interp
        else:
            x2d[outer_idx, 1:total_len - 1] = x_interp
            z2d[outer_idx, 1:total_len - 1] = z_interp


def zt_arc_stretch(gdcurv: GridData,
                   arc_len: Optional[torch.Tensor] = None) -> None:
    """Arc-length stretching in the z direction (per grid line)."""
    _arc_stretch_rows(gdcurv, arc_len, "z")


def xi_arc_stretch(gdcurv: GridData,
                   arc_len: Optional[torch.Tensor] = None) -> None:
    """Arc-length stretching in the x direction (per grid line)."""
    _arc_stretch_rows(gdcurv, arc_len, "x")
