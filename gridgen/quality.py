"""Grid quality metrics implemented with CPU torch tensors."""

from __future__ import annotations

from typing import Tuple

import torch

from .grid import GridData
from .io import write_quality_file

QUALITY_NAMES = (
    "orth",
    "jacobi",
    "ratio",
    "step_xi",
    "step_zt",
    "smooth_xi",
    "smooth_zt",
)


def grid_quality_check(gdcurv: GridData, cfgs: dict) -> None:
    """Compute and export requested quality metrics for one grid/shard."""
    ni, nk = gdcurv.ni, gdcurv.nk
    x2d, z2d = gdcurv.x2d, gdcurv.z2d
    output_dir = cfgs["grid_export_dir"]
    var = torch.zeros((nk, ni), dtype=torch.float32)
    checks = (
        ("check_orth", "orth", lambda: cal_orth(var, x2d, z2d, ni, nk)),
        ("check_jac", "jacobi", lambda: cal_jacobi(var, x2d, z2d, ni, nk)),
        ("check_ratio", "ratio", lambda: cal_ratio(var, x2d, z2d, ni, nk)),
        ("check_step_xi", "step_xi", lambda: cal_step_x(var, x2d, z2d, ni)),
        ("check_step_zt", "step_zt", lambda: cal_step_z(var, x2d, z2d, nk)),
        (
            "check_smooth_xi",
            "smooth_xi",
            lambda: cal_smooth_x(var, x2d, z2d, ni),
        ),
        (
            "check_smooth_zt",
            "smooth_zt",
            lambda: cal_smooth_z(var, x2d, z2d, nk),
        ),
    )
    for key, name, calc in checks:
        if int(cfgs.get(key, 0)) == 1:
            calc()
            write_quality_file(gdcurv, var, output_dir, name)


def cal_orth(var: torch.Tensor, x2d: torch.Tensor, z2d: torch.Tensor,
             ni: int, nk: int) -> None:
    trans = 180.0 / torch.pi
    x_xi = x2d[:, 1:ni] - x2d[:, 0:ni - 1]
    z_xi = z2d[:, 1:ni] - z2d[:, 0:ni - 1]
    x_zt = x2d[1:nk, :] - x2d[0:nk - 1, :]
    z_zt = z2d[1:nk, :] - z2d[0:nk - 1, :]

    dot = (x_xi[:-1, :] * x_zt[:, :-1]) + (z_xi[:-1, :] * z_zt[:, :-1])
    len_xi = torch.sqrt(x_xi[:-1, :] ** 2 + z_xi[:-1, :] ** 2)
    len_zt = torch.sqrt(x_zt[:, :-1] ** 2 + z_zt[:, :-1] ** 2)
    denom = len_xi * len_zt
    cos_angle = torch.where(
        denom != 0, dot / denom, torch.zeros_like(dot)
    )
    cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
    angle = torch.acos(cos_angle) * trans
    var[:nk - 1, :ni - 1] = 90.0 - torch.abs(angle - 90.0)
    var[:, ni - 1] = var[:, ni - 2]
    var[nk - 1, :] = var[nk - 2, :]


def cal_jacobi(var: torch.Tensor, x2d: torch.Tensor, z2d: torch.Tensor,
               ni: int, nk: int) -> None:
    x_xi = x2d[:, 1:ni] - x2d[:, 0:ni - 1]
    z_xi = z2d[:, 1:ni] - z2d[:, 0:ni - 1]
    x_zt = x2d[1:nk, :] - x2d[0:nk - 1, :]
    z_zt = z2d[1:nk, :] - z2d[0:nk - 1, :]
    jacobian = (x_xi[:-1, :] * z_zt[:, :-1]) - (
        z_xi[:-1, :] * x_zt[:, :-1]
    )
    var[:-1, :-1] = jacobian
    var[:, ni - 1] = var[:, ni - 2]
    var[nk - 1, :] = var[nk - 2, :]


def cal_ratio(var: torch.Tensor, x2d: torch.Tensor, z2d: torch.Tensor,
              ni: int, nk: int) -> None:
    x_xi = x2d[:, 1:ni] - x2d[:, 0:ni - 1]
    z_xi = z2d[:, 1:ni] - z2d[:, 0:ni - 1]
    x_zt = x2d[1:nk, :] - x2d[0:nk - 1, :]
    z_zt = z2d[1:nk, :] - z2d[0:nk - 1, :]
    len_xi = torch.sqrt(x_xi[:-1, :] ** 2 + z_xi[:-1, :] ** 2)
    len_zt = torch.sqrt(x_zt[:, :-1] ** 2 + z_zt[:, :-1] ** 2)
    r1 = torch.where(len_zt != 0, len_xi / len_zt,
                     torch.zeros_like(len_xi))
    r2 = torch.where(len_xi != 0, len_zt / len_xi,
                     torch.zeros_like(len_zt))
    var[:nk - 1, :ni - 1] = torch.maximum(r1, r2)
    var[:, ni - 1] = var[:, ni - 2]
    var[nk - 1, :] = var[nk - 2, :]


def cal_step_x(var: torch.Tensor, x2d: torch.Tensor, z2d: torch.Tensor,
               ni: int) -> None:
    x_xi = x2d[:, 1:ni] - x2d[:, 0:ni - 1]
    z_xi = z2d[:, 1:ni] - z2d[:, 0:ni - 1]
    var[:, :ni - 1] = torch.sqrt(x_xi ** 2 + z_xi ** 2)
    var[:, ni - 1] = var[:, ni - 2]


def cal_step_z(var: torch.Tensor, x2d: torch.Tensor, z2d: torch.Tensor,
               nk: int) -> None:
    x_zt = x2d[1:nk, :] - x2d[0:nk - 1, :]
    z_zt = z2d[1:nk, :] - z2d[0:nk - 1, :]
    var[:nk - 1, :] = torch.sqrt(x_zt ** 2 + z_zt ** 2)
    var[nk - 1, :] = var[nk - 2, :]


def cal_smooth_x(var: torch.Tensor, x2d: torch.Tensor, z2d: torch.Tensor,
                 ni: int) -> None:
    x_xi1 = x2d[:, 1:ni - 1] - x2d[:, 0:ni - 2]
    z_xi1 = z2d[:, 1:ni - 1] - z2d[:, 0:ni - 2]
    x_xi2 = x2d[:, 2:ni] - x2d[:, 1:ni - 1]
    z_xi2 = z2d[:, 2:ni] - z2d[:, 1:ni - 1]
    len_xi1 = torch.sqrt(x_xi1 ** 2 + z_xi1 ** 2)
    len_xi2 = torch.sqrt(x_xi2 ** 2 + z_xi2 ** 2)
    r1 = torch.where(len_xi2 != 0, len_xi1 / len_xi2,
                     torch.zeros_like(len_xi1))
    r2 = torch.where(len_xi1 != 0, len_xi2 / len_xi1,
                     torch.zeros_like(len_xi2))
    var[:, 1:ni - 1] = torch.maximum(r1, r2)
    var[:, 0] = var[:, 1]
    var[:, ni - 1] = var[:, ni - 2]


def cal_smooth_z(var: torch.Tensor, x2d: torch.Tensor, z2d: torch.Tensor,
                 nk: int) -> None:
    x_zt1 = x2d[1:nk - 1, :] - x2d[0:nk - 2, :]
    z_zt1 = z2d[1:nk - 1, :] - z2d[0:nk - 2, :]
    x_zt2 = x2d[2:nk, :] - x2d[1:nk - 1, :]
    z_zt2 = z2d[2:nk, :] - z2d[1:nk - 1, :]
    len_zt1 = torch.sqrt(x_zt1 ** 2 + z_zt1 ** 2)
    len_zt2 = torch.sqrt(x_zt2 ** 2 + z_zt2 ** 2)
    r1 = torch.where(len_zt2 != 0, len_zt1 / len_zt2,
                     torch.zeros_like(len_zt1))
    r2 = torch.where(len_zt1 != 0, len_zt2 / len_zt1,
                     torch.zeros_like(len_zt2))
    var[1:nk - 1, :] = torch.maximum(r1, r2)
    var[0, :] = var[1, :]
    var[nk - 1, :] = var[nk - 2, :]


def dist_point2line_vectorized(x0: torch.Tensor, z0: torch.Tensor,
                               x1: torch.Tensor, z1: torch.Tensor,
                               x2: torch.Tensor, z2: torch.Tensor
                               ) -> torch.Tensor:
    A = z2 - z1
    B = x1 - x2
    C = -z1 * B - x1 * A
    numerator = torch.abs(A * x0 + B * z0 + C)
    denominator = torch.sqrt(A * A + B * B)
    if bool(torch.any(denominator < 1e-10)):
        count = int(torch.sum(denominator < 1e-10).item())
        raise ValueError(
            f"Found {count} points with zero denominator. This indicates "
            "coincident points p1 and p2 at these locations."
        )
    return numerator / denominator


def cal_min_dist(gdcurv: GridData) -> Tuple[int, int, float]:
    """Return the minimum effective grid spacing and its (i, k) index."""
    x2d, z2d = gdcurv.x2d, gdcurv.z2d
    ni, nk = gdcurv.ni, gdcurv.nk
    if ni < 3 or nk < 3:
        raise ValueError(
            f"cal_min_dist requires ni>=3 and nk>=3, got ({ni}, {nk})"
        )
    x0 = x2d[1:nk - 1, 1:ni - 1]
    z0 = z2d[1:nk - 1, 1:ni - 1]
    x_left = x2d[1:nk - 1, 0:ni - 2]
    z_left = z2d[1:nk - 1, 0:ni - 2]
    x_right = x2d[1:nk - 1, 2:ni]
    z_right = z2d[1:nk - 1, 2:ni]
    x_up = x2d[2:nk, 1:ni - 1]
    z_up = z2d[2:nk, 1:ni - 1]
    x_down = x2d[0:nk - 2, 1:ni - 1]
    z_down = z2d[0:nk - 2, 1:ni - 1]

    d1 = dist_point2line_vectorized(x0, z0, x_left, z_left, x_up, z_up)
    d2 = dist_point2line_vectorized(x0, z0, x_right, z_right, x_up, z_up)
    d3 = dist_point2line_vectorized(x0, z0, x_left, z_left, x_down, z_down)
    d4 = dist_point2line_vectorized(x0, z0, x_right, z_right, x_down, z_down)

    matrices = (d1, d2, d3, d4)
    minima = [float(torch.min(mat).item()) for mat in matrices]
    mat_idx = min(range(4), key=lambda idx: minima[idx])
    target = matrices[mat_idx]
    flat_idx = int(torch.argmin(target).item())
    width = target.shape[1]
    indx_k = flat_idx // width + 1
    indx_i = flat_idx % width + 1
    return int(indx_i), int(indx_k), float(minima[mat_idx])
