"""Transfinite interpolation (TFI) initialization for the elliptic solver."""

from __future__ import annotations

import torch

from .grid import Bdry, GridData


def linear_tfi(gdcurv: GridData, bdry: Bdry) -> None:
    """Fill the whole local grid (including ghosts) by bilinear TFI."""
    nx, nz = gdcurv.nx, gdcurv.nz
    gni1, gnk1 = gdcurv.gni1, gdcurv.gnk1
    x2d, z2d = gdcurv.x2d, gdcurv.z2d
    nx_all, nz_all = bdry.nx_all, bdry.nz_all

    k_local = torch.arange(0, nz, dtype=torch.int32)
    i_local = torch.arange(0, nx, dtype=torch.int32)
    k_mesh, i_mesh = torch.meshgrid(k_local, i_local, indexing="ij")
    g_i = gni1 + i_mesh
    g_k = gnk1 + k_mesh
    g_i_idx = g_i.to(torch.long)
    g_k_idx = g_k.to(torch.long)

    # Match the reference implementation's FP64 interpolation weights.
    xi = g_i.to(torch.float64) / float(nx_all - 1)
    zt = g_k.to(torch.float64) / float(nz_all - 1)
    a0 = 1.0 - xi
    a1 = xi
    c0 = 1.0 - zt
    c1 = zt

    g_k_mask = (g_k >= 0) & (g_k < nz_all)
    U_x = torch.zeros_like(g_i, dtype=torch.float32)
    U_z = torch.zeros_like(g_i, dtype=torch.float32)
    U_x[g_k_mask] = (
        a0[g_k_mask] * bdry.bx1[g_k_idx[g_k_mask], 0]
        + a1[g_k_mask] * bdry.bx2[g_k_idx[g_k_mask], 0]
    ).to(torch.float32)
    U_z[g_k_mask] = (
        a0[g_k_mask] * bdry.bx1[g_k_idx[g_k_mask], 1]
        + a1[g_k_mask] * bdry.bx2[g_k_idx[g_k_mask], 1]
    ).to(torch.float32)

    g_i_mask = (g_i >= 0) & (g_i < nx_all)
    W_x = torch.zeros_like(g_i, dtype=torch.float32)
    W_z = torch.zeros_like(g_i, dtype=torch.float32)
    W_x[g_i_mask] = (
        c0[g_i_mask] * bdry.bz1[g_i_idx[g_i_mask], 0]
        + c1[g_i_mask] * bdry.bz2[g_i_idx[g_i_mask], 0]
    ).to(torch.float32)
    W_z[g_i_mask] = (
        c0[g_i_mask] * bdry.bz1[g_i_idx[g_i_mask], 1]
        + c1[g_i_mask] * bdry.bz2[g_i_idx[g_i_mask], 1]
    ).to(torch.float32)

    UW_x = (
        a0 * c0 * bdry.bx1[0, 0]
        + a0 * c1 * bdry.bx1[-1, 0]
        + a1 * c0 * bdry.bx2[0, 0]
        + a1 * c1 * bdry.bx2[-1, 0]
    )
    UW_z = (
        a0 * c0 * bdry.bx1[0, 1]
        + a0 * c1 * bdry.bx1[-1, 1]
        + a1 * c0 * bdry.bx2[0, 1]
        + a1 * c1 * bdry.bx2[-1, 1]
    )
    x2d[:, :] = (U_x - UW_x + W_x).to(torch.float32)
    z2d[:, :] = (U_z - UW_z + W_z).to(torch.float32)
