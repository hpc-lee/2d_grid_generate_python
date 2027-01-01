"""NetCDF input/output for grid coordinates and quality metrics."""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch
from netCDF4 import Dataset

from .grid import GridData


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()


def _write_attrs(ds: Dataset, gni1: int, gnk1: int, ni: int, nk: int) -> None:
    ds.setncattr(
        "global_index_of_first_physical_points",
        np.array([int(gni1), int(gnk1)], dtype=np.int32),
    )
    ds.setncattr(
        "count_of_physical_points", np.array([int(ni), int(nk)], dtype=np.int32)
    )


def write_coord_shard(output_dir: str, fname_part: str, x: torch.Tensor,
                      z: torch.Tensor, gni1: int, gnk1: int,
                      ni: int, nk: int) -> None:
    os.makedirs(output_dir, exist_ok=True)
    if x.shape != (nk, ni) or z.shape != (nk, ni):
        raise ValueError(
            f"coordinate shard shape mismatch: x={tuple(x.shape)}, "
            f"z={tuple(z.shape)}, expected ({nk}, {ni})"
        )
    path = os.path.join(output_dir, f"coord_{fname_part}.nc")
    with Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("k", nk)
        ds.createDimension("i", ni)
        x_var = ds.createVariable("x", "f4", ("k", "i"))
        z_var = ds.createVariable("z", "f4", ("k", "i"))
        _write_attrs(ds, gni1, gnk1, ni, nk)
        x_var[:, :] = _to_numpy(x)
        z_var[:, :] = _to_numpy(z)


def write_quality_shard(output_dir: str, fname_part: str, var: torch.Tensor,
                        gni1: int, gnk1: int, ni: int, nk: int,
                        var_name: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    if var.shape != (nk, ni):
        raise ValueError(
            f"quality array shape mismatch: {tuple(var.shape)} != ({nk}, {ni})"
        )
    path = os.path.join(output_dir, f"{var_name}_{fname_part}.nc")
    with Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("k", nk)
        ds.createDimension("i", ni)
        out = ds.createVariable(var_name, "f4", ("k", "i"))
        _write_attrs(ds, gni1, gnk1, ni, nk)
        out[:, :] = _to_numpy(var)


def write_coord_file(gdcurv: GridData, output_dir: str) -> None:
    """Write one grid/shard ``coord_{fname_part}.nc`` file."""
    write_coord_shard(
        output_dir,
        gdcurv.fname_part,
        gdcurv.x2d,
        gdcurv.z2d,
        gdcurv.gni1,
        gdcurv.gnk1,
        gdcurv.ni,
        gdcurv.nk,
    )


def write_quality_file(gdcurv: GridData, var: torch.Tensor, output_dir: str,
                       var_name: str) -> None:
    """Write one grid/shard quality file with the metric as variable name."""
    write_quality_shard(
        output_dir,
        gdcurv.fname_part,
        var,
        gdcurv.gni1,
        gdcurv.gnk1,
        gdcurv.ni,
        gdcurv.nk,
        var_name,
    )


def read_coord_shard(path: str) -> Tuple[torch.Tensor, torch.Tensor,
                                         Tuple[int, int], Tuple[int, int]]:
    """Read one coordinate shard and return tensors plus metadata."""
    try:
        with Dataset(path, "r") as ds:
            ds.set_auto_mask(False)
            try:
                global_index = ds.getncattr("global_index_of_first_physical_points")
                count_points = ds.getncattr("count_of_physical_points")
                x = torch.tensor(
                    np.asarray(ds.variables["x"][:]), dtype=torch.float32
                ).contiguous()
                z = torch.tensor(
                    np.asarray(ds.variables["z"][:]), dtype=torch.float32
                ).contiguous()
            except (KeyError, AttributeError) as exc:
                raise ValueError(
                    f"coord file {path} is missing required attribute/variable: {exc}"
                ) from exc
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"coord file not found: {path}") from exc
    except OSError as exc:
        raise OSError(f"cannot read coord file {path}: {exc}") from exc
    gni = (int(global_index[0]), int(global_index[1]))
    cnt = (int(count_points[0]), int(count_points[1]))
    if x.shape != (cnt[1], cnt[0]) or z.shape != (cnt[1], cnt[0]):
        raise ValueError(
            f"coord file {path}: data shape {tuple(x.shape)} does not match "
            f"count_of_physical_points={cnt}"
        )
    return x, z, gni, cnt
