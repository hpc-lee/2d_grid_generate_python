"""Parabolic 2D curvilinear grid generation (CPU torch + C++ kernels)."""

from __future__ import annotations

import argparse
import time
from argparse import Namespace
from typing import Optional, Sequence

import torch

from .config import (
    ConfigError,
    as_bool_int,
    as_float,
    as_int,
    load_config,
    require_keys,
)
from .grid import (
    GridData,
    flip_coord_z,
    flip_step_z,
    read_coordinate_table,
    read_float_lines,
)
from .io import write_coord_file
from .kernels import _core
from .quality import cal_min_dist, grid_quality_check


def validate_parabolic_config(cfgs: dict) -> None:
    require_keys(
        cfgs,
        (
            "number_of_grid_points_x",
            "number_of_grid_points_z",
            "geometry_input_file",
            "step_input_file",
            "grid_export_dir",
            "coef",
            "t2b",
        ),
        "parabolic config",
    )
    as_int(cfgs["number_of_grid_points_x"], "number_of_grid_points_x", 3)
    as_int(cfgs["number_of_grid_points_z"], "number_of_grid_points_z", 3)
    as_float(cfgs["coef"], "coef")
    t2b = as_bool_int(cfgs["t2b"], "t2b")
    as_bool_int(cfgs.get("grid_check", 0), "grid_check")
    if t2b not in (0, 1):
        raise ConfigError("t2b must be 0 or 1")
    for key in (
        "check_orth",
        "check_jac",
        "check_ratio",
        "check_step_xi",
        "check_step_zt",
        "check_smooth_xi",
        "check_smooth_zt",
    ):
        if key in cfgs:
            as_bool_int(cfgs[key], key)


def init_parabolic_grid(cfgs: dict) -> GridData:
    validate_parabolic_config(cfgs)
    nx = as_int(cfgs["number_of_grid_points_x"], "number_of_grid_points_x", 3)
    nz = as_int(cfgs["number_of_grid_points_z"], "number_of_grid_points_z", 3)
    gdcurv = GridData(nx, nz)
    gdcurv.step = read_float_lines(
        cfgs["step_input_file"], nz - 1, "step"
    )
    coords = read_coordinate_table(
        cfgs["geometry_input_file"], 2 * nx, "parabolic geometry"
    )
    gdcurv.x2d[0, :] = coords[:nx, 0]
    gdcurv.z2d[0, :] = coords[:nx, 1]
    gdcurv.x2d[nz - 1, :] = coords[nx:, 0]
    gdcurv.z2d[nz - 1, :] = coords[nx:, 1]
    return gdcurv


def assign_bdry_coords(x2d: torch.Tensor, z2d: torch.Tensor,
                       nx: int, k: int) -> None:
    """Apply geometric-symmetry values at i=0 and i=nx-1 for layer ``k``."""
    x2d[k, 0] = 2.0 * x2d[k, 1] - x2d[k, 2]
    z2d[k, 0] = 2.0 * z2d[k, 1] - z2d[k, 2]
    x2d[k, nx - 1] = 2.0 * x2d[k, nx - 2] - x2d[k, nx - 3]
    z2d[k, nx - 1] = 2.0 * z2d[k, nx - 2] - z2d[k, nx - 3]


def para_gene_cpp(gdcurv: GridData, cfgs: dict, verbose: int = 0) -> None:
    """Generate the interior layers using the C++ predict/update kernels."""
    validate_parabolic_config(cfgs)
    nx, nz = gdcurv.nx, gdcurv.nz
    x2d, z2d = gdcurv.x2d, gdcurv.z2d
    step = gdcurv.step
    t2b = as_bool_int(cfgs["t2b"], "t2b")
    coef = as_float(cfgs["coef"], "coef")
    if t2b == 1:
        flip_coord_z(x2d, z2d)
        flip_step_z(step)

    var_th = torch.zeros((nx - 2, 7), dtype=torch.float32)
    x_pre = torch.zeros((nx, 2), dtype=torch.float32)
    z_pre = torch.zeros((nx, 2), dtype=torch.float32)
    step_len = torch.zeros(nz, dtype=torch.float32)
    # Sequential FP32 accumulation matches the original implementation.
    for k in range(1, nz):
        step_len[k] = step_len[k - 1] + step[k - 1]

    for k in range(1, nz - 1):
        if verbose > 0 and (k % 20 == 0 or k == nz - 2):
            print(f"layer {k}/{nz - 2}")
        _core.predict_point_cpp(
            x2d, z2d, nx, nz, k, t2b, coef, step_len, x_pre, z_pre
        )
        _core.update_point_cpp(x2d, z2d, var_th, nx, k, x_pre, z_pre)
        assign_bdry_coords(x2d, z2d, nx, k)

    if t2b == 1:
        flip_coord_z(x2d, z2d)


def cfgs_print(cfgs: dict) -> None:
    print(f"number of total grid points x is {cfgs['number_of_grid_points_x']}")
    print(f"number of total grid points z is {cfgs['number_of_grid_points_z']}")
    print(f"input geometry file is \n {cfgs['geometry_input_file']}")
    print(f"input step file is \n {cfgs['step_input_file']}")
    print(f"export grid dir is \n {cfgs['grid_export_dir']}")
    print("-------------------------------------------------------")
    for key, label in (
        ("check_orth", "orthogonality"),
        ("check_jac", "jacobi"),
        ("check_ratio", "ratio"),
        ("check_step_xi", "step xi"),
        ("check_step_zt", "step zt"),
        ("check_smooth_xi", "smooth xi"),
        ("check_smooth_zt", "smooth zt"),
    ):
        if int(cfgs.get(key, 0)) == 1:
            print(f"------- check grid {label} -------")
    print(f"coef is {cfgs['coef']}")
    if int(cfgs["t2b"]) == 1:
        print("top(bdry_2) to bottom(bdry_1)")
    else:
        print("bottom(bdry_1) to top(bdry_2)")


def run_parabolic(cfgs: dict, verbose: int = 0) -> GridData:
    validate_parabolic_config(cfgs)
    if verbose > 0:
        cfgs_print(cfgs)
    t_start = time.perf_counter()
    gdcurv = init_parabolic_grid(cfgs)
    para_gene_cpp(gdcurv, cfgs, verbose=verbose)
    elapsed = time.perf_counter() - t_start
    print("\n************************************")
    print(f"grid generate running time is :{elapsed} s")
    print("************************************\n")

    print("export coord to file ...")
    write_coord_file(gdcurv, cfgs["grid_export_dir"])
    indx_i, indx_k, dL_min = cal_min_dist(gdcurv)
    print(f"indx is ({indx_i},{indx_k}),dL_min_global is {dL_min}")
    if int(cfgs.get("grid_check", 0)) == 1:
        print("******************************************************")
        print("***** grid quality check and export quality data *****")
        print("******************************************************")
        grid_quality_check(gdcurv, cfgs)
    return gdcurv


def _parse_args(args: Optional[Sequence[str]] = None) -> Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config-file", type=str, required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args(args)


def main(args_: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(args_)
    cfgs = load_config(args.config_file)
    run_parabolic(cfgs, verbose=args.verbose)


if __name__ == "__main__":
    main()
