"""Post-processing: read/merge/sample/stretch/quality/export 2D grids."""

from __future__ import annotations

import argparse
import json
import os
import time
from argparse import Namespace
from typing import Optional, Sequence

import torch

from .boundary import xi_arc_stretch, zt_arc_stretch
from .config import (
    ConfigError,
    as_bool_int,
    as_int,
    load_config,
    require_keys,
)
from .grid import GridData, read_float_lines
from .io import (
    read_coord_shard,
    write_coord_shard,
    write_quality_shard,
)
from .quality import (
    cal_jacobi,
    cal_min_dist,
    cal_orth,
    cal_ratio,
    cal_smooth_x,
    cal_smooth_z,
    cal_step_x,
    cal_step_z,
)


def _validate_input_grid_info(cfgs: dict, grid_key: str) -> None:
    require_keys(cfgs, (grid_key,), "post-process config")
    info = cfgs[grid_key]
    if not isinstance(info, dict):
        raise ConfigError(f"{grid_key}: expected an object")
    require_keys(
        info,
        (
            "number_of_grid_points",
            "number_of_mpiprocs_in",
            "grid_import_dir",
            "flag_stretch",
        ),
        grid_key,
    )
    pts = info["number_of_grid_points"]
    procs = info["number_of_mpiprocs_in"]
    if not isinstance(pts, list) or len(pts) != 2:
        raise ConfigError(f"{grid_key}.number_of_grid_points must be [nx, nz]")
    if not isinstance(procs, list) or len(procs) != 2:
        raise ConfigError(f"{grid_key}.number_of_mpiprocs_in must be [npx, npz]")
    as_int(pts[0], f"{grid_key}.number_of_grid_points[0]", 3)
    as_int(pts[1], f"{grid_key}.number_of_grid_points[1]", 3)
    as_int(procs[0], f"{grid_key}.number_of_mpiprocs_in[0]", 1)
    as_int(procs[1], f"{grid_key}.number_of_mpiprocs_in[1]", 1)
    as_bool_int(info["flag_stretch"], f"{grid_key}.flag_stretch")
    if int(info["flag_stretch"]) == 1:
        require_keys(
            info, ("stretch_direction", "stretch_file"),
            grid_key,
        )
        if info["stretch_direction"] not in ("x", "z"):
            raise ConfigError(
                f"{grid_key}.stretch_direction must be 'x' or 'z'"
            )


def read_import_coord(cfgs: dict) -> GridData:
    require_keys(cfgs, ("input_grid_number",), "post-process config")
    grid_count = as_int(cfgs["input_grid_number"], "input_grid_number", 1)
    if grid_count >= 2:
        require_keys(cfgs, ("merge_direction",), "post-process config")
        if cfgs["merge_direction"] not in ("x", "z"):
            raise ConfigError("merge_direction must be 'x' or 'z'")

    grids: list[GridData] = []
    for i in range(grid_count):
        grid_key = f"input_grid_info_{i}"
        _validate_input_grid_info(cfgs, grid_key)
        info = cfgs[grid_key]
        nx, nz = (int(v) for v in info["number_of_grid_points"])
        nprocx_in, nprocz_in = (int(v) for v in info["number_of_mpiprocs_in"])
        gdcurv = GridData(nx, nz)
        import_dir = info["grid_import_dir"]
        covered = torch.zeros((nz, nx), dtype=torch.bool)
        for kk in range(nprocz_in):
            for ii in range(nprocx_in):
                in_file = os.path.join(
                    import_dir, f"coord_px{ii}_pz{kk}.nc"
                )
                x, z, (gni1, gnk1), (ni, nk) = read_coord_shard(in_file)
                if gni1 < 0 or gnk1 < 0 or gni1 + ni > nx or gnk1 + nk > nz:
                    raise ValueError(
                        f"{in_file}: shard range ({gni1}:{gni1 + ni}, "
                        f"{gnk1}:{gnk1 + nk}) exceeds grid ({nx}, {nz})"
                    )
                gdcurv.x2d[gnk1:gnk1 + nk, gni1:gni1 + ni] = x
                gdcurv.z2d[gnk1:gnk1 + nk, gni1:gni1 + ni] = z
                covered[gnk1:gnk1 + nk, gni1:gni1 + ni] = True
        if not bool(covered.all()):
            raise ValueError(
                f"input grid {i}: shards do not cover all "
                f"{nx}x{nz} grid points"
            )
        if int(info["flag_stretch"]) == 1:
            arc_len = read_float_lines(info["stretch_file"], None, "arc_len")
            if info["stretch_direction"] == "z":
                if arc_len.numel() != nz:
                    raise ValueError(
                        f"{grid_key}: arc_len length {arc_len.numel()} != nz={nz}"
                    )
                zt_arc_stretch(gdcurv, arc_len)
            else:
                if arc_len.numel() != nx:
                    raise ValueError(
                        f"{grid_key}: arc_len length {arc_len.numel()} != nx={nx}"
                    )
                xi_arc_stretch(gdcurv, arc_len)
        grids.append(gdcurv)

    if grid_count == 1:
        return grids[0]

    merge_dir = cfgs["merge_direction"]
    if merge_dir == "x":
        ref_nz = grids[0].nz
        for idx, grid in enumerate(grids):
            if grid.nz != ref_nz:
                raise ValueError(
                    f"merge along x requires equal nz; grid {idx} has "
                    f"nz={grid.nz}, expected {ref_nz}"
                )
        total_nx = sum(g.nx for g in grids) - grid_count + 1
        total_nz = ref_nz
    else:
        ref_nx = grids[0].nx
        for idx, grid in enumerate(grids):
            if grid.nx != ref_nx:
                raise ValueError(
                    f"merge along z requires equal nx; grid {idx} has "
                    f"nx={grid.nx}, expected {ref_nx}"
                )
        total_nx = ref_nx
        total_nz = sum(g.nz for g in grids) - grid_count + 1

    merged = GridData(total_nx, total_nz)
    offset = 0
    for idx, grid in enumerate(grids):
        if idx > 0:
            offset -= 1  # shared boundary row/column
        if merge_dir == "x":
            gx0, gk0 = offset, 0
        else:
            gx0, gk0 = 0, offset
        merged.x2d[gk0:gk0 + grid.nz, gx0:gx0 + grid.nx] = grid.x2d
        merged.z2d[gk0:gk0 + grid.nz, gx0:gx0 + grid.nx] = grid.z2d
        offset += grid.nx if merge_dir == "x" else grid.nz
    return merged


def sample_interp(gdcurv: GridData, gdcurv_sample: GridData) -> None:
    nx, nz = gdcurv.nx, gdcurv.nz
    nx_sample, nz_sample = gdcurv_sample.nx, gdcurv_sample.nz
    x2d, z2d = gdcurv.x2d, gdcurv.z2d
    x_s, z_s = gdcurv_sample.x2d, gdcurv_sample.z2d

    u = torch.linspace(0.0, 1.0, nz, dtype=torch.float32)
    r_z = torch.linspace(0.0, 1.0, nz_sample, dtype=torch.float32)
    m_z = torch.searchsorted(u, r_z, right=True) - 1
    m_z = torch.clamp(m_z, 0, nz - 2)
    du = u[m_z + 1] - u[m_z]
    ratio_z = torch.where(
        du != 0, (r_z - u[m_z]) / du, torch.zeros_like(r_z)
    )
    x_s[:, :nx] = (
        x2d[m_z, :] + ratio_z.unsqueeze(1) * (
            x2d[m_z + 1, :] - x2d[m_z, :]
        )
    )
    z_s[:, :nx] = (
        z2d[m_z, :] + ratio_z.unsqueeze(1) * (
            z2d[m_z + 1, :] - z2d[m_z, :]
        )
    )

    v = torch.linspace(0.0, 1.0, nx, dtype=torch.float32)
    r_x = torch.linspace(0.0, 1.0, nx_sample, dtype=torch.float32)
    m_x = torch.searchsorted(v, r_x, right=True) - 1
    m_x = torch.clamp(m_x, 0, nx - 2)
    dv = v[m_x + 1] - v[m_x]
    ratio_x = torch.where(
        dv != 0, (r_x - v[m_x]) / dv, torch.zeros_like(r_x)
    )
    x_base = x_s[:, :nx].clone()
    z_base = z_s[:, :nx].clone()
    x_s[:, :] = (
        x_base[:, m_x] + ratio_x.unsqueeze(0) * (
            x_base[:, m_x + 1] - x_base[:, m_x]
        )
    )
    z_s[:, :] = (
        z_base[:, m_x] + ratio_x.unsqueeze(0) * (
            z_base[:, m_x + 1] - z_base[:, m_x]
        )
    )


def grid_sample(gdcurv: GridData, coefs) -> GridData:
    if not isinstance(coefs, list) or len(coefs) != 2:
        raise ConfigError("sample_factor must be a list of 2 integers")
    coef_x = as_int(coefs[0], "sample_factor[0]", 1)
    coef_z = as_int(coefs[1], "sample_factor[1]", 1)
    nx_sample = (gdcurv.nx - 1) * coef_x + 1
    nz_sample = (gdcurv.nz - 1) * coef_z + 1
    sample = GridData(nx_sample, nz_sample)
    sample_interp(gdcurv, sample)
    return sample


def write_coord_output(gdcurv: GridData, cfgs: dict) -> None:
    os.makedirs(cfgs["grid_export_dir"], exist_ok=True)
    write_coord_shard(
        cfgs["grid_export_dir"], "px0_pz0", gdcurv.x2d, gdcurv.z2d,
        0, 0, gdcurv.nx, gdcurv.nz,
    )


def quality_check_output(gdcurv: GridData, cfgs: dict) -> None:
    total_nx, total_nz = gdcurv.nx, gdcurv.nz
    x2d, z2d = gdcurv.x2d, gdcurv.z2d
    os.makedirs(cfgs["grid_export_dir"], exist_ok=True)
    var = torch.zeros((total_nz, total_nx), dtype=torch.float32)
    checks = (
        ("check_orth", "orth", lambda: cal_orth(var, x2d, z2d, total_nx, total_nz)),
        ("check_jac", "jacobi", lambda: cal_jacobi(var, x2d, z2d, total_nx, total_nz)),
        ("check_ratio", "ratio", lambda: cal_ratio(var, x2d, z2d, total_nx, total_nz)),
        ("check_step_xi", "step_xi", lambda: cal_step_x(var, x2d, z2d, total_nx)),
        ("check_step_zt", "step_zt", lambda: cal_step_z(var, x2d, z2d, total_nz)),
        ("check_smooth_xi", "smooth_xi", lambda: cal_smooth_x(var, x2d, z2d, total_nx)),
        ("check_smooth_zt", "smooth_zt", lambda: cal_smooth_z(var, x2d, z2d, total_nz)),
    )
    for key, name, calc in checks:
        if int(cfgs.get(key, 0)) != 1:
            continue
        calc()
        write_quality_shard(
            cfgs["grid_export_dir"], "px0_pz0", var,
            0, 0, total_nx, total_nz, name,
        )


def swap_xz(gdcurv: GridData, cfgs: dict) -> None:
    """Swap x/z coordinates and the direction-dependent configuration."""
    old_x, old_z = gdcurv.x2d, gdcurv.z2d
    gdcurv.x2d = old_z.transpose(0, 1).contiguous().clone()
    gdcurv.z2d = old_x.transpose(0, 1).contiguous().clone()
    gdcurv.nx, gdcurv.nz = gdcurv.nz, gdcurv.nx
    gdcurv.ni, gdcurv.nk = gdcurv.nk, gdcurv.ni
    gdcurv.total_nx, gdcurv.total_nz = gdcurv.total_nz, gdcurv.total_nx
    gdcurv.gni1, gdcurv.gnk1 = gdcurv.gnk1, gdcurv.gni1
    gdcurv.gni2, gdcurv.gnk2 = gdcurv.gnk2, gdcurv.gni2
    if "sample_factor" in cfgs:
        cfgs["sample_factor"] = list(cfgs["sample_factor"][::-1])
    print(f"applied x/z axis swap: grid now (nz={gdcurv.nz}, nx={gdcurv.nx})")


def validate_postprocess_config(cfgs: dict) -> None:
    require_keys(
        cfgs,
        (
            "input_grid_number",
            "flag_sample",
            "flag_swap_xz",
            "grid_export_dir",
        ),
        "post-process config",
    )
    grid_count = as_int(cfgs["input_grid_number"], "input_grid_number", 1)
    for i in range(grid_count):
        _validate_input_grid_info(cfgs, f"input_grid_info_{i}")
    if grid_count >= 2:
        require_keys(cfgs, ("merge_direction",), "post-process config")
        if cfgs["merge_direction"] not in ("x", "z"):
            raise ConfigError("merge_direction must be 'x' or 'z'")
    as_bool_int(cfgs["flag_sample"], "flag_sample")
    as_bool_int(cfgs["flag_swap_xz"], "flag_swap_xz")
    as_bool_int(cfgs.get("grid_check", 0), "grid_check")
    if int(cfgs["flag_sample"]) == 1:
        require_keys(cfgs, ("sample_factor",), "post-process config")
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


def cfgs_print(cfgs: dict) -> None:
    print("-" * 20 + " input grid info " + "-" * 20)
    print(f"input_grid_number is {cfgs['input_grid_number']}")
    for i in range(int(cfgs["input_grid_number"])):
        grid_key = f"input_grid_info_{i}"
        info = cfgs[grid_key]
        print(f"Information of the {i} grid:")
        print(f"number of grid points [nx, nz] is {info['number_of_grid_points']}")
        print(f"number of mpi procs [proc_x proc_z] is "
              f"{info['number_of_mpiprocs_in']}")
        print(f"grid import dir is {info['grid_import_dir']}")
        if int(info["flag_stretch"]) == 1:
            print(f"grid need stretch and stretch direction is "
                  f"{info['stretch_direction']}")
            print(f"stretch file is {info['stretch_file']}")
    print("-" * 20 + " output grid info " + "-" * 20)
    if int(cfgs["input_grid_number"]) >= 2:
        print(f"input grid number >= 2, need merge and merge direction is "
              f"{cfgs['merge_direction']}")
    if int(cfgs["flag_sample"]) == 1:
        print(f"sample_factor along x and z is {cfgs['sample_factor']}")
    print(f"grid export dir is {cfgs['grid_export_dir']}")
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


def run_postprocess(cfgs: dict, verbose: int = 0) -> GridData:
    validate_postprocess_config(cfgs)
    if verbose > 0:
        cfgs_print(cfgs)
    t_start = time.perf_counter()
    gdcurv = read_import_coord(cfgs)
    if int(cfgs["flag_swap_xz"]) == 1:
        swap_xz(gdcurv, cfgs)

    if int(cfgs["flag_sample"]) == 1:
        print("-" * 20 + " sample grid " + "-" * 20)
        out_grid = grid_sample(gdcurv, cfgs["sample_factor"])
        print("export coord to file ...")
        write_coord_output(out_grid, cfgs)
        if int(cfgs.get("grid_check", 0)) == 1:
            print("******************************************************")
            print("***** grid quality check and export quality data *****")
            print("******************************************************")
            quality_check_output(out_grid, cfgs)
        indx_i, indx_k, dL_min = cal_min_dist(out_grid)
        print(f"indx is ({indx_i},{indx_k}),dL_min_global is {dL_min}")
    else:
        print("-" * 20 + " not sample grid " + "-" * 20)
        out_grid = gdcurv
        print("export coord to file ...")
        write_coord_output(out_grid, cfgs)
        if int(cfgs.get("grid_check", 0)) == 1:
            print("******************************************************")
            print("***** grid quality check and export quality data *****")
            print("******************************************************")
            quality_check_output(out_grid, cfgs)
        indx_i, indx_k, dL_min = cal_min_dist(out_grid)
        print(f"indx is ({indx_i},{indx_k}),dL_min_global is {dL_min}")

    os.makedirs(cfgs["grid_export_dir"], exist_ok=True)
    draw_cfgs = {
        "number_of_grid_points_x": int(out_grid.nx),
        "number_of_grid_points_z": int(out_grid.nz),
        "grid_export_dir": cfgs["grid_export_dir"],
    }
    with open(os.path.join(cfgs["grid_export_dir"], "config.json"),
              "w", encoding="utf-8") as fp:
        json.dump(draw_cfgs, fp, indent=4)
    elapsed = time.perf_counter() - t_start
    print("\n************************************")
    print(f"grid generate running time is :{elapsed} s")
    print("************************************\n")
    return out_grid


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
    run_postprocess(cfgs, verbose=args.verbose)


if __name__ == "__main__":
    main()
