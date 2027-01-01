"""MPI runner for the elliptic grid generator."""

from __future__ import annotations

import argparse
import time
from argparse import Namespace
from typing import Any, Dict, Optional, Sequence, Tuple

from mpi4py import MPI

from ..config import (
    ConfigError,
    as_bool_int,
    as_int,
    load_config,
    require_keys,
)
from ..io import write_coord_file
from ..quality import cal_min_dist, grid_quality_check
from .dirichlet import diri_gene
from .grid import (
    grid_info_print,
    grid_info_reset,
    grid_info_set,
    grid_init_set,
    init_bdry,
    read_bdry,
)
from .higenstock import higen_gene
from .mpi import mympi_set
from .tfi import linear_tfi


def _method_config(cfgs: dict) -> Tuple[str, Dict[str, Any]]:
    method = cfgs.get("method")
    if isinstance(method, str):
        if method != "tfi":
            raise ConfigError(f"method: unsupported method {method!r}")
        return "tfi", {}
    if not isinstance(method, dict) or len(method) != 1:
        raise ConfigError(
            "method: expected an object with exactly one method "
            "('tfi', 'dirichlet', or 'higenstock')"
        )
    name, params = next(iter(method.items()))
    if name not in ("tfi", "dirichlet", "higenstock"):
        raise ConfigError(
            f"method: unsupported method {name!r}; expected 'tfi', "
            "'dirichlet', or 'higenstock'"
        )
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ConfigError(f"method.{name}: expected an object")
    return name, params


def validate_elliptic_config(cfgs: dict) -> Tuple[str, Dict[str, Any]]:
    require_keys(
        cfgs,
        (
            "number_of_grid_points_x",
            "number_of_grid_points_z",
            "number_of_mpiprocs_x",
            "number_of_mpiprocs_z",
            "geometry_input_file",
            "grid_export_dir",
            "method",
        ),
        "elliptic config",
    )
    as_int(cfgs["number_of_grid_points_x"], "number_of_grid_points_x", 3)
    as_int(cfgs["number_of_grid_points_z"], "number_of_grid_points_z", 3)
    as_int(cfgs["number_of_mpiprocs_x"], "number_of_mpiprocs_x", 1)
    as_int(cfgs["number_of_mpiprocs_z"], "number_of_mpiprocs_z", 1)
    as_bool_int(cfgs.get("grid_check", 0), "grid_check")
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
    name, params = _method_config(cfgs)
    if name in ("dirichlet", "higenstock"):
        require_keys(
            params, ("coef", "weight", "iter_err", "max_iter"), f"method.{name}"
        )
        if not isinstance(params["coef"], list) or len(params["coef"]) != 4:
            raise ConfigError(f"method.{name}.coef must be a list of 4 values")
        if not isinstance(params["weight"], list) or len(params["weight"]) != 2:
            raise ConfigError(f"method.{name}.weight must be a list of 2 values")
        if float(params["iter_err"]) <= 0:
            raise ConfigError(f"method.{name}.iter_err must be positive")
        if int(params["max_iter"]) < 1:
            raise ConfigError(f"method.{name}.max_iter must be >= 1")
    return name, params


def _print_config(cfgs: dict, method_name: str) -> None:
    print(f"number of total grid points x is {cfgs['number_of_grid_points_x']}")
    print(f"number of total grid points z is {cfgs['number_of_grid_points_z']}")
    print(f"number of mpi procs x is {cfgs['number_of_mpiprocs_x']}")
    print(f"number of mpi procs z is {cfgs['number_of_mpiprocs_z']}")
    print(f"input geometry file is \n {cfgs['geometry_input_file']}")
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
    print(f"method is {method_name}")
    if method_name in ("dirichlet", "higenstock"):
        params = cfgs["method"][method_name]
        print(f"coef:     {params['coef']}")
        print(f"weight:   {params['weight']}")
        print(f"iter_err: {params['iter_err']}")
        print(f"max_iter: {params['max_iter']}")


def run_elliptic(cfgs: dict, verbose: int = 0,
                 comm: Optional[MPI.Comm] = None) -> None:
    if comm is None:
        comm = MPI.COMM_WORLD
    method_name, _ = validate_elliptic_config(cfgs)
    myid = comm.Get_rank()
    size = comm.Get_size()
    if myid == 0 and verbose > 0:
        print(f"mpi size={size}")
        _print_config(cfgs, method_name)

    t_start = time.perf_counter()
    mympi = mympi_set(cfgs, myid, comm)
    gdcurv = grid_info_set(mympi, cfgs)
    mympi.init_buffers(gdcurv.nx, gdcurv.nz)
    if verbose > 0:
        for r in range(size):
            if myid == r:
                print(f"Rank {myid}: topoid = {mympi.topoid}")
                grid_info_print(gdcurv, myid)
            comm.Barrier()

    grid_init_set(gdcurv)
    bdry = init_bdry(cfgs)
    read_bdry(myid, bdry, cfgs["geometry_input_file"])
    linear_tfi(gdcurv, bdry)

    if method_name == "dirichlet":
        diri_gene(gdcurv, cfgs, mympi)
    elif method_name == "higenstock":
        higen_gene(gdcurv, cfgs, mympi)

    elapsed = time.perf_counter() - t_start
    if myid == 0:
        print("\n************************************")
        print(f"grid generate running time is :{elapsed} s")
        print("************************************\n")
        print("export coord to file ...")

    grid_info_reset(gdcurv, mympi)
    write_coord_file(gdcurv, cfgs["grid_export_dir"])

    indx_i, indx_k, dL_min = cal_min_dist(gdcurv)
    for r in range(size):
        if myid == r:
            print(
                f"rank = {myid}, dL_min_indx is (ni = {indx_i}, "
                f"nk = {indx_k}),dL_min_global is {dL_min}"
            )
        comm.Barrier()

    if int(cfgs.get("grid_check", 0)) == 1:
        if myid == 0:
            print("******************************************************")
            print("***** grid quality check and export quality data *****")
            print("******************************************************")
        grid_quality_check(gdcurv, cfgs)


def run_elliptic_from_file(config_path: str, verbose: int = 0,
                           comm: Optional[MPI.Comm] = None) -> None:
    if comm is None:
        comm = MPI.COMM_WORLD
    myid = comm.Get_rank()
    payload: Any = None
    if myid == 0:
        try:
            cfgs = load_config(config_path)
            validate_elliptic_config(cfgs)
            payload = ("ok", cfgs)
        except Exception as exc:  # broadcast a clean error to all ranks
            payload = ("error", f"{type(exc).__name__}: {exc}")
    status, data = comm.bcast(payload, root=0)
    if status != "ok":
        raise ConfigError(str(data))
    run_elliptic(data, verbose=verbose, comm=comm)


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
    run_elliptic_from_file(args.config_file, verbose=args.verbose)


if __name__ == "__main__":
    main()
