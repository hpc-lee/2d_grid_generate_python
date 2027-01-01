"""Grid decomposition, boundary files, and source arrays for the elliptic solver."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from mpi4py import MPI

from ..config import as_int, require_keys
from ..grid import GridData


def grid_info_set(mympi, cfgs: dict) -> GridData:
    """Set up local grid decomposition including one ghost layer per side."""
    require_keys(
        cfgs,
        (
            "number_of_grid_points_x",
            "number_of_grid_points_z",
            "number_of_mpiprocs_x",
            "number_of_mpiprocs_z",
        ),
        "elliptic config",
    )
    total_nx = as_int(cfgs["number_of_grid_points_x"], "number_of_grid_points_x", 3)
    total_nz = as_int(cfgs["number_of_grid_points_z"], "number_of_grid_points_z", 3)
    if mympi.nprocx < 1 or mympi.nprocz < 1:
        raise ValueError("number_of_mpiprocs_x/z must be positive")

    gdcurv = GridData()
    gdcurv.total_nx = total_nx
    gdcurv.total_nz = total_nz

    nx_et = total_nx - 2
    nx_avg, nx_left = divmod(nx_et, mympi.nprocx)
    ni = nx_avg + (1 if mympi.topoid[0] < nx_left else 0)
    if ni <= 0:
        raise ValueError(
            f"x decomposition gives ni={ni} for {mympi.nprocx} processes"
        )
    if mympi.topoid[0] == 0:
        gni1 = 0
    else:
        gni1 = mympi.topoid[0] * nx_avg + min(mympi.topoid[0], nx_left)

    nz_et = total_nz - 2
    nz_avg, nz_left = divmod(nz_et, mympi.nprocz)
    nk = nz_avg + (1 if mympi.topoid[1] < nz_left else 0)
    if nk <= 0:
        raise ValueError(
            f"z decomposition gives nk={nk} for {mympi.nprocz} processes"
        )
    if mympi.topoid[1] == 0:
        gnk1 = 0
    else:
        gnk1 = mympi.topoid[1] * nz_avg + min(mympi.topoid[1], nz_left)

    nghost = 1
    nx = ni + 2 * nghost
    nz = nk + 2 * nghost
    gdcurv.ni = ni
    gdcurv.nk = nk
    gdcurv.nx = nx
    gdcurv.nz = nz
    gdcurv.ni1 = nghost
    gdcurv.ni2 = gdcurv.ni1 + ni - 1
    gdcurv.nk1 = nghost
    gdcurv.nk2 = gdcurv.nk1 + nk - 1
    gdcurv.gni1 = gni1
    gdcurv.gni2 = gni1 + ni - 1
    gdcurv.gnk1 = gnk1
    gdcurv.gnk2 = gnk1 + nk - 1
    gdcurv.fname_part = f"px{mympi.topoid[0]}_pz{mympi.topoid[1]}"
    return gdcurv


def grid_info_print(gdcurv: GridData, myid: int) -> None:
    print("-------------------------------------------------------")
    print("--> grid info:")
    print("-------------------------------------------------------")
    print(f"my rank id is {myid}")
    print(f"file name part is {gdcurv.fname_part}")
    print(f" nx    = {gdcurv.nx:<10d}")
    print(f" nz    = {gdcurv.nz:<10d}")
    print(f" ni    = {gdcurv.ni:<10d}")
    print(f" nk    = {gdcurv.nk:<10d}")
    print(f" ni1   = {gdcurv.ni1:<10d}")
    print(f" ni2   = {gdcurv.ni2:<10d}")
    print(f" nk1   = {gdcurv.nk1:<10d}")
    print(f" nk2   = {gdcurv.nk2:<10d}")
    print(f" ni1_to_glob_phys0   = {gdcurv.gni1:<10d}")
    print(f" ni2_to_glob_phys0   = {gdcurv.gni2:<10d}")
    print(f" nk1_to_glob_phys0   = {gdcurv.gnk1:<10d}")
    print(f" nk2_to_glob_phys0   = {gdcurv.gnk2:<10d}")
    sys.stdout.flush()


def grid_init_set(gdcurv: GridData) -> None:
    gdcurv.x2d = torch.zeros((gdcurv.nz, gdcurv.nx), dtype=torch.float32)
    gdcurv.z2d = torch.zeros((gdcurv.nz, gdcurv.nx), dtype=torch.float32)
    gdcurv.x2d_tmp = torch.zeros((gdcurv.nz, gdcurv.nx), dtype=torch.float32)
    gdcurv.z2d_tmp = torch.zeros((gdcurv.nz, gdcurv.nx), dtype=torch.float32)


class Bdry:
    def __init__(self):
        self.nx_all = 0
        self.nz_all = 0
        self.bx1: torch.Tensor | None = None
        self.bx2: torch.Tensor | None = None
        self.bz1: torch.Tensor | None = None
        self.bz2: torch.Tensor | None = None


def init_bdry(cfgs: dict) -> Bdry:
    bdry = Bdry()
    bdry.nx_all = as_int(cfgs["number_of_grid_points_x"], "number_of_grid_points_x", 3)
    bdry.nz_all = as_int(cfgs["number_of_grid_points_z"], "number_of_grid_points_z", 3)
    bdry.bx1 = torch.zeros((bdry.nz_all, 2), dtype=torch.float32)
    bdry.bx2 = torch.zeros((bdry.nz_all, 2), dtype=torch.float32)
    bdry.bz1 = torch.zeros((bdry.nx_all, 2), dtype=torch.float32)
    bdry.bz2 = torch.zeros((bdry.nx_all, 2), dtype=torch.float32)
    return bdry


def read_bdry(myid: int, bdry: Bdry, geometry_file: str) -> None:
    path = Path(geometry_file)
    if not path.exists():
        raise FileNotFoundError(f"Geometry file not found: {geometry_file}")
    try:
        with path.open("r", encoding="utf-8") as fp:
            lines = [
                line.strip()
                for line in fp
                if line.strip() and not line.lstrip().startswith("#")
            ]
    except OSError as exc:
        raise OSError(f"cannot read geometry file {geometry_file}: {exc}") from exc
    nx_all, nz_all = bdry.nx_all, bdry.nz_all
    expected = 2 * nz_all + 2 * nx_all
    if len(lines) < expected:
        raise ValueError(
            f"geometry file {geometry_file}: expected {expected} coordinate "
            f"lines, got {len(lines)}"
        )
    try:
        coords = torch.tensor(
            [[float(v) for v in line.split()[:2]] for line in lines[:expected]],
            dtype=torch.float32,
        )
    except ValueError as exc:
        raise ValueError(f"invalid geometry data in {geometry_file}: {exc}") from exc
    if coords.shape != (expected, 2):
        raise ValueError(
            f"geometry file {geometry_file}: expected two numbers per line"
        )
    idx = 0
    bdry.bx1.copy_(coords[idx:idx + nz_all])
    idx += nz_all
    bdry.bx2.copy_(coords[idx:idx + nz_all])
    idx += nz_all
    bdry.bz1.copy_(coords[idx:idx + nx_all])
    idx += nx_all
    bdry.bz2.copy_(coords[idx:idx + nx_all])
    if myid == 0:
        check_bdry(bdry)


def check_bdry(bdry: Bdry) -> None:
    tol = 1e-6
    pairs = (
        ("(0,0)", bdry.bx1[0], bdry.bz1[0]),
        ("(nx-1,0)", bdry.bx2[0], bdry.bz1[-1]),
        ("(nx-1,nz-1)", bdry.bx2[-1], bdry.bz2[-1]),
        ("(0,nz-1)", bdry.bx1[-1], bdry.bz2[0]),
    )
    for label, p1, p2 in pairs:
        if float((p1 - p2).abs().sum().item()) > tol:
            raise ValueError(f"Corner {label} mismatch: {p1.tolist()} vs {p2.tolist()}")
    print("Boundary check completed. Boundaries are normal.")


def grid_info_reset(gdcurv: GridData, mympi) -> None:
    """Expand local arrays to include physical boundary rows/columns for export."""
    if mympi.neighid[0] == MPI.PROC_NULL:
        gdcurv.ni += 1
        gdcurv.ni1 -= 1
    if mympi.neighid[1] == MPI.PROC_NULL:
        gdcurv.ni += 1
        gdcurv.ni2 += 1
    if mympi.neighid[2] == MPI.PROC_NULL:
        gdcurv.nk += 1
        gdcurv.nk1 -= 1
    if mympi.neighid[3] == MPI.PROC_NULL:
        gdcurv.nk += 1
        gdcurv.nk2 += 1
    if mympi.topoid[0] != 0:
        gdcurv.gni1 += 1
    if mympi.topoid[1] != 0:
        gdcurv.gnk1 += 1
    gdcurv.x2d = gdcurv.x2d[
        gdcurv.nk1:gdcurv.nk2 + 1, gdcurv.ni1:gdcurv.ni2 + 1
    ].clone().contiguous()
    gdcurv.z2d = gdcurv.z2d[
        gdcurv.nk1:gdcurv.nk2 + 1, gdcurv.ni1:gdcurv.ni2 + 1
    ].clone().contiguous()
    gdcurv.gni2 = gdcurv.gni1 + gdcurv.ni - 1
    gdcurv.gnk2 = gdcurv.gnk1 + gdcurv.nk - 1


class SourceTerms:
    def __init__(self):
        self.P_x1_loc = self.Q_x1_loc = None
        self.P_x2_loc = self.Q_x2_loc = None
        self.P_z1_loc = self.Q_z1_loc = None
        self.P_z2_loc = self.Q_z2_loc = None
        self.P_x1 = self.Q_x1 = None
        self.P_x2 = self.Q_x2 = None
        self.P_z1 = self.Q_z1 = None
        self.P_z2 = self.Q_z2 = None
        self.P = self.Q = None

    def init_src(self, gdcurv: GridData) -> None:
        total_nx = gdcurv.total_nx
        total_nz = gdcurv.total_nz
        for name in ("P_x1", "Q_x1", "P_x2", "Q_x2"):
            setattr(self, name + "_loc",
                    torch.zeros(total_nz - 2, dtype=torch.float32))
            setattr(self, name, torch.zeros(total_nz - 2, dtype=torch.float32))
        for name in ("P_z1", "Q_z1", "P_z2", "Q_z2"):
            setattr(self, name + "_loc",
                    torch.zeros(total_nx - 2, dtype=torch.float32))
            setattr(self, name, torch.zeros(total_nx - 2, dtype=torch.float32))
        self.P = torch.zeros((gdcurv.nz, gdcurv.nx), dtype=torch.float32)
        self.Q = torch.zeros((gdcurv.nz, gdcurv.nx), dtype=torch.float32)
