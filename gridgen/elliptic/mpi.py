"""MPI Cartesian topology and ghost-cell exchange for the elliptic solver."""

from __future__ import annotations

from typing import List, Optional

import torch
from mpi4py import MPI



class MyMPI:
    def __init__(self):
        self.nprocx = 0
        self.nprocz = 0
        self.myid = 0
        self.comm: Optional[MPI.Comm] = None
        self.topocomm: Optional[MPI.Comm] = None
        self.topoid: List[int] = [0, 0]
        # [left, right, down, up]
        self.neighid: List[int] = [MPI.PROC_NULL] * 4
        self.send_counts = [0, 0, 0, 0]
        self.recv_counts = [0, 0, 0, 0]
        self.send_displs = [0, 0, 0, 0]
        self.recv_displs = [0, 0, 0, 0]
        self.send_buffer: Optional[torch.Tensor] = None
        self.recv_buffer: Optional[torch.Tensor] = None
        self.send_types = [MPI.FLOAT] * 4
        self.recv_types = [MPI.FLOAT] * 4

    def init_buffers(self, nx: int, nz: int) -> None:
        float_size = torch.empty((), dtype=torch.float32).element_size()
        self.send_counts = [0, 0, 0, 0]
        self.recv_counts = [0, 0, 0, 0]
        for i, neighbor in enumerate(self.neighid):
            if neighbor != MPI.PROC_NULL:
                count = 2 * (nz if i < 2 else nx)
                self.send_counts[i] = count
                self.recv_counts[i] = count
        self.send_displs = [0, 0, 0, 0]
        self.recv_displs = [0, 0, 0, 0]
        offset = 0
        for i in range(4):
            if self.send_counts[i] > 0:
                self.send_displs[i] = offset * float_size
                offset += self.send_counts[i]
        offset = 0
        for i in range(4):
            if self.recv_counts[i] > 0:
                self.recv_displs[i] = offset * float_size
                offset += self.recv_counts[i]
        total_send = sum(self.send_counts)
        total_recv = sum(self.recv_counts)
        self.send_buffer = (
            torch.empty(total_send, dtype=torch.float32)
            if total_send > 0 else None
        )
        self.recv_buffer = (
            torch.empty(total_recv, dtype=torch.float32)
            if total_recv > 0 else None
        )


def mympi_set(cfgs: dict, myid: int, comm: MPI.Comm) -> MyMPI:
    mympi = MyMPI()
    mympi.nprocx = int(cfgs.get("number_of_mpiprocs_x", 1))
    mympi.nprocz = int(cfgs.get("number_of_mpiprocs_z", 1))
    if mympi.nprocx < 1 or mympi.nprocz < 1:
        raise ValueError("number_of_mpiprocs_x/z must be positive")
    if mympi.nprocx * mympi.nprocz != comm.Get_size():
        raise ValueError(
            f"MPI process grid [{mympi.nprocx}, {mympi.nprocz}] requires "
            f"{mympi.nprocx * mympi.nprocz} processes, got {comm.Get_size()}"
        )
    mympi.myid = myid
    mympi.comm = comm
    mympi.topocomm = comm.Create_cart(
        dims=[mympi.nprocx, mympi.nprocz], periods=[False, False],
        reorder=False,
    )
    mympi.topoid = list(mympi.topocomm.Get_coords(myid))
    left, right = mympi.topocomm.Shift(0, 1)
    down, up = mympi.topocomm.Shift(1, 1)
    mympi.neighid = [left, right, down, up]
    return mympi


def grid_ghost_exchange(mympi: MyMPI, x2d: torch.Tensor,
                        z2d: torch.Tensor) -> None:
    """Exchange one ghost column/row with neighboring MPI ranks."""
    if mympi.send_buffer is None and mympi.recv_buffer is None:
        return
    for arr in (x2d, z2d):
        if not arr.is_contiguous():
            raise ValueError("grid arrays must be contiguous for ghost exchange")

    if mympi.send_buffer is not None:
        offset = 0
        nz, nx = x2d.shape
        for i, neighbor in enumerate(mympi.neighid):
            count = mympi.send_counts[i]
            if neighbor == MPI.PROC_NULL or count == 0:
                continue
            if i < 2:
                col_idx = 1 if i == 0 else -2
                mympi.send_buffer[offset:offset + nz] = x2d[:, col_idx]
                mympi.send_buffer[offset + nz:offset + 2 * nz] = z2d[:, col_idx]
                offset += 2 * nz
            else:
                row_idx = 1 if i == 2 else -2
                mympi.send_buffer[offset:offset + nx] = x2d[row_idx, :]
                mympi.send_buffer[offset + nx:offset + 2 * nx] = z2d[row_idx, :]
                offset += 2 * nx

    send_np = (
        mympi.send_buffer.numpy() if mympi.send_buffer is not None else None
    )
    recv_np = (
        mympi.recv_buffer.numpy() if mympi.recv_buffer is not None else None
    )
    mympi.topocomm.Neighbor_alltoallw(
        (send_np, mympi.send_counts, mympi.send_displs, mympi.send_types),
        (recv_np, mympi.recv_counts, mympi.recv_displs, mympi.recv_types),
    )

    if mympi.recv_buffer is not None:
        offset = 0
        nz, nx = x2d.shape
        for i, neighbor in enumerate(mympi.neighid):
            count = mympi.recv_counts[i]
            if neighbor == MPI.PROC_NULL or count == 0:
                continue
            if i < 2:
                data = mympi.recv_buffer[offset:offset + count]
                if i == 0:
                    x2d[:, 0] = data[:nz]
                    z2d[:, 0] = data[nz:]
                else:
                    x2d[:, -1] = data[:nz]
                    z2d[:, -1] = data[nz:]
                offset += 2 * nz
            else:
                data = mympi.recv_buffer[offset:offset + count]
                if i == 2:
                    x2d[0, :] = data[:nx]
                    z2d[0, :] = data[nx:]
                else:
                    x2d[-1, :] = data[:nx]
                    z2d[-1, :] = data[nx:]
                offset += 2 * nx
