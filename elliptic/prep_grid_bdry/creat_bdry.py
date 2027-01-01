"""Prepare four boundaries for elliptic grid generation (torch CPU)."""
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from gridgen.boundary import arc_strech, extend_abs_layer
from export import export_bdry

flag_printf = 1
flag_topo_z = 1
flag_extend_abs = 0
flag_arc_strech = 0
file_dir = "./data_file_2d.txt"

if flag_arc_strech:
    A = -0.0001

if flag_extend_abs:
    num_pml = 20
else:
    num_pml = 0

nx1 = 801
nx = nx1 + 2 * num_pml
nz = 601

dx = 50.0
dz = 50.0
origin_x = 0.0
origin_z = 0.0

bz1 = torch.zeros((nx, 2), dtype=torch.float64)
bz2 = torch.zeros((nx, 2), dtype=torch.float64)
bx1 = torch.zeros((nz, 2), dtype=torch.float64)
bx2 = torch.zeros((nz, 2), dtype=torch.float64)
i_indices = torch.arange(nx1, dtype=torch.float64)
bz1[num_pml:num_pml + nx1, 0] = origin_x + i_indices * dx
bz1[num_pml:num_pml + nx1, 1] = origin_z - (nz - 1) * dz
bz2[num_pml:num_pml + nx1, 0] = origin_x + i_indices * dx
bz2[num_pml:num_pml + nx1, 1] = origin_z

if flag_topo_z:
    x0 = 10.0 * 1e3
    x1 = 30.0 * 1e3
    a = 3.0 * 1e3
    H = 3.0 * 1e3
    for i in range(nx1):
        idx = i + num_pml
        x = float(bz2[idx, 0])
        topo = (
            H * math.exp(-((x - x0) ** 2) / (a ** 2))
            - H * math.exp(-((x - x1) ** 2) / (a ** 2))
        )
        bz2[idx, 1] = bz2[idx, 1] + topo

bz1 = extend_abs_layer(bz1, dx, nx, num_pml)
bz2 = extend_abs_layer(bz2, dx, nx, num_pml)

if flag_arc_strech:
    bz2 = arc_strech(A, bz2)

dz1 = float((bz2[0, 1] - bz1[0, 1]) / (nz - 1))
dz2 = float((bz2[nx - 1, 1] - bz1[nx - 1, 1]) / (nz - 1))
for k in range(nz):
    bx1[k, 0] = bz1[0, 0]
    bx1[k, 1] = bz1[0, 1] + k * dz1
    bx2[k, 0] = bz1[nx - 1, 0]
    bx2[k, 1] = bz1[nx - 1, 1] + k * dz2

plt.figure(1)
plt.plot(bx1[:, 0].numpy(), bx1[:, 1].numpy())
plt.plot(bx2[:, 0].numpy(), bx2[:, 1].numpy())
plt.plot(bz1[:, 0].numpy(), bz1[:, 1].numpy())
plt.plot(bz2[:, 0].numpy(), bz2[:, 1].numpy())
plt.axis("equal")
plt.tight_layout()
plt.xlabel("X axis (m)")
plt.ylabel("Z axis (m)")
plt.gca().set_facecolor("white")

export_bdry(bx1, bx2, bz1, bz2, nx, nz, file_dir)

if flag_printf:
    plt.savefig("model1.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(1)

print(f"nx is {nx}")
print(f"nz is {nz}")
print("Script execution completed.")
