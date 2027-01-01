"""Prepare top/bottom boundaries for parabolic grid generation (torch CPU)."""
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
flag_topo = 1
flag_extend_abs = 0
flag_arc_strech = 0

file_dir = "./data_file_2d.txt"

if flag_extend_abs:
    num_pml = 20
else:
    num_pml = 0

nx1 = 5001
nx = nx1 + 2 * num_pml
nz = 3001

if flag_arc_strech:
    A = -0.0001

dx = 10.0
dz = 10.0
origin_x = 0.0
origin_z = 0.0

bz1 = torch.zeros((nx, 2), dtype=torch.float64)
bz2 = torch.zeros((nx, 2), dtype=torch.float64)

for i in range(nx1):
    idx = i + num_pml
    bz1[idx, 0] = origin_x + i * dx
    bz1[idx, 1] = origin_z - (nz - 1) * dz
    bz2[idx, 0] = origin_x + i * dx
    bz2[idx, 1] = origin_z

if flag_topo:
    x0 = 15.0 * 1e3
    x1 = 35.0 * 1e3
    a = 3.0 * 1e3
    H = 4.0 * 1e3
    for i in range(nx1):
        idx = i + num_pml
        # Evaluate topography at the physical x coordinate of this boundary
        # point (not at the PML-shifted array index).
        x = float(bz2[idx, 0])
        topo = (
            H * math.exp(-((x - x0) ** 2) / (a ** 2))
            - H * math.exp(-((x - x1) ** 2) / (a ** 2))
        )
        bz2[idx, 1] = bz2[idx, 1] + topo

bz1 = extend_abs_layer(bz1, dx, nx, num_pml)
bz2 = extend_abs_layer(bz2, dx, nx, num_pml)

if flag_arc_strech:
    bz1 = arc_strech(A, bz1)
    bz2 = arc_strech(A, bz2)

plt.figure(1)
plt.plot(bz1[:, 0].numpy(), bz1[:, 1].numpy(), "b", label="Bottom Boundary")
plt.plot(bz2[:, 0].numpy(), bz2[:, 1].numpy(), "r", label="Top Boundary")
plt.axis("equal")
plt.tight_layout()
plt.xlabel("X axis (m)")
plt.ylabel("Z axis (m)")
plt.gca().set_facecolor("white")
plt.legend()

export_bdry(bz1, bz2, nx, file_dir)

if flag_printf:
    plt.savefig("model1.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(1)

print(f"nx is {nx}")
print(f"nz is {nz}")
print("Script execution completed.")
