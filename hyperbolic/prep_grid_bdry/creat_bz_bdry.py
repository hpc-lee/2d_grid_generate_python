"""Prepare the top boundary for hyperbolic grid generation (torch CPU)."""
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

if flag_arc_strech:
    A = -0.0001

dx = 10.0
origin_x = 0.0
origin_z = 0.0

bz = torch.zeros((nx, 2), dtype=torch.float64)

for i in range(nx1):
    idx = i + num_pml
    bz[idx, 0] = origin_x + i * dx
    bz[idx, 1] = origin_z

if flag_topo:
    x0 = 15.0 * 1e3
    x1 = 35.0 * 1e3
    a = 3.0 * 1e3
    H = 4.0 * 1e3
    for i in range(nx1):
        idx = i + num_pml
        # Use the physical boundary coordinate, not the PML-shifted index.
        x = float(bz[idx, 0])
        topo = (
            H * math.exp(-((x - x0) ** 2) / (a ** 2))
            - H * math.exp(-((x - x1) ** 2) / (a ** 2))
        )
        bz[idx, 1] = bz[idx, 1] + topo

bz = extend_abs_layer(bz, dx, nx, num_pml)

if flag_arc_strech:
    bz = arc_strech(A, bz)

plt.figure(1)
plt.plot(bz[:, 0].numpy(), bz[:, 1].numpy(), "b", label="Top/Bottom Boundary")
plt.axis("equal")
plt.tight_layout()
plt.xlabel("X axis (m)")
plt.ylabel("Z axis (m)")
plt.gca().set_facecolor("white")
plt.legend()

export_bdry(bz, nx, file_dir)

if flag_printf:
    plt.savefig("model1.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(1)

print(f"nx is {nx}")
print("Script execution completed.")
