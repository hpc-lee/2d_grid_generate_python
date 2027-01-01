"""Prepare an x-direction boundary and reflect it to a z-normal boundary."""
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

nz1_ori = 5001
nz_ori = nz1_ori + 2 * num_pml

if flag_arc_strech:
    A = -0.0001

dz_ori = 10.0
origin_x = 0.0
origin_z = 0.0

bx = torch.zeros((nz_ori, 2), dtype=torch.float64)

for k in range(nz1_ori):
    idx = k + num_pml
    bx[idx, 0] = origin_x
    bx[idx, 1] = origin_z - (nz1_ori - 1 - k) * dz_ori

if flag_topo:
    z0 = -15.0 * 1e3
    z1 = -35.0 * 1e3
    a = 3.0 * 1e3
    H = 4.0 * 1e3
    for k in range(nz1_ori):
        idx = k + num_pml
        z = float(bx[idx, 1])
        topo = (
            H * math.exp(-((z - z0) ** 2) / (a ** 2))
            - H * math.exp(-((z - z1) ** 2) / (a ** 2))
        )
        bx[idx, 0] = bx[idx, 0] + topo

# Reflect x-normal boundary to z-normal boundary: x <-> z.
nx = nz_ori
dx = dz_ori
bz = torch.zeros((nx, 2), dtype=torch.float64)
bz[num_pml:nx - num_pml, 0] = bx[num_pml:nx - num_pml, 1]
bz[num_pml:nx - num_pml, 1] = bx[num_pml:nx - num_pml, 0]

bz = extend_abs_layer(bz, dx, nx, num_pml)

if flag_arc_strech:
    bz = arc_strech(A, bz)

bx[:num_pml, 0] = bz[:num_pml, 1]
bx[:num_pml, 1] = bz[:num_pml, 0]
bx[nx - num_pml:, 0] = bz[nx - num_pml:, 1]
bx[nx - num_pml:, 1] = bz[nx - num_pml:, 0]

idx = torch.arange(2 * nx, dtype=torch.float64)
diag = (idx - nx) * dx
plt.figure(1)
plt.plot(bx[:, 0].numpy(), bx[:, 1].numpy(), "b", label="Right/Left Boundary")
plt.plot(bz[:, 0].numpy(), bz[:, 1].numpy(), "r", label="Top/Bottom Boundary")
plt.plot(diag.numpy(), diag.numpy(), "m")
plt.axis("equal")
plt.tight_layout()
plt.xlabel("X axis (m)")
plt.ylabel("Z axis (m)")
plt.gca().set_facecolor("white")
plt.legend(fontsize=7, loc="best")

export_bdry(bz, nx, file_dir)

if flag_printf:
    plt.savefig("model1.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(1)

print(f"nx is {nx}")
print("Script execution completed.")
