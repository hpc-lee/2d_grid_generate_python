"""Write four-boundary elliptic geometry files."""
import torch


def export_bdry(bx1: torch.Tensor, bx2: torch.Tensor,
                bz1: torch.Tensor, bz2: torch.Tensor,
                nx: int, nz: int, file_dir: str) -> None:
    with open(file_dir, "w", encoding="utf-8") as fd:
        fd.write(f"# bx1 coords, nz is {nz}\n")
        for i in range(nz):
            fd.write(f"{float(bx1[i, 0]):.9e} {float(bx1[i, 1]):.9e}\n")
        fd.write(f"# bx2 coords, nz is {nz}\n")
        for i in range(nz):
            fd.write(f"{float(bx2[i, 0]):.9e} {float(bx2[i, 1]):.9e}\n")
        fd.write(f"# bz1 coords, nx is {nx}\n")
        for i in range(nx):
            fd.write(f"{float(bz1[i, 0]):.9e} {float(bz1[i, 1]):.9e}\n")
        fd.write(f"# bz2 coords, nx is {nx}\n")
        for i in range(nx):
            fd.write(f"{float(bz2[i, 0]):.9e} {float(bz2[i, 1]):.9e}\n")
