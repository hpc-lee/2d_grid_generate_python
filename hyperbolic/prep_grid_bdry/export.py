"""Write hyperbolic single-boundary geometry files."""
import torch


def export_bdry(bz: torch.Tensor, nx: int, file_dir: str) -> None:
    with open(file_dir, "w", encoding="utf-8") as fd:
        fd.write(f"# bz coords, nx is {nx}\n")
        for i in range(nx):
            fd.write(f"{float(bz[i, 0]):.9e} {float(bz[i, 1]):.9e}\n")
