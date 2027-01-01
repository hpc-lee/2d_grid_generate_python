# 2D Curvilinear Grid Generation

2D structured curvilinear grid generation on CPU with **Python + PyTorch + C++ pybind11**.
Supports parabolic, hyperbolic, and elliptic methods plus post-processing.

## Build

Requirements: Python >= 3.10, `torch`, `numpy`, `netCDF4`, `mpi4py` (elliptic),
`matplotlib` (prep previews/plotting), `g++` (C++17), `pybind11`, `setuptools`.

```bash
python3 setup.py build_ext --inplace
# or: bash src_cpp/build.sh
```

## Quick Start

Run all commands from the repository root.  Example configs are stored as
`parabolic/config.json`, `hyperbolic/config.json`, `elliptic/config.json` and
`grid_post_process/config.json`.

```bash
# Parabolic
cd parabolic/prep_grid_bdry
python3 creat_bz_bdry.py
python3 creat_step_norm.py
cd ../..
python3 -m gridgen parabolic --config-file parabolic/config.json --verbose 1

# Hyperbolic
cd hyperbolic/prep_grid_bdry
python3 creat_bz_bdry.py
python3 creat_step_phy.py
cd ../..
python3 -m gridgen hyperbolic --config-file hyperbolic/config.json --verbose 1

# Elliptic (MPI)
cd elliptic/prep_grid_bdry
python3 creat_bdry.py
cd ../..
mpiexec -np 4 python3 -m gridgen elliptic --config-file elliptic/config.json --verbose 1

# Post-processing (uses parabolic/output and hyperbolic/output_up)
python3 -m gridgen postprocess --config-file grid_post_process/config.json --verbose 1
```

CLI form:

```bash
python3 -m gridgen {parabolic,hyperbolic,elliptic,postprocess} --config-file <config.json> [--verbose N]
```

Outputs are written to each method's `output/` directory (`hyperbolic/output_up`).

## Layout

- `gridgen/` — Python package: config, grid container, boundary ops, quality, I/O, MPI, CLI
- `src_cpp/` — C++ kernels (`gridgen._core`)
- `parabolic/`, `hyperbolic/`, `elliptic/` — boundary prep scripts, entry wrappers, and JSON configs
- `grid_post_process/` — post-processing wrapper, arc-length helper, and JSON config
- `plotting/` — grid and quality plotting scripts
- `docs/user_manual.pdf` — user manual (`docs/user_manual.tex`)

For x-normal boundaries use `creat_bx_bdry.py` and set `flag_swap_xz = 1` in
post-processing to swap x/z back to physical coordinates.

## Plotting

Edit `cfs_file` at the top of `plotting/draw_grid.py` or `plotting/draw_quality.py`, then:

```bash
cd plotting
python3 draw_grid.py
python3 draw_quality.py
```

## Algorithm references

The grid generation methods implemented in this code are based on the following publications:

1. H. Li, "Structured Grid Generation under Complex Topography Conditions and Heterogeneous Computing for Seismic Wave Simulation," PhD thesis, Southern University of Science and Technology, Shenzhen, China, 2025.
2. H. Li, N. Zang, W. Zhang, and X. Chen, "An efficient structured grid generation scheme for seismic wave simulation in regions with extreme topography," *Geophysics*, 90(5), T155-T166, 2025, https://doi.org/10.1190/geo2024-0538.1 (2-D hyperbolic grid generation to the extreme topographic case).
3. H. Li, N. Zang, W. Zhang, and X. Chen, "An efficient 3-D curvilinear structured grid generation method for large-scale seismic wave simulation in regions with irregular topography," *Geophysical Journal International*, 242(2), ggaf192, 2025, https://doi.org/10.1093/gji/ggaf192 (3-D parabolic grid generation method).

## License

BSD 2-Clause. See `LICENSE`.
