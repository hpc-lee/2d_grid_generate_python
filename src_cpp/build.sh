#!/usr/bin/env bash
# Build the pybind11 extension gridgen._core.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python3 setup.py build_ext --inplace
echo "built gridgen._core"
