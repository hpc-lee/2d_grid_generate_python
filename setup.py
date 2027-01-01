from pathlib import Path

import pybind11
from setuptools import Extension, find_packages, setup


def _read_version():
    namespace = {}
    version_file = Path(__file__).with_name("gridgen") / "__init__.py"
    exec(version_file.read_text(encoding="utf-8"), namespace)
    return namespace["__version__"]


ext_modules = [
    Extension(
        "gridgen._core",
        sources=["src_cpp/gridcpp.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        extra_compile_args=["-O3", "-std=c++17", "-Wall"],
    )
]

setup(
    name="gridgen",
    version=_read_version(),
    description="2D curvilinear grid generation on CPU with Python, PyTorch and C++",
    packages=find_packages(),
    ext_modules=ext_modules,
    python_requires=">=3.10",
)
