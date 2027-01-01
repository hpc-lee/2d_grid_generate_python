"""Unified command-line interface for grid generation and post-processing."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .config import load_config
from .hyperbolic import run_hyperbolic
from .parabolic import run_parabolic
from .postprocess import run_postprocess


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gridgen",
        description="2D curvilinear grid generation (CPU torch + C++ kernels)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("parabolic", "parabolic grid generation"),
        ("hyperbolic", "hyperbolic grid generation"),
        ("elliptic", "MPI elliptic grid generation"),
        ("postprocess", "post-process an existing grid"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config-file", required=True)
        p.add_argument("--debug", action="store_true")
        p.add_argument("--verbose", type=int, default=0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "parabolic":
            run_parabolic(load_config(args.config_file), verbose=args.verbose)
        elif args.command == "hyperbolic":
            run_hyperbolic(load_config(args.config_file), verbose=args.verbose)
        elif args.command == "elliptic":
            from .elliptic.runner import run_elliptic_from_file
            run_elliptic_from_file(args.config_file, verbose=args.verbose)
        elif args.command == "postprocess":
            run_postprocess(load_config(args.config_file), verbose=args.verbose)
    except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
