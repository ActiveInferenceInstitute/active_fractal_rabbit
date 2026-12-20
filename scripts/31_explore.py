"""Build or verify the offline synthetic research explorer."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

from active_fractal_rabbit.explorer import (
    DEFAULT_OUTPUT,
    build_explorer,
    verify_explorer,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--full",
        action="store_true",
        help="64 travellers and the complete comparator roster",
    )
    group.add_argument(
        "--verify-only",
        action="store_true",
        help="Reconstruct views from saved data and compare bytes",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to output/runs/explorer or explorer_full",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=0,
        help="Additional seeded runs per lane against two fixed controls (0 to 100)",
    )
    args = parser.parse_args()
    if args.verify_only and args.repeats:
        parser.error("Use --output-dir alone to select a snapshot for verification")
    target = args.output_dir or (
        DEFAULT_OUTPUT.with_name("explorer_full") if args.full else DEFAULT_OUTPUT
    )
    if args.output_dir is None and args.repeats:
        target = target.with_name(f"{target.name}_r{args.repeats}")
    try:
        if args.verify_only:
            data = verify_explorer(target)
            print(f"Verified {data['trial']['mode']} snapshot in {target}")
        else:
            print(
                f"Open {build_explorer(target, full=args.full, repeats=args.repeats)} in a browser"
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
