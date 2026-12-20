"""Inspect the synthetic study's decisions and check the original evidence offline."""

from pathlib import Path
import argparse

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401
from active_fractal_rabbit.explorer.study import (
    DEFAULT_REVIEW,
    DEFAULT_RUNS,
    review_study,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=DEFAULT_RUNS,
        help="Directory of completed study artifacts",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REVIEW,
        help="A new .html file or the saved review",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate inputs and compare the entire saved review without writing",
    )
    args = parser.parse_args()
    try:
        result = review_study(args.runs, args.output, verify_only=args.verify_only)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Verified {result}" if args.verify_only else f"Open {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
