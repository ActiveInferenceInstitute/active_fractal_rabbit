"""Compare joint and projected open-loop speed forecasts on a synthetic fixture."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

from active_fractal_rabbit.projection import (
    DEFAULT_HORIZON,
    DEFAULT_OUTPUT,
    DEFAULT_SPEED_CLASS,
    FIXTURES,
    run_projection,
    write_projection,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=FIXTURES, default="small")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--speed-class", type=int, default=DEFAULT_SPEED_CLASS)
    parser.add_argument("--logits", type=float, nargs="+", help="Increasing logit grid")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        report = run_projection(
            fixture=args.fixture,
            horizon=args.horizon,
            speed_class=args.speed_class,
            logits=args.logits,
        )
        path = write_projection(report, args.output_dir)
    except (ValueError, OSError) as exc:
        parser.error(f"{args.output_dir}: {exc}")
    print(
        f"Synthetic {args.fixture} fixture, {args.horizon} forecast steps. Report at {path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
