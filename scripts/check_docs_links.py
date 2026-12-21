"""Check Git-tracked Markdown navigation or a rendered manuscript stage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from . import _bootstrap  # noqa: F401
except ImportError:  # pragma: no cover - standalone script
    import _bootstrap  # noqa: F401

from active_fractal_rabbit.doc_links import check_public_links, check_staged_links

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="project root")
    parser.add_argument(
        "--staged",
        action="store_true",
        help="require hydrated Markdown and the combined and per-chapter web pages",
    )
    args = parser.parse_args(argv)
    check = check_staged_links if args.staged else check_public_links
    report = check(args.root.resolve())
    if report.problems:
        for problem in report.problems:
            print(problem, file=sys.stderr)
        print(
            f"{len(report.problems)} navigation problem(s) across {report.scanned} files",
            file=sys.stderr,
        )
        return 1
    label = "staged Markdown and HTML files" if args.staged else "Markdown files"
    print(f"relative links resolve across {report.scanned} {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
