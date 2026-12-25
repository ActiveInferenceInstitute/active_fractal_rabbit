"""Declared Python support matches the CI and .python-version runtime."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_requires_python_is_bounded_and_matches_ci_runtime() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    specifier = project["project"]["requires-python"]
    match = re.fullmatch(r">=(3\.\d+),<(3\.\d+)", specifier)
    assert match, f"requires-python must be a bounded minor range, got {specifier!r}"
    low = match.group(1)
    high = tuple(int(part) for part in match.group(2).split("."))
    assert (int(low.split(".")[0]), int(low.split(".")[1]) + 1) == high
    advertised = f"{low[0]}.{low[1]}"

    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == low
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    versions = re.findall(r'python-version:\s*"([^"]+)"', workflow)
    assert versions, "CI must declare its Python runtime"
    assert set(versions) == {low}, (versions, advertised)
    assert project["tool"]["ruff"]["target-version"] == f"py{low.replace('.', '')}"
