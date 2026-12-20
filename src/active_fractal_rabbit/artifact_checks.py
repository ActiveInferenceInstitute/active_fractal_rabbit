"""Small, strict JSON contracts shared by artifact and benchmark readers."""

from __future__ import annotations

import json
import math


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def _number(value, field: str, low=-math.inf, high=math.inf) -> float:
    _require(
        type(value) in (int, float) and math.isfinite(value) and low <= value <= high,
        f"invalid numeric value for {field}",
    )
    return float(value)


def _expect(data: dict, **fields) -> None:
    """Check derived JSON fields without accepting integers in place of booleans."""
    for name, expected in fields.items():
        actual = data[name]
        if isinstance(expected, float):
            ok = math.isclose(
                _number(actual, name), expected, rel_tol=1e-12, abs_tol=1e-14
            )
        else:
            ok = json.dumps(actual, sort_keys=True) == json.dumps(
                expected, sort_keys=True
            )
        _require(ok, f"inconsistent {name}")


def _flag(row: dict, key: str) -> bool:
    _require(type(row[key]) is bool, f"expected a boolean for {key}")
    return row[key]


def _unique_object(pairs: list) -> dict:
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate JSON key")
    return obj
