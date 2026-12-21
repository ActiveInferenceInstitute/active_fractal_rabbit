"""Check the saved inputs to each interactive control without refitting a model."""

from __future__ import annotations

import math
import re

from ..artifact_checks import _expect, _number, _require
from ..projection import _decision, _intervals
from ..region_replication import _summary
from ..sota_program_harness import CANONICAL_LANES


def _probabilities(values: list, size: int) -> None:
    _require(
        isinstance(values, list) and len(values) == size,
        "wrong probability vector size",
    )
    total = math.fsum(_number(v, "probability", 0, 1) for v in values)
    _require(math.isclose(total, 1.0), "unnormalized probabilities")


def _replay(data: dict) -> None:
    side = data["side"]
    _require(type(side) is int and side >= 2, "invalid replay grid")
    xmin, xmax, ymin, ymax = (_number(v, "bounds") for v in data["bounds_km"])
    _require(xmin < xmax and ymin < ymax, "degenerate replay bounds")
    _require(
        isinstance(data["source"], str) and data["source"], "missing replay source"
    )
    modes = data["modes"]
    _require(set(modes) == {"visible", "withheld"}, "incomplete replay modes")
    for mode in modes.values():
        for key in ("hits", "ties", "mean_loss", "fixed_loss"):
            _number(mode[key], key, 0)
    _require(data["travellers"], "no replay travellers")
    indices = []
    for person in data["travellers"]:
        _require(len(person["reports"]) > 1, "insufficient replay history")
        for row in person["reports"]:
            indices.append(row["index"])
            for key in ("day", "x", "y", "time_bin", "speed_bin", "burst"):
                _number(row[key], key)
            _require(
                type(row["cell"]) is int and 0 <= row["cell"] < side**2, "invalid cell"
            )
            for key in modes:
                record = row[key]
                _probabilities(record["p"], side**2)
                _number(record["loss"], "loss")
                _number(record["entropy"], "entropy")
    _require(
        len(indices) == data["n"] and indices == list(range(len(indices))),
        "incomplete replay",
    )


def _projection(data: dict) -> None:
    _expect(data, schema="projection/v1", claim_boundary="synthetic-only")
    horizon = data["horizon"]
    _require(type(horizon) is int and 1 <= horizon <= 256, "invalid horizon")
    grid = data["logits"]
    _require(
        len(grid) >= 2
        and grid[0] == 0
        and grid[-1] == 2
        and all(a < b for a, b in zip(grid, grid[1:])),
        "invalid projection slider",
    )
    decisions, intervals = [], []
    for step in range(1, horizon + 1):
        choices = [row for row in data["actions"] if row["step"] == step]
        _require(
            len(choices) == 4
            and {row["action"] for row in choices}
            == {
                "continue_persist",
                "continue_reset",
                "explore_persist",
                "explore_reset",
            },
            "missing projection control",
        )
        for choice in choices:
            _require(choice["joint_speed"], "missing speed classes")
            _probabilities(choice["joint_speed"], len(choice["joint_speed"]))
            for key in (
                "joint_mass",
                "projected_mass",
                "joint_offset",
                "projected_offset",
            ):
                _number(choice[key], key)
        # These are the same affine scores the reader displays at each slider stop.
        decisions.extend(_decision(choices, d) for d in grid)
        intervals.extend(_intervals(choices, grid[0], grid[-1]))
    _expect(data, decisions=decisions, intervals=intervals)


def _lanes(data: dict) -> list:
    _expect(
        data,
        claim_boundary="synthetic-only",
        promotion_eligible=False,
        candidate="region_memory",
    )
    lanes = data["lanes"]
    _require(
        len(lanes) == len(CANONICAL_LANES)
        and {row["lane"] for row in lanes} == set(CANONICAL_LANES),
        "incomplete synthetic lanes",
    )
    return lanes


def validate_views(data: dict) -> None:
    """Reject a byte-consistent export whose controls cannot display the record."""
    _expect(data, claim_boundary="synthetic-only")
    for key in ("config_sha256", "lock_sha256", "package_sha256"):
        _require(re.fullmatch("[0-9a-f]{64}", data[key]), f"invalid {key}")
    _replay(data["replay"])
    _projection(data["projection"])
    trial = data["trial"]
    _expect(trial, schema="region-memory/v1")
    _require(trial["mode"] in ("quick", "full"), "unknown trial mode")
    _number(trial["travellers"], "travellers", 1)
    _number(trial["n_boot"], "n_boot", 1)
    _number(trial["flip_probability"], "flip_probability", 0, 1)
    for lane in _lanes(trial):
        for key in ("n_states", "n_steps", "held_out", "training_triples", "strength"):
            _number(lane[key], key, 0)
        rows = lane["rows"]
        _require(
            len(rows) > 1 and rows[0]["name"] == trial["candidate"],
            "incomplete comparison",
        )
        for row in rows:
            _require(isinstance(row["name"], str) and row["name"], "missing model")
            for key in ("mean_loss", "accuracy", "brier_per_cell", "ece", "gain_nats"):
                _number(row[key], key)
            lo, hi = row["gain_ci"]
            _number(hi, "gain_ci", _number(lo, "gain_ci"))
    if "replications" in data:
        repeats = data["replications"]
        _expect(
            repeats, schema="region-replication/v1", n_travellers=trial["travellers"]
        )
        _require(
            type(repeats["repeats"]) is int and 1 <= repeats["repeats"] <= 100,
            "invalid repeats",
        )
        _require(repeats["controls"], "missing replication controls")
        for lane in _lanes(repeats):
            _require(
                len(lane["replicates"]) == repeats["repeats"], "incomplete repeats"
            )
            for control in repeats["controls"]:
                gains = [
                    _number(r["gain_nats"][control], "gain_nats")
                    for r in lane["replicates"]
                ]
                _expect(lane["summary"][control], **_summary(gains))
