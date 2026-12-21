"""Check the saved inputs to each interactive control without refitting a model."""

from __future__ import annotations

import math
import re

from ..artifact_checks import _expect, _flag, _number, _require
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


def _count(value: int, name: str, low: int = 1, high: int | None = None) -> int:
    _require(
        type(value) is int and value >= low and (high is None or value <= high),
        f"invalid count for {name}",
    )
    return value


def _digest(value: str, name: str) -> None:
    _require(
        isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
        f"invalid {name}",
    )


def _replay(data: dict) -> None:
    n = _count(data["n"], "replay reports")
    _digest(data["sha256"], "replay digest")
    side = data["side"]
    _require(type(side) is int and side >= 2, "invalid replay grid")
    xmin, xmax, ymin, ymax = (_number(v, "bounds") for v in data["bounds_km"])
    _require(xmin < xmax and ymin < ymax, "degenerate replay bounds")
    _require(
        isinstance(data["source"], str) and data["source"], "missing replay source"
    )
    modes = data["modes"]
    _require(set(modes) == {"visible", "withheld"}, "incomplete replay modes")
    _require(data["travellers"], "no replay travellers")
    reports = []
    for person in data["travellers"]:
        _require(len(person["reports"]) > 1, "insufficient replay history")
        for row in person["reports"]:
            _expect(row, index=len(reports))
            reports.append(row)
            for key in ("day", "x", "y", "time_bin", "speed_bin", "burst"):
                _number(row[key], key)
            _require(
                type(row["cell"]) is int and 0 <= row["cell"] < side**2, "invalid cell"
            )
            for key in modes:
                record = row[key]
                _probabilities(record["p"], side**2)
                _number(record["loss"], "loss", 0)
                _number(record["entropy"], "entropy", -1e-12)
    _require(len(reports) == n, "incomplete replay")
    for key, mode in modes.items():
        values = [row[key] for row in reports]
        # Match numpy.argmax and the exported first-maximum prediction exactly.
        hits = sum(
            row["cell"] == record["p"].index(max(record["p"]))
            for row, record in zip(reports, values, strict=True)
        )
        _expect(mode, hits=hits, mean_loss=math.fsum(v["loss"] for v in values) / n)
        _count(mode["ties"], "ties", 0, n)
        _number(mode["fixed_loss"], "fixed_loss", 0)
        # Older snapshots retain only the fixed summary. If details exist,
        # require every report and both summaries to agree with the records.
        if any("policy_tie" in v or "fixed_loss" in v for v in values):
            _expect(
                mode,
                ties=sum(_flag(v, "policy_tie") for v in values),
                fixed_loss=math.fsum(
                    _number(v["fixed_loss"], "fixed_loss", 0) for v in values
                )
                / n,
            )


def _projection(data: dict) -> None:
    _expect(data, schema="projection/v1", claim_boundary="synthetic-only")
    horizon = data["horizon"]
    _require(type(horizon) is int and 1 <= horizon <= 256, "invalid horizon")
    grid = [_number(v, "logit", 0, 2) for v in data["logits"]]
    # Python treats True as 1. The reader's strict step lookup does not.
    _require(len(data["actions"]) == 4 * horizon, "invalid projection action count")
    for action in data["actions"]:
        _count(action["step"], "projection step", 1, horizon)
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
    travellers = _count(trial["travellers"], "travellers")
    _count(trial["n_boot"], "n_boot")
    _number(trial["flip_probability"], "flip_probability", 0, 1)
    for lane in _lanes(trial):
        _digest(lane["task_sha256"], "task digest")
        _count(lane["n_states"], "n_states")
        steps = _count(lane["n_steps"], "n_steps")
        _count(lane["held_out"], "held_out", 1, min(steps, travellers))
        _count(lane["training_triples"], "training_triples", 0)
        _number(lane["strength"], "strength", 0)
        rows = lane["rows"]
        _require(
            len(rows) > 1 and rows[0]["name"] == trial["candidate"],
            "incomplete comparison",
        )
        _require(len({r["name"] for r in rows}) == len(rows), "duplicate comparison")
        reference = _number(rows[0]["mean_loss"], "region loss", 0)
        has_counts = any("n_correct" in r for r in rows)
        for row in rows:
            _require(isinstance(row["name"], str) and row["name"], "missing model")
            loss = _number(row["mean_loss"], "mean_loss", 0)
            _expect(row, gain_nats=loss - reference)
            accuracy = _number(row["accuracy"], "accuracy", 0, 1)
            hits = (
                _count(row["n_correct"], "n_correct", 0, steps)
                if has_counts
                else round(accuracy * steps)
            )
            _expect(row, accuracy=hits / steps)
            for key in ("brier_per_cell", "ece"):
                _number(row[key], key, 0, 1)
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
            for index, record in enumerate(lane["replicates"], start=1):
                _expect(record, replicate=index)
                _digest(record["task_sha256"], "replication task")
                loss = _number(record["region_loss_nats"], "region loss", 0)
                for control in repeats["controls"]:
                    other = _number(
                        record["control_loss_nats"][control], "control loss", 0
                    )
                    _expect(record["gain_nats"], **{control: other - loss})
            for control in repeats["controls"]:
                gains = [
                    _number(r["gain_nats"][control], "gain_nats")
                    for r in lane["replicates"]
                ]
                _expect(lane["summary"][control], **_summary(gains))
