"""Independent checks for the synthetic multistep projection diagnostic."""

import csv
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from active_fractal_rabbit import projection
from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.factorial_pymdp import (
    _predict_next_factor_priors,
    build_factorial_pomdp,
)
from active_fractal_rabbit.fractalrabbit import parse_waypoint_csv
from active_fractal_rabbit.observations import discretize_observations

ROOT = Path(__file__).resolve().parents[1]


def _small_model():
    cfg = load_config(ROOT / "configs/default.yaml").inference
    rows = parse_waypoint_csv(ROOT / "data/fixtures/fractalrabbit_sample.csv")
    return build_factorial_pomdp(discretize_observations(rows, cfg), cfg.model)


def test_multistep_rollout_matches_enumeration_and_native_projection():
    model = _small_model()
    likelihood = model.A[model.observation_names.index("speed")]
    report = projection.run_projection(horizon=3)
    rows = {(r["step"], r["action"]): r for r in report["actions"]}
    for a, b in product(range(2), repeat=2):
        action = ("continue", "explore")[a] + "_" + ("persist", "reset")[b]
        factors = list(model.D)
        joint = np.einsum("i,j,k->ijk", *factors)
        cumulative = {"joint": 0.0, "projected": 0.0}
        logit = 0.7
        preference = np.exp([0, 0, logit, 0])
        preference /= preference.sum()
        for step in range(1, 4):
            row = rows[step, action]
            following = np.zeros_like(joint)
            for (i, j, k), weight in np.ndenumerate(joint):
                following += (
                    weight
                    * model.B[0][:, i, j, a][:, None, None]
                    * model.B[1][:, j, k, b][None, :, None]
                    * model.B[2][:, k, 0][None, None, :]
                )
            joint = following
            factors = _predict_next_factor_priors(model, factors, np.array([a, b, 0]))
            projected = np.einsum("i,j,k->ijk", *factors)
            for mode, law in (("joint", joint), ("projected", projected)):
                pair = law.sum(axis=2).T
                speed = (pair * likelihood).sum(axis=(1, 2))
                np.testing.assert_allclose(
                    row[f"{mode}_speed"], speed, atol=1e-13, rtol=0
                )
                cost = speed @ np.log(speed / preference) - np.sum(
                    pair * likelihood * np.log(likelihood)
                )
                cumulative[mode] += cost
                normalizer = step * np.log((np.exp(logit) + 3) / 4)
                recovered = (
                    row[f"{mode}_offset"] - logit * row[f"{mode}_mass"] + normalizer
                )
                assert recovered == pytest.approx(cumulative[mode], abs=1e-12)
            assert row["joint_tv"] == pytest.approx(np.abs(joint - projected).sum() / 2)
            if step == 1:
                assert row["marginal_tv"] < 1e-13
    assert rows[1, "continue_persist"]["total_correlation_nats"] > 0
    assert rows[2, "continue_persist"]["marginal_tv"] > 1e-8


def test_crossings_survive_coarse_grid_and_ties_are_set_valued():
    # No grid point is inside the first-step reversal.
    report = projection.run_projection(horizon=1, logits=[0.0, 2.0])
    assert not any(d["reversal"] for d in report["decisions"])
    left, middle, right = report["intervals"]
    assert left["upper"] == middle["lower"] < 0.7 < middle["upper"] == right["lower"]
    assert middle["reversal"]
    assert middle["joint_winners"] == ["continue_persist"]
    assert middle["projected_winners"] == ["continue_reset"]
    _, lower, upper, _ = report["boundaries"]
    assert lower["logit"] == middle["lower"]
    assert upper["logit"] == middle["upper"]
    assert len(lower["projected_winners"]) == len(upper["joint_winners"]) == 2
    for endpoint in (lower, upper):
        assert not endpoint["reversal"]
        assert endpoint["regret_nats"] == 0

    single = projection.run_projection(horizon=1, logits=[0.7])
    assert single["intervals"] == []
    assert single["boundaries"] == single["decisions"]
    (decision,) = single["decisions"]
    assert decision["certified"] and decision["reversal"]
    assert not decision["projected_certified"]
    costs = {
        r["action"]: r["joint_offset"] - 0.7 * r["joint_mass"]
        for r in single["actions"]
    }
    assert decision["regret_nats"] == pytest.approx(
        costs["continue_reset"] - min(costs.values())
    )


@pytest.mark.parametrize(("fixture", "speed_class"), [("small", 0), ("large", 2)])
def test_contraction_and_objective_bound_hold_at_every_prefix(fixture, speed_class):
    report = projection.run_projection(
        fixture=fixture,
        speed_class=speed_class,
        horizon=24,
        logits=[-3.0, 0.0, 0.7, 2.0],
    )
    for row in report["actions"]:
        assert 0 <= row["joint_tv"] <= row["joint_tv_bound"] + 1e-12
        assert 0 <= row["speed_tv"] <= row["speed_tv_bound"] + 1e-12
        assert 0 <= row["joint_tv_bound"] <= 1
        assert 0 <= row["marginal_tv"] <= row["joint_tv"] + 1e-12
        for d in report["logits"]:
            diff = (row["joint_offset"] - row["projected_offset"]) - d * (
                row["joint_mass"] - row["projected_mass"]
            )
            assert (
                abs(diff) <= row["error_offset"] + abs(d) * row["error_slope"] + 1e-12
            )
    for decision in report["decisions"]:
        if decision["projected_certified"]:
            assert decision["joint_winners"] == decision["projected_winners"]
            assert len(decision["joint_winners"]) == 1
        if decision["certified"]:
            assert len(decision["joint_winners"]) == 1
    if fixture == "large":
        assert any(d["projected_certified"] for d in report["decisions"])


@pytest.mark.parametrize(
    "options",
    [
        {"horizon": 0},
        {"horizon": True},
        {"horizon": 257},
        {"fixture": "external"},
        {"speed_class": -1},
        {"speed_class": 4},
        {"logits": []},
        {"logits": [1, 0]},
        {"logits": [0, 0]},
        {"logits": [np.inf]},
        {"logits": [np.nan]},
        {"logits": [101]},
        {"logits": np.linspace(0, 1, 256), "horizon": 256},
    ],
)
def test_invalid_projection_request_fails_before_writing(options):
    with pytest.raises(ValueError):
        projection.run_projection(**options)


def test_rejects_proxy_dependent_movement(monkeypatch):
    model = _small_model()
    b, m, r = model.B
    changed = replace(model, B=(b, m.swapaxes(1, 2), r))
    monkeypatch.setattr(projection, "build_factorial_pomdp", lambda *_: changed)
    with pytest.raises(ValueError, match="proxy-invariant"):
        projection.run_projection()


def test_cli_from_other_directory_roundtrips_both_tables(tmp_path):
    script = ROOT / "scripts/30_run_projection.py"
    cmd = [
        sys.executable,
        str(script),
        "--output-dir",
        "out",
        "--horizon",
        "2",
        "--logits",
        "0",
        "0.7",
    ]
    result = subprocess.run(
        cmd, cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "Synthetic" in result.stdout
    output = tmp_path / "out"
    report = json.loads((output / "projection.json").read_text())
    assert report == projection.run_projection(horizon=2, logits=[0, 0.7])
    assert report["claim_boundary"] == "synthetic-only"
    source = ROOT / report["provenance"]["fixture_path"]
    assert (
        report["provenance"]["fixture_sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    for table in ("actions", "decisions"):
        with (output / f"projection_{table}.csv").open(newline="") as stream:
            saved = list(csv.DictReader(stream))
        for actual, row in zip(saved, report[table], strict=True):
            assert {
                k: v if k == "action" else json.loads(v) for k, v in actual.items()
            } == row

    failed = subprocess.run(
        [*cmd, "--speed-class", "-1"], cwd=tmp_path, capture_output=True, text=True
    )
    assert failed.returncode != 0 and "speed_class" in failed.stderr
    assert json.loads((output / "projection.json").read_text()) == report


def test_parallel_scores_remain_tied_and_entropy_bound_saturates():
    assert projection._entropy_bound(0.0, 4) == 0
    assert projection._entropy_bound(1, 4) == pytest.approx(np.log(4))
    row = projection.run_projection(horizon=1, logits=[0.0])["actions"][0]
    alternatives = [row, dict(row, action="copy")]
    (span,) = projection._intervals(alternatives, -1.0, 1.0)
    assert span["lower"] == -1.0 and span["upper"] == 1.0
    assert span["joint_winners"] == span["projected_winners"] == [row["action"], "copy"]
    assert not span["reversal"]


def test_api_writes_deterministic_report_and_rejects_nonfinite_results(tmp_path):
    report = projection.run_projection(horizon=1)
    first = projection.write_projection(report, tmp_path / "a")
    second = projection.write_projection(report, tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    for csv_path in first.parent.glob("*.csv"):
        assert csv_path.read_bytes() == (second.parent / csv_path.name).read_bytes()
    corrupt = dict(report, logits=[np.nan])
    with pytest.raises(ValueError):
        projection.write_projection(corrupt, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_rerun_replaces_only_prior_projection_outputs(tmp_path):
    target = tmp_path / "reports"
    first = projection.run_projection(horizon=1)
    marker = projection.write_projection(first, target)
    unrelated = target / "notes.txt"
    unrelated.write_text("keep")
    second = projection.run_projection(horizon=2)
    projection.write_projection(second, target)
    assert json.loads(marker.read_text()) == second
    assert unrelated.read_text() == "keep"

    csv_path = target / "projection_decisions.csv"
    csv_path.write_text("hand-edited")
    with pytest.raises(ValueError, match="modified"):
        projection.write_projection(first, target)
    assert csv_path.read_text() == "hand-edited"
    assert json.loads(marker.read_text()) == second
    assert not list(tmp_path.glob(".projection-*"))


@pytest.mark.parametrize(
    "conflict", ["orphan", "wrong_schema", "missing_table", "symlink"]
)
def test_write_preserves_unrelated_targets(tmp_path, conflict):
    report = projection.run_projection(horizon=1)
    target = tmp_path / "reports"
    target.mkdir()
    marker = target / "projection.json"
    data = target / "projection_actions.csv"
    if conflict == "orphan":
        data.write_text("unrelated")
    elif conflict == "wrong_schema":
        marker.write_text("{}")
    elif conflict == "missing_table":
        marker.write_text(json.dumps({"schema": report["schema"]}))
    else:
        data.symlink_to(tmp_path / "missing")
    before = {
        f.name: None if f.is_symlink() else f.read_bytes() for f in target.iterdir()
    }
    with pytest.raises(ValueError):
        projection.write_projection(report, target)
    assert {
        f.name: None if f.is_symlink() else f.read_bytes() for f in target.iterdir()
    } == before
