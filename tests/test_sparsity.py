from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import pytest

from active_fractal_rabbit.config import FRACTALRABBIT_PINNED_COMMIT, load_config
from active_fractal_rabbit.fractalrabbit import parse_waypoint_csv
from active_fractal_rabbit.observations import discretize_observations
from active_fractal_rabbit.pomdp import build_pomdp
from active_fractal_rabbit.pymdp_agent import run_pymdp_inference
from active_fractal_rabbit.sparsity import (
    DEEP_LATENT_MODALITIES,
    SPARSITY_SCHEMA,
    run_sparsity_analysis,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = (ROOT / "data" / "fixtures" / "fractalrabbit_sample_large.csv").resolve()


def _config(tmp_path: Path, seed: int = 7) -> Path:
    path = tmp_path / f"sparsity_{seed}.yaml"
    path.write_text(
        textwrap.dedent(
            f"""
            run_id: sparsity_{seed}
            seed: {seed}
            fractalrabbit:
              upstream_commit: {FRACTALRABBIT_PINNED_COMMIT}
              execution: fixture
              fixture_csv: {FIXTURE}
            observation:
              spatial_bins: 3
              time_bins_per_day: 4
            model:
              smoothing: 0.05
            closed_loop:
              iterations: 1
              candidates: []
            """
        ),
        encoding="utf-8",
    )
    return path


def test_sparsity_analysis_schema_and_monotone_evidence(tmp_path) -> None:
    config_path = _config(tmp_path)
    summary_path = run_sparsity_analysis(config_path)
    payload = json.loads(summary_path.read_text(encoding="utf-8"))

    assert payload["schema"] == SPARSITY_SCHEMA == "active-fractal-rabbit-sparsity-v2"
    assert payload["n_levels"] == 4
    levels = sorted(payload["levels"], key=lambda item: item["fraction"], reverse=True)
    assert [level["fraction"] for level in levels] == [1.0, 0.75, 0.5, 0.25]
    # report counts strictly decrease with the fraction
    counts = [level["n_reports"] for level in levels]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] == 2400.0
    for level in levels:
        # full model dominates the deep-latent model at every density
        assert (
            level["full_mean_mass_on_true_cell"]
            >= level["latent_mean_mass_on_true_cell"]
        )
        # pymdp matched-prior validation holds at every level
        assert level["pymdp_exact_inference_max_abs_delta"] < 1e-4
        assert level["pymdp_validation_rows"] == 32.0
        assert "pymdp_latent_mean_mass_on_true_cell" not in level
        assert 0.0 <= level["pymdp_latent_sentinel_mean_mass_on_true_cell"] <= 1.0
        assert level["pymdp_source_observation_rows"] == level["n_reports"]
        assert 0.0 < level["pymdp_validation_fraction"] <= 1.0
        assert 0.0 <= level["latent_top1_accuracy"] <= 1.0
    assert "not empirical mobility findings" in payload["caveat"]
    assert "deterministic sentinel rows" in payload["caveat"]

    # At full density the source rows are the complete sorted fixture. Score
    # an independent pymdp trace directly, without using state_recovery.
    inference = load_config(config_path).inference
    sequence = discretize_observations(parse_waypoint_csv(FIXTURE), inference)
    model = build_pomdp(
        sequence,
        inference.smoothing,
        inference.model.controls,
        modalities=DEEP_LATENT_MODALITIES,
    )
    count = int(levels[0]["pymdp_validation_rows"])
    indices = np.linspace(0, len(sequence.observations) - 1, count, dtype=int)
    trace = run_pymdp_inference(
        model, sequence, validation_indices=tuple(indices.tolist())
    ).posterior_states
    expected = trace[np.arange(count), sequence.spatial_states[indices]].mean()
    assert levels[0]["pymdp_latent_sentinel_mean_mass_on_true_cell"] == pytest.approx(
        expected
    )
    assert expected != pytest.approx(levels[0]["latent_mean_mass_on_true_cell"])


def test_sparsity_is_deterministic_per_seed_and_flips_with_seed(tmp_path) -> None:
    first = json.loads(
        run_sparsity_analysis(_config(tmp_path, seed=7)).read_text(encoding="utf-8")
    )
    second = json.loads(
        run_sparsity_analysis(_config(tmp_path, seed=7)).read_text(encoding="utf-8")
    )
    assert first["levels"] == second["levels"]

    other = json.loads(
        run_sparsity_analysis(_config(tmp_path, seed=8)).read_text(encoding="utf-8")
    )
    assert first["levels"] != other["levels"]


def test_sparsity_rejects_external_configs_and_bad_fractions(tmp_path) -> None:
    config = _config(tmp_path)
    with pytest.raises(ValueError, match="fractions"):
        run_sparsity_analysis(config, fractions=(1.5,))
    external = tmp_path / "external.yaml"
    external.write_text(
        textwrap.dedent(
            f"""
            run_id: ext
            fractalrabbit:
              upstream_commit: {FRACTALRABBIT_PINNED_COMMIT}
              execution: external
            observation:
              spatial_bins: 3
              time_bins_per_day: 4
            model:
              smoothing: 0.05
            closed_loop:
              iterations: 1
              candidates: []
            """
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fixture"):
        run_sparsity_analysis(external)


def test_large_fixture_contract() -> None:
    lines = FIXTURE.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ID,Days,x(km),y(km)"
    assert len(lines) == 2401
    travellers = {line.split(",")[0] for line in lines[1:]}
    assert len(travellers) == 5
    days = [float(line.split(",")[1]) for line in lines[1:]]
    assert max(days) <= 36.0
    assert max(days) > 24.0


def test_sparsity_levels_emit_actual_fraction_and_calibration(tmp_path) -> None:
    """actual_fraction is the honest sparsity level; Brier keys follow H2 per level."""

    summary_path = run_sparsity_analysis(_config(tmp_path, seed=11))
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    levels = sorted(payload["levels"], key=lambda item: item["fraction"], reverse=True)
    for level in levels:
        assert 0.0 < level["actual_fraction"] <= 1.0
        # 480 reports/traveller divide evenly, so requested == actual on this fixture.
        assert level["actual_fraction"] == pytest.approx(level["fraction"])
        assert 0.0 <= level["full_brier"] <= 2.0
        assert 0.0 <= level["latent_brier"] <= 2.0
        # H2 at every density: observing location calibrates strictly better.
        assert level["full_brier"] < level["latent_brier"]
        assert level["full_brier_skill_score"] > level["latent_brier_skill_score"]
    assert "actual_fraction" in payload["caveat"]


def test_report_density_peaks_are_specific_to_estimator(tmp_path):
    path = run_sparsity_analysis(_config(tmp_path))
    data = json.loads(path.read_text())
    for estimator, key in (
        ("primary", "latent_mean_mass_on_true_cell"),
        ("resample_mean", "latent_mean_mass_subsample_mean"),
    ):
        highest = max(row[key] for row in data["levels"])
        assert data["peak_mean_reports_per_traveller"][estimator] == [
            row["mean_reports_per_traveller"]
            for row in data["levels"]
            if row[key] == highest
        ]
    assert "additional draws only" in data["caveat"]
    with pytest.raises(ValueError, match="fractions"):
        run_sparsity_analysis(_config(tmp_path), fractions=())
