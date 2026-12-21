"""Check that manuscript diagnostics compare only matching prediction tasks."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from active_fractal_rabbit import factorial_pymdp as factorial
from active_fractal_rabbit.anticipatory import (
    anticipatory_payload,
    run_anticipatory_analysis,
)
from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.fractalrabbit import parse_waypoint_csv
from active_fractal_rabbit.model_gates import run_and_write_model_gates
from active_fractal_rabbit.observations import discretize_observations
from active_fractal_rabbit.pipeline import run_pipeline_from_path
from active_fractal_rabbit.pomdp import build_pomdp
from active_fractal_rabbit.pymdp_benchmark import build_pymdp_benchmark_matrix


def _small_sequence():
    config = load_config("configs/default.yaml")
    obs = parse_waypoint_csv("data/fixtures/fractalrabbit_sample.csv")
    return discretize_observations(obs, config.inference), config


def test_writer_keeps_joint_reports_and_non_first_cells_separate(
    repo_sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Execute both real inference engines on the small fixture, lowering
    # only the validation budget to exercise the sparse-validation path.
    cfg = repo_sandbox / "configs/default.yaml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8").replace(
            "fractalrabbit_sample_large.csv", "fractalrabbit_sample.csv"
        ),
        encoding="utf-8",
    )
    run_pipeline_from_path(cfg)
    monkeypatch.setattr(factorial, "FACTORIAL_FULL_POLICY_MAX_STEPS", 1)
    monkeypatch.setattr(factorial, "FACTORIAL_STATE_VALIDATION_MAX_STEPS", 3)
    files = run_and_write_model_gates(
        project_root=repo_sandbox,
        fixture_config=cfg,
        external_config="configs/fractalrabbit_external.yaml",
        external_ready=False,
    )
    sequence = json.loads(files["sequence_fixture"].read_text())
    assert sequence["n_scored_steps"] < sequence["n_observations"]
    assert sequence["prediction_target"] == "spatial cell"
    assert sequence["best_minus_reference_predictive_loss"] is None
    assert sequence["best_minus_pymdp_predictive_loss"] is None
    assert sequence["pymdp_performance_gate"] == "pymdp_unavailable_for_sequence_gate"
    contexts = {row["model"]: row["current_report_context"] for row in sequence["rows"]}
    assert "speed" in contexts["metadata_markov"]
    assert not contexts["first_order_markov"]

    artifact = json.loads(files["factorial_fixture"].read_text())
    total = sequence["n_observations"]
    rows = {r["model"]: r for r in artifact["model_rows"]}
    assert all(r["n_scored_steps"] == total for r in rows.values())
    assert (
        rows["reference_filter"]["prediction_target"]
        == rows["single_factor_pymdp"]["prediction_target"]
    )
    assert len({r["prediction_target"] for r in rows.values()}) == 3
    assert artifact["performance_gate"] == "pymdp_baseline_unavailable"
    assert artifact["best_model"] == "unavailable"
    assert rows[artifact["best_cell_baseline"]]["prediction_target"] == "spatial cell"
    metrics = artifact["metrics"]
    assert not any(key.startswith("factorial_pymdp_gain_vs_") for key in metrics)
    assert metrics["factorial_pymdp_vfe_evaluation_steps"] == 3
    assert metrics["factorial_pymdp_vfe_proxy_steps"] == total - 3
    assert metrics["factorial_pymdp_policy_evaluation_steps"] == 0
    assert "factorial_pymdp_mean_policy_entropy" not in metrics

    matrix = json.loads(files["matrix"].read_text())
    row = next(
        r
        for r in matrix["rows"]
        if r["lane"] == "fixture" and r["gate"] == "factorial_pymdp_latent_modes"
    )
    assert row["model"] == "factorial_pymdp"
    assert row["prediction_target"] == artifact["prediction_target"]
    assert row["n_scored_steps"] == total
    assert row["primary_metric"] == rows["factorial_pymdp"]["mean_predictive_loss"]
    benchmark = build_pymdp_benchmark_matrix(repo_sandbox)
    agents = {r["model"]: r for r in benchmark["rows"]}
    assert (
        agents["factorial_pymdp_agent"]["interpretability_surface"]
        == rows["factorial_pymdp"]["interpretability_surface"]
    )
    assert (
        agents["prequential_sequence_baselines"]["best_minus_pymdp_predictive_loss"]
        is None
    )
    assert benchmark["pymdp_minus_reference_predictive_loss"] is not None


def test_measured_vfe_excludes_trace_placeholders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sequence, cfg = _small_sequence()
    model = factorial.build_factorial_pomdp(sequence, cfg.inference.model)
    monkeypatch.setattr(factorial, "FACTORIAL_STATE_VALIDATION_MAX_STEPS", 3)
    result = factorial.run_factorial_pymdp_inference(
        model, sequence, policy_mode=factorial.STATE_TRANSITION_POLICY_MODE
    )
    measured = list(factorial._sentinel_indices(len(sequence.observations), 3))
    proxy = np.ones(len(sequence.observations), dtype=bool)
    proxy[measured] = False
    np.testing.assert_array_equal(
        result.variational_free_energy[proxy], result.predictive_loss[proxy]
    )
    assert result.metrics["factorial_pymdp_mean_vfe"] == pytest.approx(
        result.variational_free_energy[measured].mean(), abs=1e-12, rel=1e-12
    )


def test_benchmark_blocks_unmatched_and_retained_margins(tmp_path: Path) -> None:
    runs = tmp_path / "output/runs"
    (runs / "default").mkdir(parents=True)
    metrics = {
        "n_observations": 4,
        "mean_predictive_loss": 1.0,
        "mean_posterior_entropy": 0.2,
        "pymdp_mean_predictive_loss": 0.5,
        "pymdp_mean_posterior_entropy": 0.1,
        "pymdp_source_observation_rows": 4,
        "pymdp_inference_rows": 2,
        "pymdp_validation_fraction": 0.5,
    }
    (runs / "default/metrics.json").write_text(json.dumps(metrics))
    (runs / "sequence_baseline_analysis.json").write_text(
        json.dumps({"best_minus_pymdp_predictive_loss": -0.1})
    )
    (runs / "factorial_pymdp_analysis_fixture.json").write_text(
        json.dumps({"performance_gate": "factorial_pymdp_cleared_current_lane"})
    )
    benchmark = build_pymdp_benchmark_matrix(tmp_path)
    assert benchmark["pymdp_minus_reference_predictive_loss"] is None
    assert benchmark["pymdp_minus_reference_posterior_entropy"] is None
    agents = {r["model"]: r for r in benchmark["rows"]}
    assert (
        agents["factorial_pymdp_agent"]["performance_gate"]
        == "pymdp_baseline_unavailable"
    )
    assert (
        agents["prequential_sequence_baselines"]["best_minus_pymdp_predictive_loss"]
        is None
    )


def test_blind_note_follows_the_measured_effect_in_either_direction() -> None:
    sequence, cfg = _small_sequence()
    smoothing = cfg.inference.smoothing
    result = run_anticipatory_analysis(
        sequence,
        build_pomdp(sequence, smoothing),
        smoothing=smoothing,
        gap_fraction=0.5,
        seed=cfg.seed,
    )
    for edge, word in ((-0.5, "lowers"), (0, "unchanged"), (0.5, "raises")):
        contrast = replace(
            result,
            blind_persistence_skill_flat=-1.0,
            blind_persistence_skill_scrp=-1.0 + edge,
        )
        payload = anticipatory_payload(
            contrast, source="fixture", gap_fraction=0.5, seed=cfg.seed
        )
        blind = payload["location_blind_limit"]
        assert blind["n_scored_steps"] == len(sequence.observations)
        assert blind["n_initial_reports"] == sum(sequence.is_first_observation)
        assert blind["speed_clamp_edge"] == edge
        assert word in blind["note"]
        assert payload["gap_filling"]["n_scored_steps"] == result.n_gap_steps
