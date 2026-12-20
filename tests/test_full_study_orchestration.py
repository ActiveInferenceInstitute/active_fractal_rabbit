from __future__ import annotations

import importlib
import sys
from pathlib import Path

from active_fractal_rabbit.types import PipelineResult

full_study = importlib.import_module("scripts.07_run_full_study")


def test_external_lane_unavailable_policy_blocks_final_both_run() -> None:
    assert (
        full_study._external_unavailable_exit_code(
            "both", stop_on_external_unavailable=True
        )
        == 2
    )
    assert (
        full_study._external_unavailable_exit_code(
            "external", stop_on_external_unavailable=False
        )
        == 2
    )


def test_external_lane_unavailable_policy_allows_fixture_development() -> None:
    assert (
        full_study._external_unavailable_exit_code(
            "fixture", stop_on_external_unavailable=True
        )
        is None
    )
    assert (
        full_study._external_unavailable_exit_code(
            "both", stop_on_external_unavailable=False
        )
        is None
    )


def test_external_only_stops_before_fixture_publication(
    repo_sandbox, monkeypatch, capsys
):
    monkeypatch.setattr(full_study, "ROOT", repo_sandbox)
    monkeypatch.setattr(sys, "argv", ["07_run_full_study.py", "--lane", "external"])
    monkeypatch.setattr(full_study, "print_preflight", lambda: None)
    monkeypatch.setattr(full_study, "external_lane_status", lambda: (True, []))
    config_path = repo_sandbox / "configs/fractalrabbit_external.yaml"
    config = full_study.load_config(config_path)
    runs = []
    sweeps = []
    figures = []

    def record_run(run_config, path):
        assert path == config_path
        runs.append(run_config.run_id)
        output = run_config.output_dir
        return PipelineResult(
            run_config.run_id,
            path,
            output,
            output / "observations.csv",
            {},
            None,
            (),
            {},
            {},
        )

    monkeypatch.setattr(full_study, "run_pipeline", record_run)
    monkeypatch.setattr(full_study, "run_replicated_sensitivity", sweeps.append)
    monkeypatch.setattr(
        full_study,
        "generate_figures",
        lambda source, target: figures.append((source, target)),
    )

    assert full_study.main() == 0
    assert runs[0] == config.run_id
    assert len(runs) == 1 + len(
        config.robustness.external_realization_fractal_dimensions
    )
    assert sweeps == [config_path]
    assert figures == [(config.output_dir, repo_sandbox / "output/figures_external")]
    assert not (repo_sandbox / "output/data").exists()
    report = capsys.readouterr().out
    assert "external:figures" in report
    assert "manuscript_variables" not in report
    assert "claim_ledger_artifacts" not in report


def test_scope23_contract_external_path_uses_completed_result_only(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(full_study, "ROOT", tmp_path)
    stale = tmp_path / "output/runs/fractalrabbit_external/observations.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text("old")
    current = tmp_path / "owned/current/observations.csv"
    current.parent.mkdir(parents=True)
    current.write_text("current")
    result = PipelineResult(
        "custom", Path("external.yaml"), current.parent, current, {}, None, (), {}, {}
    )
    assert full_study._external_observations_path(result).read_text() == "current"
    unavailable = full_study._external_observations_path(None)
    assert unavailable != stale
    assert not unavailable.exists()


def test_privacy_utility_canonical_path_uses_configured_fixture_not_external_lane() -> (
    None
):
    fixture_path = full_study._fixture_observations_path(
        full_study.ROOT / "configs" / "default.yaml"
    )
    external_path = full_study._external_observations_path(None)

    assert (
        fixture_path
        == full_study.ROOT / "data" / "fixtures" / "fractalrabbit_sample_large.csv"
    )
    assert fixture_path != external_path
