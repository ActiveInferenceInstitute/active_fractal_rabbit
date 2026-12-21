"""Read run artifacts and collect the values needed for manuscript captions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ..multiplicity_ledger import read_source_ledger
from ..sota_program_figures import sota_program_leaderboard_summary
from .catalog import SUMMARY_FILES
from .common import _config_group


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _optional_rows(path: Path) -> list[dict[str, str]]:
    return _read_rows(path) if path.is_file() else []


def _read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_run_summaries(runs_dir: Path) -> dict[str, dict[str, object]]:
    """Read each shared file once even when multiple panels consume it."""
    by_filename = {
        name: read_source_ledger(runs_dir / name)
        if name == "multiplicity_ledger.json"
        else _read_json(runs_dir / name, {})
        for name in dict.fromkeys(SUMMARY_FILES.values())
    }
    return {key: by_filename[name] for key, name in SUMMARY_FILES.items()}


def _leaderboard_summary(runs_dir: Path) -> dict[str, object]:
    rows = _optional_rows(runs_dir / "sota_program_leaderboard.csv")
    gate = _read_json(runs_dir / "sota_program_gate.json", {})
    return sota_program_leaderboard_summary(rows, gate) or _read_json(
        runs_dir / "sota_benchmark_matrix.json", {}
    )


def _figure_context(
    observations: list[dict[str, str]],
    features: list[dict[str, str]],
    inference: list[dict[str, str]],
    policy: list[dict[str, str]],
    candidate_scores: list[dict[str, object]],
    config: dict[str, object],
    run_metrics: dict[str, object],
    summaries: dict[str, dict[str, object]],
) -> dict[str, object]:
    observation_config = _config_group(config, "observation")
    model_config = _config_group(config, "model")
    thresholds = observation_config.get(
        "speed_thresholds_km_per_day", [10.0, 50.0, 150.0]
    )
    negative = summaries["negative_controls"]
    controls = negative.get("controls", [])
    return {
        "n_observations": len(observations),
        "n_travellers": len({row["ID"] for row in observations}),
        "n_features": len(features),
        "n_inference": len(inference),
        "n_policy": len(policy),
        "n_candidates": len(candidate_scores),
        "first_observations": sum(
            int(row.get("is_first_observation", "0")) for row in features
        ),
        "burst_rule": observation_config.get("burst_threshold_rule", "median_positive"),
        "speed_thresholds": ", ".join(f"{float(item):.0f}" for item in thresholds),
        "smoothing": model_config.get("smoothing", "unknown"),
        "control_count": len(model_config.get("controls", [])),
        "negative_controls_total": negative.get("n_controls", len(controls)),
        "negative_controls_passed": negative.get(
            "n_passed", sum(1 for item in controls if item.get("passed"))
        ),
        "pymdp_exact_delta": run_metrics.get("pymdp_exact_inference_max_abs_delta"),
        "pymdp_loop_delta": run_metrics.get("pymdp_reference_max_abs_posterior_delta"),
        "recovery_reference_mass": run_metrics.get(
            "state_recovery_reference_mean_mass_on_true_cell"
        ),
        "recovery_reference_top1": run_metrics.get(
            "state_recovery_reference_top1_accuracy"
        ),
        "pymdp_median_step_ms": run_metrics.get("pymdp_median_step_runtime_ms"),
        "pymdp_mean_vfe": run_metrics.get("pymdp_mean_vfe"),
        "privacy_frontier_summary": summaries.get("privacy_frontier", {}),
        "regime_diagnostics": summaries.get("regime_mechanism_synthesis", {}).get(
            "regimes", []
        ),
        "regime_switch_phase_summary": summaries["regime_switch_phase_diagnostic"],
    }
