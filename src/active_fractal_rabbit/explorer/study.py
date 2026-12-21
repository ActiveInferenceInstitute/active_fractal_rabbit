"""Build a portable, read-only view of the measurements from a completed study."""

from __future__ import annotations

from pathlib import Path

from ..study_checks import load_checked_study
from .page import render_page
from .replay import ROOT

DEFAULT_RUNS = ROOT / "output" / "runs"
DEFAULT_REVIEW = ROOT / "output" / "review" / "study.html"


def _select(data, *keys):
    return {key: data[key] for key in keys}


def _comparisons(ledger: dict) -> dict:
    """Include checked identifiers and measurements, excluding free-form metadata."""
    results = []
    for row in ledger["comparisons"]:
        record = _select(
            row,
            "comparison_id",
            "family",
            "mean_advantage_nats",
            "clustered_ci_low",
            "uncorrected_p",
            "holm_adjusted_p",
            "bh_adjusted_p",
            "individually_clears",
            "holm_survives",
            "bh_survives",
        )
        for key in (
            "clustered_ci_high",
            "bootstrap_p",
            "leakage_floor_ok",
            "lane_gate_clears",
            "n_holdout_travellers",
            "raw_below_alpha",
            "holm_meets_threshold",
            "bh_meets_threshold",
        ):
            if key in row:
                record[key] = row[key]
        results.append(record)
    # The checker requires exact equality of this map with the derived counts.
    return {
        **_select(ledger, "alpha", "fdr_q", "family_size", "group_counts"),
        "comparisons": results,
    }


def _protocol(data: dict) -> dict:
    metrics = (
        "paired_auc_by_seed",
        "vfe_auc_mean",
        "vfe_auc_ci",
        "markov_auc_mean",
        "markov_auc_ci",
        "vfe_minus_markov_delta_mean",
        "vfe_minus_markov_delta_ci",
        "novelty_auc_mean",
        "ci_separated_vs_chance",
        "ci_separated_vs_markov",
        "marginal_direction",
        "paired_direction",
        "vfe_paired_advantage",
    )
    control = ("seed", "rate", "mode", "real_auc", "null_p95", "gate_passed")
    return {
        "per_mode": {
            mode: {key: _select(row, *metrics) for key, row in rates.items()}
            for mode, rates in data["per_mode"].items()
        },
        "structure_null": {
            mode: _select(
                row,
                *control,
                "p_value",
                "p_value_method",
                "null_mean",
                "null_exceedances",
                "empirical_tail_fraction",
            )
            for mode, row in data["structure_null"].items()
        },
        "power_check": _select(data["power_check"], *control, "injected_spike_nats"),
        "integrity_gate_passed": data["integrity_gate_passed"],
    }


def _gap_metrics(data: dict) -> dict:
    return _select(
        data,
        "n_scored_steps",
        "scrp_skill_vs_persistence",
        "flat_skill_vs_persistence",
        "speed_clamp_edge",
    )


def _snapshot(runs: Path) -> dict:
    """Allow-list reported measurements. Original data paths never enter the page."""
    hashes = {}
    sources = load_checked_study(runs, digests=hashes)
    ledger = sources["multiplicity_ledger"]
    detector = sources["poisoning_robustness"]
    repeats = sources["privacy_utility_frontier_repeats"]
    prediction = sources["anticipatory_analysis"]
    model = sources["factorial_pymdp_analysis_fixture"]
    repeat_fields = (
        "duplicate_of_canonical",
        "duplicate_of",
        "utility_monotone_decreasing",
        "risk_monotone_decreasing",
        "graceful_degradation_tradeoff",
        "min_collection_found",
        "finest_excess_utility_bits",
        "coarsest_excess_utility_bits",
        "finest_reid_event_uniqueness",
        "coarsest_reid_event_uniqueness",
    )
    rows = []
    for record in repeats["rows"]:
        row = _select(record, "realization_id", "status")
        if record["status"] == "completed":
            row.update(_select(record, *repeat_fields))
        rows.append(row)
    return {
        "schema": "rabbit-study-review/v1",
        "scope": "synthetic-only",
        "sha256": hashes,
        "comparisons": _comparisons(ledger),
        "integrity": {
            **_select(
                detector,
                "combined_integrity_gate_passed",
                "mid_rate",
                "seed_order",
                "n_scored",
            ),
            **_protocol(detector),
            "clean_fit_sensitivity": _protocol(detector["clean_fit_sensitivity"]),
        },
        "repeats": {
            **_select(
                repeats,
                "completed_count",
                "unavailable_count",
                "distinct_draws",
                "distinct_variance_inputs",
                "producer_bound_count",
                "distinct_current_repeats",
                "n_graceful_degradation",
                "n_min_collection_found",
                "execution",
                "can_claim_graceful_repeated_tradeoff",
            ),
            "rows": rows,
        },
        "gaps": {
            **_select(prediction, "n_gap_steps", "source_label"),
            "gap_filling": _gap_metrics(prediction["gap_filling"]),
            "location_blind_limit": _gap_metrics(prediction["location_blind_limit"]),
        },
        "factorial": {
            **_select(model, "n_scored_steps", "policy_evaluation_steps"),
            "validated": model["metrics"]["factorial_pymdp_vfe_evaluation_steps"],
            "proxy": model["metrics"]["factorial_pymdp_vfe_proxy_steps"],
            "models": [
                _select(
                    row,
                    "model",
                    "implemented",
                    "prediction_target",
                    "mean_predictive_loss",
                    "n_scored_steps",
                )
                for row in model["model_rows"]
            ],
        },
    }


def review_study(
    runs: Path = DEFAULT_RUNS,
    output: Path = DEFAULT_REVIEW,
    *,
    verify_only: bool = False,
) -> Path:
    """Compare every byte when reopening an existing page. Never overwrite a review."""
    try:
        snapshot = _snapshot(Path(runs))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Incomplete study inputs: {exc}") from exc
    expected = render_page("study.html", "study.js", ("study.css",), snapshot)
    path = Path(output)
    if (
        path.is_symlink()
        or (path.exists() and not path.is_file())
        or path.suffix.lower() != ".html"
    ):
        raise ValueError("Choose a regular .html file for the study review")
    if verify_only or path.exists():
        if path.read_bytes() != expected:
            raise ValueError(
                "Study review differs from current data or code. Preserve it and choose another path."
            )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(expected)
    return path
