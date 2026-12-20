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
        "comparisons": _select(
            ledger, "alpha", "fdr_q", "family_size", "comparisons", "group_counts"
        ),
        "integrity": _select(
            detector,
            "combined_integrity_gate_passed",
            "mid_rate",
            "seed_order",
            "n_scored",
            "per_mode",
            "structure_null",
            "power_check",
            "clean_fit_sensitivity",
        ),
        "repeats": {
            **_select(
                repeats,
                "completed_count",
                "unavailable_count",
                "distinct_draws",
                "n_graceful_degradation",
                "n_min_collection_found",
                "execution",
                "can_claim_graceful_repeated_tradeoff",
            ),
            "rows": rows,
        },
        "gaps": _select(
            prediction,
            "gap_filling",
            "location_blind_limit",
            "n_gap_steps",
            "source_label",
        ),
        "factorial": {
            **_select(model, "n_scored_steps", "policy_evaluation_steps"),
            "validated": model["metrics"]["factorial_pymdp_vfe_evaluation_steps"],
            "proxy": model["metrics"]["factorial_pymdp_vfe_proxy_steps"],
            "models": [
                _select(
                    row,
                    "model",
                    "prediction_target",
                    "mean_predictive_loss",
                    "n_scored_steps",
                )
                for row in model["model_rows"]
                if row.get("implemented")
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
