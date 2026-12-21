"""Check the internal consistency of a portable, synthetic-only study viewer.

Only the six named JSON payloads are inputs. Original source paths are metadata
and are never followed. This is neither a raw-data replay nor a release gate.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .anticipatory import ANTICIPATORY_SCHEMA
from .factorial_pymdp import (
    FACTORIAL_FULL_POLICY_MAX_STEPS,
    FACTORIAL_OBSERVATIONS,
    FACTORIAL_PYMDP_SCHEMA,
    FACTORIAL_STATE_VALIDATION_MAX_STEPS,
    FULL_POLICY_MODE,
    _report_target,
    STATE_TRANSITION_POLICY_MODE,
)
from .multiplicity_ledger import (
    MULTIPLICITY_LEDGER_SCHEMA,
    comparison_group_counts as comparison_group_counts,
    validate_ledger_decisions as _ledger,
)
from .objectives import skill_score
from .poisoning_robustness import POISONING_ROBUSTNESS_SCHEMA
from .artifact_checks import _expect, _flag, _number, _require, _unique_object
from .integrity_checks import validate_integrity
from .privacy_utility_frontier import REID_RISK_CEILING, UTILITY_FLOOR_BITS
from .privacy_utility_repeats import PRIVACY_UTILITY_REPEATS_SCHEMA, _ranges
from .robustness import summarize_variance_bands


def _grid_decisions(row: dict, bins: list[int]) -> None:
    """A necessary endpoint order cannot establish an all-grid trend."""
    steps = row["grid_measurements"]
    _require([r["spatial_bins"] for r in steps] == bins, "inconsistent privacy grids")
    utility = [_number(r["excess_utility_bits"], "excess_utility_bits") for r in steps]
    risk = [
        _number(r["reid_event_uniqueness"], "reid_event_uniqueness", 0, 1)
        for r in steps
    ]
    sd = [_number(r["shuffle_floor_sd"], "shuffle_floor_sd", 0) for r in steps]
    for key in ("finest_reid_event_uniqueness", "coarsest_reid_event_uniqueness"):
        _number(row[key], key, 0, 1)
    _number(row["max_shuffle_floor_sd"], "max_shuffle_floor_sd", 0)
    utility_falls = all(a >= b - 1e-9 for a, b in zip(utility, utility[1:]))
    risk_falls = all(a >= b - 1e-9 for a, b in zip(risk, risk[1:]))
    _expect(
        row,
        finest_excess_utility_bits=utility[0],
        coarsest_excess_utility_bits=utility[-1],
        finest_reid_event_uniqueness=risk[0],
        coarsest_reid_event_uniqueness=risk[-1],
        max_shuffle_floor_sd=max(sd),
        utility_monotone_decreasing=utility_falls,
        risk_monotone_decreasing=risk_falls,
        graceful_degradation_tradeoff=utility_falls and risk_falls,
        min_collection_found=any(
            u >= UTILITY_FLOOR_BITS and r < REID_RISK_CEILING
            for u, r in zip(utility, risk, strict=True)
        ),
    )


def _privacy(data: dict, variance: dict) -> None:
    draws = variance["realizations"]
    _require(isinstance(draws, list) and draws, "missing variance realizations")
    count = len(draws)
    lane, generation = variance["execution"], variance["generation_id"]
    _require(
        lane in {"fixture", "external"} and isinstance(generation, str) and generation,
        "missing variance execution or generation_id",
    )
    _expect(
        variance,
        n_realizations=count,
        metrics=summarize_variance_bands(draws)["metrics"],
    )
    _expect(
        data,
        input_mode="current_generation",
        execution=lane,
        generation_id=generation,
        required_realization_count=count,
    )
    names = [f"variance_realization_{i + 1}" for i in range(count)]
    sources = variance["observation_sources"]
    _require(set(sources) == set(names), "incomplete variance observation_sources")
    rows = data["rows"]
    _require(
        [r["realization_id"] for r in rows] == ["canonical_fixture", *names],
        "unexpected or duplicate privacy realization_id",
    )
    _expect(rows[0], status="completed")
    canonical = rows[0]["content_sha256"]
    bins = data["grid_regimes"]
    _require(
        isinstance(bins, list)
        and len(bins) >= 2
        and all(type(b) is int and b > 0 for b in bins)
        and all(a > b for a, b in zip(bins, bins[1:])),
        "invalid privacy grid_regimes",
    )
    completed, fingerprints = [], {}
    parsed_by_file, first_seen = {}, {}
    for index, row in enumerate(rows):
        name = row["realization_id"]
        expected = sources[name]["sha256"] if index else canonical
        parsed = (
            sources[name]["observations_sha256"]
            if index
            else row["observations_sha256"]
        )
        _require(
            re.fullmatch("[a-f0-9]{64}", parsed)
            and parsed_by_file.setdefault(expected, parsed) == parsed,
            f"{name} invalid parsed observations",
        )
        _require(re.fullmatch("[a-f0-9]{64}", expected), f"{name} invalid sha256")
        if row["status"] == "unavailable":
            _require(
                isinstance(row["reason"], str)
                and row["reason"].strip()
                and set(row) <= {"status", "source", "realization_id", "reason"},
                f"{name} unavailable row must have a reason and no measurements",
            )
            continue
        _expect(
            row,
            status="completed",
            content_sha256=expected,
            observations_sha256=parsed,
            duplicate_of=first_seen.get(parsed),
            duplicate_of_canonical=first_seen.get(parsed) == "canonical_fixture",
        )
        first_seen.setdefault(parsed, name)
        _require(
            lane != "fixture" or expected == canonical, f"{name} differs from fixture"
        )
        md5 = row["content_md5"]
        _require(
            re.fullmatch("[a-f0-9]{32}", md5)
            and fingerprints.setdefault(expected, md5) == md5,
            f"{name} inconsistent content_md5",
        )
        _grid_decisions(row, bins)
        completed.append(row)

    distinct = len(first_seen)
    _require(
        len(set(fingerprints.values())) == len(fingerprints),
        "conflicting content fingerprints",
    )
    complete = len(rows) == len(completed)
    graceful = sum(r["graceful_degradation_tradeoff"] for r in completed)
    minimum = sum(_flag(r, "min_collection_found") for r in completed)
    status = "complete" if distinct > 1 else "complete_duplicate_reruns_only"
    # A portable review never follows paths from the receipt. A positive
    # external claim requires the producer's complete fixture exclusions.
    excluded = data.get("fixture_observations_sha256")
    nonfixture = 0
    if (
        lane == "external"
        or excluded is not None
        or "distinct_nonfixture_inputs" in data
    ):
        _require(
            isinstance(excluded, list)
            and rows[0]["observations_sha256"] in excluded
            and all(
                isinstance(d, str) and re.fullmatch("[a-f0-9]{64}", d) for d in excluded
            )
            and sorted(set(excluded)) == excluded,
            "invalid fixture exclusions",
        )
        nonfixture = len(first_seen.keys() - set(excluded))
        _expect(data, distinct_nonfixture_inputs=nonfixture)
    repeated = lane == "external" and complete and nonfixture == count and count >= 2
    _expect(
        data,
        status=status if complete else "partial_repeats_unavailable",
        all_required_completed=complete,
        completed_count=len(completed),
        unavailable_count=len(rows) - len(completed),
        distinct_draws=distinct,
        distinct_variance_inputs=distinct - 1,
        producer_bound_count=len(completed) - 1,
        distinct_current_repeats=repeated,
        duplicate_of_canonical_count=sum(
            r["duplicate_of_canonical"] for r in completed
        ),
        independent_repeats=False if distinct < len(completed) else None,
        n_graceful_degradation=graceful,
        n_min_collection_found=minimum,
        ranges=_ranges(completed),
        can_claim_graceful_repeated_tradeoff=repeated and graceful == len(rows),
        can_claim_min_collection_replicates=repeated and minimum == len(rows),
    )


def _anticipatory(data: dict) -> None:
    _require(
        data["source_label"] in {"fixture", "supplied simulation"},
        "invalid source_label",
    )
    gap, blind = data["gap_filling"], data["location_blind_limit"]
    n, first = blind["n_scored_steps"], blind["n_initial_reports"]
    gaps = data["n_gap_steps"]
    _require(
        all(type(x) is int and x > 0 for x in (n, first, gaps)) and gaps <= n - first,
        "inconsistent gap and initial report counts",
    )
    _expect(gap, n_scored_steps=gaps)
    for regime in (gap, blind):
        # Older exports only retain losses for the masked reports. If any
        # loss is supplied, require the full triplet and recompute both skills.
        if regime is gap or any(k.endswith("_brier") for k in regime):
            floor = _number(regime["persistence_brier"], "persistence_brier", 0, 2)
            for label in ("flat", "scrp"):
                loss = _number(regime[f"{label}_brier"], f"{label}_brier", 0, 2)
                _expect(
                    regime,
                    **{f"{label}_skill_vs_persistence": skill_score(loss, floor)},
                )
        scrp = _number(
            regime["scrp_skill_vs_persistence"], "scrp_skill_vs_persistence", high=1
        )
        flat = _number(
            regime["flat_skill_vs_persistence"], "flat_skill_vs_persistence", high=1
        )
        _expect(regime, speed_clamp_edge=scrp - flat)
        _require(
            np.sign(regime["speed_clamp_edge"]) == np.sign(scrp - flat),
            "incorrect Brier sign",
        )
    direction = (
        "raises skill"
        if blind["speed_clamp_edge"] > 0
        else "lowers skill"
        if blind["speed_clamp_edge"] < 0
        else "leaves skill unchanged"
    )
    _require(
        direction in blind["note"],
        "location_blind_limit note contradicts the Brier skill contrast",
    )


def _factorial(data: dict) -> None:
    n = data["n_scored_steps"]
    _require(type(n) is int and n > 0, "invalid n_scored_steps")
    target = f"joint report ({len(FACTORIAL_OBSERVATIONS)} modalities)"
    full = n <= FACTORIAL_FULL_POLICY_MAX_STEPS
    policy = n if full else 0
    validated = 0 if full else min(n, FACTORIAL_STATE_VALIDATION_MAX_STEPS)
    measured = policy + validated
    _expect(
        data,
        lane="fixture",
        status="completed",
        prediction_target=target,
        observation_modalities=list(FACTORIAL_OBSERVATIONS),
        comparison_status="no_matched_factorial_target",
        best_model="unavailable",
        performance_gate="pymdp_baseline_unavailable",
        policy_mode=FULL_POLICY_MODE if full else STATE_TRANSITION_POLICY_MODE,
        policy_evaluation_steps=policy,
    )
    metrics = data["metrics"]
    _expect(
        metrics,
        factorial_pymdp_inference_rows=float(n),
        factorial_pymdp_vfe_evaluation_steps=float(measured),
        factorial_pymdp_vfe_proxy_steps=float(n - measured),
        factorial_pymdp_policy_evaluation_steps=float(policy),
        factorial_pymdp_state_validation_steps=float(validated),
        factorial_pymdp_state_transition_prior_steps=float(n - policy),
    )
    loss = _number(
        metrics["factorial_pymdp_mean_predictive_loss"], "mean_predictive_loss", 0
    )
    models = data["model_rows"]
    names = [r["model"] for r in models]
    _require(len(names) == len(set(names)), "duplicate prediction model")
    _require(
        set(names)
        == {
            "reference_filter",
            "single_factor_pymdp",
            "factorial_pymdp",
            "switching_hmm",
            "particle_state_space",
            "persistence",
        },
        "unexpected prediction model inventory",
    )
    single = data["single_factor_observation_modalities"]
    _require(isinstance(single, list) and single, "missing single-factor modalities")
    _require(
        set(single) <= set(FACTORIAL_OBSERVATIONS) and len(set(single)) == len(single),
        "unknown or duplicate single-factor modality",
    )
    for row in models:
        name = row["model"]
        implemented = _flag(row, "implemented")
        if name in ("reference_filter", "single_factor_pymdp"):
            _expect(row, prediction_target=_report_target(tuple(single)))
            if (
                name == "reference_filter"
                or row["mean_predictive_loss"] is not None
                or row["n_scored_steps"] is not None
            ):
                _expect(row, implemented=True)
            if row["mean_predictive_loss"] is not None:
                _number(row["mean_predictive_loss"], name, 0)
            if row["n_scored_steps"] is not None:
                steps = _number(row["n_scored_steps"], "n_scored_steps", 1)
                _require(steps.is_integer(), "nonintegral n_scored_steps")
        elif name in ("switching_hmm", "particle_state_space", "persistence"):
            _expect(
                row,
                implemented=True,
                prediction_target="spatial cell",
                n_scored_steps=n,
                mean_predictive_loss=_number(
                    metrics[f"{name}_mean_predictive_loss"], name, 0
                ),
            )
        else:
            _require(name == "factorial_pymdp" and implemented, "unexpected model row")
    rows = [r for r in models if r["model"] == "factorial_pymdp"]
    _require(len(rows) == 1, "expected one factorial_pymdp model row")
    _expect(
        rows[0],
        prediction_target=target,
        n_scored_steps=n,
        mean_predictive_loss=loss,
        performance_gate=data["performance_gate"],
    )


def load_checked_study(runs: Path, *, digests: dict[str, str] | None = None) -> dict:
    """Check six synthetic artifacts and optionally record their exact file digests.

    The caller's mapping is updated only if every check succeeds. Digests bind
    file bytes before normalization of undefined per-speed Brier skills.
    """
    schemas = {
        "multiplicity_ledger": MULTIPLICITY_LEDGER_SCHEMA,
        "variance_bands": "active-fractal-rabbit-variance-bands-v1",
        "privacy_utility_frontier_repeats": PRIVACY_UTILITY_REPEATS_SCHEMA,
        "poisoning_robustness": POISONING_ROBUSTNESS_SCHEMA,
        "anticipatory_analysis": ANTICIPATORY_SCHEMA,
        "factorial_pymdp_analysis_fixture": FACTORIAL_PYMDP_SCHEMA,
    }
    checks = {
        "multiplicity_ledger": _ledger,
        "poisoning_robustness": lambda data: validate_integrity(
            data,
            lane="fixture",
            observations_sha256=payloads["privacy_utility_frontier_repeats"]["rows"][0][
                "observations_sha256"
            ],
        ),
        "anticipatory_analysis": _anticipatory,
        "factorial_pymdp_analysis_fixture": _factorial,
    }
    payloads = {}
    checked_digests = {}
    for key, schema in schemas.items():
        path = Path(runs) / f"{key}.json"
        try:
            _require(
                path.is_file() and not path.is_symlink(), "expected a regular artifact"
            )
            content = path.read_bytes()
            checked_digests[path.name] = hashlib.sha256(content).hexdigest()
            data = json.loads(content, object_pairs_hook=_unique_object)
            _require(isinstance(data, dict), "expected a JSON object")
            _expect(data, schema=schema)
            if key == "anticipatory_analysis":
                # A speed category with zero persistence Brier has undefined
                # skill. Preserve it as JSON null, never as a numeric score.
                by_speed = data["gap_skill_vs_persistence_by_speed_cat"]
                for category, skill in by_speed.items():
                    if isinstance(skill, float) and math.isnan(skill):
                        by_speed[category] = None
            json.dumps(data, allow_nan=False)
            if key in checks:
                checks[key](data)
            elif key == "privacy_utility_frontier_repeats":
                _privacy(data, payloads["variance_bands"])
            payloads[key] = data
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            ArithmeticError,
        ) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    if digests is not None:
        digests.update(checked_digests)
    return payloads
