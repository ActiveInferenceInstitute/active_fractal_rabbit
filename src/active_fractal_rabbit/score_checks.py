"""Reconcile the reported pair with the scores eligible on its locked split."""

from __future__ import annotations

from .artifact_checks import _expect, _flag, _number, _require


def declares_scores(data: dict) -> bool:
    """Distinguish a declared roster from a summary with no score columns."""
    if any(
        key in data
        for key in (
            "aif_candidate",
            "candidate_table_contract",
            "leaderboard_rows",
            "candidate_count",
            "row_count",
        )
    ):
        return True
    # A few historical regime summaries share the schema and have an
    # explicit, empty header. It cannot override evidence in individual rows.
    columns = "leaderboard_columns" in data
    population = "n_travellers" in data.get("run_parameters", {})
    if columns:
        if data["leaderboard_columns"] != [] or population:
            return True
    elif "schema" in data:
        return True

    for key in ("lanes", "diagnostic_lanes", "realization_summaries"):
        if key not in data:
            continue
        grid = key != "lanes"
        if grid and population:
            return True
        rows = data[key]
        if isinstance(rows, dict):
            rows = rows.values()
        elif not isinstance(rows, list):
            continue  # The corresponding lane or grid validator checks the shape.
        for row in rows:
            if isinstance(row, dict) and _sampled(row, grid or columns or population):
                return True
    return False


def _sampled(row: dict, requires_population: bool) -> bool:
    provenance = row.get("provenance")
    if isinstance(provenance, dict) and any(
        key in provenance for key in ("split", "n_scored_steps", "protocol")
    ):
        return True
    # Old program summaries may give a run size or a training-partition
    # count alone. A sampled row or a measured, named pair needs its roster.
    named = any(
        key in row
        for key in (
            "aif_candidate",
            "best_aif_candidate",
            "strongest_fair_baseline",
            "candidate_rows",
        )
    )
    if "n_travellers" in row:
        return requires_population or named
    return (
        named
        and "strongest_fair_loss" in row
        and ("aif_loss" in row or "best_aif_loss" in row)
    )


def _displayed(value: object, field: str) -> float:
    number = _number(value, field)
    _require(number == round(number, 6), f"invalid {field} precision")
    return number


def _regime_projection(item: dict, sample: dict, selected_loss: float | None) -> None:
    """The gate and leakage labels describe the actual realization and candidate."""
    from .sota_program_harness import LEAKAGE_FLOOR_NATS

    _expect(
        item,
        latent_cell_count=sample["latent_cell_count"],
        emission_model=sample["emission_model"],
        missingness_mode=sample["missingness_mode"],
        emission_contract="known_to_all_candidates",
        regime_gate_status="realization_clears"
        if _flag(sample, "realization_clears")
        else "realization_not_cleared",
    )
    gap = _displayed(item["oracle_gap_nats"], "oracle_gap_nats")
    # Both columns are independently rounded from the raw loss. For a
    # non-selected candidate both displayed values may lie on the floor.
    delta = item["mean_loss"] - LEAKAGE_FLOOR_NATS
    _require(abs(gap - delta) <= 1e-6 + 1e-14, "inconsistent oracle gap")
    statuses = ("fails_oracle_floor", "passes_oracle_floor")
    _require(item["leakage_status"] in statuses, "invalid leakage status")
    if selected_loss is not None:
        _require(
            gap == round(selected_loss - LEAKAGE_FLOOR_NATS, 6),
            "inconsistent named oracle gap",
        )
        _expect(item, leakage_status=statuses[selected_loss > LEAKAGE_FLOOR_NATS])
    for value in (gap, delta):
        if value != 0:
            _expect(item, leakage_status=statuses[value > 0])


def check_scores(sample: dict, members: list, *, regime: bool, flat: bool) -> None:
    """Use unrounded embedded scores and allow tied minima on six-place tables."""
    from .sota_program_harness import (
        AIF_CANDIDATE_NAME,
        AIF_FAMILY_NAMES,
        CANDIDATE_FAMILIES,
    )

    aif_names = AIF_FAMILY_NAMES
    if regime:
        from .aif_regime_search import AIF_REGIME_AIF_FAMILY_NAMES

        aif_names = AIF_REGIME_AIF_FAMILY_NAMES
    target_key = "best_aif_candidate" if regime else "aif_candidate"
    target = sample[target_key]
    reference = sample["strongest_fair_baseline"]
    _require(
        target in CANDIDATE_FAMILIES and target in aif_names, "invalid AIF candidate"
    )
    _require(
        reference in CANDIDATE_FAMILIES and reference not in aif_names,
        "invalid fair baseline",
    )
    if not regime:
        _expect(sample, aif_candidate=AIF_CANDIDATE_NAME)
    losses = {
        target: _number(
            sample["best_aif_loss" if regime else "aif_loss"], "AIF loss", 0
        ),
        reference: _number(sample["strongest_fair_loss"], "fair loss", 0),
    }
    _require(isinstance(members, list), "invalid candidate roster")
    scores = {}
    for item in members:
        _require(isinstance(item, dict), "invalid candidate score")
        name = item["candidate"]
        _require(
            name in CANDIDATE_FAMILIES and name not in scores,
            "unknown or duplicate candidate on a split",
        )
        _expect(item, family=CANDIDATE_FAMILIES[name])
        value = _number(item["mean_loss"], "mean_loss", 0)
        scores[name] = value
        if name in losses:
            expected = round(losses[name], 6) if flat else losses[name]
            _require(
                value == expected, "candidate loss disagrees with the paired result"
            )
        if not flat:
            continue
        _displayed(value, "mean_loss")
        role = "aif_reference" if name in aif_names else "fair_baseline"
        if name == target:
            role = target_key
        elif name == reference:
            role = "strongest_fair_baseline"
        _expect(item, role=role)
        for field in ("clustered_ci_low", "clustered_ci_high"):
            if name == target:
                _require(
                    _displayed(item[field], field) == round(sample[field], 6),
                    "inconsistent paired interval projection",
                )
            else:
                _expect(item, **{field: ""})
        if regime:
            _regime_projection(item, sample, losses.get(name))
        else:
            _expect(item, leakage=False)

    _require(
        scores.keys() == CANDIDATE_FAMILIES.keys(), "incomplete candidate leaderboard"
    )
    _require(
        scores[reference] == min(v for k, v in scores.items() if k not in aif_names),
        "baseline is not an eligible minimum",
    )
    if regime:
        _require(
            scores[target] == min(v for k, v in scores.items() if k in aif_names),
            "regime AIF is not an eligible minimum",
        )
