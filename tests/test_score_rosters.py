"""The reported pair must be the pair selected from the retained scores."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from active_fractal_rabbit.aif_regime_search import run_and_write_aif_regime_search
from active_fractal_rabbit.comparison_checks import validate_lanes, validate_regimes
from active_fractal_rabbit.model_comparison import (
    ModelComparisonError,
    build_model_comparison,
)
from active_fractal_rabbit.sota_program_harness import (
    AIF_CANDIDATE_NAME,
    AIF_FAMILY_NAMES,
    LEAKAGE_FLOOR_NATS,
    build_inference_config,
    gate_payload,
    leaderboard_csv_bytes,
    robustness_diagnostic_payload,
    run_diagnostic_robustness_suite,
    run_program,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs/default.yaml"
KINDS = ("primary", "diagnostic", "regime", "repeated")


@pytest.fixture(scope="module")
def scores(tmp_path_factory):
    cfg = build_inference_config(CONFIG, spatial_bins=3)
    options = dict(n_travellers=6, n_boot=31, boot_seed=9)
    search, _ = run_and_write_aif_regime_search(
        CONFIG,
        tmp_path_factory.mktemp("scores"),
        **options,
        spatial_bins=3,
        regime_ids=("identity_emission_collapse",),
        realization_seeds=(20260625,),
        diagnostic_realization_seeds=(2026, 2027),
    )
    return {
        "primary": gate_payload(run_program(cfg, **options)),
        "diagnostic": robustness_diagnostic_payload(
            run_diagnostic_robustness_suite(
                cfg,
                **options,
                lane_ids=("high_motion_draw_2026",),
            )
        ),
        "regime": search,
        "repeated": search["diagnostic_repetitions"],
    }


def _verify(kind, table):
    if kind in ("diagnostic", "repeated") and "leaderboard_rows" in table:
        csv = leaderboard_csv_bytes(
            table["leaderboard_rows"], table["leaderboard_columns"]
        )
        table["leaderboard_csv_sha256"] = hashlib.sha256(csv).hexdigest()
    if kind in ("regime", "repeated"):
        validate_regimes(table, diagnostic=kind == "repeated")
    else:
        validate_lanes(table, diagnostic=kind == "diagnostic")


def _sample(kind, table):
    if kind == "primary":
        row = table["lanes"]["fractalrabbit"]
        return row, row["candidate_rows"]
    if kind == "diagnostic":
        return next(iter(table["diagnostic_lanes"].values())), table["leaderboard_rows"]
    row = table["realization_summaries"][0]
    return row, [
        item
        for item in table["leaderboard_rows"]
        if item["realization_seed"] == row["realization_seed"]
    ]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize(
    "damage",
    [
        "dropped",
        "unknown",
        "duplicate",
        "null",
        "boolean",
        "negative",
        "infinite",
        "family",
        "unknown_fair",
        "other_aif",
        "wrong_named",
        "better_fair",
    ],
)
def test_pair_requires_complete_eligible_score_roster(scores, kind, exact, damage):
    table = deepcopy(scores[kind])
    if not exact:
        del table["comparison_precision"]
    _verify(kind, table)
    row, members = _sample(kind, table)
    regime = kind in ("regime", "repeated")
    names = {v["candidate"]: v for v in members}
    key = "best_aif_candidate" if regime else "aif_candidate"
    winner = names[row[key]]
    rival = next(
        v
        for k, v in names.items()
        if k not in AIF_FAMILY_NAMES and k != row["strongest_fair_baseline"]
    )
    if damage == "dropped":
        if kind == "primary":
            del row["candidate_rows"]
        else:
            del table["leaderboard_rows"]
    elif damage == "unknown":
        winner["candidate"] = "unlisted"
    elif damage == "duplicate":
        winner["candidate"] = rival["candidate"]
    elif damage == "family":
        winner["family"] = "classical_sequence"
    elif damage == "unknown_fair":
        row["strongest_fair_baseline"] = "absent"
    elif damage == "wrong_named":
        winner["mean_loss"] += 0.000001
    elif damage == "better_fair":
        rival["mean_loss"] = 0.01
    elif damage == "other_aif":
        if regime:
            next(
                v for k, v in names.items() if k in AIF_FAMILY_NAMES and k != row[key]
            )["mean_loss"] = 0.01
        else:
            assert row[key] == AIF_CANDIDATE_NAME
            row[key] = "soft_filter"
    else:
        rival["mean_loss"] = {
            "null": None,
            "negative": -0.01,
            "boolean": True,
            "infinite": float("inf"),
        }[damage]
    with pytest.raises((ValueError, KeyError)):
        _verify(kind, table)


@pytest.mark.parametrize("kind", KINDS[1:])
@pytest.mark.parametrize(
    "field", ["role", "endpoint", "unexpected_ci", "leakage", "unrounded"]
)
def test_rebinding_csv_cannot_validate_a_contradictory_score(scores, kind, field):
    table = deepcopy(scores[kind])
    row, members = _sample(kind, table)
    regime = kind != "diagnostic"
    target = row["best_aif_candidate" if regime else "aif_candidate"]
    picked = next(v for v in members if v["candidate"] == target)
    other = next(v for v in members if v["candidate"] != target)
    if field == "role":
        picked["role"] = "fair_baseline"
    elif field == "endpoint":
        picked["clustered_ci_high"] += 0.01
    elif field == "unexpected_ci":
        other["clustered_ci_low"] = 0.0
    elif field == "unrounded":
        other["mean_loss"] += 1e-9
    elif regime:
        picked["leakage_status"] = (
            "fails_oracle_floor" if row["leakage_floor_ok"] else "passes_oracle_floor"
        )
    else:
        picked["leakage"] = True
    with pytest.raises(ValueError):
        _verify(kind, table)


@pytest.mark.parametrize("kind", ["regime", "repeated"])
def test_regime_score_rows_share_the_actual_draw_verdict(scores, kind):
    table = deepcopy(scores[kind])
    row, members = _sample(kind, table)
    members[-1]["regime_gate_status"] = (
        "realization_not_cleared" if row["realization_clears"] else "realization_clears"
    )
    with pytest.raises(ValueError):
        _verify(kind, table)


@pytest.mark.parametrize("kind", KINDS)
def test_tied_minima_preserve_the_declared_member_and_lane_policy(scores, kind):
    table = deepcopy(scores[kind])
    row, members = _sample(kind, table)
    ref = next(v for v in members if v["candidate"] == row["strongest_fair_baseline"])
    rival = next(
        v for v in members if v["candidate"] not in AIF_FAMILY_NAMES and v is not ref
    )
    rival["mean_loss"] = ref["mean_loss"]
    if kind in ("regime", "repeated"):
        for field in ("oracle_gap_nats", "leakage_status"):
            rival[field] = ref[field]
    else:
        # A generator lane evaluates a fixed AIF, even if the reference is better.
        next(v for v in members if v["candidate"] == "soft_filter")["mean_loss"] = 0.01
    _verify(kind, table)
    if kind == "primary":
        # Primary scores were never rounded to the flat table precision.
        rival["mean_loss"] -= 1e-10
    else:
        rival["mean_loss"] = round(ref["mean_loss"] - 0.000001, 6)
        if "oracle_gap_nats" in rival:
            rival["oracle_gap_nats"] = round(rival["mean_loss"] - LEAKAGE_FLOOR_NATS, 6)
    with pytest.raises(ValueError):
        _verify(kind, table)


def test_embedded_primary_names_are_checked_at_stored_precision(scores, tmp_path):
    table = deepcopy(scores["primary"])
    row, members = _sample("primary", table)
    picked = next(v for v in members if v["candidate"] == row["aif_candidate"])
    picked["mean_loss"] += 1e-10
    with pytest.raises(ValueError):
        validate_lanes(table)
    output = tmp_path / "output/runs"
    output.mkdir(parents=True)
    (output / "sota_program_gate.json").write_text(json.dumps(table))
    with pytest.raises(ModelComparisonError):
        build_model_comparison(tmp_path)


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize(
    "field", ["candidate_table_contract", "aif_candidate", "all_embedded_scores"]
)
def test_declared_program_requires_its_roster_and_metadata(scores, field, exact):
    table = deepcopy(scores["primary"])
    if not exact:
        del table["comparison_precision"]
    _verify("primary", table)
    if field == "all_embedded_scores":
        for key in (
            "schema",
            "candidate_table_contract",
            "lane_definitions",
            "aif_candidate",
        ):
            table.pop(key, None)
        for lane in table["lanes"].values():
            del lane["candidate_rows"]
    else:
        del table[field]
    with pytest.raises((KeyError, ValueError)):
        _verify("primary", table)


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("scope", ["regime", "repeated", "overall"])
@pytest.mark.parametrize("field", ["best_aif_candidates", "strongest_fair_baselines"])
def test_regime_summaries_use_the_selected_names(scores, scope, field, exact):
    kind = "regime" if scope == "overall" else scope
    table = deepcopy(scores[kind])
    if not exact:
        del table["comparison_precision"]
    _verify(kind, table)
    if scope == "overall":
        if field == "strongest_fair_baselines":
            field = "best_strongest_fair_baselines"
        table[field] = ["unscored"]
    else:
        next(iter(table["regime_summaries"].values()))[field] = ["unscored"]
    with pytest.raises(ValueError):
        _verify(kind, table)


@pytest.mark.parametrize("kind", ["regime", "repeated"])
def test_aif_choice_can_be_any_displayed_minimum(scores, kind):
    table = deepcopy(scores[kind])
    row, members = _sample(kind, table)
    target = row["best_aif_candidate"]
    winner = next(v for v in members if v["candidate"] == target)
    other = next(
        v for v in members if v["candidate"] in AIF_FAMILY_NAMES and v is not winner
    )
    for field in ("mean_loss", "oracle_gap_nats", "leakage_status"):
        other[field] = winner[field]
    _verify(kind, table)


@pytest.mark.parametrize("kind", ["regime", "diagnostic", "repeated"])
def test_empty_columns_cannot_erase_a_full_sampling_contract(scores, kind):
    table = deepcopy(scores[kind])
    del table["comparison_precision"]
    del table["leaderboard_rows"]
    table["leaderboard_columns"] = []
    with pytest.raises((KeyError, ValueError)):
        _verify(kind, table)


def test_only_an_explicitly_sparse_regime_can_omit_score_columns(scores):
    from active_fractal_rabbit.score_checks import declares_scores

    schema = scores["regime"]["schema"]
    sparse = dict(schema=schema, leaderboard_columns=[], run_parameters={"n_boot": 31})
    assert not declares_scores(sparse)
    assert declares_scores({**sparse, "leaderboard_columns": ["mean_loss"]})
    assert declares_scores({**sparse, "leaderboard_rows": []})
    assert declares_scores({**sparse, "run_parameters": {"n_travellers": 6}})


@pytest.mark.parametrize(
    "container", ["lanes", "diagnostic_lanes", "realization_summaries"]
)
@pytest.mark.parametrize(
    "evidence",
    [
        {"n_travellers": 6},
        {"provenance": {"split": {"holdout_traveller_ids": [0, 1]}}},
        {"provenance": {"split": None}},
        {"provenance": {"n_scored_steps": 17}},
    ],
)
@pytest.mark.parametrize("columns", [False, True])
def test_a_retained_sample_requires_the_roster(container, evidence, columns):
    from active_fractal_rabbit.score_checks import declares_scores

    rows = [{"n_holdout_travellers": 2} for _ in range(2)]
    table = {
        container: rows
        if container == "realization_summaries"
        else dict(zip(("a", "b"), rows)),
        "run_parameters": {"n_boot": 31},
    }
    if columns:
        table["leaderboard_columns"] = []
    # Old holdout-only summaries can omit the candidate roster. A total on
    # an unlabelled primary summary still serves its training-partition check.
    assert not declares_scores(table)
    rows[-1].update(evidence)
    if container == "lanes" and not columns and "n_travellers" in evidence:
        assert not declares_scores(table)
    else:
        assert declares_scores(table)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("change", ["none", "held_id", "method", "paired_endpoint"])
def test_a_sampled_historical_comparison_cannot_shed_its_board(scores, kind, change):
    table = deepcopy(scores[kind])
    del table["comparison_precision"]
    _verify(kind, table)
    row, _ = _sample(kind, table)
    if kind == "primary":
        for lane in table["lanes"].values():
            del lane["candidate_rows"]
        del table["candidate_table_contract"], table["aif_candidate"]
    else:
        del table["leaderboard_rows"]
    if kind == "diagnostic":
        del table["candidate_count"], table["row_count"]
    table["leaderboard_columns"] = []
    del table["run_parameters"]["n_travellers"]
    if change == "held_id":
        split = row["provenance"]["split"]
        ids = split["holdout_traveller_ids"]
        other = next(i for i in range(row["n_travellers"]) if i not in ids)
        split["holdout_traveller_ids"] = sorted([other, *ids[1:]])
    elif change == "method":
        row["strongest_fair_baseline"] = "unscored"
    elif change == "paired_endpoint":
        # Retain the original interval sign and any diagnostic CSV digest.
        row["clustered_ci_high"] += 0.001
    with pytest.raises((ValueError, KeyError)):
        _verify(kind, table)


@pytest.mark.parametrize(
    "signal",
    [
        {"strongest_fair_baseline": "soft_filter"},
        {"aif_candidate": "precision_return_aif"},
        {"candidate_rows": []},
        {"provenance": {"protocol": "declared"}},
    ],
)
def test_a_named_or_scored_primary_sample_cannot_pass_as_a_partition_count(signal):
    from active_fractal_rabbit.score_checks import declares_scores

    row = {"n_holdout_travellers": 2, "n_travellers": 6}
    table = {"lanes": {"old": row}}
    assert not declares_scores(table)
    row.update(signal)
    assert declares_scores(table)


def test_a_program_population_in_run_settings_alone_is_still_a_summary():
    from active_fractal_rabbit.score_checks import declares_scores

    row = {"n_holdout_travellers": 2}
    table = {"run_parameters": {"n_travellers": 6}, "lanes": {"old": row}}
    assert not declares_scores(table)
    row["n_travellers"] = 6
    assert declares_scores(table)


@pytest.mark.parametrize("field", ["aif_loss", "best_aif_loss"])
def test_a_named_loss_pair_is_measurement_evidence_without_a_total(field):
    from active_fractal_rabbit.score_checks import declares_scores

    row = {field: 1.0, "strongest_fair_loss": 1.1}
    data = {"lanes": {"sample": row}}
    assert not declares_scores(data)
    row["strongest_fair_baseline"] = "switching_noise_hmm"
    assert declares_scores(data)
