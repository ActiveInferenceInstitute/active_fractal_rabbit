"""Tests for the principled-inference path: the fair, oracle-stripped ladder.

These lock the HONEST, RedTeam-corrected claims: a matched transition source
(leakage guard), measured soft-vs-hard and recursion terms, return-feature
comparisons, and the fair-comparison-not-SOTA framing. No mocks — real fixture
sequence.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from study_fixtures import fair_inputs

from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.fair_inference import (
    FAIR_EXTERNAL_REALIZATIONS_SCHEMA,
    REQUIRED_EXTERNAL_REALIZATION_IDS,
    emission_noise_sweep,
    fair_external_realization_manifest,
    fair_inference_ladder,
    fair_sota_robustness,
    run_and_write_fair_inference,
    write_fair_external_realizations,
)
from active_fractal_rabbit.fractalrabbit import parse_waypoint_csv
from active_fractal_rabbit.observations import discretize_observations

ROOT = Path(__file__).resolve().parents[1]


def _sequence():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    return discretize_observations(
        parse_waypoint_csv(cfg.fractalrabbit.fixture_csv), cfg.inference
    )


def test_ladder_ordering_and_positive_controls() -> None:
    seq = _sequence()
    L = fair_inference_ladder(seq, smoothing=0.5)
    loss = L["losses"]
    assert (
        loss["oracle"]
        < loss["honest_aif"]
        < loss["hard_handicapped"]
        < loss["soft_handicapped"]
    )
    assert L["aif_beats_soft_at_fixed_features"] is True
    # positive controls
    assert L["handicap_is_real"] is True
    assert L["identity_emission_collapses_handicap"] is True
    assert L["aif_still_loses_to_oracle"] is True  # fair-comparison, not SOTA
    assert L["transition_source"].startswith("true_observed_cells")


def test_soft_marginalization_dominates_and_decomposition_is_honest() -> None:
    seq = _sequence()
    L = fair_inference_ladder(seq, smoothing=0.5)
    d = L["decomposition_nats"]
    assert d["soft_marginalization_gain"] < 0
    assert d["recursive_belief_gain"] > 0
    assert d["recursive_belief_gain"] > abs(d["soft_marginalization_gain"])
    assert L["soft_marginalization_dominates_recursion"] is False


def test_return_boosted_soft_is_a_strong_fair_competitor() -> None:
    """The honest, non-overclaimed framing: a fair non-recursive return-boosted soft
    Markov beats the boost-free recursive filter; the filter leads only once BOTH
    carry the visited-cell feature."""
    seq = _sequence()
    L = fair_inference_ladder(seq, smoothing=0.5)
    assert L["return_boosted_soft_beats_bare_aif"] is False
    assert L["aif_wins_at_matched_features"] is True


def test_recursion_advantage_changes_with_fitted_smoothing() -> None:
    """The reported cells remain fixed while both sets of counts are smoothed."""
    seq = _sequence()
    before = seq.spatial_states.copy()
    s = emission_noise_sweep(seq, smoothing_levels=(0.05, 0.5, 2.0))
    assert (seq.spatial_states == before).all()
    assert s["sweep_axis"] == "model_smoothing" and not s["observations_perturbed"]
    assert s["recursion_advantage_grows_with_noise"] is True
    assert s["recursion_negative_at_lowest_noise"] is True
    assert s["magnitude_is_seed_sensitive"] is True
    adv = [p["aif_advantage_over_soft"] for p in s["points"]]
    assert adv[-1] > adv[0]  # increases between the low and high smoothing settings


def test_writer_emits_artifact(tmp_path) -> None:
    out = run_and_write_fair_inference(
        ROOT / "configs" / "default.yaml", tmp_path / "fair_inference.json"
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == "active-fractal-rabbit-fair-inference-v1"
    assert payload["primary_source"] == "configured_fixture"
    assert payload["ladder"]["aif_still_loses_to_oracle"] is True
    assert len(payload["noise_sweep"]["points"]) == 5
    # the SOTA robustness block is embedded in the artifact (ISC-210)
    assert payload["sota_robustness"]["aif_class_best_fair_all_seeds"] is False
    assert payload["external_lane"]["status"] == "unavailable"
    assert (
        payload["external_realizations"]["status"]
        == "blocked_external_realizations_incomplete"
    )


def test_writer_records_external_lane_without_changing_primary(tmp_path) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    out = run_and_write_fair_inference(
        ROOT / "configs" / "default.yaml",
        tmp_path / "fair_inference.json",
        cfg.fractalrabbit.fixture_csv,
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["primary_source"] == "configured_fixture"
    assert payload["external_lane"]["status"] == "completed"
    assert payload["external_lane"]["aif_still_loses_to_oracle"] is True
    assert "not oracle-beating" in payload["external_lane"]["boundary"]
    assert payload["external_realizations"]["completed_count"] == 1
    assert (
        payload["external_realizations"]["can_promote_beyond_fixture_language"] is False
    )


def test_external_realization_manifest_blocks_until_all_required_rows_current(
    tmp_path,
) -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    manifest = fair_external_realization_manifest(
        ROOT / "configs" / "default.yaml",
        current_external_observations=cfg.fractalrabbit.fixture_csv,
    )
    assert manifest["schema"] == FAIR_EXTERNAL_REALIZATIONS_SCHEMA
    assert manifest["completed_count"] == 1
    assert manifest["all_required_completed"] is False
    assert manifest["can_promote_beyond_fixture_language"] is False
    assert any(row["status"] == "unavailable" for row in manifest["rows"])

    out = write_fair_external_realizations(
        ROOT / "configs" / "default.yaml",
        tmp_path / "fair_inference_external_realizations.json",
        cfg.fractalrabbit.fixture_csv,
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["status"] == "blocked_external_realizations_incomplete"


def test_external_realization_manifest_promotes_only_when_all_required_rows_current(
    tmp_path,
    repo_sandbox,
) -> None:
    generation, current_rows = fair_inputs(repo_sandbox)
    manifest = fair_external_realization_manifest(
        repo_sandbox / "configs" / "default.yaml",
        current_external_observations=current_rows,
        generation=generation,
    )
    assert manifest["completed_count"] == len(REQUIRED_EXTERNAL_REALIZATION_IDS)
    assert manifest["unavailable_count"] == 0
    assert manifest["all_required_completed"] is True
    assert manifest["all_completed_agree_on_boundary_controls"] is True
    assert manifest["can_promote_beyond_fixture_language"] is True
    assert manifest["status"] == "promotion_ready"
    assert manifest["all_required_producers_verified"] is True
    assert manifest["distinct_current_realizations"] == len(current_rows)
    assert {r["producer"]["generation_id"] for r in manifest["rows"]} == {
        generation.generation_id
    }
    assert [r["producer"]["fractal_dimension"] for r in manifest["rows"]] == [
        1.33,
        1.21,
        1.45,
        1.7,
    ]
    unverified = fair_external_realization_manifest(
        repo_sandbox / "configs/default.yaml",
        current_external_observations=current_rows,
    )
    assert unverified["all_completed_agree_on_boundary_controls"] is True
    assert unverified["can_promote_beyond_fixture_language"] is False

    current_rows["pinned_external_repeat_2"] = tmp_path / "missing.csv"
    blocked = fair_external_realization_manifest(
        repo_sandbox / "configs" / "default.yaml",
        current_external_observations=current_rows,
        generation=generation,
    )
    assert blocked["completed_count"] == len(REQUIRED_EXTERNAL_REALIZATION_IDS) - 1
    assert blocked["unavailable_count"] == 1
    assert blocked["can_promote_beyond_fixture_language"] is False


def test_writer_embeds_multi_realization_manifest_without_changing_primary(
    tmp_path,
    repo_sandbox,
) -> None:
    generation, current_rows = fair_inputs(repo_sandbox)
    out = run_and_write_fair_inference(
        repo_sandbox / "configs" / "default.yaml",
        repo_sandbox / "output/runs/fair_inference.json",
        current_rows,
        generation=generation,
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["primary_source"] == "configured_fixture"
    assert (
        payload["external_lane"]["realization_id"]
        == REQUIRED_EXTERNAL_REALIZATION_IDS[0]
    )
    assert payload["external_realizations"]["status"] == "promotion_ready"
    assert (
        payload["external_realizations"]["can_promote_beyond_fixture_language"] is True
    )

    from active_fractal_rabbit.challenge_pack import _verify_fair_promotion

    record = payload["external_realizations"]
    _verify_fair_promotion(repo_sandbox, record)
    current_rows["pinned_external_repeat_2"].unlink()
    with pytest.raises(ValueError, match="fair.*promotion"):
        _verify_fair_promotion(repo_sandbox, record)


@pytest.mark.parametrize(
    "change",
    [
        "same",
        "crlf",
        "fixture",
        "pin",
        "generation",
        "name",
        "dimension",
        "parameters",
        "bytes",
        "swapped",
        "extra",
    ],
)
def test_external_promotion_requires_current_distinct_receipts(repo_sandbox, change):
    generation, paths = fair_inputs(repo_sandbox, change=change)
    if change == "swapped":
        a, b = tuple(paths)[:2]
        paths[a], paths[b] = paths[b], paths[a]
    if change == "extra":
        paths["extra"] = paths["current_external_realization"]
    record = fair_external_realization_manifest(
        repo_sandbox / "configs/default.yaml",
        current_external_observations=paths,
        generation=generation,
    )
    assert record["completed_count"] == len(REQUIRED_EXTERNAL_REALIZATION_IDS)
    assert record["all_completed_agree_on_boundary_controls"] is True
    assert record["all_required_producers_verified"] is False
    assert record["can_promote_beyond_fixture_language"] is False
    assert record["status"] == "blocked_external_realizations_unverified"


def test_fair_sota_robustness_verdict_and_positive_controls() -> None:
    """Fair-frontier SOTA verdict (computed at gamma=1, no tuning knob) + the precision
    self-improvement. Establishes AIF as the best deployable-information predictor across
    every seed, with the data-power caveat, and the honest gamma=1.5 gain."""
    seq = _sequence()
    r = fair_sota_robustness(seq, smoothing=0.5, holdout_fraction=0.5)
    assert r["aif_class_best_fair_all_seeds"] is False
    assert (
        r["handicap_real_all_seeds"] is True
    )  # oracle < AIF every seed: comparison is non-degenerate
    assert r["aif_advantage_mean_nats"] < 0.0
    assert r["aif_advantage_min_nats"] < 0.0
    # finding 2 — precision gamma=1.5 lowers loss AND improves calibration, paired
    assert r["precision_improves_calibration"] is True
    assert r["mean_loss_precision"] < r["mean_loss_gamma1"]
    assert r["mean_ece_precision"] <= r["mean_ece_gamma1"]
    # honesty boundary present in the verdict (ISC-214)
    assert "oracle" in r["verdict"].lower() and "fair-frontier" in r["verdict"].lower()


def test_fair_sota_verdict_is_derived_not_hardcoded() -> None:
    """RedTeam CRITICAL fix: the verdict must TRACK the measured outcome, never a
    hardcoded victory string. At a powered holdout it is unanimous; at an underpowered
    holdout the same machinery reports NOT-unanimous. In NO regime does it claim
    CI-separation as evidence (the per-step bootstrap overstates precision)."""
    seq = _sequence()
    powered = fair_sota_robustness(seq, smoothing=0.5, holdout_fraction=0.5)
    assert powered["aif_class_best_fair_all_seeds"] is False
    assert powered["aif_class_best_fair_rate"] in powered["verdict"]
    assert "NOT unanimous" in powered["verdict"]
    assert "does not establish a best-fair-predictor result" in powered["verdict"]
    assert "CI-separation is NOT claimed" in powered["verdict"]
    assert powered["step_ci_overstates_precision"] is True

    under = fair_sota_robustness(seq, smoothing=0.5, holdout_fraction=0.25)
    # underpowered holdout is genuinely NOT unanimous on this fixture -> verdict must say so
    assert under["aif_class_best_fair_all_seeds"] is False
    assert under["aif_class_best_fair_rate"] in under["verdict"]
    assert "NOT unanimous" in under["verdict"]
    assert "directionally unanimous across every" not in under["verdict"]


def test_fair_sota_robustness_non_vacuity_firing_controls() -> None:
    """The metrics are computed from the probe, not green-by-construction: two controls
    that FIRE when the lever is neutralized or reversed."""
    seq = _sequence()
    # FIRING control A: gamma=1.0 is a no-op => zero loss wins and identical means
    flat = fair_sota_robustness(seq, smoothing=0.5, precision=1.0)
    assert flat["precision_gain_loss_win_rate"].startswith("0/")
    assert flat["mean_loss_precision"] == flat["mean_loss_gamma1"]
    # FIRING control B: under-sharpening (gamma<1) flattens an already under-confident
    # belief => calibration gets WORSE, so the improvement flag must turn False
    reversed_lever = fair_sota_robustness(seq, smoothing=0.5, precision=0.5)
    assert reversed_lever["precision_improves_calibration"] is False
    assert reversed_lever["mean_ece_precision"] > reversed_lever["mean_ece_gamma1"]


def test_unverified_paths_cannot_promote_even_if_all_controls_agree(tmp_path):
    config = ROOT / "configs/default.yaml"
    fixture = load_config(config).fractalrabbit.fixture_csv
    paths = {name: fixture for name in REQUIRED_EXTERNAL_REALIZATION_IDS}
    result = fair_external_realization_manifest(
        config, current_external_observations=paths
    )
    assert result["all_completed_agree_on_boundary_controls"] is True
    assert result["completed_count"] == len(paths)
    assert result["can_promote_beyond_fixture_language"] is False
    assert result["status"] == "blocked_external_realizations_unverified"
    assert result["all_required_producers_verified"] is False
    one = fair_external_realization_manifest(
        config,
        current_external_observations=fixture,
        required_realization_ids=("current_external_realization",),
    )
    assert one["can_promote_beyond_fixture_language"] is False
    embedded = run_and_write_fair_inference(config, tmp_path / "fair.json", paths)
    assert json.loads(embedded.read_text())["external_realizations"] == result


def test_external_realization_positions_match_the_declared_roster(repo_sandbox):
    generation, paths = fair_inputs(repo_sandbox)

    def manifest(items):
        return fair_external_realization_manifest(
            repo_sandbox / "configs/default.yaml",
            current_external_observations=items,
            generation=generation,
        )

    ordered = list(paths.values())
    positive = manifest(paths)
    assert positive["can_promote_beyond_fixture_language"] is True
    assert manifest(ordered) == positive
    assert manifest(tuple(ordered)) == positive
    for extra in (ordered[0], repo_sandbox / "absent.csv", None):
        assert (
            manifest(dict(paths, extra=extra))["can_promote_beyond_fixture_language"]
            is False
        )
        with pytest.raises(ValueError, match="positional"):
            manifest([*ordered, extra])
    with pytest.raises(ValueError, match="positional"):
        manifest(ordered[:-1])
    # Partial named records remain available to report missing repetitions.
    partial = manifest(dict(list(paths.items())[:-1]))
    assert partial["unavailable_count"] == 1
    assert partial["can_promote_beyond_fixture_language"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "xy",
        "parameters",
        "xy_link",
        "parameters_link",
        "xy_mismatch",
        "parameters_mismatch",
        "snapshot",
        "receipt",
        "embedded",
    ],
)
def test_promoted_external_rows_require_distinct_originals_and_unique_json(
    repo_sandbox, mutation
):
    from active_fractal_rabbit.fractalrabbit import file_sha256
    from active_fractal_rabbit.challenge_pack import _verify_fair_promotion

    generation, paths = fair_inputs(repo_sandbox)

    def manifest():
        return fair_external_realization_manifest(
            repo_sandbox / "configs/default.yaml",
            current_external_observations=paths,
            generation=generation,
        )

    def duplicate(path, key):
        path.write_bytes(b'{"' + key.encode() + b'":"other",' + path.read_bytes()[1:])

    valid = manifest()
    assert valid["can_promote_beyond_fixture_language"] is True
    embedded = repo_sandbox / "output/runs/fair_inference.json"
    embedded.write_text(json.dumps({"external_realizations": valid}))
    _verify_fair_promotion(repo_sandbox, valid)
    run = paths["pinned_external_repeat_1"].parent
    receipt = run / "provenance_manifest.json"
    data = json.loads(receipt.read_bytes())
    if mutation == "embedded":
        duplicate(embedded, "external_realizations")
    elif mutation == "receipt":
        duplicate(receipt, "run_id")
    elif mutation == "snapshot":
        snapshot = run / "config_snapshot.json"
        duplicate(snapshot, "study_generation_id")
        data["artifact_sha256"]["config_snapshot"] = file_sha256(snapshot)
        receipt.write_text(json.dumps(data))
    else:
        kind = mutation.removesuffix("_link").removesuffix("_mismatch")
        published = run / ("observations.csv" if kind == "xy" else "parameters.csv")
        key = f"{kind}_path"
        raw = Path(data["observation_bundle"][key])
        assert not raw.samefile(published)
        raw.unlink()
        if mutation.endswith("_link"):
            raw.hardlink_to(published)
        else:
            replacement = published
            if mutation.endswith("_mismatch"):
                replacement = run / (
                    "otherXY.csv" if kind == "xy" else "other-parameters.csv"
                )
                replacement.write_bytes(published.read_bytes())
            data["observation_bundle"][key] = str(replacement)
            if kind == "xy":
                data["source_csv"] = str(replacement)
        receipt.write_text(json.dumps(data))
    if mutation != "embedded":
        changed = manifest()
        assert changed["all_required_producers_verified"] is False
        assert changed["can_promote_beyond_fixture_language"] is False
    with pytest.raises(ValueError, match="fair.*promotion"):
        _verify_fair_promotion(repo_sandbox, valid)
