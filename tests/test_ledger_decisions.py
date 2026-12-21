"""Validate threshold-only, source-gated and separate replication decisions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from study_fixtures import sign_grid

from active_fractal_rabbit.figure_renderers.evidence import _decision_totals
from active_fractal_rabbit.manuscript_variables import _sparsity_table
from active_fractal_rabbit.multiplicity_ledger import (
    build_multiplicity_ledger,
    MultiplicityLedgerError,
)
from active_fractal_rabbit.power_analysis import traveller_clustered_bootstrap_stats
from active_fractal_rabbit.study_checks import _ledger
from active_fractal_rabbit.variable_provenance import (
    STUDY_RESULT_SPECS,
    study_result_tokens,
)


def _summary(root: Path, *, draws=8, unanimous=False, **options):
    """Use a marginal contrast, a positive control and a negative control."""
    runs = root / "output/runs"
    runs.mkdir(parents=True, exist_ok=True)

    def save(name, payload):
        (runs / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    def stats(values):
        return traveller_clustered_bootstrap_stats(
            np.repeat(values, 3),
            np.repeat(np.arange(len(values)), 3),
            n_boot=2000,
            seed=7,
        )

    # A one-sided tail between 2.5% and 5% can coexist with a negative lower
    # endpoint. Keep the controls in the adjustment family regardless of sign.
    mixed = stats([-1.125] * 2 + [1.0] * 8)
    save(
        "aif_regime_search",
        {
            "regime_summaries": {
                "symmetric_noise_045": {
                    "one_sided_p_max": mixed["one_sided_p"],
                    "mean_advantage_nats": mixed["mean"],
                    "min_clustered_ci_low": mixed["ci_low"],
                    "gate_clears": mixed["ci_low"] > 0,
                },
            },
        },
    )
    lanes = {}
    for name, sign in (("positive", 1), ("negative", -1)):
        result = stats([sign] * 10)
        lanes[name] = {
            "one_sided_p": result["one_sided_p"],
            "mean_difference_nats_fair_minus_aif": result["mean"],
            "clustered_ci_low": result["ci_low"],
            "clustered_ci_high": result["ci_high"],
            "aif_beats_strongest_fair": result["ci_low"] > 0,
        }
    save("sota_program_gate", {"lanes": lanes})
    save(
        "regime_switch_phase_diagnostic",
        {"segments": [{"one_sided_p_aif_better": mixed["one_sided_p"]}]},
    )
    save("partial_observability_analysis", sign_grid(draws, unanimous))
    return build_multiplicity_ledger(root, **options)


def test_full_family_adjustment_and_interval_decisions_are_distinct(tmp_path):
    result = _summary(tmp_path)
    _ledger(result)
    assert result["n_primary"] == result["family_size"] == 3
    assert result["n_diagnostic"] == 0
    assert result["n_raw_below_alpha"] == 2
    assert result["n_individually_clearing"] == result["n_uncorrected_significant"] == 1
    assert result["holm"]["n_meeting_threshold"] == 1
    assert result["benjamini_hochberg"]["n_meeting_threshold"] == 2
    for method in ("holm", "benjamini_hochberg"):
        assert result[method]["survivor_ids"] == ["sota_lane::positive"]

    regime = next(r for r in result["comparisons"] if r["family"] == "aif_regime")
    assert regime["clustered_ci_low"] < 0
    assert regime["raw_below_alpha"] and regime["bh_meets_threshold"]
    assert not regime["individually_clears"] and not regime["bh_survives"]
    assert _decision_totals([regime], result["group_counts"]["aif_regime"]) == [
        1,
        1,
        0,
        0,
        0,
        1,
        0,
    ]


def test_threshold_flags_are_decided_before_display_rounding(tmp_path):
    # The bootstrap floor rounds up. A cutoff between the exact and displayed
    # raw p-values should preserve the actual comparison decision.
    floor = 1 / 2001
    cutoff = (floor + round(floor, 6)) / 2
    data = _summary(tmp_path, alpha=cutoff)
    _ledger(data)
    positive = next(
        r for r in data["comparisons"] if r["comparison_id"].endswith("::positive")
    )
    assert positive["uncorrected_p"] > cutoff
    assert positive["raw_below_alpha"]
    assert positive["bootstrap_p"] == floor
    positive["raw_below_alpha"] = False
    data["n_raw_below_alpha"] -= 1
    with pytest.raises(ValueError, match="raw_below_alpha"):
        _ledger(data)
    at_cutoff = _summary(tmp_path, alpha=floor)
    assert at_cutoff["n_raw_below_alpha"] == 0


@pytest.mark.parametrize("field", ["n_primary", "n_diagnostic", "n_raw_below_alpha"])
def test_viewer_rejects_changed_family_counts(tmp_path, field):
    data = _summary(tmp_path)
    data[field] += 1
    with pytest.raises(ValueError, match=field):
        _ledger(data)


@pytest.mark.parametrize(
    "field", ["raw_below_alpha", "holm_meets_threshold", "bh_meets_threshold"]
)
def test_viewer_checks_each_threshold_against_the_reported_probabilities(
    tmp_path, field
):
    data = _summary(tmp_path)
    row = data["comparisons"][0]
    row[field] = not row[field]
    with pytest.raises(ValueError, match=field):
        _ledger(data)


def test_unanimity_is_never_reported_from_the_bound_alone(tmp_path):
    failed = _summary(tmp_path, draws=12, unanimous=False)
    assert not failed["partial_observability_positive"]["survives_family_bonferroni"]
    assert "did not find unanimity" in failed["verdict"]
    missing = _summary(tmp_path, draws=0)
    assert "No independent draws" in missing["verdict"]
    passed = _summary(tmp_path, draws=12, unanimous=True)
    assert passed["partial_observability_positive"]["survives_family_bonferroni"]
    assert "found unanimity" in passed["verdict"]


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate",
        "missing",
        "swapped",
        "negative",
        "missing_level",
        "only_one_seed",
        "repeated_declaration",
    ],
)
def test_sign_bound_requires_each_declared_draw_at_each_noise_level(tmp_path, damage):
    _summary(tmp_path)
    path = tmp_path / "output/runs/partial_observability_analysis.json"
    seeds, levels = list(range(10)), [0.0, 0.2, 0.3]
    rows = [
        dict(generator_seed=i, eps=level, aif_advantage_over_hard_nats=level)
        for i in seeds
        for level in levels
    ]
    summaries = [
        dict(
            eps=level,
            n_generator_draws=len(seeds),
            fraction_draws_positive=float(level > 0),
        )
        for level in levels
    ]
    data = dict(
        cross_realization_generator_seeds=seeds,
        cross_realization_eps_levels=levels,
        cross_realization_n_draws=len(seeds),
        cross_realization_draw_rows=rows,
        cross_realization_rows=summaries,
        cross_realization_sign_stable_under_noise=True,
        cross_realization_min_fraction_positive_under_noise=1.0,
    )
    if damage == "duplicate":
        rows[-1] = rows[1]
    elif damage == "missing":
        rows.pop()
    elif damage == "swapped":
        rows[-1]["generator_seed"] = 555
    elif damage == "negative":
        rows[-1]["aif_advantage_over_hard_nats"] = -0.01
    elif damage == "missing_level":
        data["cross_realization_draw_rows"] = [r for r in rows if r["eps"] != 0.2]
        del summaries[1]
    elif damage == "repeated_declaration":
        seeds[-1] = seeds[0]
    else:
        data = dict(
            cross_realization_n_draws=10,
            cross_realization_sign_stable_under_noise=True,
            cross_realization_draw_rows=[rows[1]] * 10,
        )
    path.write_text(json.dumps(data))
    with pytest.raises(MultiplicityLedgerError, match="draw"):
        build_multiplicity_ledger(tmp_path)


def test_an_unverified_count_and_flag_cannot_pass_sign_check(tmp_path):
    _summary(tmp_path)
    path = tmp_path / "output/runs/partial_observability_analysis.json"
    path.write_text(
        json.dumps(
            dict(
                cross_realization_n_draws=10,
                cross_realization_sign_stable_under_noise=True,
            )
        )
    )
    result = build_multiplicity_ledger(tmp_path)["partial_observability_positive"]
    assert not result["survives_family_bonferroni"]
    assert not result["draw_grid_verified"]


def test_manuscript_uses_the_named_canonical_comparison(tmp_path):
    result = _summary(tmp_path)
    rows = result["comparisons"]
    rows.reverse()
    row = next(r for r in rows if r["family"] == "aif_regime")
    sources = {Path(spec.path).stem: {} for spec in STUDY_RESULT_SPECS}
    sources["multiplicity_ledger"] = result
    tokens = study_result_tokens(sources)
    for suffix, field in (
        ("P", "uncorrected_p"),
        ("CI_LOW", "clustered_ci_low"),
        ("BH_P", "bh_adjusted_p"),
    ):
        assert tokens[f"MULTIPLICITY_SYMMETRIC_NOISE_{suffix}"] == f"{row[field]:.6f}"
    assert tokens["MULTIPLICITY_RAW_BELOW_ALPHA"] == str(result["n_raw_below_alpha"])
    assert tokens["MULTIPLICITY_BH_THRESHOLD"] == str(
        result["benjamini_hochberg"]["n_meeting_threshold"]
    )


def test_sparsity_table_distinguishes_adjacent_masses_at_four_decimals():
    def level(density, mass):
        return dict(
            mean_reports_per_traveller=density,
            full_mean_mass_on_true_cell=1,
            latent_mean_mass_on_true_cell=mass,
            latent_top1_accuracy=1,
            latent_mean_posterior_entropy=0,
            pymdp_latent_mean_vfe=0,
        )

    table = _sparsity_table([level(2, 0.1112), level(4, 0.1113)])
    assert table.index("0.1113") < table.index("0.1112")


@pytest.mark.parametrize(
    "stale",
    [
        "mean_advantage_nats",
        "between_draw_sd_nats",
        "between_draw_min_nats",
        "between_draw_max_nats",
        "cross_realization_max_between_draw_sd",
        "cross_realization_advantage_monotone_mean",
    ],
)
def test_sign_check_recomputes_each_display_statistic(tmp_path, stale):
    _summary(tmp_path, draws=10, unanimous=True)
    path = tmp_path / "output/runs/partial_observability_analysis.json"
    payload = json.loads(path.read_text())
    target = (
        payload if stale.startswith("cross_") else payload["cross_realization_rows"][0]
    )
    target[stale] = False if stale.endswith("monotone_mean") else -0.25
    path.write_text(json.dumps(payload))
    with pytest.raises(MultiplicityLedgerError, match="draw"):
        build_multiplicity_ledger(tmp_path)


def test_recover_unambiguous_six_place_bootstrap_counts_before_adjusting(tmp_path):
    _summary(tmp_path)
    path = tmp_path / "output/runs/sota_program_gate.json"
    source = json.loads(path.read_text())
    source["run_parameters"] = {"n_boot": 2000, "lanes": list(source["lanes"])}
    exact = 1 / 2001
    source["lanes"]["positive"]["one_sided_p"] = round(exact, 6)
    path.write_text(json.dumps(source))
    cutoff = (exact + round(exact, 6)) / 2
    record = build_multiplicity_ledger(tmp_path, alpha=cutoff)
    _ledger(record)
    positive = next(
        r for r in record["comparisons"] if r["comparison_id"].endswith("::positive")
    )
    assert positive["bootstrap_p"] == exact
    assert positive["raw_below_alpha"] is True


def test_portable_reader_rejects_display_probability_in_place_of_exact_tail(tmp_path):
    _summary(tmp_path)
    path = tmp_path / "output/runs/sota_program_gate.json"
    source = json.loads(path.read_text())
    source["run_parameters"] = {"n_boot": 2000, "lanes": list(source["lanes"])}
    source["lanes"]["negative"]["one_sided_p"] = 1801 / 2001
    path.write_text(json.dumps(source))
    record = build_multiplicity_ledger(tmp_path)
    _ledger(record)
    negative = next(
        r for r in record["comparisons"] if r["comparison_id"].endswith("::negative")
    )
    assert negative["bootstrap_p"] != negative["uncorrected_p"]
    negative["bootstrap_p"] = negative["uncorrected_p"]
    with pytest.raises(ValueError, match="resample"):
        _ledger(record)
