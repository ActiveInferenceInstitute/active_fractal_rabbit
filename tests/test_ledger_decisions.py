"""Validate threshold-only, source-gated and separate replication decisions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from active_fractal_rabbit.figure_renderers.evidence import _decision_totals
from active_fractal_rabbit.manuscript_variables import _sparsity_table
from active_fractal_rabbit.multiplicity_ledger import build_multiplicity_ledger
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
    save(
        "partial_observability_analysis",
        {
            "cross_realization_n_draws": draws,
            "cross_realization_sign_stable_under_noise": unanimous,
        },
    )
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
