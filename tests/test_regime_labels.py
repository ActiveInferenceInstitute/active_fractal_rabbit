"""The regime map must identify the displayed seeds and the scope of each test."""

import pytest

from active_fractal_rabbit.figure_renderers.regimes import (
    _regime_gate_lines,
    _regime_pair_labels,
)


def _ledger():
    return {
        "comparisons": [
            {
                "comparison_id": "aif_regime_diagnostic::noisy",
                "holm_adjusted_p": 0.75,
                "holm_survives": False,
            },
            {
                "comparison_id": "sota_diagnostic::other",
                "holm_adjusted_p": 0.01,
                "holm_survives": True,
            },
        ],
        "headline": {"max_clearer_holm_adjusted_p": 0.75},
        "family_size": 2,
        "holm": {"n_survivors": 1},
    }


def test_unresolved_regime_never_borrows_family_maximum():
    lines = _regime_gate_lines(
        {"cleared_regime_count": 0, "best_cleared_regime_id": "none"}, _ledger()
    )
    assert "Local regimes cleared   0" in lines
    assert "Full family   1/2 survive Holm" in lines
    assert "Holm p=" not in "\n".join(lines)


def test_missing_canonical_row_cannot_be_replaced_by_same_name_diagnostic():
    summary = {"cleared_regime_count": 1, "best_cleared_regime_id": "noisy"}
    lines = _regime_gate_lines(summary, _ledger())
    assert "Best regime Holm result unavailable" in lines
    assert "Holm p=" not in "\n".join(lines)
    assert "Full-family Holm count unavailable" in _regime_gate_lines(summary, {})


@pytest.mark.parametrize("survives,p", [(True, 0.03), (False, 0.12)])
def test_local_p_value_and_decision_come_from_matching_canonical_row(survives, p):
    summary = {
        "cleared_regime_count": 1,
        "best_cleared_regime_id": "noisy",
        "best_cleared_regime": {"one_sided_p_max": 0.015, "min_clustered_ci_low": 0.01},
    }
    ledger = _ledger()
    ledger["comparisons"].append(
        {
            "comparison_id": "aif_regime::noisy",
            "holm_adjusted_p": p,
            "holm_survives": survives,
        }
    )
    ledger["family_size"] += 1
    ledger["holm"]["n_survivors"] += int(survives)
    lines = _regime_gate_lines(summary, ledger)
    decision = "clears" if survives else "does not clear"
    assert f"Best regime Holm p={p:.3f}   {decision}" in lines
    assert "0.750" not in "\n".join(lines)


def test_changed_comparators_and_candidates_keep_their_seed_labels():
    labels = _regime_pair_labels(
        ["noisy", "switching"],
        [11, 22],
        {
            (0, 0): "soft_filter",
            (0, 1): "soft_filter",
            (1, 0): "soft_filter",
            (1, 1): "precision_return_aif",
        },
        {
            (0, 0): "particle_filter",
            (0, 1): "switching_noise_hmm",
            (1, 0): "online_base_rate",
            (1, 1): "online_base_rate",
        },
    )
    assert labels[0].splitlines() == [
        "noisy",
        "  11   soft AIF vs particle",
        "  22   soft AIF vs switching HMM",
    ]
    assert labels[1].splitlines() == [
        "switching",
        "  11   soft AIF vs base-rate",
        "  22   precision AIF vs base-rate",
    ]


def test_identical_pairs_can_share_a_label_only_for_complete_rows():
    models = {(0, 0): "soft_filter", (0, 1): "soft_filter", (1, 1): "soft_filter"}
    labels = _regime_pair_labels(
        ["complete", "partial"], [11, 22], models, dict.fromkeys(models, "hard_filter")
    )
    assert labels[0] == "complete   soft AIF vs hard"
    assert labels[1].splitlines() == [
        "partial",
        "  11   unavailable",
        "  22   soft AIF vs hard",
    ]
