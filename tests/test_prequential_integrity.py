"""Prefix-only scoring, paired sensitivity and unchanged interval criteria."""

from dataclasses import replace
import json

import numpy as np
import pytest

from active_fractal_rabbit.anomaly import detection_auc
from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.forward_gates import integrity_summary
from active_fractal_rabbit.inference import run_latent_inference
from active_fractal_rabbit.observation_sources import load_observation_sequence
from active_fractal_rabbit.poisoning_robustness import (
    _control,
    _row,
    poison_stream,
    run_poisoning_robustness,
)
from active_fractal_rabbit.pomdp import build_pomdp, observation_indices
from active_fractal_rabbit.prequential_integrity import reported_prefix_surprise
from active_fractal_rabbit.sota_benchmark import _integrity_ok


@pytest.fixture(scope="module")
def fixture():
    cfg = load_config("configs/default.yaml")
    return load_observation_sequence(cfg), cfg.inference.smoothing


def test_joint_surprise_equals_a_fresh_fit_on_every_reported_prefix(fixture):
    """Independent slow reference with the canonical masked tensor builder."""
    sequence, s = fixture
    reports, _ = poison_stream(sequence, 1 / 6, 0, "teleport")
    # Include an early traveller boundary and a second start.
    first = sequence.is_first_observation.copy()
    first[[4, 13]] = True
    seq = replace(sequence, spatial_states=reports, is_first_observation=first)
    actual = reported_prefix_surprise(seq, reports, s)
    evidence = observation_indices(build_pomdp(seq, s), seq)
    states = seq.num_spatial_states
    filtered = np.full(states, 1 / states)
    for i, row in enumerate(evidence[:22]):
        if i == 0:
            joint = np.full(states, 1 / states)
            for k in (
                states,
                seq.num_time_bins,
                seq.num_speed_categories,
                seq.num_burst_categories,
            ):
                joint /= k
        else:
            m = build_pomdp(seq, s, include=np.arange(len(reports)) < i)
            prior = m.D if first[i] else m.B[:, :, 0] @ filtered
            joint = prior * np.prod(
                [a[y] for a, y in zip(m.A, row, strict=True)], axis=0
            )
        filtered = joint / joint.sum()
        assert actual[i] == pytest.approx(-np.log(joint.sum()), abs=1e-12, rel=0)


def test_clean_location_and_future_reports_cannot_affect_prefix_scores(fixture):
    seq, s = fixture
    cells = seq.spatial_states.copy()
    expected = reported_prefix_surprise(seq, cells, s)
    i = len(cells) // 2
    cells[i:] = (cells[i:] + 1) % seq.num_spatial_states
    hidden = replace(seq, spatial_states=np.zeros_like(cells))
    actual = reported_prefix_surprise(hidden, cells, s)
    np.testing.assert_array_equal(expected[:i], actual[:i])
    assert not np.array_equal(actual[i:], expected[i:])
    with pytest.raises(ValueError, match="smoothing"):
        reported_prefix_surprise(seq, cells, float("nan"))
    with pytest.raises(ValueError, match="reported cell"):
        reported_prefix_surprise(seq, cells[:-1], s)


def test_old_information_advantage_is_preserved_and_auditable(fixture, tmp_path):
    seq, s = fixture
    report = run_poisoning_robustness(
        seq, smoothing=s, fractions=(1 / 6,), n_seeds=12, n_null=40
    )
    clean = report["clean_fit_sensitivity"]
    assert report["protocol"] == "reported_prefix_v1"
    assert report["n_scored"] == np.count_nonzero(~seq.is_first_observation)
    m = build_pomdp(seq, s)
    key = f"{1 / 6:.4f}"
    for mode in ("teleport", "label_flip", "drift"):
        row = report["per_mode"][mode][key]
        historical = clean["per_mode"][mode][key]
        assert historical["ci_separated_vs_markov"] is True
        assert historical["vfe_auc_ci"][0] > historical["markov_auc_ci"][1]
        assert historical["vfe_minus_markov_delta_ci"][0] > 0
        assert row["ci_separated_vs_markov"] is False
        assert row["vfe_auc_ci"][0] <= row["markov_auc_ci"][1]
        assert row["ci_separated_vs_chance"] is True
        assert all(
            protocol["power_check"]["gate_passed"]
            and protocol["structure_null"][mode]["gate_passed"]
            for protocol in (report, clean)
        )
        assert [m for _, m in historical["paired_auc_by_seed"]] == [
            m for _, m in row["paired_auc_by_seed"]
        ]
        cells, labels = poison_stream(seq, 1 / 6, 0, mode)
        # Verify the full-clean sensitivity against the full reference inference path.
        full = run_latent_inference(m, replace(seq, spatial_states=cells))
        assert (
            detection_auc(full.predictive_loss, labels, ~seq.is_first_observation)
            == historical["paired_auc_by_seed"][0][0]
        )
    path = tmp_path / "diagnostics.json"
    path.write_text(json.dumps(report))
    assert _integrity_ok(path) is False
    del report["clean_fit_sensitivity"]
    path.write_text(json.dumps(report))
    assert _integrity_ok(path) is None


def test_rejects_ambiguous_intervals_and_empty_controls(fixture):
    seq, s = fixture
    for kwargs in [
        dict(fractions=(1 / 12,)),
        dict(fractions=(1 / 6, 0.16667)),
        dict(n_seeds=0),
        dict(n_null=-1),
    ]:
        with pytest.raises(ValueError):
            run_poisoning_robustness(seq, smoothing=s, **kwargs)


def test_mid_rate_directions_and_combined_requirement(fixture, tmp_path):
    seq, s = fixture
    report = run_poisoning_robustness(seq, smoothing=s, fractions=(1 / 6,))
    clean = report["clean_fit_sensitivity"]
    key = f"{report['mid_rate']:.4f}"
    for mode in ("teleport", "label_flip", "drift"):
        prefix_row = report["per_mode"][mode][key]
        clean_row = clean["per_mode"][mode][key]
        assert clean_row["marginal_direction"] == "reference_above"
        assert clean_row["paired_direction"] == "reference_above"
        if mode == "label_flip":
            assert prefix_row["marginal_direction"] == "overlap"
            assert prefix_row["paired_direction"] == "reference_above"
            assert any(r < m for r, m in prefix_row["paired_auc_by_seed"])
        else:
            assert prefix_row["marginal_direction"] == "markov_above"
            assert prefix_row["paired_direction"] == "markov_above"
            assert all(r < m for r, m in prefix_row["paired_auc_by_seed"])

    assert report["integrity_gate_passed"] is False
    assert clean["integrity_gate_passed"] is True
    path = tmp_path / "diagnostics.json"
    path.write_text(json.dumps(report))
    assert report["combined_integrity_gate_passed"] is _integrity_ok(path) is False
    summary = integrity_summary(report, {"status": "unavailable"})
    assert "Markov AUC range was higher for teleport and cyclic shift" in summary
    assert "AUC ranges overlapped for label flip" in summary
    assert "reference AUC range was higher for all stressors" in summary
    assert "external simulation did not run" in summary
    incomplete = integrity_summary(report, {"status": "completed"})
    assert (
        "external simulation has no comparable reported-prefix analysis" in incomplete
    )


def test_ties_are_neither_a_reference_nor_a_markov_win():
    row = _row([(0.5, 0.5, 0.5, 0.5)], 0)
    assert row["marginal_direction"] == "overlap"
    assert row["paired_direction"] == "includes_zero"
    assert row["ci_separated_vs_markov"] is False
    assert row["vfe_paired_advantage"] is False


def test_shuffled_tail_counts_ties_and_keeps_the_percentile_gate():
    labels = np.array([True, False, True, False])
    mask = np.ones_like(labels)
    draws = 7
    control = _control(np.ones(labels.size), labels, mask, draws, 9, mode="teleport")
    assert control["null_exceedances"] == draws
    assert control["p_value"] == control["empirical_tail_fraction"] == 1
    assert control["real_auc"] == control["null_p95"]
    assert control["gate_passed"] is False


def test_controls_use_only_first_injection_seed_and_corrected_tail(fixture):
    seq, s = fixture
    report = run_poisoning_robustness(
        seq, smoothing=s, fractions=(1 / 12, 1 / 6), seed=31, n_seeds=2, n_null=8
    )
    mid, draws = report["mid_rate"], report["n_null"]
    for protocol in (report, report["clean_fit_sensitivity"]):
        for mode, control in protocol["structure_null"].items():
            assert (control["seed"], control["rate"], control["mode"]) == (
                31,
                mid,
                mode,
            )
            row = protocol["per_mode"][mode][f"{mid:.4f}"]
            assert control["real_auc"] == row["paired_auc_by_seed"][0][0]
            assert control["p_value_method"] == "monte_carlo_plus_one"
            k = control["null_exceedances"]
            assert control["empirical_tail_fraction"] == k / draws
            assert control["p_value"] == (k + 1) / (draws + 1) > 0
            assert control["gate_passed"] == (control["real_auc"] > control["null_p95"])

        spike = protocol["power_check"]
        assert (spike["seed"], spike["rate"], spike["mode"]) == (31, mid, "teleport")
        assert spike["real_auc"] >= protocol["structure_null"]["teleport"]["real_auc"]
        assert spike["gate_passed"] == (spike["real_auc"] > spike["null_p95"])


def test_cyclic_shift_can_wrap_across_grid(fixture):
    seq, _ = fixture
    cells, labels = poison_stream(seq, 1 / 6, 0, "drift")
    original = seq.spatial_states
    width = seq.spatial_bins
    wrapped = labels & (original % width == width - 1)
    assert wrapped.any()
    np.testing.assert_array_equal(cells[wrapped], original[wrapped] - (width - 1))
    np.testing.assert_array_equal(
        cells[labels & ~wrapped], original[labels & ~wrapped] + 1
    )
    np.testing.assert_array_equal(cells[~labels], original[~labels])
