"""Independent path enumeration and held-out corruption controls."""

from dataclasses import replace
from itertools import product, islice
from pathlib import Path

import numpy as np
import pytest

from active_fractal_rabbit.region_memory import (
    cell_regions,
    fit_region_memory,
    _triple_counts,
)
from active_fractal_rabbit.region_trial import run_trial, trial_lane
from active_fractal_rabbit.sota_program import (
    prediction_contexts,
    build_partial_observability_dataset,
    score_candidate,
    SoftFilterCandidate,
    inner_validation_dataset,
    paired_loss_difference_ci,
    emission_matrix,
)
from active_fractal_rabbit.sota_program_harness import build_inference_config
from active_fractal_rabbit.sota_aif_candidate import (
    fit_aif_candidate,
    PrecisionReturnAIFCandidate,
)


def data(bins=2, eps=0.3):
    return build_partial_observability_dataset(
        build_inference_config(spatial_bins=bins), n_travellers=8, eps=eps
    )


def test_memory_matches_direct_path_enumeration_and_prefix_replay():
    d = data()
    model = fit_region_memory(d, strengths=(8.0,)).candidate
    ct = list(islice(prediction_contexts(d), 3))
    # On a 2x2 grid the region index is the cell. Explicitly enumerate
    # all paths through the first three observations and next hidden cell.
    obs = ct[-1].past_observations
    ref = np.zeros(4)
    for i, j, k, m in product(range(4), repeat=4):
        ref[m] += (
            d.emission[obs[0], i]
            * d.transition[j, i]
            * d.emission[obs[1], j]
            * model.kernel[i, k, j]
            * d.emission[obs[2], k]
            * model.kernel[j, m, k]
        )
    ref /= ref.sum()
    np.testing.assert_allclose(model.predict(ct[-1]), ref, atol=1e-13)
    for c in ct:
        predicted = model.predict(c)
    np.testing.assert_allclose(predicted, ref, atol=1e-13)
    for c in (ct[0], ct[2], replace(ct[-1], traveller_id=999)):
        assert model.predict(c).sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="past report"):
        model.predict(replace(ct[0], past_observations=np.array([], dtype=int)))


def test_counted_triples_follow_geometry_and_training_boundaries():
    d = data(3)
    groups = cell_regions(9)
    np.testing.assert_array_equal(groups, [0, 0, 1, 0, 0, 1, 2, 2, 3])
    with pytest.raises(ValueError, match="square"):
        cell_regions(8)
    train = ~d.is_holdout
    train[::7] = False
    obs = _triple_counts(d, train)
    expected = np.zeros_like(obs)
    for i in range(2, len(train)):
        if train[i - 2 : i + 1].all() and d.travellers[i - 2] == d.travellers[i]:
            expected[groups[d.latent[i - 2]], d.latent[i], d.latent[i - 1]] += 1
    np.testing.assert_array_equal(obs, expected)
    assert obs.sum() > 0
    fitted = fit_region_memory(d)
    np.testing.assert_allclose(fitted.candidate.kernel.sum(axis=1), 1.0)
    assert fitted.strength == min(fitted.validation_losses, key=lambda p: p[1])[0]
    assert not set(fitted.inner_validation_ids).intersection(d.travellers[d.is_holdout])


def test_fit_never_reads_outer_events_or_targets():
    d = data()
    fit = fit_region_memory(d)
    observed = d.observed.copy()
    latent = d.latent.copy()
    observed[d.is_holdout] = 99999
    latent[d.is_holdout] = 99999
    other = fit_region_memory(replace(d, observed=observed, latent=latent))
    np.testing.assert_array_equal(other.candidate.kernel, fit.candidate.kernel)
    assert fit.validation_losses == other.validation_losses
    with pytest.raises(ValueError, match="positive"):
        fit_region_memory(d, strengths=(0.0,))


def test_nested_split_refuses_partial_traveller_and_pairing_refuses_new_noise():
    d = data()
    held = d.is_holdout.copy()
    held[np.flatnonzero(held)[0]] = False
    for operation in (
        inner_validation_dataset,
        lambda ds: score_candidate(ds, SoftFilterCandidate()),
    ):
        with pytest.raises(ValueError, match="disjoint"):
            operation(replace(d, is_holdout=held))
    with pytest.raises(ValueError, match="boolean"):
        inner_validation_dataset(replace(d, is_holdout=held.astype(int)))
    score = score_candidate(d, SoftFilterCandidate())
    changed = score_candidate(
        replace(d, observed=(d.observed + 1) % 4), SoftFilterCandidate()
    )
    with pytest.raises(ValueError, match="different data"):
        paired_loss_difference_ci(score, changed)
    with pytest.raises(ValueError, match="different holdout"):
        paired_loss_difference_ci(
            score, replace(score, step_indices=score.step_indices[::-1])
        )
    np.testing.assert_array_equal(emission_matrix(1, 0.5), [[1.0]])
    with pytest.raises(ValueError, match="smoothing"):
        build_partial_observability_dataset(
            build_inference_config(), n_travellers=4, smoothing=0
        )


@pytest.mark.parametrize("eps", [0.0, 0.3, 1.0])
def test_cached_grid_matches_scoring_full_predictive_distributions(eps):
    d = data(3, eps)
    fit = fit_aif_candidate(
        d, gamma_grid=(0.5, 2.0), boost_grid=(0.25,), adaptation_grid=(0.25,)
    )
    inner = inner_validation_dataset(d)
    for row in fit.train_grid:
        explicit = PrecisionReturnAIFCandidate(
            row["gamma"], row["boost"], row["adaptation"]
        )
        loss = score_candidate(inner, explicit).pooled_mean_loss
        assert row["train_val_loss"] == pytest.approx(loss, abs=1e-12)


def test_small_trial_keeps_all_lanes_separate_and_ranks_the_full_roster():
    trial = run_trial(Path("configs/default.yaml"))
    assert not trial["promotion_eligible"]
    assert [r["lane"] for r in trial["lanes"]] == [
        "fractalrabbit",
        "gravity",
        "reporting_gap",
        "regime_stressor",
    ]
    for lane in trial["lanes"]:
        assert len(lane["task_sha256"]) == 64
        assert lane["n_steps"] == sum(t["steps"] for t in lane["travellers_vs_soft"])
        assert lane["rows"][0]["gain_ci"] == [0.0, 0.0]
        for row in lane["rows"]:
            assert row["gain_nats"] == pytest.approx(
                row["mean_loss"] - lane["rows"][0]["mean_loss"]
            )
    full = trial_lane("fractalrabbit", data(3), full=True, n_boot=100)
    assert len(full["rows"]) > len(lane["rows"])
    assert full["comparator"] in {r["name"] for r in full["rows"][1:]}


def test_small_precision_search_inputs_preserve_full_scorer_choice():
    ds = build_partial_observability_dataset(build_inference_config(), n_travellers=5)
    fit = fit_aif_candidate(
        ds,
        gamma_grid=(1.0,),
        boost_grid=(np.float16(1.9931640625), np.float16(2.0)),
        adaptation_grid=(0.0,),
    )
    inner = inner_validation_dataset(ds)
    for row in fit.train_grid:
        model = PrecisionReturnAIFCandidate(row["gamma"], row["boost"], 0.0)
        assert row["train_val_loss"] == pytest.approx(
            score_candidate(inner, model).pooled_mean_loss, abs=1e-12
        )
    assert fit.boost == 2.0
