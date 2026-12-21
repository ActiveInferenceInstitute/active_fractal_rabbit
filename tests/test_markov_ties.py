"""Markov ranks must depend only on the observed counts and smoothing."""

from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from active_fractal_rabbit.anomaly import detection_auc
from active_fractal_rabbit.hardened_anomaly import markov_surprise_baseline


def test_unseen_destinations_after_equal_source_totals_get_half_credit():
    # Both sources have two previous departures. The first has two
    # distinct successors and the second has only one.
    cells = np.array([0, 0, 1, 1, 1, 0, 2])
    step = np.arange(cells.size)
    scores = markov_surprise_baseline(cells, step == 0, 16, 0.05)
    assert scores[5] == scores[6]
    for positive in (5, 6):
        assert detection_auc(scores, step == positive, step >= 5) == 0.5


def test_proportional_counts_tie_even_with_different_source_totals():
    cells = np.array([0, 0, 0, 1, 0, 1])
    # No previous departure from 1 versus one transition to 1 in
    # three departures from 0. Both predictions are uniform for this cell.
    scores = markov_surprise_baseline(cells, np.arange(cells.size) == 0, 3, 0.05)
    assert scores[4] == scores[5] == -np.log(1 / 3)


def test_close_but_distinct_probabilities_are_not_pooled():
    # Differences below 1e-12 are still ordered, without a tolerance band.
    cells = np.array([0, 0, 1])
    steps = np.arange(cells.size)
    scores = markov_surprise_baseline(cells, steps == 0, 2, 1e12)
    assert 0 < scores[2] - scores[1] < 1e-12
    assert detection_auc(scores, steps == 2, steps > 0) == 1


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.125, 1e-20, 0.1234567890123456])
def test_every_prediction_matches_fraction_oracle_across_travellers(alpha):
    # Use arbitrary precision to cover decimal and binary-exact priors,
    # tiny priors that hit the floor and nontrivial denominators.
    rng = np.random.default_rng(134)
    n = 5
    cells = rng.integers(n, size=800)
    first = np.arange(len(cells)) % 17 == 0
    first[1] = True
    scores = markov_surprise_baseline(cells, first, n, alpha)
    prior = Fraction(str(alpha))
    observed = Counter()
    for i, (cell, start) in enumerate(zip(cells, first, strict=True)):
        if start:
            assert scores[i] == 0
            continue
        prev = cells[i - 1]
        row = [observed[prev, j] + prior for j in range(n)]
        probability = row[cell] / sum(row)
        assert scores[i] == -np.log(max(float(probability), 1e-12))
        observed[prev, cell] += 1
    renamed = rng.permutation(n)[cells]
    np.testing.assert_array_equal(
        scores, markov_surprise_baseline(renamed, first, n, alpha)
    )


@pytest.mark.parametrize("alpha", [0, -0.05, np.nan, np.inf])
def test_invalid_markov_prior_is_rejected(alpha):
    with pytest.raises(ValueError, match="smoothing"):
        markov_surprise_baseline(np.array([1, 0]), np.array([True, False]), 2, alpha)


@pytest.mark.parametrize(
    ("labels", "auc"), [([0, 0, 1, 1], 1), ([1, 1, 0, 0], 0), ([1, 0, 0, 1], 0.5)]
)
def test_binary_labels_select_observations_by_class(labels, auc):
    scores = np.array([0, 0, 1, 1, 5])
    mask = np.arange(5) < 4
    # The unscored sentinel is outside the population being evaluated.
    values = np.array([*labels, -1])
    assert detection_auc(scores, values, mask) == auc
    assert detection_auc(scores, values.astype(bool), mask) == auc
    with pytest.raises(ValueError, match="binary"):
        detection_auc(scores, values, ~mask)
