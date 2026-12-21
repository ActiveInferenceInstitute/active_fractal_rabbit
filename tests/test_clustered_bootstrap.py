"""Cluster bootstrap parity against the original step-pooling algorithm."""

import numpy as np
import pytest

from active_fractal_rabbit import power_analysis as power


def _scalar_draws(diffs, ids, *, n_boot, seed):
    """Resample the original labels and concatenate each picked row block."""
    labels = np.unique(ids)
    blocks = {i: diffs[ids == i] for i in labels}
    rng = np.random.default_rng(seed)
    return np.array(
        [
            np.concatenate(
                [blocks[i] for i in rng.choice(labels, size=len(labels), replace=True)]
            ).mean()
            for _ in range(n_boot)
        ]
    )


def _check_parity(diffs, ids, *, n_boot, seed):
    expected = _scalar_draws(diffs, ids, n_boot=n_boot, seed=seed)
    actual, clusters = power._clustered_bootstrap_means(
        diffs, ids, n_boot=n_boot, seed=seed
    )
    assert clusters == len(np.unique(ids))
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(actual <= 0, expected <= 0)
    stats = power.traveller_clustered_bootstrap_stats(
        diffs, ids, n_boot=n_boot, seed=seed
    )
    assert stats.keys() == {"mean", "n_travellers", "one_sided_p", "ci_low", "ci_high"}
    assert stats["mean"] == diffs.mean()
    assert stats["n_travellers"] == clusters
    assert stats["one_sided_p"] == (1 + np.count_nonzero(expected <= 0)) / (n_boot + 1)
    endpoints = stats["ci_low"], stats["ci_high"]
    assert (
        power.traveller_clustered_bootstrap_ci(diffs, ids, n_boot=n_boot, seed=seed)
        == endpoints
    )
    np.testing.assert_allclose(
        endpoints, np.percentile(expected, [2.5, 97.5]), rtol=1e-13, atol=1e-15
    )


@pytest.mark.parametrize("lengths", [(64,) * 8, (1, 199), (2, 17, 4, 2, 93), (1,) * 33])
@pytest.mark.parametrize("seed", [0, 20261219])
def test_all_draws_follow_scalar_schedule_for_shuffled_clusters(lengths, seed):
    rng = np.random.default_rng(seed)
    labels = rng.choice(np.arange(-50, 50), len(lengths), replace=False)
    ids = np.repeat(labels, lengths)
    diffs = np.repeat(rng.normal(size=len(lengths)), lengths) + rng.normal(
        size=len(ids)
    )
    order = rng.permutation(len(ids))
    _check_parity(diffs[order], ids[order], n_boot=2003, seed=seed)


@pytest.mark.parametrize("sign", [-1, 1])
def test_cancelling_samples_replay_original_row_order(sign):
    # Summing travellers first loses the final unit in the mixed draw.
    diffs = np.array([1e16, -1e16, 1.0, 1.0]) * sign
    ids = np.array([2, 3, 2, 3])
    assert diffs[ids == 2].sum() + diffs[ids == 3].sum() == 0
    assert np.concatenate([diffs[ids == 2], diffs[ids == 3]]).mean() != 0
    _check_parity(diffs, ids, n_boot=101, seed=37)


def test_zero_differences_count_toward_nonpositive_tail():
    result = power.traveller_clustered_bootstrap_stats(
        [0, 0, 0], [4.0, 7.0, 4.0], n_boot=np.int64(1), seed=np.int64(0)
    )
    assert result["one_sided_p"] == 1
    assert result["ci_low"] == result["ci_high"] == 0


@pytest.mark.parametrize(
    ("diffs", "ids", "kwargs", "message"),
    [
        ([], [], {}, "paired"),
        ([1, 2], [0], {}, "paired"),
        ([[1, 2]], [[0, 1]], {}, "paired"),
        ([1, 2], [0, 0], {}, "distinct"),
        ([np.nan, 1], [0, 1], {}, "finite"),
        ([1, np.inf], [0, 1], {}, "finite"),
        ([1, 2j], [0, 1], {}, "real"),
        ([1, 2], [1.1, 1.2], {}, "traveller_ids"),
        ([1, 2], [0, np.nan], {}, "traveller_ids"),
        ([1, 2], [0, 1], {"n_boot": 0}, "n_boot"),
        ([1, 2], [0, 1], {"n_boot": 3.5}, "n_boot"),
        ([1, 2], [0, 1], {"n_boot": True}, "n_boot"),
        ([1, 2], [0, 1], {"seed": -1}, "seed"),
        ([1, 2], [0, 1], {"seed": False}, "seed"),
        ([1e308, 1e308], [0, 1], {}, "float range"),
    ],
)
def test_invalid_cluster_input(diffs, ids, kwargs, message):
    with pytest.raises(ValueError, match=message):
        power.traveller_clustered_bootstrap_stats(diffs, ids, **kwargs)


@pytest.mark.parametrize("sign", [-1, 1])
def test_interval_interpolation_across_opposite_signs_preserves_win_flags(sign):
    # One all-negative draw puts the lower percentile halfway between two
    # nearly opposite draws. Reversing the data tests the upper percentile.
    diffs = sign * np.repeat([-0.1, 0.3], 6)
    ids = np.repeat([2, 3], 6)
    scalar = _scalar_draws(diffs, ids, n_boot=21, seed=9)
    expected = np.percentile(scalar, [2.5, 97.5])
    actual = power.traveller_clustered_bootstrap_ci(diffs, ids, n_boot=21, seed=9)
    np.testing.assert_array_equal(actual, expected)
    stats = power.traveller_clustered_bootstrap_stats(diffs, ids, n_boot=21, seed=9)
    assert stats["one_sided_p"] == (1 + np.count_nonzero(scalar <= 0)) / 22
    np.testing.assert_array_equal([stats["ci_low"], stats["ci_high"]], expected)
