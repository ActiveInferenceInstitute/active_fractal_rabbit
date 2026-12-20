"""Test what rolling forward only factor marginals preserves on synthetic data.

This diagnostic scores one future speed reading with its own preference.
It makes no assertion about the default agent's full policy or external data.
"""

from itertools import product

import numpy as np

from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.factorial_pymdp import (
    _predict_next_factor_priors,
    build_factorial_pomdp,
)
from active_fractal_rabbit.fractalrabbit import parse_waypoint_csv
from active_fractal_rabbit.observations import discretize_observations


def _fixture():
    config = load_config("configs/default.yaml")
    rows = parse_waypoint_csv("data/fixtures/fractalrabbit_sample.csv")
    sequence = discretize_observations(rows, config.inference)
    assert len(rows) == 16
    assert (
        np.count_nonzero(~np.asarray(sequence.is_first_observation, dtype=bool)) == 12
    )
    model = build_factorial_pomdp(sequence, config.inference.model)
    assert model.factor_sizes == (16, 3, 3)
    return model


def _joint_forecast(model, action):
    # Conditional independence holds given the full previous state. Summing
    # over that state can induce dependence via the shared movement parent.
    assert model.B_dependencies == ((0, 1), (1, 2), (2,))
    cell, movement, proxy = (b[..., u] for b, u in zip(model.B, action, strict=True))
    result = np.einsum(
        "i,j,k,aij,bjk,ck->abc", *model.D, cell, movement, proxy, optimize=True
    )
    np.testing.assert_allclose(result.sum(), 1.0, rtol=0, atol=1e-13)
    return result


def test_tensor_forecast_matches_conditional_enumeration():
    """Enumerate all 144 previous states and score both speed forecasts."""
    model = _fixture()
    cell, movement, proxy = model.B
    dc, dm, dp = model.D
    likelihood = model.A[model.observation_names.index("speed")]
    for action in product(range(2), repeat=3):
        a, b, u = action
        result = np.zeros(model.factor_sizes)
        for i, j, k in np.ndindex(model.factor_sizes):
            weight = dc[i] * dm[j] * dp[k]
            result += (
                weight
                * cell[:, i, j, a][:, None, None]
                * movement[:, j, k, b][None, :, None]
                * proxy[:, k, u][None, None, :]
            )
        joint = _joint_forecast(model, action)
        np.testing.assert_allclose(result, joint, rtol=0, atol=1e-13)

        priors = _predict_next_factor_priors(model, list(model.D), np.array(action))
        projected = np.einsum("a,b,c->abc", *priors)
        # Form the reference product from the enumerated law, not the rollout.
        cell_marginal = result.sum(axis=(1, 2))
        movement_marginal = result.sum(axis=(0, 2))
        for state, pair in (
            (joint, result.sum(axis=2)),
            (projected, np.outer(cell_marginal, movement_marginal)),
        ):
            expected_speed = np.zeros(likelihood.shape[0])
            ambiguity = 0.0
            for i, j in np.ndindex(pair.shape):
                column = likelihood[:, j, i]
                weight = pair[i, j]
                expected_speed += weight * column
                ambiguity -= weight * (column @ np.log(column))
            risk = sum(q * np.log(len(expected_speed) * q) for q in expected_speed)
            score, forecast = _speed_terms(model, state)
            np.testing.assert_allclose(forecast, expected_speed, rtol=0, atol=1e-13)
            np.testing.assert_allclose(score, risk + ambiguity, rtol=0, atol=1e-13)


def _speed_terms(model, state):
    """Conditional ambiguity plus risk against uniform speed preferences."""
    speed = model.observation_names.index("speed")
    assert model.A_dependencies[speed] == (1, 0)
    likelihood = model.A[speed]
    move_cell = state.sum(axis=2).T
    forecast = np.einsum("omc,mc->o", likelihood, move_cell)
    ambiguity = -np.sum(likelihood * np.log(likelihood) * move_cell)
    risk = forecast @ np.log(forecast * len(forecast))
    return risk + ambiguity, forecast


def test_equal_size_movement_parents_are_semantically_distinct():
    model = _fixture()
    assert model.control_names[1][0] == "mode_persistence"
    # The previous movement and synthetic proxy both have three states. An
    # accidental swap passes both the shape check and column normalization.
    tensor = model.B[1][..., 0]
    assert tensor.shape == tensor.swapaxes(1, 2).shape
    np.testing.assert_allclose(tensor.swapaxes(1, 2).sum(axis=0), 1.0)
    for movement in range(tensor.shape[1]):
        baseline = tensor[:, movement, 0]
        assert baseline.argmax() == movement
        for proxy in range(1, tensor.shape[2]):
            np.testing.assert_allclose(
                tensor[:, movement, proxy], baseline, rtol=0, atol=1e-13
            )


def _speed_forecasts():
    model = _fixture()
    assert model.control_names == (
        ("empirical_continuation", "high_entropy_exploration"),
        ("mode_persistence", "mode_reset"),
        ("mode_persistence", "mode_reset"),
    )
    joint, projected = {}, {}
    for action in product(range(2), repeat=3):
        law = _joint_forecast(model, action)
        priors = _predict_next_factor_priors(model, list(model.D), np.array(action))
        for k, marginal in enumerate(priors):
            others = tuple(i for i in range(3) if i != k)
            np.testing.assert_allclose(
                law.sum(axis=others), marginal, rtol=0, atol=1e-13
            )
        independent = np.einsum("a,b,c->abc", *priors)
        if action[:2] == (0, 0):
            assert not np.allclose(law, independent)
        else:
            np.testing.assert_allclose(law, independent, rtol=0, atol=1e-13)
        joint[action] = _speed_terms(model, law)
        projected[action] = _speed_terms(model, independent)
    return joint, projected


def _best_actions(terms, logits):
    # The log normalizer is common to all actions.
    scores = {u: g - p @ logits for u, (g, p) in terms.items()}
    best = min(scores.values())
    return {u for u, g in scores.items() if g - best < 1e-12}


def test_factor_rollout_preserves_marginals_but_can_reverse_speed_choice():
    joint, projected = _speed_forecasts()

    def best_actions(terms, shift):
        return _best_actions(terms, [0.0, 0.0, shift, 0.0])

    persist = {(0, 0, 0), (0, 0, 1)}
    reset = {(0, 1, 0), (0, 1, 1)}
    assert best_actions(joint, 0.0) == best_actions(projected, 0.0) == persist
    assert best_actions(joint, 0.7) == persist
    assert best_actions(projected, 0.7) == reset
    # Keep the guide's reported thresholds and winning margins reproducible.
    ties = []
    for scores, expected_tie, expected_gap in (
        (joint, 0.881280243681918, 0.006279753592638),
        (projected, 0.549349544950260, -0.004219746988669),
    ):
        g0, speed0 = scores[0, 0, 0]
        g1, speed1 = scores[0, 1, 0]
        p0, p1 = speed0[2], speed1[2]
        assert g0 < g1 and p0 < p1
        tie = (g1 - g0) / (p1 - p0)
        assert best_actions(scores, tie) == persist | reset
        ties.append(tie)
        gap = g1 - g0 - 0.7 * (p1 - p0)
        np.testing.assert_allclose(
            (tie, gap), (expected_tie, expected_gap), rtol=0, atol=1e-12
        )
        # The common log normalizer cancels in any score difference. Exclude
        # both alternate cell controls on the full interval via its endpoints.
        for d in (0.54, 0.89):
            for action in product(range(2), repeat=2):
                g, p = scores[(1, *action)]
                assert g - d * p[2] > max(g0 - d * p0, g1 - d * p1)

    joint_tie, projected_tie = ties
    assert best_actions(joint, projected_tie) == persist
    assert best_actions(projected, joint_tie) == reset


def test_disagreement_survives_simultaneous_speed_logit_changes():
    joint, projected = _speed_forecasts()
    center = np.array([0.0, 0.0, 0.7, 0.0])
    corners = np.array(list(product((0, 1), repeat=len(center))))
    persist, reset = (0, 0), (0, 1)
    cutoffs = []
    for terms, winner, rival, raised in (
        (joint, persist, reset, [1, 2, 3]),
        (projected, reset, persist, [0, 1]),
    ):
        # Collapse the proxy controls only after checking the entire speed law.
        base, laws = {}, {}
        for action in product(range(2), repeat=2):
            g, p = terms[*action, 0]
            other_g, other_p = terms[*action, 1]
            np.testing.assert_allclose(g, other_g, rtol=0, atol=1e-13)
            np.testing.assert_allclose(p, other_p, rtol=0, atol=1e-13)
            base[action], laws[action] = g, p

        costs = {a: base[a] - p @ center for a, p in laws.items()}
        thresholds = {}
        for action in costs.keys() - {winner}:
            gap = costs[action] - costs[winner]
            diff = laws[action] - laws[winner]
            tv = np.abs(diff).sum() / 2
            assert gap > 0
            thresholds[action] = gap / tv if tv else np.inf
        assert min(thresholds, key=thresholds.get) == rival
        cutoff = thresholds[rival]
        cutoffs.append(cutoff)

        # Every gap is affine. Check all corners at the first tie and identify
        # the actual increment that attains it by rescoring every choice.
        logits = center + cutoff * corners
        scores = {a: base[a] - logits @ p for a, p in laws.items()}
        for action in thresholds:
            gaps = scores[action] - scores[winner]
            if action == rival:
                assert abs(gaps.min()) < 1e-12
                assert np.flatnonzero(corners[gaps.argmin()]).tolist() == raised
            else:
                assert gaps.min() > 0

    joint_cutoff, projected_cutoff = cutoffs
    assert projected_cutoff < joint_cutoff
    # Cross the product tie while still inside the joint guarantee.
    logits = center.copy()
    logits[:2] += (projected_cutoff + joint_cutoff) / 2
    for terms in (joint, projected):
        assert _best_actions(terms, logits) == {(*persist, 0), (*persist, 1)}


def test_speed_parent_pair_bounds_the_change_in_expected_free_energy():
    model = _fixture()
    cell, move, proxy = model.D
    likelihood = model.A[model.observation_names.index("speed")]
    entropy = -(likelihood * np.log(likelihood)).sum(axis=0)
    shift = 0.7
    bounds = {}
    for a, b in product(range(2), repeat=2):
        # Integrate the old cell and proxy separately. Mix over the same
        # old movement state in both columns before discarding that parent.
        c = np.einsum("i,xij->xj", cell, model.B[0][..., a])
        m = np.einsum("k,yjk->yj", proxy, model.B[1][..., b])
        pair = (m * move) @ c.T
        for u in range(2):
            full = _joint_forecast(model, (a, b, u))
            np.testing.assert_allclose(pair, full.sum(axis=2).T, rtol=0, atol=1e-13)
        projected = np.outer(m @ move, c @ move)
        y = np.einsum("oyx,yx->o", likelihood, pair)
        z = np.einsum("oyx,yx->o", likelihood, projected)
        # Compare costs up to the common preference log normalizer.
        linear = entropy - shift * likelihood[2]
        exact = np.sum(pair * linear) + y @ np.log(y)
        proxy_score = np.sum(projected * linear) + z @ np.log(z)
        change = np.sum((pair - projected) * linear)
        lower = proxy_score + change + (y - z) @ np.log(z)
        upper = proxy_score + change + (y - z) @ np.log(y)
        remainders = (exact - lower, upper - exact)
        np.testing.assert_allclose(
            remainders,
            [y @ np.log(y / z), z @ np.log(z / y)],
            rtol=0,
            atol=1e-13,
        )
        if (a, b) == (0, 0):
            assert min(remainders) > 0
        else:
            np.testing.assert_allclose(remainders, (0.0, 0.0), rtol=0, atol=1e-13)
        bounds[a, b] = (lower, upper)
    # Even the upper cost for persistence beats every competing lower cost.
    worst_persist = bounds[0, 0][1]
    assert min(v[0] for u, v in bounds.items() if u != (0, 0)) - worst_persist > 0.005
