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
    return build_factorial_pomdp(sequence, config.inference.model)


def _joint_forecast(model, action):
    # Conditional independence holds given yesterday's full state. Summing
    # over that state can induce dependence via the shared movement parent.
    assert model.B_dependencies == ((0, 1), (1, 2), (2,))
    cell, movement, proxy = (b[..., u] for b, u in zip(model.B, action, strict=True))
    result = np.einsum(
        "i,j,k,aij,bjk,ck->abc", *model.D, cell, movement, proxy, optimize=True
    )
    np.testing.assert_allclose(result.sum(), 1.0, rtol=0, atol=1e-13)
    return result


def _speed_terms(model, state):
    """Conditional ambiguity plus risk against uniform speed preferences."""
    speed = model.observation_names.index("speed")
    assert model.A_dependencies[speed] == (1, 0)
    likelihood = model.A[speed]
    move_cell = state.sum(axis=2).T
    forecast = np.einsum("omc,mc->o", likelihood, move_cell)
    ambiguity = -np.sum(likelihood * np.log(likelihood) * move_cell)
    risk = forecast @ np.log(forecast * len(forecast))
    return risk + ambiguity, forecast[2]


def test_equal_size_movement_parents_are_semantically_distinct():
    model = _fixture()
    assert model.control_names[1][0] == "mode_persistence"
    # The previous movement and synthetic proxy both have three states. An
    # accidental swap passes both the shape check and column normalization.
    tensor = model.B[1][..., 0]
    assert tensor.shape == tensor.swapaxes(1, 2).shape
    np.testing.assert_allclose(tensor.swapaxes(1, 2).sum(axis=0), 1.0)
    for movement, proxy in np.ndindex(tensor.shape[1:]):
        assert tensor[:, movement, proxy].argmax() == movement


def test_factor_rollout_preserves_marginals_but_can_reverse_speed_choice():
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

    def best_actions(terms, shift):
        # Raising the logit of speed class 2 adds the same log normalizer
        # to all actions. Only the forecast-weighted term affects ranking.
        scores = {u: g - shift * p for u, (g, p) in terms.items()}
        return {u for u, g in scores.items() if g - min(scores.values()) < 1e-12}

    persist = {(0, 0, 0), (0, 0, 1)}
    reset = {(0, 1, 0), (0, 1, 1)}
    assert best_actions(joint, 0.0) == best_actions(projected, 0.0) == persist
    assert best_actions(joint, 0.7) == persist
    assert best_actions(projected, 0.7) == reset
    for scores in (joint, projected):
        g0, p0 = scores[0, 0, 0]
        g1, p1 = scores[0, 1, 0]
        assert g0 < g1 and p0 < p1
        tie = (g1 - g0) / (p1 - p0)
        assert best_actions(scores, tie) == persist | reset
