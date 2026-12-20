"""The EFE diagnostic reports finite shuffle counts and posterior concentration."""

import numpy as np
import pytest

from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.efe_location_frontier import (
    _shuffle_label,
    _shuffle_tail,
    efe_location_frontier,
)
from active_fractal_rabbit.fractalrabbit import parse_waypoint_csv
from active_fractal_rabbit.observations import discretize_observations
from active_fractal_rabbit.pomdp import build_pomdp


def test_shuffle_counts_include_ties_and_allow_zero_matches():
    null = np.array([0.1, 0.2, 0.2, 0.3])
    for gain, matches in [(0.2, 3), (0.4, 0)]:
        tail = _shuffle_tail(null, gain)
        assert tail["null_exceedances"] == matches
        assert tail["p_value_null_ge_real"] == matches / len(null)
        expected = f"{matches}/{len(null)}"
        assert _shuffle_label(tail, shared_draws=1) == expected
        # Earlier positive-control records shared the metadata draw count.
        prior = {"p_value_null_ge_real": matches / len(null)}
        assert _shuffle_label(prior, shared_draws=len(null)) == expected
        assert _shuffle_label(prior, shared_draws=0) == "unavailable"
    with pytest.raises(ValueError, match="shuffle"):
        _shuffle_tail(np.array([]), 0.1)


def test_entropy_crossing_can_change_without_changing_the_gain_or_shuffle_gates():
    cfg = load_config("configs/default.yaml")
    seq = discretize_observations(
        parse_waypoint_csv("data/fixtures/fractalrabbit_sample.csv"), cfg.inference
    )
    smoothing = cfg.inference.model.smoothing
    model = build_pomdp(seq, smoothing, cfg.inference.model.controls)

    def measure(threshold, draws=4):
        return efe_location_frontier(
            seq,
            model,
            smoothing=smoothing,
            threshold_nats=threshold,
            n_structure_null=draws,
        )

    strict = measure(0.0)
    loose = measure(np.log(seq.num_spatial_states) + 1)
    assert strict["residual_localized_without_location"] == 0
    assert loose["residual_localized_without_location"] == 1
    assert "without checking the true cell" in loose["caveat"]
    assert strict["verdict"] == loose["verdict"]
    for field in ("structure_null", "structure_null_power_check"):
        row = strict[field]
        assert row == loose[field]
        assert row["n_draws"] == 4
        assert row["p_value_null_ge_real"] == row["null_exceedances"] / row["n_draws"]
    null, control = strict["structure_null"], strict["structure_null_power_check"]
    assert null["gate_passed"] == (strict["metadata_bundle_mean"] > null["p95"])
    assert control["gate_passed"] == (
        control["coupled_info_gain"] > control["structure_null_p95"]
    )
    with pytest.raises(ValueError, match="shuffle"):
        measure(0.5, draws=0)
