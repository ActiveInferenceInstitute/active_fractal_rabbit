"""Reject control evidence that the reported procedure cannot produce."""

from copy import deepcopy
import json

import pytest

from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.integrity_checks import validate_integrity
from active_fractal_rabbit.observation_sources import load_observation_sequence
from active_fractal_rabbit.poisoning_robustness import run_poisoning_robustness
from active_fractal_rabbit.sota_benchmark import _integrity_ok


@pytest.fixture(scope="module")
def study():
    config = load_config("configs/default.yaml")
    data = run_poisoning_robustness(
        load_observation_sequence(config),
        smoothing=config.inference.smoothing,
        fractions=(1 / 6,),
        n_seeds=2,
        n_null=40,
    )
    validate_integrity(data)
    return data


@pytest.mark.parametrize("value", [None, 0, -1, float("nan"), float("inf"), True])
def test_control_evidence_requires_an_admissible_prior(study, value):
    data = deepcopy(study)
    if value is None:
        del data["smoothing"]
    else:
        data["smoothing"] = value
    with pytest.raises(ValueError, match="smoothing"):
        validate_integrity(data)


@pytest.fixture(params=["reported_prefix_v1", "clean_fit_sensitivity"])
def evidence(study, request):
    data = deepcopy(study)
    return data, data if request.param == data["protocol"] else data[request.param]


def test_spiking_positives_cannot_reduce_auc(evidence):
    data, protocol = evidence
    real = protocol["structure_null"]["teleport"]["real_auc"]
    spike = protocol["power_check"]
    spike["real_auc"] = (real + spike["null_p95"]) / 2
    assert spike["null_p95"] < spike["real_auc"] < real
    with pytest.raises(ValueError, match="spike"):
        validate_integrity(data)


def test_control_tail_must_agree_with_percentile(evidence, tmp_path):
    data, protocol = evidence
    control = protocol["structure_null"]["teleport"]
    assert control["real_auc"] > control["null_p95"]
    control.update(null_exceedances=40, empirical_tail_fraction=1.0, p_value=1.0)
    path = tmp_path / "contradiction.json"
    path.write_text(json.dumps(data))
    assert _integrity_ok(path) is None
    with pytest.raises(ValueError, match="null_exceedances"):
        validate_integrity(data)


@pytest.mark.parametrize("field, replacement", [("null_mean", 1.0), ("null_p95", 0.0)])
def test_joint_null_summary_must_match_retained_draws(
    evidence, tmp_path, field, replacement
):
    data, protocol = evidence
    control = protocol["structure_null"]["teleport"]
    assert control["null_exceedances"] == 0 and control["real_auc"] < 1
    control[field] = replacement
    path = tmp_path / "inconsistent.json"
    path.write_text(json.dumps(data))
    assert _integrity_ok(path) is None
    with pytest.raises(ValueError, match=field):
        validate_integrity(data)


@pytest.mark.parametrize("power", [True, False])
@pytest.mark.parametrize("draws", [[], [0.5] * 39, [True] * 40, [-1.0] * 40])
def test_draws_are_bound_to_control_count_and_auc_range(evidence, power, draws):
    data, protocol = evidence
    control = protocol["power_check"] if power else protocol["structure_null"]["drift"]
    control["null_auc_by_draw"] = draws
    with pytest.raises(ValueError, match="null_auc_by_draw"):
        validate_integrity(data)


def test_interpolated_percentile_can_fall_below_first_exceedance(evidence):
    data, protocol = evidence
    control = protocol["structure_null"]["teleport"]
    # With 40 draws, p95 interpolates between ordered draws 38 and 39.
    # When only the final two draws exceed real_auc, either outcome is possible.
    real = control["real_auc"]
    previous = (control["null_p95"] - 0.05 * real) / 0.95
    draws = [previous] * 38 + [real] * 2
    control.update(
        null_exceedances=2,
        empirical_tail_fraction=2 / 40,
        p_value=3 / 41,
        null_auc_by_draw=draws,
        null_mean=sum(draws) / 40,
    )
    validate_integrity(data)


def test_tied_percentile_requires_at_least_one_exceedance(evidence):
    data, protocol = evidence
    control = protocol["structure_null"]["teleport"]
    # Exactly three draws at the real AUC can put both interpolation
    # endpoints on the tie. The strict gate then fails.
    real = control["real_auc"]
    control.update(
        null_auc_by_draw=[0.0] * 37 + [real] * 3,
        null_mean=3 * real / 40,
        null_p95=real,
        gate_passed=False,
        null_exceedances=3,
        empirical_tail_fraction=3 / 40,
        p_value=4 / 41,
    )
    protocol["integrity_gate_passed"] = False
    data["combined_integrity_gate_passed"] = False
    validate_integrity(data)
    control.update(null_exceedances=0, empirical_tail_fraction=0.0, p_value=1 / 41)
    with pytest.raises(ValueError, match="null_exceedances"):
        validate_integrity(data)
