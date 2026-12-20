"""Bind synthetic replacement support and analytic validation to the scored rows."""

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from active_fractal_rabbit.anomaly import (
    detection_auc,
    inject_routine_breaks,
    run_and_write_anomaly,
    run_anomaly_detection,
)
from active_fractal_rabbit.config import DEFAULT_PALETTE, load_config
from active_fractal_rabbit.figure_renderers.sensing import _anomaly_detection
from active_fractal_rabbit.fractalrabbit import parse_waypoint_csv
from active_fractal_rabbit.inference import run_latent_inference
from active_fractal_rabbit.observations import discretize_observations
from active_fractal_rabbit.pomdp import build_pomdp
from active_fractal_rabbit.variable_provenance import (
    STUDY_RESULT_SPECS,
    ProvenanceError,
    study_result_tokens,
)

CONFIG = "configs/default.yaml"
SAMPLE = "data/fixtures/fractalrabbit_sample.csv"


def _tokens(**records):
    sources = {Path(spec.path).stem: {} for spec in STUDY_RESULT_SPECS}
    return study_result_tokens({**sources, **records})


def test_clean_support_is_counted_per_target_without_changing_scores(tmp_path):
    cfg = load_config(CONFIG)
    seq = discretize_observations(parse_waypoint_csv(SAMPLE), cfg.inference)
    clean = set(seq.spatial_states)
    model = build_pomdp(seq, cfg.inference.smoothing)
    path = run_and_write_anomaly(CONFIG, SAMPLE, tmp_path / "anomaly.json", seed=13)
    data = json.loads(path.read_text())
    tokens = _tokens(anomaly_analysis=data)
    assert 0 < len(clean) < seq.num_spatial_states
    assert int(tokens["ANOMALY_CELL_COUNT"]) == seq.num_spatial_states
    assert int(tokens["ANOMALY_UNVISITED_CELLS"]) == seq.num_spatial_states - len(clean)
    for mode in ("rare", "random"):
        cells, labels = inject_routine_breaks(seq, 1 / 12, data["seed"], mode)
        support = data["replacement_support"][mode]
        absent = sum(c not in clean for c in cells[labels])
        assert support["n_labelled"] == labels.sum() == int(tokens["ANOMALY_LABELLED"])
        assert support["n_changed"] == np.count_nonzero(cells != seq.spatial_states)
        assert support["n_unvisited"] == absent
        assert int(tokens[f"ANOMALY_{mode.upper()}_UNVISITED"]) == absent
        if mode == "rare":
            assert absent == labels.sum()
        altered = replace(seq, spatial_states=cells)
        losses = run_latent_inference(model, altered).predictive_loss
        assert data[f"vfe_auc_{mode}"] == detection_auc(
            losses, labels, ~seq.is_first_observation
        )

    del data["replacement_support"]["rare"]["n_unvisited"]
    with pytest.raises(ProvenanceError, match="ANOMALY_RARE_UNVISITED"):
        _tokens(anomaly_analysis=data)


def test_rare_label_can_be_unchanged_when_all_cells_were_visited():
    cfg = load_config(CONFIG)
    seq = discretize_observations(parse_waypoint_csv(SAMPLE), cfg.inference)
    # Give every cell one visit. The tied minimum selects cell zero, which
    # we place on a labelled step to exercise the unchanged-target case.
    _, labels = inject_routine_breaks(seq, 1 / 12, seed=0)
    step = np.flatnonzero(labels)[0]
    cells = np.arange(seq.num_spatial_states)
    cells[0], cells[step] = cells[step], cells[0]
    result = run_anomaly_detection(
        replace(seq, spatial_states=cells), smoothing=cfg.inference.smoothing
    )
    assert result.n_unvisited == 0
    assert result.n_anomalies == labels.sum()
    assert result.n_changed == result.n_anomalies - 1


def test_factorial_gap_precision_and_distinct_row_counts():
    metrics = {
        "factorial_pymdp_matched_prior_max_abs_delta": 4.7e-7,
        "factorial_pymdp_mean_field_exact_gap": 0.044,
        "factorial_pymdp_vfe_evaluation_steps": 2,
        "factorial_pymdp_inference_rows": 7,
        "factorial_pymdp_policy_evaluation_steps": 0,
    }
    tokens = _tokens(factorial_pymdp_analysis_fixture={"metrics": metrics})
    assert (
        float(tokens["FACTORIAL_PYMDP_MATCHED_PRIOR_DELTA"])
        == metrics["factorial_pymdp_matched_prior_max_abs_delta"]
    )
    assert tokens["FACTORIAL_PYMDP_MEAN_FIELD_EXACT_GAP"] == "0.044"
    assert tokens["FACTORIAL_PYMDP_VALIDATED_ROWS"] == "2"
    assert tokens["FACTORIAL_PYMDP_TOTAL_ROWS"] == "7"
    assert tokens["FACTORIAL_PYMDP_POLICY_STEPS"] == "0"


def test_figure_reports_precision_and_target_support(tmp_path):
    sample = {
        "n_scored": 40,
        "vfe_auc_rare": 0.9981,
        "vfe_auc_random": 0.99499,
        "novelty_auc": 0.501,
        "replacement_support": {
            "rare": {"n_labelled": 4, "n_unvisited": 4},
            "random": {"n_labelled": 4, "n_unvisited": 1},
        },
    }
    path = tmp_path / "scores.svg"
    with plt.rc_context({"svg.fonttype": "none"}):
        _anomaly_detection(sample, path, DEFAULT_PALETTE)
        text = path.read_text()
        assert "0.998" in text and "0.995" in text
        assert "Rare 4/4" in text and "Random 1/4" in text
        _anomaly_detection({}, path, DEFAULT_PALETTE)
        assert "results unavailable" in path.read_text()
