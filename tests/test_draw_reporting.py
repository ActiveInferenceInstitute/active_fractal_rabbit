"""Check synthetic conclusions against scores from the same observation mask."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from active_fractal_rabbit.anticipatory import run_and_write_anticipatory
from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.fractalrabbit import parse_waypoint_csv
from active_fractal_rabbit.mission_collection import (
    _mission_caveat,
    mission_support,
    run_and_write_mission_collection,
)
from active_fractal_rabbit.observations import discretize_observations
from active_fractal_rabbit.study_checks import _anticipatory
from active_fractal_rabbit.variable_provenance import (
    STUDY_RESULT_SPECS,
    study_result_tokens,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/default.yaml"
FIXTURE = ROOT / "data/fixtures/fractalrabbit_sample.csv"


def _tokens(**data):
    inputs = {Path(spec.path).stem: {} for spec in STUDY_RESULT_SPECS}
    return study_result_tokens({**inputs, **data})


def test_both_masks_reconstruct_losses_and_reject_stale_blind_scores(tmp_path):
    path = run_and_write_anticipatory(CONFIG, FIXTURE, tmp_path / "scores.json")
    data = json.loads(path.read_text())
    _anticipatory(data)
    tokens = _tokens(anticipatory_analysis=data)
    for prefix, key in (
        ("GAP_FILL", "gap_filling"),
        ("BLIND_LIMIT", "location_blind_limit"),
    ):
        row = data[key]
        assert int(tokens[f"{prefix}_N_STEPS"]) == row["n_scored_steps"]
        for model in ("flat", "scrp"):
            loss = row[f"{model}_brier"]
            expected = 1 - loss / row["persistence_brier"]
            assert row[f"{model}_skill_vs_persistence"] == pytest.approx(expected)
            assert float(tokens[f"{prefix}_{model.upper()}_BRIER"]) == pytest.approx(
                loss, abs=5.1e-7
            )
            assert float(tokens[f"{prefix}_{model.upper()}_SKILL"]) == pytest.approx(
                expected, abs=5.1e-7
            )
    data["location_blind_limit"]["scrp_brier"] += 0.001
    with pytest.raises(ValueError, match="scrp_skill_vs_persistence"):
        _anticipatory(data)


@pytest.mark.parametrize(
    "edge,word", [(-0.25, "lowers"), (0.0, "does not change"), (0.25, "raises")]
)
def test_direction_uses_each_mask_independently(tmp_path, edge, word):
    path = run_and_write_anticipatory(CONFIG, FIXTURE, tmp_path / "scores.json")
    data = json.loads(path.read_text())
    for key, delta in (("gap_filling", edge), ("location_blind_limit", -edge)):
        data[key].update(
            persistence_brier=0.5,
            flat_brier=0.5,
            scrp_brier=(1 - delta) * 0.5,
            flat_skill_vs_persistence=0.0,
            scrp_skill_vs_persistence=delta,
            speed_clamp_edge=delta,
        )
    tokens = _tokens(anticipatory_analysis=data)
    opposite = {
        "lowers": "raises",
        "raises": "lowers",
        "does not change": "does not change",
    }
    assert tokens["GAP_FILL_SPEED_DIRECTION"] == word
    assert tokens["BLIND_LIMIT_SPEED_DIRECTION"] == opposite[word]
    assert float(tokens["GAP_FILL_SPEED_EDGE"]) == edge
    assert float(tokens["BLIND_LIMIT_SPEED_EDGE"]) == -edge
    assert _tokens()["BLIND_LIMIT_SPEED_DIRECTION"] == "unavailable"


def test_target_support_excludes_initial_reports_and_counts_only_varying_weights():
    cfg = load_config(CONFIG)
    seq = discretize_observations(parse_waypoint_csv(FIXTURE), cfg.inference)
    cells = np.zeros(len(seq.observations), dtype=int)
    initial = seq.is_first_observation
    cells[initial] = 1
    cells[np.flatnonzero(~initial)[0]] = 2
    seq = replace(seq, spatial_states=cells)
    empty = mission_support(seq, {1, 3})
    assert empty == {
        "n_scored_steps": int((~initial).sum()),
        "n_mission_hits": 0,
        "effective_weighting": False,
    }
    mixed = mission_support(seq, {1, 2})
    assert mixed["n_mission_hits"] == 1 and mixed["effective_weighting"]
    assert not mission_support(seq, {0, 2})["effective_weighting"]


def test_mission_caveat_follows_both_comparators_and_report_support(tmp_path):
    path = run_and_write_mission_collection(CONFIG, FIXTURE, tmp_path / "mission.json")
    data = json.loads(path.read_text())
    for regime in ("resolved", "unresolved"):
        row = data[regime]
        assert row["efe_beats_random"] == (row["efe"] > row["random"])
        assert row["efe_beats_pragmatic"] == (
            row["efe"] > row["pragmatic"] + data["pragmatic_margin"]
        )
    tokens = _tokens(mission_collection_analysis=data)
    assert tokens["MISSION_CAVEAT"] == data["caveat"]
    assert int(tokens["MISSION_TARGET_HITS"]) == data["n_mission_hits"]
    for resolved in (True, False):
        text = _mission_caveat(
            {"regime": "resolved", "efe_beats_pragmatic": resolved},
            {"regime": "unresolved", "efe_beats_pragmatic": not resolved},
            varying_weights=False,
        )
        assert ("With resolved dynamics, EFE clears" in text) == resolved
        assert ("With unresolved dynamics, EFE clears" in text) != resolved
        assert "Constant weights" in text


def test_gap_source_and_scope_follow_the_draw_used_for_scoring(tmp_path):
    supplied = tmp_path / "draw.csv"
    supplied.write_bytes(FIXTURE.read_bytes())
    for path, source in (
        (tmp_path / "not_executed.csv", "fixture"),
        (supplied, "supplied simulation"),
    ):
        out = run_and_write_anticipatory(CONFIG, path, tmp_path / "scores.json")
        data = json.loads(out.read_text())
        assert data["source_label"] == source
        assert "pinned synthetic simulator" not in data["caveat"]
        assert "full sequence" in data["caveat"]
        assert _tokens(anticipatory_analysis=data)["GAP_FILL_SOURCE"] == source


def test_highest_smoothing_point_can_be_below_the_maximum():
    sweep = {
        "advantage_range_nats": [-0.25, 0.7],
        "points": [
            {"emission_smoothing": 0.05, "aif_advantage_over_soft": -0.25},
            {"emission_smoothing": 0.5, "aif_advantage_over_soft": 0.7},
            {"emission_smoothing": 2.0, "aif_advantage_over_soft": 0.1},
        ],
    }
    tokens = _tokens(fair_inference={"noise_sweep": sweep})
    assert float(tokens["FAIR_NOISE_ADV_HIGH"]) == pytest.approx(0.1)


def test_ladder_omits_correlated_step_whiskers_and_names_the_prior(
    tmp_path, monkeypatch
):
    from matplotlib.container import ErrorbarContainer
    from matplotlib.figure import Figure
    from active_fractal_rabbit.figure_renderers.baselines import _fair_inference

    figures = []
    monkeypatch.setattr(
        Figure, "savefig", lambda fig, *args, **kwargs: figures.append(fig)
    )
    _fair_inference(
        {
            "ladder": {
                "losses": {"oracle": 0.2, "honest_aif": 0.4},
                "ci": {"oracle": [0.1, 0.3], "honest_aif": [0.2, 0.5]},
            },
            "noise_sweep": {
                "points": [
                    {"emission_smoothing": 0.05, "aif_advantage_over_soft": -0.2}
                ]
            },
        },
        tmp_path / "ladder.png",
        {},
    )
    left, right = figures[0].axes
    assert not any(isinstance(c, ErrorbarContainer) for c in left.containers)
    assert "initial prior" in right.get_title(loc="left").lower()


def test_mechanism_artists_distinguish_draw_mean_envelope_and_diagnostics(
    tmp_path, monkeypatch
):
    from matplotlib.figure import Figure
    from active_fractal_rabbit.figure_renderers.evidence import (
        _regime_mechanism_synthesis,
    )

    figures = []
    monkeypatch.setattr(
        Figure, "savefig", lambda fig, *args, **kwargs: figures.append(fig)
    )
    _regime_mechanism_synthesis(
        {
            "regimes": [
                {
                    "regime_id": "disjoint",
                    "mean_advantage_nats": -0.175,
                    "clustered_ci_low": -0.25,
                    "clustered_ci_high": -0.08,
                    "n_realizations": 2,
                    "diagnostic_is_first_draw": True,
                    "mechanism_verdict": "loses_to_fair_baseline",
                }
            ]
        },
        tmp_path / "mechanism.png",
        {},
    )
    ax = figures[0].axes[0]
    labels = (ax.get_title(loc="left") + " " + ax.get_xlabel()).lower()
    assert "mean" in labels and "2 draws" in labels
    assert "envelope" in labels and "first draw" in labels
    assert any(
        np.allclose(segment, [[-0.25, 0], [-0.08, 0]])
        for c in ax.collections
        if hasattr(c, "get_segments")
        for segment in c.get_segments()
        if np.shape(segment) == (2, 2)
    )
