"""Replay region fits and fixed comparators against the same synthetic tasks."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from active_fractal_rabbit.region_memory import fit_region_memory
from active_fractal_rabbit.region_replication import _gain, run_replications
from active_fractal_rabbit.sota_baselines import OnlineBaseRateCandidate
from active_fractal_rabbit.sota_program import SoftFilterCandidate, score_candidate
from active_fractal_rabbit.sota_program_harness import (
    CANONICAL_LANES,
    build_inference_config,
)
from active_fractal_rabbit.sota_stressors import (
    REPORTING_GAP_SEED,
    build_reporting_gap_partial_observability_dataset,
)


CONFIG = Path(__file__).resolve().parents[1] / "configs/default.yaml"


@pytest.fixture(scope="module")
def report():
    return run_replications(CONFIG, repeats=2, n_travellers=3)


def test_independent_tasks_equal_replicate_weight_and_fixed_controls(report):
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["claim_boundary"] == "synthetic-only"
    assert not report["promotion_eligible"]
    assert report["controls"] == ["soft_filter", "online_base_rate"]
    assert [lane["lane"] for lane in report["lanes"]] == list(CANONICAL_LANES)
    shorter = run_replications(CONFIG, repeats=1, n_travellers=3)
    seeds, digests = set(), set()
    for short, lane in zip(shorter["lanes"], report["lanes"], strict=True):
        runs = lane["replicates"]
        assert runs[:1] == short["replicates"]
        assert len({row["kernel_sha256"] for row in runs}) == report["repeats"]
        for index, row in enumerate(runs, start=1):
            assert row["replicate"] == index
            for key in ("gen_seed", "split_seed", "noise_seed"):
                assert row[key] not in seeds
                seeds.add(row[key])
            assert row["task_sha256"] not in digests
            digests.add(row["task_sha256"])
            split = row["split"]
            assert row["gen_seed"] == split["lane_metadata"]["generator_seed"]
            assert row["split_seed"] == split["seed"]
            assert row["held_out"] == len(split["holdout_traveller_ids"])
            assert not set(row["inner_validation_ids"]).intersection(
                split["holdout_traveller_ids"]
            )
            assert row["n_steps"] == split["n_holdout_steps"] - row["held_out"]
            assert row["training_triples"] > 0
        for name in report["controls"]:
            gains = [
                row["control_loss_nats"][name] - row["region_loss_nats"] for row in runs
            ]
            np.testing.assert_allclose(
                [row["gain_nats"][name] for row in runs], gains, atol=1e-13, rtol=0
            )
            summary = lane["summary"][name]
            assert summary["mean_gain_nats"] == pytest.approx(np.mean(gains), abs=1e-13)
            assert summary["min_gain_nats"] == pytest.approx(min(gains), abs=1e-13)
            assert summary["max_gain_nats"] == pytest.approx(max(gains), abs=1e-13)
            assert summary["n_positive"] == sum(g > 0 for g in gains)


def test_replay_one_sparse_task_and_reject_unpaired_rows(report):
    lane = next(lane for lane in report["lanes"] if lane["lane"] == "reporting_gap")
    row = lane["replicates"][-1]
    data = build_reporting_gap_partial_observability_dataset(
        build_inference_config(CONFIG),
        n_travellers=report["n_travellers"],
        eps=report["flip_probability"],
        gen_seed=row["gen_seed"],
        split_seed=row["split_seed"],
        noise_seed=row["noise_seed"],
    )
    assert row["split"]["lane_metadata"]["thinning_seed"] == REPORTING_GAP_SEED
    fit = fit_region_memory(data)
    assert fit.strength == row["strength"]
    assert fit.training_triples == row["training_triples"]
    region = score_candidate(data, fit.candidate)
    assert row["task_sha256"] == region.task_sha256
    for control in (SoftFilterCandidate(), OnlineBaseRateCandidate()):
        scored = score_candidate(data, control)
        assert scored.task_sha256 == region.task_sha256
        assert row["gain_nats"][control.name] == np.mean(
            scored.step_losses - region.step_losses
        )
    with pytest.raises(ValueError, match="same task"):
        _gain(scored, replace(region, step_indices=region.step_indices[::-1]))
    with pytest.raises(ValueError, match="same task"):
        _gain(scored, replace(region, task_sha256=lane["replicates"][0]["task_sha256"]))


@pytest.mark.parametrize("repeats", [0, 101, -1, 1.5, True])
def test_replication_count_guard(repeats):
    with pytest.raises(ValueError, match="repeats"):
        run_replications(CONFIG, repeats=repeats, n_travellers=3)


@pytest.mark.parametrize("travellers", [2, 3.5, True])
def test_region_fit_needs_inner_and_outer_splits(travellers):
    with pytest.raises(ValueError, match="n_travellers"):
        run_replications(CONFIG, repeats=1, n_travellers=travellers)
