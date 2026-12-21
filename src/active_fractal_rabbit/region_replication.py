"""Opt-in, descriptive replication of region memory on four synthetic lanes."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from .fractalrabbit import file_sha256
from .region_memory import fit_region_memory
from .sota_baselines import OnlineBaseRateCandidate
from .sota_crossgen import build_gravity_partial_observability_dataset
from .sota_program import (
    PartialObservabilityDataset,
    ScoredCandidate,
    SoftFilterCandidate,
    build_partial_observability_dataset,
    score_candidate,
)
from .sota_program_harness import DEFAULT_EPS, build_inference_config
from .sota_stressors import (
    build_regime_stressor_partial_observability_dataset,
    build_reporting_gap_partial_observability_dataset,
)

# Freeze the builder order and seed schedule independently of the trial results.
_BUILDERS = {
    "fractalrabbit": build_partial_observability_dataset,
    "gravity": build_gravity_partial_observability_dataset,
    "reporting_gap": build_reporting_gap_partial_observability_dataset,
    "regime_stressor": build_regime_stressor_partial_observability_dataset,
}
_CONTROLS = (SoftFilterCandidate, OnlineBaseRateCandidate)
_ROOT_SEED = 20261220


def _seeds(lane_index: int, replicate: int) -> dict[str, int]:
    """The same replicate is replayable even when a longer series is requested."""
    stream = np.random.SeedSequence([_ROOT_SEED, lane_index, replicate])
    return dict(
        zip(
            ("gen_seed", "split_seed", "noise_seed"),
            map(int, stream.generate_state(3)),
            strict=True,
        )
    )


def _gain(control: ScoredCandidate, region: ScoredCandidate) -> float:
    if control.task_sha256 != region.task_sha256 or not all(
        np.array_equal(getattr(control, key), getattr(region, key))
        for key in ("step_indices", "step_travellers", "step_true_cells")
    ):
        raise ValueError(
            "replication controls must use the same task and held-out steps"
        )
    return float(np.mean(control.step_losses - region.step_losses))


def _measure(data: PartialObservabilityDataset) -> dict:
    fit = fit_region_memory(data)
    region = score_candidate(data, fit.candidate)
    controls = [score_candidate(data, factory()) for factory in _CONTROLS]
    return {
        "task_sha256": region.task_sha256,
        "kernel_sha256": hashlib.sha256(
            fit.candidate.kernel.astype("<f8").tobytes()
        ).hexdigest(),
        "n_states": data.n_states,
        "n_steps": region.n_scored_steps,
        "held_out": len(region.per_traveller_mean_loss),
        "split": data.split,
        "inner_validation_ids": list(fit.inner_validation_ids),
        "strength": fit.strength,
        "training_triples": fit.training_triples,
        "region_loss_nats": region.pooled_mean_loss,
        "control_loss_nats": {row.name: row.pooled_mean_loss for row in controls},
        "gain_nats": {row.name: _gain(row, region) for row in controls},
    }


def _summary(gains: list[float]) -> dict:
    return {
        "mean_gain_nats": math.fsum(gains) / len(gains),
        "min_gain_nats": min(gains),
        "max_gain_nats": max(gains),
        "n_positive": sum(value > 0 for value in gains),
    }


def run_replications(config: Path, *, repeats: int, n_travellers: int) -> dict:
    """Refit on each fresh dataset and average paired gains equally over replicates.

    All controls and fit settings are fixed before generation. Each replicate
    varies generator, whole-traveller split and observation noise. Canonical
    reporting-gap thinning and the inner-validation permutation stay fixed.
    No resampling, model selection or promotion uses the replicate outcomes.
    """
    if type(repeats) is not int or not 1 <= repeats <= 100:
        raise ValueError("repeats must be an integer from 1 to 100")
    if type(n_travellers) is not int or n_travellers < 3:
        raise ValueError(
            "n_travellers must allow two training travellers and one holdout"
        )

    grid = build_inference_config(config)
    controls = [factory().name for factory in _CONTROLS]
    lanes = []
    for lane_index, (lane, build) in enumerate(_BUILDERS.items()):
        rows = []
        for replicate in range(1, repeats + 1):
            seeds = _seeds(lane_index, replicate)
            data = build(grid, n_travellers=n_travellers, eps=DEFAULT_EPS, **seeds)
            rows.append({"replicate": replicate, **seeds, **_measure(data)})
        lanes.append(
            {
                "lane": lane,
                "replicates": rows,
                "summary": {
                    name: _summary([row["gain_nats"][name] for row in rows])
                    for name in controls
                },
            }
        )
    return {
        "schema": "region-replication/v1",
        "claim_boundary": "synthetic-only",
        "promotion_eligible": False,
        "candidate": "region_memory",
        "controls": controls,
        "repeats": repeats,
        "n_travellers": n_travellers,
        "flip_probability": DEFAULT_EPS,
        "root_seed": _ROOT_SEED,
        "inner_validation_seed": 20260616,
        "config_sha256": file_sha256(Path(config)),
        "gain": "control minus region memory, nats per held-out step",
        "aggregation": "equal weight per replicate, separately for each lane and control",
        "limitations": [
            "Synthetic comparisons use the shared grid and fixed reporting-gap thinning.",
            "The ranges describe these replicates. No between-seed bootstrap or promotion test is applied.",
        ],
        "lanes": lanes,
    }
