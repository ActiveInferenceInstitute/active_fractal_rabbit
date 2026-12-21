"""Descriptive, opt-in comparison against a fixed or complete benchmark roster."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from time import perf_counter

from .power_analysis import traveller_clustered_bootstrap_ci
from .region_memory import fit_region_memory
from .sota_baselines import HigherOrderBackoffMarkovCandidate, OnlineBaseRateCandidate
from .sota_program import (
    Candidate,
    HardFilterCandidate,
    PartialObservabilityDataset,
    ScoredCandidate,
    SoftFilterCandidate,
    paired_loss_difference_ci,
    score_candidate,
)
from .sota_program_harness import (
    DEFAULT_N_TRAVELLERS,
    DEFAULT_N_BOOT,
    DEFAULT_BOOT_SEED,
    build_inference_config,
    build_lanes,
    score_lane,
)


def _measure(
    data: PartialObservabilityDataset, candidate: Candidate
) -> ScoredCandidate:
    start = perf_counter()
    row = score_candidate(data, candidate)
    return replace(row, runtime_seconds=perf_counter() - start)


def _summary(row: ScoredCandidate, challenger: ScoredCandidate, n_boot: int) -> dict:
    ci = traveller_clustered_bootstrap_ci(
        row.step_losses, row.step_travellers, n_boot=n_boot, seed=DEFAULT_BOOT_SEED
    )
    delta = paired_loss_difference_ci(
        row, challenger, n_boot=n_boot, seed=DEFAULT_BOOT_SEED
    )
    return {
        "name": row.name,
        "mean_loss": row.pooled_mean_loss,
        "loss_ci": list(ci),
        "accuracy": row.top1_accuracy,
        "n_correct": int((row.step_predicted_cells == row.step_true_cells).sum()),
        "brier_per_cell": row.brier_score,
        "ece": row.ece,
        "score_seconds": row.runtime_seconds,
        "gain_nats": delta.mean_difference_nats,
        "gain_ci": [delta.clustered_ci_low, delta.clustered_ci_high],
    }


def trial_lane(
    name: str, data: PartialObservabilityDataset, *, full: bool, n_boot: int
) -> dict:
    """Score a new model outside the promotion gate, reusing identical holdout rows."""
    start = perf_counter()
    fit = fit_region_memory(data)
    fit_seconds = perf_counter() - start
    challenger = _measure(data, fit.candidate)
    if full:
        existing = score_lane(name, data, n_boot=n_boot, boot_seed=DEFAULT_BOOT_SEED)
        rows = list(existing.scored.values())
    else:
        controls = (
            SoftFilterCandidate(),
            HardFilterCandidate(),
            OnlineBaseRateCandidate(),
            HigherOrderBackoffMarkovCandidate(),
        )
        rows = [_measure(data, c) for c in controls]
    comparator = min(rows, key=lambda r: r.pooled_mean_loss).name
    reference = next(r for r in rows if r.name == "soft_filter")
    ids = sorted(challenger.per_traveller_mean_loss)
    per_traveller = [
        {
            "id": tid,
            "steps": int((challenger.step_travellers == tid).sum()),
            "gain_nats": reference.per_traveller_mean_loss[tid]
            - challenger.per_traveller_mean_loss[tid],
        }
        for tid in ids
    ]
    return {
        "lane": name,
        "task_sha256": challenger.task_sha256,
        "n_states": data.n_states,
        "n_steps": challenger.n_scored_steps,
        "held_out": len(ids),
        "comparator": comparator,
        "split": data.split,
        "strength": fit.strength,
        "training_triples": fit.training_triples,
        "fit_seconds": fit_seconds,
        "validation_losses": fit.validation_losses,
        "inner_validation_ids": fit.inner_validation_ids,
        "kernel_sha256": hashlib.sha256(
            fit.candidate.kernel.astype("<f8").tobytes()
        ).hexdigest(),
        "travellers_vs_soft": per_traveller,
        "rows": [_summary(r, challenger, n_boot) for r in [challenger, *rows]],
    }


def run_trial(config: Path, *, full: bool = False) -> dict:
    """Small development comparison or full canonical-sized, exploratory replay."""
    n = DEFAULT_N_TRAVELLERS if full else 12
    draws = DEFAULT_N_BOOT if full else 500
    grid = build_inference_config(config)
    lanes = build_lanes(grid, n_travellers=n)
    return {
        "schema": "region-memory/v1",
        "claim_boundary": "synthetic-only",
        "promotion_eligible": False,
        "mode": "full" if full else "quick",
        "travellers": n,
        "n_boot": draws,
        "bootstrap_seed": DEFAULT_BOOT_SEED,
        "flip_probability": lanes["fractalrabbit"].eps,
        "candidate": "region_memory",
        "primary_control": "soft_filter",
        "score": "next latent cell, nats per held-out step",
        "gain": "comparator minus region memory",
        "dependency": "NumPy, no external weights",
        "limitations": [
            "The shared grid defines the synthetic target.",
            "Sparse triples can overfit. Quadrant boundaries discard fine detail.",
            "Intervals are conditional on this split and fit, without multiplicity or model-selection correction.",
            "The comparison does not change the canonical candidate roster or promotion gate.",
        ],
        "lanes": [trial_lane(k, d, full=full, n_boot=draws) for k, d in lanes.items()],
    }
