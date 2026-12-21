"""Measure how the comparison varies with traveller count and model smoothing.

Compare a recursive filter and a soft Markov predictor, both with a return
prior, on identical steps. At fixed grid resolution, changing traveller
count also changes occupancy counts per cell. Smoothing changes both the
emission fit and transition pseudocounts. Each draw holds reported cells
fixed throughout the smoothing sweep. Uncertainty is measured separately
within and between draws.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np

from .aif_sweep import score_pomdp_on_locked_split
from .fair_inference import _markov_loss
from .observations import discretize_observations
from .pomdp import soft_emission_posterior
from .sota_benchmark import lock_traveller_split
from .types import ObservationSequence, WaypointObservation

POWER_ANALYSIS_SCHEMA = "active-fractal-rabbit-power-analysis-v1"

DEFAULT_TRAVELLER_COUNTS: tuple[int, ...] = (4, 8, 16, 32)
DEFAULT_SMOOTHING_LEVELS: tuple[float, ...] = (0.05, 0.5, 2.0)
#: Multiple GENERATOR draws. The traveller-clustered bootstrap captures within-draw
#: uncertainty but NOT between-dataset variance; sweeping generator seeds and requiring a
#: win in EVERY draw is what makes a small-magnitude regime claim credible.
DEFAULT_GEN_SEEDS: tuple[int, ...] = (2026, 2027, 2028, 2029, 2030)


def generate_synthetic_waypoints(
    n_travellers: int, *, seed: int = 2026, n_reports: int = 240, n_days: float = 18.0
) -> tuple[WaypointObservation, ...]:
    """Deterministic multi-traveller synthetic waypoints in a fixed 200x200 km box.

    Generalizes the checked large-fixture generator to an arbitrary traveller count by
    spreading home anchors on a square grid. Bursty report times, dwell/local/fast speed
    regimes, and home-drift are preserved so the discretized stream exercises every speed
    category and revisits cells — the structure the fair comparison depends on.
    """

    if n_travellers < 2:
        raise ValueError("need at least 2 travellers")
    rng = np.random.default_rng(seed)
    g = math.ceil(math.sqrt(n_travellers))
    span = 180.0 / max(g - 1, 1)
    anchors = [
        (10.0 + (i % g) * span, 10.0 + (i // g) * span) for i in range(n_travellers)
    ]
    rows: list[WaypointObservation] = []
    for traveller in range(n_travellers):
        times: list[float] = []
        for burst in range(n_reports // 4):
            start = (burst * n_days / (n_reports // 4)) + rng.uniform(0.02, 0.08)
            times.extend(start + np.cumsum(rng.uniform(0.003, 0.035, size=4)))
        times = sorted(times)[:n_reports]
        x, y = anchors[traveller]
        home = (x, y)
        for idx, day in enumerate(times):
            rows.append(
                WaypointObservation(
                    traveller_id=traveller,
                    days=float(day),
                    x_km=float(x),
                    y_km=float(y),
                )
            )
            if idx == len(times) - 1:
                break
            dt = times[idx + 1] - day
            regime = rng.choice(["dwell", "local", "fast"], p=[0.4, 0.4, 0.2])
            if regime == "dwell":
                speed = rng.uniform(0.5, 8.0)
            elif regime == "local":
                speed = rng.uniform(15.0, 120.0)
            else:
                speed = rng.uniform(160.0, 400.0)
            distance = speed * dt
            if rng.uniform() < 0.5:
                direction = math.atan2(home[1] - y, home[0] - x) + rng.uniform(
                    -0.5, 0.5
                )
            else:
                direction = rng.uniform(0, 2 * math.pi)
            x = float(np.clip(x + distance * math.cos(direction), 0.0, 200.0))
            y = float(np.clip(y + distance * math.sin(direction), 0.0, 200.0))
    return tuple(sorted(rows, key=lambda r: (r.traveller_id, r.days)))


def generate_synthetic_sequence(
    n_travellers: int, inference_config, *, seed: int = 2026
) -> ObservationSequence:
    """Discretize deterministic synthetic waypoints into an ObservationSequence."""

    return discretize_observations(
        generate_synthetic_waypoints(n_travellers, seed=seed), inference_config
    )


# Bound the temporary index and gathered-value arrays independently of n_boot.
_BOOTSTRAP_CHUNK_ELEMENTS = 65_536


def _clustered_bootstrap_means(
    diffs: np.ndarray,
    traveller_ids: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    replay: bool = False,
) -> tuple[np.ndarray, int]:
    """Pool steps for each draw without expanding repeated travellers' rows."""
    order = np.argsort(traveller_ids, kind="stable")
    labels = traveller_ids[order]
    starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
    n = len(starts)
    if n < 2:
        raise ValueError("traveller-clustered bootstrap needs >=2 distinct travellers")
    values = diffs[order]
    counts = np.diff(np.r_[starts, len(values)])
    sums = np.add.reduceat(values, starts)
    magnitudes = np.add.reduceat(np.abs(values), starts)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    chunk = max(1, _BOOTSTRAP_CHUNK_ELEMENTS // n)
    # Sampling integer positions in sorted ID order consumes the same random
    # stream as repeated rng.choice(unique_ids, size=n, replace=True).
    for first in range(0, n_boot, chunk):
        batch = means[first : first + chunk]
        picks = rng.choice(n, size=(len(batch), n), replace=True)
        totals = sums[picks].sum(axis=1)
        sizes = counts[picks].sum(axis=1)
        batch[:] = totals / sizes
        # Grouped summation can change the sign at a cancellation. Use a
        # conservative roundoff envelope for both reductions, then reproduce
        # the original within-traveller and pick order only for ambiguous draws.
        scale = magnitudes[picks].sum(axis=1)
        tolerance = (4 * np.finfo(float).eps * sizes) * scale
        ambiguous = (scale > 0) & (np.abs(totals) <= tolerance)
        for index in range(len(batch)) if replay else np.flatnonzero(ambiguous):
            batch[index] = np.concatenate(
                [values[starts[i] : starts[i] + counts[i]] for i in picks[index]]
            ).mean()
    return means, n


def traveller_clustered_bootstrap_stats(
    diffs, traveller_ids, *, n_boot: int = 2000, seed: int = 7
) -> dict[str, float]:
    """Resample travellers with replacement and pool all their paired steps.

    Each sampled traveller contributes its full step count, including when
    cluster lengths differ. The 95% percentile interval and directional tail
    fraction use the same seeded draws. For positive differences favoring B,
    the reported one-sided value is (1 + count(means <= 0)) / (n_boot + 1).
    The correction prevents a zero value with a finite number of draws.
    """
    diffs = np.asarray(diffs)
    travs = np.asarray(traveller_ids)
    if diffs.ndim != 1 or not diffs.size or travs.shape != diffs.shape:
        raise ValueError("diffs and traveller_ids must be nonempty paired 1-D arrays")
    if diffs.dtype.kind not in "iuf" or not np.all(np.isfinite(diffs)):
        raise ValueError("diffs must be finite real numbers")
    if travs.dtype.kind not in "iu" and not (
        travs.dtype.kind == "f"
        and np.all(np.isfinite(travs))
        and np.all(travs == np.trunc(travs))
    ):
        raise ValueError("traveller_ids must be finite integers")
    if (
        not isinstance(n_boot, (int, np.integer))
        or isinstance(n_boot, bool)
        or n_boot < 1
    ):
        raise ValueError("n_boot must be a positive integer")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    n_boot = int(n_boot)
    try:
        with np.errstate(over="raise", invalid="raise"):
            diffs = diffs.astype(float, copy=False)
            means, n = _clustered_bootstrap_means(
                diffs, travs, n_boot=n_boot, seed=int(seed)
            )
            # Even if every draw retains its sign, interpolating a percentile
            # between opposite signs can flip an endpoint across zero. Replay
            # that rare case in the original order to preserve the win flags.
            nonpositive = int(np.count_nonzero(means <= 0))
            if not np.any(means == 0) and any(
                nonpositive - 1 < q * (n_boot - 1) < nonpositive for q in (0.025, 0.975)
            ):
                means, _ = _clustered_bootstrap_means(
                    diffs, travs, n_boot=n_boot, seed=int(seed), replay=True
                )
                # Bind the reported tail to the same final means as both endpoints.
                nonpositive = int(np.count_nonzero(means <= 0))
            low, high = np.percentile(means, [2.5, 97.5])
            observed = float(diffs.mean())
    except FloatingPointError as exc:
        raise ValueError("bootstrap arithmetic exceeded finite float range") from exc
    return {
        "mean": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "one_sided_p": (1 + nonpositive) / (n_boot + 1),
        "n_travellers": n,
    }


def traveller_clustered_bootstrap_ci(
    diffs, traveller_ids, *, n_boot: int = 2000, seed: int = 7
) -> tuple[float, float]:
    """95% percentile CI of the mean paired difference, resampling whole TRAVELLERS
    (clusters) with replacement — the honest unit, since steps within a traveller are
    correlated. Returns (lo, hi). Thin wrapper over
    :func:`traveller_clustered_bootstrap_stats` so the CI and the one-sided p-value are
    read from the identical bootstrap distribution."""

    stats = traveller_clustered_bootstrap_stats(
        diffs, traveller_ids, n_boot=n_boot, seed=seed
    )
    return stats["ci_low"], stats["ci_high"]


def aif_vs_soft_clustered(
    sequence: ObservationSequence,
    *,
    smoothing: float = 0.5,
    holdout_fraction: float = 0.5,
    seed: int = 20260616,
    n_boot: int = 2000,
) -> dict[str, object]:
    """Score aif+boost vs soft+boost on the same holdout steps and interval the paired
    advantage (soft - aif, so positive = AIF better) with a traveller-clustered bootstrap."""

    split = lock_traveller_split(sequence, holdout_fraction=holdout_fraction, seed=seed)
    is_holdout = np.asarray(split["is_holdout"], dtype=bool)
    train = ~is_holdout
    cells = np.asarray(sequence.spatial_states, dtype=int)
    first = np.asarray(sequence.is_first_observation, dtype=bool)
    travellers = np.asarray([r.traveller_id for r in sequence.observations], dtype=int)
    n = int(sequence.num_spatial_states)

    post_obs = soft_emission_posterior(cells, train, n, smoothing)
    soft_steps: list[tuple[int, float]] = []
    soft_loss, _ = _markov_loss(
        cells,
        first,
        travellers,
        is_holdout,
        n,
        smoothing,
        posterior=post_obs,
        return_boost=1.0,
        collect_steps=soft_steps,
    )
    aif = score_pomdp_on_locked_split(
        sequence,
        smoothing=smoothing,
        modalities=("location",),
        online_adapt=True,
        return_boost=1.0,
        holdout_fraction=holdout_fraction,
        seed=seed,
        return_per_step=True,
    )
    aif_steps = aif["per_step_losses"]
    if len(soft_steps) != len(aif_steps):
        raise ValueError("soft and aif holdout step counts differ — cannot pair")
    diffs = [
        s[1] - a[1] for s, a in zip(soft_steps, aif_steps)
    ]  # positive => AIF better
    step_travellers = [a[0] for a in aif_steps]
    lo, hi = traveller_clustered_bootstrap_ci(diffs, step_travellers, n_boot=n_boot)
    return {
        "aif_plus_boost_loss": float(aif["mean_predictive_loss"]),
        "soft_plus_boost_loss": float(soft_loss),
        "mean_advantage_nats": float(np.mean(diffs)),  # soft - aif
        "clustered_ci_low": lo,
        "clustered_ci_high": hi,
        "aif_wins_clustered": bool(lo > 0.0),
        "soft_wins_clustered": bool(hi < 0.0),
        "n_holdout_travellers": len(set(step_travellers)),
    }


def fair_power_regime_map(
    inference_config,
    *,
    traveller_counts: tuple[int, ...] = DEFAULT_TRAVELLER_COUNTS,
    smoothing_levels: tuple[float, ...] = DEFAULT_SMOOTHING_LEVELS,
    holdout_fraction: float = 0.5,
    seed: int = 20260616,
    gen_seeds: tuple[int, ...] = DEFAULT_GEN_SEEDS,
    n_boot: int = 1000,
) -> dict[str, object]:
    """Resample whole travellers within draws and measure variation across draws.

    A robust win requires a positive lower interval limit in every draw.
    The output retains the original clean/noise field names for consumers.
    """
    if not traveller_counts or any(n < 2 for n in traveller_counts):
        raise ValueError("traveller counts must be at least two")
    if not smoothing_levels or any(
        not np.isfinite(s) or s <= 0 for s in smoothing_levels
    ):
        raise ValueError("smoothing levels must be finite and positive")
    traveller_counts = tuple(sorted(set(traveller_counts)))
    smoothing_levels = tuple(sorted(set(smoothing_levels)))
    if not gen_seeds:
        raise ValueError("at least one generator seed is required")
    cells: list[dict[str, object]] = []
    for n_trav in traveller_counts:
        sequences = [
            generate_synthetic_sequence(n_trav, inference_config, seed=gs)
            for gs in gen_seeds
        ]
        for sm in smoothing_levels:
            advs: list[float] = []
            wins: list[bool] = []
            holdout_cluster_counts: list[int] = []
            for seq in sequences:
                res = aif_vs_soft_clustered(
                    seq,
                    smoothing=sm,
                    holdout_fraction=holdout_fraction,
                    seed=seed,
                    n_boot=n_boot,
                )
                advs.append(float(res["mean_advantage_nats"]))
                wins.append(bool(res["aif_wins_clustered"]))
                if "n_holdout_travellers" in res:
                    holdout_cluster_counts.append(int(res["n_holdout_travellers"]))
            arr = np.asarray(advs)
            win_rate = float(np.mean(wins))
            cells.append(
                {
                    "traveller_count": int(n_trav),
                    "smoothing": float(sm),
                    # cluster count is the effective sample size of a clustered
                    # bootstrap; surfacing it lets prose distinguish interval-backed
                    # cells (4+ holdout clusters) from across-draw-only cells.
                    "min_n_holdout_travellers": (
                        min(holdout_cluster_counts) if holdout_cluster_counts else None
                    ),
                    "ci_cluster_count_adequate": bool(
                        holdout_cluster_counts and min(holdout_cluster_counts) >= 4
                    ),
                    "mean_advantage_nats": float(arr.mean()),
                    "advantage_sd_across_seeds": float(arr.std(ddof=0)),
                    "advantage_min_across_seeds": float(arr.min()),
                    "seed_win_rate": win_rate,
                    "seed_robust_win": bool(
                        win_rate == 1.0
                    ),  # clustered-CI-separated in EVERY draw
                    "n_gen_seeds": len(gen_seeds),
                }
            )

    def cell(n_trav, sm):
        return next(
            c for c in cells if c["traveller_count"] == n_trav and c["smoothing"] == sm
        )

    n_small, n_large = traveller_counts[0], traveller_counts[-1]
    sm_clean, sm_noisy = smoothing_levels[0], smoothing_levels[-1]
    small_clean = cell(n_small, sm_clean)
    large_clean = cell(n_large, sm_clean)
    large_noisy = cell(n_large, sm_noisy)

    aif_wins_small = bool(small_clean["seed_robust_win"])
    vanishes_at_scale_clean = not bool(large_clean["seed_robust_win"])
    persists_under_noise_at_scale = bool(large_noisy["seed_robust_win"])
    # the robust noise claim is the GRADIENT, not a single cell clearing zero
    large_by_noise = [
        cell(n_large, sm)["mean_advantage_nats"] for sm in smoothing_levels
    ]
    noise_gradient_monotone = all(
        b >= a - 1e-9 for a, b in itertools.pairwise(large_by_noise)
    )
    noise_restores = (
        vanishes_at_scale_clean
        and persists_under_noise_at_scale
        and noise_gradient_monotone
    )
    any_win = any(bool(c["seed_robust_win"]) for c in cells)
    any_non_win = any(not bool(c["seed_robust_win"]) for c in cells)

    def describe(row):
        return (
            f"{row['traveller_count']} travellers, smoothing {row['smoothing']:g}, "
            f"mean gain {row['mean_advantage_nats']:+.3f} nats, "
            f"across-draw SD {row['advantage_sd_across_seeds']:.3f}, "
            f"positive lower interval in every draw = {row['seed_robust_win']}"
        )

    selected = [small_clean, large_clean, large_noisy]
    endpoints = list(dict.fromkeys(describe(row) for row in selected))
    verdict = (
        f"This regime-bound synthetic comparison uses {len(gen_seeds)} generator draws. "
        + ". ".join(endpoints)
        + ". "
        + f"At the largest count, the gain is nondecreasing with model smoothing = {noise_gradient_monotone}. "
        "Smoothing changes the emission and transition fits together on unchanged observations. "
        "This comparison does not test performance against an oracle."
    )

    return {
        "schema": POWER_ANALYSIS_SCHEMA,
        "sweep_axis": "model_smoothing",
        "observations_perturbed": False,
        "traveller_counts": list(traveller_counts),
        "smoothing_levels": list(smoothing_levels),
        "holdout_fraction": float(holdout_fraction),
        "n_gen_seeds": len(gen_seeds),
        "cells": cells,
        "aif_wins_few_travellers_clean": aif_wins_small,
        "aif_advantage_vanishes_at_scale_clean": vanishes_at_scale_clean,
        "aif_advantage_persists_under_noise_at_scale": persists_under_noise_at_scale,
        "noise_gradient_monotone_at_scale": noise_gradient_monotone,
        "noise_restores_advantage_at_scale": noise_restores,
        "map_is_discriminative": bool(
            any_win and any_non_win
        ),  # non-vacuity: both outcomes present
        "small_clean_advantage_nats": float(small_clean["mean_advantage_nats"]),
        "large_clean_advantage_nats": float(large_clean["mean_advantage_nats"]),
        "large_noisy_advantage_nats": float(large_noisy["mean_advantage_nats"]),
        "large_noisy_advantage_sd": float(large_noisy["advantage_sd_across_seeds"]),
        "uncertainty_note": (
            "the traveller-clustered bootstrap captures within-draw uncertainty; across-seed SD over "
            f"{len(gen_seeds)} generator draws adds the between-draw variance it cannot see. A cell is a "
            "seed-robust win only if its clustered CI separates from zero in EVERY draw."
        ),
        "confound_note": (
            "The grid resolution stays fixed as traveller count varies. The number of observations per "
            "cell changes with the count, so the sweep cannot isolate a traveller-count effect."
        ),
        "verdict": verdict,
        "boundary": "synthetic-only; fair-frontier regime map, not oracle-beating or operational",
    }


def run_and_write_power_analysis(config_path: str | Path, out_path: str | Path) -> Path:
    """Run the 2D fair-power regime map for ``config_path`` and write the artifact."""

    from .config import load_config

    config = load_config(config_path)
    payload = fair_power_regime_map(config.inference)
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output
