"""A two-scale hidden Markov predictor for the locked synthetic benchmark.

Filter a joint law over the previous coarse region and current fine cell.
Only observations enter the recursion. See docs/methods/region-memory.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isqrt

import numpy as np

from .sota_program import (
    PartialObservabilityDataset,
    PredictContext,
    inner_validation_dataset,
    score_candidate,
    seed_belief_from_observation,
)


def cell_regions(n_states: int) -> np.ndarray:
    """Map row-major square-grid cell IDs to quadrants. Odd sides use a larger lower half."""
    side = isqrt(n_states)
    if side < 2 or side * side != n_states:
        raise ValueError("region memory requires a square grid at least 2 by 2")
    cells = np.arange(n_states)
    return (cells % side * 2 // side) + 2 * ((cells // side) * 2 // side)


def _triple_counts(data: PartialObservabilityDataset, train: np.ndarray) -> np.ndarray:
    """Count triples entirely inside a retained trajectory, never across a gap."""
    n = data.n_states
    regions = cell_regions(n)
    counts = np.zeros((4, n, n))
    same = (data.travellers[1:] == data.travellers[:-1]) & ~data.is_first[1:]
    linked = same & train[:-1] & train[1:]
    start = np.flatnonzero(linked[:-1] & linked[1:])
    z = data.latent
    np.add.at(counts, (regions[z[start]], z[start + 2], z[start + 1]), 1)
    return counts


@dataclass
class RegionMemoryCandidate:
    """Filter the previous region without replacing it by a point estimate.

    The cache stores one continuation. Reordered or truncated prefixes are
    replayed from scratch, so no traveller depends on a previous invocation.
    """

    transition: np.ndarray
    emission: np.ndarray
    kernel: np.ndarray
    name: str = field(default="region_memory", init=False)
    _cache: tuple[int, np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False
    )
    _membership: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self._membership = np.eye(4)[cell_regions(len(self.transition))]

    def _start(self, obs: int) -> np.ndarray:
        prior = seed_belief_from_observation(self.emission, obs)
        return ((self.transition * prior) @ self._membership).T

    def _advance(self, law: np.ndarray, obs: int) -> np.ndarray:
        posterior = law * self.emission[obs]
        posterior /= posterior.sum()
        # columns index the current cell j, rows the next cell k. Group
        # columns by region(j) to keep that region in the next state.
        pair = np.einsum("rkj,rj->kj", self.kernel, posterior)
        return (pair @ self._membership).T

    def predict(self, context: PredictContext) -> np.ndarray:
        past = context.past_observations
        if len(past) == 0:
            raise ValueError("at least one past report is required")
        cache = self._cache
        if (
            cache is not None
            and context.traveller_id == cache[0]
            and np.array_equal(past[:-1], cache[1])
        ):
            law = self._advance(cache[2], int(past[-1]))
        else:
            law = self._start(int(past[0]))
            for obs in past[1:]:
                law = self._advance(law, int(obs))
        self._cache = (context.traveller_id, past.copy(), law)
        return law.sum(axis=0)


def _candidate(
    data: PartialObservabilityDataset, counts: np.ndarray, strength: float
) -> RegionMemoryCandidate:
    kernel = counts + strength * data.transition[None, :, :]
    kernel /= kernel.sum(axis=1, keepdims=True)
    return RegionMemoryCandidate(data.transition, data.emission, kernel)


@dataclass(frozen=True)
class RegionFit:
    candidate: RegionMemoryCandidate
    strength: float
    validation_losses: tuple[tuple[float, float], ...]
    inner_validation_ids: tuple[int, ...]
    training_triples: int


def fit_region_memory(
    dataset: PartialObservabilityDataset,
    *,
    strengths: tuple[float, ...] = (512.0, 64.0, 8.0, 1.0),
) -> RegionFit:
    """Select shrinkage on inner training travellers, then refit on all training rows."""
    if not strengths or any(not np.isfinite(s) or s <= 0 for s in strengths):
        raise ValueError("strengths must be finite and positive")
    outer_train = ~dataset.is_holdout
    inner = inner_validation_dataset(dataset)
    counts = _triple_counts(inner, outer_train & ~inner.is_holdout)
    losses = tuple(
        (s, score_candidate(inner, _candidate(inner, counts, s)).pooled_mean_loss)
        for s in strengths
    )
    best = min(value for _, value in losses)
    strength = next(s for s, value in losses if value <= best + 1e-12)
    counts = _triple_counts(dataset, outer_train)
    return RegionFit(
        _candidate(dataset, counts, strength),
        strength,
        losses,
        tuple(inner.split["inner_validation_travellers"]),
        int(counts.sum()),
    )
