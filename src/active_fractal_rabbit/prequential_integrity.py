"""Predictive surprise from a sequence of reported, already discretized categories.

Both detectors learn from the same damaged history in stored traveller order.
The reference also observes the time, speed and burst fields. Their bins and
the grid are fixed by the input sequence. This is a check of categorical
self-consistency, not an online estimator of those preprocessing boundaries.
"""

from __future__ import annotations

import numpy as np

from .types import ObservationSequence


def reported_prefix_surprise(
    sequence: ObservationSequence, reports: np.ndarray, smoothing: float
) -> np.ndarray:
    """Score each report before it contributes to emission, start or transition counts.

    Empirical continuation is the first control under the uniform-preference
    tie rule. Recompute its transition probabilities from observed prefixes.
    A traveller start resets belief while preserving population counts.
    """
    if not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("smoothing must be finite and positive")
    n_states = int(sequence.num_spatial_states)
    cells = np.asarray(reports)
    first = np.asarray(sequence.is_first_observation, dtype=bool)
    if (
        cells.shape != (len(sequence.observations),)
        or not len(cells)
        or first.shape != cells.shape
        or not first[0]
        or cells.dtype.kind not in "iu"
        or (cells < 0).any()
        or (cells >= n_states).any()
    ):
        raise ValueError(
            "expected a valid reported cell for every row and a marked start"
        )
    fields = (
        cells,
        sequence.time_bins,
        sequence.speed_categories,
        sequence.burst_categories,
    )
    cardinalities = (
        n_states,
        sequence.num_time_bins,
        sequence.num_speed_categories,
        sequence.num_burst_categories,
    )
    emissions = [np.full((n, n_states), float(smoothing)) for n in cardinalities]
    occupancy = np.zeros(n_states)
    transitions = np.full((n_states, n_states), float(smoothing))
    starts = np.full(n_states, float(smoothing))
    losses = np.empty(cells.size)
    posterior = np.full(n_states, 1 / n_states)
    for i, cell in enumerate(cells):
        if first[i]:
            joint = starts / starts.sum()
        else:
            joint = (transitions / transitions.sum(axis=0)) @ posterior
        for n, counts, observations in zip(
            cardinalities, emissions, fields, strict=True
        ):
            joint *= counts[observations[i]] / (occupancy + n * smoothing)
        evidence = float(joint.sum())
        losses[i] = -np.log(max(evidence, 1e-12))
        posterior = (
            joint / evidence if evidence > 0 else np.full(n_states, 1 / n_states)
        )

        # No clean latent cell or future observation is available to this update.
        for counts, observations in zip(emissions, fields, strict=True):
            counts[observations[i], cell] += 1
        occupancy[cell] += 1
        if first[i]:
            starts[cell] += 1
        else:
            transitions[cell, cells[i - 1]] += 1
    return losses
