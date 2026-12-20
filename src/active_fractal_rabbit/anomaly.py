"""Score synthetic cell replacements by predictive surprise.

The reference fits the complete clean stream. Report the frequency of targets
absent from that stream alongside ROC AUC. This differs from online novelty,
which marks the first occurrence in the altered stream.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from .inference import run_latent_inference
from .pomdp import build_pomdp
from .types import ObservationSequence


def inject_routine_breaks(
    sequence: ObservationSequence, fraction: float, seed: int, mode: str = "rare"
) -> tuple[np.ndarray, np.ndarray]:
    """Inject routine-breaks at a fraction of non-first steps.

    Rare selects the least occupied grid cell, including empty cells. Random
    draws a different cell uniformly. Labels mark selected reports even if the
    rare target already equals the original cell.
    """

    cells = np.asarray(sequence.spatial_states, dtype=int)
    first = np.asarray(sequence.is_first_observation, dtype=bool)
    n_states = sequence.num_spatial_states
    non_first = np.where(~first)[0]
    rng = np.random.default_rng(seed)
    count = (
        max(3, int(fraction * len(non_first)))
        if fraction < 1
        else max(3, len(non_first) // 12)
    )
    anomaly_steps = rng.choice(non_first, count, replace=False)
    anomalous = cells.copy()
    if mode == "rare":
        rare_cell = int(np.argmin(np.bincount(cells, minlength=n_states)))
        anomalous[anomaly_steps] = rare_cell
    elif mode == "random":
        for step in anomaly_steps:
            choices = [c for c in range(n_states) if c != cells[step]]
            anomalous[step] = int(rng.choice(choices))
    else:
        raise ValueError(f"unknown anomaly mode: {mode}")
    labels = np.zeros(len(cells), dtype=bool)
    labels[anomaly_steps] = True
    return anomalous, labels


def novelty_baseline(cells: np.ndarray, first: np.ndarray) -> np.ndarray:
    """First-occurrence novelty: 1.0 the first time a cell is seen, else 0.0."""

    cells = np.asarray(cells, dtype=int)
    seen: set[int] = set()
    novelty = np.zeros(len(cells), dtype=float)
    for step in range(len(cells)):
        novelty[step] = 0.0 if int(cells[step]) in seen else 1.0
        seen.add(int(cells[step]))
    return novelty


def detection_auc(score: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    """Return Mann-Whitney AUC for binary labels, giving ties half credit."""

    s = np.asarray(score)[mask]
    y = np.asarray(labels)[mask]
    if y.dtype != np.bool_:
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("scored labels must be binary")
        # Integer arrays would select rank positions instead of class members.
        y = y.astype(bool)
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty_like(sorted_scores, dtype=float)
    start = 0
    while start < sorted_scores.size:
        stop = start + 1
        while stop < sorted_scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        # Ranks are one-based; tied observations receive the average rank.
        ranks[start:stop] = 0.5 * ((start + 1) + stop)
        start = stop
    original_ranks = np.empty_like(ranks)
    original_ranks[order] = ranks
    u_statistic = float(np.sum(original_ranks[y]) - n_pos * (n_pos + 1) / 2)
    return u_statistic / (n_pos * n_neg)


@dataclass(frozen=True)
class AnomalyResult:
    n_anomalies: int
    n_scored: int
    vfe_auc: float
    novelty_auc: float
    mean_surprise_anomaly: float
    mean_surprise_normal: float
    n_changed: int
    n_unvisited: int


def run_anomaly_detection(
    sequence: ObservationSequence,
    *,
    smoothing: float,
    fraction: float = 1 / 12,
    seed: int = 0,
    mode: str = "rare",
) -> AnomalyResult:
    """Fit the clean stream and score labelled non-initial reports by ROC AUC."""

    first = np.asarray(sequence.is_first_observation, dtype=bool)
    clean_model = build_pomdp(sequence, smoothing)  # fit on the clean routine
    anomalous_cells, labels = inject_routine_breaks(sequence, fraction, seed, mode)
    anomalous_sequence = dataclasses.replace(sequence, spatial_states=anomalous_cells)
    surprise = np.asarray(
        run_latent_inference(clean_model, anomalous_sequence).predictive_loss
    )
    novelty = novelty_baseline(anomalous_cells, first)
    mask = ~first
    clean = np.asarray(sequence.spatial_states, dtype=int)
    occupancy = np.bincount(clean, minlength=sequence.num_spatial_states)
    targets = anomalous_cells[labels]
    return AnomalyResult(
        n_anomalies=int(labels.sum()),
        n_scored=int(mask.sum()),
        vfe_auc=detection_auc(surprise, labels, mask),
        novelty_auc=detection_auc(novelty, labels, mask),
        mean_surprise_anomaly=float(surprise[labels & mask].mean()),
        mean_surprise_normal=float(surprise[(~labels) & mask].mean()),
        n_changed=int(np.count_nonzero(targets != clean[labels])),
        n_unvisited=int(np.count_nonzero(occupancy[targets] == 0)),
    )


ANOMALY_SCHEMA = "active-fractal-rabbit-anomaly-v1"


def run_and_write_anomaly(config_path, observations_path, out_path, *, seed: int = 0):
    import json
    from pathlib import Path

    from .config import load_config
    from .fractalrabbit import parse_waypoint_csv
    from .observations import discretize_observations

    config = load_config(config_path)
    obs = Path(observations_path)
    if obs.exists():
        source = str(observations_path)
    else:
        assert config.fractalrabbit.fixture_csv is not None
        obs = Path(config.fractalrabbit.fixture_csv)
        source = f"fixture:{obs.name}"
    sequence = discretize_observations(parse_waypoint_csv(obs), config.inference)
    rare = run_anomaly_detection(
        sequence, smoothing=config.inference.smoothing, seed=seed, mode="rare"
    )
    rand = run_anomaly_detection(
        sequence, smoothing=config.inference.smoothing, seed=seed, mode="random"
    )
    fixture = config.fractalrabbit.fixture_csv
    payload = {
        "schema": ANOMALY_SCHEMA,
        "source": source,
        "source_label": "the fixture"
        if fixture and obs.resolve() == Path(fixture).resolve()
        else "the supplied simulation",
        "seed": seed,
        "n_anomalies": rare.n_anomalies,
        "n_scored": rare.n_scored,
        "n_cells": sequence.num_spatial_states,
        "n_unvisited_cells": sequence.num_spatial_states
        - len(np.unique(sequence.spatial_states)),
        "replacement_support": {
            name: {
                "n_labelled": result.n_anomalies,
                "n_changed": result.n_changed,
                "n_unvisited": result.n_unvisited,
            }
            for name, result in (("rare", rare), ("random", rand))
        },
        "vfe_auc": rare.vfe_auc,
        "vfe_auc_rare": rare.vfe_auc,
        "vfe_auc_random": rand.vfe_auc,
        "novelty_auc": rare.novelty_auc,
        "mean_surprise_anomaly": rare.mean_surprise_anomaly,
        "mean_surprise_normal": rare.mean_surprise_normal,
        "caveat": (
            "Synthetic routine breaks. The reference fits all clean reports and scores negative "
            "log predictive probability after replacing only cells. Each n_unvisited counts labelled "
            "reports whose target cell never occurred in the clean stream. Rare targets can be "
            "empty or unchanged. Novelty marks first occurrences on the rare stream only. "
            "The AUCs describe these replacements and do not establish empirical detection."
        ),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out
