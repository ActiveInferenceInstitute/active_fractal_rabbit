"""Re-run the checked reference model with and without its direct cell channel."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import load_config
from ..fractalrabbit import file_sha256
from ..inference import run_fixed_transition_baseline, run_latent_inference
from ..observation_sources import load_observation_sequence, resolve_observations_path
from ..pomdp import build_pomdp

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "default.yaml"


def replay_fixture() -> dict:
    """Keep identical rows, cells and fitted transition counts in both replays."""
    config = load_config(CONFIG)
    if config.fractalrabbit.execution != "fixture":
        raise ValueError("Replay requires the checked synthetic fixture")
    seq = load_observation_sequence(config)
    model = config.inference.model
    travellers: dict[int, list[dict]] = {}
    rows = []
    for i, obs in enumerate(seq.observations):
        row = {
            "index": i,
            "day": obs.days,
            "x": obs.x_km,
            "y": obs.y_km,
            "cell": int(seq.spatial_states[i]),
            "time_bin": int(seq.time_bins[i]),
            "speed_bin": int(seq.speed_categories[i]),
            "burst": int(seq.burst_categories[i]),
        }
        rows.append(row)
        travellers.setdefault(obs.traveller_id, []).append(row)
    modes = {}
    for key in ("withheld", "visible"):
        channels = tuple(
            m for m in model.modalities if key == "visible" or m != "location"
        )
        pomdp = build_pomdp(seq, model.smoothing, model.controls, modalities=channels)
        result = run_latent_inference(pomdp, seq)
        baseline = run_fixed_transition_baseline(pomdp, seq)
        states = result.posterior_states
        modes[key] = {
            "channels": channels,
            "mean_loss": float(result.predictive_loss.mean()),
            "fixed_loss": float(baseline.predictive_loss.mean()),
            "max_posterior_gap": float(
                np.abs(states - baseline.posterior_states).max()
            ),
            "ties": int(np.sum(np.ptp(result.policy_proxy_score, axis=1) == 0)),
            "hits": int(np.sum(np.argmax(states, axis=1) == seq.spatial_states)),
        }
        for i, row in enumerate(rows):
            row[key] = {
                "p": states[i].tolist(),
                "entropy": float(result.posterior_entropy[i]),
                "loss": float(result.predictive_loss[i]),
                "fixed_loss": float(baseline.predictive_loss[i]),
                "policy_tie": bool(np.ptp(result.policy_proxy_score[i]) == 0),
            }
    fixture = resolve_observations_path(config)
    return {
        "scope": "in-sample, same grid in both modes",
        "source": fixture.name,
        "sha256": file_sha256(fixture),
        "side": seq.spatial_bins,
        "bounds_km": seq.spatial_bounds,
        "n": len(rows),
        "modes": modes,
        "travellers": [
            {"id": tid, "reports": reports} for tid, reports in travellers.items()
        ],
    }
