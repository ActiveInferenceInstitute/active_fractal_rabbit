"""Small study results bound to the actual observation bytes used in tests."""

import hashlib
from pathlib import Path

from active_fractal_rabbit.types import PipelineResult


def sign_grid(count: int, unanimous: bool) -> dict:
    """A deterministic test grid for the one-sided unanimity calculation."""
    if not count:
        return {"cross_realization_n_draws": 0}
    fraction = 1.0 if unanimous else (count - 1) / count
    return {
        "cross_realization_generator_seeds": list(range(count)),
        "cross_realization_eps_levels": [0.2],
        "cross_realization_n_draws": count,
        "cross_realization_sign_stable_under_noise": unanimous,
        "cross_realization_min_fraction_positive_under_noise": fraction,
        "cross_realization_draw_rows": [
            dict(
                generator_seed=i,
                eps=0.2,
                aif_advantage_over_hard_nats=0.1 if unanimous or i else -0.1,
            )
            for i in range(count)
        ],
        "cross_realization_rows": [
            dict(eps=0.2, n_generator_draws=count, fraction_draws_positive=fraction)
        ],
    }


def external_result(
    path: Path, *, run_id="custom", config_path=Path("external.yaml"), artifacts=None
):
    return PipelineResult(
        run_id,
        config_path,
        path.parent,
        path,
        {},
        None,
        (),
        artifacts or {},
        {
            "fractalrabbit_execution": "external",
            "observation_bundle": {
                "xy_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
            },
        },
    )
