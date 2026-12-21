"""Small study results bound to the actual observation bytes used in tests."""

import hashlib
from pathlib import Path

from active_fractal_rabbit.types import PipelineResult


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
