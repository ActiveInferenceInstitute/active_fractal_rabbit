from __future__ import annotations

from pathlib import Path

import pytest

from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.neural_baseline import run_and_write_neural_baseline
from active_fractal_rabbit.observation_sources import resolve_observations_path
from active_fractal_rabbit.poisoning_robustness import (
    run_and_write_poisoning_robustness,
)


def test_explicit_missing_observation_path_fails_loudly(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"

    with pytest.raises(
        FileNotFoundError,
        match="requested neural-baseline observations file does not exist",
    ):
        run_and_write_neural_baseline(
            "configs/default.yaml", tmp_path / "neural.json", observations_path=missing
        )

    with pytest.raises(
        FileNotFoundError,
        match="requested poisoning-robustness observations file does not exist",
    ):
        run_and_write_poisoning_robustness(
            "configs/default.yaml", missing, tmp_path / "poison.json"
        )


def test_configured_fixture_resolution_still_defaults_to_fixture() -> None:
    config = load_config("configs/default.yaml")
    path = resolve_observations_path(config)

    assert path.name == "fractalrabbit_sample_large.csv"
    assert path.is_file()


def test_parsed_identity_distinguishes_reports_from_file_serialization(tmp_path):
    from active_fractal_rabbit.fractalrabbit import (
        file_sha256,
        parse_waypoint_csv,
        waypoint_sha256,
    )

    path = tmp_path / "waypoints.csv"
    path.write_bytes(b"ID,Days,x(km),y(km)\n1,0.1,0,3\n2,0.2,1,2\n")
    first = file_sha256(path)
    identity = waypoint_sha256(parse_waypoint_csv(path))
    path.write_bytes(b"ID,Days,x(km),y(km)\r\n2,0.20,1,2\r\n1,1e-1,-0.0,3.0\r\n")
    assert file_sha256(path) != first
    assert waypoint_sha256(parse_waypoint_csv(path)) == identity
    path.write_bytes(path.read_bytes().replace(b",3.0", b",3.1"))
    assert waypoint_sha256(parse_waypoint_csv(path)) != identity
