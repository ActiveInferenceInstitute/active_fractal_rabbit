"""Identify current FractalRabbit producers for the fair comparison."""

from __future__ import annotations

import csv
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path
from uuid import UUID, uuid4

from .artifact_checks import _unique_object
from .config import derived_run, load_config, parameter_rows
from .fractalrabbit import file_sha256, parse_waypoint_csv, waypoint_sha256
from .observation_sources import resolve_observations_path
from .types import ProjectConfig


def required_external_realization_ids(
    external_realization_fractal_dimensions: Sequence[float] | None = None,
) -> tuple[str, ...]:
    dimensions = (
        tuple(external_realization_fractal_dimensions)
        if external_realization_fractal_dimensions is not None
        else (1.21, 1.45, 1.7)
    )
    return ("current_external_realization",) + tuple(
        f"pinned_external_repeat_{idx}" for idx, _ in enumerate(dimensions, start=1)
    )


def repeat_configs(base: ProjectConfig) -> Iterator[tuple[str, ProjectConfig]]:
    dimensions = base.robustness.external_realization_fractal_dimensions
    ids = required_external_realization_ids(dimensions)[1:]
    for index, (name, dimension) in enumerate(zip(ids, dimensions, strict=True), 1):
        params = replace(base.fractalrabbit.params, fractal_dimension=dimension)
        yield (
            name,
            derived_run(
                base,
                f"fractalrabbit_external_{name}",
                seed=base.seed + index,
                fractalrabbit=replace(base.fractalrabbit, params=params),
                inference=replace(
                    base.inference,
                    model=replace(base.inference.model, engine="reference"),
                ),
            ),
        )


@dataclass(frozen=True)
class ExternalGeneration:
    """The invocation ID goes into each producer snapshot before simulation."""

    config_path: Path
    generation_id: str = field(default_factory=lambda: uuid4().hex)

    def expected(self) -> dict[str, ProjectConfig]:
        base = load_config(self.config_path)
        if (
            base.fractalrabbit.execution != "external"
            or not isinstance(self.generation_id, str)
            or UUID(self.generation_id).hex != self.generation_id
        ):
            raise ValueError("expected an external simulator generation")
        return {"current_external_realization": base, **dict(repeat_configs(base))}


def fixture_digests(config: ProjectConfig) -> set[str]:
    """Exclude aliases of the configured, standard and small fixtures."""
    standard = config.project_root / "data/fixtures"
    paths = {
        config.fractalrabbit.fixture_csv,
        standard / "fractalrabbit_sample.csv",
        standard / "fractalrabbit_sample_large.csv",
    }
    return {waypoint_sha256(parse_waypoint_csv(p)) for p in paths if p and p.is_file()}


def _digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular producer artifact: {path.name}")
    return file_sha256(path)


def verified_source(
    generation: ExternalGeneration,
    expected: ProjectConfig,
    path: Path,
    parsed_sha256: str,
    input_sha256: str,
) -> dict[str, object]:
    """Validate a row against its expected run, pinned build and actual inputs."""
    output = expected.output_dir
    receipt = output / "provenance_manifest.json"
    receipt_sha = _digest(receipt)
    if path != resolve_observations_path(expected) or _digest(path) != input_sha256:
        raise ValueError("observations do not match the selected producer")
    producer = json.loads(receipt.read_bytes(), object_pairs_hook=_unique_object)
    bundle = producer["observation_bundle"]
    pin = expected.fractalrabbit.upstream_commit
    if (
        producer["upstream_commit"] != pin
        or producer["upstream_repo"] != expected.fractalrabbit.upstream_repo
        or Path(producer["config_path"]).resolve() != generation.config_path.resolve()
        or producer["source_csv"] != bundle["xy_path"]
        or bundle["xy_sha256"] != input_sha256
        or waypoint_sha256(parse_waypoint_csv(path)) != parsed_sha256
    ):
        raise ValueError("mismatched simulator revision, configuration or reports")
    parameters = output / "parameters.csv"
    snapshot = output / "config_snapshot.json"
    for name, member in (
        ("observations", path),
        ("parameters", parameters),
        ("config_snapshot", snapshot),
    ):
        if (
            Path(producer["artifacts"][name]) != member
            or _digest(member) != producer["artifact_sha256"][name]
        ):
            raise ValueError(f"mismatched producer artifact: {name}")
    # The simulator originals and the scored copies must be independently
    # readable. Equal hashes alone also accept the same file under two names.
    # FractalRabbitRunner publishes both originals under one invocation prefix.
    raw = Path(bundle["xy_path"])
    invocation = raw.name.removeprefix(
        f"{expected.fractalrabbit.output_prefix}-"
    ).removesuffix("XY.csv")
    prefix = f"{expected.fractalrabbit.output_prefix}-{UUID(invocation).hex}"
    if (
        raw.name != f"{prefix}XY.csv"
        or Path(bundle["parameters_path"]).name != f"{prefix}-parameters.csv"
    ):
        raise ValueError("unpaired simulator originals")
    for name, published, digest in (
        ("xy", path, input_sha256),
        ("parameters", parameters, _digest(parameters)),
    ):
        original = Path(bundle[f"{name}_path"])
        if (
            original.parent != output
            or bundle[f"{name}_sha256"] != digest
            or _digest(original) != digest
            or original.samefile(published)
        ):
            raise ValueError(f"mismatched simulator input: {name}")
    cfg = json.loads(snapshot.read_bytes(), object_pairs_hook=_unique_object)
    fr = cfg["fractalrabbit"]
    with parameters.open(newline="", encoding="utf-8") as stream:
        rows = [tuple(row) for row in csv.reader(stream)]
    if (
        cfg.get("study_generation_id") != generation.generation_id
        or cfg["run_id"] != expected.run_id
        or cfg["seed"] != expected.seed
        or Path(cfg["output_dir"]) != output
        or fr["execution"] != "external"
        or fr["upstream_commit"] != pin
        or fr["upstream_repo"] != expected.fractalrabbit.upstream_repo
        or fr["params"] != asdict(expected.fractalrabbit.params)
        or rows != parameter_rows(expected.fractalrabbit.params)
        or _digest(receipt) != receipt_sha
        or _digest(path) != input_sha256
    ):
        raise ValueError("mismatched study generation, run or simulator parameters")
    return {
        "generation_id": generation.generation_id,
        "run_id": expected.run_id,
        "fractal_dimension": expected.fractalrabbit.params.fractal_dimension,
        "upstream_commit": pin,
        "manifest_sha256": receipt_sha,
        "parameters_sha256": bundle["parameters_sha256"],
        "source_sha256": input_sha256,
        "observations_sha256": parsed_sha256,
    }
