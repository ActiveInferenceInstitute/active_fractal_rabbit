"""Small study results bound to the actual observation bytes used in tests."""

import hashlib
from pathlib import Path
from statistics import stdev

from active_fractal_rabbit.types import PipelineResult


def sign_grid(count: int, unanimous: bool) -> dict:
    """A deterministic test grid for the one-sided unanimity calculation."""
    if not count:
        return {"cross_realization_n_draws": 0}
    fraction = 1.0 if unanimous else (count - 1) / count
    values = [0.1 if unanimous or i else -0.1 for i in range(count)]
    spread = stdev(values) if count > 1 else 0.0
    return {
        "cross_realization_max_between_draw_sd": spread,
        "cross_realization_advantage_monotone_mean": True,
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
            dict(
                eps=0.2,
                n_generator_draws=count,
                fraction_draws_positive=fraction,
                mean_advantage_nats=sum(values) / count,
                between_draw_sd_nats=spread,
                between_draw_min_nats=min(values),
                between_draw_max_nats=max(values),
            )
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


def fair_inputs(root: Path, *, change: str = ""):
    """Typed synthetic control files for the fair-ladder reader, never a simulator run."""
    from dataclasses import asdict, replace
    from uuid import uuid4
    import json
    from active_fractal_rabbit.external_realizations import ExternalGeneration
    from active_fractal_rabbit.fractalrabbit import file_sha256, write_parameter_csv

    generation = ExternalGeneration(root / "configs/fractalrabbit_external.yaml")
    baseline = (
        (root / "data/fixtures/fractalrabbit_sample_large.csv").read_text().splitlines()
    )
    paths = {}
    for index, (name, cfg) in enumerate(generation.expected().items()):
        run = cfg.output_dir
        run.mkdir(parents=True)
        prefix = f"{cfg.fractalrabbit.output_prefix}-{uuid4().hex}"
        raw = run / f"{prefix}XY.csv"
        obs = run / "observations.csv"
        paths[name] = obs
        # Shift timestamps uniformly within each test draw. The loss ordering
        # is unchanged while the actual parsed inputs have distinct identities.
        lines = [baseline[0]]
        for line in baseline[1:]:
            ident, days, x, y = line.split(",")
            lines.append(f"{ident},{float(days) + (index + 1) / 1000:.6f},{x},{y}")
        text = "\n".join(lines) + "\n"
        if index == 1:
            if change == "fixture":
                text = "\r\n".join(baseline) + "\r\n"
            elif change in ("same", "crlf"):
                text = next(iter(paths.values())).read_text()
                if change == "crlf":
                    text = text.replace("\n", "\r\n")
        obs.write_bytes(text.encode())
        raw.write_bytes(obs.read_bytes())
        fr = cfg.fractalrabbit
        params = fr.params
        if index == 1 and change == "parameters":
            params = replace(params, fractal_dimension=1.99)
        original = write_parameter_csv(params, run / f"{prefix}-parameters.csv")
        parameters = run / "parameters.csv"
        parameters.write_bytes(original.read_bytes())
        metrics = run / "metrics.json"
        metrics.write_text("{}")
        snapshot = run / "config_snapshot.json"
        config = asdict(replace(cfg, study_generation_id=generation.generation_id))
        if index == 1 and change == "dimension":
            config["fractalrabbit"]["params"]["fractal_dimension"] = 1.99
        if index == 1 and change == "generation":
            config["study_generation_id"] = "stale"
        snapshot.write_text(json.dumps(config, default=str))
        artifacts = dict(
            observations=obs,
            metrics=metrics,
            parameters=parameters,
            config_snapshot=snapshot,
        )
        revision = "0" * 40 if index == 1 and change == "pin" else fr.upstream_commit
        manifest = {
            "run_id": "wrong" if index == 1 and change == "name" else cfg.run_id,
            "execution": "external",
            "upstream_repo": fr.upstream_repo,
            "upstream_commit": revision,
            "configured_upstream_commit": fr.upstream_commit,
            "config_path": str(generation.config_path),
            "source_csv": str(raw),
            "observation_bundle": {
                "xy_path": str(raw),
                "xy_sha256": file_sha256(raw),
                "parameters_path": str(original),
                "parameters_sha256": file_sha256(original),
                "build": {
                    "requested_revision": fr.upstream_commit,
                    "commit": revision,
                    "upstream_repo": fr.upstream_repo,
                },
            },
            "artifacts": {k: str(path) for k, path in artifacts.items()},
            "artifact_sha256": {k: file_sha256(path) for k, path in artifacts.items()},
        }
        (run / "provenance_manifest.json").write_text(json.dumps(manifest))
        if index == 1 and change == "bytes":
            raw.write_text(raw.read_text() + "\n")
    return generation, paths
