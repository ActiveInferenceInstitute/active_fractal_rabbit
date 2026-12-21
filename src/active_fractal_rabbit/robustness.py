"""Robustness artifacts: variance bands and upstream sensitivity."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median
from uuid import uuid4

from .config import derived_run
from .fractalrabbit import FractalRabbitRunner, file_sha256, waypoint_sha256


def empirical_interval(values: Iterable[float]) -> dict[str, float]:
    sample = sorted(float(value) for value in values)
    if not sample:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "low": float("nan"),
            "high": float("nan"),
        }
    n = len(sample)
    mean = sum(sample) / n
    # ddof=1 SD and quartiles alongside min-max: over ~10 realizations the
    # min-max band is extreme-value-dominated, so reviewers need a
    # location-scale and a rank-based spread summary next to it.
    sd = (sum((v - mean) ** 2 for v in sample) / (n - 1)) ** 0.5 if n > 1 else 0.0

    def _quantile(q: float) -> float:
        if n == 1:
            return sample[0]
        pos = q * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        return sample[lo] * (1.0 - frac) + sample[hi] * frac

    return {
        "n": n,
        "mean": mean,
        "median": float(median(sample)),
        "sd": sd,
        "q25": _quantile(0.25),
        "q75": _quantile(0.75),
        "low": sample[0],
        "high": sample[-1],
    }


def summarize_variance_bands(rows: list[dict[str, float]]) -> dict[str, object]:
    keys = sorted({key for row in rows for key in row})
    return {
        "schema": "active-fractal-rabbit-variance-bands-v1",
        "n_realizations": len(rows),
        "realizations": rows,
        "metrics": {
            key: empirical_interval(row[key] for row in rows if key in row)
            for key in keys
        },
        "caveat": (
            "Empirical bands summarize repeated synthetic-generator realizations. "
            "They calibrate single-draw robustness, not real-world population uncertainty."
        ),
    }


def candidate_commits_from_repo(
    repo: Path, current_commit: str, limit: int
) -> list[str]:
    completed = subprocess.run(
        [
            "git",
            "rev-list",
            "--first-parent",
            "--max-count",
            str(limit + 1),
            current_commit,
        ],
        cwd=repo,
        env=FractalRabbitRunner._git_environment(),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        return []
    commits = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return [commit for commit in commits if commit != current_commit][:limit]


def run_and_write_upstream_sensitivity(
    out_path,
    *,
    current_commit: str,
    candidate_limit: int,
    candidate_provider: Callable[[int], list[str]] | None = None,
    runner: Callable[[str], dict[str, float] | None] | None = None,
):
    """Try prior upstream commits and write success or honest blocked status."""

    provider = candidate_provider or (lambda limit: [])
    # The v1 attempted_commits field contains the entire proposed list,
    # including candidates after the first success. Only runner calls are trials.
    candidates = provider(candidate_limit)
    executed: list[str] = []
    selected = None
    metrics = None
    attempt_errors: dict[str, str] = {}
    for sha in candidates:
        if runner is None:
            break
        executed.append(sha)
        try:
            result = runner(sha)
        except Exception as exc:
            attempt_errors[sha] = str(exc)
            continue
        if result is not None:
            selected = sha
            metrics = result
            break
        attempt_errors[sha] = "candidate did not produce comparison metrics"
    payload = {
        "schema": "active-fractal-rabbit-upstream-sensitivity-v1",
        "current_commit": current_commit,
        "attempted_commits": candidates,
        "executed_commits": executed,
        "selected_commit": selected,
        "status": "completed" if selected else "blocked",
        "metrics": metrics or {},
        "attempt_errors": attempt_errors,
        "caveat": (
            "A second FractalRabbit revision is compared only when it builds under the current JDK/Maven "
            "toolchain. The candidate list can include untested revisions. A blocked result "
            "means no comparable metrics were obtained."
        ),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out


def make_upstream_candidate_runner(config_path, current_metrics_path):
    """Return a runner that builds prior commits and compares them to the current run."""

    from .config import load_config

    base = load_config(config_path)
    current_metrics = _read_json(Path(current_metrics_path))

    def run_candidate(sha: str) -> dict[str, float]:
        from .pipeline import run_pipeline

        sha12 = sha[:12]
        run_id = f"upstream_sensitivity_{sha12}"
        candidate_fractalrabbit = replace(
            base.fractalrabbit,
            upstream_commit=sha,
            output_prefix=run_id,
        )
        candidate_config = derived_run(
            base, run_id, fractalrabbit=candidate_fractalrabbit
        )
        result = run_pipeline(candidate_config, config_path)
        return compare_upstream_metrics(current_metrics, result.metrics)

    return run_candidate


def compare_upstream_metrics(
    current_metrics: dict[str, object], candidate_metrics: dict[str, object]
) -> dict[str, float]:
    """Numeric deltas used by the upstream-sensitivity artifact."""

    return {
        "predictive_loss_abs_delta": _abs_delta(
            current_metrics, candidate_metrics, "mean_predictive_loss"
        ),
        "posterior_entropy_abs_delta": _abs_delta(
            current_metrics, candidate_metrics, "mean_posterior_entropy"
        ),
        "reference_recovery_mass_abs_delta": _abs_delta(
            current_metrics,
            candidate_metrics,
            "state_recovery_reference_mean_mass_on_true_cell",
        ),
        "latent_state_count_abs_delta": _abs_delta(
            current_metrics, candidate_metrics, "n_latent_states"
        ),
    }


@dataclass
class VarianceGeneration:
    """Current producer handoff, never reconstructed by scanning a run directory."""

    execution: str
    n_realizations: int
    generation_id: str = field(default_factory=lambda: uuid4().hex, init=False)
    sources: dict[str, tuple[Path, str]] = field(default_factory=dict, init=False)
    observations_sha256: dict[str, str] = field(default_factory=dict, init=False)


def write_variance_bands(
    out_path,
    rows: list[dict[str, float]],
    *,
    generation: VarianceGeneration | None = None,
):
    payload = summarize_variance_bands(rows)
    if generation is not None:
        payload["generation_id"] = generation.generation_id
        payload["execution"] = generation.execution
        payload["observation_sources"] = {
            name: {
                "path": str(path),
                "sha256": digest,
                "observations_sha256": generation.observations_sha256[name],
            }
            for name, (path, digest) in generation.sources.items()
        }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out


def run_and_write_variance_bands(
    config_path,
    out_path,
    *,
    n_realizations: int,
    generation: VarianceGeneration | None = None,
):
    """Run repeated synthetic realizations and summarize key verdict metrics.

    The repeated runs use the same simulator/configuration but force the model
    engine to ``reference`` to keep this robustness pass focused on generator
    variance rather than pymdp runtime.
    """

    from .anomaly import run_anomaly_detection
    from .anticipatory import run_anticipatory_analysis
    from .config import load_config
    from .fractalrabbit import parse_waypoint_csv
    from .frontier import recoverability_frontier
    from .mission_collection import run_mission_collection
    from .observations import discretize_observations
    from .pipeline import run_pipeline
    from .pomdp import build_pomdp
    from .structure_recovery import run_structure_recovery

    base = load_config(config_path)
    if type(n_realizations) is not int or n_realizations < 1:
        raise ValueError("n_realizations must be a positive integer")
    if generation is not None and (
        generation.execution != base.fractalrabbit.execution
        or generation.n_realizations != n_realizations
        or generation.sources
        or generation.observations_sha256
    ):
        raise ValueError(
            "variance generation must be fresh and match the selected lane and count"
        )
    rows: list[dict[str, float]] = []
    for index in range(n_realizations):
        run_id = f"variance_realization_{index + 1}"
        model = replace(base.inference.model, engine="reference")
        inference = replace(base.inference, model=model)
        cfg = derived_run(base, run_id, inference=inference)
        result = run_pipeline(cfg, config_path)
        if generation is not None:
            source = result.observations_path
            digest = result.metadata["observation_bundle"]["xy_sha256"]
            if (
                result.run_id != run_id
                or result.metadata["fractalrabbit_execution"] != generation.execution
                or source.is_symlink()
                or file_sha256(source) != digest
            ):
                raise ValueError(
                    f"variance result does not match the current run: {run_id}"
                )
        sequence = discretize_observations(
            parse_waypoint_csv(result.observations_path), cfg.inference
        )
        if generation is not None:
            if source.is_symlink() or file_sha256(source) != digest:
                raise ValueError(f"variance observations changed during read: {run_id}")
            generation.sources[run_id] = source, digest
            generation.observations_sha256[run_id] = waypoint_sha256(
                sequence.observations
            )
        pomdp = build_pomdp(sequence, cfg.inference.smoothing)
        anticipatory = run_anticipatory_analysis(
            sequence,
            pomdp,
            smoothing=cfg.inference.smoothing,
            gap_fraction=0.5,
            seed=cfg.seed + index,
        )
        frontier = {
            row["modalities"]: row
            for row in recoverability_frontier(
                sequence, smoothing=cfg.inference.smoothing
            )
        }
        structure = run_structure_recovery(sequence, smoothing=cfg.inference.smoothing)
        anomaly = run_anomaly_detection(
            sequence, smoothing=cfg.inference.smoothing, seed=index, mode="random"
        )
        mission_cells = set(range(min(2, sequence.num_spatial_states)))
        mission = run_mission_collection(
            sequence,
            smoothing=cfg.inference.smoothing,
            mission_cells=mission_cells,
            resolved_dynamics=True,
        )
        rows.append(
            {
                "gap_filling_skill": anticipatory.scrp_skill_gap,
                "blind_limit_skill": anticipatory.blind_persistence_skill_scrp,
                "frontier_no_location_mass": float(
                    frontier["no_location"]["mean_mass_on_true_cell"]
                ),
                "structure_deep_latent_tv": structure.deep_latent_tv,
                "anomaly_random_auc": anomaly.vfe_auc,
                "mission_efe_minus_pragmatic": mission.efe_recovery
                - mission.pragmatic_recovery,
            }
        )
    return write_variance_bands(out_path, rows, generation=generation)


def _abs_delta(left: dict[str, object], right: dict[str, object], key: str) -> float:
    return abs(float(right[key]) - float(left[key]))


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))
