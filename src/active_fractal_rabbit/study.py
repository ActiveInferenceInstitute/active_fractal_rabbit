"""Plan and execute the synthetic fixture and optional simulator study."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

from .study_execution import Stage, StudyBlocked, display_path, execute, file_record
from .active_sensing import run_and_write_active_sensing
from .aif_deepening import run_and_write_aif_deepening_candidates
from .adaptive_aif_ablation import (
    run_and_write_adaptive_aif_ablation,
)
from .anomaly import run_and_write_anomaly
from .anticipatory import run_and_write_anticipatory
from .claim_audit import write_claim_audit
from .claim_ledger import verify_claim_ledger_artifacts
from .challenge_pack import build_open_challenge_pack
from .circadian_phase import run_and_write_circadian_phase
from .frontier import run_and_write_frontier
from .forward_gates import run_and_write_forward_gates
from .fractal_dimension import (
    run_and_write_fractal_dimension_sweep,
)
from .hardened_anomaly import run_and_write_hardened_anomaly
from .model_gates import run_and_write_model_gates
from .model_spec import run_and_write_model_conformance
from .mission_collection import run_and_write_mission_collection
from .privacy_frontier import run_and_write_privacy_frontier
from .privacy_utility_frontier import (
    run_and_write_privacy_utility_frontier,
)
from .privacy_utility_repeats import (
    run_and_write_privacy_utility_repeats,
)
from .partial_observability import (
    run_and_write_partial_observability,
)
from .pymdp_benchmark import write_pymdp_benchmark_matrix
from .return_structure import run_and_write_return_structure
from .aif_regime_search import run_and_write_aif_regime_search
from .aif_sweep import run_and_write_aif_sweep
from .fair_inference import (
    required_external_realization_ids,
    run_and_write_fair_inference,
    write_fair_external_realizations,
)
from .power_analysis import run_and_write_power_analysis
from .multiplicity_ledger import run_and_write_multiplicity_ledger
from .confound_taxonomy import run_and_write_confound_taxonomy
from .regime_mechanism_synthesis import (
    run_and_write_regime_mechanism_synthesis,
)
from .regime_switch_phase_diagnostic import (
    run_and_write_regime_switch_phase_diagnostic,
)
from .model_comparison import run_and_write_model_comparison
from .sota_benchmark import run_and_write_sota_benchmark
from .sota_program_harness import (
    run_and_write as run_and_write_sota_program,
)
from .structure_recovery import run_and_write_structure_recovery
from .synthetic_task_utility_privacy import (
    run_and_write_synthetic_task_utility_privacy,
)
from .fractalrabbit import FractalRabbitRunner, file_sha256
from .config import derived_run, load_config
from .eval_contract import run_contract
from .manuscript_variables import write_variables
from .negative_controls import run_negative_controls
from .pipeline import run_pipeline, run_pipeline_from_path
from .preflight import external_lane_status, print_preflight
from .release import (
    REQUIRED_ANALYSIS_PATHS,
)
from .robustness import (
    VarianceGeneration,
    candidate_commits_from_repo,
    make_upstream_candidate_runner,
    run_and_write_upstream_sensitivity,
    run_and_write_variance_bands,
)
from .sparsity import run_sparsity_analysis
from .sweeps import run_replicated_sensitivity
from .types import PipelineResult, ProjectConfig
from .variable_provenance import verify_token_provenance
from .visual_claim_audit import write_visual_claim_audit


ROOT = Path(__file__).resolve().parents[2]


# Delay the matplotlib imports until an actual stage runs. A plan must not
# trigger font discovery, create caches, or require a graphical backend.
def generate_figures(*args):
    from .figures import generate_figures as generate

    return generate(*args)


def render_cover_art(root: Path) -> Path:
    from .cover_art import render_cover_art as render

    return render(root)


def write_visual_quality_audit(root: Path) -> Path:
    from .visual_quality import write_visual_quality_audit as audit

    return audit(root)


def run_and_write_spatial_resolution_frontier(*args):
    from .spatial_resolution_frontier import (
        run_and_write_spatial_resolution_frontier as run,
    )

    return run(*args)


def run_and_write_larger_sample_confirmation(*args):
    from .spatial_resolution_frontier import (
        run_and_write_larger_sample_confirmation as run,
    )

    return run(*args)


def _external_unavailable_exit_code(
    lane: str, *, stop_on_external_unavailable: bool
) -> int | None:
    if lane == "external":
        return 2
    if lane == "both" and stop_on_external_unavailable:
        return 2
    return None


def _external_observations_path(external_result: PipelineResult | None) -> Path:
    """Use the configured fixture only when no simulator draw completed."""
    if external_result is not None:
        path = external_result.observations_path
        metadata = external_result.metadata
        bundle = metadata.get("observation_bundle")
        if (
            metadata.get("fractalrabbit_execution") != "external"
            or not isinstance(bundle, dict)
            or path.is_symlink()
            or not path.is_file()
            or bundle.get("xy_sha256") != file_sha256(path)
        ):
            raise ValueError(f"Missing or mismatched external observations: {path}")
        return path
    missing = (
        ROOT
        / "output"
        / "runs"
        / "external_not_completed_this_run"
        / "observations.csv"
    )
    if missing.exists():
        raise ValueError(
            f"Refusing historical observations at the no-run marker: {missing}"
        )
    return missing


def _fixture_observations_path(config_path: Path) -> Path:
    fixture_csv = load_config(config_path).fractalrabbit.fixture_csv
    if fixture_csv is None:
        raise SystemExit(
            f"fixture config {config_path} does not define fractalrabbit.fixture_csv"
        )
    path = Path(fixture_csv)
    return path if path.is_absolute() else ROOT / path


def _check_eval_contract() -> dict[str, object]:
    report = run_contract(ROOT / "docs" / "manuscript")
    if not report.passed:
        violations = [f"{item.guard}: {item.sentence}" for item in report.violations]
        raise RuntimeError("evaluation contract failed: " + "; ".join(violations))
    return {"passed": True}


def _repeat_configs(base: ProjectConfig) -> Iterator[tuple[str, ProjectConfig]]:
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


def _run_external_realization_repeats(
    external_config: ProjectConfig,
    external_config_path: Path,
    only: str | None = None,
    completed: dict[str, PipelineResult] | None = None,
) -> dict[str, Path]:
    """Use the observations returned by each producer, including custom collections."""
    paths = {}
    for name, config in _repeat_configs(external_config):
        if only is not None and name != only:
            continue
        result = run_pipeline(config, external_config_path)
        paths[name] = _external_observations_path(result)
        if completed is not None:
            completed[name] = result
    return paths


class Study:
    """One serial plan. Only completed stages populate downstream inputs."""

    def __init__(
        self,
        lane: str,
        *,
        fixture_config: str = "configs/default.yaml",
        sweep_config: str = "configs/sweep.yaml",
        external_config: str = "configs/fractalrabbit_external.yaml",
    ):
        if lane not in {"both", "external", "fixture"}:
            raise ValueError(f"Unknown study lane: {lane}")
        self.lane = lane
        self.fixture = ROOT / fixture_config
        self.sweep = ROOT / sweep_config
        self.external = ROOT / external_config
        self.runs = ROOT / "output/runs"
        self.inputs = {}
        self.external_config = self._input(self.external, "external")
        self.external_result: PipelineResult | None = None
        self.variance_generation: VarianceGeneration | None = None
        self.fixture_result: PipelineResult
        self.realizations: dict[str, PipelineResult] = {}
        if lane != "external":
            self.fixture_config = self._input(self.fixture, "fixture")
            self._input(self.sweep, "fixture")
            self.variants = sorted((ROOT / "configs/fixtures").glob("*.yaml"))
            for path in self.variants:
                self._input(path, "fixture")
            if lane == "both" and (
                self.fixture_config.robustness.external_realization_fractal_dimensions
                != self.external_config.robustness.external_realization_fractal_dimensions
            ):
                raise ValueError(
                    "Fixture and external configs must agree on "
                    "robustness.external_realization_fractal_dimensions"
                )
        self.stages = tuple(self._stages())

    def _input(self, path: Path, expected: str) -> ProjectConfig:
        config = load_config(path)
        if config.fractalrabbit.execution != expected:
            raise ValueError(f"{path}: expected fractalrabbit.execution={expected}")
        self.inputs[display_path(path, ROOT)] = file_record(path, ROOT)
        fixture = config.fractalrabbit.fixture_csv
        if expected == "fixture" and fixture is not None:
            if not fixture.is_file():
                raise FileNotFoundError(f"Configured fixture does not exist: {fixture}")
            self.inputs[display_path(fixture, ROOT)] = file_record(fixture, ROOT)
        return config

    def plan(self) -> dict[str, object]:
        """Describe the same ordered callbacks used for execution without running any."""
        repeats = []
        if self.lane != "fixture":
            repeats = [
                {
                    "realization_id": name,
                    "run_id": config.run_id,
                    "fractal_dimension": config.fractalrabbit.params.fractal_dimension,
                    "output_dir": display_path(config.output_dir, ROOT),
                }
                for name, config in _repeat_configs(self.external_config)
            ]
        return {
            "schema": "active-fractal-rabbit-study-plan-v1",
            "lane": self.lane,
            "claim_boundary": "synthetic-only",
            "inputs": list(self.inputs.values()),
            "external_repeats": repeats,
            "external_unavailable": (
                "not_requested"
                if self.lane == "fixture"
                else "stop"
                if self._stop_if_unavailable()
                else "fixture_only"
            ),
            "stages": [
                {"name": stage.name, "status": "planned"} for stage in self.stages
            ],
        }

    def _stop_if_unavailable(self) -> bool:
        return (
            _external_unavailable_exit_code(
                self.lane,
                stop_on_external_unavailable=self.external_config.robustness.stop_on_external_unavailable,
            )
            is not None
        )

    def _preflight(self):
        self.external_result = None
        self.realizations.clear()
        self.variance_generation = None
        print_preflight()
        if self.lane != "fixture":
            ready, reasons = external_lane_status()
            if not ready:
                reason = "external lane unavailable: " + (
                    ", ".join(reasons) or "unknown reason"
                )
                if self._stop_if_unavailable():
                    raise StudyBlocked(reason)
                print(reason + ". Continuing with fixture lane only.")
                return {"skip_external": reason}
        return {}

    def _external_pipeline(self):
        base = self.external_config
        config = replace(
            base,
            inference=replace(
                base.inference, model=replace(base.inference.model, engine="reference")
            ),
            figures=replace(
                base.figures,
                enabled=tuple(
                    name
                    for name in base.figures.enabled
                    if name not in {"pymdp_agreement", "pymdp_diagnostics"}
                ),
            ),
        )
        result = run_pipeline(config, self.external)
        _external_observations_path(result)
        self.external_result = result
        self.realizations["current_external_realization"] = result
        return result

    def _repeat(self, name: str):
        return _run_external_realization_repeats(
            self.external_config, self.external, name, self.realizations
        )

    def _realization_paths(self) -> dict[str, Path] | Path:
        if not self.realizations:
            return _external_observations_path(None)
        return {
            name: _external_observations_path(result)
            for name, result in self.realizations.items()
        }

    def _external_figures(self):
        self._realization_paths()
        artifacts = generate_figures(
            self.external_result.output_dir, ROOT / "output/figures_external"
        )
        # The external-only plan ends here. Include every completed repeat even
        # though only the primary draw supplies the figure inputs.
        self._realization_paths()
        return artifacts

    def _verify_final_sources(self):
        ledger = verify_claim_ledger_artifacts(ROOT)
        if self.realizations:
            self._realization_paths()
        return ledger

    def _fixture_pipeline(self):
        self.fixture_result = run_pipeline_from_path(self.fixture)
        return self.fixture_result

    def _variance_bands(self):
        self.variance_generation = None
        if self.external_result is not None:
            path, config = self.external, self.external_config
        else:
            path, config = self.fixture, self.fixture_config
        generation = VarianceGeneration(
            config.fractalrabbit.execution, config.robustness.n_realizations
        )
        result = run_and_write_variance_bands(
            path,
            self.runs / "variance_bands.json",
            n_realizations=generation.n_realizations,
            generation=generation,
        )
        self.variance_generation = generation
        return result

    def _privacy_repeats(self):
        if self.variance_generation is None:
            raise RuntimeError(
                "privacy repeats require the current variance generation"
            )
        return run_and_write_privacy_utility_repeats(
            self.fixture,
            self.runs / "privacy_utility_frontier_repeats.json",
            project_root=ROOT,
            generation=self.variance_generation,
        )

    def _upstream(self):
        config = self.external_config
        runner = FractalRabbitRunner(config.fractalrabbit)
        compare = (
            make_upstream_candidate_runner(
                self.external, self.external_result.artifacts["metrics"]
            )
            if self.external_result is not None
            else None
        )
        return run_and_write_upstream_sensitivity(
            self.runs / "upstream_sensitivity.json",
            current_commit=config.fractalrabbit.upstream_commit,
            candidate_limit=config.robustness.upstream_candidate_limit,
            candidate_provider=lambda limit: (
                candidate_commits_from_repo(
                    runner.source_dir, config.fractalrabbit.upstream_commit, limit
                )
                if runner.source_dir.exists()
                else []
            ),
            runner=compare,
        )

    def _stages(self) -> Iterator[Stage]:
        yield Stage("preflight", self._preflight)
        if self.lane != "fixture":
            yield Stage("external:pipeline", self._external_pipeline)
            for name, _ in _repeat_configs(self.external_config):
                yield Stage(f"external:{name}", partial(self._repeat, name))
            yield Stage(
                "external:sweep", partial(run_replicated_sensitivity, self.external)
            )
            yield Stage("external:figures", self._external_figures)
        if self.lane != "external":
            yield from self._fixture_stages()
            yield from self._benchmark_stages()
            yield from self._manuscript_stages()

    def _fixture_stages(self) -> Iterator[Stage]:
        fixture, runs = self.fixture, self.runs
        yield Stage("fixture:pipeline", self._fixture_pipeline)
        for path in self.variants:
            yield Stage(
                f"fixture:config:{path.stem}", partial(run_pipeline_from_path, path)
            )
        yield Stage("fixture:sweep", partial(run_replicated_sensitivity, self.sweep))
        yield Stage(
            "fixture:negative_controls", partial(run_negative_controls, fixture)
        )
        yield Stage("fixture:sparsity", partial(run_sparsity_analysis, fixture))
        frontier = runs / "spatial_resolution_frontier.json"
        yield Stage(
            "fixture:spatial_resolution_frontier",
            partial(run_and_write_spatial_resolution_frontier, fixture, frontier),
        )
        yield Stage(
            "fixture:spatial_resolution_larger_sample",
            partial(
                run_and_write_larger_sample_confirmation,
                fixture,
                frontier,
                runs / "spatial_resolution_larger_sample_confirmation.json",
                runs / "spatial_resolution_larger_sample/observations.csv",
            ),
        )
        yield from self._observation_stages(
            (
                ("anticipatory", run_and_write_anticipatory),
                ("active_sensing", run_and_write_active_sensing),
                ("anomaly", run_and_write_anomaly),
                ("structure_recovery", run_and_write_structure_recovery),
                ("mission_collection", run_and_write_mission_collection),
                ("frontier", run_and_write_frontier),
                ("return_structure", run_and_write_return_structure),
                ("privacy_frontier", run_and_write_privacy_frontier),
            )
        )
        yield Stage(
            "fixture:privacy_utility_frontier",
            lambda: run_and_write_privacy_utility_frontier(
                fixture,
                _fixture_observations_path(fixture),
                runs / "privacy_utility_frontier.json",
            ),
        )
        yield from self._observation_stages(
            (
                ("hardened_anomaly", run_and_write_hardened_anomaly),
                ("circadian_phase", run_and_write_circadian_phase),
                ("partial_observability", run_and_write_partial_observability),
            )
        )
        yield Stage(
            "fixture:variance_bands",
            self._variance_bands,
            report_fields=("generation_id", "execution", "n_realizations"),
        )
        yield Stage(
            "fixture:privacy_utility_repeats",
            self._privacy_repeats,
            report_fields=(
                "generation_id",
                "execution",
                "status",
                "required_realization_count",
                "all_required_completed",
                "completed_count",
                "unavailable_count",
                "independent_repeats",
                "distinct_current_repeats",
                "distinct_variance_inputs",
                "producer_bound_count",
            ),
        )
        yield Stage(
            "fixture:fractal_dimension_sweep",
            lambda: run_and_write_fractal_dimension_sweep(
                self.external if self.external_result else fixture,
                runs / "fractal_dimension_sweep.json",
            ),
        )
        yield Stage("fixture:upstream_sensitivity", self._upstream)

    def _observation_stages(self, analyses) -> Iterator[Stage]:
        for name, writer in analyses:
            yield Stage(
                f"fixture:{name}",
                lambda writer=writer, name=name: writer(
                    self.fixture,
                    _external_observations_path(self.external_result),
                    self.runs / f"{name}_analysis.json",
                ),
            )

    def _benchmark_stages(self) -> Iterator[Stage]:
        fixture, runs = self.fixture, self.runs
        yield Stage(
            "fixture:model_gates",
            lambda: run_and_write_model_gates(
                project_root=ROOT,
                fixture_config=fixture,
                external_config=self.external,
                external_ready=self.external_result is not None,
            ),
        )
        yield Stage(
            "fixture:model_conformance",
            partial(
                run_and_write_model_conformance,
                fixture,
                runs / "model_conformance.json",
            ),
        )
        yield Stage(
            "fixture:pymdp_benchmark",
            partial(
                write_pymdp_benchmark_matrix, ROOT, runs / "pymdp_benchmark_matrix.json"
            ),
        )
        yield Stage(
            "fixture:forward_gates",
            lambda: run_and_write_forward_gates(
                project_root=ROOT,
                fixture_config=fixture,
                external_config=self.external,
                external_observations=_external_observations_path(self.external_result)
                if self.external_result
                else None,
            ),
        )
        yield Stage(
            "fixture:sota_benchmark",
            partial(run_and_write_sota_benchmark, fixture, runs),
        )
        yield Stage(
            "fixture:sota_program",
            partial(run_and_write_sota_program, config_path=fixture, out_dir=runs),
        )
        yield Stage(
            "fixture:aif_regime_search",
            partial(run_and_write_aif_regime_search, config_path=fixture, out_dir=runs),
        )
        yield Stage(
            "fixture:adaptive_aif_ablation",
            partial(run_and_write_adaptive_aif_ablation, ROOT),
        )
        yield Stage(
            "fixture:aif_sweep",
            partial(run_and_write_aif_sweep, fixture, runs / "aif_sweep.json"),
        )
        for name, writer in (
            ("fair_inference", run_and_write_fair_inference),
            ("fair_external_realizations", write_fair_external_realizations),
        ):
            output = (
                "fair_inference.json"
                if name == "fair_inference"
                else "fair_inference_external_realizations.json"
            )
            yield Stage(
                f"fixture:{name}",
                lambda writer=writer, output=output: writer(
                    fixture,
                    runs / output,
                    self._realization_paths(),
                ),
            )
        yield Stage(
            "fixture:power_analysis",
            partial(
                run_and_write_power_analysis, fixture, runs / "power_analysis.json"
            ),
        )
        # Synthesis joins corrected comparison families with the confound battery.
        yield Stage(
            "fixture:multiplicity_ledger",
            partial(run_and_write_multiplicity_ledger, ROOT),
        )
        yield Stage(
            "fixture:aif_deepening",
            partial(run_and_write_aif_deepening_candidates, ROOT),
        )
        yield Stage(
            "fixture:confound_taxonomy", partial(run_and_write_confound_taxonomy, ROOT)
        )
        yield Stage(
            "fixture:regime_mechanism_synthesis",
            partial(
                run_and_write_regime_mechanism_synthesis,
                fixture,
                out_path=runs / "regime_mechanism_synthesis.json",
                regime_search_path=runs / "aif_regime_search.json",
                multiplicity_ledger_path=runs / "multiplicity_ledger.json",
            ),
        )
        yield Stage(
            "fixture:regime_switch_phase_diagnostic",
            partial(
                run_and_write_regime_switch_phase_diagnostic,
                fixture,
                out_path=runs / "regime_switch_phase_diagnostic.json",
            ),
        )
        yield Stage(
            "fixture:model_comparison", partial(run_and_write_model_comparison, ROOT)
        )
        yield Stage(
            "fixture:synthetic_task_utility_privacy",
            partial(run_and_write_synthetic_task_utility_privacy, ROOT),
        )

    def _manuscript_stages(self) -> Iterator[Stage]:
        yield Stage(
            "fixture:figures", lambda: generate_figures(self.fixture_result.output_dir)
        )
        yield Stage("fixture:visual_quality", partial(write_visual_quality_audit, ROOT))
        yield Stage("fixture:cover_art", partial(render_cover_art, ROOT))
        yield Stage(
            "fixture:visual_claim_audit", partial(write_visual_claim_audit, ROOT)
        )
        yield Stage("manuscript_variables", partial(write_variables, ROOT))
        yield Stage(
            "variable_provenance",
            partial(
                verify_token_provenance,
                ROOT / "output/data/manuscript_variable_provenance.json",
            ),
        )
        yield Stage("challenge_pack", partial(build_open_challenge_pack, ROOT))
        yield Stage("eval_contract", _check_eval_contract)
        yield Stage("claim_audit", partial(write_claim_audit, ROOT))
        yield Stage(
            "release_manifest_deferred",
            lambda: {
                "required_analysis_paths": len(REQUIRED_ANALYSIS_PATHS),
                "next": "scripts/29_finalize_publication_package.py after template render",
            },
        )
        yield Stage("claim_ledger_artifacts", self._verify_final_sources)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lane",
        choices=["fixture", "external", "both"],
        default="both",
        help="Study lanes (default: both, requiring JDK 21 and Maven). Use fixture for local development.",
    )
    parser.add_argument("--fixture-config", default="configs/default.yaml")
    parser.add_argument("--sweep-config", default="configs/sweep.yaml")
    parser.add_argument(
        "--external-config", default="configs/fractalrabbit_external.yaml"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        "--plan",
        action="store_true",
        help="Print the JSON plan without probing the toolchain or writing study artifacts.",
    )
    mode.add_argument(
        "--report",
        type=Path,
        help="New JSON report under output/runs/study_reports/ or outside the project.",
    )
    args = parser.parse_args(argv)
    study = Study(
        args.lane,
        fixture_config=args.fixture_config,
        sweep_config=args.sweep_config,
        external_config=args.external_config,
    )
    plan = study.plan()
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
        return 0
    return execute(ROOT, study.stages, plan, args.report)
