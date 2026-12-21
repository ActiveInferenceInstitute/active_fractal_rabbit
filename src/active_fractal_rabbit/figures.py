"""Render synthetic figures and publish their provenance registry."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt

from .config import DEFAULT_FIGURES, DEFAULT_PALETTE
from .figure_renderers.baselines import (
    _fair_inference,
    _fair_power_regime,
    _partial_observability,
    _sequence_baselines,
)
from .figure_renderers.catalog import _registry_entries
from .figure_renderers.catalog import _registry_entry as _registry_entry
from .figure_renderers.common import _rolling_mean as _rolling_mean
from .figure_renderers.comparison import (
    _aif_deepening_candidates,
    _model_comparison_under_noise,
)
from .figure_renderers.evidence import (
    _confound_taxonomy,
    _multiplicity_ledger,
    _regime_mechanism_synthesis,
    _regime_switch_phase_diagnostic,
)
from .figure_renderers.gates import (
    _factorial_model_gate_matrix,
    _factorial_pymdp_modes,
    _latent_mode_recovery,
    _m10_forward_gates,
    _model_gate_matrix,
)
from .figure_renderers.inference import (
    _candidate_scores,
    _negative_controls,
    _posterior_entropy,
    _pymdp_agreement,
    _pymdp_diagnostics,
)
from .figure_renderers.inputs import (
    _figure_context,
    _leaderboard_summary,
    _load_run_summaries,
    _optional_rows,
    _read_json,
    _read_rows,
)
from .figure_renderers.output import (
    _remove_stale_review_artifacts,
    _write_contact_sheet,
    _write_manifest_files,
)
from .figure_renderers.output import _set_metadata as _set_metadata
from .figure_renderers.overview import _dataflow, _evidence_atlas
from .figure_renderers.policy import _policy_proxy
from .figure_renderers.privacy import (
    _privacy_frontier,
    _privacy_utility_frontier,
    _privacy_utility_repeats,
    _synthetic_task_utility_privacy,
)
from .figure_renderers.recovery import _calibration, _sparsity_recovery, _state_recovery
from .figure_renderers.regimes import _aif_regime_map, _sota_leaderboard
from .figure_renderers.regimes import (
    sota_leaderboard_headline as sota_leaderboard_headline,
)
from .figure_renderers.sensing import (
    _anomaly_detection,
    _anticipatory,
    _efe_decomposition,
    _efe_location_frontier,
    _hardened_anomaly_detection,
    _linkage_risk_frontier,
    _poisoning_robustness,
    _recoverability_frontier,
    _return_structure,
)
from .figure_renderers.sensitivity import (
    _circadian_phase_signal,
    _fractal_dimension_sweep,
    _missingness_model,
    _upstream_sensitivity,
    _variance_bands,
)
from .figure_renderers.waypoints import (
    _likelihood_panels,
    _reporting_bursts,
    _spatial_bins,
    _spatial_resolution_frontier,
    _speed_categories,
    _transition_heatmap,
    _waypoint_paths,
)
from .figure_style import manuscript_rcparams
from .publication import publish_files
from .types import FigureRegistryEntry

# A single summary, destination and palette suffice for most renderers.
# The remaining multi-input figures are bound explicitly in _prepare_figures.
_SUMMARY_RENDERERS = {
    "spatial_resolution_frontier": _spatial_resolution_frontier,
    "negative_controls": _negative_controls,
    "sparsity_recovery": _sparsity_recovery,
    "anticipatory": _anticipatory,
    "efe_decomposition": _efe_decomposition,
    "anomaly_detection": _anomaly_detection,
    "recoverability_frontier": _recoverability_frontier,
    "return_structure": _return_structure,
    "variance_bands": _variance_bands,
    "upstream_sensitivity": _upstream_sensitivity,
    "fractal_dimension_sweep": _fractal_dimension_sweep,
    "circadian_phase_signal": _circadian_phase_signal,
    "partial_observability": _partial_observability,
    "sequence_baselines": _sequence_baselines,
    "missingness_model": _missingness_model,
    "model_gate_matrix": _model_gate_matrix,
    "m10_forward_gates": _m10_forward_gates,
    "factorial_pymdp_modes": _factorial_pymdp_modes,
    "latent_mode_recovery": _latent_mode_recovery,
    "factorial_model_gate_matrix": _factorial_model_gate_matrix,
    "privacy_frontier": _privacy_frontier,
    "hardened_anomaly_detection": _hardened_anomaly_detection,
    "fair_inference": _fair_inference,
    "fair_power_regime": _fair_power_regime,
    "multiplicity_ledger": _multiplicity_ledger,
    "confound_taxonomy": _confound_taxonomy,
    "regime_mechanism_synthesis": _regime_mechanism_synthesis,
    "regime_switch_phase_diagnostic": _regime_switch_phase_diagnostic,
    "privacy_utility_frontier": _privacy_utility_frontier,
    "privacy_utility_repeats": _privacy_utility_repeats,
    "synthetic_task_utility_privacy": _synthetic_task_utility_privacy,
    "model_comparison_under_noise": _model_comparison_under_noise,
    "aif_deepening_candidates": _aif_deepening_candidates,
}


def _figure_project_root(run_path: Path, config: dict[str, object]) -> Path:
    """Keep registry sources relative to the project that supplied the run."""
    if not config.get("project_root"):
        # Older snapshots store runs under output/<collection>/<run_id>.
        return run_path.parents[2]
    root = Path(str(config["project_root"])).resolve()
    if run_path.is_relative_to(root):
        return root
    # Allow a complete relocated project without reading the original path.
    if config.get("output_dir"):
        original = Path(str(config["output_dir"]))
        if original.is_relative_to(root):
            suffix = original.relative_to(root)
            if suffix.parts and run_path.parts[-len(suffix.parts) :] == suffix.parts:
                return run_path.parents[len(suffix.parts) - 1]
    raise ValueError("Figure sources must be inside their project root")


def _prepare_figures(
    run_path: Path,
    config: dict[str, object],
    enabled: tuple[str, ...],
    palette: dict[str, str],
) -> tuple[dict[str, Callable[[Path], None]], list[FigureRegistryEntry]]:
    """Bind each renderer and its registry entry to the same in-memory study."""
    run_path = run_path.resolve()
    project_root = _figure_project_root(run_path, config)
    features = _read_rows(run_path / "discrete_features.csv")
    observations = _read_rows(run_path / "observations.csv")
    inference = _read_rows(run_path / "inference_trace.csv")
    policy = _read_rows(run_path / "policy_trace.csv")
    candidate_scores = _read_json(run_path / "candidate_scores.json", [])
    runs_dir = project_root / "output/runs"
    summaries = _load_run_summaries(runs_dir)
    sota_summary = _leaderboard_summary(runs_dir)
    pymdp_trace = _optional_rows(run_path / "pymdp_trace.csv")
    ground_truth = _optional_rows(run_path / "ground_truth.csv")
    calibration_summary = _read_json(run_path / "calibration.json", {})
    run_metrics = _read_json(run_path / "metrics.json", {})
    context = _figure_context(
        observations,
        features,
        inference,
        policy,
        candidate_scores,
        config,
        run_metrics,
        summaries,
    )
    generators: dict[str, Callable[[Path], None]] = {
        key: partial(renderer, summaries[key], palette=palette)
        for key, renderer in _SUMMARY_RENDERERS.items()
    }
    generators.update(
        {
            "evidence_atlas": lambda path: _evidence_atlas(
                observations,
                features,
                run_metrics,
                summaries["spatial_resolution_frontier"],
                summaries["model_gate_matrix"],
                summaries["m10_forward_gates"],
                summaries["efe_location_frontier"],
                summaries["linkage_risk_frontier"],
                summaries["poisoning_robustness"],
                summaries["partial_observability"],
                summaries["multiplicity_ledger"],
                path,
                palette,
            ),
            "waypoint_paths": lambda path: _waypoint_paths(observations, path, palette),
            "spatial_bins": lambda path: _spatial_bins(features, path, palette),
            "reporting_bursts": lambda path: _reporting_bursts(
                features, path, palette, config
            ),
            "speed_categories": lambda path: _speed_categories(
                features, path, palette, config
            ),
            "transition_heatmap": lambda path: _transition_heatmap(
                features, path, palette
            ),
            "likelihood_panels": lambda path: _likelihood_panels(
                features, path, palette
            ),
            "posterior_entropy": lambda path: _posterior_entropy(
                inference,
                run_metrics,
                summaries["spatial_resolution_frontier"],
                path,
                palette,
            ),
            "policy_proxy": lambda path: _policy_proxy(
                policy, path, palette, metrics=run_metrics
            ),
            "candidate_scores": lambda path: _candidate_scores(
                candidate_scores, path, palette
            ),
            "pymdp_agreement": lambda path: _pymdp_agreement(
                inference, pymdp_trace, run_metrics, path, palette
            ),
            "pymdp_diagnostics": lambda path: _pymdp_diagnostics(
                pymdp_trace, path, palette
            ),
            "state_recovery": lambda path: _state_recovery(ground_truth, path, palette),
            "calibration": lambda path: _calibration(
                calibration_summary, path, palette
            ),
            "efe_location_frontier": lambda path: _efe_location_frontier(
                summaries["efe_location_frontier"], path
            ),
            "linkage_risk_frontier": lambda path: _linkage_risk_frontier(
                summaries["linkage_risk_frontier"], path
            ),
            "poisoning_robustness": lambda path: _poisoning_robustness(
                summaries["poisoning_robustness"], path
            ),
            "sota_leaderboard": lambda path: _sota_leaderboard(
                sota_summary, path, palette
            ),
            "aif_regime_map": lambda path: _aif_regime_map(
                summaries["aif_regime_map"],
                summaries["multiplicity_ledger"],
                path,
                palette,
            ),
            "dataflow": lambda path: _dataflow(path, palette),
        }
    )
    entries = _registry_entries(
        {key: f"{key}.png" for key in enabled},
        run_path.relative_to(project_root),
        context,
        summaries["privacy_utility_frontier"],
        summaries["fractal_dimension_sweep"],
    )
    return generators, entries


def _validate_request(enabled: tuple[str, ...], dpi: int) -> None:
    """Reject malformed snapshots before touching a previously valid output."""
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    if not enabled:
        raise ValueError("figures.enabled must contain at least one figure key")
    seen = set()
    for key in enabled:
        if key not in DEFAULT_FIGURES:
            raise ValueError(f"unknown figure key: {key}")
        if key in seen:
            raise ValueError(f"duplicate figure key: {key}")
        seen.add(key)


@contextmanager
def _render_scope(dpi: int, palette: dict[str, str]) -> Iterator[None]:
    """Restore the caller's plotting state even if a renderer raises."""
    style = manuscript_rcparams(palette)
    style.update({"figure.dpi": dpi, "savefig.dpi": dpi})
    existing = set(plt.get_fignums())
    with plt.rc_context(rc=style):
        try:
            yield
        finally:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)


def generate_figures(
    run_dir: str | Path, figure_dir: str | Path | None = None
) -> dict[str, Path]:
    """Generate deterministic figures and a manuscript-facing figure registry."""

    run_path = Path(run_dir).resolve()
    config = _read_json(run_path / "config_snapshot.json", {})
    figures_config = config.get("figures", {}) if isinstance(config, dict) else {}
    configured_registry = figures_config.get("registry_path")
    if figure_dir:
        target = Path(figure_dir)
    elif configured_registry:
        target = Path(str(configured_registry)).parent
    else:
        target = run_path.parents[1] / "figures"
    enabled = tuple(figures_config.get("enabled", DEFAULT_FIGURES))
    dpi = int(figures_config.get("dpi", 220))
    palette = {**DEFAULT_PALETTE, **figures_config.get("palette", {})}
    _validate_request(enabled, dpi)
    generators, entries = _prepare_figures(run_path, config, enabled, palette)
    target.mkdir(parents=True, exist_ok=True)
    # An exception in a late renderer must not leave a mixture of old and
    # newly rendered images under the last successful registry.
    with TemporaryDirectory(dir=target, prefix=".render-") as staging:
        stage = Path(staging)
        artifacts: dict[str, Path] = {}
        with _render_scope(dpi, palette):
            for entry in entries:
                path = stage / entry.filename
                # Some delegated renderers set their own style. Isolate it from
                # the next plot and the contact sheet, including custom palettes.
                with plt.rc_context():
                    generators[entry.key](path)
                artifacts[entry.key] = path
            artifacts["contact_sheet"] = _write_contact_sheet(stage, entries, artifacts)
        _write_manifest_files(
            stage,
            entries,
            artifacts,
            enabled,
            dpi,
            palette,
            project_root=_figure_project_root(run_path, config),
            destination=target,
        )
        publish_files(stage, target, marker=artifacts["registry"].name)
        _remove_stale_review_artifacts(target)
        return {key: target / path.name for key, path in artifacts.items()}
