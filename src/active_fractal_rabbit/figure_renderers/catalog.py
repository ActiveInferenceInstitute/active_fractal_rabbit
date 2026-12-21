"""Caption text, primary sources and claim boundaries for synthetic figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..types import FigureRegistryEntry
from .common import _fmt_delta, _fmt_plain

# Summary files are relative to the configured runs directory. Both the
# renderers and the registry use this mapping, including the shared factorial
# analysis that supplies three views of the same artifact.
SUMMARY_FILES = {
    "spatial_resolution_frontier": "spatial_resolution_frontier.json",
    "negative_controls": "negative_controls_summary.json",
    "sparsity_recovery": "sparsity_analysis.json",
    "anticipatory": "anticipatory_analysis.json",
    "efe_decomposition": "active_sensing_analysis.json",
    "anomaly_detection": "anomaly_analysis.json",
    "recoverability_frontier": "frontier_analysis.json",
    "return_structure": "return_structure_analysis.json",
    "variance_bands": "variance_bands.json",
    "upstream_sensitivity": "upstream_sensitivity.json",
    "fractal_dimension_sweep": "fractal_dimension_sweep.json",
    "circadian_phase_signal": "circadian_phase_analysis.json",
    "partial_observability": "partial_observability_analysis.json",
    "sequence_baselines": "sequence_baseline_analysis.json",
    "missingness_model": "missingness_model_analysis.json",
    "model_gate_matrix": "model_gate_matrix.json",
    "m10_forward_gates": "forward_gates_summary.json",
    "factorial_pymdp_modes": "factorial_pymdp_analysis_fixture.json",
    "latent_mode_recovery": "factorial_pymdp_analysis_fixture.json",
    "factorial_model_gate_matrix": "factorial_pymdp_analysis_fixture.json",
    "efe_location_frontier": "efe_location_frontier.json",
    "linkage_risk_frontier": "linkage_risk_frontier.json",
    "poisoning_robustness": "poisoning_robustness.json",
    "privacy_frontier": "privacy_frontier_analysis.json",
    "hardened_anomaly_detection": "hardened_anomaly_analysis.json",
    "aif_regime_map": "aif_regime_sota_gate.json",
    "fair_inference": "fair_inference.json",
    "fair_power_regime": "power_analysis.json",
    "multiplicity_ledger": "multiplicity_ledger.json",
    "confound_taxonomy": "confound_taxonomy.json",
    "regime_mechanism_synthesis": "regime_mechanism_synthesis.json",
    "regime_switch_phase_diagnostic": "regime_switch_phase_diagnostic.json",
    "privacy_utility_frontier": "privacy_utility_frontier.json",
    "privacy_utility_repeats": "privacy_utility_frontier_repeats.json",
    "synthetic_task_utility_privacy": "synthetic_task_utility_privacy.json",
    "model_comparison_under_noise": "model_comparison_leaderboard.json",
    "aif_deepening_candidates": "aif_deepening_candidates.json",
}


def _source_paths(run_name: str | Path) -> dict[str, str]:
    """Accept a project-relative run directory or a default run ID."""
    run = (
        run_name.as_posix() if isinstance(run_name, Path) else f"output/runs/{run_name}"
    )
    return {
        **{key: f"output/runs/{filename}" for key, filename in SUMMARY_FILES.items()},
        "evidence_atlas": f"{run}/metrics.json",
        "waypoint_paths": f"{run}/observations.csv",
        "spatial_bins": f"{run}/discrete_features.csv",
        "reporting_bursts": f"{run}/discrete_features.csv",
        "speed_categories": f"{run}/discrete_features.csv",
        "transition_heatmap": f"{run}/discrete_features.csv",
        "likelihood_panels": f"{run}/discrete_features.csv",
        "posterior_entropy": f"{run}/inference_trace.csv",
        "policy_proxy": f"{run}/policy_trace.csv",
        "candidate_scores": f"{run}/candidate_scores.json",
        "pymdp_agreement": f"{run}/pymdp_trace.csv",
        "pymdp_diagnostics": f"{run}/pymdp_trace.csv",
        "state_recovery": f"{run}/ground_truth.csv",
        "calibration": f"{run}/calibration.json",
        "sota_leaderboard": "output/runs/sota_program_leaderboard.csv",
        "dataflow": "source pipeline modules",
    }


def _signature_caption(summary: object) -> str:
    """Keep the printed pair fraction bound to the same row as the bars."""
    payload = summary if isinstance(summary, dict) else {}
    rows = payload.get("frontier")
    rows = rows if isinstance(rows, list) else []
    source = payload.get("source_label")
    if source not in ("the fixture", "the supplied simulation"):
        source = "the recorded synthetic input"
    matches = [
        row.get("co_travel_coincidence")
        for row in rows
        if isinstance(row, dict) and row.get("modalities") == "all"
    ]
    measurement = "The cell and time coincidence fraction is unavailable."
    if len(matches) == 1 and type(matches[0]) in (float, int) and 0 <= matches[0] <= 1:
        measurement = f"The cell and time coincidence fraction is {matches[0]:.2f}."
    return (
        f"Source privacy_frontier_analysis.json compares signatures on {source}. "
        "Unicity counts distinct signatures per traveller and retains repeat visits. "
        "Co-travel coincidence counts the fraction of pairs sharing at least one coded event. "
        "The all column pairs cell with time. The other columns omit cell and use time with "
        "speed and burst, time with burst, or time alone. "
        f"{measurement}"
    )


def _phase_caption(context: dict[str, object]) -> str:
    phase_payload = context.get("regime_switch_phase_summary", {})
    phase_payload = phase_payload if isinstance(phase_payload, dict) else {}
    phase_rows = phase_payload.get("segments", [])
    phase_rows = phase_rows if isinstance(phase_rows, list) else []
    crossing_phase_names = [
        str(row.get("segment"))
        for row in phase_rows
        if isinstance(row, dict)
        and isinstance(row.get("clustered_ci_low"), int | float)
        and isinstance(row.get("clustered_ci_high"), int | float)
        and float(row["clustered_ci_low"]) < 0.0 < float(row["clustered_ci_high"])
    ]
    negative_phase_names = [
        str(row.get("segment"))
        for row in phase_rows
        if isinstance(row, dict)
        and isinstance(row.get("clustered_ci_high"), int | float)
        and float(row["clustered_ci_high"]) < 0.0
    ]
    phase_ratio = phase_payload.get("worst_to_best_magnitude_ratio")
    phase_ratio_text = (
        f"{float(phase_ratio):.2f}"
        if isinstance(phase_ratio, int | float) and np.isfinite(float(phase_ratio))
        else "n/a"
    )
    return (
        "Source regime_switch_phase_diagnostic.json partitions the AIF-versus-strongest-fair per-step losses from "
        "latent_regime_switch_035, the one synthetic regime with named commute, explore, and return_stabilization "
        "segments. Bars report "
        "AIF advantage with traveller-clustered bootstrap intervals. "
        f"CI-separated negative segments: {', '.join(negative_phase_names) or 'none'}; "
        f"zero-crossing unresolved segments: {', '.join(crossing_phase_names) or 'none'}; "
        f"uniform disadvantage: {phase_payload.get('uniform_disadvantage', 'unavailable')}; "
        f"worst-to-best magnitude ratio: {phase_ratio_text}."
    )


def _fractal_support(fractal_dimension_summary: dict[str, object]) -> str:
    # Derive the fractal-dimension-sweep support claim from the artifact's own
    # control-active flag: when the external stochastic simulator is unavailable
    # the sweep replays one fixture at every dimension (zero spread by
    # construction), so it is an invariance check, NOT evidence of generator-knob
    # sensitivity. Claiming sensitivity in that state would be a caption overclaim.
    fractal_payload: dict[str, object] = (
        fractal_dimension_summary if isinstance(fractal_dimension_summary, dict) else {}
    )
    fractal_control_active = fractal_payload.get("dimension_control_active") is True
    return (
        "generator-knob sensitivity over synthetic support texture"
        if fractal_control_active
        else (
            "a fixture-replay invariance check over the nominal dimension knob "
            "(the external generator was unavailable, so metrics are constant by construction)"
        )
    )


def _privacy_claim(privacy_utility_summary: dict[str, object]) -> tuple[str, str]:
    privacy_utility_payload: dict[str, object] = (
        privacy_utility_summary if isinstance(privacy_utility_summary, dict) else {}
    )
    privacy_graceful = (
        privacy_utility_payload.get("graceful_degradation_tradeoff") is True
    )
    privacy_min_collection = privacy_utility_payload.get(
        "min_collection_operating_point", {}
    )
    privacy_min_collection_found = (
        isinstance(privacy_min_collection, dict)
        and privacy_min_collection.get("found") is True
    )
    privacy_min_collection_text = (
        f"minimum-collection operating point {privacy_min_collection.get('regime', 'found')}"
        if privacy_min_collection_found and isinstance(privacy_min_collection, dict)
        else "no minimum-collection operating point"
    )
    privacy_utility_caption = (
        "Source privacy_utility_frontier.json pairs surviving next-cell utility with per-event uniqueness risk across "
        "location-minimization regimes. Utility is measured as bits beyond chance and corrected for the shuffled "
        "static-occupancy floor, making grids comparable. The current artifact reports a monotone graceful-degradation "
        f"gate and {privacy_min_collection_text}."
        if privacy_graceful
        else (
            "Source privacy_utility_frontier.json pairs surviving next-cell utility with per-event uniqueness risk across "
            "location-minimization regimes. Utility is measured as bits beyond chance and corrected for the shuffled "
            "static-occupancy floor, making grids comparable. This is a non-monotone minimization audit because the "
            f"7x7/8x8 pair rises; it yields {privacy_min_collection_text} and no graceful-degradation claim."
        )
    )
    privacy_utility_support = (
        "a synthetic governance audit showing surviving predictive utility, re-identification risk, "
        "a source-cleared monotone graceful-degradation gate, and the current minimum-collection operating point "
        "as location is minimized"
        if privacy_graceful
        else (
            "a synthetic governance audit showing surviving predictive utility, re-identification risk, "
            "non-monotone full-grid behavior, and the current no-operating-point null as location is minimized"
        )
    )
    return privacy_utility_caption, privacy_utility_support


def _captions(
    context: dict[str, object], privacy_utility_caption: str
) -> dict[str, str]:
    n_obs = context["n_observations"]
    n_features = context["n_features"]
    first = context["first_observations"]
    smoothing = context["smoothing"]
    speed_thresholds = context["speed_thresholds"]
    control_count = context["control_count"]
    diagnostics = context.get("regime_diagnostics", [])
    draw_label = (
        "the first draw"
        if diagnostics
        and all(row.get("diagnostic_is_first_draw") for row in diagnostics)
        else "one diagnostic draw"
    )
    return {
        "evidence_atlas": (
            "Sources observations.csv, discrete_features.csv, metrics.json, spatial_resolution_frontier.json, "
            "model_gate_matrix.json, forward_gates_summary.json, efe_location_frontier.json, linkage_risk_frontier.json, "
            "and poisoning_robustness.json feed one orientation atlas. It traces sparse synthetic reports through "
            "categorical evidence, belief updating, model gates, minimization, and integrity checks. The chip strip places "
            "the partial-observability positive beside the Holm multiplicity result, so the reader sees the main finding "
            "and its claim discipline together."
        ),
        "waypoint_paths": (
            f"Source observations.csv is shown as {n_obs} synthetic sporadic waypoint reports for "
            f"{context['n_travellers']} travellers. Lines connect reports only in report order; they are a visual index, "
            "not reconstructed continuous tracks. Color encodes report time, the open triangle marks each first report, "
            "and the star marks the final report. The visible clustering and gaps define the sparse-observation regime "
            "that the benchmark scores, not empirical mobility."
        ),
        "spatial_bins": (
            f"Source discrete_features.csv maps all n={n_features} reports from continuous coordinates into the model's "
            "latent spatial cells. Color and printed cell labels show the configured grid that the location modality "
            "actually observes: reports sharing a cell become equivalent evidence even when their coordinates differ. "
            "This figure fixes the analysis resolution before inference and is a synthetic discretization audit, not a "
            "map of real places."
        ),
        "spatial_resolution_frontier": (
            "Sources spatial_resolution_frontier.json and spatial_resolution_larger_sample_confirmation.json compare "
            "candidate square grids on occupancy, transition sparsity, full-location predictive loss, no-location recovery, "
            "real-pymdp agreement, and deterministic sample-size sensitivity. The configured default can differ "
            "from the lowest-loss feasible grid. When the larger lane has no strict-feasible grid, the marked bin is explicitly a "
            "best-measured fallback. The two recovery rows keep observed-location fit separate from metadata-only recovery."
        ),
        "reporting_bursts": (
            "Source discrete_features.csv exposes the reporting process rather than treating missingness as background "
            f"noise. The left panel plots positive inter-report intervals against the configured burst cutoff; the right "
            f"panel counts burst labels after the {first} first observations are assigned zero-interval non-burst "
            "sentinels. The heavy tail and short-interval cluster are the synthetic SporadicReporter texture that later "
            "missingness gates must explain."
        ),
        "speed_categories": (
            f"Source discrete_features.csv converts consecutive reports into speed evidence for n={n_features} synthetic "
            f"reports. Bars summarize category counts; the trace shows each derived speed against thresholds "
            f"({speed_thresholds} km/day), with first observations fixed at zero by convention. This is one non-location "
            "modality used by the deep-latent configuration, and it remains derived evidence rather than direct ground "
            "truth about unobserved movement."
        ),
        "transition_heatmap": (
            "Source discrete_features.csv estimates the empirical latent-cell transition surface before tensor smoothing, "
            "excluding traveller-boundary (first-observation) pairs exactly as the model's B-tensor estimator does. "
            "Each column is P(next cell | previous cell), with raw counts printed over the diagonal and the largest "
            "off-diagonal cells; the diagonal makes "
            "dwell-and-return structure visible, while off-diagonal mass carries movement evidence. This panel is the "
            f"normalization and sparsity audit for downstream synthetic B tensors before smoothing={smoothing} is applied."
        ),
        "likelihood_panels": (
            "Source discrete_features.csv builds column-normalized observation likelihoods P(observation | latent cell) "
            "for location, time, speed, and reporting-burst modalities. The near-diagonal location panel is expected by "
            "construction; the time, speed, and burst panels are the evidence channels the deep-latent configuration uses "
            "when location is withheld. The panels are the audit point for the conditional-independence approximation "
            f"before Model A smoothing={smoothing} is applied, not empirical sensor validation."
        ),
        "posterior_entropy": (
            f"Source inference_trace.csv records the transparent reference filter over n={context['n_inference']} reports. "
            "The top panel shows one-step predictive loss, the negative log prior-predictive probability assigned to the "
            "observed report, against the uniform-chance joint-loss floor; the bottom panel shows posterior entropy after updating. Spikes identify synthetic reports "
            "that surprise the model, while low sustained entropy marks confident cell tracking rather than proof of real "
            "trajectory reconstruction."
        ),
        "policy_proxy": (
            f"Source policy_trace.csv records the proxy policy diagnostic for the {control_count} configured transition "
            "control(s). Mean predictive entropy and preference divergence sum to the mean score in nats. "
            "The maximum score spread compares controls within each synthetic report at the precision saved in the trace. "
            "The policy posterior gives each control a weight. Where shown, selection shares use the exploration frequency "
            "in metrics.json because rounded trace values can hide differences that affected a choice."
        ),
        "candidate_scores": (
            f"Source candidate_scores.json ranks the n={context['n_candidates']} declared next-run simulator candidates by "
            "the measured objective scaled by relative reporting density. Rank labels and scores make the closed-loop "
            "choice recomputable from artifacts. This is an audit trail for candidate selection inside the synthetic "
            "fixture lane, not an external simulator-performance benchmark."
        ),
        "negative_controls": (
            f"Source negative_controls_summary.json reports {context.get('negative_controls_passed', 0)}/"
            f"{context.get('negative_controls_total', 0)} directional expectations held. Loss changes under shuffled "
            "report times and shuffled identities test destroyed structure, while occupancy-collapse probes test "
            "degenerate bounds and misspecified speed thresholds. Because collapsed modalities can be easier to predict, "
            "the oracle is control-specific rather than a universal loss direction. Fixture-lane software diagnostics, "
            "not empirical mobility evidence."
        ),
        "pymdp_agreement": (
            "Sources pymdp_trace.csv and inference_trace.csv compare the pinned pymdp agent with the transparent reference "
            "on identical tensors. Under matched priors the state posteriors agree to max abs delta "
            f"{_fmt_delta(context.get('pymdp_exact_delta'))}, validating the inference implementation; closed-loop "
            f"posteriors diverge to {_fmt_delta(context.get('pymdp_loop_delta'))} through policy-induced prior divergence "
            "because expected-free-energy action selection and the proxy-score rule propagate different priors. This is "
            "a synthetic action-selection diagnostic, not an inference bug."
        ),
        "pymdp_diagnostics": (
            "Source pymdp_trace.csv makes the pinned agent's internal surface visible. variational free energy per step "
            f"(mean {_fmt_plain(context.get('pymdp_mean_vfe'))} nats) shows fit-plus-complexity surprise, wall time "
            f"(median {_fmt_plain(context.get('pymdp_median_step_ms'))} ms) reports computational cost, and expected free "
            "energy per policy shows the quantity used for policy ranking. The panel supports interpretability claims, "
            "not state-of-the-art predictive performance on synthetic waypoints."
        ),
        "state_recovery": (
            "Sources ground_truth.csv and inference traces score latent-state recovery against the simulator's own truth. "
            "Posterior mass is plotted for both lanes when available, while top-1 correctness is plotted for the reference lane; with location observed, high "
            f"recovery is a sanity bound (reference mean mass {_fmt_plain(context.get('recovery_reference_mass'))}, "
            f"top-1 {_fmt_plain(context.get('recovery_reference_top1'))}), not an achievement. Calibration and "
            "location-withheld recovery carry the substantive burden elsewhere. Synthetic software evaluation, not "
            "empirical validity."
        ),
        "sparsity_recovery": (
            "Source sparsity_analysis.json subsamples each traveller's reports and re-estimates both the full model and "
            "the location-withheld model at each density. The detail panel compares the primary estimate with "
            "the mean and range of additional subsamples from the same synthetic fixture. The primary estimate "
            "can lie outside this range. The lower panel compares posterior entropy and pymdp variational free energy."
        ),
        "calibration": (
            "Source calibration.json decomposes predictive fit, confidence, and null-relative recovery for both inference "
            "lanes on shared axes. The reliability panel compares top-1 confidence with realized top-1 accuracy; the loss panel splits "
            "joint predictive loss into modality margins and their interaction gap; the skill panel moves from a uniform "
            "floor to base-rate and temporal-persistence nulls, with bin counts and tiny joint-loss skills printed directly. Persistence is the stricter null for autocorrelated "
            "synthetic mobility, so apparent by-construction wins are not overpromoted."
        ),
        "anticipatory": (
            "Source anticipatory_analysis.json tests whether belief propagation fills sparse gaps better than persistence. "
            "Both filters fit the full synthetic sequence before masking and observe displacement-derived speed. "
            "Only one also conditions its transitions on speed. "
            "The left panel shows transition mass away from the current cell. The middle scores masked reports "
            "against the last observed cell. On the right the filters see each traveller's initial location only. "
            "All reports count there, with persistence using a base rate first and the true previous cell thereafter. "
            "Positive Brier skill favors the filter and negative skill favors persistence."
        ),
        "efe_decomposition": (
            "Source active_sensing_analysis.json decomposes expected free energy into epistemic and pragmatic value. As "
            "preferences sharpen, the location-fix epistemic share changes rather than remaining constant; the budgeted "
            "sensing panel compares information-led acquisition with a budget-matched random schedule. Near-zero or "
            "negative margins are reported as an active-sensing null, showing that information gain does not robustly beat "
            "blind acquisition on this synthetic trace."
        ),
        "anomaly_detection": (
            "Source anomaly_analysis.json reports ROC AUC after replacing cells in synthetic reports. "
            "Surprise is negative log predictive probability, equal to variational free energy at the exact "
            "posterior. The counts show targets absent from the clean training stream. Novelty marks first "
            "occurrences in the altered rare-cell stream only."
        ),
        "recoverability_frontier": (
            "Source frontier_analysis.json compares synthetic recovery under channel minimization. "
            "The no-location model retains time, speed derived from inter-report displacement and burst. "
            "The left panel scores individual reports. The right compares the average posterior with the "
            "observed cell frequencies on the same reports."
        ),
        "return_structure": (
            "Source return_structure_analysis.json shows move-step entropy reduction in nats, the positive part "
            "of the Brier loss improvement over persistence, and signed skill relative to persistence. "
            "The dashed threshold applies only to entropy. The synthetic gate also requires persistence loss "
            "above its numerical floor. Negative skill means the return predictor lost to persistence."
        ),
        "variance_bands": (
            "Source variance_bands.json repeats key analyses across synthetic-generator realizations and plots medians with "
            "min-max bands. Gap-filling skill, anomaly separability, and minimization-frontier recovery are shown as "
            "realization-sensitive program diagnostics. These bands describe synthetic reruns, not population confidence "
            "intervals or empirical uncertainty."
        ),
        "upstream_sensitivity": (
            "Source upstream_sensitivity.json records whether a second buildable FractalRabbit commit produced comparable "
            "tensor or recovery distances under the current JDK/Maven toolchain. If no comparable build completes, the "
            "blocked state is rendered explicitly. The captioned artifact prevents silent upstream drift from masquerading "
            "as validated simulator robustness."
        ),
        "fractal_dimension_sweep": (
            "Source fractal_dimension_sweep.json varies the FractalRabbit dimension parameter while holding the expanded "
            "configuration fixed, then reports filter diagnostics (left panel) and, when the lane populates it, place-return "
            "texture (right panel; an explicit 'no revisit data in this lane' marker is drawn when the return texture is "
            "unavailable). The parameter is treated as a synthetic generator knob over support roughness and revisit "
            "structure. It is not estimated fractal dimension for real mobility."
        ),
        "circadian_phase_signal": (
            "Source circadian_phase_analysis.json tests whether phase-conditioned occupancy carries predictive structure. "
            "The heatmap shows cell occupancy by phase, and the bars compare phase-conditioned gain with a permuted-phase "
            "null plus Jensen-Shannon separation. A positive result can become a candidate prior; a null remains bounded "
            "synthetic evidence rather than a behavioral claim."
        ),
        "partial_observability": (
            "Source partial_observability_analysis.json compares soft belief, hard MAP, and observed Markov under the same "
            "known symmetric emission with flip probability epsilon, transition, observations, and priors. The soft-belief advantage is zero for a clean "
            "channel and grows monotonically with noise. The green overlay separates the replicated cross-draw range and mean "
            "from the primary fixture draw, identifying belief marginalization as the mechanism behind the gain."
        ),
        "sequence_baselines": (
            "Source sequence_baseline_analysis.json shows prequential next-cell loss on synthetic reports and skill relative to "
            "the online base rate. Each traveller's first report is excluded. Phase and metadata variants use "
            "current report fields, including displacement-derived speed for the metadata predictor. "
            "The minimum describes this ladder only. The single-factor pymdp score covers a different "
            "target and set of reports."
        ),
        "missingness_model": (
            "Source missingness_model_analysis.json models reporting cadence as its own synthetic process. Phase-conditioned "
            "short-gap probabilities and online log-loss gains for phase, traveller, and combined contexts are compared "
            "with a pooled Bernoulli reporter and a permuted-phase null. A promoted result is a candidate reporting-process "
            "model, not a claim about real nonresponse or missingness behavior."
        ),
        "model_gate_matrix": (
            "Source model_gate_matrix.json puts fixture and external lanes on one readiness contract for the sequence "
            "baseline ladder, reporting-process structure, and return-plus-phase prior. Completed cells show current-lane "
            "metrics and verdicts; unavailable lanes render unavailable rather than zero. The matrix preserves lane "
            "honesty while newer promoted synthetic families move to the forward-gates artifact."
        ),
        "m10_forward_gates": (
            "Source forward_gates_summary.json summarizes the promoted M10+ artifact families: latent-regime HMM, neural "
            "baseline, learned stay-rate, held-out reporting process, cross-generator transfer, EFE location frontier, "
            "linkage-risk frontier, and poisoning robustness. Metrics and verdicts are shown together, including honest "
            "nulls. Both panels show the synthetic fixture. The source records simulator outcomes separately."
        ),
        "factorial_pymdp_modes": (
            "Source factorial_pymdp_analysis_fixture.json exposes the factorial pymdp hidden-factor diagnostics. Posterior "
            "entropy is shown against each factor's computed maximum entropy (all three factors), while mode confidence and label stability are shown for the movement-mode and synthetic "
            "cognitive-proxy reporting factors only. The cognitive-proxy factor is derived from gap and burst texture; it is "
            "not a claim about real cognition, intent, or mental state."
        ),
        "latent_mode_recovery": (
            "Source factorial_pymdp_analysis_fixture.json validates the factorial lane and reports the cost of factorizing "
            "coupled likelihoods. The pymdp variational posterior is checked against an independent analytic mean-field "
            "solver, the mean-field-versus-exact marginal gap is shown separately, and recovery sharpness is plotted per "
            "factor. Synthetic software measurements, not empirical claims."
        ),
        "factorial_model_gate_matrix": (
            "Source factorial_pymdp_analysis_fixture.json groups losses by prediction target. The factorial "
            "report adds cell change and return status to the standard joint report. The switching-HMM "
            "diagnostic uses online Markov counts and the particle/state-space diagnostic uses a fixed "
            "mixture of Markov and persistence predictions. Both score spatial cells and use full-sample "
            "base rates on initial reports. Each panel has its own scale. Comparing performance requires "
            "the same target, information set and scored reports."
        ),
        "efe_location_frontier": (
            "Source efe_location_frontier.json measures the epistemic value of location on the synthetic fixture. "
            "The shuffled comparison counts metadata gains at least as large as the observed gain. The positive "
            "control uses the initial prior. The lower panel measures whether posterior entropy ever fell below "
            "threshold for each traveller. A concentrated belief can assign high probability to the wrong cell."
        ),
        "linkage_risk_frontier": (
            "Source linkage_risk_frontier.json measures aggregate re-link accuracy on the synthetic fixture under full-location "
            "and minimized-metadata regimes, with structure-null bands and a positive control showing the weak linker can "
            "detect injected identity structure. The output is a defensive minimization-risk statistic, never a per-person "
            "linkage product or real-population claim."
        ),
        "poisoning_robustness": (
            "Source poisoning_robustness.json compares reference surprise with a Markov-surprise baseline "
            "on one synthetic fixture. Points show mean AUC in A and paired differences in B. Lines through points "
            "span the central 95% of perturbation seeds. Only the full clean fit uses future reports. "
            "C shows the first seed's shuffled-label structure-null threshold. The positive control adds two "
            "nats to known teleport positives to check score ranking only."
        ),
        "privacy_frontier": _signature_caption(context.get("privacy_frontier_summary")),
        "hardened_anomaly_detection": (
            "Source hardened_anomaly_analysis.json compares surprise fitted on the full clean synthetic stream "
            "with an online cell-only Markov-surprise baseline. The first two probes replace cells while preserving "
            "speed. The third changes time, speed and burst together. The last carries the previous cell forward "
            "and zeros speed and burst. All rows remain present. Operating points are in the source file."
        ),
        "sota_leaderboard": (
            "Source sota_program_leaderboard.csv ranks every locked-split synthetic FractalRabbit row by mean next-cell "
            "predictive loss. Bootstrap whiskers share one loss axis; the annotation adds Brier score, ECE, top-1 accuracy, "
            "runtime, paired delta, one-sided p-value, and holdout-traveller count. Precision-return AIF and soft-filter AIF "
            "are scored beside switching HMM, particle, neural, attention, Markov, persistence, and base-rate comparators. "
            "The comparison is direct: active inference is scored directly, and the strongest fair baseline and blocked program "
            "gate remain visible."
        ),
        "aif_regime_map": (
            "Source aif_regime_sota_gate.json maps the separate regime-qualified synthetic search for active-inference "
            "advantage. Each cell is loss(strongest fair baseline) minus loss(best AIF-family candidate) for one "
            "synthetic regime and realization seed on a common signed scale; positive values favor AIF. Green rings mark traveller-clustered "
            "CI-separated wins that also clear the oracle floor. The side panel separates the local regime decision "
            "from the Holm count for the entire comparison family in multiplicity_ledger.json."
        ),
        "fair_inference": (
            "Source fair_inference.json compares mean next-cell loss and signed differences from the oracle. "
            "The curve subtracts recursive AIF loss from soft Markov loss without a return boost. "
            "The soft marginalization step normalizes the likelihood alone. The recursive filter also uses "
            "a fitted initial prior. Positive gaps favor that filter. The sweep varies emission and transition pseudocounts "
            "together while the observed cells stay fixed. The bars omit step bootstrap intervals because reports "
            "from the same traveller are dependent."
        ),
        "fair_power_regime": (
            "Source power_analysis.json compares return-boosted predictors on synthetic streams across traveller counts "
            "and smoothing levels. Each cell shows mean soft Markov loss minus recursive AIF loss in nats. "
            "Positive values favor recursive AIF. Within each draw and traveller count, smoothing varies emission "
            "and transition pseudocounts together while the observed cells stay fixed. Rings mark cells where the "
            "traveller-clustered interval lies above zero in every draw. Solid rings require at least four holdout "
            "travellers per draw. Dashed rings indicate too few clusters for a precise interval. The line separates "
            "ringed cells from the others."
        ),
        "multiplicity_ledger": (
            "Source multiplicity_ledger.json groups synthetic regime and lane comparisons after full-family adjustment. "
            "Each pair joins uncorrected and Holm-adjusted p-values, ordered by raw p within each group. "
            "Holm and Benjamini–Hochberg (BH) columns count adjusted p-values meeting the cutoff. "
            "The adjacent + gate columns additionally require individual clearance, including interval separation. "
            "Within-trajectory phase segments are outside this family."
        ),
        "confound_taxonomy": (
            "Source confound_taxonomy.json maps every apparent active-inference advantage this synthetic benchmark raised and then "
            "checked onto the confound class that explains it, with each entry marked as live-verified, documentation-verified, "
            "or explicitly unverified when the current external trace needed by the hook is absent. "
            "Markers sit on confound-class rows; diamonds flag confounds caught only by cross-vendor audit, and a star marks "
            "the single fair-by-construction surviving positive. The panel turns the project's pattern of dissolved naive wins "
            "into an auditable map rather than a performance result."
        ),
        "regime_mechanism_synthesis": (
            "Source regime_mechanism_synthesis.json shows mean strongest-fair minus AIF loss across synthetic draws. "
            "Each line spans the envelope of the per-draw traveller-clustered intervals, from the smallest lower "
            "limit to the largest upper limit. It can bridge disjoint intervals and has no pooled confidence level. "
            f"Model names, losses, confound checks and mobility refer to {draw_label} only. Color summarizes the "
            "direction, control results and Holm decision from multiplicity_ledger.json."
        ),
        "regime_switch_phase_diagnostic": _phase_caption(context),
        "privacy_utility_frontier": privacy_utility_caption,
        "privacy_utility_repeats": (
            "Source privacy_utility_frontier_repeats.json pairs the finest and coarsest excess utility for each "
            "synthetic input. Totals include the configured fixture and each completed variance draw. Copies "
            "count toward completion but add no distinct input. The first two decisions test whether utility "
            "and event uniqueness never rose across "
            "all coarsening steps. The third asks whether any grid met the minimum-collection criterion. "
            "The repeated-draw stability criterion requires complete data, distinct inputs and both trends on every "
            "input. A completed audit can fail that criterion. Missing measurements are marked unavailable."
        ),
        "synthetic_task_utility_privacy": (
            "Source synthetic_task_utility_privacy.json tests fixture grids against the utility floor and "
            "event uniqueness risk ceiling. Synthetic release-utility wording is blocked unless both thresholds clear. "
            "Co-travel, recoverability and linkage statistics provide context and may come from different inputs."
        ),
        "model_comparison_under_noise": (
            "Source model_comparison_leaderboard.json ranks implemented predictors by mean loss on the locked "
            "synthetic noisy-emission FractalRabbit lane. Whiskers describe marginal loss intervals. The paired "
            "traveller-clustered interval compares the strongest non-AIF loss minus the best AIF loss only when "
            "both names match the measured pair. An interval that includes zero leaves direction unresolved. "
            "Shading identifies belief-marginalizing methods. The dashed line marks uniform chance and the dotted "
            "line marks the best non-belief loss."
        ),
        "aif_deepening_candidates": (
            "Source aif_deepening_candidates.json tracks active-inference deepening surfaces by predictive admission: "
            "factorial tensor provenance, multiscale soft-belief backoff, and online adaptation. Rows show whether each "
            "surface has entered the locked Candidate.predict(PredictContext) protocol and whether any predictive gate "
            "clears. Online adaptation is now a scored candidate that improves the fixed AIF ablation but not the "
            "predeclared online-base-rate comparator; audit-only rows remain visible so tensor, EFE, and VFE ideas cannot "
            "substitute for prediction."
        ),
        "dataflow": (
            "From the figure generator and from source pipeline modules, this panel summarizes the rendered artifact dataflow: pinned "
            "simulator or checked fixture, evidence-model artifacts, dual inference lanes, claim-gate artifacts, figure registry, "
            "and manuscript variables. Every drawn box resolves to an auditable local artifact, so the reader can trace claims "
            "without trusting prose alone."
        ),
    }


def _caption_contracts(
    fractal_support: str, privacy_utility_support: str
) -> dict[str, tuple[str, str]]:
    return {
        "evidence_atlas": (
            "front-loaded orientation to the artifact-bound synthetic evidence chain and safety guardrails",
            "surveillance readiness, real-map inference, operational tasking, or empirical mobility validation",
        ),
        "waypoint_paths": (
            "inspection of sparse report ordering and coverage gaps",
            "continuous-track reconstruction, surveillance, or empirical mobility inference",
        ),
        "spatial_bins": (
            "the fixed synthetic analysis-cell boundary used by the tensors",
            "geographic interpretation of places or real-world map validity",
        ),
        "spatial_resolution_frontier": (
            "the grid-selection guardrail for observed-location fit and metadata-only recovery",
            "promotion of no-location recovery beyond the artifact frontier",
        ),
        "reporting_bursts": (
            "the synthetic reporting-process texture used by later missingness gates",
            "a behavioral account of real reporting cadence",
        ),
        "speed_categories": (
            "the derived kinematic evidence channel used by the deep-latent lane",
            "ground-truth claims about unobserved movement between reports",
        ),
        "transition_heatmap": (
            "normalization and sparsity checks for the synthetic B-tensor surface",
            "external movement-model validation",
        ),
        "likelihood_panels": (
            "the likelihood-audit boundary for location, time, speed, and burst modalities",
            "empirical sensor validation or independence claims outside the configured approximation",
        ),
        "posterior_entropy": (
            "reference-filter surprise and uncertainty diagnostics over synthetic reports",
            "proof of real trajectory reconstruction",
        ),
        "policy_proxy": (
            "candidate-control separability under the proxy scoring rule",
            "operational control advice or controller validation",
        ),
        "candidate_scores": (
            "recomputable closed-loop candidate ranking inside the fixture lane",
            "external simulator performance leadership",
        ),
        "negative_controls": (
            "artifact-level falsification checks for destroyed or degenerate structure",
            "empirical mobility evidence",
        ),
        "pymdp_agreement": (
            "implementation agreement and policy-induced prior divergence diagnostics",
            "a state-of-the-art performance claim",
        ),
        "pymdp_diagnostics": (
            "interpretability of the real pymdp lane through VFE, EFE, policy, and runtime surfaces",
            "predictive-performance leadership",
        ),
        "state_recovery": (
            "synthetic-truth recovery sanity checks and calibration handoff",
            "empirical validity",
        ),
        "sparsity_recovery": (
            "how recovery and uncertainty change under fixture-lane report thinning",
            "population generalization across real sampling regimes",
        ),
        "calibration": (
            "calibration floors, null hierarchy, and persistence-relative skill checks",
            "promotion of by-construction location wins as substantive recovery",
        ),
        "anticipatory": (
            "gap-filling skill or bounded nulls against the persistence oracle",
            "claims that propagation predicts real hidden paths",
        ),
        "efe_decomposition": (
            "the separation of epistemic and pragmatic value in synthetic active sensing",
            "a robust collection or sensing recommendation",
        ),
        "anomaly_detection": (
            "predictive surprise under injected synthetic routine breaks",
            "deployment-ready anomaly detection",
        ),
        "recoverability_frontier": (
            "oversight-positive accounting of recovery versus minimization",
            "claims about real populations or individual recoverability",
        ),
        "return_structure": (
            "whether return features merit promotion to a candidate prior",
            "a hidden behavioral law of movement",
        ),
        "variance_bands": (
            "sensitivity of key diagnostics across synthetic-generator reruns",
            "population confidence intervals",
        ),
        "upstream_sensitivity": (
            "explicit blocking or comparison of buildable upstream simulator commits",
            "silent robustness to upstream drift",
        ),
        "fractal_dimension_sweep": (
            fractal_support,
            "estimation of real-mobility fractal dimension",
        ),
        "circadian_phase_signal": (
            "phase-conditioned prior candidacy against a permuted-phase null",
            "a behavioral circadian claim",
        ),
        "sequence_baselines": (
            "next-cell losses for the prequential baseline ladder",
            "pymdp predictive leadership or comparisons with joint report losses",
        ),
        "missingness_model": (
            "reporting-process structure against pooled and permuted nulls",
            "claims about real nonresponse behavior",
        ),
        "model_gate_matrix": (
            "lane readiness for promoted fixture and external evidence families",
            "treating unavailable external lanes as failures or successes",
        ),
        "m10_forward_gates": (
            "current M10+ synthetic gate outcomes including honest nulls",
            "stale or empirical simulator-validation conclusions",
        ),
        "factorial_pymdp_modes": (
            "factor-specific posterior diagnostics in the factorial pymdp lane",
            "claims about real cognition, intent, or mental state",
        ),
        "latent_mode_recovery": (
            "mean-field agreement, exact-marginal gap, and factor recovery costs",
            "empirical latent-mode validation",
        ),
        "factorial_model_gate_matrix": (
            "synthetic loss diagnostics grouped by prediction target",
            "a ranking across different targets or state-of-the-art predictive performance",
        ),
        "efe_location_frontier": (
            "the epistemic value and positive-control boundary for location minimization",
            "a collection recommendation",
        ),
        "linkage_risk_frontier": (
            "defensive aggregate relink-risk accounting under minimization",
            "per-person linkage, tasking, or real-population inference",
        ),
        "poisoning_robustness": (
            "defensive comparison of surprise scores under synthetic corruptions",
            "generalized robustness assurance",
        ),
        "privacy_frontier": (
            "synthetic minimization accounting for unicity and co-travel coincidence risk",
            "association tasking or claims about real people",
        ),
        "hardened_anomaly_detection": (
            "harder synthetic routine-break checks against an online Markov-surprise baseline",
            "deployment-ready anomaly monitoring",
        ),
        "sota_leaderboard": (
            "a direct locked-split SOTA-program comparison that includes active inference and the strongest fair baselines on the same FractalRabbit lane",
            "a global state-of-the-art performance claim, operational tasking, or real-mobility validity",
        ),
        "aif_regime_map": (
            "a regime-local synthetic search for where AIF-family belief marginalization beats the strongest implemented fair baseline with clustered-CI separation",
            "global SOTA, external simulator SOTA, empirical transfer, operational readiness, or real-mobility validation",
        ),
        "fair_inference": (
            "a comparison of soft marginalization with recursive filtering using a fitted initial prior under joint smoothing",
            "a state-of-the-art claim, an oracle-access result, a test of injected observation errors, or real-mobility validity",
        ),
        "partial_observability": (
            "a fair-by-construction isolation of the genuine partial-observability regime where belief marginalization beats committing to a point estimate under a known noisy emission, zero at zero noise and growing monotonically with it",
            "active-inference-specific superiority, a state-of-the-art claim, an advantage under full observability, or real-mobility validity",
        ),
        "fair_power_regime": (
            "a traveller-clustered comparison of how the loss gap varies with sample size and joint smoothing",
            "a blanket state-of-the-art claim, a test of injected observation errors, or real-mobility validity",
        ),
        "multiplicity_ledger": (
            "a multiplicity audit reporting how many directional comparisons survive Holm and Benjamini-Hochberg correction across the deterministically enumerated family",
            "a state-of-the-art claim, an oracle-beating result, or a real-mobility claim",
        ),
        "confound_taxonomy": (
            "an auditable map of which confound class explains each dissolved active-inference advantage and which catches required cross-vendor review",
            "a state-of-the-art claim, an operational capability, or a real-mobility claim",
        ),
        "regime_mechanism_synthesis": (
            "a per-regime mean, an envelope of per-draw intervals, a Holm decision and single-draw confound and mobility checks",
            "a state-of-the-art claim, a global or operational capability, or a real-mobility claim",
        ),
        "regime_switch_phase_diagnostic": (
            "a structural, per-movement-phase breakdown of an AIF-vs-fair-baseline loss on one regime, showing whether the loss is uniform or concentrated across phase segments",
            "a state-of-the-art claim, an operational capability, or a real-mobility claim",
        ),
        "privacy_utility_frontier": (
            privacy_utility_support,
            "a state-of-the-art claim, association over real people, or a real-mobility claim",
        ),
        "privacy_utility_repeats": (
            "a repeated synthetic privacy-utility audit with explicit unavailable-row accounting",
            "repeat-stability wording when required realization rows are missing, empirical privacy evidence, or real-mobility claims",
        ),
        "synthetic_task_utility_privacy": (
            "a thresholded synthetic task-utility/privacy screen that blocks release-utility wording unless utility and privacy thresholds jointly clear",
            "release utility, operational usefulness, privacy guarantees, or real-world utility claims when the joint gate is blocked",
        ),
        "model_comparison_under_noise": (
            "a within-regime ranking under noisy synthetic emissions and the direction of a matched paired contrast",
            "a global state-of-the-art claim, an oracle-beating result, or a real-mobility claim",
        ),
        "aif_deepening_candidates": (
            "a predictive-admission map where online adaptation is scored while factorial and multiscale surfaces remain audit-only",
            "predictive improvement, SOTA promotion, or operational claims from EFE, VFE, tensor, or adaptation surfaces alone",
        ),
        "dataflow": (
            "traceability from simulator boundary through generated manuscript variables",
            "trust in prose without artifacts",
        ),
    }


def _registry_entries(
    files: dict[str, str],
    run_name: str | Path,
    context: dict[str, object],
    privacy_utility_summary: dict[str, object],
    fractal_dimension_summary: dict[str, object],
) -> list[FigureRegistryEntry]:
    """Resolve the caption and evidence tables once for the entire run."""
    privacy_caption, privacy_support = _privacy_claim(privacy_utility_summary)
    captions = _captions(context, privacy_caption)
    sources = _source_paths(run_name)
    contracts = _caption_contracts(
        _fractal_support(fractal_dimension_summary), privacy_support
    )
    entries = []
    for key, filename in files.items():
        support, boundary = contracts[key]
        caption = f"{captions[key]} Evidence: {support}. Boundary: {boundary}."
        entries.append(
            FigureRegistryEntry(
                key=key,
                filename=filename,
                caption=caption,
                alt_text=caption,
                source=sources[key],
                data_derived=key != "dataflow",
            )
        )
    return entries


def _registry_entry(
    key: str,
    filename: str,
    run_name: str | Path,
    context: dict[str, object],
    privacy_utility_summary: dict[str, object],
    fractal_dimension_summary: dict[str, object],
) -> FigureRegistryEntry:
    """Return one record using the same caption contracts as a full render."""
    return _registry_entries(
        {key: filename},
        run_name,
        context,
        privacy_utility_summary,
        fractal_dimension_summary,
    )[0]
