# Methods: Artifact-First POMDP Benchmarking on Synthetic Waypoints {#sec:methodology}

## The Research Loop Writes Evidence Before Claims {#sec:methodology-artifact-loop}

The pipeline is organized as a closed research loop rather than a one-shot parser, following reproducible-computational-research practice that keeps inputs, scripts, intermediates, and software identifiers inspectable [@sandve2013reproducible; @wilson2017good_enough; @smith2016software_citation]. After the opening evidence atlas in [@fig:evidence-atlas], this section narrows the same story to its artifact contract: a configured run resolves a FractalRabbit-compatible CSV, validates and sorts waypoint rows, derives categorical observations, constructs normalized POMDP tensors, filters latent spatial-state beliefs, scores inference quality, and ranks the next simulator candidate.

![{{FIG_CAPTION_DATAFLOW}}](../../output/figures/dataflow.png){#fig:dataflow width={{FIGURE_WIDTH}}%}

[@fig:dataflow] is generated from the source pipeline modules and summarizes the artifact contract as five columns: an input boundary (the pinned generator or fixture CSV, yielding only waypoint observations), an evidence model (discretized categorical features and tensor summaries), the inference lanes (the reference Bayes-filter trace and the pymdp trace), the claim gates (null and risk artifacts), and the reader handoff (the figure registry and manuscript variables). No step in this pipeline imports private simulator internals or real-world mobility labels.

## The Default Configuration Defines the Tensor Surface {#sec:methodology-default-config}

The default configuration uses the `{{SPATIAL_DISCRETIZER}}` spatial discretizer with {{SPATIAL_BIN_COUNT}} bins per axis, {{TIME_BIN_COUNT}} time-of-day bins, speed thresholds {{SPEED_THRESHOLDS}} km/day, burst rule `{{BURST_RULE}}`, and controls {{CONTROL_NAMES}}. The emitted POMDP likelihood tensors have shapes {{TENSOR_A_SHAPES}}, while the transition tensor has shape {{TENSOR_B_SHAPE}}.

## Estimands, Information Sets, and Fairness {#sec:methodology-estimands}

The primary estimand is the mean paired difference in held-out next-cell log loss for predictors evaluated on the same synthetic split. Training and holdout travellers are disjoint. In the partial-observability experiment, the transition matrix is fitted on training travellers and the emission channel is specified by design. In the separate online comparisons, predictors may update from earlier reports after scoring. The persistence comparator receives the previous true cell and therefore has privileged information when observations are noisy ([@sec:results-recovery-calibration]).

Fair predictors share the observations, candidate cells, scoring rule and reporting protocol. The partial-observability comparison also fixes the transition matrix and changes only whether the predictor propagates a point estimate or the full posterior. The broader benchmark allows different models and learning rules. The locked comparisons use predictive loss on held-out reports ([@sec:formal-partial-observability]). Variational and expected-free-energy diagnostics help interpret the model. Bootstrap intervals, independent generator draws and multiplicity checks qualify the claims. The optional external simulator has separate provenance and produces synthetic observations.

## Statistical Procedures Are Pinned Before Any Verdict {#sec:methodology-statistics}

For each directional comparison in the multiplicity family, we compute paired loss differences on the same held-out synthetic reports [@diebold1995predictive_accuracy]. We resample whole travellers with replacement to preserve dependence within each trajectory, pool the selected step losses and form a two-sided 95% percentile interval for the mean paired difference [@efron1994bootstrap; @field2007clustered_bootstrap; @cameron2015cluster]. We calculate the one-sided bootstrap p-value $(1+\#\{\bar d^{*}_b \le 0\})/(B+1)$ from the same draws. The tests use different tails. A small one-sided p-value can accompany an interval that still includes zero. The ledger uses the comparison's own interval-based decision for individual clearance. A corrected result must also meet the adjusted p-value threshold. We assess the soft-versus-hard partial-observability comparison separately by replication across independent generator draws ([@sec:results-multiplicity]).

The canonical regime search uses B = {{AIF_REGIME_N_BOOT}} resamples per comparison and a synthetic population of {{AIF_REGIME_TRAVELLER_COUNT}} travellers. Each regime enters the family at the largest one-sided p-value across its {{AIF_REGIME_N_REALIZATIONS}} realizations. We apply the same aggregation rule separately to the diagnostic repetitions. The cross-generator lanes use B = {{SOTA_LANE_N_BOOT}}. We apply Holm–Bonferroni at significance level {{MULTIPLICITY_ALPHA}} and report Benjamini–Hochberg at q = {{MULTIPLICITY_FDR_Q}} as a secondary analysis [@holm1979sequential; @benjamini1995fdr]. The smallest reportable p-value, {{MULTIPLICITY_P_FLOOR}}, lies below the Bonferroni threshold of {{MULTIPLICITY_BONFERRONI_THRESHOLD}} for this family. These measures describe variation under the synthetic study design. They do not establish population effects or field performance.

## Roadmap Analyses Run as Executable Gates {#sec:methodology-roadmap-stages}

The current study treats roadmap ideas as executable stages rather than prose promises. The fractal-dimension sweep in [@sec:fractal-dimension-control], the circadian-phase prior gate in [@sec:program-extensions], the sequence and reporting-process gates in [@sec:results-sequence-reporting-gates], and the benchmark matrix in [@sec:pymdp-performance-interpretability] all write JSON artifacts before figures and manuscript variables are generated.

This ordering is intentional: an idea enters the manuscript as a gate, then a generated artifact, and only then a bounded claim if the artifact clears its own nulls. That keeps speculative directions separate from promoted claims while still advancing the research program, and it makes claim review possible without relying on prose memory.
