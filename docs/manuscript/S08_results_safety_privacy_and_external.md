# Supplementary S8 - Safety and Privacy Analyses Stay Synthetic Risk Proxies {#sec:results-factorial-safety-privacy-external}

This supplement covers multi-factor pymdp interpretability, location-minimization and linkage-risk safety gates, privacy-utility analysis, and external-lane run evidence — diagnostic and data-governance surfaces underpinning the honest-negative thesis.

## Factorial pymdp Diagnostics Expose Modes Without Cognitive Claims {#sec:factorial-pymdp-latent-modes}

The single-factor lanes treat the latent cell as the only hidden variable. The factorial pymdp lane adds interpretable structure: across its `{{FACTORIAL_PYMDP_FACTOR_COUNT}}` hidden factors — the spatial cell, a movement mode, and a synthetic reporting mode — it factorizes the generative model so that movement texture and report-timing texture are inferred as separate, inspectable posteriors. The reporting-mode factor is a synthetic reporting-process construct derived from gap and burst structure; it represents `{{FACTORIAL_PYMDP_BOUNDARY}}`, not a behavioral or psychological claim. [@fig:factorial-pymdp-modes] shows the per-factor posterior entropy and the movement and reporting-mode confidence and label stability.

[@fig:latent-mode-recovery] separates implementation agreement from approximation error on the fixture [@jordan1999variational_methods; @blei2017variational_inference]. On {{FACTORIAL_PYMDP_VALIDATED_ROWS}} checked reports, pymdp and the independent mean-field solver received matched priors. Their maximum absolute difference in marginal probability was {{FACTORIAL_PYMDP_MATCHED_PRIOR_DELTA}}. Across all {{FACTORIAL_PYMDP_TOTAL_ROWS}} reports, the maximum absolute difference between analytic mean-field and exact joint-posterior marginals was {{FACTORIAL_PYMDP_MEAN_FIELD_EXACT_GAP}}. Both calculations use the same factorized prior at each step.

In the state-validation mode the analytic solver supplies the trajectory. Only the checked subset receives library state inference. On unchecked rows predictive loss fills the variational-free-energy field. The fixture record in `output/runs/factorial_pymdp_analysis_fixture.json` reports {{FACTORIAL_PYMDP_POLICY_STEPS}} policy evaluations. A run with no policy evaluations supplies no evidence about policy choice or expected free energy.

The entries in [@fig:factorial-model-gate-matrix] and [@tbl:factorial-pymdp] describe different tasks. The factorial filter scores six observation modalities and reports mean predictive loss {{FACTORIAL_PYMDP_MEAN_PREDICTIVE_LOSS}} nats. The single-factor reference and library filters score four modalities. The cell-only diagnostics use initial base rates estimated across the sample. The row labelled `switching_hmm` uses an online Markov calculation ({{FACTORIAL_PYMDP_SWITCHING_HMM_LOSS}} nats), and `particle_state_space` uses a fixed mixture of persistence and Markov predictions ({{FACTORIAL_PYMDP_PARTICLE_LOSS}} nats). These labels do not establish full implementations of the corresponding model families [@zucchini2016hmm_time_series; @doucet2001smc; @arulampalam2002particle_filters]. The performance gate reports `{{FACTORIAL_PYMDP_GATE}}`. A ranking requires the same prediction target, available observations and scored rows. No performance advantage follows from subtracting these losses.

{{FACTORIAL_PYMDP_TABLE}}

: Prediction targets and diagnostics from `factorial_pymdp_analysis_fixture.json`. Entries with different targets cannot be ranked by loss. {#tbl:factorial-pymdp}

![{{FIG_CAPTION_FACTORIAL_PYMDP_MODES}}](../../output/figures/factorial_pymdp_modes.png){#fig:factorial-pymdp-modes width={{FIGURE_WIDTH}}%}

![{{FIG_CAPTION_LATENT_MODE_RECOVERY}}](../../output/figures/latent_mode_recovery.png){#fig:latent-mode-recovery width={{FIGURE_WIDTH}}%}

![{{FIG_CAPTION_FACTORIAL_MODEL_GATE_MATRIX}}](../../output/figures/factorial_model_gate_matrix.png){#fig:factorial-model-gate-matrix width={{FIGURE_WIDTH}}%}

## Location-Minimization and Integrity Gates Stay Oversight-Positive {#sec:results-location-risk-integrity}

The location, linkage and integrity comparisons below use the synthetic fixture. The corresponding simulator results in `output/runs/forward_gates_summary.json` can have different verdicts. Check both the gate and the input before comparing values across analyses.

In [@fig:efe-location-frontier], location accounts for {{EFE_LOCATION_SHARE}} of the measured joint information gain. The fraction of shuffles matching or exceeding the observed metadata gain is {{EFE_METADATA_NULL_P}}. Without location, the fraction of travellers whose posterior entropy ever fell below threshold is {{EFE_RESIDUAL_WITHOUT_LOCATION}}. This measures belief concentration without checking the true cell. The fixture verdict is `{{EFE_LOCATION_VERDICT}}`.

![{{FIG_CAPTION_EFE_LOCATION_FRONTIER}}](../../output/figures/efe_location_frontier.png){#fig:efe-location-frontier width={{FIGURE_WIDTH}}%}

The linkage-risk frontier in [@fig:linkage-risk-frontier] measures aggregate synthetic traveller re-linkability under minimization regimes. Full location has linkage {{LINKAGE_LOCATION_LINKAGE}} and verdict `{{LINKAGE_RISK_VERDICT}}`; the no-location regime exceeds its structure-null band: {{LINKAGE_NO_LOCATION_EXCEEDS_NULL}}. This is a defensive data-minimization statistic over synthetic IDs, not a matcher, re-identification product, formal privacy mechanism, or real-population claim [@demontjoye2013unique; @dwork2006differential_privacy; @buchholz2024trajectory_privacy_sok].

![{{FIG_CAPTION_LINKAGE_RISK_FRONTIER}}](../../output/figures/linkage_risk_frontier.png){#fig:linkage-risk-frontier width={{FIGURE_WIDTH}}%}

In [@fig:poisoning-robustness], both models score each synthetic report before updating their counts. They process reports in stored traveller order, retaining counts across travellers and resetting the individual history at each start. This order can differ from a chronological replay across travellers. The test fixes the categories before altering cells. The reference retains time, burst and speed categories, including speed derived from the original coordinates. The Markov baseline sees only cells. The comparison therefore measures consistency on fixed categories and cannot isolate the effect of the inference algorithm.

The fixture verdict in `output/runs/poisoning_robustness.json` is `{{POISONING_VERDICT}}`. The mid-rate teleport AUC is {{POISONING_TELEPORT_AUC}}. The reference clears the teleport criterion only when its lower AUC percentile exceeds Markov's upper percentile (indicator {{POISONING_GROSS_DETECTED}}). The cyclic shift wraps the last column to the first, so it can move a report across the grid. Its indicator records failure to clear the same criterion ({{POISONING_SUBTLE_NULL}}). These central percentile ranges describe injection seeds on a fixed stream. The artifact also reports the range of within-seed AUC differences. Neither comparison estimates uncertainty across populations.

The shuffled-label controls use the first injection seed at the middle rate. The positive control raises scores at known altered teleport steps. This checks score ranking, which can already exceed the shuffled threshold before the spike. It does not estimate the detector's power.

![{{FIG_CAPTION_POISONING_ROBUSTNESS}}](../../output/figures/poisoning_robustness.png){#fig:poisoning-robustness width={{FIGURE_WIDTH}}%}

## Privacy Frontier and External Evidence Do Not Certify Deployment {#sec:results-privacy-external}

The signature comparison in [@fig:privacy-frontier] uses [@eq:privacy-frontier] and the observations identified in `output/runs/privacy_frontier_analysis.json`. Unicity is {{PRIVACY_FRONTIER_ALL_UNICITY}} with cell and time and {{PRIVACY_FRONTIER_NO_LOCATION_UNICITY}} with time, speed and burst. In the latter representation, the fraction of pairs sharing a code is {{PRIVACY_FRONTIER_NO_LOCATION_COTRAVEL}}. These synthetic summaries cannot establish associations between people or certify privacy [@buchholz2024trajectory_privacy_sok; @bouras2026privacy_eval; @cherigui2026synthetic_trajectory_dual].

![{{FIG_CAPTION_PRIVACY_FRONTIER}}](../../output/figures/privacy_frontier.png){#fig:privacy-frontier width={{FIGURE_WIDTH}}%}

![{{FIG_CAPTION_HARDENED_ANOMALY_DETECTION}}](../../output/figures/hardened_anomaly_detection.png){#fig:hardened-anomaly-detection width={{FIGURE_WIDTH}}%}

The anomaly analysis in [@fig:hardened-anomaly-detection] uses {{HARDENED_ANOMALY_SOURCE}}. The reference fits the entire clean stream. The online Markov comparator in [@eq:markov-surprise] sees only cells in the altered stream. Both training history and features differ. The artifact key `speed_regime_shift` replaces cells at random and leaves speed unchanged. Its reference AUC is {{HARDENED_ANOMALY_SPEED_VFE_AUC}} versus {{HARDENED_ANOMALY_SPEED_MARKOV_AUC}} for Markov. The `preferred_set_drift` key substitutes rare cells and yields reference AUC {{HARDENED_ANOMALY_DRIFT_VFE_AUC}}.

Changing time, speed and burst together leaves the Markov input unchanged. This probe gives reference AUC {{HARDENED_ANOMALY_TIMING_VFE_AUC}} and Markov AUC {{HARDENED_ANOMALY_TIMING_MARKOV_AUC}}. The missingness proxy carries the previous cell forward and zeros speed and burst, retaining every row. Operating points are in `output/runs/hardened_anomaly_analysis.json`. These probes have no recorded positive-control decision in that artifact.

{{POISONING_LANE_SUMMARY}}

The sensitivity analysis fits the reference to the entire undamaged stream, including later reports. This changes both the time span and the quality of the training data. The locked benchmark requires the reference to clear the teleport and label-flip criteria and all controls under both protocols. The simulator comparison is available in `output/runs/poisoning_robustness_external.json` only when that analysis ran. These synthetic results do not establish real-world detection performance.

The external stochastic lane reports “{{EXTERNAL_RUN_STATUS}}” for the synthetic study. This field reflects the contents of `output/runs/fractalrabbit_external/metrics.json`. A fixture study can retain that file from an earlier run. To attribute values to a particular invocation, compare the metrics and observation digests in its provenance manifest with the corresponding study report ([@sec:simulator-pinned-contract]). The forward gates record separately whether current simulator output entered their comparisons ([@sec:results-forward-gates]).

The retained fields describe the waypoint count ({{EXTERNAL_OBSERVATION_COUNT}}), traveller count ({{EXTERNAL_TRAVELLER_COUNT}}) and spatial-cell count ({{EXTERNAL_LATENT_STATE_COUNT}}). The reference filter reports mean predictive loss ({{EXTERNAL_MEAN_PREDICTIVE_LOSS}}), mean posterior entropy ({{EXTERNAL_MEAN_POSTERIOR_ENTROPY}}) and holdout mean predictive loss ({{EXTERNAL_HOLDOUT_MEAN_PREDICTIVE_LOSS}}), all in nats when available. Mean posterior mass on the true cell ({{EXTERNAL_RECOVERY_REFERENCE_MASS}}) measures recovery. The joint predictive skill score ({{EXTERNAL_REFERENCE_SKILL_SCORE}}) compares predictive loss with the uniform-chance loss. The external base run in the full-study driver uses the reference engine alone. The matched-prior pymdp comparison (maximum absolute posterior difference, {{EXTERNAL_PYMDP_EXACT_DELTA}}) requires a run that also executes pymdp. An unavailable difference supplies no evidence of agreement.

The place summaries require an aligned companion file. They report the number of distinct places ({{EXTERNAL_PLACE_COUNT}}), the fraction of those places reported more than once ({{EXTERNAL_PLACE_REVISIT_RATE}}) and mean reports per place ({{EXTERNAL_PLACE_REPORTS_PER_PLACE}}). The separately retained sensitivity summary counts all variants ({{EXTERNAL_SENSITIVITY_RUN_COUNT}} recorded runs). Its replicate range in mean predictive loss ({{EXTERNAL_REPLICATE_DISPERSION}}, in nats when available) uses only the repeated base settings and requires multiple replicates. A missing summary contributes no recorded runs. These diagnostics concern synthetic simulator output and cannot establish empirical mobility validity.

## The Privacy-Utility Frontier Shows What Survives Minimization {#sec:results-privacy-utility}

The grid experiment in [@fig:privacy-utility-frontier] returns to the canonical fixture. Its risk measure is event uniqueness. The earlier signature analysis in [@sec:results-privacy-external] measures distinct traveller signatures and pair coincidence and can use a different input. Predictive utility is reported on a resolution-fair, shuffle-corrected axis — bits of next-location pinned beyond chance (`log2(n_states)` minus the loss in bits), minus a label-shuffle static-occupancy floor — because two confounds otherwise make a naive utility axis dishonest: a coarser grid is intrinsically easier to predict (target cardinality), and even a temporally-shuffled predictor scores on a peaked occupancy marginal. Controlling both, the endpoint comparison moves from {{PRIVACY_UTILITY_FINEST_EXCESS}} bits and {{PRIVACY_UTILITY_FINEST_REID}} event-uniqueness risk at the finest grid to {{PRIVACY_UTILITY_COARSEST_EXCESS}} bits and {{PRIVACY_UTILITY_COARSEST_REID}} risk at the coarsest grid, while withholding location entirely drives surviving location utility to zero by construction. The joint monotonicity test asks whether the full-grid ladder is monotone on both axes. A qualifying grid alone cannot resolve that question. The risk metric is a proxy over generated identifiers and supplies no formal privacy guarantee [@sweeney2002kanonymity; @dwork2006differential_privacy; @buchholz2024trajectory_privacy_sok; @deng2025mirage; @kapp2024synthetic_mobility_utility].

The **minimum-collection operating point** is the coarsest tested grid with utility at least {{MINCOLLECT_UTILITY_FLOOR}} bits and risk strictly below {{MINCOLLECT_RISK_CEILING}}. The fixture's `output/runs/privacy_utility_frontier.json` records whether a point qualifies ({{MINCOLLECT_FOUND}}), the selected grid ({{MINCOLLECT_REGIME}}), its excess utility ({{MINCOLLECT_EXCESS_UTILITY}} bits) and event uniqueness ({{MINCOLLECT_REID}}). A source-positive result applies only to the stated prediction task and grid ladder. A threshold failure means the tested grids supplied no qualifying point. Neither outcome establishes privacy protection or utility under a different observation process [@gdpr2016; @nist2020privacy; @sweeney2002kanonymity].

![{{FIG_CAPTION_PRIVACY_UTILITY_FRONTIER}}](../../output/figures/privacy_utility_frontier.png){#fig:privacy-utility-frontier width={{FIGURE_WIDTH}}%}

The repeated-draw audit in [@fig:privacy-utility-repeats] counts the canonical fixture alongside the available variance realizations. It reports {{PRIVACY_UTILITY_REPEATS_COMPLETED}} completed inputs and {{PRIVACY_UTILITY_REPEATS_UNAVAILABLE}} unavailable realizations. Among completed inputs, {{PRIVACY_UTILITY_REPEATS_MONOTONE}} satisfy the joint monotonicity test and {{PRIVACY_UTILITY_REPEATS_MINIMUM}} yield a minimum-collection operating point. A draw can satisfy the operating-point criterion even when its full grid ladder fails monotonicity.

The study generates the variance realizations before the repeat audit. For `output/runs/privacy_utility_frontier_repeats.json`, check the recorded source hashes, distinct draw count and completeness alongside the two decisions. Unavailable rows count toward neither outcome. Identical inputs establish reproducibility of processing and cannot serve as independent draws. A later replay on newly available files has its own evidence and cannot retroactively complete an earlier study.

![{{FIG_CAPTION_PRIVACY_UTILITY_REPEATS}}](../../output/figures/privacy_utility_repeats.png){#fig:privacy-utility-repeats width={{FIGURE_WIDTH}}%}

In [@fig:synthetic-task-utility-privacy], {{TASK_PRIVACY_JOINT_OPERATING_POINTS}} fixture grids satisfy both the predictive utility floor and the event uniqueness ceiling. The recorded decision on conditional release-utility wording is {{TASK_PRIVACY_RELEASE_UTILITY_ALLOWED}}. The co-travel, recoverability and linkage measurements in `output/runs/synthetic_task_utility_privacy.json` provide context only. They may come from different synthetic inputs and do not determine which grids qualify. This screen supplies no privacy or deployment certification.

![{{FIG_CAPTION_SYNTHETIC_TASK_UTILITY_PRIVACY}}](../../output/figures/synthetic_task_utility_privacy.png){#fig:synthetic-task-utility-privacy width={{FIGURE_WIDTH}}%}
