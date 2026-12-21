# Supplementary S7 - Program Extensions Add Gates, Not Promotion {#sec:results-robustness-sequence-model-gates}

This supplement holds the secondary result lanes — anticipatory gap-filling, expected-free-energy decomposition, program extensions, robustness probes, sequence baselines, and roadmap-gate verifications — that support but do not constitute the main-line findings ([@sec:results]).

## Robustness Artifacts Record Synthetic Realization Spread {#sec:results-roadmap-analyses}

The return-structure probe in [@fig:return-structure] applies [@eq:return-feature] and [@eq:return-entropy] only to moves between cells. The measured entropy reduction is {{RETURN_MOVE_ENTROPY_REDUCTION}} nats. The gate in `output/runs/return_structure_analysis.json` requires this reduction to meet the configured threshold and the persistence Brier loss to exceed its numerical floor. The resulting verdict is `{{RETURN_STRUCTURE_VERDICT}}`. The reported headroom ({{RETURN_PERSISTENCE_HEADROOM}}) clips the difference between the persistence and return-conditioned Brier losses at zero. This clipped difference and the signed Brier skill are descriptive. A candidate can qualify for further testing even when its headroom is zero.

The bands in [@fig:variance-bands] cover {{VARIANCE_REALIZATION_COUNT}} synthetic realizations. Gap-filling skill ranges from {{VARIANCE_GAP_FILL_LOW}} to {{VARIANCE_GAP_FILL_HIGH}}, with interquartile range {{VARIANCE_GAP_FILL_IQR_LOW}} to {{VARIANCE_GAP_FILL_IQR_HIGH}} and standard deviation {{VARIANCE_GAP_FILL_SD}}. The figure also reports the location-blind limit ([@sec:anticipatory]), withheld-location mass, occupancy error, anomaly AUC and the mission-weighted recovery difference ([@sec:program-extensions]). The location-blind skill can be arbitrarily negative as the persistence loss approaches zero from above ([@sec:anticipatory]). Interpret the bands as variation across synthetic draws, without assuming population coverage [@efron1994bootstrap]. The upstream comparison in [@fig:upstream-sensitivity] reports `{{UPSTREAM_SENSITIVITY_STATUS}}`. The comparison listed {{UPSTREAM_SENSITIVITY_ATTEMPTS}} candidate revisions and tried {{UPSTREAM_SENSITIVITY_EXECUTED}} of them. Execution stops at the first comparable result. A blocked build supplies no evidence of a version effect.

![{{FIG_CAPTION_RETURN_STRUCTURE}}](../../output/figures/return_structure.png){#fig:return-structure width={{FIGURE_WIDTH}}%}

![{{FIG_CAPTION_VARIANCE_BANDS}}](../../output/figures/variance_bands.png){#fig:variance-bands width={{FIGURE_WIDTH}}%}

![{{FIG_CAPTION_UPSTREAM_SENSITIVITY}}](../../output/figures/upstream_sensitivity.png){#fig:upstream-sensitivity width={{FIGURE_WIDTH}}%}

The implemented roadmap probes from [@sec:roadmap-implemented-now] extend that robustness layer. The fractal-dimension sweep in [@fig:fractal-dimension-sweep] varies the generator control introduced in [@sec:fractal-dimension-control]; its status is `{{FRACTAL_DIMENSION_SWEEP_STATUS}}`, the best predictive-loss dimension is {{FRACTAL_DIMENSION_BEST_LOSS_D}}, the highest revisit-rate dimension is {{FRACTAL_DIMENSION_REVISIT_D}}, and the predictive-loss sweep range is {{FRACTAL_DIMENSION_LOSS_LOW}} to {{FRACTAL_DIMENSION_LOSS_HIGH}}. The phase analysis in [@fig:circadian-phase-signal] reports gain {{CIRCADIAN_PHASE_GAIN}} over pooled occupancy, gain {{CIRCADIAN_PHASE_PERMUTED_GAIN}} in one illustrative permutation and maximum Jensen–Shannon separation {{CIRCADIAN_PHASE_MAX_JS}}. Across {{CIRCADIAN_PHASE_N_PERM}} permutations the gain and maximum separation have p-values {{CIRCADIAN_PHASE_GAIN_P}} and {{CIRCADIAN_PHASE_MAXJS_P}}, respectively. These probabilities describe the label-shuffle null. The candidate decision in `output/runs/circadian_phase_analysis.json` instead requires both the gain above the mean of the permutation distribution and the maximum separation to exceed their respective effect-size thresholds. The verdict is `{{CIRCADIAN_PHASE_VERDICT}}` and concerns only synthetic phase structure.

![{{FIG_CAPTION_FRACTAL_DIMENSION_SWEEP}}](../../output/figures/fractal_dimension_sweep.png){#fig:fractal-dimension-sweep width={{FIGURE_WIDTH}}%}

![{{FIG_CAPTION_CIRCADIAN_PHASE_SIGNAL}}](../../output/figures/circadian_phase_signal.png){#fig:circadian-phase-signal width={{FIGURE_WIDTH}}%}

## Sequence and Reporting Gates Strengthen the Nulls {#sec:results-sequence-reporting-gates}

The sequence ladder in [@fig:sequence-baselines] scores the next cell after each traveller's initial report [@dawid1984prequential]. The lowest recorded loss is {{SEQUENCE_BASELINE_BEST_LOSS}} nats for `{{SEQUENCE_BASELINE_BEST_MODEL}}`, with skill {{SEQUENCE_BASELINE_SKILL}} against the online base-rate null. Check the information available to each predictor in `output/runs/sequence_baseline_analysis.json`. The phase and metadata variants use current report context, and speed is derived from inter-report displacement. These differences constrain the interpretation of the ordering. The reference and single-factor `pymdp` filters score the joint observation vector, including initial reports ([@tbl:per-modality]). Subtracting those losses from a next-cell loss cannot estimate a performance gain. The cross-target gate status is `{{SEQUENCE_BASELINE_GATE}}`.

{{SEQUENCE_BASELINE_TABLE}}

: Prequential next-cell sequence baselines emitted by `sequence_baseline_analysis.json`. {#tbl:sequence-baselines}

![{{FIG_CAPTION_SEQUENCE_BASELINES}}](../../output/figures/sequence_baselines.png){#fig:sequence-baselines width={{FIGURE_WIDTH}}%}

The reporting-process gate in [@fig:missingness-model] asks whether sparse reporting itself has phase or traveller structure. Treating observation timing as ignorable requires explicit assumptions: classical missing-data theory conditions ignorability on the missingness mechanism, and irregular outcome-dependent observation can bias ordinary marginal analyses when visit intensity and the outcome process are associated [@rubin1976missing_data; @lin2004irregular_followup]. The synthetic gate scores {{MISSINGNESS_INTERVAL_COUNT}} positive inter-report intervals, defines short gaps from the generated interval distribution, and reports verdict `{{MISSINGNESS_VERDICT}}`. The short-gap rate is {{MISSINGNESS_SHORT_GAP_RATE}}, interval coefficient of variation is {{MISSINGNESS_INTERVAL_CV}}, phase gain over a pooled reporter is {{MISSINGNESS_PHASE_GAIN}}, traveller gain is {{MISSINGNESS_TRAVELLER_GAIN}}, combined phase-traveller gain is {{MISSINGNESS_COMBINED_GAIN}}, and permuted-phase gain is {{MISSINGNESS_PERMUTED_GAIN}}. It tests report timing in generated waypoints; it neither establishes ignorability nor characterizes real nonresponse behavior.

{{MISSINGNESS_TABLE}}

: Reporting-process log-loss gains emitted by `missingness_model_analysis.json`. {#tbl:missingness-model}

![{{FIG_CAPTION_MISSINGNESS_MODEL}}](../../output/figures/missingness_model.png){#fig:missingness-model width={{FIGURE_WIDTH}}%}

## Lane-Resolved Gates Keep Fixture and External Evidence Separate {#sec:results-model-gate-matrix}

The singleton sequence and reporting-process artifacts remain for backward compatibility, but the manuscript-facing comparison surface is now the lane-resolved model gate matrix. [@fig:model-gate-matrix] and [@tbl:model-gate-matrix] put fixture and external readiness side by side for the sequence-baseline ladder, the synthetic reporting-process gate, and the return-plus-phase prior gate. The matrix status is `{{MODEL_GATE_MATRIX_STATUS}}`; on the external lane the sequence gate is `{{MODEL_GATE_SEQUENCE_EXTERNAL_GATE}}`, the missingness verdict is `{{MODEL_GATE_MISSINGNESS_EXTERNAL_VERDICT}}`, and the return-plus-phase verdict is `{{MODEL_GATE_RETURN_PHASE_EXTERNAL_VERDICT}}`. If the external lane did not complete in the current invocation, the external cells render explicit `unavailable` statuses rather than stale numbers or numeric zeroes.

{{MODEL_GATE_MATRIX_TABLE}}

: Lane-resolved model gate matrix emitted by `model_gate_matrix.json`. {#tbl:model-gate-matrix}

![{{FIG_CAPTION_MODEL_GATE_MATRIX}}](../../output/figures/model_gate_matrix.png){#fig:model-gate-matrix width={{FIGURE_WIDTH}}%}

The return-plus-phase prior is the first concrete M9 model idea. In [@tbl:return-phase-prior], it compares pooled, phase-only, return-only, and return-plus-phase priors against persistence and permuted-phase nulls before promotion. The current canonical-lane verdict is `{{RETURN_PHASE_VERDICT}}`; the best model is `{{RETURN_PHASE_BEST_MODEL}}` with mean predictive loss {{RETURN_PHASE_BEST_LOSS}}, gain {{RETURN_PHASE_GAIN_VS_PERSISTENCE}} over persistence, and gain {{RETURN_PHASE_GAIN_OVER_PERMUTED}} over the permuted-phase comparator. A promoted verdict would justify adding the factor to the generative prior; an honest null keeps the manuscript from treating return and circadian texture as a model improvement merely because they are plausible.

{{RETURN_PHASE_TABLE}}

: Return-plus-phase prior gate emitted by `return_phase_prior_analysis.json`. {#tbl:return-phase-prior}

## Forward Gates Promote Only Bounded Synthetic Positives {#sec:results-forward-gates}

The forward gates in [@fig:m10-forward-gates] promote the deeper roadmap analyses from prototype claims into regenerated artifacts. The summary status is `{{FORWARD_GATE_STATUS}}`, with {{FORWARD_GATE_FIXTURE_COMPLETED_COUNT}} completed fixture gates; external rows are either current-lane evidence from the same full-study invocation or explicit `unavailable` records. The latent-regime HMM reports gate `{{LATENT_REGIME_HMM_GATE}}`, best honest held-out loss {{LATENT_REGIME_HMM_BEST_HELDOUT_LOSS}}, and overfit gap {{LATENT_REGIME_HMM_OVERFIT_GAP}} [@rabiner1989hmm; @zucchini2016hmm_time_series]. The neural sequence baseline reports `{{NEURAL_BASELINE_GATE}}`, with loss {{NEURAL_BASELINE_LOSS}} against particle/state-space loss {{NEURAL_BASELINE_PARTICLE_LOSS}} [@patterson2008state_space_movement; @doucet2001smc; @arulampalam2002particle_filters].

The learned-prior and reporting gates separate positives from nulls. The learned-stay-rate verdict is `{{LEARNED_STAY_RATE_VERDICT}}`; the best variant is `{{LEARNED_STAY_RATE_BEST_VARIANT}}`, with best-minus-particle difference {{LEARNED_STAY_RATE_DIFF}} and bootstrap interval {{LEARNED_STAY_RATE_CI_LOW}} to {{LEARNED_STAY_RATE_CI_HIGH}}. The held-out reporting-process verdict is `{{HELDOUT_REPORTING_VERDICT}}`, with runlen gain {{HELDOUT_REPORTING_RUNLEN_LOTO_GAIN}} on leave-one-traveller-out scoring and {{HELDOUT_REPORTING_RUNLEN_TEMPORAL_GAIN}} on the temporal split. Cross-generator transfer reports persistence as `{{CROSS_GENERATOR_PERSISTENCE_VERDICT}}`, particle-vs-hard-persistence as `{{CROSS_GENERATOR_PARTICLE_VERDICT}}`, and return structure as `{{CROSS_GENERATOR_RETURN_VERDICT}}`; this keeps broad mechanism language bounded to the two synthetic generators actually tested.

The table deliberately keeps lane disagreements visible rather than merging lanes: an external row that did not complete in the current invocation renders an explicit `unavailable` record instead of inheriting a fixture value or a stale prior-run number, and the manuscript conclusion follows the fixture-scoped token unless a current-run external result is explicitly named.

{{FORWARD_GATE_TABLE}}

: Promoted forward-gate summary emitted by `forward_gates_summary.json`. {#tbl:forward-gates}

![{{FIG_CAPTION_M10_FORWARD_GATES}}](../../output/figures/m10_forward_gates.png){#fig:m10-forward-gates width={{FIGURE_WIDTH}}%}

## Gap Filling Still Faces the Persistence Oracle {#sec:anticipatory}

The models fit the full sequence from the {{GAP_FILL_SOURCE}}, including the cells later masked during scoring. Both comparisons in `output/runs/anticipatory_analysis.json` use Brier skill, one minus the ratio of filter loss to persistence loss, so positive skill means lower loss than persistence.

In **gap filling**, persistence holds the last reported cell across each gap ([@fig:anticipatory]). Over {{GAP_FILL_N_STEPS}} masked reports, Brier losses are {{GAP_FILL_PERSISTENCE_BRIER}} for persistence, {{GAP_FILL_FLAT_BRIER}} for flat transitions and {{GAP_FILL_SCRP_BRIER}} for speed-conditioned transitions. The corresponding filter skills are {{GAP_FILL_FLAT_SKILL}} and {{GAP_FILL_SCRP_SKILL}}. On this draw, conditioning the transition on speed {{GAP_FILL_SPEED_DIRECTION}} skill relative to flat transitions (difference {{GAP_FILL_SPEED_EDGE}}).

In the **location-blind limit**, filters observe only each traveller's initial location. Persistence uses a base rate initially and the previous true cell thereafter ([@sec:results-recovery-calibration]). Across all {{BLIND_LIMIT_N_STEPS}} reports, Brier losses in the same order are {{BLIND_LIMIT_PERSISTENCE_BRIER}}, {{BLIND_LIMIT_FLAT_BRIER}} and {{BLIND_LIMIT_SCRP_BRIER}}. Against this stronger information set the filter skills are {{BLIND_LIMIT_FLAT_SKILL}} and {{BLIND_LIMIT_SCRP_SKILL}}. Conditioning on speed {{BLIND_LIMIT_SPEED_DIRECTION}} skill relative to flat transitions (difference {{BLIND_LIMIT_SPEED_EDGE}}). Separate fixture calibration omits even the first location and gives {{DEEP_LATENT_BRIER_SKILL_VS_PERSISTENCE}} ([@sec:results-recovery-calibration]).

Both filters receive speed as an observation. The speed-conditioned variant additionally selects a transition using the destination step's speed category. Speed is derived from inter-report displacement, so this comparison uses a cue about movement at the very step being reconstructed. The scores describe synthetic recovery with that cue. They cannot establish prospective prediction or empirical mobility performance and are outside the clustered-bootstrap family ([@sec:results-multiplicity]).

![{{FIG_CAPTION_ANTICIPATORY}}](../../output/figures/anticipatory.png){#fig:anticipatory width={{FIGURE_WIDTH}}%}

## Expected Free Energy Separates Epistemic and Pragmatic Value {#sec:efe}

The active-sensing analysis ranks candidate location fixes by expected information gain / expected-free-energy components, which decompose into an epistemic term (the expected information gain about the latent cell from an observation) and a pragmatic term (the expected log-preference of the predicted observation under the preference vector $C$) [@millidge2020efe; @sajid2021active_inference_design; @champion2024reframing_efe]. [@fig:efe-decomposition] makes that decomposition explicit. This is separate from the transparent closed-loop simulator-candidate selector of [@sec:closed-loop], which ranks declared simulator configurations from measured artifact metrics.

Because this project runs with uniform preferences ($C$ all zero), the pragmatic term is identically zero and the agent's sensing value is *purely epistemic*: the mean epistemic share of a location fix is {{EFE_SHARE_UNIFORM}}. Sharpening $C$ toward a preferred observation introduces a pragmatic drive and the epistemic share falls — to {{EFE_SHARE_SHARP}} at preference strength {{EFE_SHARP_PREFERENCE}} — which confirms the decomposition is a genuine measurement that separates the two value components rather than a constant. Under this project's synthetic, preference-free generative model, then, "active" inference here means purely information-seeking sensing, not operational collection.

We also tested whether that epistemic value is *useful* for scheduling: under a fixed observation budget, does ranking steps by expected information gain (spending location fixes where they most reduce cell uncertainty) recover the latent cell better than spending the same budget on a blind, budget-matched random schedule?

In `output/runs/active_sensing_analysis.json` every schedule is scored over the same non-initial reports. At the first tested budget the information-gain schedule beats a fraction {{ACTIVE_SENSING_BEATEN_FRACTION}} of the random schedules. The summary selects the simulator lane when available and otherwise uses the fixture. Inspect the other budget rows separately. The comparison concerns synthetic recovery under a fixed observation budget and provides no operational recommendation.

![{{FIG_CAPTION_EFE_DECOMPOSITION}}](../../output/figures/efe_decomposition.png){#fig:efe-decomposition width={{FIGURE_WIDTH}}%}

## Detection, Structure Recovery, and Minimization Stay Program Extensions {#sec:program-extensions}

Three further analyses map what the sparse-mobility benchmark can and cannot do, each reported against its honest baseline.

For [@fig:anomaly-detection], the filter fits all clean reports from {{ANOMALY_SOURCE}}. Of {{ANOMALY_CELL_COUNT}} grid cells, {{ANOMALY_UNVISITED_CELLS}} had no visits. The rare rule selects the least visited cell, including empty cells. The random rule draws a different cell uniformly. Among {{ANOMALY_LABELLED}} labelled reports per rule, {{ANOMALY_RARE_UNVISITED}} rare targets and {{ANOMALY_RANDOM_UNVISITED}} random targets had no clean visits. Predictive surprise scores ROC AUC {{ANOMALY_VFE_AUC_RARE}} and {{ANOMALY_VFE_AUC_RANDOM}}, respectively. First-occurrence novelty scores {{ANOMALY_NOVELTY_AUC}} on the rare stream. These scores depend on the replacement distribution in `output/runs/anomaly_analysis.json` [@pimentel2014novelty_detection].

For occupancy recovery, smaller total-variation distance indicates closer agreement with the true cell frequencies. On the checked fixture the deep-latent and dynamics-only errors are {{STRUCTURE_FIXTURE_DEEP_LATENT_TV}} and {{STRUCTURE_FIXTURE_DYNAMICS_ONLY_TV}}. The selected lane ({{STRUCTURE_SELECTED_LANE}}) gives corresponding errors of {{STRUCTURE_DEEP_LATENT_TV}} and {{STRUCTURE_DYNAMICS_ONLY_TV}} and preferred-place Jaccard overlap {{STRUCTURE_PREFERRED_JACCARD}}. Check each lane label in `output/runs/structure_recovery_analysis.json` before comparing results. The selected lane can be the fixture itself.

On additional synthetic draws with {{STRUCTURE_CROSS_DRAW_TRAVELLERS}} travellers each, the deep-latent filter has lower occupancy error on {{STRUCTURE_CROSS_BEATS_DYNAMICS_COUNT}} of {{STRUCTURE_CROSS_DRAW_COUNT}} draws (fraction {{STRUCTURE_CROSS_BEATS_DYNAMICS_FRACTION}}). Its mean error is {{STRUCTURE_CROSS_DEEP_LATENT_TV_MEAN}}, compared with {{STRUCTURE_CROSS_DYNAMICS_ONLY_TV_MEAN}} for dynamics alone. This comparison tests the incremental value of the non-location evidence at the occupancy level.

The two least occupied cells are the targets in `output/runs/mission_collection_analysis.json`. {{MISSION_TARGET_HITS}} of {{MISSION_SCORED}} scored reports fall in those cells. With resolved dynamics and a matched budget, recovery is {{MISSION_EFE_RESOLVED}} for expected free energy (EFE), {{MISSION_PRAGMATIC_RESOLVED}} for the pragmatic rule and {{MISSION_RANDOM_RESOLVED}} for random scheduling. The pragmatic comparison requires an improvement greater than {{MISSION_MARGIN}}. {{MISSION_CAVEAT}}

The recoverability frontier ([@fig:recoverability-frontier]) reports mean posterior mass on the true cell of {{FRONTIER_ALL_MASS}} with all modalities and {{FRONTIER_NO_LOCATION_MASS}} when location is withheld. The latter retains speed derived from inter-report displacement. Each model fits and scores the same synthetic reports identified in `output/runs/frontier_analysis.json`. This comparison provides no privacy guarantee.

![{{FIG_CAPTION_ANOMALY_DETECTION}}](../../output/figures/anomaly_detection.png){#fig:anomaly-detection width={{FIGURE_WIDTH}}%}

![{{FIG_CAPTION_RECOVERABILITY_FRONTIER}}](../../output/figures/recoverability_frontier.png){#fig:recoverability-frontier width={{FIGURE_WIDTH}}%}
