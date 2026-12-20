## Nulls, Calibration, and Multiplicity Keep Gains Bounded {#sec:results-null-hierarchy-program-extensions}

### Recovery Calibration Faces Uniform, Base-Rate, and Persistence Nulls {#sec:results-recovery-calibration}

This section frames state recovery and model performance against explicit baselines: ground-truth recovery on observed and latent configurations, skill scoring against uniform-chance and persistence nulls, and proper-score calibration diagnostics that decompose predictive loss into per-modality contributions and honest uncertainty pricing.

![{{FIG_CAPTION_STATE_RECOVERY}}](../../output/figures/state_recovery.png){#fig:state-recovery width={{FIGURE_WIDTH}}%}

[@fig:state-recovery] reports ground-truth state recovery. Because the true latent cell of every report is computable exactly from the reported coordinates, any posterior can be scored against it. On the default configuration — where location is itself an observation modality — recovery is near-perfect by construction (reference mean mass on the true cell {{RECOVERY_REFERENCE_MASS}}, top-1 accuracy {{RECOVERY_REFERENCE_TOP1}}; pymdp {{RECOVERY_PYMDP_MASS}} and {{RECOVERY_PYMDP_TOP1}}), and we state that plainly rather than presenting it as an achievement. The non-trivial result is the deep-latent configuration from the sensitivity lane: with the location modality removed, the filter recovers mean mass {{DEEP_LATENT_RECOVERY_MASS}} on the true cell with top-1 accuracy {{DEEP_LATENT_RECOVERY_TOP1}} from time-of-day, speed, and reporting-burst evidence alone, at mean posterior entropy {{DEEP_LATENT_ENTROPY}} nats. Latent location structure is partially recoverable without any direct location report on this synthetic configuration — though, as the calibration analysis below shows, most of this recovered mass reflects occupancy structure and mobility autocorrelation (the base-rate and persistence baselines below) rather than the time-of-day, speed, and reporting-burst evidence itself. Within the modeled situation this is simultaneously the analytic point and a privacy-relevant observation; whether the same recoverability holds for real mobility traces is exactly the empirical question that [@sec:validation] leaves open, not something these synthetic numbers settle.

![{{FIG_CAPTION_CALIBRATION}}](../../output/figures/calibration.png){#fig:calibration width={{FIGURE_WIDTH}}%}

[@fig:calibration] and [@tbl:per-modality] decompose and calibrate the headline objectives rather than leaving them as single numbers. First, the joint one-step predictive loss is split into per-modality marginal losses under the running prior. For any observed modality $m$, the joint predictive probability is bounded above by its marginal because

$$
\sum_s D_i(s)\prod_j A^{(j)}_{o_i^{(j)},s}
\leq
\sum_s D_i(s)A^{(m)}_{o_i^{(m)},s},
$$ {#eq:modality-marginal-bound}

so $-\log P(o_i^{(m)})\leq -\log P(o_i)$ for the same row. A checked invariant enforces this bound, and the summed-marginal-minus-joint gap — {{REFERENCE_MODALITY_INTERACTION}} nats on the reference lane — measures how much the modalities corroborate one another through the latent cell.

Second, each lane is scored against an explicit uniform-chance floor ({{CHANCE_FLOOR_JOINT_LOSS}} nats joint loss): the reference filter attains a joint-loss skill of {{REFERENCE_SKILL_SCORE}} and the pymdp closed loop {{PYMDP_SKILL_SCORE}}, where a skill of one is perfect and zero is chance. This synthetic null floor makes the reference lane's clear predictive signal and the pymdp loop's smaller positive signal comparable against the same floor.

Third, recovery is calibrated, not just averaged, using proper-score and calibration diagnostics as scoring context [@brier1950forecasts; @guo2017calibration; @gneiting2007scoring; @gneiting2014probabilistic_forecasting]. The reference lane's Brier score is {{REFERENCE_BRIER}} with expected calibration error {{REFERENCE_ECE}} — sharply calibrated largely by construction, since location is observed — while the pymdp closed loop scores Brier {{PYMDP_BRIER}} with ECE {{PYMDP_ECE}} and runs under-confident (mean top-1 confidence {{PYMDP_MEAN_TOP1_CONFIDENCE}} against top-1 accuracy {{RECOVERY_PYMDP_TOP1}}). That is the direct signature of policy-induced prior divergence inflating its posterior spread without destroying its ranking. The substantive calibration number is again the deep-latent one: at full report density the deep-latent filter scores Brier {{DEEP_LATENT_BRIER}} (Brier skill {{DEEP_LATENT_BRIER_SKILL}} against the uniform floor), quantifying how honestly the model prices its own uncertainty when location is never reported. Expected calibration error is read here as a binning-sensitive, descriptive diagnostic rather than a definitive metric, so it is interpreted alongside the strictly-proper Brier score and the calibration-versus-sharpness tradeoff rather than on its own [@nixon2019calibration; @gneiting2014probabilistic_forecasting].

Fourth, because a uniform floor is a weak null for state recovery — beating it is trivial when location is itself observed — we also score recovery against a tighter base-rate null: the constant marginal-frequency predictor, whose Brier score is the Gini impurity of the true-cell distribution and which is therefore never a looser null than the uniform floor, and a strictly tighter one whenever cell occupancy is uneven. For a one-hot true cell $Y$ drawn from marginal distribution $\pi$ and the constant predictor $\pi$,

$$
\mathbb{E}\left[\sum_k(\pi_k-\mathbb{1}\{Y=k\})^2\right]
=
1-\sum_k\pi_k^2,
$$ {#eq:base-rate-brier-gini}

which is exactly the Gini impurity. Against this base-rate null the location-observing reference lane scores Brier skill {{REFERENCE_BRIER_SKILL_VS_BASE_RATE}} and the deep-latent lane {{DEEP_LATENT_BRIER_SKILL_VS_BASE_RATE}} (positive = beats merely knowing how often each cell is occupied). The reference lane observes location directly. With location withheld, a positive margin over occupancy can also come from the learned dynamics. The persistence baseline in `output/runs/default/calibration.json` predicts the previous true cell, with the base rate as its fallback at each traveller’s first report.

The persistence comparison in [@fig:calibration] gives the baseline privileged information. Against this comparator the deep-latent lane scores Brier skill {{DEEP_LATENT_BRIER_SKILL_VS_PERSISTENCE}} and the reference lane {{REFERENCE_BRIER_SKILL_VS_PERSISTENCE}}. The deep-latent filter lacks direct access to the previous true cell, although speed uses displacement. Whether persistence is a stronger null than occupancy depends on how often the cell stays unchanged ([@sec:anticipatory]). The calibration summary covers {{OBSERVATION_COUNT}} fixture reports. Counts by confidence bin appear in [@fig:calibration].

{{PER_MODALITY_LOSS_TABLE}}

: Per-modality marginal predictive losses against each lane's joint loss, from `calibration.json`. {#tbl:per-modality}

![{{FIG_CAPTION_SPARSITY_RECOVERY}}](../../output/figures/sparsity_recovery.png){#fig:sparsity-recovery width={{FIGURE_WIDTH}}%}

[@fig:sparsity-recovery] and [@tbl:sparsity] give the comprehensive form of the latent-state question: recovery as a function of report density across {{SPARSITY_LEVEL_COUNT}} subsampling levels. With the full report set the deep-latent reference filter holds mean mass {{SPARSITY_DENSEST_LATENT_MASS}} on the true cell, against {{SPARSITY_SPARSEST_LATENT_MASS}} at the sparsest level; the full model dominates every deep-latent curve at every level, and the gap between them prices the value of direct location evidence at each report density. The pymdp column of the table is a variational-free-energy trace from the validated state updater, not an independent closed-loop recovery curve: its deep-latent recovery reuses the matched reference posterior by construction once the sentinel agreement check passes, so the table carries one recovery curve per configuration. The accompanying uncertainty diagnostics — deep-latent posterior entropy and pymdp variational free energy — are reported per level rather than asserted to follow a fixed direction, because their movement depends on how subsampling reshapes the interval and speed evidence. {{SPARSITY_CAVEAT}}

{{SPARSITY_TABLE}}

: Recovery versus report sparsity emitted by `scripts/08_run_sparsity_analysis.py`. {#tbl:sparsity}

#### Multiplicity Across Canonical and Diagnostic Comparisons {#sec:results-multiplicity}

We include every active-inference comparison against a fair alternative that reports a one-sided traveller-clustered bootstrap p-value. The family covers the canonical regimes and cross-generator lanes, the declared diagnostic cells of the cross-generator program and the separately repeated diagnostic regimes. Each comparison uses paired predictive losses on the same held-out reports [@diebold1995predictive_accuracy]. For each regime we retain the largest one-sided p-value among its realizations. This rule keeps the least favourable realization in view and prevents selection of favourable seeds.

We resample whole travellers to preserve dependence among reports on the same trajectory [@efron1994bootstrap; @field2007clustered_bootstrap; @cameron2015cluster]. The intervals summarize variation within the simulated population for a given draw. The separate map of traveller count and smoothing also uses clustered intervals, but its cells do not enter this family.

The smallest cross-generator holdout contains {{SOTA_LANE_HOLDOUT_TRAVELLERS}} travellers. Each canonical cross-generator lane holds out {{SOTA_PROGRAM_N_HOLDOUT}} travellers. The regime search draws from a synthetic population of {{AIF_REGIME_TRAVELLER_COUNT}} travellers. With finite cluster counts the percentile interval provides an approximate summary [@field2007clustered_bootstrap; @cameron2015cluster]. We use multiplicity correction to interpret the {{MULTIPLICITY_FAMILY_SIZE}} comparisons together. The resulting decisions apply only to these synthetic experiments.

The ledger covers {{MULTIPLICITY_FAMILY_SIZE}} comparisons ([@fig:multiplicity-ledger]) with B = {{MULTIPLICITY_N_BOOT}} bootstrap replicates per comparison and a minimum reportable p-value of {{MULTIPLICITY_P_FLOOR}}. Of these comparisons, {{MULTIPLICITY_UNCORRECTED_CLEARS}} meet their individual clearance criteria before correction. A one-sided p-value below {{MULTIPLICITY_ALPHA}} alone is insufficient. For example, the canonical symmetric-noise row in `output/runs/multiplicity_ledger.json` reports its one-sided p-value, lower interval endpoint and individual decision separately. An interval including zero prevents clearance.

After Holm–Bonferroni correction, {{MULTIPLICITY_HOLM_SURVIVORS}} comparisons survive. Holm controls the family-wise error rate under arbitrary dependence among valid tests [@holm1979sequential]. The secondary Benjamini–Hochberg analysis retains {{MULTIPLICITY_BH_SURVIVORS}} comparisons [@benjamini1995fdr]. Its usual false-discovery guarantee requires independence or suitable positive dependence, which we have not established for these shared generators and predictor fits.

The mean advantages range from {{MULTIPLICITY_MIN_ADVANTAGE_NATS}} to {{MULTIPLICITY_MAX_ADVANTAGE_NATS}} nats. To distinguish the tests that determine promotion from those that examine robustness, group the rows in `output/runs/multiplicity_ledger.json` by their family after adjustment. The number of canonical rows meeting their individual criteria is {{MULTIPLICITY_PRIMARY_CLEARS}}. Among diagnostic rows, {{MULTIPLICITY_DIAGNOSTIC_HOLM}} survive Holm correction across the entire family. Canonical comparisons control the promotion decisions in [@sec:roadmap-sota-gates]. A diagnostic result applies to its own perturbation and realization schedule. Repeating a comparison on a different schedule cannot change the canonical verdict.

![{{FIG_CAPTION_MULTIPLICITY_LEDGER}}](../../output/figures/multiplicity_ledger.png){#fig:multiplicity-ledger width={{FIGURE_WIDTH}}%}

The comparison of soft and hard predictions under a known noisy emission ([@sec:results-partial-observability]) lies outside the bootstrap family. It tests for a positive mean loss difference across all {{PARTIAL_OBS_MULTIPLICITY_DRAWS}} independent generator draws at each nonzero noise level. The unanimity check returns {{PARTIAL_OBS_CROSS_DRAW_SIGN_STABLE}}.

The model-based argument in [@sec:formal-partial-observability] fixes the direction of the comparison in advance. Under the fitted model, the posterior predictive distribution minimizes expected log loss. A strict gain requires the hard and soft predictive distributions to differ. The fitted transition can differ from the generator, so the direction of the measured effect on new synthetic trajectories still requires a replication check.

Under a null of independent, equally likely signs, the one-sided probability bound for {{PARTIAL_OBS_MULTIPLICITY_DRAWS}} unanimous draws is {{PARTIAL_OBS_SIGN_TEST_BOUND}}. The Bonferroni threshold for a family of the size examined here is {{MULTIPLICITY_BONFERRONI_THRESHOLD}}. Meeting that threshold requires at least {{PARTIAL_OBS_MIN_DRAWS_BONFERRONI}} unanimous draws. This calculation concerns the direction of the soft-versus-hard contrast, leaving comparisons among belief filters to the paired analysis.
