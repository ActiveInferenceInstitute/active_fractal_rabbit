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

: Synthetic recovery by report density from `scripts/08_run_sparsity_analysis.py`. Each pymdp VFE mean uses the validation subset recorded in `output/runs/sparsity_analysis.json`. {#tbl:sparsity}

#### Multiplicity Across Canonical and Diagnostic Comparisons {#sec:results-multiplicity}

The family in `output/runs/multiplicity_ledger.json` contains {{MULTIPLICITY_PRIMARY_COUNT}} canonical regime and cross-generator comparisons and {{MULTIPLICITY_DIAGNOSTIC_COUNT}} diagnostic comparisons. Diagnostics include the declared cross-generator cells and separately repeated regimes. Each regime contributes the largest one-sided p-value across its realizations. Within-trajectory phase segments and the model-smoothing sweep are separate analyses.

For each realization we pair predictive losses on the same held-out reports [@diebold1995predictive_accuracy] and resample whole travellers to preserve dependence within trajectories [@efron1994bootstrap; @field2007clustered_bootstrap; @cameron2015cluster]. The smallest cross-generator holdout contains {{SOTA_LANE_HOLDOUT_TRAVELLERS}} travellers. Canonical cross-generator lanes hold out {{SOTA_PROGRAM_N_HOLDOUT}} each. The regime search draws from {{AIF_REGIME_TRAVELLER_COUNT}} synthetic travellers. The bootstrap treats the selected predictors as fixed.

The {{MULTIPLICITY_FAMILY_SIZE}} comparisons use at least {{MULTIPLICITY_N_BOOT}} bootstrap replicates per realization, giving a p-value resolution of {{MULTIPLICITY_P_FLOOR}} at that minimum. Mean loss differences range from {{MULTIPLICITY_MIN_ADVANTAGE_NATS}} to {{MULTIPLICITY_MAX_ADVANTAGE_NATS}} nats. Positive differences favor active inference.

Of the {{MULTIPLICITY_FAMILY_SIZE}} comparisons, {{MULTIPLICITY_RAW_BELOW_ALPHA}} have a raw one-sided p-value below {{MULTIPLICITY_ALPHA}} and {{MULTIPLICITY_UNCORRECTED_CLEARS}} pass their individual gates ([@fig:multiplicity-ledger]). A gate requires a positive lower interval endpoint. The canonical symmetric-noise regime has a maximum raw p-value of {{MULTIPLICITY_SYMMETRIC_NOISE_P}}, a Benjamini–Hochberg adjusted p-value of {{MULTIPLICITY_SYMMETRIC_NOISE_BH_P}} and a minimum lower endpoint of {{MULTIPLICITY_SYMMETRIC_NOISE_CI_LOW}} nats.

Both corrections use the full family. The Holm threshold applies under arbitrary dependence among valid tests [@holm1979sequential]. It selects {{MULTIPLICITY_HOLM_THRESHOLD}} comparisons, of which {{MULTIPLICITY_HOLM_SURVIVORS}} also pass their individual gates. The Benjamini–Hochberg threshold at q = {{MULTIPLICITY_FDR_Q}} selects {{MULTIPLICITY_BH_THRESHOLD}}, of which {{MULTIPLICITY_BH_SURVIVORS}} also pass [@benjamini1995fdr]. Its usual false-discovery guarantee requires independence or suitable positive dependence, which we have not established.

Among canonical comparisons, {{MULTIPLICITY_PRIMARY_CLEARS}} pass the individual gate. Among diagnostics, {{MULTIPLICITY_DIAGNOSTIC_HOLM}} meet both the individual and Holm criteria. Only the canonical comparisons govern promotion ([@sec:roadmap-sota-gates]). The cross-generator program also checks each canonical lane for implausibly low loss. A lane can meet both statistical criteria and still fail this leakage screen.

![{{FIG_CAPTION_MULTIPLICITY_LEDGER}}](../../output/figures/multiplicity_ledger.png){#fig:multiplicity-ledger width={{FIGURE_WIDTH}}%}

The separate soft-versus-hard check ([@sec:results-partial-observability]) asks whether the mean hard-minus-soft loss is positive for every distinct generator seed at every nonzero noise level. Across {{PARTIAL_OBS_MULTIPLICITY_DRAWS}} draws the unanimity check returns {{PARTIAL_OBS_CROSS_DRAW_SIGN_STABLE}}.

The posterior predictive distribution minimizes expected log loss under the fitted model ([@sec:formal-partial-observability]). Strict improvement requires different predictions. Since the generator can differ from the fitted model, the measured direction still needs a replication check.

With independent, equally likely signs, the probability bound for {{PARTIAL_OBS_MULTIPLICITY_DRAWS}} unanimous draws in the specified direction is {{PARTIAL_OBS_SIGN_TEST_BOUND}}. This exploratory bound applies only to unanimity at a fixed draw count. Because the draw count was selected after inspecting sign stability ([@sec:methodology-statistics]), the comparison with the cutoff cannot establish a confirmatory result. Meeting the Bonferroni reference threshold of {{MULTIPLICITY_BONFERRONI_THRESHOLD}} for a family of this size requires at least {{PARTIAL_OBS_MIN_DRAWS_BONFERRONI}} unanimous draws.
