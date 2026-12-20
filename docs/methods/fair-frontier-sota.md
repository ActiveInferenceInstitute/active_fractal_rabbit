# Comparing predictors on synthetic waypoints

A fair comparison needs a shared target, evaluation rows and information
available at the time of prediction. The study asks several different
questions. Use the [study report](../guides/study-execution.md) to identify
the invocation, then check the appropriate measurement below.

| Question | What varies | Measurement |
| --- | --- | --- |
| Does preserving uncertainty improve next-cell prediction? | Whether the predictor propagates the posterior or commits to its most likely cell under a known channel | `output/runs/partial_observability_analysis.json` |
| How sensitive are the predictions to smoothing? | Emission smoothing and transition pseudocounts together, on the same reported cells | `output/runs/fair_inference.json` |
| Does that sensitivity change with sample size? | Traveller count, smoothing and independent generator draws | `output/runs/power_analysis.json` |
| How does the fitted candidate compare with other methods on a noisy channel? | Predictor family, holding the target and evaluation split fixed | `output/runs/model_comparison_leaderboard.json` |
| Does a finding qualify for a broader claim? | The required lanes, independent realizations and benchmark controls | `output/runs/sota_program_gate.json` and `output/runs/aif_regime_sota_gate.json` |

## Hidden-state prediction under a known emission

The [partial-observability experiment](../../src/active_fractal_rabbit/partial_observability.py)
keeps the latent trajectory fixed within each paired comparison. The generator
can replace an observation with a different cell. The filter knows the
specified flip probability. The soft and hard predictors receive the same
observations and propagate through the same transition matrix learned on
training travellers. They differ in how they use their shared belief.

* The soft prediction averages the next-cell forecasts over the posterior.
* The hard prediction uses the forecast from its most probable cell.
* The observed Markov comparator uses the reported cell.
* The privileged comparator receives the true previous cell. Under noise this
  gives it information unavailable to the other predictors.

With an identity emission, the posterior concentrates on the reported cell.
The four approaches then agree when they use the same transition. This is an
implementation check. It differs from observing the correct cells while
fitting a smoothed emission model, which can still assign probability to
alternative cells.

For each noise setting, inspect the paired loss differences over noise and
split seeds. Repeating the comparison on independently generated trajectories
tests a different source of variability. Keep the primary fixture and
cross-draw mean separate. The [formal model](../manuscript/02b_formal_model.md)
explains why the expected log-score result under the fitted model alone
cannot guarantee a measured advantage on a new generator draw.

## Comparing single-step and recursive beliefs

The [fair inference ladder](../../src/active_fractal_rabbit/fair_inference.py)
scores next-cell loss in nats on a common traveller split. All predictors
share a source of transition counts. The online comparisons may update
from reported cells after scoring. They do not reproduce the fixed-transition
partial-observability experiment.

| Row in `ladder.losses` | Use of the previous observation |
| --- | --- |
| `oracle` | Looks up the transition from the true cell. |
| `hard_handicapped` | Selects the maximum of the single-report posterior. |
| `soft_handicapped` | Averages transitions over the single-report posterior. |
| `honest_aif` | Uses a recursively updated belief and a fitted initial prior. |
| `soft_plus_return_boost` | Adds a visited-cell feature to the single-step predictor. |
| `honest_aif_plus_boost` | Adds the same feature to the recursive predictor. |

Read `ladder.decomposition_nats` in `output/runs/fair_inference.json`.
The marginalization gain subtracts soft loss from hard loss. The recursive
gain subtracts recursive loss from soft loss. Positive values favour the
second predictor in each pair. For the return feature, compare each
predictor with its own boosted version, then compare the boosted pair.
The identity-emission control checks the hard predictor against the
privileged row. It cannot establish a universal performance ceiling.

### Smoothing and sample size

The stored field `noise_sweep.points` varies **model smoothing**. It changes
the fitted emission distribution and transition pseudocounts at the same
time. Within each draw the reported cells stay fixed. A crossover in
`aif_advantage_over_soft` locates a change in ranking across the tested
settings. It cannot identify a physical noise threshold or attribute the
change to one of the two smoothing effects.

The [sample-size sweep](../../src/active_fractal_rabbit/power_analysis.py)
compares the boosted pair over the traveller counts and smoothing levels
in `output/runs/power_analysis.json`. The signed advantage is boosted soft
loss minus boosted recursive loss. Traveller count and per-cell sample size
change together at a fixed resolution. For each cell, review the variation
across generator draws alongside `min_n_holdout_travellers`,
`ci_cluster_count_adequate` and `seed_robust_win`. Consistent signs across
draws cannot supply missing within-draw clusters.

### Precision and repeated splits

The `sota_robustness` section of `output/runs/fair_inference.json` records
split seeds, distinct holdout compositions, fair predictor ranks and loss
differences. Multiple splits can reuse the same travellers. Reshuffling one
fixture provides no independent generator replication. Per-step bootstrap
intervals also ignore dependence inside a trajectory. Consult the
[statistics guide](statistics.md) for the clustered analysis.

The precision experiment compares a predictor with itself at different
belief precisions. Read its paired loss and calibration changes together.
The selected precision is exploratory on that fixture. The separately
[fitted benchmark candidate](../../src/active_fractal_rabbit/sota_aif_candidate.py)
selects parameters using validation data inside the training partition.
Check the candidate name before attributing a result to a particular
implementation.

## How to interpret the benchmark gates

1. **Check eligibility.** In `output/runs/sota_task_contract.json` and
   `output/runs/sota_leaderboard.csv`, distinguish rows scored on the locked
   split from full-stream diagnostics. The leakage probe deliberately peeks
   at the next true cell and is ineligible. No predictor must beat it.
   The [fixture benchmark](../../src/active_fractal_rabbit/sota_benchmark.py)
   uses eligible finite-loss baselines. Inspect
   `output/runs/sota_claim_gate.json` for missing baseline families, external
   evidence, calibration and integrity requirements. Injected controls test
   the decision rule and cannot certify an implemented candidate.
2. **Match the target.** The hidden-state leaderboard evaluates
   `precision_return_aif` and the other locked-split candidates on next-cell
   prediction. The single-factor agent in `output/runs/pymdp_benchmark_matrix.json`
   scores joint observations. The [factorial study](../manuscript/S08_results_safety_privacy_and_external.md)
   uses additional channels. Subtracting those means cannot measure a gain
   on the next-cell benchmark.
3. **Check the lane.** The [program](../../src/active_fractal_rabbit/sota_program_harness.py)
   records total travellers, held-out travellers and scored steps separately.
   Read `output/runs/sota_program_leaderboard.csv` for the candidate rows
   and `output/runs/sota_program_gate.json` for the canonical decision.
   The separate `output/runs/sota_program_robustness_grid.json` records
   diagnostic repetitions and perturbations. They cannot replace a missing
   canonical lane.
4. **Check the regime.** The [regime search](../../src/active_fractal_rabbit/aif_regime_search.py)
   reports the configured observation channel, generator seeds, oracle
   controls and paired comparison on each regime in
   `output/runs/aif_regime_search.json`. The identity-emission control is
   ineligible for promotion. A regime-qualified result applies only to
   that synthetic regime and implemented comparators.
5. **Check multiplicity.** The [ledger builder](../../src/active_fractal_rabbit/multiplicity_ledger.py)
   includes canonical and declared diagnostic comparisons in one family.
   It uses the largest one-sided p-value across the realizations of each
   regime. A small one-sided p-value can accompany a two-sided interval
   containing zero. Read `individually_clears` before interpreting either
   adjusted p-value in `output/runs/multiplicity_ledger.json`. Correction
   requires both individual clearance and the adjusted threshold. Group
   canonical and diagnostic rows for reporting after adjustment.
6. **Check simulator provenance.** Inspect the required IDs and individual
   outcomes in `output/runs/fair_inference_external_realizations.json`.
   Extending a fixture result to the tested simulator runs requires the
   current realizations and agreement on the declared controls. Both
   sources produce synthetic waypoints.

The [claim ledger](../validation/claim_ledger.md) maps these decisions to
their evidence. Real-waypoint evaluation requires a separate
[empirical validation protocol](../governance/empirical_validation_protocol.md).
