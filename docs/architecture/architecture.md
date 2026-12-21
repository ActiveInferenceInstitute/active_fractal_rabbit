# From synthetic waypoints to research claims {#sec:architecture}

A **pipeline run** processes one configuration and writes its own traces and
metrics. A **study** coordinates runs and cross-run comparisons, assembles
figures and prepares manuscript variables. To investigate a reported number,
start with the study report, identify the producing run or comparison, then
check its inputs and scoring rule.

## Choose an entry point

| Task | Entry point | Output to inspect |
| --- | --- | --- |
| Explore the checked synthetic fixture offline | [Explorer guide](../guides/explorer.md) | `output/runs/explorer/index.html` |
| Inspect one model fit | [Pipeline CLI](../../scripts/02_run_pipeline.py) with [the default configuration](../../configs/default.yaml) | `output/runs/default/` |
| Preview or run the study | [Study CLI](../../scripts/07_run_full_study.py) and [execution guide](../guides/study-execution.md) | A JSON plan on standard output for `--dry-run`, or a report under `output/runs/study_reports/` by default for a live run |
| Review a figure | [Figure pipeline](figure-pipeline.md) | `output/figures/figure_registry.json` and the files listed for the panel |

[Study orchestration](../../src/active_fractal_rabbit/study.py) selects the
stages. [Execution reporting](../../src/active_fractal_rabbit/study_execution.py)
records the requested lane, input hashes, elapsed time and stage outcomes.
Use `--lane fixture` for the checked CSVs. With no lane argument the driver
requests `both`, running the simulator stages first. The `external` lane
alone stops after the simulator analyses and figures.

## Follow a pipeline run

1. **Resolve observations.** [FractalRabbit ingestion](../../src/active_fractal_rabbit/fractalrabbit.py)
   reads the configured fixture or runs the pinned upstream simulator in a
   private build checkout. The optional [external lane](../guides/external_lane.md)
   requires JDK 21, Maven and Git. The parser checks the waypoint records and
   sorts them by traveller and time in memory. The pipeline keeps the source
   CSV bytes in `observations.csv`. An aligned places file enables separate
   revisit statistics.
2. **Construct evidence.** [Observation processing](../../src/active_fractal_rabbit/observations.py)
   converts coordinates and report times into spatial cells, time bins,
   speed categories and reporting bursts. Inspect `discrete_features.csv`
   alongside `config_snapshot.json` to see how the configured grid and
   thresholds affect the model inputs.
3. **Build the model.** [POMDP construction](../../src/active_fractal_rabbit/pomdp.py)
   estimates observation likelihoods (`A`), transitions (`B`) and an initial
   state distribution (`D`). Only included trajectory starts contribute to
   the initial counts. Both endpoints of a transition must be included and
   belong to the same trajectory. The reference model sets preference logits
   (`C`) to zero, giving uniform preferences. The [model specifications](../../models/README.md)
   describe the structure. Each run records `tensor_summary.json`.
4. **Score and update.** The [reference filter](../../src/active_fractal_rabbit/inference.py)
   resets the prior at each trajectory start. It scores the observed
   modalities before conditioning on the report, then updates the state
   posterior and selects a transition for the next prediction. Compare
   `inference_trace.csv`, `policy_trace.csv` and `baseline_trace.csv`.
   A pymdp comparison requires an engine setting that actually runs pymdp.
   The study uses the reference engine for its main external run and its
   configured external realizations.
5. **Record the run.** The [pipeline](../../src/active_fractal_rabbit/pipeline.py)
   stages the run files and installs `provenance_manifest.json` last. Compare
   the manifest's observation and metric hashes with the corresponding files.
   For an external build, check the observed revision and executable digest
   as well as the configured revision.

The separate [closed-loop sweep](../../scripts/03_run_sweep.py) uses the
current run's predictive loss or posterior entropy and the configured report
counts to rank candidate settings. The [runner](../../src/active_fractal_rabbit/closed_loop.py)
applies the selected settings on the next iteration. The values in
`candidate_scores.json` are estimates based on the current run. Measuring
each alternative requires running it.

## Interpret comparisons

The primary pipeline metrics describe a fit on the full sequence. For
out-of-sample questions, inspect the separate holdout metrics or the
[benchmark protocol](../methods/benchmark-protocol.md). The benchmark
predicts the next hidden cell from earlier observations and compares
predictors on matched rows. Its target differs from the reference filter's
loss on the observed modalities.

Two optional analyses answer distinct questions outside the default study.

| Analysis | What it measures | Interpretation |
| --- | --- | --- |
| [Joint and projected forecasts](../methods/joint-forecast.md) | How replacing a joint belief with the product of its marginals changes speed predictions and control rankings | Open-loop sensitivity on a fitted synthetic fixture. No holdout accuracy claim follows. |
| [Region memory](../methods/region-memory.md) | How a predictor that tracks the previous coarse region and current cell performs against comparison models | A descriptive trial on held-out synthetic trajectories. The benchmark promotion decision remains separate. |

## Trace a manuscript claim

1. Check the relevant study stages and the comparison's own verdict. A
   completed report can include a blocked comparison. Retained simulator
   metrics alone cannot establish that a simulator ran during this invocation.
2. Follow the [figure registry](figure-pipeline.md) to the source tables.
   Figure generation uses shared study summaries as well as the run
   directory. In `output/runs/visual_quality_audit.json`, use `quality_summary`
   to find the contact sheet and `layout_critical_figures` to identify panels
   that need inspection for clipping, label collisions and misleading scales.
   Compare each panel's caption with the reader task and claim boundary
   recorded in `output/runs/visual_claim_audit.json`.
3. Match the variable in `output/data/manuscript_variables.json` to its
   source in `output/data/manuscript_variable_provenance.json`. The
   [claim ledger](../validation/claim_ledger.md) and [validation guide](../validation/validation.md)
   explain the text and visual audits and the scope of the evidence.
4. Follow the [render and verification steps](../guides/quickstart.md#template-rendering-happens-from-the-sibling-checkout)
   for a release package. The [public release record](../governance/ip_license_status.md)
   describes earlier qualification. A new package requires fresh evidence,
   including external metrics under the default contract.

Run one writer per output tree. The shared [publication helper](../../src/active_fractal_rabbit/publication.py)
installs files in sequence, so readers may observe a partially updated batch.
Keep the reports and files together in a separate checkout when preserving a
study. Consult the [configuration reference](../reference/config_schema.md)
for grouped settings and the [third-party notices](../../THIRD_PARTY_NOTICES.md)
for simulator and dependency boundaries.
