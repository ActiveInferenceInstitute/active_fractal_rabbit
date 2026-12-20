# Active FractalRabbit documentation

How much can a model infer from sparse waypoint reports? Active FractalRabbit
uses synthetic trajectories to separate what a filter can recover from what it
can predict. The [offline explorer](guides/explorer.md) is a starting point
for inspecting the checked fixture. The [file index](documentation-index.md)
lists the guides, methods, manuscript chapters and project records.

## Choose a workflow

| I want to… | Start here |
| --- | --- |
| Inspect the fixture or reproduce a run without Java | [Quickstart](guides/quickstart.md) |
| Preview a study, monitor the stages or diagnose a failure | [Study plans and execution reports](guides/study-execution.md) |
| Generate fresh synthetic observations with the pinned simulator | [External lane with JDK 21, Maven and Git](guides/external_lane.md) |
| Change the grid, observation channels or controls | [Configuration reference](reference/config_schema.md) |
| Trace a waypoint through the model to a reported value | [Architecture](architecture/architecture.md) |
| Check the source of a panel or add a new one | [Figure pipeline](architecture/figure-pipeline.md) |
| Run local checks and review measured timings | [Run guide](RUN_GUIDE.md) and [generated timing report](_generated/gate-timings.md) |
| Prepare the manuscript and verify the local package | [Rendering instructions](guides/quickstart.md#template-rendering-happens-from-the-sibling-checkout) and [manuscript conventions](manuscript/README.md) |

Select `--lane fixture` explicitly for the full study without Java. The study
driver defaults to `both`. A completed study can still contain an inconclusive
comparison, and the default release contract requires external evidence.

## Choose a research question

| Question | What to read |
| --- | --- |
| Which variables does the model observe and infer? | [Generative model card](methods/generative_model_card.md) and [inference models](methods/inference-models.md) |
| Can missing reports mimic a change in movement? | [Partial observation comparisons](manuscript/03a_results_partial_observability_and_model_comparison.md) and [null hierarchy](manuscript/03b_results_null_hierarchy_and_multiplicity.md) |
| Can ignoring dependence between hidden factors change the preferred control? | Compare [joint and projected forecasts](methods/joint-forecast.md) of speed from the same fitted model. |
| Does remembering the previous region help predict the next cell? | [Region memory](methods/region-memory.md) describes a separate candidate trial on a synthetic holdout. |
| Which predictors receive the same evidence? | [Benchmark protocol](methods/benchmark-protocol.md) and [fair comparisons across regimes](methods/fair-frontier-sota.md) |
| How stable is a difference across travellers and simulator draws? | [Uncertainty and calibration](methods/statistics.md) |

For the missing-report question, hold the trajectory fixed while varying
which waypoints are visible. Check what each baseline can observe before
interpreting an apparent gain in accuracy. A regime-qualified active
inference result applies only to the tested synthetic conditions.

## Check the evidence before citing a result

* Follow the [claim ledger](validation/claim_ledger.md) from a claim to its
  generated files. The [validation guide](validation/validation.md) explains
  the checks and the [scholarship ledger](validation/scholarship_ledger.md)
  records which statements the cited literature supports.
* Both the fixture and the external simulator produce synthetic evidence.
  The [privacy and minimization analysis](governance/privacy-and-minimization.md)
  evaluates proxies. It supplies no formal privacy guarantee. Any claim about
  human mobility requires a separate [empirical validation protocol](governance/empirical_validation_protocol.md).
* The [release and licensing record](governance/ip_license_status.md)
  documents the public v0.2.0 release, citation metadata and third-party
  notices. Each subsequent package needs its own checks and manifests.

## Contribute or review changes

Start with the [open work](../TODO.md) and [task briefs](todo/README.md).
The [task board](../tasks.yaml) tracks status and history. See the
[research roadmap](manuscript/07_roadmap.md) for longer-term questions and
the [revision archive](revision/REVISION_PROGRAM.md) for historical plans.
Use current run evidence when reporting results.

The [documentation rules](AGENTS.md), [model inventory](../models/README.md)
and [GNN reader contract](../.github/GNN.md) explain how to keep code, model
specifications and documentation consistent.
