# Documentation index

Paths are relative to this directory. Use the [documentation hub](README.md)
to choose a workflow or research question.

## Entry points

| File | Purpose |
| --- | --- |
| [`../README.md`](../README.md) | Project overview, setup and required local GNN check. |
| [`README.md`](README.md) | Guide to workflows, research questions and evidence. |
| [`RUN_GUIDE.md`](RUN_GUIDE.md) | Local gates, continuous integration and timing measurements. |
| [`../AGENTS.md`](../AGENTS.md) | Repository operating rules. |
| [`AGENTS.md`](AGENTS.md) | Documentation conventions and claim boundaries. |
| [`../TODO.md`](../TODO.md) | Open and blocked work. |
| [`../tasks.yaml`](../tasks.yaml) | Task history, status and dependencies. |
| [`../ISA.md`](../ISA.md) | Repository improvement record and decision log. |

## Guides

| File | Purpose |
| --- | --- |
| [`guides/quickstart.md`](guides/quickstart.md) | Fixture setup, study commands, manuscript rendering and package verification. |
| [`guides/explorer.md`](guides/explorer.md) | Offline exploration of the checked synthetic fixture. |
| [`guides/study-execution.md`](guides/study-execution.md) | Preview a study, choose a lane and read the progress and failure reports. |
| [`guides/external_lane.md`](guides/external_lane.md) | JDK 21, Maven and Git requirements for the pinned simulator. |

## Architecture

| File | Purpose |
| --- | --- |
| [`architecture/architecture.md`](architecture/architecture.md) | Pipeline inputs, inference stages, study comparisons and evidence for claims. |
| [`architecture/figure-pipeline.md`](architecture/figure-pipeline.md) | Figure inputs, renderers, registry checks and instructions for adding a panel. |

## Methods

| File | Purpose |
| --- | --- |
| [`methods/generative_model_card.md`](methods/generative_model_card.md) | Single-factor and factorial POMDP specifications. |
| [`methods/inference-models.md`](methods/inference-models.md) | Discrete POMDP filter, predictor comparisons and null hierarchy. |
| [`methods/joint-forecast.md`](methods/joint-forecast.md) | Joint and projected speed forecasts, changes in control rankings and error bounds. |
| [`methods/region-memory.md`](methods/region-memory.md) | A two-scale predictor and its separate synthetic holdout trial. |
| [`methods/benchmark-protocol.md`](methods/benchmark-protocol.md) | Locked splits, prequential loss and rules for accepting a benchmark result. |
| [`methods/fair-frontier-sota.md`](methods/fair-frontier-sota.md) | Comparisons without oracle inputs across traveller counts and noise settings. |
| [`methods/statistics.md`](methods/statistics.md) | Clustered bootstrap intervals, seed sweeps and calibration. |

## Validation and governance

| File | Purpose |
| --- | --- |
| [`validation/validation.md`](validation/validation.md) | Test coverage, claim checks, figures and references. |
| [`validation/claim_ledger.md`](validation/claim_ledger.md) | Claims and the files needed to substantiate them. |
| [`validation/scholarship_ledger.md`](validation/scholarship_ledger.md) | Primary sources and limits on what each citation supports. |
| [`governance/privacy-and-minimization.md`](governance/privacy-and-minimization.md) | Scope of the synthetic re-identification and minimization proxies. |
| [`governance/empirical_validation_protocol.md`](governance/empirical_validation_protocol.md) | Separate protocol required before making claims about real waypoints. |
| [`governance/ip_license_status.md`](governance/ip_license_status.md) | Public release record, licensing, citation and requirements for subsequent releases. |

## Reference

| File | Purpose |
| --- | --- |
| [`reference/config_schema.md`](reference/config_schema.md) | Configuration keys, validation rules and artifact groups. |
| [`../.github/GNN.md`](../.github/GNN.md) | Pinned GNN reader, parser checks and hosted job. |
| [`../models/README.md`](../models/README.md) | GNN model inventory and consistency checks. |
| [`../scripts/README.md`](../scripts/README.md) | CLI entry points and gate scripts. |
| [`../tests/README.md`](../tests/README.md) | Test layout, markers and full gate. |
| [`manuscript/README.md`](manuscript/README.md) | Manuscript rendering and cross-reference rules. |
| [`manuscript/AGENTS.md`](manuscript/AGENTS.md) | Manuscript editing instructions. |
| [`manuscript/SYNTAX.md`](manuscript/SYNTAX.md) | Citation, label and numbering syntax. |

## Generated

| File | Producer | Purpose |
| --- | --- | --- |
| [`_generated/gate-timings.md`](_generated/gate-timings.md) | [Benchmark instructions](RUN_GUIDE.md) and [report generator](../scripts/gate_report.py) | Wall time and exit code per gate on the recorded host and commit. |

## Process and history

| File | Purpose |
| --- | --- |
| [`todo/README.md`](todo/README.md) | Index of scoped briefs for open and blocked work. |
| [`revision/REVISION_PROGRAM.md`](revision/REVISION_PROGRAM.md) | Historical planning record. |
| [`revision/aif-model-designs.md`](revision/aif-model-designs.md) | Model design notes from the revision program. |
| [`revision/pass-A-peer-review.md`](revision/pass-A-peer-review.md) | Peer review record. |
| [`revision/pass-B-restructure-imrad.md`](revision/pass-B-restructure-imrad.md) | Manuscript restructuring record. |
| [`revision/pass-C-pymdp-push.md`](revision/pass-C-pymdp-push.md) | Record of the pymdp revision. |

## Manuscript

| File | Purpose |
| --- | --- |
| [`manuscript/00_abstract.md`](manuscript/00_abstract.md) | Abstract. |
| [`manuscript/01_introduction.md`](manuscript/01_introduction.md) | Introduction. |
| [`manuscript/02_methodology.md`](manuscript/02_methodology.md) | Methodology. |
| [`manuscript/02b_formal_model.md`](manuscript/02b_formal_model.md) | Formal model within the methodology chapter. |
| [`manuscript/03_results.md`](manuscript/03_results.md) | Overview and reading order for the results. |
| [`manuscript/03a_results_partial_observability_and_model_comparison.md`](manuscript/03a_results_partial_observability_and_model_comparison.md) | Partial-observability and model-comparison results. |
| [`manuscript/03b_results_null_hierarchy_and_multiplicity.md`](manuscript/03b_results_null_hierarchy_and_multiplicity.md) | Null-hierarchy and multiplicity results. |
| [`manuscript/04_discussion.md`](manuscript/04_discussion.md) | Discussion. |
| [`manuscript/05_limitations.md`](manuscript/05_limitations.md) | Limitations. |
| [`manuscript/07_roadmap.md`](manuscript/07_roadmap.md) | Research roadmap and conditions for stopping a line of work. |
| [`manuscript/08_conclusion.md`](manuscript/08_conclusion.md) | Conclusion. |
| [`manuscript/S01_validation_and_threat_model.md`](manuscript/S01_validation_and_threat_model.md) | Validation and threat model supplement. |
| [`manuscript/S02_reproducibility.md`](manuscript/S02_reproducibility.md) | Reproducibility supplement. |
| [`manuscript/S03_simulator_boundary.md`](manuscript/S03_simulator_boundary.md) | Simulator boundary supplement. |
| [`manuscript/S04_formal_diagnostics_and_pymdp.md`](manuscript/S04_formal_diagnostics_and_pymdp.md) | Formal diagnostics and pymdp supplement. |
| [`manuscript/S05_closed_loop_extensions.md`](manuscript/S05_closed_loop_extensions.md) | Closed-loop extensions supplement. |
| [`manuscript/S06_results_fixture_diagnostics.md`](manuscript/S06_results_fixture_diagnostics.md) | Fixture diagnostics supplement. |
| [`manuscript/S07_results_program_extensions.md`](manuscript/S07_results_program_extensions.md) | Program extensions supplement. |
| [`manuscript/S08_results_safety_privacy_and_external.md`](manuscript/S08_results_safety_privacy_and_external.md) | Safety, privacy, and external-lane supplement. |
| [`manuscript/S09_confound_taxonomy.md`](manuscript/S09_confound_taxonomy.md) | Confound taxonomy supplement. |
| [`manuscript/99_references.md`](manuscript/99_references.md) | Reference section. |
| [`manuscript/references.bib`](manuscript/references.bib) | Bibliography keys used by the manuscript. |
| [`manuscript/config.yaml`](manuscript/config.yaml) | Paper metadata, publication identifiers, and render formats. |
| [`manuscript/preamble.md`](manuscript/preamble.md) | LaTeX preamble for the template render. |
