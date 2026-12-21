# Plan a study and inspect its progress

Run commands from the repository root. Start with the checked synthetic
fixture if you want to explore the analysis without installing Java.

## Preview the run

```bash
uv run --frozen python scripts/07_run_full_study.py --lane fixture --dry-run
```

The driver writes one JSON plan to standard output. `--plan` is an alias for
`--dry-run`. Both read the selected configurations, check their lane assignments,
hash the input files, and list the stages in execution order. Neither probes
the simulator toolchain, runs an analysis, nor creates a report. A valid plan
alone provides no evidence that the study can finish on this host.

| Requested lane | Scheduled work | When the simulator toolchain is unavailable |
| --- | --- | --- |
| `fixture` | Checked observations, fixture variants, diagnostics, comparisons, figures, manuscript variables and audits | Continues without the simulator |
| `external` | Pinned simulator, configured repeats, sensitivity sweep and simulator figures | Stops before executing the simulator |
| `both` | Simulator stages followed by the fixture study with current simulator comparisons | Stops by default. An explicit configuration can allow a fixture-only fallback |

For compatibility, omitting `--lane` selects **both**. The
[external lane guide](external_lane.md) explains the JDK 21 and Maven
requirements and the `robustness.stop_on_external_unavailable` setting.
The driver also reads the external configuration for pinned upstream metadata
when running only the fixture.

To preview a custom study, provide `--fixture-config`, `--sweep-config`, or
`--external-config`. The fixture and sweep files must specify fixture execution.
In a combined study, the fixture and simulator configurations must list the
same external repeat dimensions in the same order. Compare `external_repeats`
in the plan with the desired realization IDs and output directories. A repeat
changes simulator parameters, so the results are synthetic comparisons across
the configured settings.

## Run one writer at a time

```bash
uv run --frozen python scripts/07_run_full_study.py --lane fixture
```

The driver prints the path to a new JSON report in
`output/runs/study_reports/` before it starts the first stage. To choose a
filename, add `--report output/runs/study_reports/fixture-review.json` to a
live run. Pick an unused path in this directory or outside the project.
The driver refuses to replace an existing report.

Study products still use their [configured destinations](../reference/config_schema.md).
A new report name gives the run a separate log. It does **not** isolate or
archive the data, figures or manuscript. When previous outputs must remain
unchanged, use a separate checkout with its own output tree. Keep generated
artifacts with their original reports.

## Read a running or completed report

The plan uses `active-fractal-rabbit-study-plan-v1`. Execution reports use
`active-fractal-rabbit-study-report-v1`. Each report records the requested
lane, input digests, run ID, UTC timestamps, elapsed seconds and stage list.
Open the file during a long run to see the current stage. The driver replaces
the JSON document at stage boundaries, so a reader can inspect progress
without waiting for the whole study.

Each completed stage includes a compact `result`. File paths returned by the
producer include SHA-256 hashes when the files are present. Pipeline stages
identify their observations, metrics and provenance manifest. Stages that
return no reportable values have an empty result. Consult the named artifacts
for scientific results and gate decisions.

A stage records the file as it stood when that stage finished. For example,
the larger-sample check subsequently adds `larger_sample_confirmation` to
`spatial_resolution_frontier.json`. The first digest covers the original
frontier. The final release manifest covers the enriched file.

When a simulator draw completes, the driver checks its observation file
against the SHA-256 digest in the producer's in-memory receipt. It repeats
this check before passing the file to observation analyses, forward gates
or fair comparisons. The driver checks the primary draw and every completed
repeat again before and after generating the external figures and at the
end of a combined study. A missing, replaced or symlinked file stops the
study. Only runs without a completed simulator draw can use the configured
fixture instead.

A fair-ladder row marked `completed` records successful scoring. Promotion
also requires the full configured roster with matching producer receipts.
Each receipt binds the study invocation, run ID, simulator revision,
configuration snapshot, actual parameter file and observation bytes. The
reader compares parsed reports in analysis order so that CSV formatting
cannot turn one input into several draws. Copies of either fixture are
ineligible. Supplying paths alone permits scoring and leaves promotion
blocked. A positive challenge-pack entry must match the embedded manifest
and reproduce from the current producers. Distinct reports alone cannot
establish independence. All of these comparisons remain synthetic.

| Report status | Interpretation |
| --- | --- |
| `running` | The latest checkpoint has no terminal result. A hard stop can leave this status behind. |
| `completed` | The requested stages returned successfully. Scientific gates can still report a null or a blocked comparison. |
| `partial` | The configured fallback allowed fixture completion. The skipped simulator stages include a reason. |
| `blocked` | Required simulator prerequisites were missing. The driver returned 2. |
| `failed` | A stage raised an error. Inspect its error field and the terminal traceback. |
| `interrupted` | The driver caught a keyboard interrupt and returned 130. |

A failure or interrupt leaves later stages marked `not_run`. The driver
preserves the report and does not resume from old observations. Address the
failure and start a new invocation. Previously generated files may still be
present, so use the report and each producer's provenance together.

The release manifest stays deferred. Follow the
[render and verification steps](quickstart.md#template-rendering-happens-from-the-sibling-checkout)
only after reviewing the required evidence. A progress report cannot certify
an external build, a publication package or empirical validity.
