# Quickstart for synthetic waypoint studies {#sec:quickstart}

## Explore the checked fixture

From the repository root, use the project's pinned Python and uv versions.
The fixture needs no Java or Maven.

```bash
uv sync --frozen --extra dev
uv run --frozen python scripts/31_explore.py
```

Open `output/runs/explorer/index.html` in a browser. The
[offline explorer](explorer.md) is a short introduction to the synthetic
waypoints. To inspect the default inference run directly, use the pipeline.

```bash
uv run --frozen python scripts/02_run_pipeline.py --config configs/default.yaml
```

Compare `metrics.json` and `baseline_metrics.json` in `output/runs/default/`.
Use `config_snapshot.json` and `provenance_manifest.json` to trace the inputs.
The pipeline also records observations, posterior states and policy scores.
The full figure registry needs additional analyses from the study driver.

## Rebuild the fixture study

Preview the stages, then start the run. The study driver reads and writes
canonical project paths, so use a separate checkout to preserve earlier
results and run only one writer per output tree.

```bash
uv run --frozen python scripts/07_run_full_study.py --lane fixture --dry-run
uv run --frozen python scripts/07_run_full_study.py --lane fixture
```

The first command prints a plan. The second runs the fixture pipeline, sweeps,
negative controls, benchmarks, figures, cover, variable generation and audits.
It prints the path of its [progress report](study-execution.md). Inspect the
reported stage status before using generated files, especially after an
interruption. The [run guide](../RUN_GUIDE.md) covers code and documentation
checks separately.

| What to review | Where to look |
| --- | --- |
| Sensitivity and negative controls | `output/runs/sensitivity_summary.json`, `output/runs/negative_controls_summary.json` |
| Fair comparisons and multiplicity | `output/runs/fair_inference.json`, `output/runs/multiplicity_ledger.json` |
| Figure sources, captions and visual review | `output/figures/figure_registry.json`, `output/figures/figure_contact_sheet.png`, `output/runs/visual_quality_audit.json` |
| Text and visual claim boundaries | `output/runs/claim_audit.json`, `output/runs/visual_claim_audit.json` |
| Manuscript values and sources | `output/data/manuscript_variables.json`, `output/data/manuscript_variable_provenance.json` |

Under `output/runs/`, `sequence_baseline_analysis.json` and
`missingness_model_analysis.json` are the canonical summaries. Their
`sequence_baseline_analysis_*.json` and `missingness_model_analysis_*.json`
counterparts identify individual lanes. Check the
[artifact reference](../reference/config_schema.md) and
[claim ledger](../validation/claim_ledger.md) before comparing runs.

## Include the optional simulator

For same-invocation external simulator comparisons, install JDK 21, Maven
and Git and follow the [external lane guide](external_lane.md). The combined
study runs the simulator before the fixture. This is also the driver's
default when `--lane` is omitted.

```bash
uv run --frozen python scripts/07_run_full_study.py --lane both
```

The simulator also produces synthetic observations. Check the external
run's provenance manifest and the status of each required realization in
`output/runs/fair_inference_external_realizations.json`. Review the comparison
gates even when every stage completes. The default release contract requires
external metrics, so a fresh fixture-only run cannot satisfy it.

## Template Rendering Happens from the Sibling Checkout

The study writes variables. The hydration command below uses the sibling
template to resolve them into manuscript files and record the render
fingerprint. Confirm that the linked project points to the checkout whose
evidence you reviewed. If hydration reports that injection was skipped, check
`TEMPLATE_REPO_ROOT` before proceeding.

```bash
export TEMPLATE_REPO_ROOT=/path/to/template
uv run --frozen python scripts/z_generate_manuscript_variables.py
cd "$TEMPLATE_REPO_ROOT"
uv run python -m infrastructure.orchestration link-projects
uv run python scripts/pipeline/stage_03_render.py --project working/active_fractal_rabbit --skip-manuscript-hydration
cd projects/working/active_fractal_rabbit
uv run --frozen python scripts/29_finalize_publication_package.py
uv run --frozen python scripts/29_finalize_publication_package.py --verify-only
```

The finalizer checks the rendered PDF, cover, web output and release inputs
and writes `output/render_manifest.json` and `output/release_manifest.json`.
The last command checks both existing manifests without rebuilding them.
Review failures before citing or distributing any package. A verified local
bundle provides evidence about its files and the synthetic study only.
