# Run Guide: One Gate, Separate Arms {#sec:run-guide}

`./run.sh` is the single gate entry point. Every arm is one command, CI calls
the same arm instead of repeating the command, and each arm can run alone.
Measured wall times live in the generated
[`_generated/gate-timings.md`](_generated/gate-timings.md); do not copy them
into prose.

Hosted GitHub Actions is currently unavailable for the Institute's GitHub
organization, so the CI workflow does not run. Until it returns, the evidence
for a change is `./run.sh all` run locally on the exact PR head; the CI columns
below describe where each arm runs once hosted Actions is back.

## Arms

| Arm | Command | What it runs | CI step |
| --- | --- | --- | --- |
| `lint` | `./run.sh lint` | `ruff check .` and `ruff format --check src tests` with the pinned dev dependency | `gate` → Lint |
| `test` | `./run.sh test` | Fast suite: `pytest tests/ -m "not requires_fractalrabbit and not slow" --no-cov -q` | `gate` → Fast tests |
| `test-full` | `./run.sh test-full` | Documented gate: `pytest tests/ --cov=src --cov-fail-under=90` | `gate` → Full tests with the coverage floor |
| `docs` | `./run.sh docs` | Relative-link check plus the generated-timings contract | `gate` → Documentation links and generated timing contract |
| `gnn` | `./run.sh gnn` | Shared GNN reader check, then parser tests with zero skips | `gnn-conformance` → Run the pinned GNN conformance gate |
| `all` | `./run.sh all` | `lint`, `test`, `test-full`, `docs`, `gnn` in order | — |
| `bench` | `./run.sh bench` | Re-measures every arm and rewrites the generated timing document | — |

`./run.sh --list` prints the measurable arm names; `./run.sh --help` prints the
arm list and the absent-arm rationale.

The interpreter is pinned by `.python-version` to the same CPython minor that CI
installs (`python-version` in `.github/workflows/ci.yml`). Keep the two equal:
without the pin, `uv` picks the newest installed interpreter, and a newer CPython
than the locked wheels support (for example `jaxlib` on 3.15) makes
`uv sync --frozen` fail. `pyproject.toml` declares the same single supported
range (`>=3.14,<3.15`), so no interpreter outside the CI-tested minor is
advertised.

CI uses two jobs: `gate` (display name `gate (lint, tests, docs)`) runs the
first four arms after one `uv sync --frozen --extra dev`, and `gnn-conformance`
(display name `gnn conformance (pinned)`) runs `./run.sh gnn` in its own job
because it prepares the pinned parser virtualenv.

## Fast arm versus full arm

`test` and `test-full` share one test tree. The fast arm drops coverage
instrumentation and excludes two markers:

- `requires_fractalrabbit` — the external-simulator tests
  (`tests/test_fractalrabbit_external.py`, `tests/test_java_resolution.py`).
- `slow` — artifact-surface regeneration tests that run the full writer set.
  `tests/test_figures_and_variables.py::test_figures_and_manuscript_variables_are_generated`
  is the current member.

The full arm runs every test, including both marker groups, and keeps the 90%
coverage floor; it is the arm to run before landing.

## Arms that are deliberately absent

- **`types`.** This repository configures no type checker: there is no mypy or
  pyright configuration or dependency in `pyproject.toml`. Adding a `types` arm
  would introduce a new gate, not expose an existing one.

The lint arm checks formatting for `src` and `tests`. To apply it locally,
run `uv run --frozen --extra dev ruff format src tests`.

## Documentation arm

`./run.sh docs` works in a clean Git checkout without generated output.

1. `scripts/check_docs_links.py` reads the current tracked Markdown files.
   Local file and directory destinations must exist in Git and on disk.
   This includes the tracked timing report and the guides in
   `docs/manuscript/`. For build-only files, link the tracked generator and
   give the output path as code. Numbered manuscript chapters may reference
   generated PNGs under `../../output/figures/`. The staged check verifies them.
2. `tests/test_docs_links.py` exercises both checks with temporary Git and
   render fixtures. It covers missing and untracked files, incomplete stages,
   linked images, wrapped link labels and paths that resolve only from the
   source directory.
3. `scripts/gate_report.py --check` verifies that
   [`_generated/gate-timings.md`](_generated/gate-timings.md) still lists every
   arm with a measured duration.

During `./run.sh bench`, the docs arm skips only the generated-report check
(`GATE_REPORT_BENCH=1`) because that pass is writing the report.

## GNN conformance arm

`./run.sh gnn` reads `.github/gnn-pin.json`, requires a checkout at the pinned
revision, installs it into its own virtualenv, and runs the adopted shared
reader (`python -m gnn.importers check --repo . --require-pointer --workflow
.github/workflows/ci.yml --job gnn-conformance`). The reader owns pin discovery
and shape, the `.github/GNN.md` pointer, and spec syntax. The same arm then
runs `tests/test_gnn_spec.py` with zero skips for the model-declaration
semantics the reader does not check. The active release and source revision
are recorded in [the machine-readable pin](../.github/gnn-pin.json). See
[the conformance pointer](../.github/GNN.md) for the hosted
`gnn conformance (pinned)` job and the local result's
`gnn conformance (local)` commit status. For a pull request, use the
[clean checkout and receipt procedure](../README.md#required-local-gnn-check)
to bind the run to the tested commit before publishing with GitHub CLI. See the
[status context record](todo/required-gnn-status-context-alignment.md) for the
observed GitHub rules and pending enforcement decision.

## Inspect a study locally

Both pages open directly in a browser. They are optional research tools
outside the gate arms. Run the commands from the repository root with
the pinned Python environment ready.

| Goal | Command | Open locally |
| --- | --- | --- |
| [Explore the fixtures](guides/explorer.md) without Java or prior study outputs | `uv run --frozen python scripts/31_explore.py` | `output/runs/explorer/index.html` |
| [Review six files](guides/study-review.md) from a completed fixture or combined study | `uv run --frozen python scripts/32_review_study.py` | `output/review/study.html` |

Append `--verify-only` to either command for a read-only check. The explorer
uses its saved bundle. The review needs the original six JSON inputs and
compares the entire page with one built in memory. Preserve the revision,
[study report](guides/study-execution.md) and input files together.

For a combined study without upstream downloads, see the
[offline simulator prerequisites](guides/study-review.md#run-the-pinned-simulator-offline).
`AFR_OFFLINE=1` controls simulator Git and Maven operations. The pinned
source must be cached and Maven must be able to build a fresh JAR locally.
Configure uv separately for offline operation. The GNN arm has its own
parser checkout and environment requirements.

## Manuscript numbers and render path

Manuscript result values are not typed into prose. `scripts/z_generate_manuscript_variables.py`
writes `output/data/manuscript_variables.json` from the generated run artifacts,
and the manuscript uses `{{TOKEN}}` placeholders that the template render
hydrates from that file. If a number has no token, add it to
`src/active_fractal_rabbit/manuscript_variables.py` rather than editing the
manuscript.

Rendering is a lifecycle step, not a gate arm, because it needs the sibling
template checkout:

```bash
export TEMPLATE_REPO_ROOT=/path/to/template
uv run python scripts/z_generate_manuscript_variables.py
cd "$TEMPLATE_REPO_ROOT"
uv run python -m infrastructure.orchestration link-projects
uv run python scripts/pipeline/stage_03_render.py --project working/active_fractal_rabbit --skip-manuscript-hydration
cd projects/working/active_fractal_rabbit
uv run python scripts/check_docs_links.py --staged
uv run python scripts/29_finalize_publication_package.py
uv run python scripts/29_finalize_publication_package.py --verify-only
```

The explicit hydration command writes `output/data/manuscript_variables.json`
and the token-resolved `output/manuscript/` tree. The render reads that tree
with `--skip-manuscript-hydration` because the template's hydration subprocess
rejects a symlinked project slot.

Run `scripts/check_docs_links.py --staged` from the project root after
rendering. Both finalizer modes also run this check before handling manifests.
It requires the hydrated chapters under `output/manuscript/`, the combined
`output/web/index.html` and the chapter HTML files. It follows local file
paths from each reader page and checks the role of each local web asset.
The hydrated chapter, chapter HTML and combined HTML must retain the original
destinations and order of document links and figures. Each rendered figure
must link to its own full-size image. Links such as
`../../docs/methods/generative_model_card.md` reach the same document from the
source, hydrated and web directories. Keep the project's `docs/` tree alongside
`output/` when sharing that layout. These checks do not fetch external URLs
or verify fragment identifiers.

`scripts/04_generate_figures.py` writes `output/figures/figure_registry.json`
with both the repository's `entries` array and the template's label-keyed
`figures` array (`fig:<hyphenated-key>`, `filename`, `alt_text`). The template
reads the `figures` array for per-section HTML and PDF accessibility; do not
hand-edit either array.

## Refreshing the measured numbers

```bash
./run.sh bench
```

`bench` uses the already-synced `.venv/bin/python` interpreter, so the arms'
`uv run` calls do not nest inside another `uv run` and deadlock on the uv cache
lock. Run `uv sync --frozen --extra dev` first.

`./run.sh bench --arms test-full` re-measures only the named arms and merges
those rows into the existing report, so one slow arm can be refreshed without
re-running every arm.

This runs every arm once on the current host and rewrites
[`_generated/gate-timings.md`](_generated/gate-timings.md) with the commit,
host, Python version, load average, exit code, wall time, and a short evidence
line per arm.
The numbers are single-run observations, not a benchmark; a new host or a new
dependency set needs a fresh run.
