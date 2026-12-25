# Active FractalRabbit: Synthetic Waypoint Active-Inference Scaffold

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21330636.svg)](https://doi.org/10.5281/zenodo.21330636)
[![GitHub release](https://img.shields.io/badge/release-v0.2.0-blue)](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/releases/tag/v0.2.0)

Source, fixtures, manuscript, and the release manifest are public at
[github.com/ActiveInferenceInstitute/active_fractal_rabbit](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit),
archived at Zenodo under [10.5281/zenodo.21330636](https://doi.org/10.5281/zenodo.21330636).

## Documentation

How much can a filter infer between sparse reports? This project turns synthetic waypoints into a repeatable experiment. Inspect the posterior at one report, compare forecasting assumptions, then test predictors on new travellers. Every lane is synthetic.

| Start with a question | Entry point | Evidence |
| --- | --- | --- |
| What can a filter infer with location hidden? | [Offline explorer](docs/guides/explorer.md) | Replay and cell probabilities for each report |
| When does a factor approximation change a decision? | [Joint forecasts](docs/methods/joint-forecast.md) | Control costs, tie points, disagreement intervals and bounds |
| Can coarse spatial memory help? | [Region memory](docs/methods/region-memory.md) | Held-out prediction, paired intervals and independent repeats |
| How do I rebuild a study? | [Study execution](docs/guides/study-execution.md) | Preview, stage timings, inputs and completion records |
| Which findings hold up in a completed run? | [Study review](docs/guides/study-review.md) | Adjusted comparisons, corruption checks, privacy repeats and prediction targets |
| How are plots produced and checked? | [Figure pipeline](docs/architecture/figure-pipeline.md) | Renderer families, registry, publication and audit trail |

The [quickstart](docs/guides/quickstart.md) covers a first run. The
[documentation hub](docs/README.md) groups the methods, architecture and
publication guides. The [file index](docs/documentation-index.md) lists individual pages.

## Table of contents

- [Citation and license](#citation-and-license-bound-the-release)
- [Quick start](#quick-start-runs-the-fixture-first-lane)
- [Required local GNN check](#required-local-gnn-check)
- [Repository layout](#repository-layout-assigns-artifact-ownership)
- [Configuration groups](#configuration-groups-define-fixture-model-and-artifact-lanes)
- [Synthetic-only evidence](#synthetic-only-evidence-blocks-real-trace-claims)
- [InstituteOS sidecar](#instituteos-sidecar)

### What a run measures

The default config uses the checked 2,400-row
`data/fixtures/fractalrabbit_sample_large.csv` fixture. The smaller
`data/fixtures/fractalrabbit_sample.csv` fixture remains the regression
and parser-contract surface. The optional external lane builds FractalRabbit
at commit `9933449c4f4fe1b26b6ac7bfdeeac76583085df5` in `.cache/` with
JDK 21 and Maven. Its stochastic trajectories are also synthetic.

The transparent reference filter estimates the initial distribution from
included trajectory starts. With the default uniform preferences, entropy
plus divergence is constant across controls. The first declared control
breaks the tie. The reference and fixed-continuation filters consequently
agree. Earlier results that attributed control switches to this uniform
proxy were sensitive to rounding. See the [derivation](docs/methods/inference-models.md).
Direct reconstruction, held-out forecasting and action comparisons answer
different questions. The optional `pymdp` comparison uses matched priors.

<details>
<summary>Analysis and publication artifacts</summary>

The current scaffold emits:

- parsed observations, discrete feature tables, normalized tensor summaries,
  inference traces, policy proxy diagnostics, fixed-transition baseline traces,
  additive per-traveller holdout metrics, and candidate-score records;
- seeded negative controls, fixture/external sensitivity summaries, sparsity,
  calibration, ground-truth state-recovery, `pymdp` diagnostics, and the
  `pymdp` performance/interpretability benchmark matrix;
- partial-observability, fair-inference, external fair-realization, fair power-regime,
  SOTA task-contract, SOTA leaderboard, SOTA program gate, SOTA program leaderboard,
  SOTA robustness-grid, regime-qualified AIF search/gate, AIF sweep, and
  open challenge-pack artifacts;
- a machine-checked single/factorial generative-model specification declared in
  Generalized Notation Notation (`models/*.gnn.md`) with an upstream-parser drift
  guard, a within-regime model-comparison leaderboard, and a repeated
  online-transition adaptation ablation whose completed evidence is separated
  from forward work. See the [GNN v6.0.0 downstream adoption
  guide](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/fe5f9cc0d717e71e3855e0029843da4cc98ef3d4/docs/gnn/integration/downstream_adoption.md)
  for repositories that consume the notation;
- return-structure, variance-band, upstream-sensitivity, fractal-dimension,
  circadian-phase, sequence-baseline, reporting-process/missingness,
  return-plus-phase, lane-resolved model-gate, privacy-frontier,
  linkage-risk, poisoning-robustness, and hardened-anomaly artifacts;
- figure registry/style metadata, cover art, visual-quality audit,
  claim audit, visual-claim audit, fail-loud manuscript-variable provenance,
  manuscript variables, a primary-source scholarship ledger that covers every
  manuscript citation key with allowed/forbidden claim language, and a
  render-freshness proof and checksummed release manifest covering the final PDF
  and combined HTML.

</details>

## Citation and License Bound the Release

Original project code is licensed under MIT in `LICENSE`. Project-authored
documentation, manuscript source, figures, fixture descriptions, and other
scholarly outputs are licensed under CC-BY-4.0 in `LICENSE-DOCS.md` unless a
file states otherwise. Citation metadata, including the Zenodo DOI, lives in
`CITATION.cff`; third-party simulator and dependency notices live in
`THIRD_PARTY_NOTICES.md`; the current IP/license and publication-readiness
status is recorded in `docs/governance/ip_license_status.md`.

This repository reached public release as `v0.2.0` (2026-07-12): a current
template render, full test gate (658 tests, 91.33% coverage), claim and
visual audits, and a regenerated, verified `output/release_manifest.json` all
passed before the [GitHub release](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/releases/tag/v0.2.0)
and [Zenodo deposit](https://doi.org/10.5281/zenodo.21330636).

New Python distributions use UTC calendar versions. The archive identified in
`CITATION.cff` still identifies the July 2026 research release, including the
specific code and manuscript deposited with that DOI.

## Quick Start Runs the Fixture-First Lane

Use Python 3.14 and uv 0.13.7 from the repository root. Start with a
portable explorer. No external simulator or manuscript renderer is needed.

```bash
uv sync --frozen --extra dev
uv run --frozen python scripts/31_explore.py
uv run --frozen python scripts/31_explore.py --verify-only
```

Open `output/runs/explorer/index.html`. In **Belief replay**, switch
location between visible and withheld at the same report. In **Forecast
disagreement**, change the logit. In **Model comparison**, switch the
synthetic process before drawing a conclusion. For the complete roster
and fresh simulation repeats, see the [explorer guide](docs/guides/explorer.md).

### Run the analysis

Choose one path. The first command produces a single reference run with
configured engine comparisons. The next two preview and execute the
entire fixture workflow, including the single run and downstream analyses.
Use a separate checkout to preserve earlier outputs.

```bash
uv run --frozen python scripts/02_run_pipeline.py --config configs/default.yaml
```

```bash
uv run --frozen python scripts/07_run_full_study.py --lane fixture --dry-run
uv run --frozen python scripts/07_run_full_study.py --lane fixture
```

Read the study report printed by the runner. For a complete rebuild with
the pinned Java simulator, use `--lane both` in a suitable environment.
The [study guide](docs/guides/study-execution.md) explains prerequisites,
single-writer output ownership, failure records and optional stages.
For an [offline simulator build](docs/guides/study-review.md#run-the-pinned-simulator-offline),
`AFR_OFFLINE=1` requires cached pinned source, JDK 21, Maven and its local
dependencies. Each build produces a fresh JAR.

### Review a completed study

After a fixture or combined study, inspect its decisions locally. The
[explorer](docs/guides/explorer.md) runs its own experiments. The
[study review](docs/guides/study-review.md) reads six study files without
refitting the models.

```bash
uv run --frozen python scripts/32_review_study.py
uv run --frozen python scripts/32_review_study.py --verify-only
```

Open `output/review/study.html`. Select a comparison to see its interval
and adjusted decision, then compare the two training protocols in
**Integrity**. Verification checks the whole page against the current
inputs and reader. Use a new `--output` filename to preserve earlier reviews.

### Render and verify a publication package

After generating the required analysis inputs, use the sibling template
checkout and its project slot. The publication finalizer checks generated
evidence and the freshness of the rendered outputs.

```bash
export TEMPLATE_REPO_ROOT=/path/to/template
uv run python scripts/z_generate_manuscript_variables.py
cd "$TEMPLATE_REPO_ROOT"
uv run python -m infrastructure.orchestration link-projects
uv run python scripts/pipeline/stage_03_render.py --project working/active_fractal_rabbit --skip-manuscript-hydration
cd projects/working/active_fractal_rabbit
uv run python scripts/29_finalize_publication_package.py
uv run python scripts/29_finalize_publication_package.py --verify-only
```

`$TEMPLATE_REPO_ROOT` is the sibling template checkout. The hydration command
writes `output/data/manuscript_variables.json` and the token-resolved
`output/manuscript/` tree; the render then reads that tree with
`--skip-manuscript-hydration` because the template's hydration subprocess
rejects a symlinked project slot. `./run.sh` is the
single gate entry point; each arm is one command and CI calls the same arm.
Hosted GitHub Actions is currently unavailable for the organization, so run
`./run.sh all` locally on the exact PR head; that run is the evidence. See
[`docs/RUN_GUIDE.md`](docs/RUN_GUIDE.md) for the arm list and
[`docs/_generated/gate-timings.md`](docs/_generated/gate-timings.md) for the
measured wall time per arm on the current host.

External FractalRabbit preparation:

```bash
uv run python scripts/01_prepare_fractalrabbit.py --config configs/fractalrabbit_external.yaml
uv run python scripts/02_run_pipeline.py --config configs/fractalrabbit_external.yaml
```

## Required local GNN check

Run the [project gate](docs/RUN_GUIDE.md) on a reviewed, clean checkout of
the live pull request head. Its GNN arm checks both specifications with the
[pinned shared reader](.github/GNN.md) and requires a nonempty parser suite
with zero skips. The hosted `gnn conformance (pinned)` job is optional.
[Branch enforcement](docs/todo/required-gnn-status-context-alignment.md)
is a separate administration decision.

Set `PR_NUMBER` to the pull request number. Use a detached Git worktree at
that revision, with uv and Python as pinned by this project. Set
`GNN_CHECKOUT` to an absolute path to a prepared clean parser checkout
at [the required revision](.github/gnn-pin.json) for offline use. Otherwise
the GNN arm clones the parser. Use a fresh evidence directory outside the
worktree and keep it with the review.

```bash
set -euo pipefail
repo=ActiveInferenceInstitute/active_fractal_rabbit
: "${PR_NUMBER:?Set PR_NUMBER}"
live_head() {
    gh pr view "$PR_NUMBER" --repo "$repo" --json headRefOid --jq .headRefOid
}
GNN_EXPECTED_HEAD=$(live_head)
GNN_SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/rabbit-gnn.XXXXXXXX")
export GNN_EXPECTED_HEAD GNN_SCRATCH
printf 'Retain evidence in %s\n' "$GNN_SCRATCH"
test "$(git rev-parse HEAD)" = "$GNN_EXPECTED_HEAD"
test -z "$(git status --porcelain --untracked-files=all)"
./run.sh all 2>&1 | tee "$GNN_SCRATCH/gate.log"
cat "$GNN_SCRATCH/gnn-result.json"
```

With `GNN_EXPECTED_HEAD` set, the GNN arm verifies both checkouts before and
after testing and refuses to reuse a receipt or test report. The local receipt
binds the Rabbit revision, parser revision, pin and JUnit report. Inspect the
reader output, `gnn-pytest.xml` and the entire gate log. A failed arm blocks
the merge even if the GNN arm passed. A new head requires a new run.

### Publish the local GNN result

An authorized maintainer publishes the reviewed result with GitHub CLI.
The test process never posts a status. Keep write credentials out of untrusted
test environments. After a successful run, use the same shell variables and
verify the report and live head again. The status description includes the
first 16 characters of the receipt digest.

```bash
context='gnn conformance (local)'
receipt="$GNN_SCRATCH/gnn-result.json"
digest_of() { shasum -a 256 "$1" | cut -d ' ' -f1; }
test "$(git rev-parse HEAD)" = "$GNN_EXPECTED_HEAD"
test -z "$(git status --porcelain --untracked-files=all)"
jq -e --arg head "$GNN_EXPECTED_HEAD" \
  --arg parser "$(jq -er .revision .github/gnn-pin.json)" \
  --arg pin "$(digest_of .github/gnn-pin.json)" \
  --arg xml "$(digest_of "$GNN_SCRATCH/gnn-pytest.xml")" '
  .source_head == $head and .parser_head == $parser and
  .pin_sha256 == $pin and .report_sha256 == $xml and
  .specifications > 0 and .tests > 0 and .skipped == 0' "$receipt"
digest=$(digest_of "$receipt")
description="Pinned GNN checks passed. Local receipt SHA-256 ${digest:0:16}"
test "$(live_head)" = "$GNN_EXPECTED_HEAD"
gh api --method POST "repos/$repo/statuses/$GNN_EXPECTED_HEAD" \
  -f state=success -f context="$context" -f description="$description"
gh api "repos/$repo/commits/$GNN_EXPECTED_HEAD/status" |
  jq -e --arg head "$GNN_EXPECTED_HEAD" --arg ctx "$context" --arg desc "$description" '
    .sha == $head and any(.statuses[]; .context == $ctx and
      .state == "success" and .description == $desc)'
test "$(live_head)" = "$GNN_EXPECTED_HEAD"
```

Check any required reviews and branch rules before merging. Match the merge
to the tested commit with `gh pr merge --match-head-commit`.

## Repository Layout Assigns Artifact Ownership

| Path | Purpose |
| --- | --- |
| `configs/` | Default fixture, external FractalRabbit, and `fixtures/` variant configs |
| `data/fixtures/` | Default 2,400-row fixture plus small regression/parser-contract CSV |
| `models/` | Generalized Notation Notation specs for the generative models (structural source of truth) plus the pinned upstream revision |
| `src/active_fractal_rabbit/` | Config, simulator boundary, observation, POMDP, inference, and loop code |
| `scripts/` | Thin CLI entrypoints |
| `tests/` | Unit, fixture-pipeline, and optional external integration tests |
| `docs/manuscript/` | Template-renderable research write-up |
| `output/` | Generated runs, figures, and manuscript variables |
| `LICENSE`, `LICENSE-DOCS.md`, `CITATION.cff`, `THIRD_PARTY_NOTICES.md` | Code, scholarly-output, citation, and third-party notice surfaces |
| `run.sh` | Single gate entry point: `lint`, `test`, `test-full`, `docs`, `gnn` arms |
| `TODO.md` | Project-scale roadmap and acceptance milestones |

## Configuration Groups Define Fixture, Model, and Artifact Lanes

The preferred config groups are:

- `fractalrabbit`: upstream pin, fixture/external execution, simulator parameters.
- `observation`: spatial discretization, bounds, time bins, speed thresholds, burst rule.
- `model`: smoothing, controls, preference prior, observation `modalities` (deep-latent lane), inference `engine` (`reference` / `both` with the real pymdp agent), and factorization options.
- `experiment`: sensitivity repetitions, additive holdout fraction, objective direction, tie-break policy.
- `figures`: enabled diagnostics (including `negative_controls`), DPI, palette, output/registry path.
- `closed_loop`: objective, iterations, and candidate simulator parameter overrides.
- `robustness`: realization count, upstream candidate attempts, pinned external
  fair-ladder repeat dimensions, and external-lane confirmation policy.

Top-level `inference:` keys are rejected; use the grouped `observation:` and `model:` blocks.

## Synthetic-Only Evidence Blocks Real-Trace Claims

This project analyzes synthetic waypoint data. It does not claim that inferred
latent states are real human intent, that FractalRabbit reproduces any specific
population, or that active-inference metrics validate operational decisions on
real mobility traces without separate empirical validation.

## InstituteOS sidecar

This repository carries a committed [`.aii/`](.aii/README.md) sidecar with curated
InstituteOS metadata (`aii-sidecar/v1`): category, maturity, ecosystem relations,
key artifacts, provenance, and portable tasks. The
[sidecar integration guide](.aii/docs/INTEGRATION.md) explains how InstituteOS
reads the metadata. The sidecar does not affect the project's build or runtime.

## Active Inference Skills

See the [repository skill bundle](skills/README.md) for portable procedures, their source revisions, and installation instructions.
