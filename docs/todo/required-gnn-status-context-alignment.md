# Required GNN Status Context Does Not Match The Live Ruleset

Source task: `afr-45`
Status: blocked
Top-level signpost phrase: GNN status context mismatch

## Current Evidence

On November 29, 2026 (Pacific time), GitHub reported an active
`require-pr-check` ruleset with an empty `rules` array. The effective `main`
rules covered deletion and non-fast-forward updates. The classic protection
record showed status check enforcement off with empty `checks` and `contexts`
arrays. GitHub enforced neither GNN context on `main` at that readback.
[Ruleset 26570052](https://api.github.com/repos/ActiveInferenceInstitute/active_fractal_rabbit/rulesets/26570052) ·
[Effective main rules](https://api.github.com/repos/ActiveInferenceInstitute/active_fractal_rabbit/rules/branches/main) ·
[Main branch record](https://api.github.com/repos/ActiveInferenceInstitute/active_fractal_rabbit/branches/main)

The earlier record named the hosted `gnn conformance (pinned)` context during
the shared-reader cutover in PR #24. The corresponding Actions run failed
before creating any jobs. [Cutover PR](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/pull/24) ·
[Historical run](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/actions/runs/43280673571)

Contributors still run the GNN gate on the exact PR head and use the
source-bound local result. The project guide documents the local context
`gnn conformance (local)`, the GitVault receipt and publication procedure,
and the optional hosted check. [Local GNN gate](../../README.md#required-local-gnn-check)

## Blocked And Unblocked Conditions

An Institute repository administrator owns the ruleset decision and must
configure any enforced check. The intended context for the offline gate is
`gnn conformance (local)`.

## Implementation Scope

If an administrator enables the local context, confirm that it appears in the
effective `main` rules. Use the existing GitVault procedure for submitting the
source-bound result and verify that GitHub lists the context among the passing
required checks on the same PR head. [Publication procedure](../../README.md#publish-the-local-gnn-result)

## Non-Goals

Do not reintroduce a hosted-only evidence path, treat an Actions run as the
standard gate, relax the zero-skip parser requirement, or advance the GNN pin.
Do not edit `docs/_generated/gate-timings.md` by hand; `./run.sh bench` owns it.

## Acceptance Gates

The ruleset's required context reads `gnn conformance (local)`; the merged PR
head carries that context as `success`; `./run.sh gnn` still fails on a reader
finding or a skipped parser test; `./run.sh docs` and
`pytest tests/test_docs_contract.py` pass.

## Artifact And Provenance Surfaces

Primary surfaces are `.github/gnn-pin.json`, `.github/GNN.md`, `README.md`,
`docs/RUN_GUIDE.md`, the GitVault execution receipt plus the zero-skip
`gnn-pytest.xml` report, and `docs/_generated/gate-timings.md`.

## Claim Boundary

This is repository governance and does not move the synthetic-only evidence
boundary. No pin, artifact, or manuscript claim changes because a status
context is renamed.
