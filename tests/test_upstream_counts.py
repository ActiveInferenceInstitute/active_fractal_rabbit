"""Distinguish proposed upstream revisions from calls that actually ran."""

from __future__ import annotations

import json
from xml.etree import ElementTree

from matplotlib import rc_context
import pytest

from active_fractal_rabbit.figure_renderers.sensitivity import _upstream_sensitivity
from active_fractal_rabbit.manuscript_variables import compute_variables
from active_fractal_rabbit.robustness import run_and_write_upstream_sensitivity


def _produce(root, candidates, runner=None):
    path = run_and_write_upstream_sensitivity(
        root / "output/runs/upstream_sensitivity.json",
        current_commit="current",
        candidate_limit=len(candidates),
        candidate_provider=lambda limit: candidates[:limit],
        runner=runner,
    )
    return json.loads(path.read_text())


@pytest.mark.parametrize("success", ["first", "later", None])
def test_executions_include_failures_and_stop_at_first_success(repo_sandbox, success):
    candidates = ["first", "no_result", "later", "last"]
    calls = []

    def compare(revision):
        calls.append(revision)
        if revision == success:
            return {"revision_length": float(len(revision))}
        if revision == "first":
            raise RuntimeError("comparison failed")
        return None

    summary = _produce(repo_sandbox, candidates, compare)
    expected = candidates[: candidates.index(success) + 1] if success else candidates
    assert summary["attempted_commits"] == candidates
    assert calls == summary["executed_commits"] == expected
    assert summary["selected_commit"] == success
    assert set(summary["attempt_errors"]) == set(calls) - {success}
    variables = compute_variables(repo_sandbox)
    assert variables["UPSTREAM_SENSITIVITY_ATTEMPTS"] == str(len(candidates))
    assert variables["UPSTREAM_SENSITIVITY_EXECUTED"] == str(len(calls))


@pytest.mark.parametrize("candidates", [[], ["prior"], ["prior", "older"]])
def test_no_runner_means_zero_trials_and_only_candidates_in_plot(
    repo_sandbox, candidates
):
    summary = _produce(repo_sandbox, candidates)
    assert summary["status"] == "blocked"
    assert summary["attempted_commits"] == candidates
    assert summary["executed_commits"] == []
    assert not summary["attempt_errors"]
    variables = compute_variables(repo_sandbox)
    assert variables["UPSTREAM_SENSITIVITY_ATTEMPTS"] == str(len(candidates))
    assert variables["UPSTREAM_SENSITIVITY_EXECUTED"] == "0"

    chart = repo_sandbox / "blocked.svg"
    with rc_context({"svg.fonttype": "none"}):
        _upstream_sensitivity(summary, chart, {})
    labels = " ".join(ElementTree.parse(chart).getroot().itertext())
    assert f"{len(candidates)} candidate commit" in labels
    assert "attempted" not in labels


def test_legacy_summary_does_not_invent_execution_count(repo_sandbox):
    candidates = ["prior", "older"]
    legacy = _produce(repo_sandbox, candidates, lambda _sha: None)
    del legacy["executed_commits"]
    (repo_sandbox / "output/runs/upstream_sensitivity.json").write_text(
        json.dumps(legacy)
    )
    variables = compute_variables(repo_sandbox)
    assert variables["UPSTREAM_SENSITIVITY_ATTEMPTS"] == str(len(candidates))
    assert variables["UPSTREAM_SENSITIVITY_EXECUTED"] == "unavailable"
