"""Bind the study's synthetic privacy audit to the exact current observations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from active_fractal_rabbit import study
from active_fractal_rabbit.fractalrabbit import file_sha256
from active_fractal_rabbit.privacy_utility_repeats import (
    privacy_utility_frontier_repeats,
)
from active_fractal_rabbit.robustness import VarianceGeneration


def _prepare(root: Path) -> Path:
    config = root / "configs/default.yaml"
    raw = yaml.safe_load(config.read_text())
    raw["output_dir"] = "owned_collection/base"
    raw["fractalrabbit"]["fixture_csv"] = "data/fixtures/fractalrabbit_sample.csv"
    raw["robustness"]["n_realizations"] = 2
    config.write_text(yaml.safe_dump(raw))
    # A real, different draw in the legacy location must not make the study
    # report independent repeats. Leave it in place throughout the audit.
    historical = root / "output/runs/variance_realization_1/observations.csv"
    historical.parent.mkdir(parents=True)
    historical.write_bytes(
        (root / "data/fixtures/fractalrabbit_sample_large.csv").read_bytes()
    )
    return config


@pytest.mark.parametrize("lane", ["fixture", "both"])
def test_study_reads_only_current_fixture_reruns(repo_sandbox, monkeypatch, lane):
    _prepare(repo_sandbox)
    monkeypatch.setattr(study, "ROOT", repo_sandbox)
    if lane == "both":
        external = repo_sandbox / "configs/fractalrabbit_external.yaml"
        raw = yaml.safe_load(external.read_text())
        raw["robustness"]["stop_on_external_unavailable"] = False
        external.write_text(yaml.safe_dump(raw))
        monkeypatch.setattr(study, "print_preflight", lambda: None)
        monkeypatch.setattr(study, "external_lane_status", lambda: (False, ["offline"]))

    plan = study.Study(lane)
    stages = {stage.name: stage.action for stage in plan.stages}
    producer = "fixture:variance_bands"
    consumer = "fixture:privacy_utility_repeats"
    assert list(stages).index(producer) < list(stages).index(consumer)
    if lane == "both":
        assert "skip_external" in stages["preflight"]()
    with pytest.raises(RuntimeError, match="current variance generation"):
        stages[consumer]()

    variance = json.loads(stages[producer]().read_text())
    repeats = json.loads(stages[consumer]().read_text())
    assert repeats["input_mode"] == "current_generation"
    assert repeats["execution"] == variance["execution"] == "fixture"
    assert repeats["required_realization_count"] == variance["n_realizations"] == 2
    assert repeats["generation_id"] == variance["generation_id"]
    assert repeats["completed_count"] == 3
    assert repeats["status"] == "complete_duplicate_reruns_only"
    assert not repeats["independent_repeats"]
    assert not repeats["can_claim_min_collection_replicates"]
    assert not repeats["can_claim_graceful_repeated_tradeoff"]
    for row in repeats["rows"][1:]:
        receipt = variance["observation_sources"][row["realization_id"]]
        assert Path(row["source"]).is_relative_to(repo_sandbox / "owned_collection")
        assert row["source"] == receipt["path"]
        assert row["content_sha256"] == receipt["sha256"]

    # Even if another producer replaces a valid CSV after variance generation,
    # the consumer must not silently switch to a new draw or a prior output.
    current = Path(repeats["rows"][1]["source"])
    current.write_bytes(
        (repo_sandbox / "data/fixtures/fractalrabbit_sample_large.csv").read_bytes()
    )
    partial = json.loads(stages[consumer]().read_text())
    assert partial["status"] == "partial_repeats_unavailable"
    assert partial["rows"][1]["status"] == "unavailable"
    assert "changed" in partial["rows"][1]["reason"]
    assert partial["completed_count"] == 2
    assert not partial["all_required_completed"]
    assert not partial["can_claim_graceful_repeated_tradeoff"]
    assert not partial["can_claim_min_collection_replicates"]

    if lane == "both":
        assert "skip_external" in stages["preflight"]()
        with pytest.raises(RuntimeError, match="current variance generation"):
            stages[consumer]()


def test_unreturned_and_missing_are_unavailable_even_with_legacy_draw(repo_sandbox):
    config = _prepare(repo_sandbox)
    draws = VarianceGeneration("external", 3)
    distinct = repo_sandbox / "data/fixtures/fractalrabbit_sample_large.csv"
    draws.sources["variance_realization_2"] = distinct, file_sha256(distinct)
    draws.sources["variance_realization_3"] = (
        repo_sandbox / "missing.csv",
        file_sha256(distinct),
    )
    audit = privacy_utility_frontier_repeats(
        config, generation=draws, grid_regimes=(4, 2), n_shuffle=2
    )
    assert audit["required_realization_count"] == 3
    assert audit["status"] == "partial_repeats_unavailable"
    assert audit["unavailable_count"] == 2
    assert audit["completed_count"] == 2
    assert audit["rows"][1]["source"] is None
    assert "not returned" in audit["rows"][1]["reason"]
    assert "missing" in audit["rows"][3]["reason"]
    assert audit["distinct_draws"] == 2
    assert not audit["all_required_completed"]
    assert not audit["can_claim_graceful_repeated_tradeoff"]
    assert not audit["can_claim_min_collection_replicates"]
    with pytest.raises(ValueError, match="disagrees"):
        privacy_utility_frontier_repeats(config, realization_count=1, generation=draws)


def test_complete_distinct_generation_and_standalone_discovery(repo_sandbox):
    config = _prepare(repo_sandbox)
    draws = VarianceGeneration("external", 1)
    distinct = repo_sandbox / "data/fixtures/fractalrabbit_sample_large.csv"
    draws.sources["variance_realization_1"] = distinct, file_sha256(distinct)
    bound = privacy_utility_frontier_repeats(
        config, generation=draws, grid_regimes=(4, 2), n_shuffle=2
    )
    assert bound["status"] == "complete"
    assert bound["all_required_completed"]
    assert bound["generation_id"] == draws.generation_id
    assert bound["rows"][1]["source"] == str(distinct)
    assert bound["independent_repeats"]
    standalone = privacy_utility_frontier_repeats(
        config, realization_count=1, grid_regimes=(4, 2), n_shuffle=2
    )
    assert standalone["status"] == "complete"
    assert standalone["input_mode"] == "standalone_discovery"
    assert standalone["generation_id"] is None
    assert standalone["rows"][1]["source"] != str(distinct)


def test_study_report_separates_duplicate_runs_from_incomplete_audit(
    repo_sandbox, monkeypatch, tmp_path
):
    _prepare(repo_sandbox)
    monkeypatch.setattr(study, "ROOT", repo_sandbox)
    plan = study.Study("fixture")
    steps = tuple(
        stage
        for stage in plan.stages
        if stage.name in {"fixture:variance_bands", "fixture:privacy_utility_repeats"}
    )
    report = tmp_path / "complete.json"
    assert study.execute(repo_sandbox, steps, plan.plan(), report) == 0
    outcome = json.loads(report.read_text())
    assert outcome["status"] == "completed"
    variance, repeats = (stage["result"] for stage in outcome["stages"])
    assert repeats["status"] == "complete_duplicate_reruns_only"
    assert variance["generation_id"] == repeats["generation_id"]
    assert variance["n_realizations"] == repeats["required_realization_count"]
    assert not repeats["independent_repeats"]
    assert repeats["sha256"] == file_sha256(repo_sandbox / repeats["path"])

    def replace_draw():
        path = repo_sandbox / "owned_collection/variance_realization_1/observations.csv"
        path.write_bytes(b"changed data")

    report = tmp_path / "incomplete.json"
    steps = (steps[0], study.Stage("replace_draw", replace_draw), steps[1])
    assert study.execute(repo_sandbox, steps, plan.plan(), report) == 0
    outcome = json.loads(report.read_text())
    assert outcome["status"] == "partial"
    assert outcome["stages"][-1]["status"] == "partial"
    latest = outcome["stages"][-1]["result"]
    assert latest["generation_id"] != repeats["generation_id"]
    assert latest["status"] == "partial_repeats_unavailable"
    assert not latest["all_required_completed"]
    assert latest["unavailable_count"] == 1
