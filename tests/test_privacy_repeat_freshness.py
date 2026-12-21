"""Bind the study's synthetic privacy audit to the exact current observations."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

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
    assert bound["independent_repeats"] is None
    assert bound["distinct_variance_inputs"] == 1
    assert bound["producer_bound_count"] == 0
    assert not bound["distinct_current_repeats"]
    assert not bound["can_claim_min_collection_replicates"]
    assert not bound["can_claim_graceful_repeated_tradeoff"]
    standalone = privacy_utility_frontier_repeats(
        config, realization_count=1, grid_regimes=(4, 2), n_shuffle=2
    )
    assert standalone["status"] == "complete"
    assert standalone["input_mode"] == "standalone_discovery"
    assert standalone["generation_id"] is None
    assert standalone["rows"][1]["source"] != str(distinct)


@pytest.mark.parametrize("use_canonical", [True, False])
def test_file_format_and_reused_sources_do_not_supply_new_draws(
    repo_sandbox, use_canonical
):
    config = _prepare(repo_sandbox)
    name = (
        "fractalrabbit_sample.csv"
        if use_canonical
        else "fractalrabbit_sample_large.csv"
    )
    source = repo_sandbox / "data/fixtures" / name
    copy = repo_sandbox / "alternate.csv"
    copy.write_bytes(source.read_text().replace("\n", "\r\n").encode())
    assert file_sha256(source) != file_sha256(copy)
    generation = VarianceGeneration("external", 2)
    for i, path in enumerate((copy, copy if use_canonical else source), 1):
        generation.sources[f"variance_realization_{i}"] = path, file_sha256(path)
    audit = privacy_utility_frontier_repeats(
        config, generation=generation, grid_regimes=(4, 2), n_shuffle=2
    )
    assert audit["completed_count"] == 3
    assert not audit["independent_repeats"]
    assert not audit["can_claim_min_collection_replicates"]
    assert not audit["can_claim_graceful_repeated_tradeoff"]
    assert audit["distinct_draws"] == (1 if use_canonical else 2)
    assert audit["distinct_variance_inputs"] == (0 if use_canonical else 1)
    assert audit["duplicate_of_canonical_count"] == (2 if use_canonical else 0)
    assert audit["rows"][2]["duplicate_of"] == (
        "canonical_fixture" if use_canonical else "variance_realization_1"
    )


def test_repeat_decisions_require_the_two_current_producer_results(
    repo_sandbox, monkeypatch
):
    """Exercise the receipt handoff with test-only variations of the checked rows."""
    from active_fractal_rabbit import pipeline
    from active_fractal_rabbit.robustness import run_and_write_variance_bands
    from active_fractal_rabbit.study_checks import _privacy

    source = repo_sandbox / "data/fixtures/fractalrabbit_sample_large.csv"
    fixture_config = repo_sandbox / "configs/default.yaml"
    generation = VarianceGeneration("external", 2)

    def produce(config, config_path):
        path = config.output_dir / "observations.csv"
        path.parent.mkdir(parents=True)
        # Distinct measured input rows do not demonstrate statistical independence.
        index = int(config.run_id.rsplit("_", 1)[-1])
        content = source.read_text().splitlines()
        parts = content[index].split(",")
        parts[2] = str(float(parts[2]) + 0.01 * index)
        content[index] = ",".join(parts)
        path.write_text("\n".join(content) + "\n")
        return SimpleNamespace(
            run_id=config.run_id,
            observations_path=path,
            metadata={
                "fractalrabbit_execution": "external",
                "observation_bundle": {"xy_sha256": file_sha256(path)},
            },
        )

    monkeypatch.setattr(pipeline, "run_pipeline", produce)
    variance_path = run_and_write_variance_bands(
        repo_sandbox / "configs/fractalrabbit_external.yaml",
        repo_sandbox / "variance.json",
        n_realizations=2,
        generation=generation,
    )
    variance = json.loads(variance_path.read_text())

    def audit():
        return privacy_utility_frontier_repeats(
            fixture_config, generation=generation, grid_regimes=(4, 2), n_shuffle=2
        )

    verified = audit()
    _privacy(verified, variance)
    assert verified["distinct_variance_inputs"] == verified["producer_bound_count"] == 2
    assert verified["distinct_current_repeats"] is True
    assert verified["independent_repeats"] is None
    assert verified["can_claim_min_collection_replicates"] is True
    assert verified["can_claim_graceful_repeated_tradeoff"] is True
    generation.observations_sha256.clear()
    unverified = audit()
    assert unverified["distinct_draws"] == verified["distinct_draws"]
    assert not unverified["distinct_current_repeats"]
    assert not unverified["can_claim_min_collection_replicates"]
    assert not unverified["can_claim_graceful_repeated_tradeoff"]
    with pytest.raises(ValueError, match="producer_bound_count"):
        _privacy(unverified, variance)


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
