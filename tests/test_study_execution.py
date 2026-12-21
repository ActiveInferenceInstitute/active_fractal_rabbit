"""Exercise the shared study plan and its local progress records without Java."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest
import yaml

from study_fixtures import external_result

from active_fractal_rabbit import study
from active_fractal_rabbit.study_execution import Stage, execute


@pytest.mark.parametrize("lane", ["fixture", "external", "both"])
def test_cli_plan_is_the_actual_stage_order_without_side_effects(
    lane, tmp_path, repo_sandbox, monkeypatch
):
    script = study.ROOT / "scripts/07_run_full_study.py"
    cache = tmp_path / "plot-cache"
    process = subprocess.run(
        [sys.executable, "-B", str(script), "--plan", "--lane", lane],
        cwd=tmp_path,
        env={**os.environ, "MPLCONFIGDIR": str(cache), "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    assert not cache.exists()
    plan = json.loads(process.stdout)
    assert plan["schema"] == "active-fractal-rabbit-study-plan-v1"
    assert plan["lane"] == lane
    assert plan["claim_boundary"] == "synthetic-only"
    assert all(len(item["sha256"]) == 64 for item in plan["inputs"])
    assert all(row["status"] == "planned" for row in plan["stages"])
    monkeypatch.setattr(study, "ROOT", repo_sandbox)
    names = [row["name"] for row in plan["stages"]]
    assert names == [step.name for step in study.Study(lane).stages]
    assert len(names) == len(set(names))
    assert names[0] == "preflight"
    assert ("fixture:pipeline" in names) == (lane != "external")
    assert ("external:pipeline" in names) == (lane != "fixture")
    assert ("claim_ledger_artifacts" in names) == (lane != "external")
    assert [f"external:{r['realization_id']}" for r in plan["external_repeats"]] == [
        name for name in names if name.startswith("external:pinned_external_repeat_")
    ]
    if lane != "external":
        assert (
            names.index("fixture:multiplicity_ledger")
            < names.index("fixture:regime_mechanism_synthesis")
            < names.index("fixture:figures")
            < names.index("manuscript_variables")
        )


def test_dry_run_never_calls_preflight_or_writes_to_the_project(
    repo_sandbox, monkeypatch, capsys
):
    monkeypatch.setattr(study, "ROOT", repo_sandbox)
    monkeypatch.setattr(study, "print_preflight", lambda: pytest.fail("probe"))
    monkeypatch.setattr(study, "external_lane_status", lambda: pytest.fail("probe"))
    assert study.main(["--dry-run"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["lane"] == "both"
    assert first["external_unavailable"] == "stop"
    assert study.main(["--plan"]) == 0
    assert json.loads(capsys.readouterr().out) == first
    assert not list((repo_sandbox / "output").iterdir())
    assert not (repo_sandbox / ".cache").exists()


def test_invalid_lanes_and_inconsistent_repeat_dimensions_abort_before_writing(
    repo_sandbox, monkeypatch
):
    monkeypatch.setattr(study, "ROOT", repo_sandbox)
    with pytest.raises(ValueError, match="expected fractalrabbit.execution=fixture"):
        study.Study("fixture", sweep_config="configs/fractalrabbit_external.yaml")
    path = repo_sandbox / "configs/fractalrabbit_external.yaml"
    config = yaml.safe_load(path.read_text())
    config["robustness"]["external_realization_fractal_dimensions"].reverse()
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="external_realization_fractal_dimensions"):
        study.Study("both")
    assert not list((repo_sandbox / "output").iterdir())


def test_unavailable_external_run_retains_the_reason_and_stops(
    repo_sandbox, monkeypatch
):
    monkeypatch.setattr(study, "ROOT", repo_sandbox)
    monkeypatch.setattr(study, "print_preflight", lambda: None)
    monkeypatch.setattr(study, "external_lane_status", lambda: (False, ["missing JDK"]))
    assert study.main(["--lane", "external"]) == 2
    (report,) = (repo_sandbox / "output/runs/study_reports").glob("*.json")
    data = json.loads(report.read_text())
    assert data["status"] == "blocked"
    assert data["stages"][0]["status"] == "blocked"
    assert "missing JDK" in data["error"]
    assert all(row["status"] == "not_run" for row in data["stages"][1:])


def test_permitted_fallback_reports_skips_and_keeps_fixture_work(
    repo_sandbox, monkeypatch, tmp_path
):
    monkeypatch.setattr(study, "ROOT", repo_sandbox)
    monkeypatch.setattr(study, "print_preflight", lambda: None)
    monkeypatch.setattr(
        study, "external_lane_status", lambda: (False, ["missing Maven"])
    )
    path = repo_sandbox / "configs/fractalrabbit_external.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["robustness"]["stop_on_external_unavailable"] = False
    path.write_text(yaml.safe_dump(raw))
    plan = study.Study("both")
    report = tmp_path / "partial.json"
    steps = (
        plan.stages[0],
        Stage("external:pipeline", lambda: pytest.fail("must skip")),
        Stage("fixture:pipeline", lambda: {"passed": True}),
    )
    assert execute(repo_sandbox, steps, plan.plan(), report) == 0
    data = json.loads(report.read_text())
    assert data["status"] == "partial"
    assert data["stages"][1]["status"] == "skipped"
    assert "missing Maven" in data["stages"][1]["reason"]
    assert data["stages"][2]["result"] == {"passed": True}


@pytest.mark.parametrize("stop", ["failed", "interrupted"])
def test_progress_survives_a_stage_failure_or_interrupt(tmp_path, stop):
    report = tmp_path / "progress.json"
    project = tmp_path / "project"
    project.mkdir()
    artifact = project / "synthetic.json"
    artifact.write_bytes(b"{}")

    def fail():
        running = json.loads(report.read_text())
        assert running["status"] == "running"
        assert running["stages"][1]["status"] == "running"
        if stop == "interrupted":
            raise KeyboardInterrupt
        raise ValueError("fixture unavailable")

    stages = (
        Stage("first", lambda: artifact),
        Stage("second", fail),
        Stage("third", lambda: pytest.fail("must stop")),
    )
    if stop == "interrupted":
        assert execute(project, stages, {}, report) == 130
    else:
        with pytest.raises(ValueError, match="fixture unavailable"):
            execute(project, stages, {}, report)
    data = json.loads(report.read_text())
    assert data["status"] == stop
    assert data["elapsed_seconds"] >= 0
    assert [s["status"] for s in data["stages"]] == ["completed", stop, "not_run"]
    assert data["stages"][0]["result"] == {
        "path": "synthetic.json",
        "sha256": hashlib.sha256(b"{}").hexdigest(),
    }
    assert data["stages"][1]["elapsed_seconds"] >= 0
    assert data["stages"][1]["error"] == data["error"]


def test_report_refuses_existing_files_and_canonical_output_names(tmp_path):
    root = tmp_path / "project"
    retained = tmp_path / "retained.json"
    retained.write_bytes(b"historical")
    with pytest.raises(FileExistsError):
        execute(root, (), {}, retained)
    assert retained.read_bytes() == b"historical"
    with pytest.raises(ValueError, match="reports belong under"):
        execute(root, (), {}, root / "output/runs/claim_audit.json")
    assert not root.exists()


def test_no_run_marker_cannot_silently_supply_old_observations(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    marker = study._external_observations_path(None)
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"historical")
    with pytest.raises(ValueError, match="historical observations"):
        study._external_observations_path(None)
    assert marker.read_bytes() == b"historical"


def _completed_simulation(tmp_path, name):
    path = tmp_path / name / "observations.csv"
    path.parent.mkdir()
    path.write_bytes(
        (study.ROOT / "data/fixtures/fractalrabbit_sample.csv").read_bytes()
    )
    return external_result(path, run_id=name)


@pytest.mark.parametrize(
    "change", ["missing", "replaced", "symlink", "no_digest", "no_metadata", "fixture"]
)
def test_completed_external_draw_cannot_silently_change_lane_or_bytes(tmp_path, change):
    result = _completed_simulation(tmp_path, "simulation")
    path = result.observations_path
    assert study._external_observations_path(result) == path
    if change == "missing":
        path.unlink()
    elif change == "replaced":
        path.write_bytes(path.read_bytes() + b"\n")
    elif change == "symlink":
        path.unlink()
        path.symlink_to(study.ROOT / "data/fixtures/fractalrabbit_sample.csv")
    elif change == "no_digest":
        result.metadata["observation_bundle"].clear()
    elif change == "no_metadata":
        result.metadata.clear()
    else:
        result.metadata["fractalrabbit_execution"] = "fixture"
    with pytest.raises(ValueError, match="external observations"):
        study._external_observations_path(result)


@pytest.mark.parametrize(
    "stage,writer",
    [
        ("anticipatory", "run_and_write_anticipatory"),
        ("forward_gates", "run_and_write_forward_gates"),
        ("fair_inference", "run_and_write_fair_inference"),
        ("fair_external_realizations", "write_fair_external_realizations"),
    ],
)
def test_readers_recheck_current_draw_and_repeats_before_scoring(
    tmp_path, monkeypatch, stage, writer
):
    current = _completed_simulation(tmp_path, "current")
    repeat = _completed_simulation(tmp_path, "repeat")
    results = iter([current, repeat])
    calls = []
    monkeypatch.setattr(study, "run_pipeline", lambda *args: next(results))
    monkeypatch.setattr(
        study, writer, lambda *args, **kwargs: calls.append((args, kwargs))
    )
    plan = study.Study("both")
    plan._external_pipeline()
    name, _ = next(study._repeat_configs(plan.external_config))
    plan._repeat(name)
    step = next(s for s in plan.stages if s.name == f"fixture:{stage}")
    step.action()
    assert len(calls) == 1
    if stage.startswith("fair"):
        assert calls[0][0][-1][name] == repeat.observations_path
        repeat.observations_path.write_text("a different draw")
    else:
        current.observations_path.unlink()
    with pytest.raises(ValueError, match="external observations"):
        step.action()
    assert len(calls) == 1


@pytest.mark.parametrize("when", ["sweep", "figures"])
@pytest.mark.parametrize(
    "change", ["unchanged", "primary_bytes", "primary_symlink", "repeat_missing"]
)
def test_external_study_checks_all_inputs_before_figures_and_completion(
    tmp_path, monkeypatch, when, change
):
    produced = []
    reads = []

    def producer(config, _):
        result = _completed_simulation(tmp_path, config.run_id)
        produced.append(result.observations_path)
        return result

    def mutate(place):
        if when != place or change == "unchanged":
            return
        if change == "primary_bytes":
            produced[0].write_bytes(produced[0].read_bytes() + b"\n")
        elif change == "primary_symlink":
            produced[0].unlink()
            produced[0].symlink_to(produced[-1])
        else:
            produced[-1].unlink()

    def render(path, _):
        reads.append(path)
        mutate("figures")
        return {}

    monkeypatch.setattr(study, "run_pipeline", producer)
    monkeypatch.setattr(study, "run_replicated_sensitivity", lambda _: mutate("sweep"))
    monkeypatch.setattr(study, "generate_figures", render)
    monkeypatch.setattr(study, "external_lane_status", lambda: (True, []))
    monkeypatch.setattr(study, "print_preflight", lambda: None)
    plan = study.Study("external")
    report = tmp_path / "output/runs/study_reports/progress.json"
    if change == "unchanged":
        assert execute(tmp_path, plan.stages, plan.plan(), report) == 0
        assert json.loads(report.read_text())["status"] == "completed"
        assert reads == [produced[0].parent]
    else:
        with pytest.raises(ValueError, match="external observations"):
            execute(tmp_path, plan.stages, plan.plan(), report)
        saved = json.loads(report.read_text())
        assert saved["status"] == "failed"
        assert saved["stages"][-1]["status"] == "failed"
        assert reads == ([] if when == "sweep" else [produced[0].parent])


def test_combined_study_rechecks_repeats_at_final_success(tmp_path, monkeypatch):
    current = _completed_simulation(tmp_path, "current")
    repeat = _completed_simulation(tmp_path, "repeat")

    def verify(_):
        repeat.observations_path.unlink()
        return {"passed": True}

    monkeypatch.setattr(study, "verify_claim_ledger_artifacts", verify)
    plan = study.Study("both")
    plan.realizations = {
        "current_external_realization": current,
        "pinned_external_repeat_1": repeat,
    }
    plan.external_result = current
    with pytest.raises(ValueError, match="external observations"):
        plan.stages[-1].action()
