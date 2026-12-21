"""Ordered study planning and atomic progress reports for a single invocation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from uuid import uuid4

from .types import PipelineResult


@dataclass(frozen=True)
class Stage:
    name: str
    action: Callable[[], object]
    report_fields: tuple[str, ...] = ()


class StudyBlocked(RuntimeError):
    """The requested study cannot run with the available toolchain."""


def display_path(path: Path, root: Path) -> str:
    return str(path.relative_to(root) if path.is_relative_to(root) else path)


def file_record(path: Path, root: Path) -> dict[str, object]:
    """Bind a producer-returned file without discovering unrelated historical outputs."""
    record = {"path": display_path(path, root)}
    if path.is_file():
        with path.open("rb") as stream:
            record["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return record


def _result(
    value: object, root: Path, report_fields: tuple[str, ...] = ()
) -> dict[str, object]:
    if isinstance(value, PipelineResult):
        return {
            "run_id": value.run_id,
            "observations": file_record(value.observations_path, root),
            "artifacts": {
                key: file_record(path, root)
                for key, path in value.artifacts.items()
                if key in {"metrics", "provenance_manifest"}
            },
        }
    if isinstance(value, Path):
        if not report_fields:
            return file_record(value, root)
        # Bind selected outcome fields and the receipt to the same bytes.
        content = value.read_bytes()
        payload = json.loads(content)
        return {
            "path": display_path(value, root),
            "sha256": hashlib.sha256(content).hexdigest(),
            **{key: payload[key] for key in report_fields},
        }
    if isinstance(value, Mapping):
        # Keep the runtime report compact. Never copy observations or large
        # analysis payloads into it. Their own producers retain the evidence.
        return {
            key: file_record(item, root) if isinstance(item, Path) else item
            for key, item in value.items()
            if isinstance(item, Path)
            or (
                key in {"status", "passed", "next", "required_analysis_paths"}
                and isinstance(item, (str, bool, int))
            )
        }
    return {}


def _checkpoint(path: Path, payload: dict[str, object]) -> None:
    """A reader sees a complete JSON document even during a long stage."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _report_path(root: Path, requested: Path | None, run_id: str) -> Path:
    directory = root / "output/runs/study_reports"
    path = (requested or directory / f"{run_id}.json").absolute()
    resolved = path.resolve()
    if resolved.is_relative_to(root) and not resolved.is_relative_to(directory):
        raise ValueError(f"In-project reports belong under {directory}")
    if path.suffix != ".json":
        raise ValueError(f"Study report must use a .json filename: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive reservation rejects existing reports and dangling symlinks.
    with path.open("x"):
        pass
    return path


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def execute(
    root: Path,
    stages: tuple[Stage, ...],
    plan: dict[str, object],
    report: Path | None,
) -> int:
    """Run serially, preserving the failing stage and any completed predecessors."""
    run_id = uuid4().hex
    path = _report_path(root, report, run_id)
    records = [{"name": stage.name, "status": "pending"} for stage in stages]
    payload = {
        **plan,
        "schema": "active-fractal-rabbit-study-report-v1",
        "run_id": run_id,
        "started_at": _utc(),
        "stages": records,
        "status": "running",
    }
    print(f"Study report: {path}", flush=True)
    start = time.perf_counter()
    skip_external = ""
    partial = False
    try:
        for stage, row in zip(stages, records, strict=True):
            if skip_external and stage.name.startswith("external:"):
                row.update(status="skipped", reason=skip_external)
                continue
            row.update(status="running", started_at=_utc())
            _checkpoint(path, payload)
            print(f"Starting {stage.name}", flush=True)
            stage_start = time.perf_counter()
            try:
                result = stage.action()
                if stage.name == "preflight" and isinstance(result, dict):
                    skip_external = result.get("skip_external", "")
                outcome = _result(result, root, stage.report_fields)
                incomplete = outcome.get("all_required_completed") is False
                partial |= incomplete
                row.update(
                    status="partial" if incomplete else "completed", result=outcome
                )
            finally:
                row["elapsed_seconds"] = time.perf_counter() - stage_start
            payload["elapsed_seconds"] = time.perf_counter() - start
            _checkpoint(path, payload)
        payload["status"] = "partial" if skip_external or partial else "completed"
        return 0
    except BaseException as exc:
        status = "failed"
        if isinstance(exc, KeyboardInterrupt):
            status = "interrupted"
        elif isinstance(exc, StudyBlocked):
            status = "blocked"
        payload.update(status=status, error=f"{type(exc).__name__}: {exc}")
        for row in records:
            if row["status"] == "running":
                row.update(status=status, error=payload["error"])
            elif row["status"] == "pending":
                row["status"] = "not_run"
        if isinstance(exc, StudyBlocked):
            print(str(exc), file=sys.stderr)
            return 2
        if isinstance(exc, KeyboardInterrupt):
            return 130
        raise
    finally:
        payload.update(finished_at=_utc(), elapsed_seconds=time.perf_counter() - start)
        _checkpoint(path, payload)
        print("\nfull-study stages:")
        for row in records:
            print(
                f"  {row['name']:28s} {row.get('elapsed_seconds', 0):7.2f}s  {row['status']}"
            )
        print(f"Study {payload['status']}: {path}")
