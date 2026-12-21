"""Failure handling and ownership boundaries for generated file sets."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from active_fractal_rabbit.publication import publish_files


@pytest.fixture
def batch(tmp_path: Path) -> tuple[Path, Path]:
    staging = tmp_path / "stage"
    staging.mkdir()
    for name in ("complete.json", "new.csv", "result.json"):
        (staging / name).write_text("updated", encoding="utf-8")
    return staging, tmp_path / "output"


def test_publish_files_creates_destination_and_moves_only_staged_members(batch):
    stage, output = batch
    publish_files(stage, output, marker="complete.json")
    assert not list(stage.iterdir())
    assert {p.name for p in output.iterdir()} == {
        "complete.json",
        "new.csv",
        "result.json",
    }


def test_publication_requires_its_marker_and_separate_directories(batch):
    stage, output = batch
    with pytest.raises(ValueError, match="completion marker"):
        publish_files(stage, output, marker="missing.json")
    assert not output.exists()
    with pytest.raises(ValueError, match="different directories"):
        publish_files(stage, stage, marker="complete.json")
    assert (stage / "result.json").exists()


@pytest.mark.parametrize("location", ["staged", "destination", "directory"])
def test_nonregular_member_fails_before_publication(batch, location):
    stage, output = batch
    output.mkdir()
    (output / "complete.json").write_text("prior", encoding="utf-8")
    if location == "staged":
        (stage / "link").symlink_to(output / "complete.json")
    elif location == "destination":
        (output / "result.json").symlink_to(output / "complete.json")
    else:
        (output / "result.json").mkdir()

    with pytest.raises(ValueError, match="staged member|nonregular destination"):
        publish_files(stage, output, marker="complete.json")
    assert (output / "complete.json").read_text(encoding="utf-8") == "prior"
    assert not (output / "new.csv").exists()


def test_publication_refuses_symlink_directory(batch):
    stage, output = batch
    output.mkdir()
    alias = output.with_name("alias")
    alias.symlink_to(output, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        publish_files(stage, alias, marker="complete.json")
    assert not list(output.iterdir())


@pytest.mark.parametrize("rollback_error", [False, True])
def test_failed_marker_rollback_restores_or_retains_original_files(
    batch, monkeypatch, rollback_error
):
    stage, output = batch
    output.mkdir()
    for name in ("complete.json", "result.json", "unrelated"):
        (output / name).write_text("prior", encoding="utf-8")
    replace = os.replace
    attempted = []

    def fail_marker(source, target):
        if source.parent == stage:
            attempted.append(target.name)
            if target.name == "complete.json":
                raise OSError("marker write failed")
        elif rollback_error:
            raise OSError("restore failed")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_marker)
    if rollback_error:
        with pytest.raises(ExceptionGroup) as exc:
            publish_files(stage, output, marker="complete.json")
        (backup,) = output.glob(".previous-*")
        assert str(backup) in exc.value.message
        assert (backup / "result.json").read_text(encoding="utf-8") == "prior"
        assert [str(e) for e in exc.value.exceptions] == [
            "marker write failed",
            "restore failed",
        ]
    else:
        with pytest.raises(OSError, match="marker write failed"):
            publish_files(stage, output, marker="complete.json")
        assert (output / "result.json").read_text(encoding="utf-8") == "prior"
        assert not list(output.glob(".previous-*"))
    assert attempted == ["new.csv", "result.json", "complete.json"]
    assert not (output / "new.csv").exists()
    assert (output / "complete.json").read_text(encoding="utf-8") == "prior"
    assert (output / "unrelated").read_text(encoding="utf-8") == "prior"
