"""Publish a flat set of generated files with one completion marker."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path


def publish_files(staging: Path, destination: Path, *, marker: str) -> None:
    """Install regular files, moving the completion marker last.

    The caller owns the temporary staging directory on the destination
    filesystem and serializes writers. Only staged names are replaced. A
    failed installation restores previous files and removes newly installed
    ones. If recovery fails, its exception names the retained backup directory.
    Individual replacements are atomic, the whole directory update is not.
    """
    if staging.is_symlink() or destination.is_symlink():
        raise ValueError("Publication directories must not be symlinks")
    if destination.exists() and staging.samefile(destination):
        raise ValueError("Staging and destination must be different directories")
    files = sorted(staging.iterdir(), key=lambda p: (p.name == marker, p.name))
    if not files or files[-1].name != marker:
        raise ValueError(f"Missing staged completion marker: {marker!r}")
    for source in files:
        target = destination / source.name
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Unexpected staged member: {source}")
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Refusing nonregular destination: {target}")

    destination.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix=".previous-", dir=destination))
    installed: list[Path] = []
    retain_backup = False
    try:
        for source in files:
            target = destination / source.name
            if target.exists():
                shutil.copy2(target, backup / target.name)
            os.replace(source, target)
            installed.append(target)
    except BaseException as failure:
        errors: list[BaseException] = []
        for target in reversed(installed):
            try:
                previous = backup / target.name
                if previous.exists():
                    os.replace(previous, target)
                else:
                    target.unlink()
            except BaseException as error:
                errors.append(error)
        if errors:
            retain_backup = True
            raise BaseExceptionGroup(
                f"Publication and rollback failed. Prior files retained at {backup}",
                [failure, *errors],
            )
        raise
    finally:
        if not retain_backup:
            shutil.rmtree(backup)
