"""Assemble and verify a portable, self-contained snapshot with tabular exports."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path

from ..fractalrabbit import file_sha256
from ..projection import run_projection
from ..publication import publish_files
from ..region_replication import run_replications
from ..region_trial import run_trial
from .replay import CONFIG, ROOT, replay_fixture

ASSETS = Path(__file__).parent
DEFAULT_OUTPUT = ROOT / "output" / "runs" / "explorer"
MARKER = "manifest.json"
SCHEMA = "rabbit-explorer/v1"


def _code_digest() -> str:
    """Bind the full package including rendering assets without host-specific paths."""
    src = ASSETS.parent
    digest = hashlib.sha256()
    for path in sorted(src.rglob("*")):
        if path.suffix in {".py", ".css", ".js", ".html"}:
            digest.update(path.relative_to(src).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _json(data: dict) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _render(data: dict) -> bytes:
    def asset(name: str) -> str:
        return (ASSETS / name).read_text(encoding="utf-8")

    # Put JSON in a non-executable script element. Escape all HTML tag starts.
    page = (
        asset("index.html")
        .replace("/*STYLE*/", asset("style.css"))
        .replace("/*SCRIPT*/", asset("reader.js"))
        .replace("/*DATA*/", _json(data).replace("<", r"\u003c"))
    )
    return page.encode()


def _csv(rows) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerows(rows)
    return stream.getvalue().encode()


def _predictions(replay: dict):
    yield (
        "traveller",
        "report",
        "day",
        "x_km",
        "y_km",
        "true_cell",
        "location",
        "predicted_cell",
        "p_true",
        "entropy_nats",
        "loss_nats",
    )
    for traveller in replay["travellers"]:
        for i, r in enumerate(traveller["reports"], start=1):
            for key in sorted(replay["modes"]):
                m = r[key]
                p = m["p"]
                yield (
                    traveller["id"],
                    i,
                    r["day"],
                    r["x"],
                    r["y"],
                    r["cell"],
                    key,
                    p.index(max(p)),
                    p[r["cell"]],
                    m["entropy"],
                    m["loss"],
                )


def _scores(trial: dict):
    yield (
        "lane",
        "model",
        "steps",
        "held_out",
        "loss_nats",
        "accuracy",
        "brier_per_cell",
        "ece",
        "gain_nats",
        "gain_low",
        "gain_high",
        "task_sha256",
    )
    for lane in trial["lanes"]:
        for row in lane["rows"]:
            yield (
                lane["lane"],
                row["name"],
                lane["n_steps"],
                lane["held_out"],
                row["mean_loss"],
                row["accuracy"],
                row["brier_per_cell"],
                row["ece"],
                row["gain_nats"],
                *row["gain_ci"],
                lane["task_sha256"],
            )


def _replicates(results: dict):
    yield (
        "lane",
        "replicate",
        "gen_seed",
        "split_seed",
        "noise_seed",
        "strength",
        "held_out",
        "n_steps",
        "region_loss_nats",
        "control",
        "control_loss_nats",
        "gain_nats",
        "task_sha256",
    )
    for lane in results["lanes"]:
        for r in lane["replicates"]:
            for control in results["controls"]:
                yield (
                    lane["lane"],
                    r["replicate"],
                    r["gen_seed"],
                    r["split_seed"],
                    r["noise_seed"],
                    r["strength"],
                    r["held_out"],
                    r["n_steps"],
                    r["region_loss_nats"],
                    control,
                    r["control_loss_nats"][control],
                    r["gain_nats"][control],
                    r["task_sha256"],
                )


def _files(data: dict) -> dict[str, bytes]:
    files = {
        "snapshot.json": (_json(data) + "\n").encode(),
        "index.html": _render(data),
        "replay.csv": _csv(_predictions(data["replay"])),
        "comparison.csv": _csv(_scores(data["trial"])),
    }
    if data.get("replications"):
        files["replications.csv"] = _csv(_replicates(data["replications"]))
    checks = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files[MARKER] = (_json({"schema": SCHEMA, "sha256": checks}) + "\n").encode()
    return files


def _check_path(directory: Path) -> None:
    if any(p.is_symlink() for p in (directory, *directory.parents)):
        raise ValueError("Choose an explorer directory without symlink components")


def verify_explorer(directory: Path = DEFAULT_OUTPUT) -> dict:
    """Check all bytes and reconstructed views. Never execute the saved HTML."""
    _check_path(directory)
    if any(p.is_symlink() or not p.is_file() for p in directory.iterdir()):
        raise ValueError("Explorer directory contains nonregular files")
    data = json.loads((directory / "snapshot.json").read_bytes())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("Unrecognized explorer snapshot")
    try:
        expected = _files(data)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid explorer snapshot") from exc
    if set(expected) != {p.name for p in directory.iterdir()}:
        raise ValueError("Missing or unrelated files in explorer directory")
    for name, content in expected.items():
        if (directory / name).read_bytes() != content:
            raise ValueError(f"Explorer mismatch in {name}. Use a fresh directory.")
    return data


def build_explorer(
    directory: Path = DEFAULT_OUTPUT, *, full: bool = False, repeats: int = 0
) -> Path:
    """Write only to a new directory or an intact explorer of the same mode."""
    _check_path(directory)
    if type(repeats) is not int or not 0 <= repeats <= 100:
        raise ValueError("Choose 0 to 100 additional repeats")
    if directory.exists() and any(directory.iterdir()):
        previous = verify_explorer(directory)
        if (
            previous["trial"]["mode"] != ("full" if full else "quick")
            or previous.get("replications", {}).get("repeats", 0) != repeats
        ):
            raise ValueError("Choose a separate directory for a different trial mode")
    data = {
        "schema": SCHEMA,
        "claim_boundary": "synthetic-only",
        "package_sha256": _code_digest(),
        "config_sha256": file_sha256(CONFIG),
        "lock_sha256": file_sha256(ROOT / "uv.lock"),
        "replay": replay_fixture(),
        "projection": run_projection(),
        "trial": run_trial(CONFIG, full=full),
    }
    if repeats:
        data["replications"] = run_replications(
            CONFIG, repeats=repeats, n_travellers=data["trial"]["travellers"]
        )
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".explorer-") as tmp:
        for name, content in _files(data).items():
            (Path(tmp) / name).write_bytes(content)
        publish_files(Path(tmp), directory, marker=MARKER)
    verify_explorer(directory)
    return directory / "index.html"
