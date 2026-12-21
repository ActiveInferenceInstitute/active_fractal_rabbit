"""An offline experiment must preserve the numerical record outside the browser."""

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from active_fractal_rabbit.explorer import build_explorer, verify_explorer
from active_fractal_rabbit.explorer.bundle import _render, _files, ASSETS
from active_fractal_rabbit.explorer.replay import ROOT
from active_fractal_rabbit.release import MANIFEST_GLOBS


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    dest = tmp_path_factory.mktemp("explorer")
    assert build_explorer(dest) == dest / "index.html"
    return dest


def test_synthetic_replay_is_aligned_and_normalized(sample):
    data = verify_explorer(sample)
    assert data["claim_boundary"] == "synthetic-only"
    assert len(data["package_sha256"]) == 64
    replay = data["replay"]
    rows = [r for t in replay["travellers"] for r in t["reports"]]
    assert len(rows) == replay["n"] == 2400
    assert sorted(r["index"] for r in rows) == list(range(2400))
    assert replay["modes"]["withheld"]["channels"] == [
        "time_of_day",
        "speed",
        "report_burst",
    ]
    for mode, summary in replay["modes"].items():
        probs = np.array([r[mode]["p"] for r in rows])
        assert probs.shape == (2400, 16)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        assert summary["max_posterior_gap"] == 0
        assert summary["ties"] == len(rows)
        assert summary["hits"] == sum(
            r["cell"] == r[mode]["p"].index(max(r[mode]["p"])) for r in rows
        )
    assert replay["modes"]["visible"]["hits"] > replay["modes"]["withheld"]["hits"]
    assert data["projection"]["fixture"] == "small"
    assert data["trial"]["mode"] == "quick"
    assert not data["trial"]["promotion_eligible"]
    for lane in data["trial"]["lanes"]:
        assert (
            lane["comparator"]
            == min(lane["rows"][1:], key=lambda row: row["mean_loss"])["name"]
        )


def test_portable_export_and_digest(sample):
    original = (sample / "snapshot.json").read_text()
    html = (sample / "index.html").read_text()
    assert str(ROOT) not in html
    assert "default-src 'none'" in html
    assert all(
        term not in html
        for term in ("/*SCRIPT*/", "/*DATA*/", "/*STYLE*/", "fetch(", 'src="https:')
    )
    payload = re.search(r'id="payload">(.*?)</script>', html).group(1)
    assert json.loads(payload) == json.loads(original)
    assert (
        len(list(csv.DictReader((sample / "replay.csv").read_text().splitlines())))
        == 4800
    )
    assert (
        len(list(csv.DictReader((sample / "comparison.csv").read_text().splitlines())))
        == 20
    )
    manifest = json.loads((sample / "manifest.json").read_text())
    for key, val in manifest["sha256"].items():
        assert hashlib.sha256((sample / key).read_bytes()).hexdigest() == val
    for name in ("index.html", "reader.js", "style.css"):
        assert any(
            (ASSETS / name) in ROOT.glob(glob)
            for group, glob in MANIFEST_GLOBS
            if group == "source"
        )
    assert b"</script><img" not in _render({"sample": "</script><img>"})


def test_modified_assets_and_unrelated_files_preserved(sample, tmp_path):
    directory = tmp_path / "run"
    shutil.copytree(sample, directory)
    with pytest.raises(ValueError, match="separate"):
        build_explorer(directory, full=True)
    html = directory / "index.html"
    html.write_text("edited")
    with pytest.raises(ValueError, match="mismatch"):
        build_explorer(directory)
    assert html.read_text() == "edited"
    html.unlink()
    with pytest.raises(ValueError, match="Missing"):
        verify_explorer(directory)
    html.symlink_to(sample / "index.html")
    with pytest.raises(ValueError, match="nonregular"):
        verify_explorer(directory)
    link = tmp_path / "link"
    link.symlink_to(sample)
    with pytest.raises(ValueError, match="symlink"):
        build_explorer(link)
    snap = directory / "snapshot.json"
    html.unlink()
    snap.write_text('{"schema":"other"}')
    with pytest.raises(ValueError, match="Unrecognized"):
        verify_explorer(directory)
    snap.write_text('{"schema":"rabbit-explorer/v1"}')
    with pytest.raises(ValueError, match="Invalid"):
        verify_explorer(directory)


def test_self_consistent_but_empty_views_cannot_be_verified(tmp_path):
    data = {
        "schema": "rabbit-explorer/v1",
        "replay": {"travellers": []},
        "trial": {"lanes": []},
    }
    for name, content in _files(data).items():
        (tmp_path / name).write_bytes(content)
    with pytest.raises(ValueError, match="Invalid explorer snapshot"):
        verify_explorer(tmp_path)


@pytest.mark.parametrize(
    "keys",
    [
        ("replay", "bounds_km"),
        ("replay", "travellers", 0, "reports"),
        ("replay", "modes", "withheld", "mean_loss"),
        ("replay", "travellers", 0, "reports", 0, "visible", "p"),
        ("projection", "logits"),
        ("projection", "decisions"),
        ("projection", "actions"),
        ("trial", "lanes", 0, "rows"),
        ("trial", "lanes", 0, "rows", 1, "gain_ci"),
    ],
)
def test_reconstructed_files_must_also_cover_reader_inputs(sample, tmp_path, keys):
    data = json.loads((sample / "snapshot.json").read_bytes())
    target = data
    for key in keys[:-1]:
        target = target[key]
    field = keys[-1]
    if field == "mean_loss":
        del target[field]
    elif field == "p":
        target[field] = [1] * len(target[field])
    else:
        target[field] = target[field][:1]
    for name, content in _files(data).items():
        (tmp_path / name).write_bytes(content)
    with pytest.raises(ValueError, match="Invalid explorer snapshot"):
        verify_explorer(tmp_path)


def test_verify_without_running_the_study(sample):
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/31_explore.py"),
            "--output-dir",
            str(sample),
            "--verify-only",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Verified quick" in completed.stdout
    data = verify_explorer(sample)
    assert (sample / "manifest.json").read_bytes() == _files(data)["manifest.json"]


def test_additional_runs_are_distinct_and_never_clobbered(sample, tmp_path):
    with pytest.raises(ValueError, match="repeats"):
        build_explorer(tmp_path, repeats=101)
    with pytest.raises(ValueError, match="separate"):
        build_explorer(sample, repeats=1)
    out = tmp_path / "repeated"
    build_explorer(out, repeats=1)
    assert verify_explorer(out)["replications"]["repeats"] == 1
    rows = list(csv.DictReader((out / "replications.csv").read_text().splitlines()))
    assert len(rows) == 4 * 2
    assert all(
        float(row["gain_nats"])
        == pytest.approx(
            float(row["control_loss_nats"]) - float(row["region_loss_nats"])
        )
        for row in rows
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "boolean_step",
        "out_of_range_step",
        "boolean_slider",
        "tally",
        "stale_hit",
        "ties",
        "mean_loss",
        "accuracy",
        "fractional_count",
        "stale_count",
        "fixed_mean",
        "gain",
        "task",
        "held_out",
        "digest",
    ],
)
def test_reconstructed_explorer_rejects_impossible_controls(sample, tmp_path, mutation):
    from active_fractal_rabbit.projection import _decision, _intervals

    data = json.loads((sample / "snapshot.json").read_bytes())
    projection = data["projection"]
    lane = data["trial"]["lanes"][0]
    mode = data["replay"]["modes"]["withheld"]
    if mutation == "boolean_step":
        actions = projection["actions"]
        projection["decisions"] = []
        projection["intervals"] = []
        grid = projection["logits"]
        for step in range(1, projection["horizon"] + 1):
            choices = [a for a in actions if a["step"] == step]
            if step == 1:
                for choice in choices:
                    choice["step"] = True
            projection["decisions"].extend(_decision(choices, d) for d in grid)
            projection["intervals"].extend(_intervals(choices, grid[0], grid[-1]))
    elif mutation == "out_of_range_step":
        projection["actions"].append(
            dict(projection["actions"][0], step=projection["horizon"] + 1)
        )
    elif mutation == "boolean_slider":
        projection["logits"][0] = False
    elif mutation == "tally":
        mode["hits"] = data["replay"]["n"] + 1
    elif mutation == "stale_hit":
        mode["hits"] -= 1
    elif mutation == "ties":
        mode["ties"] += 1
    elif mutation == "mean_loss":
        mode["mean_loss"] += 1.0
    elif mutation == "accuracy":
        lane["rows"][1]["accuracy"] = 2.0
    elif mutation == "fractional_count":
        lane["rows"][1]["accuracy"] = 0.5 / lane["n_steps"]
    elif mutation == "stale_count":
        row = lane["rows"][1]
        row["n_correct"] = (row["n_correct"] + 1) % (lane["n_steps"] + 1)
    elif mutation == "fixed_mean":
        mode["fixed_loss"] += 0.001
    elif mutation == "gain":
        lane["rows"][1]["gain_nats"] -= 0.5
    elif mutation == "task":
        lane["task_sha256"] = None
    elif mutation == "held_out":
        lane["held_out"] = data["trial"]["travellers"] + 1
    elif mutation == "digest":
        del data["replay"]["sha256"]
    for name, content in _files(data).items():
        (tmp_path / name).write_bytes(content)
    with pytest.raises(ValueError, match="Invalid explorer snapshot"):
        verify_explorer(tmp_path)
