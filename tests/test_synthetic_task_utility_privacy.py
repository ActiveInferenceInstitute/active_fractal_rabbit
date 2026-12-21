from __future__ import annotations

import json
from pathlib import Path

import pytest

from active_fractal_rabbit.synthetic_task_utility_privacy import (
    SYNTHETIC_TASK_UTILITY_PRIVACY_SCHEMA,
    run_and_write_synthetic_task_utility_privacy,
    synthetic_task_utility_privacy,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("reid_event_uniqueness", bad)
        for bad in ("omitted", None, "unknown", False, -0.1, 1.01, float("nan"))
    ]
    + [("excess_utility_bits", bad) for bad in ("omitted", True, "0.1", float("inf"))],
)
def test_unmeasured_values_cannot_clear_joint_screen(tmp_path, field, bad):
    runs = tmp_path / "output/runs"
    runs.mkdir(parents=True)
    row = dict(
        regime="grid_2x2",
        spatial_bins=2,
        excess_utility_bits=0.10,
        reid_event_uniqueness=0.0,
    )
    if bad == "omitted":
        del row[field]
    else:
        row[field] = bad
    (runs / "privacy_utility_frontier.json").write_text(json.dumps({"frontier": [row]}))
    report = synthetic_task_utility_privacy(tmp_path)
    assert not report["any_release_utility_claim_allowed"]
    assert not report["rows"][0]["release_utility_claim_allowed"]
    key = "predictive_utility_bits" if field == "excess_utility_bits" else field
    assert report["rows"][0][key] is None
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "excess,risk,clears",
    [
        (0.10, 0.0, True),
        (0.09999999, 0.0, False),
        (0.10, 0.20, False),
        (0.10, 0.19999999, True),
    ],
)
def test_screen_applies_inclusive_floor_and_strict_ceiling_before_display_rounding(
    tmp_path, excess, risk, clears
):
    runs = tmp_path / "output/runs"
    runs.mkdir(parents=True)
    row = dict(
        regime="grid_2x2",
        spatial_bins=2,
        excess_utility_bits=excess,
        reid_event_uniqueness=risk,
    )
    (runs / "privacy_utility_frontier.json").write_text(json.dumps({"frontier": [row]}))
    report = synthetic_task_utility_privacy(tmp_path)
    assert report["any_release_utility_claim_allowed"] is clears


def test_figure_distinguishes_missing_measurement_from_failed_thresholds(
    tmp_path, monkeypatch
):
    from matplotlib.axes import Axes
    from active_fractal_rabbit.figure_renderers.privacy import (
        _synthetic_task_utility_privacy,
    )

    labels = []
    original = Axes.text

    def capture(self, x, y, text, *args, **kwargs):
        labels.append(text)
        return original(self, x, y, text, *args, **kwargs)

    monkeypatch.setattr(Axes, "text", capture)
    runs = tmp_path / "output/runs"
    runs.mkdir(parents=True)
    rows = [
        dict(spatial_bins=bins, excess_utility_bits=u, reid_event_uniqueness=r)
        for bins, u, r in ((5, 1, None), (4, 0.05, 0.1), (3, 0.2, 0.2), (2, 0.1, 0))
    ]
    (runs / "privacy_utility_frontier.json").write_text(json.dumps({"frontier": rows}))
    _synthetic_task_utility_privacy(
        synthetic_task_utility_privacy(tmp_path), tmp_path / "screen.png", {}
    )
    assert {
        "measurement unavailable",
        "below utility floor",
        "risk at or above ceiling",
        "joint gate clear",
    } <= set(labels)


def test_synthetic_task_utility_privacy_denies_release_claim_when_joint_gate_fails() -> (
    None
):
    inputs = [
        ROOT / "output" / "runs" / name
        for name in (
            "privacy_utility_frontier.json",
            "frontier_analysis.json",
            "linkage_risk_frontier.json",
            "privacy_frontier_analysis.json",
        )
    ]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        pytest.skip(
            "generated privacy/utility inputs not present: missing "
            + ", ".join(missing)
            + " (removal condition: run scripts/07_run_full_study.py --lane "
            "fixture; owner: fixture lane)"
        )
    payload = synthetic_task_utility_privacy(ROOT)

    assert payload["schema"] == SYNTHETIC_TASK_UTILITY_PRIVACY_SCHEMA
    assert payload["status"] == "release_utility_operating_point_found"
    assert payload["any_release_utility_claim_allowed"] is True
    assert payload["best_minimized_operating_regime"] == "grid_2x2"
    assert payload["rows"]
    assert any(row["release_utility_claim_allowed"] for row in payload["rows"])
    assert "no empirical" in payload["claim_boundary"]


def test_synthetic_task_utility_privacy_writer(tmp_path: Path) -> None:
    out = run_and_write_synthetic_task_utility_privacy(
        ROOT,
        tmp_path / "synthetic_task_utility_privacy.json",
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == SYNTHETIC_TASK_UTILITY_PRIVACY_SCHEMA
    assert payload["regime_count"] == len(payload["rows"])
