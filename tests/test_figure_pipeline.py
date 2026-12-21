"""Exercise the figure pipeline without touching a retained study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from active_fractal_rabbit.config import DEFAULT_FIGURES, DEFAULT_PALETTE
from active_fractal_rabbit.figure_renderers.catalog import SUMMARY_FILES, _source_paths
from active_fractal_rabbit.figure_renderers.inputs import _load_run_summaries
from active_fractal_rabbit.figures import _prepare_figures, generate_figures


@pytest.fixture
def study(tmp_path: Path) -> Path:
    run = tmp_path / "output" / "runs" / "tiny"
    run.mkdir(parents=True)
    (run / "observations.csv").write_text(
        "ID,Days,x(km),y(km)\n1,0,0,0\n1,1,1,1\n", encoding="utf-8"
    )
    for name in ("discrete_features", "inference_trace", "policy_trace"):
        (run / f"{name}.csv").write_text("t\n", encoding="utf-8")
    return run


def _configure(run: Path, enabled: list[str], dpi: int) -> None:
    (run / "config_snapshot.json").write_text(
        json.dumps({"figures": {"enabled": enabled, "dpi": dpi}}), encoding="utf-8"
    )


def test_renderer_sources_and_captions_cover_the_default_selection(study: Path) -> None:
    renderers, entries = _prepare_figures(study, {}, DEFAULT_FIGURES, DEFAULT_PALETTE)
    sources = _source_paths(study.name)

    assert set(renderers) == set(sources) == set(DEFAULT_FIGURES)
    assert tuple(entry.key for entry in entries) == DEFAULT_FIGURES
    assert {entry.key: entry.source for entry in entries} == sources
    assert sources["waypoint_paths"] == "output/runs/tiny/observations.csv"
    for key, filename in SUMMARY_FILES.items():
        assert sources[key] == f"output/runs/{filename}"


def test_factorial_panels_share_one_loaded_summary(study: Path) -> None:
    payload = {"schema": "factorial-probe"}
    (study.parent / "factorial_pymdp_analysis_fixture.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    summaries = _load_run_summaries(study.parent)
    modes = summaries["factorial_pymdp_modes"]
    assert modes == payload
    assert modes is summaries["latent_mode_recovery"]
    assert modes is summaries["factorial_model_gate_matrix"]


@pytest.mark.parametrize(
    ("enabled", "dpi", "message"),
    [
        (["dataflow", "misspelled"], 96, "unknown figure key"),
        (["dataflow", "dataflow"], 96, "duplicate figure key"),
        ([], 96, "at least one figure key"),
        (["dataflow"], 0, "dpi must be positive"),
    ],
)
def test_invalid_request_leaves_output_untouched(
    study: Path, enabled: list[str], dpi: int, message: str
) -> None:
    _configure(study, enabled, dpi)
    target = study.parents[1] / "figures"
    target.mkdir()
    crop = target / "_tmp_review.png"
    crop.write_bytes(b"previous review")
    with pytest.raises(ValueError, match=message):
        generate_figures(study)
    assert list(target.iterdir()) == [crop]
    assert crop.read_bytes() == b"previous review"


def test_batch_preserves_plotting_state_and_last_successful_render(study: Path) -> None:
    _configure(study, ["dataflow", "waypoint_paths"], 96)
    with plt.rc_context({"font.size": 12, "figure.dpi": 88, "savefig.dpi": 111}):
        caller = plt.figure()
        try:
            initial_style = dict(plt.rcParams)
            initial_figures = plt.get_fignums()
            artifacts = generate_figures(study)
            assert dict(plt.rcParams) == initial_style
            assert plt.get_fignums() == initial_figures
            registry = json.loads(artifacts["registry"].read_text(encoding="utf-8"))
            manifest = json.loads(artifacts["manifest"].read_text(encoding="utf-8"))
            assert manifest == {
                key: str(path) for key, path in artifacts.items() if key != "manifest"
            }
            for row in registry["entries"]:
                image = artifacts[row["key"]].read_bytes()
                assert hashlib.sha256(image).hexdigest() == row["image_sha256"]

            target = artifacts["registry"].parent
            previous = {p.name: p.read_bytes() for p in target.iterdir()}
            # The first plot now renders at a different DPI. The second fails
            # after opening a canvas. Neither may affect the previous batch.
            _configure(study, ["dataflow", "waypoint_paths"], 120)
            (study / "observations.csv").write_text(
                "ID,Days,x(km),y(km)\n1,0,bad-coordinate,0\n", encoding="utf-8"
            )
            with pytest.raises(ValueError, match="bad-coordinate"):
                generate_figures(study)
            assert {p.name: p.read_bytes() for p in target.iterdir()} == previous
            assert dict(plt.rcParams) == initial_style
            assert plt.get_fignums() == initial_figures
        finally:
            plt.close(caller)


def _policy_row() -> dict[str, str]:
    return {
        "t": "0",
        "proxy_score_empirical_continuation": "1",
        "proxy_score_high_entropy_exploration": "1",
        "predictive_entropy_empirical_continuation": "0.1",
        "predictive_entropy_high_entropy_exploration": "0.75",
        "preference_divergence_empirical_continuation": "0.9",
        "preference_divergence_high_entropy_exploration": "0.25",
        "policy_posterior_empirical_continuation": "0.5",
        "policy_posterior_high_entropy_exploration": "0.5",
    }


def test_rounded_proxy_ties_never_supply_selection_frequencies():
    from active_fractal_rabbit.figure_renderers.policy import _policy_summary

    rows = [_policy_row()]
    assert _policy_summary(rows, {}).selection is None
    for observed in (0.0, 1.0):
        summary = _policy_summary(
            rows, {"policy_exploration_selected_fraction": observed}
        )
        assert summary.tied_reports == 1
        assert summary.max_spread == 0
        assert summary.weights.tolist() == [0.5, 0.5]
        assert summary.selection.tolist() == [1.0 - observed, observed]


def test_policy_panel_does_not_collapse_small_nonzero_spreads(tmp_path: Path):
    from active_fractal_rabbit.figure_renderers.policy import (
        _policy_summary,
        _policy_proxy,
    )

    row = _policy_row()
    row["proxy_score_high_entropy_exploration"] = "1.0000000001"
    row["preference_divergence_high_entropy_exploration"] = "0.2500000001"
    rows = [_policy_row(), row]
    summary = _policy_summary(rows, {})
    assert summary.tied_reports == 1
    assert 0 < summary.max_spread < 1e-9
    _policy_proxy(rows, tmp_path / "partial.png", DEFAULT_PALETTE)
    assert (tmp_path / "partial.png").is_file()


def test_single_control_is_not_reported_as_a_tie():
    from active_fractal_rabbit.figure_renderers.policy import _policy_summary

    row = {
        k: v
        for k, v in _policy_row().items()
        if not k.endswith("high_entropy_exploration")
    }
    row["policy_posterior_empirical_continuation"] = "1"
    summary = _policy_summary([row], {"policy_exploration_selected_fraction": 0})
    assert summary.tied_reports == 0
    assert summary.selection is None


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("policy_posterior_empirical_continuation", "0.9", "probability distribution"),
        ("predictive_entropy_empirical_continuation", "nan", "non-finite"),
        ("preference_divergence_empirical_continuation", "0.3", "disagree"),
        ("proxy_score_high_entropy_exploration", "", "invalid policy trace"),
    ],
)
def test_policy_panel_rejects_inconsistent_traces(column, value, message):
    from active_fractal_rabbit.figure_renderers.policy import _policy_summary

    with pytest.raises(ValueError, match=message):
        _policy_summary([_policy_row() | {column: value}], {})


@pytest.mark.parametrize(
    "collection", ["output/collection", "analysis/other/collection"]
)
def test_registry_hashes_the_rendered_collection_not_a_retained_default(
    study, tmp_path, collection
):
    run = tmp_path / collection / study.name
    run.mkdir(parents=True)
    for csv in study.glob("*.csv"):
        (run / csv.name).write_bytes(csv.read_bytes())
    (study / "observations.csv").write_text("retained default\n")
    config = {"figures": {"enabled": ["waypoint_paths"], "dpi": 96}}
    if collection != "output/collection":
        config.update(project_root=str(tmp_path), output_dir=str(run))
    (run / "config_snapshot.json").write_text(json.dumps(config))
    _, entries = _prepare_figures(run, config, ("waypoint_paths",), DEFAULT_PALETTE)
    expected = (run / "observations.csv").relative_to(tmp_path).as_posix()
    assert entries[0].source == expected
    actual = generate_figures(run, tmp_path / "output/figures")
    row = json.loads(actual["registry"].read_text())["entries"][0]
    assert row["source"] == expected
    assert (
        row["source_sha256"]
        == hashlib.sha256((run / "observations.csv").read_bytes()).hexdigest()
    )
    assert (
        row["source_sha256"]
        != hashlib.sha256((study / "observations.csv").read_bytes()).hexdigest()
    )
