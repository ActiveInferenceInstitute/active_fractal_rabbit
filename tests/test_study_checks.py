"""Exercise the offline viewer on measured synthetic data and corrupted copies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import yaml

from study_fixtures import external_result

from active_fractal_rabbit import pipeline
from active_fractal_rabbit.anticipatory import run_and_write_anticipatory
from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.explorer.study import review_study
from active_fractal_rabbit.factorial_pymdp import (
    FACTORIAL_FULL_POLICY_MAX_STEPS,
    run_and_write_factorial_analysis,
)
from active_fractal_rabbit.fractalrabbit import parse_waypoint_csv
from active_fractal_rabbit.multiplicity_ledger import run_and_write_multiplicity_ledger
from active_fractal_rabbit.observations import discretize_observations
from active_fractal_rabbit.poisoning_robustness import run_poisoning_robustness
from active_fractal_rabbit.power_analysis import traveller_clustered_bootstrap_stats
from active_fractal_rabbit.privacy_utility_repeats import (
    run_and_write_privacy_utility_repeats,
)
from active_fractal_rabbit.robustness import (
    VarianceGeneration,
    run_and_write_variance_bands,
)
from active_fractal_rabbit.study_checks import load_checked_study


LEDGER = "multiplicity_ledger"
VARIANCE = "variance_bands"
PRIVACY = "privacy_utility_frontier_repeats"
INTEGRITY = "poisoning_robustness"
BRIER = "anticipatory_analysis"
FACTORIAL = "factorial_pymdp_analysis_fixture"
KEYS = {LEDGER, VARIANCE, PRIVACY, INTEGRITY, BRIER, FACTORIAL}


def _write(runs: Path, key: str, payload: dict) -> None:
    (runs / f"{key}.json").write_text(json.dumps(payload))


def _read(runs: Path, key: str) -> dict:
    return json.loads((runs / f"{key}.json").read_text())


def _ledger_sources(runs: Path) -> None:
    # Generate two synthetic groups with clustered resampling rather than
    # assigning p-values, effect sizes, or clearance flags by hand.
    rng = np.random.default_rng(17)
    groups = np.repeat(np.arange(8), 4)
    n_boot = 73
    regime, lane = [
        traveller_clustered_bootstrap_stats(
            rng.normal(shift, 1, size=len(groups)), groups, n_boot=n_boot
        )
        for shift in (1, -1)
    ]
    parameters = {"n_boot": n_boot}
    _write(
        runs,
        "aif_regime_search",
        {
            "run_parameters": dict(
                parameters, regime_ids=["primary"], realization_seeds=[1]
            ),
            "realization_summaries": [
                dict(
                    regime_id="primary",
                    realization_seed=1,
                    one_sided_p=regime["one_sided_p"],
                    mean_difference_nats_fair_minus_aif=regime["mean"],
                    clustered_ci_low=regime["ci_low"],
                    clustered_ci_high=regime["ci_high"],
                    leakage_floor_ok=True,
                    realization_clears=regime["ci_low"] > 0,
                )
            ],
            "regime_summaries": {
                "primary": {
                    "one_sided_p_max": regime["one_sided_p"],
                    "n_realizations": 1,
                    "realization_seeds": [1],
                    "eligible_for_regime_sota": True,
                    "min_advantage_nats": regime["mean"],
                    "mean_advantage_nats": regime["mean"],
                    "min_clustered_ci_low": regime["ci_low"],
                    "gate_clears": regime["ci_low"] > 0,
                }
            },
        },
    )
    _write(
        runs,
        "sota_program_gate",
        {
            "run_parameters": dict(parameters, lanes=["comparison"]),
            "lanes": {
                "comparison": {
                    "one_sided_p": lane["one_sided_p"],
                    "mean_difference_nats_fair_minus_aif": lane["mean"],
                    "clustered_ci_low": lane["ci_low"],
                    "clustered_ci_high": lane["ci_high"],
                    "aif_beats_strongest_fair": lane["ci_low"] > 0,
                }
            },
        },
    )
    _write(runs, "partial_observability_analysis", {})


def _fixture_integrity(runs, config, observations):
    cfg = load_config(config)
    sequence = discretize_observations(parse_waypoint_csv(observations), cfg.inference)
    _write(
        runs,
        INTEGRITY,
        run_poisoning_robustness(
            sequence,
            lane="fixture",
            smoothing=cfg.inference.model.smoothing,
            fractions=(1 / 6, 1 / 4),
            n_seeds=3,
            n_null=3,
        ),
    )


@pytest.fixture(scope="module")
def artifacts(repo_sandbox_module):
    root = repo_sandbox_module
    config = root / "configs/default.yaml"
    small = root / "data/fixtures/fractalrabbit_sample.csv"
    raw = yaml.safe_load(config.read_text())
    raw["fractalrabbit"]["fixture_csv"] = str(small)
    config.write_text(yaml.safe_dump(raw))
    runs = root / "output/runs"
    runs.mkdir()
    _ledger_sources(runs)
    run_and_write_multiplicity_ledger(root)
    generation = VarianceGeneration("fixture", 2)
    run_and_write_variance_bands(
        config,
        runs / f"{VARIANCE}.json",
        n_realizations=generation.n_realizations,
        generation=generation,
    )
    audit_path = runs / f"{PRIVACY}.json"
    run_and_write_privacy_utility_repeats(config, audit_path, generation=generation)
    _fixture_integrity(runs, config, small)
    run_and_write_anticipatory(config, small, runs / f"{BRIER}.json")
    run_and_write_factorial_analysis(config, runs / f"{FACTORIAL}.json")
    draw, _ = generation.sources["variance_realization_1"]
    draw.write_bytes(b"changed after variance computation")
    run_and_write_privacy_utility_repeats(
        config, runs / "partial.json", generation=generation
    )
    return runs


@pytest.fixture
def portable(artifacts, tmp_path):
    for name in KEYS:
        data = _read(artifacts, name)
        # The original run metadata is explicitly unusable on the new host.
        if name == VARIANCE:
            for receipt in data["observation_sources"].values():
                receipt["path"] = str(tmp_path / "absent.csv")
        if name == PRIVACY:
            for row in data["rows"]:
                row["source"] = str(tmp_path / "absent.csv")
        _write(tmp_path, name, data)
    return tmp_path


def test_portable_viewer_loads_only_six_artifacts_and_preserves_duplicates(portable):
    payload = load_checked_study(portable)
    assert set(payload) == KEYS
    assert payload[PRIVACY]["status"] == "complete_duplicate_reruns_only"
    assert not payload[PRIVACY]["independent_repeats"]
    assert "clean_fit_sensitivity" in payload[INTEGRITY]
    assert len(list(portable.iterdir())) == len(KEYS)
    json.dumps(payload, allow_nan=False)


def test_unavailable_privacy_rows_are_preserved_and_cannot_claim_success(
    portable, artifacts
):
    partial = _read(artifacts, "partial")
    _write(portable, PRIVACY, partial)
    audit = load_checked_study(portable)[PRIVACY]
    assert audit["status"] == "partial_repeats_unavailable"
    assert not audit["can_claim_graceful_repeated_tradeoff"]
    partial["rows"][1]["content_sha256"] = partial["rows"][0]["content_sha256"]
    _write(portable, PRIVACY, partial)
    with pytest.raises(ValueError, match="unavailable row"):
        load_checked_study(portable)


@pytest.mark.parametrize(
    "field,value",
    [
        ("finest_reid_event_uniqueness", -0.1),
        ("coarsest_reid_event_uniqueness", 1.1),
        ("max_shuffle_floor_sd", -0.01),
        ("risk", (0.5, 1.0)),
        ("utility", (0.1, 0.2)),
    ],
)
def test_viewer_rejects_impossible_privacy_measurements(portable, field, value):
    from active_fractal_rabbit.privacy_utility_repeats import _ranges

    data = _read(portable, PRIVACY)
    row = data["rows"][1]
    if field in {"risk", "utility"}:
        suffix = "reid_event_uniqueness" if field == "risk" else "excess_utility_bits"
        row[f"finest_{suffix}"], row[f"coarsest_{suffix}"] = value
        row[f"{field}_monotone_decreasing"] = True
        row["graceful_degradation_tradeoff"] = (
            row["utility_monotone_decreasing"] and row["risk_monotone_decreasing"]
        )
        data["n_graceful_degradation"] = sum(
            r["graceful_degradation_tradeoff"] for r in data["rows"]
        )
    else:
        row[field] = value
    data["ranges"] = _ranges(data["rows"])
    _write(portable, PRIVACY, data)
    with pytest.raises(ValueError, match=PRIVACY):
        load_checked_study(portable)


@pytest.mark.parametrize(
    ("artifact", "keys"),
    [
        (LEDGER, ("group_counts", "aif_regime", "comparisons")),
        (LEDGER, ("comparisons", 0, "holm_survives")),
        (LEDGER, ("comparisons", 0, "bh_adjusted_p")),
        (LEDGER, ("comparisons", 0, "uncorrected_significant")),
        (LEDGER, ("benjamini_hochberg", "n_survivors")),
        (LEDGER, ("primary_individual",)),
        (LEDGER, ("diagnostic_holm",)),
        (PRIVACY, ("generation_id",)),
        (PRIVACY, ("required_realization_count",)),
        (PRIVACY, ("input_mode",)),
        (PRIVACY, ("rows", 1, "duplicate_of_canonical")),
        (PRIVACY, ("rows", 1, "content_sha256")),
        (PRIVACY, ("rows", 1, "observations_sha256")),
        (PRIVACY, ("rows", 1, "duplicate_of")),
        (PRIVACY, ("rows", 1, "grid_measurements", 0, "excess_utility_bits")),
        (PRIVACY, ("rows", 1, "grid_measurements", 2, "spatial_bins")),
        (PRIVACY, ("rows", 1, "min_collection_found")),
        (PRIVACY, ("producer_bound_count",)),
        (PRIVACY, ("distinct_current_repeats",)),
        (PRIVACY, ("distinct_variance_inputs",)),
        (PRIVACY, ("independent_repeats",)),
        (PRIVACY, ("can_claim_min_collection_replicates",)),
        (VARIANCE, ("observation_sources", "variance_realization_1", "sha256")),
        (
            VARIANCE,
            ("observation_sources", "variance_realization_1", "observations_sha256"),
        ),
        (VARIANCE, ("n_realizations",)),
        (VARIANCE, ("realizations", 0, "blind_limit_skill")),
        (INTEGRITY, ("structure_null", "teleport", "real_auc")),
        (INTEGRITY, ("n_null",)),
        (INTEGRITY, ("combined_integrity_gate_passed",)),
        (INTEGRITY, ("power_check", "mode")),
        (INTEGRITY, ("power_check", "injected_spike_nats")),
        (INTEGRITY, ("power_check", "seed")),
        (INTEGRITY, ("power_check", "rate")),
        (BRIER, ("source_label",)),
        (BRIER, ("gap_filling", "speed_clamp_edge")),
        (BRIER, ("gap_filling", "persistence_brier")),
        (BRIER, ("location_blind_limit", "speed_clamp_edge")),
        (BRIER, ("location_blind_limit", "n_initial_reports")),
        (FACTORIAL, ("prediction_target",)),
        (FACTORIAL, ("comparison_status",)),
        (FACTORIAL, ("metrics", "factorial_pymdp_vfe_proxy_steps")),
        (FACTORIAL, ("metrics", "factorial_pymdp_state_validation_steps")),
        (FACTORIAL, ("metrics", "factorial_pymdp_inference_rows")),
        (FACTORIAL, ("metrics", "factorial_pymdp_vfe_evaluation_steps")),
        (FACTORIAL, ("policy_evaluation_steps",)),
    ],
)
def test_stale_evidence_is_rejected(portable, artifact, keys):
    data = _read(portable, artifact)
    parent = data
    for key in keys[:-1]:
        parent = parent[key]
    field = keys[-1]
    old = parent[field]
    if field == "n_null":
        parent[field] = 0
    elif field == "n_initial_reports":
        parent[field] = parent["n_scored_steps"]
    elif isinstance(old, bool):
        parent[field] = not old
    elif isinstance(old, str):
        parent[field] = old + "_changed"
    else:
        parent[field] = old + 1
    _write(portable, artifact, data)
    with pytest.raises(
        ValueError, match="privacy|variance" if artifact == VARIANCE else artifact
    ):
        load_checked_study(portable)


@pytest.mark.parametrize("clean", [False, True])
@pytest.mark.parametrize(
    "field",
    [
        "ci_separated_vs_chance",
        "ci_separated_vs_markov",
        "vfe_paired_advantage",
        "vfe_minus_markov_delta_ci",
        "paired_auc_by_seed",
        "marginal_direction",
        "paired_direction",
        "integrity_gate_passed",
        "verdict",
        "gate_passed",
    ],
)
def test_both_integrity_protocols_recompute_decisions(portable, clean, field):
    data = _read(portable, INTEGRITY)
    protocol = data["clean_fit_sensitivity"] if clean else data
    row = protocol["per_mode"]["label_flip"][f"{1 / 6:.4f}"]
    if field == "verdict":
        protocol[field] = "unsupported"
    elif field == "integrity_gate_passed":
        protocol[field] = not protocol[field]
    elif field in {"marginal_direction", "paired_direction"}:
        row[field] = (
            "markov_above" if row[field] == "reference_above" else "reference_above"
        )
    elif field == "gate_passed":
        control = protocol["power_check"]
        control[field] = not control[field]
    elif field == "paired_auc_by_seed":
        row[field][0][0] /= 2
    elif field == "vfe_minus_markov_delta_ci":
        row[field][0] += 1
    else:
        row[field] = not row[field]
    _write(portable, INTEGRITY, data)
    with pytest.raises(ValueError, match=INTEGRITY):
        load_checked_study(portable)


@pytest.mark.parametrize("clean", [False, True])
@pytest.mark.parametrize(
    "field",
    [
        "p_value",
        "p_value_method",
        "empirical_tail_fraction",
        "null_exceedances",
        "seed",
        "mode",
        "rate",
    ],
)
def test_reviewer_checks_add_one_null_and_matched_control(portable, clean, field):
    data = _read(portable, INTEGRITY)
    protocol = data["clean_fit_sensitivity"] if clean else data
    control = protocol["structure_null"]["drift"]
    if field in {"mode", "p_value_method"}:
        control[field] = "wrong_method_or_mode"
    elif field == "p_value":
        control[field] = 0
    else:
        control[field] += 1
    _write(portable, INTEGRITY, data)
    with pytest.raises(ValueError, match=INTEGRITY):
        load_checked_study(portable)


@pytest.mark.parametrize("text", ["[]", "{", '{"schema": 1, "schema": 2}'])
def test_unreadable_or_ambiguous_artifacts_are_named(tmp_path, text):
    with pytest.raises(ValueError, match=LEDGER):
        load_checked_study(tmp_path)
    (tmp_path / f"{LEDGER}.json").write_text(text)
    with pytest.raises(ValueError, match=LEDGER):
        load_checked_study(tmp_path)


def test_digests_are_for_exact_bytes_and_publish_only_after_verification(portable):
    results = {"preserved": "existing"}
    checked = load_checked_study(portable, digests=results)
    assert results == {
        "preserved": "existing",
        **{
            f"{key}.json": hashlib.sha256(
                (portable / f"{key}.json").read_bytes()
            ).hexdigest()
            for key in checked
        },
    }
    previous = results.copy()
    (portable / f"{LEDGER}.json").write_bytes(
        (portable / f"{LEDGER}.json").read_bytes() + b"\n"
    )
    (portable / f"{FACTORIAL}.json").write_text("{}")
    with pytest.raises(ValueError, match=FACTORIAL):
        load_checked_study(portable, digests=results)
    assert results == previous


def test_large_mode_validates_only_evaluated_steps(portable, repo_sandbox_module):
    # Exercise the producer's other mode immediately above its policy cutoff.
    observations = portable / "draw.csv"
    source = repo_sandbox_module / "data/fixtures/fractalrabbit_sample_large.csv"
    rows = source.read_text().splitlines()[: FACTORIAL_FULL_POLICY_MAX_STEPS + 2]
    observations.write_text("\n".join(rows) + "\n")
    run_and_write_factorial_analysis(
        repo_sandbox_module / "configs/default.yaml",
        portable / f"{FACTORIAL}.json",
        observations_path=observations,
    )
    data = load_checked_study(portable)[FACTORIAL]
    metrics = data["metrics"]
    assert 0 < metrics["factorial_pymdp_vfe_evaluation_steps"] < data["n_scored_steps"]
    metrics["factorial_pymdp_vfe_evaluation_steps"] = data["n_scored_steps"]
    metrics["factorial_pymdp_vfe_proxy_steps"] = 0
    _write(portable, FACTORIAL, data)
    with pytest.raises(ValueError, match="vfe_evaluation_steps"):
        load_checked_study(portable)


def _embedded_review(output):
    html = output.read_text()
    payload = re.search(
        r'<script type="application/json" id="payload">(.*?)</script>', html
    )
    assert payload is not None
    return html, json.loads(payload[1])


def _review_cli(runs, output, *args):
    script = Path(__file__).resolve().parents[1] / "scripts/32_review_study.py"
    return subprocess.run(
        [
            sys.executable,
            "-B",
            str(script),
            "--runs",
            str(runs),
            "--output",
            str(output),
            *args,
        ],
        cwd=runs,
        text=True,
        capture_output=True,
        timeout=30,
    )


def test_review_packages_only_offline_measurements_and_file_hashes(portable, artifacts):
    output = portable / "offline copy" / "study.html"
    assert review_study(portable, output) == output
    html, data = _embedded_review(output)
    assert data["schema"] == "rabbit-study-review/v1"
    assert data["scope"] == "synthetic-only"
    assert data["sha256"] == {
        f"{key}.json": hashlib.sha256(
            (portable / f"{key}.json").read_bytes()
        ).hexdigest()
        for key in KEYS
    }
    assert (
        data["comparisons"]["group_counts"] == _read(portable, LEDGER)["group_counts"]
    )
    integrity = _read(portable, INTEGRITY)
    assert data["integrity"]["per_mode"] == integrity["per_mode"]
    assert (
        data["integrity"]["clean_fit_sensitivity"]["per_mode"]
        == integrity["clean_fit_sensitivity"]["per_mode"]
    )
    assert (
        data["repeats"]["distinct_draws"] == _read(portable, PRIVACY)["distinct_draws"]
    )
    assert all(row["duplicate_of_canonical"] for row in data["repeats"]["rows"][1:])
    assert data["gaps"]["source_label"] == _read(portable, BRIER)["source_label"]
    assert (
        data["factorial"]["validated"] + data["factorial"]["proxy"]
        == data["factorial"]["n_scored_steps"]
    )
    ids = re.findall(r' id="([a-z-]+)"', html)
    assert len(set(ids)) == len(ids)
    assert set(re.findall(r'aria-controls="([a-z-]+)"', html)) <= set(ids)
    assert "default-src 'none'" in html
    assert all(
        token not in html
        for token in (
            str(portable),
            str(artifacts.parent.parent),
            str(Path(__file__).resolve().parents[1]),
            "absent.csv",
            "/*DATA*/",
            "/*SCRIPT*/",
            "/*STYLE*/",
            "fetch(",
            'src="https:',
        )
    )
    assert list(output.parent.iterdir()) == [output]


def test_review_preserves_missing_draw_without_imputing_metrics(portable, artifacts):
    _write(portable, PRIVACY, _read(artifacts, "partial"))
    _, data = _embedded_review(review_study(portable, portable / "partial.html"))
    audit = data["repeats"]
    assert audit["unavailable_count"] == 1
    assert not audit["can_claim_graceful_repeated_tradeoff"]
    assert audit["rows"][1]["status"] == "unavailable"
    assert "finest_excess_utility_bits" not in audit["rows"][1]


@pytest.mark.parametrize("available", [2, 1, 0])
def test_review_counts_the_fixture_and_completed_variance_draws(
    portable, repo_sandbox, monkeypatch, available
):
    """Only the large fixture passes both trends. The two draws parse identically."""
    sample = (repo_sandbox / "data/fixtures/fractalrabbit_sample.csv").read_text()

    def produce(config, config_path):
        path = config.output_dir / "observations.csv"
        path.parent.mkdir(parents=True)
        newline = "\r\n" if config.run_id.endswith("_2") else "\n"
        path.write_text(sample, newline=newline)
        return external_result(path, run_id=config.run_id, config_path=config_path)

    monkeypatch.setattr(pipeline, "run_pipeline", produce)
    # Keep the fixture's grid. The simulator's wider bounds would put every
    # report in the small sample in one cell.
    config = repo_sandbox / "configs/default.yaml"
    raw = yaml.safe_load(config.read_text())
    raw["fractalrabbit"]["execution"] = "external"
    variance_config = repo_sandbox / "configs/variance.yaml"
    variance_config.write_text(yaml.safe_dump(raw))
    generation = VarianceGeneration("external", 2)
    run_and_write_variance_bands(
        variance_config,
        portable / f"{VARIANCE}.json",
        n_realizations=generation.n_realizations,
        generation=generation,
    )
    for path, _ in list(generation.sources.values())[available:]:
        path.unlink()
    run_and_write_privacy_utility_repeats(
        config,
        portable / f"{PRIVACY}.json",
        generation=generation,
    )

    _fixture_integrity(
        portable, config, repo_sandbox / raw["fractalrabbit"]["fixture_csv"]
    )
    html, data = _embedded_review(review_study(portable, portable / "counts.html"))
    audit = data["repeats"]
    fixture, *draws = audit["rows"]
    assert fixture["realization_id"] == "canonical_fixture"
    assert fixture["graceful_degradation_tradeoff"]
    assert not any(row.get("graceful_degradation_tradeoff") for row in draws)
    assert audit["n_graceful_degradation"] == 1
    assert audit["completed_count"] == 1 + available
    assert audit["n_min_collection_found"] == sum(
        row.get("min_collection_found", False) for row in audit["rows"]
    )
    assert audit["producer_bound_count"] == available
    assert audit["unavailable_count"] == len(draws) - available
    assert audit["distinct_variance_inputs"] == int(available > 0)
    assert audit["distinct_draws"] == 1 + audit["distinct_variance_inputs"]
    assert not audit["can_claim_graceful_repeated_tradeoff"]
    if available == len(draws):
        from matplotlib import rc_context

        from active_fractal_rabbit.figure_renderers.privacy import (
            _privacy_utility_repeats,
        )

        assert len({digest for _, digest in generation.sources.values()}) == 2
        assert draws[1]["duplicate_of"] == draws[0]["realization_id"]
        assert not draws[1]["duplicate_of_canonical"]
        figure = portable / "counts.svg"
        with rc_context({"svg.fonttype": "none"}):
            _privacy_utility_repeats(_read(portable, PRIVACY), figure, {})
        assert "Draw 2 (copy)" in figure.read_text()

    panel = html.split('<section id="privacy"', 1)[1].split("</section>", 1)[0]
    assert "Only the inputs from the variance run" not in panel
    lead = panel.split('id="privacy-lead"', 1)[1].split("</p>", 1)[0]
    assert "configured fixture and completed variance draws" in lead
    assert re.findall(r'data-repeat="([a-z_]+)"', lead) == [
        "n_graceful_degradation",
        "completed_count",
        "n_min_collection_found",
    ]
    footer = panel.split('<p class="footnote">', 1)[1].split("</p>", 1)[0]
    assert "the fixture and each completed variance draw" in footer
    assert "identical sequences of parsed reports once" in footer
    assert "Unavailable draws enter neither total" in footer


def test_review_cli_and_api_agree_without_rewriting_saved_pages(portable):
    output = portable / "review.html"
    built = _review_cli(portable, output)
    assert built.returncode == 0, built.stderr
    assert f"Open {output}" in built.stdout
    original, before = output.read_bytes(), output.stat()
    assert review_study(portable, output) == output
    assert review_study(portable, output, verify_only=True) == output
    verified = _review_cli(portable, output, "--verify-only")
    assert verified.returncode == 0, verified.stderr
    assert f"Verified {output}" in verified.stdout
    after = output.stat()
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
    assert output.read_bytes() == original


@pytest.mark.parametrize("alter_input", [True, False])
def test_review_rejects_changed_source_bytes_or_modified_page(portable, alter_input):
    output = review_study(portable, portable / "evidence.html")
    if alter_input:
        # Preserve all numeric results. Even a whitespace edit changes the bound bytes.
        source = portable / f"{LEDGER}.json"
        source.write_bytes(source.read_bytes() + b"\n")
    else:
        output.write_bytes(output.read_bytes() + b"<!-- retained note -->")
    retained = output.read_bytes()
    with pytest.raises(ValueError, match="differs"):
        review_study(portable, output)
    verified = _review_cli(portable, output, "--verify-only")
    assert verified.returncode == 2 and "differs" in verified.stderr
    assert "Traceback" not in verified.stderr
    assert output.read_bytes() == retained


def test_review_cli_verifies_without_creating_and_rejects_invalid_inputs(portable):
    target = portable / "unused" / "study.html"
    result = _review_cli(portable, target, "--verify-only")
    assert result.returncode == 2 and not target.parent.exists()
    invalid = _review_cli(portable, target.with_suffix(".txt"))
    assert invalid.returncode == 2 and ".html" in invalid.stderr
    assert not target.parent.exists()
    info = _read(portable, PRIVACY)
    info["generation_id"] += "-earlier"
    _write(portable, PRIVACY, info)
    broken = _review_cli(portable, target)
    assert broken.returncode == 2 and "generation_id" in broken.stderr
    assert "Traceback" not in broken.stderr
    assert not target.parent.exists()


def test_review_refuses_directory_or_link_as_output(portable):
    directory = portable / "directory.html"
    directory.mkdir()
    for verify in (False, True):
        with pytest.raises(ValueError, match="regular"):
            review_study(portable, directory, verify_only=verify)
    original = review_study(portable, portable / "original.html")
    link = portable / "alias.html"
    link.symlink_to(original)
    before = original.read_bytes()
    for verify in (False, True):
        with pytest.raises(ValueError, match="regular"):
            review_study(portable, link, verify_only=verify)
    assert link.is_symlink() and original.read_bytes() == before


def test_benchmark_cannot_accept_edited_flags_or_seed_scores(portable):
    from active_fractal_rabbit.sota_benchmark import _integrity_ok

    path = portable / f"{INTEGRITY}.json"
    data = _read(portable, INTEGRITY)
    correct = data["combined_integrity_gate_passed"]
    assert _integrity_ok(path) is correct
    data["combined_integrity_gate_passed"] = not correct
    _write(portable, INTEGRITY, data)
    assert _integrity_ok(path) is None

    data["combined_integrity_gate_passed"] = correct
    scores = data["per_mode"]["teleport"]["0.1667"]["paired_auc_by_seed"]
    scores[0][0] += 0.1
    _write(portable, INTEGRITY, data)
    assert _integrity_ok(path) is None


@pytest.mark.parametrize(
    "field", ["mean_predictive_loss", "prediction_target", "n_scored_steps"]
)
def test_cell_rows_must_agree_with_factorial_inventory(portable, field):
    data = _read(portable, FACTORIAL)
    row = next(r for r in data["model_rows"] if r["model"] == "switching_hmm")
    row[field] = None
    _write(portable, FACTORIAL, data)
    with pytest.raises(ValueError, match=field):
        load_checked_study(portable)


def test_benchmark_does_not_borrow_diagnostics_from_other_lane(portable):
    from active_fractal_rabbit.sota_benchmark import _lane_diagnostics

    _write(
        portable,
        "efe_location_frontier",
        {"location_joint_share": 0.75, "residual_localized_without_location": 0.2},
    )
    _write(portable, "neural_baseline", {"neural_logistic_mean_predictive_loss": 0.4})
    fixture = _lane_diagnostics(portable, "fixture")
    assert fixture[:2] == (
        True,
        _read(portable, INTEGRITY)["combined_integrity_gate_passed"],
    )
    assert len(fixture[2]) == 1
    assert _lane_diagnostics(portable, "external") == (None, None, [])
    for key in ("efe_location_frontier", "neural_baseline", INTEGRITY):
        _write(portable, key + "_external", _read(portable, key))
    assert _lane_diagnostics(portable, "external")[1] is None
    observations = parse_waypoint_csv("data/fixtures/fractalrabbit_sample_large.csv")
    cfg = load_config("configs/fractalrabbit_external.yaml")
    sequence = discretize_observations(observations, cfg.inference)
    result = run_poisoning_robustness(
        sequence,
        lane="external",
        smoothing=cfg.inference.model.smoothing,
        fractions=(1 / 6,),
        n_null=3,
        n_seeds=3,
    )
    _write(portable, INTEGRITY + "_external", result)
    external = _lane_diagnostics(portable, "external")
    assert external[:2] == fixture[:2]
    assert external[2][0]["mean_predictive_loss"] == 0.4
    assert (
        _lane_diagnostics(
            portable, "external", observations_sha256=result["observations_sha256"]
        )[1]
        is result["combined_integrity_gate_passed"]
    )
    assert (
        _lane_diagnostics(portable, "external", observations_sha256="0" * 64)[1] is None
    )
    _write(portable, INTEGRITY, result)
    with pytest.raises(ValueError, match="lane"):
        load_checked_study(portable)


@pytest.mark.parametrize("family", ["aif_regime", "sota_lane"])
def test_portable_intervals_cannot_invent_or_reverse_an_upper_bound(portable, family):
    data = _read(portable, LEDGER)
    row = next(r for r in data["comparisons"] if r["family"] == family)
    # The regime lower bound is a minimum across realizations. It has no
    # matching upper endpoint. Generator lanes do have paired endpoints.
    row["clustered_ci_high"] = row["clustered_ci_low"] + (
        1 if family == "aif_regime" else -1
    )
    _write(portable, LEDGER, data)
    with pytest.raises(ValueError, match="clustered_ci_high"):
        load_checked_study(portable)


@pytest.mark.parametrize(
    "missing", ["persistence", "reference_filter", "single_factor_pymdp"]
)
def test_review_does_not_silently_drop_comparators(portable, missing):
    data = _read(portable, FACTORIAL)
    data["model_rows"] = [r for r in data["model_rows"] if r["model"] != missing]
    _write(portable, FACTORIAL, data)
    with pytest.raises(ValueError, match="model inventory"):
        load_checked_study(portable)


def test_review_retains_unavailable_models_from_producer(portable):
    from active_fractal_rabbit.factorial_pymdp import _model_rows

    data = _read(portable, FACTORIAL)
    data["model_rows"] = _model_rows(
        data["metrics"],
        {},
        data["performance_gate"],
        tuple(data["single_factor_observation_modalities"]),
    )
    _write(portable, FACTORIAL, data)
    html, payload = _embedded_review(
        review_study(portable, portable / "unavailable.html")
    )
    inventory = {row["model"]: row for row in payload["factorial"]["models"]}
    assert len(inventory) == len(data["model_rows"]) == 6
    assert not inventory["single_factor_pymdp"]["implemented"]
    assert inventory["reference_filter"]["implemented"]
    for name in ("single_factor_pymdp", "reference_filter"):
        assert inventory[name]["mean_predictive_loss"] is None
        assert inventory[name]["n_scored_steps"] is None
    assert "Unavailable" in html


@pytest.mark.parametrize("name", ["single_factor_pymdp", "reference_filter"])
def test_implemented_flag_cannot_hide_measured_reference_loss(portable, name):
    data = _read(portable, FACTORIAL)
    row = next(row for row in data["model_rows"] if row["model"] == name)
    row.update(mean_predictive_loss=1.0, n_scored_steps=4, implemented=False)
    _write(portable, FACTORIAL, data)
    with pytest.raises(ValueError, match="implemented"):
        load_checked_study(portable)


def test_review_excludes_unrecognized_fields_at_each_nested_level(portable):
    marker = "nested_metadata_should_stay_local"
    for source, paths in [
        (LEDGER, [("comparisons", 0)]),
        (
            INTEGRITY,
            [
                ("per_mode", "teleport", "0.1667"),
                ("structure_null", "drift"),
                ("power_check",),
                ("clean_fit_sensitivity",),
                ("clean_fit_sensitivity", "per_mode", "drift", "0.1667"),
            ],
        ),
        (BRIER, [("gap_filling",), ("location_blind_limit",)]),
        (PRIVACY, [("rows", 1)]),
        (FACTORIAL, [("model_rows", 1)]),
    ]:
        data = _read(portable, source)
        for path in paths:
            obj = data
            for key in path:
                obj = obj[key]
            obj["extra_metadata"] = {"local_path": marker}
        _write(portable, source, data)
    output = review_study(portable, portable / "filtered.html")
    html, payload = _embedded_review(output)
    assert marker not in html
    assert marker not in json.dumps(payload)
    review_study(portable, output, verify_only=True)


def test_portable_review_does_not_label_unknown_groups_as_primary(portable):
    data = _read(portable, LEDGER)
    row = data["comparisons"][0]
    row["family"] = "unclassified"
    row["comparison_id"] = "unclassified::example"
    _write(portable, LEDGER, data)
    with pytest.raises(ValueError, match="unknown comparison family"):
        load_checked_study(portable)
