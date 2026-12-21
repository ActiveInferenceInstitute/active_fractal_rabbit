"""Guard against a positive CLI verdict with unsupported manuscript claims."""

from pathlib import Path
import shutil
from active_fractal_rabbit.claim_audit import audit_claims


def test_unsupported_sentence_is_a_violation_even_alongside_missing_outputs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "docs" / "manuscript", tmp_path / "docs" / "manuscript")
    (tmp_path / "docs" / "validation").mkdir()
    ledger = "docs/validation/claim_ledger.md"
    shutil.copyfile(root / ledger, tmp_path / ledger)
    chapter = (
        tmp_path / "docs/manuscript/03b_results_null_hierarchy_and_multiplicity.md"
    )
    with chapter.open("a") as f:
        f.write(
            "\n\nThe persistence comparison below probes a different baseline that knows the previous cell.\n"
        )
    result = audit_claims(tmp_path)
    assert result["status"] == "fail"
    assert result["unsupported_high_risk_count"] > 0
    for issue in result["unsupported_high_risk_claims"]:
        assert any(
            "unsupported high-risk claim" in v
            and issue["location"] in v
            and issue["text"] in v
            for v in result["violations"]
        )


def test_ledger_checks_each_fixture_statistic_against_its_named_field(tmp_path):
    import json
    from active_fractal_rabbit.claim_audit import (
        _parse_claim_ledger,
        _verify_ledger_numeric_content,
    )

    root = Path(__file__).resolve().parents[1]
    rows = _parse_claim_ledger(root / "docs/validation/claim_ledger.md")
    source = tmp_path / "output/runs/sensitivity_no_location/metrics.json"
    source.parent.mkdir(parents=True)
    numbers = {
        "state_recovery_reference_top1_accuracy": 0.16875,
        "reference_brier_skill_vs_base_rate": 0.032671049,
        "reference_brier_skill_vs_persistence": -3.47455809,
    }
    source.write_text(json.dumps(numbers))
    checks = _verify_ledger_numeric_content(tmp_path, rows)
    assert not checks["violations"]
    assert {r["field"] for r in checks["named_metric_checks"]} == set(numbers)
    assert all(r["matched"] for r in checks["named_metric_checks"])
    for field in numbers:
        for wrong in (None, True, numbers[field] + 0.00001):
            # Even a matching value elsewhere in the file cannot rescue this claim.
            source.write_text(
                json.dumps(numbers | {field: wrong, "other": numbers[field]})
            )
            report = _verify_ledger_numeric_content(tmp_path, rows)
            assert len(report["violations"]) == 1
            assert field in report["violations"][0]


def test_named_metric_requires_one_unambiguous_signed_measurement(tmp_path):
    from active_fractal_rabbit.claim_audit import _verify_ledger_numeric_content

    path = tmp_path / "output/metrics.json"
    path.parent.mkdir()
    path.write_text('{"skill": 0.125}')
    source = "`output/metrics.json`, metric `skill`"

    def inspect(citation, value):
        row = {"source": citation, "claim": f"The skill is {value}"}
        return _verify_ledger_numeric_content(tmp_path, [row])

    assert not inspect(source, "0.125")["violations"]
    assert inspect(source, "−0.125")["violations"]
    assert inspect("metric `skill`", "0.125")["violations"]
    assert inspect("`output/absent.json`, metric `skill`", "0.125")["violations"]
    assert inspect("`../elsewhere/metrics.json`, metric `skill`", "0.125")["violations"]
    assert inspect("`output/missing.json`, " + source, "0.125")["violations"]
    path.write_text('{"skill": -0.125, "skill": 0.125}')
    assert inspect(source, "0.125")["violations"]
    path.write_text('{"skill": -0.125}')
    assert not inspect(source, "−0.125")["violations"]
