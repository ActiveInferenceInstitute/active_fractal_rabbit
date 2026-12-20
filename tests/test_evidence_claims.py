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
