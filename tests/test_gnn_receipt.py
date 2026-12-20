"""Local conformance receipts bind clean Git sources and the exact JUnit bytes."""

import hashlib
import json
import subprocess

import pytest

from scripts import check_gnn_conformance as gate


def test_checkout_rejects_stale_and_dirty_sources(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-qm",
        "fixture",
    )
    head = git("rev-parse", "HEAD")
    gate.verify_checkout(tmp_path, head)
    with pytest.raises(gate.PinError, match="expected revision"):
        gate.verify_checkout(tmp_path, "0" * 40)
    (tmp_path / "input").write_text("untracked")
    with pytest.raises(gate.PinError, match="local changes"):
        gate.verify_checkout(tmp_path, head)


@pytest.mark.parametrize(
    "body",
    [
        '<testsuite tests="0"/>',
        '<testsuite tests="2"><testcase/></testsuite>',
        '<testsuite tests="1" skipped="1"><testcase/></testsuite>',
        *[
            f'<testsuite tests="1"><testcase><{tag}/></testcase></testsuite>'
            for tag in ("skipped", "failure", "error")
        ],
    ],
)
def test_incomplete_parser_evidence_cannot_issue_receipt(tmp_path, body):
    (tmp_path / "gnn-pytest.xml").write_text(body)
    with pytest.raises(gate.PinError):
        gate.check_report(tmp_path, "a" * 40, gate.read_revision(), 2)
    assert not (tmp_path / "gnn-result.json").exists()


def test_receipt_is_opt_in_and_preserves_original_evidence(tmp_path):
    data = b'<testsuites><testsuite tests="1"><testcase name="spec"/></testsuite></testsuites>'
    (tmp_path / "gnn-pytest.xml").write_bytes(data)
    receipt = tmp_path / "gnn-result.json"
    gate.check_report(tmp_path, None, gate.read_revision(), 2)
    assert not receipt.exists()
    head = "b" * 40
    gate.check_report(tmp_path, head, gate.read_revision(), 2)
    with pytest.raises(FileExistsError):
        gate.check_report(tmp_path, "c" * 40, gate.read_revision(), 2)
    assert json.loads(receipt.read_text()) == {
        "source_head": head,
        "parser_head": gate.read_revision(),
        "pin_sha256": hashlib.sha256(gate.PIN_PATH.read_bytes()).hexdigest(),
        "report_sha256": hashlib.sha256(data).hexdigest(),
        "tests": 1,
        "specifications": 2,
        "skipped": 0,
    }
