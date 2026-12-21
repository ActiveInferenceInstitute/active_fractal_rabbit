"""Public authoring sources and staged reader pages have different link roots."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_docs_links

ROOT = Path(__file__).resolve().parents[1]


def write(root: Path, name: str, text: str = "fixture") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def track(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "--", "."], cwd=root, check=True)


def test_public_links_require_tracked_targets_even_when_output_exists(tmp_path, capsys):
    write(tmp_path, "README.md", "[report](output/report.json)\n[local](notes.md)\n")
    write(tmp_path, "docs/manuscript/README.md", "[image](../../output/figures/a.png)")
    write(tmp_path, "docs/guide.md", "[report](_generated/absent.md)")
    track(tmp_path)
    for name in ("output/report.json", "output/figures/a.png", "notes.md"):
        write(tmp_path, name)
    assert check_docs_links.main(["--root", str(tmp_path)]) == 1
    errors = capsys.readouterr().err
    assert "README.md:1:" in errors and "output/report.json" in errors
    assert "README.md:2:" in errors and "notes.md" in errors
    assert "docs/manuscript/README.md:1:" in errors
    assert "_generated/absent.md" in errors


def test_public_gate_uses_tracked_pages_and_defers_chapter_figures(tmp_path):
    write(tmp_path, "docs/_generated/results table.md")
    write(tmp_path, "docs/manuscript/01_intro.md", "![a](../../output/figures/a.png)")
    write(
        tmp_path,
        "README.md",
        "[docs](docs/) [table](docs/_generated/results%20table.md?view=1#row)\n"
        "[remote](https://example.org/a) [here](#start)\n"
        "[^example]: A footnote, with ``[sample](missing)`` in code.\n"
        "<!-- [sample](missing) --> `[example](missing)`\n~~~md\n[code](missing)\n~~~\n",
    )
    track(tmp_path)
    write(tmp_path, "local-draft.md", "[missing](absent.md)")
    assert check_docs_links.main(["--root", str(tmp_path)]) == 0


def test_public_gate_catches_deleted_files_and_reference_targets(tmp_path, capsys):
    write(tmp_path, "README.md", "[guide][g]\n[g]: guide.md\n<img src='missing.png'>")
    guide = write(tmp_path, "guide.md")
    track(tmp_path)
    guide.unlink()
    assert check_docs_links.main(["--root", str(tmp_path)]) == 1
    errors = capsys.readouterr().err
    assert "README.md:2:" in errors and "guide.md" in errors
    assert "README.md:3:" in errors and "missing.png" in errors


def test_public_gate_requires_a_git_inventory(tmp_path, capsys):
    write(tmp_path, "README.md")
    assert check_docs_links.main(["--root", str(tmp_path)]) == 1
    assert "Git" in capsys.readouterr().err


def test_public_gate_rejects_escapes_and_untracked_generated_destinations(
    tmp_path, capsys
):
    write(
        tmp_path, "docs/manuscript/01_intro.md", "[data](../../output/data/vars.json)"
    )
    write(tmp_path, "README.md", "[outer](%2E%2E/other.md) [wrong case](Guide.md)")
    write(tmp_path, "guide.md")
    track(tmp_path)
    assert check_docs_links.main(["--root", str(tmp_path)]) == 1
    errors = capsys.readouterr().err
    assert "other.md" in errors and "Guide.md" in errors and "vars.json" in errors


@pytest.fixture
def stage(tmp_path):
    chapter = "[card](../../docs/methods/card.md)\n![plot](../../output/figures/a.png)"
    write(tmp_path, "docs/manuscript/07_roadmap.md", chapter)
    write(tmp_path, "docs/methods/card.md")
    write(tmp_path, "output/manuscript/07_roadmap.md", chapter)
    write(tmp_path, "output/figures/a.png")
    write(tmp_path, "output/web/index.html", '<img src="../figures/a.png">')
    write(
        tmp_path,
        "output/web/manuscript__07_roadmap.html",
        '<a href="../../docs/methods/card.md#details">card</a>',
    )
    return tmp_path


def test_staged_check_uses_only_authored_pages_and_resolves_their_own_paths(stage):
    write(stage, "output/manuscript/old.md", "[foreign](missing)")
    write(stage, "output/web/old.html", '<a href="missing">old</a>')
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 0


def test_staged_check_requires_supplements_preamble_and_web_assets(stage, capsys):
    write(stage, "docs/manuscript/preamble.md")
    write(stage, "docs/manuscript/S01_provenance.md")
    write(
        stage,
        "output/web/index.html",
        '<a href="manuscript__S01_provenance.html#s1">details</a>\n'
        '<link rel="icon" href="favicon.ico">\n<script src="assets/fonts.js"></script>',
    )
    missing = [
        "manuscript/preamble.md",
        "manuscript/S01_provenance.md",
        "web/manuscript__S01_provenance.html",
        "web/favicon.ico",
        "web/assets/fonts.js",
    ]
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    errors = capsys.readouterr().err
    for name in missing:
        assert Path(name).name in errors
        write(stage, "output/" + name)
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 0


def test_staged_check_rejects_an_empty_reader_page(stage, capsys):
    write(stage, "output/web/index.html", "  \n")
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    assert "empty staged page" in capsys.readouterr().err


def test_staged_check_rejects_symlinked_source_chapters(stage, capsys):
    chapter = stage / "docs/manuscript/07_roadmap.md"
    chapter.unlink()
    chapter.symlink_to(stage / "docs/methods/card.md")
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    assert "07_roadmap.md" in capsys.readouterr().err


def test_staged_check_requires_an_authored_chapter(stage, capsys):
    (stage / "docs/manuscript/07_roadmap.md").unlink()
    write(stage, "docs/manuscript/README.md")
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    assert "chapter" in capsys.readouterr().err


def test_staged_check_rejects_unrelated_files_at_an_incorrect_destination(
    stage, capsys
):
    write(stage, "output/methods/card.md")
    write(stage, "output/web/index.html", '<a href="../methods/card.md">card</a>')
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    assert "methods/card.md" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("page", "text"),
    [
        ("manuscript/07_roadmap.md", "[card](../methods/card.md)"),
        ("web/index.html", '<a href="../methods/card.md">card</a>'),
        ("web/manuscript__07_roadmap.html", '<img src="../figures/gone.png">'),
    ],
)
def test_staged_links_cannot_fall_back_to_source(stage, capsys, page, text):
    write(stage, "output/" + page, text)
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    assert f"output/{page}:1:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "missing",
    [
        "figures/a.png",
        "manuscript/07_roadmap.md",
        "web/index.html",
        "web/manuscript__07_roadmap.html",
    ],
)
def test_partial_stages_fail(stage, capsys, missing):
    (stage / "output" / missing).unlink()
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    assert missing in capsys.readouterr().err


def test_staged_check_rejects_escaped_paths_and_symlinked_targets(stage, capsys):
    plot = stage / "output/figures/a.png"
    plot.unlink()
    plot.symlink_to(stage / "docs/methods/card.md")
    write(stage, "output/web/index.html", '<a href="../../../other.md">outside</a>')
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    errors = capsys.readouterr().err
    assert "a.png" in errors and "other.md" in errors


@pytest.mark.parametrize("args", [[], ["--verify-only"]])
def test_finalizer_blocks_broken_navigation_before_writing(
    stage, monkeypatch, capsys, args
):
    finalizer = importlib.import_module("scripts.29_finalize_publication_package")
    monkeypatch.setattr(finalizer, "PROJECT_ROOT", stage)
    monkeypatch.setattr(sys, "argv", ["finalize", *args])
    write(stage, "output/web/index.html", '<a href="../methods/card.md">card</a>')
    assert finalizer.main() == 1
    assert "output/web/index.html" in capsys.readouterr().out
    assert not (stage / "output/render_manifest.json").exists()
    assert not (stage / "output/release_manifest.json").exists()


def test_roadmap_keeps_both_document_destinations_from_source_and_output():
    roadmap = ROOT / "docs/manuscript/07_roadmap.md"
    text = roadmap.read_text(encoding="utf-8")
    for target in (
        "methods/generative_model_card.md",
        "governance/empirical_validation_protocol.md",
    ):
        expected = ROOT / "docs" / target
        assert expected.is_file()
        link = f"../../docs/{target}"
        assert f"]({link})" in text
        for folder in ("docs/manuscript", "output/manuscript", "output/web"):
            assert (ROOT / folder / link).resolve() == expected
