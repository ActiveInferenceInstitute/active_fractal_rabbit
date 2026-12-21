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


def test_public_gate_checks_outer_and_inner_badge_links_and_wrapped_labels(
    tmp_path, capsys
):
    write(
        tmp_path,
        "README.md",
        "[![badge](https://example.org/badge.svg)](output/data/vars.json)\n"
        "[![badge](untracked.svg)](README.md)\n"
        "[wrapped\n label](output/guide.md)\n"
        "[![local](logo.svg)](README.md)\n",
    )
    write(tmp_path, "logo.svg")
    track(tmp_path)
    write(tmp_path, "untracked.svg")
    assert check_docs_links.main(["--root", str(tmp_path)]) == 1
    errors = capsys.readouterr().err
    assert "vars.json" in errors and "untracked.svg" in errors and "guide.md" in errors
    assert "logo.svg" not in errors
    write(
        tmp_path,
        "README.md",
        "[![local](logo.svg)](README.md) [wrapped\n label](README.md)\n"
        "<!-- [![badge](logo.svg)](missing) --> `[example](missing)`",
    )
    assert check_docs_links.main(["--root", str(tmp_path)]) == 0


CARD = "../../docs/methods/card.md"
PROTOCOL = "../../docs/governance/protocol.md"
ROADMAP = f"[card]({CARD})\n![plot](../../output/figures/a.png)\n[protocol]({PROTOCOL})"
PLOT = '<a class="figure-full-size-link" href="../figures/a.png"><img src="../figures/a.png"></a>'
READER = f'<a href="{CARD}#details">card</a>\n{PLOT}\n<a href="{PROTOCOL}">protocol</a>'
CHAPTER = "web/manuscript__07_roadmap.html"


@pytest.fixture
def stage(tmp_path):
    write(tmp_path, "docs/manuscript/07_roadmap.md", ROADMAP)
    write(tmp_path, "docs/methods/card.md")
    write(tmp_path, "docs/governance/protocol.md")
    write(tmp_path, "output/manuscript/07_roadmap.md", ROADMAP)
    write(tmp_path, "output/figures/a.png")
    write(tmp_path, "output/web/index.html", READER)
    write(tmp_path, "output/" + CHAPTER, READER)
    return tmp_path


def test_staged_check_uses_only_authored_pages_and_resolves_their_own_paths(stage):
    write(stage, "output/manuscript/old.md", "[foreign](missing)")
    write(stage, "output/web/old.html", '<a href="missing">old</a>')
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 0


def test_equivalent_relative_paths_preserve_figure_and_document_targets(stage):
    reader = READER.replace(
        'href="../figures/a.png"', 'href="../../output/figures/%61.png"'
    )
    reader = reader.replace(CARD, "../../docs/./methods/card.md")
    write(stage, "output/" + CHAPTER, reader)
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 0


def test_staged_check_requires_supplements_preamble_and_web_assets(stage, capsys):
    write(stage, "docs/manuscript/preamble.md")
    write(stage, "docs/manuscript/S01_provenance.md", f"[card]({CARD})")
    supplement = f'<a href="{CARD}">card</a>'
    write(
        stage,
        "output/web/index.html",
        READER
        + supplement
        + '<a href="manuscript__S01_provenance.html#s1">details</a>\n'
        '<link rel="icon" href="favicon.ico">\n<script src="assets/fonts.js"></script>',
    )
    missing = {
        "manuscript/preamble.md": "preamble",
        "manuscript/S01_provenance.md": f"[card]({CARD})",
        "web/manuscript__S01_provenance.html": supplement,
        "web/favicon.ico": "icon",
        "web/assets/fonts.js": "font loader",
    }
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    errors = capsys.readouterr().err
    for name, content in missing.items():
        assert Path(name).name in errors
        write(stage, "output/" + name, content)
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 0
    write(stage, "output/web/index.html", READER)
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1


@pytest.mark.parametrize(
    "page", ["manuscript/07_roadmap.md", CHAPTER, "web/index.html"]
)
@pytest.mark.parametrize(
    "change", ["delete-card", "wrong-card", "delete-plot", "wrong-plot", "swap"]
)
def test_staged_pages_preserve_the_authored_destinations(stage, capsys, page, change):
    path = stage / "output" / page
    text = path.read_text(encoding="utf-8")
    write(stage, "output/figures/b.png")
    if change == "delete-card":
        text = "\n".join(text.splitlines()[1:])
    elif change == "wrong-card":
        text = text.replace(CARD, PROTOCOL)
    elif change == "delete-plot":
        text = "\n".join(line for line in text.splitlines() if "a.png" not in line)
    elif change == "wrong-plot":
        text = text.replace("a.png", "b.png")
    else:
        text = (
            text.replace(CARD, "TEMP").replace(PROTOCOL, CARD).replace("TEMP", PROTOCOL)
        )
    path.write_text(text, encoding="utf-8")
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    assert f"output/{page}:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "replacement",
    [
        '<img src="../figures/a.png">',
        '<a href="../figures/a.png">plot</a>',
        '<a href="../figures/a.png"></a><img src="../figures/a.png">',
        PLOT.replace('src="../figures/a.png"', f'src="{CARD}"'),
        PLOT.replace('href="../figures/a.png"', f'href="{PROTOCOL}"'),
        PLOT + '<script src="index.html"></script>',
        PLOT + '<link rel="icon" href="index.html">',
    ],
)
def test_staged_reader_distinguishes_images_links_and_assets(
    stage, capsys, replacement
):
    write(stage, "output/" + CHAPTER, READER.replace(PLOT, replacement))
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    assert CHAPTER in capsys.readouterr().err


def test_staged_document_cannot_redirect_to_an_ignored_copy(stage, capsys):
    write(stage, "docs/.cache/card.md")
    write(stage, "output/" + CHAPTER, READER.replace(CARD, "../../docs/.cache/card.md"))
    assert check_docs_links.main(["--root", str(stage), "--staged"]) == 1
    assert CHAPTER in capsys.readouterr().err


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
@pytest.mark.parametrize(
    ("page", "broken"),
    [
        ("web/index.html", '<a href="../methods/card.md">card</a>'),
        (CHAPTER, "<h1>Roadmap</h1>"),
    ],
)
def test_finalizer_blocks_broken_navigation_before_writing(
    stage, monkeypatch, capsys, args, page, broken
):
    finalizer = importlib.import_module("scripts.29_finalize_publication_package")
    monkeypatch.setattr(finalizer, "PROJECT_ROOT", stage)
    monkeypatch.setattr(sys, "argv", ["finalize", *args])
    write(stage, "output/" + page, broken)
    assert finalizer.main() == 1
    assert f"output/{page}" in capsys.readouterr().out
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
