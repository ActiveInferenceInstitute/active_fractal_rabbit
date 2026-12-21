"""Check local navigation against Git sources or the native manuscript stage."""

from __future__ import annotations

import os
import posixpath
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

MANUSCRIPT = Path("docs/manuscript")
WEB = Path("output/web")
FIGURES = Path("output/figures")
CHAPTER = re.compile(r"S?\d{2}[a-z]?_[\w-]+\.md")
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
LINK = re.compile(
    r"""!?\[[^\]\n]*\]\(\s*(<[^>\n]+>|[^\s()]+(?:\([^()\n]*\)[^\s()]*)*)"""
    r"""(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*\)"""
)
REFERENCE = re.compile(r"^ {0,3}\[(?!\^)[^\]\n]+\]:\s*(<[^>\n]+>|\S+)", re.MULTILINE)
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


@dataclass
class LinkReport:
    scanned: int
    problems: list[str]


class _HTMLLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[int, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name in {"href", "src"} and value:
                self.links.append((self.getpos()[0], value))


def _strip_non_links(text: str) -> str:
    """Blank out code fences, inline code, and HTML comments, keeping newlines."""

    lines = text.splitlines(keepends=True)
    kept: list[str] = []
    fence: str | None = None
    for line in lines:
        stripped = line.lstrip()
        if fence is None and (stripped.startswith("```") or stripped.startswith("~~~")):
            fence = stripped[:3]
            kept.append("\n" if line.endswith("\n") else "")
            continue
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            kept.append("\n" if line.endswith("\n") else "")
            continue
        kept.append(line)
    text = "".join(kept)
    text = HTML_COMMENT.sub(lambda match: "\n" * match.group(0).count("\n"), text)
    return INLINE_CODE.sub(lambda match: " " * len(match.group(0)), text)


def _links(text: str, *, markdown: bool) -> Iterator[tuple[int, str]]:
    if markdown:
        text = _strip_non_links(text)
        for pattern in (LINK, REFERENCE):
            for match in pattern.finditer(text):
                yield text.count("\n", 0, match.start()) + 1, match[1].strip("<>")
    parser = _HTMLLinks()
    parser.feed(text)
    parser.close()
    yield from parser.links


def _plain_path(root: Path, path: Path) -> bool:
    """Reject escapes and symlinks before opening a page or testing a target."""
    if path.is_absolute() or ".." in path.parts or "\x00" in str(path):
        return False
    for part in path.parts:
        root /= part
        if root.is_symlink():
            return False
    return True


def _stage_target(path: Path, pages: set[Path]) -> bool:
    return (
        path in pages
        or (path.parent == FIGURES and path.suffix == ".png")
        or (path.is_relative_to("docs") and path.suffix == ".md")
        or path == WEB / "favicon.ico"
        or path.is_relative_to(WEB / "assets")
    )


def _check(
    root: Path, pages: set[Path], *, tracked: set[Path] | None = None
) -> LinkReport:
    directories = {parent for path in tracked or () for parent in path.parents}
    problems = []
    for page in sorted(pages):
        if not _plain_path(root, page) or not (root / page).is_file():
            problems.append(f"{page}: missing or symlinked page")
            continue
        text = (root / page).read_text(encoding="utf-8")
        if tracked is None and not text.strip():
            problems.append(f"{page}: empty staged page")
        for line, raw in _links(text, markdown=page.suffix == ".md"):
            raw = raw.strip()
            if raw.startswith("//") or SCHEME.match(raw):
                continue
            target = unquote(re.split("[?#]", raw, maxsplit=1)[0])
            if not target:
                continue
            parent = Path(".") if target.startswith("/") else page.parent
            path = Path(posixpath.normpath(parent / target.lstrip("/")))
            if tracked is None:
                allowed = not target.startswith("/") and _stage_target(path, pages)
            elif (
                page.parent == MANUSCRIPT
                and CHAPTER.fullmatch(page.name)
                and path.parent == FIGURES
                and path.suffix == ".png"
            ):
                # The renderer owns these files. Authoring guides get no exemption.
                continue
            else:
                allowed = path in tracked or path in directories
            if allowed and _plain_path(root, path):
                if path in directories and (root / path).is_dir():
                    continue
                if not target.endswith("/") and (root / path).is_file():
                    continue
            problems.append(f"{page}:{line}: missing or out-of-scope target: {target}")
    return LinkReport(len(pages), problems)


def check_public_links(root: Path) -> LinkReport:
    """Use the index for membership and the working files for current edits."""
    if not (root / ".git").exists():
        return LinkReport(0, ["Public link checking requires a Git checkout root"])
    result = subprocess.run(
        ["git", "ls-files", "--cached", "-z"], cwd=root, capture_output=True
    )
    if result.returncode:
        return LinkReport(0, ["Cannot read the Git index"])
    tracked = {Path(os.fsdecode(p)) for p in result.stdout.split(b"\0") if p}
    pages = {path for path in tracked if path.suffix == ".md"}
    if not pages:
        return LinkReport(0, ["No Markdown pages tracked by Git"])
    return _check(root, pages, tracked=tracked)


def check_staged_links(root: Path) -> LinkReport:
    """Check the renderer's required pages in place, including exported trees."""
    if not _plain_path(root, MANUSCRIPT):
        return LinkReport(0, ["Missing or symlinked manuscript source directory"])
    chapters = sorted(
        path
        for path in (root / MANUSCRIPT).glob("*.md")
        if CHAPTER.fullmatch(path.name)
    )
    if not chapters:
        return LinkReport(0, ["No authored manuscript chapters found"])
    pages = {WEB / "index.html"}
    for chapter in chapters:
        if chapter.is_symlink() or not chapter.is_file():
            return LinkReport(
                0, [f"{MANUSCRIPT / chapter.name}: invalid source chapter"]
            )
        pages.add(Path("output/manuscript") / chapter.name)
        pages.add(WEB / f"manuscript__{chapter.stem}.html")
    preamble = root / MANUSCRIPT / "preamble.md"
    if preamble.is_symlink():
        return LinkReport(0, ["Symlinked manuscript preamble.md"])
    if preamble.is_file():
        pages.add(Path("output/manuscript/preamble.md"))
    return _check(root, pages)
