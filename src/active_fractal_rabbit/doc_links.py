"""Check local navigation against Git sources or the native manuscript stage."""

from __future__ import annotations

import os
import posixpath
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from itertools import zip_longest
from pathlib import Path
from urllib.parse import unquote

MANUSCRIPT = Path("docs/manuscript")
WEB = Path("output/web")
FIGURES = Path("output/figures")
CHAPTER = re.compile(r"S?\d{2}[a-z]?_[\w-]+\.md")
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
BRACKET = re.compile(r"(?<!\\)(?:!?\[|\])")
DESTINATION = re.compile(
    r"""\(\s*(<[^>\n]+>|[^\s()]+(?:\([^()\n]*\)[^\s()]*)*)"""
    r"""(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*\)"""
)
REFERENCE = re.compile(r"^ {0,3}\[(?!\^)[^\]\n]+\]:\s*(<[^>\n]+>|\S+)", re.MULTILINE)
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


@dataclass
class LinkReport:
    scanned: int
    problems: list[str]


@dataclass(frozen=True)
class _Link:
    line: int
    role: str
    target: str
    path: Path


def _target(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("//") or SCHEME.match(raw):
        return ""
    return unquote(re.split("[?#]", raw, maxsplit=1)[0])


def _path(page: Path, target: str) -> Path:
    parent = Path(".") if target.startswith("/") else page.parent
    return Path(posixpath.normpath(parent / target.lstrip("/")))


class _HTMLLinks(HTMLParser):
    def __init__(self, page: Path) -> None:
        super().__init__()
        self.page = page
        self.links: list[tuple[int, str, str]] = []
        self.anchor: Path | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            target = _target(dict(attrs).get("href") or "")
            self.anchor = _path(self.page, target) if target else None
        for name, value in attrs:
            if not value or name not in {"href", "src"}:
                continue
            role = f"{tag}.{name}"
            if role == "img.src" and self.anchor != _path(self.page, _target(value)):
                role = "unlinked image"
            self.links.append((self.getpos()[0], role, value))

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self.anchor = None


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


def _markdown_links(text: str) -> Iterator[tuple[int, str, str]]:
    """Walk label brackets so a linked badge yields both targets, even across lines."""
    labels = []
    end = 0
    for mark in BRACKET.finditer(text):
        if mark.start() < end:
            continue
        if mark[0] != "]":
            labels.append(mark)
        elif labels:
            opening = labels.pop()
            destination = DESTINATION.match(text, mark.end())
            if destination:
                end = destination.end()
                role = "img.src" if opening[0] == "![" else "a.href"
                line = text.count("\n", 0, opening.start()) + 1
                yield line, role, destination[1].strip("<>")
    for match in REFERENCE.finditer(text):
        yield text.count("\n", 0, match.start()) + 1, "a.href", match[1].strip("<>")


def _local_links(page: Path, text: str) -> Iterator[_Link]:
    references = []
    if page.suffix == ".md":
        text = _strip_non_links(text)
        references.extend(_markdown_links(text))
    parser = _HTMLLinks(page)
    parser.feed(text)
    parser.close()
    references.extend(parser.links)
    for line, role, raw in sorted(references, key=lambda ref: ref[0]):
        target = _target(raw)
        if target:
            yield _Link(line, role, target, _path(page, target))


def _plain_path(root: Path, path: Path) -> bool:
    """Reject escapes and symlinks before opening a page or testing a target."""
    if path.is_absolute() or ".." in path.parts or "\x00" in str(path):
        return False
    for part in path.parts:
        root /= part
        if root.is_symlink():
            return False
    return True


def _figure(path: Path) -> bool:
    return path.parent == FIGURES and path.suffix == ".png"


def _document(path: Path) -> bool:
    return path.is_relative_to("docs") and path.suffix == ".md"


def _stage_target(link: _Link, pages: set[Path]) -> bool:
    path = link.path
    if link.target.startswith("/") or any(p.startswith(".") for p in path.parts):
        return False
    if link.role == "a.href":
        return path in pages or _document(path) or _figure(path)
    if link.role == "img.src":
        return _figure(path)
    if link.role == "script.src":
        return path.parent == WEB / "assets" and path.suffix == ".js"
    return link.role == "link.href" and path == WEB / "favicon.ico"


Navigation = list[tuple[str, Path]]


def _navigation(links: list[_Link], *, render: bool = False) -> Navigation:
    """The native HTML renderer wraps each authored plot in a full-size link."""
    entries = []
    for link in links:
        if not (_document(link.path) or _figure(link.path)):
            continue
        if render and link.role == "img.src":
            entries.append(("a.href", link.path))
        entries.append((link.role, link.path))
    return entries


def _check(
    root: Path,
    pages: set[Path],
    *,
    tracked: set[Path] | None = None,
    expected: dict[Path, Navigation] | None = None,
) -> LinkReport:
    directories = {parent for path in tracked or () for parent in path.parents}
    problems = []
    for page in sorted(pages):
        if not _plain_path(root, page) or not (root / page).is_file():
            problems.append(f"{page}: missing or symlinked page")
            continue
        text = (root / page).read_text(encoding="utf-8")
        if expected is not None and not text.strip():
            problems.append(f"{page}: empty staged page")
            continue
        links = list(_local_links(page, text))
        before = len(problems)
        for link in links:
            path = link.path
            if tracked is None:
                allowed = _stage_target(link, pages)
            elif (
                page.parent == MANUSCRIPT
                and CHAPTER.fullmatch(page.name)
                and _figure(path)
            ):
                # Only numbered chapters can defer generated figures.
                continue
            else:
                allowed = path in tracked or path in directories
            if allowed and _plain_path(root, path):
                if path in directories and (root / path).is_dir():
                    continue
                if not link.target.endswith("/") and (root / path).is_file():
                    continue
            problems.append(
                f"{page}:{link.line}: missing or out-of-scope target: {link.target}"
            )
        if expected is not None and len(problems) == before:
            comparisons = zip_longest(expected[page], _navigation(links))
            for index, (wanted, found) in enumerate(comparisons, 1):
                if wanted != found:
                    required = f"{wanted[0]} {wanted[1]}" if wanted else "end of links"
                    actual = f"{found[0]} {found[1]}" if found else "end of links"
                    problems.append(
                        f"{page}: authored link {index} expected {required}, found {actual}"
                    )
                    break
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
    index = WEB / "index.html"
    expected: dict[Path, Navigation] = {index: []}
    for chapter in chapters:
        if chapter.is_symlink() or not chapter.is_file():
            return LinkReport(
                0, [f"{MANUSCRIPT / chapter.name}: invalid source chapter"]
            )
        links = list(
            _local_links(MANUSCRIPT / chapter.name, chapter.read_text(encoding="utf-8"))
        )
        expected[Path("output/manuscript") / chapter.name] = _navigation(links)
        rendered = _navigation(links, render=True)
        expected[WEB / f"manuscript__{chapter.stem}.html"] = rendered
        expected[index].extend(rendered)
    preamble = root / MANUSCRIPT / "preamble.md"
    if preamble.is_symlink():
        return LinkReport(0, ["Symlinked manuscript preamble.md"])
    if preamble.is_file():
        links = list(
            _local_links(
                MANUSCRIPT / preamble.name, preamble.read_text(encoding="utf-8")
            )
        )
        expected[Path("output/manuscript/preamble.md")] = _navigation(links)
    return _check(root, set(expected), expected=expected)
