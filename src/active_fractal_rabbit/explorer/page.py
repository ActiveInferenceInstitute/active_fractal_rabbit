"""Assemble offline pages from packaged assets and inert JSON."""

from pathlib import Path
import json

ASSETS = Path(__file__).parent


def render_page(
    template: str, script: str, styles: tuple[str, ...], data: dict
) -> bytes:
    def asset(name: str) -> str:
        return (ASSETS / name).read_text(encoding="utf-8")

    html = asset(template)
    for tag in ("/*DATA*/", "/*STYLE*/", "/*SCRIPT*/"):
        if html.count(tag) != 1:
            raise ValueError(f"Expected exactly one {tag} slot in {template}")
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (
        html.replace("/*STYLE*/", "\n".join(map(asset, styles)))
        .replace("/*SCRIPT*/", asset(script))
        .replace("/*DATA*/", raw.replace("<", r"\u003c"))
    ).encode("utf-8")
