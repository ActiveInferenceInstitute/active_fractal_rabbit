"""Contact sheet, registry hashes, style provenance and artifact paths."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from ..figure_style import SMALL_LABEL_FONT_SIZE, font_contract_payload
from ..types import FigureRegistryEntry
from .common import _clean_label


def _remove_stale_review_artifacts(target: Path) -> None:
    """Remove explicitly temporary review crops before writing a canonical set.

    Human review crops use the ``_tmp_`` prefix by convention.  They are useful
    during inspection but are never manuscript figures; removing only that
    reserved prefix keeps regeneration deterministic without hiding arbitrary
    unregistered PNGs, which the visual-quality audit still reports.
    """

    for path in target.glob("_tmp_*.png"):
        path.unlink()


def _write_manifest_files(
    target: Path,
    registry_entries: list[FigureRegistryEntry],
    artifacts: dict[str, Path],
    enabled: tuple[str, ...],
    dpi: int,
    palette: dict[str, str],
    *,
    project_root: Path,
    destination: Path,
) -> dict[str, Path]:
    """Write the figure registry, style-provenance, and manifest JSON files.

    Hash the staged files and record only final paths in the manifest.
    Add all three staged JSON paths to ``artifacts`` for publication.
    """
    registry_path = target / "figure_registry.json"
    manifest_path = target / "figure_manifest.json"
    style_path = target / "style_provenance.json"
    registry_rows: list[dict[str, object]] = []
    for entry in registry_entries:
        row: dict[str, object] = dict(entry.__dict__)
        image_sha = _sha256_file(artifacts[entry.key])
        source_path = project_root / entry.source
        source_sha = _sha256_file(source_path) if source_path.is_file() else None
        binding = hashlib.sha256()
        binding.update(entry.key.encode("utf-8"))
        binding.update(entry.caption.encode("utf-8"))
        binding.update(image_sha.encode("ascii"))
        binding.update((source_sha or "non-file-source").encode("ascii"))
        row.update(
            {
                "image_sha256": image_sha,
                "source_sha256": source_sha,
                "binding_sha256": binding.hexdigest(),
            }
        )
        registry_rows.append(row)
    registry_payload = {
        "schema": "active-fractal-rabbit-figure-registry-v2",
        "entries": registry_rows,
        # The sibling template render reads a label-keyed accessibility array
        # from this same file. Manuscript labels are the hyphenated key with a
        # fig: prefix, so the two surfaces stay bound to one registry.
        "figures": [
            {
                "label": "fig:" + str(row["key"]).replace("_", "-"),
                "filename": row["filename"],
                "alt_text": row["alt_text"],
                "long_description": row["caption"],
            }
            for row in registry_rows
        ],
    }
    registry_path.write_text(
        json.dumps(registry_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    style_path.write_text(
        json.dumps(
            {
                "schema": "active-fractal-rabbit-style-provenance-v1",
                "backend": matplotlib.get_backend(),
                "dpi": dpi,
                "enabled_figures": list(enabled),
                "font_contract": font_contract_payload(),
                "palette": palette,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(
            {key: str(destination / path.name) for key, path in artifacts.items()}
            | {
                "registry": str(destination / registry_path.name),
                "style_provenance": str(destination / style_path.name),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    artifacts["registry"] = registry_path
    artifacts["manifest"] = manifest_path
    artifacts["style_provenance"] = style_path
    return artifacts


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_contact_sheet(
    target: Path,
    registry_entries: list[FigureRegistryEntry],
    artifacts: dict[str, Path],
) -> Path:
    """Write a deterministic all-figure review surface for manual inspection."""

    entries = [entry for entry in registry_entries if entry.key in artifacts]
    ncols = 3
    nrows = max(1, (len(entries) + ncols - 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.4 * nrows))
    axes_array = np.atleast_1d(axes).ravel()
    for axis, entry in zip(axes_array, entries):
        image = plt.imread(artifacts[entry.key])
        axis.imshow(image)
        axis.set_title(
            _clean_label(entry.key, width=28),
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            loc="left",
            pad=8,
        )
        axis.text(
            0.0,
            -0.06,
            _contact_sheet_note(entry),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color="#344054",
            clip_on=False,
        )
        axis.axis("off")
    for axis in axes_array[len(entries) :]:
        axis.axis("off")
    fig.suptitle(
        "Registered manuscript figures: source-aware manual review sheet",
        x=0.01,
        y=0.995,
        ha="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=2.0, w_pad=1.8)
    contact_sheet_path = target / "figure_contact_sheet.png"
    fig.savefig(contact_sheet_path, dpi=120)
    plt.close(fig)
    return contact_sheet_path


def _contact_sheet_note(entry: FigureRegistryEntry) -> str:
    source_parts = Path(entry.source).parts
    if "runs" in source_parts:
        source = "/".join(source_parts[source_parts.index("runs") + 1 :])
    elif "figures" in source_parts:
        source = "/".join(source_parts[source_parts.index("figures") + 1 :])
    else:
        source = entry.source.replace("output/", "out/")
    boundary = "data-derived" if entry.data_derived else "context"
    return f"{boundary}; source: {_clean_label(source, width=34)}"


def _set_metadata(path: Path, dpi: int) -> None:
    # Matplotlib receives dpi at save time; this hook keeps the registry path stable for future metadata expansion.
    if dpi <= 0:
        raise ValueError("dpi must be positive")
