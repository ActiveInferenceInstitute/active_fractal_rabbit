"""Evidence atlas, synthetic reporting lattice and study dataflow."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap

from ..figure_style import (
    ANNOTATION_FONT_SIZE,
    CANVAS_TITLE_FONT_SIZE,
    METRIC_FONT_SIZE,
    PANEL_HEADING_FONT_SIZE,
    SMALL_LABEL_FONT_SIZE,
    editorial_palette,
)
from ..figure_style import gate_status_color as _atlas_status_color
from ..figure_style import gate_verdict_label as _atlas_label
from .common import _clean_label, _fmt_delta, _fmt_plain


def _evidence_atlas(
    observations: list[dict[str, str]],
    features: list[dict[str, str]],
    metrics: dict[str, object],
    spatial: dict[str, object],
    model_gates: dict[str, object],
    forward_gates: dict[str, object],
    efe: dict[str, object],
    linkage: dict[str, object],
    poisoning: dict[str, object],
    partial_observability: dict[str, object],
    multiplicity: dict[str, object],
    path: Path,
    palette: dict[str, str],
) -> None:
    theme = editorial_palette(palette)
    bins = _atlas_bins(features, spatial)
    state_count = int(spatial.get("default_state_count") or bins * bins)
    traveller_count = len({row.get("ID", "") for row in observations})
    default_row = (
        spatial.get("default_row", {})
        if isinstance(spatial.get("default_row"), dict)
        else {}
    )
    fig = plt.figure(figsize=(13.6, 7.5), facecolor=theme["paper"])
    axis = fig.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    axis.add_patch(patches.Rectangle((0, 0), 1, 1, color=theme["paper"], zorder=0))
    for x in np.linspace(0.045, 0.955, 18):
        axis.plot(
            [x, x],
            [0.11, 0.86],
            color=theme["grid"],
            alpha=0.18,
            linewidth=0.5,
            zorder=0,
        )

    axis.text(
        0.045,
        0.93,
        "Evidence Atlas: From Sparse Reports to Bounded Active-Inference Claims",
        ha="left",
        va="top",
        fontsize=CANVAS_TITLE_FONT_SIZE,
        fontweight="bold",
        color=theme["ink"],
    )
    axis.text(
        0.045,
        0.885,
        "One data-bound frame links waypoint evidence, belief updating, null gates, minimization, and integrity checks.",
        ha="left",
        va="top",
        fontsize=ANNOTATION_FONT_SIZE,
        color=theme["muted"],
    )

    _draw_evidence_lattice(axis, observations, features, bins, theme)
    _draw_atlas_flow(axis, theme)
    _draw_atlas_guardrails(
        axis,
        theme,
        [
            (
                "model matrix",
                _atlas_label(model_gates.get("status", "unknown")),
                _atlas_status_color(model_gates.get("status", "unknown"), theme),
            ),
            (
                "forward gates",
                _atlas_label(forward_gates.get("status", "unknown")),
                _atlas_status_color(forward_gates.get("status", "unknown"), theme),
            ),
            (
                "location EFE",
                _atlas_label(efe.get("verdict", "unknown")),
                theme["amber"],
            ),
            (
                "linkage risk",
                _atlas_label(linkage.get("verdict", "unknown")),
                theme["red"],
            ),
            (
                "poisoning",
                _atlas_label(poisoning.get("verdict", "unknown")),
                theme["violet"],
            ),
        ],
    )
    _draw_atlas_metric_strip(
        axis,
        theme,
        [
            ("reports", str(len(observations))),
            ("travellers", str(traveller_count)),
            ("state surface", f"{bins}x{bins} / {state_count}"),
            ("loss", _fmt_plain(default_row.get("full_location_mean_predictive_loss"))),
            (
                "no-location mass",
                _fmt_plain(default_row.get("no_location_mean_mass_on_true_cell")),
            ),
            (
                "pymdp delta",
                _fmt_delta(metrics.get("pymdp_exact_inference_max_abs_delta")),
            ),
            (
                "PO adv (fair)",
                f"+{_fmt_plain(partial_observability.get('max_noise_advantage_nats'))} nats",
            ),
            (
                "Holm survivors",
                (
                    f"{int(multiplicity.get('holm', {}).get('n_survivors', 0))}/"
                    f"{int(multiplicity.get('family_size', 0) or 0)}"
                )
                if isinstance(multiplicity.get("holm"), dict)
                else "n/a",
            ),
        ],
    )
    axis.text(
        0.045,
        0.018,
        "Synthetic-only orientation: this atlas previews the manuscript evidence chain; it is not a real-map, surveillance, tasking, or empirical mobility-validity claim.",
        ha="left",
        va="center",
        fontsize=ANNOTATION_FONT_SIZE,
        color=theme["muted"],
    )
    fig.savefig(
        path, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.02
    )
    plt.close(fig)


def _atlas_bins(features: list[dict[str, str]], spatial: dict[str, object]) -> int:
    configured = spatial.get("default_spatial_bins")
    if isinstance(configured, int | float) and int(configured) > 0:
        return int(configured)
    try:
        return (
            max(
                max(int(float(row.get("x_bin", 0))) for row in features),
                max(int(float(row.get("y_bin", 0))) for row in features),
            )
            + 1
        )
    except ValueError:
        return 4


def _draw_evidence_lattice(
    axis,
    observations: list[dict[str, str]],
    features: list[dict[str, str]],
    bins: int,
    theme: dict[str, str],
) -> None:
    left, bottom, width, height = 0.055, 0.245, 0.35, 0.5
    axis.text(
        left,
        bottom + height + 0.055,
        "1. Sparse reports as finite evidence",
        ha="left",
        fontsize=PANEL_HEADING_FONT_SIZE,
        fontweight="bold",
        color=theme["ink"],
    )
    axis.text(
        left,
        bottom + height + 0.025,
        "Waypoints binned before any belief update.",
        ha="left",
        fontsize=ANNOTATION_FONT_SIZE,
        color=theme["muted"],
    )
    counts = np.zeros((bins, bins), dtype=float)
    for row in features:
        try:
            x_bin = min(bins - 1, max(0, int(float(row.get("x_bin", 0)))))
            y_bin = min(bins - 1, max(0, int(float(row.get("y_bin", 0)))))
        except ValueError:
            continue
        counts[y_bin, x_bin] += 1.0
    max_count = max(float(counts.max()), 1.0)
    cmap = LinearSegmentedColormap.from_list(
        "afr_atlas_grid", ["#FAF6E8", "#DCEADF", "#9CCDBD", theme["teal"]]
    )
    cell_w = width / bins
    cell_h = height / bins
    for y_idx in range(bins):
        for x_idx in range(bins):
            axis.add_patch(
                patches.Rectangle(
                    (left + x_idx * cell_w, bottom + y_idx * cell_h),
                    cell_w,
                    cell_h,
                    facecolor=cmap(counts[y_idx, x_idx] / max_count),
                    edgecolor=theme["grid"],
                    linewidth=1.0,
                    zorder=1,
                )
            )
    if observations:
        xs = np.array([float(row["x(km)"]) for row in observations])
        ys = np.array([float(row["y(km)"]) for row in observations])
        x_span = max(float(xs.max() - xs.min()), 1.0)
        y_span = max(float(ys.max() - ys.min()), 1.0)
        colors = [theme["blue"], theme["green"], theme["amber"], theme["violet"]]
        by_id: dict[str, list[dict[str, str]]] = {}
        for row in observations:
            by_id.setdefault(row.get("ID", ""), []).append(row)
        for idx, (_, rows) in enumerate(sorted(by_id.items())):
            ordered = sorted(rows, key=lambda row: float(row.get("Days", 0.0)))
            x = [
                left + (float(row["x(km)"]) - float(xs.min())) / x_span * width
                for row in ordered
            ]
            y = [
                bottom + (float(row["y(km)"]) - float(ys.min())) / y_span * height
                for row in ordered
            ]
            color = colors[idx % len(colors)]
            axis.plot(x, y, color=color, alpha=0.52, linewidth=1.6, zorder=2)
            stride = max(1, len(x) // 24)
            axis.scatter(
                x[::stride],
                y[::stride],
                s=18,
                color=color,
                edgecolor="white",
                linewidth=0.4,
                alpha=0.82,
                zorder=3,
            )
    axis.add_patch(
        patches.Rectangle(
            (left, bottom),
            width,
            height,
            fill=False,
            edgecolor=theme["ink"],
            linewidth=1.1,
            zorder=4,
        )
    )


def _draw_atlas_flow(axis, theme: dict[str, str]) -> None:
    x0, y0 = 0.455, 0.725
    rows = [
        ("validated reports", "observations.csv", theme["teal"]),
        ("categorical evidence", "location | time | speed | burst", theme["blue"]),
        ("belief update", "Bayes reference + pymdp", theme["green"]),
        ("null hierarchy", "calibration | persistence | controls", theme["amber"]),
        ("safety outputs", "minimization | linkage | integrity", theme["violet"]),
    ]
    axis.text(
        x0,
        y0 + 0.065,
        "2. Analytic loop",
        ha="left",
        fontsize=PANEL_HEADING_FONT_SIZE,
        fontweight="bold",
        color=theme["ink"],
    )
    for idx, (label, detail, color) in enumerate(rows):
        y = y0 - idx * 0.105
        axis.add_patch(
            patches.FancyBboxPatch(
                (x0, y - 0.035),
                0.235,
                0.069,
                boxstyle="round,pad=0.01,rounding_size=0.012",
                facecolor=theme["panel"],
                edgecolor=color,
                linewidth=1.25,
                zorder=3,
            )
        )
        axis.text(
            x0 + 0.016,
            y + 0.012,
            label,
            ha="left",
            va="center",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            color=theme["ink"],
            zorder=4,
        )
        axis.text(
            x0 + 0.016,
            y - 0.014,
            detail,
            ha="left",
            va="center",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color=theme["muted"],
            zorder=4,
        )
        if idx < len(rows) - 1:
            axis.annotate(
                "",
                xy=(x0 + 0.118, y - 0.064),
                xytext=(x0 + 0.118, y - 0.038),
                arrowprops={"arrowstyle": "->", "color": theme["muted"], "lw": 1.0},
                zorder=2,
            )


def _draw_atlas_guardrails(
    axis, theme: dict[str, str], rows: list[tuple[str, str, str]]
) -> None:
    x0, y0 = 0.745, 0.725
    axis.text(
        x0,
        y0 + 0.065,
        "3. Claim gates and guardrails",
        ha="left",
        fontsize=PANEL_HEADING_FONT_SIZE,
        fontweight="bold",
        color=theme["ink"],
    )
    for idx, (label, value, color) in enumerate(rows):
        y = y0 - idx * 0.092
        axis.add_patch(
            patches.Circle(
                (x0 + 0.012, y + 0.004),
                0.009,
                facecolor=color,
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
        )
        axis.text(
            x0 + 0.034,
            y + 0.018,
            label,
            ha="left",
            va="center",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            color=theme["ink"],
        )
        axis.text(
            x0 + 0.034,
            y - 0.012,
            _shorten(value, 42),
            ha="left",
            va="center",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color=theme["muted"],
        )


def _draw_atlas_metric_strip(
    axis, theme: dict[str, str], rows: list[tuple[str, str]]
) -> None:
    left, bottom = 0.055, 0.126
    per_row = 4 if len(rows) > 6 else len(rows)
    step = 0.91 / max(per_row, 1)
    box_width = min(0.195, step - 0.018)
    box_height = 0.066
    row_gap = 0.080
    axis.text(
        left,
        bottom + 0.091,
        "Current run surface",
        ha="left",
        va="center",
        fontsize=PANEL_HEADING_FONT_SIZE,
        fontweight="bold",
        color=theme["ink"],
    )
    for idx, (label, value) in enumerate(rows):
        row_idx = idx // per_row
        col_idx = idx % per_row
        x = left + col_idx * step
        y_bottom = bottom - row_idx * row_gap
        multiline_label = "\n" in label
        axis.add_patch(
            patches.FancyBboxPatch(
                (x - 0.006, y_bottom - 0.004),
                box_width,
                box_height,
                boxstyle="round,pad=0.009,rounding_size=0.01",
                facecolor=theme["panel"],
                edgecolor=theme["grid"],
                linewidth=0.9,
                zorder=1,
            )
        )
        axis.text(
            x + 0.004,
            y_bottom + (0.052 if multiline_label else 0.042),
            label,
            ha="left",
            va="center",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color=theme["muted"],
            zorder=2,
        )
        axis.text(
            x + 0.004,
            y_bottom + (0.006 if multiline_label else 0.014),
            value,
            ha="left",
            va="center",
            fontsize=METRIC_FONT_SIZE,
            fontweight="bold",
            color=theme["ink"],
            zorder=2,
        )


def _shorten(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def _dataflow(path: Path, palette: dict[str, str]) -> None:
    theme = editorial_palette(palette)
    fig, axis = plt.subplots(figsize=(15.6, 6.2), facecolor=theme["paper"])
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    lanes = [
        (
            "input boundary",
            [
                ("pinned generator\nor fixture CSV", "no vendored internals"),
                ("observations.csv", "ID | day | x | y"),
            ],
            theme["teal"],
        ),
        (
            "evidence model",
            [
                ("discrete_features.csv", "cell | phase | speed | burst"),
                ("tensor_summary.json", "A/B/C/D normalization"),
            ],
            theme["blue"],
        ),
        (
            "inference lanes",
            [
                ("inference_trace.csv", "Bayes posterior"),
                ("pymdp_trace.csv", "VFE | EFE | policy"),
            ],
            theme["green"],
        ),
        (
            "claim gates",
            [
                ("null artifacts", "calibration | persistence"),
                ("risk artifacts", "minimization | integrity"),
            ],
            theme["amber"],
        ),
        (
            "reader handoff",
            [
                ("figure_registry.json", "captions | sources | alt text"),
                ("variables.json", "token provenance"),
            ],
            theme["violet"],
        ),
    ]
    axis.text(
        0.035,
        0.93,
        "Artifact contract for the synthetic active-inference study",
        ha="left",
        va="top",
        fontsize=CANVAS_TITLE_FONT_SIZE,
        fontweight="bold",
        color=theme["ink"],
    )
    axis.text(
        0.035,
        0.865,
        "Claims move left to right only through generated artifacts; prose receives captions and numbers after provenance checks.",
        ha="left",
        va="top",
        fontsize=ANNOTATION_FONT_SIZE,
        color=theme["muted"],
    )
    lane_width = 0.18
    for idx, (lane, boxes, color) in enumerate(lanes):
        x = 0.035 + idx * 0.19
        axis.add_patch(
            patches.FancyBboxPatch(
                (x, 0.145),
                lane_width,
                0.665,
                boxstyle="round,pad=0.012,rounding_size=0.012",
                facecolor=theme["panel"],
                edgecolor=color,
                linewidth=1.35,
                zorder=1,
            )
        )
        axis.text(
            x + 0.014,
            0.755,
            lane,
            ha="left",
            va="center",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            color=color,
            zorder=2,
        )
        for box_idx, (label, detail) in enumerate(boxes):
            y = 0.585 - box_idx * 0.25
            axis.add_patch(
                patches.FancyBboxPatch(
                    (x + 0.014, y - 0.095),
                    lane_width - 0.028,
                    0.18,
                    boxstyle="round,pad=0.008,rounding_size=0.008",
                    facecolor="#FBFAF5",
                    edgecolor=theme["grid"],
                    linewidth=0.85,
                    zorder=2,
                )
            )
            axis.text(
                x + 0.026,
                y + 0.065,
                _clean_label(label, width=16),
                ha="left",
                va="top",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color=theme["ink"],
                fontweight="bold",
                linespacing=0.88,
                zorder=3,
            )
            axis.text(
                x + 0.026,
                y - 0.015,
                _clean_label(detail, width=20),
                ha="left",
                va="top",
                fontsize=ANNOTATION_FONT_SIZE,
                color=theme["muted"],
                linespacing=0.9,
                zorder=3,
            )
        if idx < len(lanes) - 1:
            axis.annotate(
                "",
                xy=(x + lane_width + 0.026, 0.48),
                xytext=(x + lane_width + 0.002, 0.48),
                arrowprops={"arrowstyle": "->", "color": theme["muted"], "lw": 1.1},
                zorder=4,
            )
    axis.text(
        0.035,
        0.085,
        "The diagram is a contract diagram, not a performance result: generated figures and manuscript tokens must trace back\n"
        "to CSV/JSON artifacts or source modules.",
        ha="left",
        va="center",
        fontsize=ANNOTATION_FONT_SIZE,
        color=theme["muted"],
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
