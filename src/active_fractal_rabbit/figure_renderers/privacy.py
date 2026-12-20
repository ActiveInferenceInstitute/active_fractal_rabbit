"""Synthetic privacy and task utility frontiers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..figure_style import (
    ANNOTATION_FONT_SIZE,
    LEGEND_FONT_SIZE,
    METRIC_FONT_SIZE,
    PANEL_HEADING_FONT_SIZE,
    SEQUENTIAL_CMAP,
    SMALL_LABEL_FONT_SIZE,
    TICK_FONT_SIZE,
)
from .common import _fmt_stat


def _privacy_frontier(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = summary.get("frontier") or []
    names = [str(row["modalities"]) for row in rows]
    unicity = [float(row["unicity"]) for row in rows]
    cotravel = [float(row["co_travel_coincidence"]) for row in rows]
    pos = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    axes[0].bar(pos, unicity, color=palette["orange"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("distinct signatures / travellers")
    axes[0].set_title("Synthetic trace unicity")
    axes[1].bar(pos, cotravel, color=palette["blue"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("traveller-pair coincidence")
    axes[1].set_title("Co-travel coincidence")
    for ax in axes:
        ax.set_xticks(pos)
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=TICK_FONT_SIZE)
    for ax, values in zip(axes, [unicity, cotravel], strict=True):
        for x, value in zip(pos, values, strict=True):
            label_inside = value >= 0.90
            ax.text(
                x,
                value - 0.045 if label_inside else value + 0.025,
                f"{value:.2f}",
                ha="center",
                va="top" if label_inside else "bottom",
                fontsize=SMALL_LABEL_FONT_SIZE,
                fontweight="bold",
                color="white" if label_inside else "#111111",
            )
    fig.suptitle("Privacy / minimization frontier (oversight-positive)")
    fig.savefig(path)
    plt.close(fig)


def _privacy_utility_frontier(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """The governance tradeoff: surviving predictive utility vs re-identification risk per regime."""

    rows = summary.get("frontier") or []
    grid_rows = [
        r for r in rows if isinstance(r, dict) and int(r.get("spatial_bins", 0)) > 0
    ]
    fig, ax = plt.subplots(figsize=(11.6, 6.6))
    if not grid_rows:
        ax.text(
            0.5,
            0.5,
            "privacy-utility frontier unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return

    # fine -> coarse order (more minimization to the right/down); x = re-id risk, y = excess utility
    risk = [float(r["reid_event_uniqueness"]) for r in grid_rows]
    util = [float(r["excess_utility_bits"]) for r in grid_rows]
    labels = [str(r["regime"]).replace("grid_", "") for r in grid_rows]
    by_label = {label: (x, y) for label, x, y in zip(labels, risk, util)}
    ax.plot(
        risk,
        util,
        "-",
        color=palette.get("gray", "#888888"),
        lw=1.6,
        alpha=0.7,
        zorder=1,
    )
    sc = ax.scatter(
        risk,
        util,
        c=range(len(grid_rows)),
        cmap=SEQUENTIAL_CMAP,
        s=130,
        zorder=3,
        edgecolor="#111111",
        linewidth=0.6,
    )
    label_offsets = {
        "4x4": (8, 8),
        "5x5": (8, -14),
        "6x6": (-40, 12),
        "7x7": (10, 12),
        "8x8": (12, -14),
        "10x10": (12, -16),
    }
    for x, y, lab in zip(risk, util, labels):
        offset = label_offsets.get(lab, (8, 8))
        ax.annotate(
            lab,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color="#222222",
            fontweight="bold",
            ha="right" if offset[0] < 0 else "left",
            va="bottom" if offset[1] >= 0 else "top",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
            clip_on=False,
        )
    # withheld-location endpoint at the origin (no location -> no utility, pooled risk)
    ax.scatter(
        [0.0], [0.0], marker="x", s=90, color=palette.get("red", "#c0392b"), zorder=3
    )
    # Improvement #8: center the label directly above the origin marker
    # instead of right-aligning at a negative offset (which bled it past the
    # left axis spine) — this also keeps it clear of the "graceful gate:
    # ..." stats box, whose left edge sits further right.
    ax.annotate(
        "location withheld",
        xy=(0.0, 0.0),
        xytext=(0, 24),
        textcoords="offset points",
        fontsize=SMALL_LABEL_FONT_SIZE,
        color=palette.get("red", "#c0392b"),
        ha="center",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.0},
        clip_on=False,
    )
    if "7x7" in by_label and "8x8" in by_label:
        x7, y7 = by_label["7x7"]
        x8, y8 = by_label["8x8"]
        if y7 > y8 or x7 > x8:
            ax.annotate(
                "7x7/8x8 bump",
                xy=(x7, y7),
                xytext=(-72, 42),
                textcoords="offset points",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="#222222",
                arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
                bbox={
                    "facecolor": "white",
                    "edgecolor": "#BBBBBB",
                    "alpha": 0.86,
                    "pad": 2.0,
                },
                clip_on=False,
            )
    ax.margins(x=0.14, y=0.16)
    ax.set_xlabel(
        "re-identification risk (event uniqueness)", fontsize=METRIC_FONT_SIZE
    )
    ax.set_ylabel("surviving utility (excess bits)", fontsize=METRIC_FONT_SIZE)
    graceful = bool(summary.get("graceful_degradation_tradeoff", False))
    utility_monotone = bool(summary.get("utility_monotone_decreasing", False))
    risk_monotone = bool(summary.get("risk_monotone_decreasing", False))
    min_collection = (
        summary.get("min_collection_operating_point", {})
        if isinstance(summary.get("min_collection_operating_point"), dict)
        else {}
    )
    ax.set_title(
        (
            "Privacy-utility frontier: graceful-degradation gate clears"
            if graceful
            else "Privacy-utility frontier: full-grid ladder is non-monotone"
        ),
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
        pad=10,
    )
    ax.text(
        0.985,
        0.04,
        "\n".join(
            [
                (
                    "graceful gate: "
                    f"{'clear' if graceful else 'fail'}; "
                    f"utility monotone={utility_monotone}; risk monotone={risk_monotone}"
                ),
                f"max shuffle-floor SD={_fmt_stat(summary.get('max_shuffle_floor_sd'), 6)} bits",
                (
                    f"utility floor={_fmt_stat(min_collection.get('utility_floor_bits'), 2)} bits; "
                    f"risk ceiling={_fmt_stat(min_collection.get('reid_risk_ceiling'), 2)}"
                ),
                (
                    "min-collection op: "
                    + (
                        str(min_collection.get("regime", "found"))
                        if min_collection.get("found")
                        else (
                            "none; min useful risk="
                            f"{_fmt_stat(min_collection.get('min_reid_among_useful_grids'))}"
                        )
                    )
                ),
            ]
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=ANNOTATION_FONT_SIZE,
        color="#222222",
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.88, "pad": 4.0},
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(
        "location minimization (fine -> coarse grid)", fontsize=SMALL_LABEL_FONT_SIZE
    )
    cbar.ax.tick_params(labelsize=TICK_FONT_SIZE)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _privacy_utility_repeats(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = summary.get("rows") if isinstance(summary.get("rows"), list) else []
    completed = [
        row
        for row in rows
        if isinstance(row, dict) and row.get("status") == "completed"
    ]
    unavailable = [
        row
        for row in rows
        if isinstance(row, dict) and row.get("status") != "completed"
    ]
    fig, (ax0, ax1) = plt.subplots(
        1,
        2,
        figsize=(13.2, 6.4),
        gridspec_kw={"width_ratios": [1.2, 1.0]},
    )
    if not completed:
        for ax in (ax0, ax1):
            ax.text(
                0.5,
                0.5,
                "repeat privacy-utility audit unavailable",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return

    x = np.arange(len(completed))
    labels = [
        "canonical"
        if str(row.get("realization_id")) == "canonical_fixture"
        else str(row.get("realization_id", "?")).replace(
            "variance_realization_", "var "
        )
        for row in completed
    ]
    finest = [float(row.get("finest_excess_utility_bits", 0.0)) for row in completed]
    coarsest = [
        float(row.get("coarsest_excess_utility_bits", 0.0)) for row in completed
    ]
    ax0.plot(
        x,
        finest,
        marker="o",
        color=palette.get("blue", "#0072B2"),
        lw=1.8,
        label="finest utility",
    )
    ax0.plot(
        x,
        coarsest,
        marker="s",
        color=palette.get("orange", "#E69F00"),
        lw=1.8,
        label="coarsest utility",
    )
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=35, ha="right", fontsize=TICK_FONT_SIZE)
    ax0.set_ylabel("shuffle-corrected excess utility (bits)", fontsize=METRIC_FONT_SIZE)
    ax0.set_title(
        "Repeated privacy-utility spread",
        loc="left",
        fontsize=PANEL_HEADING_FONT_SIZE,
        fontweight="bold",
    )
    ax0.legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    ax0.grid(axis="y", alpha=0.25)

    statuses = ["completed", "unavailable"]
    counts = [len(completed), len(unavailable)]
    colors = [palette.get("green", "#009E73"), palette.get("gray", "#595959")]
    ax1.bar(statuses, counts, color=colors, edgecolor="#111111", linewidth=0.5)
    for idx, count in enumerate(counts):
        ax1.text(
            idx,
            count + 0.05,
            str(count),
            ha="center",
            va="bottom",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(counts + [1]) * 1.28)
    ax1.set_ylabel("realization rows", fontsize=METRIC_FONT_SIZE)
    unavailable_count = int(summary.get("unavailable_count", len(unavailable)) or 0)
    graceful_repeats = int(summary.get("n_graceful_degradation", 0) or 0)
    completed_count = int(summary.get("completed_count", len(completed)) or 0)
    if unavailable_count > 0:
        repeat_gate_title = "Unavailable repeats block stability wording"
    elif not summary.get("can_claim_graceful_repeated_tradeoff"):
        repeat_gate_title = "Graceful-degradation repeats block stability wording"
    else:
        repeat_gate_title = "Repeated gate clears conditional stability wording"
    ax1.set_title(
        repeat_gate_title,
        loc="left",
        fontsize=PANEL_HEADING_FONT_SIZE,
        fontweight="bold",
    )
    ax1.text(
        0.98,
        0.95,
        "\n".join(
            [
                f"completed={completed_count}",
                f"unavailable={unavailable_count}",
                f"graceful repeats={graceful_repeats}",
                (
                    "repeat claim: "
                    f"{'allowed' if summary.get('can_claim_graceful_repeated_tradeoff') else 'blocked'}"
                ),
            ]
        ),
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=ANNOTATION_FONT_SIZE,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.88, "pad": 4.0},
    )
    # Derive the suptitle from the same gate state as the right-panel title so
    # the two can never contradict (F6-23). When the conditional gate clears,
    # the repeats are deterministic reruns, not independent-sample stability, so
    # the cleared wording says exactly that rather than claiming "stability".
    if unavailable_count > 0:
        suptitle = "Repeated privacy-utility audit is partial: unavailable repeats block stability wording"
    elif not summary.get("can_claim_graceful_repeated_tradeoff"):
        suptitle = "Repeated privacy-utility audit is partial: graceful-degradation repeats block stability wording"
    else:
        suptitle = (
            "Repeated privacy-utility audit: deterministic reruns clear the conditional gate "
            "(determinism, not independent-sample stability)"
        )
    fig.suptitle(
        suptitle,
        x=0.01,
        ha="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def _synthetic_task_utility_privacy(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = summary.get("rows") if isinstance(summary.get("rows"), list) else []
    rows = [row for row in rows if isinstance(row, dict)]
    # Two panels sharing the regime axis: utility (bits) and re-identification
    # risk (event-uniqueness fraction) live on genuinely different scales, so a
    # single shared x-axis compressed one of them. Splitting them lets each use
    # its own scale and puts the utility_floor and risk_ceiling on the axis they
    # actually gate.
    fig, (ax_u, ax_r) = plt.subplots(
        1, 2, sharey=True, figsize=(12.8, 7.0), gridspec_kw={"width_ratios": [3, 1]}
    )
    if not rows:
        ax_u.text(
            0.5,
            0.5,
            "task-utility privacy gate unavailable",
            ha="center",
            va="center",
            transform=ax_u.transAxes,
        )
        for a in (ax_u, ax_r):
            a.set_xticks([])
            a.set_yticks([])
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return

    ordered = sorted(
        rows, key=lambda row: int(row.get("spatial_bins", 0)), reverse=True
    )
    y = np.arange(len(ordered))
    utility = [float(row.get("predictive_utility_bits", 0.0)) for row in ordered]
    risk = [float(row.get("reid_event_uniqueness", 0.0)) for row in ordered]
    labels = [str(row.get("regime", "?")).replace("grid_", "") for row in ordered]
    utility_floor = float(summary.get("utility_floor_bits", 0.10))
    risk_ceiling = float(summary.get("reid_risk_ceiling", 0.20))
    blue = palette.get("blue", "#0072B2")
    orange = palette.get("orange", "#E69F00")

    # Left panel: predictive utility on its own scale.
    ax_u.barh(y, utility, height=0.62, color=blue, edgecolor="#111111")
    ax_u.axvline(
        utility_floor,
        color=blue,
        linestyle="--",
        lw=1.2,
        label=f"utility floor={utility_floor:.2g} bits",
    )
    ax_u.set_xlim(0, max(utility + [utility_floor]) * 1.25)
    ax_u.set_xlabel("predictive utility (bits)", fontsize=METRIC_FONT_SIZE)
    ax_u.set_yticks(y)
    ax_u.set_yticklabels(labels, fontsize=TICK_FONT_SIZE)
    ax_u.tick_params(axis="y", pad=8)
    for tick_label in ax_u.get_yticklabels():
        tick_label.set_ha("right")
        tick_label.set_multialignment("right")
    ax_u.legend(loc="lower right", fontsize=LEGEND_FONT_SIZE, frameon=True)
    ax_u.grid(axis="x", alpha=0.24)

    # Right panel: re-identification risk on the (0,1] uniqueness scale with its ceiling.
    ax_r.barh(y, risk, height=0.62, color=orange, edgecolor="#111111")
    ax_r.axvline(
        risk_ceiling,
        color=orange,
        linestyle=":",
        lw=1.2,
        label=f"risk ceiling={risk_ceiling:.2g}",
    )
    ax_r.set_xlim(0, max(risk + [risk_ceiling]) * 1.25)
    ax_r.set_xlabel(
        f"re-id event uniqueness\n(fraction, ceiling={risk_ceiling:.2g})",
        fontsize=METRIC_FONT_SIZE,
    )
    ax_r.legend(loc="lower right", fontsize=LEGEND_FONT_SIZE, frameon=True)
    ax_r.grid(axis="x", alpha=0.24)

    allowed_rows = [row for row in ordered if row.get("release_utility_claim_allowed")]
    # Per-row joint-gate verdict, in the right margin beside each risk bar (the
    # figure's core content); white backing + high zorder keep it un-occluded.
    label_x = max(risk + [risk_ceiling]) * 1.30
    for yi, row in zip(y, ordered):
        row_allowed = bool(row.get("release_utility_claim_allowed"))
        ax_r.text(
            label_x,
            yi,
            "joint gate clear" if row_allowed else "blocked (risk > ceiling)",
            va="center",
            ha="left",
            fontsize=ANNOTATION_FONT_SIZE,
            color=palette.get("green", "#009E73")
            if row_allowed
            else palette.get("red", "#CC3311"),
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
            zorder=6,
            clip_on=False,
        )

    any_allowed = bool(summary.get("any_release_utility_claim_allowed")) or bool(
        allowed_rows
    )
    joint_count = int(
        summary.get("joint_operating_point_count", len(allowed_rows)) or 0
    )
    title_verdict = (
        f"release-utility wording conditional: {joint_count} joint operating point"
        f"{'' if joint_count == 1 else 's'} found"
        if any_allowed
        else "release-utility wording blocked on every regime"
    )
    fig.suptitle(
        f"Synthetic task-utility/privacy gate: {title_verdict}",
        x=0.01,
        ha="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
    )
    # Figure-level provenance banner below both panels. Anchoring this to the
    # left axes made it collide with the right panel's two-line x label.
    fig.text(
        0.50,
        0.025,
        "   ".join(
            [
                f"status={summary.get('status', 'unavailable')}",
                f"utility floor={_fmt_stat(summary.get('utility_floor_bits'), 2)} bits",
                f"risk ceiling={_fmt_stat(summary.get('reid_risk_ceiling'), 2)}",
                f"best minimized regime={summary.get('best_minimized_operating_regime', 'none')}",
                "joint gate="
                + (
                    "cleared on selected rows"
                    if allowed_rows
                    else "blocked on every regime"
                ),
            ]
        ),
        ha="center",
        va="bottom",
        fontsize=ANNOTATION_FONT_SIZE,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.88, "pad": 4.0},
    )
    # Reserve an explicit right margin for the per-row gate labels and a bottom
    # margin for the provenance box. ``tight_layout`` cannot infer the extent of
    # artists intentionally drawn outside ``ax_r`` and emitted a false-clean
    # layout warning even when the saved image happened to remain legible.
    fig.subplots_adjust(
        left=0.13,
        right=0.75,
        bottom=0.25,
        top=0.88,
        wspace=0.26,
    )
    fig.savefig(path)
    plt.close(fig)
