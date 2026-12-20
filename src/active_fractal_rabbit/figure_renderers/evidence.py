"""Multiplicity, confound and regime mechanism diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..figure_style import (
    ANNOTATION_FONT_SIZE,
    LEGEND_FONT_SIZE,
    METRIC_FONT_SIZE,
    PANEL_HEADING_FONT_SIZE,
    SMALL_LABEL_FONT_SIZE,
    TICK_FONT_SIZE,
)
from .common import _clean_label, _fmt_stat


def _multiplicity_ledger(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """Uncorrected vs Holm-adjusted p for every directional comparison in the family."""

    rows = summary.get("comparisons") or []
    # Height scales with row count: several comparison_id labels exceed
    # _clean_label's 26-char wrap width and render as 2 lines, which at the
    # previous fixed figsize(12.8, 7.8) didn't leave enough per-row vertical
    # budget and adjacent wrapped labels visually collided.
    n_rows = len(rows) if isinstance(rows, list) else 0
    fig, ax = plt.subplots(figsize=(12.8, max(7.8, 1.15 * max(n_rows, 1))))
    if not isinstance(rows, list) or not rows:
        ax.text(
            0.5,
            0.5,
            "multiplicity ledger unavailable",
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

    alpha = float(summary.get("alpha", 0.05))
    ordered = sorted(rows, key=lambda r: float(r.get("uncorrected_p", 1.0)))
    labels = [_clean_label(r.get("comparison_id", "?"), width=26) for r in ordered]
    floor = 1e-3
    raw = [max(float(r.get("uncorrected_p", 1.0)), floor) for r in ordered]
    holm = [max(float(r.get("holm_adjusted_p", 1.0)), floor) for r in ordered]
    y = np.arange(len(ordered))

    ax.hlines(
        y, raw, holm, color=palette.get("gray", "#888888"), lw=2.0, alpha=0.6, zorder=1
    )
    ax.scatter(
        raw,
        y,
        s=70,
        color=palette.get("blue", "#2c6fbb"),
        label="uncorrected p",
        zorder=3,
    )
    holm_colors = [
        palette.get("green", "#2e8b57")
        if bool(r.get("holm_survives"))
        else palette.get("red", "#c0392b")
        for r in ordered
    ]
    ax.scatter(holm, y, s=70, marker="D", color=holm_colors, zorder=3)
    ax.axvline(alpha, color="#111111", ls="--", lw=1.3, zorder=2)
    ax.annotate(
        f"alpha={alpha:g}",
        xy=(alpha, 0.04),
        xycoords=("data", "axes fraction"),
        xytext=(6, 0),
        textcoords="offset points",
        va="bottom",
        ha="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.0},
    )
    for idx, (yi, r) in enumerate(zip(y, ordered)):
        if bool(r.get("individually_clears")):
            ax.text(
                floor * 1.28,
                yi,
                "clears uncorrected",
                ha="left",
                va="center",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color=palette.get("blue", "#2c6fbb"),
                fontweight="bold",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                    "pad": 1.4,
                },
                clip_on=False,
            )
        elif float(r.get("uncorrected_p", 1.0)) < alpha:
            # p is left of the alpha line but the clustered CI straddles zero, so
            # it is NOT counted as an uncorrected clearer — label it in place so
            # the p<alpha circle does not read as contradicting "clearers=0".
            # Anchored past this row's own Holm-adjusted marker (holm[idx], which
            # is >= the uncorrected p by construction) rather than past the
            # uncorrected marker, so the label can never occlude either marker or
            # the connecting line for this row (see NOTE(F6-12) below for the
            # same occlusion bug in the sota-lane annotation).
            ax.text(
                holm[idx] * 1.28,
                yi,
                "p<alpha but CI straddles 0",
                ha="left",
                va="center",
                fontsize=ANNOTATION_FONT_SIZE,
                color=palette.get("gray", "#595959"),
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                    "pad": 1.2,
                },
                clip_on=False,
            )
        elif raw[idx] >= 0.98 and holm[idx] >= 0.999:
            # Both markers round to ~1 and overlap almost exactly at this
            # scale, so the dumbbell (circle + line + diamond) visually
            # collapses to a single diamond. Annotate explicitly rather than
            # relying on the reader to infer near-equality from marker
            # occlusion.
            ax.text(
                holm[idx] * 1.28,
                yi,
                "p ≈ p_adj ≈ 1",
                ha="left",
                va="center",
                fontsize=ANNOTATION_FONT_SIZE,
                color=palette.get("gray", "#595959"),
                fontstyle="italic",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                    "pad": 1.2,
                },
                clip_on=False,
            )
    ax.set_xscale("log")
    x_max = max(max(holm), alpha) * 1.7
    ax.set_xlim(floor * 0.72, x_max)
    ax.axvspan(alpha, x_max, color=palette.get("gray", "#888888"), alpha=0.08, zorder=0)
    # NOTE(F6-12): the "Holm penalty" explanation previously lived in an
    # ax.annotate arrow box anchored on the top dumbbell — it occluded the
    # sota-lane Holm diamond and its connector. The explanation now lives as a
    # line in the bottom-left info box (fig.text below), which sits in reserved
    # whitespace and cannot cover any marker.
    ax.set_yticks(y)
    # linespacing=0.85 (matplotlib default 1.2) tightens 2-line wrapped
    # labels so they fit the per-row vertical budget without needing as much
    # figure-height growth; combined with the taller figsize above.
    ax.set_yticklabels(labels, fontsize=TICK_FONT_SIZE, linespacing=0.85)
    ax.set_xlabel(
        "one-sided p-value (log scale; lower = stronger)", fontsize=METRIC_FONT_SIZE
    )
    holm_survivors = int(summary.get("holm", {}).get("n_survivors", 0))
    bh_survivors = int(summary.get("benjamini_hochberg", {}).get("n_survivors", 0))
    family_size = int(summary.get("family_size", len(ordered)))
    headline = (
        summary.get("headline", {}) if isinstance(summary.get("headline"), dict) else {}
    )
    partial = (
        summary.get("partial_observability_positive", {})
        if isinstance(summary.get("partial_observability_positive"), dict)
        else {}
    )
    ax.set_title(
        f"Multiplicity correction: {holm_survivors}/{family_size} comparisons survive Holm",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
        pad=10,
    )
    fig.text(
        0.02,
        0.055,
        "\n".join(
            [
                f"family={family_size}; uncorrected clearers (p<alpha AND clustered CI>0)={headline.get('n_uncorrected_clearers', 0)}",
                "Holm penalty: p multiplied by rank within family",
                f"Holm survivors={holm_survivors}; BH(q={_fmt_stat(summary.get('fdr_q'), 2)}) survivors={bh_survivors}",
                f"top clearer Holm p={_fmt_stat(headline.get('max_clearer_holm_adjusted_p'))}",
                (
                    "partial-observability sign bound="
                    f"{_fmt_stat(partial.get('sign_test_bound'), 6)}; "
                    f"Bonferroni alpha={_fmt_stat(partial.get('bonferroni_per_comparison_threshold'), 6)}"
                ),
            ]
        ),
        ha="left",
        va="bottom",
        fontsize=ANNOTATION_FONT_SIZE,
        color="#222222",
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.86, "pad": 4.0},
    )
    survivor_label = (
        "Holm survivor" if holm_survivors else "Holm survivor (none in this family)"
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=palette.get("blue", "#2c6fbb"),
            markeredgecolor=palette.get("blue", "#2c6fbb"),
            markersize=8,
            label="uncorrected p",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markerfacecolor=palette.get("red", "#D55E00"),
            markeredgecolor=palette.get("red", "#D55E00"),
            markersize=8,
            label="Holm-adjusted p (fails alpha)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markerfacecolor=palette.get("green", "#009E73"),
            markeredgecolor=palette.get("green", "#009E73"),
            markersize=8,
            label=survivor_label,
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.70, -0.17),
        ncol=3,
        fontsize=LEGEND_FONT_SIZE,
        frameon=False,
    )
    ax.invert_yaxis()
    fig.tight_layout(rect=(0, 0.24, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def _confound_taxonomy(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """The map of dissolved active-inference advantages, one marker per entry by confound class."""

    rows = summary.get("entries") or []
    # Wider row pitch (F6-25) plus a taller canvas so staggered entry labels have
    # room and stop running into the surviving-positive star / adjacent markers.
    row_spacing = 2.25
    fig, ax = plt.subplots(figsize=(14.2, 11.6))
    if not isinstance(rows, list) or not rows:
        ax.text(
            0.5,
            0.5,
            "confound taxonomy unavailable",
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

    classes = list(summary.get("confound_classes") or [])
    # place the surviving positive ("none") on its own row at the top
    row_labels = classes + ["none (surviving positive)"]
    class_index = {name: idx for idx, name in enumerate(classes)}
    class_index["none"] = len(classes)
    counts: dict[int, int] = {}
    for entry in rows:
        cls = str(entry.get("confound_class", "none"))
        yi = class_index.get(cls, len(classes))
        x = counts.get(yi, 0)
        y = yi * row_spacing
        counts[yi] = x + 1
        verified = bool(entry.get("verified"))
        cross_vendor = bool(entry.get("cross_vendor_caught"))
        is_positive = cls == "none"
        color = (
            palette.get("green", "#2e8b57")
            if is_positive
            else (
                palette.get("blue", "#2c6fbb")
                if verified
                else palette.get("red", "#c0392b")
            )
        )
        marker = "*" if is_positive else ("D" if cross_vendor else "o")
        size = 320 if is_positive else (150 if cross_vendor else 110)
        ax.scatter(
            x,
            y,
            s=size,
            marker=marker,
            color=color,
            edgecolor="#111111",
            linewidth=0.6,
            zorder=3,
        )
        label_x = x + 0.22 if is_positive else x + (0.18 if cross_vendor else 0.0)
        # Three staggered vertical tiers (F6-25) instead of two, with larger
        # offsets, so labels for adjacent markers no longer overlap each other or
        # the row below's marker.
        label_y = y + 0.18 if is_positive else y + 0.40 + (x % 3) * 0.44
        ax.text(
            label_x,
            label_y,
            _clean_label(entry.get("entry_id", "?"), width=18),
            ha="left" if is_positive else "center",
            va="center" if is_positive else "bottom",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color="#222222",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.0},
            clip_on=False,
        )

    ax.set_yticks(np.arange(len(row_labels)) * row_spacing)
    ax.set_yticklabels(
        [_clean_label(name, width=26) for name in row_labels], fontsize=TICK_FONT_SIZE
    )
    ax.set_xticks([])
    max_x = max(counts.values()) if counts else 1
    ax.set_xlim(-0.6, max(max_x + 0.8, 2.2))
    ax.set_ylim(-1.0, (len(row_labels) - 1) * row_spacing + 1.85)
    n_confounds = int(summary.get("n_confounds", 0))
    n_classes = int(summary.get("n_confound_classes_present", 0))
    n_cv = int(summary.get("n_cross_vendor_caught", 0))
    n_verified = int(summary.get("n_verified", 0))
    n_unverified = int(summary.get("n_unverified", 0))
    n_entries = int(summary.get("n_entries", len(rows)))
    n_positive = sum(
        1 for entry in rows if str(entry.get("confound_class", "")) == "none"
    )
    ax.set_title(
        f"Confound map: {n_confounds} dissolved advantages over {n_classes} classes "
        f"({n_cv} cross-vendor-caught); {n_positive} surviving positive",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
        pad=10,
    )
    ax.text(
        0.985,
        0.985,
        "\n".join(
            [
                f"entries={n_entries}; verified={n_verified}; unverified={n_unverified}",
                f"cross-vendor caught={n_cv}; confound classes={n_classes}",
                f"dissolved={n_confounds}; surviving positives={n_positive}",
            ]
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=ANNOTATION_FONT_SIZE,
        color="#222222",
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.86, "pad": 4.0},
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor=palette.get("green", "#2e8b57"),
            markersize=15,
            markeredgecolor="#111111",
            label="surviving positive",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor=palette.get("blue", "#2c6fbb"),
            markersize=10,
            markeredgecolor="#111111",
            label="cross-vendor-caught",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=palette.get("blue", "#2c6fbb"),
            markersize=10,
            markeredgecolor="#111111",
            label="dissolved (live-verified)",
        ),
        # The scatter loop above renders `verified=False` entries in red (any
        # marker shape) but this legend previously had no entry for that
        # colour at all - an unverified entry (e.g. one whose live-artifact
        # trace isn't cached in this environment) rendered as an unexplained
        # marker. Added to keep the legend exhaustive over every colour the
        # loop can actually produce.
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=palette.get("red", "#c0392b"),
            markersize=10,
            markeredgecolor="#111111",
            label="not yet live-verified",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=LEGEND_FONT_SIZE,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


#: mechanism_verdict -> palette key. "trivial"/"confined" verdicts share gray (neither is
#: a real mechanism finding); the remaining five verdicts get distinct colors so a reader
#: can scan the plot by color alone.
_MECHANISM_VERDICT_COLORS: dict[str, str] = {
    "trivial_by_construction": "gray",
    "confined_uninterpretable": "gray",
    "null_no_signal": "sky",
    "loses_to_fair_baseline": "red",
    "confound_explained": "orange",
    "nominal_win_not_multiplicity_robust": "purple",
    "robust_win": "green",
}

_MECHANISM_VERDICT_LABELS: dict[str, str] = {
    "trivial_by_construction": "trivial (negative control)",
    "confined_uninterpretable": "confined (uninterpretable)",
    "null_no_signal": "null (CI straddles zero)",
    "loses_to_fair_baseline": "loses to fair baseline",
    "confound_explained": "confound-explained",
    "nominal_win_not_multiplicity_robust": "nominal win, not multiplicity-robust",
    "robust_win": "robust win",
}


def _regime_mechanism_synthesis(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """WHERE/HOW MUCH/WHY map: per-regime AIF-vs-fair magnitude+CI, colored by mechanism
    verdict, with confound-battery and mobility standing annotated per row."""

    rows = summary.get("regimes") or []
    fig, ax = plt.subplots(figsize=(13.4, max(4.5, 1.15 * max(len(rows), 1) + 1.5)))
    if not isinstance(rows, list) or not rows:
        ax.text(
            0.5,
            0.5,
            "regime mechanism synthesis unavailable",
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

    # Ascending by mean advantage: the regime AIF loses worst sits at the bottom, the
    # regime AIF does best (if any) sits at the top.
    ordered = sorted(rows, key=lambda r: float(r.get("mean_advantage_nats", 0.0)))
    y = np.arange(len(ordered))
    advantages = [float(r.get("mean_advantage_nats", 0.0)) for r in ordered]
    ci_low = [float(r.get("clustered_ci_low", 0.0)) for r in ordered]
    ci_high = [float(r.get("clustered_ci_high", 0.0)) for r in ordered]
    verdicts = [str(r.get("mechanism_verdict", "unknown")) for r in ordered]
    colors = [
        palette.get(
            _MECHANISM_VERDICT_COLORS.get(v, "gray"), palette.get("gray", "#595959")
        )
        for v in verdicts
    ]

    xerr_low = [max(0.0, adv - lo) for adv, lo in zip(advantages, ci_low)]
    xerr_high = [max(0.0, hi - adv) for adv, hi in zip(advantages, ci_high)]
    ax.errorbar(
        advantages,
        y,
        xerr=[xerr_low, xerr_high],
        fmt="none",
        ecolor=palette.get("gray", "#888888"),
        elinewidth=1.4,
        capsize=4,
        zorder=1,
    )
    ax.scatter(
        advantages, y, s=150, c=colors, edgecolor="#111111", linewidth=0.7, zorder=3
    )
    ax.axvline(0.0, color="#111111", linestyle="--", linewidth=1.0, zorder=0)

    labels = [str(r.get("regime_id", "?")).replace("_", "\n") for r in ordered]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=TICK_FONT_SIZE)
    ax.set_xlabel(
        "AIF advantage over strongest fair baseline (nats; negative = AIF loses)"
    )
    ax.set_title("Where, how much, and why: per-regime AIF mechanism map", loc="left")

    # Explicit x-range with generous right-side padding for the per-row battery/mobility
    # annotation text, sized from the data itself rather than a hardcoded guess (memory:
    # figure-caption-audit / repeated annotation-collision fixes earlier this session).
    x_min = min([*ci_low, 0.0])
    x_max = max([*ci_high, 0.0])
    span = (x_max - x_min) or 1.0
    ax.set_xlim(x_min - span * 0.08, x_max + span * 0.85)

    for yi, row, hi in zip(y, ordered, ci_high):
        # Neither the trivial-by-construction negative control nor a confined-and-thus-
        # uninterpretable regime has confound-battery reasoning in its verdict (per
        # _mechanism_verdict's own explanation text) - annotating either with a battery
        # pass/fail reads as a claim the classifier itself does not make for that row.
        if str(row.get("mechanism_verdict")) in {
            "trivial_by_construction",
            "confined_uninterpretable",
        }:
            continue
        battery = (
            row.get("confound_battery", {})
            if isinstance(row.get("confound_battery"), dict)
            else {}
        )
        clears = bool(battery.get("clears_confounds", False))
        mobility = (
            row.get("mobility", {}) if isinstance(row.get("mobility"), dict) else {}
        )
        mobile = bool(mobility.get("is_mobile", True))
        tag = "beats confound battery" if clears else "fails confound battery"
        if not mobile:
            tag += " · confined"
        ax.annotate(
            tag,
            xy=(hi, yi),
            xytext=(10, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=ANNOTATION_FONT_SIZE,
            color=palette.get("gray", "#595959"),
        )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=palette.get(color_key, "#595959"),
            markersize=10,
            markeredgecolor="#111111",
            label=_MECHANISM_VERDICT_LABELS[verdict],
        )
        for verdict, color_key in _MECHANISM_VERDICT_COLORS.items()
        if verdict in verdicts
    ]
    # Upper-left, not lower-right: the per-row battery/mobility annotations occupy the
    # right margin at every row including the bottom one, so a lower-right legend would
    # sit on top of that row's annotation text.
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        fontsize=LEGEND_FONT_SIZE,
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _regime_switch_phase_diagnostic(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """WHY, structurally: per-movement-phase AIF-vs-fair loss breakdown on the one
    regime whose generator has a named 3-segment movement-mode schedule, showing WHERE
    within the trajectory (not just pooled) the fair baseline's advantage sits."""

    rows = summary.get("segments") or []
    fig, ax = plt.subplots(figsize=(9.4, 6.0))
    if not isinstance(rows, list) or not rows:
        ax.text(
            0.5,
            0.5,
            "regime-switch phase diagnostic unavailable",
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

    # Fixed generator order (commute -> explore -> return_stabilization), not sorted by
    # magnitude: the x-axis is the trajectory's own phase sequence, so a reader can see
    # WHERE in time the pattern sits, not just rank segments by effect size.
    order = {"commute": 0, "explore": 1, "return_stabilization": 2}
    ordered = sorted(rows, key=lambda r: order.get(str(r.get("segment")), 99))
    x = np.arange(len(ordered))
    advantages = [float(r.get("mean_advantage_nats", 0.0)) for r in ordered]
    ci_low = [float(r.get("clustered_ci_low", 0.0)) for r in ordered]
    ci_high = [float(r.get("clustered_ci_high", 0.0)) for r in ordered]
    colors = [
        palette.get("green", "#2e7d32")
        if adv > 0.0
        else palette.get("orange", "#d97706")
        for adv in advantages
    ]

    ax.bar(
        x,
        advantages,
        color=colors,
        edgecolor="#111111",
        linewidth=0.7,
        width=0.55,
        zorder=2,
    )
    yerr_low = [max(0.0, adv - lo) for adv, lo in zip(advantages, ci_low)]
    yerr_high = [max(0.0, hi - adv) for adv, hi in zip(advantages, ci_high)]
    ax.errorbar(
        x,
        advantages,
        yerr=[yerr_low, yerr_high],
        fmt="none",
        ecolor="#111111",
        elinewidth=1.4,
        capsize=5,
        zorder=3,
    )
    ax.axhline(0.0, color="#111111", linestyle="--", linewidth=1.0, zorder=0)

    labels = [str(r.get("segment", "?")).replace("_", "\n") for r in ordered]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=TICK_FONT_SIZE)
    # Short by design: a rotated y-axis label this long clips against the canvas edge
    # regardless of tight_layout/bbox_inches="tight" (verified empirically - neither
    # rescues it). The full "negative = AIF loses" gloss lives in the figure caption.
    ax.set_ylabel("AIF advantage vs. fair baseline (nats)")
    regime_id = str(summary.get("regime_id", "latent_regime_switch_035"))
    ax.set_title(
        f"Where within {regime_id}'s trajectory the loss to the fair baseline sits",
        loc="left",
        fontsize=PANEL_HEADING_FONT_SIZE,
    )

    y_min = min([*ci_low, 0.0])
    y_max = max([*ci_high, 0.0])
    span = (y_max - y_min) or 1.0
    # Extra headroom above zero (not just below the lowest whisker): every bar here is
    # negative, so the region above y=0 is otherwise empty - that is where both the n=
    # counts and the status box live, instead of competing for space below the whiskers
    # where a prior draft placed both and they overlapped.
    ax.set_ylim(y_min - span * 0.10, y_max + span * 0.55)
    for xi, row, lo, hi in zip(x, ordered, ci_low, ci_high):
        n_steps = int(row.get("n_steps", 0))
        # A zero-crossing whisker occupies the same vertical line as the count.
        # Nudge only that label sideways so the unresolved segment remains
        # legible without implying a different y value.
        crosses_zero = lo < 0.0 < hi
        ax.annotate(
            f"n={n_steps}",
            xy=(xi, 0.0),
            xytext=((10 if crosses_zero else 0), 8),
            textcoords="offset points",
            ha="left" if crosses_zero else "center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
            color=palette.get("gray", "#595959"),
        )

    uniform = bool(summary.get("uniform_disadvantage", False))
    ratio = summary.get("worst_to_best_magnitude_ratio")
    ratio_text = f"{float(ratio):.2f}x" if isinstance(ratio, (int, float)) else "n/a"
    status_text = (
        f"uniform disadvantage: {uniform}  |  worst-to-best magnitude ratio: {ratio_text}\n"
        f"worst: {summary.get('worst_segment', '?')}  best: {summary.get('best_segment', '?')}"
    )
    ax.text(
        0.02,
        0.97,
        status_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=ANNOTATION_FONT_SIZE,
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "edgecolor": "#888888",
            "alpha": 0.9,
        },
    )

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
