"""Anticipation, active sensing, anomaly tests and recovery frontiers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..figure_style import LEGEND_FONT_SIZE, SMALL_LABEL_FONT_SIZE, TICK_FONT_SIZE


def _anticipatory(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """Speed-slice move propensity + gap-filling skill vs persistence."""

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.8, 4.6),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.2, 1.0, 1.0]},
    )
    off = summary.get("speed_slice_off_diagonal_mass") or [0, 0, 0, 0]
    bins = list(range(len(off)))
    axes[0].bar(bins, off, color=palette["blue"])
    axes[0].set_xticks(bins)
    axes[0].set_xlabel("speed category")
    axes[0].set_ylabel("mean off-diagonal column mass")
    # Shortened, left-anchored, smaller title so it no longer overprints this
    # panel's own y-label or bleeds into the middle panel's y-label (F6-8).
    axes[0].set_title(
        "Move propensity per speed slice", loc="left", fontsize=SMALL_LABEL_FONT_SIZE
    )

    gap = summary.get("gap_filling", {})
    blind = summary.get("location_blind_limit", {})
    gap_labels = ["flat", "speed-clamp"]
    gap_values = [
        float(gap.get("flat_skill_vs_persistence", 0.0)),
        float(gap.get("scrp_skill_vs_persistence", 0.0)),
    ]
    blind_labels = ["flat", "speed-clamp"]
    blind_values = [
        float(blind.get("flat_skill_vs_persistence", 0.0)),
        float(blind.get("scrp_skill_vs_persistence", 0.0)),
    ]
    gap_colors = [palette["green"], palette["purple"]]
    axes[1].bar(range(len(gap_values)), gap_values, color=gap_colors)
    axes[1].axhline(0.0, color=palette["gray"], linewidth=1.0)
    axes[1].set_xticks(range(len(gap_values)))
    axes[1].set_xticklabels(gap_labels, fontsize=TICK_FONT_SIZE)
    gap_span = max(0.06, max(abs(value) for value in gap_values) * 1.55)
    axes[1].set_ylim(-gap_span, gap_span)
    axes[1].set_ylabel("gap-filling skill vs persistence")
    axes[1].set_title("Gap-filling skill", loc="left", fontsize=SMALL_LABEL_FONT_SIZE)
    for idx, value in enumerate(gap_values):
        axes[1].text(
            idx,
            value + (0.006 if value >= 0 else -0.006),
            f"{value:+.3f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
        )
    axes[2].bar(
        range(len(blind_values)),
        blind_values,
        color=[palette["gray"], palette["orange"]],
    )
    axes[2].axhline(0.0, color=palette["gray"], linewidth=1.0)
    axes[2].set_xticks(range(len(blind_values)))
    axes[2].set_xticklabels(blind_labels, fontsize=TICK_FONT_SIZE)
    axes[2].set_ylabel("blind-lane skill vs persistence")
    axes[2].set_title(
        "Location-blind limit", loc="left", fontsize=SMALL_LABEL_FONT_SIZE
    )
    blind_low = min(blind_values + [0.0])
    axes[2].set_ylim(blind_low * 1.12 if blind_low < 0 else -1.0, 2.0)

    fig.suptitle(
        "Anticipatory recovery (synthetic software measurements)",
        fontsize=SMALL_LABEL_FONT_SIZE,
    )
    fig.savefig(path)
    plt.close(fig)


def _efe_decomposition(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """EFE epistemic share vs preference strength + the honest active-sensing null."""

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), constrained_layout=True)
    sweep = summary.get("epistemic_share_sweep") or []
    xs = [float(s["preference_strength"]) for s in sweep]
    ys = [float(s["mean_epistemic_share"]) for s in sweep]
    axes[0].plot(xs, ys, marker="o", color=palette["purple"])
    axes[0].set_ylim(0.0, 1.05)
    if xs and ys:
        for x_val, y_val, ha in ((xs[0], ys[0], "left"), (xs[-1], ys[-1], "right")):
            axes[0].annotate(
                f"{y_val:.2f} at C={x_val:g}",
                xy=(x_val, y_val),
                xytext=(8 if ha == "left" else -8, -14),
                textcoords="offset points",
                ha=ha,
                va="top",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="#333333",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.78,
                    "pad": 1.5,
                },
            )
        axes[0].text(
            0.04,
            0.12,
            "epistemic term still dominates\nat the sharpest preference tested",
            transform=axes[0].transAxes,
            ha="left",
            va="bottom",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color="#333333",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.74, "pad": 2.0},
        )
    axes[0].set_xlabel("preference strength (C)")
    axes[0].set_ylabel("mean epistemic share")
    axes[0].set_title("Epistemic share under uniform C", loc="left")

    # Active-sensing margin (info-gain-led minus random mean) per budget, per lane.
    lanes = summary.get("lanes") or []
    width = 0.35
    plotted_margins: list[float] = []
    for li, lane in enumerate(lanes[:2]):
        budgets = lane.get("budgets", [])
        fracs = [float(b["fix_fraction"]) for b in budgets]
        margins = [float(b["margin_vs_random_mean"]) for b in budgets]
        plotted_margins.extend(margins)
        positions = np.arange(len(fracs)) + (li - 0.5) * width
        color = (
            palette["green"]
            if "external" in str(lane.get("label", ""))
            else palette["orange"]
        )
        axes[1].bar(
            positions,
            margins,
            width=width,
            color=color,
            label=str(lane.get("label", ""))
            .replace("fixture", "fixture lane (synthetic)")
            .replace("external:fractalrabbit", "external"),
        )
    axes[1].axhline(0.0, color=palette["gray"], linewidth=1.0)
    if plotted_margins:
        positive_count = sum(1 for margin in plotted_margins if margin > 0.0)
        budget_count = len(plotted_margins)
        verdict = (
            f"info-gain-led sensing beats random in 0/{budget_count} budgets\nhonest null"
            if positive_count == 0
            else f"info-gain-led sensing beats random in {positive_count}/{budget_count} budgets"
        )
        axes[1].annotate(
            verdict,
            # Top-left, not bottom-left: bars for an honest-null verdict
            # scatter near y=0 across the whole x-range (including the first,
            # x=0, budget), so a y=0.10-axes-fraction anchor sat directly on
            # top of the first bar. The margins never approach the axes top,
            # which stays clear.
            xy=(0.03, 0.93),
            xycoords="axes fraction",
            ha="left",
            va="top",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            color="#333333",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 2.0},
        )
    if lanes:
        axes[1].set_xticks(np.arange(len([b for b in lanes[0].get("budgets", [])])))
        axes[1].set_xticklabels(
            [f"{float(b['fix_fraction']):.1f}" for b in lanes[0].get("budgets", [])]
        )
    axes[1].set_xlabel("sensing budget (fix fraction)")
    axes[1].set_ylabel("Brier margin vs random")
    axes[1].set_title("Active-sensing null", loc="left")
    legend_handles, legend_labels = axes[1].get_legend_handles_labels()
    if legend_handles:
        axes[1].legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=2,
            fontsize=LEGEND_FONT_SIZE,
            framealpha=0.9,
        )

    fig.suptitle("Expected-free-energy decomposition (synthetic software measurements)")
    fig.savefig(path)
    plt.close(fig)


def _anomaly_detection(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """Surprise-based routine-break detection AUC across anomaly strengths vs novelty."""

    fig, ax = plt.subplots(figsize=(7.8, 4.8), constrained_layout=True)
    labels = ["VFE\n(rare break)", "VFE\n(random break)", "novelty\nbaseline"]
    values = [
        float(summary.get("vfe_auc_rare", 0.0)),
        float(summary.get("vfe_auc_random", 0.0)),
        float(summary.get("novelty_auc", 0.0)),
    ]
    colors = [palette["purple"], palette["blue"], palette["gray"]]
    ax.bar(range(3), values, color=colors)
    for i, v in enumerate(values):
        ax.text(
            i,
            v + 0.02,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=SMALL_LABEL_FONT_SIZE,
        )
    ax.axhline(
        0.5, color=palette["gray"], linestyle="--", linewidth=1.0, label="chance"
    )
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=TICK_FONT_SIZE)
    ax.set_ylim(0.0, 1.32)
    ax.set_ylabel("detection AUC")
    ax.set_title("Surprise (VFE) detects routine-breaks above novelty")
    ax.annotate(
        f"n_scored={int(summary.get('n_scored', 0))}, "
        f"injected anomalies={int(summary.get('n_anomalies', 0))}",
        xy=(0.03, 0.99),
        xycoords="axes fraction",
        ha="left",
        va="top",
        fontsize=SMALL_LABEL_FONT_SIZE,
        color="#333333",
    )
    ax.legend(loc="lower right", fontsize=LEGEND_FONT_SIZE)
    fig.savefig(path)
    plt.close(fig)


def _recoverability_frontier(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """What each modality subset recovers: point recovery + occupancy structure."""

    rows = summary.get("frontier") or []
    names = [str(r["modalities"]) for r in rows]
    mass = [float(r["mean_mass_on_true_cell"]) for r in rows]
    occ_tv = [float(r["occupancy_tv"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), constrained_layout=True)
    pos = np.arange(len(names))
    axes[0].bar(pos, mass, color=palette["green"])
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=TICK_FONT_SIZE)
    axes[0].set_ylabel("mean mass on true cell")
    axes[0].set_title("Point recovery per modality set")
    axes[1].bar(pos, occ_tv, color=palette["orange"])
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels(names, rotation=30, ha="right", fontsize=TICK_FONT_SIZE)
    axes[1].set_ylabel("occupancy TV (lower better)")
    axes[1].set_title("Structure recovery per modality set")
    fig.suptitle(
        "Recoverability / minimization frontier (synthetic; oversight-positive)"
    )
    fig.savefig(path)
    plt.close(fig)


def _return_structure(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    labels = [
        "move-step\nentropy gain",
        "persistence\nheadroom",
        "return skill\nvs persistence",
    ]
    values = [
        float(summary.get("move_step_entropy_reduction", 0.0)),
        float(summary.get("persistence_headroom", 0.0)),
        float(summary.get("return_skill_vs_persistence", 0.0)),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.bar(
        range(len(values)),
        values,
        color=[palette["blue"], palette["orange"], palette["green"]],
    )
    ax.axhline(0.0, color=palette["gray"], linewidth=1.0)
    ax.axhline(
        0.1,
        color=palette["gray"],
        linestyle="--",
        linewidth=0.9,
        label="entropy kill-gate",
    )
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, fontsize=TICK_FONT_SIZE)
    ax.set_ylabel("nats or skill")
    ax.set_title(
        f"Return-structured prior gate: {summary.get('verdict', 'unavailable')}"
    )
    ax.legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _efe_location_frontier(summary: dict[str, object], path: Path) -> None:
    from ..efe_location_frontier import render_frontier_figure

    render_frontier_figure(summary, path)


def _linkage_risk_frontier(summary: dict[str, object], path: Path) -> None:
    from ..linkage_risk_frontier import render_linkage_risk_figure

    render_linkage_risk_figure(summary, path)


def _poisoning_robustness(summary: dict[str, object], path: Path) -> None:
    from ..poisoning_robustness import render_poisoning_figure

    render_poisoning_figure(summary, path)


def _hardened_anomaly_detection(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    label_by_key = {
        "speed_regime_shift": "speed\nshift",
        "preferred_set_drift": "preferred\ndrift",
        "timing_manipulation": "timing\nmanipulation",
        "adversarial_missingness_proxy": "adversarial\nmissingness",
    }
    ordered_keys = [
        key
        for key in label_by_key
        if isinstance(summary.get(key), dict)
        and "vfe_auc" in summary[key]
        and "markov_auc" in summary[key]
    ]
    ordered_keys.extend(
        sorted(
            key
            for key, value in summary.items()
            if key not in label_by_key
            and isinstance(value, dict)
            and "vfe_auc" in value
            and "markov_auc" in value
        )
    )
    labels = [label_by_key.get(key, key.replace("_", "\n")) for key in ordered_keys]
    vfe = [float(summary.get(key, {}).get("vfe_auc", 0.0)) for key in ordered_keys]
    markov = [
        float(summary.get(key, {}).get("markov_auc", 0.0)) for key in ordered_keys
    ]
    pos = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.8, 4.6), constrained_layout=True)
    ax.bar(
        pos - width / 2, vfe, width=width, color=palette["purple"], label="VFE surprise"
    )
    ax.bar(
        pos + width / 2,
        markov,
        width=width,
        color=palette["gray"],
        label="Markov surprise",
    )
    ax.axhline(0.5, color=palette["gray"], linestyle="--", linewidth=0.9)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("ROC AUC")
    ax.set_title("Hardened anomaly probes")
    ax.legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    fig.savefig(path)
    plt.close(fig)
