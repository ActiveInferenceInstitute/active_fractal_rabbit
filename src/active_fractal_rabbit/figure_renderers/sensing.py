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
    off = summary.get("speed_slice_off_diagonal_mass") or []
    bins = list(range(len(off)))
    axes[0].bar(bins, off, color=palette["blue"])
    if not off:
        axes[0].text(
            0.5,
            0.5,
            "Unavailable",
            ha="center",
            va="center",
            transform=axes[0].transAxes,
        )
        axes[0].set_yticks([])
    axes[0].set_xticks(bins)
    axes[0].set_xlabel("speed category")
    axes[0].set_ylabel("mean off-diagonal column mass")
    axes[0].set_title(
        "Move propensity by speed", loc="left", fontsize=SMALL_LABEL_FONT_SIZE
    )

    for ax, key, title in (
        (axes[1], "gap_filling", "Masked reports"),
        (axes[2], "location_blind_limit", "Initial location only"),
    ):
        lane = summary.get(key, {})
        values = [
            lane.get(f"{model}_skill_vs_persistence") for model in ("flat", "scrp")
        ]
        ax.set_title(title, loc="left", fontsize=SMALL_LABEL_FONT_SIZE)
        if not all(isinstance(x, int | float) and np.isfinite(x) for x in values):
            ax.text(
                0.5,
                0.5,
                "Unavailable",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        bars = ax.bar([0, 1], values, color=[palette["green"], palette["purple"]])
        ax.axhline(0.0, color=palette["gray"], linewidth=1.0)
        ax.set_xticks([0, 1], ["Flat", "By speed"], fontsize=TICK_FONT_SIZE)
        ax.set_xlabel("Transition")
        ax.set_ylabel("Brier skill vs persistence")
        span = max(max(values) - min(values), max(map(abs, values)), 0.01)
        ax.set_ylim(min(0, *values) - 0.25 * span, max(0, *values) + 0.25 * span)
        ax.bar_label(bars, fmt="%+.3f", padding=4, fontsize=SMALL_LABEL_FONT_SIZE)

    fig.suptitle(
        "Cell recovery from synthetic reports. Positive skill favors the filter.",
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
    """Compare predictive surprise and rare-stream novelty on labelled reports."""

    fig, ax = plt.subplots(figsize=(9.4, 5.3), constrained_layout=True)
    if not summary:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Routine-break results unavailable", ha="center")
        fig.savefig(path)
        plt.close(fig)
        return
    labels = [
        "Surprise\nRare cell",
        "Surprise\nRandom cell",
        "Novelty\nRare cell",
    ]
    values = [
        float(summary["vfe_auc_rare"]),
        float(summary["vfe_auc_random"]),
        float(summary["novelty_auc"]),
    ]
    colors = [palette["purple"], palette["blue"], palette["gray"]]
    ax.bar(range(3), values, color=colors)
    for i, v in enumerate(values):
        ax.text(
            i,
            v + 0.02,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=SMALL_LABEL_FONT_SIZE,
        )
    ax.axhline(
        0.5, color=palette["gray"], linestyle="--", linewidth=1.0, label="chance"
    )
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=TICK_FONT_SIZE)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("ROC AUC")
    fig.suptitle(
        f"Routine breaks on {summary.get('source_label', 'synthetic reports')}"
        f"   ·   {int(summary['n_scored']):,} scored"
    )
    support = summary.get("replacement_support")
    if support:
        counts = [
            f"{label} {support[key]['n_unvisited']}/{support[key]['n_labelled']}"
            for key, label in (("rare", "Rare"), ("random", "Random"))
        ]
        ax.set_title(
            "Targets absent from clean reports    " + "   ·   ".join(counts),
            loc="left",
            fontsize=SMALL_LABEL_FONT_SIZE,
        )
    ax.legend(loc="upper right", fontsize=LEGEND_FONT_SIZE)
    fig.savefig(path)
    plt.close(fig)


def _recoverability_frontier(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """What each modality subset recovers: point recovery + occupancy structure."""

    rows = summary.get("frontier") or []
    labels = {
        "all": "All channels",
        "no_location": "No location",
        "metadata_time_burst": "Time + burst",
        "speed_only": "Speed",
        "time_only": "Time",
        "burst_only": "Burst",
    }
    names = [labels.get(r["modalities"], r["modalities"]) for r in rows]
    mass = [float(r["mean_mass_on_true_cell"]) for r in rows]
    occ_tv = [float(r["occupancy_tv"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), constrained_layout=True)
    pos = np.arange(len(names))
    axes[0].bar(pos, mass, color=palette["green"])
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=TICK_FONT_SIZE)
    axes[0].set_ylabel("mean mass on true cell")
    axes[0].set_title("Point recovery (higher is better)")
    axes[1].bar(pos, occ_tv, color=palette["orange"])
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels(names, rotation=30, ha="right", fontsize=TICK_FONT_SIZE)
    axes[1].set_ylabel("Total variation distance")
    axes[1].set_title("Occupancy error (lower is better)")
    for axis, values in zip(axes, (mass, occ_tv), strict=True):
        if values:
            axis.set_ylim(0, max(max(values), 0.01) * 1.18)
            axis.bar_label(
                axis.containers[0],
                fmt="%.3f",
                padding=3,
                fontsize=SMALL_LABEL_FONT_SIZE,
            )
    source = str(summary.get("source", ""))
    lane = "fixture" if source.startswith("fixture:") else "supplied reports"
    fig.suptitle(f"Synthetic recovery by observation channel   ·   {lane}")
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
        "speed_regime_shift": "random cell",
        "preferred_set_drift": "rare cell",
        "timing_manipulation": "time, speed\nand burst",
        "adversarial_missingness_proxy": "carry cell\nforward",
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
    ax.set_title("Clean-fit reference and online Markov scores")
    ax.legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    fig.savefig(path)
    plt.close(fig)
