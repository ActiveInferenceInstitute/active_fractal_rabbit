"""Latent state recovery, sparsity and calibration."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..figure_style import LEGEND_FONT_SIZE, SMALL_LABEL_FONT_SIZE, TICK_FONT_SIZE


def _state_recovery(
    ground_truth: list[dict[str, str]], path: Path, palette: dict[str, str]
) -> None:
    if not ground_truth:
        raise ValueError(
            "state_recovery figure requires ground_truth.csv; rerun the pipeline before generating figures"
        )
    t = np.array([int(row["t"]) for row in ground_truth])
    ref_mass = np.array([float(row["reference_mass_on_true"]) for row in ground_truth])
    ref_top1 = np.array([float(row["reference_top1"]) for row in ground_truth])
    has_pymdp = "pymdp_mass_on_true" in ground_truth[0]

    # Taller figure + smaller left-anchored panel titles: at 5.8in the
    # centred suptitle, the long panel title, and the rotated y-label
    # overprinted each other in the top-left corner.
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9.2, 6.8),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.5, 1]},
    )
    axes[0].plot(
        t, ref_mass, color=palette["blue"], marker="o", label="reference filter"
    )
    if has_pymdp:
        pym_mass = np.array([float(row["pymdp_mass_on_true"]) for row in ground_truth])
        axes[0].plot(
            t,
            pym_mass,
            color=palette["orange"],
            marker="s",
            alpha=0.8,
            label="pymdp agent",
        )
    axes[0].set_ylabel("mass on true cell")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_title(
        "Ground-truth state recovery (true cell from reported coordinates)",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
    )
    axes[0].legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    correct = ref_top1 > 0.5
    axes[1].scatter(
        t[correct],
        ref_top1[correct],
        color=palette["green"],
        s=28,
        label="top-1 correct",
    )
    if (~correct).any():
        axes[1].scatter(
            t[~correct],
            ref_top1[~correct],
            color=palette["orange"],
            s=36,
            marker="x",
            label="top-1 wrong",
        )
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["wrong", "correct"])
    axes[1].set_xlabel("waypoint index")
    axes[1].set_title(
        f"Reference top-1 accuracy = {np.mean(ref_top1):.3f}",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
    )
    axes[1].legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    fig.suptitle("Latent-cell recovery against simulator ground truth")
    fig.savefig(path)
    plt.close(fig)


def _sparsity_recovery(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    levels = summary.get("levels")
    if not levels or not isinstance(levels, list):
        raise ValueError(
            "sparsity_recovery figure requires output/runs/sparsity_analysis.json; "
            "run scripts/08_run_sparsity_analysis.py before generating figures"
        )
    ordered = sorted(levels, key=lambda item: float(item["mean_reports_per_traveller"]))
    x = [float(item["mean_reports_per_traveller"]) for item in ordered]
    fig, axes = plt.subplots(
        2, 1, figsize=(9.4, 6.2), sharex=True, constrained_layout=True
    )
    axes[0].plot(
        x,
        [float(item["full_mean_mass_on_true_cell"]) for item in ordered],
        color=palette["blue"],
        marker="o",
        label="full model (location observed)",
    )
    # Subsample-resampling robustness band around the deep-latent reference curve
    # (min-max across independent subsamples at each fraction, clipped to [0,1]).
    # A robustness spread over this one fixture, NOT an inferential CI; it
    # collapses to a point at the densest level by construction.
    if all("latent_mean_mass_subsample_min" in item for item in ordered):
        band_lo = np.clip(
            [float(item["latent_mean_mass_subsample_min"]) for item in ordered],
            0.0,
            1.0,
        )
        band_hi = np.clip(
            [float(item["latent_mean_mass_subsample_max"]) for item in ordered],
            0.0,
            1.0,
        )
        n_seeds = int(ordered[0].get("n_subsample_seeds", 0))
        axes[0].fill_between(
            x,
            band_lo,
            band_hi,
            color=palette["orange"],
            alpha=0.20,
            zorder=1,
            label=f"deep-latent subsample range ({n_seeds} resamples, not a CI)",
        )
    axes[0].plot(
        x,
        [float(item["latent_mean_mass_on_true_cell"]) for item in ordered],
        color=palette["orange"],
        marker="s",
        label="deep-latent reference filter",
    )
    axes[0].plot(
        x,
        [float(item["pymdp_latent_mean_mass_on_true_cell"]) for item in ordered],
        color=palette["purple"],
        marker="^",
        linestyle="--",
        # The pymdp deep-latent recovery reuses the matched reference posterior
        # after the sentinel agreement check, so this curve is identical to the
        # reference filter by construction (it overplots it). Say so in the label
        # so the overlap reads as a validation overlay, not an independent
        # closed-loop recovery curve.
        label="deep-latent pymdp agent (matched to reference by construction)",
    )
    axes[0].set_ylabel("mass on true cell")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("Ground-truth recovery vs report sparsity")
    axes[0].grid(True, linewidth=0.4, alpha=0.3)
    axes[0].legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    axes[1].plot(
        x,
        [float(item["latent_mean_posterior_entropy"]) for item in ordered],
        color=palette["green"],
        marker="o",
        label="deep-latent posterior entropy (nats)",
    )
    axes[1].plot(
        x,
        [float(item["pymdp_latent_mean_vfe"]) for item in ordered],
        color=palette["gray"],
        marker="s",
        linestyle="--",
        label="pymdp mean VFE (nats)",
    )
    axes[1].set_xlabel("mean reports per traveller")
    axes[1].set_ylabel("nats")
    axes[1].set_title("Uncertainty diagnostics across sparsity levels")
    axes[1].grid(True, linewidth=0.4, alpha=0.3)
    axes[1].legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    fig.suptitle("Sparsity analysis: latent-state inference under sporadic observation")
    fig.savefig(path)
    plt.close(fig)


def _calibration(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    lanes = summary.get("lanes")
    if not lanes or not isinstance(lanes, list):
        raise ValueError(
            "calibration figure requires calibration.json in the run directory; "
            "rerun the pipeline before generating figures"
        )
    floors = summary.get("floors", {})
    lane_colors = {"reference": palette["blue"], "pymdp": palette["orange"]}
    lane_markers = {"reference": "o", "pymdp": "s"}

    fig = plt.figure(figsize=(10.8, 8.8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.02])
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    ]

    # Panel A: reliability diagram (top-1 confidence vs empirical accuracy per bin).
    axes[0].plot(
        [0, 1],
        [0, 1],
        color=palette["gray"],
        linestyle="--",
        linewidth=0.9,
        label="perfect calibration",
    )
    for lane_index, lane in enumerate(lanes):
        prefix = str(lane["prefix"])
        bins = [b for b in lane["calibration_bins"] if float(b["count"]) > 0]
        confidences = [float(b["mean_confidence"]) for b in bins]
        accuracies = [float(b["accuracy"]) for b in bins]
        counts = [float(b["count"]) for b in bins]
        sizes = [22 + 100 * c / max(counts) for c in counts]
        ece = float(lane["calibration"]["ece"])
        axes[0].scatter(
            confidences,
            accuracies,
            s=sizes,
            facecolors="none",
            edgecolors=lane_colors.get(prefix, palette["purple"]),
            linewidths=1.8,
            marker=lane_markers.get(prefix, "^"),
            alpha=0.95,
            label=f"{prefix} (ECE {ece:.3f})",
        )
        axes[0].plot(
            confidences,
            accuracies,
            color=lane_colors.get(prefix, palette["purple"]),
            linewidth=0.8,
            alpha=0.5,
        )
        for confidence, accuracy, count in zip(confidences, accuracies, counts):
            axes[0].annotate(
                f"n={int(count):,}",
                xy=(confidence, accuracy),
                # 14pt of y-separation between lanes was not enough when two
                # lanes' bins land at nearly the same (confidence, accuracy) -
                # the labels rendered doubled/ghosted on top of each other.
                # 26pt plus a horizontal nudge per lane keeps them legibly
                # apart even when their anchor points coincide.
                xytext=(6 + 34 * lane_index, 4 + 26 * lane_index),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="#333333",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.92,
                    "pad": 1.2,
                },
            )
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_xlabel("mean top-1 confidence (bin)")
    axes[0].set_ylabel("empirical top-1 accuracy (bin)")
    axes[0].set_title(
        "Reliability diagram\n(marker size = bin count)",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
    )
    # framealpha=1.0 (not 0.86): the "perfect calibration" diagonal runs into
    # the bottom-right corner where this legend sits, and a translucent frame
    # let the line read as visually crossing through the legend text.
    axes[0].legend(loc="lower right", fontsize=LEGEND_FONT_SIZE, framealpha=1.0)

    # Panel B: per-modality marginal loss decomposition vs joint loss and chance floor.
    first = lanes[0]
    modality_names = list(first["per_modality_losses"].keys())
    width = 0.8 / max(len(lanes), 1)
    positions = np.arange(len(modality_names))
    bar_tops: list[float] = []
    line_values: list[float] = []
    for offset, lane in enumerate(lanes):
        prefix = str(lane["prefix"])
        values = [float(lane["per_modality_losses"][name]) for name in modality_names]
        bar_tops.extend(values)
        axes[1].bar(
            positions + offset * width,
            values,
            width=width,
            color=lane_colors.get(prefix, palette["purple"]),
            alpha=0.85,
            label=f"{prefix} marginal",
        )
        joint_loss = float(lane["mean_joint_loss"])
        line_values.append(joint_loss)
        axes[1].axhline(
            joint_loss,
            color=lane_colors.get(prefix, palette["purple"]),
            linestyle="-",
            linewidth=1.1,
            alpha=0.7,
        )
    if "chance_floor_joint_loss" in floors:
        chance_floor = float(floors["chance_floor_joint_loss"])
        line_values.append(chance_floor)
        axes[1].axhline(
            chance_floor,
            color=palette["gray"],
            linestyle=":",
            linewidth=1.2,
            label="uniform-chance joint loss",
        )
    axes[1].set_xticks(positions + width * (len(lanes) - 1) / 2)
    axes[1].set_xticklabels(
        [name.replace("_", "\n") for name in modality_names], fontsize=TICK_FONT_SIZE
    )
    axes[1].set_ylabel("mean predictive loss (nats)")
    axes[1].set_title(
        "Per-modality loss decomposition\n(solid line = lane joint loss)",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
    )
    # Anchored above the axes (bbox_to_anchor y=1.02) previously: on this
    # fixture the joint-loss/chance-floor axhlines sit close enough to the
    # panel top that the legend box (which hangs DOWN from an "upper center"
    # anchor) dipped into the axes and crossed those lines. Instead, place
    # the legend in the gap between the tallest bar and the lowest reference
    # line - computed from the actual plotted values, not a hardcoded
    # position, since that gap's location depends on the run's own numbers.
    if bar_tops and line_values:
        gap_y = (max(bar_tops) + min(line_values)) / 2.0
        axes[1].legend(
            loc="center",
            bbox_to_anchor=(0.5, gap_y),
            bbox_transform=axes[1].get_yaxis_transform(),
            ncol=1,
            fontsize=LEGEND_FONT_SIZE,
            framealpha=1.0,
        )
    else:
        axes[1].legend(loc="best", ncol=1, fontsize=LEGEND_FONT_SIZE, framealpha=1.0)

    # Panel C: recovery Brier skill against three increasingly strict nulls —
    # uniform < base-rate < persistence — alongside joint-loss skill. The
    # persistence bar is the honest one for autocorrelated mobility: it strips
    # both the weak uniform floor and the order-ignoring base rate.
    labels = []
    joint_skills = []
    brier_skills = []
    base_rate_skills = []
    persistence_skills = []
    for lane in lanes:
        labels.append(str(lane["prefix"]))
        joint_skills.append(float(lane["skill_score"]))
        brier_skills.append(float(lane["brier_skill_score"]))
        base_rate_skills.append(
            float(lane.get("brier_skill_vs_base_rate", float("nan")))
        )
        persistence_skills.append(
            float(lane.get("brier_skill_vs_persistence", float("nan")))
        )
    bar_positions = np.arange(len(labels))
    joint_bars = axes[2].bar(
        bar_positions - 0.3,
        joint_skills,
        width=0.2,
        color=palette["green"],
        label="joint-loss skill (vs uniform)",
    )
    axes[2].bar(
        bar_positions - 0.1,
        brier_skills,
        width=0.2,
        color=palette["purple"],
        label="recovery skill (vs uniform)",
    )
    axes[2].bar(
        bar_positions + 0.1,
        base_rate_skills,
        width=0.2,
        color=palette["orange"],
        label="recovery skill (vs base rate)",
    )
    axes[2].bar(
        bar_positions + 0.3,
        persistence_skills,
        width=0.2,
        color=palette["blue"],
        label="recovery skill (vs persistence)",
    )
    axes[2].axhline(0.0, color=palette["gray"], linewidth=1.0)
    for bar, value in zip(joint_bars, joint_skills):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.025 if value >= 0 else -0.025),
            f"{value:.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            color="#222222",
        )
    axes[2].set_xticks(bar_positions)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylim(-0.35, 1.05)
    axes[2].set_ylabel("skill")
    axes[2].set_title(
        "Skill vs uniform, base-rate & persistence nulls",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
    )
    axes[2].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        fontsize=LEGEND_FONT_SIZE,
        framealpha=0.9,
    )

    fig.suptitle(
        "Calibration and objective decomposition (synthetic software measurements)",
        x=0.02,
        ha="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)
