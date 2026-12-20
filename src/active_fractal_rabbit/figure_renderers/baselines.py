"""Partial observability, sequence baselines and matched inference comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..figure_style import (
    ANNOTATION_FONT_SIZE,
    CANVAS_TITLE_FONT_SIZE,
    DIVERGING_CMAP,
    LEGEND_FONT_SIZE,
    PANEL_HEADING_FONT_SIZE,
    SMALL_LABEL_FONT_SIZE,
    TICK_FONT_SIZE,
)
from .common import _direct_line_label


def _partial_observability(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = summary.get("rows") or []
    fig, axis = plt.subplots(figsize=(10.4, 5.4), constrained_layout=True)
    if rows:
        eps = np.array([float(r["eps"]) for r in rows])
        adv_hard = np.array([float(r["aif_advantage_over_hard_nats"]) for r in rows])
        adv_min = np.array([float(r["aif_advantage_over_hard_min"]) for r in rows])
        adv_max = np.array([float(r["aif_advantage_over_hard_max"]) for r in rows])
        adv_obs = np.array([float(r["aif_advantage_over_observed_nats"]) for r in rows])
        n_real = int(rows[0].get("n_realizations", 0))
        axis.axhline(0.0, color=palette["gray"], linewidth=1.0, zorder=1)
        # Full min-max envelope across the resamplings: every eps>0 sits entirely above zero,
        # so the advantage is not a mean artefact — the worst single resampling is still positive.
        axis.fill_between(
            eps,
            adv_min,
            adv_max,
            color=palette["blue"],
            alpha=0.18,
            zorder=1,
            label=f"hard MAP range ({n_real} resamplings)",
        )
        axis.plot(
            eps,
            adv_obs,
            marker="s",
            color=palette["orange"],
            linewidth=1.6,
            label="raw noisy observation",
        )
        axis.plot(
            eps,
            adv_hard,
            marker="o",
            color=palette["blue"],
            linewidth=2.2,
            label="hard MAP mean",
        )
        _direct_line_label(
            axis,
            float(eps[-1]),
            float(adv_hard[-1]),
            "soft belief vs hard MAP",
            palette["blue"],
        )
        _direct_line_label(
            axis,
            float(eps[-1]),
            float(adv_obs[-1]),
            "soft belief vs raw obs.",
            palette["orange"],
        )
        # Overlay the independent-replication design (different N and draw count)
        # so the smaller, more-powered replicated advantage is visible alongside
        # the single-fixture curve and not read as the same experiment.
        cross_rows = summary.get("cross_realization_rows")
        if isinstance(cross_rows, list) and cross_rows:
            c_eps = np.array([float(r["eps"]) for r in cross_rows])
            c_mean = np.array([float(r["mean_advantage_nats"]) for r in cross_rows])
            c_lo = np.array([float(r["between_draw_min_nats"]) for r in cross_rows])
            c_hi = np.array([float(r["between_draw_max_nats"]) for r in cross_rows])
            c_draws = int(summary.get("cross_realization_n_draws", 0))
            c_n = int(summary.get("cross_realization_n_travellers", 0))
            axis.errorbar(
                c_eps,
                c_mean,
                yerr=[c_mean - c_lo, c_hi - c_mean],
                fmt="o",
                markerfacecolor="none",
                color=palette["green"],
                linewidth=1.4,
                capsize=3,
                zorder=2,
            )
            _direct_line_label(
                axis,
                float(c_eps[-1]),
                float(c_mean[-1]),
                f"replicated mean ({c_draws} indep. draws, {c_n} travellers)",
                palette["green"],
            )
        slope = float(summary.get("noise_slope_nats_per_eps", 0.0))
        trend_r2 = float(summary.get("noise_trend_r2", 0.0))
        axis.annotate(
            f"trend: {slope:.2f} nats/$\\epsilon$  ($R^2$={trend_r2:.2f})",
            # Anchored in DATA coords near x=0.02, y=0.42: clear of the y=0
            # baseline and the eps=0 origin-convergence zone (all series meet
            # at (0,0)), clear of the diagonal arrow from the "eps=0:
            # advantage=0" annotation (which runs from (0,0) to (0.11,0.72),
            # i.e. y~0.2 at this x - well below y=0.42), clear of the legend
            # (upper ~20% of the axis), and clear of the "worst of N
            # resamplings" textbox anchored at (0.225, 0.02).
            xy=(0.02, 0.42),
            xycoords="data",
            ha="left",
            va="center",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color=palette["blue"],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 2.5},
        )
        if bool(summary.get("zero_advantage_when_clean")) and np.isclose(
            float(adv_hard[0]), 0.0
        ):
            # Anchored in data coords, well above the rising eps=0.1 markers
            # (orange/blue/green all sit below y=0.35 there) and clear of the
            # legend box (which occupies the upper-left corner up to
            # roughly x=0.13). The previous offset-points placement put the
            # textbox directly on top of the eps=0.1 raw-observation,
            # hard-MAP, and replicated-mean markers, ghosting them under the
            # translucent bbox and letting the trend lines cut through the text.
            axis.annotate(
                "eps=0: advantage = 0\nsoft belief = hard MAP",
                xy=(float(eps[0]), float(adv_hard[0])),
                xytext=(0.11, 0.72),
                textcoords="data",
                arrowprops={"arrowstyle": "->", "color": palette["gray"], "lw": 0.9},
                ha="left",
                va="bottom",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="#333333",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.84,
                    "pad": 2.0,
                },
            )
        if adv_min.size:
            # Anchor the arrow on the interior of the "hard MAP range" band's
            # lower edge (midpoint of the last grid segment) rather than
            # exactly at eps[-1]: at eps[-1] the band's lower bound is only
            # ~0.004 nats away from the cross-draw "replicated mean" marker's
            # upper whisker cap at the same x, so an arrow landing there reads
            # as ambiguous between the two distinct statistics. The midpoint
            # still sits exactly on the rendered (piecewise-linear) band edge,
            # away from that marker's column.
            arrow_eps = (
                float(0.5 * (eps[-2] + eps[-1])) if eps.size > 1 else float(eps[-1])
            )
            arrow_adv_min = (
                float(0.5 * (adv_min[-2] + adv_min[-1]))
                if adv_min.size > 1
                else float(adv_min[-1])
            )
            # The textbox anchor sits low (y=0.02) and to the right of the
            # eps=0.2 x-column so it clears the eps=0.2 replicated-mean
            # marker's lower whisker cap (previously the box's top edge sat
            # almost directly on that cap, rendering it faint and crowded
            # against the "worst of" text).
            axis.annotate(
                f"worst of {n_real} resamplings:\n+{float(adv_min[-1]):.2f} nats",
                xy=(arrow_eps, arrow_adv_min),
                xytext=(0.225, 0.02),
                textcoords="data",
                arrowprops={"arrowstyle": "->", "color": palette["gray"], "lw": 0.9},
                ha="left",
                va="bottom",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="#333333",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.84,
                    "pad": 2.0,
                },
            )
        axis.margins(x=0.10)
        axis.set_ylim(
            min(float(adv_obs.min()), 0.0) - 0.16,
            max(float(adv_obs.max()), float(adv_max.max()), float(adv_hard.max()))
            + 0.18,
        )
        axis.set_xlabel(
            "observation-noise level $\\epsilon$\n(emission flip probability)"
        )
        axis.set_ylabel("soft-belief advantage (nats, lower loss)")
        axis.set_title(
            "Partial observability: advantage rises with emission noise",
            loc="left",
        )
        axis.legend(
            fontsize=LEGEND_FONT_SIZE, loc="upper left", framealpha=0.82, ncol=1
        )
    else:
        axis.text(
            0.5,
            0.5,
            "partial-observability sweep unavailable",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_xticks([])
        axis.set_yticks([])
    fig.savefig(path)
    plt.close(fig)


def _sequence_baselines(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = summary.get("rows") or []
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.8), sharey=True)
    if rows:
        names = [str(row["model"]) for row in rows]
        losses = np.array([float(row["mean_predictive_loss"]) for row in rows])
        skills = np.array([float(row["skill_vs_base_rate"]) for row in rows])
        best = str(summary.get("best_model", ""))
        colors = [
            palette["green"] if name == best else palette["blue"] for name in names
        ]
        pos = np.arange(len(names))
        labels = [
            name.replace("first_order", "1st-order")
            .replace("metadata", "meta")
            .replace("markov", "Markov")
            .replace("persistence", "persistence")
            .replace("base_rate", "base rate")
            .replace("_", " ")
            for name in names
        ]
        axes[0].barh(pos, losses, color=colors)
        axes[0].invert_yaxis()
        axes[0].set_yticks(pos)
        axes[0].set_yticklabels(labels, fontsize=TICK_FONT_SIZE)
        axes[0].set_xlabel("mean predictive loss (nats)")
        axes[0].set_title(
            "Prequential sequence-baseline loss",
            loc="left",
            fontsize=PANEL_HEADING_FONT_SIZE,
        )
        for y, value in zip(pos, losses, strict=True):
            axes[0].text(
                value,
                y,
                f" {value:.3f}",
                va="center",
                ha="left",
                fontsize=ANNOTATION_FONT_SIZE,
                color="#1D1D1D",
            )
        axes[1].barh(pos, skills, color=colors)
        axes[1].axvline(0.0, color=palette["gray"], linewidth=0.9)
        axes[1].set_yticks(pos)
        axes[1].set_yticklabels(labels, fontsize=TICK_FONT_SIZE)
        axes[1].set_xlabel("skill vs online base-rate")
        axes[1].set_title(
            "Next-cell skill relative to the online base rate",
            loc="left",
            fontsize=PANEL_HEADING_FONT_SIZE,
        )
        for y, value in zip(pos, skills, strict=True):
            axes[1].text(
                value,
                y,
                f" {value:.3f}",
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=ANNOTATION_FONT_SIZE,
                color="#1D1D1D",
            )
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "sequence baselines unavailable",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle(
        "Sequence and reporting-process performance gate",
        fontsize=CANVAS_TITLE_FONT_SIZE,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def _fair_inference(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """Compare matched-source predictors and the effect of joint smoothing."""
    ladder = (
        summary.get("ladder", {}) if isinstance(summary.get("ladder"), dict) else {}
    )
    losses = ladder.get("losses", {}) if isinstance(ladder.get("losses"), dict) else {}
    ci = ladder.get("ci", {}) if isinstance(ladder.get("ci"), dict) else {}
    sweep = (
        summary.get("noise_sweep", {})
        if isinstance(summary.get("noise_sweep"), dict)
        else {}
    )
    points = sweep.get("points", []) if isinstance(sweep.get("points"), list) else []

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"wspace": 0.42})
    order = [
        ("oracle", "oracle (known cell)", palette.get("gray", "#999999")),
        ("hard_handicapped", "hard argmax", palette.get("red", "#D55E00")),
        ("soft_handicapped", "soft Markov", palette.get("blue", "#0072B2")),
        ("soft_plus_return_boost", "soft + return boost", "#56B4E9"),
        ("honest_aif", "recursive AIF", palette.get("green", "#009E73")),
        ("honest_aif_plus_boost", "recursive AIF + boost", "#1B7837"),
    ]
    present = [
        (k, lab, c) for k, lab, c in order if isinstance(losses.get(k), int | float)
    ]
    if present:
        ypos = np.arange(len(present))[::-1]
        vals = np.array([float(losses[k]) for k, _, _ in present])
        lo = np.array(
            [float(ci.get(k, [losses[k], losses[k]])[0]) for k, _, _ in present]
        )
        hi = np.array(
            [float(ci.get(k, [losses[k], losses[k]])[1]) for k, _, _ in present]
        )
        axes[0].barh(
            ypos,
            vals,
            color=[c for _, _, c in present],
            edgecolor="#333333",
            linewidth=0.6,
        )
        axes[0].errorbar(
            vals,
            ypos,
            xerr=[vals - lo, hi - vals],
            fmt="none",
            ecolor="#333333",
            elinewidth=1.0,
            capsize=3,
        )
        axes[0].set_yticks(ypos)
        axes[0].set_yticklabels([lab for _, lab, _ in present], fontsize=TICK_FONT_SIZE)
        # Position every delta beyond the upper confidence limit.
        axes[0].set_xlim(0, max(hi.max() * 1.32, 1.0))
        axes[0].set_xlabel("Mean loss (nats, lower is better)")
        axes[0].set_title(
            "Loss and difference from oracle",
            loc="left",
            fontsize=SMALL_LABEL_FONT_SIZE,
        )
        if "oracle" in losses:
            oracle_loss = float(losses["oracle"])
            axes[0].axvline(
                oracle_loss,
                color=palette.get("gray", "#999999"),
                linestyle=":",
                linewidth=1.1,
            )
            for yi, value, upper, (key, _, _) in zip(
                ypos, vals, hi, present, strict=True
            ):
                if key == "oracle":
                    continue
                axes[0].annotate(
                    f"{value - oracle_loss:+.2f}",
                    xy=(upper, yi),
                    xytext=(7, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=ANNOTATION_FONT_SIZE,
                    color="#1D1D1D",
                )
    else:
        axes[0].text(
            0.5,
            0.5,
            "fair-inference ladder unavailable",
            ha="center",
            va="center",
            transform=axes[0].transAxes,
        )
        axes[0].set_xticks([])
        axes[0].set_yticks([])

    if points:
        sm = [float(p["emission_smoothing"]) for p in points]
        adv = [float(p["aif_advantage_over_soft"]) for p in points]
        axes[1].axhline(
            0.0, color=palette.get("gray", "#999999"), linewidth=1.0, linestyle="--"
        )
        axes[1].plot(
            sm, adv, marker="o", color=palette.get("green", "#009E73"), linewidth=1.8
        )
        # Only the sampled pseudocounts were evaluated. The connecting
        # segments do not establish a crossover threshold.
        if min(sm) > 0:
            axes[1].set_xscale("log")
        axes[1].set_xticks(sm, [f"{value:g}" for value in sm])
        axes[1].minorticks_off()
        axes[1].margins(x=0.13, y=0.20)
        for x, gap in zip(sm, adv, strict=True):
            interior = min(sm) < x < max(sm)
            axes[1].annotate(
                f"{gap:+.3f}",
                xy=(x, gap),
                xytext=(-4 if interior else 0, 9 if gap >= 0 else -9),
                textcoords="offset points",
                ha="right" if interior else "center",
                va="bottom" if gap >= 0 else "top",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="#1D1D1D",
            )
        axes[1].set_xlabel("Shared smoothing pseudocount")
        axes[1].set_ylabel("Loss gap (nats)")
        axes[1].set_title(
            "Soft Markov loss − recursive AIF loss",
            loc="left",
            fontsize=SMALL_LABEL_FONT_SIZE,
        )
    else:
        axes[1].text(
            0.5,
            0.5,
            "smoothing sweep unavailable",
            ha="center",
            va="center",
            transform=axes[1].transAxes,
        )
        axes[1].set_xticks([])
        axes[1].set_yticks([])

    fig.suptitle(
        "Next-cell prediction on the same observed cells",
        x=0.02,
        y=0.99,
        ha="left",
        fontsize=CANVAS_TITLE_FONT_SIZE,
    )
    fig.text(
        0.02,
        0.86,
        "The sweep varies the emission and transition pseudocounts together. Positive gaps favor recursive AIF.",
        fontsize=SMALL_LABEL_FONT_SIZE,
        color="#475467",
    )
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.17, top=0.74, wspace=0.36)
    fig.savefig(path)
    plt.close(fig)


def _fair_power_regime(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """Compare return-boosted models as sample size and joint smoothing vary."""

    from matplotlib.colors import TwoSlopeNorm

    cells = summary.get("cells", []) if isinstance(summary.get("cells"), list) else []
    counts = (
        summary.get("traveller_counts", [])
        if isinstance(summary.get("traveller_counts"), list)
        else []
    )
    smooths = (
        summary.get("smoothing_levels", [])
        if isinstance(summary.get("smoothing_levels"), list)
        else []
    )

    fig, ax = plt.subplots(figsize=(10.8, 7.8))
    if cells and counts and smooths:
        counts = sorted({int(c) for c in counts})
        smooths = sorted({float(s) for s in smooths}, reverse=True)
        lut = {(int(c["traveller_count"]), float(c["smoothing"])): c for c in cells}
        adv = np.full((len(smooths), len(counts)), np.nan)
        for i, sm in enumerate(smooths):
            for j, nt in enumerate(counts):
                cell = lut.get((nt, sm))
                if cell is not None:
                    adv[i, j] = float(cell["mean_advantage_nats"])
        lim = float(np.nanmax(np.abs(adv))) or 1e-3
        norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
        im = ax.imshow(adv, cmap=DIVERGING_CMAP, norm=norm, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Loss gap (nats)", fontsize=SMALL_LABEL_FONT_SIZE)
        for i, sm in enumerate(smooths):
            for j, nt in enumerate(counts):
                cell = lut.get((nt, sm))
                if cell is None:
                    continue
                wins = bool(cell.get("seed_robust_win"))
                ax.text(
                    j,
                    i,
                    f"{float(cell['mean_advantage_nats']):+.2f}",
                    ha="center",
                    va="center",
                    fontsize=TICK_FONT_SIZE,
                    color="white" if abs(adv[i, j]) > 0.65 * lim else "#111111",
                )
                if wins:  # ring marks a seed-robust win across generator draws
                    # A solid ring is interval-backed (the clustered CI separates
                    # from zero AND the holdout cluster count is adequate). Where
                    # ci_cluster_count_adequate is false (e.g. the 4-traveller
                    # column, 2 holdout travellers per draw), the win is only
                    # across-draw sign unanimity, not within-draw interval
                    # precision — draw it dashed to match the Discussion caveat.
                    adequate = bool(cell.get("ci_cluster_count_adequate"))
                    ax.add_patch(
                        plt.Circle(
                            (j, i),
                            0.42,
                            fill=False,
                            edgecolor="#1B7837",
                            linewidth=2.2,
                            linestyle="solid" if adequate else (0, (2, 1.5)),
                        )
                    )
        win_grid = np.array(
            [
                [bool(lut.get((nt, sm), {}).get("seed_robust_win")) for nt in counts]
                for sm in smooths
            ],
            dtype=float,
        )
        show_boundary = (
            min(win_grid.shape) > 1 and np.any(win_grid) and np.any(win_grid == 0.0)
        )
        if show_boundary:
            ax.contour(
                np.arange(len(counts)),
                np.arange(len(smooths)),
                win_grid,
                levels=[0.5],
                colors=[palette.get("gray", "#595959")],
                linewidths=2.0,
            )
        ax.set_xticks(
            range(len(counts)), [str(c) for c in counts], fontsize=TICK_FONT_SIZE
        )
        ax.set_yticks(
            range(len(smooths)), [f"{s:.2f}" for s in smooths], fontsize=TICK_FONT_SIZE
        )
        ax.set_xlabel("Travellers on a fixed cell grid")
        ax.set_ylabel("Shared smoothing pseudocount")
        ax.set_title(
            "Soft Markov loss − recursive AIF loss, both with a return boost",
            loc="left",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            pad=14,
        )
        fig.suptitle(
            "Next-cell loss across sample sizes and smoothing levels",
            x=0.02,
            y=0.99,
            ha="left",
            fontsize=CANVAS_TITLE_FONT_SIZE,
        )
        fig.text(
            0.02,
            0.91,
            "Emission and transition smoothing vary together. Positive gaps favor recursive AIF.",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color="#475467",
        )
        ring_handles = [
            Line2D(
                [0],
                [0],
                color="#1B7837",
                linewidth=2.2,
                linestyle="solid",
                label="Solid ring   Clustered interval above zero in every draw",
            ),
            Line2D(
                [0],
                [0],
                color="#1B7837",
                linewidth=2.2,
                linestyle=(0, (2, 1.5)),
                label="Dashed ring   Positive in every draw, too few clusters for precision",
            ),
        ]
        if show_boundary:
            ring_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=palette.get("gray", "#595959"),
                    linewidth=2.0,
                    label="Boundary of the ringed cells",
                )
            )
        ax.legend(
            handles=ring_handles,
            loc="upper center",
            bbox_to_anchor=(0.52, -0.18),
            fontsize=LEGEND_FONT_SIZE,
            framealpha=0.88,
            ncol=1,
        )
    else:
        ax.text(
            0.5,
            0.5,
            "power-regime map unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.subplots_adjust(left=0.14, right=0.95, bottom=0.31, top=0.80)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
