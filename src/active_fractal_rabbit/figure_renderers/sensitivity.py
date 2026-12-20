"""Sensitivity to synthetic variability, fractal controls and reporting patterns."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..figure_style import (
    ANNOTATION_FONT_SIZE,
    CANVAS_TITLE_FONT_SIZE,
    LEGEND_FONT_SIZE,
    PANEL_HEADING_FONT_SIZE,
    SEQUENTIAL_CMAP,
    SMALL_LABEL_FONT_SIZE,
    TICK_FONT_SIZE,
)


def _variance_bands(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    metrics = summary.get("metrics", {}) if isinstance(summary, dict) else {}
    names = list(metrics)[:6]
    med = [float(metrics[name].get("median", 0.0)) for name in names]
    low = [float(metrics[name].get("low", 0.0)) for name in names]
    high = [float(metrics[name].get("high", 0.0)) for name in names]
    yerr = np.array(
        [
            [median - lower for median, lower in zip(med, low, strict=True)],
            [upper - median for upper, median in zip(high, med, strict=True)],
        ]
    )
    fig, ax = plt.subplots(figsize=(9.6, 4.9), constrained_layout=True)
    if names:
        ax.bar(range(len(names)), med, yerr=yerr, color=palette["purple"], capsize=4)
        # Print each median and its [min, max] band so the exact spread is
        # readable, not just estimable from the error-bar caps.
        for i, (m, lo, hi) in enumerate(zip(med, low, high, strict=True)):
            above = m >= 0
            # Anchor negative bars' text at the zero line (the bar's near
            # end), not at the bar's far tip, so large-magnitude negative
            # medians keep the annotation inside the bar instead of pushed
            # down into the x-axis tick-label row.
            anchor_y = m if above else 0.0
            ax.annotate(
                f"{m:.2f}\n[{lo:.2f}, {hi:.2f}]",
                (i, anchor_y),
                textcoords="offset points",
                xytext=(0, 8 if above else -8),
                ha="center",
                va="bottom" if above else "top",
                fontsize=SMALL_LABEL_FONT_SIZE,
            )
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(
            [name.replace("_", "\n") for name in names],
            rotation=0,
            fontsize=TICK_FONT_SIZE,
        )
        # Give explicit top/bottom headroom sized to the data span, not the
        # autoscaled default: a large-magnitude outlier bar (e.g. a strongly
        # negative median) otherwise compresses near-zero bars' two-line
        # "{median}\n[{lo}, {hi}]" annotations up against the axes title.
        y_top = max(high) if high else 1.0
        y_bottom = min(low + [0.0]) if low else 0.0
        span = (y_top - y_bottom) or 1.0
        ax.set_ylim(y_bottom - span * 0.05, y_top + span * 0.18)
    else:
        ax.text(
            0.5,
            0.5,
            "variance bands unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    n_realizations = int(summary.get("n_realizations", 0) or 0)
    if n_realizations < 2:
        ax.text(
            0.98,
            0.94,
            f"n={n_realizations}: bands degenerate",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=ANNOTATION_FONT_SIZE,
            color=palette.get("orange", "#E69F00"),
            bbox={
                "facecolor": "white",
                "edgecolor": "#BBBBBB",
                "alpha": 0.9,
                "pad": 3.0,
            },
        )
    ax.set_ylabel("median with min-max band")
    ax.set_title("Cross-realization robustness bands", pad=14)
    fig.savefig(path)
    plt.close(fig)


def _upstream_sensitivity(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    status = str(summary.get("status", "unavailable"))
    candidates = summary.get("attempted_commits", []) or []
    metrics = summary.get("metrics", {}) if isinstance(summary, dict) else {}
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    if metrics:
        names = list(metrics)
        values = [float(metrics[name]) for name in names]
        ax.bar(range(len(names)), values, color=palette["green"])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(
            [name.replace("_", "\n") for name in names], fontsize=TICK_FONT_SIZE
        )
        ax.set_ylabel("distance")
    else:
        ax.text(
            0.5,
            0.56,
            f"{status}\n{len(candidates)} candidate commit{'s' if len(candidates) != 1 else ''}",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=ANNOTATION_FONT_SIZE,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("Upstream FractalRabbit sensitivity")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fractal_dimension_sweep(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = summary.get("rows") or []
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    if rows:
        dims = np.array([float(row["fractal_dimension"]) for row in rows])
        loss = np.array(
            [_nan_if_missing(row.get("mean_predictive_loss")) for row in rows]
        )
        entropy = np.array(
            [_nan_if_missing(row.get("mean_posterior_entropy")) for row in rows]
        )
        revisit = np.array(
            [_nan_if_missing(row.get("place_revisit_rate")) for row in rows]
        )
        reports_per_place = np.array(
            [_nan_if_missing(row.get("place_reports_per_place")) for row in rows]
        )
        axes[0].plot(
            dims, loss, marker="o", color=palette["blue"], label="predictive loss"
        )
        axes[0].plot(
            dims,
            entropy,
            marker="s",
            color=palette["orange"],
            label="posterior entropy",
        )
        axes[0].set_xlabel("FractalRabbit fractal dimension")
        axes[0].set_ylabel("nats")
        axes[0].set_title("Filter diagnostics under dimension sweep")
        axes[0].legend(loc="best", fontsize=LEGEND_FONT_SIZE)
        axes[1].set_xlabel("FractalRabbit fractal dimension")
        axes[1].set_ylabel("rate or count")
        axes[1].set_title("Place-return texture")
        if np.all(np.isnan(revisit)) and np.all(np.isnan(reports_per_place)):
            # Return-texture columns are null in the current lane (fixture replay
            # does not re-run the stochastic generator's place-return structure);
            # draw an explicit placeholder instead of empty axes + orphan legend.
            axes[1].text(
                0.5,
                0.5,
                "return texture unavailable\n(no revisit data in this lane)",
                ha="center",
                va="center",
                transform=axes[1].transAxes,
                fontsize=SMALL_LABEL_FONT_SIZE,
                color=palette["gray"],
            )
            axes[1].set_xticks([])
            axes[1].set_yticks([])
        else:
            width = 0.07
            axes[1].bar(
                dims - width / 2,
                revisit,
                width=width,
                color=palette["green"],
                label="revisit rate",
            )
            axes[1].bar(
                dims + width / 2,
                reports_per_place,
                width=width,
                color=palette["purple"],
                label="reports/place",
            )
            axes[1].legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                f"dimension sweep {summary.get('status', 'unavailable')}",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle("Fractal-dimension generator sensitivity")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _circadian_phase_signal(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    probs = np.asarray(summary.get("phase_cell_probability") or [], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    if probs.size:
        im = axes[0].imshow(probs, aspect="auto", cmap=SEQUENTIAL_CMAP, vmin=0.0)
        axes[0].set_xlabel("latent cell")
        axes[0].set_ylabel("time-of-day phase bin")
        axes[0].set_title("P(cell | phase)")
        fig.colorbar(im, ax=axes[0], shrink=0.85, label="probability")
        labels = ["phase gain", "permuted gain", "weighted JS", "max JS"]
        values = [
            float(summary.get("phase_gain_vs_pooled", 0.0)),
            float(summary.get("permutation_gain_vs_pooled", 0.0)),
            float(summary.get("weighted_phase_js", 0.0)),
            float(summary.get("max_phase_js", 0.0)),
        ]
        axes[1].bar(
            range(len(values)),
            values,
            color=[
                palette["blue"],
                palette["gray"],
                palette["orange"],
                palette["green"],
            ],
        )
        axes[1].axhline(0.0, color=palette["gray"], linewidth=1.0)
        axes[1].set_xticks(range(len(values)))
        axes[1].set_xticklabels(
            labels, rotation=20, ha="right", fontsize=TICK_FONT_SIZE
        )
        axes[1].set_ylabel("nats")
        axes[1].set_title(f"Phase-prior gate: {summary.get('verdict', 'unavailable')}")
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "circadian phase unavailable",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle("Circadian-phase occupancy signal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _missingness_model(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    phase_probs = np.asarray(
        summary.get("phase_short_gap_probability") or [], dtype=float
    )
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 8.4))
    if phase_probs.size:
        axes[0].plot(
            np.arange(len(phase_probs)),
            phase_probs,
            marker="o",
            color=palette["orange"],
        )
        axes[0].axhline(
            float(summary.get("short_gap_rate", 0.0)),
            color=palette["gray"],
            linestyle="--",
            linewidth=0.9,
            label="pooled rate",
        )
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_xlabel("time-of-day phase bin")
        axes[0].set_ylabel("P(short inter-report gap)")
        axes[0].set_title(
            "Phase-conditioned reporting bursts",
            loc="left",
            fontsize=PANEL_HEADING_FONT_SIZE,
        )
        axes[0].legend(loc="best", fontsize=LEGEND_FONT_SIZE)
        labels = ["phase", "traveller", "phase+traveller", "permuted phase"]
        values = [
            float(summary.get("phase_gain_vs_pooled", 0.0)),
            float(summary.get("traveller_gain_vs_pooled", 0.0)),
            float(summary.get("phase_traveller_gain_vs_pooled", 0.0)),
            float(summary.get("permuted_phase_gain_vs_pooled", 0.0)),
        ]
        pos = np.arange(len(values))
        axes[1].barh(
            pos,
            values,
            color=[
                palette["blue"],
                palette["green"],
                palette["purple"],
                palette["gray"],
            ],
        )
        axes[1].axvline(0.0, color=palette["gray"], linewidth=0.9)
        axes[1].set_yticks(pos)
        axes[1].set_yticklabels(labels, fontsize=TICK_FONT_SIZE)
        axes[1].set_xlabel("log-loss gain vs pooled")
        for y, value in zip(pos, values, strict=True):
            offset = 0.001 if value >= 0 else 0.001
            axes[1].text(
                value + offset,
                y,
                f"{value:+.3f}",
                va="center",
                ha="left",
                fontsize=ANNOTATION_FONT_SIZE,
                color="#1D1D1D",
            )
        axes[1].set_title(
            f"Reporting-process gate: {str(summary.get('verdict', 'unavailable')).replace('_', ' ')}",
            loc="left",
            fontsize=PANEL_HEADING_FONT_SIZE,
        )
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "missingness model unavailable",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle(
        "Synthetic reporting-process and missingness structure",
        fontsize=CANVAS_TITLE_FONT_SIZE,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def _nan_if_missing(value: object) -> float:
    return float(value) if isinstance(value, int | float) else float("nan")
