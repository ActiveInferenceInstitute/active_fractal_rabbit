"""Model and forward gates, including the factorial diagnostic panels."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..figure_style import (
    ANNOTATION_FONT_SIZE,
    LEGEND_FONT_SIZE,
    METRIC_FONT_SIZE,
    SMALL_LABEL_FONT_SIZE,
    TICK_FONT_SIZE,
)
from .common import _clean_label


def _status_color(status: object, palette: dict[str, str]) -> str:
    return palette["green"] if str(status) == "completed" else palette["gray"]


def _model_gate_matrix(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = [row for row in summary.get("rows", []) if isinstance(row, dict)]
    fig, ax = plt.subplots(figsize=(14.2, 5.6))
    if rows:
        lanes = sorted({str(row.get("lane", "unknown")) for row in rows})
        gates = [
            ("sequence_baseline_ladder", "Sequence baseline"),
            ("reporting_process_missingness", "Reporting process"),
            ("return_plus_phase_prior", "Return + phase prior"),
        ]
        lookup = {(str(row.get("gate")), str(row.get("lane"))): row for row in rows}
        ax.set_xlim(0, len(lanes))
        ax.set_ylim(0, len(gates))
        ax.invert_yaxis()
        ax.set_xticks(np.arange(len(lanes)) + 0.5)
        ax.set_xticklabels(
            [lane.title() for lane in lanes],
            fontsize=TICK_FONT_SIZE,
            fontweight="semibold",
        )
        ax.set_yticks(np.arange(len(gates)) + 0.5)
        ax.set_yticklabels(
            [label for _, label in gates],
            fontsize=TICK_FONT_SIZE,
            fontweight="semibold",
        )
        ax.tick_params(length=0)
        for row_idx, (gate, _label) in enumerate(gates):
            for lane_idx, lane in enumerate(lanes):
                row = lookup.get((gate, lane), {})
                status = row.get("status", "unavailable")
                value = row.get("primary_metric")
                verdict = str(row.get("verdict", "unavailable"))
                face = _status_color(status, palette)
                ax.add_patch(
                    plt.Rectangle(
                        (lane_idx + 0.04, row_idx + 0.08),
                        0.92,
                        0.84,
                        facecolor=face,
                        alpha=0.18 if status == "completed" else 0.12,
                        edgecolor=face,
                        linewidth=1.0,
                    )
                )
                metric = (
                    "unavailable"
                    if not isinstance(value, int | float)
                    else f"{float(value):.3g}"
                )
                ax.text(
                    lane_idx + 0.5,
                    row_idx + 0.36,
                    metric,
                    ha="center",
                    va="center",
                    fontsize=METRIC_FONT_SIZE,
                    fontweight="bold",
                    color="#111111",
                )
                ax.text(
                    lane_idx + 0.5,
                    row_idx + 0.67,
                    _clean_label(verdict, width=24),
                    ha="center",
                    va="center",
                    fontsize=SMALL_LABEL_FONT_SIZE,
                    color="#333333",
                )
        for x in range(len(lanes) + 1):
            ax.axvline(x, color=palette["gray"], linewidth=0.5, alpha=0.25)
        for y in range(len(gates) + 1):
            ax.axhline(y, color=palette["gray"], linewidth=0.5, alpha=0.25)
        ax.set_title(
            f"Lane-resolved model gates: {summary.get('status', 'unavailable')}",
            loc="left",
        )
    else:
        ax.text(
            0.5,
            0.5,
            "model gate matrix unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _m10_forward_gates(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = [
        row
        for row in summary.get("rows", [])
        if isinstance(row, dict) and row.get("lane") == "fixture"
    ]
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 10.2), height_ratios=[1.0, 1.05])
    if rows:
        names = [_clean_label(row.get("gate", "unknown"), width=20) for row in rows]
        values = [
            float(row["primary_metric"])
            if isinstance(row.get("primary_metric"), int | float)
            else np.nan
            for row in rows
        ]
        y = np.arange(len(rows))
        axes[0].barh(
            y,
            [1.0] * len(rows),
            color=[_status_color(row.get("status"), palette) for row in rows],
            alpha=0.22,
            edgecolor=[_status_color(row.get("status"), palette) for row in rows],
            linewidth=1.0,
        )
        for pos, row, value in zip(y, rows, values):
            metric = "unavailable" if np.isnan(value) else f"{float(value):.3g}"
            label = str(row.get("primary_metric_label", "metric")).replace("_", " ")
            axes[0].text(
                0.04,
                pos,
                label,
                va="center",
                ha="left",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="#333333",
            )
            axes[0].text(
                0.96,
                pos,
                metric,
                va="center",
                ha="right",
                fontsize=METRIC_FONT_SIZE,
                fontweight="bold",
            )
        axes[0].set_xlim(0.0, 1.0)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(names, fontsize=TICK_FONT_SIZE)
        axes[0].invert_yaxis()
        axes[0].set_xticks([])
        axes[0].set_title("Canonical fixture metrics", loc="left")

        status_labels = [
            str(row.get("verdict", "unknown")).replace("_", " ") for row in rows
        ]
        axes[1].barh(
            y,
            [1.0] * len(rows),
            color=[_status_color(row.get("status"), palette) for row in rows],
            alpha=0.20,
            edgecolor=[_status_color(row.get("status"), palette) for row in rows],
            linewidth=1.0,
        )
        for pos, label in zip(y, status_labels):
            axes[1].text(
                0.03,
                pos,
                _clean_label(label, width=72),
                va="center",
                fontsize=SMALL_LABEL_FONT_SIZE,
            )
        axes[1].set_xlim(0.0, 1.0)
        axes[1].set_yticks(y)
        axes[1].set_yticklabels(names, fontsize=TICK_FONT_SIZE)
        axes[1].invert_yaxis()
        axes[1].set_xticks([])
        axes[1].set_title("Verdicts: nulls stay visible", loc="left")
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "forward gates unavailable",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle(
        f"M10+ promoted forward gates: {summary.get('status', 'unavailable')}",
        x=0.02,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def _factorial_metrics(summary: dict[str, object]) -> dict[str, object]:
    metrics = summary.get("metrics") if isinstance(summary, dict) else None
    return metrics if isinstance(metrics, dict) else {}


def _factorial_pymdp_modes(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    metrics = _factorial_metrics(summary)
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), constrained_layout=True)
    if metrics:
        factor_labels = ["cell", "movement\nmode", "cognitive\nproxy"]
        entropies = [
            float(metrics.get("factorial_pymdp_cell_mean_entropy", 0.0)),
            float(metrics.get("factorial_pymdp_movement_mode_mean_entropy", 0.0)),
            float(metrics.get("factorial_pymdp_cognitive_proxy_mean_entropy", 0.0)),
        ]
        positions = np.arange(len(factor_labels))
        axes[0].bar(
            positions,
            entropies,
            color=[palette["blue"], palette["green"], palette["purple"]],
        )
        factor_sizes = (
            summary.get("factor_sizes") if isinstance(summary, dict) else None
        )
        if not isinstance(factor_sizes, list):
            factor_sizes = [16, 3, 3]
        max_entropies = [
            float(np.log(max(int(size), 2))) for size in factor_sizes[: len(entropies)]
        ]
        for xpos, max_entropy in zip(positions, max_entropies):
            axes[0].hlines(
                max_entropy,
                xpos - 0.34,
                xpos + 0.34,
                color="#111111",
                linestyle="--",
                linewidth=1.1,
            )
        if max_entropies:
            axes[0].set_ylim(0.0, max(max(entropies), max(max_entropies)) * 1.16)
        if len(entropies) >= 3 and len(max_entropies) >= 3 and max_entropies[2] > 0:
            retained = float(entropies[2]) / float(max_entropies[2])
            axes[0].annotate(
                f"retains {retained:.0%} of max uncertainty",
                xy=(positions[2], entropies[2]),
                xytext=(-12, 26),
                textcoords="offset points",
                arrowprops={"arrowstyle": "->", "color": palette["gray"], "lw": 0.9},
                ha="right",
                va="bottom",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="#333333",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.78,
                    "pad": 1.5,
                },
            )
        # Improvement #6: the near-zero "cell"/"movement mode" bars otherwise
        # read as possibly-missing data next to the annotated cognitive-proxy
        # bar — label them explicitly instead of leaving them silent.
        for idx in (0, 1):
            if (
                idx < len(entropies)
                and idx < len(max_entropies)
                and max_entropies[idx] > 0
                and entropies[idx] < max_entropies[idx] * 0.05
            ):
                axes[0].annotate(
                    "≈0, fully resolved",
                    xy=(positions[idx], entropies[idx]),
                    xytext=(0, 18),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=ANNOTATION_FONT_SIZE,
                    color=palette["gray"],
                )
        axes[0].legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    color="#111111",
                    linestyle="--",
                    linewidth=1.1,
                    label="max possible entropy (ln K)",
                )
            ],
            loc="upper right",
            fontsize=LEGEND_FONT_SIZE,
            framealpha=0.86,
        )
        axes[0].set_xticks(positions)
        axes[0].set_xticklabels(factor_labels, fontsize=TICK_FONT_SIZE)
        axes[0].set_ylabel("mean posterior entropy (nats)")
        axes[0].set_title("Per-factor posterior entropy")
        bar_labels = [
            "movement\nconfidence",
            "movement\nstability",
            "cognitive\nconfidence",
            "cognitive\nstability",
        ]
        values = [
            float(metrics.get("factorial_pymdp_mean_movement_mode_confidence", 0.0)),
            float(metrics.get("factorial_pymdp_movement_mode_stability", 0.0)),
            float(metrics.get("factorial_pymdp_mean_cognitive_proxy_confidence", 0.0)),
            float(metrics.get("factorial_pymdp_cognitive_proxy_stability", 0.0)),
        ]
        pos2 = np.arange(len(bar_labels))
        # Colour by FACTOR (movement=green, cognitive=purple) so the 2x2 structure
        # reads at a glance; distinguish confidence vs stability within each pair
        # with a hatch on the stability bars rather than an alpha wash (which
        # desaturates the colourblind-safe hues).
        mode_bars = axes[1].bar(
            pos2,
            values,
            color=[
                palette["green"],
                palette["green"],
                palette["purple"],
                palette["purple"],
            ],
        )
        for stability_idx in (1, 3):
            mode_bars[stability_idx].set_hatch("//")
            mode_bars[stability_idx].set_edgecolor("white")
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_xticks(pos2)
        axes[1].set_xticklabels(bar_labels, fontsize=TICK_FONT_SIZE)
        axes[1].set_ylabel("posterior confidence / label stability")
        axes[1].set_title("Movement and cognitive-proxy modes")
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "factorial pymdp unavailable",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle(
        "Factorial pymdp latent-mode diagnostics (synthetic cognitive-proxy states)"
    )
    fig.savefig(path)
    plt.close(fig)


def _latent_mode_recovery(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    metrics = _factorial_metrics(summary)
    raw_matched = metrics.get("factorial_pymdp_matched_prior_max_abs_delta")
    raw_gap = metrics.get("factorial_pymdp_mean_field_exact_gap")
    # Require both validation metrics to be genuinely present and numeric. A
    # partial artifact missing them must surface "unavailable", never plot a
    # near-perfect 1e-12 floor that reads as a flawless validation.
    have_validation = isinstance(raw_matched, int | float) and isinstance(
        raw_gap, int | float
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    if metrics and have_validation:
        matched = max(float(raw_matched), 1e-12)
        gap = max(float(raw_gap), 1e-12)
        axes[0].bar([0, 1], [matched, gap], color=[palette["green"], palette["orange"]])
        axes[0].set_yscale("log")
        axes[0].set_xticks([0, 1])
        axes[0].set_xticklabels(
            ["pymdp vs\nmean-field", "mean-field\nvs exact"], fontsize=TICK_FONT_SIZE
        )
        axes[0].set_ylabel("max abs marginal delta (log)")
        axes[0].set_title("Validation vs factorization cost")
        factor_names = summary.get("hidden_factors") or [
            "cell",
            "movement_mode",
            "cognitive_proxy_mode",
        ]
        factor_sizes = summary.get("factor_sizes") or [9, 3, 3]
        entropy_keys = (
            "factorial_pymdp_cell_mean_entropy",
            "factorial_pymdp_movement_mode_mean_entropy",
            "factorial_pymdp_cognitive_proxy_mean_entropy",
        )
        sharpness = []
        for key, size in zip(entropy_keys, factor_sizes):
            max_entropy = float(np.log(max(int(size), 2)))
            sharpness.append(max(0.0, 1.0 - float(metrics.get(key, 0.0)) / max_entropy))
        positions = np.arange(len(factor_names))
        axes[1].bar(
            positions,
            sharpness,
            color=[palette["blue"], palette["green"], palette["purple"]],
        )
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_xticks(positions)
        axes[1].set_xticklabels(
            [str(name).replace("_", "\n") for name in factor_names],
            fontsize=TICK_FONT_SIZE,
        )
        axes[1].set_ylabel("recovery sharpness")
        axes[1].set_title("Per-factor recovery sharpness")
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "factorial pymdp unavailable",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle("Latent-mode recovery and inference validation")
    fig.savefig(path)
    plt.close(fig)


def _factorial_model_gate_matrix(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    metrics = _factorial_metrics(summary)
    rows = (
        [row for row in summary.get("model_rows", []) if isinstance(row, dict)]
        if isinstance(summary, dict)
        else []
    )
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    losses: list[tuple[str, float]] = []
    for row in rows:
        value = row.get("mean_predictive_loss")
        if isinstance(value, int | float):
            losses.append((str(row.get("model", "model")), float(value)))
    persistence = metrics.get("persistence_mean_predictive_loss")
    if metrics and losses:
        best = str(summary.get("best_model", ""))
        names = [name for name, _ in losses]
        values = [value for _, value in losses]
        colors = [
            palette["green"] if name == best else palette["blue"] for name in names
        ]
        positions = np.arange(len(names))
        ax.bar(positions, values, color=colors)
        if isinstance(persistence, int | float):
            ax.axhline(
                float(persistence),
                color=palette["gray"],
                linestyle="--",
                linewidth=1.0,
                label="persistence null",
            )
            ax.legend(loc="best", fontsize=LEGEND_FONT_SIZE)
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [name.replace("_", "\n") for name in names], fontsize=TICK_FONT_SIZE
        )
        ax.set_ylabel("mean next-observation loss (nats)")
        gate_text = str(summary.get("performance_gate", "factorial gate")).replace(
            "_", " "
        )
        best_model = str(summary.get("best_model", "")).replace("_", " ")
        # Self-define the gate so "cleared current lane" is not misread as an
        # overall win: factorial pymdp leads only its own pymdp lane here; the
        # bars show it losing to the stronger baselines, whose best is named.
        subtitle = (
            f"{gate_text}\n(leads its own pymdp lane; does NOT lead overall"
            + (f" — best model: {best_model}" if best_model else "")
            + ")"
        )
        ax.set_title(subtitle, fontsize=SMALL_LABEL_FONT_SIZE)
    else:
        ax.text(
            0.5,
            0.5,
            "factorial model gate unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Factorial pymdp vs stronger baselines")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
