"""Synthetic waypoint reports, discretization and empirical tensor panels."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as path_effects
from matplotlib.lines import Line2D

from ..figure_style import (
    LEGEND_FONT_SIZE,
    SEQUENTIAL_CMAP,
    SMALL_LABEL_FONT_SIZE,
    TICK_FONT_SIZE,
)
from .common import _config_group


def _waypoint_paths(
    rows: list[dict[str, str]], path: Path, palette: dict[str, str]
) -> None:
    """Trajectory overview that stays readable as the report count grows.

    Per-traveller line connects consecutive reports (a visual aid, not
    continuous tracking); marker fill encodes report time on a shared
    colorbar; start and final reports get distinct markers instead of
    per-point index labels, which stop scaling beyond a handful of rows.
    """

    by_id: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_id.setdefault(row["ID"], []).append(row)
    all_days = [float(row["Days"]) for row in rows]
    vmin, vmax = min(all_days), max(all_days)
    line_colors = [
        palette["blue"],
        palette["green"],
        palette["orange"],
        palette["purple"],
        palette["gray"],
    ]
    fig, axis = plt.subplots(figsize=(8.6, 5.6))
    scatter = None
    for index, (traveller_id, traveller_rows) in enumerate(
        sorted(by_id.items(), key=lambda item: int(float(item[0])))
    ):
        ordered = sorted(traveller_rows, key=lambda row: float(row["Days"]))
        x = [float(row["x(km)"]) for row in ordered]
        y = [float(row["y(km)"]) for row in ordered]
        days = [float(row["Days"]) for row in ordered]
        color = line_colors[index % len(line_colors)]
        axis.plot(
            x,
            y,
            color=color,
            linewidth=1.1,
            alpha=0.45,
            zorder=1,
            label=f"traveller {traveller_id}",
        )
        scatter = axis.scatter(
            x,
            y,
            c=days,
            cmap=SEQUENTIAL_CMAP,
            vmin=vmin,
            vmax=vmax,
            s=34,
            edgecolor="white",
            linewidth=0.4,
            zorder=2,
        )
        axis.scatter(
            [x[0]],
            [y[0]],
            marker="^",
            s=90,
            facecolor="none",
            edgecolor=color,
            linewidth=1.6,
            zorder=3,
        )
        axis.scatter(
            [x[-1]],
            [y[-1]],
            marker="*",
            s=140,
            facecolor=color,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
    axis.set_xlabel("x (km)")
    axis.set_ylabel("y (km)")
    axis.set_title(
        "Sporadic waypoint reports by traveller (^ first report, * last report)"
    )
    axis.grid(True, linewidth=0.4, alpha=0.3)
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(1.20, 1.0),
        fontsize=LEGEND_FONT_SIZE,
        framealpha=0.88,
    )
    if scatter is not None:
        fig.colorbar(scatter, ax=axis, label="report time (days)", shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _spatial_bins(
    rows: list[dict[str, str]], path: Path, palette: dict[str, str]
) -> None:
    x = np.array([float(row["x(km)"]) for row in rows])
    y = np.array([float(row["y(km)"]) for row in rows])
    states = np.array([int(row["spatial_state"]) for row in rows])
    x_bins = np.array([int(row["x_bin"]) for row in rows])
    y_bins = np.array([int(row["y_bin"]) for row in rows])
    bins = max(int(x_bins.max()) + 1, int(y_bins.max()) + 1)
    plt.figure(figsize=(6.4, 5.2))
    plt.scatter(
        x, y, c=states, cmap=SEQUENTIAL_CMAP, s=48, edgecolor="white", linewidth=0.4
    )
    x_edges = np.linspace(float(x.min()), float(x.max()), bins + 1)
    y_edges = np.linspace(float(y.min()), float(y.max()), bins + 1)
    for x_edge in x_edges:
        plt.axvline(x_edge, color=palette["gray"], linewidth=0.6, alpha=0.45)
    for y_edge in y_edges:
        plt.axhline(y_edge, color=palette["gray"], linewidth=0.6, alpha=0.45)
    for y_idx in range(bins):
        for x_idx in range(bins):
            cell = y_idx * bins + x_idx
            plt.text(
                (x_edges[x_idx] + x_edges[x_idx + 1]) / 2,
                (y_edges[y_idx] + y_edges[y_idx + 1]) / 2,
                str(cell),
                ha="center",
                va="center",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="black",
                alpha=0.9,
                # White stroke halo keeps the cell index legible on both the dark
                # and bright ends of viridis without blanking the scatter points.
                path_effects=[
                    path_effects.withStroke(linewidth=2.0, foreground="white")
                ],
            )
    plt.xlabel("x (km)")
    plt.ylabel("y (km)")
    plt.title("Spatial discretization overlay")
    plt.colorbar(label="latent spatial cell")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _spatial_resolution_frontier(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    from ..spatial_resolution_frontier import render_spatial_resolution_frontier

    render_spatial_resolution_frontier(summary, path, palette)


def _reporting_bursts(
    rows: list[dict[str, str]],
    path: Path,
    palette: dict[str, str],
    config: dict[str, object],
) -> None:
    intervals = np.array(
        [float(row["interval_days"]) for row in rows if float(row["interval_days"]) > 0]
    )
    bursts = sum(int(row["burst_category"]) for row in rows)
    non_bursts = len(rows) - bursts
    first_observations = sum(int(row.get("is_first_observation", "0")) for row in rows)
    observation_config = _config_group(config, "observation")
    rule = observation_config.get("burst_threshold_rule", "median_positive")
    fixed = observation_config.get("burst_fixed_days")
    cutoff = (
        float(fixed)
        if rule == "fixed_days" and fixed is not None
        else (float(np.median(intervals)) if intervals.size else 0.0)
    )
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    if cutoff > 0 and intervals.size:
        # Bin edges must resolve the burst cutoff: the caption's central
        # comparison is intervals *against the configured cutoff*, so the
        # cutoff is an explicit bin boundary and below/above mass cannot be
        # merged into one bar (a coarse 8-bin histogram hid the ~50/50 split).
        upper = max(float(intervals.max()), cutoff * 1.01)
        hist_bins = np.unique(
            np.concatenate([[0.0, cutoff], np.linspace(cutoff, upper, 21)[1:]])
        )
    else:
        hist_bins = min(8, max(2, len(intervals)))
    axes[0].hist(
        intervals,
        bins=hist_bins,
        color=palette["blue"],
        edgecolor="white",
    )
    if cutoff > 0:
        axes[0].axvline(
            cutoff,
            color=palette["orange"],
            linestyle="--",
            linewidth=1.2,
            label=f"cutoff {cutoff:.2g} d",
        )
        axes[0].legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    axes[0].set_xlabel("inter-report interval (days)")
    axes[0].set_ylabel("count")
    axes[0].set_title("Intervals", loc="left")
    axes[1].bar(
        ["non-burst", "burst"],
        [non_bursts, bursts],
        color=[palette["gray"], palette["orange"]],
    )
    axes[1].set_ylabel("observations")
    axes[1].set_title("Burst labels", loc="left")
    # Headroom so the count annotation sits in clear space above the bars
    # rather than overprinting the taller of the two.
    axes[1].set_ylim(0, max(non_bursts, bursts) * 1.18)
    axes[1].text(
        0.02,
        0.97,
        f"first obs = {first_observations}",
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=SMALL_LABEL_FONT_SIZE,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
    )
    fig.suptitle("Sporadic reporting diagnostics")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _speed_categories(
    rows: list[dict[str, str]],
    path: Path,
    palette: dict[str, str],
    config: dict[str, object],
) -> None:
    categories = np.array([int(row["speed_category"]) for row in rows])
    speeds = np.array([float(row["speed_km_per_day"]) for row in rows])
    observation_config = _config_group(config, "observation")
    thresholds = observation_config.get(
        "speed_thresholds_km_per_day", [10.0, 50.0, 150.0]
    )
    counts = [int(np.sum(categories == idx)) for idx in range(4)]
    labels = [
        f"< {float(thresholds[0]):.0f}",
        f"{float(thresholds[0]):.0f}-{float(thresholds[1]):.0f}",
        f"{float(thresholds[1]):.0f}-{float(thresholds[2]):.0f}",
        f">= {float(thresholds[2]):.0f}",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    axes[0].bar(labels, counts, color=palette["green"])
    axes[0].set_xlabel("speed category (km/day)")
    axes[0].set_ylabel("observations")
    axes[0].set_title("Categorical speeds", loc="left")
    axes[0].tick_params(axis="x", labelrotation=20)
    axes[1].scatter(
        range(len(speeds)), speeds, c=categories, cmap=SEQUENTIAL_CMAP, s=32
    )
    # Threshold labels moved OUTSIDE the axes entirely (right-margin legend),
    # not inline at each line's y-position: the scatter is densely populated
    # across the full y-range on this fixture, so any inline anchor - above
    # or below its own line, alternated or not - lands on top of scatter
    # points for at least one of the three thresholds. A legend anchored past
    # the axes' right edge can never collide with plotted data.
    threshold_handles = []
    for threshold in thresholds:
        threshold_value = float(threshold)
        axes[1].axhline(
            threshold_value,
            color=palette["gray"],
            linestyle="--",
            linewidth=0.8,
            alpha=0.65,
        )
        threshold_handles.append(
            Line2D(
                [0],
                [0],
                color=palette["gray"],
                linestyle="--",
                linewidth=1.2,
                label=f"{threshold_value:.0f} km/day",
            )
        )
    axes[1].legend(
        handles=threshold_handles,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=SMALL_LABEL_FONT_SIZE,
        frameon=False,
        title="thresholds",
        title_fontsize=SMALL_LABEL_FONT_SIZE,
    )
    axes[1].set_xlabel("ordered waypoint")
    axes[1].set_ylabel("km/day")
    axes[1].set_title("Derived speeds with thresholds", loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _transition_heatmap(
    rows: list[dict[str, str]], path: Path, palette: dict[str, str]
) -> None:
    states = np.array([int(row["spatial_state"]) for row in rows])
    first = np.array([int(row.get("is_first_observation", "0")) for row in rows])
    state_count = int(states.max()) + 1
    counts = np.zeros((state_count, state_count), dtype=float)
    for idx in range(len(states) - 1):
        # First-observation boundary guard, mirroring pomdp._transition_tensor:
        # crossing a traveller boundary would inject a spurious
        # last-cell-of-A -> first-cell-of-B count that the model's B-tensor
        # estimator explicitly excludes.
        if first[idx + 1]:
            continue
        counts[states[idx + 1], states[idx]] += 1.0
    totals = counts.sum(axis=0, keepdims=True)
    matrix = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    fig, ax = plt.subplots(figsize=(8.6, 6.2), constrained_layout=True)
    im = ax.imshow(matrix, cmap=SEQUENTIAL_CMAP, vmin=0.0)
    # Label the diagonal plus only the largest off-diagonal counts: at the
    # font-contract minimum size, labelling every count>=3 cell made adjacent
    # labels run together into false multi-digit strings and clipped at the
    # axes edges.
    off_diagonal = counts.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    positive_off = np.sort(off_diagonal[off_diagonal > 0])[::-1]
    top_k = 8
    off_threshold = (
        float(positive_off[min(top_k, positive_off.size) - 1])
        if positive_off.size
        else np.inf
    )
    for row_idx in range(state_count):
        for col_idx in range(state_count):
            count = int(counts[row_idx, col_idx])
            if count < 3:
                continue
            if row_idx != col_idx and count < off_threshold:
                continue
            # A 3+ digit count ("346") is wider than the fixed per-cell pixel
            # budget at the base font size and overflows into a neighbouring
            # cell's label ("8" reads as concatenated "3468"); shrink the font
            # for wider labels so every count stays inside its own cell.
            digits = len(str(count))
            label_fontsize = (
                SMALL_LABEL_FONT_SIZE
                if digits <= 2
                else max(
                    SMALL_LABEL_FONT_SIZE - 2.0 * (digits - 2), TICK_FONT_SIZE * 0.6
                )
            )
            ax.text(
                col_idx,
                row_idx,
                str(count),
                ha="center",
                va="center",
                color="white",
                fontsize=label_fontsize,
            )
    ticks = np.arange(state_count)
    stride = max(1, int(np.ceil(state_count / 8)))
    ax.set_xticks(ticks[::stride])
    ax.set_yticks(ticks[::stride])
    ax.set_xlabel("previous latent cell")
    ax.set_ylabel("next latent cell")
    ax.set_title(
        "Empirical transition probabilities\n"
        "(column-normalized; counts labelled on the diagonal and largest off-diagonal cells)"
    )
    fig.colorbar(im, ax=ax, label="probability", pad=0.02)
    fig.savefig(path)
    plt.close(fig)


def _likelihood_panels(
    rows: list[dict[str, str]], path: Path, palette: dict[str, str]
) -> None:
    states = np.array([int(row["spatial_state"]) for row in rows])
    state_count = int(states.max()) + 1
    modalities = [
        ("spatial_state", "location"),
        ("time_bin", "time"),
        ("speed_category", "speed"),
        ("burst_category", "burst"),
    ]
    fig, axes = plt.subplots(
        1, len(modalities), figsize=(12.4, 3.8), constrained_layout=True
    )
    for axis, (column, title) in zip(axes, modalities):
        obs = np.array([int(row[column]) for row in rows])
        counts = np.zeros((int(obs.max()) + 1, state_count), dtype=float)
        for state, observed in zip(states, obs):
            counts[observed, state] += 1.0
        totals = counts.sum(axis=0, keepdims=True)
        matrix = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
        im = axis.imshow(
            matrix,
            aspect="auto",
            cmap=SEQUENTIAL_CMAP,
            vmin=0.0,
            vmax=1.0,
        )
        axis.set_title(title)
        axis.set_xlabel("state")
        axis.set_ylabel("obs")
    fig.colorbar(
        im, ax=axes.ravel().tolist(), shrink=0.76, pad=0.02, label="P(obs | state)"
    )
    fig.suptitle("Observation likelihood diagnostics by modality (column-normalized)")
    fig.savefig(path)
    plt.close(fig)
