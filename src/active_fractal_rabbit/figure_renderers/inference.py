"""Reference inference, policy and pymdp diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..figure_style import (
    ANNOTATION_FONT_SIZE,
    CANVAS_TITLE_FONT_SIZE,
    LEGEND_FONT_SIZE,
    PANEL_HEADING_FONT_SIZE,
    SMALL_LABEL_FONT_SIZE,
)
from .common import _rolling_mean


def _posterior_entropy(
    rows: list[dict[str, str]],
    metrics: dict[str, object],
    spatial: dict[str, object],
    path: Path,
    palette: dict[str, str],
) -> None:
    t = np.array([int(row["t"]) for row in rows])
    loss = np.array([float(row["predictive_loss"]) for row in rows])
    entropy = np.array([float(row["posterior_entropy"]) for row in rows])
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.2), sharex=True)
    axes[0].plot(t, loss, color=palette["blue"], linewidth=1.0, label="predictive loss")
    window = min(48, int(loss.size)) if loss.size else 1
    if window > 1:
        axes[0].plot(
            t,
            _rolling_mean(loss, window),
            color=palette["green"],
            linewidth=1.4,
            label=f"rolling mean ({window} reports)",
        )
    chance_floor = metrics.get("chance_floor_joint_loss")
    if isinstance(chance_floor, int | float) and np.isfinite(float(chance_floor)):
        axes[0].axhline(
            float(chance_floor),
            color=palette["gray"],
            linestyle="--",
            linewidth=1.0,
            label="uniform-chance joint loss",
        )
        axes[0].annotate(
            "uniform-chance\njoint loss",
            xy=(float(t[-1]) if t.size else 0.0, float(chance_floor)),
            xytext=(-8, 6),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color=palette["gray"],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
        )
    axes[0].set_ylabel("loss (nats)")
    axes[0].set_title("One-step predictive loss", loc="left")
    axes[0].legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=LEGEND_FONT_SIZE,
        framealpha=0.88,
    )
    axes[1].plot(
        t,
        entropy,
        color=palette["orange"],
        linewidth=1.0,
        label="posterior entropy",
    )
    axes[1].set_xlabel("waypoint index")
    axes[1].set_ylabel("entropy (nats)")
    axes[1].set_title("Posterior uncertainty", loc="left")
    state_count = spatial.get("default_state_count")
    max_entropy = (
        float(np.log(int(state_count)))
        if isinstance(state_count, int | float) and int(state_count) > 1
        else None
    )
    mean_entropy = float(np.mean(entropy)) if entropy.size else float("nan")
    if np.isfinite(mean_entropy):
        ceiling_text = (
            f"\nmax ln {int(state_count)}={max_entropy:.2f}"
            if max_entropy is not None
            else ""
        )
        axes[1].annotate(
            f"posterior nearly deterministic\nmean={mean_entropy:.2f} nats{ceiling_text}",
            xy=(0.02, 0.90),
            xycoords="axes fraction",
            ha="left",
            va="top",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color="#333333",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2.0},
        )
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.savefig(path)
    plt.close(fig)


def _candidate_scores(
    rows: list[dict[str, object]], path: Path, palette: dict[str, str]
) -> None:
    names = [str(row["name"]) for row in rows]
    scores = [float(row["score"]) for row in rows]
    ranks = [int(row["rank"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9.8, 4.8), constrained_layout=True)
    # Colour the selected (rank-1) candidate so visual salience matches the
    # closed-loop choice; the rest stay neutral grey.
    best_rank = min(ranks) if ranks else 1
    bar_colors = [
        palette["green"] if r == best_rank else palette["gray"] for r in ranks
    ]
    bars = ax.bar(names, scores, color=bar_colors, width=0.58)
    if scores:
        top = max(scores)
        ax.set_ylim(0.0, top * 1.18 if top > 0 else 1.0)
    for bar, rank, score in zip(bars, ranks, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(scores) * 0.018,
            f"rank {rank}\n{score:.3f}" + ("\n(selected)" if rank == best_rank else ""),
            ha="center",
            va="bottom",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="semibold",
        )
    ax.set_ylabel("candidate score")
    if rows:
        objective = str(rows[0].get("objective", "objective"))
        metric = float(rows[0].get("metric_value", 0.0))
        ax.set_xlabel(
            f"score = metric x reporting ratio\ncurrent {objective}={metric:.4g}"
        )
    ax.set_title("Closed-loop candidate ranking", loc="left")
    ax.grid(True, axis="y")
    fig.savefig(path)
    plt.close(fig)


def _negative_controls(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    controls = summary.get("controls")
    if not controls or not isinstance(controls, list):
        raise ValueError(
            "negative_controls figure requires output/runs/negative_controls_summary.json; "
            "run scripts/05_run_negative_controls.py before generating figures"
        )
    intact_metrics = summary.get("intact_metrics", {})
    intact_loss = (
        float(intact_metrics.get("mean_predictive_loss", 0.0))
        if isinstance(intact_metrics, dict)
        else 0.0
    )
    names = ["intact"] + [str(item["name"]) for item in controls]
    losses = [intact_loss] + [float(item["mean_predictive_loss"]) for item in controls]
    passed = [True] + [bool(item["passed"]) for item in controls]
    spatial = [int(item["occupied_spatial_states"]) for item in controls]
    speed = [int(item["occupied_speed_categories"]) for item in controls]
    control_names = [str(item["name"]) for item in controls]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.8), constrained_layout=True)
    colors = [
        palette["blue"]
        if name == "intact"
        else (palette["green"] if ok else palette["orange"])
        for name, ok in zip(names, passed)
    ]
    bars = axes[0].bar(names, losses, color=colors)
    for bar, ok in zip(bars[1:], passed[1:]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            "pass" if ok else "FAIL",
            ha="center",
            va="bottom",
            fontsize=SMALL_LABEL_FONT_SIZE,
        )
    # Reference line at the intact loss so each control's degradation reads as
    # its height above the baseline the controls are meant to destroy.
    axes[0].axhline(
        intact_loss,
        color=palette["gray"],
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        zorder=1.5,
    )
    axes[0].text(
        len(names) - 0.4,
        intact_loss,
        "intact baseline",
        ha="right",
        va="bottom",
        fontsize=SMALL_LABEL_FONT_SIZE,
        color=palette["gray"],
    )
    axes[0].set_ylabel("mean predictive loss (nats)")
    axes[0].set_title("Destroyed-structure loss", loc="left")
    axes[0].tick_params(axis="x", labelrotation=30)
    for label in axes[0].get_xticklabels():
        label.set_ha("right")

    positions = np.arange(len(control_names))
    width = 0.38
    axes[1].bar(
        positions - width / 2,
        spatial,
        width,
        color=palette["purple"],
        label="occupied spatial states",
    )
    axes[1].bar(
        positions + width / 2,
        speed,
        width,
        color=palette["gray"],
        label="occupied speed categories",
    )
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(control_names, rotation=30, ha="right")
    axes[1].set_ylabel("occupied count")
    axes[1].set_title("Occupancy collapse", loc="left")
    axes[1].legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.52),
        ncol=1,
        fontsize=LEGEND_FONT_SIZE,
        framealpha=0.9,
    )
    fig.suptitle("Negative-control falsification lane (fixture diagnostics)")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _pymdp_agreement(
    inference: list[dict[str, str]],
    pymdp_trace: list[dict[str, str]],
    run_metrics: dict[str, object],
    path: Path,
    palette: dict[str, str],
) -> None:
    if not pymdp_trace:
        raise ValueError(
            "pymdp_agreement figure requires pymdp_trace.csv; set model.engine to 'both' "
            "and rerun the pipeline before generating figures"
        )
    t = np.array([int(row["t"]) for row in pymdp_trace])
    ref_loss = np.array([float(row["predictive_loss"]) for row in inference])
    ref_entropy = np.array([float(row["posterior_entropy"]) for row in inference])
    pym_loss = np.array([float(row["pymdp_predictive_loss"]) for row in pymdp_trace])
    pym_entropy = np.array(
        [float(row["pymdp_posterior_entropy"]) for row in pymdp_trace]
    )
    q_pi_columns = [key for key in pymdp_trace[0] if key.startswith("pymdp_q_pi_")]
    efe_columns = [key for key in pymdp_trace[0] if key.startswith("pymdp_neg_efe_")]
    colors = [palette["blue"], palette["green"], palette["orange"], palette["purple"]]

    fig, axes = plt.subplots(3, 1, figsize=(12.2, 9.6), sharex=True)
    smooth_window = max(12, min(48, len(t) // 20))
    axes[0].plot(
        t,
        ref_loss,
        color=palette["blue"],
        linewidth=0.6,
        alpha=0.18,
        label="reference raw",
    )
    axes[0].plot(
        t,
        pym_loss,
        color=palette["orange"],
        linewidth=0.6,
        alpha=0.18,
        label="pymdp raw",
    )
    axes[0].plot(
        t,
        _rolling_mean(ref_loss, smooth_window),
        color=palette["blue"],
        linewidth=1.8,
        label=f"reference rolling mean ({smooth_window})",
    )
    axes[0].plot(
        t,
        _rolling_mean(pym_loss, smooth_window),
        color=palette["orange"],
        linewidth=1.8,
        label=f"pymdp rolling mean ({smooth_window})",
    )
    axes[0].set_ylabel("loss")
    axes[0].set_title(
        "Predictive loss (nats): raw trace plus rolling mean",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
    )
    axes[0].legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=LEGEND_FONT_SIZE,
        framealpha=0.86,
        ncol=1,
    )
    axes[1].plot(
        t,
        ref_entropy,
        color=palette["blue"],
        linewidth=0.6,
        alpha=0.18,
        label="reference raw",
    )
    axes[1].plot(
        t,
        pym_entropy,
        color=palette["orange"],
        linewidth=0.6,
        alpha=0.18,
        label="pymdp raw",
    )
    axes[1].plot(
        t,
        _rolling_mean(ref_entropy, smooth_window),
        color=palette["blue"],
        linewidth=1.8,
        label="reference rolling mean",
    )
    axes[1].plot(
        t,
        _rolling_mean(pym_entropy, smooth_window),
        color=palette["orange"],
        linewidth=1.8,
        label="pymdp rolling mean",
    )
    axes[1].set_ylabel("entropy")
    axes[1].set_title(
        "Posterior entropy (nats): closed-loop prior divergence",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
    )
    # Print the two headline agreement/divergence deltas on the figure itself so
    # the caption's numbers are depicted (not just described): the matched-prior
    # agreement validates inference; the closed-loop divergence is policy-induced.
    exact_delta = run_metrics.get("pymdp_exact_inference_max_abs_delta")
    loop_delta = run_metrics.get("pymdp_reference_max_abs_posterior_delta")
    if isinstance(exact_delta, int | float) and isinstance(loop_delta, int | float):
        axes[1].annotate(
            "matched-prior agreement: "
            f"max abs delta {float(exact_delta):.2e}\n"
            "closed-loop divergence: "
            f"max abs delta {float(loop_delta):.2e}",
            xy=(0.015, 0.04),
            xycoords="axes fraction",
            ha="left",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
            color="#222222",
            bbox={
                "facecolor": "white",
                "edgecolor": "#BBBBBB",
                "alpha": 0.88,
                "pad": 2.5,
            },
        )
    # No axes[1] legend: it duplicated axes[0]'s (same labels, same anchor) and
    # its box overprinted the agreement/divergence delta annotations that are the
    # whole point of this panel. The shared series legend on axes[0] covers it.
    for idx, column in enumerate(q_pi_columns):
        axes[2].plot(
            t,
            [float(row[column]) for row in pymdp_trace],
            color=colors[idx % len(colors)],
            linewidth=1.2,
            label=column.replace("pymdp_q_pi_", "q_pi "),
        )
    for idx, column in enumerate(efe_columns):
        axes[2].plot(
            t,
            [float(row[column]) for row in pymdp_trace],
            color=colors[idx % len(colors)],
            linestyle="--",
            alpha=0.62,
            linewidth=1.2,
            label=column.replace("pymdp_neg_efe_", "neg-EFE "),
        )
    axes[2].set_xlabel("waypoint index")
    axes[2].set_ylabel("posterior\n/ neg-EFE")
    axes[2].set_title(
        "Policy posterior and neg-EFE surfaces",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
    )
    axes[2].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.34),
        fontsize=LEGEND_FONT_SIZE,
        borderaxespad=0.0,
        ncol=2,
        framealpha=0.86,
    )
    fig.suptitle(
        "Real pymdp agent lane vs reference filter",
        x=0.02,
        ha="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.03, 0.14, 0.82, 0.96))
    fig.savefig(path)
    plt.close(fig)


def _pymdp_diagnostics(
    pymdp_trace: list[dict[str, str]], path: Path, palette: dict[str, str]
) -> None:
    if not pymdp_trace:
        raise ValueError(
            "pymdp_diagnostics figure requires pymdp_trace.csv; set model.engine to 'both' "
            "and rerun the pipeline before generating figures"
        )
    t = np.array([int(row["t"]) for row in pymdp_trace])
    vfe = np.array([float(row["pymdp_vfe"]) for row in pymdp_trace])
    runtime = np.array([float(row["pymdp_step_runtime_ms"]) for row in pymdp_trace])
    efe_columns = [key for key in pymdp_trace[0] if key.startswith("pymdp_neg_efe_")]
    colors = [palette["blue"], palette["green"], palette["orange"], palette["purple"]]

    fig, axes = plt.subplots(3, 1, figsize=(12.8, 11.2), sharex=True)
    axes[0].plot(
        t, vfe, color=palette["blue"], linewidth=1.4, label="variational free energy"
    )
    axes[0].set_ylabel("VFE (nats)")
    axes[0].set_title(
        "Per-step variational free energy reported by pymdp",
        loc="left",
        fontsize=PANEL_HEADING_FONT_SIZE,
    )
    axes[0].legend(loc="lower right", fontsize=LEGEND_FONT_SIZE, framealpha=0.88)
    axes[1].semilogy(
        t,
        np.maximum(runtime, 1e-3),
        color=palette["orange"],
        linewidth=1.2,
        label="step runtime",
    )
    axes[1].axhline(
        float(np.median(runtime)),
        color=palette["gray"],
        linestyle="--",
        linewidth=0.9,
        label=f"median {np.median(runtime):.1f} ms",
    )
    axes[1].set_ylabel("runtime (ms, log)")
    axes[1].set_title(
        "Per-step wall time for the real pymdp lane",
        loc="left",
        fontsize=PANEL_HEADING_FONT_SIZE,
    )
    axes[1].legend(loc="upper right", fontsize=LEGEND_FONT_SIZE, framealpha=0.88)
    for idx, column in enumerate(efe_columns):
        axes[2].plot(
            t,
            [float(row[column]) for row in pymdp_trace],
            color=colors[idx % len(colors)],
            linewidth=1.5,
            label=column.replace("pymdp_neg_efe_", ""),
        )
    axes[2].set_xlabel("waypoint index")
    axes[2].set_ylabel("neg-EFE per policy")
    axes[2].set_title(
        "Expected free energy per timestep per policy",
        loc="left",
        fontsize=PANEL_HEADING_FONT_SIZE,
    )
    axes[2].legend(loc="upper right", fontsize=LEGEND_FONT_SIZE, framealpha=0.88)
    fig.suptitle(
        "pymdp agent diagnostics",
        fontsize=CANVAS_TITLE_FONT_SIZE,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.1)
    fig.savefig(path)
    plt.close(fig)
