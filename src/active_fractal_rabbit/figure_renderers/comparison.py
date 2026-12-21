"""Predictive candidate admission and performance under noise."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

from ..figure_style import (
    ANNOTATION_FONT_SIZE,
    LEGEND_FONT_SIZE,
    METRIC_FONT_SIZE,
    SMALL_LABEL_FONT_SIZE,
    TICK_FONT_SIZE,
)
from ..model_comparison import PAIRED_LABELS
from .common import _clean_label, _fmt_stat, _model_axis_label


def _aif_deepening_candidates(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = summary.get("rows") if isinstance(summary.get("rows"), list) else []
    rows = [row for row in rows if isinstance(row, dict)]
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    if not rows:
        ax.text(
            0.5,
            0.5,
            "AIF deepening audit unavailable",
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

    rows = sorted(
        rows,
        key=lambda row: (
            str(row.get("protocol_status")) != "scored_predictive_candidate"
        ),
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for x, label in (
        (0.035, "SURFACE"),
        (0.260, "ADMISSION"),
        (0.485, "EVIDENCE"),
        (0.745, "NEXT GATE"),
    ):
        ax.text(
            x,
            0.91,
            label,
            transform=ax.transAxes,
            fontsize=ANNOTATION_FONT_SIZE,
            color=palette.get("gray", "#595959"),
            fontweight="bold",
            va="bottom",
        )
    for idx, row in enumerate(rows):
        y_top = 0.86 - idx * 0.245
        protocol = str(row.get("protocol_status", "unknown"))
        scored = protocol == "scored_predictive_candidate"
        accent = (
            palette.get("blue", "#0072B2") if scored else palette.get("gray", "#777777")
        )
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.01, y_top - 0.19),
                0.98,
                0.19,
                transform=ax.transAxes,
                boxstyle="round,pad=0.008,rounding_size=0.012",
                facecolor="#F8F8F6",
                edgecolor="#CCCCCC",
                linewidth=0.9,
            )
        )
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.012, y_top - 0.188),
                0.012,
                0.186,
                transform=ax.transAxes,
                boxstyle="round,pad=0.001,rounding_size=0.005",
                facecolor=accent,
                edgecolor=accent,
            )
        )
        candidate_id = str(row.get("candidate_id", "?"))
        candidate = {
            "online_adaptation": "online transition\nadaptation",
            "factorial_matched_prior_tensor_provenance": "factorial tensor\nprovenance",
            "multiscale_soft_belief_backoff": "multiscale belief\nbackoff",
        }.get(candidate_id, _clean_label(candidate_id, width=18))
        ax.text(
            0.035,
            y_top - 0.09,
            candidate,
            transform=ax.transAxes,
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            va="center",
        )
        admission = (
            "SCORED\npredictive candidate"
            if scored
            else "AUDIT ONLY\nno predictive score"
        )
        ax.text(
            0.260,
            y_top - 0.09,
            admission,
            transform=ax.transAxes,
            fontsize=ANNOTATION_FONT_SIZE,
            color=accent,
            fontweight="bold",
            va="center",
        )
        if row.get("candidate_id") == "online_adaptation":
            total = int(row.get("realization_count", 0) or 0)
            evidence = (
                f"gain vs fixed: {_fmt_stat(row.get('adaptive_improvement_nats'), 3)} nats\n"
                f"CI clears fixed: {row.get('beats_fixed_ci_count', 0)}/{total}\n"
                f"CI clears base rate: {row.get('beats_fair_ci_count', 0)}/{total}"
            )
        elif row.get("candidate_id") == "multiscale_soft_belief_backoff":
            evidence = "local regime gate: no\nglobal SOTA gate: no"
        else:
            evidence = "provenance: present\nmatched prior: passed"
        ax.text(
            0.485,
            y_top - 0.09,
            evidence,
            transform=ax.transAxes,
            fontsize=ANNOTATION_FONT_SIZE,
            va="center",
        )
        next_gate = {
            "online_adaptation": "Broaden switching regimes;\nclose the base-rate gap",
            "factorial_matched_prior_tensor_provenance": (
                "Implement a locked-split\npredictive Candidate"
            ),
            "multiscale_soft_belief_backoff": (
                "Enter the Candidate roster;\nbeat the strongest\nfair baseline"
            ),
        }.get(
            candidate_id,
            _clean_label(
                row.get("next_required_step", "protocol candidate needed"), width=28
            ),
        )
        ax.text(
            0.745,
            y_top - 0.09,
            next_gate,
            transform=ax.transAxes,
            fontsize=ANNOTATION_FONT_SIZE,
            va="center",
        )
    scored_count = int(summary.get("scored_protocol_candidate_count", 0) or 0)
    ax.set_title(
        (
            "AIF deepening: online adaptation now scores; promotion still requires a fair-baseline win"
            if scored_count
            else "AIF deepening surfaces are audit-only until they score as locked predictive candidates"
        ),
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.text(
        0.50,
        0.030,
        " | ".join(
            [
                f"status: {str(summary.get('status', 'unavailable')).replace('_', ' ')}",
                f"scored candidates: {summary.get('scored_protocol_candidate_count', 0)}",
                f"promotion gate: {'cleared' if summary.get('predictive_gate_clears') else 'blocked'}",
            ]
        ),
        ha="center",
        va="bottom",
        fontsize=ANNOTATION_FONT_SIZE,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.88, "pad": 4.0},
    )
    fig.savefig(path)
    plt.close(fig)


def _model_comparison_under_noise(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    """Rank next-cell losses and show the direction of a matched paired contrast."""

    def _model_group(row: dict[str, object]) -> str:
        group = str(row.get("group", ""))
        return "belief_marginalizing" if group == "belief_marginalising" else group

    rows = summary.get("leaderboard") or []
    fig, ax = plt.subplots(figsize=(13.4, 10.0))
    if not isinstance(rows, list) or not rows:
        ax.text(
            0.5,
            0.5,
            "model comparison unavailable",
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

    # best loss at the top: reverse so rank 1 is highest on the y-axis
    ordered = sorted(rows, key=lambda r: float(r.get("mean_loss", 9.0)), reverse=True)
    group_color = {
        "active_inference": palette.get("green", "#2e8b57"),
        "belief_marginalizing": palette.get("blue", "#2c6fbb"),
        "point_estimate": palette.get("orange", "#e08a1e"),
        "raw_observation_or_frequency": palette.get("gray", "#888888"),
    }
    group_label = {
        "active_inference": "active inference (marginalizes belief)",
        "belief_marginalizing": "belief-marginalizing (HMM, particle)",
        "point_estimate": "point estimate (MAP)",
        "raw_observation_or_frequency": "raw observation / frequency",
    }
    y = np.arange(len(ordered))
    losses = [float(r.get("mean_loss", 0.0)) for r in ordered]
    colors = [
        group_color.get(_model_group(r), palette.get("gray", "#888888"))
        for r in ordered
    ]
    labels = [_model_axis_label(r.get("candidate", "?"), width=26) for r in ordered]
    ax.barh(y, losses, color=colors, edgecolor="#111111", linewidth=0.5, zorder=2)
    chance_loss = summary.get("chance_loss_nats")
    if isinstance(chance_loss, int | float) and np.isfinite(float(chance_loss)):
        chance_loss = float(chance_loss)
        chance_cells = round(float(np.exp(chance_loss)))
        ax.axvline(
            chance_loss,
            color=palette.get("gray", "#888888"),
            linestyle="--",
            linewidth=1.1,
            zorder=1,
        )
        ax.annotate(
            f"uniform-chance next-cell loss\nln {chance_cells} = {chance_loss:.2f} nats",
            xy=(chance_loss, 0.12),
            xycoords=("data", "axes fraction"),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color=palette.get("gray", "#595959"),
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
        )
    belief_ys = [
        int(yi)
        for yi, row in zip(y, ordered)
        if _model_group(row) in {"active_inference", "belief_marginalizing"}
    ]
    if belief_ys:
        y_low = min(belief_ys) - 0.45
        y_high = max(belief_ys) + 0.45
        ax.axhspan(
            y_low, y_high, color=palette.get("green", "#009E73"), alpha=0.07, zorder=0
        )
        # RedTeam fix #4: anchor clear of both the belief-family bar tips and
        # their per-row "top-1=" labels (drawn just past each bar tip below,
        # measured at ~belief_bar_max + max(losses)*0.14 wide) and clear of the
        # top-right gap-summary stats box, which occupies the upper portion of
        # this same row span. Biasing the y-anchor toward the lower rows of
        # the span keeps it under the stats box while the x push clears the
        # top-1 label text.
        belief_bar_max = max(losses[yi] for yi in belief_ys)
        label_x = belief_bar_max + max(losses) * 0.22
        label_y = y_low + (y_high - y_low) * 0.28
        ax.text(
            label_x,
            label_y,
            f"belief family\n gap to best non-belief: {_fmt_stat(summary.get('belief_vs_nonbelief_gap'))} nats",
            ha="left",
            va="center",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            color="#222222",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2.0},
            zorder=4,
        )
    # CI whiskers where available
    for yi, r in zip(y, ordered):
        lo, hi = r.get("loss_ci_low"), r.get("loss_ci_high")
        if lo is not None and hi is not None:
            ax.plot(
                [float(lo), float(hi)],
                [yi, yi],
                color="#111111",
                lw=1.0,
                alpha=0.7,
                zorder=3,
            )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=TICK_FONT_SIZE)
    ax.set_xlabel(
        "Mean next-cell loss in nats (lower is better). Whiskers show marginal bootstrap 95% intervals.",
        fontsize=METRIC_FONT_SIZE,
    )
    x_max = max(
        max(losses) if losses else 1.0,
        float(chance_loss) if isinstance(chance_loss, float) else 0.0,
    )
    ax.set_xlim(0.0, x_max * 1.10)
    best_nonbelief = summary.get("best_nonbelief_loss")
    if isinstance(best_nonbelief, int | float) and np.isfinite(float(best_nonbelief)):
        ax.axvline(
            float(best_nonbelief),
            color=palette.get("gray", "#888888"),
            linestyle=":",
            linewidth=1.2,
            zorder=1,
        )
        # Label the boundary VERTICALLY, riding alongside its own dotted line,
        # instead of a horizontal label that drifted across the bottom bars (F6-26).
        # Anchored a data-space margin to the right of the line itself (rather
        # than a fixed few-point offset) so the rotated text clears the CI
        # whisker caps of the bars nearest the boundary, which can extend past
        # the line on either side (LOW-26: label crossed the "MLP next-cell"
        # and "hard filter" whisker ticks when anchored right on the line).
        boundary_label_x = float(best_nonbelief) + max(losses) * 0.07
        ax.annotate(
            "best non-belief boundary",
            xy=(boundary_label_x, 0.5),
            xycoords=("data", "axes fraction"),
            xytext=(3, 0),
            textcoords="offset points",
            rotation=90,
            ha="left",
            va="center",
            fontsize=SMALL_LABEL_FONT_SIZE,
            color=palette.get("gray", "#595959"),
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
        )
    eps = summary.get("eps")
    aif_rank = summary.get("aif_rank")
    n_methods = summary.get("n_methods", len(ordered))
    direction = PAIRED_LABELS.get(
        summary.get("paired_direction"), PAIRED_LABELS["unavailable"]
    )
    lo, hi = (
        summary.get(f"aif_vs_strongest_non_aif_paired_ci_{side}")
        for side in ("low", "high")
    )
    paired_label = (
        f"[{_fmt_stat(lo, 6)}, {_fmt_stat(hi, 6)}]"
        if lo is not None
        and hi is not None
        and direction != PAIRED_LABELS["unavailable"]
        else "unavailable"
    )
    disjoint = summary.get("aif_marginal_ci_disjoint_from_next_belief")
    marginal_label = {True: "disjoint", False: "overlap", None: "unavailable"}[disjoint]
    ax.set_title(
        f"Next-cell loss under synthetic reporting noise (eps={eps})   ·   AIF rank {aif_rank}/{n_methods}\n"
        f"Strongest non-AIF minus AIF, paired by traveller ({direction})",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
        pad=10,
    )
    # mark the AIF candidate bar
    for idx, (yi, r) in enumerate(zip(y, ordered)):
        if str(r.get("group")) == "active_inference" and int(r.get("rank", 0)) == 1:
            # Sit the rank marker ABOVE the bar so it no longer overprints the
            # "top-1=" label drawn just below the same bar tip (F6-26).
            ax.text(
                float(r["mean_loss"]),
                yi + 0.30,
                "  Shared first place"
                if len(summary.get("leader_methods", [])) > 1
                else "  #1 point estimate",
                va="bottom",
                ha="left",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color=group_color["active_inference"],
                fontweight="bold",
            )
        rank = (
            int(r.get("rank", idx + 1)) if str(r.get("rank", "")).isdigit() else idx + 1
        )
        if rank <= 4 and isinstance(r.get("top1_accuracy"), int | float):
            bar_tip = float(r.get("mean_loss", 0.0))
            top1_label_x = bar_tip + max(losses) * 0.012
            top1_ha = "left"
            top1_color = "#333333"
            # Guard against straddling the "best non-belief boundary" dotted
            # line and its rotated label: the top-4 rows sit close enough to
            # best_nonbelief that the outside-the-bar placement lets the
            # "top-1=" text overrun the line (F6-27). The corridor between
            # the line and the "belief family" gap-box (~0.37 nats wide) is
            # narrower than the rendered label (~0.50 nats), so no outside
            # position clears both — draw the label inside the bar instead
            # (right-aligned on the bar tip, white on the bar's own color),
            # which always has room since the bar spans 0..bar_tip.
            if (
                isinstance(best_nonbelief, int | float)
                and np.isfinite(float(best_nonbelief))
                and top1_label_x > float(best_nonbelief) - max(losses) * 0.20
            ):
                top1_label_x = bar_tip - max(losses) * 0.01
                top1_ha = "right"
                top1_color = "white"
            ax.text(
                top1_label_x,
                yi - 0.28,
                f"top-1={_fmt_stat(r.get('top1_accuracy'))}",
                va="center",
                ha=top1_ha,
                fontsize=ANNOTATION_FONT_SIZE,
                color=top1_color,
                fontweight="bold" if top1_ha == "right" else "normal",
            )
    ax.text(
        0.985,
        0.98,
        "\n".join(
            [
                f"belief vs non-belief gap={_fmt_stat(summary.get('belief_vs_nonbelief_gap'))} nats",
                f"non-AIF − AIF = {_fmt_stat(summary.get('aif_vs_strongest_non_aif_gap'), 6)} nats",
                f"paired interval = {paired_label}",
                f"top-belief marginal intervals {marginal_label}",
            ]
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=ANNOTATION_FONT_SIZE,
        color="#222222",
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.86, "pad": 4.0},
    )
    seen: list[str] = []
    handles = []
    for r in ordered:
        g = _model_group(r)
        if g not in seen:
            seen.append(g)
            handles.append(
                patches.Patch(
                    facecolor=group_color.get(g, "#888888"),
                    edgecolor="#111111",
                    label=group_label.get(g, g),
                )
            )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        fontsize=LEGEND_FONT_SIZE,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)
