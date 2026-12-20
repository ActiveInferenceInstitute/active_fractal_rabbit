"""Compare reference policy scores, posterior weights and recorded choices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from ..figure_style import (
    LEGEND_FONT_SIZE,
    PANEL_HEADING_FONT_SIZE,
    SMALL_LABEL_FONT_SIZE,
)
from .common import _clean_label


@dataclass(frozen=True)
class _PolicySummary:
    controls: tuple[str, ...]
    reports: int
    tied_reports: int
    max_spread: float
    scores: np.ndarray
    entropy: np.ndarray
    divergence: np.ndarray
    weights: np.ndarray
    selection: np.ndarray | None


def _policy_summary(
    rows: list[dict[str, str]], metrics: dict[str, object]
) -> _PolicySummary:
    """Use the actual choice metric. Rounding a trace can create apparent ties."""
    if not rows:
        raise ValueError("policy trace is empty")
    controls = tuple(
        key.removeprefix("proxy_score_")
        for key in rows[0]
        if key.startswith("proxy_score_")
    )
    if not controls:
        raise ValueError("policy trace has no proxy scores")

    def matrix(prefix: str) -> np.ndarray:
        try:
            values = np.array(
                [[float(row[prefix + control]) for control in controls] for row in rows]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"missing or invalid policy trace column for {prefix}"
            ) from exc
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite policy trace column for {prefix}")
        return values

    scores = matrix("proxy_score_")
    entropy = matrix("predictive_entropy_")
    divergence = matrix("preference_divergence_")
    weights = matrix("policy_posterior_")
    # The writer rounds to 12 significant digits. Allow rounding in arithmetic
    # checks, but never use a tolerance to count recorded ties.
    if not np.allclose(entropy + divergence, scores, rtol=1e-10, atol=1e-12):
        raise ValueError("policy trace components disagree with total scores")
    if np.any(weights < 0) or not np.allclose(
        weights.sum(axis=1), 1, rtol=0, atol=1e-10
    ):
        raise ValueError("policy posterior must be a probability distribution")
    spread = np.ptp(scores, axis=1)
    selection = None
    exploration = metrics.get("policy_exploration_selected_fraction")
    if (
        set(controls) == {"empirical_continuation", "high_entropy_exploration"}
        and exploration is not None
    ):
        if not isinstance(exploration, int | float) or not 0 <= exploration <= 1:
            raise ValueError("invalid exploration selection fraction")
        selection = np.array(
            [
                exploration
                if control == "high_entropy_exploration"
                else 1.0 - exploration
                for control in controls
            ]
        )
    return _PolicySummary(
        controls=controls,
        reports=len(rows),
        tied_reports=int(np.count_nonzero(spread == 0)) if len(controls) > 1 else 0,
        max_spread=float(spread.max()),
        scores=scores.mean(axis=0),
        entropy=entropy.mean(axis=0),
        divergence=divergence.mean(axis=0),
        weights=weights.mean(axis=0),
        selection=selection,
    )


def _policy_proxy(
    rows: list[dict[str, str]],
    path: Path,
    palette: dict[str, str],
    *,
    metrics: dict[str, object] | None = None,
) -> None:
    summary = _policy_summary(rows, metrics or {})
    n = len(summary.controls)
    y = np.arange(n)
    names = [
        _clean_label(name.replace("_", " ").capitalize(), width=18)
        for name in summary.controls
    ]
    fig, (score, weight) = plt.subplots(2, 1, figsize=(12.4, 5.4 + n * 1.35))
    fig.subplots_adjust(left=0.22, right=0.95, top=0.77, bottom=0.16, hspace=0.90)
    for axis in (score, weight):
        axis.set_yticks(y, names)
        axis.set_ylim(n - 0.5, -0.5)
        axis.set_axisbelow(True)
        axis.grid(axis="x")
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0, pad=12)

    title = "Reference policy scores and posterior weights"
    if summary.tied_reports == summary.reports:
        title = "The recorded proxy scores tie at every report"
    subtitle = f"{summary.reports:,} synthetic reports"
    if n > 1:
        subtitle += (
            f"    •    {summary.tied_reports:,} ties at CSV precision"
            f"    •    Maximum score spread {summary.max_spread:.4g} nats"
        )
    fig.text(0.035, 0.98, title, va="top", weight="bold", fontsize=22)
    fig.text(
        0.035, 0.92, subtitle, va="top", color="#475467", fontsize=SMALL_LABEL_FONT_SIZE
    )
    score.set_title(
        "Mean score (nats)", loc="left", pad=12, fontsize=PANEL_HEADING_FONT_SIZE
    )
    score.barh(
        y,
        summary.entropy,
        height=0.55,
        color=palette["blue"],
        label="Predictive entropy",
    )
    score.barh(
        y,
        summary.divergence,
        height=0.55,
        left=summary.entropy,
        color=palette["orange"],
        label="Preference divergence",
    )
    limit = max(float(summary.scores.max()), 1e-12)
    score.set_xlim(0, limit * 1.16)
    for i, (h, d, total) in enumerate(
        zip(summary.entropy, summary.divergence, summary.scores, strict=True)
    ):
        for anchor, value, color in [(h / 2, h, "white"), (h + d / 2, d, "#222222")]:
            if value > limit * 0.16:
                score.text(
                    anchor,
                    i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=SMALL_LABEL_FONT_SIZE,
                )
        score.annotate(
            f"{total:.3f}",
            xy=(total, i),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            weight="bold",
            fontsize=SMALL_LABEL_FONT_SIZE,
        )

    weight.set_title(
        "Policy weights and choices"
        if summary.selection is not None
        else "Policy weights",
        loc="left",
        pad=12,
        fontsize=PANEL_HEADING_FONT_SIZE,
    )
    offset = 0.16 if summary.selection is not None else 0
    series = [(summary.weights, -offset, palette["blue"], "Mean posterior")]
    if summary.selection is not None:
        series.append((summary.selection, offset, palette["green"], "Selection share"))
    for values, delta, color, label in series:
        bars = weight.barh(
            y + delta, values, height=0.26 if offset else 0.55, color=color, label=label
        )
        weight.bar_label(
            bars,
            labels=[f"{v:.1%}" for v in values],
            padding=6,
            fontsize=SMALL_LABEL_FONT_SIZE,
        )
    weight.set_xticks(np.linspace(0, 1, 5))
    weight.set_xlim(0, 1.16)
    weight.xaxis.set_major_formatter(PercentFormatter(1))
    for axis in (score, weight):
        axis.legend(
            ncols=2,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.0),
            borderaxespad=0,
            handlelength=1.1,
            columnspacing=1,
            fontsize=LEGEND_FONT_SIZE,
        )
    note = "The trace records rounded scores and posterior weights for each control."
    if summary.selection is not None:
        note = "Selection shares use the recorded exploration rate. Rounded scores can hide small differences."
        if summary.tied_reports == summary.reports and summary.selection[0] == 1:
            note = "The filter always selected the first control, as its tie rule predicts for equal scores."
    fig.text(
        0.035, 0.028, note, va="bottom", fontsize=SMALL_LABEL_FONT_SIZE, color="#475467"
    )
    fig.savefig(path)
    plt.close(fig)
