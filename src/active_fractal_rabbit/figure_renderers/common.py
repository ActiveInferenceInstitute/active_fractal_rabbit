"""Label, summary and smoothing helpers shared across figure families."""

from __future__ import annotations

import numpy as np

from ..figure_style import SMALL_LABEL_FONT_SIZE


def _clean_label(value: object, *, width: int = 22) -> str:
    text = str(value).replace("_", " ")
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return "\n".join(lines)


def _model_axis_label(value: object, *, width: int = 24) -> str:
    normalized = str(value).strip().lower().replace("_", " ").replace("-", " ")
    overrides = {
        "higher order backoff markov": "backoff Markov",
        "multi horizon recency": "multi-horizon recency",
        "return boosted markov": "return-boost Markov",
        "first order markov": "first-order Markov",
        "online base rate": "online base rate",
        "switching noise hmm": "switching HMM",
        "precision return aif": "precision-return AIF",
        "soft filter aif ref": "soft filter",
        "mlp next cell": "MLP next-cell",
    }
    return overrides.get(normalized, _clean_label(value, width=width))


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0 or window <= 1:
        return values
    bounded = min(window, int(values.size))
    kernel = np.ones(bounded, dtype=float)
    summed = np.convolve(values, kernel, mode="same")
    counts = np.convolve(np.ones_like(values, dtype=float), kernel, mode="same")
    return summed / np.maximum(counts, 1.0)


def _direct_line_label(axis, x: float, y: float, label: str, color: str) -> None:
    axis.annotate(
        label,
        xy=(x, y),
        xytext=(8, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=SMALL_LABEL_FONT_SIZE,
        color=color,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.74, "pad": 1.5},
        clip_on=False,
    )


def _fmt_stat(value: object, digits: int = 3) -> str:
    if not isinstance(value, int | float) or not np.isfinite(float(value)):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _config_group(config: dict[str, object], name: str) -> dict[str, object]:
    if not isinstance(config, dict):
        return {}
    direct = config.get(name)
    if isinstance(direct, dict):
        return direct
    inference = config.get("inference")
    if isinstance(inference, dict):
        nested = inference.get(name)
        if isinstance(nested, dict):
            return nested
    return {}


def _fmt_delta(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2e}"


def _fmt_plain(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"
