"""Synthetic defensive integrity checks with paired past-only and clean-fit protocols."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from .anomaly import detection_auc, novelty_baseline
from .figure_style import (
    LEGEND_FONT_SIZE,
    SMALL_LABEL_FONT_SIZE,
    editorial_palette,
    manuscript_rcparams,
)
from .fractalrabbit import waypoint_sha256
from .hardened_anomaly import markov_surprise_baseline
from .inference import run_fixed_transition_baseline
from .prequential_integrity import reported_prefix_surprise
from .pomdp import build_pomdp
from .types import ObservationSequence

POISONING_ROBUSTNESS_SCHEMA = "active-fractal-rabbit-poisoning-robustness-v1"
_MODES = ("teleport", "label_flip", "drift")
_MID = 1 / 6


def _coord(state: int, grid: int) -> tuple[int, int]:
    return state % grid, state // grid


def poison_stream(
    sequence: ObservationSequence, fraction: float, seed: int, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Alter non-start cells. The historical drift key means a cyclic column shift."""

    cells = np.asarray(sequence.spatial_states, dtype=int)
    first = np.asarray(sequence.is_first_observation, dtype=bool)
    n_states = int(sequence.num_spatial_states)
    grid = int(sequence.spatial_bins)
    if grid * grid != n_states:
        raise ValueError("poisoning stressors require square grid metadata")
    non_first = np.where(~first)[0]
    rng = np.random.default_rng(seed)
    count = max(3, int(fraction * len(non_first)))
    steps = rng.choice(non_first, count, replace=False)
    poisoned = cells.copy()
    for step in steps:
        cell = int(cells[step])
        if mode == "teleport":
            distances = [
                abs(_coord(cell, grid)[0] - _coord(b, grid)[0])
                + abs(_coord(cell, grid)[1] - _coord(b, grid)[1])
                for b in range(n_states)
            ]
            poisoned[step] = int(np.argmax(distances))
        elif mode == "label_flip":
            poisoned[step] = int(rng.choice([c for c in range(n_states) if c != cell]))
        elif mode == "drift":
            cx, cy = _coord(cell, grid)
            poisoned[step] = (cx + 1) % grid + cy * grid
        else:
            raise ValueError(f"unknown poison mode: {mode}")
    labels = np.zeros(len(cells), dtype=bool)
    labels[steps] = True
    return poisoned, labels


def _clean_fit_surprise(sequence, cells, model) -> np.ndarray:
    """Retain the prior full-clean-stream protocol as a separate sensitivity analysis."""
    damaged = dataclasses.replace(sequence, spatial_states=cells)
    # Uniform preferences always select the first declared transition. This
    # path is checked against the full filter on identical damaged reports.
    return run_fixed_transition_baseline(
        model, damaged, model.control_names[0]
    ).predictive_loss


def _ci(values: np.ndarray) -> list[float]:
    """Central seed percentiles, retained under the original artifact field names."""
    return np.percentile(values, [2.5, 97.5]).tolist()


def _direction(reference, comparator, *, otherwise):
    if reference[0] > comparator[1]:
        return "reference_above"
    if comparator[0] > reference[1]:
        return "markov_above"
    return otherwise


def _row(records: list[tuple[float, ...]], column: int) -> dict:
    scores = np.asarray(records)
    vfe, markov, novelty = scores[:, column], scores[:, 2], scores[:, 3]
    delta = vfe - markov
    vfe_bounds, markov_bounds, delta_bounds = map(_ci, (vfe, markov, delta))
    marginal = _direction(vfe_bounds, markov_bounds, otherwise="overlap")
    paired = _direction(delta_bounds, (0, 0), otherwise="includes_zero")
    return {
        "vfe_auc_mean": float(vfe.mean()),
        "vfe_auc_ci": vfe_bounds,
        "markov_auc_mean": float(markov.mean()),
        "markov_auc_ci": markov_bounds,
        "novelty_auc_mean": float(novelty.mean()),
        "ci_separated_vs_chance": vfe_bounds[0] > 0.5,
        "marginal_direction": marginal,
        "ci_separated_vs_markov": marginal == "reference_above",
        "vfe_minus_markov_delta_mean": float(delta.mean()),
        "vfe_minus_markov_delta_ci": delta_bounds,
        "paired_direction": paired,
        "vfe_paired_advantage": paired == "reference_above",
        "paired_auc_by_seed": scores[:, [column, 2]].tolist(),
    }


def _control(scores, labels, mask, n_null, seed, *, mode, power=False):
    """Check score ranking on a single injection seed at the middle rate."""
    scores = scores.copy()
    if power:
        scores[labels] += 2.0
    real = detection_auc(scores, labels, mask)
    n_positive = int(labels[mask].sum())
    candidates = np.flatnonzero(mask)
    nulls = []
    for draw in range(n_null):
        rng = np.random.default_rng(seed + (20000 if power else 10000) + draw)
        shuffled = np.zeros_like(labels, dtype=bool)
        shuffled[rng.choice(candidates, n_positive, replace=False)] = True
        nulls.append(detection_auc(scores, shuffled, mask))
    null = np.asarray(nulls)
    p95 = float(np.percentile(null, 95))
    result = {
        "seed": seed,
        "rate": _MID,
        "mode": mode,
        "real_auc": float(real),
        "null_auc_by_draw": null.tolist(),
        "null_p95": p95,
        "gate_passed": bool(real > p95),
    }
    if power:
        result["injected_spike_nats"] = 2.0
    else:
        # Include the observed assignment in the Monte Carlo tail probability.
        # The original gate still compares the score to the shuffled percentile.
        exceedances = int(np.count_nonzero(null >= real))
        result.update(
            null_mean=float(null.mean()),
            null_exceedances=exceedances,
            empirical_tail_fraction=exceedances / n_null,
            p_value=(exceedances + 1) / (n_null + 1),
            p_value_method="monte_carlo_plus_one",
        )
    return result


def _decisions(per_mode, structure_null, power_check):
    mid = f"{_MID:.4f}"
    gross, moderate, drift = [
        per_mode[m][mid]["ci_separated_vs_markov"] for m in _MODES
    ]
    label = per_mode["label_flip"][mid]["ci_separated_vs_chance"]
    verdict = "poisoning_detection_regime_changed"
    if gross and moderate:
        verdict = (
            "all_three_separate_at_mid_rate"
            if drift
            else "gross_and_moderate_poisoning_detected_subtle_is_null"
        )
    elif gross and label and not drift:
        verdict = (
            "gross_poisoning_detected_label_flip_not_markov_separated_subtle_is_null"
        )
    return {
        "per_mode": per_mode,
        "structure_null": structure_null,
        "power_check": power_check,
        "gross_poisoning_detected": gross,
        "label_flip_detected_above_chance": label,
        "label_flip_not_markov_separated": label and not moderate,
        "moderate_poisoning_detected": moderate,
        # The original key means the one-sided reference gate did not clear.
        # Read marginal_direction to distinguish overlap from a Markov win.
        "subtle_drift_is_null_vs_markov": not drift,
        "integrity_gate_passed": (
            gross
            and moderate
            and power_check["gate_passed"]
            and all(structure_null[m]["gate_passed"] for m in _MODES)
        ),
        "verdict": verdict,
    }


def run_poisoning_robustness(
    sequence: ObservationSequence,
    *,
    smoothing: float,
    lane: str = "unspecified",
    fractions: tuple[float, ...] = (1 / 12, 1 / 6, 1 / 4, 1 / 3),
    n_seeds: int = 12,
    n_null: int = 40,
    seed: int = 0,
) -> dict[str, object]:
    """Pair the two training protocols with identical damage, controls and thresholds."""
    if lane not in {"fixture", "external", "unspecified"}:
        raise ValueError("invalid integrity lane")
    keys = [f"{rate:.4f}" for rate in fractions]
    if (
        _MID not in fractions
        or len(set(keys)) != len(keys)
        or any(not 0 < f < 1 for f in fractions)
    ):
        raise ValueError(
            "rates must include 1/6 and have distinct four-decimal keys in (0,1)"
        )
    if n_seeds < 1 or n_null < 1:
        raise ValueError("n_seeds and n_null must be positive")
    first = np.asarray(sequence.is_first_observation, dtype=bool)
    mask = ~first
    if mask.sum() <= 3:
        raise ValueError("need both labelled and unlabelled non-start reports")
    clean_model = build_pomdp(sequence, smoothing)
    protocols = tuple({"per_mode": {}, "structure_null": {}} for _ in range(2))
    for mode in _MODES:
        for result in protocols:
            result["per_mode"][mode] = {}
        for fraction, key in zip(fractions, keys, strict=True):
            records = []
            for offset in range(n_seeds):
                cells, labels = poison_stream(sequence, fraction, seed + offset, mode)
                past = reported_prefix_surprise(sequence, cells, smoothing)
                privileged = _clean_fit_surprise(sequence, cells, clean_model)
                markov = markov_surprise_baseline(
                    cells, first, sequence.num_spatial_states, smoothing
                )
                novelty = novelty_baseline(cells, first)
                records.append(
                    tuple(
                        float(detection_auc(t, labels, mask))
                        for t in (past, privileged, markov, novelty)
                    )
                )
                if fraction == _MID and offset == 0:
                    for result, score in zip(
                        protocols, (past, privileged), strict=True
                    ):
                        result["structure_null"][mode] = _control(
                            score, labels, mask, n_null, seed, mode=mode
                        )
                        if mode == "teleport":
                            result["power_check"] = _control(
                                score, labels, mask, n_null, seed, mode=mode, power=True
                            )
            for column, result in enumerate(protocols):
                result["per_mode"][mode][key] = _row(records, column)
    primary, clean = (_decisions(**data) for data in protocols)
    return {
        "schema": POISONING_ROBUSTNESS_SCHEMA,
        "status": "completed",
        "protocol": "reported_prefix_v1",
        "lane": lane,
        "observations_sha256": waypoint_sha256(sequence.observations),
        "seed_order": list(range(seed, seed + n_seeds)),
        "n_null": n_null,
        "mid_rate": _MID,
        "n_scored": int(mask.sum()),
        "smoothing": float(smoothing),
        **primary,
        "clean_fit_sensitivity": clean,
        "combined_integrity_gate_passed": (
            primary["integrity_gate_passed"] and clean["integrity_gate_passed"]
        ),
        "caveat": (
            "Synthetic only. DEFENSIVE checks pair teleport, label-flip and cyclic horizontal shift "
            "(drift) draws across protocols. Both primary models learn from earlier reported cells "
            "in stored traveller order. Only the reference sees time, burst and speed categories "
            "derived from clean reports. Discretization precedes corruption. The clean-fit sensitivity "
            "trains the reference on all undamaged reports, including future rows. The benchmark "
            "requires both protocols to pass. Central seed percentiles describe perturbations of one "
            "stream. A failed reference gate can mean overlap or higher Markov scores. Controls use "
            "only the first seed at the middle rate. The teleport spike checks score ranking and "
            "cannot establish detector power or real-world performance."
        ),
    }


def _draw_protocol_ranges(ax, summary, palette):
    """Compare marginal seed ranges at the predeclared rate on a common scale."""
    mid = f"{summary['mid_rate']:.4f}"
    modes = ["Teleport", "Label flip", "Cyclic shift"]
    centers = np.arange(len(modes))[::-1]
    series = [
        (summary, "vfe", "Reported prefix", "blue", "o"),
        (summary, "markov", "Markov", "ink", "s"),
        (summary["clean_fit_sensitivity"], "vfe", "Full clean fit", "red", "D"),
    ]
    lower = 0.4
    for i, (protocol, metric, name, color, marker) in enumerate(series):
        rows = [protocol["per_mode"][m][mid] for m in _MODES]
        values = [r[f"{metric}_auc_mean"] for r in rows]
        lo, hi = np.array([r[f"{metric}_auc_ci"] for r in rows]).T
        lower = min(lower, float(min(lo)) - 0.02)
        positions = centers + (1 - i) * 0.23
        ax.hlines(positions, lo, hi, color=palette[color], lw=3)
        ax.scatter(
            values,
            positions,
            color=palette[color],
            marker=marker,
            label=name,
            s=80,
            zorder=3,
        )
    ax.axvline(0.5, ls=":", color=palette["gray"])
    ax.set(
        xlim=(lower, 1.01),
        ylim=(-0.5, 2.5),
        yticks=centers,
        yticklabels=modes,
        xlabel="Detection AUC  ·  chance = 0.5",
    )
    ax.set_title("A    One report in six changed", loc="left", pad=48)
    ax.grid(axis="x")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=3,
        borderaxespad=0,
        fontsize=LEGEND_FONT_SIZE,
    )


def _draw_protocol_gaps(ax, summary, palette):
    """Show paired AUC differences without pooling across rates or protocols."""
    colors = ["blue", "green", "red"]
    labels = ["Teleport", "Label flip", "Cyclic shift"]
    for mode, label, color, marker in zip(
        _MODES, labels, colors, ("o", "s", "D"), strict=True
    ):
        rows = summary["per_mode"][mode]
        rates = sorted(rows, key=float)
        means = [rows[k]["vfe_minus_markov_delta_mean"] for k in rates]
        lo, hi = np.array([rows[k]["vfe_minus_markov_delta_ci"] for k in rates]).T
        x = [100 * float(k) for k in rates]
        ax.vlines(x, lo, hi, color=palette[color], lw=2.5)
        ax.plot(x, means, marker=marker, color=palette[color], label=label)
    ax.axhline(0, ls=":", color=palette["ink"])
    ax.set_xticks(x, [f"{rate:.1f}%" for rate in x])
    ax.set(ylabel="AUC difference", xlabel="Fraction of non-initial reports changed")
    ax.set_title("B    Reported prefix minus Markov", loc="left", pad=46)
    ax.grid(axis="y")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=3,
        borderaxespad=0,
        fontsize=LEGEND_FONT_SIZE,
    )


def _draw_shuffle_controls(ax, summary):
    """The positive control is applied only to the first teleport draw."""
    ax.axis("off")
    seed = summary["seed_order"][0]
    ax.set_title(f"C    Prefix controls at one in six  ·  seed {seed}", loc="left")
    rows = [summary["structure_null"][m] for m in _MODES]
    spike = summary["power_check"]
    table = ax.table(
        cellText=[
            [
                label,
                f"{r['real_auc']:.3f}",
                f"{r['null_p95']:.3f}",
                f"{r['p_value']:.4f}",
            ]
            for label, r in zip(
                ["Teleport", "Label flip", "Cyclic shift"], rows, strict=True
            )
        ]
        + [
            [
                f"Teleport + {spike['injected_spike_nats']:g} nats",
                f"{spike['real_auc']:.3f}",
                f"{spike['null_p95']:.3f}",
                "—",
            ]
        ],
        colLabels=["Input", "AUC", "Null 95th", "Shuffle p"],
        colWidths=[0.37, 0.16, 0.24, 0.23],
        bbox=(0, 0, 1, 0.95),
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(SMALL_LABEL_FONT_SIZE)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#E6F0F4" if row == 0 else "#F3F5F5" if row % 2 else "white")
        if row == 0:
            cell.set_text_props(weight="bold")


def render_poisoning_figure(summary: dict[str, object], path: str | Path) -> Path:
    """Reference and Markov surprise under identical perturbations."""
    import matplotlib.pyplot as plt

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    palette = editorial_palette()
    with plt.rc_context(manuscript_rcparams(palette)):
        fig, axes = plt.subplots(
            3,
            1,
            figsize=(10.8, 11.4),
            height_ratios=[1.12, 1, 0.78],
            layout="constrained",
        )
        try:
            _draw_protocol_ranges(axes[0], summary, palette)
            _draw_protocol_gaps(axes[1], summary, palette)
            _draw_shuffle_controls(axes[2], summary)
            fig.savefig(output)
        finally:
            plt.close(fig)
    return output


def run_and_write_poisoning_robustness(
    config_path: str | Path,
    observations_path: str | Path | None,
    out_path: str | Path,
    *,
    seed: int = 0,
) -> Path:
    """Run the poisoning-robustness analysis and write its artifact."""

    from .config import load_config
    from .observation_sources import load_observation_sequence

    config = load_config(config_path)
    sequence = load_observation_sequence(
        config, observations_path, requested_role="poisoning-robustness observations"
    )
    payload = run_poisoning_robustness(
        sequence,
        smoothing=config.inference.model.smoothing,
        seed=seed,
        lane=config.fractalrabbit.execution,
    )
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output
