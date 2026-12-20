"""Locked synthetic leaderboard and regime map."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.lines import Line2D

from ..figure_style import (
    ANNOTATION_FONT_SIZE,
    DIVERGING_CMAP,
    LEGEND_FONT_SIZE,
    SMALL_LABEL_FONT_SIZE,
    TICK_FONT_SIZE,
)
from .common import _clean_label, _fmt_stat, _model_axis_label


def sota_leaderboard_headline(rows: list, status: str, strongest: object) -> str:
    """Derive the leaderboard headline from the gate status and the bars, so it can
    never contradict a cleared gate (no green-by-construction literal)."""

    eligible = [
        r
        for r in rows
        if r.get("locked_split_scored")
        and not r.get("leakage")
        and r.get("family") != "transparent_null"
    ]
    best_eligible = min(
        (float(r["mean_predictive_loss"]) for r in eligible), default=None
    )
    no_eligible_beats = (
        not isinstance(strongest, int | float)
        or best_eligible is None
        or best_eligible >= float(strongest)
    )
    if status == "sota_not_cleared" and no_eligible_beats:
        return "SOTA gate closed: no eligible candidate beats the strongest honest baseline"
    if status == "sota_cleared":
        return "SOTA gate cleared: an eligible candidate beats the strongest honest baseline"
    return f"Claim gate: {status}"


def _sota_leaderboard(
    summary: dict[str, object], path: Path, palette: dict[str, str]
) -> None:
    rows = summary.get("leaderboard") or []
    status = str(summary.get("status", "unavailable"))
    strongest = summary.get("strongest_baseline_loss")
    # Taller canvas (F6-21) so the wrapped multi-line y-tick labels (e.g.
    # "multi-horizon recency / attention") get their own vertical space and stop
    # crowding the neighbouring "backoff Markov" tick.
    fig, ax = plt.subplots(figsize=(13.2, 11.2))
    if rows:
        ordered = sorted(rows, key=lambda r: float(r["mean_predictive_loss"]))
        names = [str(r["model"]) for r in ordered]
        losses = np.array([float(r["mean_predictive_loss"]) for r in ordered])
        fam_color = {
            "adversarial_probe": palette.get("red", "#D55E00"),
            "transparent_null": palette.get("blue", "#0072B2"),
            "transparent_baseline": palette.get("sky_blue", "#56B4E9"),
            "classical_sequence": "#E69F00",
            "classical_state_space": "#E69F00",
            "neural_sequence": "#9467BD",
            "neural_or_attention": "#9467BD",
            "active_inference": palette.get("green", "#009E73"),
        }
        fam_label = {
            "active_inference": "active inference",
            "transparent_null": "transparent null",
            "transparent_baseline": "transparent baseline",
            "classical_sequence": "classical sequence",
            "classical_state_space": "classical/state-space",
            "neural_sequence": "neural sequence",
            "neural_or_attention": "neural/attention",
            "adversarial_probe": "leakage probe",
        }
        colors = [
            fam_color.get(str(r.get("family")), palette.get("gray", "#999999"))
            for r in ordered
        ]
        ypos = np.arange(len(names))[::-1]  # lowest loss (best) at the top
        xerr_low, xerr_high = [], []
        for r, loss in zip(ordered, losses):
            lo, hi = r.get("loss_ci_low"), r.get("loss_ci_high")
            if (
                isinstance(lo, int | float)
                and isinstance(hi, int | float)
                and np.isfinite(lo)
                and np.isfinite(hi)
            ):
                xerr_low.append(max(0.0, loss - float(lo)))
                xerr_high.append(max(0.0, float(hi) - loss))
            else:
                xerr_low.append(0.0)
                xerr_high.append(0.0)
        bars = ax.barh(ypos, losses, color=colors, edgecolor="#333333", linewidth=0.6)
        for bar, r in zip(bars, ordered):
            if not r.get("locked_split_scored"):
                bar.set_hatch("//")  # full-stream: not locked-split scored, ineligible
        ax.errorbar(
            losses,
            ypos,
            xerr=[xerr_low, xerr_high],
            fmt="none",
            ecolor="#333333",
            elinewidth=1.0,
            capsize=3,
        )
        ax.set_yticks(ypos)
        ax.set_yticklabels(
            [_model_axis_label(n, width=24) for n in names], fontsize=TICK_FONT_SIZE
        )
        ax.tick_params(axis="y", pad=8)
        for tick_label in ax.get_yticklabels():
            tick_label.set_ha("right")
            tick_label.set_multialignment("right")
        ax.set_ylim(float(ypos.min()) - 0.6, float(ypos.max()) + 6.0)
        ax.set_xlabel(
            "mean next-cell predictive loss (nats, lower is better); whiskers: bootstrap 95% CI"
        )
        xmax = max(float(np.nanmax(losses)) * 1.28, 1.0)
        ax.set_xlim(0, xmax)
        if isinstance(strongest, int | float):
            baseline = float(strongest)
            ax.axvline(
                baseline,
                color=palette.get("gray", "#999999"),
                linestyle="--",
                linewidth=1.0,
            )
        for r, loss, y, xh in zip(ordered, losses, ypos, xerr_high):
            if r.get("leakage"):
                ax.text(
                    loss + xmax * 0.025,
                    y,
                    "EXCLUDED leakage probe",
                    va="center",
                    fontsize=SMALL_LABEL_FONT_SIZE,
                    color=palette.get("red", "#D55E00"),
                    fontweight="bold",
                )
            else:
                # RedTeam fix #5: clear this row's own whisker cap (loss + xh
                # is the CI-high bound) instead of a fixed axis-width offset,
                # so a tight CI's capsize=3 cap never strikes the digits.
                ax.text(
                    loss + max(xh, 0.0) + xmax * 0.012,
                    y,
                    f"{loss:.2f}",
                    va="center",
                    fontsize=SMALL_LABEL_FONT_SIZE,
                    color="#333333",
                )
        gate = summary.get("fractalrabbit_gate", {})
        if isinstance(gate, dict) and gate:
            aif_row = next(
                (r for r in ordered if str(r.get("family")) == "active_inference"),
                {},
            )
            gate_label = "cleared" if gate.get("aif_beats_strongest_fair") else "closed"
            ax.text(
                0.985,
                0.965,
                "\n".join(
                    [
                        f"fair - AIF delta: {_fmt_stat(gate.get('mean_difference_nats_fair_minus_aif'))} nats",
                        (
                            "clustered CI: "
                            f"[{_fmt_stat(gate.get('clustered_ci_low'))}, "
                            f"{_fmt_stat(gate.get('clustered_ci_high'))}]"
                        ),
                        f"one-sided p={_fmt_stat(gate.get('one_sided_p'))}; holdout travellers={gate.get('n_holdout_travellers', 'n/a')}",
                        f"gate status: {gate_label}; strongest fair={gate.get('strongest_fair_baseline', 'n/a')}",
                        (
                            "top AIF: "
                            f"Brier {_fmt_stat(aif_row.get('brier_score'))}; "
                            f"ECE {_fmt_stat(aif_row.get('ece'))}; "
                            f"top-1 {_fmt_stat(aif_row.get('top1_accuracy'))}; "
                            f"runtime {_fmt_stat(aif_row.get('runtime_seconds'))}s"
                        ),
                    ]
                ),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color="#222222",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "#BBBBBB",
                    "alpha": 0.86,
                    "pad": 4.0,
                },
            )
        ax.set_title(
            str(
                summary.get("headline")
                or sota_leaderboard_headline(rows, status, strongest)
            ),
            loc="left",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            pad=8,
        )
        present_families = [str(r.get("family")) for r in ordered]
        legend_order = [
            "active_inference",
            "classical_state_space",
            "classical_sequence",
            "neural_or_attention",
            "neural_sequence",
            "transparent_baseline",
            "transparent_null",
            "adversarial_probe",
        ]
        legend_handles = [
            patches.Patch(
                facecolor=fam_color.get(family, palette.get("gray", "#999999")),
                label=fam_label.get(family, family.replace("_", " ")),
            )
            for family in legend_order
            if family in present_families
        ]
        if any(not r.get("locked_split_scored") for r in ordered):
            legend_handles.append(
                patches.Patch(
                    facecolor="white",
                    edgecolor="#333333",
                    hatch="//",
                    label="full-stream (ineligible)",
                )
            )
        if (
            any(r.get("leakage") for r in ordered)
            and "adversarial_probe" not in present_families
        ):
            legend_handles.append(
                patches.Patch(
                    facecolor=fam_color["adversarial_probe"], label="leakage probe"
                )
            )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=palette.get("gray", "#999999"),
                linestyle="--",
                linewidth=1.0,
                label="strongest fair baseline",
            )
        )
        ax.legend(
            handles=legend_handles,
            fontsize=LEGEND_FONT_SIZE,
            loc="upper center",
            bbox_to_anchor=(0.52, -0.18),
            ncol=4,
            framealpha=0.82,
            borderpad=0.6,
        )
    else:
        ax.text(
            0.5,
            0.5,
            "sota leaderboard unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, 0.12, 1.0, 1.0))
    fig.savefig(path)
    plt.close(fig)


def _aif_regime_map(
    summary: dict[str, object],
    multiplicity_summary: dict[str, object],
    path: Path,
    palette: dict[str, str],
) -> None:
    realizations = summary.get("realization_summaries") or []
    fig = plt.figure(figsize=(14.6, 6.1))
    grid = fig.add_gridspec(1, 3, width_ratios=[3.25, 0.12, 1.75], wspace=0.55)
    ax = fig.add_subplot(grid[0, 0])
    cax = fig.add_subplot(grid[0, 1])
    note_ax = fig.add_subplot(grid[0, 2])
    note_ax.axis("off")
    if not isinstance(realizations, list) or not realizations:
        ax.text(
            0.5,
            0.5,
            "AIF regime search unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        cax.axis("off")
        fig.subplots_adjust(left=0.08, right=0.96, bottom=0.12, top=0.90, wspace=0.45)
        fig.savefig(path)
        plt.close(fig)
        return

    regimes = list(
        dict.fromkeys(str(row.get("regime_id", "unknown")) for row in realizations)
    )
    seeds = sorted({int(row.get("realization_seed", 0)) for row in realizations})
    seed_index = {seed: idx for idx, seed in enumerate(seeds)}
    regime_index = {regime: idx for idx, regime in enumerate(regimes)}
    advantages = np.full((len(regimes), len(seeds)), np.nan, dtype=float)
    clears = np.zeros_like(advantages, dtype=bool)
    leakage_ok = np.zeros_like(advantages, dtype=bool)
    fair_names: dict[tuple[int, int], str] = {}
    aif_names: dict[tuple[int, int], str] = {}
    for row in realizations:
        regime = str(row.get("regime_id", "unknown"))
        seed = int(row.get("realization_seed", 0))
        y = regime_index[regime]
        x = seed_index[seed]
        advantages[y, x] = float(row.get("mean_difference_nats_fair_minus_aif", 0.0))
        clears[y, x] = bool(row.get("realization_clears", False))
        leakage_ok[y, x] = bool(row.get("leakage_floor_ok", False))
        fair_names[(y, x)] = str(row.get("strongest_fair_baseline", "fair"))
        aif_names[(y, x)] = str(row.get("best_aif_candidate", "aif"))

    finite = advantages[np.isfinite(advantages)]
    bound = max(float(np.max(np.abs(finite))) if finite.size else 0.0, 0.05)
    image = ax.imshow(
        advantages, cmap=DIVERGING_CMAP, vmin=-bound, vmax=bound, aspect="auto"
    )
    ax.set_xticks(np.arange(len(seeds)))
    ax.set_xticklabels([str(seed) for seed in seeds], fontsize=TICK_FONT_SIZE)
    ax.set_yticks(np.arange(len(regimes)))
    ax.set_yticklabels(
        [_clean_label(regime, width=24) for regime in regimes], fontsize=TICK_FONT_SIZE
    )
    ax.set_xlabel("realization seed")
    ax.set_title(
        "Regime-qualified AIF edge vs strongest fair baseline",
        loc="left",
        fontsize=SMALL_LABEL_FONT_SIZE,
        fontweight="bold",
        pad=10,
    )
    for y in range(len(regimes)):
        for x in range(len(seeds)):
            value = advantages[y, x]
            if not np.isfinite(value):
                continue
            cell_color = "#111111" if abs(value) < bound * 0.55 else "white"
            marker = "CI+" if clears[y, x] else "ns"
            if not leakage_ok[y, x]:
                marker = "floor"
            ax.text(
                x,
                y,
                f"{value:+.3f}\n{marker}",
                ha="center",
                va="center",
                fontsize=SMALL_LABEL_FONT_SIZE,
                color=cell_color,
                fontweight="bold" if clears[y, x] else "normal",
            )
            if clears[y, x]:
                ax.add_patch(
                    patches.Rectangle(
                        (x - 0.47, y - 0.47),
                        0.94,
                        0.94,
                        fill=False,
                        edgecolor=palette.get("green", "#009E73"),
                        linewidth=2.2,
                    )
                )
    ax.set_xticks(np.arange(-0.5, len(seeds), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(regimes), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    status = str(summary.get("status", "unavailable")).replace("_", " ")
    status_label = (
        "local regime gate cleared"
        if status == "regime qualified sota cleared"
        else status
    )
    cleared_count = int(summary.get("cleared_regime_count", 0) or 0)
    cleared_regime = summary.get("best_cleared_regime", {})
    if not isinstance(cleared_regime, dict):
        cleared_regime = {}
    comparisons = (
        multiplicity_summary.get("comparisons", [])
        if isinstance(multiplicity_summary, dict)
        else []
    )
    cleared_comparison = None
    best_cleared_id = str(summary.get("best_cleared_regime_id", ""))
    for comparison in comparisons if isinstance(comparisons, list) else []:
        if (
            isinstance(comparison, dict)
            and comparison.get("comparison_id") == f"aif_regime::{best_cleared_id}"
        ):
            cleared_comparison = comparison
            break
    verdict_lines: list[str] | None = None
    if np.any(clears):
        family_size = int(
            multiplicity_summary.get("family_size", len(comparisons) or 0) or 0
        )
        holm_survivors = int(
            multiplicity_summary.get("holm", {}).get("n_survivors", 0)
            if isinstance(multiplicity_summary.get("holm"), dict)
            else 0
        )
        holm_p = (
            cleared_comparison.get("holm_adjusted_p")
            if isinstance(cleared_comparison, dict)
            else None
        )
        if not isinstance(holm_p, int | float):
            headline = (
                multiplicity_summary.get("headline", {})
                if isinstance(multiplicity_summary.get("headline"), dict)
                else {}
            )
            holm_p = headline.get("max_clearer_holm_adjusted_p")
        clear_cell_count = int(np.sum(clears))
        if cleared_count > 0:
            verdict_lines = [
                "clears the LOCAL gate",
                f"Holm p={_fmt_stat(holm_p)}: {holm_survivors}/{family_size} survive correction",
            ]
        else:
            verdict_lines = [
                f"CI+ in {clear_cell_count}/{clears.size} realization cells",
                "local regime gate not cleared",
                f"Holm p={_fmt_stat(holm_p)}: {holm_survivors}/{family_size} survive correction",
            ]
        # NOTE(RedTeam fix #3): render the verdict into the note_ax side panel
        # (below, alongside "Best AIF vs strongest fair") instead of as an
        # ax.annotate box — every regime x seed heatmap cell carries its own
        # value/marker text, so any axes-fraction anchor inside `ax` sits on
        # top of real data. note_ax is already reserved for this kind of
        # side text elsewhere in this function.
    labels = []
    candidate_short_names = {
        "soft_filter": "soft AIF",
        "precision_return_aif": "precision AIF",
        "hard_filter": "hard",
        "first_order_markov": "Markov",
        "online_base_rate": "base-rate",
        "particle_filter": "particle",
        "switching_noise_hmm": "switching HMM",
    }
    for y in range(len(regimes)):
        for x in range(len(seeds)):
            if (y, x) in fair_names:
                regime_label = regimes[y].replace("_", " ").replace("emission ", "")
                pair_label = (
                    f"{candidate_short_names.get(aif_names[(y, x)], aif_names[(y, x)].replace('_', ' '))}"
                    f" vs {candidate_short_names.get(fair_names[(y, x)], fair_names[(y, x)].replace('_', ' '))}"
                )
                labels.append((regime_label, pair_label))
                break
    if labels:
        note_ax.text(
            0.0,
            0.98,
            "Best AIF vs strongest fair",
            transform=note_ax.transAxes,
            ha="left",
            va="top",
            fontsize=SMALL_LABEL_FONT_SIZE,
            fontweight="bold",
            color="#222222",
        )
        y_pos = 0.82
        for regime_label, pair_label in labels[:5]:
            note_ax.text(
                0.0,
                y_pos,
                f"{regime_label}: {pair_label}",
                transform=note_ax.transAxes,
                ha="left",
                va="top",
                fontsize=ANNOTATION_FONT_SIZE,
                color=palette.get("gray", "#595959"),
                linespacing=1.15,
            )
            y_pos -= 0.11
        # Verdict summary (moved here from the ax.annotate box above — see
        # RedTeam fix #3 note) is rendered top-down from the cursor left by the
        # regime/baseline list, and every remaining block below it also flows
        # from that same cursor so nothing can land on top of anything else.
        if verdict_lines:
            y_pos -= 0.03
            note_ax.text(
                0.0,
                y_pos,
                "\n".join(verdict_lines),
                transform=note_ax.transAxes,
                ha="left",
                va="top",
                fontsize=ANNOTATION_FONT_SIZE,
                fontweight="bold",
                color="#222222",
                linespacing=1.15,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "#BBBBBB",
                    "alpha": 0.92,
                    "pad": 2.0,
                },
            )
            y_pos -= 0.062 * len(verdict_lines) + 0.05
        if cleared_regime or cleared_comparison:
            note_ax.text(
                0.0,
                y_pos,
                "\n".join(
                    [
                        f"Status: {status_label}; cleared={cleared_count}",
                        (
                            f"Best local regime: {best_cleared_id or 'none'}; "
                            f"p_max={_fmt_stat(cleared_regime.get('one_sided_p_max'))}"
                        ),
                        (
                            f"min CI low={_fmt_stat(cleared_regime.get('min_clustered_ci_low'))}; "
                            f"Holm p={_fmt_stat(cleared_comparison.get('holm_adjusted_p') if cleared_comparison else None)}"
                        ),
                        (
                            "Holm survivor: "
                            f"{'yes' if cleared_comparison and cleared_comparison.get('holm_survives') else 'no'}"
                        ),
                    ]
                ),
                transform=note_ax.transAxes,
                ha="left",
                va="top",
                fontsize=ANNOTATION_FONT_SIZE,
                color="#222222",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "#BBBBBB",
                    "alpha": 0.86,
                    "pad": 3.0,
                },
            )
            y_pos -= 0.062 * 4 + 0.05
        else:
            note_ax.text(
                0.0,
                y_pos,
                f"Status: {status_label}; cleared={cleared_count}",
                transform=note_ax.transAxes,
                ha="left",
                va="top",
                fontsize=ANNOTATION_FONT_SIZE,
                color=palette.get("gray", "#595959"),
            )
            y_pos -= 0.07
        note_ax.text(
            0.0,
            y_pos,
            "Local gate only; no global SOTA or empirical-transfer claim.",
            transform=note_ax.transAxes,
            ha="left",
            va="top",
            fontsize=ANNOTATION_FONT_SIZE,
            color=palette.get("gray", "#595959"),
        )
    cbar = fig.colorbar(image, cax=cax)
    cbar.ax.set_title("Delta loss\n(nats)", fontsize=ANNOTATION_FONT_SIZE, pad=8)
    cbar.ax.tick_params(labelsize=TICK_FONT_SIZE)
    # Wider inter-column gap (F6-14) so the colorbar tick labels sit in dead
    # space and no longer overprint the side-panel gate/regime text.
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.16, top=0.90, wspace=0.55)
    fig.savefig(path)
    plt.close(fig)
