"""Rank a locked synthetic lane and report only intervals for the selected pair.

Candidate losses and the paired traveller-clustered interval come from the
existing program gate. Marginal intervals describe the individual methods.
An interval including zero cannot establish equivalence or a directional win.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .artifact_checks import _unique_object

MODEL_COMPARISON_SCHEMA = "active-fractal-rabbit-model-comparison-v2"

#: The locked synthetic noisy-emission lane.
DEFAULT_LANE = "fractalrabbit"

#: Families that maintain a recursive latent posterior and MARGINALISE the noisy emission. These are
#: the belief-based methods the partial-observability mechanism predicts should lead under noise.
_BELIEF_MARGINALISING_FAMILIES = frozenset(
    {
        "active_inference_candidate",
        "active_inference_reference",
        "classical_sequence",  # switching-noise HMM
        "classical_state_space",  # bootstrap particle filter
    }
)
_AIF_FAMILIES = frozenset({"active_inference_candidate", "active_inference_reference"})


class ModelComparisonError(RuntimeError):
    """Raised when the SOTA-program candidate rows needed for the comparison are missing."""


def _method_group(family: str) -> str:
    """Tag a candidate family by how it treats the noisy observation (the explanatory axis)."""
    if family in _AIF_FAMILIES:
        return "active_inference"
    if family in _BELIEF_MARGINALISING_FAMILIES:
        return "belief_marginalizing"
    if family == "transparent_filter_baseline":
        return "point_estimate"  # hard filter: commits to the MAP cell
    return "raw_observation_or_frequency"


PAIRED_LABELS = {
    "unavailable": "interval unavailable",
    "unresolved": "direction unresolved",
    "aif": "interval favors AIF",
    "non_aif": "interval favors non-AIF",
}


def _bounds(low, high):
    if (
        all(type(v) in (int, float) and math.isfinite(v) for v in (low, high))
        and low <= high
    ):
        return low, high
    return None, None


def _valid_loss(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _paired_bounds(lane, aif, comparator, *, exact=False):
    """Match both names and, when retained, both producer point estimates."""
    if (
        not comparator
        or aif["candidate"] != lane.get("aif_candidate")
        or comparator["candidate"] != lane.get("strongest_fair_baseline")
        or not _valid_loss(lane.get("aif_loss", aif["mean_loss"]))
        or not _valid_loss(lane.get("strongest_fair_loss", comparator["mean_loss"]))
        or aif["mean_loss"] != lane.get("aif_loss", aif["mean_loss"])
        or comparator["mean_loss"]
        != lane.get("strongest_fair_loss", comparator["mean_loss"])
    ):
        return None, None
    if "mean_difference_nats_fair_minus_aif" in lane:
        difference = lane["mean_difference_nats_fair_minus_aif"]
        # Three independent six-place roundings can move this difference
        # by up to 1.5e-6. Current producers retain the original estimates.
        if (
            type(difference) not in (int, float)
            or not math.isfinite(difference)
            or not math.isclose(
                difference,
                comparator["mean_loss"] - aif["mean_loss"],
                rel_tol=1e-12,
                abs_tol=1e-14 if exact else 1.5e-6 + 1e-14,
            )
        ):
            return None, None
    return _bounds(lane.get("clustered_ci_low"), lane.get("clustered_ci_high"))


def build_model_comparison(
    project_root: str | Path, *, lane: str = DEFAULT_LANE
) -> dict:
    """Rank the implemented predictors on the noisy lane and summarise where AIF leads."""

    root = Path(project_root)
    gate_path = root / "output" / "runs" / "sota_program_gate.json"
    if not gate_path.is_file():
        raise ModelComparisonError(f"missing sota_program_gate.json: {gate_path}")
    gate = json.loads(
        gate_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
    )
    from .score_checks import declares_scores

    if declares_scores(gate):
        from .comparison_checks import validate_lanes

        try:
            validate_lanes(gate)
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise ModelComparisonError(f"inconsistent program scores: {exc}") from exc
    lanes = gate.get("lanes", {})
    if lane not in lanes:
        raise ModelComparisonError(f"lane {lane!r} not in sota_program_gate.json")
    lane_payload = lanes[lane]
    rows = lane_payload.get("candidate_rows", [])
    if not isinstance(rows, list) or not rows:
        raise ModelComparisonError(f"no candidate_rows for lane {lane!r}")

    if any(
        not isinstance(r, dict) or not _valid_loss(r.get("mean_loss")) for r in rows
    ):
        raise ModelComparisonError(
            "every ranked candidate needs a finite nonnegative loss"
        )
    ranked = sorted(
        (
            {
                "candidate": str(r["candidate"]),
                "family": str(r.get("family", "")),
                "group": _method_group(str(r.get("family", ""))),
                "mean_loss": float(r["mean_loss"]),
                "loss_ci_low": r.get("loss_ci_low"),
                "loss_ci_high": r.get("loss_ci_high"),
                "top1_accuracy": r.get("top1_accuracy"),
            }
            for r in rows
        ),
        key=lambda x: (x["mean_loss"], x["candidate"]),
    )
    if len({r["candidate"] for r in ranked}) != len(ranked):
        raise ModelComparisonError("ambiguous candidate names in lane roster")
    for rank, row in enumerate(ranked, start=1):
        row["loss_ci_low"], row["loss_ci_high"] = _bounds(
            row["loss_ci_low"], row["loss_ci_high"]
        )
        previous = ranked[rank - 2] if rank > 1 else None
        row["rank"] = (
            previous["rank"]
            if previous and previous["mean_loss"] == row["mean_loss"]
            else rank
        )

    belief_rows = [
        r for r in ranked if r["group"] in {"active_inference", "belief_marginalizing"}
    ]
    nonbelief_rows = [
        r
        for r in ranked
        if r["group"] not in {"active_inference", "belief_marginalizing"}
    ]
    aif_rows = [r for r in ranked if r["group"] == "active_inference"]
    if not aif_rows:
        raise ModelComparisonError(
            "no active-inference candidate found in the lane roster"
        )

    best_aif = min(aif_rows, key=lambda r: r["mean_loss"])
    best_belief = belief_rows[0] if belief_rows else best_aif
    best_nonbelief = nonbelief_rows[0] if nonbelief_rows else None
    leader = ranked[0]
    leaders = [r["candidate"] for r in ranked if r["rank"] == 1]
    first = (
        f"{leader['candidate']} ranks first"
        if len(leaders) == 1
        else f"{', '.join(leaders)} share first place"
    )
    # The best other belief-based row can rank ahead of the selected AIF.
    next_belief = next(
        (r for r in belief_rows if r["candidate"] != best_aif["candidate"]), None
    )

    # honest gap: how far the best non-belief method sits behind the best belief-based one
    belief_vs_nonbelief_gap = (
        round(best_nonbelief["mean_loss"] - best_belief["mean_loss"], 6)
        if best_nonbelief
        else None
    )
    aif_vs_next_belief_gap = (
        round(next_belief["mean_loss"] - best_aif["mean_loss"], 6)
        if next_belief
        else None
    )
    aif_marginal_ci_disjoint_from_next_belief = None
    marginal_description = "The marginal interval comparison is unavailable."
    if (
        next_belief
        and best_aif["loss_ci_low"] is not None
        and next_belief["loss_ci_low"] is not None
    ):
        aif_marginal_ci_disjoint_from_next_belief = (
            best_aif["loss_ci_high"] < next_belief["loss_ci_low"]
            or next_belief["loss_ci_high"] < best_aif["loss_ci_low"]
        )
        relation = (
            "are disjoint" if aif_marginal_ci_disjoint_from_next_belief else "overlap"
        )
        marginal_description = (
            f"The marginal loss intervals for {best_aif['candidate']} and "
            f"{next_belief['candidate']} {relation}. This comparison is descriptive, not a paired test."
        )

    non_aif_rows = [r for r in ranked if r["group"] != "active_inference"]
    strongest_non_aif = non_aif_rows[0] if non_aif_rows else None
    aif_vs_strongest_non_aif_gap = (
        round(strongest_non_aif["mean_loss"] - best_aif["mean_loss"], 6)
        if strongest_non_aif
        else None
    )
    paired_ci_low, paired_ci_high = _paired_bounds(
        lane_payload,
        best_aif,
        strongest_non_aif,
        exact=gate.get("comparison_precision") == "producer",
    )
    paired_direction = "unavailable"
    aif_beats_strongest_non_aif_ci_separated = None
    paired_description = (
        "Paired interval unavailable for the selected AIF and strongest non-AIF."
    )
    if paired_ci_low is not None:
        paired_direction = (
            "aif"
            if paired_ci_low > 0
            else "non_aif"
            if paired_ci_high < 0
            else "unresolved"
        )
        aif_beats_strongest_non_aif_ci_separated = (
            best_aif["mean_loss"] < strongest_non_aif["mean_loss"]
            and paired_direction == "aif"
        )
        paired_description = (
            f"Traveller-clustered difference for {strongest_non_aif['candidate']} minus "
            f"{best_aif['candidate']} [{paired_ci_low}, {paired_ci_high}] nats "
            f"({PAIRED_LABELS[paired_direction]})."
        )
    ranking = (
        f"On this synthetic lane (eps={lane_payload.get('eps')}), "
        f"{first} by mean loss. The best active-inference row, "
        f"{best_aif['candidate']}, has rank {best_aif['rank']} of {len(ranked)}."
    )

    return {
        "schema": MODEL_COMPARISON_SCHEMA,
        "lane": lane,
        "eps": lane_payload.get("eps"),
        "n_methods": len(ranked),
        # absolute anchor for the loss axis: uniform-chance next-cell loss for
        # THIS lane's state count (never hardcoded; ln(n_states) from the lane).
        "n_states": int(lane_payload.get("n_states", 0)),
        "chance_loss_nats": (
            round(math.log(int(lane_payload["n_states"])), 6)
            if lane_payload.get("n_states")
            else None
        ),
        "leaderboard": ranked,
        "leader_methods": leaders,
        "leader_method": leader["candidate"] if len(leaders) == 1 else None,
        "leader_group": leader["group"] if len(leaders) == 1 else None,
        "aif_method": best_aif["candidate"],
        "aif_rank": int(best_aif["rank"]),
        "aif_loss": round(best_aif["mean_loss"], 6),
        "aif_leads": len(leaders) == 1 and leader["group"] == "active_inference",
        "next_belief_method": next_belief["candidate"] if next_belief else None,
        "aif_vs_next_belief_gap": aif_vs_next_belief_gap,
        "aif_marginal_ci_disjoint_from_next_belief": aif_marginal_ci_disjoint_from_next_belief,
        "best_nonbelief_method": best_nonbelief["candidate"]
        if best_nonbelief
        else None,
        "best_nonbelief_loss": round(best_nonbelief["mean_loss"], 6)
        if best_nonbelief
        else None,
        "belief_vs_nonbelief_gap": belief_vs_nonbelief_gap,
        "strongest_non_aif_method": strongest_non_aif["candidate"]
        if strongest_non_aif
        else None,
        "strongest_non_aif_loss": round(strongest_non_aif["mean_loss"], 6)
        if strongest_non_aif
        else None,
        "aif_vs_strongest_non_aif_gap": aif_vs_strongest_non_aif_gap,
        "paired_direction": paired_direction,
        "aif_beats_strongest_non_aif_ci_separated": aif_beats_strongest_non_aif_ci_separated,
        "aif_vs_strongest_non_aif_paired_ci_low": paired_ci_low,
        "aif_vs_strongest_non_aif_paired_ci_high": paired_ci_high,
        "n_belief_methods": len(belief_rows),
        "n_nonbelief_methods": len(nonbelief_rows),
        "verdict": (
            f"{ranking} {marginal_description} {paired_description} "
            "This is not a global comparison. It does not beat the oracle-fed ceiling "
            "or establish real-world performance."
        ),
        "boundary": (
            f"{ranking} {paired_description} "
            "The result applies only to the implemented methods in this synthetic regime."
        ),
    }


def run_and_write_model_comparison(
    project_root: str | Path,
    out_dir: str | Path | None = None,
    *,
    lane: str = DEFAULT_LANE,
) -> Path:
    """Build the within-regime model comparison and write ``model_comparison_leaderboard.json``."""

    root = Path(project_root)
    payload = build_model_comparison(root, lane=lane)
    target_dir = Path(out_dir) if out_dir is not None else root / "output" / "runs"
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "model_comparison_leaderboard.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path
