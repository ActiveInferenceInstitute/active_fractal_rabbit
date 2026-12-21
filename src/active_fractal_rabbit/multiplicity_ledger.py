"""Multiplicity decisions for the synthetic regime search and cross-generator program.

Canonical comparisons, repeated diagnostic regimes and diagnostic cells form
one family. Within-trajectory phase breakdowns and smoothing sweeps are separate
analyses. Each regime contributes its largest one-sided clustered-bootstrap p
across realizations. Each lane contributes its own paired comparison.

We count raw p below alpha and adjusted p at or below the respective cutoffs
before rounding. The benchmark also requires each source's individual gate for
a corrected decision. Holm is primary and accommodates dependence among valid
tests. Benjamini–Hochberg is secondary because independence or suitable positive
dependence has not been established.

The separate soft-versus-hard replication check compares a one-sided sign
bound for unanimity to the Bonferroni cutoff for a family of this size.
"""

from __future__ import annotations

import json
import hashlib
import math
import re
from statistics import stdev
from itertools import pairwise
from dataclasses import dataclass, replace
from pathlib import Path

from .artifact_checks import _expect, _flag, _number, _require, _unique_object
from .comparison_checks import (
    bootstrap_tail,
    check_percentile_signs,
    validate_lanes,
    validate_regimes,
)

MULTIPLICITY_LEDGER_SCHEMA = "active-fractal-rabbit-multiplicity-ledger-v1"

DEFAULT_ALPHA = 0.05
DEFAULT_FDR_Q = 0.10

# Pinned methodological commitment: a regime's per-comparison p is the WORST (largest) p over
# its realizations, so a regime "wins" at the uncorrected threshold only when even its least-
# significant realization does — matching the gate's all-realizations-clear logic. This is the
# conservative (anti-win) choice. Switching to "one_sided_p_min" would silently lower the lone
# clearer's p and could MANUFACTURE a Holm survivor, flipping the headline; the constant + the
# test that pins it make any such change a visible, deliberate methodology edit, never a typo.
REGIME_P_FIELD = "one_sided_p_max"


class MultiplicityLedgerError(RuntimeError):
    """Raised when a required comparison artifact is missing or malformed."""


@dataclass(frozen=True)
class Comparison:
    """One directional AIF-vs-fair comparison drawn from the live artifacts."""

    comparison_id: str
    family: str
    description: str
    mean_advantage_nats: (
        float  # loss(strongest_fair) - loss(aif); positive => AIF better
    )
    clustered_ci_low: float
    one_sided_p: float  # exact one-sided clustered-bootstrap p for H1: AIF better
    individually_clears: bool  # the artifact's own uncorrected directional verdict
    n_holdout_travellers: int | None
    n_boot: int | None = (
        None  # bootstrap replicates behind that p (None if artifact predates the field)
    )
    # Additive completeness (never gates a verdict). ``clustered_ci_high`` is the coherent
    # same-comparison bootstrap upper edge for a SOTA lane (paired with clustered_ci_low, both
    # from one lane's own resample). ``min_advantage_nats`` is a regime's worst-realization
    # advantage — the honest conjunction floor of the all-realizations-clear gate. Both default
    # None so an artifact predating the upstream field cannot crash enumeration.
    clustered_ci_high: float | None = None  # sota_lane only
    min_advantage_nats: float | None = None  # aif_regime only
    exact_interval: bool = False
    leakage_floor_ok: bool | None = None  # additional lane safety check


def holm_adjusted_pvalues(pvalues: list[float]) -> list[float]:
    """Holm–Bonferroni step-down adjusted p-values, returned in the INPUT order.

    For ``m`` p-values sorted ascending ``p_(1) <= ... <= p_(m)``, the adjusted value at sorted
    rank ``i`` (1-based) is ``max_{k<=i} min(1, (m - k + 1) * p_(k))`` — the running maximum of
    the step-down multipliers, which enforces the required monotonicity. A hypothesis is
    rejected at level ``alpha`` iff its adjusted p-value ``<= alpha``; this controls the
    family-wise error rate under ARBITRARY dependence. Idempotent on an empty list.
    """

    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted_sorted: list[float] = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):  # rank is 0-based
        multiplier = m - rank  # = m - (rank+1) + 1
        value = min(1.0, multiplier * pvalues[idx])
        running_max = max(running_max, value)
        adjusted_sorted[rank] = running_max
    result = [0.0] * m
    for rank, idx in enumerate(order):
        result[idx] = adjusted_sorted[rank]
    return result


def benjamini_hochberg_adjusted_pvalues(pvalues: list[float]) -> list[float]:
    """Benjamini–Hochberg step-up adjusted p-values (q-values), in the INPUT order.

    For ``m`` p-values sorted ascending, the adjusted value at sorted rank ``i`` (1-based) is
    ``min_{k>=i} min(1, (m / k) * p_(k))`` — the running minimum taken from the largest rank
    downward, enforcing the monotone non-decreasing shape BH requires. A hypothesis is rejected
    at FDR level ``q`` iff its adjusted value ``<= q``. Valid under independence or positive
    regression dependence (PRDS); that assumption is the caller's to justify.
    """

    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted_sorted: list[float] = [0.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):  # 0-based, from largest p downward
        idx = order[rank]
        value = min(1.0, (m / (rank + 1)) * pvalues[idx])
        running_min = min(running_min, value)
        adjusted_sorted[rank] = running_min
    result = [0.0] * m
    for rank, idx in enumerate(order):
        result[idx] = adjusted_sorted[rank]
    return result


def read_comparison_artifact(path: Path, *, expected_sha256: str | None = None) -> dict:
    """Read one JSON object, optionally bound to an already checked family."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise MultiplicityLedgerError(
            f"missing or unreadable comparison artifact: {path}"
        ) from exc
    if (
        expected_sha256 is not None
        and hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise MultiplicityLedgerError(
            f"comparison artifact changed after family validation: {path}"
        )
    try:
        data = json.loads(raw, object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise MultiplicityLedgerError(f"malformed artifact {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise MultiplicityLedgerError(f"artifact {path} is not a JSON object")
    return data


def _artifact_sha256(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise MultiplicityLedgerError(
            f"missing or unreadable comparison artifact: {path}"
        ) from exc


def enumerate_comparison_family(runs_dir: str | Path) -> list[Comparison]:
    """Enumerate the prespecified regime and lane comparisons with a bootstrap p.

    Canonical p-bearing comparisons and every declared diagnostic cell/regime enter
    one family, including losers and negative controls. Artifacts without any
    diagnostic declaration remain readable; declared diagnostics must be complete
    and bound to the current producer artifact, never silently omitted.
    """

    runs = Path(runs_dir)
    comparisons: list[Comparison] = []

    regime = read_comparison_artifact(runs / "aif_regime_search.json")
    try:
        validate_regimes(regime)
        regime_n_boot = regime.get("run_parameters", {}).get("n_boot")
        regime_summaries = regime.get("regime_summaries", {})
        _require(isinstance(regime_summaries, dict), "malformed regime_summaries")
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise MultiplicityLedgerError(
            f"inconsistent primary regime results: {exc}"
        ) from exc
    for regime_id in sorted(regime_summaries):
        summary = regime_summaries[regime_id]
        if not isinstance(summary, dict) or REGIME_P_FIELD not in summary:
            continue  # enumerator fires: no bootstrap p for this regime
        comparisons.append(
            Comparison(
                comparison_id=f"aif_regime::{regime_id}",
                family="aif_regime",
                description=f"AIF beats every fair baseline in synthetic regime {regime_id}",
                mean_advantage_nats=float(summary.get("mean_advantage_nats", 0.0)),
                clustered_ci_low=float(summary.get("min_clustered_ci_low", 0.0)),
                one_sided_p=_number(summary[REGIME_P_FIELD], REGIME_P_FIELD, 0, 1),
                individually_clears=_flag(summary, "gate_clears"),
                n_holdout_travellers=None,
                n_boot=regime_n_boot,
                min_advantage_nats=(
                    float(summary["min_advantage_nats"])
                    if "min_advantage_nats" in summary
                    else None
                ),
            )
        )

    sota = read_comparison_artifact(runs / "sota_program_gate.json")
    try:
        validate_lanes(sota)
        sota_n_boot = sota.get("run_parameters", {}).get("n_boot")
        lanes = sota.get("lanes", {})
        _require(isinstance(lanes, dict), "malformed lanes")
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise MultiplicityLedgerError(
            f"inconsistent primary lane results: {exc}"
        ) from exc
    for lane_id in sorted(lanes):
        lane = lanes[lane_id]
        if not isinstance(lane, dict) or "one_sided_p" not in lane:
            continue  # enumerator fires: no bootstrap p for this lane
        comparisons.append(
            Comparison(
                comparison_id=f"sota_lane::{lane_id}",
                family="sota_lane",
                description=f"AIF beats the strongest fair baseline on SOTA lane {lane_id}",
                mean_advantage_nats=float(
                    lane.get("mean_difference_nats_fair_minus_aif", 0.0)
                ),
                clustered_ci_low=float(lane.get("clustered_ci_low", 0.0)),
                one_sided_p=_number(lane["one_sided_p"], "one_sided_p", 0, 1),
                individually_clears=_flag(lane, "aif_beats_strongest_fair"),
                n_holdout_travellers=(
                    int(lane["n_holdout_travellers"])
                    if "n_holdout_travellers" in lane
                    else None
                ),
                n_boot=sota_n_boot,
                exact_interval="comparison_precision" in sota,
                leakage_floor_ok=lane.get("leakage_floor_ok"),
                clustered_ci_high=(
                    float(lane["clustered_ci_high"])
                    if "clustered_ci_high" in lane
                    else None
                ),
            )
        )

    try:
        comparisons.extend(_diagnostic_comparisons(runs, regime, sota))
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise MultiplicityLedgerError(
            f"incomplete diagnostic comparisons; regenerate producers: {exc}"
        ) from exc
    if not comparisons:
        raise MultiplicityLedgerError(
            "no AIF-vs-fair comparisons exposed a one-sided bootstrap p-value; "
            "regenerate aif_regime_search.json and sota_program_gate.json"
        )
    # Recover the unique count from a validated historical six-place grid
    # before applying thresholds or corrections, just as for new producers.
    return [
        replace(c, one_sided_p=bootstrap_tail(c.one_sided_p, c.n_boot, exact=False))
        if c.n_boot is not None
        else c
        for c in comparisons
    ]


def comparison_source_hashes(runs_dir: str | Path) -> dict[str, str]:
    runs = Path(runs_dir)
    regime = read_comparison_artifact(runs / "aif_regime_search.json")
    sota = read_comparison_artifact(runs / "sota_program_gate.json")
    names = ["aif_regime_search.json", "sota_program_gate.json"]
    if (
        "diagnostic_lanes" in sota.get("run_parameters", {})
        or (runs / "sota_program_robustness_grid.json").is_file()
    ):
        names.extend(
            [
                "sota_program_robustness_grid.json",
                "sota_program_robustness_grid.csv",
            ]
        )
    if "diagnostic_repetitions" in regime:
        names.extend(
            [
                "aif_regime_sota_gate.json",
                "aif_regime_diagnostic_repetitions.csv",
            ]
        )
    return {name: _artifact_sha256(runs / name) for name in names}


def _diagnostic_comparisons(runs: Path, regime: dict, sota: dict) -> list[Comparison]:
    comparisons = []
    parameters = sota.get("run_parameters", {})
    grid_path = runs / "sota_program_robustness_grid.json"
    if "diagnostic_lanes" in parameters or grid_path.is_file():
        expected = parameters["diagnostic_lanes"]
        grid = read_comparison_artifact(grid_path)
        if _artifact_sha256(grid_path) != parameters.get("diagnostic_artifact_sha256"):
            raise ValueError("SOTA diagnostic artifact is stale or unbound")
        if _artifact_sha256(runs / "sota_program_robustness_grid.csv") != grid.get(
            "leaderboard_csv_sha256"
        ):
            raise ValueError("SOTA diagnostic CSV is stale or unbound")
        if "comparison_precision" in sota:
            _expect(grid, comparison_precision="producer")
        validate_lanes(grid, diagnostic=True)
        rows = grid["diagnostic_lanes"]
        run = grid["run_parameters"]
        if parameters.get("canonical") and "schema" in sota:
            from .sota_stressors import diagnostic_cell_ids

            _expect(parameters, diagnostic_lanes=list(diagnostic_cell_ids()))
            _expect(run, diagnostic=True, canonical=False, n_boot=parameters["n_boot"])
        _expect(
            grid,
            expected_cell_count=len(expected),
            scored_cell_count=len(expected),
            all_diagnostic_lanes_scored=True,
        )
        if (
            not expected
            or len(set(expected)) != len(expected)
            or set(rows) != set(expected)
            or run["lanes"] != expected
        ):
            raise ValueError("SOTA diagnostic cell set is incomplete")
        for lane_id in sorted(rows):
            lane = rows[lane_id]
            comparisons.append(
                Comparison(
                    comparison_id=f"sota_diagnostic::{lane_id}",
                    family="sota_diagnostic",
                    description=f"Diagnostic existing-profile AIF-vs-fair comparison {lane_id}",
                    mean_advantage_nats=float(
                        lane["mean_difference_nats_fair_minus_aif"]
                    ),
                    clustered_ci_low=float(lane["clustered_ci_low"]),
                    clustered_ci_high=float(lane["clustered_ci_high"]),
                    one_sided_p=_number(lane["one_sided_p"], "one_sided_p", 0, 1),
                    individually_clears=_flag(lane, "aif_beats_strongest_fair"),
                    n_holdout_travellers=int(lane["n_holdout_travellers"]),
                    exact_interval="comparison_precision" in grid,
                    leakage_floor_ok=lane.get("leakage_floor_ok"),
                    n_boot=int(run["n_boot"]),
                )
            )
    if "diagnostic_repetitions" in regime:
        from .aif_regime_search import gate_payload

        search_digest = _artifact_sha256(runs / "aif_regime_search.json")
        regime_gate = read_comparison_artifact(runs / "aif_regime_sota_gate.json")
        if json.dumps(regime_gate, sort_keys=True) != json.dumps(
            gate_payload(regime, search_artifact_sha256=search_digest), sort_keys=True
        ):
            raise ValueError(
                "AIF regime gate is stale or inconsistent with its search family"
            )
        diagnostic = regime["diagnostic_repetitions"]
        if _artifact_sha256(
            runs / "aif_regime_diagnostic_repetitions.csv"
        ) != diagnostic.get("leaderboard_csv_sha256"):
            raise ValueError("AIF diagnostic CSV is stale or unbound")
        validate_regimes(diagnostic, diagnostic=True)
        run = diagnostic["run_parameters"]
        summaries = diagnostic["regime_summaries"]
        for regime_id in sorted(summaries):
            summary = summaries[regime_id]
            comparisons.append(
                Comparison(
                    comparison_id=f"aif_regime_diagnostic::{regime_id}",
                    family="aif_regime_diagnostic",
                    description=f"All repeated diagnostic realizations of existing AIF regime {regime_id}",
                    mean_advantage_nats=float(summary["mean_advantage_nats"]),
                    min_advantage_nats=float(summary["min_advantage_nats"]),
                    clustered_ci_low=float(summary["min_clustered_ci_low"]),
                    one_sided_p=float(summary[REGIME_P_FIELD]),
                    individually_clears=_flag(summary, "gate_clears"),
                    n_holdout_travellers=None,
                    n_boot=int(run["n_boot"]),
                )
            )
    return comparisons


def validate_ledger_decisions(data: dict) -> None:
    """Verify internal arithmetic even when only the portable study files exist."""
    if "source_artifact_sha256" in data:
        hashes = data["source_artifact_sha256"]
        _require(
            isinstance(hashes, dict)
            and hashes
            and all(
                isinstance(d, str) and re.fullmatch("[a-f0-9]{64}", d) and int(d, 16)
                for d in hashes.values()
            ),
            "invalid source digest",
        )
    rows = data["comparisons"]
    _require(isinstance(rows, list) and rows, "empty comparisons")
    ids = [r["comparison_id"] for r in rows]
    _require(len(set(ids)) == len(rows), "duplicate comparison_id")
    for row in rows:
        regime = row["family"] in {"aif_regime", "aif_regime_diagnostic"}
        _require(
            regime or row["family"] in {"sota_lane", "sota_diagnostic"},
            "unknown comparison family",
        )
        _require(
            re.fullmatch(
                re.escape(row["family"]) + r"::[A-Za-z0-9_.-]+", row["comparison_id"]
            ),
            "comparison_id and family disagree",
        )
        count = row.get("n_holdout_travellers")
        if count is not None or "interval_precision" in row:
            _require(
                type(count) is int and count >= 2,
                "invalid n_holdout_travellers",
            )
        clear = _flag(row, "individually_clears")
        _expect(row, uncorrected_significant=clear)
        mean = _number(row["mean_advantage_nats"], "mean_advantage_nats")
        _require(not clear or mean > 0, "nonpositive advantage on a clearance")
        floor = _number(row["clustered_ci_low"], "clustered_ci_low")
        _require(not clear or floor > 0, "nonpositive clustered_ci_low on a clearance")
        # A regime aggregates lower bounds across realizations. Only a
        # generator lane can supply the other endpoint of the same interval.
        if row.get("clustered_ci_high") is not None:
            _require(not regime, "unexpected clustered_ci_high for a regime")
            _number(row["clustered_ci_high"], "clustered_ci_high", floor)
    clearers = [r["comparison_id"] for r in rows if r["individually_clears"]]
    groups = comparison_group_counts(rows)
    _expect(
        data,
        family_size=len(rows),
        group_counts=groups,
        n_individually_clearing=len(clearers),
        n_uncorrected_significant=len(clearers),
    )
    _expect(
        data["headline"], n_uncorrected_clearers=len(clearers), clearer_ids=clearers
    )
    if "primary_individual" in data:
        _expect(
            data,
            primary_individual=sum(
                groups.get(name, {}).get("individual", 0)
                for name in ("aif_regime", "sota_lane")
            ),
        )
    if "diagnostic_holm" in data:
        _expect(
            data,
            diagnostic_holm=sum(
                groups.get(name, {}).get("holm", 0)
                for name in ("aif_regime_diagnostic", "sota_diagnostic")
            ),
        )
    p = [_number(r["uncorrected_p"], "uncorrected_p", 0, 1) for r in rows]
    exact = "probability_precision" in data or any("bootstrap_p" in row for row in rows)
    if exact:
        _expect(data, probability_precision="producer")
        p = [_number(row["bootstrap_p"], "bootstrap_p", 0, 1) for row in rows]
    for row, raw in zip(rows, p, strict=True):
        if exact:
            _expect(row, uncorrected_p=round(raw, 6))
        n_boot = row.get("n_boot")
        if n_boot is not None:
            raw = bootstrap_tail(raw, n_boot, exact=exact)
            if exact:
                _expect(row, p_resolution_floor=round(1 / (n_boot + 1), 6))
        # A regime's extremal endpoints and maximum tail can come from
        # different realizations. Its sign checks belong on the source draws.
        if row["family"] not in {"sota_lane", "sota_diagnostic"}:
            continue
        full_precision = "interval_precision" in row
        if full_precision:
            _expect(row, interval_precision="producer")
            _require(exact and n_boot is not None, "missing exact lane tail")
            _number(row["clustered_ci_high"], "clustered_ci_high")
        if n_boot is not None:
            check_percentile_signs(
                raw,
                n_boot,
                row["clustered_ci_low"],
                row.get("clustered_ci_high"),
                exact=full_precision,
            )
        if full_precision or {"leakage_floor_ok", "lane_gate_clears"} & row.keys():
            safe = _flag(row, "leakage_floor_ok")
            _expect(row, lane_gate_clears=safe and row["individually_clears"])
    # Older portable ledgers have only the joint decisions. If any separate
    # threshold fields are present, require and check the complete set.
    eps = 0.0 if exact else 0.5e-6 + 1e-14
    separate = (
        bool({"n_primary", "n_diagnostic", "n_raw_below_alpha"} & data.keys())
        or "n_meeting_threshold" in data["holm"]
        or "n_meeting_threshold" in data["benjamini_hochberg"]
        or any(
            {"raw_below_alpha", "holm_meets_threshold", "bh_meets_threshold"}
            & row.keys()
            for row in rows
        )
    )
    if separate:
        alpha = _number(data["alpha"], "alpha", 0, 1)
        for row, raw in zip(rows, p, strict=True):
            below = _flag(row, "raw_below_alpha")
            _require(
                max(0, raw - eps) < alpha if below else min(1, raw + eps) >= alpha,
                f"{row['comparison_id']} inconsistent raw_below_alpha",
            )
        _expect(
            data,
            n_raw_below_alpha=sum(row["raw_below_alpha"] for row in rows),
            n_primary=sum(row["family"] in {"aif_regime", "sota_lane"} for row in rows),
            n_diagnostic=sum(
                row["family"] in {"aif_regime_diagnostic", "sota_diagnostic"}
                for row in rows
            ),
        )
    for label, block, threshold, adjust in (
        ("holm", "holm", "alpha", holm_adjusted_pvalues),
        ("bh", "benjamini_hochberg", "fdr_q", benjamini_hochberg_adjusted_pvalues),
    ):
        cutoff = _number(data[threshold], threshold, 0, 1)
        # For summaries without full input precision, monotonicity of both
        # corrections bounds the family-wide effect of display rounding.
        lower = adjust([max(0.0, x - eps) for x in p])
        upper = adjust([min(1.0, x + eps) for x in p])
        survivors = []
        for row, lo, hi in zip(rows, lower, upper, strict=True):
            key = f"{label}_adjusted_p"
            adj = _number(row[key], key, 0, 1)
            if exact:
                _expect(row, **{key: round(lo, 6)})
            else:
                lo, hi = max(lo, adj - eps), min(hi, adj + eps)
            _require(lo <= hi, f"{row['comparison_id']} inconsistent {key}")
            won = _flag(row, f"{label}_survives")
            clear = row["individually_clears"]
            if separate:
                meets = _flag(row, f"{label}_meets_threshold")
                _require(
                    lo <= cutoff if meets else hi > cutoff,
                    f"{row['comparison_id']} inconsistent {label}_meets_threshold",
                )
                _require(
                    won == (meets and clear),
                    f"{row['comparison_id']} inconsistent {label}_survives",
                )
            _require(
                (clear and lo <= cutoff) if won else (not clear or hi > cutoff),
                f"{row['comparison_id']} inconsistent {label}_survives",
            )
            if won:
                survivors.append(row["comparison_id"])
        _expect(data[block], n_survivors=len(survivors), survivor_ids=survivors)
        if separate:
            _expect(
                data[block],
                n_meeting_threshold=sum(
                    row[f"{label}_meets_threshold"] for row in rows
                ),
            )
        if label == "holm":
            _expect(data["headline"], any_holm_survivor=bool(survivors))
        else:
            _expect(data[block], q=cutoff)


def _replay_ledger(runs_dir: str | Path, ledger: dict) -> dict:
    """Check every reported decision and numerical value against the sources."""
    validate_ledger_decisions(ledger)
    rebuilt = build_multiplicity_ledger(
        runs_dir, runs_dir=runs_dir, alpha=ledger["alpha"], fdr_q=ledger["fdr_q"]
    )
    # The same table may have moved. Do not follow the saved host path.
    # Compare the entire result, including losers, decisions and summaries.
    rebuilt.pop("input_runs_dir")
    _expect(ledger, **rebuilt)
    return rebuilt


def read_source_ledger(path: Path, *, allow_comparison_map: bool = False) -> dict:
    """Reproduce any saved ledger, even if its version or hashes were removed."""
    if not path.is_file():
        return {}
    ledger = read_comparison_artifact(path)
    # A standalone regime diagnostic can join a bare comparison map when
    # neither half supplies a study. A full family must always be replayed.
    if (
        allow_comparison_map
        and set(ledger) == {"comparisons"}
        and not (path.parent / "sota_program_gate.json").exists()
    ):
        return ledger
    try:
        _replay_ledger(path.parent, ledger)
    except (KeyError, ValueError, TypeError, ArithmeticError, AttributeError) as exc:
        raise MultiplicityLedgerError(f"inconsistent source ledger: {exc}") from exc
    return ledger


def diagnostic_family_evidence(runs_dir: str | Path, ledger: dict) -> dict:
    """Report current joint-family custody, without promoting any scientific gate."""
    try:
        rebuilt = _replay_ledger(runs_dir, ledger)
        hashes = rebuilt["source_artifact_sha256"]
        complete = {
            "aif_regime_sota_gate.json",
            "aif_regime_diagnostic_repetitions.csv",
            "sota_program_robustness_grid.json",
            "sota_program_robustness_grid.csv",
        } <= hashes.keys()
        current = complete and hashes == comparison_source_hashes(runs_dir)
        ids = sorted(
            row["comparison_id"]
            for row in rebuilt["comparisons"]
            if "diagnostic" in row["family"]
        )
        return {
            "status": "current_joint_family" if current else "unavailable_or_stale",
            "current": current,
            "diagnostic_comparison_ids": ids,
            "diagnostic_comparison_count": len(ids),
            "family_size": rebuilt["family_size"],
            "source_artifact_sha256": ledger.get("source_artifact_sha256", {}),
        }
    except (
        OSError,
        MultiplicityLedgerError,
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        AttributeError,
    ) as exc:
        return {"status": "unavailable_or_stale", "current": False, "reason": str(exc)}


def _verified_sign_grid(data: dict) -> tuple[int, bool, float]:
    """Reconstruct unanimity from distinct seed-by-level cells, excluding clean reports."""
    if not any(
        key in data
        for key in (
            "cross_realization_draw_rows",
            "cross_realization_rows",
            "cross_realization_generator_seeds",
            "cross_realization_eps_levels",
        )
    ):
        # Counts alone remain readable but cannot establish a sign decision.
        return 0, False, 0.0
    try:
        rows = data["cross_realization_draw_rows"]
        summary = data["cross_realization_rows"]
        levels = [r["eps"] for r in summary]
        seeds = sorted({r["generator_seed"] for r in rows})
        _require(
            seeds
            and all(
                type(r["generator_seed"]) is int and r["generator_seed"] >= 0
                for r in rows
            ),
            "invalid generator seeds",
        )
        _require(levels and len(levels) == len(set(levels)), "duplicate noise levels")
        for level in levels:
            _number(level, "eps", 0, 1)
        _expect(data, cross_realization_n_draws=len(seeds))
        if (
            "cross_realization_generator_seeds" in data
            or "cross_realization_eps_levels" in data
        ):
            declared = data["cross_realization_generator_seeds"]
            _require(
                isinstance(declared, list)
                and all(type(s) is int for s in declared)
                and sorted(declared) == seeds,
                "inconsistent draw IDs",
            )
            _expect(data, cross_realization_eps_levels=levels)
        if "rows" in data:
            _require(
                levels == [r["eps"] for r in data["rows"]],
                "noise levels differ from the primary sweep",
            )
        cells = {}
        for r in rows:
            key = (r["generator_seed"], _number(r["eps"], "eps", 0, 1))
            _require(key not in cells, "duplicate seed and noise level")
            cells[key] = _number(r["aif_advantage_over_hard_nats"], "mean advantage")
        _require(
            set(cells) == {(seed, level) for seed in seeds for level in levels},
            "incomplete grid",
        )
        noisy_fractions, noisy_sd, means = [], [], []
        for r in summary:
            values = [cells[seed, r["eps"]] for seed in seeds]
            fraction = sum(v > 0 for v in values) / len(seeds)
            _expect(r, n_generator_draws=len(seeds), fraction_draws_positive=fraction)
            mean = math.fsum(values) / len(values)
            deviation = stdev(values) if len(values) > 1 else 0.0
            means.append(mean)
            _expect(
                r,
                mean_advantage_nats=mean,
                between_draw_sd_nats=deviation,
                between_draw_min_nats=min(values),
                between_draw_max_nats=max(values),
            )
            if r["eps"] > 0:
                noisy_fractions.append(fraction)
                noisy_sd.append(deviation)
        _expect(
            data,
            cross_realization_max_between_draw_sd=max(noisy_sd, default=0.0),
            cross_realization_advantage_monotone_mean=all(
                b >= a - 1e-9 for a, b in pairwise(means)
            ),
        )
        minimum = min(noisy_fractions, default=0.0)
        _expect(
            data,
            cross_realization_sign_stable_under_noise=minimum == 1,
            cross_realization_min_fraction_positive_under_noise=minimum,
        )
        return len(seeds), minimum == 1, minimum
    except (TypeError, KeyError, ValueError, ArithmeticError) as exc:
        raise MultiplicityLedgerError(
            f"invalid partial-observability draw grid: {exc}"
        ) from exc


def _partial_observability_entry(
    runs_dir: Path, *, family_size: int, alpha: float
) -> dict:
    """Evaluate the separate soft-versus-hard replication criterion."""

    path = runs_dir / "partial_observability_analysis.json"
    data = read_comparison_artifact(path)
    n_draws, sign_stable, min_fraction_positive = _verified_sign_grid(data)
    max_noise_advantage = _number(
        data.get("max_noise_advantage_nats", 0.0), "max_noise_advantage_nats"
    )
    # Probability of unanimity in one direction conditional on a fixed count
    # under independent, equally likely signs. Selection is not adjusted here.
    sign_test_bound = 0.5**n_draws if n_draws > 0 else 1.0
    bonferroni_threshold = alpha / family_size if family_size > 0 else alpha
    # How many unanimous draws the sign-test alone would need to clear that threshold —
    # an actionable, derived target, not a claim that the result currently requires it.
    min_draws = (
        math.ceil(math.log(bonferroni_threshold) / math.log(0.5))
        if 0.0 < bonferroni_threshold < 1.0
        else None
    )
    return {
        "in_inferential_bootstrap_family": False,
        "criterion": "exploratory unanimity across distinct generator seeds",
        "draw_grid_verified": bool(n_draws),
        "n_distinct_generator_seeds": n_draws,
        "independence_assumed": True,
        "n_independent_draws": n_draws,
        "sign_stable_under_noise": sign_stable,
        "min_within_draw_fraction_positive": round(min_fraction_positive, 6),
        "max_noise_advantage_nats": round(max_noise_advantage, 6),
        "sign_test_bound": round(sign_test_bound, 8),
        "bonferroni_per_comparison_threshold": round(bonferroni_threshold, 8),
        "survives_family_bonferroni": bool(
            sign_stable and n_draws > 0 and sign_test_bound <= bonferroni_threshold
        ),
        "min_draws_for_family_bonferroni": min_draws,
        "validity_note": (
            "The posterior predictive distribution minimizes expected log loss under "
            "the fitted model. Strict improvement requires distinct predictions. "
            "The sign bound assumes independent, equally likely signs and applies "
            "to unanimity in the specified direction at a fixed draw count. "
            "The exploratory selection among inspected draw counts is unadjusted."
        ),
        "boundary": (
            "Exploratory sensitivity check under a known synthetic emission. "
            "The Bonferroni reference threshold uses the bootstrap family size. "
            "It does not establish superiority over other belief filters."
        ),
    }


def comparison_group_counts(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Count decisions after adjustment over the whole family, never per group."""
    groups = {}
    for row in rows:
        name = str(row.get("family", "unclassified"))
        counts = groups.setdefault(
            name, dict(comparisons=0, individual=0, holm=0, bh=0)
        )
        counts["comparisons"] += 1
        counts["individual"] += int(
            bool(row.get("individually_clears", row.get("uncorrected_significant")))
        )
        counts["holm"] += int(bool(row.get("holm_survives")))
        counts["bh"] += int(bool(row.get("bh_survives")))
    return groups


def build_multiplicity_ledger(
    project_root: str | Path,
    *,
    alpha: float = DEFAULT_ALPHA,
    fdr_q: float = DEFAULT_FDR_Q,
    runs_dir: str | Path | None = None,
) -> dict:
    """Assemble the multiplicity-corrected ledger payload from live artifacts."""

    root = Path(project_root)
    runs = Path(runs_dir) if runs_dir is not None else root / "output" / "runs"
    _require(0 < _number(alpha, "alpha", 0, 1) <= 1, "nonpositive alpha")
    _number(fdr_q, "fdr_q", 0, 1)
    comparisons = enumerate_comparison_family(runs)
    comparisons = sorted(comparisons, key=lambda c: c.comparison_id)

    pvalues = [c.one_sided_p for c in comparisons]
    holm = holm_adjusted_pvalues(pvalues)
    bh = benjamini_hochberg_adjusted_pvalues(pvalues)

    rows: list[dict] = []
    for comp, holm_p, bh_p in zip(comparisons, holm, bh):
        rows.append(
            {
                "comparison_id": comp.comparison_id,
                "family": comp.family,
                "description": comp.description,
                "mean_advantage_nats": comp.mean_advantage_nats,
                "clustered_ci_low": comp.clustered_ci_low,
                "uncorrected_p": round(comp.one_sided_p, 6),
                "bootstrap_p": comp.one_sided_p,
                # Threshold-only decisions use the same precision as the gate.
                "raw_below_alpha": bool(comp.one_sided_p < alpha),
                "holm_meets_threshold": bool(holm_p <= alpha),
                "bh_meets_threshold": bool(bh_p <= fdr_q),
                "individually_clears": comp.individually_clears,
                # Single source of truth for "clears before correction": the pipeline's own
                # CI-based gate verdict (comp.individually_clears), NOT an independently
                # recomputed one_sided_p < alpha check. The two constructs are not guaranteed
                # to agree — clustered_ci_low is a percentile bound (effectively a stricter
                # one-sided alpha here) while one_sided_p < alpha uses a looser threshold — so
                # a comparison whose own CI never separated from zero could still register as
                # an "uncorrected clearance" under the old definition. Bug found + fixed
                # 2026-07-02 (session 27): confirmed on live data that aif_regime::
                # symmetric_noise_045 had clustered_ci_low < 0 (individually_clears=False) yet
                # scored uncorrected_significant=True, manufacturing a clearance the pipeline's
                # own decision rule never produced.
                "uncorrected_significant": bool(comp.individually_clears),
                "holm_adjusted_p": round(holm_p, 6),
                # A comparison can only "survive correction" if it cleared to begin with —
                # correction promotes from an already-cleared uncorrected result, it cannot
                # resurrect one that never cleared. Gating on individually_clears here closes
                # the mirror-image of the uncorrected_significant bug above (Forge HIGH-1,
                # session 27): without this gate, a comparison whose CI never separated from
                # zero could still register holm_survives=True purely from a small raw p-value,
                # producing the self-contradictory "survives multiplicity correction but never
                # cleared uncorrected" state. Regression-locked by
                # test_holm_bh_survival_requires_individually_clears.
                "holm_survives": bool(holm_p <= alpha and comp.individually_clears),
                "bh_adjusted_p": round(bh_p, 6),
                "bh_survives": bool(bh_p <= fdr_q and comp.individually_clears),
                "n_holdout_travellers": comp.n_holdout_travellers,
                "n_boot": comp.n_boot,
                # the smallest reportable Davison-Hinkley p at this B; documents
                # the granularity behind six-decimal adjusted p-values.
                "p_resolution_floor": (
                    round(1.0 / (comp.n_boot + 1), 6) if comp.n_boot else None
                ),
            }
        )
        # Additive per-row completeness (never a verdict input). SOTA lanes carry a coherent
        # same-comparison bootstrap upper edge; regimes carry the worst-realization advantage
        # (the honest conjunction floor). A regime clustered_ci_high is DELIBERATELY omitted:
        # min_clustered_ci_low and max_clustered_ci_high come from DIFFERENT realizations, so
        # pairing them would imply a false single-comparison interval.
        if comp.family in {"sota_lane", "sota_diagnostic"}:
            if comp.exact_interval:
                rows[-1]["interval_precision"] = "producer"
            if comp.leakage_floor_ok is not None:
                rows[-1]["leakage_floor_ok"] = comp.leakage_floor_ok
                rows[-1]["lane_gate_clears"] = (
                    comp.individually_clears and comp.leakage_floor_ok
                )
            rows[-1]["clustered_ci_high"] = (
                comp.clustered_ci_high if comp.clustered_ci_high is not None else None
            )
        if comp.family in {"aif_regime", "aif_regime_diagnostic"}:
            rows[-1]["min_advantage_nats"] = (
                comp.min_advantage_nats if comp.min_advantage_nats is not None else None
            )

    family_size = len(comparisons)
    groups = comparison_group_counts(rows)
    n_primary = sum(
        groups.get(name, {}).get("comparisons", 0)
        for name in ("aif_regime", "sota_lane")
    )
    n_diagnostic = sum(
        groups.get(name, {}).get("comparisons", 0)
        for name in ("aif_regime_diagnostic", "sota_diagnostic")
    )
    n_raw = sum(row["raw_below_alpha"] for row in rows)
    n_holm = sum(row["holm_meets_threshold"] for row in rows)
    n_bh = sum(row["bh_meets_threshold"] for row in rows)
    n_individually_clearing = sum(1 for r in rows if r["individually_clears"])
    n_uncorrected_significant = sum(1 for r in rows if r["uncorrected_significant"])
    n_holm_survivors = sum(1 for r in rows if r["holm_survives"])
    n_bh_survivors = sum(1 for r in rows if r["bh_survives"])
    holm_survivor_ids = [r["comparison_id"] for r in rows if r["holm_survives"]]
    bh_survivor_ids = [r["comparison_id"] for r in rows if r["bh_survives"]]

    # These maxima summarize all individual clearances, regardless of family.
    clearer_rows = [r for r in rows if r["uncorrected_significant"]]
    headline = {
        "n_uncorrected_clearers": len(clearer_rows),
        "any_holm_survivor": bool(n_holm_survivors > 0),
        "max_clearer_holm_adjusted_p": (
            round(max(r["holm_adjusted_p"] for r in clearer_rows), 6)
            if clearer_rows
            else None
        ),
        "clearer_ids": [r["comparison_id"] for r in clearer_rows],
        "max_clearer_mean_advantage_nats": (
            round(max(r["mean_advantage_nats"] for r in clearer_rows), 6)
            if clearer_rows
            else None
        ),
        "max_clearer_ci_low": (
            round(max(r["clustered_ci_low"] for r in clearer_rows), 6)
            if clearer_rows
            else None
        ),
        "family_min_advantage_nats": round(
            min(r["mean_advantage_nats"] for r in rows), 6
        ),
        "family_max_advantage_nats": round(
            max(r["mean_advantage_nats"] for r in rows), 6
        ),
        "min_lane_holdout_travellers": (
            min(
                r["n_holdout_travellers"]
                for r in rows
                if r["n_holdout_travellers"] is not None
            )
            if any(r["n_holdout_travellers"] is not None for r in rows)
            else None
        ),
        "min_n_boot": (
            min(r["n_boot"] for r in rows if r["n_boot"])
            if any(r["n_boot"] for r in rows)
            else None
        ),
        "max_p_resolution_floor": (
            max(r["p_resolution_floor"] for r in rows if r["p_resolution_floor"])
            if any(r["p_resolution_floor"] for r in rows)
            else None
        ),
    }

    partial_obs = _partial_observability_entry(
        runs, family_size=family_size, alpha=alpha
    )

    draws = partial_obs["n_independent_draws"]
    if not draws:
        replication = "No independent draws were available for the separate sign check."
    elif not partial_obs["sign_stable_under_noise"]:
        replication = (
            f"The separate sign check did not find unanimity across {draws} draws."
        )
    else:
        decision = "meets" if partial_obs["survives_family_bonferroni"] else "exceeds"
        replication = (
            f"The exploratory sign check found unanimity across {draws} distinct seeds. "
            f"The one-sided probability bound {decision} the Bonferroni reference cutoff."
        )
    verdict = (
        f"Across {n_primary} canonical and {n_diagnostic} diagnostic comparisons, "
        f"{n_raw} raw p-values fall below {alpha} and {n_individually_clearing} "
        f"comparisons pass their individual gates. Of {n_holm} meeting the Holm "
        f"threshold, {n_holm_survivors} also pass the gate. Of {n_bh} meeting "
        f"the Benjamini–Hochberg threshold, {n_bh_survivors} also pass the gate. "
        "The program also requires every canonical lane to pass its leakage screen. "
        f"{replication} All measurements concern synthetic data."
    )

    return {
        "schema": MULTIPLICITY_LEDGER_SCHEMA,
        "probability_precision": "producer",
        "alpha": alpha,
        "fdr_q": fdr_q,
        "input_runs_dir": str(runs.resolve()),
        "source_artifact_sha256": comparison_source_hashes(runs),
        # Factual descriptors of how each comparison's clustered_ci_low is constructed: a
        # two-sided 95% percentile bootstrap interval whose LOWER edge is the 2.5th percentile.
        # Documentation only — no verdict reads these; the clearance rule is the pipeline's own
        # gate verdict (individually_clears), unchanged.
        "ci_level": 0.95,
        "ci_lower_percentile": 2.5,
        "family_definition": (
            "Canonical regime and cross-generator lane comparisons, declared "
            "diagnostic cells and separately repeated diagnostic regimes. Each "
            "regime contributes its largest one-sided p-value. Phase segments "
            "and the model-smoothing sweep are outside this family."
        ),
        "family_size": family_size,
        "n_primary": n_primary,
        "n_diagnostic": n_diagnostic,
        "n_raw_below_alpha": n_raw,
        "n_individually_clearing": n_individually_clearing,
        "n_uncorrected_significant": n_uncorrected_significant,
        "holm": {
            "control": "family-wise error rate under arbitrary dependence",
            "n_meeting_threshold": n_holm,
            "n_survivors": n_holm_survivors,
            "survivor_ids": holm_survivor_ids,
        },
        "benjamini_hochberg": {
            "control": "false-discovery rate; valid under independence or PRDS (assumption stated, not claimed)",
            "q": fdr_q,
            "n_meeting_threshold": n_bh,
            "n_survivors": n_bh_survivors,
            "survivor_ids": bh_survivor_ids,
        },
        "headline": headline,
        "comparisons": rows,
        "group_counts": groups,
        "primary_individual": sum(
            groups.get(name, {}).get("individual", 0)
            for name in ("aif_regime", "sota_lane")
        ),
        "diagnostic_holm": sum(
            groups.get(name, {}).get("holm", 0)
            for name in ("aif_regime_diagnostic", "sota_diagnostic")
        ),
        "partial_observability_positive": partial_obs,
        "verdict": verdict,
        "boundary": (
            "Multiplicity audit of synthetic software measurements on the pinned generator. "
            "Both adjustments use the full family. Survival also requires the "
            "source gate. No oracle-beating, state-of-the-art, or real-mobility claim."
        ),
    }


def run_and_write_multiplicity_ledger(
    project_root: str | Path,
    out_dir: str | Path | None = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    fdr_q: float = DEFAULT_FDR_Q,
    runs_dir: str | Path | None = None,
) -> Path:
    """Build the ledger and write ``multiplicity_ledger.json`` under ``out_dir``."""

    root = Path(project_root)
    payload = build_multiplicity_ledger(
        root, alpha=alpha, fdr_q=fdr_q, runs_dir=runs_dir
    )
    target_dir = Path(out_dir) if out_dir is not None else root / "output" / "runs"
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "multiplicity_ledger.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path
