"""Validate the bootstrap comparisons before computing any family decisions."""

from __future__ import annotations

import hashlib
import math

from .artifact_checks import _expect, _flag, _number, _require
from .score_checks import check_scores, declares_scores


def resample_count(value: int) -> int:
    _require(type(value) is int and value > 0, "invalid number of resamples")
    return value


def bootstrap_tail(value: float, n_boot: int, *, exact: bool = True) -> float:
    """Return (1 + nonpositive draws) / (B + 1).

    A six-place historical value identifies a unique draw count only when
    the step size is at least one unit in that last decimal place. Current
    producers and exact probability fields must already have the raw value.
    """
    denominator = resample_count(n_boot) + 1
    tail = _number(value, "one_sided_p", 0, 1)
    successes = round(tail * denominator)
    raw = successes / denominator
    _require(
        successes > 0
        and (
            tail == raw
            or (not exact and denominator <= 1_000_000 and tail == round(raw, 6))
        ),
        "tail probability is incompatible with the declared resample count",
    )
    return raw


def check_percentile_signs(
    tail: float,
    n_boot: int,
    low: float,
    high: float | None,
    *,
    exact: bool,
) -> None:
    """Check the signs possible for one draw's validated bootstrap tail.

    The first k sorted means are nonpositive. Linear interpolation can produce
    either sign if the two order statistics straddle k. A rounded historical
    zero cannot distinguish a small positive value from a nonpositive one.
    """
    k = round(tail * (n_boot + 1)) - 1
    for value, numerator in ((low, 1), (high, 39)):
        if value is None or (not exact and value == 0):
            continue
        # The 2.5th and 97.5th percentile positions are (B - 1) times
        # 1/40 and 39/40 respectively, using zero-based indices.
        left, remainder = divmod((n_boot - 1) * numerator, 40)
        right = left + int(remainder != 0)
        _require(
            k <= right if value > 0 else k > left,
            "bootstrap percentile sign contradicts the nonpositive draw count",
        )


def _roster(params: dict, key: str, rows: dict) -> list[str]:
    ids = params[key]
    _require(
        isinstance(ids, list)
        and ids
        and all(isinstance(s, str) and s for s in ids)
        and len(set(ids)) == len(ids)
        and isinstance(rows, dict)
        and set(rows) == set(ids),
        f"incomplete or duplicate {key}",
    )
    resample_count(params["n_boot"])
    if "canonical" in params:
        _flag(params, "canonical")
    return ids


def _exact_producer(data: dict) -> bool:
    if "comparison_precision" not in data:
        return False
    _expect(data, comparison_precision="producer")
    _flag(data["run_parameters"], "canonical")
    return True


def _check_holdout(row: dict, data: dict, *, exact: bool, regime: bool) -> None:
    """Check the paired sample and replay the declared synthetic partition."""
    params = data.get("run_parameters", {})
    provenance = row.get("provenance", {})
    _require(isinstance(provenance, dict), "invalid provenance")
    # Sparse historical summaries need not declare a split or sample size.
    if (
        not (exact or declares_scores(data))
        and "n_holdout_travellers" not in row
        and "split" not in provenance
    ):
        return
    count = row["n_holdout_travellers"]
    _require(type(count) is int and count >= 2, "invalid holdout count")
    for source in (row, params):
        if "n_travellers" in source:
            total = source["n_travellers"]
            _require(type(total) is int and count < total, "invalid training partition")
    # Earlier full leaderboards also declared exact traveller IDs and counts.
    locked = (
        exact
        and ("schema" in data or "n_travellers" in params or "protocol" in provenance)
    ) or declares_scores(data)
    if not locked and "split" not in provenance:
        return
    from .sota_benchmark import _locked_holdout_size

    split = provenance["split"]
    _require(isinstance(split, dict), "invalid locked split")
    total = row["n_travellers"]
    _expect(split, n_travellers=total, n_holdout_travellers=count)
    ids = split["holdout_traveller_ids"]
    _require(
        isinstance(ids, list)
        and len(ids) == count
        and all(type(t) is int for t in ids)
        and ids == sorted(set(ids)),
        "inconsistent holdout traveller IDs",
    )
    fraction = _number(split["holdout_fraction"], "holdout_fraction", 0, 1)
    _require(
        0 < fraction < 1 and count == _locked_holdout_size(total, fraction),
        "inconsistent holdout fraction",
    )
    train, held = split["n_train_steps"], split["n_holdout_steps"]
    # The first report primes each held-out traveller before scoring.
    _require(
        type(train) is int
        and train >= total - count
        and type(held) is int
        and held >= 2 * count,
        "inconsistent split step counts",
    )
    if (locked and not regime) or "n_scored_steps" in provenance:
        _expect(provenance, n_scored_steps=held - count)
    seed = split["seed"]
    _require(type(seed) is int and seed >= 0, "invalid split seed")
    for obj in (params, row, row.get("definition", {}), split.get("lane_metadata", {})):
        _require(isinstance(obj, dict), "invalid split metadata")
        if "split_seed" in obj:
            _expect(obj, split_seed=seed)
    for obj in (params, split.get("lane_metadata", {})):
        if locked or "n_travellers" in obj:
            _expect(obj, n_travellers=total)
    if locked:
        _replay_split(row, params, split, regime=regime)


def _replay_split(row: dict, params: dict, split: dict, *, regime: bool) -> None:
    """Recreate current generators' zero-based traveller IDs and locked seed."""
    import numpy as np

    from .sota_benchmark import (
        DEFAULT_HOLDOUT_FRACTION,
        DEFAULT_SPLIT_SEED,
        _locked_holdout_ids,
    )

    expected = DEFAULT_SPLIT_SEED
    if regime:
        from .aif_regime_search import DEFAULT_AIF_REGIME_SPLIT_SEED

        expected = DEFAULT_AIF_REGIME_SPLIT_SEED
        if params.get("diagnostic"):
            _expect(params, split_seed=expected)
        else:
            expected += params["realization_seeds"].index(row["realization_seed"])
        _expect(row, split_seed=expected)
    elif params.get("diagnostic"):
        from .sota_stressors import DIAGNOSTIC_SPLIT_SEED

        expected = DIAGNOSTIC_SPLIT_SEED
        _expect(row["definition"], split_seed=expected)
    _require(
        split["holdout_fraction"] == DEFAULT_HOLDOUT_FRACTION
        and split["seed"] == expected,
        "unexpected split parameters",
    )
    ids = _locked_holdout_ids(
        np.arange(split["n_travellers"]), DEFAULT_HOLDOUT_FRACTION, expected
    )
    _expect(split, holdout_traveller_ids=sorted(ids))


def _check_retained_reports(name: str, row: dict, params: dict) -> None:
    """Recount the reports that prime and score each diagnostic traveller."""
    from .sota_stressors import (
        DEFAULT_REPORTING_GAP_MIN_KEEP,
        DIAGNOSTIC_CELL_SPECS,
        _diagnostic_profile,
    )

    profile, seed, noise = DIAGNOSTIC_CELL_SPECS[name]
    _, budget, _ = _diagnostic_profile(profile)
    provenance = row["provenance"]
    split = provenance["split"]
    meta = split["lane_metadata"]
    for record in (meta, row["definition"]):
        _expect(record, profile=profile, generator_seed=seed, noise_seed=noise)
    _expect(
        meta,
        lane_id=name,
        n_reports_before_thinning_per_traveller=budget,
        spatial_bins=params["spatial_bins"],
        draw_identity=f"{profile}:{seed}",
    )
    # Only the two missingness profiles thin reports. The other generators
    # retain the full per-traveller budget.
    minimum = budget
    if profile in {"reporting_gap", "high_motion"}:
        minimum = DEFAULT_REPORTING_GAP_MIN_KEEP
        _expect(meta, min_keep_per_traveller=minimum)
    reports = meta["retained_reports_per_traveller"]
    _require(
        isinstance(reports, dict)
        and set(reports) == {str(i) for i in range(split["n_travellers"])}
        and all(type(n) is int and minimum <= n <= budget for n in reports.values()),
        "inconsistent retained traveller reports",
    )
    held = [reports[str(i)] for i in split["holdout_traveller_ids"]]
    total = sum(reports.values())
    _expect(split, n_train_steps=total - sum(held), n_holdout_steps=sum(held))
    # A first observation alone cannot contribute a paired prediction.
    _expect(row, n_holdout_travellers=sum(n > 1 for n in held))
    _expect(provenance, n_scored_steps=sum(n - 1 for n in held))
    _expect(row["bounded_m10_analyses"], source_rows=total)


def _check_leaderboard(data: dict, *, regime: bool) -> None:
    """Bind one score per candidate and split to both declared table formats."""
    from .sota_program_harness import (
        CANDIDATE_FAMILIES,
        SOTA_PROGRAM_LEADERBOARD_HEADER,
        leaderboard_csv_bytes,
    )

    if regime:
        from .aif_regime_search import AIF_REGIME_SEARCH_HEADER

        columns = AIF_REGIME_SEARCH_HEADER
        samples = {
            (r["regime_id"], r["realization_seed"]): r
            for r in data["realization_summaries"]
        }
    else:
        columns = SOTA_PROGRAM_LEADERBOARD_HEADER
        samples = data["diagnostic_lanes"]
        _expect(
            data,
            candidate_count=len(CANDIDATE_FAMILIES),
            row_count=len(samples) * len(CANDIDATE_FAMILIES),
        )
    _expect(data, leaderboard_columns=columns)
    board = data.get("leaderboard_rows")
    _require(isinstance(board, list), "invalid candidate leaderboard")
    grouped = {key: [] for key in samples}
    for item in board:
        _require(
            isinstance(item, dict) and set(item) == set(columns),
            "invalid leaderboard columns",
        )
        key = (item["regime_id"], item["realization_seed"]) if regime else item["lane"]
        _require(key in samples, "unknown candidate split")
        grouped[key].append(item)
        sample = samples[key]
        _expect(item, locked_split_scored=True)
        if regime:
            _expect(
                item,
                train_only_transition=True,
                realization_seed=sample["realization_seed"],
                n_travellers=sample["n_travellers"],
                split_seed=sample["split_seed"],
                noise_seed=sample["noise_seed"],
            )
        else:
            _expect(item, n_scored_steps=sample["provenance"]["n_scored_steps"])
    for key, sample in samples.items():
        check_scores(sample, grouped[key], regime=regime, flat=True)
    if "leaderboard_csv_sha256" in data:
        projected = leaderboard_csv_bytes(board, columns)
        _require(
            hashlib.sha256(projected).hexdigest() == data["leaderboard_csv_sha256"],
            "diagnostic CSV disagrees with the candidate leaderboard",
        )


def _measurement(
    row: dict, data: dict, *, exact: bool, regime: bool
) -> tuple[float, float, float, float]:
    """Validate a single paired result, without assuming its CI contains the mean."""
    n_boot = data["run_parameters"]["n_boot"]
    tail = bootstrap_tail(row["one_sided_p"], n_boot, exact=exact)
    mean = _number(row["mean_difference_nats_fair_minus_aif"], "paired mean")
    low = _number(row["clustered_ci_low"], "clustered_ci_low")
    high = _number(row["clustered_ci_high"], "clustered_ci_high", low)
    check_percentile_signs(tail, n_boot, low, high, exact=exact)
    _check_holdout(row, data, exact=exact, regime=regime)
    if exact or "provenance" in row:
        _expect(row["provenance"], n_boot=n_boot, p_resolution_floor=1 / (n_boot + 1))
    candidate = "best_aif_loss" if regime else "aif_loss"
    if exact or candidate in row or "strongest_fair_loss" in row:
        from .sota_program_harness import LEAKAGE_FLOOR_NATS

        aif = _number(row[candidate], candidate, 0)
        fair = _number(row["strongest_fair_loss"], "strongest_fair_loss", 0)
        # Old summaries independently rounded both losses and their difference.
        _require(
            math.isclose(
                fair - aif,
                mean,
                rel_tol=1e-12,
                abs_tol=1e-14 if exact else 1.5e-6 + 1e-14,
            ),
            "inconsistent paired mean",
        )
        _expect(row, leakage_floor_ok=aif > LEAKAGE_FLOOR_NATS)
    return tail, mean, low, high


def validate_lanes(data: dict, *, diagnostic: bool = False) -> None:
    """Require every declared lane, including failures, to carry its own verdict."""
    full = declares_scores(data)
    if not full and not any(
        k in data
        for k in ("run_parameters", "schema", "diagnostic_lanes", "robustness_summary")
    ):
        rows = data.get("lanes", {})
        _require(isinstance(rows, dict), "malformed lanes")
        for row in rows.values():
            if isinstance(row, dict):
                _check_holdout(row, data, exact=False, regime=False)
        return  # historical tables without any roster declaration
    params = data["run_parameters"]
    rows = data["diagnostic_lanes" if diagnostic else "lanes"]
    ids = _roster(params, "lanes", rows)
    if params.get("canonical"):
        from .sota_program_harness import (
            CANONICAL_LANES,
            DEFAULT_N_BOOT,
            canonical_run_parameter_violations,
        )

        _expect(params, lanes=list(CANONICAL_LANES), n_boot=DEFAULT_N_BOOT)
        _require(
            not canonical_run_parameter_violations(params),
            "invalid canonical lane parameters",
        )
    exact = _exact_producer(data)
    if exact and diagnostic:
        _expect(params, diagnostic=True, canonical=False, expected_cell_count=len(ids))
    check_samples = diagnostic and (exact or full)
    embedded = not diagnostic and (
        full or any("candidate_rows" in row for row in rows.values())
    )
    if embedded:
        from .sota_program_harness import (
            AIF_CANDIDATE_NAME,
            SOTA_PROGRAM_LEADERBOARD_HEADER,
        )

        if full or "aif_candidate" in data:
            _expect(data, aif_candidate=AIF_CANDIDATE_NAME)
        if full or "candidate_table_contract" in data:
            _expect(
                data["candidate_table_contract"],
                columns=SOTA_PROGRAM_LEADERBOARD_HEADER,
            )
    passed = []
    for name in ids:
        row = rows[name]
        _, mean, low, _ = _measurement(row, data, exact=exact, regime=False)
        clears = mean > 0 and low > 0
        _expect(row, aif_beats_strongest_fair=clears)
        safe = _flag(row, "leakage_floor_ok") if "leakage_floor_ok" in row else True
        passed.append(clears and safe)
        if check_samples:
            _check_retained_reports(name, row, params)
        if embedded:
            check_scores(row, row.get("candidate_rows"), regime=False, flat=False)
    if check_samples:
        _check_leaderboard(data, regime=False)
    if exact or "gate_clears" in data:
        _expect(data, gate_clears=all(passed))
    if exact:
        status = "sota_program_cleared" if all(passed) else "sota_program_not_cleared"
        _expect(data, status="diagnostic_stressors_scored" if diagnostic else status)


def _check_regime(
    name: str,
    summary: dict,
    draws: list[dict],
    data: dict,
    *,
    exact: bool,
    complete: bool,
) -> None:
    params = data["run_parameters"]
    seeds, n_boot = params["realization_seeds"], params["n_boot"]
    _expect(summary, n_realizations=len(seeds), realization_seeds=seeds)
    _number(summary["min_clustered_ci_low"], "min_clustered_ci_low")
    _number(summary["mean_advantage_nats"], "mean_advantage_nats")
    gate = _flag(summary, "gate_clears")
    tails = [bootstrap_tail(r["one_sided_p"], n_boot, exact=exact) for r in draws]
    _require(
        bootstrap_tail(summary["one_sided_p_max"], n_boot, exact=exact) == max(tails),
        "inconsistent maximum realization probability",
    )
    if exact or "one_sided_p_min" in summary:
        _require(
            bootstrap_tail(summary["one_sided_p_min"], n_boot, exact=exact)
            == min(tails),
            "inconsistent minimum realization probability",
        )
    if (
        not complete
        and not gate
        and all(
            set(r) == {"regime_id", "realization_seed", "one_sided_p"} for r in draws
        )
    ):
        # An abbreviated historical negative can contribute its tail, never a win.
        return
    eligible = _flag(summary, "eligible_for_regime_sota")
    from .aif_regime_search import build_aif_regime_specs

    spec = build_aif_regime_specs().get(name)
    if spec is not None:
        _require(
            eligible == spec.eligible_for_regime_sota, "invalid regime eligibility"
        )
    means, lows, highs, clears, safe = [], [], [], [], []
    for row in draws:
        _, mean, low, high = _measurement(row, data, exact=exact, regime=True)
        leak_ok = _flag(row, "leakage_floor_ok")
        clear = eligible and leak_ok and mean > 0 and low > 0
        _expect(row, realization_clears=clear)
        clears.append(clear)
        safe.append(leak_ok)
        means.append(mean)
        lows.append(low)
        highs.append(high)
    if declares_scores(data):
        _expect(
            summary,
            best_aif_candidates=sorted({r["best_aif_candidate"] for r in draws}),
            strongest_fair_baselines=sorted(
                {r["strongest_fair_baseline"] for r in draws}
            ),
        )
    _expect(summary, gate_clears=all(clears))
    if exact or "all_leakage_floor_ok" in summary:
        _expect(summary, all_leakage_floor_ok=all(safe))
    if exact or "status" in summary:
        _expect(summary, status="regime_cleared" if gate else "regime_not_cleared")
    if exact or "regime_id" in summary:
        _expect(summary, regime_id=name)
    expected = dict(
        mean_advantage_nats=math.fsum(means) / len(means),
        min_advantage_nats=min(means),
        min_clustered_ci_low=min(lows),
    )
    if exact or "max_clustered_ci_high" in summary:
        expected["max_clustered_ci_high"] = max(highs)
    for key, value in expected.items():
        # Earlier six-place draws may accompany full-precision diagnostic summaries.
        allowance = (
            1e-14
            if exact
            else (1e-6 if key == "mean_advantage_nats" else 0.5e-6) + 1e-14
        )
        _require(
            math.isclose(
                _number(summary[key], key), value, abs_tol=allowance, rel_tol=1e-12
            ),
            f"inconsistent {key} for {name}",
        )
    _require(
        not gate or summary["min_clustered_ci_low"] > 0, "nonpositive interval floor"
    )


def validate_regimes(data: dict, *, diagnostic: bool = False) -> None:
    """Check a declared seed-by-regime grid and its all-realization rule."""
    full = declares_scores(data)
    if not full and not any(
        k in data
        for k in (
            "run_parameters",
            "schema",
            "realization_summaries",
            "diagnostic_repetitions",
        )
    ):
        return
    params = data["run_parameters"]
    summaries = data["regime_summaries"]
    ids = _roster(params, "regime_ids", summaries)
    seeds = params["realization_seeds"]
    _require(
        isinstance(seeds, list)
        and seeds
        and all(type(s) is int and s >= 0 for s in seeds)
        and len(seeds) == len(set(seeds)),
        "invalid realization seeds",
    )
    exact = _exact_producer(data)
    if exact and not diagnostic:
        repeated = data["diagnostic_repetitions"]
        _expect(
            repeated,
            comparison_precision="producer",
            status="diagnostic_repetitions_scored",
        )
        _expect(
            repeated["run_parameters"],
            regime_ids=ids,
            n_boot=params["n_boot"],
            boot_seed=params["boot_seed"],
            n_travellers=params["n_travellers"],
            spatial_bins=params["spatial_bins"],
            diagnostic=True,
            canonical=False,
        )
    if (exact and not diagnostic) or "n_realizations" in params:
        _expect(params, n_realizations=len(seeds))
    if params.get("canonical"):
        from .aif_regime_search import (
            CANONICAL_AIF_REGIMES,
            DEFAULT_AIF_REGIME_REALIZATION_SEEDS,
            DEFAULT_AIF_REGIME_N_BOOT,
            DEFAULT_AIF_REGIME_N_TRAVELLERS,
            DEFAULT_BOOT_SEED,
            DEFAULT_SPATIAL_BINS,
            DEFAULT_GEN_SEEDS,
        )

        _expect(
            params,
            regime_ids=list(CANONICAL_AIF_REGIMES),
            realization_seeds=list(DEFAULT_AIF_REGIME_REALIZATION_SEEDS),
            n_boot=DEFAULT_AIF_REGIME_N_BOOT,
            n_realizations=len(DEFAULT_AIF_REGIME_REALIZATION_SEEDS),
            n_travellers=DEFAULT_AIF_REGIME_N_TRAVELLERS,
            boot_seed=DEFAULT_BOOT_SEED,
            spatial_bins=DEFAULT_SPATIAL_BINS,
        )
        _expect(
            data["diagnostic_repetitions"]["run_parameters"],
            regime_ids=ids,
            realization_seeds=list(DEFAULT_GEN_SEEDS),
            n_boot=params["n_boot"],
            diagnostic=True,
            canonical=False,
        )
    draws = data["realization_summaries"]
    expected = {(name, seed) for name in ids for seed in seeds}
    _require(
        isinstance(draws, list)
        and len(draws) == len(expected)
        and all(type(r["realization_seed"]) is int for r in draws)
        and {(r["regime_id"], r["realization_seed"]) for r in draws} == expected,
        "incomplete realization grid",
    )
    if diagnostic:
        _expect(
            data,
            expected_realization_count=len(expected),
            scored_realization_count=len(expected),
            all_realizations_scored=True,
        )
    for name in ids:
        _check_regime(
            name,
            summaries[name],
            [r for r in draws if r["regime_id"] == name],
            data,
            exact=exact,
            complete=diagnostic or "canonical" in params or "schema" in data,
        )
    if exact or full:
        _check_leaderboard(data, regime=True)
    if ((exact or full) and not diagnostic) or "gate_clears" in data:
        cleared = [summaries[name] for name in ids if summaries[name]["gate_clears"]]
        _expect(data, gate_clears=bool(cleared), cleared_regime_count=len(cleared))
        if exact or (full and not diagnostic):
            from .aif_regime_search import _best_cleared_regime

            selected = _best_cleared_regime(cleared)
            best = selected or {}
            _expect(
                data,
                status="regime_qualified_sota_cleared"
                if selected
                else "regime_qualified_sota_not_cleared",
                best_cleared_regime=selected,
                best_cleared_regime_id=best.get("regime_id", "none"),
                best_min_advantage_nats=best.get("min_advantage_nats"),
                best_min_clustered_ci_low=best.get("min_clustered_ci_low"),
                best_aif_candidates=best.get("best_aif_candidates", []),
                best_strongest_fair_baselines=best.get("strongest_fair_baselines", []),
            )
