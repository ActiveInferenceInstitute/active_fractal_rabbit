"""Recompute the two integrity decisions using paired scores and controls."""

from __future__ import annotations

import re

import numpy as np

from .artifact_checks import _expect, _number, _require
from .poisoning_robustness import POISONING_ROBUSTNESS_SCHEMA, _decisions


def _auc_row(row: dict, n: int) -> list[float]:
    pairs = row["paired_auc_by_seed"]
    _require(isinstance(pairs, list) and len(pairs) == n, "missing paired_auc_by_seed")
    for pair in pairs:
        _require(
            isinstance(pair, list) and len(pair) == 2,
            "expected a pair of AUCs per seed",
        )
        for value in pair:
            _number(value, "paired_auc_by_seed", 0, 1)
    reference, markov = np.asarray(pairs, dtype=float).T
    for label, scores in (
        ("vfe_auc", reference),
        ("markov_auc", markov),
        ("vfe_minus_markov_delta", reference - markov),
    ):
        _expect(
            row,
            **{
                f"{label}_mean": float(scores.mean()),
                f"{label}_ci": np.percentile(scores, [2.5, 97.5]).tolist(),
            },
        )
    r_lo, r_hi = row["vfe_auc_ci"]
    m_lo, m_hi = row["markov_auc_ci"]
    d_lo, d_hi = row["vfe_minus_markov_delta_ci"]
    _expect(
        row,
        ci_separated_vs_chance=r_lo > 0.5,
        ci_separated_vs_markov=r_lo > m_hi,
        vfe_paired_advantage=d_lo > 0,
        marginal_direction=(
            "reference_above"
            if r_lo > m_hi
            else "markov_above"
            if m_lo > r_hi
            else "overlap"
        ),
        paired_direction=(
            "reference_above"
            if d_lo > 0
            else "markov_above"
            if d_hi < 0
            else "includes_zero"
        ),
    )
    _number(row["novelty_auc_mean"], "novelty_auc_mean", 0, 1)
    return markov.tolist()


def _null_scores(control: dict, n: int) -> np.ndarray:
    """The tail, mean and interpolated p95 must come from one set of draws."""
    draws = control.get("null_auc_by_draw")
    _require(isinstance(draws, list) and len(draws) == n, "missing null_auc_by_draw")
    scores = np.array([_number(v, "null_auc_by_draw", 0, 1) for v in draws])
    threshold = float(np.percentile(scores, 95))
    real = _number(control["real_auc"], "real_auc", 0, 1)
    _expect(control, null_p95=threshold, gate_passed=real > threshold)
    return scores


def validate_integrity(
    data: dict, *, lane: str | None = None, observations_sha256: str | None = None
) -> None:
    """Reject partial, stale or contradictory integrity results."""
    _expect(data, schema=POISONING_ROBUSTNESS_SCHEMA)
    _expect(data, status="completed", protocol="reported_prefix_v1", mid_rate=1 / 6)
    _require(data.get("lane") in ("fixture", "external", "unspecified"), "invalid lane")
    digest = data.get("observations_sha256")
    _require(
        isinstance(digest, str) and bool(re.fullmatch("[0-9a-f]{64}", digest)),
        "invalid observations_sha256",
    )
    if lane is not None:
        _expect(data, lane=lane)
    if observations_sha256 is not None:
        _expect(data, observations_sha256=observations_sha256)
    _require(_number(data.get("smoothing"), "smoothing") > 0, "invalid smoothing")
    _require(type(data["n_scored"]) is int and data["n_scored"] > 3, "invalid n_scored")
    _require(type(data["n_null"]) is int and data["n_null"] > 0, "invalid n_null")
    seeds = data["seed_order"]
    _require(
        isinstance(seeds, list) and seeds and type(seeds[0]) is int and seeds[0] >= 0,
        "missing seed_order",
    )
    _expect(data, seed_order=list(range(seeds[0], seeds[0] + len(seeds))))
    modes = {"teleport", "label_flip", "drift"}
    rates = set(data["per_mode"]["teleport"])
    _require(f"{1 / 6:.4f}" in rates, "missing mid_rate")
    for key in rates:
        _require(
            0 < float(key) < 1 and key == f"{float(key):.4f}", "invalid corruption rate"
        )
    baselines = {}
    for role, protocol in (
        ("reported_prefix_v1", data),
        ("clean_fit_sensitivity", data["clean_fit_sensitivity"]),
    ):
        per_mode, null, power = (
            protocol["per_mode"],
            protocol["structure_null"],
            protocol["power_check"],
        )
        _require(set(per_mode) == set(null) == modes, f"{role} missing integrity mode")
        for mode, rows in per_mode.items():
            _require(set(rows) == rates, f"{role} {mode} unmatched rates")
            for key, row in rows.items():
                try:
                    markov = _auc_row(row, len(seeds))
                    shared = (markov, row["novelty_auc_mean"])
                    _require(
                        baselines.setdefault((mode, key), shared) == shared,
                        "unmatched Markov/novelty baseline",
                    )
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{role} {mode} {key}: {exc}") from exc
            # The unshuffled null-control AUC is the very first paired
            # reference score at the declared middle rate in each protocol.
            first_auc = rows[f"{data['mid_rate']:.4f}"]["paired_auc_by_seed"][0][0]
            n_null = data["n_null"]
            scores = _null_scores(null[mode], n_null)
            k = int(np.count_nonzero(scores >= first_auc))
            _expect(
                null[mode],
                real_auc=float(first_auc),
                null_exceedances=k,
                null_mean=float(scores.mean()),
                seed=seeds[0],
                mode=mode,
                rate=data["mid_rate"],
                p_value_method="monte_carlo_plus_one",
                empirical_tail_fraction=k / n_null,
                p_value=(k + 1) / (n_null + 1),
            )
        _null_scores(power, data["n_null"])
        _expect(
            power,
            seed=seeds[0],
            mode="teleport",
            rate=data["mid_rate"],
            injected_spike_nats=2.0,
        )
        for control in [*null.values(), power]:
            real = _number(control["real_auc"], "real_auc", 0, 1)
            threshold = _number(control["null_p95"], "null_p95", 0, 1)
            _expect(control, gate_passed=real > threshold)
        _require(
            power["real_auc"] >= null["teleport"]["real_auc"],
            f"{role} positive spike reduced teleport AUC",
        )
        for name, decision in _decisions(per_mode, null, power).items():
            if isinstance(decision, (str, bool)):
                _expect(protocol, **{name: decision})
    _expect(
        data,
        combined_integrity_gate_passed=(
            data["integrity_gate_passed"]
            and data["clean_fit_sensitivity"]["integrity_gate_passed"]
        ),
    )
