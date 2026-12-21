"""The repeat figure must keep data availability separate from trend evidence."""

from pathlib import Path
import matplotlib.pyplot as plt
import pytest

from active_fractal_rabbit.figure_renderers.privacy import (
    _privacy_utility_repeats,
    _repeat_headline,
)


@pytest.mark.parametrize(
    "flags,distinct,clears,title",
    [
        ([True, False], 2, False, "Repeated trend unconfirmed"),
        ([True, None], 1, False, "Incomplete audit"),
        ([True, True], 1, False, "Only one distinct input"),
        ([True, True], 2, True, "Repeated trend confirmed on these inputs"),
        ([True, False], 2, True, "Repeated trend unconfirmed"),
        ([], 0, False, "No completed inputs"),
    ],
)
def test_completion_and_evidence_are_independent(
    flags, distinct, clears, title, tmp_path: Path
):
    rows = []
    for idx, flag in enumerate(flags):
        name = "canonical_fixture" if idx == 0 else f"variance_realization_{idx}"
        row = {"realization_id": name, "status": "unavailable"}
        if flag is not None:
            row.update(
                status="completed",
                utility_monotone_decreasing=flag,
                risk_monotone_decreasing=True,
                finest_excess_utility_bits=1.4,
                coarsest_excess_utility_bits=0.4,
                min_collection_found=True,
                graceful_degradation_tradeoff=flag,
                duplicate_of_canonical=bool(idx and distinct == 1),
            )
        rows.append(row)
    data = dict(
        rows=rows, distinct_draws=distinct, can_claim_graceful_repeated_tradeoff=clears
    )
    counts, outcome = _repeat_headline(data, rows)
    done = sum(flag is not None for flag in flags)
    assert f"{done} of {len(flags)} completed" in counts
    assert outcome == title
    if done:
        assert f"Both trends {flags.count(True)}/{done}" in counts
    before = plt.get_fignums()
    dest = tmp_path / "audit.png"
    _privacy_utility_repeats(data, dest, {})
    assert plt.get_fignums() == before
    assert dest.stat().st_size > 1000
