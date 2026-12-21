"""The source, caption and chart must describe the same synthetic signatures."""

import json

import numpy as np
import pytest

from active_fractal_rabbit.figure_renderers.catalog import _signature_caption
from active_fractal_rabbit.privacy_frontier import (
    co_travel_coincidence_rate,
    trace_unicity,
)
from active_fractal_rabbit.visual_claim_audit import (
    _source_conditioned_visual_violations,
)

SOURCE = "output/runs/privacy_frontier_analysis.json"


def test_repeat_visits_distinguish_signatures_without_increasing_pair_weight():
    ids = np.array([0, 0, 1, 2])
    cells = np.array([4, 4, 4, 5])
    times = np.array([2, 2, 2, 2])
    assert trace_unicity(ids, cells, times) == 1.0
    assert co_travel_coincidence_rate(ids, cells, times) == pytest.approx(1 / 3)


@pytest.mark.parametrize("fraction", [0, 6 / 7, 1])
@pytest.mark.parametrize("source", ["the supplied simulation", "the fixture"])
def test_printed_fraction_and_source_follow_the_correct_row(tmp_path, fraction, source):
    data = dict(
        source_label=source,
        frontier=[
            dict(modalities="time_only", co_travel_coincidence=0.5),
            dict(modalities="all", co_travel_coincidence=fraction),
        ],
    )
    path = tmp_path / SOURCE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data))
    caption = _signature_caption(data)
    printed = f"{fraction:.2f}"
    assert printed in caption and source in caption

    def violations(label):
        return _source_conditioned_visual_violations(
            tmp_path, "privacy_frontier", label, SOURCE
        )

    assert not violations(caption)
    assert violations(caption.replace(printed, "0.89"))
    assert violations(caption.replace(source, "a different trace"))


@pytest.mark.parametrize("values", [[], [True], ["0.9"], [1.001], [-1], [0.3, 0.7]])
def test_invalid_or_ambiguous_signature_data_fails_audit(tmp_path, values):
    payload = {
        "frontier": [dict(modalities="all", co_travel_coincidence=x) for x in values]
    }
    path = tmp_path / SOURCE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload))
    caption = _signature_caption(payload)
    assert "unavailable" in caption
    assert _source_conditioned_visual_violations(
        tmp_path, "privacy_frontier", caption, SOURCE
    )
