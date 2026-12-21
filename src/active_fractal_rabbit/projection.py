"""Synthetic open-loop speed forecasts under joint and product propagation.

The model and control settings are left untouched. See docs/methods/joint-forecast.md
for the scored objective, contraction bound and interpretation of the certificates.
"""

from __future__ import annotations

import csv
from io import StringIO
from itertools import combinations, product
import json
import math
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np

from .config import load_config
from .factorial_pymdp import build_factorial_pomdp
from .fractalrabbit import file_sha256, parse_waypoint_csv
from .observations import discretize_observations
from .publication import publish_files
from .types import FactorialPomdpModel

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = {
    "small": "data/fixtures/fractalrabbit_sample.csv",
    "large": "data/fixtures/fractalrabbit_sample_large.csv",
}
DEFAULT_OUTPUT = ROOT / "output" / "runs" / "projection"
DEFAULT_HORIZON = 12
DEFAULT_SPEED_CLASS = 2
TIE_ATOL = 1e-12
Row = dict[str, Any]


def _tv(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.abs(p - q).sum() / 2)


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    # The checked model uses positive smoothing. Clamp only round-off at zero.
    return max(0.0, float(np.sum(p * np.log(p / q))))


def _contraction(kernel: np.ndarray) -> float:
    """Dobrushin coefficient, the largest TV between conditional columns."""
    return max(
        float(np.abs(kernel[:, i + 1 :] - col[:, None]).sum(axis=0).max() / 2)
        for i, col in enumerate(kernel.T[:-1])
    )


def _entropy_bound(tv: float, size: int) -> float:
    """Maximum entropy difference when TV is at most tv."""
    d = min(tv, 1 - 1 / size)
    if d == 0:
        return 0.0
    return d * math.log((size - 1) / d) - (1 - d) * math.log1p(-d)


def _marginals(law: np.ndarray) -> tuple[np.ndarray, ...]:
    return law.sum(axis=(1, 2)), law.sum(axis=(0, 2)), law.sum(axis=(0, 1))


def _product(marginals: tuple[np.ndarray, ...]) -> np.ndarray:
    return np.einsum("i,j,k->ijk", *marginals)


def _kernel(model: FactorialPomdpModel, cell: int, movement: int) -> np.ndarray:
    # Conditional columns follow the previous (cell, movement, proxy) order.
    # The proxy control is fixed after verifying it cannot affect speed.
    b, m, r = model.B
    n = math.prod(model.factor_sizes)
    return np.einsum(
        "aij,bjk,ck->abcijk", b[..., cell], m[..., movement], r[..., 0]
    ).reshape(n, n)


def _rollout(
    model: FactorialPomdpModel,
    likelihood: np.ndarray,
    cell: int,
    movement: int,
    horizon: int,
    speed_class: int,
) -> list[Row]:
    action = ("continue", "explore")[cell] + "_" + ("persist", "reset")[movement]
    kernel = _kernel(model, cell, movement)
    contraction = _contraction(kernel)
    classes = len(likelihood)
    speed_contraction = _contraction(likelihood.reshape(classes, -1))
    entropy = -np.sum(likelihood * np.log(likelihood), axis=0)

    def advance(law: np.ndarray) -> np.ndarray:
        forecast = (kernel @ law.ravel()).reshape(law.shape)
        return forecast / forecast.sum()

    def speed(law: np.ndarray) -> tuple[np.ndarray, float]:
        pair = law.sum(axis=2).T
        y = np.einsum("omc,mc->o", likelihood, pair)
        risk = y @ np.log(classes * y)
        return y, float(risk + np.sum(pair * entropy))

    joint = projected = _product(model.D)
    bound = 0.0
    joint_offset = projected_offset = joint_mass = projected_mass = 0.0
    forward = reverse = error_offset = error_slope = 0.0
    rows = []
    for step in range(1, horizon + 1):
        joint = advance(joint)
        unprojected = advance(projected)
        factors = _marginals(unprojected)
        projected = _product(factors)
        true_factors = _marginals(joint)
        y, g = speed(joint)
        z, f = speed(projected)
        joint_offset += g
        projected_offset += f
        joint_mass += float(y[speed_class])
        projected_mass += float(z[speed_class])

        # The recurrence uses only the product rollout and the fixed kernels.
        residual = _tv(unprojected, projected)
        bound = min(1.0, contraction * bound + residual)
        speed_bound = speed_contraction * bound
        error_offset += float(np.ptp(entropy)) * bound + _entropy_bound(
            speed_bound, classes
        )
        error_slope += speed_bound
        # A separate, retrospective tangent bracket uses both forecasts.
        forward += _kl(y, z)
        reverse += _kl(z, y)
        rows.append(
            {
                "step": step,
                "action": action,
                "joint_speed": y.tolist(),
                "projected_speed": z.tolist(),
                "joint_offset": joint_offset,
                "projected_offset": projected_offset,
                "joint_mass": joint_mass,
                "projected_mass": projected_mass,
                "total_correlation_nats": _kl(joint, _product(true_factors)),
                "joint_tv": _tv(joint, projected),
                "marginal_tv": max(
                    _tv(p, q) for p, q in zip(true_factors, factors, strict=True)
                ),
                "speed_tv": _tv(y, z),
                "contraction": contraction,
                "speed_contraction": speed_contraction,
                "projection_residual": residual,
                "joint_tv_bound": bound,
                "speed_tv_bound": speed_bound,
                "error_offset": error_offset,
                "error_slope": error_slope,
                "forward_kl_nats": forward,
                "reverse_kl_nats": reverse,
            }
        )
    return rows


def _decision(rows: list[Row], d: float) -> Row:
    """Evaluate cumulative scores up to their shared softmax normalizer."""

    def costs(mode: str) -> dict[str, float]:
        return {r["action"]: r[f"{mode}_offset"] - d * r[f"{mode}_mass"] for r in rows}

    def winners(scores: dict[str, float]) -> list[str]:
        best = min(scores.values())
        return [a for a, value in scores.items() if value - best <= TIE_ATOL]

    def separated(upper: dict[str, float], lower: dict[str, float], best: str) -> bool:
        return upper[best] + TIE_ATOL < min(v for a, v in lower.items() if a != best)

    joint, projected = costs("joint"), costs("projected")
    exact, approx = winners(joint), winners(projected)
    error = {r["action"]: r["error_offset"] + abs(d) * r["error_slope"] for r in rows}
    regret = min(joint[a] for a in approx) - min(joint.values())
    reversal = set(exact).isdisjoint(approx)
    return {
        "step": rows[0]["step"],
        "logit": d,
        "joint_winners": exact,
        "projected_winners": approx,
        "reversal": reversal,
        "regret_nats": regret if reversal else 0.0,
        "certified": separated(
            {r["action"]: joint[r["action"]] + r["reverse_kl_nats"] for r in rows},
            {r["action"]: joint[r["action"]] - r["forward_kl_nats"] for r in rows},
            exact[0],
        ),
        "projected_certified": separated(
            {a: value + error[a] for a, value in projected.items()},
            {a: value - error[a] for a, value in projected.items()},
            approx[0],
        ),
    }


def _intervals(rows: list[Row], low: float, high: float) -> list[Row]:
    """Intersect affine scores, then merge adjacent spans with the same winners."""
    cuts = {low, high}
    for mode in ("joint", "projected"):
        for a, b in combinations(rows, 2):
            slope = a[f"{mode}_mass"] - b[f"{mode}_mass"]
            if slope:
                tie = (a[f"{mode}_offset"] - b[f"{mode}_offset"]) / slope
                if low < tie < high:
                    cuts.add(tie)
    points = sorted(cuts)
    spans: list[Row] = []
    for left, right in zip(points, points[1:]):
        result = _decision(rows, (left + right) / 2)
        keys = ("joint_winners", "projected_winners", "reversal")
        if spans and all(spans[-1][k] == result[k] for k in keys):
            spans[-1]["upper"] = right
        else:
            spans.append(
                {
                    "step": result["step"],
                    "lower": left,
                    "upper": right,
                    **{k: result[k] for k in keys},
                }
            )
    return spans


def run_projection(
    *,
    fixture: str = "small",
    horizon: int = DEFAULT_HORIZON,
    speed_class: int = DEFAULT_SPEED_CLASS,
    logits: Sequence[float] | None = None,
) -> Row:
    """Compare fixed controls at every prefix of a synthetic forecast, without writes."""
    if fixture not in FIXTURES:
        raise ValueError("fixture must be small or large")
    if type(horizon) is not int or not 1 <= horizon <= 256:
        raise ValueError("horizon must be an integer from 1 to 256")
    grid = [i / 40 for i in range(81)] if logits is None else list(map(float, logits))
    if not grid or any(not math.isfinite(d) or abs(d) > 100 for d in grid):
        raise ValueError("logits must be nonempty and finite within [-100, 100]")
    if grid != sorted(set(grid)) or len(grid) * horizon > 50000:
        raise ValueError(
            "use strictly increasing logits and at most 50000 grid decisions"
        )
    config = ROOT / "configs/default.yaml"
    path = ROOT / FIXTURES[fixture]
    inference = load_config(config).inference
    rows = parse_waypoint_csv(path)
    sequence = discretize_observations(rows, inference)
    model = build_factorial_pomdp(sequence, inference.model)
    speed = model.observation_names.index("speed")
    likelihood = model.A[speed]
    if type(speed_class) is not int or not 0 <= speed_class < len(likelihood):
        raise ValueError(
            f"speed_class must be an integer from 0 to {len(likelihood) - 1}"
        )
    if (
        model.B_dependencies != ((0, 1), (1, 2), (2,))
        or model.A_dependencies[speed] != (1, 0)
        or model.control_names[:2]
        != (
            ("empirical_continuation", "high_entropy_exploration"),
            ("mode_persistence", "mode_reset"),
        )
        or not np.all(model.B[1] == model.B[1][:, :, :1, :])
        or not inference.model.smoothing > 0
    ):
        raise ValueError(
            "expected smoothed factorial speed model with proxy-invariant movement"
        )
    forecasts = [
        _rollout(model, likelihood, c, m, horizon, speed_class)
        for c, m in product(range(2), repeat=2)
    ]
    actions, decisions, intervals, boundaries = [], [], [], []
    for controls in zip(*forecasts, strict=True):
        choices = list(controls)
        actions.extend(choices)
        decisions.extend(_decision(choices, d) for d in grid)
        spans = _intervals(choices, grid[0], grid[-1])
        intervals.extend(spans)
        boundaries.extend(
            _decision(choices, d) for d in [grid[0], *(s["upper"] for s in spans)]
        )
    return {
        "schema": "projection/v1",
        "claim_boundary": "synthetic-only",
        "fixture": fixture,
        "horizon": horizon,
        "speed_class": speed_class,
        "logits": grid,
        "provenance": {
            "fixture_path": FIXTURES[fixture],
            "fixture_sha256": file_sha256(path),
            "config_sha256": file_sha256(config),
            "source_sha256": file_sha256(Path(__file__)),
            "lock_sha256": file_sha256(ROOT / "uv.lock"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "fit_rows": len(rows),
            "within_trajectory_transitions": len(rows)
            - int(np.sum(sequence.is_first_observation)),
            "tie_atol_nats": TIE_ATOL,
            "objective": "cumulative open-loop speed risk plus ambiguity, fixed controls, no holdout",
        },
        "actions": actions,
        "decisions": decisions,
        "intervals": intervals,
        "boundaries": boundaries,
    }


def _csv_bytes(rows: list[Row]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: json.dumps(v) if isinstance(v, (list, bool)) else v
                for k, v in row.items()
            }
        )
    return stream.getvalue().encode("utf-8")


def _check_previous(marker: Path, tables: dict[str, Path]) -> None:
    """Replace only artifacts we can associate with a prior projection report."""
    files = [marker, *tables.values()]
    if marker.parent.is_symlink() or any(p.is_symlink() for p in files):
        raise ValueError("refusing symlinked projection output")
    if not any(p.exists() for p in files):
        return
    if not marker.is_file():
        raise ValueError(f"existing output has no projection report at {marker}")
    previous = json.loads(marker.read_text(encoding="utf-8"))
    if not isinstance(previous, dict) or previous.get("schema") != "projection/v1":
        raise ValueError(f"unrecognized projection report at {marker}")
    for key, path in tables.items():
        rows = previous.get(key)
        if (
            not isinstance(rows, list)
            or not rows
            or not all(isinstance(r, dict) for r in rows)
        ):
            raise ValueError(f"invalid {key} in {marker}")
        if path.exists() and (
            not path.is_file() or path.read_bytes() != _csv_bytes(rows)
        ):
            raise ValueError(f"refusing to replace modified or unrelated file {path}")


def write_projection(report: Row, output_dir: Path = DEFAULT_OUTPUT) -> Path:
    """Stage both tables and publish the self-contained JSON report last."""
    output_dir = Path(output_dir)
    marker = output_dir / "projection.json"
    tables = {k: output_dir / f"projection_{k}.csv" for k in ("actions", "decisions")}
    payload = json.dumps(report, indent=2, allow_nan=False)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".projection-", dir=output_dir.parent) as directory:
        staging = Path(directory)
        for key, path in tables.items():
            (staging / path.name).write_bytes(_csv_bytes(report[key]))
        (staging / marker.name).write_text(payload + "\n", encoding="utf-8")
        _check_previous(marker, tables)
        publish_files(staging, output_dir, marker=marker.name)
    return marker
