"""Repeated-draw audit for the privacy-utility frontier.

The canonical privacy-utility frontier is a single generated synthetic fixture
measurement. This module adds a narrow repeat surface: it recomputes the same
frontier for the canonical fixture and for variance-realization observation CSVs
when they exist. Missing realization files are reported as unavailable rows, not
silently skipped or imputed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import load_config
from .external_realizations import fixture_digests
from .fractalrabbit import file_sha256
from .robustness import VarianceGeneration
from .privacy_utility_frontier import (
    DEFAULT_GRID_REGIMES,
    DEFAULT_SHUFFLE_SEED,
    DEFAULT_SHUFFLE_TRIALS,
    privacy_utility_frontier,
)

PRIVACY_UTILITY_REPEATS_SCHEMA = "active-fractal-rabbit-privacy-utility-repeats-v1"
DEFAULT_REQUIRED_REALIZATIONS = 10


def privacy_utility_frontier_repeats(
    config_path: str | Path,
    *,
    project_root: str | Path | None = None,
    realization_count: int | None = None,
    generation: VarianceGeneration | None = None,
    grid_regimes: tuple[int, ...] = DEFAULT_GRID_REGIMES,
    n_shuffle: int = DEFAULT_SHUFFLE_TRIALS,
    shuffle_seed: int = DEFAULT_SHUFFLE_SEED,
) -> dict[str, Any]:
    """Audit current producer results or discover files for a standalone rerun.

    Supplying a generation disables directory discovery even for missing draws.
    The standalone default remains the historical ten-realization audit.
    """

    if generation is not None:
        if (
            realization_count is not None
            and realization_count != generation.n_realizations
        ):
            raise ValueError(
                "realization_count disagrees with current variance generation"
            )
        realization_count = generation.n_realizations
    elif realization_count is None:
        realization_count = DEFAULT_REQUIRED_REALIZATIONS
    if type(realization_count) is not int or realization_count < 1:
        raise ValueError("realization_count must be a positive integer")
    if (
        len(grid_regimes) < 2
        or any(type(b) is not int or b <= 0 for b in grid_regimes)
        or any(a <= b for a, b in zip(grid_regimes, grid_regimes[1:]))
    ):
        raise ValueError("repeat audit requires at least two grids from fine to coarse")

    cfg_path = Path(config_path)
    root = (
        Path(project_root).resolve()
        if project_root
        else _project_root_for_config(cfg_path)
    )
    cfg_abs = root / cfg_path if not cfg_path.is_absolute() else cfg_path
    cfg = load_config(cfg_abs)
    if cfg.fractalrabbit.fixture_csv is None:
        raise ValueError("privacy utility repeats require a configured fixture_csv")

    canonical_path = _resolve(root, cfg.fractalrabbit.fixture_csv)
    rows: list[dict[str, Any]] = [
        _completed_row(
            "canonical_fixture",
            canonical_path,
            config_path=cfg_abs,
            grid_regimes=grid_regimes,
            n_shuffle=n_shuffle,
            shuffle_seed=shuffle_seed,
        )
    ]

    for idx in range(1, realization_count + 1):
        name = f"variance_realization_{idx}"
        if generation is None:
            path = root / "output" / "runs" / name / "observations.csv"
            expected = None
        else:
            path, expected = generation.sources.get(name, (None, None))

        reason = None
        if path is None:
            reason = "not returned by the current variance generation"
        elif not path.is_file():
            reason = "missing variance realization observations.csv"
        elif path.is_symlink() or (
            generation is not None and file_sha256(path) != expected
        ):
            reason = "observations changed since variance generation"
        elif (
            generation is not None
            and generation.execution == "fixture"
            and (expected != rows[0]["content_sha256"])
        ):
            reason = "fixture rerun differs from the configured canonical fixture"
        else:
            row = _completed_row(
                name,
                path,
                config_path=cfg_abs,
                grid_regimes=grid_regimes,
                n_shuffle=n_shuffle,
                shuffle_seed=shuffle_seed + idx,
            )
            if generation is None or (
                not path.is_symlink()
                and row["content_sha256"] == expected
                and generation.observations_sha256.get(name, row["observations_sha256"])
                == row["observations_sha256"]
            ):
                rows.append(row)
                continue
            reason = "observations changed during the repeat audit"

        rows.append(
            {
                "realization_id": name,
                "status": "unavailable",
                "source": str(
                    path.relative_to(root) if path.is_relative_to(root) else path
                )
                if path is not None
                else None,
                "reason": reason,
            }
        )

    completed = [row for row in rows if row.get("status") == "completed"]
    unavailable = [row for row in rows if row.get("status") != "completed"]

    # File bytes bind a producer receipt. Draw identity uses the actual parsed
    # reports so a different CSV serialization cannot create a new draw.
    first_seen: dict[str, str] = {}
    for row in completed:
        digest = row["observations_sha256"]
        row["duplicate_of"] = first_seen.get(digest)
        row["duplicate_of_canonical"] = row["duplicate_of"] == "canonical_fixture"
        first_seen.setdefault(digest, row["realization_id"])
    distinct_draws = len(first_seen)
    # Exclude the configured input and both shipped samples by parsed identity.
    excluded = fixture_digests(cfg)
    distinct_nonfixture = len(first_seen.keys() - excluded)
    duplicate_of_canonical_count = sum(
        1 for row in completed if row.get("duplicate_of_canonical")
    )
    bound_count = sum(
        1
        for row in completed[1:]
        if generation is not None
        and generation.observations_sha256.get(row["realization_id"])
        == row["observations_sha256"]
    )
    distinct_current_repeats = bool(
        generation is not None
        and generation.execution == "external"
        and bound_count == realization_count == distinct_nonfixture
        and realization_count >= 2
    )

    graceful_count = sum(
        1 for row in completed if row.get("graceful_degradation_tradeoff") is True
    )
    min_collection_count = sum(
        1 for row in completed if row.get("min_collection_found") is True
    )
    all_required_completed = len(completed) == len(rows)
    all_completed_graceful = bool(completed) and graceful_count == len(completed)

    if not all_required_completed:
        status = "partial_repeats_unavailable"
    elif distinct_draws == 1:
        status = "complete_duplicate_reruns_only"
    else:
        status = "complete"

    return {
        "schema": PRIVACY_UTILITY_REPEATS_SCHEMA,
        "status": status,
        "config": str(cfg_path),
        "canonical_source": str(
            canonical_path.relative_to(root)
            if canonical_path.is_relative_to(root)
            else canonical_path
        ),
        "input_mode": "current_generation"
        if generation is not None
        else "standalone_discovery",
        "generation_id": generation.generation_id if generation is not None else None,
        "execution": generation.execution if generation is not None else None,
        "required_realization_count": realization_count,
        "grid_regimes": list(grid_regimes),
        "completed_count": len(completed),
        "unavailable_count": len(unavailable),
        "all_required_completed": all_required_completed,
        "distinct_draws": distinct_draws,
        "distinct_variance_inputs": distinct_draws - 1,
        "fixture_observations_sha256": sorted(excluded),
        "distinct_nonfixture_inputs": distinct_nonfixture,
        "producer_bound_count": bound_count,
        "distinct_current_repeats": distinct_current_repeats,
        "duplicate_of_canonical_count": duplicate_of_canonical_count,
        "independent_repeats": False if distinct_draws < len(completed) else None,
        "n_graceful_degradation": graceful_count,
        "n_min_collection_found": min_collection_count,
        "can_claim_graceful_repeated_tradeoff": bool(
            all_required_completed
            and all_completed_graceful
            and distinct_current_repeats
        ),
        "can_claim_min_collection_replicates": bool(
            all_required_completed
            and min_collection_count == len(completed)
            and distinct_current_repeats
        ),
        "ranges": _ranges(completed),
        "rows": rows,
        "boundary": (
            "The synthetic audit counts the configured fixture and each completed variance "
            "draw, including copies. Only the distinct total counts identical sequences of "
            "parsed reports once. Unavailable draws enter neither total. "
            "The repeat criteria require every current simulator result and at least two "
            "distinct non-fixture inputs. "
            "A byte digest establishes file identity. Statistical independence remains "
            "unverified even when all observations differ."
        ),
    }


def run_and_write_privacy_utility_repeats(
    config_path: str | Path,
    out_path: str | Path,
    *,
    project_root: str | Path | None = None,
    realization_count: int | None = None,
    generation: VarianceGeneration | None = None,
) -> Path:
    """Write ``privacy_utility_frontier_repeats.json``."""

    payload = privacy_utility_frontier_repeats(
        config_path,
        project_root=project_root,
        realization_count=realization_count,
        generation=generation,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out


def _completed_row(
    realization_id: str,
    observations_path: Path,
    *,
    config_path: Path,
    grid_regimes: tuple[int, ...],
    n_shuffle: int,
    shuffle_seed: int,
) -> dict[str, Any]:
    source_digest = file_sha256(observations_path)
    payload = privacy_utility_frontier(
        config_path,
        observations_path,
        grid_regimes=grid_regimes,
        n_shuffle=n_shuffle,
        shuffle_seed=shuffle_seed,
    )
    if Path(payload["source"]) != observations_path:
        raise ValueError(f"unexpected fallback source while auditing {realization_id}")
    if (
        observations_path.is_symlink()
        or file_sha256(observations_path) != source_digest
    ):
        raise ValueError(f"changed observations while auditing {realization_id}")
    return {
        "realization_id": realization_id,
        "status": "completed",
        "source": str(observations_path),
        "content_md5": _content_md5(observations_path),
        "content_sha256": source_digest,
        "observations_sha256": payload["observations_sha256"],
        "grid_measurements": [
            {
                key: r[key]
                for key in (
                    "spatial_bins",
                    "excess_utility_bits",
                    "reid_event_uniqueness",
                    "shuffle_floor_sd",
                )
            }
            for r in payload["frontier"]
            if r["spatial_bins"] > 0
        ],
        "graceful_degradation_tradeoff": bool(
            payload.get("graceful_degradation_tradeoff")
        ),
        "utility_monotone_decreasing": bool(payload.get("utility_monotone_decreasing")),
        "risk_monotone_decreasing": bool(payload.get("risk_monotone_decreasing")),
        "min_collection_found": bool(
            (payload.get("min_collection_operating_point") or {}).get("found")
            if isinstance(payload.get("min_collection_operating_point"), dict)
            else False
        ),
        "finest_excess_utility_bits": _float(payload.get("finest_excess_utility_bits")),
        "coarsest_excess_utility_bits": _float(
            payload.get("coarsest_excess_utility_bits")
        ),
        "finest_reid_event_uniqueness": _float(
            payload.get("finest_reid_event_uniqueness")
        ),
        "coarsest_reid_event_uniqueness": _float(
            payload.get("coarsest_reid_event_uniqueness")
        ),
        "max_shuffle_floor_sd": _float(payload.get("max_shuffle_floor_sd")),
        "min_reid_among_useful_grids": _float(
            (payload.get("min_collection_operating_point") or {}).get(
                "min_reid_among_useful_grids"
            )
            if isinstance(payload.get("min_collection_operating_point"), dict)
            else 0.0
        ),
    }


def _ranges(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    fields = (
        "finest_excess_utility_bits",
        "coarsest_excess_utility_bits",
        "finest_reid_event_uniqueness",
        "coarsest_reid_event_uniqueness",
        "max_shuffle_floor_sd",
    )
    ranges: dict[str, dict[str, float]] = {}
    for field in fields:
        values = [_float(row.get(field)) for row in rows]
        ranges[field] = {
            "min": min(values) if values else 0.0,
            "max": max(values) if values else 0.0,
        }
    return ranges


def _content_md5(path: Path) -> str:
    """Retain the existing byte checksum separately from parsed input identity."""

    digest = hashlib.md5()  # nosec B324 - non-security content-identity fingerprint
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _resolve(root: Path, path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def _project_root_for_config(config_path: Path) -> Path:
    resolved = config_path.resolve()
    for parent in (resolved.parent, *resolved.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return (
        resolved.parent.parent if resolved.parent.name == "configs" else resolved.parent
    )
