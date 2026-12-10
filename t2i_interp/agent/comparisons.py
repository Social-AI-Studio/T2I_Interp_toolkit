"""Paired comparisons. The sampling unit is the example, not a pixel or token."""

from __future__ import annotations

import random

from t2i_interp.agent.errors import AgentError


def _numeric(row: dict, metric: str):
    metrics = row.get("metrics") or {}
    if metric in metrics and isinstance(metrics[metric], (int, float)) and not isinstance(metrics[metric], bool):
        return float(metrics[metric])
    value = row.get(metric)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def paired_mean_difference(rows_a: list[dict], rows_b: list[dict], metric: str, *, n_boot: int = 1000, seed: int = 0) -> dict:
    def key(row: dict):
        if "prompt_id" not in row or "seed" not in row:
            raise AgentError("each example needs prompt_id and seed before it can be paired")
        return (str(row["prompt_id"]), int(row["seed"]))

    map_a = {key(row): row for row in rows_a}
    map_b = {key(row): row for row in rows_b}
    if set(map_a) != set(map_b):
        only_a = sorted(set(map_a) - set(map_b))
        only_b = sorted(set(map_b) - set(map_a))
        raise AgentError(
            "pairing mismatch: prompt_id and seed sets differ "
            f"(only in A: {only_a[:5]}, only in B: {only_b[:5]})"
        )
    paired = []
    excluded = []
    for pair in sorted(map_a):
        left = _numeric(map_a[pair], metric)
        right = _numeric(map_b[pair], metric)
        record = {
            "prompt_id": pair[0],
            "seed": pair[1],
            "a": left,
            "b": right,
            "example_ids": [map_a[pair].get("example_id"), map_b[pair].get("example_id")],
        }
        if left is None or right is None:
            record["reason"] = "non-numeric or unclear value kept in the denominator, omitted from the mean"
            excluded.append(record)
        else:
            record["diff"] = right - left
            paired.append(record)
    n = len(paired)
    estimate = None
    low = None
    high = None
    if n:
        diffs = [row["diff"] for row in paired]
        estimate = sum(diffs) / n
        if n >= 2:
            rng = random.Random(seed)
            means = []
            for _ in range(n_boot):
                draw = [diffs[rng.randrange(n)] for _ in range(n)]
                means.append(sum(draw) / n)
            means.sort()
            low = means[int(0.025 * (n_boot - 1))]
            high = means[min(n_boot - 1, int(0.975 * (n_boot - 1)))]
    spatial = any("n_spatial" in row or "spatial_positions" in row for row in rows_a + rows_b)
    return {
        "method": "paired_mean_difference",
        "metric": metric,
        "sampling_unit": "example",
        "n_pairs": len(map_a),
        "n_numeric": n,
        "n_excluded_from_mean": len(excluded),
        "excluded": excluded,
        "mean_difference_b_minus_a": estimate,
        "ci95": [low, high] if low is not None else None,
        "pairs": paired,
        "spatial_positions_treated_as_independent": False,
        "note": (
            "Spatial positions were present and were not used as the sample size."
            if spatial
            else "Bootstrap resamples examples, not pixels or tokens."
        ),
    }
