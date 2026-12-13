"""Sampling efficiency for teacher-distillation rows: exact prompt deduplication, trivial-turn downsampling and the
entropy weight of a soft row. Pure Python on `kl_distill.jsonl` rows (`prompt`, `completions`, `rewards` in the
probability space), so it runs before any GPU is reserved.

Dedup keeps one row per distinct state with the count-weighted mean distribution. Cross-entropy is linear in the
target, so that row times its `count` has the summed loss of its copies; training weighs each distinct state once,
and `count` stays on the row for a trainer that wants the copies' weight back.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

# How far a row's rewards may sum from 1 and still be read as the teacher's probabilities.
PROB_SUM_TOLERANCE = 1e-4


def row_entropy(probs: Sequence[float]) -> float:
    """The Shannon entropy (nats) of `probs`; zero-probability actions add nothing."""
    return -math.fsum(p * math.log(p) for p in probs if p > 0.0)


def _row_probs(row: Mapping[str, Any]) -> list[float]:
    probs = [float(p) for p in row["rewards"]]
    if not probs or not all(math.isfinite(p) and p >= 0.0 for p in probs):
        raise ValueError(f"rewards {probs} are not probabilities; export the rows with the probability reward space")
    if abs(math.fsum(probs) - 1.0) > PROB_SUM_TOLERANCE:
        raise ValueError(f"rewards {probs} sum to {math.fsum(probs)}, not 1; export with the probability reward space")
    return probs


def _row_key(row: Mapping[str, Any]) -> str:
    replies = [[message["content"] for message in completion] for completion in row["completions"]]
    return json.dumps([row["prompt"], replies], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _row_count(row: Mapping[str, Any]) -> int:
    count = row.get("count", 1)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"a row's count must be a positive int, got {count!r}")
    return count


def source_seeds(row: Mapping[str, Any]) -> set[str]:
    """Collect all run identifiers before a merge discards the duplicate row."""
    result = set()
    for src in (row, row.get("metadata") or {}):
        result.update(str(src[key]) for key in ("seed", "id", "group_id") if src.get(key) not in (None, ""))
        result.update(str(seed) for seed in src.get("source_seeds", ()) if seed)
    return result


def deduplicate_kl_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Merge rows with the same prompt and replies into one, in order of first appearance.

    The merged row is the first copy with `rewards` the count-weighted mean distribution and `count` the copies it
    stands for (a row without `count` is one copy). Returns the rows and `{"rows_in", "rows_out", "dedup_dropped"}`.
    Raises ValueError on rewards that are not a distribution or a bad count.
    """
    merged: dict[str, dict[str, Any]] = {}
    sums: dict[str, list[list[float]]] = {}
    lineage: dict[str, set[str]] = {}
    for row in rows:
        key, count = _row_key(row), _row_count(row)
        weighted = [count * p for p in _row_probs(row)]
        if key not in merged:
            merged[key], sums[key] = {**row, "rewards": list(row["rewards"]), "count": 0}, [[] for _ in weighted]
        if len(weighted) != len(sums[key]):
            raise ValueError("rows with the same prompt and replies score different numbers of actions")
        incoming = source_seeds(row)
        origins = lineage.setdefault(key, set(incoming))
        if bool(origins) != bool(incoming):
            raise ValueError("cannot merge seeded and unseeded rows")
        origins.update(incoming)
        merged[key]["count"] += count
        for terms, value in zip(sums[key], weighted, strict=True):
            terms.append(value)
    for key, row in merged.items():
        if len(sums[key][0]) == 1:
            continue  # a row with no duplicate keeps its rewards as written
        if lineage[key] - source_seeds(row):
            row["source_seeds"] = sorted(lineage[key])
        mean = [math.fsum(terms) / row["count"] for terms in sums[key]]
        total = math.fsum(mean)
        row["rewards"] = [p / total for p in mean]
    out = list(merged.values())
    return out, {"rows_in": len(rows), "rows_out": len(out), "dedup_dropped": len(rows) - len(out)}


def _keep_draw(seed: int, key: str) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def downsample_trivial_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    trivial_threshold: float = 0.98,
    trivial_keep_prob: float = 0.25,
    keep_non_combat: bool = True,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep every pivotal row (top probability below `trivial_threshold`), every row with `in_combat` False when
    `keep_non_combat`, and each trivial row with probability `trivial_keep_prob`, in order.

    A trivial row's draw hashes `seed` with its prompt and replies, so the same row is kept or dropped in any order or
    batch. Returns the rows and `{"pivotal_rows", "macro_rows", "trivial_rows", "trivial_dropped"}`. Raises ValueError
    on a threshold outside (0, 1], a keep probability outside [0, 1] or rewards that are not a distribution.
    """
    if not 0.0 < trivial_threshold <= 1.0 or not 0.0 <= trivial_keep_prob <= 1.0:
        raise ValueError(
            f"need 0 < trivial_threshold <= 1 and 0 <= trivial_keep_prob <= 1, got {trivial_threshold}, "
            f"{trivial_keep_prob}"
        )
    kept: list[dict[str, Any]] = []
    stats = dict.fromkeys(("pivotal_rows", "macro_rows", "trivial_rows", "trivial_dropped"), 0)
    for row in rows:
        if max(_row_probs(row)) < trivial_threshold:
            stats["pivotal_rows"] += 1
        elif keep_non_combat and row.get("in_combat") is False:
            stats["macro_rows"] += 1
        else:
            stats["trivial_rows"] += 1
            if _keep_draw(seed, _row_key(row)) >= trivial_keep_prob:
                stats["trivial_dropped"] += 1
                continue
        kept.append(dict(row))
    return kept, stats


def apply_sampling(
    rows: Sequence[Mapping[str, Any]],
    *,
    deduplicate: bool = False,
    trivial_threshold: float = 0.98,
    trivial_keep_prob: float = 1.0,
    keep_non_combat: bool = True,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """`deduplicate_kl_rows` when `deduplicate`, then `downsample_trivial_rows` when `trivial_keep_prob` is below 1;
    returns the rows and `{"rows_in", "rows_out", "dedup_dropped", "trivial_dropped"}`."""
    out, stats = [dict(row) for row in rows], {"rows_in": len(rows), "dedup_dropped": 0, "trivial_dropped": 0}
    if deduplicate:
        out, dedup = deduplicate_kl_rows(out)
        stats["dedup_dropped"] = dedup["dedup_dropped"]
    if trivial_keep_prob < 1.0:
        out, trivial = downsample_trivial_rows(
            out,
            trivial_threshold=trivial_threshold,
            trivial_keep_prob=trivial_keep_prob,
            keep_non_combat=keep_non_combat,
            seed=seed,
        )
        stats["trivial_dropped"] = trivial["trivial_dropped"]
    return out, stats | {"rows_out": len(out)}


def validate_entropy_weight_alpha(alpha: float) -> None:
    """Raise ValueError unless `alpha` is finite and non-negative."""
    if not (math.isfinite(alpha) and alpha >= 0.0):
        raise ValueError(f"entropy_weight_alpha must be finite and non-negative, got {alpha}")


def compute_sample_weight(probs: Sequence[float], *, entropy_weight_alpha: float = 0.0) -> float:
    """`1 + alpha * H(probs)`: a soft row's loss weight, exactly 1.0 at alpha 0. Raises ValueError on a bad alpha."""
    validate_entropy_weight_alpha(entropy_weight_alpha)
    return 1.0 + entropy_weight_alpha * row_entropy(probs)
