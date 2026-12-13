"""Pair fixed-state predictions by root and decision, including legacy offline exports."""

import json
from pathlib import Path


def _index(path):
    predictions = {}
    with path.open(encoding="utf-8") as handle:
        for record in map(json.loads, handle):
            key = (record["seed"], record["id"])
            if key in predictions:
                raise ValueError(f"duplicate decision {key}")
            predictions[key] = record
    return predictions


def disagreement_report(rows, reference: Path, candidate: Path, out: Path, *, tolerance: float) -> dict:
    """Verify both complete panels against teacher labels and emit every action or status change."""
    left, right = _index(reference), _index(candidate)
    keys = {(r["seed"], r["id"]) for r in rows}
    if not keys or len(keys) != len(rows) or left.keys() != keys or right.keys() != keys:
        raise ValueError("incomplete or mismatched decision panels")
    if out.resolve() in (reference.resolve(), candidate.resolve()):
        raise ValueError("use a separate disagreement output")
    differences = []
    gains = losses = 0
    for row in rows:
        key = (row["seed"], row["id"])
        a, b = left[key], right[key]
        probs = row["teacher_probs"]
        for prediction in (a, b):
            action = prediction["action"]
            status = prediction["status"]
            valid = type(action) is int and action in row["legal_action_ids"]
            if not (
                (valid and status == "valid") or (action is None and status in ("parse_error", "illegal_action_id"))
            ):
                raise ValueError(f"invalid prediction for {key}")
            if (
                any(prediction[k] != row[k] for k in ("step", "encounter", "best_action_id", "teacher_entropy"))
                or prediction["legal_count"] != len(probs)
                or prediction["agreed"] != (valid and probs[action] >= max(probs) - tolerance)
            ):
                raise ValueError(f"teacher mismatch for {key}")
        if (a["action"], a["status"]) == (b["action"], b["status"]):
            continue
        gains += int(b["agreed"] and not a["agreed"])
        losses += int(a["agreed"] and not b["agreed"])
        differences.append(
            {k: row[k] for k in ("seed", "id", "step", "encounter", "best_action_id", "legal_action_ids")}
            | {
                side: {k: p[k] for k in ("action", "status", "agreed")}
                for side, p in (("reference", a), ("candidate", b))
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for item in differences:
            handle.write(json.dumps(item, allow_nan=False) + "\n")
    return {
        "decisions": len(rows),
        "differences": len(differences),
        "candidate_only": gains,
        "reference_only": losses,
        "reference": str(reference),
        "candidate": str(candidate),
        "report": str(out),
    }
