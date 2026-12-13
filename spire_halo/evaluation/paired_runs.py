"""Compare two full-run benchmark summaries on the same seeds."""

import argparse
import json
import math
import random
import sys
from pathlib import Path


def compare(base, student):
    """Report paired changes, percentile bootstrap intervals and a two-sided exact sign test on discordant wins."""
    for key in ("character", "ascension", "stop_after_act", "temperature", "seed", "prompt_mode", "batch_size"):
        if base["config"][key] != student["config"][key]:
            raise ValueError(f"mismatched {key}")
    if base["config"].get("health_summary", "off") != student["config"].get("health_summary", "off"):
        raise ValueError("mismatched health summary")
    if base["config"].get("decoder", "reference") != student["config"].get("decoder", "reference"):
        raise ValueError("mismatched decoder")
    if base["config"]["stop_after_act"] is not None:
        raise ValueError("use full runs without a stop after an act")

    def index(summary):
        rows = {r["seed"]: r for r in summary["per_run"]}
        seeds = summary["config"]["seeds"]
        if not rows or len(rows) != len(summary["per_run"]) or len(rows) != len(seeds) or set(rows) != set(seeds):
            raise ValueError("missing or duplicate run seeds")
        for row in rows.values():
            if any(
                row.get(k)
                for k in ("stuck", "truncated", "infrastructure_failure", "engine_failure", "engine_error", "error")
            ):
                raise ValueError(f"incomplete run {row['seed']}")
            if row.get("invalid_terminated") and (row["acts_cleared"] or row["run_won"]):
                raise ValueError("ambiguous invalid termination")
        return rows

    left, right = index(base), index(student)
    if left.keys() != right.keys():
        raise ValueError("different run seeds")
    seeds = sorted(left)
    result = {"runs": len(left), "seeds": seeds}
    if any("invalid_actions" in r for r in (*left.values(), *right.values())):
        result["invalid_actions"] = {}
        for name, rows in (("reference", left), ("candidate", right)):
            counts = {k: rows[k]["invalid_actions"] for k in seeds if rows[k]["invalid_actions"]}
            result["invalid_actions"][name] = {
                "count": sum(counts.values()),
                "by_seed": counts,
                "decisions": sum(rows[k]["decisions"] for k in seeds)
                if all("decisions" in r for r in rows.values())
                else None,
            }
    for field in ("act1_clear", "floor9", "run_won", "floor", "acts_cleared"):
        a = [_value(left[k], field) for k in seeds]
        b = [_value(right[k], field) for k in seeds]
        changes = [y - x for x, y in zip(a, b, strict=True)]
        n = len(changes)
        rng = random.Random(42)
        samples = sorted(sum(rng.choices(changes, k=n)) / n for _ in range(10000))
        net = sum(changes)
        gains = sum(x > 0 for x in changes)
        losses = sum(x < 0 for x in changes)
        result[field] = {
            "delta": net / n,
            "by_seed": dict(zip(seeds, changes, strict=True)),
            "all_tied": gains + losses == 0,
            "degenerate_ci": samples[249] == samples[9749],
            "ci95": [samples[249], samples[9749]],
            "reference": sum(a) / n,
            "candidate": sum(b) / n,
            "gains": gains,
            "losses": losses,
            "ties": n - gains - losses,
            "leave_one_out": [(net - max(changes)) / (n - 1), (net - min(changes)) / (n - 1)] if n > 1 else None,
        }
        if field in ("act1_clear", "floor9", "run_won"):
            total = gains + losses
            p = min(1.0, 2 * sum(math.comb(total, i) for i in range(min(gains, losses) + 1)) / 2**total)
            result[field].update(exact_p=p, discordant=total, reference_count=sum(a), candidate_count=sum(b))
            if not total:
                result[field].update(
                    discordance_upper95=1 - 0.05 ** (1 / n),
                    warning="No discordant pairs. The interval cannot establish equivalence.",
                )
    return result


def _value(row, field):
    if field == "act1_clear":
        return int(row["acts_cleared"] >= 1)
    if field == "floor9":
        return int(row["floor"] >= 9)
    return int(row[field])


def holm(p_values):
    """Adjust a predeclared family of primary exact tests, including non-discordant pairs."""
    if not p_values or any(not 0 <= p <= 1 for p in p_values.values()):
        raise ValueError("invalid test family")
    adjusted = {}
    previous = 0.0
    for i, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        previous = max(previous, min(1.0, p * (len(p_values) - i)))
        adjusted[name] = previous
    return adjusted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("student", type=Path)
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(compare(json.loads(args.base.read_text()), json.loads(args.student.read_text())), indent=2) + "\n"
    )
