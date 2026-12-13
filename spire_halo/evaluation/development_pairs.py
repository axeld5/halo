"""Fixed A10 development comparisons from complete runs.json exports."""

import argparse
import json
import re
import sys
from pathlib import Path

from spire_halo.env.health import SCOPES
from spire_halo.evaluation.paired_runs import compare, holm
from spire_halo.infra.game_worker import RULES, SEEDS, WIDTHS, difficulty_rules
from spire_halo.infra.long_plan import PINS
from spire_halo.policies.hf_chat import GEMMA_E2B, GEMMA_REVISION

RECOVERY_PAIR = ("teacher", "student_mix")
V4_PAIR = ("matched_balanced_60000", "matched_early_60000")
NATURAL = "matched_natural_22437"
BALANCED = "matched_balanced_natural_22437"
EARLY = "matched_early_f1_8_22437"
CONTRASTS = {
    "sampling": (BALANCED, EARLY),
    "balance": (NATURAL, BALANCED),
    "recipe": (NATURAL, EARLY),
}
SCALE_FIELDS = ("scale_run", "training_commit", "plan", "objective", "epochs", "view")


def validate_terminal_row(
    row: dict, *, expected_seed: str | None = None, ascension: int = 10, act1_only: bool = False
) -> None:
    """Require a complete outcome at the specified difficulty without changing it. Invalid policy terminations count as nonclears."""
    if not isinstance(row, dict) or row.get("seed") not in SEEDS:
        raise ValueError("unexpected development seed")
    seed = row["seed"]
    if expected_seed is not None and seed != expected_seed:
        raise ValueError(f"expected {expected_seed}, got {seed}")
    if any(k not in row or row[k] != v for k, v in difficulty_rules(ascension, act1_only=act1_only).items()):
        raise ValueError(f"inconsistent game settings for {seed}")
    for key in ("infrastructure_failure", "engine_failure", "engine_error", "error"):
        if row.get(key):
            raise ValueError(f"{key} for {seed}")
    for key in ("truncated", "stuck", "invalid_terminated", "defeat", "run_won", "victory", "act_cleared"):
        if type(row.get(key)) is not bool:
            raise ValueError(f"missing or invalid {key} for {seed}")
    for key in ("truncated", "stuck"):
        if row[key]:
            raise ValueError(f"incomplete run {seed} ({key})")
    for key in ("floor", "act", "acts_cleared", "invalid_actions", "decisions"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(f"missing or invalid {key} for {seed}")
    invalid = row["invalid_actions"]
    if not row["decisions"] or invalid > row["decisions"]:
        raise ValueError(f"inconsistent decision counts for {seed}")
    won = row["run_won"]
    cleared = row["acts_cleared"]
    if row["invalid_terminated"] and (not invalid or cleared or won):
        raise ValueError(f"ambiguous invalid termination for {seed}")
    if act1_only:
        if (
            won
            or cleared > 1
            or row["act"] != 1 + cleared
            or row["act_cleared"] != bool(cleared)
            or row["victory"] != bool(cleared)
            or row["defeat"] == bool(cleared)
        ):
            raise ValueError(f"inconsistent Act 1 outcome for {seed}")
        return
    # act_cleared marks an early stopping target in SpireRunEnv. Full runs have no target.
    if (
        row["act_cleared"]
        or row["victory"] != won
        or row["defeat"] == won
        or cleared > 3
        or won != (cleared == 3)
        or row["act"] != cleared + 1 - int(won)
    ):
        raise ValueError(f"inconsistent terminal outcome for {seed}")


def validate(summary):
    config = summary.get("config")
    if not isinstance(config, dict):
        raise ValueError("missing gameplay config")
    expected = RULES | {
        "seeds": SEEDS,
        "policy": "hf",
        "model": GEMMA_E2B,
        "revision": GEMMA_REVISION,
        "seed": 42,
        "auto_single": True,
        "prompt_mode": "compact",
        "temperature": 0,
        "constrain_legal_actions": True,
    }
    for key, value in expected.items():
        if key not in config or config[key] != value:
            raise ValueError(f"unexpected {key}")
    if "health_summary" in config and config["health_summary"] not in SCOPES:
        raise ValueError("unsupported health summary")
    if config.get("decoder", "reference") not in ("reference", "prefix"):
        raise ValueError("unsupported gameplay decoder")
    if not config.get("engine") or type(config.get("batch_size")) is not int or config["batch_size"] not in WIDTHS:
        raise ValueError("missing engine or unsupported batch size")
    rows = summary.get("per_run")
    if not isinstance(rows, list) or len(rows) != len(SEEDS):
        raise ValueError("incomplete development panel")
    for row in rows:
        validate_terminal_row(row)
    if {r["seed"] for r in rows} != set(SEEDS):
        raise ValueError("missing or duplicate development seed")
    return sorted(r["seed"] for r in rows if r["invalid_terminated"])


def _scale(config):
    if not any(k in config for k in SCALE_FIELDS) and "/scale/" not in str(config.get("adapter")):
        return None
    if not all(isinstance(config.get(k), str) for k in SCALE_FIELDS if k != "epochs"):
        raise ValueError("missing scale provenance")
    run = config["scale_run"]
    match = re.fullmatch(
        r"scale/(v2|v3|v3-control|v4|recovery|nested_[0-9]+)/([a-f0-9]{64})/([^/]+)/(fc-[a-zA-Z0-9]+)", run
    )
    if not match or config.get("adapter") != f"/runs/{run}/adapter":
        raise ValueError("invalid scale run or adapter")
    version, plan, view, call = match.groups()
    if (
        plan != config["plan"]
        or view != config["view"]
        or not re.fullmatch("[a-f0-9]{40}", config["training_commit"])
        or config["objective"] not in ("ce", "kl")
        or type(config["epochs"]) is not int
        or config["epochs"] not in (1, 2)
    ):
        raise ValueError("inconsistent scale provenance")
    if version.startswith("nested_"):
        if version not in PINS or view != version or config["objective"] != "kl" or config["epochs"] != 1:
            raise ValueError("invalid nested scale export")
    elif version == "v2":
        if view not in ("matched_wins_only", "matched_all_outcomes"):
            raise ValueError("invalid v2 view")
    elif version == "recovery":
        if view not in RECOVERY_PAIR:
            raise ValueError("invalid recovery view")
    elif version == "v4":
        if view not in V4_PAIR:
            raise ValueError("invalid v4 view")
    elif view not in (NATURAL, BALANCED, EARLY):
        raise ValueError("invalid v3 view")
    return {k: config[k] for k in SCALE_FIELDS} | {"version": version, "call": call}


def _provenance(name, left, right, base):
    a, b = _scale(left), _scale(right)
    if base:
        if a or left.get("adapter", True) is not None or left.get("adapter_hashes") or not right.get("adapter"):
            raise ValueError("explicit base comparison requires an unadapted reference and a trained candidate")
        return {"reference": None, "candidate": b}
    if not a and not b:
        if name in CONTRASTS or name in ("sampling60k", "recovery"):
            raise ValueError("missing scale provenance")
        return None
    if not a or not b:
        raise ValueError("mixed scale and non-scale exports require an explicit base comparison")
    if a["version"] in PINS or b["version"] in PINS:
        raise ValueError("nested scale exports require an explicit base comparison")
    for key in ("plan", "version", "training_commit", "objective", "epochs"):
        if a[key] != b[key]:
            raise ValueError(f"mismatched {key}")
    if a["call"] == b["call"]:
        raise ValueError("training calls must differ")
    expected = ("matched_wins_only", "matched_all_outcomes") if a["version"] == "v2" else CONTRASTS.get(name)
    if a["version"] == "recovery":
        expected = RECOVERY_PAIR if name == "recovery" else None
    elif a["version"] == "v4":
        expected = V4_PAIR if name == "sampling60k" else None
    elif name in ("sampling60k", "recovery"):
        raise ValueError("wrong comparison for plan")
    if (a["view"], b["view"]) != expected or (a["version"] == "v2" and name in CONTRASTS):
        raise ValueError(f"unexpected ordered views for {name}")
    return {"reference": a, "candidate": b}


def family(contrasts, *, base_pairs=()):
    """Keep the three planned v3 tests in Holm's denominator, even when some exports are pending."""
    if not contrasts or not set(base_pairs) <= contrasts.keys():
        raise ValueError("missing contrasts")
    results = {}
    arms = {}
    calls = {}
    for name, (reference, candidate) in contrasts.items():
        failures = {"reference": validate(reference), "candidate": validate(candidate)}
        if reference["config"].get("health_summary", "off") != candidate["config"].get("health_summary", "off"):
            raise ValueError("mismatched health summary")
        if reference["config"].get("decoder", "reference") != candidate["config"].get("decoder", "reference"):
            raise ValueError("mismatched decoder")
        for key in ("engine", "batch_size"):
            if reference["config"][key] != candidate["config"][key]:
                raise ValueError(f"mismatched {key}")
        base = name in base_pairs
        if base and (name in CONTRASTS or name in ("sampling60k", "recovery")):
            raise ValueError("reserved scale contrast")
        provenance = _provenance(name, reference["config"], candidate["config"], base)
        if name in CONTRASTS:
            for summary in (reference, candidate):
                view = summary["config"]["view"]
                call = summary["config"]["scale_run"].rsplit("/", 1)[1]
                if calls.setdefault(call, view) != view:
                    raise ValueError("training calls must differ across views")
                identity = (summary["config"], {row["seed"]: row for row in summary["per_run"]})
                if arms.setdefault(view, identity) != identity:
                    raise ValueError(f"conflicting exports for {view}")
        stats = compare(reference, candidate)
        results[name] = {
            "metrics": stats,
            "invalid_terminations": failures,
            "provenance": provenance,
            "comparison": "base" if base else name,
        }
    tests = {name: r["metrics"]["act1_clear"]["exact_p"] for name, r in results.items() if name not in base_pairs}
    if arms:
        if not tests.keys() <= CONTRASTS.keys():
            raise ValueError("separate exploratory and planned families")
        tests = {name: tests.get(name, 1.0) for name in CONTRASTS}
    adjusted = holm(tests) if tests else {}
    for name, item in results.items():
        item["act1_holm_p"] = adjusted.get(name)
        item["holm_family"] = list(tests) if name in tests else []
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--pair", "--base-pair"):
        parser.add_argument(flag, action="append", default=[], nargs=3, metavar=("NAME", "REFERENCE", "CANDIDATE"))
    args = parser.parse_args()
    pairs = {}
    for name, left, right in args.pair + args.base_pair:
        if name in pairs:
            parser.error("duplicate contrast name")
        pairs[name] = (json.loads(Path(left).read_text()), json.loads(Path(right).read_text()))
    sys.stdout.write(json.dumps(family(pairs, base_pairs={p[0] for p in args.base_pair}), indent=2) + "\n")


if __name__ == "__main__":
    main()
