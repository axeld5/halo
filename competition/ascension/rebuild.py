"""Replay the released selection on paired AlphaDefect exports and enforce the original training digest."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def rebuild(dataset, shards, output):
    checks = json.loads(Path(__file__).with_name("recipe.json").read_text())["sha256"]
    for name in ("selection.txt", "outcomes.json"):
        if hashlib.sha256((dataset / name).read_bytes()).hexdigest() != checks["dataset/" + name]:
            raise ValueError(f"Invalid {name}")
    ordered = (dataset / "selection.txt").read_text().splitlines()
    keep = set(ordered)
    outcomes = json.loads((dataset / "outcomes.json").read_text())
    rows = {}
    for shard in shards:
        with (shard / "kl_distill.jsonl").open() as train, (shard / "eval_decisions.jsonl").open() as evaluation:
            for k, e in zip(map(json.loads, train), map(json.loads, evaluation), strict=True):
                key = e["id"]
                if key not in keep:
                    continue
                seed = e["seed"]
                if (
                    key in rows
                    or k["seed"] != seed
                    or k["prompt"] != e["prompt"]
                    or k["rewards"] != e["teacher_probs"]
                ):
                    raise ValueError(f"Unpaired or repeated decision {key}")
                header = re.match(r"^IRONCLAD (\S+) act (\d+) floor (\d+)\b", k["prompt"][-1]["content"])
                if not header:
                    raise ValueError(f"Unexpected prompt at {key}")
                kind, act, floor = header.groups()
                origin = {"id": key, "seed": seed, "source_seeds": [seed], "in_combat": k["in_combat"]}
                meta = {
                    "id": key,
                    "seed": seed,
                    "step": e["step"],
                    "source_seeds": [seed],
                    "in_combat": k["in_combat"],
                    "decision_kind": kind,
                    "decision_act": int(act),
                    "decision_floor": int(floor),
                    "encounter": e["encounter"],
                    "teacher_entropy": e["teacher_entropy"],
                    "teacher_value": e["teacher_value"],
                    **outcomes[seed],
                    "legal_action_ids": e["legal_action_ids"],
                    "best_action_id": e["best_action_id"],
                    "shard": shard.name,
                }
                row = {
                    **origin,
                    "prompt": k["prompt"],
                    "completions": k["completions"],
                    "rewards": k["rewards"],
                    "metadata": meta,
                }
                rows[key] = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
    if rows.keys() != keep:
        raise ValueError(f"Missing {len(keep - rows.keys())} selected decisions")
    content = "".join(rows[key] for key in ordered).encode()
    if hashlib.sha256(content).hexdigest() != checks["dataset/train_kl_distill.jsonl"]:
        raise ValueError("The teacher exports differ from the measured training file")
    with output.open("xb") as stream:
        stream.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    rebuild(args.dataset, args.shards, args.output)
