"""Rebuild a compact KL sample from ordered, replay-verified student collections.

Repeat --round oldest first, including earlier collections on every iteration.
Use --heldout for every compact evaluation split, including previous iterations.
No model or engine is loaded. See spire_halo/DAgger.md for the input contract.
"""

import argparse
import hashlib
import json
import math
import random
import re
import tempfile
from collections import Counter, defaultdict, deque
from pathlib import Path

from spire_halo.env.prompts import RUN_SYSTEM_PROMPTS
from spire_halo.infra.game_audit import state_key
from spire_halo.infra.game_transport import digest
from spire_halo.scripts.stage_modal_dataset import iter_rows, row_seeds
from spire_halo.training.sampling import PROB_SUM_TOLERANCE

TRAIN_FILE = "train_kl_distill.jsonl"
ROOT = re.compile(r"RUN_TRAIN_ASC_V1_0[0-9]{3}")


def _read(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _masks(heldout, state_keys):
    seeds, states, inputs = set(), set(), []
    if not heldout:
        raise ValueError("supply the held-out splits")
    for path in heldout:
        count = 0
        for row in iter_rows(path):
            if not row_seeds(row) or not row.get("prompt"):
                raise ValueError(f"unseeded held-out row in {path}")
            seeds.update(row_seeds(row))
            states.add(state_key(row["prompt"]))
            count += 1
        if not count:
            raise ValueError(f"empty held-out split {path}")
        inputs.append({"file": path.name, "rows": count, "sha256": digest(path)})
    for path in state_keys:
        data = path.read_bytes()
        if not data or len(data) % 32:
            raise ValueError("expected concatenated 32-byte state keys")
        states.update(data[i : i + 32].hex() for i in range(0, len(data), 32))
        inputs.append({"file": path.name, "keys": len(data) // 32, "sha256": hashlib.sha256(data).hexdigest()})
    return seeds, states, inputs


def _decision(row, label, seed, arm, step):
    source = f"{seed}#student_{arm}:{step}"
    if row.get("source_seeds") != [seed] or any(
        x["id"] != source or x["seed"] != seed or row_seeds(x) != {seed} for x in (row, label)
    ):
        raise ValueError(f"inconsistent source for {source}")
    prompt = row["prompt"]
    if (
        label["step"] != step
        or label["prompt_mode"] != "compact"
        or label["prompt"] != prompt
        or len(prompt) != 2
        or prompt[0] != {"role": "system", "content": RUN_SYSTEM_PROMPTS["compact"]}
        or prompt[1].get("role") != "user"
        or set(prompt[1]) != {"role", "content"}
        or re.search(r"RUN_TRAIN_|DEV_VAL_|EVAL_FINAL_|#student_", prompt[1]["content"])
    ):
        raise ValueError(f"invalid compact prompt for {source}")
    user = prompt[1]["content"]
    _, actions = user.rsplit("\nactions:\n", 1)
    lines = actions.splitlines()
    ids = list(range(len(lines)))
    if (
        len(ids) < 2
        or any(not line.startswith(f"{i} ") or not line.partition(" ")[2] for i, line in enumerate(lines))
        or ids != label["legal_action_ids"]
        or row["completions"] != [[{"role": "assistant", "content": str(i)}] for i in ids]
    ):
        raise ValueError(f"invalid legal menu for {source}")
    probs = row["rewards"]
    top, student = label["best_action_id"], label["student_action"]
    if (
        probs != label["teacher_probs"]
        or len(probs) != len(ids)
        or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in probs)
        or abs(math.fsum(probs) - 1) > PROB_SUM_TOLERANCE
        or type(student) is not int
        or student not in ids
        or type(top) is not int
        or top not in ids
        or probs[top] != max(probs)
    ):
        raise ValueError(f"invalid teacher distribution or action for {source}")
    gap = probs[top] - probs[student]
    menu = [line.partition(" ")[2] for line in lines]
    if "Rest site: Rest" in menu and "Rest site: Smith" in menu:
        category = {"Rest site: Rest": "rest", "Rest site: Smith": "smith"}.get(menu[top], "other")
    elif user.startswith("IRONCLAD Combat ") and any(t.startswith("Use ") for t in menu):
        category = "use" if menu[top].startswith("Use ") else "hold"
    else:
        category = "mistake" if gap > 0 else "agreement"
    return category, gap


def _episodes(spec, forbidden, excluded):
    arm, manifest_file, directory, receipts = spec
    manifest, checksum = _read(Path(manifest_file))
    roots = manifest["roots"]
    if not roots or len(set(roots)) != len(roots) or any(not ROOT.fullmatch(s) for s in roots):
        raise ValueError("expected unique allocated training roots")
    if set(roots) & forbidden:
        raise ValueError("training root also present in held-out split")
    if "policies" in manifest:
        policy, adapter = manifest["policies"][arm]
    else:
        policy, adapter = manifest["spec"], manifest["adapter"]
    if (
        not re.fullmatch(r"[a-zA-Z0-9_-]+", arm)
        or policy.get("prompt_mode") != "compact"
        or policy.get("view", arm) != arm
    ):
        raise ValueError("wrong collection policy")
    record = {
        "arm": arm,
        "manifest": checksum,
        "teacher": manifest["teacher"],
        "policy": policy,
        "adapter": adapter,
        "episodes": {},
        "excluded": sorted(set(roots) & excluded),
    }
    for seed in sorted(set(roots) - excluded):
        receipt = Path(receipts) / f"{arm}_{seed}.json"
        if not receipt.exists():
            receipt = Path(receipts) / f"{seed}.json"
        check, receipt_sha = _read(receipt)
        game, game_sha = _read(Path(directory) / f"{seed}.json")
        info = game["info"]
        if (
            game_sha != check["sha256"]
            or check["seed"] != seed
            or info["seed"] != seed
            or game["arm"] != arm
            or check["arm"] != arm
            or not game["kl"]
            or check["decisions"] != len(game["kl"])
            or info["character"] != "IRONCLAD"
            or info["ascension"] != 10
            or any(info[k] for k in ("invalid_actions", "invalid_terminated", "stuck", "truncated"))
            or bool(info["victory"]) == bool(info["defeat"])
        ):
            raise ValueError(f"unverified or incomplete episode {seed}")
        record["episodes"][seed] = {"sha256": game_sha, "receipt": receipt_sha, "decisions": check["decisions"]}
        yield record, seed, game


def _interleave(groups, rng):
    """Cycle across nonempty groups, draining small groups before redistributing their slots."""
    keys = sorted(groups)
    rng.shuffle(keys)
    active = deque(iter(groups[k]) for k in keys)
    while active:
        stream = active.popleft()
        item = next(stream, None)
        if item is not None:
            yield item
            active.append(stream)


def _sample(pool, rng):
    rounds = {}
    for number, categories in pool.items():
        buckets = {}
        for category, roots in categories.items():
            for rows in roots.values():
                rng.shuffle(rows)
            buckets[category] = _interleave(roots, rng)
        rounds[number] = _interleave(buckets, rng)
    return _interleave(rounds, rng)


def aggregate(rounds, heldout, out, *, limit, seed=42, state_keys=(), exclude_roots=(), quarantine=()):
    if limit <= 0 or not rounds or any(not ROOT.fullmatch(s) for s in exclude_roots):
        raise ValueError("need a positive budget, training roots and at least one collection")
    if out.exists():
        raise FileExistsError(out)
    forbidden, blocked, inputs = _masks(heldout, state_keys)
    for path in quarantine:
        lines = path.read_text().splitlines()
        if not lines or any(not re.fullmatch(r"[0-9a-f]{64}", key) for key in lines):
            raise ValueError("quarantine requires one lower-case state key per line")
        blocked.update(lines)
        inputs.append({"file": path.name, "quarantined_keys": len(lines), "sha256": digest(path)})
    seen = set()
    sources = [None] * len(rounds)
    pool = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    counts = Counter()
    for number in reversed(range(len(rounds))):
        for record, root, game in _episodes(rounds[number], forbidden, set(exclude_roots)):
            sources[number] = record
            for step, (row, label) in enumerate(zip(game["kl"], game["labels"], strict=True)):
                category, gap = _decision(row, label, root, record["arm"], step)
                key = state_key(row["prompt"])
                counts["raw"] += 1
                if key in blocked:
                    counts["heldout_or_quarantine"] += 1
                    continue
                if key in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                clean = {k: row[k] for k in ("seed", "prompt", "rewards", "completions")}
                clean["id"] = f"{root}#dagger{number}:{step}"
                provenance = {
                    "id": clean["id"],
                    "source": row["id"],
                    "round": number,
                    "state": key,
                    "category": category,
                    "student": label["student_action"],
                    "teacher": label["best_action_id"],
                    "gap": gap,
                }
                pool[number][category][root].append((clean, provenance))
    if None in sources or len({s["teacher"] for s in sources}) != 1:
        raise ValueError("missing collection or inconsistent teacher")
    selected = []
    for pair in _sample(pool, random.Random(seed)):
        selected.append(pair)
        if len(selected) == limit:
            break
    if len(selected) != limit:
        raise ValueError(f"requested {limit} rows but only {len(selected)} eligible")
    report = {
        "seed": seed,
        "rows": limit,
        "counts": counts,
        "heldout": inputs,
        "rounds": sources,
        "by_category": Counter(p["category"] for _, p in selected),
        "by_round": Counter(str(p["round"]) for _, p in selected),
        "by_root": Counter(r["seed"] for r, _ in selected),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        for i, name in enumerate((TRAIN_FILE, "provenance.jsonl")):
            with (stage / name).open("w") as stream:
                for pair in selected:
                    stream.write(json.dumps(pair[i], allow_nan=False, separators=(",", ":")) + "\n")
        report["sha256"] = {f.name: digest(f) for f in stage.iterdir()}
        (stage / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--round", nargs=4, action="append", required=True, metavar=("ARM", "MANIFEST", "EPISODES", "RECEIPTS")
    )
    parser.add_argument("--heldout", action="append", required=True, type=Path)
    parser.add_argument("--state-keys", action="append", default=[], type=Path)
    parser.add_argument("--quarantine", action="append", default=[], type=Path)
    parser.add_argument("--exclude-root", action="append", default=[])
    parser.add_argument("--limit", required=True, type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    aggregate(
        args.round,
        args.heldout,
        args.out,
        limit=args.limit,
        seed=args.seed,
        state_keys=args.state_keys,
        exclude_roots=args.exclude_root,
        quarantine=args.quarantine,
    )


if __name__ == "__main__":
    main()
