"""Read-only replay of private gameplay traces. Print a JSON report to stdout."""

import argparse
import gzip
import json
from collections import Counter
from dataclasses import dataclass
from os.path import commonprefix
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from spire_halo.infra.game_profile import ProfileBackend, profile
from spire_halo.infra.game_transport import digest
from spire_halo.infra.game_worker import SEEDS
from spire_halo.infra.gameplay import configs
from spire_halo.policies.hf_backend import HFPolicyBackend
from spire_halo.policies.hf_chat import GEMMA_E2B, GEMMA_REVISION, encode_prompts
from spire_halo.policies.parsing import parse_action


@dataclass
class Decision:
    arm: str
    seed: str
    step: int
    prompt: list
    legal: tuple
    action: int

    @property
    def key(self):
        return self.arm, self.seed, self.step, self.legal


def action(text, legal):
    parsed = parse_action(text, legal, mode="compact")
    if parsed.status != "valid":
        raise ValueError("invalid action")
    return parsed.action_id


def read_trace(rows, arm, counts):
    groups, seconds = [], []
    for request, row in enumerate(rows, 1):
        event, reply = row["event"], row["reply"]
        if event["request"] != request or reply["request"] != request:
            raise ValueError("out of order trace")
        positions = row.get("positions")
        if positions is None:
            positions = [(SEEDS[0], request - 1)]
        if not 1 <= len(positions) <= 4 or len({s for s, _ in positions}) != len(positions):
            raise ValueError("invalid round")
        group = []
        for (seed, step), prompt, ids, text in zip(
            positions, event["prompts"], event["legal"], reply["texts"], strict=True
        ):
            if step != counts[seed] or not ids or len(ids) != len(set(ids)):
                raise ValueError("invalid step or menu")
            counts[seed] += 1
            group.append(Decision(arm, seed, step, prompt, tuple(ids), action(text, ids)))
        groups.append(group)
        seconds.append(row["seconds"])
    if not groups:
        raise ValueError("empty trace")
    return groups, seconds


def load_fixture(root, arm, policy, hashes):
    folder = root / arm
    runs = json.loads((folder / "runs.json").read_text())
    seeds = SEEDS[:1] if root.name == "live_pilot" else SEEDS
    required = policy | {"seeds": seeds, "adapter_hashes": hashes}
    if any(runs["config"][k] != v for k, v in required.items()):
        raise ValueError("policy mismatch")
    if root.name == "live_dev25":
        (pilot,) = (root.parent / "live_pilot" / arm).glob("*.jsonl.gz")
        if digest(pilot) != digest(folder / pilot.name):
            raise ValueError("pilot trace mismatch")
    counts = Counter()
    groups, seconds, first = [], [], []
    cold_rows = 0
    for path in sorted(folder.glob("*.jsonl.gz")):
        with gzip.open(path) as stream:
            batch, times = read_trace(map(json.loads, stream), arm, counts)
        first.append(times[0])
        cold_rows += len(batch[0])
        groups.extend(batch)
        seconds.extend(times)
    games = runs["per_run"]
    if (
        set(counts) != set(seeds)
        or counts != {g["seed"]: g["decisions"] for g in games}
        or counts.total() != runs["total_decisions"]
    ):
        raise ValueError("incomplete replay")
    four = sorted(t for g, t in zip(groups, seconds, strict=True) if len(g) == 4)
    rpc = sum(seconds)
    # Episode clocks overlap. Subtract the same RPC from every participating episode.
    worker = sum(g["latency_s"] for g in games)
    return groups, {
        "games": len(games),
        "decisions": counts.total(),
        "requests": len(groups),
        "first_rpc_s": first,
        "rpc_s": rpc,
        "requests_by_width": Counter(len(g) for g in groups),
        "after_first_decisions_s": (counts.total() - cold_rows) / (rpc - sum(first)),
        "rpc_decisions_s": counts.total() / rpc,
        "four_rpc_count": len(four),
        "four_p50_ms": median(four) * 1000 if four else None,
        "four_p95_ms": quantiles(four, n=100)[94] * 1000 if len(four) >= 100 else None,
        "worker_bridge_residual_s_per_game": (worker - sum(len(g) * t for g, t in zip(groups, seconds, strict=True)))
        / len(games),
        "worker_outside_decide_s_per_game": (sum(g["elapsed_s"] for g in games) - worker) / len(games),
    }


def layouts(groups, lengths):
    rows = [r for g in groups for r in g]
    ordered = sorted(rows, key=lambda r: lengths[r.key])
    mixed = []
    for i in range(len(rows) // 2):
        mixed.extend((ordered[i], ordered[-1 - i]))
    if len(rows) % 2:
        mixed.append(ordered[len(rows) // 2])
    return {
        "original": groups,
        "reversed": [g[::-1] for g in groups[::-1]],
        "packed": [rows[i : i + 4] for i in range(0, len(rows), 4)],
        "mixed": [mixed[i : i + 4] for i in range(0, len(rows), 4)],
    }


def compare(groups, choose):
    differences = []
    for group in groups:
        texts = choose([r.prompt for r in group], [r.legal for r in group])
        for r, text in zip(group, texts, strict=True):
            actual = action(text, r.legal)
            if actual != r.action:
                differences.append({"key": r.key, "expected": r.action, "actual": actual})
    return differences


def tokenizer_report(groups, tokenizer):
    backend = HFPolicyBackend.from_loaded(
        None, tokenizer, model_name_or_path=GEMMA_E2B, mode="compact", constrain_legal_actions=True
    )
    lengths, previous, recorded = {}, {}, {}
    token_s = menu_s = shared = 0
    for group in groups:
        for r in group:
            start = perf_counter()
            encoded = encode_prompts(tokenizer, [r.prompt])
            middle = perf_counter()
            backend._legal_reply_ids(encoded, [r.legal], {tokenizer.eos_token_id})
            menu_s += perf_counter() - middle
            token_s += middle - start
            ids = encoded[0].input_ids
            lengths[r.key] = len(ids)
            shared += len(commonprefix([previous.get(r.seed, ()), ids]))
            previous[r.seed] = ids
            if recorded.setdefault((ids, r.legal), str(r.action)) != str(r.action):
                raise ValueError("inconsistent duplicate")

    def lookup(prompts, menus):
        return [recorded[p.input_ids, menu] for p, menu in zip(encode_prompts(tokenizer, prompts), menus, strict=True)]

    plans = {}
    for name, plan in layouts(groups, lengths).items():
        if compare(plan, lookup):
            raise ValueError("recorded lookup mismatch")
        plans[name] = {
            "requests": len(plan),
            "padding_if_joint": sum(max(lengths[r.key] for r in g) * len(g) for g in plan) - sum(lengths.values()),
        }
    return {
        "tokens": sum(lengths.values()),
        "previous_step_prefix_tokens": shared,
        "duplicates": len(lengths) - len(recorded),
        "tokenize_s": token_s,
        "legal_encoding_s": menu_s,
        "recorded_lookup": plans,
    }, lengths


def pilot_history(root, arm, groups):
    pilot = [r for g in groups for r in g if r.seed == SEEDS[0]]
    history = {}
    watch = set()
    for suffix in ("", "_joint"):
        path = root.parent / f"live_pilot_replay{suffix}.json"
        data = json.loads(path.read_text())["results"][arm]
        if data["decisions"] != len(pilot):
            raise ValueError("pilot count mismatch")
        for diff in data["differences"]:
            if not 1 <= diff["request"] <= len(pilot):
                raise ValueError("unknown pilot request")
            row = pilot[diff["request"] - 1]
            if row.action != diff["singleton"] or diff["batch"] not in row.legal:
                raise ValueError("pilot action mismatch")
            watch.add(row.key)
        history[suffix.lstrip("_") or "singleton"] = data
    return history, watch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tokenize", action="store_true")
    parser.add_argument("--cuda", action="store_true", help="run both decoders on an existing local CUDA device")
    args = parser.parse_args()
    root = args.root
    if root.name not in ("live_pilot", "live_dev25"):
        parser.error("expected live_pilot or live_dev25")
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if digest(root / name) != expected:
            raise ValueError(f"checksum mismatch for {name}")
    attempts = [json.loads(p.read_text()) for p in root.glob("[0-9]*.json")]
    if not attempts or not all(a["complete"] and a["modal"] and a["daytona"] for a in attempts):
        raise ValueError("expected completed live attempts")
    wall = sum(a["elapsed_s"] for a in attempts)
    result = {"controller_s": wall, "policies": {}}
    if args.tokenize or args.cuda:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tokenizer = AutoTokenizer.from_pretrained(GEMMA_E2B, revision=GEMMA_REVISION, local_files_only=True)
    for arm, (policy, hashes) in configs(root.parent.parent / "training").items():
        groups, stats = load_fixture(root, arm, policy, hashes)
        stats["archived_pilot"], watch = pilot_history(root, arm, groups)
        if args.tokenize or args.cuda:
            stats["local_cpu"], lengths = tokenizer_report(groups, tokenizer)
            pilot = [r for g in groups for r in g if r.seed == SEEDS[0]]
            stats["pilot_flip_groups"] = [
                [
                    {"request": r.step + 1, "tokens": lengths[r.key], "legal": r.legal, "flipped": r.key in watch}
                    for r in pilot[start : start + 4]
                ]
                for start in sorted({k[2] // 4 * 4 for k in watch})
            ]
        if args.cuda:
            adapter = policy["adapter"]
            local = root.parent.parent / "training" / Path(adapter).relative_to("/runs") if adapter else None
            backend = ProfileBackend(
                GEMMA_E2B, adapter_path=local, device_map="cuda", mode="compact", constrain_legal_actions=True, seed=42
            )
            try:
                stats["cuda"] = profile(backend, layouts(groups, lengths), compare, watch)
            finally:
                backend.unload()
        result["policies"][arm] = stats
    result["decisions_s"] = sum(s["decisions"] for s in result["policies"].values()) / wall
    result["outside_rpc_s"] = wall - sum(s["rpc_s"] for s in result["policies"].values())
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
