"""Reproduce live A10 decisions on local CPU and screen training files against visited development states."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from spire_halo.env.health import SCOPES, original_text
from spire_halo.env.prompts import render_observation_prompt
from spire_halo.env.run_adapter import SpireRunEnv
from spire_halo.infra.game_transport import digest
from spire_halo.infra.game_worker import RULES, SEEDS, WIDTHS, difficulty_rules
from spire_halo.infra.gameplay import check_manifest
from spire_halo.policies.parsing import parse_action
from spire_halo.scripts.stage_modal_dataset import iter_rows, prompt_digest, row_seeds


def state_key(prompt):
    """Retain multiplicities, card attributes and targets while ignoring hand, potion and menu order."""
    (content,) = [m["content"] for m in prompt if m["role"] == "user"]
    state, actions = original_text(content).rsplit("\nactions:\n", 1)
    lines = state.splitlines()
    for i, line in enumerate(lines):
        name, sep, body = line.partition(": ")
        if sep and body != "-" and (name in ("hand", "potions") or name.startswith("potions ")):
            items = sorted(re.sub(r"^\d+ ", "", part.strip()) for part in body.split(", "))
            lines[i] = name + sep + ", ".join(items)
    user = "\n".join(lines) + "\nactions:\n" + actions
    return prompt_digest({"prompt": [{"role": "user", "content": user}]})


def decisions(folder, width=4):
    """A retry starts each unfinished root at zero. Keep the last attempt per root."""
    games = {}
    for path in sorted(folder.glob("*.jsonl.gz"), key=lambda f: int(f.name.split(".")[0])):
        current = defaultdict(list)
        with gzip.open(path) as trace:
            for n, row in enumerate(map(json.loads, trace), 1):
                event, reply = row["event"], row["reply"]
                positions = row.get("positions", [(SEEDS[0], n - 1)])
                if event["request"] != n or reply["request"] != n or not 1 <= len(positions) <= width:
                    raise ValueError("invalid round")
                if len({s for s, _ in positions}) != len(positions):
                    raise ValueError("duplicate seed in round")
                for (seed, step), prompt, ids, text in zip(
                    positions, event["prompts"], event["legal"], reply["texts"], strict=True
                ):
                    if seed not in SEEDS or step != len(current[seed]):
                        raise ValueError("unexpected game position")
                    current[seed].append((prompt, ids, text))
        games.update(current)
    return games


def verify_game(env, seed, rows, expected, *, health_summary=None, ascension=10, act1_only=False):
    obs = env.reset(seed=seed, **difficulty_rules(ascension, act1_only=act1_only))
    if not rows or len(rows) != expected["decisions"]:
        raise ValueError("incomplete trace")
    for step, (prompt, ids, text) in enumerate(rows):
        if (
            render_observation_prompt(obs, mode="compact", health_summary=health_summary) != prompt
            or [a["id"] for a in env.legal_actions()] != ids
        ):
            raise ValueError(f"{seed} step {step} observation mismatch")
        action = parse_action(text, ids, mode="compact")
        if action.status != "valid":
            raise ValueError("invalid action")
        obs, reward, done, info = env.step(action.action_id)
        if done != (step + 1 == len(rows)):
            raise ValueError("unexpected terminal step")
    actual = info | {"reward": reward, "decisions": len(rows)}
    if actual != {k: v for k, v in expected.items() if k not in ("latency_s", "elapsed_s")}:
        raise ValueError(f"{seed} outcome mismatch")


def audit(root, env):
    check_manifest(root)
    last = max(root.glob("[0-9]*.json"), key=lambda p: int(p.stem))
    status = json.loads(last.read_text())
    if not status["complete"] or status["count"] != len(SEEDS) or not status["modal"]:
        raise ValueError("need a completed live development evaluation")
    keys = defaultdict(set)
    counts = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        runs = json.loads((folder / "runs.json").read_text())
        protocol = json.loads((folder / "protocol.json").read_text())
        if runs["config"] != protocol | {"seeds": SEEDS} or any(protocol[k] != v for k, v in RULES.items()):
            raise ValueError("protocol mismatch")
        if protocol["batch_size"] not in WIDTHS or protocol["batch_size"] != status["batch"]:
            raise ValueError("worker width mismatch")
        games = decisions(folder, protocol["batch_size"])
        if set(games) != set(SEEDS):
            raise ValueError("incomplete seed set")
        for seed, row in zip(SEEDS, runs["per_run"], strict=True):
            if row != json.loads((folder / f"{seed}.json").read_text()):
                raise ValueError("inconsistent results")
            if "health_summary" in protocol and protocol["health_summary"] not in SCOPES:
                raise ValueError("invalid health summary")
            verify_game(env, seed, games[seed], row, health_summary=protocol.get("health_summary"))
            for i, (prompt, _, _) in enumerate(games[seed]):
                keys[state_key(prompt)].add((folder.name, seed, i))
        counts[folder.name] = sum(map(len, games.values()))
        if counts[folder.name] != runs["total_decisions"]:
            raise ValueError("decision count mismatch")
    if len(counts) < 2:
        raise ValueError("missing policies")
    return keys, counts


def screen(path, keys):
    hits = []
    count = 0
    for count, row in enumerate(iter_rows(path), 1):
        seeds = row_seeds(row)
        if not seeds or any(not s.startswith("RUN_TRAIN_ASC_V1_") for s in seeds):
            raise ValueError(f"unapproved source on line {count}")
        prompt = row.get("prompt") or row["messages"]
        matches = keys.get(state_key(prompt))
        if matches:
            hits.append({"line": count, "seeds": sorted(seeds), "matches": sorted(matches)})
    if not count:
        raise ValueError("empty training file")
    return {"sha256": digest(path), "rows": count, "overlap": hits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("train", type=Path, nargs="*")
    args = parser.parse_args()
    with SpireRunEnv(auto_single=True) as env:
        keys, counts = audit(args.root, env)
    results = {str(path): screen(path, keys) for path in args.train}
    print(json.dumps({"manifest": digest(args.root / "SHA256SUMS"), "decisions": counts, "files": results}, indent=2))  # noqa: T201
    if any(v["overlap"] for v in results.values()):
        raise SystemExit("Training states overlap live development prompts")


if __name__ == "__main__":
    main()
