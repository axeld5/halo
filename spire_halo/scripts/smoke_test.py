"""POC 0: seeded random-policy combats on the live engine, with determinism, snapshot and leak checks.

Run `python3 -m spire_halo.scripts.smoke_test`; each combat's trajectory goes to `--out` as one JSON line,
and the exit code is non-zero when any check fails.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.observation import find_hidden_keys
from spire_halo.env.prompts import render_observation_prompt
from spire_halo.env.rewards import DEFAULT_REWARD_PRESET, REWARD_PRESETS
from spire_halo.policies.random_policy import RandomLegalPolicy


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-combats", type=int, default=10)
    parser.add_argument("--character", default="IRONCLAD")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--act", type=int, default=0)
    parser.add_argument("--encounter", default="weak")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--reward-preset", choices=sorted(REWARD_PRESETS), default=DEFAULT_REWARD_PRESET)
    parser.add_argument("--out", type=Path, default=Path("/tmp/spire_halo_poc0.jsonl"))
    parser.add_argument("--print-sample-obs", action="store_true", help="print combat 0's first observation")
    args = parser.parse_args(argv)
    if args.num_combats < 1:
        parser.error(f"--num-combats must be at least 1, got {args.num_combats}")
    return args


def _reset(env: SpireEnv, seed: int, args: argparse.Namespace) -> dict[str, Any]:
    return env.reset(seed, character=args.character, ascension=args.ascension, act=args.act, encounter=args.encounter)


def run_combat(env: SpireEnv, seed: int, args: argparse.Namespace) -> dict[str, Any]:
    """Play one combat with `RandomLegalPolicy(seed)` and return its trajectory record."""
    policy = RandomLegalPolicy(seed)
    observation = _reset(env, seed, args)
    steps = []
    done = False
    while not done:
        legal_actions = env.legal_actions()
        action = policy.select_action(observation, legal_actions)
        next_observation, reward, done, info = env.step(action)
        steps.append(
            {
                "observation": observation,
                "action": action,
                "action_text": legal_actions[action]["action"],
                "reward": reward,
                "done": done,
            }
        )
        observation = next_observation
    return {"seed": seed, "steps": steps, "final_observation": observation, "reward": reward, "info": info}


def replay_combat(env: SpireEnv, seed: int, args: argparse.Namespace, actions: list[int]) -> dict[str, Any]:
    """Replay `actions` from a fresh reset and return the observations, reward and info it produced."""
    observations = [_reset(env, seed, args)]
    for action in actions:
        observation, reward, _, info = env.step(action)
        observations.append(observation)
    return {"observations": observations, "reward": reward, "info": info}


def check_snapshot_restore(env: SpireEnv, seed: int, args: argparse.Namespace) -> list[str]:
    """Snapshot the first position, step, restore and step again; return the mismatches found."""
    first = _reset(env, seed, args)
    env.snapshot(0)
    stepped = env.step(0)
    restored = env.restore(0)
    replayed = env.step(0)
    failures = []
    if restored != first:
        failures.append("the restored observation differs from the snapshot's")
    if stepped != replayed:
        failures.append("action 0 after restore() gave a different result than before it")
    return failures


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    seeds = [args.seed_offset + index for index in range(args.num_combats)]
    with SpireEnv(reward_config=REWARD_PRESETS[args.reward_preset]) as env:
        trajectories = [run_combat(env, seed, args) for seed in seeds]
        first = trajectories[0]
        replay = replay_combat(env, seeds[0], args, [step["action"] for step in first["steps"]])
        recorded = [step["observation"] for step in first["steps"]] + [first["final_observation"]]
        determinism_ok = replay["observations"] == recorded and replay["reward"] == first["reward"]
        snapshot_failures = check_snapshot_restore(env, seeds[0], args)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for trajectory in trajectories:
            out.write(json.dumps(trajectory, ensure_ascii=False, separators=(",", ":")) + "\n")

    leaks = find_hidden_keys([trajectories, replay["observations"]])
    infos = [trajectory["info"] for trajectory in trajectories]
    count = len(infos)
    lines = []
    if args.print_sample_obs:
        sample = first["steps"][0]["observation"]
        lines += [
            "sample observation (json):",
            json.dumps(sample, ensure_ascii=False, indent=2),
            "sample prompt (compact):",
            render_observation_prompt(sample, mode="compact")[1]["content"],
            "",
        ]
    lines += [
        f"combats={count} wins={sum(info['victory'] for info in infos)} "
        f"losses={sum(info['defeat'] and not info['truncated'] for info in infos)} "
        f"truncations={sum(info['truncated'] for info in infos)}",
        f"avg_turns={sum(info['turns_taken'] for info in infos) / count:.2f} "
        f"avg_steps={sum(info['steps'] for info in infos) / count:.2f} "
        f"avg_hp_lost={sum(info['start_hp'] - info['end_hp'] for info in infos) / count:.2f} "
        f"mean_reward={sum(trajectory['reward'] for trajectory in trajectories) / count:.4f}",
        f"determinism={'PASS' if determinism_ok else 'FAIL'} "
        f"snapshot_restore={'PASS' if not snapshot_failures else 'FAIL: ' + '; '.join(snapshot_failures)} "
        f"hidden_state_leak={'PASS' if not leaks else 'FAIL: ' + ', '.join(sorted(set(leaks)))}",
        f"trajectories={args.out}",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return 0 if determinism_ok and not snapshot_failures and not leaks else 1


if __name__ == "__main__":
    sys.exit(main())
