"""Benchmark a policy on full A10 runs, or on their first acts: act clears, victories, floors, reward, reply validity.

Run `python3 -m spire_halo.evaluation.run_benchmark --policy alphadefect --stop-after-act 0 --num-runs 16
--batch-size 8 --out <summary.json>`; `--policy random|mock|openai|hf` (with `--model`, `--adapter`) plays a student.
Seeds are `<--seed-prefix>_<index:04d>` and must be eval seeds (`EVAL_RUN_A10` by default), so no `RUN_TRAIN` run
is ever benchmarked.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spire_halo.env.health import add_health_argument
from spire_halo.env.lockstep import Decide, LiveEpisode, play_lockstep
from spire_halo.env.run_adapter import SpireRunEnv
from spire_halo.evaluation.benchmark import add_policy_arguments, build_policy, validate_policy_arguments
from spire_halo.evaluation.seeds import RUN_EVAL_PREFIX, build_run_seeds
from spire_halo.policies.expert_teacher import build_teacher
from spire_halo.policies.llm_policy import DecisionRecord
from spire_halo.policies.moves import TeacherPolicy, record_move, student_records

TEACHER_POLICY = "alphadefect"


def summarize_runs(infos: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts and means of finished runs' infos (each with its `reward`): act clears, victories, floors, rewards,
    truncations, stuck runs and invalid terminations. Raises ValueError on no run."""
    if not infos:
        raise ValueError("no run to summarize")
    return {
        "runs_played": len(infos),
        "act1_clears": sum(info["acts_cleared"] >= 1 for info in infos),
        "full_victories": sum(info["run_won"] for info in infos),
        "target_reached": sum(info["victory"] for info in infos),
        "mean_floor": statistics.fmean(info["floor"] for info in infos),
        "mean_acts_cleared": statistics.fmean(info["acts_cleared"] for info in infos),
        "mean_reward": statistics.fmean(info["reward"] for info in infos),
        "truncations": sum(info["truncated"] for info in infos),
        "stuck_runs": sum(info["stuck"] for info in infos),
        "invalid_terminations": sum(info["invalid_terminated"] for info in infos),
    }


def summarize_run_benchmark(finished: Sequence[tuple[dict[str, Any], Sequence[Any]]]) -> dict[str, Any]:
    """`summarize_runs` of the (info, records) of each run, with rates, reward spread, reply validity over the
    student's `DecisionRecord`s (a teacher's moves are always valid) and one line per run in seed order."""
    infos = [info for info, _ in finished]
    replies = [record for _, records in finished for record in records if isinstance(record, DecisionRecord)]
    statuses = [record.parsed.status for record in replies]
    decisions = sum(len(records) for _, records in finished)
    summary = summarize_runs(infos)
    return summary | {
        "act1_clear_rate": summary["act1_clears"] / len(infos),
        "win_rate": summary["target_reached"] / len(infos),
        "full_victory_rate": summary["full_victories"] / len(infos),
        "std_reward": statistics.pstdev(info["reward"] for info in infos),
        "total_decisions": decisions,
        "parse_success_rate": 1.0 - statuses.count("parse_error") / max(1, decisions),
        "illegal_action_rate": statuses.count("illegal_action_id") / max(1, decisions),
        "per_run": [
            {key: info[key] for key in ("seed", "acts_cleared", "act", "floor", "hp", "max_hp", "victory", "run_won")}
            | {"reward": info["reward"], "steps": info["steps"], "invalid_actions": info["invalid_actions"]}
            for info in sorted(infos, key=lambda info: info["seed"])
        ],
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_health_argument(parser)
    add_policy_arguments(parser, extra_policies=(TEACHER_POLICY,))
    parser.add_argument(
        "--ckpt", type=Path, help="the AlphaDefect checkpoint (alphadefect; default: $STS2_EXPERT_CKPT)"
    )
    parser.add_argument("--device", default="cpu", help="the torch device the AlphaDefect policy runs on")
    parser.add_argument("--character", default="IRONCLAD")
    parser.add_argument("--ascension", type=int, default=10)
    parser.add_argument(
        "--stop-after-act", type=int, help="end each run once it clears this act (0-based: 0 is Act 1)"
    )
    parser.add_argument("--num-runs", type=int, default=8)
    parser.add_argument("--seed-prefix", default=RUN_EVAL_PREFIX, help="run seeds are <prefix>_<index:04d>")
    parser.add_argument("--batch-size", type=int, default=1, help="runs played in lockstep, one engine each")
    parser.add_argument("--out", type=Path, help="write the summary JSON here")
    args = parser.parse_args(argv)
    validate_policy_arguments(parser, args)
    if args.health_summary and (args.prompt_mode != "compact" or args.policy not in ("mock", "hf", "openai")):
        parser.error("--health-summary requires a compact language model policy")
    if args.num_runs < 1 or args.batch_size < 1 or (args.stop_after_act is not None and args.stop_after_act < 0):
        parser.error("need --num-runs >= 1, --batch-size >= 1 and a non-negative --stop-after-act")
    if args.policy != TEACHER_POLICY and (args.ckpt is not None or args.device != parser.get_default("device")):
        parser.error("--ckpt and --device load the alphadefect policy only")
    try:
        args.seeds = build_run_seeds(args.seed_prefix, args.num_runs, split="eval")
    except ValueError as error:
        parser.error(str(error))
    return args


def build_run_decider(args: argparse.Namespace) -> tuple[Decide, int | None]:
    """The lockstep `Decide` of the policy the command line names, and the frame format its env must use."""
    if args.policy == TEACHER_POLICY:
        teacher = build_teacher("alphadefect", ckpt=args.ckpt, device=args.device, mode="run")
        if teacher.character is not None and teacher.character != args.character:
            raise SystemExit(f"the teacher was trained on {teacher.character}, but --character is {args.character}")
        return TeacherPolicy(teacher, temperature=args.temperature, seed=args.seed).moves, teacher.obs_format
    policy = build_policy(args)
    return (lambda live: [record_move(record) for record in student_records(policy, live)]), None


def benchmark_runs(env: SpireRunEnv, decide: Decide, args: argparse.Namespace) -> dict[str, Any]:
    """Play `args.seeds` with `decide` and return `summarize_run_benchmark` of the runs."""
    finished: list[tuple[dict[str, Any], list[Any]]] = []

    def finish(episode: LiveEpisode, reward: float, info: dict[str, Any]) -> None:
        finished.append((info | {"reward": reward}, episode.records))

    resets = [
        {"seed": seed, "character": args.character, "ascension": args.ascension, "stop_after_act": args.stop_after_act}
        for seed in args.seeds
    ]
    play_lockstep(env, resets, decide, finish, batch_size=args.batch_size)
    return summarize_run_benchmark(finished)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    decide, obs_format = build_run_decider(args)
    with SpireRunEnv(obs_format=obs_format, auto_single=True) as env:
        summary = benchmark_runs(env, decide, args)
    keys = ("policy", "prompt_mode", "model", "adapter", "temperature", "seed", "character", "ascension")
    config = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key in keys
    }
    if args.health_summary:
        config["health_summary"] = args.health_summary
    config |= {"stop_after_act": args.stop_after_act, "seeds": list(args.seeds), "batch_size": args.batch_size}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": config, **summary}, indent=2) + "\n", encoding="utf-8")
    scalars = {key: value for key, value in summary.items() if key != "per_run"}
    sys.stdout.write(f"policy={args.policy} " + " ".join(f"{key}={value}" for key, value in scalars.items()) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
