"""DAgger data: a student policy plays, and the teacher labels every state the student visits.

Run `python3 -m spire_halo.scripts.collect_dagger_data --policy hf --model <ckpt> --adapter <dir> --prompt-mode compact
--mode run --stop-after-act 0 --num-episodes 16 --batch-size 8 --out-dir <dir>`. Training on these rows corrects the
student where its own mistakes lead it, states the teacher's play never reaches. `--only-disagreements` and
`--min-regret` keep only the states where the student strays; `kl_distill.jsonl`, `eval_decisions.jsonl` and
`summary.json` follow `export_run_data`'s formats.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal, get_args

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.health import add_health_argument
from spire_halo.env.lockstep import LiveEpisode, Move, play_lockstep
from spire_halo.env.run_adapter import SpireRunEnv
from spire_halo.evaluation.benchmark import add_policy_arguments, build_policy, validate_policy_arguments
from spire_halo.evaluation.offline_eval import TIE_TOLERANCE
from spire_halo.evaluation.seeds import RUN_TRAIN_PREFIX, build_run_seeds, build_train_combat_specs
from spire_halo.policies.expert_teacher import TeacherDistribution, TeacherKind, TeacherScorer, build_teacher
from spire_halo.policies.moves import record_move, score_live, student_records
from spire_halo.policies.runner import Policy
from spire_halo.scripts.export_teacher_data import EVAL_FILE, KL_FILE, SUMMARY_FILE
from spire_halo.training.distill_dataset import DistillOptions, write_jsonl_rows
from spire_halo.training.episode_rows import build_episode_rows
from spire_halo.training.sampling import apply_sampling

EpisodeMode = Literal["combat", "run"]
DEFAULT_SEED_PREFIX = f"{RUN_TRAIN_PREFIX}_DAGGER"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_health_argument(parser)
    add_policy_arguments(parser)
    parser.add_argument("--teacher", choices=get_args(TeacherKind), default="alphadefect")
    parser.add_argument("--ckpt", type=Path, help="the AlphaDefect checkpoint (default: $STS2_EXPERT_CKPT)")
    parser.add_argument("--device", default="cpu", help="the torch device the AlphaDefect teacher runs on")
    parser.add_argument("--mode", choices=get_args(EpisodeMode), default="run", help="single combats or full runs")
    parser.add_argument("--stop-after-act", type=int, help="run mode: end each run once it clears this act (0-based)")
    parser.add_argument("--ascension", type=int, default=10)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1, help="episodes played in lockstep, one engine each")
    parser.add_argument("--only-disagreements", action="store_true", help="keep states where the student strays")
    parser.add_argument("--min-regret", type=float, default=0.0, help="keep states the student lost this much on")
    parser.add_argument("--shuffle-actions", action="store_true", help="permute each exported state's action ids")
    parser.add_argument("--deduplicate", action="store_true", help="merge KL rows with the same prompt exactly")
    parser.add_argument("--seed-prefix", default=DEFAULT_SEED_PREFIX, help="run mode: seeds are <prefix>_<index:04d>")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.health_summary and args.prompt_mode != "compact":
        parser.error("--health-summary requires --prompt-mode compact")
    validate_policy_arguments(parser, args)
    if args.num_episodes < 1 or args.batch_size < 1 or args.min_regret < 0.0:
        parser.error("need --num-episodes >= 1, --batch-size >= 1 and --min-regret >= 0")
    if args.mode == "combat" and args.stop_after_act is not None:
        parser.error("--stop-after-act ends full runs; --mode combat plays single combats")
    if args.teacher != "alphadefect" and (args.ckpt is not None or args.device != parser.get_default("device")):
        parser.error("--ckpt and --device load the alphadefect teacher only")
    try:
        args.resets = _resets(args)
    except ValueError as error:
        parser.error(str(error))
    return args


def _resets(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.mode == "combat":
        specs = build_train_combat_specs(args.num_episodes, iteration=0, seed_salt=args.seed, ascension=args.ascension)
        return [asdict(spec) for spec in specs]
    seeds = build_run_seeds(args.seed_prefix, args.num_episodes, split="train")
    return [
        {"seed": seed, "character": "IRONCLAD", "ascension": args.ascension, "stop_after_act": args.stop_after_act}
        for seed in seeds
    ]


def teacher_regret(distribution: TeacherDistribution, action_id: int | None) -> float:
    """The teacher probability the student's action gives up against the teacher's top; all of it for no action."""
    probs = distribution.action_probs
    return max(probs) - (0.0 if action_id is None else probs[action_id])


def collect(
    env: SpireEnv | SpireRunEnv, teacher: TeacherScorer, policy: Policy, args: argparse.Namespace
) -> dict[str, Any]:
    """Play `args.resets` with the student, label each visited state with the teacher, and return the kept KL and eval
    rows with the per-episode infos and per-decision (agreed, regret) pairs."""
    options = DistillOptions(
        prompt_mode=args.prompt_mode,
        health_summary=getattr(args, "health_summary", None),
        shuffle_actions=args.shuffle_actions,
        seed=args.seed,
    )
    infos: list[dict[str, Any]] = []
    scored: list[tuple[bool, float]] = []
    rows: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}

    def decide(live: Sequence[LiveEpisode]) -> list[Move]:
        records, distributions = student_records(policy, live), score_live(teacher, live)
        moves = []
        for episode, record, distribution in zip(live, records, distributions, strict=True):
            move = record_move(record)
            moves.append(replace(move, record=(episode.observation, distribution, move.action_id)))
        return moves

    def finish(episode: LiveEpisode, reward: float, info: dict[str, Any]) -> None:
        infos.append(info | {"reward": reward})
        kept = []
        # An invalid reply gives up the whole top probability; the state it leaves unchanged is decided again. A
        # one-action state (combat mode plays them) teaches nothing and is not scored.
        for step, (observation, distribution, action_id) in enumerate(episode.records):
            if len(distribution.action_probs) < 2:
                continue
            regret = teacher_regret(distribution, action_id)
            agreed = regret <= TIE_TOLERANCE
            scored.append((agreed, regret))
            if (not args.only_disagreements or not agreed) and regret >= args.min_regret:
                kept.append((step, observation, distribution))
        rows[episode.index] = build_episode_rows(kept, episode.reset_kwargs, options, index=episode.index)

    play_lockstep(env, args.resets, decide, finish, batch_size=args.batch_size)
    kl_rows = [row for index in sorted(rows) for row in rows[index][0]]
    eval_rows = [row for index in sorted(rows) for row in rows[index][1]]
    return {"infos": infos, "scored": scored, "kl_rows": kl_rows, "eval_rows": eval_rows}


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    teacher = build_teacher(args.teacher, ckpt=args.ckpt, device=args.device, mode=args.mode, seed=args.seed)
    policy = build_policy(args)
    env_type = SpireRunEnv if args.mode == "run" else SpireEnv
    with env_type(obs_format=teacher.obs_format) as env:
        collected = collect(env, teacher, policy, args)
    kl_rows, sampling = apply_sampling(collected["kl_rows"], deduplicate=args.deduplicate, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl_rows(args.out_dir / KL_FILE, kl_rows)
    write_jsonl_rows(args.out_dir / EVAL_FILE, collected["eval_rows"])
    infos, scored = collected["infos"], collected["scored"]
    summary = {
        "episodes": len(infos),
        "student_wins": sum(info["victory"] for info in infos),
        "student_win_rate": statistics.fmean(info["victory"] for info in infos),
        "student_decisions": len(scored),
        "teacher_agreement": statistics.fmean(agreed for agreed, _ in scored) if scored else None,
        "mean_regret": statistics.fmean(regret for _, regret in scored) if scored else None,
        "invalid_actions": sum(info["invalid_actions"] for info in infos),
        "rows_written": len(kl_rows),
        "eval_rows": len(collected["eval_rows"]),
        "dedup_dropped": sampling["dedup_dropped"],
    }
    if args.mode == "run":
        summary |= {
            "act1_clears": sum(info["acts_cleared"] >= 1 for info in infos),
            "mean_floor": statistics.fmean(info["floor"] for info in infos),
        }
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config |= {"obs_format": teacher.obs_format}
    (args.out_dir / SUMMARY_FILE).write_text(json.dumps({"config": config, **summary}, indent=2) + "\n", "utf-8")
    sys.stdout.write(" ".join(f"{key}={value}" for key, value in summary.items()) + f"\nout_dir={args.out_dir}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
