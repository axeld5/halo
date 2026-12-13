"""Export full-run teacher-distillation data: the teacher plays A10 runs and each decision becomes training and eval rows.

Run `python3 -m spire_halo.scripts.export_run_data --teacher alphadefect --num-runs 16 --batch-size 8 --stop-after-act 0
--out-dir <dir>`. Runs play in lockstep on a `SpireEnvPool` of `SpireRunEnv`s (`auto_single`), the teacher scoring every
live frame in one batch (`MODE_RUN`). Finished runs pass `--only-wins` / `--min-act-reached`; their decisions in
`--scope` are deduplicated (`--deduplicate`) and downsampled (`--trivial-keep-prob`), then written as
`kl_distill.jsonl`, `grpo_distill.jsonl`, `sft_distill.jsonl`, `eval_decisions.jsonl` (every kept decision, unsampled)
and `summary.json`.
"""

import argparse
import dataclasses
import json
import random
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

from spire_halo.env.health import add_health_argument
from spire_halo.env.lockstep import LiveEpisode, Move, play_lockstep
from spire_halo.env.prompts import PromptMode
from spire_halo.env.run_adapter import SpireRunEnv
from spire_halo.evaluation.run_benchmark import summarize_runs
from spire_halo.evaluation.seeds import RUN_TRAIN_PREFIX, build_run_seeds
from spire_halo.policies.expert_teacher import TeacherDistribution, TeacherKind, TeacherScorer, build_teacher
from spire_halo.policies.moves import TeacherPolicy
from spire_halo.scripts.export_teacher_data import EVAL_FILE, GRPO_FILE, KL_FILE, SFT_FILE, SUMMARY_FILE
from spire_halo.training.distill_dataset import DistillOptions, build_decision_rows, write_jsonl_rows
from spire_halo.training.episode_rows import Scope, build_episode_rows, decision_label, in_scope, iter_training_rows
from spire_halo.training.run_augmentation import (
    AnchorTracker,
    AugmentationConfig,
    RunReplayer,
    add_augmentation_arguments,
    augmentation_config_from_args,
    expand_observation_permutations,
    upsample_macro_rows,
)
from spire_halo.training.sampling import apply_sampling


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher", choices=get_args(TeacherKind), default="alphadefect")
    parser.add_argument("--ckpt", type=Path, help="the AlphaDefect checkpoint (default: $STS2_EXPERT_CKPT)")
    parser.add_argument("--device", default="cpu", help="the torch device the AlphaDefect teacher runs on")
    parser.add_argument("--batch-size", type=int, default=1, help="runs played in lockstep, one engine each")
    parser.add_argument("--seed-start", type=int, default=0, help="first run index for parallel nonoverlapping shards")
    parser.add_argument("--num-runs", type=int, default=1)
    parser.add_argument("--character", default="IRONCLAD")
    parser.add_argument("--ascension", type=int, default=10)
    parser.add_argument(
        "--stop-after-act", type=int, help="end each run once it clears this act (0-based: 0 is Act 1)"
    )
    parser.add_argument("--min-act-reached", type=int, help="keep only runs that cleared at least this many acts")
    parser.add_argument(
        "--only-wins", action="store_true", help="keep only runs won (or that reached --stop-after-act)"
    )
    parser.add_argument("--scope", choices=get_args(Scope), default="all")
    add_health_argument(parser)
    parser.add_argument("--prompt-mode", choices=get_args(PromptMode), default="compact")
    parser.add_argument("--shuffle-actions", action="store_true", help="permute each state's action ids")
    parser.add_argument("--teacher-temperature", type=float, default=0.0, help="0 plays the teacher's top action")
    parser.add_argument("--deduplicate", action="store_true", help="merge KL rows with the same prompt exactly")
    parser.add_argument("--trivial-threshold", type=float, default=0.98, help="a top probability this sure is trivial")
    parser.add_argument("--trivial-keep-prob", type=float, default=1.0, help="the share of trivial combat rows kept")
    parser.add_argument("--seed", type=int, default=0, help="seeds shuffling, sampling and downsampling")
    parser.add_argument("--seed-prefix", default=RUN_TRAIN_PREFIX, help="run seeds are <prefix>_<index:04d>")
    parser.add_argument("--out-dir", type=Path, required=True)
    add_augmentation_arguments(parser)
    args = parser.parse_args(argv)
    if args.health_summary and args.prompt_mode != "compact":
        parser.error("--health-summary requires --prompt-mode compact")
    try:
        args.augmentation = augmentation_config_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    if args.num_runs < 1 or args.batch_size < 1:
        parser.error(f"--num-runs and --batch-size must be at least 1, got {args.num_runs}, {args.batch_size}")
    if min(args.stop_after_act if args.stop_after_act is not None else 0, args.min_act_reached or 0) < 0:
        parser.error("--stop-after-act and --min-act-reached must be non-negative")
    if args.teacher_temperature < 0.0 or not 0.0 < args.trivial_threshold <= 1.0:
        parser.error("need --teacher-temperature >= 0 and 0 < --trivial-threshold <= 1")
    if not 0.0 <= args.trivial_keep_prob <= 1.0:
        parser.error(f"--trivial-keep-prob must be in [0, 1], got {args.trivial_keep_prob}")
    if args.teacher != "alphadefect" and (args.ckpt is not None or args.device != parser.get_default("device")):
        parser.error("--ckpt and --device load the alphadefect teacher only")
    try:
        args.seeds = build_run_seeds(args.seed_prefix, args.num_runs, split="train", start=args.seed_start)
    except ValueError as error:
        parser.error(str(error))
    return args


def keep_run(info: dict[str, Any], *, only_wins: bool, min_act_reached: int | None) -> bool:
    """Whether a finished run's decisions export: won (or at its target act) under `only_wins`, and at least
    `min_act_reached` acts cleared."""
    return (info["victory"] or not only_wins) and info["acts_cleared"] >= (min_act_reached or 0)


def _make_kl_rows(
    observation: dict[str, Any],
    distribution: TeacherDistribution,
    reset_kwargs: dict[str, Any],
    options: DistillOptions,
    aug: AugmentationConfig,
    rng: random.Random,
    *,
    tag: str,
    step: int,
    scope: Scope,
) -> list[dict[str, Any]]:
    if len(distribution.action_probs) < 2 or not in_scope(scope, observation):
        return []
    eval_fields = {key: reset_kwargs[key] for key in ("character", "ascension")}
    eval_fields["encounter"] = decision_label(observation, reset_kwargs)
    if aug.pivotal_permutations > 1:
        pairs = expand_observation_permutations(observation, distribution, config=aug, rng=rng)
        no_shuffle = dataclasses.replace(options, shuffle_actions=False)
    else:
        pairs, no_shuffle = [(observation, distribution)], options
    return [
        build_decision_rows(
            obs, dist, no_shuffle, rng, row_id=f"{tag}:{step}", seed=tag, step=step, eval_fields=eval_fields
        ).kl
        | {"in_combat": bool(obs.get("in_combat")), "seed": tag}
        for obs, dist in pairs
    ]


def export_runs(env: SpireRunEnv, teacher: TeacherScorer, args: argparse.Namespace) -> dict[str, Any]:
    """Play `args.seeds` with `teacher`, replay configured snapshots on kept runs, and return KL/eval rows + tallies."""
    aug: AugmentationConfig = getattr(args, "augmentation", AugmentationConfig())
    use_snapshots = aug.combat_shuffles > 0 or aug.pivot_branches > 0
    policy = TeacherPolicy(teacher, temperature=args.teacher_temperature, seed=args.seed)
    options = DistillOptions(
        prompt_mode=args.prompt_mode,
        health_summary=getattr(args, "health_summary", None),
        shuffle_actions=args.shuffle_actions,
        seed=args.seed,
    )
    resets = [
        {"seed": seed, "character": args.character, "ascension": args.ascension, "stop_after_act": args.stop_after_act}
        for seed in args.seeds
    ]
    infos: list[dict[str, Any]] = []
    kept: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    trackers: dict[int, tuple[AnchorTracker, int | None, int, bool]] = {}
    aug_stats = dict.fromkeys(
        ("shuffle_replay_combats", "shuffle_replay_decisions", "pivot_branches_played", "pivot_branch_decisions"), 0
    )

    def decide(live: Sequence[LiveEpisode]) -> list[Move]:
        moves = policy.moves(live)
        out: list[Move] = []
        for episode, move in zip(live, moves, strict=True):
            obs, dist = episode.observation, move.record
            if use_snapshots:
                tracker, pending_entry, combat_idx, was_in_combat = trackers.get(
                    episode.index, (AnchorTracker(), None, -1, False)
                )
                in_combat = bool(obs.get("in_combat"))
                if in_combat:
                    if not was_in_combat:
                        combat_idx += 1
                        if pending_entry is not None:
                            tracker.commit_combat_entry(
                                pending_entry, act=obs.get("act", 1), floor=obs.get("floor", 1)
                            )
                            pending_entry = None
                    tracker.maybe_record_pivot(
                        episode.env,
                        dist,
                        episode.env.legal_actions(),
                        combat_index=combat_idx,
                        turn=obs.get("turn", 1),
                        step=len(episode.records),
                        config=aug,
                        taken_action=move.action_id,
                    )
                else:
                    pending_entry = None
                    if aug.combat_shuffles > 0 and move.action_id is not None:
                        episode.env.snapshot(tracker.prepare_pre_combat_slot())
                        pending_entry = episode.env.legal_actions()[move.action_id]["engine_action_id"]
                trackers[episode.index] = (tracker, pending_entry, combat_idx, in_combat)
            out.append(dataclasses.replace(move, record=(obs, dist)))
        return out

    def finish(episode: LiveEpisode, reward: float, info: dict[str, Any]) -> None:
        infos.append(info | {"reward": reward, "decisions": len(episode.records)})
        tracker_entry = trackers.pop(episode.index, None)
        if not keep_run(info, only_wins=args.only_wins, min_act_reached=args.min_act_reached):
            if use_snapshots:
                episode.env.drop_snapshots()
            return
        decisions = [(step, obs, dist) for step, (obs, dist) in enumerate(episode.records)]
        run_index = episode.index + getattr(args, "seed_start", 0)
        kl, ev = build_episode_rows(decisions, episode.reset_kwargs, options, index=run_index, scope=args.scope)
        rng = random.Random(f"{args.seed}:{run_index}:aug")
        if aug.pivotal_permutations > 1:
            kl = [
                row
                for step, obs, dist in decisions
                for row in _make_kl_rows(
                    obs,
                    dist,
                    dict(episode.reset_kwargs),
                    options,
                    aug,
                    rng,
                    tag=str(episode.reset_kwargs["seed"]),
                    step=step,
                    scope=args.scope,
                )
            ]
        if use_snapshots and tracker_entry is not None:
            replayed_kl: list[dict[str, Any]] = []

            def sink(obs: dict[str, Any], dist: TeacherDistribution, *, tag: str, step: int) -> None:
                replayed_kl.extend(
                    _make_kl_rows(
                        obs, dist, dict(episode.reset_kwargs), options, aug, rng, tag=tag, step=step, scope=args.scope
                    )
                )

            replayer = RunReplayer(
                episode.env,
                teacher.score,
                sink,
                aug,
                base_seed=str(episode.reset_kwargs["seed"]),
                teacher_temperature=args.teacher_temperature,
                rng=rng,
            )
            shuffles, pivots = replayer.replay_run_anchors(tracker_entry[0])
            aug_stats["shuffle_replay_combats"] += shuffles.combats_replayed
            aug_stats["shuffle_replay_decisions"] += shuffles.decisions_recorded
            aug_stats["pivot_branches_played"] += pivots.combats_replayed
            aug_stats["pivot_branch_decisions"] += pivots.decisions_recorded
            kl.extend(replayed_kl)
        kept[episode.index] = (kl, ev)

    play_lockstep(env, resets, decide, finish, batch_size=args.batch_size)
    kl_rows = [row for index in sorted(kept) for row in kept[index][0]]
    eval_rows = [row for index in sorted(kept) for row in kept[index][1]]
    return {"infos": infos, "kl_rows": kl_rows, "eval_rows": eval_rows, "runs_kept": len(kept), "aug_stats": aug_stats}


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.monotonic()
    teacher = build_teacher(args.teacher, ckpt=args.ckpt, device=args.device, mode="run", seed=args.seed)
    if teacher.character is not None and teacher.character != args.character:
        raise SystemExit(f"the teacher was trained on {teacher.character}, but --character is {args.character}")
    with SpireRunEnv(obs_format=teacher.obs_format, auto_single=True) as env:
        played = export_runs(env, teacher, args)
    aug: AugmentationConfig = getattr(args, "augmentation", AugmentationConfig())
    kl_rows, sampling = apply_sampling(
        played["kl_rows"],
        deduplicate=args.deduplicate,
        trivial_threshold=args.trivial_threshold,
        trivial_keep_prob=args.trivial_keep_prob,
        seed=args.seed,
    )
    macro_added = 0
    if aug.macro_upsample > 1:
        kl_rows, macro_counts = upsample_macro_rows(
            kl_rows,
            macro_upsample=aug.macro_upsample,
            is_macro=lambda row: row.get("in_combat") is False,
            seed=args.seed,
        )
        macro_added = macro_counts["macro_rows_added"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_rows = played["eval_rows"]
    write_jsonl_rows(args.out_dir / KL_FILE, kl_rows)
    write_jsonl_rows(args.out_dir / EVAL_FILE, eval_rows)
    grpo_count = write_jsonl_rows(args.out_dir / GRPO_FILE, iter_training_rows(kl_rows, "grpo"))
    sft_count = write_jsonl_rows(args.out_dir / SFT_FILE, iter_training_rows(kl_rows, "sft"))
    elapsed = time.monotonic() - started
    summary = (
        summarize_runs(played["infos"])
        | played["aug_stats"]
        | {
            "runs_kept": played["runs_kept"],
            "decisions_raw": sum(info["decisions"] for info in played["infos"]),
            "decisions_kept": len(kl_rows),
            "dedup_dropped": sampling["dedup_dropped"],
            "trivial_dropped": sampling["trivial_dropped"],
            "macro_rows_added": macro_added,
            "kl_rows": len(kl_rows),
            "grpo_rows": grpo_count,
            "elapsed_seconds": elapsed,
            "retained_rows_per_second": len(kl_rows) / max(elapsed, 1e-9),
            "sft_rows": sft_count,
            "eval_rows": len(eval_rows),
            "macro_rows": sum(not row["in_combat"] for row in kl_rows),
            "mean_teacher_entropy": statistics.fmean(r["teacher_entropy"] for r in eval_rows) if eval_rows else None,
        }
    )
    config = {
        key: dataclasses.asdict(value)
        if dataclasses.is_dataclass(value)
        else str(value)
        if isinstance(value, Path)
        else value
        for key, value in vars(args).items()
    }
    config |= {"obs_format": teacher.obs_format, "seeds": list(args.seeds)}
    (args.out_dir / SUMMARY_FILE).write_text(json.dumps({"config": config, **summary}, indent=2) + "\n", "utf-8")
    sys.stdout.write(" ".join(f"{key}={value}" for key, value in summary.items()) + f"\nout_dir={args.out_dir}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
