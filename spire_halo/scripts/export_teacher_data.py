"""Export teacher-distillation data: the teacher plays combats and each decision becomes training and eval rows.

Run `python3 -m spire_halo.scripts.export_teacher_data --teacher alphadefect --split train --out-dir <dir>`. It writes
`grpo_distill.jsonl` (stock offline GRPO, exact ties dropped), `kl_distill.jsonl` (the same rows with the ties, for
`soft_distill --loss kl`), `sft_distill.jsonl` (stock SFT), `eval_decisions.jsonl` (`offline_eval`) and, once every
combat is written, `summary.json`; each combat's rows are appended as it ends. Export training rows from `train` or
`fresh` and eval rows from `eval` or `a10_eval`: the splits share no seed.
"""

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO, get_args

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.health import add_health_argument
from spire_halo.env.prompts import PromptMode
from spire_halo.evaluation.seeds import (
    ENCOUNTERS,
    CombatSeedSpec,
    Split,
    build_train_combat_specs,
    get_combat_specs,
)
from spire_halo.policies.expert_teacher import AlphaDefectTeacher, MockTeacherScorer, TeacherScorer
from spire_halo.training.distill_dataset import DistillOptions, RewardSpace, RowKind, RowSink, write_distill_rows

GRPO_FILE = "grpo_distill.jsonl"
KL_FILE = "kl_distill.jsonl"
SFT_FILE = "sft_distill.jsonl"
EVAL_FILE = "eval_decisions.jsonl"
ROW_FILES: dict[RowKind, str] = {"grpo": GRPO_FILE, "kl": KL_FILE, "sft": SFT_FILE, "eval": EVAL_FILE}
SUMMARY_FILE = "summary.json"
FRESH_SPLIT = "fresh"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher", choices=("alphadefect", "mock"), default="alphadefect")
    parser.add_argument("--ckpt", type=Path, help="the AlphaDefect checkpoint (default: $STS2_EXPERT_CKPT)")
    parser.add_argument("--device", default="cpu", help="the torch device the AlphaDefect teacher runs on")
    parser.add_argument("--batch-size", type=int, default=1, help="combats played in lockstep, one engine each")
    parser.add_argument("--split", choices=[*get_args(Split), FRESH_SPLIT], default="train")
    parser.add_argument("--num-combats", type=int, help="the split's first N combats; required for fresh")
    parser.add_argument("--ascension", type=int, help="the fresh split's ascension (default 0)")
    parser.add_argument("--encounter", help="the fresh split's one encounter pool (default: weak and regular)")
    add_health_argument(parser)
    parser.add_argument("--prompt-mode", choices=get_args(PromptMode), default="compact")
    parser.add_argument("--reward-space", choices=get_args(RewardSpace), default="prob")
    parser.add_argument("--shuffle-actions", action="store_true", help="permute each state's action ids")
    parser.add_argument("--include-forced", action="store_true", help="also export one-action states (SFT, eval)")
    parser.add_argument("--min-teacher-prob", type=float, default=0.0, help="SFT rows need a top action this sure")
    parser.add_argument("--teacher-temperature", type=float, default=0.0, help="0 plays the teacher's top action")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="seeds shuffling, sampling and the fresh split's seeds")
    args = parser.parse_args(argv)
    if args.health_summary and args.prompt_mode != "compact":
        parser.error("--health-summary requires --prompt-mode compact")
    if args.num_combats is not None and args.num_combats < 1:
        parser.error(f"--num-combats must be at least 1, got {args.num_combats}")
    if args.split == FRESH_SPLIT and args.num_combats is None:
        parser.error("--split fresh needs --num-combats")
    if args.split != FRESH_SPLIT and (args.ascension is not None or args.encounter is not None):
        parser.error(f"--ascension and --encounter build a fresh split; the {args.split} split fixes its own")
    if args.split != FRESH_SPLIT and (args.num_combats or 0) > len(get_combat_specs(args.split)):
        parser.error(f"--num-combats must be at most {len(get_combat_specs(args.split))} for split {args.split!r}")
    if args.teacher_temperature < 0.0:
        parser.error(f"--teacher-temperature must be non-negative, got {args.teacher_temperature}")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be at least 1, got {args.batch_size}")
    if args.teacher != "alphadefect" and (args.ckpt is not None or args.device != parser.get_default("device")):
        parser.error("--ckpt and --device load the alphadefect teacher only")
    return args


def _specs(args: argparse.Namespace) -> tuple[CombatSeedSpec, ...]:
    if args.split != FRESH_SPLIT:
        return get_combat_specs(args.split)[: args.num_combats]
    return build_train_combat_specs(
        args.num_combats,
        iteration=0,
        seed_salt=args.seed,
        ascension=args.ascension or 0,
        encounters=(args.encounter,) if args.encounter else ENCOUNTERS,
    )


def _jsonl_sink(handle: TextIO) -> RowSink:
    def write(rows: Sequence[dict[str, Any]]) -> None:
        handle.write("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows))
        handle.flush()

    return write


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    specs = _specs(args)
    teacher: TeacherScorer
    if args.teacher == "alphadefect":
        teacher = AlphaDefectTeacher(args.ckpt, device=args.device)
    else:
        teacher = MockTeacherScorer(seed=args.seed)
    characters = sorted({spec.character for spec in specs})
    if teacher.character is not None and characters != [teacher.character]:
        raise SystemExit(f"the teacher was trained on {teacher.character}, but the split holds {characters}")
    options = DistillOptions(
        prompt_mode=args.prompt_mode,
        health_summary=args.health_summary,
        reward_space=args.reward_space,
        shuffle_actions=args.shuffle_actions,
        include_forced=args.include_forced,
        min_teacher_prob=args.min_teacher_prob,
        teacher_temperature=args.teacher_temperature,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack, SpireEnv(obs_format=teacher.obs_format) as env:
        sinks = {
            kind: _jsonl_sink(stack.enter_context((args.out_dir / name).open("w", encoding="utf-8")))
            for kind, name in ROW_FILES.items()
        }
        summary = write_distill_rows(env, teacher, specs, sinks, options)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config |= {"obs_format": teacher.obs_format, "seeds": [spec.seed for spec in specs]}
    (args.out_dir / SUMMARY_FILE).write_text(json.dumps({"config": config, **summary}, indent=2) + "\n", "utf-8")
    sys.stdout.write(
        f"teacher={args.teacher} split={args.split} combats={summary['combats']} "
        f"teacher_win_rate={summary['teacher_win_rate']:.3f} decisions={summary['decisions']} "
        f"grpo_rows={summary['grpo_rows']} kl_rows={summary['kl_rows']} sft_rows={summary['sft_rows']} "
        f"eval_rows={summary['eval_rows']} "
        f"mean_teacher_entropy={summary['mean_teacher_entropy']} mean_top1_prob={summary['mean_top1_prob']}\n"
        f"out_dir={args.out_dir}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
