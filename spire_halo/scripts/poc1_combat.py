"""POC 1: a language-model policy plays seeded Ironclad combats on the live engine, logging every decision.

Run `python3 -m spire_halo.scripts.poc1_combat --policy hf --model <id> --prompt-mode compact --out-dir <dir>`;
combat k uses combat seed `--combat-seed + k`. The summary goes to `<out-dir>/summary.json` and each combat's trace
to `<out-dir>/trajectories.jsonl`.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from spire_halo.env.adapter import SpireEnv
from spire_halo.evaluation.benchmark import (
    add_policy_arguments,
    build_policy,
    episode_outcome,
    format_summary,
    summarize_traces,
    validate_policy_arguments,
)
from spire_halo.policies.runner import EpisodeTrace, run_combat_episode

logger = logging.getLogger(__name__)

SUMMARY_FILE = "summary.json"
TRAJECTORIES_FILE = "trajectories.jsonl"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_policy_arguments(parser)
    parser.add_argument("--combat-seed", type=int, default=42, help="the first combat's engine seed")
    parser.add_argument("--num-combats", type=int, default=1)
    parser.add_argument("--character", default="IRONCLAD")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--encounter", default="weak")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.num_combats < 1:
        parser.error(f"--num-combats must be at least 1, got {args.num_combats}")
    validate_policy_arguments(parser, args)
    return args


def _log_trace(trace: EpisodeTrace) -> None:
    for record in trace.decisions:
        logger.info(
            "LLM action seed=%s step=%d reply=%r status=%s action_id=%s legal=%s latency_s=%.3f",
            trace.seed,
            record.step_index,
            record.raw_text,
            record.parsed.status,
            record.parsed.action_id,
            list(record.legal_action_ids),
            record.generation.latency_s,
        )
    logger.info(
        "combat finished seed=%s outcome=%s turns=%d steps=%d hp=%d->%d invalid_actions=%d trajectory reward=%.4f",
        trace.seed,
        episode_outcome(trace),
        trace.turns_taken,
        trace.steps,
        trace.start_hp,
        trace.end_hp,
        trace.invalid_actions,
        trace.reward,
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    policy = build_policy(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    traces = []
    with SpireEnv() as env, (args.out_dir / TRAJECTORIES_FILE).open("w", encoding="utf-8") as sink:
        logger.info("ENV initialized max_steps=%d max_turns=%d", env.max_steps, env.max_turns)
        for index in range(args.num_combats):
            trace = run_combat_episode(
                env,
                policy,
                seed=args.combat_seed + index,
                character=args.character,
                ascension=args.ascension,
                encounter=args.encounter,
            )
            _log_trace(trace)
            sink.write(json.dumps(trace.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
            sink.flush()
            traces.append(trace)
    summary = summarize_traces(traces)
    config = {
        "policy": args.policy,
        "model": args.model,
        "prompt_mode": args.prompt_mode,
        "combat_seed": args.combat_seed,
        "num_combats": args.num_combats,
        "character": args.character,
        "ascension": args.ascension,
        "encounter": args.encounter,
        "constrain_legal_actions": args.constrain_legal_actions,
    }
    (args.out_dir / SUMMARY_FILE).write_text(
        json.dumps({"config": config, **summary}, indent=2) + "\n", encoding="utf-8"
    )
    sys.stdout.write(f"{format_summary(summary)}\nsummary={args.out_dir / SUMMARY_FILE}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
