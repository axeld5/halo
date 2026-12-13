"""Benchmark a combat policy on a seed split: win rate, reward, HP lost and reply validity.

Run `python3 -m spire_halo.evaluation.benchmark --policy random --split eval`; `--out` takes the summary
JSON and `--trajectories-out` one JSON line per combat.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, get_args

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.pool import SpireEnvPool
from spire_halo.env.prompts import PromptMode
from spire_halo.env.rewards import DEFAULT_REWARD_PRESET, REWARD_PRESETS
from spire_halo.evaluation.seeds import CombatSeedSpec, Split, get_combat_specs
from spire_halo.policies.backends import MockPolicyBackend, PolicyBackend
from spire_halo.policies.hf_backend import HFPolicyBackend
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.policies.openai_backend import OpenAICompatibleBackend
from spire_halo.policies.random_policy import RandomLegalPolicy
from spire_halo.policies.runner import EpisodeTrace, run_combat_batch

PolicyKind = Literal["random", "mock", "openai", "hf"]


def episode_outcome(trace: EpisodeTrace) -> str:
    """Return the combat's one outcome: `victory`, `invalid_terminated`, `truncated` or `defeat`."""
    if trace.victory:
        return "victory"
    if trace.invalid_terminated:
        return "invalid_terminated"
    return "truncated" if trace.truncated else "defeat"


def _hp_lost(trace: EpisodeTrace) -> int:
    # End-of-combat heals (Burning Blood) can raise the HP the run keeps; this metric counts no healing.
    return max(0, trace.start_hp - trace.end_hp)


def _per_decision_mean(values: Sequence[float | int | None]) -> float | None:
    return None if not values or any(value is None for value in values) else statistics.fmean(values)


def summarize_traces(traces: Sequence[EpisodeTrace]) -> dict[str, Any]:
    """Return the benchmark metrics of `traces`; each combat is exactly one of win, loss, truncation, invalid end.

    Token means are None when any decision has no count. Raises ValueError on an empty list.
    """
    if not traces:
        raise ValueError("no combat to summarize")
    outcomes = [episode_outcome(trace) for trace in traces]
    rewards = [trace.reward for trace in traces]
    decisions = [record for trace in traces for record in trace.decisions]
    return {
        "combats": len(traces),
        "wins": outcomes.count("victory"),
        "losses": outcomes.count("defeat"),
        "truncations": outcomes.count("truncated"),
        "invalid_terminations": outcomes.count("invalid_terminated"),
        "win_rate": outcomes.count("victory") / len(traces),
        "mean_reward": statistics.fmean(rewards),
        "std_reward": statistics.pstdev(rewards),
        "mean_hp_lost": statistics.fmean(_hp_lost(trace) for trace in traces),
        "mean_turns": statistics.fmean(trace.turns_taken for trace in traces),
        "total_decisions": len(decisions),
        "parse_success_rate": 1.0 - sum(trace.parse_errors for trace in traces) / len(decisions),
        "illegal_action_rate": sum(trace.illegal_action_ids for trace in traces) / len(decisions),
        "mean_latency_s": statistics.fmean(record.generation.latency_s for record in decisions),
        "mean_prompt_tokens": _per_decision_mean([record.generation.prompt_tokens for record in decisions]),
        "mean_completion_tokens": _per_decision_mean([record.generation.completion_tokens for record in decisions]),
        "per_seed": [
            {
                "seed": trace.seed,
                "ascension": trace.ascension,
                "encounter": trace.encounter,
                "outcome": outcome,
                "reward": trace.reward,
                "hp_lost": _hp_lost(trace),
                "turns_taken": trace.turns_taken,
                "steps": trace.steps,
                "invalid_actions": trace.invalid_actions,
            }
            for trace, outcome in zip(traces, outcomes, strict=True)
        ],
    }


def evaluate_policy(
    env: SpireEnv,
    policy: LLMActionPolicy | RandomLegalPolicy,
    specs: Sequence[CombatSeedSpec],
    *,
    trajectories_out: Path | None = None,
    batch_size: int = 1,
    env_pool: SpireEnvPool | None = None,
) -> dict[str, Any]:
    """Play one combat per spec with `run_combat_batch` (`batch_size` and `env_pool` are its) and return
    `summarize_traces` of them.

    With `trajectories_out`, each combat's `EpisodeTrace.to_dict()` is written as one JSON line as it ends: in
    `specs` order at batch size 1, in finishing order above it.
    """
    if not specs:
        raise ValueError("no combat spec to evaluate")
    if trajectories_out is None:
        return summarize_traces(run_combat_batch(env, policy, specs, batch_size=batch_size, env_pool=env_pool))
    trajectories_out.parent.mkdir(parents=True, exist_ok=True)
    with trajectories_out.open("w", encoding="utf-8") as sink:

        def write(trace: EpisodeTrace) -> None:
            sink.write(json.dumps(trace.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
            sink.flush()

        traces = run_combat_batch(env, policy, specs, batch_size=batch_size, on_trace=write, env_pool=env_pool)
    return summarize_traces(traces)


def add_policy_arguments(parser: argparse.ArgumentParser, *, extra_policies: tuple[str, ...] = ()) -> None:
    """Add the flags `build_policy` reads to `parser`; `extra_policies` are further `--policy` choices the caller builds."""
    parser.add_argument("--policy", choices=[*get_args(PolicyKind), *extra_policies], default="random")
    parser.add_argument("--prompt-mode", choices=get_args(PromptMode), default="json")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seeds the policy: its RNG (random, mock), torch (hf) or the first request's `seed` (openai)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--model", help="the served model name (openai) or a checkpoint (hf)")
    parser.add_argument("--adapter", type=Path, help="a PEFT LoRA adapter to load (hf)")
    parser.add_argument("--pad-token", help="the pad token for a tokenizer that names none (hf)")
    parser.add_argument("--base-url", help="the server root before /chat/completions (openai)")
    parser.add_argument(
        "--constrain-legal-actions", action="store_true", help="decode only legal replies (hf, needs --model)"
    )


def add_env_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the flags of the combats' envs and batching, which `build_env` and `validate_env_arguments` read."""
    parser.add_argument("--reward-preset", choices=sorted(REWARD_PRESETS), default=DEFAULT_REWARD_PRESET)
    parser.add_argument("--batch-size", type=int, default=1, help="combats played in lockstep, one engine each")


def validate_env_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit through `parser.error` on a batch size below 1."""
    if args.batch_size < 1:
        parser.error(f"--batch-size must be at least 1, got {args.batch_size}")


def build_env(args: argparse.Namespace) -> SpireEnv:
    """A `SpireEnv` scoring combats with the `--reward-preset` the command line names."""
    return SpireEnv(reward_config=REWARD_PRESETS[args.reward_preset])


def validate_policy_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit through `parser.error` on a combination of `add_policy_arguments` flags no policy takes."""
    if args.policy in ("openai", "hf") and not args.model:
        parser.error(f"--policy {args.policy} needs --model")
    if args.policy == "openai" and not args.base_url:
        parser.error("--policy openai needs --base-url")
    if args.adapter is not None and args.policy != "hf":
        parser.error("--adapter loads into the hf policy only; an openai server loads its own adapters")
    if args.constrain_legal_actions and args.policy != "hf":
        parser.error("--constrain-legal-actions applies to the hf policy only")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_policy_arguments(parser)
    add_env_arguments(parser)
    parser.add_argument("--split", choices=get_args(Split), default="eval")
    parser.add_argument("--num-seeds", type=int, default=None, help="the split's first N specs (default: all)")
    parser.add_argument("--out", type=Path, help="write the summary JSON here")
    parser.add_argument("--trajectories-out", type=Path, help="write one JSON line per combat here")
    args = parser.parse_args(argv)
    count = len(get_combat_specs(args.split))
    if args.num_seeds is not None and not 1 <= args.num_seeds <= count:
        parser.error(f"--num-seeds must be in 1..{count} for split {args.split!r}, got {args.num_seeds}")
    validate_policy_arguments(parser, args)
    validate_env_arguments(parser, args)
    return args


def build_policy(
    args: argparse.Namespace, *, score_mixed_batches: bool = False
) -> LLMActionPolicy | RandomLegalPolicy:
    """Build the policy the command line names."""
    if args.policy == "random":
        return RandomLegalPolicy(args.seed)
    if args.policy == "mock":
        backend: PolicyBackend = MockPolicyBackend(mode=args.prompt_mode, seed=args.seed)
    elif args.policy == "openai":
        backend = OpenAICompatibleBackend(args.base_url, args.model, seed=args.seed)
    elif args.policy == "hf":
        backend = HFPolicyBackend(
            args.model,
            adapter_path=args.adapter,
            pad_token=args.pad_token,
            constrain_legal_actions=args.constrain_legal_actions,
            score_mixed_batches=score_mixed_batches,
            mode=args.prompt_mode,
            seed=args.seed,
        )
    else:
        raise ValueError(f"policy must be one of {get_args(PolicyKind)}, got {args.policy!r}")
    return LLMActionPolicy(
        backend,
        prompt_mode=args.prompt_mode,
        health_summary=getattr(args, "health_summary", None),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )


def format_summary(summary: dict[str, Any]) -> str:
    """The summary's counts, rates and means as three lines of `key=value` pairs."""

    def number(value: float | None, digits: int) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    return "\n".join(
        [
            f"combats={summary['combats']} wins={summary['wins']} losses={summary['losses']} "
            f"truncations={summary['truncations']} invalid_terminations={summary['invalid_terminations']} "
            f"win_rate={summary['win_rate']:.3f}",
            f"mean_reward={summary['mean_reward']:.4f} std_reward={summary['std_reward']:.4f} "
            f"mean_hp_lost={summary['mean_hp_lost']:.2f} mean_turns={summary['mean_turns']:.2f}",
            f"decisions={summary['total_decisions']} parse_success_rate={summary['parse_success_rate']:.4f} "
            f"illegal_action_rate={summary['illegal_action_rate']:.4f} "
            f"mean_latency_s={summary['mean_latency_s']:.4f} "
            f"mean_prompt_tokens={number(summary['mean_prompt_tokens'], 1)} "
            f"mean_completion_tokens={number(summary['mean_completion_tokens'], 1)}",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    specs = get_combat_specs(args.split)[: args.num_seeds]
    policy = build_policy(args)
    with build_env(args) as env:
        summary = evaluate_policy(
            env, policy, specs, trajectories_out=args.trajectories_out, batch_size=args.batch_size
        )
    config = {
        "policy": args.policy,
        "prompt_mode": args.prompt_mode,
        "split": args.split,
        "num_seeds": len(specs),
        "seed": args.seed,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "model": args.model,
        "adapter": None if args.adapter is None else str(args.adapter),
        "base_url": args.base_url,
        "constrain_legal_actions": args.constrain_legal_actions,
        "reward_preset": args.reward_preset,
        "batch_size": args.batch_size,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": config, **summary}, indent=2) + "\n", encoding="utf-8")
    lines = [f"policy={args.policy} prompt_mode={args.prompt_mode} split={args.split}", format_summary(summary)]
    lines += [f"summary={args.out}"] if args.out is not None else []
    lines += [f"trajectories={args.trajectories_out}"] if args.trajectories_out is not None else []
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
