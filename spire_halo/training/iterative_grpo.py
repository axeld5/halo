"""Iterative offline GRPO on SpireEnv: collect rollout groups, train them with Halo's stock trainer, reload the adapter.

Iteration k writes `<work_dir>/iter_<k>/`; from k = 2 Halo trains a fresh adapter on iteration k-1's adapter merged into
its base, since no offline GRPO key loads an adapter, and only the latest merged base is kept; `<work_dir>/metrics.jsonl`
logs each eval and iteration as it ends. `--dry-run-trainer` replaces the Halo run with a CPU stand-in.
Run `python3 -m spire_halo.training.iterative_grpo --policy mock --config <yaml> --work-dir <dir> --dry-run-trainer`.
"""

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, get_args

import yaml

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.prompts import PromptMode
from spire_halo.env.rewards import COMBAT_HP_REWARD_CONFIG, REWARD_PRESETS, RewardConfig
from spire_halo.evaluation.benchmark import add_env_arguments, build_policy, evaluate_policy, validate_env_arguments
from spire_halo.evaluation.seeds import EVAL_COMBAT_SPECS, TRAIN_COMBAT_SPECS, CombatSeedSpec
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.training.grpo_iteration import IterationPlan, run_grpo_iteration, save_json
from spire_halo.training.halo_runner import REPO_ROOT
from spire_halo.training.rollout_collector import Grouping, validate_collection_settings
from spire_halo.training.telemetry import MetricsLogger, PhaseTimer, scalar_fields

logger = logging.getLogger(__name__)

RUN_SUMMARY_FILE = "run_summary.json"
METRICS_FILE = "metrics.jsonl"


def _eval_headline(summary: Mapping[str, Any]) -> str:
    return (
        f"combats={summary['combats']} win_rate={summary['win_rate']:.3f} mean_reward={summary['mean_reward']:.4f} "
        f"parse_success_rate={summary['parse_success_rate']:.4f} illegal_action_rate={summary['illegal_action_rate']:.4f}"
    )


def _logged_eval(
    env: SpireEnv,
    policy: LLMActionPolicy,
    specs: Sequence[CombatSeedSpec],
    trajectories_out: Path,
    *,
    batch_size: int,
    event: str,
    step: int,
    metrics_logger: MetricsLogger | None,
) -> dict[str, Any]:
    """`evaluate_policy` on `specs`, logged as `event` at `step` with its wall time `eval_s`."""
    with PhaseTimer() as timer:
        summary = evaluate_policy(env, policy, specs, trajectories_out=trajectories_out, batch_size=batch_size)
    logger.info("%s %s eval_s=%.1f", event, _eval_headline(summary), timer.elapsed_s)
    if metrics_logger is not None:
        metrics_logger.log(event, {"eval_s": timer.elapsed_s, **scalar_fields(summary)}, step=step)
    return summary


def run_iterative_grpo(
    policy: LLMActionPolicy,
    config_path: Path,
    work_dir: Path,
    *,
    num_states: int = 4,
    group_size: int = 4,
    grouping: Grouping = "root",
    branch_points: int = 3,
    branch_stride: int = 2,
    iterations: int = 1,
    eval_seeds: int = 4,
    eval_temperature: float = 0.0,
    seed: int = 0,
    batch_size: int = 1,
    fresh_train_seeds: bool = False,
    reward_config: RewardConfig = COMBAT_HP_REWARD_CONFIG,
    dry_run_trainer: bool = False,
    config_overrides: Mapping[str, Any] | None = None,
    metrics_logger: MetricsLogger | None = None,
    env: SpireEnv | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Evaluate, then per iteration collect groups, train, verify the loss and adapter and reload; evaluate again.

    Writes and returns `<work_dir>/run_summary.json`, and logs `baseline_eval`, each `iteration` and
    `post_update_eval` to `metrics_logger`. `config_overrides` (e.g. `learning_rate`) override the config in every
    iteration; `fresh_train_seeds` trains each iteration on new combats (`build_train_combat_specs`); `env` defaults
    to a new engine scoring with `reward_config`. Raises RuntimeError on a batch with no reward spread.
    """
    max_states = None if fresh_train_seeds else len(TRAIN_COMBAT_SPECS)
    if not (1 <= num_states <= (max_states or num_states) and 1 <= eval_seeds <= len(EVAL_COMBAT_SPECS)):
        raise ValueError(
            f"need num_states in 1..{max_states or 'any'} and eval_seeds in 1..{len(EVAL_COMBAT_SPECS)}, got "
            f"{num_states} and {eval_seeds}"
        )
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    validate_collection_settings(grouping, group_size, branch_points, branch_stride, batch_size)
    if env is not None and env.reward_config != reward_config:
        raise ValueError(f"the env scores with {env.reward_config}, not the run's {reward_config}")
    eval_specs = EVAL_COMBAT_SPECS[:eval_seeds]
    plan = IterationPlan(
        config_path=config_path,
        work_dir=work_dir,
        num_states=num_states,
        group_size=group_size,
        grouping=grouping,
        branch_points=branch_points,
        branch_stride=branch_stride,
        seed=seed,
        batch_size=batch_size,
        fresh_train_seeds=fresh_train_seeds,
        dry_run_trainer=dry_run_trainer,
        config_overrides=dict(config_overrides or {}),
        repo_root=repo_root,
    )
    # The eval decodes from the same backend, so it sees every adapter the loop loads into it.
    eval_policy = LLMActionPolicy(
        policy.backend,
        prompt_mode=policy.prompt_mode,
        max_new_tokens=policy.max_new_tokens,
        temperature=eval_temperature,
        top_p=policy.top_p,
    )
    owned_env = env is None
    env = SpireEnv(reward_config=reward_config) if env is None else env
    try:
        logger.info("ENV initialized max_steps=%d max_turns=%d", env.max_steps, env.max_turns)
        baseline = _logged_eval(
            env,
            eval_policy,
            eval_specs,
            work_dir / "eval_baseline.jsonl",
            batch_size=batch_size,
            event="baseline_eval",
            step=0,
            metrics_logger=metrics_logger,
        )
        records = []
        adapter_dir: Path | None = None
        for iteration in range(1, iterations + 1):
            outcome = run_grpo_iteration(env, policy, plan, iteration=iteration, previous_adapter=adapter_dir)
            adapter_dir = outcome.adapter_dir
            records.append(outcome.record)
            if metrics_logger is not None:
                metrics_logger.log("iteration", outcome.metrics, step=iteration)
        post_update = _logged_eval(
            env,
            eval_policy,
            eval_specs,
            work_dir / "eval_post_update.jsonl",
            batch_size=batch_size,
            event="post_update_eval",
            step=iterations,
            metrics_logger=metrics_logger,
        )
    finally:
        if owned_env:
            env.close()
    summary = {
        "settings": {
            "config": str(config_path),
            "num_states": num_states,
            "group_size": group_size,
            "grouping": grouping,
            "branch_points": branch_points,
            "branch_stride": branch_stride,
            "iterations": iterations,
            "eval_seeds": eval_seeds,
            "eval_temperature": eval_temperature,
            "seed": seed,
            "batch_size": batch_size,
            "fresh_train_seeds": fresh_train_seeds,
            "reward_config": asdict(reward_config),
            "dry_run_trainer": dry_run_trainer,
            "config_overrides": dict(config_overrides or {}),
        },
        "baseline_eval": baseline,
        "post_update_eval": post_update,
        "eval_change": {
            key: post_update[key] - baseline[key]
            for key in ("win_rate", "mean_reward", "mean_hp_lost", "parse_success_rate", "illegal_action_rate")
        },
        "iterations": records,
    }
    save_json(work_dir / RUN_SUMMARY_FILE, summary)
    return summary


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", choices=("mock", "hf"), default="mock")
    parser.add_argument("--prompt-mode", choices=get_args(PromptMode), default="compact")
    parser.add_argument("--config", type=Path, required=True, help="the base offline GRPO YAML")
    parser.add_argument("--work-dir", type=Path, required=True)
    add_env_arguments(parser)
    parser.add_argument("--num-states", type=int, default=4, help="train combats per iteration")
    parser.add_argument("--fresh-train-seeds", action="store_true", help="new train combats every iteration")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--grouping", choices=get_args(Grouping), default="root")
    parser.add_argument("--branch-points", type=int, default=3)
    parser.add_argument("--branch-stride", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--eval-seeds", type=int, default=4, help="the eval split's first N combats")
    parser.add_argument("--seed", type=int, default=0, help="seeds the policy and the branches' reseeds")
    parser.add_argument("--temperature", type=float, default=1.0, help="the rollouts' sampling temperature")
    parser.add_argument("--eval-temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--model", help="the hf policy's checkpoint (default: the config's model_name_or_path)")
    parser.add_argument("--learning-rate", type=float, help="overrides the config's learning_rate")
    parser.add_argument("--dry-run-trainer", action="store_true", help="train with the CPU stand-in, not Halo")
    parser.add_argument("--constrain-legal-actions", action="store_true", help="decode only legal replies (hf)")
    parser.add_argument("--metrics-out", type=Path, help=f"the metrics JSONL (default: <work-dir>/{METRICS_FILE})")
    parser.add_argument("--report-to", help="overrides the config's report_to, e.g. wandb, for Halo's own logging")
    parser.add_argument("--wandb-project", help="also log the loop's metrics to this W&B project")
    parser.add_argument("--wandb-run-name")
    parser.set_defaults(adapter=None, base_url=None, pad_token=None)
    args = parser.parse_args(argv)
    validate_env_arguments(parser, args)
    args.metrics_out = args.metrics_out or args.work_dir / METRICS_FILE
    if args.learning_rate is not None and not args.learning_rate > 0:
        parser.error(f"--learning-rate must be positive, got {args.learning_rate}")
    if args.policy == "hf":
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        config_model = config.get("model_name_or_path")
        args.pad_token = config.get("pad_token")
        args.model = args.model or config_model
        if args.model != config_model:
            parser.error(f"--model {args.model} samples rollouts but the config trains {config_model}")
        if args.dry_run_trainer:
            parser.error("--dry-run-trainer writes a stand-in adapter no model loads; use it with --policy mock")
    elif args.constrain_legal_actions:
        parser.error("--constrain-legal-actions applies to the hf policy only")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    overrides = {"learning_rate": args.learning_rate, "report_to": args.report_to}
    wandb_config = scalar_fields(vars(args)) | {"config": str(args.config), "work_dir": str(args.work_dir)}
    with MetricsLogger(
        args.metrics_out,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_config=wandb_config,
    ) as metrics:
        summary = run_iterative_grpo(
            build_policy(args),
            args.config,
            args.work_dir,
            num_states=args.num_states,
            group_size=args.group_size,
            grouping=args.grouping,
            branch_points=args.branch_points,
            branch_stride=args.branch_stride,
            iterations=args.iterations,
            eval_seeds=args.eval_seeds,
            eval_temperature=args.eval_temperature,
            seed=args.seed,
            batch_size=args.batch_size,
            fresh_train_seeds=args.fresh_train_seeds,
            reward_config=REWARD_PRESETS[args.reward_preset],
            dry_run_trainer=args.dry_run_trainer,
            config_overrides={key: value for key, value in overrides.items() if value is not None},
            metrics_logger=metrics,
        )
    lines = [
        f"baseline    {_eval_headline(summary['baseline_eval'])}",
        f"post-update {_eval_headline(summary['post_update_eval'])}",
    ]
    lines += [
        f"iteration {record['iteration']}: groups={record['rollouts']['total_groups']} "
        f"non_degenerate={record['rollouts']['non_degenerate_groups']} steps={record['global_step']} "
        f"final_loss={record['losses'][-1]:.6g} adapter_delta={record['adapter_delta']:.6g}"
        for record in summary["iterations"]
    ]
    lines.append(f"summary={args.work_dir / RUN_SUMMARY_FILE} metrics={args.metrics_out}")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
