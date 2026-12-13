"""One iteration of the offline GRPO loop: collect rollout groups, check them, train them with Halo, reload the adapter.

It returns the iteration's record for the run summary and its telemetry: phase times, rollout outcomes and the update.
"""

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from spire_halo.env.adapter import SpireEnv
from spire_halo.evaluation.seeds import TRAIN_COMBAT_SPECS, CombatSeedSpec, build_train_combat_specs
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.training.checkpoints import logged_losses
from spire_halo.training.halo_runner import prune_merged_base, train_iteration, verify_trainable_groups
from spire_halo.training.rollout_collector import Grouping, collect_grpo_rollouts
from spire_halo.training.telemetry import PhaseTimer, read_vram_gb, reset_peak_vram

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IterationPlan:
    """What every iteration shares: the base config, the run directory, how groups are collected and how they train."""

    config_path: Path
    work_dir: Path
    num_states: int
    group_size: int
    grouping: Grouping
    branch_points: int
    branch_stride: int
    seed: int
    batch_size: int
    fresh_train_seeds: bool
    dry_run_trainer: bool
    config_overrides: Mapping[str, Any]
    repo_root: Path


@dataclass(frozen=True)
class IterationOutcome:
    """An iteration's trained adapter, its record in the run summary and its `iteration` telemetry event."""

    adapter_dir: Path
    record: dict[str, Any]
    metrics: dict[str, Any]


def save_json(path: Path, value: Any) -> None:
    """Write `value` as indented JSON to `path`, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _train_specs(plan: IterationPlan, iteration: int) -> tuple[CombatSeedSpec, ...]:
    if plan.fresh_train_seeds:
        return build_train_combat_specs(plan.num_states, iteration=iteration, seed_salt=plan.seed)
    return TRAIN_COMBAT_SPECS[: plan.num_states]


def run_grpo_iteration(
    env: SpireEnv, policy: LLMActionPolicy, plan: IterationPlan, *, iteration: int, previous_adapter: Path | None
) -> IterationOutcome:
    """Collect `iter_<iteration>/`'s groups, train them on `previous_adapter` merged, verify and load the new adapter.

    Halo trains with seed `plan.seed + iteration`, so no two iterations draw alike. The telemetry's VRAM is this
    process's peak while it decoded the rollouts; Halo trains in its own process. Raises as `verify_trainable_groups`
    and `train_iteration` do.
    """
    iteration_dir = plan.work_dir / f"iter_{iteration}"
    grpo_path = iteration_dir / "grpo.jsonl"
    train_specs = _train_specs(plan, iteration)
    reset_peak_vram("cuda")
    with PhaseTimer() as rollout_timer:
        groups, rollouts = collect_grpo_rollouts(
            env,
            policy,
            train_specs,
            group_size=plan.group_size,
            grouping=plan.grouping,
            branch_points=plan.branch_points,
            branch_stride=plan.branch_stride,
            seed=plan.seed + iteration,
            batch_size=plan.batch_size,
            trajectories_out=iteration_dir / "trajectories.jsonl",
            grpo_out=grpo_path,
        )
    rollout_vram = read_vram_gb("cuda")
    save_json(iteration_dir / "rollout_summary.json", asdict(rollouts))
    verify_trainable_groups(groups, rollouts, iteration=iteration)
    # The trainer needs the GPU the policy decodes on; the policy loads again at its next reply.
    policy.backend.unload()
    train_seed = plan.seed + iteration
    trained = train_iteration(
        plan.config_path,
        grpo_path,
        iteration_dir,
        iteration=iteration,
        seed=train_seed,
        previous_adapter=previous_adapter,
        dry_run_trainer=plan.dry_run_trainer,
        config_overrides=plan.config_overrides,
        repo_root=plan.repo_root,
    )
    adapter_dir, losses, steps = trained.adapter_dir, logged_losses(trained.state), trained.state["global_step"]
    logger.info(
        "optimizer step iteration=%d global_step=%d final_loss=%.6g adapter_delta=%.6g",
        iteration,
        steps,
        losses[-1],
        trained.adapter_delta,
    )
    policy.load_adapter(adapter_dir)
    logger.info("updated policy loaded iteration=%d adapter=%s", iteration, adapter_dir)
    # The new adapter is merged and trained, so the previous iteration's merged base serves nothing now.
    prune_merged_base(plan.work_dir / f"iter_{iteration - 1}", adapter_dir)
    record = {
        "iteration": iteration,
        "config": str(trained.config),
        "train_seeds": [spec.seed for spec in train_specs],
        "train_seed": train_seed,
        "rollouts": asdict(rollouts),
        "global_step": steps,
        "losses": losses,
        "adapter_dir": str(adapter_dir),
        "adapter_delta": trained.adapter_delta,
        "merge_check": trained.merge_check,
    }
    metrics = {
        "rollout_s": rollout_timer.elapsed_s,
        "merge_s": trained.merge_s,
        "train_s": trained.train_s,
        "groups": rollouts.total_groups,
        "non_degenerate_groups": rollouts.non_degenerate_groups,
        "win_rate": rollouts.win_rate,
        "mean_reward": rollouts.mean_reward,
        "std_reward": rollouts.std_reward,
        "parse_success_rate": rollouts.parse_success_rate,
        "steps": steps,
        "final_loss": losses[-1],
        "adapter_delta": trained.adapter_delta,
        "train_seed": train_seed,
        **(trained.merge_check or {}),
        **rollout_vram,
    }
    return IterationOutcome(adapter_dir, record, metrics)
