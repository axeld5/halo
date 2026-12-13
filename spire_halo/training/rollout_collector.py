"""Collect SpireEnv rollouts into offline GRPO groups (`grpo_groups.py`): one group per decision state.

`root` groups rollouts from a combat's opening state, played `batch_size` at a time; `snapshot_branch` restores an
engine snapshot of a decision state and redraws its hidden future (the draw order) for each rollout.
"""

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.pool import SpireEnvPool
from spire_halo.evaluation.benchmark import episode_outcome, summarize_traces
from spire_halo.evaluation.seeds import CombatSeedSpec
from spire_halo.policies.llm_policy import DecisionRecord, LLMActionPolicy
from spire_halo.policies.runner import run_combat_batch, run_combat_to_end, take_decision
from spire_halo.training.grpo_groups import GroupRollout, OfflineGRPOGroup, build_group

logger = logging.getLogger(__name__)

# The engine slot a branch point is stored in; a later branch point overwrites it.
SNAPSHOT_SLOT = 0

Grouping = Literal["root", "snapshot_branch"]


@dataclass(frozen=True)
class RolloutBatchSummary:
    """A collected batch: its group counts, and the outcomes and reply validity of its grouped rollouts."""

    grouping: Grouping
    total_groups: int
    non_degenerate_groups: int
    degenerate_groups: int
    total_episodes: int
    wins: int
    losses: int
    truncations: int
    invalid_terminations: int
    win_rate: float
    mean_reward: float
    std_reward: float
    parse_success_rate: float
    illegal_action_rate: float


def validate_collection_settings(
    grouping: str, group_size: int, branch_points: int, branch_stride: int, batch_size: int = 1
) -> None:
    """Raise ValueError on an unknown grouping, a group of fewer than two rollouts, or a count below 1.

    A `batch_size` above 1 is refused for `snapshot_branch`, whose branches all restore one engine's snapshot.
    """
    if grouping not in get_args(Grouping):
        raise ValueError(f"grouping must be one of {get_args(Grouping)}, got {grouping!r}")
    if group_size < 2 or min(branch_points, branch_stride, batch_size) < 1:
        raise ValueError(
            f"need group_size >= 2 and branch_points, branch_stride and batch_size >= 1, got {group_size}, "
            f"{branch_points}, {branch_stride} and {batch_size}"
        )
    if grouping == "snapshot_branch" and batch_size > 1:
        raise ValueError(
            f"batch_size {batch_size} batches root groups only: snapshot_branch restores one engine's snapshot"
        )


def resolve_branch_reseed(seed: int, spec_index: int, step_index: int, branch_index: int) -> int:
    """The engine reseed (an unsigned 32-bit int) of one branch, fixed by its four coordinates."""
    digest = hashlib.sha256(f"{seed}/{spec_index}/{step_index}/{branch_index}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _log_rollout(rollout: GroupRollout) -> None:
    reply = rollout.reply
    where = f"group={rollout.group_id} branch={rollout.branch_index} step={reply.step_index}"
    logger.info("LLM action %s reply=%r status=%s", where, reply.raw_text, reply.parsed.status)
    if reply.invalid_recorded:
        logger.info("ENV step %s charged an invalid reply, no game action", where)
    else:
        logger.info(
            "ENV step %s took action %d of %d legal", where, reply.parsed.action_id, len(reply.legal_action_ids)
        )
    trace = rollout.trace
    logger.info(
        "combat finished %s outcome=%s steps=%d end_hp=%d reward=%.4f",
        where,
        episode_outcome(trace),
        trace.steps,
        trace.end_hp,
        trace.reward,
    )


def _root_groups(
    env: SpireEnv,
    policy: LLMActionPolicy,
    specs: Sequence[CombatSeedSpec],
    group_size: int,
    batch_size: int,
    env_pool: SpireEnvPool | None,
) -> tuple[list[OfflineGRPOGroup], list[GroupRollout]]:
    """Play `group_size` combats from each spec's opening state, all specs' combats batched together."""
    grouped_specs = [spec for spec in specs for _ in range(group_size)]
    traces = run_combat_batch(env, policy, grouped_specs, batch_size=batch_size, env_pool=env_pool)
    groups, rollouts = [], []
    for spec_index, spec in enumerate(specs):
        group_id = f"{spec.seed}/root"
        spec_traces = traces[spec_index * group_size : (spec_index + 1) * group_size]
        spec_rollouts = [GroupRollout(group_id, index, 0, trace) for index, trace in enumerate(spec_traces)]
        for rollout in spec_rollouts:
            _log_rollout(rollout)
        groups.append(build_group(group_id, spec.seed, spec_rollouts))
        rollouts += spec_rollouts
    return groups, rollouts


def _branch_group(
    env: SpireEnv,
    policy: LLMActionPolicy,
    spec: CombatSeedSpec,
    observation: dict[str, Any],
    spine: Sequence[DecisionRecord],
    *,
    spec_index: int,
    group_size: int,
    seed: int,
) -> tuple[OfflineGRPOGroup, list[GroupRollout]]:
    step = len(spine)
    group_id = f"{spec.seed}/step{step}"
    env.snapshot(SNAPSHOT_SLOT)
    rollouts = []
    for branch_index in range(group_size):
        reseed = resolve_branch_reseed(seed, spec_index, step, branch_index)
        if env.restore(SNAPSHOT_SLOT, reseed=reseed) != observation:
            raise RuntimeError(f"group {group_id}: reseeding the snapshot changed the visible state")
        rollout = GroupRollout(
            group_id, branch_index, step, run_combat_to_end(env, policy, observation, decisions=spine)
        )
        _log_rollout(rollout)
        rollouts.append(rollout)
    if env.restore(SNAPSHOT_SLOT) != observation:
        raise RuntimeError(f"group {group_id}: restoring the snapshot did not bring back the branch point")
    return build_group(group_id, spec.seed, rollouts), rollouts


def _branch_groups(
    env: SpireEnv,
    policy: LLMActionPolicy,
    spec: CombatSeedSpec,
    *,
    spec_index: int,
    group_size: int,
    branch_points: int,
    branch_stride: int,
    seed: int,
) -> tuple[list[OfflineGRPOGroup], list[GroupRollout]]:
    """Play one spine combat, branching at up to `branch_points` multi-choice states `branch_stride` game steps apart.

    An invalid spine reply takes no game step, so the state it leaves is never branched again.
    """
    observation = env.reset(**asdict(spec))
    spine: list[DecisionRecord] = []
    groups: list[OfflineGRPOGroup] = []
    rollouts: list[GroupRollout] = []
    next_branch = game_steps = 0
    while True:
        if game_steps >= next_branch and len(env.legal_actions()) > 1:
            group, branch_rollouts = _branch_group(
                env, policy, spec, observation, spine, spec_index=spec_index, group_size=group_size, seed=seed
            )
            groups.append(group)
            rollouts += branch_rollouts
            if len(groups) == branch_points:
                break
            next_branch = game_steps + branch_stride
        record, (observation, _, done, _) = take_decision(env, policy, observation, step_index=len(spine))
        spine.append(record)
        game_steps += not record.invalid_recorded
        if done:
            break
    return groups, rollouts


def _summarize(
    grouping: Grouping, groups: Sequence[OfflineGRPOGroup], rollouts: Sequence[GroupRollout]
) -> RolloutBatchSummary:
    totals = summarize_traces([rollout.trace for rollout in rollouts])
    # A branch's shared spine prefix was decided once, not once per branch, so only each rollout's own replies count.
    statuses = [
        record.parsed.status for rollout in rollouts for record in rollout.trace.decisions[rollout.first_step :]
    ]
    degenerate = sum(group.is_degenerate for group in groups)
    return RolloutBatchSummary(
        grouping=grouping,
        total_groups=len(groups),
        non_degenerate_groups=len(groups) - degenerate,
        degenerate_groups=degenerate,
        total_episodes=len(rollouts),
        wins=totals["wins"],
        losses=totals["losses"],
        truncations=totals["truncations"],
        invalid_terminations=totals["invalid_terminations"],
        win_rate=totals["win_rate"],
        mean_reward=totals["mean_reward"],
        std_reward=totals["std_reward"],
        parse_success_rate=1.0 - statuses.count("parse_error") / len(statuses),
        illegal_action_rate=statuses.count("illegal_action_id") / len(statuses),
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def collect_grpo_rollouts(
    env: SpireEnv,
    policy: LLMActionPolicy,
    specs: Sequence[CombatSeedSpec],
    *,
    group_size: int = 4,
    grouping: Grouping = "root",
    branch_points: int = 3,
    branch_stride: int = 2,
    seed: int = 0,
    batch_size: int = 1,
    env_pool: SpireEnvPool | None = None,
    trajectories_out: Path | None = None,
    grpo_out: Path | None = None,
) -> tuple[list[OfflineGRPOGroup], RolloutBatchSummary]:
    """Collect `group_size` rollouts per grouped state of each spec and return the groups and a batch summary.

    `seed` fixes the snapshot branches' reseeds; `batch_size` and `env_pool` are `run_combat_batch`'s, for root groups.
    `grpo_out`
    takes one Halo row per group, every group checked by `to_halo_row` before anything is written;
    `trajectories_out` one line per grouped rollout.
    """
    validate_collection_settings(grouping, group_size, branch_points, branch_stride, batch_size)
    if not specs:
        raise ValueError("no combat spec to collect rollouts on")
    if grouping == "root":
        groups, rollouts = _root_groups(env, policy, specs, group_size, batch_size, env_pool)
    else:
        groups, rollouts = [], []
        for spec_index, spec in enumerate(specs):
            spec_groups, spec_rollouts = _branch_groups(
                env,
                policy,
                spec,
                spec_index=spec_index,
                group_size=group_size,
                branch_points=branch_points,
                branch_stride=branch_stride,
                seed=seed,
            )
            groups += spec_groups
            rollouts += spec_rollouts
    if not groups:
        raise RuntimeError("no combat offered a multi-choice decision to branch at, so no group was collected")
    rows = [group.to_halo_row() for group in groups]
    if grpo_out is not None:
        _write_jsonl(grpo_out, rows)
    if trajectories_out is not None:
        _write_jsonl(
            trajectories_out,
            [
                {
                    "group_id": rollout.group_id,
                    "branch_index": rollout.branch_index,
                    "first_step": rollout.first_step,
                    "trace": rollout.trace.to_dict(),
                }
                for rollout in rollouts
            ],
        )
    return groups, _summarize(grouping, groups, rollouts)
