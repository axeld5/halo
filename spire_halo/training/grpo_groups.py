"""Offline GRPO groups: the rollouts of one decision state and the `prompt`/`completions`/`rewards` row Halo reads.

A completion is a rollout's reply at the group's state, scored by the terminal reward its whole combat reached.
"""

import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from spire_halo.env.observation import HIDDEN_KEYS, find_hidden_keys
from spire_halo.policies.llm_policy import DecisionRecord
from spire_halo.policies.runner import EpisodeTrace

logger = logging.getLogger(__name__)

# A hidden key written as a key in a plain-text prompt (`rng_counters: ...`, `'move': ...`); a compact pile line such
# as `draw 5: ...` names no key.
_TEXT_HIDDEN_KEY = re.compile(rf"\b({'|'.join(sorted(HIDDEN_KEYS))})\b[\"']?\s*[:=]")


def _validate_message(message: Any, where: str, *, role: str | None = None) -> None:
    if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
        raise ValueError(f"{where} must be a {{'role', 'content'}} message, got {message!r}")
    if not isinstance(message["role"], str) or not isinstance(message["content"], str):
        raise ValueError(f"{where} needs a string role and content, got {message!r}")
    if role is not None and message["role"] != role:
        raise ValueError(f"{where} must have role {role!r}, got {message['role']!r}")


def _hidden_keys_in(content: str) -> list[str]:
    try:
        value = json.loads(content)
    except ValueError:
        return sorted({match.group(1) for match in _TEXT_HIDDEN_KEY.finditer(content)})
    return find_hidden_keys(value)


@dataclass(frozen=True)
class OfflineGRPOGroup:
    """One offline GRPO group: the prompt of one decision state and each rollout's reply and combat reward."""

    group_id: str
    seed: str
    step_index: int
    prompt: list[dict[str, str]]
    completions: list[list[dict[str, str]]]
    rewards: list[float]

    @property
    def is_degenerate(self) -> bool:
        """Whether every reward is exactly equal: Halo's `drop_degenerate_groups` drops such a group."""
        return len(set(self.rewards)) == 1

    def to_halo_row(self) -> dict[str, Any]:
        """Return the `prompt`, `completions`, `rewards` row Halo's offline GRPO reads, after checking it.

        Raises ValueError on an empty prompt or completion, fewer than two completions, a completion count
        that differs from the reward count, a non-finite reward, or a prompt carrying a hidden engine key.
        """
        if not self.prompt:
            raise ValueError(f"group {self.group_id}: the prompt holds no message")
        for index, message in enumerate(self.prompt):
            _validate_message(message, f"group {self.group_id}: prompt[{index}]")
            if not message["content"].strip():
                raise ValueError(f"group {self.group_id}: prompt[{index}] has empty content")
            if hidden := _hidden_keys_in(message["content"]):
                raise ValueError(f"group {self.group_id}: prompt[{index}] carries hidden keys {hidden}")
        if len(self.completions) < 2 or len(self.completions) != len(self.rewards):
            raise ValueError(
                f"group {self.group_id}: needs at least two completions and one reward each, got "
                f"{len(self.completions)} completions and {len(self.rewards)} rewards"
            )
        for index, completion in enumerate(self.completions):
            if len(completion) != 1:
                raise ValueError(f"group {self.group_id}: completions[{index}] must hold one assistant message")
            _validate_message(completion[0], f"group {self.group_id}: completions[{index}][0]", role="assistant")
        for index, reward in enumerate(self.rewards):
            if isinstance(reward, bool) or not isinstance(reward, int | float) or not math.isfinite(reward):
                raise ValueError(f"group {self.group_id}: rewards[{index}] must be a finite number, got {reward!r}")
        return {
            "prompt": [dict(message) for message in self.prompt],
            "completions": [[dict(message) for message in completion] for completion in self.completions],
            "rewards": [float(reward) for reward in self.rewards],
        }


@dataclass(frozen=True)
class GroupRollout:
    """One rollout of a group: its combat trace and where in it the rollout's own decisions start."""

    group_id: str
    branch_index: int
    # Index in `trace.decisions` of the rollout's own first decision; earlier ones are the spine's shared prefix.
    first_step: int
    trace: EpisodeTrace

    @property
    def reply(self) -> DecisionRecord:
        """The rollout's decision at the group's state."""
        return self.trace.decisions[self.first_step]


def _completion(raw_text: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": raw_text}]


def build_group(group_id: str, seed: str, rollouts: Sequence[GroupRollout]) -> OfflineGRPOGroup:
    """The group of `rollouts`, each scored by its combat's reward; raises RuntimeError when their prompts differ."""
    prompt = rollouts[0].reply.prompt
    if any(rollout.reply.prompt != prompt for rollout in rollouts):
        raise RuntimeError(
            f"group {group_id}: its rollouts saw different prompts at the grouped state, so their rewards are not "
            "comparable; the engine did not restore the state exactly"
        )
    group = OfflineGRPOGroup(
        group_id=group_id,
        seed=seed,
        step_index=rollouts[0].reply.step_index,
        prompt=[dict(message) for message in prompt],
        completions=[_completion(rollout.reply.raw_text) for rollout in rollouts],
        rewards=[rollout.trace.reward for rollout in rollouts],
    )
    logger.info("trajectory reward group=%s rewards=%s degenerate=%s", group_id, group.rewards, group.is_degenerate)
    return group
