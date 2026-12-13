"""Combat runners: play combats to their end with a policy, one env at a time or a `SpireEnvPool` in lockstep.

A valid reply is stepped; an invalid one is charged with `record_invalid_action(reason=status)` and no game
action is taken in its place. A random policy's record carries no prompt and its pick as the reply text.
"""

import contextlib
import statistics
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from spire_halo.env.adapter import SpireEnv, StepResult
from spire_halo.env.pool import SpireEnvPool
from spire_halo.evaluation.seeds import CombatSeedSpec
from spire_halo.policies.backends import GenerationResult
from spire_halo.policies.llm_policy import DecisionRecord, LLMActionPolicy
from spire_halo.policies.parsing import ParsedAction
from spire_halo.policies.random_policy import RandomLegalPolicy

Policy = LLMActionPolicy | RandomLegalPolicy


@dataclass(frozen=True)
class EpisodeTrace:
    """One combat: its spec, outcome, reward and every decision; the token totals are None if any count is."""

    seed: str
    character: str
    ascension: int
    act: int
    encounter: str
    victory: bool
    defeat: bool
    truncated: bool
    invalid_terminated: bool
    reward: float
    reward_breakdown: dict[str, Any]
    turns_taken: int
    steps: int
    start_hp: int
    end_hp: int
    max_hp: int
    invalid_actions: int
    parse_errors: int
    illegal_action_ids: int
    mean_latency_s: float
    total_prompt_tokens: int | None
    total_completion_tokens: int | None
    decisions: tuple[DecisionRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the trace as JSON-serializable dicts and lists."""
        return asdict(self)


@dataclass
class _Combat:
    spec_index: int
    observation: dict[str, Any]
    decisions: list[DecisionRecord] = field(default_factory=list)


def _random_decision(
    policy: RandomLegalPolicy, observation: Mapping[str, Any], legal_actions: Sequence[Mapping[str, Any]], step: int
) -> DecisionRecord:
    action = policy.select_action(observation, legal_actions)
    text = str(action)
    return DecisionRecord(
        step_index=step,
        prompt=[],
        raw_text=text,
        parsed=ParsedAction(action_id=action, status="valid", raw_text=text, parsed_value=action, error=None),
        generation=GenerationResult(text=text),
        legal_action_ids=tuple(legal["id"] for legal in legal_actions),
        invalid_recorded=False,
    )


def decide_records(
    policy: Policy,
    observations: Sequence[Mapping[str, Any]],
    legal_actions_batch: Sequence[Sequence[Mapping[str, Any]]],
    step_indices: Sequence[int],
) -> list[DecisionRecord]:
    """One `DecisionRecord` per observation: an LLM policy's `decide_batch`, or a random policy's pick as a valid reply."""
    if isinstance(policy, RandomLegalPolicy):
        return [
            _random_decision(policy, observation, legal_actions, step)
            for observation, legal_actions, step in zip(observations, legal_actions_batch, step_indices, strict=True)
        ]
    return policy.decide_batch(observations, legal_actions_batch, step_indices=step_indices)


def _apply(env: SpireEnv, record: DecisionRecord) -> StepResult:
    if record.invalid_recorded:
        return env.record_invalid_action(reason=record.parsed.status)
    return env.step(record.parsed.action_id)


def _token_total(counts: Sequence[int | None]) -> int | None:
    return None if any(count is None for count in counts) else sum(counts)


def _episode_trace(decisions: Sequence[DecisionRecord], reward: float, info: Mapping[str, Any]) -> EpisodeTrace:
    statuses = [record.parsed.status for record in decisions]
    return EpisodeTrace(
        seed=info["seed"],
        character=info["character"],
        ascension=info["ascension"],
        act=info["act"],
        encounter=info["encounter"],
        victory=info["victory"],
        defeat=info["defeat"],
        truncated=info["truncated"],
        invalid_terminated=info["invalid_terminated"],
        reward=reward,
        reward_breakdown=info["reward_breakdown"],
        turns_taken=info["turns_taken"],
        steps=info["steps"],
        start_hp=info["start_hp"],
        end_hp=info["end_hp"],
        max_hp=info["max_hp"],
        invalid_actions=info["invalid_actions"],
        parse_errors=statuses.count("parse_error"),
        illegal_action_ids=statuses.count("illegal_action_id"),
        mean_latency_s=statistics.fmean(record.generation.latency_s for record in decisions),
        total_prompt_tokens=_token_total([record.generation.prompt_tokens for record in decisions]),
        total_completion_tokens=_token_total([record.generation.completion_tokens for record in decisions]),
        decisions=tuple(decisions),
    )


def take_decision(
    env: SpireEnv, policy: Policy, observation: Mapping[str, Any], *, step_index: int
) -> tuple[DecisionRecord, StepResult]:
    """Decide once on the running combat and apply it: a valid id is stepped, an invalid reply charged."""
    record = decide_records(policy, [observation], [env.legal_actions()], [step_index])[0]
    return record, _apply(env, record)


def run_combat_to_end(
    env: SpireEnv, policy: Policy, observation: Mapping[str, Any], *, decisions: Sequence[DecisionRecord] = ()
) -> EpisodeTrace:
    """Play the running combat from `observation` to its end; `decisions` are those already taken in it.

    The trace holds `decisions` then the new ones, numbered on from them. Raises ValueError on a finished combat.
    """
    taken = list(decisions)
    done = False
    while not done:
        record, (observation, reward, done, info) = take_decision(env, policy, observation, step_index=len(taken))
        taken.append(record)
    return _episode_trace(taken, reward, info)


def run_combat_episode(
    env: SpireEnv,
    policy: Policy,
    *,
    seed: int | str,
    character: str = "IRONCLAD",
    ascension: int = 0,
    act: int = 0,
    encounter: str = "weak",
    combat_spec: Mapping[str, Any] | None = None,
) -> EpisodeTrace:
    """Start one combat and play it to its end with `run_combat_to_end`."""
    observation = env.reset(
        seed, character=character, ascension=ascension, act=act, encounter=encounter, combat_spec=combat_spec
    )
    return run_combat_to_end(env, policy, observation)


def _start_slots(
    pool: SpireEnvPool,
    slots: Sequence[int],
    pending: Iterator[tuple[int, CombatSeedSpec]],
    running: dict[int, _Combat],
) -> None:
    """Give each freed slot, in slot order, the next pending spec and reset those envs concurrently."""
    starts = [(slot, *item) for slot in slots if (item := next(pending, None)) is not None]
    slots, spec_indices, specs = zip(*starts, strict=True) if starts else ((), (), ())
    observations = pool.map(lambda slot, spec: pool.envs[slot].reset(**asdict(spec)), slots, specs)
    for slot, spec_index, observation in zip(slots, spec_indices, observations, strict=True):
        running[slot] = _Combat(spec_index, observation)


def run_combat_batch(
    env: SpireEnv,
    policy: Policy,
    specs: Sequence[CombatSeedSpec],
    *,
    batch_size: int = 1,
    on_trace: Callable[[EpisodeTrace], None] | None = None,
    env_pool: SpireEnvPool | None = None,
) -> list[EpisodeTrace]:
    """Play one combat per spec and return the traces in `specs` order; `on_trace` sees each trace as its combat ends.

    Above `batch_size` 1, that many combats run in lockstep, one env each of `env_pool` (opened on `env`), else of a
    pool opened for the call and closed on return or error: one `decide_batch` per round, then every env steps at
    once; a freed slot takes the next spec. A policy replying from its prompt alone plays the same combats at any batch
    size; a seeded sampler's draws interleave across slots. Raises ValueError on a pool not opened on `env` or
    smaller than the batch.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    traces: list[EpisodeTrace | None] = [None] * len(specs)
    finish = on_trace or (lambda trace: None)
    if batch_size == 1:
        for index, spec in enumerate(specs):
            traces[index] = run_combat_episode(env, policy, **asdict(spec))
            finish(traces[index])
        return traces
    width = min(batch_size, len(specs))
    if env_pool is not None and (env_pool.base_env is not env or len(env_pool) < width):
        raise ValueError(f"env_pool must be opened on env with at least {width} envs, got {len(env_pool)}")
    pending = iter(enumerate(specs))
    running: dict[int, _Combat] = {}
    with contextlib.ExitStack() as stack:
        pool = env_pool if env_pool is not None else stack.enter_context(SpireEnvPool(env, width))
        _start_slots(pool, range(width), pending, running)
        while running:
            slots = sorted(running)
            records = decide_records(
                policy,
                [running[slot].observation for slot in slots],
                [pool.envs[slot].legal_actions() for slot in slots],
                [len(running[slot].decisions) for slot in slots],
            )
            results = pool.map(lambda slot, record: _apply(pool.envs[slot], record), slots, records)
            freed = []
            for slot, record, (observation, reward, done, info) in zip(slots, records, results, strict=True):
                combat = running[slot]
                combat.observation = observation
                combat.decisions.append(record)
                if done:
                    traces[combat.spec_index] = _episode_trace(combat.decisions, reward, info)
                    finish(traces[combat.spec_index])
                    del running[slot]
                    freed.append(slot)
            _start_slots(pool, freed, pending, running)
    return traces
