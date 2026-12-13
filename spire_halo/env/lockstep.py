"""Lockstep play: episodes of `SpireEnv` or `SpireRunEnv` on a `SpireEnvPool`, one decision round for every live episode,
then every env steps at once; a finished slot takes the next pending reset.
"""

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from spire_halo.env.adapter import StepResult
from spire_halo.env.pool import PooledEnv, SpireEnvPool


@dataclass(frozen=True)
class Move:
    """One live episode's decision: a legal `action_id` to step, or None to charge `invalid_reason` through
    `record_invalid_action`; `record` is appended to the episode's `records`."""

    action_id: int | None
    invalid_reason: str = "invalid_action"
    record: Any = None


@dataclass
class LiveEpisode:
    """An episode in play: its index in the resets, its env, the reset's arguments, the current observation and one
    record per decision taken."""

    index: int
    env: Any
    reset_kwargs: Mapping[str, Any]
    observation: dict[str, Any]
    records: list[Any] = field(default_factory=list)


# Called with the live episodes of a round; returns one Move per episode, in order.
Decide = Callable[[Sequence[LiveEpisode]], Sequence[Move]]
# Called with a finished episode, its final reward and its info.
Finish = Callable[[LiveEpisode, float, dict[str, Any]], None]


def _apply(env: Any, move: Move) -> StepResult:
    if move.action_id is None:
        return env.record_invalid_action(reason=move.invalid_reason)
    return env.step(move.action_id)


def play_lockstep(
    env: PooledEnv,
    resets: Sequence[Mapping[str, Any]],
    decide: Decide,
    on_finish: Finish,
    *,
    batch_size: int = 1,
) -> None:
    """Play one episode per `env.reset(**kwargs)` of `resets` on a pool of `min(batch_size, len(resets))` envs opened
    on `env`, `decide`-ing once per round for every live episode; `on_finish` sees each as it ends, in finishing order.

    Raises ValueError on no reset, a batch size below 1, or a `decide` returning other than one Move per episode.
    """
    if not resets or batch_size < 1:
        raise ValueError(f"need a reset and a batch size >= 1, got {len(resets)} resets and {batch_size}")
    pending = deque(enumerate(resets))
    with SpireEnvPool(env, min(batch_size, len(resets))) as pool:

        def start(free: Sequence[Any]) -> list[LiveEpisode]:
            starts = [(slot_env, *pending.popleft()) for slot_env in free[: len(pending)]]
            if not starts:
                return []
            return pool.map(
                lambda slot_env, index, kwargs: LiveEpisode(index, slot_env, kwargs, slot_env.reset(**kwargs)),
                *zip(*starts, strict=True),
            )

        live = start(pool.envs)
        while live:
            moves = list(decide(live))
            if len(moves) != len(live):
                raise ValueError(f"decide returned {len(moves)} moves for {len(live)} live episodes")
            results = pool.map(_apply, [episode.env for episode in live], moves)
            running, freed = [], []
            for episode, move, (observation, reward, done, info) in zip(live, moves, results, strict=True):
                episode.records.append(move.record)
                episode.observation = observation
                if done:
                    on_finish(episode, reward, info)
                    freed.append(episode.env)
                else:
                    running.append(episode)
            live = running + start(freed)
