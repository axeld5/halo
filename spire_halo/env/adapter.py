"""`SpireEnv`: single Slay the Spire 2 combats as a reset/step environment over the headless engine.

A policy sees only `serialize_observation`'s player-visible state and picks among the deduplicated legal actions;
the reward is `compute_combat_reward` under the env's `RewardConfig`, paid once, on the step that ends the combat.
"""

import copy
import operator
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Self

from spire_halo.env.engine import Sts2EngineClient
from spire_halo.env.localization import LocalizationCatalog
from spire_halo.env.observation import LegalAction, build_legal_actions, serialize_observation
from spire_halo.env.protocol import EngineError
from spire_halo.env.rewards import COMBAT_HP_REWARD_CONFIG, RewardBreakdown, RewardConfig, compute_combat_reward

# CombatSpec fields `reset()` sets from its own arguments; a `combat_spec` that repeats one is refused.
RESET_SPEC_KEYS = frozenset({"character", "ascension", "seed", "act", "encounter"})

StepResult = tuple[dict[str, Any], float, bool, dict[str, Any]]


@dataclass
class _Episode:
    spec: dict[str, Any]
    start_hp: int
    max_hp: int
    turns_taken: int
    raw_state: dict[str, Any] = field(default_factory=dict)
    frame: bytes = b""
    observation: dict[str, Any] = field(default_factory=dict)
    actions: list[LegalAction] = field(default_factory=list)
    steps: int = 0
    invalid_actions: int = 0
    done: bool = False
    victory: bool = False
    defeat: bool = False
    truncated: bool = False
    invalid_terminated: bool = False
    reward: RewardBreakdown | None = None


def seed_text(seed: int | str) -> str:
    """The engine seed of `seed`: an int becomes `SEED_<seed>`; raises ValueError on a bool or an empty string."""
    if isinstance(seed, bool) or not isinstance(seed, int | str) or seed == "":
        raise ValueError(f"seed must be an int or a non-empty string, got {seed!r}")
    return f"SEED_{seed}" if isinstance(seed, int) else seed


def _current_hp(raw_state: Mapping[str, Any]) -> int:
    return raw_state["player"]["hp"] if raw_state.get("in_combat") else raw_state["run"]["hp"]


def checked_action_id(action: int, count: int) -> int:
    """`action` as an index into `count` legal actions; raises ValueError on a bool, a non-int or an id out of range."""
    if isinstance(action, bool):
        raise ValueError(f"action must be an int id in 0..{count - 1}, got {action!r}")
    try:
        index = operator.index(action)
    except TypeError as error:
        raise ValueError(f"action must be an int id in 0..{count - 1}, got {action!r}") from error
    if not 0 <= index < count:
        raise ValueError(
            f"action {index} is outside the {count} legal actions 0..{count - 1}; "
            "charge a bad model output with record_invalid_action()"
        )
    return index


class SpireEnv:
    """One combat at a time on one engine process: `reset` starts it, `step` takes a legal action id.

    An id outside the legal list raises ValueError and changes nothing; a malformed model output is charged through
    `record_invalid_action`, never replaced by a game action. `end_hp` is the HP the run keeps, after end-of-combat
    heals such as Burning Blood. `loop_cut` cuts an infinite same-turn loop and `obs_format` picks the binary frames'
    observation format (both `Sts2EngineClient.reset_combat`'s).
    """

    def __init__(
        self,
        *,
        client: Sts2EngineClient | None = None,
        catalog: LocalizationCatalog | None = None,
        max_steps: int = 150,
        max_turns: int = 50,
        max_invalid_actions: int = 3,
        reward_config: RewardConfig = COMBAT_HP_REWARD_CONFIG,
        loop_cut: bool = True,
        obs_format: int | None = None,
    ) -> None:
        limits = {"max_steps": max_steps, "max_turns": max_turns, "max_invalid_actions": max_invalid_actions}
        if too_low := {name: value for name, value in limits.items() if value < 1}:
            raise ValueError(f"every limit must be at least 1, got {too_low}")
        self.max_steps = max_steps
        self.max_turns = max_turns
        self.max_invalid_actions = max_invalid_actions
        self.reward_config = reward_config
        self.loop_cut = loop_cut
        self.obs_format = obs_format
        self._catalog = LocalizationCatalog.from_game_dir() if catalog is None else catalog
        self._owns_client = client is None
        self._client = Sts2EngineClient() if client is None else client
        self._episode: _Episode | None = None
        self._snapshots: dict[int, _Episode] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def open_sibling(self) -> "SpireEnv":
        """A new env on its own engine process, started as this env's was, with its limits, reward, loop cut, frame
        format and text tables; closing the sibling closes that process."""
        sibling = SpireEnv(
            client=self._client.open_sibling(),
            catalog=self._catalog,
            max_steps=self.max_steps,
            max_turns=self.max_turns,
            max_invalid_actions=self.max_invalid_actions,
            reward_config=self.reward_config,
            loop_cut=self.loop_cut,
            obs_format=self.obs_format,
        )
        sibling._owns_client = True
        return sibling

    @property
    def observation(self) -> dict[str, Any]:
        """A copy of the current observation; raises RuntimeError before the first `reset`."""
        return copy.deepcopy(self._require_episode().observation)

    @property
    def last_frame(self) -> bytes:
        """The engine's binary observation frame of the current position; raises RuntimeError before `reset`."""
        return self._require_episode().frame

    def reset(
        self,
        seed: int | str,
        *,
        character: str = "IRONCLAD",
        ascension: int = 0,
        act: int = 0,
        encounter: str = "weak",
        combat_spec: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start a combat and return its first observation; an int seed becomes `SEED_<seed>`.

        `combat_spec` adds CombatSpec fields (`deck`, `relics`, `potions`, `hp`, ...). Raises ValueError when it repeats
        one this method sets, and EngineError when the engine does not open a combat. Drops every stored snapshot;
        a failed reset leaves no combat running.
        """
        extra = dict(combat_spec or {})
        if repeated := sorted(key for key in extra if key.lower() in RESET_SPEC_KEYS):
            raise ValueError(f"combat_spec repeats {repeated}; pass them as reset() arguments instead")
        spec = {
            "character": character,
            "ascension": operator.index(ascension),
            "seed": seed_text(seed),
            "act": operator.index(act),
            "encounter": encounter,
            **extra,
        }
        self._episode = None
        if self._snapshots:
            self._snapshots.clear()
            self._client.drop()
        frame = self._client.reset_combat(spec, labels=False, loop_cut=self.loop_cut, obs_format=self.obs_format)
        raw_state = self._client.state()
        if not raw_state.get("in_combat") or raw_state.get("over"):
            raise EngineError(f"the engine opened no combat for {spec}: decision {raw_state.get('decision')!r}")
        player = raw_state["player"]
        episode = _Episode(
            spec=spec, start_hp=player["hp"], max_hp=player["max_hp"], turns_taken=raw_state["player_turn"]
        )
        self._observe(episode, raw_state, frame)
        self._episode = episode
        return copy.deepcopy(episode.observation)

    def legal_actions(self) -> list[dict[str, Any]]:
        """The current distinct legal actions as `LegalAction` dicts; empty once the combat is over."""
        episode = self._require_episode()
        return [] if episode.done else [asdict(action) for action in episode.actions]

    def step(self, action: int) -> StepResult:
        """Take legal action `action`; returns (observation, reward, done, info), reward non-zero only when done.

        Raises ValueError, leaving the episode untouched, on an id not an int in 0..M-1; RuntimeError once finished.
        An engine error mid-step leaves no combat running.
        """
        episode = self._require_live_episode()
        legal = episode.actions[checked_action_id(action, len(episode.actions))]
        # Until the new position is observed the engine has moved, so a stale action list must not stay steppable.
        self._episode = None
        frame = self._client.step(legal.engine_action_id)
        raw_state = self._client.state()
        self._observe(episode, raw_state, frame)
        self._episode = episode
        episode.steps += 1
        if raw_state.get("in_combat"):
            episode.turns_taken = raw_state["player_turn"]
        if raw_state.get("over") or not raw_state.get("in_combat"):
            won = bool(raw_state.get("won"))
            self._finish(episode, victory=won, defeat=not won)
        elif episode.steps >= self.max_steps or episode.turns_taken > self.max_turns:
            self._finish(episode, truncated=True)
        return self._result(episode)

    def record_invalid_action(self, reason: str = "invalid_action") -> StepResult:
        """Charge one invalid model output without taking a game action; returns what `step` returns.

        The episode ends as a defeat (`invalid_terminated`) at `max_invalid_actions`; raises RuntimeError once finished.
        """
        episode = self._require_live_episode()
        episode.invalid_actions += 1
        if episode.invalid_actions >= self.max_invalid_actions:
            self._finish(episode, defeat=True, invalid_terminated=True)
        observation, reward, done, info = self._result(episode)
        return observation, reward, done, info | {"invalid_action_reason": reason}

    def snapshot(self, slot: int = 0) -> int:
        """Store the engine position and the episode's counters in `slot`, overwriting it; returns the slot.

        Raises RuntimeError on a finished combat, whose position offers no decision to branch from.
        """
        episode = self._require_live_episode()
        slot = operator.index(slot)
        self._client.snapshot(slot)
        self._snapshots[slot] = copy.deepcopy(episode)
        return slot

    def restore(self, snapshot: int = 0, *, reseed: int | None = None) -> dict[str, Any]:
        """Return to a stored slot (which stays stored) and return its observation; `reseed` redraws the hidden future.

        Raises ValueError when this env stored nothing in the slot since its last `reset`; a failed restore leaves no
        combat running.
        """
        if snapshot not in self._snapshots:
            raise ValueError(f"no snapshot in slot {snapshot}; store one with snapshot({snapshot}) first")
        self._episode = None
        frame = self._client.restore(snapshot, reseed=reseed)
        episode = copy.deepcopy(self._snapshots[snapshot])
        self._observe(episode, self._client.state(), frame)
        self._episode = episode
        return copy.deepcopy(episode.observation)

    def close(self) -> None:
        """Close the engine process if this env started it; a client passed in stays open."""
        if self._owns_client:
            self._client.close()

    def _require_episode(self) -> _Episode:
        if self._episode is None:
            raise RuntimeError("no combat is running; call reset() first")
        return self._episode

    def _require_live_episode(self) -> _Episode:
        episode = self._require_episode()
        if episode.done:
            raise RuntimeError("the combat is over; call reset() or restore() to continue")
        return episode

    def _observe(self, episode: _Episode, raw_state: dict[str, Any], frame: bytes) -> None:
        if raw_state.get("in_combat") and not raw_state.get("over") and not raw_state.get("choices"):
            raise EngineError(
                f"the engine offers no action in a running combat (decision {raw_state.get('decision')!r})"
            )
        character = episode.spec["character"]
        episode.raw_state, episode.frame = raw_state, frame
        episode.observation = serialize_observation(raw_state, self._catalog, character=character)
        episode.actions = build_legal_actions(raw_state, self._catalog)

    def _finish(
        self,
        episode: _Episode,
        *,
        victory: bool = False,
        defeat: bool = False,
        truncated: bool = False,
        invalid_terminated: bool = False,
    ) -> None:
        episode.reward = compute_combat_reward(
            victory=victory,
            defeat=defeat,
            start_hp=episode.start_hp,
            end_hp=_current_hp(episode.raw_state),
            max_hp=episode.max_hp,
            turns_taken=episode.turns_taken,
            invalid_actions=episode.invalid_actions,
            truncated=truncated,
            invalid_terminated=invalid_terminated,
            config=self.reward_config,
        )
        episode.done = True
        episode.victory = episode.reward.victory
        episode.defeat = episode.reward.defeat
        episode.truncated = truncated
        episode.invalid_terminated = invalid_terminated

    def _result(self, episode: _Episode) -> StepResult:
        counters = ("victory", "defeat", "truncated", "invalid_terminated", "steps", "turns_taken", "invalid_actions")
        info: dict[str, Any] = {
            key: episode.spec[key] for key in ("seed", "character", "ascension", "act", "encounter")
        }
        info |= {key: getattr(episode, key) for key in (*counters, "start_hp", "max_hp")}
        info["end_hp"] = _current_hp(episode.raw_state)
        reward = 0.0
        if episode.reward is not None:
            reward = episode.reward.total
            info["reward_breakdown"] = asdict(episode.reward)
        return copy.deepcopy(episode.observation), reward, episode.done, info
