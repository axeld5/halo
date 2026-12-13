"""`SpireRunEnv`: full Slay the Spire 2 runs, from Neow to the last boss or to the end of an act, as a reset/step env.

A policy sees `build_run_observation`'s player-visible state and picks among `build_run_legal_actions`; under
`auto_single` the engine takes every one-candidate decision itself. `compute_run_reward` is paid once, when the run ends.
"""

import copy
import operator
from dataclasses import asdict, dataclass, field
from typing import Any, Self

from spire_halo.env.adapter import StepResult, checked_action_id, seed_text
from spire_halo.env.engine import Sts2EngineClient
from spire_halo.env.localization import LocalizationCatalog
from spire_halo.env.observation import LegalAction
from spire_halo.env.protocol import FrameHeader, parse_frame_header
from spire_halo.env.run_observation import build_run_legal_actions, build_run_observation, extract_visible_map_rooms

ACT_CLEAR_REWARD = 1.0
RUN_WIN_BONUS = 2.0
FLOOR_SCALE = 50.0


def compute_run_reward(
    *, acts_cleared: int, won: bool, target_reached: bool, floor: int, hp: int, max_hp: int
) -> float:
    """`ACT_CLEAR_REWARD` per act cleared, `RUN_WIN_BONUS` for a won run and the HP fraction kept, when the run is won
    or reaches its target act; otherwise (defeat, truncation, invalid replies) the floor progress `floor / FLOOR_SCALE`."""
    if won or target_reached:
        return ACT_CLEAR_REWARD * acts_cleared + RUN_WIN_BONUS * won + max(0, hp) / max(1, max_hp)
    return floor / FLOOR_SCALE


@dataclass
class _Run:
    spec: dict[str, Any]
    stop_after_act: int | None
    header: FrameHeader | None = None
    raw_state: dict[str, Any] = field(default_factory=dict)
    frame: bytes = b""
    observation: dict[str, Any] = field(default_factory=dict)
    actions: list[LegalAction] = field(default_factory=list)
    map_rooms: dict[tuple[int, int], str] = field(default_factory=dict)
    map_act: int | None = None
    steps: int = 0
    invalid_actions: int = 0
    invalid_streak: int = 0
    done: bool = False
    won: bool = False
    target_reached: bool = False
    truncated: bool = False
    invalid_terminated: bool = False
    stuck: bool = False


class SpireRunEnv:
    """One run at a time on one engine process: `reset` starts it at Neow, `step` takes a legal action id.

    `stop_after_act` (0-based; 0 is Act 1) ends a run as an act clear once it enters a later act. A position with no
    action that is not game over ends the run as `stuck`. An id outside the legal list raises ValueError and changes
    nothing; a bad model output is charged through `record_invalid_action`, never replaced by a game action, and
    `max_invalid_actions` bad outputs in a row at one decision end the run.
    """

    def __init__(
        self,
        *,
        client: Sts2EngineClient | None = None,
        catalog: LocalizationCatalog | None = None,
        obs_format: int | None = None,
        auto_single: bool = True,
        loop_cut: bool = True,
        max_steps: int = 5000,
        max_invalid_actions: int = 3,
    ) -> None:
        if max_steps < 1 or max_invalid_actions < 1:
            raise ValueError(f"max_steps and max_invalid_actions must be >= 1, got {max_steps}, {max_invalid_actions}")
        self.obs_format, self.auto_single, self.loop_cut = obs_format, auto_single, loop_cut
        self.max_steps, self.max_invalid_actions = max_steps, max_invalid_actions
        self._catalog = LocalizationCatalog.from_game_dir() if catalog is None else catalog
        self._owns_client = client is None
        self._client = Sts2EngineClient() if client is None else client
        self._run: _Run | None = None
        self._snapshots: dict[int, _Run] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def open_sibling(self) -> "SpireRunEnv":
        """A new env on its own engine process, started as this env's was, with its settings and text tables."""
        sibling = SpireRunEnv(
            client=self._client.open_sibling(),
            catalog=self._catalog,
            obs_format=self.obs_format,
            auto_single=self.auto_single,
            loop_cut=self.loop_cut,
            max_steps=self.max_steps,
            max_invalid_actions=self.max_invalid_actions,
        )
        sibling._owns_client = True
        return sibling

    @property
    def observation(self) -> dict[str, Any]:
        """A copy of the current observation; raises RuntimeError before the first `reset`."""
        return copy.deepcopy(self._require_run().observation)

    @property
    def last_frame(self) -> bytes:
        """The engine's binary observation frame of the current position; raises RuntimeError before `reset`."""
        return self._require_run().frame

    def reset(
        self, seed: int | str, *, character: str = "IRONCLAD", ascension: int = 10, stop_after_act: int | None = None
    ) -> dict[str, Any]:
        """Start a run and return its first observation; an int seed becomes `SEED_<seed>`.

        Raises ValueError on a negative `stop_after_act`; a failed reset leaves no run going.
        """
        if stop_after_act is not None and operator.index(stop_after_act) < 0:
            raise ValueError(f"stop_after_act must be a 0-based act index, got {stop_after_act}")
        spec = {"character": character, "ascension": operator.index(ascension), "seed": seed_text(seed)}
        run = _Run(spec=spec, stop_after_act=stop_after_act)
        self._run = None
        if self._snapshots:
            self.drop_snapshots()
        frame = self._client.reset_run(
            character,
            spec["ascension"],
            spec["seed"],
            labels=False,
            snapshots=True,
            loop_cut=self.loop_cut,
            obs_format=self.obs_format,
            route_summary=True,
            auto_single=self.auto_single,
        )
        self._observe(run, frame)
        self._run = run
        return copy.deepcopy(run.observation)

    def legal_actions(self) -> list[dict[str, Any]]:
        """The current distinct legal actions as `LegalAction` dicts; empty once the run is over."""
        run = self._require_run()
        return [] if run.done else [asdict(action) for action in run.actions]

    def step(self, action: int) -> StepResult:
        """Take legal action `action`; returns (observation, reward, done, info), reward non-zero only when done.

        Raises ValueError, leaving the run untouched, on an id not an int in 0..M-1; RuntimeError once finished. An
        engine error mid-step leaves no run going.
        """
        run = self._require_live_run()
        legal = run.actions[checked_action_id(action, len(run.actions))]
        # Until the new position is observed the engine has moved, so a stale action list must not stay steppable.
        self._run = None
        frame = self._client.step(legal.engine_action_id, auto_single=self.auto_single)
        run.steps, run.invalid_streak = run.steps + 1, 0
        self._observe(run, frame)
        self._run = run
        if not run.done and run.steps >= self.max_steps:
            run.done = run.truncated = True
        return self._result(run)

    def record_invalid_action(self, reason: str = "invalid_action") -> StepResult:
        """Charge one invalid model output without taking a game action; the run ends at `max_invalid_actions` in a row
        at one decision, as a run of several hundred decisions would end on rare slips if they added up."""
        run = self._require_live_run()
        run.invalid_actions, run.invalid_streak = run.invalid_actions + 1, run.invalid_streak + 1
        if run.invalid_streak >= self.max_invalid_actions:
            run.done = run.invalid_terminated = True
        observation, reward, done, info = self._result(run)
        return observation, reward, done, info | {"invalid_action_reason": reason}

    def snapshot(self, slot: int = 0) -> dict[str, Any]:
        """Store the current run position in `slot` on the engine without changing it."""
        run = self._require_run()
        slot = operator.index(slot)
        result = self._client.snapshot(slot)
        # Keep the host prefix only. The restored frame supplies the current
        # observation, including any effects of a reseed or first action.
        self._snapshots[slot] = _Run(
            spec=dict(run.spec),
            stop_after_act=run.stop_after_act,
            map_rooms=dict(run.map_rooms),
            map_act=run.map_act,
            steps=run.steps,
            invalid_actions=run.invalid_actions,
            invalid_streak=run.invalid_streak,
            done=run.done,
            truncated=run.truncated,
            invalid_terminated=run.invalid_terminated,
        )
        return result

    def restore(
        self,
        slot: int = 0,
        *,
        reseed: int | None = None,
        first: int | None = None,
        branch: int | None = None,
    ) -> dict[str, Any]:
        """Restore `slot` (with optional `reseed`/`branch`/`first`) and return its fresh observation."""
        slot = operator.index(slot)
        if slot not in self._snapshots:
            raise ValueError(f"no snapshot in slot {slot}")
        run = copy.deepcopy(self._snapshots[slot])
        if first is not None:
            if run.done:
                raise RuntimeError("cannot step a terminal snapshot")
            run.steps += 1
            run.invalid_streak = 0
        self._run = None
        frame = self._client.restore(slot, reseed=reseed, first=first, branch=branch, auto_single=self.auto_single)
        self._observe(run, frame)
        if not run.done and run.steps >= self.max_steps:
            run.truncated = True
        if run.truncated or run.invalid_terminated:
            run.done = True
            run.observation["actions"] = []
        self._run = run
        return copy.deepcopy(run.observation)

    def drop_snapshots(self, slot: int | None = None) -> dict[str, Any]:
        """Free `slot`, or every snapshot slot when `slot` is None."""
        result = self._client.drop(slot)
        if slot is None:
            self._snapshots.clear()
        else:
            self._snapshots.pop(operator.index(slot), None)
        return result

    def close(self) -> None:
        """Close the engine process if this env started it; a client passed in stays open."""
        if self._owns_client:
            self._client.close()

    def _require_run(self) -> _Run:
        if self._run is None:
            raise RuntimeError("no run is going; call reset() first")
        return self._run

    def _require_live_run(self) -> _Run:
        run = self._require_run()
        if run.done:
            raise RuntimeError("the run is over; call reset() to start another")
        return run

    def _observe(self, run: _Run, frame: bytes) -> None:
        raw_state, header = self._client.state(), parse_frame_header(frame)
        run.raw_state, run.frame, run.header = raw_state, frame, header
        run.won = bool(raw_state.get("over") and raw_state.get("won"))
        run.target_reached = run.stop_after_act is not None and header.act > run.stop_after_act
        run.done = bool(raw_state.get("over")) or run.target_reached
        coords = {(choice[1], choice[2]) for choice in raw_state.get("choices") or () if choice[0] == "map"}
        if coords and not run.done and (header.act != run.map_act or not coords <= run.map_rooms.keys()):
            # Read at a map decision, so the act's own map is drawn; the runinfo act room lists stay unread.
            run.map_rooms, run.map_act = extract_visible_map_rooms(self._client.run_info()), header.act
        run.actions = [] if run.done else build_run_legal_actions(raw_state, self._catalog, run.map_rooms)
        run.stuck = not run.done and not run.actions
        run.done = run.done or run.stuck
        observation = build_run_observation(
            raw_state, catalog=self._catalog, spec=run.spec, header=header, map_rooms=run.map_rooms
        )
        run.observation = observation

    def _result(self, run: _Run) -> StepResult:
        if run.done:
            run.observation["actions"] = []
        header, observation = run.header, run.observation
        acts_cleared = header.act + int(run.won)
        victory = run.won or run.target_reached
        info: dict[str, Any] = {**run.spec, "stop_after_act": run.stop_after_act, "act": header.act + 1}
        info |= {"floor": header.floor, "hp": observation["hp"], "max_hp": observation["max_hp"]}
        info |= {"gold": observation["gold"], "steps": run.steps, "invalid_actions": run.invalid_actions}
        info |= {"acts_cleared": acts_cleared, "act_cleared": run.target_reached, "run_won": run.won}
        info |= {"victory": victory, "defeat": run.done and not victory, "truncated": run.truncated}
        info |= {"invalid_terminated": run.invalid_terminated, "stuck": run.stuck}
        reward = 0.0
        if run.done:
            reward = compute_run_reward(
                acts_cleared=acts_cleared,
                won=run.won,
                target_reached=run.target_reached,
                floor=header.floor,
                hp=observation["hp"],
                max_hp=observation["max_hp"],
            )
        return copy.deepcopy(observation), reward, run.done, info
