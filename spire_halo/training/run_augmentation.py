"""StS2 run data multiplication: reseeded Turn-1 combat replays and runner-up pivots, replayed from snapshots after a
canonical run that only stores them, plus distinct action orders of pivotal decisions and macro-row upsampling."""

import argparse
import copy
import hashlib
import math
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from random import Random
from typing import Any, Literal, Protocol

from spire_halo.policies.expert_teacher import TeacherDistribution
from spire_halo.training.distill_dataset import shuffle_observation_actions

COMBAT_SLOTS = range(0, 500)
PIVOT_SLOTS = range(500, 1000)

Row = Mapping[str, Any]
ReplayKind = Literal["shuf", "piv"]
ScoreFn = Callable[[bytes, Sequence[Row]], TeacherDistribution]
DecisionSink = Callable[..., Row | None]


@dataclass(frozen=True)
class AugmentationConfig:
    """How far a kept run's data multiplies; `__post_init__` raises ValueError on a mistyped or out-of-range value."""

    combat_shuffles: int = field(default=0, metadata={"min": 0, "help": "reseeded Turn-1 replays of each combat"})
    pivot_branches: int = field(default=0, metadata={"min": 0, "help": "runner-up branches recorded per combat"})
    pivot_min_second_prob: float = field(default=0.15, metadata={"min": 0, "help": "runner-up prob a pivot needs"})
    max_combat_steps: int = field(default=250, metadata={"min": 1, "help": "steps before a replayed combat is cut"})
    pivotal_permutations: int = field(default=1, metadata={"min": 1, "help": "action orders per pivotal decision"})
    pivotal_entropy_threshold: float = field(default=0.35, metadata={"min": 0, "help": "entropy making a row pivotal"})
    macro_upsample: int = field(default=1, metadata={"min": 1, "help": "copies of each non-combat macro row"})

    def __post_init__(self) -> None:
        for spec in fields(self):
            value, low = getattr(self, spec.name), spec.metadata["min"]
            if isinstance(value, bool) or not isinstance(value, int if spec.type is int else int | float):
                raise ValueError(f"{spec.name} must be {spec.type.__name__}, got {value!r}")
            if not value >= low:
                raise ValueError(f"{spec.name} must be >= {low}, got {value!r}")
        if not 0.0 < self.pivot_min_second_prob <= 0.5:
            raise ValueError(f"pivot_min_second_prob must be in (0, 0.5], got {self.pivot_min_second_prob!r}")


def add_augmentation_arguments(parser: argparse.ArgumentParser) -> None:
    """Add one `--<field>` option per `AugmentationConfig` field, defaulting to the class's own default."""
    group = parser.add_argument_group("run augmentation")
    for spec in fields(AugmentationConfig):
        help_text = f"{spec.metadata['help']} (default: %(default)s)"
        group.add_argument(f"--{spec.name.replace('_', '-')}", type=spec.type, default=spec.default, help=help_text)


def augmentation_config_from_args(args: argparse.Namespace) -> AugmentationConfig:
    """The config of `add_augmentation_arguments`' options; raises ValueError as `AugmentationConfig` does."""
    return AugmentationConfig(**{spec.name: getattr(args, spec.name) for spec in fields(AugmentationConfig)})


@dataclass(frozen=True)
class CombatAnchor:
    """A snapshot taken just before the non-combat step whose engine candidate `entry_action` entered a combat."""

    slot: int
    entry_action: int
    combat_index: int
    act: int
    floor: int


@dataclass(frozen=True)
class PivotAnchor:
    """A snapshot of a combat decision whose runner-up engine candidate `runner_up_action` the teacher nearly took."""

    slot: int
    runner_up_action: int
    runner_up_prob: float
    combat_index: int
    turn: int
    step: int


class SnapshotRunEnv(Protocol):
    """A run env storing positions in slots; `restore`'s `first` is an engine candidate id, `step`'s a legal id."""

    @property
    def last_frame(self) -> bytes: ...
    def snapshot(self, slot: int = 0) -> Row: ...
    def restore(self, slot: int = 0, *, reseed: int | None = None, first: int | None = None) -> dict[str, Any]: ...
    def drop_snapshots(self, slot: int | None = None) -> Row: ...
    def step(self, action_id: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]: ...
    def legal_actions(self) -> list[dict[str, Any]]: ...


@dataclass
class ReplayResult:
    """A replay pass's kept rows and counts; `diverged` counts reseeded entries that opened no combat."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    combats_replayed: int = 0
    decisions_recorded: int = 0
    truncations: int = 0
    diverged: int = 0


def replay_salt(base_seed: int | str, combat_index: int, branch: int, kind: ReplayKind = "shuf") -> int:
    """The unsigned 32-bit reseed of one replay, the same in every process (blake2b, never `hash()`)."""
    key = f"{base_seed}:{combat_index}:{kind}:{branch}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "little")


class AnchorTracker:
    """A canonical run's anchors: a `COMBAT_SLOTS` scratch slot, snapshotted before each non-combat step and reused
    until a step enters combat and `commit_combat_entry` keeps it, and a `PIVOT_SLOTS` slot per pivot."""

    def __init__(self) -> None:
        self.combat_anchors: list[CombatAnchor] = []
        self.pivot_anchors: list[PivotAnchor] = []
        self._prepared = False

    def prepare_pre_combat_slot(self) -> int:
        """The scratch slot to snapshot before the next non-combat step; raises RuntimeError once all are kept."""
        slot = COMBAT_SLOTS.start + len(self.combat_anchors)
        if slot not in COMBAT_SLOTS:
            raise RuntimeError(f"all {len(COMBAT_SLOTS)} combat anchor slots hold anchors; augment fewer combats")
        self._prepared = True
        return slot

    def commit_combat_entry(self, entry_action: int, *, act: int, floor: int) -> CombatAnchor:
        """Keep the scratch slot as the anchor of the combat `entry_action` entered; raises RuntimeError unprepared."""
        if not self._prepared:
            raise RuntimeError("no pre-combat slot is prepared; call prepare_pre_combat_slot() before the step")
        self._prepared, index = False, len(self.combat_anchors)
        anchor = CombatAnchor(COMBAT_SLOTS.start + index, operator.index(entry_action), index, act, floor)
        self.combat_anchors.append(anchor)
        return anchor

    def maybe_record_pivot(
        self,
        env: SnapshotRunEnv,
        distribution: TeacherDistribution,
        legal_actions: Sequence[Row],
        *,
        combat_index: int,
        turn: int,
        step: int,
        config: AugmentationConfig,
        taken_action: int | None = None,
    ) -> PivotAnchor | None:
        """Snapshot `env`, which keeps its position, as a pivot when the likeliest action but `taken_action` (else the
        best) holds `pivot_min_second_prob`, within `pivot_branches`; else None. ValueError on a length mismatch."""
        probs = distribution.action_probs
        if len(probs) != len(legal_actions):
            raise ValueError(f"{len(probs)} probabilities for {len(legal_actions)} legal actions")
        if len(probs) < 2 or sum(a.combat_index == combat_index for a in self.pivot_anchors) >= config.pivot_branches:
            return None
        taken = distribution.best_action_id if taken_action is None else taken_action
        runner_up = max((i for i in range(len(probs)) if i != taken), key=probs.__getitem__)
        if probs[runner_up] < config.pivot_min_second_prob:
            return None
        slot = PIVOT_SLOTS.start + len(self.pivot_anchors)
        if slot not in PIVOT_SLOTS:
            raise RuntimeError(f"all {len(PIVOT_SLOTS)} pivot slots hold anchors; lower pivot_branches")
        env.snapshot(slot)
        engine_action = legal_actions[runner_up]["engine_action_id"]
        self.pivot_anchors.append(PivotAnchor(slot, engine_action, probs[runner_up], combat_index, turn, step))
        return self.pivot_anchors[-1]


@dataclass
class RunReplayer:
    """Replays a finished run's anchors on `env`: `score_fn` picks (top action at temperature 0, else a sharpened
    sample) and `on_decision(observation, distribution, tag=, step=)` takes each decision, a returned row kept."""

    env: SnapshotRunEnv
    score_fn: ScoreFn
    on_decision: DecisionSink
    config: AugmentationConfig
    base_seed: int | str
    teacher_temperature: float = 0.0
    rng: Random | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.teacher_temperature) or self.teacher_temperature < 0.0:
            raise ValueError(f"teacher_temperature must be finite and >= 0, got {self.teacher_temperature}")
        # Each branch samples from its own RNG, so its rows do not depend on which branches replayed before it.
        self._seed = self.base_seed if self.rng is None else self.rng.getrandbits(64)

    def replay_combat_shuffles(self, anchors: Sequence[CombatAnchor]) -> ReplayResult:
        """Replay each anchor's combat `config.combat_shuffles` times: restore, reseed (`replay_salt`), retake the
        entry step, so the same deck meets the same encounter with a new Turn-1 hand. Snapshots stay stored."""
        shuffles = range(self.config.combat_shuffles)
        return self._replay((a.slot, a.entry_action, a.combat_index, "shuf", k) for a in anchors for k in shuffles)

    def replay_pivot_branches(self, anchors: Sequence[PivotAnchor]) -> ReplayResult:
        """Replay each pivot reseeded, taking the runner-up action; tags number pivots per combat. Snapshots stay."""
        ordinals = [sum(b.combat_index == a.combat_index for b in anchors[:i]) for i, a in enumerate(anchors)]
        return self._replay(
            (a.slot, a.runner_up_action, a.combat_index, "piv", k) for a, k in zip(anchors, ordinals, strict=True)
        )

    def replay_run_anchors(self, tracker: AnchorTracker) -> tuple[ReplayResult, ReplayResult]:
        """(combat shuffles, pivot branches) of the tracker; drops every snapshot slot after, also on a raise."""
        try:
            shuffles = self.replay_combat_shuffles(tracker.combat_anchors)
            return shuffles, self.replay_pivot_branches(tracker.pivot_anchors)
        finally:
            self.env.drop_snapshots()

    def _replay(self, branches: Iterable[tuple[int, int, int, ReplayKind, int]]) -> ReplayResult:
        # A branch is (slot, first engine candidate, combat index, kind, branch number within the combat and kind).
        env, result, seed = self.env, ReplayResult(), self.base_seed
        for slot, first, combat_index, kind, branch in branches:
            salt, tag = replay_salt(seed, combat_index, branch, kind), f"{seed}#c{combat_index}_{kind}{branch}"
            observation, steps, done = env.restore(slot, reseed=salt, first=first), 0, False
            rng = Random(f"{self._seed}:{tag}")
            if kind == "shuf" and (not observation.get("in_combat") or observation.get("over")):
                result.diverged += 1
                continue
            result.combats_replayed += 1
            while observation.get("in_combat") and not observation.get("over") and not done:
                if steps >= self.config.max_combat_steps:
                    result.truncations += 1
                    break
                legal = env.legal_actions()
                if not legal:
                    # A fused first action can consume the last allowed run step.
                    result.truncations += 1
                    break
                distribution = self.score_fn(env.last_frame, legal)
                if (row := self.on_decision(observation, distribution, tag=tag, step=steps)) is not None:
                    result.rows.append(dict(row))
                result.decisions_recorded += 1
                observation, _, done, _ = env.step(self._sample_action(distribution, rng))
                steps += 1
        return result

    def _sample_action(self, distribution: TeacherDistribution, rng: Random) -> int:
        if self.teacher_temperature == 0.0:
            return distribution.best_action_id
        top = max(distribution.action_probs)
        weights = [(p / top) ** (1.0 / self.teacher_temperature) for p in distribution.action_probs]
        return rng.choices(range(len(weights)), weights=weights)[0]


def row_entropy(probs: Sequence[float]) -> float:
    """Shannon entropy in nats; raises ValueError on a negative or non-finite probability."""
    if not all(math.isfinite(p) and p >= 0.0 for p in probs):
        raise ValueError(f"probabilities must be finite and non-negative, got {list(probs)}")
    return -math.fsum(p * math.log(p) for p in probs if p > 0.0)


class _FixedOrder(Random):
    """A `Random` whose `shuffle` lays out one given order, so `shuffle_observation_actions` applies that order."""

    def __init__(self, order: Sequence[int]) -> None:
        super().__init__(0)
        self._order = list(order)

    def shuffle(self, x: list[Any]) -> None:
        x[:] = self._order


def expand_observation_permutations(
    observation: Row, distribution: TeacherDistribution, *, config: AugmentationConfig, rng: Random
) -> list[tuple[dict[str, Any], TeacherDistribution]]:
    """The decision in `min(pivotal_permutations, N!)` distinct action orders via `shuffle_observation_actions` (so
    probabilities follow their actions) when pivotal, outside combat or at entropy >= `pivotal_entropy_threshold`, with
    N >= 2 actions; else the original pair alone. Raises ValueError as `shuffle_observation_actions` does."""
    size, entropy = len(observation["actions"]), row_entropy(distribution.action_probs)
    pivotal = not observation.get("in_combat", True) or entropy >= config.pivotal_entropy_threshold
    if config.pivotal_permutations == 1 or not pivotal or size < 2:
        return [(copy.deepcopy(dict(observation)), distribution)]
    # Rejection terminates since at most N! orders are asked for, and never enumerates N! for a long action list.
    orders: dict[tuple[int, ...], None] = {}
    while len(orders) < min(config.pivotal_permutations, math.factorial(size)):
        orders[tuple(rng.sample(range(size), size))] = None
    return [shuffle_observation_actions(copy.deepcopy(observation), distribution, _FixedOrder(o)) for o in orders]


def upsample_macro_rows(
    rows: Sequence[Row], *, macro_upsample: int, is_macro: Callable[[Row], bool], seed: int = 0
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Every row in order, then `macro_upsample - 1` more copies of each macro row in a `seed`-shuffled order, with
    the counts `macro_rows_in`, `macro_rows_added` and `combat_rows_in`; raises ValueError on `macro_upsample` < 1."""
    if isinstance(macro_upsample, bool) or not isinstance(macro_upsample, int) or macro_upsample < 1:
        raise ValueError(f"macro_upsample must be an int >= 1, got {macro_upsample!r}")
    kept = [copy.deepcopy(dict(row)) for row in rows]
    macro = [row for row in kept if is_macro(row)]
    extra = [copy.deepcopy(row) for row in macro for _ in range(macro_upsample - 1)]
    Random(seed).shuffle(extra)
    counts = {"macro_rows_in": len(macro), "macro_rows_added": len(extra), "combat_rows_in": len(kept) - len(macro)}
    return kept + extra, counts
