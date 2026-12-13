"""Tests for run augmentation: the config and its CLI, anchor slots, post-run replays on a fake snapshot env, action
permutations and macro upsampling, then reseeded Turn-1 replays on the live engine."""

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import pytest

from spire_halo.env.engine import Sts2EngineClient, resolve_engine_command
from spire_halo.env.lockstep import LiveEpisode
from spire_halo.env.observation import build_legal_actions
from spire_halo.env.protocol import EngineError, parse_frame_header
from spire_halo.policies.expert_teacher import MockTeacherScorer, TeacherDistribution
from spire_halo.policies.moves import TeacherPolicy
from spire_halo.scripts import export_run_data
from spire_halo.training.distill_targets import read_jsonl
from spire_halo.training.run_augmentation import (
    PIVOT_SLOTS,
    AnchorTracker,
    AugmentationConfig,
    RunReplayer,
    add_augmentation_arguments,
    augmentation_config_from_args,
    expand_observation_permutations,
    replay_salt,
    row_entropy,
    upsample_macro_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TEACHER = MockTeacherScorer(seed=0, sharpness=0.5)


def _missing_engine() -> str | None:
    try:
        resolve_engine_command()
    except EngineError as error:
        return str(error)
    return None


MISSING_ENGINE = _missing_engine()
live_engine = pytest.mark.skipif(MISSING_ENGINE is not None, reason=f"live engine unavailable: {MISSING_ENGINE}")


class FakeRunEnv:
    """A deterministic run: even floors offer three paths, odd floors are combats whose hand and length the RNG draws
    and whose encounter the floor names. A snapshot stores the whole state with the RNG's; legal ids reverse the
    engine candidate ids, so a mix-up of the two shows."""

    def __init__(self, seed: int = 7, *, floors: int = 7) -> None:
        self.rng, self.floors = random.Random(seed), floors
        self.state: dict[str, Any] = {"floor": 0, "in_combat": False, "over": False, "turn": 0, "left": 0, "hand": []}
        self.slots: dict[int, tuple[dict[str, Any], Any]] = {}
        self.restores: list[tuple[int, int | None, int | None]] = []
        self.steps, self.drops, self.fail_at_step = 0, 0, None

    @property
    def last_frame(self) -> bytes:
        return json.dumps(self.state, sort_keys=True).encode()

    def legal_actions(self) -> list[dict[str, Any]]:
        state = self.state
        if state["over"]:
            return []
        if state["in_combat"]:
            texts = [f"play card {card}" for card in state["hand"]] + ["end turn"]
        else:
            texts = [f"path {i} from floor {state['floor']}" for i in range(3)]
        count = len(texts)
        return [
            {"id": i, "action": text, "engine_action_id": count - 1 - i, "engine_action_ids": (count - 1 - i,)}
            for i, text in enumerate(texts)
        ]

    def observation(self) -> dict[str, Any]:
        actions = [{"id": action["id"], "text": action["action"]} for action in self.legal_actions()]
        return copy.deepcopy(self.state) | {"actions": actions}

    def step(self, action_id: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self.steps += 1
        if self.fail_at_step is not None and self.steps >= self.fail_at_step:
            raise EngineError("the fake engine died")
        self._take(self.legal_actions()[action_id]["engine_action_id"])
        return self.observation(), 0.0, self.state["over"], {}

    def snapshot(self, slot: int = 0) -> dict[str, Any]:
        self.slots[slot] = (copy.deepcopy(self.state), self.rng.getstate())
        return {"slot": slot}

    def restore(self, slot: int = 0, *, reseed: int | None = None, first: int | None = None) -> dict[str, Any]:
        self.restores.append((slot, reseed, first))
        state, rng_state = self.slots[slot]
        self.state = copy.deepcopy(state)
        self.rng.setstate(rng_state)
        if reseed is not None:
            self.rng.seed(reseed)
        if first is not None:
            self._take(first)
        return self.observation()

    def drop_snapshots(self, slot: int | None = None) -> dict[str, Any]:
        self.drops += 1
        dropped = len(self.slots)
        self.slots.clear()
        return {"dropped": dropped, "slots": 0}

    def _take(self, engine_id: int) -> None:
        state = self.state
        assert 0 <= engine_id < len(self.legal_actions())
        if state["in_combat"]:
            state["left"] -= 1
            if state["left"] <= 0:
                state.update(in_combat=False, hand=[], floor=state["floor"] + 1)
            else:
                state["turn"] += engine_id == 0
                state["hand"] = self.rng.sample(range(30), 3)
        else:
            state["floor"] += 1
            if state["floor"] % 2:
                hand = self.rng.sample(range(30), 4)
                state.update(in_combat=True, turn=1, left=self.rng.randint(3, 6), hand=hand)
                state["encounter"] = f"enemy-{state['floor']}"
        state["over"] = state["floor"] >= self.floors and not state["in_combat"]


def _distribution(*probs: float) -> TeacherDistribution:
    best = max(range(len(probs)), key=probs.__getitem__)
    return TeacherDistribution(probs, tuple(math.log(p) for p in probs), best, 0.0, row_entropy(probs))


def _legal(count: int) -> list[dict[str, Any]]:
    return [
        {"id": i, "action": f"a{i}", "engine_action_id": 10 + i, "engine_action_ids": (10 + i,)} for i in range(count)
    ]


def _play_canonical(env: FakeRunEnv, config: AugmentationConfig, tracker: AnchorTracker) -> list[dict[str, Any]]:
    """The teacher's top-action run, recording a row per decision and anchors as a pipeline would."""
    rows, combat_index, observation, done = [], -1, env.observation(), False
    while not done:
        legal = env.legal_actions()
        distribution = TEACHER.score(env.last_frame, legal)
        rows.append({**observation, "probs": distribution.action_probs, "action": distribution.best_action_id})
        if observation["in_combat"]:
            tracker.maybe_record_pivot(
                env,
                distribution,
                legal,
                combat_index=combat_index,
                turn=observation["turn"],
                step=len(rows),
                config=config,
            )
            observation, _, done, _ = env.step(distribution.best_action_id)
            continue
        if config.combat_shuffles:
            env.snapshot(tracker.prepare_pre_combat_slot())
        observation, _, done, _ = env.step(distribution.best_action_id)
        if observation["in_combat"]:
            combat_index += 1
            if config.combat_shuffles:
                entry = legal[distribution.best_action_id]["engine_action_id"]
                tracker.commit_combat_entry(entry, act=1, floor=observation["floor"])
    return rows


def _record(observation: dict[str, Any], distribution: TeacherDistribution, *, tag: str, step: int) -> dict[str, Any]:
    return {
        "tag": tag,
        "step": step,
        "turn": observation["turn"],
        "hand": observation["hand"],
        "encounter": observation.get("encounter"),
    }


def test_config_defaults_are_valid_and_every_bound_is_enforced():
    assert AugmentationConfig() == AugmentationConfig(0, 0, 0.15, 250, 1, 0.35, 1)
    AugmentationConfig(combat_shuffles=3, pivot_branches=2, pivot_min_second_prob=0.5, pivotal_entropy_threshold=0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"combat_shuffles": -1},
        {"pivot_branches": -1},
        {"pivot_min_second_prob": 0.0},
        {"pivot_min_second_prob": 0.51},
        {"pivot_min_second_prob": math.nan},
        {"max_combat_steps": 0},
        {"pivotal_permutations": 0},
        {"pivotal_entropy_threshold": -0.1},
        {"macro_upsample": 0},
        {"combat_shuffles": True},
        {"combat_shuffles": 1.5},
        {"pivot_min_second_prob": "0.2"},
    ],
)
def test_config_refuses_values_out_of_range_or_type(overrides):
    with pytest.raises(ValueError, match=next(iter(overrides))):
        AugmentationConfig(**overrides)


def test_cli_options_round_trip_through_the_config():
    parser = argparse.ArgumentParser()
    add_augmentation_arguments(parser)
    assert augmentation_config_from_args(parser.parse_args([])) == AugmentationConfig()
    argv = ["--combat-shuffles", "3", "--pivot-branches", "2", "--pivot-min-second-prob", "0.2"]
    argv += ["--max-combat-steps", "40", "--pivotal-permutations", "4", "--pivotal-entropy-threshold", "0.5"]
    expected = AugmentationConfig(3, 2, 0.2, 40, 4, 0.5, 5)
    assert augmentation_config_from_args(parser.parse_args([*argv, "--macro-upsample", "5"])) == expected
    assert {action.dest for action in parser._actions} >= {spec.name for spec in fields(AugmentationConfig)}
    with pytest.raises(ValueError, match="combat_shuffles"):
        augmentation_config_from_args(parser.parse_args(["--combat-shuffles", "-2"]))


def test_tracker_reuses_one_scratch_slot_until_a_step_enters_combat():
    tracker = AnchorTracker()
    with pytest.raises(RuntimeError, match="prepare_pre_combat_slot"):
        tracker.commit_combat_entry(0, act=1, floor=1)
    assert [tracker.prepare_pre_combat_slot() for _ in range(3)] == [0, 0, 0]
    first = tracker.commit_combat_entry(2, act=1, floor=2)
    assert (first.slot, first.entry_action, first.combat_index, first.act, first.floor) == (0, 2, 0, 1, 2)
    with pytest.raises(RuntimeError, match="prepare_pre_combat_slot"):
        tracker.commit_combat_entry(1, act=1, floor=3)
    assert tracker.prepare_pre_combat_slot() == tracker.prepare_pre_combat_slot() == 1
    assert tracker.commit_combat_entry(1, act=1, floor=4).slot == 1
    assert [anchor.combat_index for anchor in tracker.combat_anchors] == [0, 1]


def test_tracker_caps_pivots_per_combat_in_their_own_slots_without_moving_the_env():
    env, tracker, config = FakeRunEnv(), AnchorTracker(), AugmentationConfig(pivot_branches=2)
    frame = env.last_frame
    record = {"turn": 1, "step": 0, "config": config}
    pivots = [tracker.maybe_record_pivot(env, _distribution(0.5, 0.3, 0.2), _legal(3), combat_index=0, **record)]
    pivots += [tracker.maybe_record_pivot(env, _distribution(0.2, 0.3, 0.5), _legal(3), combat_index=0, **record)]
    assert tracker.maybe_record_pivot(env, _distribution(0.5, 0.3, 0.2), _legal(3), combat_index=0, **record) is None
    pivots += [tracker.maybe_record_pivot(env, _distribution(0.4, 0.6), _legal(2), combat_index=1, **record)]
    assert [pivot.slot for pivot in pivots] == [PIVOT_SLOTS.start, PIVOT_SLOTS.start + 1, PIVOT_SLOTS.start + 2]
    assert [(pivot.runner_up_action, pivot.runner_up_prob) for pivot in pivots] == [(11, 0.3), (11, 0.3), (10, 0.4)]
    assert [pivot.combat_index for pivot in pivots] == [0, 0, 1]
    assert sorted(env.slots) == [pivot.slot for pivot in pivots] and env.last_frame == frame


def test_tracker_records_a_pivot_only_from_the_runner_up_threshold():
    env, tracker = FakeRunEnv(), AnchorTracker()
    config = AugmentationConfig(pivot_branches=5, pivot_min_second_prob=0.15)
    record = {"combat_index": 0, "turn": 1, "step": 3, "config": config}
    assert tracker.maybe_record_pivot(env, _distribution(0.9, 0.06, 0.04), _legal(3), **record) is None
    assert tracker.maybe_record_pivot(env, _distribution(1.0), _legal(1), **record) is None
    tied = tracker.maybe_record_pivot(env, _distribution(0.7, 0.15, 0.15), _legal(3), **record)
    assert tied is not None and tied.runner_up_action == 11 and (tied.turn, tied.step) == (1, 3)
    sampled = tracker.maybe_record_pivot(env, _distribution(0.5, 0.3, 0.2), _legal(3), **record, taken_action=1)
    assert sampled is not None and (sampled.runner_up_action, sampled.runner_up_prob) == (10, 0.5)
    off = {**record, "config": AugmentationConfig(pivot_branches=0)}
    assert tracker.maybe_record_pivot(env, _distribution(0.5, 0.5), _legal(2), **off) is None
    with pytest.raises(ValueError, match="2 probabilities for 3 legal actions"):
        tracker.maybe_record_pivot(env, _distribution(0.5, 0.5), _legal(3), **record)
    assert len(env.slots) == 2


def test_replays_after_the_run_leave_its_canonical_rows_unchanged():
    plain = _play_canonical(FakeRunEnv(), AugmentationConfig(), AnchorTracker())
    env, tracker, config = FakeRunEnv(), AnchorTracker(), AugmentationConfig(combat_shuffles=3, pivot_branches=2)
    rows = _play_canonical(env, config, tracker)
    kept = copy.deepcopy(rows)
    shuffles, pivots = RunReplayer(env, TEACHER.score, _record, config, "SEED_7").replay_run_anchors(tracker)
    assert rows == kept == plain
    combats = len(tracker.combat_anchors)
    assert combats == 4 and shuffles.combats_replayed == 3 * combats and shuffles.diverged == 0
    assert 0 < len(tracker.pivot_anchors) <= 2 * combats and pivots.combats_replayed == len(tracker.pivot_anchors)
    assert max(Counter(pivot.combat_index for pivot in tracker.pivot_anchors).values()) <= 2
    assert shuffles.decisions_recorded == len(shuffles.rows) > 0 and pivots.decisions_recorded == len(pivots.rows)
    openings = [row for row in shuffles.rows if row["step"] == 0]
    assert [row["tag"] for row in openings[:3]] == [f"SEED_7#c0_shuf{k}" for k in range(3)]
    for anchor in tracker.combat_anchors:
        canonical = next(row for row in rows if row["in_combat"] and row["floor"] == anchor.floor)
        replayed = [row for row in openings if row["tag"].startswith(f"SEED_7#c{anchor.combat_index}_")]
        assert {row["encounter"] for row in replayed} == {canonical["encounter"]}
        assert len({tuple(row["hand"]) for row in replayed}) == 3
    assert {row["tag"].rsplit("_", 1)[1] for row in pivots.rows} <= {"piv0", "piv1"}
    assert env.drops == 1 and env.slots == {}


def test_replay_salts_are_deterministic_distinct_and_unsigned_32_bit():
    salts = [replay_salt("SEED_1", c, k, kind) for c in range(6) for k in range(4) for kind in ("shuf", "piv")]
    assert salts == [replay_salt("SEED_1", c, k, kind) for c in range(6) for k in range(4) for kind in ("shuf", "piv")]
    assert len(set(salts)) == len(salts) and all(0 <= salt <= 2**32 - 1 for salt in salts)
    assert len({replay_salt(seed, 0, 0) for seed in ("SEED_1", "SEED_2", 1, 2)}) == 4
    script = "from spire_halo.training.run_augmentation import replay_salt; print(replay_salt('SEED_1', 3, 2, 'piv'))"
    outputs = {
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for hash_seed in ("1", "2")
    }
    assert outputs == {str(replay_salt("SEED_1", 3, 2, "piv"))}


def test_replays_restore_with_the_salts_and_engine_candidates_of_their_anchors():
    env, tracker, config = FakeRunEnv(), AnchorTracker(), AugmentationConfig(combat_shuffles=2, pivot_branches=2)
    _play_canonical(env, config, tracker)
    _, pivots = RunReplayer(env, TEACHER.score, _record, config, 42).replay_run_anchors(tracker)
    ordinals, seen = [], Counter()
    for pivot in tracker.pivot_anchors:
        ordinals.append(seen[pivot.combat_index])
        seen[pivot.combat_index] += 1
    assert 2 in seen.values()
    tags = [f"42#c{pivot.combat_index}_piv{k}" for pivot, k in zip(tracker.pivot_anchors, ordinals, strict=True)]
    assert {row["tag"] for row in pivots.rows} <= set(tags) and len(set(tags)) == len(tags)
    expected = [
        (anchor.slot, replay_salt(42, anchor.combat_index, k), anchor.entry_action)
        for anchor in tracker.combat_anchors
        for k in range(2)
    ]
    expected += [
        (pivot.slot, replay_salt(42, pivot.combat_index, k, "piv"), pivot.runner_up_action)
        for pivot, k in zip(tracker.pivot_anchors, ordinals, strict=True)
    ]
    assert env.restores == expected


def test_a_replay_cut_at_max_combat_steps_counts_a_truncation():
    env, tracker = FakeRunEnv(), AnchorTracker()
    config = AugmentationConfig(combat_shuffles=1, max_combat_steps=1)
    _play_canonical(env, config, tracker)
    shuffles, _ = RunReplayer(env, TEACHER.score, _record, config, 0).replay_run_anchors(tracker)
    assert shuffles.truncations == shuffles.combats_replayed == shuffles.decisions_recorded == 4


def test_a_reseeded_entry_that_opens_no_combat_counts_as_diverged():
    env, tracker = FakeRunEnv(), AnchorTracker()
    env.state["floor"] = 1
    env.snapshot(tracker.prepare_pre_combat_slot())
    tracker.commit_combat_entry(0, act=1, floor=2)
    shuffles = RunReplayer(
        env, TEACHER.score, _record, AugmentationConfig(combat_shuffles=2), 0
    ).replay_combat_shuffles(tracker.combat_anchors)
    assert (shuffles.diverged, shuffles.combats_replayed, shuffles.decisions_recorded) == (2, 0, 0)


def test_sampled_replays_follow_their_rng_and_a_negative_temperature_is_refused():
    def replay(seed: int | None, *, shuffles: int = 2, temperature: float = 1.0) -> tuple[Any, Any]:
        env, tracker, config = FakeRunEnv(), AnchorTracker(), AugmentationConfig(shuffles, pivot_branches=2)
        _play_canonical(env, config, tracker)
        rng = None if seed is None else random.Random(seed)
        replayer = RunReplayer(env, TEACHER.score, _record, config, 0, teacher_temperature=temperature, rng=rng)
        shuffled, pivots = replayer.replay_run_anchors(tracker)
        return shuffled.rows, pivots.rows

    assert replay(1) == replay(1) and replay(None) == replay(None)
    assert replay(1) != replay(2) and replay(1) != replay(1, temperature=0.0)
    # A branch samples from its own RNG: fewer shuffle replays before the pivots leave the pivots' rows as they were.
    assert replay(None, shuffles=1)[1] == replay(None, shuffles=2)[1]
    with pytest.raises(ValueError, match="teacher_temperature"):
        RunReplayer(FakeRunEnv(), TEACHER.score, _record, AugmentationConfig(), 0, teacher_temperature=-0.5)


@pytest.mark.parametrize("failure", ["score", "step"])
def test_snapshots_are_dropped_when_a_replay_raises(failure):
    env, tracker, config = FakeRunEnv(), AnchorTracker(), AugmentationConfig(combat_shuffles=2, pivot_branches=1)
    _play_canonical(env, config, tracker)
    assert env.slots

    def score(frame: bytes, legal: list[dict[str, Any]]) -> TeacherDistribution:
        if failure == "score":
            raise RuntimeError("the teacher crashed")
        return TEACHER.score(frame, legal)

    env.fail_at_step = env.steps + 2
    with pytest.raises((RuntimeError, EngineError)):
        RunReplayer(env, score, _record, config, 0).replay_run_anchors(tracker)
    assert env.drops == 1 and env.slots == {}


def _pivotal_observation(count: int, *, in_combat: bool) -> dict[str, Any]:
    actions = [{"id": i, "text": f"action {i}"} for i in range(count)]
    return {"in_combat": in_combat, "hp": 30, "hand": ["STRIKE", "BASH"], "actions": actions}


def _check_permutations(original: dict[str, Any], distribution: TeacherDistribution, pairs: list[Any]) -> None:
    probs = {action["text"]: p for action, p in zip(original["actions"], distribution.action_probs, strict=True)}
    best_text = original["actions"][distribution.best_action_id]["text"]
    orders = [tuple(action["text"] for action in observation["actions"]) for observation, _ in pairs]
    assert len(set(orders)) == len(orders)
    for observation, permuted in pairs:
        assert [action["id"] for action in observation["actions"]] == list(range(len(original["actions"])))
        assert [probs[action["text"]] for action in observation["actions"]] == list(permuted.action_probs)
        assert observation["actions"][permuted.best_action_id]["text"] == best_text
        assert observation["hp"] == original["hp"]


def test_a_low_entropy_combat_decision_keeps_one_copy():
    observation, distribution = _pivotal_observation(4, in_combat=True), _distribution(0.97, 0.01, 0.01, 0.01)
    config = AugmentationConfig(pivotal_permutations=6)
    pairs = expand_observation_permutations(observation, distribution, config=config, rng=random.Random(0))
    assert pairs == [(observation, distribution)]
    pairs[0][0]["actions"].clear()
    assert len(observation["actions"]) == 4


@pytest.mark.parametrize(
    ("count", "in_combat", "probs", "permutations", "expected"),
    [
        (3, True, (0.4, 0.35, 0.25), 10, 6),
        (4, False, (0.97, 0.01, 0.01, 0.01), 5, 5),
        (9, True, tuple([0.2] + [0.1] * 8), 12, 12),
        (2, False, (0.6, 0.4), 2, 2),
    ],
)
def test_pivotal_decisions_expand_to_distinct_orders(count, in_combat, probs, permutations, expected):
    observation, distribution = _pivotal_observation(count, in_combat=in_combat), _distribution(*probs)
    config = AugmentationConfig(pivotal_permutations=permutations)
    pairs = expand_observation_permutations(observation, distribution, config=config, rng=random.Random(5))
    assert len(pairs) == expected
    _check_permutations(observation, distribution, pairs)
    again = expand_observation_permutations(observation, distribution, config=config, rng=random.Random(5))
    assert again == pairs
    pairs[0][0]["actions"][0]["text"] = "changed"
    pairs[0][0]["hand"].append("DEFEND")
    assert observation == _pivotal_observation(count, in_combat=in_combat) and all(
        len(permuted["hand"]) == 2 for permuted, _ in pairs[1:]
    )


def test_one_permutation_or_one_action_keeps_the_original():
    single, observation = _pivotal_observation(1, in_combat=False), _pivotal_observation(3, in_combat=False)
    pivotal = AugmentationConfig(pivotal_permutations=4)
    assert len(expand_observation_permutations(single, _distribution(1.0), config=pivotal, rng=random.Random(0))) == 1
    flat = _distribution(0.4, 0.3, 0.3)
    pairs = expand_observation_permutations(observation, flat, config=AugmentationConfig(), rng=random.Random(0))
    assert pairs == [(observation, flat)]


def test_macro_rows_are_upsampled_and_combat_rows_kept_as_they_are():
    rows = [{"in_combat": i % 2 == 0, "id": i} for i in range(5)]
    original = copy.deepcopy(rows)
    expanded, counts = upsample_macro_rows(rows, macro_upsample=3, is_macro=lambda row: not row["in_combat"], seed=4)
    assert counts == {"macro_rows_in": 2, "macro_rows_added": 4, "combat_rows_in": 3}
    assert expanded[:5] == rows == original and len(expanded) == 9
    assert Counter(row["id"] for row in expanded) == {0: 1, 1: 3, 2: 1, 3: 3, 4: 1}
    again, _ = upsample_macro_rows(rows, macro_upsample=3, is_macro=lambda row: not row["in_combat"], seed=4)
    assert again == expanded and [row["id"] for row in expanded[5:]] != [1, 1, 3, 3]
    expanded[5]["id"] = 99
    assert rows == original
    unchanged, counts = upsample_macro_rows(rows, macro_upsample=1, is_macro=lambda row: True)
    assert unchanged == rows and counts == {"macro_rows_in": 5, "macro_rows_added": 0, "combat_rows_in": 0}
    for bad in (0, True, 2.0):
        with pytest.raises(ValueError, match="macro_upsample"):
            upsample_macro_rows(rows, macro_upsample=bad, is_macro=lambda row: True)


class LiveRunEnv:
    """`SnapshotRunEnv` over a full engine run: legal ids in combat are `build_legal_actions`', else the raw choices."""

    def __init__(self, client: Sts2EngineClient, seed: str) -> None:
        self.client, self.drop_replies = client, []
        frame = client.reset_run("IRONCLAD", 0, seed, labels=False, snapshots=True, loop_cut=True)
        self.observation = self._observe(frame)

    @property
    def last_frame(self) -> bytes:
        return self._frame

    def legal_actions(self) -> list[dict[str, Any]]:
        if self._state.get("in_combat"):
            return [asdict(action) for action in build_legal_actions(self._state)]
        choices = self._state.get("choices") or []
        return [
            {"id": i, "action": json.dumps(c), "engine_action_id": i, "engine_action_ids": (i,)}
            for i, c in enumerate(choices)
        ]

    def step(self, action_id: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        observation = self._observe(self.client.step(self.legal_actions()[action_id]["engine_action_id"]))
        return observation, 0.0, observation["over"], {}

    def snapshot(self, slot: int = 0) -> dict[str, Any]:
        return self.client.snapshot(slot)

    def restore(self, slot: int = 0, *, reseed: int | None = None, first: int | None = None) -> dict[str, Any]:
        return self._observe(self.client.restore(slot, reseed=reseed, first=first))

    def drop_snapshots(self, slot: int | None = None) -> dict[str, Any]:
        self.drop_replies.append(self.client.drop(slot))
        return self.drop_replies[-1]

    def _observe(self, frame: bytes) -> dict[str, Any]:
        self._frame, self._state = frame, self.client.state()
        state, header = self._state, parse_frame_header(frame)
        piles = [card["id"] for pile in ("hand", "draw", "discard", "exhaust") for card in state.get(pile) or []]
        observation = {
            "in_combat": bool(state.get("in_combat")),
            "over": bool(state.get("over")),
            "floor": header.floor,
        }
        observation |= {"act": header.act + 1, "hand": [card["id"] for card in state.get("hand") or []]}
        observation |= {"deck": sorted(piles), "enemies": [enemy["id"] for enemy in state.get("enemies") or []]}
        return observation | {"hp": (state.get("player") or state.get("run") or {}).get("hp")}


@live_engine
def test_live_reseeded_combat_replays_redraw_turn_one_against_the_same_encounter():
    with Sts2EngineClient() as client:
        env, tracker = LiveRunEnv(client, "AUG-1"), AnchorTracker()
        observation = env.observation
        while not observation["in_combat"]:
            env.snapshot(tracker.prepare_pre_combat_slot())
            entry = env.legal_actions()[0]["engine_action_id"]
            observation, *_ = env.step(0)
        anchor = tracker.commit_combat_entry(entry, act=observation["act"], floor=observation["floor"])
        assert anchor.floor == 2 and observation["enemies"]
        openings: list[dict[str, Any]] = []

        def on_decision(
            observation: dict[str, Any], distribution: TeacherDistribution, *, tag: str, step: int
        ) -> None:
            if step == 0:
                openings.append(observation | {"tag": tag})

        config = AugmentationConfig(combat_shuffles=4, max_combat_steps=60)
        replayer = RunReplayer(env, MockTeacherScorer(seed=0).score, on_decision, config, "AUG-1")
        shuffles, pivots = replayer.replay_run_anchors(tracker)
        assert (shuffles.combats_replayed, shuffles.diverged, pivots.combats_replayed) == (4, 0, 0)
        assert shuffles.decisions_recorded > 0 and [o["tag"] for o in openings] == [
            f"AUG-1#c0_shuf{k}" for k in range(4)
        ]
        for opening in openings:
            assert opening["in_combat"] and (opening["floor"], opening["hp"]) == (
                observation["floor"],
                observation["hp"],
            )
            assert (opening["enemies"], opening["deck"]) == (observation["enemies"], observation["deck"])
        assert len({tuple(opening["hand"]) for opening in openings}) >= 2
        assert env.drop_replies == [{"dropped": 1, "slots": 0}]
        assert client.drop() == {"dropped": 0, "slots": 0}


@live_engine
def test_live_export_run_data_multiplies_combats_via_snapshots_and_tags_seeds(tmp_path):
    base_dir, aug_dir = tmp_path / "base", tmp_path / "aug"
    common = [
        "--teacher",
        "mock",
        "--num-runs",
        "1",
        "--stop-after-act",
        "0",
        "--seed",
        "0",
        "--seed-prefix",
        "RUN_TRAIN_AUGLIVE",
    ]
    assert export_run_data.main([*common, "--out-dir", str(base_dir)]) == 0
    assert (
        export_run_data.main(
            [
                *common,
                "--combat-shuffles",
                "2",
                "--pivot-branches",
                "1",
                "--pivotal-permutations",
                "2",
                "--macro-upsample",
                "2",
                "--deduplicate",
                "--out-dir",
                str(aug_dir),
            ]
        )
        == 0
    )
    base_summary = json.loads((base_dir / "summary.json").read_text())
    aug_summary = json.loads((aug_dir / "summary.json").read_text())
    assert aug_summary["decisions_raw"] == base_summary["decisions_raw"]
    assert aug_summary["shuffle_replay_combats"] >= 2 and aug_summary["shuffle_replay_decisions"] > 0
    assert aug_summary["macro_rows_added"] > 0 and aug_summary["kl_rows"] > base_summary["kl_rows"]
    kl_rows = read_jsonl(aug_dir / "kl_distill.jsonl")
    assert all(isinstance(row.get("seed"), str) and row["seed"] for row in kl_rows)
    assert any("#c" in row["seed"] and "_shuf" in row["seed"] for row in kl_rows)


class _PooledFakeRunEnv(FakeRunEnv):
    """Minimal `PooledEnv` wrapper around `FakeRunEnv` for deterministic `export_run_data.export_runs` tests."""

    def __init__(self, *, floors: int = 5) -> None:
        super().__init__(seed=0, floors=floors)
        self._floors_cfg = floors
        self._seed_label = "RUN_0"

    def open_sibling(self) -> "_PooledFakeRunEnv":
        return _PooledFakeRunEnv(floors=self._floors_cfg)

    def close(self) -> None:
        return None

    def reset(self, *, seed: str, character: str = "IRONCLAD", ascension: int = 10, stop_after_act: int | None = None):
        self._seed_label = str(seed)
        self.rng = random.Random(f"env:{seed}")
        self.state = {
            "floor": 0,
            "act": 1,
            "in_combat": False,
            "over": False,
            "turn": 0,
            "left": 0,
            "hand": [],
            "history": [],
        }
        self.slots.clear()
        self.restores.clear()
        self.steps = 0
        return self.observation()

    def _take(self, engine_id: int) -> None:
        self.state["history"] = [*self.state["history"], engine_id]
        # Perturb RNG with the chosen action so stochastic divergence changes subsequent states.
        self.rng.seed(f"{self._seed_label}:{len(self.state['history'])}:{engine_id}")
        super()._take(engine_id)

    def observation(self) -> dict[str, Any]:
        state = self.state
        actions = [{"id": a["id"], "action": a["action"]} for a in self.legal_actions()]
        base = {
            "character": "IRONCLAD",
            "act": 1,
            "floor": max(1, state["floor"]),
            "in_combat": state["in_combat"],
            "over": state["over"],
            "won": False,
            "decision": "Combat" if state["in_combat"] else "Map",
            "room": "Monster" if state["in_combat"] else "Event",
            "hp": 60,
            "max_hp": 80,
            "gold": 99,
            "relics": [{"id": "BURNING_BLOOD", "name": "Burning Blood"}],
            "potions": [],
            "potion_slots": 2,
            "deck": [],
            "deck_count": 10,
            "actions": actions,
            "encounter": state.get("encounter", "run_act1_Map"),
        }
        if state["in_combat"]:
            base |= {
                "round": 1,
                "turn": state["turn"],
                "energy": 3,
                "max_energy": 3,
                "block": 0,
                "powers": [],
                "hand": [
                    {"index": i, "id": f"CARD_{c}", "name": f"Card {c}", "cost": 1, "upgraded": False}
                    for i, c in enumerate(state["hand"])
                ],
                "draw_pile_count": 0,
                "draw_pile_cards": [],
                "discard_pile_count": 0,
                "discard_pile_cards": [],
                "exhaust_pile_count": 0,
                "exhaust_pile_cards": [],
                "enemies": [
                    {
                        "index": 0,
                        "id": "SLIME",
                        "name": "Slime",
                        "hp": 20,
                        "max_hp": 20,
                        "block": 0,
                        "intents": [{"type": "Attack", "damage": 5, "repeats": 1}],
                        "powers": [],
                    }
                ],
            }
        return base

    def step(self, action_id: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        obs, reward, done, _ = super().step(action_id)
        info = {
            "seed": self._seed_label,
            "victory": done,
            "act_cleared": done,
            "acts_cleared": 1 if done else 0,
            "act": 1,
            "floor": obs["floor"],
            "stuck": False,
            "truncated": False,
            "invalid_actions": 0,
        }
        return obs, reward, done, info


def _export_args(
    seeds: list[str],
    *,
    seed_start: int = 0,
    temperature: float = 0.0,
    batch_size: int = 2,
    augmentation: AugmentationConfig | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        seeds=seeds,
        seed_start=seed_start,
        seed=7,
        character="IRONCLAD",
        ascension=10,
        stop_after_act=0,
        prompt_mode="compact",
        shuffle_actions=False,
        teacher_temperature=temperature,
        only_wins=False,
        min_act_reached=0,
        scope="all",
        batch_size=batch_size,
        augmentation=augmentation or AugmentationConfig(),
    )


def test_pivot_only_export_tracks_combat_identity_across_two_fights():
    """In pivot-only mode (`combat_shuffles=0, pivot_branches>0`), combat identity must advance across fights so the
    per-combat cap applies per fight rather than once for the whole run."""
    # `floors=4` visits floor 1 (combat 0), floor 2 (non-combat), floor 3 (combat 1), floor 4 (run ends).
    env = _PooledFakeRunEnv(floors=4)
    aug = AugmentationConfig(combat_shuffles=0, pivot_branches=1, pivot_min_second_prob=0.05)
    played = export_run_data.export_runs(
        env,
        MockTeacherScorer(seed=0, sharpness=0.3),
        _export_args(["RUN_PIVOT_0000"], batch_size=1, augmentation=aug),
    )
    assert played["aug_stats"]["shuffle_replay_combats"] == 0
    assert played["aug_stats"]["pivot_branches_played"] == 2
    assert played["aug_stats"]["pivot_branch_decisions"] > 0
    pivot_tags = sorted({row["seed"] for row in played["kl_rows"] if "_piv" in row["seed"]})
    assert any(tag.startswith("RUN_PIVOT_0000#c0_piv") for tag in pivot_tags), pivot_tags
    assert any(tag.startswith("RUN_PIVOT_0000#c1_piv") for tag in pivot_tags), pivot_tags


def test_stochastic_export_is_identical_monolithic_vs_sharded_and_preserves_greedy():
    """Stochastic teacher draws must depend on immutable run seed rather than shard-local episode index, while greedy
    (`temperature=0.0`) exports stay identical."""
    seeds = [f"RUN_STOCH_{i:04d}" for i in range(4)]
    teacher = MockTeacherScorer(seed=0, sharpness=0.15)

    # 1. Monolithic vs two shards at temperature=1.0 must match identically.
    mono = export_run_data.export_runs(
        _PooledFakeRunEnv(floors=5), teacher, _export_args(seeds, seed_start=0, temperature=1.0, batch_size=2)
    )
    shard_a = export_run_data.export_runs(
        _PooledFakeRunEnv(floors=5), teacher, _export_args(seeds[:2], seed_start=0, temperature=1.0, batch_size=2)
    )
    shard_b = export_run_data.export_runs(
        _PooledFakeRunEnv(floors=5), teacher, _export_args(seeds[2:], seed_start=2, temperature=1.0, batch_size=2)
    )
    assert shard_a["kl_rows"] + shard_b["kl_rows"] == mono["kl_rows"]
    assert shard_a["eval_rows"] + shard_b["eval_rows"] == mono["eval_rows"]

    # 2. Direct TeacherPolicy check: same run seed at different episode indices draws identical stochastic sequence.
    env_a, env_b = _PooledFakeRunEnv(floors=5), _PooledFakeRunEnv(floors=5)
    ep_a = LiveEpisode(0, env_a, {"seed": "RUN_STOCH_0002"}, env_a.reset(seed="RUN_STOCH_0002"))
    ep_b = LiveEpisode(2, env_b, {"seed": "RUN_STOCH_0002"}, env_b.reset(seed="RUN_STOCH_0002"))
    pol_a, pol_b = TeacherPolicy(teacher, temperature=1.0, seed=7), TeacherPolicy(teacher, temperature=1.0, seed=7)
    draws_a, draws_b = [], []
    for _ in range(5):
        m_a, m_b = pol_a.moves([ep_a])[0], pol_b.moves([ep_b])[0]
        draws_a.append(m_a.action_id)
        draws_b.append(m_b.action_id)
        ep_a.records.append(m_a.record)
        ep_b.records.append(m_b.record)
    assert draws_a == draws_b

    # 3. Stochastic run is non-vacuous (diverges from greedy) and greedy always picks exact argmax.
    greedy_mono = export_run_data.export_runs(
        _PooledFakeRunEnv(floors=5), teacher, _export_args(seeds, seed_start=0, temperature=0.0, batch_size=2)
    )
    greedy_shard_b = export_run_data.export_runs(
        _PooledFakeRunEnv(floors=5), teacher, _export_args(seeds[2:], seed_start=2, temperature=0.0, batch_size=2)
    )
    assert [r for r in greedy_mono["eval_rows"] if r["seed"] in set(seeds[2:])] == greedy_shard_b["eval_rows"]
    assert greedy_mono["kl_rows"] != mono["kl_rows"]
    for row in greedy_mono["eval_rows"]:
        probs = row["teacher_probs"]
        assert row["best_action_id"] == max(range(len(probs)), key=probs.__getitem__)
