"""Tests for full runs and sampling efficiency: the run observation and its prompts, `SpireRunEnv` on a scripted client,
deduplication, downsampling and entropy weighting, the run export, DAgger and run benchmark CLIs on the scripted
client, then live runs on the engine with the AlphaDefect teacher."""

import copy
import json
import math
import random
import struct
import sys
from typing import Any

import pytest

from spire_halo.env.engine import EngineCommand, Sts2EngineClient
from spire_halo.env.localization import LocalizationCatalog
from spire_halo.env.lockstep import Move, play_lockstep
from spire_halo.env.observation import find_hidden_keys, serialize_observation
from spire_halo.env.pool import SpireEnvPool
from spire_halo.env.prompts import RUN_SYSTEM_PROMPTS, SYSTEM_PROMPTS, render_observation_prompt
from spire_halo.env.protocol import DecisionKind, EngineError, parse_frame_header
from spire_halo.env.run_adapter import FLOOR_SCALE, SpireRunEnv, compute_run_reward
from spire_halo.env.run_observation import build_run_legal_actions, build_run_observation, extract_visible_map_rooms
from spire_halo.evaluation import run_benchmark
from spire_halo.evaluation.offline_eval import read_eval_rows, validate_eval_row
from spire_halo.evaluation.seeds import RUN_EVAL_PREFIX, RUN_TRAIN_PREFIX, build_run_seeds
from spire_halo.policies.expert_teacher import AlphaDefectTeacher, MockTeacherScorer, build_teacher
from spire_halo.policies.moves import TeacherPolicy
from spire_halo.scripts import colab_canary, collect_dagger_data, export_run_data
from spire_halo.tests.test_colab_canary import _eval_row, _grpo_row, tiny_model, tokenizer  # noqa: F401
from spire_halo.tests.test_engine_client import FAKE_ENGINE
from spire_halo.tests.test_spire_env import CATALOG, _raw_state, live_engine
from spire_halo.tests.test_teacher_distillation import live_teacher
from spire_halo.training.distill_dataset import DistillOptions
from spire_halo.training.distill_loss import collate_examples, soft_target_loss_sums, step_token_counts
from spire_halo.training.distill_targets import (
    GRPO_ROW_KEYS,
    DistillExample,
    build_kl_targets,
    read_jsonl,
    teacher_probs_from_rewards,
)
from spire_halo.training.episode_rows import build_episode_rows, grpo_and_sft_rows, in_scope
from spire_halo.training.sampling import (
    apply_sampling,
    compute_sample_weight,
    deduplicate_kl_rows,
    downsample_trivial_rows,
    row_entropy,
)
from spire_halo.training.soft_distill import SoftDistillConfig

torch = pytest.importorskip("torch")

RUN_CATALOG = LocalizationCatalog(
    {
        **CATALOG.tables,
        "cards": {**CATALOG.tables["cards"], "BASH.title": "Bash", "BLUDGEON.title": "Bludgeon"},
        "relics": {
            **CATALOG.tables["relics"],
            "LAVA_ROCK.title": "Lava Rock",
            "LAVA_ROCK.description": "The boss drops [gold]2[/gold] relics.",
            "ANCHOR.title": "Anchor",
        },
        "events": {
            "THIS_OR_THAT.pages.INITIAL.options.PLAIN.title": "This",
            "THIS_OR_THAT.pages.INITIAL.options.PLAIN.description": "Lose [red]{HpLoss}[/red] HP.",
        },
        "rest_site_ui": {"OPTION_HEAL.name": "Rest", "OPTION_SMITH.name": "Smith"},
    }
)
DECK = [
    *[{"id": "STRIKE_IRONCLAD", "up": 0, "cost": 1}] * 5,
    *[{"id": "DEFEND_IRONCLAD", "up": 0, "cost": 1}] * 4,
    {"id": "BASH", "up": 0, "cost": 2},
    {"id": "BASH", "up": 1, "cost": 2},
]
RUN_INFO = {
    "act": 0,
    "map": [[0, 3, "Ancient", [0, 2]], [1, 0, "Monster", [0]], [1, 2, "RestSite", [2]], [2, 0, "Elite", []]],
    "acts": [{"id": "OVERGROWTH", "boss": "SECRET_BOSS", "normal": ["HIDDEN_FIGHT"], "events": ["HIDDEN_EVENT"]}],
    "rng": {"rewards": 4},
}
ACT2_RUN_INFO = {**RUN_INFO, "act": 1, "map": [[1, 0, "Shop", []], [1, 2, "Treasure", []]]}
ALL_RUN_CHOICES = [
    ["map", 1, 0],
    ["map", 1, 2],
    ["event", "THIS_OR_THAT.pages.INITIAL.options.PLAIN"],
    ["event", "NEOW.pages.INITIAL.options.LAVA_ROCK"],
    ["reward", "GOLD", 25],
    ["reward", "POTION", "FIRE_POTION"],
    ["reward", "RELIC", "ANCHOR"],
    ["reward", "CARDS", ["BLUDGEON", "BASH+"]],
    ["leave"],
    ["cancel"],
    ["potion", "FIRE_POTION", None],
    ["discard_potion", "FIRE_POTION"],
    ["card_reward", "BLUDGEON", 1],
    ["card_alt", "ALT:SKIP"],
    ["bundle", 0],
    ["rest", "HEAL"],
    ["buy", "CARD", "BASH+", 75],
    ["buy", "REMOVAL", None, 100],
    ["relic", "ANCHOR"],
    ["skip_relic"],
    ["cell", 1, 2, 0],
    ["select", "STRIKE_IRONCLAD", 0, 0],
    ["select", "STRIKE_IRONCLAD", 0, 1],
    ["confirm"],
]
EXPECTED_RUN_ACTIONS = [
    "Go to Monster (row 1, col 0)",
    "Go to Rest Site (row 1, col 2)",
    "Choose This: Lose {HpLoss} HP.",
    "Choose Lava Rock: The boss drops 2 relics.",
    "Take 25 gold",
    "Take potion Fire Potion",
    "Take relic Anchor (option 6)",
    "Open card reward (Bludgeon, Bash+)",
    "Leave / proceed",
    "Cancel selection",
    "Use Fire Potion",
    "Discard Fire Potion",
    "Take card Bludgeon+",
    "Skip card reward",
    "Take bundle 1",
    "Rest site: Rest",
    "Buy card Bash+ for 75 gold",
    "Buy a card removal for 100 gold",
    "Take relic Anchor (option 18)",
    "Skip relic",
    "Pick cell (1, 2) with tool 0",
    "Select Strike (copy 1)",
    "Select Strike (copy 2)",
    "Confirm selection",
]


def _frame(act: int = 0, floor: int = 1, *, in_combat: bool = False, actions: int = 2, done: bool = False) -> bytes:
    header = [0] * 34
    decision = DecisionKind.COMBAT if in_combat else DecisionKind.GAME_OVER if done else DecisionKind.MAP
    header[:12] = [28, decision, 0, actions, int(done), 0, act, floor, 60, 80, 0, int(in_combat)]
    return struct.pack("<34i", *header)


def _run_state(decision: str, choices: list[list[Any]], **run: Any) -> dict[str, Any]:
    record = {"act": 0, "floor": 1, "room": "Event", "coord": [0, 3], "hp": 60, "max_hp": 80, "gold": 99}
    record |= {"deck": DECK, "relics": ["BURNING_BLOOD"], "potions": ["FIRE_POTION", None], "potion_slots": 2}
    state = {"decision": decision, "over": False, "won": False, "in_combat": False, "rng_counters": {"Shuffle": 9}}
    return state | {"run": record | run, "choices": choices}


def _header(act: int = 0, floor: int = 1) -> Any:
    return parse_frame_header(_frame(act, floor))


def _act1_script(*, ending: str = "act2") -> list[tuple[bytes, dict[str, Any]]]:
    """Neow, the map, a combat, rewards, a rest site, then Act 2's map (`act2`) or a death (`death`) or a win (`win`)."""
    script = [
        (_frame(), _run_state("Event", [["event", "NEOW.pages.INITIAL.options.LAVA_ROCK"], ["event", "X.options.Y"]])),
        (_frame(), _run_state("Map", [["map", 1, 0], ["map", 1, 2]], relics=["BURNING_BLOOD", "LAVA_ROCK"])),
        (_frame(0, 2, in_combat=True, actions=7), _raw_state()),
        (_frame(0, 2), _run_state("Rewards", [["reward", "GOLD", 15], ["leave"]], floor=2, room="Monster")),
        (_frame(0, 3), _run_state("RestSite", [["rest", "HEAL"], ["rest", "SMITH"]], floor=3, room="RestSite")),
    ]
    act2 = _run_state("Map", [["map", 1, 0], ["map", 1, 2]], act=1, floor=4, deck=[*DECK, DECK[-1]])
    if ending == "ancient":
        script.append((_frame(1, 4), _run_state("Event", [["event", "A.options.B"], ["event", "A.options.C"]], act=1)))
    if ending in ("act2", "win", "ancient"):
        script.append((_frame(1, 4), act2))
    if ending == "win":
        script.append(
            (_frame(1, 5, done=True, actions=0), {**_run_state("GameOver", [], floor=5), "over": True, "won": True})
        )
    if ending == "death":
        script.append((_frame(0, 3, done=True, actions=0), {**_run_state("GameOver", [], floor=3), "over": True}))
    return script


class FakeRunClient:
    """Plays a fixed script of (frame, state) pairs whatever actions it is sent, and records every request."""

    def __init__(self, script: list[tuple[bytes, dict[str, Any]]], *, fail_at_step: int | None = None) -> None:
        self.script, self.fail_at_step = script, fail_at_step
        self.position, self.requests, self.closed = 0, [], False

    def reset_run(self, character: str, ascension: int, seed: str, **flags: Any) -> bytes:
        self.requests.append(("reset_run", character, ascension, seed, flags))
        self.position = 0
        return self.script[0][0]

    def step(self, action: int, *, auto_single: bool = False) -> bytes:
        self.requests.append(("step", action, auto_single))
        if self.position + 1 == self.fail_at_step:
            raise EngineError("refused")
        self.position += 1
        return self.script[self.position][0]

    def state(self) -> dict[str, Any]:
        return copy.deepcopy(self.script[self.position][1])

    def run_info(self) -> dict[str, Any]:
        self.requests.append(("run_info",))
        # Like the engine, a new act's map is drawn by its first map screen; before it runinfo still shows the old one.
        frame, state = self.script[self.position]
        return ACT2_RUN_INFO if parse_frame_header(frame).act and state["decision"] == "Map" else RUN_INFO

    def open_sibling(self) -> "FakeRunClient":
        return FakeRunClient(self.script, fail_at_step=self.fail_at_step)

    def close(self) -> None:
        self.closed = True


def _run_env(script: list[tuple[bytes, dict[str, Any]]] | None = None, **settings: Any) -> SpireRunEnv:
    return SpireRunEnv(client=FakeRunClient(script or _act1_script()), catalog=RUN_CATALOG, **settings)


# --- The run observation: anti-leak, the deck multiset, every non-combat choice, map labels ---


def test_visible_map_rooms_read_the_current_map_and_never_the_drawn_encounters():
    rooms = extract_visible_map_rooms(RUN_INFO)
    assert rooms == {(0, 3): "Ancient", (1, 0): "Monster", (1, 2): "RestSite", (2, 0): "Elite"}
    assert not {"HIDDEN_FIGHT", "HIDDEN_EVENT", "SECRET_BOSS"} & set(json.dumps(list(rooms.values())).split('"'))
    assert extract_visible_map_rooms({}) == {}
    with pytest.raises(ValueError, match="runinfo map entry"):
        extract_visible_map_rooms({"map": [[1, 2]]})


def test_a_screen_outside_combat_shows_the_deck_as_a_multiset_and_hides_the_rng():
    raw = _run_state("Map", [["map", 1, 0], ["map", 1, 2]], deck=list(reversed(DECK)))
    observation = build_run_observation(raw, catalog=RUN_CATALOG, spec={"character": "IRONCLAD"}, header=_header(0, 1))
    assert find_hidden_keys(observation) == [] and "Shuffle" not in json.dumps(observation)
    assert (observation["act"], observation["floor"], observation["in_combat"], observation["room"]) == (
        1,
        1,
        False,
        "Event",
    )
    assert observation["deck_count"] == 11 and sum(card["count"] for card in observation["deck_cards"]) == 11
    assert [(card["name"], card["count"]) for card in observation["deck_cards"]] == [
        ("Bash", 1),
        ("Bash+", 1),
        ("Defend", 4),
        ("Strike", 5),
    ]
    # The deck's order never reaches the observation.
    forward = build_run_observation(
        _run_state("Map", [["map", 1, 0], ["map", 1, 2]]),
        catalog=RUN_CATALOG,
        spec={"character": "IRONCLAD"},
        header=_header(0, 1),
    )
    assert json.dumps(forward) == json.dumps(observation)
    assert observation["relics"] == [{"id": "BURNING_BLOOD", "name": "Burning Blood"}]
    assert observation["potions"] == [{"slot": 0, "id": "FIRE_POTION", "name": "Fire Potion"}]
    assert observation["potion_slots"] == 2 and observation["gold"] == 99
    assert [action["action"] for action in observation["actions"]] == ["Go to row 1, col 0", "Go to row 1, col 2"]


def test_every_non_combat_choice_kind_reads_as_one_localized_action():
    raw = _run_state("Shop", ALL_RUN_CHOICES)
    actions = build_run_legal_actions(raw, RUN_CATALOG, extract_visible_map_rooms(RUN_INFO))
    assert [action.action for action in actions] == EXPECTED_RUN_ACTIONS
    # One action per engine candidate, so a teacher's candidate probabilities map one to one.
    assert [action.engine_action_ids for action in actions] == [(index,) for index in range(len(ALL_RUN_CHOICES))]
    assert [list(action.raw_choice) for action in actions] == ALL_RUN_CHOICES
    assert build_run_legal_actions({**raw, "over": True}, RUN_CATALOG) == []
    observation = build_run_observation(raw, catalog=RUN_CATALOG, spec={"character": "IRONCLAD"}, header=_header())
    assert [action["id"] for action in observation["actions"]] == list(range(len(ALL_RUN_CHOICES)))
    unknown = build_run_legal_actions(_run_state("Event", [["event", "SOME.options.MYSTERY_DOOR"], ["Weird"]]))
    assert [action.action for action in unknown] == ["Choose Mystery Door", "Weird"]


def test_a_combat_in_a_run_is_the_combat_observation_with_the_act_and_floor():
    raw = _raw_state()
    header = parse_frame_header(_frame(1, 20, in_combat=True, actions=7))
    observation = build_run_observation(raw, catalog=RUN_CATALOG, spec={"character": "IRONCLAD"}, header=header)
    assert list(observation)[:4] == ["character", "decision", "act", "floor"]
    assert (observation["act"], observation["floor"], observation["gold"]) == (2, 20, 99)
    combat = serialize_observation(raw, RUN_CATALOG)
    assert {key: value for key, value in observation.items() if key not in ("act", "floor")} == combat
    assert find_hidden_keys(observation) == [] and "SEA_KICK_MOVE" not in json.dumps(observation)
    assert build_run_legal_actions(raw, RUN_CATALOG)[-1].action == "End turn"
    with pytest.raises(ValueError, match="no `run` record"):
        build_run_observation({"in_combat": False}, catalog=None, spec={"character": "IRONCLAD"}, header=header)


def test_run_prompts_render_cleanly_and_leave_combat_prompts_as_they_were():
    raw = _run_state("Map", [["map", 1, 0], ["map", 1, 2]])
    rooms = extract_visible_map_rooms(RUN_INFO)
    screen = build_run_observation(
        raw, catalog=RUN_CATALOG, spec={"character": "IRONCLAD"}, header=_header(), map_rooms=rooms
    )
    system, user = render_observation_prompt(screen, mode="compact")
    assert system["content"] == RUN_SYSTEM_PROMPTS["compact"]
    assert user["content"] == "\n".join(
        [
            "IRONCLAD Map act 1 floor 1 room Event",
            "hp 60/80 gold 99 over 0 won 0",
            "relics: Burning Blood",
            "potions 1/2: 0 Fire Potion",
            "deck 11: Bash(2), Bash+(2), Defend(1) x4, Strike(1) x5",
            "actions:",
            "0 Go to Monster (row 1, col 0)",
            "1 Go to Rest Site (row 1, col 2)",
        ]
    )
    assert json.loads(render_observation_prompt(screen)[1]["content"]) == screen
    assert render_observation_prompt(screen)[0]["content"] == RUN_SYSTEM_PROMPTS["json"]
    header = parse_frame_header(_frame(0, 2, in_combat=True, actions=7))
    fight = build_run_observation(_raw_state(), catalog=RUN_CATALOG, spec={"character": "IRONCLAD"}, header=header)
    text = render_observation_prompt(fight, mode="compact")[1]["content"]
    plain = render_observation_prompt(serialize_observation(_raw_state(), RUN_CATALOG), mode="compact")
    assert text.splitlines()[0] == "IRONCLAD Combat act 1 floor 2 round 2 turn 2"
    assert text.splitlines()[1:] == plain[1]["content"].splitlines()[1:]
    assert plain[0]["content"] == SYSTEM_PROMPTS["compact"] and "act" not in plain[1]["content"].splitlines()[0]


# --- SpireRunEnv on a scripted client ---


def test_a_run_resets_with_every_full_run_flag_and_refreshes_the_map_per_act():
    env = _run_env()
    observation = env.reset("S1", ascension=10, stop_after_act=None)
    client = env._client
    assert client.requests[0] == (
        "reset_run",
        "IRONCLAD",
        10,
        "S1",
        {
            "labels": False,
            "snapshots": True,
            "loop_cut": True,
            "obs_format": None,
            "route_summary": True,
            "auto_single": True,
        },
    )
    assert observation["actions"][0]["action"] == "Choose Lava Rock: The boss drops 2 relics."
    _, _, done, _ = env.step(0)
    assert not done and [a["action"] for a in env.legal_actions()] == [
        "Go to Monster (row 1, col 0)",
        "Go to Rest Site (row 1, col 2)",
    ]
    for _ in range(3):
        env.step(0)
    observation, reward, done, info = env.step(0)
    # Act 2 shares coordinates with Act 1 but draws its own rooms: the map is read again.
    assert [a["action"] for a in observation["actions"]] == [
        "Go to Shop (row 1, col 0)",
        "Go to Treasure (row 1, col 2)",
    ]
    assert client.requests.count(("run_info",)) == 2 and not done and reward == 0.0
    assert (info["act"], info["acts_cleared"], observation["deck_count"]) == (2, 1, 12)
    assert all(request[2] is True for request in client.requests if request[0] == "step")


def test_an_act_opening_on_an_event_still_labels_its_map_with_its_own_rooms():
    env = _run_env(_act1_script(ending="ancient"))
    env.reset("S")
    for _ in range(5):
        observation = env.step(0)[0]
    assert observation["decision"] == "Event" and observation["act"] == 2
    observation = env.step(0)[0]
    assert [a["action"] for a in observation["actions"]] == [
        "Go to Shop (row 1, col 0)",
        "Go to Treasure (row 1, col 2)",
    ]
    assert env._client.requests.count(("run_info",)) == 2


def test_stop_after_act_ends_the_run_as_an_act_clear():
    env = _run_env()
    env.reset(7, stop_after_act=0)
    for _ in range(4):
        assert env.step(1)[2] is False
    observation, reward, done, info = env.step(1)
    assert done and info["act_cleared"] and info["victory"] and not info["run_won"] and not info["defeat"]
    assert info["acts_cleared"] == 1 and info["seed"] == "SEED_7" and observation["actions"] == []
    assert reward == pytest.approx(
        compute_run_reward(acts_cleared=1, won=False, target_reached=True, floor=4, hp=60, max_hp=80)
    )
    assert reward == pytest.approx(1.0 + 60 / 80) and env.legal_actions() == []
    with pytest.raises(RuntimeError, match="run is over"):
        env.step(0)


@pytest.mark.parametrize(("ending", "won"), [("death", False), ("win", True)])
def test_a_finished_run_pays_floor_progress_on_defeat_and_acts_plus_hp_on_victory(ending, won):
    env = _run_env(_act1_script(ending=ending))
    env.reset("S", stop_after_act=None)
    done, steps = False, 0
    while not done:
        _, reward, done, info = env.step(0)
        steps += 1
    assert info["run_won"] is won and info["victory"] is won and info["defeat"] is not won and info["steps"] == steps
    if won:
        assert info["acts_cleared"] == 2 and reward == pytest.approx(2 * 1.0 + 2.0 + 60 / 80)
    else:
        assert info["acts_cleared"] == 0 and reward == pytest.approx(3 / FLOOR_SCALE)


def test_a_run_refuses_bad_ids_charges_invalid_replies_and_ends_when_stuck():
    env = _run_env(max_invalid_actions=2)
    with pytest.raises(RuntimeError, match="reset"):
        env.legal_actions()
    env.reset("S")
    with pytest.raises(ValueError, match="outside the 2 legal actions"):
        env.step(2)
    with pytest.raises(ValueError, match="int id"):
        env.step(True)
    assert env.record_invalid_action("parse_error")[2] is False
    # A valid step clears the streak: slips spread over a long run do not end it.
    env.step(0)
    assert env.record_invalid_action("parse_error")[2] is False
    observation, reward, done, info = env.record_invalid_action("parse_error")
    assert done and info["invalid_terminated"] and info["defeat"] and info["invalid_action_reason"] == "parse_error"
    assert info["invalid_actions"] == 3 and observation["actions"] == [] and env.observation["actions"] == []
    assert reward == pytest.approx(1 / FLOOR_SCALE)
    stuck = _run_env([_act1_script()[0], (_frame(), _run_state("Event", []))])
    stuck.reset("S")
    _, _, done, info = stuck.step(0)
    assert done and info["stuck"] and info["defeat"] and not info["truncated"]
    capped = _run_env(max_steps=2)
    capped.reset("S")
    capped.step(0)
    observation, _, _, info = capped.step(0)
    assert info["truncated"] is True and observation["actions"] == []


def test_an_engine_error_mid_step_leaves_no_run_steppable():
    env = SpireRunEnv(client=FakeRunClient(_act1_script(), fail_at_step=2), catalog=RUN_CATALOG)
    env.reset("S")
    env.step(0)
    with pytest.raises(EngineError):
        env.step(0)
    with pytest.raises(RuntimeError, match="no run is going"):
        env.legal_actions()
    with pytest.raises(ValueError, match="0-based act index"):
        env.reset("S", stop_after_act=-1)


def test_run_envs_pool_and_play_in_lockstep_as_combat_envs_do():
    base = _run_env(obs_format=28, auto_single=False, max_steps=40)
    with SpireEnvPool(base, 3) as pool:
        siblings = pool.envs[1:]
        assert all(isinstance(env, SpireRunEnv) for env in siblings)
        assert all((env.obs_format, env.auto_single, env.max_steps) == (28, False, 40) for env in siblings)
        assert all(env._client is not base._client for env in siblings)
    assert all(env._client.closed for env in siblings) and not base._client.closed
    finished: list[tuple[int, float, dict[str, Any]]] = []
    resets = [{"seed": f"R{index}", "stop_after_act": 0} for index in range(5)]
    teacher = TeacherPolicy(MockTeacherScorer(seed=1))
    play_lockstep(
        _run_env(), resets, teacher.moves, lambda ep, r, info: finished.append((ep.index, r, info)), batch_size=2
    )
    assert sorted(index for index, _, _ in finished) == list(range(5))
    assert all(info["act_cleared"] and reward > 1.0 for _, reward, info in finished)
    with pytest.raises(ValueError, match="moves for"):
        play_lockstep(_run_env(), resets[:1], lambda live: [], lambda *_: None)
    with pytest.raises(ValueError, match="need a reset"):
        play_lockstep(_run_env(), [], teacher.moves, lambda *_: None)


def test_an_invalid_move_is_charged_not_stepped():
    finished = []
    moves = iter([Move(None, "parse_error"), Move(None, "illegal_action_id"), Move(None, "parse_error")])
    play_lockstep(_run_env(), [{"seed": "S"}], lambda live: [next(moves)], lambda e, r, i: finished.append(i))
    assert finished[0]["invalid_terminated"] and finished[0]["steps"] == 0


def test_the_engine_client_sends_full_run_flags_only_when_asked(tmp_path):
    command = EngineCommand(argv=(sys.executable, "-I", str(FAKE_ENGINE)))
    with Sts2EngineClient(command, timeout_s=5.0) as client:
        plain = json.loads(client.reset_run("IRONCLAD", 10, "S1"))
        assert set(plain) == {"op", "mode", "character", "ascension", "seed", "labels", "snapshots"}
        full = json.loads(
            client.reset_run("IRONCLAD", 10, "S1", obs_format=28, route_summary=True, auto_single=True, loop_cut=True)
        )
        assert (full["obs_format"], full["route_summary"], full["auto_single"], full["loop_cut"]) == (
            28,
            True,
            True,
            True,
        )
        assert json.loads(client.step(3)) == {"op": "step", "action": 3}
        assert json.loads(client.step(3, auto_single=True)) == {"op": "step", "action": 3, "auto_single": True}
        assert "auto_single" not in json.loads(client.reset_combat({"seed": "S"}))
        assert json.loads(client.reset_combat({"seed": "S"}, auto_single=True))["auto_single"] is True
        assert client.run_info() == {"op": "runinfo"}


def test_run_seeds_keep_train_and_eval_apart():
    assert build_run_seeds(RUN_TRAIN_PREFIX, 2, split="train") == ("RUN_TRAIN_0000", "RUN_TRAIN_0001")
    assert build_run_seeds(RUN_EVAL_PREFIX, 1, split="eval", start=7) == ("EVAL_RUN_A10_0007",)
    for prefix, split in ((RUN_TRAIN_PREFIX, "eval"), (RUN_EVAL_PREFIX, "train"), ("EVAL", "train")):
        with pytest.raises(ValueError, match="only eval seeds"):
            build_run_seeds(prefix, 1, split=split)
    with pytest.raises(ValueError, match="count >= 1"):
        build_run_seeds(RUN_TRAIN_PREFIX, 0, split="train")


# --- Sampling: dedup, trivial downsampling, entropy weights ---


def _kl_row(index: int, probs: list[float], **meta: Any) -> dict[str, Any]:
    return _grpo_row(index, probs) | meta


def test_row_entropy_and_sample_weight():
    assert row_entropy([1.0, 0.0]) == 0.0 and row_entropy([0.5, 0.5]) == pytest.approx(math.log(2))
    assert (
        compute_sample_weight([0.5, 0.5]) == 1.0 and compute_sample_weight([1.0, 0.0], entropy_weight_alpha=3.0) == 1.0
    )
    assert compute_sample_weight([0.5, 0.5], entropy_weight_alpha=2.0) == pytest.approx(1.0 + 2.0 * math.log(2))
    for alpha in (-0.1, math.inf, math.nan):
        with pytest.raises(ValueError, match="entropy_weight_alpha"):
            compute_sample_weight([1.0], entropy_weight_alpha=alpha)


def test_dedup_merges_identical_prompts_by_their_exact_count_weighted_mean():
    rows = [
        _kl_row(0, [0.2, 0.8], in_combat=True),
        _kl_row(1, [0.5, 0.5]),
        _kl_row(0, [0.6, 0.4], in_combat=True),
        _kl_row(0, [0.1, 0.9], count=2),
        {**_kl_row(1, [0.3, 0.7]), "completions": [[{"role": "assistant", "content": "a"}]] * 2},
    ]
    merged, stats = deduplicate_kl_rows(rows)
    assert stats == {"rows_in": 5, "rows_out": 3, "dedup_dropped": 2}
    assert [row["prompt"] for row in merged] == [rows[0]["prompt"], rows[1]["prompt"], rows[4]["prompt"]]
    assert merged[0]["count"] == 4 and merged[0]["in_combat"] is True
    assert merged[0]["rewards"] == pytest.approx([(0.2 + 0.6 + 2 * 0.1) / 4, (0.8 + 0.4 + 2 * 0.9) / 4], abs=1e-15)
    # A row with no duplicate keeps its rewards bit for bit.
    assert merged[1]["rewards"] == [0.5, 0.5] and merged[1]["count"] == 1 and rows[0]["rewards"] == [0.2, 0.8]
    with pytest.raises(ValueError, match="different numbers"):
        deduplicate_kl_rows([_kl_row(0, [1.0, 0.0]), {**_kl_row(0, [1.0, 0.0]), "rewards": [0.5, 0.25, 0.25]}])
    with pytest.raises(ValueError, match="probabilit"):
        deduplicate_kl_rows([_kl_row(0, [-0.5, -0.7])])
    with pytest.raises(ValueError, match="count"):
        deduplicate_kl_rows([_kl_row(0, [1.0, 0.0], count=0)])


def test_downsampling_keeps_every_pivotal_and_macro_row_and_a_seeded_share_of_trivial_ones():
    pivotal = [_kl_row(i, [0.6, 0.4], in_combat=True) for i in range(4)]
    macro = [_kl_row(i, [0.99, 0.01], in_combat=False) | {"tag": i} for i in range(4)]
    trivial = [
        {**_kl_row(i % 8, [0.995, 0.005], in_combat=True), "prompt": [{"role": "user", "content": f"t{i}"}]}
        for i in range(400)
    ]
    rows = pivotal + macro + trivial
    kept, stats = downsample_trivial_rows(rows, trivial_keep_prob=0.25, seed=3)
    assert all(row in kept for row in pivotal + macro)
    assert stats["pivotal_rows"] == 4 and stats["macro_rows"] == 4 and stats["trivial_rows"] == 400
    assert 60 <= 400 - stats["trivial_dropped"] <= 140 and len(kept) == 408 - stats["trivial_dropped"]
    # The draw is per row, not per position: shuffled input keeps the same rows, and the same seed the same ones.
    shuffled = rows[:]
    random.Random(0).shuffle(shuffled)
    again, _ = downsample_trivial_rows(shuffled, trivial_keep_prob=0.25, seed=3)
    assert sorted(map(json.dumps, again)) == sorted(map(json.dumps, kept))
    other, _ = downsample_trivial_rows(rows, trivial_keep_prob=0.25, seed=4)
    assert other != kept
    assert len(downsample_trivial_rows(rows, trivial_keep_prob=1.0)[0]) == 408
    assert len(downsample_trivial_rows(rows, trivial_keep_prob=0.0)[0]) == 8
    assert downsample_trivial_rows(rows, trivial_keep_prob=0.0, keep_non_combat=False)[1]["trivial_rows"] == 404
    with pytest.raises(ValueError, match="trivial_threshold"):
        downsample_trivial_rows(rows, trivial_threshold=0.0)
    with pytest.raises(ValueError, match="trivial_keep_prob"):
        downsample_trivial_rows(rows, trivial_keep_prob=1.5)


def test_apply_sampling_dedups_then_downsamples_and_leaves_rows_alone_by_default():
    rows = [_kl_row(0, [0.999, 0.001], in_combat=True)] * 3 + [_kl_row(1, [0.6, 0.4], in_combat=True)]
    untouched, stats = apply_sampling(rows)
    assert untouched == rows and stats == {"rows_in": 4, "dedup_dropped": 0, "trivial_dropped": 0, "rows_out": 4}
    sampled, stats = apply_sampling(rows, deduplicate=True, trivial_keep_prob=0.0)
    assert stats == {"rows_in": 4, "dedup_dropped": 2, "trivial_dropped": 1, "rows_out": 1}
    assert sampled[0]["rewards"] == [0.6, 0.4]


def _old_loss_sums(reply_logits: Any, batch: dict[str, Any]) -> dict[str, Any]:
    """`soft_target_loss_sums` as it was before sample weights, for the bit-identity check."""
    log_probs = torch.log_softmax(reply_logits.float(), dim=-1)
    labels, first, is_soft = batch["labels"], batch["first"], batch["is_soft"]
    rows = torch.arange(labels.shape[0])
    hard = labels != -100
    hard[rows, first] = hard[rows, first] & ~is_soft
    token_log_probs = log_probs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    action_log_probs = log_probs[rows, first].gather(-1, batch["action_tokens"])
    soft_ce = torch.where(is_soft, -(batch["teacher_probs"] * action_log_probs).sum(-1), 0.0)
    return {
        "loss_sum": -torch.where(hard, token_log_probs, 0.0).sum() + soft_ce.sum(),
        "terms": hard.sum().float() + is_soft.sum().float(),
    }


def _examples(weights: tuple[float, float]) -> list[DistillExample]:
    soft = [
        DistillExample((5, 6, 7), (11, 2), (10, 11, 12), (0.2, 0.5, 0.3), weights[0]),
        DistillExample((5, 9), (10, 2), (10, 11), (0.9, 0.1), weights[1]),
    ]
    return [*soft, DistillExample((5,), (13, 14, 2))]


def test_entropy_weights_scale_only_the_soft_terms_and_weight_one_is_bit_identical():
    logits = torch.randn(3, 3, 16, generator=torch.Generator().manual_seed(1))
    plain = collate_examples(_examples((1.0, 1.0)), pad_id=0, device="cpu")
    new, old = soft_target_loss_sums(logits, plain), _old_loss_sums(logits, plain)
    assert torch.equal(new["loss_sum"], old["loss_sum"]) and torch.equal(new["terms"], old["terms"])
    assert step_token_counts([_examples((1.0, 1.0))])["terms"] == 2 + 3 + 2
    weighted_batch = collate_examples(_examples((2.0, 0.5)), pad_id=0, device="cpu")
    weighted = soft_target_loss_sums(logits, weighted_batch)
    log_q = torch.log_softmax(logits, dim=-1)
    soft_ce = [
        -sum(p * log_q[0, 1, t] for p, t in zip((0.2, 0.5, 0.3), (10, 11, 12), strict=True)),
        -sum(p * log_q[1, 1, t] for p, t in zip((0.9, 0.1), (10, 11), strict=True)),
    ]
    expected = float(old["loss_sum"]) + (2.0 - 1.0) * float(soft_ce[0]) + (0.5 - 1.0) * float(soft_ce[1])
    assert float(weighted["loss_sum"]) == pytest.approx(expected, rel=1e-5)
    assert float(weighted["terms"]) == pytest.approx(float(old["terms"]) + 1.0 - 0.5)
    assert float(weighted["kl_sum"]) == pytest.approx(float(soft_target_loss_sums(logits, plain)["kl_sum"]))
    assert step_token_counts([_examples((2.0, 0.5))[:2], _examples((1.0, 1.0))[2:]])["terms"] == 2 + 2.5 + 3


def test_kl_targets_weigh_soft_rows_by_teacher_entropy_and_alpha_zero_weighs_one(tokenizer):  # noqa: F811
    rows = [_grpo_row(0, [0.5, 0.5]), _grpo_row(1, [0.9, 0.1]), _grpo_row(2, [0.3, 0.7], ["10", "1"])]
    assert [e.sample_weight for e in build_kl_targets(rows, tokenizer, max_prompt_length=512).examples] == [1.0] * 3
    examples = build_kl_targets(rows, tokenizer, max_prompt_length=512, entropy_weight_alpha=0.5).examples
    assert examples[0].sample_weight == pytest.approx(1.0 + 0.5 * math.log(2))
    assert examples[1].sample_weight == pytest.approx(1.0 + 0.5 * row_entropy([0.9, 0.1]))
    assert not examples[2].is_soft and examples[2].sample_weight == 1.0
    with pytest.raises(ValueError, match="entropy_weight_alpha"):
        build_kl_targets(rows, tokenizer, max_prompt_length=512, entropy_weight_alpha=-1.0)
    with pytest.raises(ValueError, match="entropy_weight_alpha"):
        SoftDistillConfig(model_name_or_path="m", entropy_weight_alpha=-0.5)
    with pytest.raises(ValueError, match="--loss ce"):
        SoftDistillConfig(model_name_or_path="m", loss_type="ce", entropy_weight_alpha=0.5)
    assert SoftDistillConfig(model_name_or_path="m").entropy_weight_alpha == 0.0


def test_the_canary_passes_the_entropy_weight_to_training(tiny_model, tmp_path, monkeypatch):  # noqa: F811
    seen = {}

    def fake_distill(train, out_dir, config, **_):
        seen["alpha"] = config.entropy_weight_alpha
        raise SystemExit(0)

    monkeypatch.setattr(colab_canary, "run_soft_distill", fake_distill)
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(json.dumps(_eval_row(0, [0.7, 0.3])) + "\n")
    argv = ["--model", str(tiny_model), "--train-data", "x", "--eval-data", str(eval_path), "--out-dir", str(tmp_path)]
    with pytest.raises(SystemExit):
        colab_canary.main(["--local-reference", *argv, "--skip-baseline-eval", "--entropy-weight-alpha", "0.75"])
    assert seen["alpha"] == 0.75


# --- Episode rows ---


def test_episode_rows_skip_forced_and_out_of_scope_states_and_carry_in_combat():
    teacher = MockTeacherScorer(seed=0)
    header = parse_frame_header(_frame(0, 2, in_combat=True, actions=7))
    fight = build_run_observation(_raw_state(), catalog=RUN_CATALOG, spec={"character": "IRONCLAD"}, header=header)
    screen = build_run_observation(
        _run_state("Map", ALL_RUN_CHOICES[:2]), catalog=RUN_CATALOG, spec={"character": "IRONCLAD"}, header=_header()
    )
    forced = {**screen, "actions": screen["actions"][:1]}
    legal = [
        build_run_legal_actions(_raw_state(), RUN_CATALOG),
        build_run_legal_actions(_run_state("Map", ALL_RUN_CHOICES[:2])),
    ]
    dists = [teacher.score(b"", [a.__dict__ for a in actions]) for actions in legal]
    forced_dist = teacher.score(b"", [legal[1][0].__dict__])
    decisions = [(0, fight, dists[0]), (1, screen, dists[1]), (2, forced, forced_dist)]
    reset = {"seed": "S", "character": "IRONCLAD", "ascension": 10}
    options = DistillOptions(prompt_mode="compact")
    kl, evals = build_episode_rows(decisions, reset, options, index=0)
    assert [row["in_combat"] for row in kl] == [True, False] and len(evals) == 2
    assert [row["encounter"] for row in evals] == ["run_act1_Combat", "run_act1_Map"]
    for row in evals:
        validate_eval_row(row)
    assert build_episode_rows(decisions, reset, options, index=0, scope="macro_only")[0] == [kl[1]]
    assert build_episode_rows(decisions, reset, options, index=0, scope="combat_only")[0] == [kl[0]]
    assert in_scope("all", {}) and in_scope("macro_only", {"in_combat": False}) and not in_scope("combat_only", {})
    shuffled = DistillOptions(prompt_mode="compact", shuffle_actions=True, seed=5)
    assert build_episode_rows(decisions, reset, shuffled, index=3) == build_episode_rows(
        decisions, reset, shuffled, index=3
    )
    grpo, sft = grpo_and_sft_rows([*kl, _kl_row(0, [0.5, 0.5])])
    assert len(grpo) == 2 and all(set(row) == GRPO_ROW_KEYS for row in grpo) and len(sft) == 3
    assert sft[2]["messages"][-1]["content"] == "0"


# --- The CLIs on the scripted client ---


@pytest.fixture
def scripted_engine(monkeypatch):
    """Every SpireRunEnv the scripts open plays `_act1_script` with the run catalog."""
    scripts = {"ending": "act2"}

    def factory(**settings: Any) -> SpireRunEnv:
        return SpireRunEnv(
            client=FakeRunClient(_act1_script(ending=scripts["ending"])), catalog=RUN_CATALOG, **settings
        )

    for module in (export_run_data, collect_dagger_data, run_benchmark):
        monkeypatch.setattr(module, "SpireRunEnv", factory)
    return scripts


def test_export_run_data_writes_every_file_and_filters_runs(scripted_engine, tmp_path, capsys):
    out = tmp_path / "act1"
    argv = ["--teacher", "mock", "--num-runs", "3", "--batch-size", "2", "--stop-after-act", "0", "--deduplicate"]
    assert export_run_data.main([*argv, "--out-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert (
        summary["runs_played"] == summary["runs_kept"] == summary["act1_clears"] == 3
        and summary["full_victories"] == 0
    )
    assert summary["decisions_raw"] == 15 and summary["mean_floor"] == 4
    # Three runs of the same script: dedup leaves one row per state, five states with two or more actions.
    assert summary["dedup_dropped"] == 10 and summary["kl_rows"] == summary["decisions_kept"] == 5
    kl = read_jsonl(out / "kl_distill.jsonl")
    assert all(row["count"] == 3 for row in kl) and [row["in_combat"] for row in kl].count(True) == 1
    for row in kl:
        assert math.fsum(teacher_probs_from_rewards(row["rewards"])) == pytest.approx(1.0)
    assert len(read_eval_rows(out / "eval_decisions.jsonl")) == summary["eval_rows"] == 15
    assert all(
        set(row) == GRPO_ROW_KEYS | {"metadata"} and row["metadata"]["seed"]
        for row in read_jsonl(out / "grpo_distill.jsonl")
    )
    assert len(read_jsonl(out / "sft_distill.jsonl")) == 5 and summary["config"]["seeds"][0] == "RUN_TRAIN_0000"
    assert "runs_kept=3" in capsys.readouterr().out
    scripted_engine["ending"] = "death"
    dead = tmp_path / "dead"
    assert export_run_data.main(["--teacher", "mock", "--only-wins", "--out-dir", str(dead)]) == 0
    summary = json.loads((dead / "summary.json").read_text())
    assert summary["runs_played"] == 1 and summary["runs_kept"] == 0 and summary["kl_rows"] == 0
    scripted_engine["ending"] = "act2"
    macro = tmp_path / "macro"
    args = ["--teacher", "mock", "--min-act-reached", "2", "--stop-after-act", "0", "--out-dir", str(macro)]
    assert export_run_data.main(args) == 0 and json.loads((macro / "summary.json").read_text())["runs_kept"] == 0
    assert (
        export_run_data.main([*args[:2], "--scope", "macro_only", "--stop-after-act", "0", "--out-dir", str(macro)])
        == 0
    )
    assert all(not row["in_combat"] for row in read_jsonl(macro / "kl_distill.jsonl"))


@pytest.mark.parametrize(
    "bad",
    [
        ["--seed-prefix", "EVAL_RUN_A10"],
        ["--num-runs", "0"],
        ["--trivial-keep-prob", "2"],
        ["--ckpt", "x"],
        ["--stop-after-act", "-1"],
    ],
)
def test_export_run_data_refuses_bad_flags(bad, tmp_path):
    with pytest.raises(SystemExit):
        export_run_data.main(["--teacher", "mock", *bad, "--out-dir", str(tmp_path)])


def test_dagger_labels_every_state_the_student_visits(scripted_engine, tmp_path):
    out = tmp_path / "dagger"
    argv = ["--policy", "random", "--teacher", "mock", "--mode", "run", "--stop-after-act", "0", "--num-episodes", "2"]
    argv += ["--batch-size", "2"]
    assert collect_dagger_data.main([*argv, "--out-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["episodes"] == 2 and summary["student_decisions"] == 10 and summary["act1_clears"] == 2
    assert summary["rows_written"] == 10 and 0.0 <= summary["teacher_agreement"] <= 1.0
    assert len(read_eval_rows(out / "eval_decisions.jsonl")) == 10
    strays = tmp_path / "strays"
    assert (
        collect_dagger_data.main([*argv, "--only-disagreements", "--min-regret", "0.05", "--out-dir", str(strays)])
        == 0
    )
    filtered = json.loads((strays / "summary.json").read_text())
    # The same seeds play the same states, and only the disagreements (at least 0.05 regret each) are kept.
    assert filtered["teacher_agreement"] == summary["teacher_agreement"] and filtered["mean_regret"] > 0.0
    assert 0 < filtered["rows_written"] <= round(10 * (1.0 - summary["teacher_agreement"]))
    assert filtered["rows_written"] == filtered["eval_rows"]
    with pytest.raises(SystemExit):
        collect_dagger_data.main(["--mode", "combat", "--stop-after-act", "0", "--out-dir", str(out)])
    with pytest.raises(SystemExit):
        collect_dagger_data.main(["--mode", "run", "--seed-prefix", "EVAL_X", "--out-dir", str(out)])


def test_dagger_regret_is_the_top_probability_given_up():
    dist = MockTeacherScorer(seed=0).score(
        b"", [{"id": 0, "action": "a", "engine_action_ids": (0,)}, {"id": 1, "action": "b", "engine_action_ids": (1,)}]
    )
    best = dist.best_action_id
    assert collect_dagger_data.teacher_regret(dist, best) == 0.0
    assert collect_dagger_data.teacher_regret(dist, 1 - best) == pytest.approx(
        max(dist.action_probs) - min(dist.action_probs)
    )
    assert collect_dagger_data.teacher_regret(dist, None) == max(dist.action_probs)


def test_run_benchmark_scores_a_student_on_eval_seeds_only(scripted_engine, tmp_path, capsys):
    out = tmp_path / "bench.json"
    argv = ["--policy", "mock", "--prompt-mode", "compact", "--stop-after-act", "0", "--num-runs", "3"]
    assert run_benchmark.main([*argv, "--batch-size", "2", "--out", str(out)]) == 0
    summary = json.loads(out.read_text())
    assert summary["runs_played"] == 3 and summary["act1_clear_rate"] == 1.0 and summary["win_rate"] == 1.0
    assert summary["total_decisions"] == 15 and summary["parse_success_rate"] == 1.0
    assert [run["seed"] for run in summary["per_run"]] == [
        "EVAL_RUN_A10_0000",
        "EVAL_RUN_A10_0001",
        "EVAL_RUN_A10_0002",
    ]
    assert "act1_clears=3" in capsys.readouterr().out
    for bad in (["--seed-prefix", "RUN_TRAIN"], ["--policy", "random", "--ckpt", "x"], ["--num-runs", "0"]):
        with pytest.raises(SystemExit):
            run_benchmark.main(bad)
    with pytest.raises(ValueError, match="no run"):
        run_benchmark.summarize_runs([])


def test_the_teacher_builder_and_teacher_policy():
    assert isinstance(build_teacher("mock", seed=3), MockTeacherScorer)
    with pytest.raises(ValueError, match="teacher must be one of"):
        build_teacher("oracle")
    with pytest.raises(ValueError, match="temperature"):
        TeacherPolicy(MockTeacherScorer(), temperature=-1.0)


# --- Live: full runs on the engine with the AlphaDefect teacher ---


@pytest.fixture(scope="module")
def run_teacher() -> AlphaDefectTeacher:
    return AlphaDefectTeacher(mode="run")


@live_engine
@live_teacher
def test_live_the_teacher_clears_act_one_at_a10_with_a_drafted_deck(run_teacher):
    seed = build_run_seeds(RUN_TRAIN_PREFIX, 1, split="train")[0]
    with SpireRunEnv(obs_format=run_teacher.obs_format) as env:
        observation = env.reset(seed, ascension=10, stop_after_act=0)
        observations, done = [observation], False
        while not done:
            assert find_hidden_keys(observation) == [] and "rng_counters" not in json.dumps(observation)
            distribution = run_teacher.score(env.last_frame, env.legal_actions())
            assert math.fsum(distribution.action_probs) == pytest.approx(1.0, abs=1e-9)
            observation, reward, done, info = env.step(distribution.best_action_id)
            observations.append(observation)
    assert info["act_cleared"] and info["victory"] and info["acts_cleared"] == 1 and reward > 1.0
    assert observations[-1]["act"] == 2 and not info["stuck"] and not info["truncated"]
    screens = [obs for obs in observations if not obs["in_combat"]]
    fights = [obs for obs in observations if obs["in_combat"]]
    assert screens[0]["deck_count"] == 11 and screens[0]["relics"] == [
        {"id": "BURNING_BLOOD", "name": "Burning Blood"}
    ]
    assert max(obs["deck_count"] for obs in screens) > 11, "the teacher drafted no card in Act 1"
    assert max(len(obs["relics"]) for obs in screens) > 1 and fights
    actions = [action["action"] for obs in screens for action in obs["actions"]]
    assert any(text.startswith("Go to Monster") for text in actions) and any("Take card" in text for text in actions)
    for screen in (screens[1], fights[0]):
        system, user = render_observation_prompt(screen, mode="compact")
        assert system["content"] == RUN_SYSTEM_PROMPTS["compact"] and "act 1 floor" in user["content"]
        assert ("\ndeck " in user["content"]) is not screen["in_combat"]
        assert ("hand:" in user["content"]) is screen["in_combat"]
    # A run frame outside combat is refused by a combat-mode teacher.
    with SpireRunEnv(obs_format=run_teacher.obs_format) as env:
        env.reset(seed, stop_after_act=0)
        with pytest.raises(ValueError, match="combat-mode teacher"):
            run_teacher.score(env.last_frame, env.legal_actions(), mode="combat")


@live_engine
@live_teacher
def test_live_export_run_data_drafts_a_deck_and_writes_valid_rows(tmp_path):
    out = tmp_path / "live"
    argv = ["--teacher", "alphadefect", "--num-runs", "2", "--batch-size", "2", "--stop-after-act", "0"]
    assert export_run_data.main([*argv, "--deduplicate", "--trivial-keep-prob", "0.5", "--out-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["act1_clears"] == summary["runs_kept"] == 2 and summary["trivial_dropped"] > 0
    assert summary["macro_rows"] > 10 and summary["kl_rows"] == summary["decisions_kept"] > 50
    evals = read_eval_rows(out / "eval_decisions.jsonl")
    texts = [row["prompt"][1]["content"] for row in evals]
    decks = [
        int(line.split()[1].rstrip(":")) for text in texts for line in text.splitlines() if line.startswith("deck ")
    ]
    assert max(decks) > 11, "the teacher drafted no card in Act 1"
    assert any("Go to Monster" in text for text in texts) and any("Take card" in text for text in texts)
    for row in read_jsonl(out / "kl_distill.jsonl"):
        assert set(row) >= GRPO_ROW_KEYS and math.fsum(teacher_probs_from_rewards(row["rewards"])) == pytest.approx(
            1.0
        )


@live_engine
@live_teacher
def test_live_dagger_labels_a_students_a10_combats_with_the_teacher(tmp_path):
    out = tmp_path / "dagger"
    argv = ["--policy", "random", "--prompt-mode", "compact", "--teacher", "alphadefect", "--mode", "combat"]
    assert collect_dagger_data.main([*argv, "--num-episodes", "2", "--batch-size", "2", "--out-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["episodes"] == 2 and summary["rows_written"] > 0 and summary["teacher_agreement"] < 1.0
    # Combat mode plays one-action states too; only the real choices are scored and exported.
    assert summary["student_decisions"] == summary["rows_written"]
    kl = read_jsonl(out / "kl_distill.jsonl")
    assert len(kl) == summary["rows_written"] and all(row["in_combat"] for row in kl)
    for row in kl:
        assert math.fsum(teacher_probs_from_rewards(row["rewards"])) == pytest.approx(1.0)
        assert row["prompt"][0]["content"] == SYSTEM_PROMPTS["compact"]
    assert len(read_eval_rows(out / "eval_decisions.jsonl")) == len(kl)


@live_engine
def test_live_a_random_run_benchmark_plays_real_a10_runs(tmp_path):
    out = tmp_path / "bench.json"
    argv = ["--policy", "random", "--stop-after-act", "0", "--num-runs", "2", "--batch-size", "2", "--out", str(out)]
    assert run_benchmark.main(argv) == 0
    summary = json.loads(out.read_text())
    assert summary["runs_played"] == 2 and summary["total_decisions"] > 10 and summary["mean_floor"] >= 1
    assert all(run["seed"].startswith("EVAL_RUN_A10") for run in summary["per_run"])


@live_engine
@live_teacher
def test_live_act_two_map_moves_carry_act_two_rooms(run_teacher):
    seed = build_run_seeds(RUN_TRAIN_PREFIX, 1, split="train")[0]
    checked = set()
    with SpireRunEnv(obs_format=run_teacher.obs_format) as env:
        observation, done = env.reset(seed, stop_after_act=1), False
        while not done:
            if observation["decision"] == "Map" and observation["act"] not in checked:
                checked.add(observation["act"])
                fresh = extract_visible_map_rooms(env._client.run_info())
                for action in env.legal_actions():
                    _, row, col = action["raw_choice"]
                    assert action["action"].startswith(f"Go to {fresh[(row, col)]}".replace("RestSite", "Rest Site"))
            distribution = run_teacher.score(env.last_frame, env.legal_actions())
            observation, _, done, info = env.step(distribution.best_action_id)
    assert checked == {1, 2} and info["acts_cleared"] == 2 and info["act_cleared"]


class SnapshotClient(FakeRunClient):
    def __init__(self):
        super().__init__(_act1_script())
        self.slots = {}

    def snapshot(self, slot):
        self.slots[slot] = self.position
        return {"slot": slot}

    def restore(self, slot, *, first=None, **kwargs):
        self.position = self.slots[slot]
        if first is not None:
            return self.step(first)
        return self.script[self.position][0]

    def drop(self, slot):
        if slot is None:
            self.slots.clear()
        else:
            del self.slots[slot]
        return {"slots": len(self.slots)}


def test_restore_preserves_prefix_and_does_not_accumulate_branch_steps():
    env = SpireRunEnv(client=SnapshotClient(), catalog=RUN_CATALOG, max_steps=3, max_invalid_actions=2)
    env.reset("A")
    initial = env.step(0)[0]
    env.record_invalid_action()
    env.snapshot(4)
    for _ in range(2):
        assert env.restore(4, reseed=37) == initial
        _, _, done, info = env.record_invalid_action()
        assert done and info["invalid_terminated"] and info["invalid_actions"] == 2 and info["steps"] == 1
        env.restore(4, first=0)
        assert not env.record_invalid_action()[2]
        _, _, done, info = env.step(0)
        assert done and info["truncated"] and info["steps"] == 3 and info["invalid_actions"] == 2


def test_snapshot_lifetime_and_terminal_limits():
    client = SnapshotClient()
    env = SpireRunEnv(client=client, catalog=RUN_CATALOG, max_steps=2)
    env.reset("A")
    env.snapshot()
    env.step(0)
    env.snapshot(1)
    env.drop_snapshots(0)
    with pytest.raises(ValueError, match="no snapshot"):
        env.restore(0)
    assert env.restore(1, first=0)["actions"] == []
    assert not env.legal_actions()
    env.snapshot(2)
    env.restore(1)
    assert env.restore(2)["actions"] == []
    with pytest.raises(RuntimeError, match="terminal"):
        env.restore(2, first=0)
    env.reset("B")
    assert not client.slots
    with pytest.raises(ValueError, match="no snapshot"):
        env.restore(1)


def test_restore_map_prefix_after_changing_acts_and_replacing_a_slot():
    client = SnapshotClient()
    env = SpireRunEnv(client=client, catalog=RUN_CATALOG)
    env.reset("A")
    env.snapshot(7)
    first_map = env.step(0)[0]
    env.snapshot(7)
    for _ in range(4):
        env.step(0)
    # The current map is for the next act. All visible rooms from the saved
    # position must still be available without another engine map lookup.
    client.run_info = lambda: pytest.fail("lost the saved map")
    assert env.restore(7) == first_map
    assert env.step(0)[-1]["steps"] == 2


def test_restore_invalid_terminal_cannot_refresh_invalid_action_budget():
    env = SpireRunEnv(client=SnapshotClient(), catalog=RUN_CATALOG, max_invalid_actions=1)
    env.reset("A")
    env.snapshot(1)
    terminal = env.record_invalid_action()[0]
    env.snapshot(2)
    env.restore(1)
    assert env.restore(2) == terminal
    with pytest.raises(RuntimeError, match="over"):
        env.step(0)
