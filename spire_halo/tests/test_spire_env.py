"""Tests for the observation, legal actions, reward, random policy and `SpireEnv`: unit tests, then live tests."""

import copy
import json
import random
import sys
from dataclasses import asdict
from typing import Any, get_args

import pytest

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.engine import EngineCommand, Sts2EngineClient, resolve_engine_command
from spire_halo.env.localization import LocalizationCatalog
from spire_halo.env.observation import build_legal_actions, find_hidden_keys, serialize_observation
from spire_halo.env.prompts import SYSTEM_PROMPTS, PromptMode, render_observation_prompt
from spire_halo.env.protocol import EngineError
from spire_halo.env.rewards import (
    COMBAT_HP_REWARD_CONFIG,
    DEFAULT_REWARD_PRESET,
    LEGACY_SHAPED_REWARD_CONFIG,
    MINIMAL_REWARD_CONFIG,
    REWARD_PRESETS,
    RewardConfig,
    compute_combat_reward,
)
from spire_halo.policies.random_policy import RandomLegalPolicy
from spire_halo.tests.test_engine_client import FAKE_ENGINE

STRIKE = {"id": "STRIKE_IRONCLAD", "up": 0, "cost": 1}
DEFEND = {"id": "DEFEND_IRONCLAD", "up": 0, "cost": 1}
BASH = {"id": "BASH", "up": 0, "cost": 2}
# Made-up text in the shape of the game's tables; no game text is committed.
CATALOG = LocalizationCatalog(
    {
        "cards": {
            "STRIKE_IRONCLAD.title": "Strike",
            "STRIKE_IRONCLAD.description": "Hit for {Damage}.",
            "DEFEND_IRONCLAD.title": "Defend",
            "ARMAMENTS.title": "Armaments",
            "ARMAMENTS.description": "Shield, then improve {IfUpgraded:show:every card|one card}.",
        },
        "monsters": {"SEAPUNK.name": "Seapunk"},
        "potions": {"FIRE_POTION.title": "Fire Potion"},
        "powers": {"VULNERABLE_POWER.title": "Vulnerable", "VULNERABLE_POWER.smartDescription": "Weak for {Amount}."},
        "relics": {"BURNING_BLOOD.title": "Burning Blood"},
    }
)
LIVE_COMBATS = 10
SELECTING_DECK = [
    {"id": card_id, "upgrades": 0}
    for card_id in (
        "ARMAMENTS",
        "ARMAMENTS",
        "HEADBUTT",
        "HEADBUTT",
        "TRUE_GRIT",
        "STRIKE_IRONCLAD",
        "DEFEND_IRONCLAD",
    )
]


def _raw_state(**overrides: Any) -> dict[str, Any]:
    state = {
        "decision": "Combat",
        "over": False,
        "won": False,
        "in_combat": True,
        "rng_counters": {"Shuffle": 3, "MonsterAi": 7},
        "round": 2,
        "player_turn": 2,
        "player": {
            "hp": 70,
            "max_hp": 80,
            "block": 5,
            "energy": 3,
            "max_energy": 3,
            "stars": 0,
            "powers": [["VULNERABLE_POWER", 2]],
            "orb_slots": 0,
            "orbs": [],
            "potions": ["FIRE_POTION", None, "FIRE_POTION"],
            "relics": ["BURNING_BLOOD"],
            "gold": 99,
        },
        "hand": [STRIKE, STRIKE, DEFEND],
        "draw": [STRIKE, BASH, DEFEND, STRIKE, {**STRIKE, "up": 1}],
        "discard": [DEFEND, STRIKE, DEFEND],
        "exhaust": [BASH, STRIKE],
        "enemies": [
            {"id": "SEAPUNK", "hp": 0, "max_hp": 44, "block": 0, "alive": False, "powers": []},
            {
                "id": "SEAPUNK",
                "hp": 30,
                "max_hp": 44,
                "block": 4,
                "alive": True,
                "powers": [["VULNERABLE_POWER", 1]],
                "move": "SEA_KICK_MOVE",
                "intents": [["Attack", 11, 2], ["Debuff", 0, 0]],
            },
        ],
        "choices": [
            ["play", 0, 1],
            ["play", 1, 1],
            ["play", 2, None],
            ["potion", 0, 1],
            ["potion", 2, 1],
            ["discard_potion", 0],
            ["end_turn"],
        ],
    }
    return state | overrides


def _missing_engine() -> str | None:
    try:
        resolve_engine_command()
    except EngineError as error:
        return str(error)
    return None


MISSING_ENGINE = _missing_engine()
live_engine = pytest.mark.skipif(MISSING_ENGINE is not None, reason=f"live engine unavailable: {MISSING_ENGINE}")


def test_observation_drops_rng_counters_and_enemy_moves():
    observation = serialize_observation(_raw_state(), CATALOG)
    assert find_hidden_keys(observation) == []
    text = json.dumps(observation)
    assert "rng_counters" not in text and "Shuffle" not in text and "SEA_KICK_MOVE" not in text


def test_find_hidden_keys_reaches_nested_values():
    assert find_hidden_keys({"a": [{"b": {"rng_counters": {}}}], "draw": []}) == ["draw", "rng_counters"]


@pytest.mark.parametrize("pile", ["draw", "discard", "exhaust"])
def test_pile_order_never_reaches_the_observation(pile):
    raw = _raw_state()
    baseline = json.dumps(serialize_observation(raw, CATALOG))
    rng = random.Random(0)
    for _ in range(5):
        permuted = copy.deepcopy(raw)
        rng.shuffle(permuted[pile])
        assert json.dumps(serialize_observation(permuted, CATALOG)) == baseline
    observation = serialize_observation(raw, CATALOG)
    assert observation[f"{pile}_pile_count"] == len(raw[pile])
    assert sum(card["count"] for card in observation[f"{pile}_pile_cards"]) == len(raw[pile])


def test_draw_pile_is_a_multiset_that_keeps_upgrades_apart():
    cards = serialize_observation(_raw_state(), CATALOG)["draw_pile_cards"]
    assert [(card["id"], card["upgraded"], card["count"]) for card in cards] == [
        ("BASH", False, 1),
        ("DEFEND_IRONCLAD", False, 1),
        ("STRIKE_IRONCLAD", False, 2),
        ("STRIKE_IRONCLAD", True, 1),
    ]
    assert cards[3]["name"] == "Strike+"


def test_observation_fields_follow_the_engine_state():
    observation = serialize_observation(_raw_state(), CATALOG, character="IRONCLAD")
    assert (observation["round"], observation["turn"], observation["hp"], observation["block"]) == (2, 2, 70, 5)
    assert "stars" not in observation
    assert observation["powers"] == [
        {"id": "VULNERABLE_POWER", "name": "Vulnerable", "amount": 2, "description": "Weak for 2."}
    ]
    assert observation["potions"] == [
        {"slot": 0, "id": "FIRE_POTION", "name": "Fire Potion"},
        {"slot": 2, "id": "FIRE_POTION", "name": "Fire Potion"},
    ]
    assert observation["hand"][0] == {
        "index": 0,
        "id": "STRIKE_IRONCLAD",
        "name": "Strike",
        "upgraded": False,
        "cost": 1,
        "description": "Hit for {Damage}.",
    }
    assert "description" not in observation["hand"][2]
    [enemy] = observation["enemies"]
    assert enemy["index"] == 1 and enemy["name"] == "Seapunk"
    assert enemy["intents"] == [{"type": "Attack", "damage": 11, "hits": 2}, {"type": "Debuff"}]


def test_card_description_resolves_the_upgrade_branch_and_fields_fall_back_to_ids():
    raw = _raw_state(hand=[{"id": "ARMAMENTS", "up": 1, "cost": -1, "ench": "SHARP", "replay": 1}], choices=[])
    [card] = serialize_observation(raw, CATALOG)["hand"]
    assert card["description"] == "Shield, then improve every card."
    assert (card["name"], card["cost"], card["enchantment"], card["replay"]) == ("Armaments+", "X", "SHARP", 1)
    bare = serialize_observation(_raw_state())
    assert bare["hand"][0]["name"] == "STRIKE_IRONCLAD" and "description" not in bare["hand"][0]


def test_identical_strikes_collapse_onto_their_first_engine_candidate():
    raw = _raw_state()
    actions = build_legal_actions(raw, CATALOG)
    assert [(action.id, action.action, action.engine_action_id) for action in actions] == [
        (0, "Play Strike on Seapunk [1]", 0),
        (1, "Play Defend", 2),
        (2, "Use Fire Potion on Seapunk [1]", 3),
        (3, "Discard Fire Potion", 5),
        (4, "End turn", 6),
    ]
    for action in actions:
        assert raw["choices"][action.engine_action_id] == list(action.raw_choice)


@pytest.mark.parametrize(
    "variant",
    [{**STRIKE, "up": 1}, {**STRIKE, "cost": 0}, {**STRIKE, "ench": "SHARP"}, {**STRIKE, "replay": 1}],
    ids=["upgrade", "cost", "enchantment", "replay"],
)
def test_strikes_differing_in_any_card_attribute_stay_apart(variant):
    raw = _raw_state(hand=[STRIKE, variant], choices=[["play", 0, 1], ["play", 1, 1], ["end_turn"]])
    actions = build_legal_actions(raw, CATALOG)
    assert [action.engine_action_id for action in actions] == [0, 1, 2]
    assert len({action.action for action in actions}) == 3


def test_same_card_on_different_targets_stays_apart():
    enemies = [_raw_state()["enemies"][1]] * 2
    raw = _raw_state(enemies=enemies, choices=[["play", 0, 0], ["play", 0, 1], ["play", 1, 0], ["play", 1, 1]])
    actions = build_legal_actions(raw, CATALOG)
    assert [action.engine_action_id for action in actions] == [0, 1]
    assert [action.action for action in actions] == ["Play Strike on Seapunk [0]", "Play Strike on Seapunk [1]"]


def test_card_select_choices_are_never_merged_and_read_apart():
    choices = [["select", "STRIKE_IRONCLAD", 0, 0], ["select", "STRIKE_IRONCLAD", 0, 1], ["select", "ARMAMENTS", 1, 0]]
    raw = _raw_state(decision="CardSelect", choices=[*choices, ["confirm"], ["cancel"]])
    actions = build_legal_actions(raw, CATALOG)
    assert [action.action for action in actions] == [
        "Select Strike (copy 1)",
        "Select Strike (copy 2)",
        "Select Armaments+",
        "Confirm selection",
        "Cancel selection",
    ]
    assert [action.engine_action_id for action in actions] == [0, 1, 2, 3, 4]


def test_choices_the_probe_prints_alike_are_never_merged():
    raw = _raw_state(hand=[STRIKE, STRIKE], choices=[["play", 0, None], ["play", 0, None], ["play", 1, None]])
    actions = build_legal_actions(raw, CATALOG)
    assert [(action.action, action.engine_action_id) for action in actions] == [
        ("Play Strike (hand 0)", 0),
        ("Play Strike (candidate 1)", 1),
    ]


@pytest.mark.parametrize("over", [True, False])
def test_a_finished_combat_offers_no_action_whatever_choices_the_next_screen_leaves(over):
    raw = {"decision": "Map", "in_combat": False, "run": {"hp": 1, "max_hp": 1, "gold": 0}, "choices": [["map", 1, 2]]}
    assert build_legal_actions(raw | {"over": over}) == []
    assert serialize_observation(raw | {"over": over}, CATALOG)["actions"] == []
    # A combat the engine marks over offers nothing either, even while its in-combat choices linger.
    assert build_legal_actions(_raw_state(over=True)) == []
    assert len(build_legal_actions(_raw_state())) == 5


def test_a_choice_naming_a_missing_hand_card_raises():
    with pytest.raises(ValueError, match="position -1"):
        build_legal_actions(_raw_state(choices=[["play", -1, None]]))


def test_terminal_state_serializes_from_the_run_record():
    raw = {
        "decision": "GameOver",
        "over": True,
        "won": True,
        "in_combat": False,
        "rng_counters": {"Shuffle": 1},
        "run": {"hp": 66, "max_hp": 80, "gold": 109, "deck": [STRIKE]},
        "choices": [],
    }
    observation = serialize_observation(raw, CATALOG)
    assert observation == {
        "character": "IRONCLAD",
        "decision": "GameOver",
        "over": True,
        "won": True,
        "in_combat": False,
        "hp": 66,
        "max_hp": 80,
        "gold": 109,
        "actions": [],
    }


def test_system_prompts_cover_every_prompt_mode():
    assert set(SYSTEM_PROMPTS) == set(get_args(PromptMode))


def test_both_prompt_modes_render_and_compact_is_much_shorter():
    observation = serialize_observation(_raw_state(), CATALOG)
    as_json = render_observation_prompt(observation)
    compact = render_observation_prompt(observation, mode="compact")
    assert [message["role"] for message in as_json] == ["system", "user"] == [message["role"] for message in compact]
    assert json.loads(as_json[1]["content"]) == observation
    text = compact[1]["content"]
    assert "enemy 1 Seapunk hp 30/44 block 4 intent Attack 11x2, Debuff powers: Vulnerable 1" in text
    assert "draw 5: BASH(2), Defend(1), Strike(1) x2, Strike+(1)" in text
    assert text.endswith(
        "actions:\n0 Play Strike on Seapunk [1]\n1 Play Defend\n2 Use Fire Potion on Seapunk [1]\n3 Discard Fire Potion\n4 End turn"
    )
    assert len(text) < 0.5 * len(as_json[1]["content"])
    with pytest.raises(ValueError, match="prompt mode"):
        render_observation_prompt(observation, mode="yaml")


def test_compact_prompt_renders_the_pets():
    raw = _raw_state(pets=[{"id": "OSTY", "hp": 7, "max_hp": 20, "block": 3, "alive": True, "move": "HIDDEN"}])
    text = render_observation_prompt(serialize_observation(raw, CATALOG, character="NECROBINDER"), mode="compact")
    assert "pets: OSTY hp 7/20 block 3 alive 1\n" in text[1]["content"] and "HIDDEN" not in text[1]["content"]
    dead = _raw_state(pets=[{"id": "OSTY", "hp": 0, "max_hp": 20, "block": 0, "alive": False}])
    assert (
        "pets: OSTY hp 0/20 block 0 alive 0"
        in render_observation_prompt(serialize_observation(dead, CATALOG), mode="compact")[1]["content"]
    )
    assert (
        "pets"
        not in render_observation_prompt(serialize_observation(_raw_state(), CATALOG), mode="compact")[1]["content"]
    )


def _reward(**overrides: Any):
    arguments = {
        "victory": False,
        "defeat": False,
        "start_hp": 80,
        "end_hp": 80,
        "max_hp": 80,
        "turns_taken": 0,
        "invalid_actions": 0,
    }
    return compute_combat_reward(**(arguments | overrides))


def test_default_reward_is_the_combat_hp_preset_with_no_turn_penalty():
    victory = _reward(victory=True, end_hp=60, turns_taken=5)
    assert victory.total == 2.0 - 20 / 80
    assert (victory.hp_loss_penalty, victory.turn_penalty) == (0.25, 0.0)
    # Stalling for Pen Nib or Happy Flower costs nothing: a 40-turn win scores as a 4-turn one.
    assert _reward(victory=True, turns_taken=40).total == _reward(victory=True, turns_taken=4).total == 2.0
    defeat = _reward(defeat=True, end_hp=0, turns_taken=3)
    assert defeat.total == -2.0 - 1.0
    assert _reward(victory=True, invalid_actions=2).total == 2.0 - 0.5 * 2
    assert RewardConfig() == COMBAT_HP_REWARD_CONFIG == REWARD_PRESETS[DEFAULT_REWARD_PRESET]


def test_net_hp_change_rewards_healing_up_to_max_hp():
    # Not Yet or a heal card: the combat ends above the HP it started with, and the net change is a bonus.
    healed = _reward(victory=True, start_hp=50, end_hp=80)
    assert healed.hp_loss_penalty == -30 / 80 and healed.total == 2.0 + 30 / 80
    assert _reward(victory=True, start_hp=50, end_hp=50).total < healed.total <= 2.0 + 50 / 80
    clamped = _reward(victory=True, start_hp=50, end_hp=80, config=RewardConfig(clamp_healing=True))
    assert clamped.hp_loss_penalty == 0.0 and clamped.total == 2.0


def test_minimal_preset_pays_win_or_loss_and_charges_invalid_replies_only():
    minimal = REWARD_PRESETS["minimal"]
    assert minimal == MINIMAL_REWARD_CONFIG
    assert _reward(victory=True, end_hp=1, turns_taken=30, config=minimal).total == 1.0
    assert _reward(defeat=True, end_hp=0, config=minimal).total == -1.0
    assert _reward(victory=True, start_hp=10, end_hp=80, config=minimal).total == 1.0
    assert _reward(victory=True, invalid_actions=1, config=minimal).total == 0.5


def test_legacy_shaped_preset_keeps_the_old_coefficients():
    legacy = REWARD_PRESETS["legacy_shaped"]
    assert legacy == LEGACY_SHAPED_REWARD_CONFIG
    assert _reward(victory=True, end_hp=60, turns_taken=5, config=legacy).total == 2.0 - 20 / 80 - 0.01 * 5
    assert _reward(victory=True, start_hp=50, end_hp=80, config=legacy).total == 2.0


@pytest.mark.parametrize("config", list(REWARD_PRESETS.values()))
def test_truncation_never_beats_any_defeat(config):
    truncated = _reward(truncated=True, end_hp=80, turns_taken=51, config=config)
    assert truncated.defeat and not truncated.victory and truncated.truncated and truncated.end_hp == 80
    assert truncated.total <= min(_reward(defeat=True, end_hp=hp, config=config).total for hp in range(81))
    assert truncated.total == _reward(defeat=True, end_hp=0, turns_taken=51, config=config).total


@pytest.mark.parametrize("config", list(REWARD_PRESETS.values()))
def test_quitting_on_invalid_replies_at_full_hp_never_beats_losing_every_hp(config):
    quit_early = _reward(invalid_terminated=True, end_hp=80, invalid_actions=3, config=config)
    assert quit_early.defeat and quit_early.invalid_terminated and not quit_early.victory
    legal_loss = _reward(defeat=True, end_hp=0, invalid_actions=0, turns_taken=0, config=config)
    assert quit_early.total <= legal_loss.total
    assert quit_early.hp_loss_penalty == legal_loss.hp_loss_penalty


@pytest.mark.parametrize(
    "fields", [{"outcome_reward": -1.0}, {"hp_loss_weight": float("nan")}, {"turn_penalty": float("inf")}]
)
def test_reward_config_refuses_a_negative_or_non_finite_weight(fields):
    with pytest.raises(ValueError, match="finite non-negative"):
        RewardConfig(**fields)


@pytest.mark.parametrize(
    "overrides",
    [
        {"victory": True, "defeat": True},
        {"victory": True, "truncated": True},
        {"victory": True, "invalid_terminated": True},
        {"turns_taken": -1},
        {"invalid_actions": -1},
        {"end_hp": -3},
    ],
)
def test_reward_rejects_contradictory_or_negative_inputs(overrides):
    with pytest.raises(ValueError):
        _reward(**overrides)


class _ScriptedClient:
    """An engine client whose state is always one running combat; records the slots it is asked to drop."""

    def __init__(self) -> None:
        self.dropped: list[int | None] = []

    def reset_combat(self, spec, **kwargs) -> None:
        pass

    def state(self) -> dict[str, Any]:
        return _raw_state()

    def snapshot(self, slot: int) -> None:
        pass

    def restore(self, slot: int, *, reseed: int | None = None) -> None:
        pass

    def drop(self, slot: int | None = None) -> None:
        self.dropped.append(slot)


def test_reset_drops_the_snapshots_of_the_previous_combat():
    client = _ScriptedClient()
    env = SpireEnv(client=client, catalog=CATALOG)
    env.reset(1)
    env.reset(2)
    assert client.dropped == []
    env.snapshot(0)
    assert env.restore(0) == env.observation
    env.reset(3)
    assert client.dropped == [None]
    with pytest.raises(ValueError, match="no snapshot in slot 0"):
        env.restore(0)


class _FailingClient(_ScriptedClient):
    """`_ScriptedClient` whose next `step`, `restore` or `state` after one raises, or whose step ends the combat on
    a reward screen that still lists out-of-combat choices."""

    def __init__(self) -> None:
        super().__init__()
        self.fail: str | None = None
        self.after_step = _raw_state()

    def step(self, engine_action_id: int) -> bytes:
        if self.fail == "step":
            raise EngineError("the engine stopped mid-step")
        self.fail = "state" if self.fail == "state_after_step" else self.fail
        return b""

    def restore(self, slot: int, *, reseed: int | None = None) -> None:
        if self.fail == "restore":
            raise EngineError("the engine could not restore")

    def state(self) -> dict[str, Any]:
        if self.fail == "state":
            raise EngineError("the engine sent a malformed state")
        return self.after_step


@pytest.mark.parametrize("fail", ["step", "state_after_step", "restore"])
def test_an_engine_error_mid_transition_leaves_no_stale_action_steppable(fail):
    client = _FailingClient()
    env = SpireEnv(client=client, catalog=CATALOG)
    env.reset(1)
    env.snapshot(0)
    client.fail = fail
    with pytest.raises(EngineError):
        env.restore(0) if fail == "restore" else env.step(0)
    for call in (env.legal_actions, lambda: env.step(0), lambda: env.last_frame):
        with pytest.raises(RuntimeError, match="no combat is running"):
            call()
    client.fail = None
    assert env.reset(2)["actions"] and env.step(0)[2] is False


def test_a_failed_reset_leaves_no_combat_running():
    client = _FailingClient()
    env = SpireEnv(client=client, catalog=CATALOG)
    env.reset(1)
    client.after_step = _raw_state(in_combat=False, over=False, run={"hp": 1, "max_hp": 1, "gold": 0})
    with pytest.raises(EngineError, match="opened no combat"):
        env.reset(2)
    with pytest.raises(RuntimeError, match="no combat is running"):
        env.legal_actions()


def test_a_combat_ending_on_a_screen_with_leftover_choices_finishes_cleanly():
    client = _FailingClient()
    env = SpireEnv(client=client, catalog=CATALOG)
    env.reset(1)
    run = {"hp": 64, "max_hp": 80, "gold": 120}
    client.after_step = {"decision": "CardReward", "over": True, "won": True, "in_combat": False, "run": run}
    client.after_step["choices"] = [["card_reward", 0], ["skip"]]
    observation, reward, done, info = env.step(0)
    assert done and info["victory"] and info["end_hp"] == 64 and reward > 0.0
    assert observation["actions"] == [] and env.legal_actions() == []


def test_a_finished_combat_cannot_be_snapshotted():
    env = SpireEnv(client=_ScriptedClient(), catalog=CATALOG, max_invalid_actions=1)
    env.reset(1)
    assert env.record_invalid_action()[2]
    with pytest.raises(RuntimeError, match="over"):
        env.snapshot(0)


def test_a_sibling_starts_its_engine_as_the_parent_did_and_owns_it():
    command = EngineCommand(argv=(sys.executable, "-I", str(FAKE_ENGINE)))
    with Sts2EngineClient(command, timeout_s=4.5) as client:
        parent = SpireEnv(client=client, catalog=CATALOG, max_turns=7)
        with parent.open_sibling() as sibling:
            assert (sibling._client._command, sibling._client._timeout_s) == (command, 4.5)
            assert sibling._client is not client and sibling.max_turns == 7
            assert json.loads(sibling._client.reset_combat({"seed": "S"}))["op"] == "reset"
        assert sibling._client.returncode is not None and client.returncode is None
        parent.close()
        assert client.returncode is None


def test_random_policy_is_seeded_and_leaves_global_random_alone():
    legal = [{"id": index} for index in range(7)]
    random.seed(123)
    expected_global = random.random()
    random.seed(123)
    picks = [RandomLegalPolicy(5).select_action({}, legal) for _ in range(3)]
    assert random.random() == expected_global
    policy_a, policy_b = RandomLegalPolicy(5), RandomLegalPolicy(5)
    assert [policy_a.select_action({}, legal) for _ in range(20)] == [
        policy_b.select_action({}, legal) for _ in range(20)
    ]
    assert len(set(picks)) == 1
    with pytest.raises(ValueError):
        policy_a.select_action({}, [])


@pytest.fixture(scope="module")
def client():
    with Sts2EngineClient() as engine_client:
        yield engine_client


@pytest.fixture
def env(client):
    with SpireEnv(client=client, max_invalid_actions=3) as spire_env:
        yield spire_env
    assert client.returncode is None


def _play(env: SpireEnv, seed: int, policy_seed: int) -> tuple[list[dict[str, Any]], list[int], float, dict[str, Any]]:
    policy = RandomLegalPolicy(policy_seed)
    observations = [env.reset(seed)]
    actions = []
    done = False
    while not done:
        actions.append(policy.select_action(observations[-1], env.legal_actions()))
        observation, reward, done, info = env.step(actions[-1])
        observations.append(observation)
    return observations, actions, reward, info


@live_engine
def test_live_seeded_combats_reach_a_terminal_state(env):
    for seed in range(LIVE_COMBATS):
        observations, actions, reward, info = _play(env, seed, seed)
        assert info["victory"] != info["defeat"] and not info["truncated"]
        assert info["steps"] == len(actions) <= env.max_steps
        turns = [observation["turn"] for observation in observations if observation["in_combat"]]
        assert (info["start_hp"], info["end_hp"]) == (observations[0]["hp"], observations[-1]["hp"])
        assert info["turns_taken"] == turns[-1] == max(turns)
        expected = compute_combat_reward(
            victory=observations[-1]["won"],
            defeat=not observations[-1]["won"],
            start_hp=observations[0]["hp"],
            end_hp=observations[-1]["hp"],
            max_hp=observations[0]["max_hp"],
            turns_taken=turns[-1],
            invalid_actions=0,
        )
        assert reward == expected.total and info["reward_breakdown"] == asdict(expected)
        assert env.legal_actions() == []
        assert find_hidden_keys(observations) == []
        with pytest.raises(RuntimeError, match="over"):
            env.step(0)


@live_engine
def test_live_reset_is_deterministic(env):
    first = _play(env, 3, 11)
    second = _play(env, 3, 11)
    assert first == second


@live_engine
def test_live_snapshot_restore_reproduces_observation_and_counters(env):
    env.reset(4)
    env.step(0)
    before = env.observation
    env.snapshot(2)
    stepped = env.step(len(env.legal_actions()) - 1)
    env.record_invalid_action()
    restored = env.restore(2)
    assert restored == before
    assert env.step(len(env.legal_actions()) - 1) == stepped
    with pytest.raises(ValueError, match="no snapshot in slot 9"):
        env.restore(9)


@live_engine
def test_live_bad_action_id_raises_and_changes_nothing(env):
    env.reset(5)
    observation, legal = env.observation, env.legal_actions()
    for bad in (len(legal), -1, True, "0", 1.0):
        with pytest.raises(ValueError):
            env.step(bad)
    assert env.observation == observation and env.legal_actions() == legal
    info = env.step(0)[3]
    assert (info["steps"], info["invalid_actions"]) == (1, 0)


@live_engine
def test_live_invalid_actions_end_the_combat_as_a_defeat(env):
    observation = env.reset(6)
    for count in (1, 2):
        same, reward, done, info = env.record_invalid_action("unparseable")
        assert (same, reward, done, info["invalid_actions"]) == (observation, 0.0, False, count)
        assert info["invalid_action_reason"] == "unparseable"
    _, reward, done, info = env.record_invalid_action()
    assert done and info["defeat"] and info["invalid_terminated"] and info["steps"] == 0
    breakdown = info["reward_breakdown"]
    assert breakdown["invalid_action_penalty"] == 1.5 and breakdown["invalid_terminated"]
    # Quitting on bad replies is charged every HP the combat started with, as a truncation is.
    assert reward == breakdown["total"] == pytest.approx(-2.0 - info["start_hp"] / info["max_hp"] - 1.5, abs=1e-12)
    with pytest.raises(RuntimeError):
        env.record_invalid_action()


@live_engine
def test_live_combat_spec_cannot_repeat_reset_arguments(env):
    with pytest.raises(ValueError, match="repeats"):
        env.reset(1, combat_spec={"seed": "OTHER"})


@live_engine
def test_live_mid_combat_card_selections_play_through(env):
    selections = []
    for seed in range(LIVE_COMBATS):
        policy = RandomLegalPolicy(seed)
        observation, done = env.reset(seed, combat_spec={"deck": SELECTING_DECK}), False
        while not done:
            if observation["decision"] == "CardSelect":
                selections.append(observation["actions"])
            observation, _, done, info = env.step(policy.select_action(observation, env.legal_actions()))
        assert info["victory"] != info["defeat"]
    assert len(selections) >= 3
    for actions in selections:
        assert all(action["action"].startswith(("Select ", "Confirm", "Cancel")) for action in actions)
        assert len({action["action"] for action in actions}) == len(actions)


@live_engine
def test_live_turn_cap_truncates_as_a_defeat(client):
    with SpireEnv(client=client, max_turns=1) as capped:
        capped.reset(7)
        end_turn = next(action["id"] for action in capped.legal_actions() if action["action"] == "End turn")
        _, reward, done, info = capped.step(end_turn)
    assert done and info["truncated"] and info["defeat"] and not info["victory"]
    assert info["turns_taken"] == 2
    # A truncated combat is charged every HP it started with, whatever HP it kept.
    assert info["end_hp"] > 0 and info["reward_breakdown"]["end_hp"] == info["end_hp"]
    assert reward == pytest.approx(-2.0 - info["start_hp"] / info["max_hp"], abs=1e-12)
