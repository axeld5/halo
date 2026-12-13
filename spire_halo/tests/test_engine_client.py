"""Tests for the engine client and the localization catalog: unit tests, then live tests on a built engine."""

import json
import struct
import sys
import time
from pathlib import Path

import pytest

from spire_halo.env.engine import (
    EngineCommand,
    Sts2EngineClient,
    resolve_engine_command,
    resolve_game_dir,
    resolve_headless_dll,
)
from spire_halo.env.localization import LOCALIZATION_SUBDIR, LocalizationCatalog, strip_markup
from spire_halo.env.protocol import (
    DecisionKind,
    EngineError,
    EngineTimeoutError,
    encode_request,
    parse_frame_header,
    parse_frame_labels,
    unwrap_reply,
)
from spire_halo.tests.fake_engine import EXIT, EXIT_CODE, HANG, PARTIAL, REFUSAL, REFUSE

FAKE_ENGINE = Path(__file__).with_name("fake_engine.py")
FAKE_TIMEOUT_S = 0.5
# (token features, candidate features) per frame format, as protocol.py of the engine tree tables them.
FEATURE_WIDTHS = {19: (20, 12), 26: (20, 14), 27: (22, 14), 29: (30, 20)}
LIVE_SPEC = {"character": "IRONCLAD", "ascension": 0, "seed": "INKLING-POC-1", "act": 0, "encounter": "weak"}


def _missing_engine() -> str | None:
    try:
        resolve_engine_command()
    except EngineError as error:
        return str(error)
    return None


MISSING_ENGINE = _missing_engine()
live_engine = pytest.mark.skipif(MISSING_ENGINE is not None, reason=f"live engine unavailable: {MISSING_ENGINE}")
live_localization = pytest.mark.skipif(
    not (resolve_game_dir() / LOCALIZATION_SUBDIR).is_dir(), reason="no extracted English localization"
)


def _frame(version: int, labels: list[str], *, tokens: int = 2, actions: int = 3, extra: bytes | None = None) -> bytes:
    token_features, candidate_features = FEATURE_WIDTHS[version]
    header = [0] * 34
    header[:12] = [version, DecisionKind.COMBAT, tokens, actions, 1, 1, 0, 1, 61, 80, 99, 1]
    payload = 4 * (tokens * (5 + token_features + 2) + actions * (5 + candidate_features))
    label_bytes = json.dumps(labels).encode("utf-8") if labels else b""
    frame = struct.pack("<34i", *header) + b"\0" * payload + struct.pack("<i", len(label_bytes)) + label_bytes
    return frame + (struct.pack("<i", len(extra)) + extra if extra is not None else b"")


@pytest.fixture
def fake_client():
    command = EngineCommand(argv=(sys.executable, "-I", str(FAKE_ENGINE)))
    with Sts2EngineClient(command, timeout_s=FAKE_TIMEOUT_S) as client:
        yield client


def test_encode_request_is_one_utf8_json_line():
    assert encode_request({"op": "step", "action": 3}) == b'{"op":"step","action":3}\n'
    assert encode_request({"seed": "种子"}) == '{"seed":"种子"}\n'.encode()


def test_unwrap_reply_raises_the_engine_message_on_the_error_sentinel():
    with pytest.raises(EngineError, match="^共 6 个候选"):
        unwrap_reply(struct.pack("<i", -1) + "共 6 个候选".encode())
    assert unwrap_reply(b'{"slot":0}') == b'{"slot":0}'
    assert unwrap_reply(b"") == b""


def test_every_method_sends_the_engine_request(fake_client):
    spec = {"character": "IRONCLAD", "encounter": "weak"}
    sent = json.loads(fake_client.reset_combat(spec))
    assert sent == {"op": "reset", "mode": "combat", "spec": spec, "labels": True}
    sent = json.loads(fake_client.reset_run("IRONCLAD", 10, "S1", labels=False, snapshots=True))
    assert sent == {
        "op": "reset",
        "mode": "run",
        "character": "IRONCLAD",
        "ascension": 10,
        "seed": "S1",
        "labels": False,
        "snapshots": True,
    }
    assert json.loads(fake_client.step(4)) == {"op": "step", "action": 4}
    assert fake_client.state() == {"op": "state"}
    assert fake_client.player() == {"op": "player"}
    assert fake_client.vocab() == ['{"op": "vocab"}']
    assert fake_client.snapshot(2) == {"op": "snapshot", "slot": 2}
    assert json.loads(fake_client.restore(2, reseed=7, first=1)) == {
        "op": "restore",
        "slot": 2,
        "reseed": 7,
        "first": 1,
    }
    assert json.loads(fake_client.restore()) == {"op": "restore", "slot": 0}
    assert fake_client.drop() == {"op": "drop"}
    assert fake_client.drop(2) == {"op": "drop", "slot": 2}


def test_error_reply_raises_and_leaves_the_client_usable(fake_client):
    with pytest.raises(EngineError, match=f"^{REFUSAL}$") as caught:
        fake_client.step(REFUSE)
    assert type(caught.value) is EngineError
    assert fake_client.state() == {"op": "state"}
    assert fake_client.returncode is None


@pytest.mark.parametrize("action", [HANG, PARTIAL])
def test_a_missing_reply_times_out_and_kills_the_engine(fake_client, action):
    started = time.monotonic()
    with pytest.raises(EngineTimeoutError):
        fake_client.step(action)
    assert time.monotonic() - started < FAKE_TIMEOUT_S + 2
    assert fake_client.returncode is not None
    with pytest.raises(EngineError, match="closed"):
        fake_client.state()


def test_an_engine_exit_mid_request_raises_engine_error(fake_client):
    with pytest.raises(EngineError, match="exited mid-reply") as caught:
        fake_client.step(EXIT)
    assert type(caught.value) is EngineError
    assert fake_client.returncode == EXIT_CODE


def test_close_ends_the_engine_and_refuses_later_requests(fake_client):
    fake_client.close()
    assert fake_client.returncode == 0
    fake_client.close()
    with pytest.raises(EngineError, match="closed"):
        fake_client.step(0)


def test_malformed_arguments_are_refused_before_sending(fake_client):
    with pytest.raises(TypeError):
        fake_client.step(1.0)
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        fake_client.restore(0, reseed=-1)
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        fake_client.restore(0, reseed=2**32)
    assert fake_client.state() == {"op": "state"}


@pytest.mark.parametrize("version", sorted(FEATURE_WIDTHS))
def test_frame_header_and_labels_parse_at_every_feature_width(version):
    labels = ["出 STRIKE_IRONCLAD → SLUDGE_SPINNER", "出 DEFEND_IRONCLAD", "结束回合"]
    frame = _frame(version, labels, extra=b'{"auto_steps":0}')
    header = parse_frame_header(frame)
    assert (header.version, header.decision, header.num_tokens, header.num_actions) == (version, 1, 2, 3)
    assert (header.done, header.victory, header.hp, header.max_hp, header.in_combat) == (True, True, 61, 80, True)
    assert parse_frame_labels(frame) == labels
    assert parse_frame_labels(_frame(version, [])) == []


def test_malformed_frames_raise_engine_error():
    with pytest.raises(EngineError, match="outside the supported"):
        parse_frame_header(struct.pack("<34i", 12, *[0] * 33))
    with pytest.raises(EngineError, match="shorter than"):
        parse_frame_header(b"\x1d\0\0\0")
    frame = _frame(29, ["a", "b", "c"])
    with pytest.raises(EngineError, match="past the frame"):
        parse_frame_labels(frame[:-2])
    with pytest.raises(EngineError, match="before its label block"):
        parse_frame_labels(frame[: 34 * 4 + 8])
    unknown = bytearray(frame)
    struct.pack_into("<i", unknown, 4, 99)
    with pytest.raises(EngineError, match="decision kind 99"):
        parse_frame_header(bytes(unknown))


def test_engine_paths_resolve_from_the_environment(monkeypatch, tmp_path):
    dotnet, dll = tmp_path / "dotnet", tmp_path / "Sts2Headless.dll"
    dotnet.touch()
    dll.touch()
    monkeypatch.setenv("STS2_DOTNET_BIN", str(dotnet))
    monkeypatch.setenv("STS2_HEADLESS_DLL", str(dll))
    monkeypatch.setenv("STS2_GAME_DIR", str(tmp_path))
    assert resolve_headless_dll() == dll
    command = resolve_engine_command()
    assert command.argv == (str(dotnet), str(dll), "serve")
    assert command.env["STS2_GAME_DIR"] == str(tmp_path)
    monkeypatch.setenv("STS2_HEADLESS_DLL", str(tmp_path / "absent.dll"))
    with pytest.raises(EngineError, match="STS2_HEADLESS_DLL"):
        resolve_engine_command()


def test_dotnet_root_follows_a_passed_binary_and_ignores_an_empty_variable(monkeypatch, tmp_path):
    dotnet, dll = tmp_path / "sdk" / "dotnet", tmp_path / "Sts2Headless.dll"
    dotnet.parent.mkdir()
    dotnet.touch()
    dll.touch()
    paths = {"dll": dll, "game_dir": tmp_path}
    monkeypatch.setenv("DOTNET_ROOT", "")
    monkeypatch.setenv("STS2_DOTNET_BIN", str(dotnet))
    assert resolve_engine_command(**paths).env["DOTNET_ROOT"] == str(dotnet.parent.resolve())
    monkeypatch.setenv("DOTNET_ROOT", "/opt/dotnet")
    assert resolve_engine_command(**paths).env["DOTNET_ROOT"] == "/opt/dotnet"
    assert resolve_engine_command(dotnet_bin=dotnet, **paths).env["DOTNET_ROOT"] == str(dotnet.parent.resolve())


def test_a_sibling_client_starts_with_the_same_command_timeout_and_log(tmp_path):
    command, log = EngineCommand(argv=(sys.executable, "-I", str(FAKE_ENGINE))), tmp_path / "engine.log"
    with Sts2EngineClient(command, timeout_s=3.5, stderr_path=log) as client, client.open_sibling() as sibling:
        assert (sibling._command, sibling._timeout_s, sibling._stderr_path) == (command, 3.5, log)
        assert sibling.state() == {"op": "state"} and sibling._process.pid != client._process.pid


def test_strip_markup_drops_tags_and_keeps_fields():
    text = "Deal {Damage:diff()} damage [blue]{Hits}[/blue] {Hits:plural:time|times}. Gain {Energy:energyIcons(1)}."
    assert strip_markup(text) == "Deal {Damage} damage {Hits} {Hits:plural:time|times}. Gain {Energy}."
    assert strip_markup("[jitter][gold]Shaken[/gold][/jitter]") == "Shaken"
    assert strip_markup("{Damage}[font_size=18]x{Repeat}[/font_size]") == "{Damage}x{Repeat}"


def test_catalog_reads_flat_tables_and_strips_markup(tmp_path):
    tables = {
        "cards": {"ZAP.title": "[gold]Zap[/gold]", "ZAP.description": "Deal {Damage:diff()} [gold]damage[/gold]."},
        "powers": {
            "GLOW_POWER.title": "Glow",
            "GLOW_POWER.description": "Shines.",
            "GLOW_POWER.smartDescription": "Shines [blue]{Amount}[/blue] times.",
            "DIM_POWER.description": "Fades.",
        },
        "relics": {"PEBBLE.title": "Pebble", "PEBBLE.description": "Heal [green]{Heal}[/green] HP."},
        "potions": {"FIZZ.title": "Fizz", "FIZZ.description": "Gain [blue]2[/blue] Block."},
        "monsters": {"BLOB.name": "Blob", "BLOB.moves.SPLAT.title": "Splat"},
        "encounters": {"BLOB_WEAK.title": "[gold]Blob[/gold]"},
    }
    directory = tmp_path / LOCALIZATION_SUBDIR
    directory.mkdir(parents=True)
    for name, table in tables.items():
        (directory / f"{name}.json").write_text(json.dumps(table), encoding="utf-8")
    catalog = LocalizationCatalog.from_game_dir(tmp_path)
    assert (catalog.card_title("ZAP"), catalog.card_description("ZAP")) == ("Zap", "Deal {Damage} damage.")
    assert catalog.power_title("GLOW_POWER") == "Glow"
    assert catalog.power_description("GLOW_POWER") == "Shines {Amount} times."
    assert catalog.power_description("DIM_POWER") == "Fades."
    assert (catalog.relic_title("PEBBLE"), catalog.relic_description("PEBBLE")) == ("Pebble", "Heal {Heal} HP.")
    assert (catalog.potion_title("FIZZ"), catalog.potion_description("FIZZ")) == ("Fizz", "Gain 2 Block.")
    assert catalog.monster_title("BLOB") == "Blob"
    assert catalog.encounter_title("BLOB_WEAK") == "Blob"
    assert catalog.card_title("NOT_A_CARD") is None


def test_catalog_without_a_localization_dir_is_empty(tmp_path):
    catalog = LocalizationCatalog.from_game_dir(tmp_path / "absent")
    assert catalog.tables == {}
    assert catalog.card_title("STRIKE_IRONCLAD") is None


@pytest.fixture(scope="module")
def live_client():
    with Sts2EngineClient(timeout_s=60.0) as client:
        yield client


@live_engine
def test_live_combat_reset_reports_a_full_state(live_client):
    frame = live_client.reset_combat(LIVE_SPEC)
    header = parse_frame_header(frame)
    state = live_client.state()
    assert state["in_combat"] is True and header.in_combat
    assert state["decision"] == "Combat" and header.decision is DecisionKind.COMBAT
    player = state["player"]
    assert player["hp"] == player["max_hp"] == header.hp == header.max_hp == 80
    assert player["energy"] == 3 and player["relics"] == ["BURNING_BLOOD"]
    assert len(state["hand"]) == 5 and all(card["id"] for card in state["hand"])
    assert state["enemies"] and all(enemy["alive"] and enemy["hp"] > 0 for enemy in state["enemies"])
    assert len(state["choices"]) == header.num_actions == len(parse_frame_labels(frame))
    assert state["choices"][-1] == ["end_turn"]
    assert "CARD.STRIKE_IRONCLAD" in live_client.vocab()


@live_engine
def test_live_step_plays_the_chosen_card(live_client):
    live_client.reset_combat(LIVE_SPEC)
    before = live_client.state()
    kind, hand_index, _target = before["choices"][0]
    assert kind == "play"
    card = before["hand"][hand_index]
    header = parse_frame_header(live_client.step(0))
    after = live_client.state()
    assert after["player"]["energy"] == before["player"]["energy"] - card["cost"]
    assert len(after["hand"]) == len(before["hand"]) - 1
    assert header.num_actions == len(after["choices"])


@live_engine
def test_live_restore_returns_to_the_snapshot(live_client):
    reset_frame = live_client.reset_combat(LIVE_SPEC)
    assert live_client.snapshot(0)["slot"] == 0
    before = live_client.state()
    live_client.step(0)
    assert live_client.state() != before
    restored_frame = live_client.restore(0)
    after = live_client.state()
    for key in ("player", "hand", "draw", "discard", "enemies", "choices", "rng_counters"):
        assert after[key] == before[key], key
    assert restored_frame == reset_frame
    assert live_client.drop(0) == {"dropped": 1, "slots": 0}


@live_engine
def test_live_illegal_action_raises_and_keeps_the_game(live_client):
    live_client.reset_combat(LIVE_SPEC)
    choices = live_client.state()["choices"]
    with pytest.raises(EngineError, match=str(len(choices))):
        live_client.step(len(choices))
    assert live_client.state()["choices"] == choices


@live_engine
def test_live_close_terminates_the_engine():
    client = Sts2EngineClient(timeout_s=60.0)
    client.reset_combat(LIVE_SPEC)
    assert client.returncode is None
    client.close()
    assert client.returncode == 0


@live_localization
def test_live_catalog_names_the_ironclad_starters():
    catalog = LocalizationCatalog.from_game_dir()
    assert catalog.card_title("STRIKE_IRONCLAD") == "Strike"
    assert catalog.card_title("DEFEND_IRONCLAD") == "Defend"
    assert catalog.card_title("BASH") == "Bash"
    assert catalog.relic_title("BURNING_BLOOD") == "Burning Blood"
    descriptions = {
        "{Damage}": catalog.card_description("STRIKE_IRONCLAD"),
        "{Block}": catalog.card_description("DEFEND_IRONCLAD"),
        "{VulnerablePower}": catalog.card_description("BASH"),
        "{Heal}": catalog.relic_description("BURNING_BLOOD"),
    }
    for field_name, text in descriptions.items():
        assert text and field_name in text and "[" not in text, text


@live_engine
@live_localization
def test_live_state_ids_resolve_in_the_catalog(live_client):
    catalog = LocalizationCatalog.from_game_dir()
    live_client.reset_combat(LIVE_SPEC)
    state = live_client.state()
    for card in state["hand"] + state["draw"]:
        assert catalog.card_title(card["id"]), card["id"]
    for relic_id in state["player"]["relics"]:
        assert catalog.relic_title(relic_id), relic_id
    for enemy in state["enemies"]:
        assert catalog.monster_title(enemy["id"]), enemy["id"]
