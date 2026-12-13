"""Audit immutable live traces and identify training overlaps without reading a model."""

import gzip
import json

import pytest

from spire_halo.infra.game_audit import decisions, screen, state_key, verify_game
from spire_halo.infra.game_worker import SEEDS


def prompt(slots="0 A, 1 B", moves="0 left\n1 right"):
    return [{"role": "user", "content": f"combat\nhand: {slots}\npotions: -\nactions:\n{moves}"}]


def test_slot_order_and_multiplicity():
    assert state_key(prompt()) == state_key(prompt("0 B, 1 A", "0 right\n1 left"))
    assert state_key(prompt()) != state_key(prompt("0 B, 1 A, 2 A"))
    assert state_key(prompt()) != state_key(prompt(moves="0 left\n1 left"))


def test_screen_identifies_training_line_without_disclosing_state(tmp_path):
    path = tmp_path / "train.jsonl"
    row = {"prompt": prompt("1 B, 0 A"), "seed": "RUN_TRAIN_ASC_V1_0099"}
    path.write_text(json.dumps(row) + "\n")
    matches = {state_key(prompt()): {("sft", SEEDS[0], 3)}}
    assert screen(path, matches)["overlap"] == [{"line": 1, "seeds": [row["seed"]], "matches": [("sft", SEEDS[0], 3)]}]
    for bad in ["", SEEDS[0]]:
        path.write_text(json.dumps(row | {"seed": bad}) + "\n")
        with pytest.raises(ValueError, match="unapproved"):
            screen(path, matches)


def test_trace_retry_retains_completed_games(tmp_path):
    def save(n, positions, text):
        event = {"prompts": [prompt()], "legal": [[0, 1]], "request": 1}
        row = {"event": event, "reply": {"request": 1, "texts": [text]}}
        if positions:
            row["positions"] = positions
        with gzip.open(tmp_path / f"{n}.jsonl.gz", "wt") as f:
            f.write(json.dumps(row) + "\n")

    save(1, None, "1")
    save(2, [[SEEDS[1], 0]], "0")
    save(10, [[SEEDS[1], 0]], "1")
    assert decisions(tmp_path) == {s: [(prompt(), [0, 1], "1")] for s in SEEDS[:2]}
    save(11, [[SEEDS[1], 2]], "1")
    with pytest.raises(ValueError, match="position"):
        decisions(tmp_path)


def test_incomplete_game_rejected_before_action():
    class Fake:
        def reset(self, **kwargs):
            return {}

    with pytest.raises(ValueError, match="incomplete"):
        verify_game(Fake(), SEEDS[0], [], {"decisions": 12})


def test_run_potion_slots_ignore_order_and_retain_capacity():
    def state(capacity, items):
        return [{"role": "user", "content": f"map\npotions 2/{capacity}: {items}\nactions:\n0 left\n1 right"}]

    key = state_key(state(3, "0 red, 2 blue"))
    assert key == state_key(state(3, "0 blue, 1 red"))
    assert key != state_key(state(2, "0 blue, 1 red"))
