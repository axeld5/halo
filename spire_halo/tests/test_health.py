"""Parity of the visible health features across training, audit and gameplay."""

import json
import random

import pytest

from spire_halo.env.health import health_prompt, health_text, original_text
from spire_halo.env.prompts import render_observation_prompt
from spire_halo.infra.game_audit import state_key
from spire_halo.policies.backends import GenerationResult
from spire_halo.policies.expert_teacher import TeacherDistribution
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.scripts.health_rows import convert
from spire_halo.scripts.stage_modal_dataset import prompt_digest
from spire_halo.training.distill_dataset import DistillOptions, build_decision_rows

MENU = "\nactions:\n0 End turn\n1 Use Potion"
COMBAT = (
    "IRONCLAD Combat round 1 turn 1\nhp 19/80 block 5 energy 1/3\n"
    "enemy 0 A hp 4/6 block 2 intent Attack 4x3, Buff powers: -\n"
    "enemy 1 B hp 7/7 block 0 intent DeathBlow 7x1 powers: -"
)


def test_multi_hit_block_and_unknown():
    enriched = health_text(COMBAT + MENU)
    assert "23% HP (critical), missing 61" in enriched
    assert "shown attacks 19, unblocked 14, HP after block only 5" in enriched
    assert enriched.endswith(MENU)
    assert original_text(enriched) == COMBAT + MENU
    for intent in ("-", "Attack", "Unknown", "Attack -1x3"):
        assert "shown attacks" not in health_text(COMBAT.replace("Attack 4x3", intent) + MENU)
    assert "unblocked 0, HP after block only 19" in health_text(COMBAT.replace("block 5", "block 20") + MENU)
    assert "HP after block only 0" in health_text(COMBAT.replace("Attack 4x3", "Attack 8x3") + MENU)
    with pytest.raises(ValueError):
        health_text(enriched)
    with pytest.raises(ValueError):
        original_text(enriched.replace("missing 61", "missing 1"))


@pytest.mark.parametrize(
    "hp,band", [(20, "critical"), (21, "low"), (40, "low"), (41, "above half"), (80, "above half")]
)
def test_export_and_live_parity(hp, band):
    obs = {
        "character": "IRONCLAD",
        "decision": "RestSite",
        "act": 1,
        "floor": 8,
        "in_combat": False,
        "hp": hp,
        "max_hp": 80,
        "over": False,
        "won": False,
        "gold": 34,
        "potions": [],
        "potion_slots": 2,
        "relics": [],
        "deck_cards": [],
        "deck_count": 0,
        "actions": [{"id": 0, "action": "Rest site: Rest"}, {"id": 1, "action": "Rest site: Smith"}],
    }
    original = render_observation_prompt(obs, mode="compact")
    prompt = health_prompt(original)
    assert f"({band})" in prompt[1]["content"] and "shown attacks" not in prompt[1]["content"]
    assert prompt_digest({"prompt": original}) == prompt_digest({"prompt": prompt})
    assert state_key(original) == state_key(prompt)
    dist = TeacherDistribution((0.8, 0.2), (-0.22, -1.61), 0, 0.0, 0.5)
    rows = build_decision_rows(
        obs,
        dist,
        DistillOptions(health_summary="health_v1"),
        random.Random(42),
        row_id="a",
        seed="train",
        step=1,
        eval_fields={},
    )
    assert rows.kl["prompt"] == rows.sft["messages"][:-1] == rows.eval["prompt"] == prompt
    assert rows.eval["teacher_probs"] == [0.8, 0.2]

    class Capture:
        def generate_batch(self, messages_batch, **kwargs):
            assert messages_batch == [prompt]
            return [GenerationResult(text="0")]

    LLMActionPolicy(Capture(), prompt_mode="compact", health_summary="health_v1").decide(obs, obs["actions"])
    with pytest.raises(ValueError, match="compact"):
        render_observation_prompt(obs, health_summary="health_v1")


def test_rest_scope_and_archive(tmp_path):
    assert health_text(COMBAT + MENU, "rest_v1") == COMBAT + MENU
    p = [
        {"role": "system", "content": "game"},
        {"role": "user", "content": "IRONCLAD RestSite act 1\nhp 10/80 gold 0" + MENU},
    ]
    reply = {"role": "assistant", "content": "0"}
    rows = [{"prompt": p, "rewards": [1, 0]}, {"messages": [*p, reply]}]
    src = tmp_path / "raw"
    dst = tmp_path / "rest"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    convert(src, dst, "rest_v1")
    a, b = map(json.loads, dst.read_text().splitlines())
    assert a["rewards"] == [1, 0] and b["messages"] == [*a["prompt"], reply]
    assert "12% HP" in a["prompt"][1]["content"]
    with pytest.raises(FileExistsError):
        convert(src, dst, "rest_v1")
    with pytest.raises(ValueError, match="row 1"):
        convert(dst, tmp_path / "twice", "rest_v1")
    assert not (tmp_path / "twice").exists()
