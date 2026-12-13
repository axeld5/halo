"""Local inference preserves singleton shapes and keeps game ownership across slot reuse."""

import pytest

from spire_halo.infra.colocated import LocalChooser, play
from spire_halo.policies.backends import GenerationResult

SEEDS = [f"RUN_TRAIN_ASC_V1_{i:04d}" for i in (27, 24, 25)]


class Engine:
    closed = False

    def open_sibling(self):
        self.sibling = Engine()
        return self.sibling

    def reset(self, seed, **kwargs):
        self.seed = seed
        self.remaining = int(seed[-1]) - 3
        return self.observation()

    def observation(self):
        return {
            "character": "IRONCLAD",
            "decision": "Map",
            "in_combat": False,
            "hp": 70,
            "max_hp": 80,
            "gold": 99,
            "over": False,
            "won": False,
            "actions": self.legal_actions(),
        }

    def legal_actions(self):
        return [{"id": i, "action": str(i)} for i in range(self.remaining + 1)]

    def step(self, action):
        assert action == self.remaining
        self.remaining -= 1
        info = {"seed": self.seed, "truncated": False, "invalid_actions": 0, "stuck": False}
        return self.observation(), 0, not self.remaining, info

    def close(self):
        self.closed = True


class Backend:
    mode = "compact"
    constrain_legal_actions = True

    def generate_batch(self, prompts, *, legal_action_ids_batch, temperature):
        assert len(prompts) == len(legal_action_ids_batch) == 1 and temperature == 0
        return [GenerationResult(text=str(legal_action_ids_batch[0][-1]))]


def test_refill_and_order():
    env = Engine()
    result = play(env, Backend(), SEEDS, width=2)
    assert result["rounds"] == 4
    assert [g["info"]["seed"] for g in result["games"]] == SEEDS
    assert [g["actions"] for g in result["games"]] == [[4, 3, 2, 1], [1], [2, 1]]
    assert env.sibling.closed and not env.closed


def test_prefix_opt_in(monkeypatch):
    pytest.importorskip("torch")
    calls = []

    def prefix(backend, prompts, menus):
        calls.append(len(prompts))
        return [str(menu[-1]) for menu in menus]

    monkeypatch.setattr("spire_halo.infra.game_greedy.prefix_round", prefix)
    result = play(Engine(), Backend(), SEEDS, width=2, decoder="prefix")
    assert result["games"] == play(Engine(), Backend(), SEEDS)["games"]
    assert calls == [2, 2, 2, 1]


def test_invalid_action_closes_siblings(monkeypatch):
    env, backend = Engine(), Backend()
    monkeypatch.setattr(backend, "generate_batch", lambda *a, **k: [GenerationResult(text="77")])
    with pytest.raises(ValueError, match="illegal_action_id"):
        play(env, backend, SEEDS, width=2)
    assert env.sibling.closed


def test_refuse_malformed_inputs():
    with pytest.raises(ValueError, match="decoder"):
        LocalChooser(Backend(), decoder="other")
    with pytest.raises(ValueError, match="round"):
        LocalChooser(Backend())({"prompts": ["one"], "legal": []})
    for seeds in ([], SEEDS * 2, ["other"]):
        with pytest.raises(ValueError, match="training seeds"):
            play(None, Backend(), seeds)
    with pytest.raises(ValueError, match="width"):
        play(None, Backend(), SEEDS, width=9)


def test_selective_opt_in(monkeypatch):
    pytest.importorskip("torch")
    calls = []

    def greedy(backend, prompts, menus, *, variant):
        calls.append((variant, len(prompts)))
        return [str(menu[-1]) for menu in menus]

    monkeypatch.setattr("spire_halo.infra.game_greedy.greedy_actions", greedy)
    event = {"prompts": [[]] * 7, "legal": [[0, i] for i in range(1, 8)], "request": 3}
    actual = LocalChooser(Backend(), decoder="selective")(event)
    assert actual == {"request": 3, "texts": list("1234567")}
    assert calls == [("selective", 4), ("selective", 3)]


def test_joint_refill_and_order(monkeypatch):
    backend = Backend()
    calls = []

    def joint(prompts, *, legal_action_ids_batch, temperature):
        assert temperature == 0
        assert len(prompts) == len(legal_action_ids_batch)
        calls.append([ids[-1] for ids in legal_action_ids_batch])
        return [GenerationResult(text=str(ids[-1])) for ids in legal_action_ids_batch]

    monkeypatch.setattr(backend, "generate_batch", joint)
    result = play(Engine(), backend, SEEDS, width=2, decoder="joint")
    assert result["games"] == play(Engine(), Backend(), SEEDS)["games"]
    assert calls == [[4, 1], [3, 2], [2, 1], [1]]


@pytest.mark.parametrize("count", [1, 3])
def test_joint_rejects_bad_reply_count(monkeypatch, count):
    env, backend = Engine(), Backend()
    monkeypatch.setattr(backend, "generate_batch", lambda *a, **k: [GenerationResult(text="1")] * count)
    with pytest.raises(ValueError, match="one reply per live game"):
        play(env, backend, SEEDS, width=2, decoder="joint")
    assert env.sibling.closed
