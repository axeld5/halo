"""Private replay invariants without remote services or checkpoint downloads."""

from collections import Counter

import pytest

from spire_halo.infra.game_benchmark import compare, layouts, read_trace
from spire_halo.infra.game_profile import ProfileBackend, profile
from spire_halo.infra.game_worker import SEEDS


def trace(i):
    return {
        "event": {"request": i, "prompts": [[{"role": "user", "content": "x" * i}]], "legal": [[1, 0]]},
        "reply": {"request": i, "texts": ["0"]},
        "seconds": 0.5,
    }


def test_mixed_and_reordered_keep_identity_and_partial_batch():
    groups, times = read_trace(map(trace, range(1, 6)), "kl", Counter())
    plans = layouts(groups, {g[0].key: i for i, g in enumerate(groups)})
    assert times == [0.5] * 5
    assert [r.step for g in plans["mixed"] for r in g] == [0, 4, 1, 3, 2]
    assert [len(g) for g in plans["packed"]] == [4, 1]
    for plan in plans.values():
        assert compare(plan, lambda ps, menus: ["1" if len(p[0]["content"]) == 2 else "0" for p in ps]) == [
            {"key": ("kl", SEEDS[0], 1, (1, 0)), "expected": 0, "actual": 1}
        ]
        with pytest.raises(ValueError):
            compare(plan, lambda ps, menus: [])
        with pytest.raises(ValueError, match="invalid action"):
            compare(plan, lambda ps, menus: ["2"] * len(ps))


def test_multigame_positions_and_stale_replies():
    row = trace(1)
    row["positions"] = [[SEEDS[2], 0], [SEEDS[1], 0]]
    row["event"]["prompts"].append([])
    row["event"]["legal"].append([3, 5])
    row["reply"]["texts"].append("5")
    groups, _ = read_trace([row], "base", Counter())
    assert groups[0][1].key == ("base", SEEDS[1], 0, (3, 5))
    with pytest.raises(ValueError, match="invalid step"):
        read_trace([row], "base", Counter({SEEDS[2]: 1}))
    row["reply"]["request"] = 2
    with pytest.raises(ValueError, match="out of order"):
        read_trace([row], "base", Counter())


def test_profile_uses_actual_greedy_forward(monkeypatch):
    torch = pytest.importorskip("torch")
    from spire_halo.tests.test_hf_backend import _backend  # noqa: PLC0415

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    tiny = _backend(mode="compact", constrain_legal_actions=True)
    backend = ProfileBackend.from_loaded(
        tiny._model, tiny._tokenizer, model_name_or_path="tiny", mode="compact", constrain_legal_actions=True
    )
    groups, _ = read_trace([trace(1), trace(2)], "sft", Counter())
    rows = groups[0] + groups[1]
    result = profile(backend, {"packed": [rows]}, compare, {rows[0].key})
    for layout in result["layouts"].values():
        diag = layout["watched"][0]["scores"]
        assert set(diag["logits"]) == {0, 1}
        assert diag["margin"] == abs(diag["logits"][0] - diag["logits"][1])
        assert layout["seconds"]["prefill_with_position_ids"] > 0
        assert layout["seconds"]["score_and_decode"] > 0
        assert bool([d for d in layout["differences"] if d["key"] == rows[0].key]) == (
            diag["logits"][1] > diag["logits"][0]
        )
    assert not tiny._model._forward_hooks
