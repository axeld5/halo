"""One-host development panel checks without network calls."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from spire_halo.infra import fast_panel
from spire_halo.infra.game_audit import decisions
from spire_halo.infra.game_worker import SEEDS, difficulty_rules


def test_local_pilot(tmp_path, monkeypatch):
    seed = SEEDS[0]
    row = difficulty_rules(0) | {
        "seed": seed,
        "decision": "GameOver",
        "decisions": 1,
        "steps": 1,
        "hp": 0,
        "max_hp": 80,
        "floor": 2,
        "act": 1,
        "acts_cleared": 0,
        "reward": 0.04,
        "defeat": True,
        "invalid_actions": 0,
        "victory": False,
        "run_won": False,
        "truncated": False,
        "stuck": False,
        "invalid_terminated": False,
        "act_cleared": False,
    }
    sent = []

    @contextmanager
    def worker():
        yield (
            iter(
                [{"replay": True}, {"request": 1, "prompts": [[]], "legal": [[0, 1]]}, {"result": row}, {"done": True}]
            ),
            sent.append,
        )

    monkeypatch.setattr(fast_panel, "local", worker)
    backend = SimpleNamespace(
        mode="compact", constrain_legal_actions=True, generate_batch=lambda *a, **kw: [SimpleNamespace(text="1")]
    )
    folder = tmp_path / "pilot"
    report = fast_panel.run_panel(backend, folder, count=1, ascension=0)
    assert report["per_run"] == [row]
    assert report["rounds_by_live_games"] == {"1": 1}
    assert 0 <= report["policy_s"] <= report["elapsed_s"]
    assert json.loads(sent[0]) == {"seeds": [seed], "batch": 4, "ascension": 0}
    assert decisions(folder) == {seed: [([], [0, 1], "1")]}
    with pytest.raises(FileExistsError):
        fast_panel.run_panel(backend, folder, count=1, ascension=0)
