"""Training-only recovery branch checks."""

from types import SimpleNamespace

import pytest

from spire_halo.infra import recovery


class Game:
    last_frame = b""

    def reset(self, **kwargs):
        self.moves = []
        return {"in_combat": False}

    def legal_actions(self):
        return [{"id": 0}, {"id": 1}]

    def step(self, action):
        self.moves.append(action)
        return {"in_combat": True}, 0, len(self.moves) == 3, {"invalid_actions": 0, "stuck": False, "truncated": False}


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.setattr(recovery, "render_observation_prompt", lambda obs, mode: [obs])
    monkeypatch.setattr(recovery, "build_episode_rows", lambda *a, **kw: ([], []))
    dist = SimpleNamespace(best_action_id=1, action_probs=(0.1, 0.9))
    return Game(), SimpleNamespace(score=lambda *_: dist), recovery.ROOTS[0]


def test_recovery_replays_prefix_and_changes_only_pivot(pilot):
    env, teacher, seed = pilot
    result = recovery.rollout(env, teacher, seed, lambda *_: 0)
    assert result["pivot"] == 1 and env.moves == [0, 0, 1]
    prefix = result["trace"][:2]
    control = recovery.rollout(env, teacher, seed, None, prefix=prefix)
    assert control["pivot"] == 1 and env.moves == [0, 1, 1]
    prefix[1]["legal"] = [1, 0]
    with pytest.raises(ValueError, match="prefix"):
        recovery.rollout(env, teacher, seed, None, prefix=prefix)


def test_no_disagreement_or_invalid_choice(pilot):
    assert recovery.rollout(*pilot, lambda *_: 1)["pivot"] is None
    with pytest.raises(ValueError, match="illegal"):
        recovery.rollout(*pilot, lambda *_: None)


@pytest.mark.parametrize("seed", ["DEV_VAL_ASC_V1_0008", "EVAL_FINAL_ASC_V1_0000", "RUN_TRAIN_ASC_V1_0074"])
def test_split_guard(seed):
    with pytest.raises(ValueError, match="allocation"):
        recovery.rollout(None, None, seed, None)


def test_compare_branches_detects_reconvergence_and_bad_teacher_moves():
    pivot = {"prompt": [], "legal": [0, 1], "teacher": 1, "student": 0, "gap": 0.9}

    def branch(choice, states):
        labels = [
            {"step": i, "best_action_id": 1, "prompt": [{"role": "user", "content": state}]}
            for i, state in enumerate(states)
        ]
        tail = [{"step": i, "actor": "teacher", "action": 1} for i in range(1, len(states))]
        return {"pivot": 0, "info": {}, "trace": [pivot | {"action": choice}, *tail], "labels": labels}

    student = branch(0, ["start", "new", "shared"])
    control = branch(1, ["start", "different", "shared"])
    assert recovery.compare_branches(student, control)["steps_absent_from_control"] == [1]
    student["trace"][1]["action"] = 0
    with pytest.raises(ValueError, match="non-teacher"):
        recovery.compare_branches(student, control)
