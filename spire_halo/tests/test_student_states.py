"""Private student trajectory safeguards."""

from types import SimpleNamespace

import pytest

from spire_halo.infra import student_states as states


def test_training_roots_only():
    assert len(set(states.TRAIN_ROOTS)) == 25
    assert all(seed.startswith("RUN_TRAIN_ASC_V1_") for seed in states.TRAIN_ROOTS)
    assert states.TRAIN_ROOTS[0].endswith("0024") and states.TRAIN_ROOTS[-1].endswith("0048")


@pytest.fixture
def games(monkeypatch):
    monkeypatch.setattr(states, "render_observation_prompt", lambda obs, mode: [{"role": "user", "content": obs}])
    env = SimpleNamespace(legal_actions=lambda: [{"id": 0}, {"id": 1}])
    live = [SimpleNamespace(env=env, observation=prompt) for prompt in ("first", "second")]
    dist = SimpleNamespace(action_probs=(0.2, 0.8), best_action_id=1)
    monkeypatch.setattr(states, "score_live", lambda *args: [dist, dist])
    return live


def test_model_sees_no_teacher_and_steps_its_own_choice(games):
    def choose(event):
        assert set(event) == {"prompts", "request", "legal"}
        assert event["legal"] == [[0, 1], [0, 1]]
        return {"request": 3, "texts": ["0", "1"]}

    result = states.moves(games, None, choose, 3)
    assert [r.action_id for r in result] == [0, 1]
    obs, teacher, pick = result[0].record
    assert (obs, teacher.best_action_id, pick) == ("first", 1, 0)


@pytest.mark.parametrize(
    "reply", [{"request": 2, "texts": ["0", "0"]}, {"request": 3, "texts": ["0"]}, {"request": 3, "texts": ["2", "1"]}]
)
def test_bad_student_response(games, reply):
    with pytest.raises(ValueError):
        states.moves(games, None, lambda _: reply, 3)
