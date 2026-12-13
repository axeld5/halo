"""CardSelect history is the last player action within the same game, never a teacher label or batch position."""

import json

import pytest

from spire_halo.env.health import health_prompt, original_text
from spire_halo.env.previous_choice import MARKER, MENU, previous_choice_prompt
from spire_halo.env.prompts import RUN_SYSTEM_PROMPTS
from spire_halo.infra.colocated import play
from spire_halo.infra.game_audit import state_key
from spire_halo.infra.game_transport import digest
from spire_halo.policies.backends import GenerationResult
from spire_halo.scripts.previous_choice import annotate
from spire_halo.scripts.stage_modal_dataset import prompt_digest

SEEDS = [f"RUN_TRAIN_ASC_V1_{i:04d}" for i in (27, 24, 25)]


def _prompt(kind="CardSelect", desc="Select Defend"):
    text = (
        f"IRONCLAD {kind} act 1 floor 8 round 2 turn 2\nhp 10/80 block 0 energy 1/3"
        + MENU
        + f"0 {desc}\n1 Select Bash"
    )
    return [{"role": "system", "content": RUN_SYSTEM_PROMPTS["compact"]}, {"role": "user", "content": text}]


def test_boundaries_and_screening():
    raw = _prompt()
    previous = _prompt("Combat", "Play Brand")
    assert previous_choice_prompt(raw, None, 0) == raw
    assert previous_choice_prompt(raw, previous, None) == raw
    assert previous_choice_prompt(previous, raw, 0) == previous
    assert previous_choice_prompt(raw, _prompt("Combat", "End turn"), 0) == raw
    for part in ("turn 2", "floor 8", "act 1", "round 2"):
        before = _prompt("Combat", "Play Brand")
        before[1]["content"] = before[1]["content"].replace(part, part + "0")
        assert previous_choice_prompt(raw, before, 0) == raw
    for bad in [True, -1, 2]:
        with pytest.raises(ValueError):
            previous_choice_prompt(raw, previous, bad)
    for base in (raw, health_prompt(raw)):
        result = previous_choice_prompt(base, previous, 0)
        assert MARKER + "Play Brand" + MENU in result[1]["content"]
        assert original_text(result[1]["content"]) == raw[1]["content"]
        assert state_key(result) == state_key(raw)
        assert prompt_digest({"prompt": result}) == prompt_digest({"prompt": raw})
        with pytest.raises(ValueError):
            previous_choice_prompt(result, previous, 0)
        following = previous_choice_prompt(raw, result, 1)
        assert MARKER + "Select Bash" + MENU in following[1]["content"]
        assert "Play Brand" not in following[1]["content"]
    assert raw == _prompt() and previous == _prompt("Combat", "Play Brand")


class _Engine:
    def open_sibling(self):
        return _Engine()

    def close(self):
        pass

    def reset(self, seed, **kwargs):
        self.game = SEEDS.index(seed)
        self.step_no = 0
        return self.observe()

    def observe(self):
        return {
            "character": "IRONCLAD",
            "act": 1,
            "floor": 8,
            "decision": "CardSelect",
            "hp": 30,
            "max_hp": 80,
            "in_combat": False,
            "over": False,
            "won": False,
            "actions": self.legal_actions(),
        }

    def legal_actions(self):
        return [{"id": n, "action": f"Select card-{self.game}-{self.step_no}-{n}"} for n in range(2)]

    def step(self, action):
        self.step_no += 1
        return (
            self.observe(),
            0,
            self.step_no == [1, 3, 2][self.game],
            {"seed": SEEDS[self.game], "invalid_actions": 0, "truncated": False, "stuck": False},
        )


class _Backend:
    mode = "compact"
    constrain_legal_actions = True

    def __init__(self):
        self.rounds = []

    def generate_batch(self, prompts, *, legal_action_ids_batch, temperature):
        self.rounds.append(prompts)
        return [GenerationResult(text="1") for _ in prompts]


def test_joint_slot_reuse_and_default():
    for enabled in (False, True):
        backend = _Backend()
        report = play(_Engine(), backend, SEEDS, width=2, decoder="joint", previous_choice=enabled)
        assert [g["actions"] for g in report["games"]] == [[1], [1, 1, 1], [1, 1]]
        assert report.get("previous_choice", False) == enabled
        assert [len(r) for r in backend.rounds] == [2, 2, 2]
        for batch, slots in zip(backend.rounds, [[(0, 0), (1, 0)], [(1, 1), (2, 0)], [(1, 2), (2, 1)]], strict=True):
            for prompt, (game, n) in zip(batch, slots, strict=True):
                text = prompt[1]["content"]
                assert f"Select card-{game}-{n}-1" in text
                if n and enabled:
                    assert MARKER + f"Select card-{game}-{n - 1}-1" + MENU in text
                else:
                    assert MARKER not in text


def _row(seed, step, prompt):
    return {
        "seed": seed,
        "id": f"{seed}#student_trial:{step}",
        "prompt": prompt,
        "rewards": [0.99, 0.01],
        "completions": [[{"role": "assistant", "content": str(i)}] for i in range(2)],
    }


def _screen(tmp_path, rows, picks, teacher=0):
    diagnostics = {}
    verified = {}
    for row, pick in zip(rows, picks, strict=True):
        seed = row["seed"]
        step = int(row["id"].split(":")[-1])
        diagnostics[row["id"]] = {"seed": seed, "step": step, "kept": True, "student_id": pick, "teacher_id": teacher}
        verified[seed] = {"decisions": step + 1}
    (tmp_path / "diagnostics.json").write_text(
        "{\n" + ",\n".join(json.dumps(k) + ":" + json.dumps(v) for k, v in diagnostics.items()) + "\n}\n"
    )
    (tmp_path / "kl.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    m = tmp_path / "manifest.json"
    m.write_text(
        json.dumps(
            {
                "arm": "trial",
                "verified": verified,
                "sha": {f: digest(tmp_path / f) for f in ("diagnostics.json", "kl.jsonl")},
            }
        )
    )
    return digest(m)


def test_shuffled_training_and_history(tmp_path):
    seed = SEEDS[0]
    rows = [
        _row(seed, 0, _prompt("Combat", "Play Teacher")),
        _row(seed, 1, _prompt()),
        _row(seed, 3, _prompt()),
        _row(SEEDS[1], 4, _prompt()),
        _row(SEEDS[1], 5, _prompt("Combat", "Play Future")),
    ]
    sample = tmp_path / "train"
    sample.write_text("".join(json.dumps(r) + "\n" for r in rows[1:][::-1]))
    for tag, picks in enumerate(([1, 0, 1, 0, 1], [1, 1, 0, 1, 0])):
        pin = _screen(tmp_path, rows, picks, teacher=tag)
        out = tmp_path / f"out{tag}"
        stats = annotate(tmp_path, sample, out, manifest_sha256=pin)
        assert stats["changed"] == 1
        updated = [json.loads(line) for line in out.read_text().splitlines()]
        expected = previous_choice_prompt(rows[1]["prompt"], rows[0]["prompt"], 1)
        assert MARKER + "Select Bash" + MENU in expected[1]["content"]
        assert "Teacher" not in expected[1]["content"] and "Future" not in expected[1]["content"]
        assert updated == rows[2:][::-1] + [rows[1] | {"prompt": expected}]
    assert (tmp_path / "out0").read_bytes() == (tmp_path / "out1").read_bytes()


def test_refuse_tampering(tmp_path):
    row = _row(SEEDS[0], 0, _prompt())
    pin = _screen(tmp_path, [row], [0])
    train = tmp_path / "train"
    out = tmp_path / "out"
    for bad in (row | {"rewards": [0, 1]}, row | {"seed": "other"}, row | {"source_seeds": ["other"]}):
        train.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            annotate(tmp_path, train, out, manifest_sha256=pin)
        assert not out.exists()
    train.write_text(json.dumps(row))
    (tmp_path / "diagnostics.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        annotate(tmp_path, train, out, manifest_sha256=pin)
    assert not out.exists()


def test_inference_matches_training_and_keeps_anchor(tmp_path):
    backend = _Backend()
    play(_Engine(), backend, SEEDS, width=2, decoder="joint", previous_choice=True)
    raw = _Backend()
    play(_Engine(), raw, SEEDS, width=2, decoder="joint")
    # Second game moves from slot 1 to 0 as the first game ends.
    first, second = raw.rounds[0][1], raw.rounds[1][0]
    rows = [_row(SEEDS[1], 0, first), _row(SEEDS[1], 1, second)]
    anchor = _row(SEEDS[0], 0, second) | {"id": SEEDS[0] + ":0"}
    sample = tmp_path / "input"
    sample.write_text(json.dumps(anchor) + "\n" + json.dumps(rows[1]) + "\n")
    pin = _screen(tmp_path, rows, [1, 0])
    out = tmp_path / "result"
    annotate(tmp_path, sample, out, manifest_sha256=pin)
    unchanged, changed = map(json.loads, out.read_text().splitlines())
    assert unchanged == anchor
    assert changed["prompt"] == backend.rounds[1][0] != second
    with pytest.raises(FileExistsError):
        annotate(tmp_path, sample, out, manifest_sha256=pin)
