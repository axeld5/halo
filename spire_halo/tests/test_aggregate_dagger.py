"""Small synthetic student episodes exercise collection, isolation and allocation together."""

import json

import pytest

from spire_halo.env.prompts import RUN_SYSTEM_PROMPTS
from spire_halo.infra.game_audit import state_key
from spire_halo.infra.game_transport import digest
from spire_halo.scripts.aggregate_dagger import TRAIN_FILE, aggregate

ROOT = "RUN_TRAIN_ASC_V1_0049"


def prompt(tag):
    return [
        {"role": "system", "content": RUN_SYSTEM_PROMPTS["compact"]},
        {
            "role": "user",
            "content": f"IRONCLAD Combat act 1 floor {tag}\nhand: 0 Strike, 1 Defend\nactions:\n0 End turn\n1 Use Power Potion",
        },
    ]


def collection(path, tags, seed=ROOT):
    path.mkdir()
    folder = path / "episodes"
    folder.mkdir()
    manifest = path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"teacher": "t", "roots": [seed], "spec": {"prompt_mode": "compact", "view": "early"}, "adapter": {}}
        )
    )
    info = {
        "character": "IRONCLAD",
        "ascension": 10,
        "seed": seed,
        "invalid_actions": 0,
        "invalid_terminated": False,
        "stuck": False,
        "truncated": False,
        "victory": False,
        "defeat": True,
    }
    labels, kl = [], []
    for i, tag in enumerate(tags):
        common = {"id": f"{seed}#student_early:{i}", "seed": seed, "prompt": prompt(tag)}
        probs = [0.1, 0.9] if i % 2 else [0.8, 0.2]
        labels.append(
            common
            | {
                "step": i,
                "student_action": 0,
                "teacher_probs": probs,
                "best_action_id": i % 2,
                "legal_action_ids": [0, 1],
                "prompt_mode": "compact",
            }
        )
        kl.append(
            common
            | {
                "source_seeds": [seed],
                "rewards": probs,
                "completions": [[{"role": "assistant", "content": str(j)}] for j in range(2)],
            }
        )
    f = folder / f"{seed}.json"
    f.write_text(json.dumps({"arm": "early", "info": info, "labels": labels, "kl": kl}))
    (path / f.name).write_text(json.dumps({"seed": seed, "arm": "early", "sha256": digest(f), "decisions": len(tags)}))
    return ("early", manifest, folder, path)


@pytest.fixture
def dev(tmp_path):
    p = tmp_path / "heldout.jsonl"
    row = {"seed": "DEV_VAL_ASC_V1_0010", "prompt": prompt(5)}
    row["prompt"][1]["content"] = row["prompt"][1]["content"].replace("0 Strike, 1 Defend", "0 Defend, 1 Strike")
    p.write_text(json.dumps(row) + "\n")
    return p


def test_rebuild_newest_first_and_no_training_metadata(tmp_path, dev):
    rounds = [collection(tmp_path / "first", [1, 2, 3, 5]), collection(tmp_path / "next", [1, 4, 6])]
    out = tmp_path / "a"
    report = aggregate(rounds, [dev], out, limit=5)
    assert report["counts"] == {"raw": 7, "heldout_or_quarantine": 1, "duplicate": 1}
    selected = list(map(json.loads, (out / TRAIN_FILE).read_text().splitlines()))
    side = list(map(json.loads, (out / "provenance.jsonl").read_text().splitlines()))
    assert [r["id"] for r in selected] == [r["id"] for r in side]
    assert len({r["id"] for r in selected}) == 5
    assert next(r for r in side if r["state"] == state_key(prompt(1)))["round"] == 1
    assert all(set(r) == {"seed", "id", "prompt", "rewards", "completions"} for r in selected)
    assert report == aggregate(rounds, [dev], tmp_path / "b", limit=5)
    with pytest.raises(FileExistsError):
        aggregate(rounds, [dev], out, limit=5)


def test_balance_rounds_and_decisions(tmp_path, dev):
    rounds = [collection(tmp_path / "one", range(10, 30)), collection(tmp_path / "two", range(30, 40))]
    report = aggregate(rounds, [dev], tmp_path / "out", limit=8)
    assert report["by_category"] == {"use": 4, "hold": 4}
    assert report["by_round"] == {"0": 4, "1": 4}


def test_extra_masks_and_atomic_failure(tmp_path, dev):
    spec = collection(tmp_path / "first", [1, 2, 3])
    binary = tmp_path / "states.bin"
    binary.write_bytes(bytes.fromhex(state_key(prompt(1))))
    text = tmp_path / "blocked.txt"
    text.write_text(state_key(prompt(2)) + "\n")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="only 1 eligible"):
        aggregate([spec], [dev], out, limit=2, state_keys=[binary], quarantine=[text])
    assert not out.exists()


@pytest.mark.parametrize("seed", ["DEV_VAL_ASC_V1_0012", "RUN_TRAIN_ASC_V1_9999", "RUN_TRAIN_ASC_V1_0049:0"])
def test_allowlist(tmp_path, dev, seed):
    with pytest.raises(ValueError, match="training roots"):
        aggregate([collection(tmp_path / "bad", [1], seed)], [dev], tmp_path / "out", limit=1)


def test_seed_collision(tmp_path, dev):
    dev.write_text(json.dumps({"seed": ROOT, "prompt": prompt(10)}))
    with pytest.raises(ValueError, match="held-out"):
        aggregate([collection(tmp_path / "bad", [1])], [dev], tmp_path / "out", limit=1)


@pytest.mark.parametrize("problem", ["receipt", "probability", "menu", "source", "stuck", "invalid_action", "prompt"])
def test_fail_closed(tmp_path, dev, problem):
    spec = collection(tmp_path / "source", [1])
    path = spec[2] / f"{ROOT}.json"
    game = json.loads(path.read_text())
    row, label = game["kl"][0], game["labels"][0]
    if problem == "probability":
        row["rewards"] = label["teacher_probs"] = [1, 0.5]
    elif problem == "menu":
        row["completions"].reverse()
    elif problem == "source":
        label["metadata"] = {"source_seeds": ["DEV_VAL_ASC_V1_0012"]}
    elif problem == "stuck":
        game["info"]["stuck"] = True
    elif problem == "invalid_action":
        label["student_action"] = 2
    elif problem == "prompt":
        row["prompt"] = label["prompt"] = prompt(ROOT)
    path.write_text(json.dumps(game, indent=2))
    if problem != "receipt":
        receipt = spec[3] / path.name
        receipt.write_text(json.dumps(json.loads(receipt.read_text()) | {"sha256": digest(path)}))
    with pytest.raises(ValueError):
        aggregate([spec], [dev], tmp_path / "out", limit=1)


def test_multi_policy_manifest_and_root_balance(tmp_path, dev):
    spec = collection(tmp_path / "source", [1, 2, 3, 4])
    second = collection(tmp_path / "second", [10, 11, 12, 13], seed="RUN_TRAIN_ASC_V1_0050")
    _, manifest, folder, receipts = spec
    name = "RUN_TRAIN_ASC_V1_0050.json"
    (second[2] / name).rename(folder / name)
    (second[3] / name).rename(receipts / ("early_" + name))
    manifest.write_text(
        json.dumps(
            {
                "teacher": "t",
                "roots": [ROOT, "RUN_TRAIN_ASC_V1_0050"],
                "policies": {"early": [{"prompt_mode": "compact", "view": "early"}, {}]},
            }
        )
    )
    report = aggregate([spec], [dev], tmp_path / "out", limit=4)
    assert report["by_root"] == {ROOT: 2, "RUN_TRAIN_ASC_V1_0050": 2}
    assert aggregate([spec], [dev], tmp_path / "subset", limit=4, exclude_roots=[ROOT])["by_root"] == {
        "RUN_TRAIN_ASC_V1_0050": 4
    }
