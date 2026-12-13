"""Tests for the full-run A10 dataset path: `full_a10_pipeline` (assemble, mix-dagger, report) and
`stage_modal_dataset` (the manifest, the seed-leak gate and the Modal upload), on synthetic exported rows."""

import hashlib
import json
import re
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pytest

from spire_halo.infra.distill_jobs import COMBINED_EVAL_DIR, DATASET_MANIFEST_FILE, TRAIN_FILES
from spire_halo.scripts import full_a10_pipeline, stage_modal_dataset
from spire_halo.scripts.export_teacher_data import EVAL_FILE, GRPO_FILE, KL_FILE, SFT_FILE
from spire_halo.scripts.stage_modal_dataset import base_seed, decision_kind, row_seeds

MACRO_KINDS = ("MAP", "CARD_REWARD", "SHOP", "REST_SITE", "EVENT", "REWARDS")


def _prompt(seed: str, step: int, kind: str) -> list[dict[str, str]]:
    user = f"IRONCLAD {kind}" + (" round 1 turn 1" if kind == "COMBAT" else "") + f"\nstate {seed} {step}\nactions:"
    return [{"role": "system", "content": "Pick an action id."}, {"role": "user", "content": user}]


def _kl_row(seed: str, step: int, kind: str = "COMBAT", tag: str = "") -> dict[str, Any]:
    return {
        "prompt": _prompt(seed, step, kind),
        "completions": [[{"role": "assistant", "content": str(i)}] for i in range(2)],
        "rewards": [0.7, 0.3],
        "metadata": {"seed": f"{seed}{tag}", "step": step},
    }


def _sft_row(seed: str, step: int, kind: str = "COMBAT") -> dict[str, Any]:
    return {"messages": [*_prompt(seed, step, kind), {"role": "assistant", "content": "0"}], "id": f"{seed}:{step}"}


def _eval_row(seed: str, step: int, kind: str = "COMBAT") -> dict[str, Any]:
    return {"id": f"{seed}:{step}", "seed": seed, "step": step, "prompt": _prompt(seed, step, kind)}


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _export_dir(root: Path, prefix: str, *, combat: int, macro: int) -> Path:
    """An `export_teacher_data`-like train directory: `combat` combat and `macro` macro decisions of runs `prefix`_i."""
    kinds = ["COMBAT"] * combat + [MACRO_KINDS[i % len(MACRO_KINDS)] for i in range(macro)]
    states = [(f"{prefix}_{i % 3}", i, kind) for i, kind in enumerate(kinds)]
    _write_rows(root / KL_FILE, [_kl_row(seed, step, kind, tag=f"#c{step}_shuf1") for seed, step, kind in states])
    _write_rows(root / GRPO_FILE, [_kl_row(seed, step, kind) for seed, step, kind in states[::2]])
    _write_rows(root / SFT_FILE, [_sft_row(seed, step, kind) for seed, step, kind in states])
    return root


def _eval_dir(root: Path, prefix: str, count: int) -> Path:
    _write_rows(root / EVAL_FILE, [_eval_row(f"{prefix}_{i}", i, ("COMBAT", "MAP")[i % 2]) for i in range(count)])
    return root


@pytest.fixture
def exports(tmp_path: Path) -> tuple[list[Path], list[Path]]:
    train = [
        _export_dir(tmp_path / "act1_wins", "RUN_TRAIN_ACT1", combat=12, macro=4),
        _export_dir(tmp_path / "full_wins", "RUN_TRAIN_FULL", combat=6, macro=6),
    ]
    evals = [_eval_dir(tmp_path / "eval_a10", "EVAL_A10", 4), _eval_dir(tmp_path / "eval_run_full", "EVAL_RUN", 3)]
    return train, evals


def _assemble_argv(train: list[Path], evals: list[Path], out_dir: Path, *extra: str) -> list[str]:
    return [
        "assemble",
        "--train-dirs",
        *map(str, train),
        "--eval-dirs",
        *map(str, evals),
        "--out-dir",
        str(out_dir),
        *extra,
    ]


# --- Seeds and decision kinds ---


@pytest.mark.parametrize(
    ("identifier", "seed"),
    [("SEED_1#c0_shuf2", "SEED_1"), ("SEED_1:0", "SEED_1"), ("SEED_1:4#pivot3", "SEED_1"), ("SEED_10", "SEED_10")],
)
def test_base_seed_strips_the_augmentation_tag_and_the_step(identifier, seed):
    assert base_seed(identifier) == seed


def test_row_seeds_and_kinds_read_ids_metadata_and_the_prompt():
    assert row_seeds({"id": "A:3", "metadata": {"seed": "B#c1", "group_id": "C:0#shuf"}}) == {"A", "B", "C"}
    assert row_seeds({"prompt": []}) == set() and row_seeds({"seed": "", "metadata": None}) == set()
    assert decision_kind(_kl_row("S", 0, "SHOP")) == "SHOP" and decision_kind(_sft_row("S", 0)) == "COMBAT"
    assert decision_kind({"metadata": {"decision": "rest_site"}, "prompt": _prompt("S", 0, "MAP")}) == "REST_SITE"
    json_prompt = [{"role": "user", "content": json.dumps({"decision": "CARD_SELECT", "hp": 3})}]
    assert decision_kind({"prompt": json_prompt}) == "CARD_SELECT"
    assert decision_kind({"prompt": [{"role": "user", "content": "IRONCLAD DANCE"}]}) == "UNKNOWN"
    assert decision_kind({"messages": []}) == "UNKNOWN"


# --- stage_modal_dataset ---


def _dataset(root: Path, train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> Path:
    _write_rows(root / TRAIN_FILES[KL_FILE], train_rows)
    _write_rows(root / "eval_a10" / EVAL_FILE, eval_rows)
    return root


def test_stage_dry_run_writes_a_hashed_manifest_and_never_calls_modal(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stage_modal_dataset.subprocess, "run", lambda *a, **k: pytest.fail(f"a dry run ran {a}"))
    train = [_kl_row("RUN_TRAIN_0", i, kind) for i, kind in enumerate(("COMBAT", "COMBAT", "MAP", "SHOP"))]
    train.append({"prompt": _prompt("anon", 9, "EVENT"), "completions": [], "rewards": []})
    dataset = _dataset(tmp_path / "a10_v1", train, [_eval_row("EVAL_0", 0), _eval_row("EVAL_1", 1, "MAP")])
    with pytest.raises(ValueError, match="1 training rows name no seed"):
        stage_modal_dataset.main(["--dataset-dir", str(dataset)])
    assert not (dataset / DATASET_MANIFEST_FILE).exists()
    assert stage_modal_dataset.main(["--dataset-dir", str(dataset), "--allow-unseeded-train-rows"]) == 0
    manifest = json.loads((dataset / DATASET_MANIFEST_FILE).read_text())
    train_sha = hashlib.sha256((dataset / TRAIN_FILES[KL_FILE]).read_bytes()).hexdigest()
    assert manifest["files"] == {
        "eval_a10/eval_decisions.jsonl": {
            "rows": 2,
            "sha256": hashlib.sha256((dataset / "eval_a10" / EVAL_FILE).read_bytes()).hexdigest(),
        },
        TRAIN_FILES[KL_FILE]: {"rows": 5, "sha256": train_sha},
    }
    assert manifest["train"] == {"kinds": {"COMBAT": 2, "EVENT": 1, "MAP": 1, "SHOP": 1}, "combat_fraction": 0.4}
    assert manifest["eval"] == {
        "eval_a10/eval_decisions.jsonl": {"kinds": {"COMBAT": 1, "MAP": 1}, "combat_fraction": 0.5}
    }
    assert manifest["name"] == "a10_v1"
    assert manifest["leak_audit"] == {
        "train_seeds": 1,
        "eval_seeds": 2,
        "train_rows_without_seed": 1,
        "shared_prompts": 0,
    }
    out = capsys.readouterr().out
    assert f"{TRAIN_FILES[KL_FILE]} rows=5 sha256={train_sha}" in out and re.search(
        r"manifest_sha256=[0-9a-f]{64}", out
    )
    assert "next: python3 -m spire_halo.scripts.stage_modal_dataset" in out
    assert "--name a10_v1 --volume halo-runs --upload --allow-unseeded-train-rows" in out
    data = (
        "--train-data datasets/a10_v1/train_kl_distill.jsonl --eval-data datasets/a10_v1/eval_all/eval_decisions.jsonl"
    )
    assert "next: SPIRE_MODAL_GPU=H200 modal run -m spire_halo.infra.modal_app::soft_distill_gpu " in out
    assert f"--model thinkingmachines/Inkling-2-Mini {data}" in out
    assert "next: SPIRE_MODAL_GPU=H100 modal run -m spire_halo.infra.modal_app::soft_distill_gpu " in out
    assert f"--model google/gemma-4-E2B-it {data}" in out
    assert f"--model google/gemma-4-E4B-it {data}" in out


@pytest.mark.parametrize(
    ("train_id", "eval_id"),
    [("SEED_1#c0_shuf2", "SEED_1:0"), ("SEED_1:7", "SEED_1:0"), ("SEED_1:4#pivot1", "SEED_1")],
)
def test_stage_refuses_a_train_row_from_an_eval_run(tmp_path, train_id, eval_id):
    train = [_kl_row("RUN_TRAIN_0", 0), {**_kl_row("x", 1), "metadata": {}, "group_id": train_id}]
    dataset = _dataset(tmp_path / "leaky", train, [{**_eval_row("EVAL_0", 0), "id": eval_id, "seed": None}])
    with pytest.raises(ValueError, match=r"share 1 base seeds \(\['SEED_1'\]\)"):
        stage_modal_dataset.main(["--dataset-dir", str(dataset)])
    assert not (dataset / DATASET_MANIFEST_FILE).exists()


def test_stage_rejects_a_prompt_shared_by_train_and_eval_rows(tmp_path):
    shared = {"prompt": _prompt("same", 0, "COMBAT"), "completions": [], "rewards": []}
    dataset = _dataset(tmp_path / "d", [shared], [{**_eval_row("EVAL_0", 0), "prompt": shared["prompt"]}])
    with pytest.raises(ValueError, match="identical prompts"):
        stage_modal_dataset.describe_dataset(dataset, allow_unseeded=True)


def test_stage_points_a_grpo_only_dataset_at_its_grpo_rows(tmp_path, capsys):
    dataset = tmp_path / "grpo_only"
    _write_rows(dataset / TRAIN_FILES[GRPO_FILE], [_kl_row("T", 0)])
    _write_rows(dataset / EVAL_FILE, [_eval_row("E", 0)])
    assert stage_modal_dataset.main(["--dataset-dir", str(dataset)]) == 0
    out = capsys.readouterr().out
    assert "--train-data datasets/grpo_only/train_grpo_distill.jsonl" in out and TRAIN_FILES[KL_FILE] not in out


def test_stage_refuses_a_dataset_without_its_files_or_with_a_bad_line(tmp_path):
    missing_train = _write_rows(tmp_path / "a" / "eval_x" / EVAL_FILE, [_eval_row("E", 0)]).parents[1]
    with pytest.raises(ValueError, match="no train_kl_distill.jsonl or train_grpo_distill.jsonl"):
        stage_modal_dataset.describe_dataset(missing_train)
    missing_eval = _write_rows(tmp_path / "b" / TRAIN_FILES[GRPO_FILE], [_kl_row("T", 0)]).parent
    with pytest.raises(ValueError, match="no eval_decisions.jsonl"):
        stage_modal_dataset.describe_dataset(missing_eval)
    _write_rows(missing_eval / EVAL_FILE, [_eval_row("E", 0)])
    assert stage_modal_dataset.describe_dataset(missing_eval)["files"][EVAL_FILE]["rows"] == 1
    (missing_eval / EVAL_FILE).write_text('{"id": "E:0"}\n[1, 2]\n')
    with pytest.raises(ValueError, match=r"eval_decisions.jsonl:2 is not a JSON object"):
        stage_modal_dataset.describe_dataset(missing_eval)
    (missing_eval / EVAL_FILE).write_text('{"id": "E:0"}\n\n{"id": \n')
    with pytest.raises(ValueError, match=r"eval_decisions.jsonl:3 is not JSON"):
        stage_modal_dataset.describe_dataset(missing_eval)


def test_stage_upload_creates_a_v2_volume_then_puts_the_dataset(tmp_path, monkeypatch, capsys):
    calls, volume_exists = [], False

    def fake_run(command, **kwargs):
        calls.append(command)
        failed = command[2] == "ls" and not volume_exists
        assert kwargs["check"] is (command[2] not in ("ls", "rm"))
        return subprocess.CompletedProcess(command, int(failed))

    dataset = _dataset(tmp_path / "local_dir", [_kl_row("T", 0)], [_eval_row("E", 0)])
    argv = ["--dataset-dir", str(dataset), "--name", "a10_full_v1", "--upload"]
    monkeypatch.setattr(stage_modal_dataset.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="modal CLI"):
        stage_modal_dataset.main(argv)
    monkeypatch.setattr(stage_modal_dataset.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(stage_modal_dataset.subprocess, "run", fake_run)
    put = ["modal", "volume", "put", "--force", "halo-runs", f"{dataset}/", "/datasets/a10_full_v1/"]
    assert stage_modal_dataset.main(argv) == 0
    assert calls == [
        ["modal", "volume", "ls", "halo-runs", "/"],
        ["modal", "volume", "create", "--version=2", "halo-runs"],
        put,
    ]
    out = capsys.readouterr().out
    assert "$ modal volume put --force halo-runs" in out and "stage_modal_dataset --dataset-dir" not in out
    calls.clear()
    volume_exists = True
    assert stage_modal_dataset.main([*argv, "--volume", "halo-runs"]) == 0
    remove = ["modal", "volume", "rm", "-r", "halo-runs", "/datasets/a10_full_v1"]
    assert calls == [["modal", "volume", "ls", "halo-runs", "/"], remove, put]
    with pytest.raises(SystemExit):
        stage_modal_dataset.main(["--dataset-dir", str(dataset), "--name", "a/b"])


# --- full_a10_pipeline assemble ---


def test_assemble_merges_shuffles_and_breaks_down_the_decision_kinds(exports, tmp_path, capsys):
    train, evals = exports
    out_dir, archive = tmp_path / "a10_full_v1", tmp_path / "a10_full_v1.tar.gz"
    assert full_a10_pipeline.main(_assemble_argv(train, evals, out_dir, "--archive", str(archive))) == 0
    for source, target in TRAIN_FILES.items():
        merged = _read_rows(out_dir / target)
        sources = [row for path in train for row in _read_rows(path / source)]
        assert sorted(map(json.dumps, merged)) == sorted(map(json.dumps, sources)) and merged != sources, target
    for path in evals:
        assert (out_dir / path.name / EVAL_FILE).read_bytes() == (path / EVAL_FILE).read_bytes()
    combined = _read_rows(out_dir / COMBINED_EVAL_DIR / EVAL_FILE)
    assert combined == [row for path in evals for row in _read_rows(path / EVAL_FILE)]
    manifest = json.loads((out_dir / DATASET_MANIFEST_FILE).read_text())
    assert (
        manifest["files"][TRAIN_FILES[KL_FILE]]["rows"] == 28
        and manifest["files"]["eval_all/eval_decisions.jsonl"]["rows"] == 7
    )
    # KL is the primary view. Check the other encodings independently.
    assert sorted(sum(v["kinds"].values()) for v in manifest["train_by_file"].values()) == [14, 28, 28]
    assert sorted(v["kinds"]["COMBAT"] for v in manifest["train_by_file"].values()) == [9, 18, 18]
    assert manifest["train"]["kinds"]["COMBAT"] == 18 and set(manifest["train"]["kinds"]) == {"COMBAT", *MACRO_KINDS}
    assert manifest["train"]["combat_fraction"] == pytest.approx(18 / 28)
    assert manifest["eval"]["eval_all/eval_decisions.jsonl"]["kinds"] == {"COMBAT": 4, "MAP": 3}
    assert manifest["eval"]["eval_a10/eval_decisions.jsonl"]["kinds"] == {"COMBAT": 2, "MAP": 2}
    assert manifest["seed"] == 42 and manifest["train_dirs"] == [str(path) for path in train]
    assert manifest["leak_audit"]["train_seeds"] == 6 and manifest["leak_audit"]["eval_seeds"] == 7
    assert "train kinds: CARD_REWARD=" in capsys.readouterr().out
    with tarfile.open(archive) as tar:
        names = set(tar.getnames())
        assert f"a10_full_v1/{TRAIN_FILES[KL_FILE]}" in names and f"a10_full_v1/{DATASET_MANIFEST_FILE}" in names
        member = tar.extractfile(f"a10_full_v1/{COMBINED_EVAL_DIR}/{EVAL_FILE}")
        assert member.read() == (out_dir / COMBINED_EVAL_DIR / EVAL_FILE).read_bytes()
    # The staged manifest of an assembled dataset agrees with the assembler's.
    assert stage_modal_dataset.describe_dataset(out_dir)["files"] == manifest["files"]


def test_assemble_is_deterministic_in_its_seed(exports, tmp_path):
    train, evals = exports
    for name, seed in (("a", "7"), ("b", "7"), ("c", "8")):
        full_a10_pipeline.main(_assemble_argv(train, evals, tmp_path / name, "--seed", seed))
    first, again, other = (tmp_path / name / TRAIN_FILES[KL_FILE] for name in "abc")
    assert first.read_bytes() == again.read_bytes() and first.read_bytes() != other.read_bytes()


def test_assemble_caps_the_combat_fraction_and_keeps_every_macro_row(exports, tmp_path):
    train, evals = exports
    full_a10_pipeline.main(_assemble_argv(train, evals, tmp_path / "capped", "--max-combat-ratio", "0.5"))
    rows = _read_rows(tmp_path / "capped" / TRAIN_FILES[KL_FILE])
    kinds = [decision_kind(row) for row in rows]
    assert len(kinds) - kinds.count("COMBAT") == 10 and kinds.count("COMBAT") == 10
    manifest = json.loads((tmp_path / "capped" / DATASET_MANIFEST_FILE).read_text())
    assert manifest["max_combat_ratio"] == 0.5 and manifest["train"]["combat_fraction"] <= 0.5
    with pytest.raises(ValueError, match=r"max_combat_ratio must be in \(0, 1\]"):
        full_a10_pipeline.main(_assemble_argv(train, evals, tmp_path / "bad", "--max-combat-ratio", "0"))
    assert not (tmp_path / "bad").exists()


def test_assemble_refuses_unseeded_train_rows_unless_allowed(exports, tmp_path):
    train, evals = exports
    _write_rows(train[0] / SFT_FILE, [{"messages": _sft_row("x", 0)["messages"]}])
    with pytest.raises(ValueError, match="1 training rows name no seed"):
        full_a10_pipeline.main(_assemble_argv(train, evals, tmp_path / "strict"))
    assert not (tmp_path / "strict").exists()
    full_a10_pipeline.main(_assemble_argv(train, evals, tmp_path / "loose", "--allow-unseeded-train-rows"))
    manifest = json.loads((tmp_path / "loose" / DATASET_MANIFEST_FILE).read_text())
    assert manifest["allow_unseeded_train_rows"] and manifest["leak_audit"]["train_rows_without_seed"] == 1


def test_assemble_refuses_a_leak_before_writing_anything(exports, tmp_path):
    train, evals = exports
    _write_rows(evals[0] / EVAL_FILE, [_eval_row("RUN_TRAIN_FULL_2", 0)])
    with pytest.raises(ValueError, match=r"share 1 base seeds \(\['RUN_TRAIN_FULL_2'\]\)"):
        full_a10_pipeline.assemble(train, evals, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_assemble_refuses_a_used_out_dir_and_clashing_eval_names(exports, tmp_path):
    train, evals = exports
    _write_rows(tmp_path / "used" / "old.jsonl", [])
    with pytest.raises(FileExistsError, match="not empty"):
        full_a10_pipeline.assemble(train, evals, tmp_path / "used")
    with pytest.raises(ValueError, match="distinct names"):
        full_a10_pipeline.assemble(train, [evals[0], evals[0]], tmp_path / "o")
    with pytest.raises(ValueError, match="distinct names"):
        full_a10_pipeline.assemble(train, [_eval_dir(tmp_path / COMBINED_EVAL_DIR, "E", 1)], tmp_path / "o")


# --- full_a10_pipeline mix-dagger ---


def _mix_inputs(tmp_path: Path, *, dagger_seed: str = "DAGGER_0") -> tuple[Path, Path, Path]:
    base = _write_rows(tmp_path / "base.jsonl", [_kl_row(f"RUN_TRAIN_{i}", i) for i in range(10)])
    dagger = _write_rows(tmp_path / "dagger.jsonl", [_kl_row(dagger_seed, i, "MAP", "#student") for i in range(3)])
    eval_data = _write_rows(tmp_path / "eval.jsonl", [_eval_row("EVAL_0", 0), _eval_row("EVAL_1", 0)])
    return base, dagger, eval_data


def test_mix_dagger_weights_the_dagger_rows_and_samples_the_replay_buffer(tmp_path, capsys):
    base, dagger, eval_data = _mix_inputs(tmp_path)
    argv = ["mix-dagger", "--base-train", str(base), "--dagger-train", str(dagger), "--eval-data", str(eval_data)]
    argv += ["--dagger-weight", "2", "--dagger-fraction", "0.4"]
    assert full_a10_pipeline.main([*argv, "--out-dir", str(tmp_path / "round1")]) == 0
    summary = json.loads((tmp_path / "round1" / full_a10_pipeline.MIX_SUMMARY_FILE).read_text())
    rows = _read_rows(tmp_path / "round1" / TRAIN_FILES[KL_FILE])
    # 3 DAgger rows twice: 6, and int(6 * 0.6 / 0.4) = 9 replay rows.
    assert (summary["dagger_rows"], summary["base_rows_kept"], summary["rows"], len(rows)) == (6, 9, 15, 15)
    assert summary["dagger_fraction"] == pytest.approx(0.4) and summary["kinds"] == {"COMBAT": 9, "MAP": 6}
    assert sum(row["metadata"]["seed"].startswith("DAGGER_0") for row in rows) == 6
    assert summary["sha256"] == hashlib.sha256((tmp_path / "round1" / TRAIN_FILES[KL_FILE]).read_bytes()).hexdigest()
    assert "dagger_fraction=0.400" in capsys.readouterr().out
    full_a10_pipeline.main([*argv, "--out-dir", str(tmp_path / "again")])
    assert (tmp_path / "again" / TRAIN_FILES[KL_FILE]).read_bytes() == (
        tmp_path / "round1" / TRAIN_FILES[KL_FILE]
    ).read_bytes()
    with pytest.raises(FileExistsError, match="new directory"):
        full_a10_pipeline.main([*argv, "--out-dir", str(tmp_path / "round1")])
    plain = full_a10_pipeline.mix_dagger(base, dagger, [eval_data], tmp_path / "plain")
    assert (plain["dagger_rows"], plain["base_rows_kept"]) == (3, 10)


def test_mix_dagger_refuses_unseeded_student_rows_unless_allowed(tmp_path):
    base, _, eval_data = _mix_inputs(tmp_path)
    dagger = _write_rows(tmp_path / "anon.jsonl", [{**_kl_row("x", 0), "metadata": {}}])
    with pytest.raises(ValueError, match="1 training rows name no seed"):
        full_a10_pipeline.mix_dagger(base, dagger, [eval_data], tmp_path / "strict")
    argv = ["mix-dagger", "--base-train", str(base), "--dagger-train", str(dagger), "--eval-data", str(eval_data)]
    assert full_a10_pipeline.main([*argv, "--out-dir", str(tmp_path / "loose"), "--allow-unseeded-train-rows"]) == 0
    summary = json.loads((tmp_path / "loose" / full_a10_pipeline.MIX_SUMMARY_FILE).read_text())
    assert summary["leak_audit"]["train_rows_without_seed"] == 1


def test_mix_dagger_refuses_a_student_state_of_an_eval_run(tmp_path):
    base, dagger, eval_data = _mix_inputs(tmp_path, dagger_seed="EVAL_1")
    with pytest.raises(ValueError, match="share 1 base seeds"):
        full_a10_pipeline.mix_dagger(base, dagger, [eval_data], tmp_path / "out")
    assert not (tmp_path / "out" / TRAIN_FILES[KL_FILE]).exists()


@pytest.mark.parametrize(("weight", "fraction"), [(0, None), (1, 0.0), (1, 1.0)])
def test_mix_dagger_refuses_a_bad_weight_or_fraction(tmp_path, weight, fraction):
    base, dagger, eval_data = _mix_inputs(tmp_path)
    with pytest.raises(ValueError, match="dagger_weight >= 1"):
        full_a10_pipeline.mix_dagger(
            base, dagger, [eval_data], tmp_path / "o", dagger_weight=weight, dagger_fraction=fraction
        )


# --- full_a10_pipeline report ---


def test_report_compares_offline_and_live_scores(tmp_path, capsys):
    offline = {"top1_teacher_agreement": 0.81, "mean_prob_regret": 0.05, "mean_policy_kl": 0.2}
    canary = {"baseline": {**offline, "top1_teacher_agreement": 0.3, "mean_policy_kl": None}, "trained": offline}
    live = {"act1_clear_rate": 0.75, "full_win_rate": 0.25, "mean_floor_reached": 31.5, "mean_hp_lost": 12.0, "x": 1}
    paths = {
        "canary": tmp_path / "canary_summary.json",
        "live": tmp_path / "summary.json",
        "teacher": tmp_path / "teacher.json",
    }
    paths["canary"].write_text(json.dumps(canary))
    paths["live"].write_text(json.dumps(live))
    paths["teacher"].write_text(json.dumps({**live, "full_win_rate": 0.6}))
    metrics = _write_rows(
        tmp_path / "metrics.jsonl",
        [{"event": "train_step", "loss": 1.0}, {"event": "eval", "top1_teacher_agreement": 0.85}, {"event": "end"}],
    )
    inputs = ["distilled=" + str(paths["canary"]), "distilled=" + str(paths["live"]), f"dagger={metrics}"]
    inputs.append("teacher=" + str(paths["teacher"]))
    assert full_a10_pipeline.main(["report", "--inputs", *inputs, "--out-dir", str(tmp_path / "report")]) == 0
    report = json.loads((tmp_path / "report" / full_a10_pipeline.REPORT_FILE).read_text())
    assert report == {
        "base": {"top1_teacher_agreement": 0.3, "mean_prob_regret": 0.05},
        "distilled": {**offline, **{key: value for key, value in live.items() if key != "x"}},
        "dagger": {"top1_teacher_agreement": 0.85},
        "teacher": {key: value for key, value in live.items() if key != "x"} | {"full_win_rate": 0.6},
    }
    table = capsys.readouterr().out.splitlines()
    assert table[0].split() == ["model", *full_a10_pipeline.OFFLINE_METRICS, *full_a10_pipeline.LIVE_METRICS]
    assert table[2].split() == ["distilled", "0.8100", "0.0500", "0.2000", "0.7500", "0.2500", "31.5000", "12.0000"]
    assert table[3].split() == ["dagger", "0.8500", *["-"] * 6]
    with pytest.raises(ValueError, match="holds none of the reported metrics"):
        full_a10_pipeline.build_report([("x", _write_rows(tmp_path / "empty.jsonl", [{"loss": 1.0}]))])
    with pytest.raises(SystemExit):
        full_a10_pipeline.main(["report", "--inputs", str(paths["live"]), "--out-dir", str(tmp_path)])


@pytest.mark.parametrize("order", ["AB", "BA"])
def test_dedup_provenance_rejects_all_source_runs(order):
    from spire_halo.training.sampling import deduplicate_kl_rows  # noqa: PLC0415

    rows = [dict(_kl_row("same", 0), metadata={"seed": seed}) for seed in order]
    merged, _ = deduplicate_kl_rows(rows)
    train, validation = stage_modal_dataset.RowAudit(), stage_modal_dataset.RowAudit()
    train.add(merged)
    validation.add([_eval_row(order[1], 2)])
    assert train.seeds == {"A", "B"}
    with pytest.raises(ValueError, match="share 1 base seeds"):
        stage_modal_dataset.reject_leaks(train, validation, allow_unseeded=False)


def test_action_renumbering_does_not_hide_duplicates():
    def row(actions):
        return {"prompt": [{"role": "user", "content": "IRONCLAD MAP\nactions:\n" + actions}]}

    assert stage_modal_dataset.prompt_digest(row("0 go\n1 stay")) == stage_modal_dataset.prompt_digest(
        row("0 stay\n1 go")
    )


def test_pair_full_runs_by_seed_not_by_position():
    from spire_halo.evaluation.paired_runs import compare  # noqa: PLC0415

    config = {
        "character": "IRONCLAD",
        "ascension": 10,
        "stop_after_act": None,
        "temperature": 0,
        "seed": 1,
        "prompt_mode": "compact",
        "batch_size": 2,
        "seeds": ["a", "b"],
    }
    a = {"seed": "a", "run_won": False, "floor": 2, "acts_cleared": 0}
    b = {"seed": "b", "run_won": True, "floor": 50, "acts_cleared": 3}
    base = {"config": config, "per_run": [a, b]}
    trained = {"config": config, "per_run": [b, dict(b, seed="a")]}
    result = compare(base, trained)
    assert result["run_won"]["gains"] == 1 and result["run_won"]["delta"] == 0.5
    with pytest.raises(ValueError, match="duplicate"):
        compare(base, {"config": config, "per_run": [b, b]})


def test_matched_pilot_rejects_reordered_and_modified_data(tmp_path):
    pytest.importorskip("modal")
    from spire_halo.infra.gemma_pilot import inputs  # noqa: PLC0415

    train, dev = tmp_path / "train", tmp_path / "dev"
    _export_dir(train, "TRAIN", combat=40, macro=3)
    _eval_dir(dev, "DEV", 35)
    root = tmp_path / "assembled"
    # The generic assembler independently shuffles formats. Here the pilot must use identical ordering.
    full_a10_pipeline.assemble([train], [dev], root)
    manifest = root / DATASET_MANIFEST_FILE
    for kind in (KL_FILE, SFT_FILE):
        (root / TRAIN_FILES[kind]).write_bytes((train / kind).read_bytes())
    with pytest.raises(ValueError, match="frozen hashes"):
        inputs(root, "ce")
    manifest.write_text(json.dumps(stage_modal_dataset.describe_dataset(root)))
    assert [len(x.splitlines()) for x in inputs(root, "smoke")] == [32, 32]
    assert inputs(root, "ce")[1] == inputs(root, "kl")[1]
    path = root / TRAIN_FILES[SFT_FILE]
    _write_rows(path, _read_rows(path)[::-1])
    manifest.write_text(json.dumps(stage_modal_dataset.describe_dataset(root)))
    with pytest.raises(ValueError, match="do not match"):
        inputs(root, "kl")


def test_frozen_stage_preserves_manifest_and_counts_one_view(tmp_path):
    dataset = _dataset(tmp_path / "view", [_kl_row("T", 0, "CardSelect")], [_eval_row("E", 0)])
    _write_rows(dataset / TRAIN_FILES[GRPO_FILE], [_kl_row("T", 0, "RestSite")])
    _write_rows(dataset / "grpo_tie_exclusions.jsonl", [{"reason": "tie"}])
    observed = stage_modal_dataset.describe_dataset(dataset)
    assert observed["train"]["kinds"] == {"CARD_SELECT": 1}
    assert observed["train_by_file"][TRAIN_FILES[GRPO_FILE]]["kinds"] == {"REST_SITE": 1}
    path = dataset / DATASET_MANIFEST_FILE
    original = json.dumps({"files": observed["files"], "name": "custom"}).encode()
    path.write_bytes(original)
    assert stage_modal_dataset.main(["--dataset-dir", str(dataset)]) == 0
    assert path.read_bytes() == original
    _write_rows(dataset / TRAIN_FILES[KL_FILE], [_kl_row("T", 0, "Event")])
    with pytest.raises(ValueError, match="Existing manifest"):
        stage_modal_dataset.main(["--dataset-dir", str(dataset)])
    assert path.read_bytes() == original
