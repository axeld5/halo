"""Tests for teacher distillation: merged teacher distributions, shuffled actions, the exported rows, the offline
eval, the SFT config, then live runs on the engine with the mock teacher and the AlphaDefect checkpoint."""

import importlib.util
import json
import math
import random
import sys
from dataclasses import asdict
from typing import Any, get_args

import pytest

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.engine import EngineCommand, Sts2EngineClient
from spire_halo.env.observation import build_legal_actions
from spire_halo.env.prompts import render_observation_prompt
from spire_halo.evaluation import offline_eval
from spire_halo.evaluation.offline_eval import EVAL_ROW_KEYS, evaluate_offline_decisions, validate_eval_row
from spire_halo.evaluation.seeds import EVAL_COMBAT_SPECS, TRAIN_COMBAT_SPECS
from spire_halo.policies.backends import MockPolicyBackend
from spire_halo.policies.expert_teacher import (
    AlphaDefectTeacher,
    MockTeacherScorer,
    merge_engine_action_probs,
    resolve_alphadefect_python,
    resolve_expert_ckpt,
)
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.policies.parsing import parse_action
from spire_halo.policies.random_policy import RandomLegalPolicy
from spire_halo.scripts import export_teacher_data
from spire_halo.tests.test_engine_client import FAKE_ENGINE
from spire_halo.tests.test_offline_grpo_pipeline import SFT_SCRIPT, _config, _script_schema
from spire_halo.tests.test_spire_env import CATALOG, _raw_state, live_engine
from spire_halo.training.distill_dataset import (
    DistillOptions,
    RowKind,
    shuffle_observation_actions,
    write_distill_rows,
)
from spire_halo.training.distill_targets import teacher_probs_from_rewards
from spire_halo.training.halo_runner import _read_halo_rows

LIVE_SPECS = TRAIN_COMBAT_SPECS[:2]


def _actions(*engine_ids: tuple[int, ...]) -> list[dict[str, Any]]:
    return [{"id": index, "action": f"a{index}", "engine_action_ids": ids} for index, ids in enumerate(engine_ids)]


# --- Merging the teacher's candidate probabilities ---


def test_merged_actions_sum_their_engine_candidates():
    raw = [0.15, 0.3, 0.15, 0.2, 0.15, 0.05]
    dist = merge_engine_action_probs(raw, _actions((0, 2, 4), (1,), (3,), (5,)))
    assert dist.action_probs == pytest.approx((0.45, 0.3, 0.2, 0.05), abs=1e-15)
    assert math.fsum(dist.action_probs) == pytest.approx(1.0, abs=1e-15)
    # Unmerged, the 0.3 candidate would be the argmax; merged, the three copies win.
    assert dist.best_action_id == 0 and dist.value == 0.0
    assert dist.action_logprobs == tuple(math.log(p) for p in dist.action_probs)
    assert dist.entropy == pytest.approx(-sum(p * math.log(p) for p in (0.45, 0.3, 0.2, 0.05)))


def test_a_zero_probability_takes_the_floored_log_and_no_entropy():
    dist = merge_engine_action_probs([1.0, 0.0], _actions((0,), (1,)), min_prob=1e-4)
    assert dist.action_logprobs == (0.0, math.log(1e-4)) and dist.entropy == 0.0 and dist.best_action_id == 0


def test_float_drift_is_renormalized():
    dist = merge_engine_action_probs([0.5004, 0.5], _actions((0,), (1,)))
    assert math.fsum(dist.action_probs) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize(
    ("raw", "actions", "match"),
    [
        ([0.5, -0.1, 0.6], _actions((0,), (1,), (2,)), "non-negative"),
        ([0.5, math.nan], _actions((0,), (1,)), "finite"),
        ([0.5, math.inf], _actions((0,), (1,)), "finite"),
        ([0.5, 0.4], _actions((0,), (1,)), "not 1"),
        ([0.5, 0.25, 0.25], _actions((0,), (1,)), "not 1"),  # a candidate no action covers
        ([0.5, 0.5], _actions((0,), (2,)), "index"),
        ([0.5, 0.5], _actions((0, 1), (1,)), "distinct"),
        ([1.0], [{"id": 1, "action": "x", "engine_action_ids": (0,)}], "0..M-1"),
        ([], [], "0..M-1"),
    ],
)
def test_invalid_teacher_probabilities_are_refused(raw, actions, match):
    with pytest.raises(ValueError, match=match):
        merge_engine_action_probs(raw, actions)


def test_legal_actions_carry_every_engine_candidate_they_merge():
    raw = _raw_state()
    actions = build_legal_actions(raw, CATALOG)
    assert [action.engine_action_ids for action in actions] == [(0, 1), (2,), (3, 4), (5,), (6,)]
    assert all(action.engine_action_id == action.engine_action_ids[0] for action in actions)
    assert sorted(i for action in actions for i in action.engine_action_ids) == list(range(len(raw["choices"])))
    alike = _raw_state(hand=[raw["hand"][0]] * 2, choices=[["play", 0, None], ["play", 0, None], ["play", 1, None]])
    assert [action.engine_action_ids for action in build_legal_actions(alike, CATALOG)] == [(0, 2), (1,)]


def test_the_mock_teacher_is_seeded_per_state_and_can_tie_every_action():
    actions = _actions((0, 2), (1,), (3,))
    teacher = MockTeacherScorer(seed=3)
    assert teacher.score(b"", actions) == MockTeacherScorer(seed=3).score(b"ignored", actions)
    assert teacher.score(b"", actions) != MockTeacherScorer(seed=4).score(b"", actions)
    tied = MockTeacherScorer(uniform=True).score(b"", actions)
    assert len(set(tied.action_probs)) == 1 and tied.entropy == pytest.approx(math.log(3))


def test_the_mock_teacher_scores_a_batch_row_by_row():
    batch = [_actions((0, 2), (1,), (3,)), _actions((0,), (1,)), _actions((1,), (0,), (2,))]
    teacher = MockTeacherScorer(seed=3)
    scored = teacher.score_batch([b"a", b"b", b"c"], batch)
    assert scored == [teacher.score(b"", actions) for actions in batch] and len(set(scored)) == 3
    with pytest.raises(ValueError, match="longer"):
        teacher.score_batch([b"a"], batch)


def test_options_refuse_a_negative_temperature_and_an_empty_batch():
    for bad in ({"teacher_temperature": -1.0}, {"batch_size": 0}, {"reward_space": "rank"}):
        with pytest.raises(ValueError, match="temperature"):
            DistillOptions(**bad)


def test_every_row_kind_has_its_own_file():
    assert set(export_teacher_data.ROW_FILES) == set(get_args(RowKind))
    assert len(set(export_teacher_data.ROW_FILES.values())) == len(export_teacher_data.ROW_FILES)


# --- Shuffling ---


def test_shuffling_keeps_each_action_text_with_its_probability():
    observation = {"hp": 5, "actions": [{"id": i, "action": f"Play {i}"} for i in range(5)]}
    dist = merge_engine_action_probs([0.1, 0.4, 0.2, 0.25, 0.05], _actions(*[(i,) for i in range(5)]))
    shuffled, shuffled_dist = shuffle_observation_actions(observation, dist, random.Random(1))
    assert [action["id"] for action in shuffled["actions"]] == list(range(5)) and shuffled["hp"] == 5
    before = {
        a["action"]: (p, lp)
        for a, p, lp in zip(observation["actions"], dist.action_probs, dist.action_logprobs, strict=True)
    }
    after = zip(shuffled["actions"], shuffled_dist.action_probs, shuffled_dist.action_logprobs, strict=True)
    assert {a["action"]: (p, lp) for a, p, lp in after} == before
    assert shuffled["actions"] != [{**a} for a in observation["actions"]]
    assert shuffled["actions"][shuffled_dist.best_action_id]["action"] == "Play 1"
    assert observation["actions"][1] == {"id": 1, "action": "Play 1"}
    with pytest.raises(ValueError, match="cannot shuffle"):
        shuffle_observation_actions({"actions": observation["actions"][:4]}, dist, random.Random(1))


# --- The env hands the teacher its frames ---


class _FrameClient:
    """An engine client in one running combat, whose replies name the request that produced them."""

    def __init__(self) -> None:
        self.resets: list[dict[str, Any]] = []
        self.steps = 0

    def reset_combat(self, spec, **kwargs) -> bytes:
        self.resets.append(kwargs)
        return b"reset"

    def state(self) -> dict[str, Any]:
        return _raw_state()

    def step(self, action: int) -> bytes:
        self.steps += 1
        return f"step{self.steps}".encode()

    def snapshot(self, slot: int) -> None:
        pass

    def restore(self, slot: int, *, reseed: int | None = None) -> bytes:
        return b"restore"


def test_last_frame_follows_reset_step_and_restore_and_obs_format_reaches_reset():
    client = _FrameClient()
    env = SpireEnv(client=client, catalog=CATALOG, obs_format=28)
    with pytest.raises(RuntimeError, match="reset"):
        _ = env.last_frame
    env.reset(1)
    assert env.last_frame == b"reset" and client.resets[-1]["obs_format"] == 28
    env.snapshot(0)
    env.step(0)
    assert env.last_frame == b"step1"
    env.restore(0)
    assert env.last_frame == b"restore"
    SpireEnv(client=client, catalog=CATALOG).reset(1)
    assert client.resets[-1]["obs_format"] is None


def test_the_client_sends_obs_format_only_when_given_and_siblings_keep_it():
    with Sts2EngineClient(EngineCommand(argv=(sys.executable, "-I", str(FAKE_ENGINE)))) as client:
        assert "obs_format" not in json.loads(client.reset_combat({"seed": "S"}))
        assert json.loads(client.reset_combat({"seed": "S"}, obs_format=28))["obs_format"] == 28
        with SpireEnv(client=client, catalog=CATALOG, obs_format=28).open_sibling() as sibling:
            assert sibling.obs_format == 28


# --- The offline eval ---


def _eval_row(index: int, probs: list[float]) -> dict[str, Any]:
    observation = {"character": "IRONCLAD", "decision": "Combat", "in_combat": False, "over": False, "won": False}
    observation |= {"hp": 1, "max_hp": 1, "actions": [{"id": i, "action": f"Act {i}"} for i in range(len(probs))]}
    return {
        "id": f"S:{index}",
        "seed": "S",
        "character": "IRONCLAD",
        "ascension": 0,
        "encounter": "weak",
        "step": index,
        "prompt": render_observation_prompt(observation, mode="compact"),
        "prompt_mode": "compact",
        "legal_action_ids": list(range(len(probs))),
        "teacher_probs": probs,
        "best_action_id": probs.index(max(probs)),
        "teacher_value": 0.5,
        "teacher_entropy": -sum(p * math.log(p) for p in probs if p > 0),
    }


ROWS = [_eval_row(0, [0.7, 0.2, 0.1]), _eval_row(1, [0.25, 0.75]), _eval_row(2, [0.1, 0.3, 0.6])]
# offline_eval asks the policy shortest prompt first, so a scripted policy answers ROWS[1], ROWS[0], then ROWS[2].


def _scripted(*replies: str) -> LLMActionPolicy:
    return LLMActionPolicy(MockPolicyBackend(mode="compact", scripted_outputs=replies), prompt_mode="compact")


def test_the_teacher_own_choices_agree_fully_with_no_regret():
    summary = evaluate_offline_decisions(_scripted("1", "0", "2"), ROWS)
    assert summary["top1_teacher_agreement"] == 1.0 and summary["mean_prob_regret"] == 0.0
    assert summary["mean_teacher_prob_chosen"] == pytest.approx((0.7 + 0.75 + 0.6) / 3)
    assert (summary["decisions"], summary["parse_success_rate"], summary["illegal_action_rate"]) == (3, 1.0, 0.0)


def test_invalid_replies_choose_probability_zero():
    summary = evaluate_offline_decisions(_scripted("7", "play the strike", "1"), ROWS)
    assert summary["mean_teacher_prob_chosen"] == pytest.approx(0.3 / 3)
    assert summary["mean_prob_regret"] == pytest.approx((0.7 + 0.75 + 0.3) / 3)
    assert summary["top1_teacher_agreement"] == 0.0
    assert summary["parse_success_rate"] == pytest.approx(2 / 3) and summary["illegal_action_rate"] == pytest.approx(
        1 / 3
    )


def test_an_action_tied_with_the_top_counts_as_agreement():
    tied = [_eval_row(0, [0.5, 0.5])]
    assert evaluate_offline_decisions(_scripted("1"), tied)["top1_teacher_agreement"] == 1.0


@pytest.mark.parametrize("batch_size", [2, 3, 8])
def test_batched_and_unbatched_scoring_match(batch_size):
    rows = ROWS * 4

    def policy() -> LLMActionPolicy:
        backend = MockPolicyBackend(mode="compact", seed=5, parse_error_rate=0.2, illegal_id_rate=0.1)
        return LLMActionPolicy(backend, prompt_mode="compact")

    one, many = (evaluate_offline_decisions(policy(), rows, batch_size=size) for size in (1, batch_size))
    one.pop("mean_latency_s"), many.pop("mean_latency_s")
    assert one == many and one["parse_success_rate"] < 1.0


def test_the_random_policy_is_seeded_and_scores_valid_ids():
    summary = evaluate_offline_decisions(RandomLegalPolicy(2), ROWS * 10)
    assert summary == evaluate_offline_decisions(RandomLegalPolicy(2), ROWS * 10)
    assert summary["parse_success_rate"] == 1.0 and summary["mean_prompt_tokens"] is None
    assert 0.0 < summary["top1_teacher_agreement"] < 1.0


def test_a_policy_parsing_another_prompt_mode_is_refused():
    policy = LLMActionPolicy(MockPolicyBackend(mode="json"), prompt_mode="json")
    with pytest.raises(ValueError, match="rendered in"):
        evaluate_offline_decisions(policy, ROWS)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"extra": 1}, "keys"),
        ({"teacher_probs": [0.7, 0.2, 0.2]}, "not a distribution"),
        ({"legal_action_ids": [0, 1]}, "do not index"),
        ({"best_action_id": 1}, "not the teacher's top"),
        ({"prompt_mode": "prose"}, "prompt mode"),
    ],
)
def test_malformed_eval_rows_are_refused(change, match):
    with pytest.raises(ValueError, match=match):
        validate_eval_row(ROWS[0] | change)


def test_the_offline_eval_cli_writes_its_summary(tmp_path, capsys):
    data, out = tmp_path / "eval.jsonl", tmp_path / "out" / "summary.json"
    data.write_text("".join(json.dumps(row) + "\n" for row in ROWS))
    assert (
        offline_eval.main(["--eval-data", str(data), "--policy", "mock", "--batch-size", "2", "--out", str(out)]) == 0
    )
    summary = json.loads(out.read_text())
    assert summary["config"]["prompt_mode"] == "compact" and summary["decisions"] == 3
    assert "top1_teacher_agreement=" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        offline_eval.main(["--eval-data", str(data), "--policy", "random", "--prompt-mode", "json"])


# --- The SFT config ---


def test_the_gemma_sft_config_is_stock_halo_and_matches_the_grpo_model():
    keys, literals = _script_schema(SFT_SCRIPT)
    config, grpo = _config("sft_gemma4_e4b.yaml"), _config("grpo_gemma4_e4b.yaml")
    assert not set(config) - keys, f"keys no config of {SFT_SCRIPT} declares: {set(config) - keys}"
    assert all(config[key] in literals[key] for key in config if key in literals)
    for key in (
        "model_name_or_path",
        "attn_implementation",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
    ):
        assert config[key] == grpo[key], key
    assert config["conversation_field"] == "messages" and config["assistant_message_template"] == "<|turn>model\n"
    assert "chat_template" not in config and config["report_to"] == "none"


# --- Live: the mock teacher on the engine ---


@pytest.fixture(scope="module")
def env():
    with SpireEnv() as spire_env:
        yield spire_env


def _export(env, teacher, specs, **options) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rows: dict[str, list[dict[str, Any]]] = {kind: [] for kind in get_args(RowKind)}
    sinks = {kind: kind_rows.extend for kind, kind_rows in rows.items()}
    return rows, write_distill_rows(env, teacher, specs, sinks, DistillOptions(**options))


def _canonical(rows: list[dict[str, Any]]) -> list[str]:
    return sorted(json.dumps(row, sort_keys=True) for row in rows)


def _compact_actions(row: dict[str, Any]) -> dict[str, float]:
    lines = row["prompt"][-1]["content"].splitlines()
    actions = lines[lines.index("actions:") + 1 :]
    return {line.split(" ", 1)[1]: prob for line, prob in zip(actions, row["teacher_probs"], strict=True)}


@live_engine
def test_live_mock_distillation_writes_halo_sft_and_eval_rows(env, tmp_path):
    exported, summary = _export(env, MockTeacherScorer(seed=1), LIVE_SPECS)
    grpo, sft, rows = exported["grpo"], exported["sft"], exported["eval"]
    path = tmp_path / "grpo.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in grpo))
    groups = _read_halo_rows(path)
    assert len(groups) == len(grpo) == summary["decisions"] - summary["forced_decisions"] > 0
    assert summary["forced_decisions"] > 0 and summary["tied_groups_skipped"] == 0 and exported["kl"] == grpo
    assert not any(group.is_degenerate for group in groups)
    for group, row in zip(groups, rows, strict=True):
        assert math.fsum(group.rewards) == pytest.approx(1.0) and len(row["legal_action_ids"]) > 1
        assert [c[0]["content"] for c in group.completions] == [str(i) for i in row["legal_action_ids"]]
        assert group.prompt == row["prompt"] and set(row) == EVAL_ROW_KEYS
        validate_eval_row(row)
    for message, row in zip(sft, rows, strict=True):
        roles = [turn["role"] for turn in message["messages"]]
        reply = message["messages"][-1]["content"]
        assert roles == ["system", "user", "assistant"] and message["messages"][:2] == row["prompt"]
        assert parse_action(reply, row["legal_action_ids"], mode="compact").action_id == row["best_action_id"]
    assert summary["eval_rows"] == len(rows) and summary["combats"] == len(LIVE_SPECS)
    assert summary["mean_top1_prob"] == pytest.approx(sum(max(row["teacher_probs"]) for row in rows) / len(rows))


@live_engine
def test_live_forced_states_and_log_rewards(env):
    teacher = MockTeacherScorer(seed=1)
    exported, summary = _export(env, teacher, LIVE_SPECS, include_forced=True, min_teacher_prob=0.5)
    rows = exported["eval"]
    assert len(rows) == summary["decisions"] and any(len(row["legal_action_ids"]) == 1 for row in rows)
    assert (
        len(exported["sft"])
        == sum(max(row["teacher_probs"]) >= 0.5 for row in rows)
        == len(rows) - summary["low_confidence_sft_skipped"]
    )
    exported, _ = _export(env, teacher, LIVE_SPECS, reward_space="logprob")
    expected = [[math.log(max(p, 1e-6)) for p in row["teacher_probs"]] for row in exported["eval"]]
    assert [row["rewards"] for row in exported["grpo"]] == expected


@live_engine
@pytest.mark.parametrize("reward_space", ["prob", "logprob"])
def test_live_tied_states_train_the_kl_loss_but_not_offline_grpo(env, reward_space):
    exported, summary = _export(env, MockTeacherScorer(uniform=True), LIVE_SPECS, reward_space=reward_space)
    kl = exported["kl"]
    assert exported["grpo"] == [] and summary["grpo_rows"] == 0
    assert (
        len(kl)
        == summary["kl_rows"]
        == summary["tied_groups_skipped"]
        == summary["decisions"] - summary["forced_decisions"]
        > 0
    )
    for row in kl:
        assert teacher_probs_from_rewards(row["rewards"]) == pytest.approx(
            [1 / len(row["rewards"])] * len(row["rewards"])
        )


@live_engine
def test_live_shuffling_permutes_ids_but_keeps_every_action_probability(env):
    teacher = MockTeacherScorer(seed=2)
    plain, _ = _export(env, teacher, LIVE_SPECS, seed=7)
    mixed, _ = _export(env, teacher, LIVE_SPECS, seed=7, shuffle_actions=True)
    assert len(plain["eval"]) == len(mixed["eval"])
    assert [_compact_actions(row) for row in plain["eval"]] == [_compact_actions(row) for row in mixed["eval"]]
    pairs = list(zip(plain["eval"], mixed["eval"], strict=True))
    assert any(list(_compact_actions(a)) != list(_compact_actions(b)) for a, b in pairs)
    for row_a, row_b in pairs:
        texts = (list(_compact_actions(row))[row["best_action_id"]] for row in (row_a, row_b))
        assert len(set(texts)) == 1
    assert len(plain["sft"]) == len(mixed["sft"])


@live_engine
def test_live_sampling_is_seeded(env):
    teacher = MockTeacherScorer(seed=3)
    first = _export(env, teacher, LIVE_SPECS[:1], teacher_temperature=1.0, seed=4)
    assert first == _export(env, teacher, LIVE_SPECS[:1], teacher_temperature=1.0, seed=4)
    assert first != _export(env, teacher, LIVE_SPECS[:1], teacher_temperature=1.0, seed=5)


@live_engine
def test_live_batched_combats_write_the_rows_a_single_combat_writes(env):
    specs, options = TRAIN_COMBAT_SPECS[:5], {"shuffle_actions": True, "teacher_temperature": 1.0, "seed": 9}
    one, one_summary = _export(env, MockTeacherScorer(seed=4), specs, **options)
    four, four_summary = _export(env, MockTeacherScorer(seed=4), specs, batch_size=4, **options)
    for kind in get_args(RowKind):
        assert one[kind] and _canonical(one[kind]) == _canonical(four[kind]), kind
    means = ("mean_teacher_entropy", "mean_top1_prob", "mean_legal_actions")
    assert {k: v for k, v in one_summary.items() if k not in means} == {
        k: v for k, v in four_summary.items() if k not in means
    }
    assert [one_summary[key] for key in means] == pytest.approx([four_summary[key] for key in means], rel=1e-12)


class _CountingTeacher(MockTeacherScorer):
    def __init__(self) -> None:
        super().__init__(seed=5)
        self.scored = 0

    def score_batch(self, frames, legal_actions_batch):
        self.scored += len(frames)
        return super().score_batch(frames, legal_actions_batch)


@live_engine
def test_live_a_combat_rows_reach_the_sinks_when_it_ends(env):
    teacher, writes = _CountingTeacher(), {kind: [] for kind in get_args(RowKind)}
    sinks = {kind: lambda rows, kind=kind: writes[kind].append((teacher.scored, list(rows))) for kind in writes}
    summary = write_distill_rows(env, teacher, LIVE_SPECS, sinks, DistillOptions(include_forced=True))
    assert all(len(kind_writes) == len(LIVE_SPECS) for kind_writes in writes.values())
    # With every decision exported, a combat's eval rows are written right after its last decision is scored.
    written = 0
    for scored, rows in writes["eval"]:
        written += len(rows)
        assert scored == written and {row["seed"] for row in rows} == {rows[0]["seed"]}
    assert writes["eval"][0][0] < summary["decisions"] == written


@live_engine
def test_live_export_cli_feeds_the_offline_eval(tmp_path, capsys):
    out = tmp_path / "export"
    args = ["--teacher", "mock", "--split", "eval", "--num-combats", "3", "--out-dir", str(out), "--shuffle-actions"]
    assert export_teacher_data.main([*args, "--batch-size", "2"]) == 0
    summary = json.loads((out / export_teacher_data.SUMMARY_FILE).read_text())
    assert summary["config"]["seeds"] == [spec.seed for spec in EVAL_COMBAT_SPECS[:3]]
    assert summary["config"]["batch_size"] == 2 and summary["combats"] == 3
    for kind, name in export_teacher_data.ROW_FILES.items():
        lines = (out / name).read_text(encoding="utf-8").splitlines()
        assert len(lines) == summary[f"{kind}_rows"] > 0, name
    _read_halo_rows(out / export_teacher_data.GRPO_FILE)
    _read_halo_rows(out / export_teacher_data.KL_FILE)
    assert offline_eval.main(["--eval-data", str(out / export_teacher_data.EVAL_FILE), "--policy", "random"]) == 0
    assert "teacher_win_rate=" in capsys.readouterr().out
    bad_args = (
        ["--split", "fresh"],
        ["--split", "eval", "--ascension", "10"],
        ["--split", "eval", "--num-combats", "17"],
        ["--batch-size", "0"],
        ["--teacher", "mock", "--ckpt", "x"],
        ["--teacher", "mock", "--device", "cuda"],
    )
    for bad in bad_args:
        with pytest.raises(SystemExit):
            export_teacher_data.main([*bad, "--out-dir", str(out)])


# --- Live: the AlphaDefect checkpoint ---


def _missing_teacher() -> str | None:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("numpy") is None:
        return "torch and numpy are not installed"
    if not resolve_expert_ckpt().is_file():
        return f"no checkpoint at {resolve_expert_ckpt()}"
    if not (resolve_alphadefect_python() / "sts2rl").is_dir():
        return f"no AlphaDefect sts2rl under {resolve_alphadefect_python()}"
    return None


live_teacher = pytest.mark.skipif(_missing_teacher() is not None, reason=f"teacher unavailable: {_missing_teacher()}")


@pytest.fixture(scope="module")
def teacher() -> AlphaDefectTeacher:
    return AlphaDefectTeacher()


@pytest.fixture(scope="module")
def teacher_env(teacher):
    with SpireEnv(obs_format=teacher.obs_format) as spire_env:
        yield spire_env


@live_engine
@live_teacher
def test_live_alphadefect_teacher_wins_with_sharp_normalized_distributions(teacher, teacher_env, env):
    assert (teacher.obs_format, teacher.character) == (28, "IRONCLAD")
    exported, summary = _export(teacher_env, teacher, EVAL_COMBAT_SPECS[:2], batch_size=2)
    rows = exported["eval"]
    assert summary["teacher_win_rate"] == 1.0 and len(exported["grpo"]) == len(rows) > 0
    for row in rows:
        assert math.fsum(row["teacher_probs"]) == pytest.approx(1.0, abs=1e-9)
        assert all(math.isfinite(p) for p in row["teacher_probs"]) and math.isfinite(row["teacher_value"])
    assert summary["mean_top1_prob"] > 0.5 and summary["mean_teacher_entropy"] < 1.0
    env.reset(**asdict(EVAL_COMBAT_SPECS[0]))
    with pytest.raises(ValueError, match="frame format 29"):
        teacher.score(env.last_frame, env.legal_actions())


@live_engine
@live_teacher
def test_live_alphadefect_scores_a_ragged_batch_as_it_scores_each_frame(teacher, teacher_env):
    frames, actions, done = [], [], False
    teacher_env.reset(**asdict(EVAL_COMBAT_SPECS[1]))
    while not done and len(frames) < 10:
        frames.append(teacher_env.last_frame)
        actions.append(teacher_env.legal_actions())
        _, _, done, _ = teacher_env.step(teacher.score(frames[-1], actions[-1]).best_action_id)
    candidates = [sum(len(action["engine_action_ids"]) for action in legal) for legal in actions]
    assert len(set(candidates)) > 2 and min(candidates) == 1, candidates
    batched = teacher.score_batch(frames, actions)
    # One forward over differently shaped rows rounds its float32 logits apart by about 1e-6.
    for one, many in zip((teacher.score(f, a) for f, a in zip(frames, actions, strict=True)), batched, strict=True):
        assert many.action_probs == pytest.approx(one.action_probs, abs=1e-5)
        assert many.value == pytest.approx(one.value, abs=1e-5) and many.best_action_id == one.best_action_id
    assert teacher.score_batch([], []) == []
    other = next(index for index, count in enumerate(candidates) if count != candidates[0])
    with pytest.raises(ValueError, match="candidates"):
        teacher.score_batch([frames[0], frames[0]], [actions[0], actions[other]])
