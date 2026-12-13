"""Tests for batched decoding and lockstep combats, the engine's loop cut and fresh train seeds: unit, then live."""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.engine import EngineCommand, Sts2EngineClient
from spire_halo.env.pool import SpireEnvPool
from spire_halo.env.prompts import render_observation_prompt
from spire_halo.env.rewards import MINIMAL_REWARD_CONFIG
from spire_halo.evaluation import benchmark
from spire_halo.evaluation.seeds import (
    A10_EVAL_COMBAT_SPECS,
    EVAL_COMBAT_SPECS,
    TRAIN_COMBAT_SPECS,
    build_train_combat_specs,
)
from spire_halo.policies.backends import GenerationResult, MockPolicyBackend
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.policies.openai_backend import OpenAICompatibleBackend
from spire_halo.policies.random_policy import RandomLegalPolicy
from spire_halo.policies.runner import run_combat_batch
from spire_halo.tests.test_spire_env import live_engine
from spire_halo.training import iterative_grpo
from spire_halo.training.halo_runner import REPO_ROOT
from spire_halo.training.rollout_collector import collect_grpo_rollouts

FAKE_ENGINE = Path(__file__).with_name("fake_engine.py")
GRPO_CONFIG = REPO_ROOT / "spire_halo" / "training" / "grpo_gemma4_e4b.yaml"
BATCH_SPECS = EVAL_COMBAT_SPECS[:5]


def _observation(actions: int) -> dict[str, Any]:
    return {
        "character": "IRONCLAD",
        "decision": "Combat",
        "over": False,
        "won": False,
        "in_combat": False,
        "hp": 80,
        "max_hp": 80,
        "gold": 99,
        "actions": [{"id": index, "action": f"Action {index}"} for index in range(actions)],
    }


class _StateHashBackend:
    """Replies with a legal id drawn from a hash of the prompt, so a reply depends on the game state alone."""

    mode = "compact"

    def __init__(self, *, fail_on_call: int | None = None) -> None:
        self.batch_sizes: list[int] = []
        self._fail_on_call = fail_on_call

    def generate_batch(self, messages_batch, *, legal_action_ids_batch=None, **options):
        self.batch_sizes.append(len(messages_batch))
        if len(self.batch_sizes) == self._fail_on_call:
            raise RuntimeError("the backend failed mid-batch")
        replies = []
        for messages, legal in zip(messages_batch, legal_action_ids_batch, strict=True):
            digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).digest()
            replies.append(GenerationResult(text=str(legal[digest[0] % len(legal)])))
        return replies

    def generate(self, messages, *, legal_action_ids=None, **options):
        return self.generate_batch([messages], legal_action_ids_batch=[legal_action_ids])[0]

    def load_adapter(self, adapter_path) -> None:
        pass

    def unload(self) -> None:
        pass


def test_mock_batch_replies_as_the_same_calls_one_by_one_would():
    prompts = [render_observation_prompt(_observation(count), mode="compact") for count in (2, 5, 3, 7)]
    legal = [list(range(count)) for count in (2, 5, 3, 7)]
    one_by_one = MockPolicyBackend(mode="compact", seed=3, illegal_id_rate=0.2)
    expected = [one_by_one.generate(p, legal_action_ids=ids).text for p, ids in zip(prompts, legal, strict=True)]
    batched = MockPolicyBackend(mode="compact", seed=3, illegal_id_rate=0.2)
    assert [result.text for result in batched.generate_batch(prompts, legal_action_ids_batch=legal)] == expected
    with pytest.raises(ValueError, match="one per prompt"):
        batched.generate_batch(prompts, legal_action_ids_batch=legal[:2])


def test_policy_decides_a_batch_in_order_with_each_combats_own_legal_ids_and_step():
    backend = MockPolicyBackend(mode="compact", scripted_outputs=["1", "9", "0"])
    policy = LLMActionPolicy(backend, prompt_mode="compact")
    observations = [_observation(2), _observation(3), _observation(1)]
    records = policy.decide_batch(observations, [obs["actions"] for obs in observations], step_indices=[4, 0, 7])
    assert [record.step_index for record in records] == [4, 0, 7]
    assert [record.legal_action_ids for record in records] == [(0, 1), (0, 1, 2), (0,)]
    assert [record.parsed.status for record in records] == ["valid", "illegal_action_id", "valid"]
    assert [record.invalid_recorded for record in records] == [False, True, False]
    assert records[1].prompt == render_observation_prompt(observations[1], mode="compact")
    with pytest.raises(ValueError, match="one of each per combat"):
        policy.decide_batch(observations, [obs["actions"] for obs in observations], step_indices=[0])
    with pytest.raises(ValueError, match="no legal action"):
        policy.decide_batch([_observation(1), _observation(0)], [[{"id": 0}], []])


class _EchoServer(ThreadingHTTPServer):
    """Answers each chat request with its last message's content after `delay_s`; tracks requests in flight."""

    def __init__(self, delay_s: float) -> None:
        super().__init__(("127.0.0.1", 0), _EchoHandler)
        self.delay_s, self.in_flight, self.peak, self.seeds = delay_s, 0, 0, []
        self.lock = threading.Lock()


class _EchoHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.lock:
            self.server.seeds.append(body.get("seed"))
            self.server.in_flight += 1
            self.server.peak = max(self.server.peak, self.server.in_flight)
        time.sleep(self.server.delay_s)
        with self.server.lock:
            self.server.in_flight -= 1
        reply = {"choices": [{"message": {"content": body["messages"][-1]["content"]}}]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *args: Any) -> None:
        pass


def test_openai_batch_keeps_input_order_and_bounds_requests_in_flight():
    server = _EchoServer(delay_s=0.2)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = OpenAICompatibleBackend(f"http://127.0.0.1:{server.server_address[1]}/v1", "m", max_concurrency=2)
        prompts = [[{"role": "user", "content": f"prompt {index}"}] for index in range(5)]
        assert [result.text for result in backend.generate_batch(prompts)] == [f"prompt {i}" for i in range(5)]
        assert server.peak == 2
        assert backend.generate_batch([]) == []
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(ValueError, match="max_concurrency"):
        OpenAICompatibleBackend("http://x", "m", max_concurrency=0)


def test_openai_requests_take_distinct_replayable_seeds_and_a_whole_batch_is_in_flight_by_default():
    server = _EchoServer(delay_s=0.2)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        group = [[{"role": "user", "content": "the same state"}]] * 6
        backend = OpenAICompatibleBackend(url, "m", seed=100)
        backend.generate_batch(group, temperature=1.0)
        assert server.peak == 6 and sorted(server.seeds) == list(range(100, 106))
        backend.generate(group[0])
        backend.generate_batch(group[:2])
        assert sorted(server.seeds[6:]) == [106, 107, 108]
        server.seeds.clear()
        OpenAICompatibleBackend(url, "m", seed=100).generate_batch(group, temperature=1.0)
        assert sorted(server.seeds) == list(range(100, 106))
        server.seeds.clear()
        OpenAICompatibleBackend(url, "m").generate_batch(group[:2])
        assert server.seeds == [None, None]
    finally:
        server.shutdown()
        server.server_close()


def test_fresh_train_specs_are_deterministic_new_each_iteration_and_never_eval_seeds():
    first = build_train_combat_specs(32, iteration=1, seed_salt=7)
    assert first == build_train_combat_specs(32, iteration=1, seed_salt=7)
    seeds = {spec.seed for spec in first}
    assert len(seeds) == 32
    for other in (
        build_train_combat_specs(32, iteration=2, seed_salt=7),
        build_train_combat_specs(32, iteration=1, seed_salt=8),
    ):
        assert seeds.isdisjoint(spec.seed for spec in other)
    held_out = {spec.seed for spec in EVAL_COMBAT_SPECS + A10_EVAL_COMBAT_SPECS + TRAIN_COMBAT_SPECS}
    assert seeds.isdisjoint(held_out)
    assert [spec.encounter for spec in first[:4]] == ["weak", "regular", "weak", "regular"]
    a10 = build_train_combat_specs(3, iteration=0, ascension=10, encounters=("elite",))
    assert all((spec.ascension, spec.encounter) == (10, "elite") for spec in a10)
    for kwargs in (
        {"count": 0, "iteration": 1},
        {"count": 1, "iteration": -1},
        {"count": 1, "iteration": 1, "encounters": ()},
    ):
        with pytest.raises(ValueError):
            build_train_combat_specs(**kwargs)


def test_fresh_train_specs_refuse_a_seed_an_eval_split_holds(monkeypatch):
    monkeypatch.setattr("spire_halo.evaluation.seeds.EVAL_COMBAT_SPECS", build_train_combat_specs(1, iteration=3))
    with pytest.raises(ValueError, match="share seeds"):
        build_train_combat_specs(2, iteration=3)


def test_reset_sends_loop_cut_only_when_asked():
    with Sts2EngineClient(EngineCommand(argv=(sys.executable, "-I", str(FAKE_ENGINE))), timeout_s=5.0) as client:
        assert "loop_cut" not in json.loads(client.reset_combat({"seed": "S"}))
        assert json.loads(client.reset_combat({"seed": "S"}, loop_cut=True))["loop_cut"] is True
        assert json.loads(client.reset_run("IRONCLAD", 0, "S", loop_cut=True))["loop_cut"] is True


def test_snapshot_branches_refuse_a_batch_before_any_combat():
    policy = LLMActionPolicy(MockPolicyBackend(mode="compact"), prompt_mode="compact")
    with pytest.raises(ValueError, match="snapshot_branch"):
        collect_grpo_rollouts(None, policy, BATCH_SPECS, grouping="snapshot_branch", batch_size=2)


class _BarrierEnv:
    """A stand-in `SpireEnv` whose combats last `length` steps; `step` and `close` wait at barriers its whole family
    shares, so they break unless every env of a pool runs them at once."""

    def __init__(self, family: dict[str, Any], length: int = 3) -> None:
        self.family, self.length, self.steps, self.closed = family, length, 0, False
        family["envs"].append(self)

    def open_sibling(self) -> "_BarrierEnv":
        return _BarrierEnv(self.family, self.length)

    def reset(self, seed, **kwargs) -> dict[str, Any]:
        self.seed, self.steps = seed, 0
        return _observation(2)

    def legal_actions(self) -> list[dict[str, Any]]:
        return _observation(2)["actions"]

    def step(self, action: int):
        self.family["step_barrier"].wait()
        self.steps += 1
        info = {"seed": self.seed, "character": "IRONCLAD", "ascension": 0, "act": 0, "encounter": "weak"}
        info |= dict.fromkeys(("victory", "defeat", "truncated", "invalid_terminated"), False)
        info |= {"reward_breakdown": {}, "turns_taken": 1, "steps": self.steps, "invalid_actions": 0}
        info |= {"start_hp": 80, "end_hp": 80, "max_hp": 80}
        return _observation(2), 0.0, self.steps == self.length, info

    def close(self) -> None:
        self.family["close_barrier"].wait()
        self.closed = True


def _barrier_family(size: int) -> dict[str, Any]:
    return {
        "envs": [],
        "step_barrier": threading.Barrier(size, timeout=5.0),
        "close_barrier": threading.Barrier(size - 1, timeout=5.0),
    }


def test_a_pool_steps_its_envs_at_once_and_is_reused_across_batches_without_reopening():
    family = _barrier_family(4)
    base = _BarrierEnv(family)
    with SpireEnvPool(base, 4) as pool:
        for run in range(2):
            specs = EVAL_COMBAT_SPECS[4 * run : 4 * run + 4]
            traces = run_combat_batch(base, RandomLegalPolicy(run), specs, batch_size=4, env_pool=pool)
            assert [trace.seed for trace in traces] == [spec.seed for spec in specs]
            assert all(trace.steps == 3 for trace in traces)
        assert len(family["envs"]) == 4 and not any(env.closed for env in family["envs"])
        with pytest.raises(ValueError, match="at least 4 envs"):
            run_combat_batch(_BarrierEnv(_barrier_family(4)), RandomLegalPolicy(0), specs, batch_size=4, env_pool=pool)
    assert [env.closed for env in family["envs"]] == [False, True, True, True]
    pool.close()
    assert len(pool) == 1


def test_a_batch_without_a_pool_opens_and_closes_its_own():
    family = _barrier_family(3)
    base = _BarrierEnv(family, length=2)
    traces = run_combat_batch(base, RandomLegalPolicy(0), EVAL_COMBAT_SPECS[:3], batch_size=3)
    assert [trace.steps for trace in traces] == [2, 2, 2]
    assert [env.closed for env in family["envs"]] == [False, True, True]
    with pytest.raises(ValueError, match="at least 1"):
        SpireEnvPool(base, 0)


def _engine_processes() -> set[int]:
    """Other concurrent collection jobs can start and stop engines while this test runs."""
    result = subprocess.run(
        ["pgrep", "-P", str(os.getpid()), "-f", "Sts2Headless.dll serve"], capture_output=True, text=True, check=False
    )
    if result.returncode not in (0, 1):
        result.check_returncode()
    return {int(pid) for pid in result.stdout.split()}


@pytest.fixture(scope="module")
def client():
    with Sts2EngineClient() as engine_client:
        yield engine_client


@pytest.fixture
def env(client):
    with SpireEnv(client=client) as spire_env:
        yield spire_env
    assert client.returncode is None


@pytest.fixture
def siblings(monkeypatch):
    opened: list[SpireEnv] = []
    open_sibling = SpireEnv.open_sibling

    def recording_open_sibling(self: SpireEnv) -> SpireEnv:
        opened.append(open_sibling(self))
        return opened[-1]

    monkeypatch.setattr(SpireEnv, "open_sibling", recording_open_sibling)
    return opened


@live_engine
def test_live_lockstep_batch_plays_the_combats_one_env_plays_in_spec_order(env, siblings):
    before = _engine_processes()
    sequential_backend, batched_backend = _StateHashBackend(), _StateHashBackend()
    sequential = run_combat_batch(env, LLMActionPolicy(sequential_backend, prompt_mode="compact"), BATCH_SPECS)
    batched = run_combat_batch(env, LLMActionPolicy(batched_backend, prompt_mode="compact"), BATCH_SPECS, batch_size=3)
    assert [trace.to_dict() for trace in batched] == [trace.to_dict() for trace in sequential]
    assert [trace.seed for trace in batched] == [spec.seed for spec in BATCH_SPECS]
    assert set(sequential_backend.batch_sizes) == {1} and max(batched_backend.batch_sizes) == 3
    assert sum(batched_backend.batch_sizes) == sum(len(trace.decisions) for trace in batched)
    assert len(siblings) == 2 and all(sibling._client.returncode is not None for sibling in siblings)
    assert _engine_processes() == before


@live_engine
def test_live_lockstep_batch_closes_its_engines_when_the_policy_fails(env, siblings):
    before = _engine_processes()
    policy = LLMActionPolicy(_StateHashBackend(fail_on_call=4), prompt_mode="compact")
    with pytest.raises(RuntimeError, match="mid-batch"):
        run_combat_batch(env, policy, BATCH_SPECS, batch_size=4)
    assert len(siblings) == 3 and all(sibling._client.returncode is not None for sibling in siblings)
    assert _engine_processes() == before
    assert run_combat_batch(env, RandomLegalPolicy(0), BATCH_SPECS[:1], batch_size=4)[0].seed == BATCH_SPECS[0].seed


@live_engine
def test_live_root_groups_collected_in_batches_keep_each_specs_rollouts_together(env):
    policy = LLMActionPolicy(MockPolicyBackend(mode="compact", seed=5), prompt_mode="compact", temperature=1.0)
    groups, summary = collect_grpo_rollouts(env, policy, BATCH_SPECS[:2], group_size=3, batch_size=4)
    assert [group.group_id for group in groups] == [f"{spec.seed}/root" for spec in BATCH_SPECS[:2]]
    assert summary.total_episodes == 6 and all(len(group.completions) == 3 for group in groups)
    for group, spec in zip(groups, BATCH_SPECS, strict=False):
        opening = env.reset(spec.seed, encounter=spec.encounter)
        assert group.prompt == render_observation_prompt(opening, mode="compact")


@live_engine
def test_live_loop_cut_env_and_minimal_reward_play_to_a_win_or_loss_of_one(client):
    with SpireEnv(client=client, loop_cut=True, reward_config=MINIMAL_REWARD_CONFIG) as minimal:
        traces = run_combat_batch(minimal, RandomLegalPolicy(1), BATCH_SPECS[:3])
    assert all(trace.victory != trace.defeat and not trace.truncated for trace in traces)
    assert all(trace.reward == (1.0 if trace.victory else -1.0) for trace in traces)
    assert all(trace.reward_breakdown["turn_penalty"] == 0.0 for trace in traces)


@live_engine
def test_live_benchmark_cli_batches_and_names_its_reward_preset(tmp_path):
    out, trajectories = tmp_path / "summary.json", tmp_path / "traces.jsonl"
    argv = ["--policy", "random", "--num-seeds", "4", "--batch-size", "2", "--reward-preset", "minimal"]
    assert benchmark.main([*argv, "--out", str(out), "--trajectories-out", str(trajectories)]) == 0
    summary = json.loads(out.read_text())
    assert (summary["config"]["batch_size"], summary["config"]["reward_preset"], summary["combats"]) == (
        2,
        "minimal",
        4,
    )
    assert {row["reward"] for row in summary["per_seed"]} <= {1.0, -1.0}
    # Lines land as combats end, so at batch size 2 they hold the four seeds in finishing order.
    written = [json.loads(line)["seed"] for line in trajectories.read_text().splitlines()]
    assert sorted(written) == sorted(spec.seed for spec in EVAL_COMBAT_SPECS[:4])
    assert [row["seed"] for row in summary["per_seed"]] == [spec.seed for spec in EVAL_COMBAT_SPECS[:4]]
    with pytest.raises(SystemExit):
        benchmark._parse_args(["--batch-size", "0"])


@live_engine
def test_live_loop_cli_trains_fresh_seeds_in_batches_with_the_minimal_reward(tmp_path):
    work_dir = tmp_path / "run"
    argv = ["--config", str(GRPO_CONFIG), "--work-dir", str(work_dir), "--dry-run-trainer", "--iterations", "2"]
    argv += ["--num-states", "4", "--group-size", "4", "--eval-seeds", "2", "--seed", "4"]
    assert iterative_grpo.main([*argv, "--batch-size", "2", "--fresh-train-seeds", "--reward-preset", "minimal"]) == 0
    summary = json.loads((work_dir / iterative_grpo.RUN_SUMMARY_FILE).read_text())
    settings = summary["settings"]
    assert (settings["batch_size"], settings["fresh_train_seeds"]) == (2, True)
    assert settings["reward_config"] == asdict(MINIMAL_REWARD_CONFIG)
    first, second = (record["train_seeds"] for record in summary["iterations"])
    assert first == [spec.seed for spec in build_train_combat_specs(4, iteration=1, seed_salt=4)]
    assert second == [spec.seed for spec in build_train_combat_specs(4, iteration=2, seed_salt=4)]
    assert not set(first) & set(second)
    rows = [json.loads(line) for line in (work_dir / "iter_1" / "grpo.jsonl").read_text().splitlines()]
    assert {reward for row in rows for reward in row["rewards"]} <= {1.0, -1.0}


@live_engine
def test_live_env_and_its_siblings_send_their_loop_cut_on_every_reset(client, monkeypatch):
    sent = []
    reset_combat = client.reset_combat
    monkeypatch.setattr(
        client, "reset_combat", lambda spec, **kwargs: sent.append(kwargs) or reset_combat(spec, **kwargs)
    )
    for loop_cut in (False, True):
        with SpireEnv(client=client, loop_cut=loop_cut, reward_config=MINIMAL_REWARD_CONFIG) as spire_env:
            spire_env.reset(BATCH_SPECS[0].seed)
            with spire_env.open_sibling() as sibling:
                assert (sibling.loop_cut, sibling.reward_config) == (loop_cut, MINIMAL_REWARD_CONFIG)
                assert (sibling.max_steps, sibling.max_turns) == (spire_env.max_steps, spire_env.max_turns)
    assert [kwargs["loop_cut"] for kwargs in sent] == [False, True]


@live_engine
def test_live_trajectories_written_before_a_failure_survive_it(env, tmp_path):
    trajectories = tmp_path / "traces.jsonl"
    policy = LLMActionPolicy(_StateHashBackend(fail_on_call=200), prompt_mode="compact")
    with pytest.raises(RuntimeError, match="mid-batch"):
        benchmark.evaluate_policy(env, policy, EVAL_COMBAT_SPECS, trajectories_out=trajectories)
    written = [json.loads(line)["seed"] for line in trajectories.read_text().splitlines()]
    assert written and written == [spec.seed for spec in EVAL_COMBAT_SPECS[: len(written)]]
