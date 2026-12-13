"""Tests for the LLM policy, its backends, the seed splits and the benchmark: unit tests, then live tests."""

import json
import statistics
import threading
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, get_args

import pytest

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.engine import Sts2EngineClient
from spire_halo.env.prompts import SYSTEM_PROMPTS, render_observation_prompt
from spire_halo.evaluation import benchmark
from spire_halo.evaluation.seeds import (
    A10_EVAL_COMBAT_SPECS,
    EVAL_COMBAT_SPECS,
    SPLITS,
    TRAIN_COMBAT_SPECS,
    Split,
    assert_disjoint_splits,
    get_combat_specs,
)
from spire_halo.policies.backends import MOCK_PARSE_ERROR_TEXT, GenerationResult, MockPolicyBackend, PolicyBackendError
from spire_halo.policies.hf_backend import HFPolicyBackend, _LegalReplyPrefixes
from spire_halo.policies.llm_policy import DecisionRecord, LLMActionPolicy
from spire_halo.policies.openai_backend import OpenAICompatibleBackend
from spire_halo.policies.parsing import ParsedAction, parse_action, render_action_reply
from spire_halo.policies.random_policy import RandomLegalPolicy
from spire_halo.policies.runner import EpisodeTrace, run_combat_episode, run_combat_to_end, take_decision
from spire_halo.tests.test_spire_env import live_engine

LEGAL = (0, 1, 2, 3)
OBSERVATION = {
    "character": "IRONCLAD",
    "decision": "Combat",
    "over": False,
    "won": False,
    "in_combat": False,
    "hp": 80,
    "max_hp": 80,
    "gold": 99,
    "actions": [
        {"id": 0, "action": "Play Strike"},
        {"id": 1, "action": "Play Defend"},
        {"id": 2, "action": "End turn"},
    ],
}
LIVE_SPECS = EVAL_COMBAT_SPECS[:4]
SUMMARY_KEYS = {
    "combats",
    "wins",
    "losses",
    "truncations",
    "invalid_terminations",
    "win_rate",
    "mean_reward",
    "std_reward",
    "mean_hp_lost",
    "mean_turns",
    "total_decisions",
    "parse_success_rate",
    "illegal_action_rate",
    "mean_latency_s",
    "mean_prompt_tokens",
    "mean_completion_tokens",
    "per_seed",
}


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ('{"action": 0}', 0),
        ('  \n{"action":3}\n ', 3),
        ('```json\n{"action": 2}\n```', 2),
        ('```\n{"action": 1}\n```', 1),
        ('\n```json {"action": 2} ```  ', 2),
    ],
)
def test_json_replies_parse(text, action):
    parsed = parse_action(text, LEGAL, mode="json")
    assert (parsed.status, parsed.action_id, parsed.parsed_value, parsed.error) == ("valid", action, action, None)
    assert parsed.raw_text == text


@pytest.mark.parametrize(
    "text",
    [
        '{"action": true}',
        '{"action": false}',
        '{"action": 1.5}',
        '{"action": 1.0}',
        '{"action": 1e0}',
        '{"action": "1"}',
        '{"action": null}',
        '{"action": NaN}',
        '{"action": 1, "extra": 2}',
        '{"action": 1, "action": 2}',
        '{"choice": 1}',
        "{}",
        "[1]",
        "1",
        '{"action": 1}{"action": 2}',
        '{"action": 1}\n{"action": 2}',
        'I pick {"action": 1}',
        '{"action": 1} because it is best',
        '```json\n{"action": 1}\n```\n```json\n{"action": 2}\n```',
        "",
        "   ",
    ],
)
def test_malformed_json_replies_are_parse_errors(text):
    parsed = parse_action(text, LEGAL, mode="json")
    assert (parsed.status, parsed.action_id, parsed.parsed_value) == ("parse_error", None, None)
    assert parsed.error


@pytest.mark.parametrize(("text", "value"), [('{"action": 4}', 4), ('{"action": -1}', -1), ('{"action": 99}', 99)])
def test_json_ids_outside_the_legal_list_are_never_remapped(text, value):
    parsed = parse_action(text, LEGAL, mode="json")
    assert (parsed.status, parsed.action_id, parsed.parsed_value) == ("illegal_action_id", None, value)


@pytest.mark.parametrize(("text", "action"), [("0", 0), (" 3\n", 3), ("\n2\n", 2), ("1", 1)])
def test_compact_replies_parse(text, action):
    parsed = parse_action(text, LEGAL, mode="compact")
    assert (parsed.status, parsed.action_id, parsed.parsed_value) == ("valid", action, action)


@pytest.mark.parametrize(
    "text",
    ["-1", "+1", "1.0", "1.", "action 2", "2 because", "1 2", "1\n2", "", " ", "02", "٣", '{"action": 1}', "one"],
)
def test_malformed_compact_replies_are_parse_errors(text):
    parsed = parse_action(text, LEGAL, mode="compact")
    assert (parsed.status, parsed.action_id, parsed.parsed_value) == ("parse_error", None, None)


def test_compact_ids_outside_the_legal_list_are_never_remapped():
    parsed = parse_action("7", LEGAL, mode="compact")
    assert (parsed.status, parsed.action_id, parsed.parsed_value) == ("illegal_action_id", None, 7)
    assert parse_action("2", {0, 1}, mode="compact").status == "illegal_action_id"


@pytest.mark.parametrize("mode", ["json", "compact"])
def test_rendered_replies_parse_back(mode):
    for action in LEGAL:
        assert parse_action(render_action_reply(action, mode=mode), LEGAL, mode=mode).action_id == action
    with pytest.raises(ValueError, match="prompt mode"):
        parse_action("1", LEGAL, mode="yaml")


def _mock_texts(backend: MockPolicyBackend, count: int, legal=LEGAL) -> list[str]:
    return [backend.generate([], legal_action_ids=legal).text for _ in range(count)]


def _mock_texts_from_prompt(backend: MockPolicyBackend, messages: list[dict[str, str]], count: int) -> list[str]:
    return [backend.generate(messages).text for _ in range(count)]


def test_mock_backend_is_seeded():
    assert _mock_texts(MockPolicyBackend(seed=3), 50) == _mock_texts(MockPolicyBackend(seed=3), 50)
    assert _mock_texts(MockPolicyBackend(seed=3), 50) != _mock_texts(MockPolicyBackend(seed=4), 50)
    for text in _mock_texts(MockPolicyBackend(mode="compact", seed=1), 50):
        assert parse_action(text, LEGAL, mode="compact").status == "valid"


def test_mock_backend_replays_its_script_then_draws_seeded_replies():
    backend = MockPolicyBackend(seed=2, scripted_outputs=["junk", '{"action": 9}'])
    assert _mock_texts(backend, 2) == ["junk", '{"action": 9}']
    assert _mock_texts(backend, 10) == _mock_texts(MockPolicyBackend(seed=2), 10)


def test_mock_backend_injects_errors_at_their_rates():
    assert set(_mock_texts(MockPolicyBackend(parse_error_rate=1.0), 20)) == {MOCK_PARSE_ERROR_TEXT}
    assert set(_mock_texts(MockPolicyBackend(mode="compact", illegal_id_rate=1.0), 20)) == {"4"}
    statuses = [
        parse_action(text, LEGAL).status
        for text in _mock_texts(MockPolicyBackend(seed=5, parse_error_rate=0.2, illegal_id_rate=0.1), 4000)
    ]
    assert 0.17 < statuses.count("parse_error") / 4000 < 0.23
    assert 0.08 < statuses.count("illegal_action_id") / 4000 < 0.12
    for rates in (
        {"parse_error_rate": -0.1},
        {"parse_error_rate": 0.6, "illegal_id_rate": 0.5},
        {"parse_error_rate": float("nan")},
        {"illegal_id_rate": float("nan")},
    ):
        with pytest.raises(ValueError, match="error rates"):
            MockPolicyBackend(**rates)


@pytest.mark.parametrize("mode", ["json", "compact"])
def test_mock_backend_reads_the_legal_ids_from_the_prompt(mode):
    backend = MockPolicyBackend(mode=mode, seed=0, illegal_id_rate=0.5)
    texts = _mock_texts_from_prompt(backend, render_observation_prompt(OBSERVATION, mode=mode), 60)
    parsed = {parse_action(text, (0, 1, 2), mode=mode).parsed_value for text in texts}
    assert parsed == {0, 1, 2, 3}
    with pytest.raises(ValueError, match="lists no actions"):
        MockPolicyBackend(mode="compact").generate([{"role": "user", "content": "hello"}])


def test_mock_backend_tracks_loaded_adapters_and_the_policy_delegates():
    backend = MockPolicyBackend()
    policy = LLMActionPolicy(backend)
    policy.load_adapter("/tmp/step_10")
    policy.load_adapter("/tmp/step_20")
    assert backend.loaded_adapters == ["/tmp/step_10", "/tmp/step_20"]


def test_policy_decides_and_flags_invalid_replies():
    policy = LLMActionPolicy(
        MockPolicyBackend(mode="compact", scripted_outputs=["2", "9", "go"]), prompt_mode="compact"
    )
    legal = OBSERVATION["actions"]
    records = [policy.decide(OBSERVATION, legal, step_index=index) for index in range(3)]
    assert [(record.parsed.status, record.invalid_recorded) for record in records] == [
        ("valid", False),
        ("illegal_action_id", True),
        ("parse_error", True),
    ]
    assert records[0].parsed.action_id == 2 and records[0].legal_action_ids == (0, 1, 2)
    assert records[0].prompt == render_observation_prompt(OBSERVATION, mode="compact")
    assert [record.step_index for record in records] == [0, 1, 2]
    with pytest.raises(ValueError, match="no legal action"):
        policy.decide(OBSERVATION, [])


def test_policy_refuses_a_backend_writing_the_other_reply_format():
    with pytest.raises(ValueError, match="writes 'json' replies"):
        LLMActionPolicy(MockPolicyBackend(mode="json"), prompt_mode="compact")
    with pytest.raises(ValueError, match="top_p"):
        LLMActionPolicy(MockPolicyBackend(), top_p=0.0)


class _FakeIds:
    """A generated row as `prefix_allowed_tokens_fn` receives it: anything with `tolist()`."""

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids

    def tolist(self) -> list[int]:
        return self.ids


def test_legal_reply_prefixes_walk_multi_token_replies_then_force_eos():
    prompt = [7, 7]
    # Replies "1" -> [1], "12" -> [1, 2], "3" -> [3, 4]; EOS ids 8 and 9.
    allowed = _LegalReplyPrefixes(len(prompt), [[[1], [1, 2], [3, 4]]], {8, 9})
    assert allowed(0, _FakeIds(prompt)) == [1, 3]
    assert allowed(0, _FakeIds([*prompt, 1])) == [2, 8, 9]
    assert allowed(0, _FakeIds([*prompt, 1, 2])) == [8, 9]
    assert allowed(0, _FakeIds([*prompt, 3])) == [4]
    assert allowed(0, _FakeIds([*prompt, 3, 4])) == [8, 9]


def test_legal_reply_prefixes_follow_each_rows_own_replies_and_keep_finished_rows_alive():
    # Two rows left-padded to width 3 (pad 0): row 0 may write [5] or [6], row 1 only [1, 2]; EOS is 9.
    allowed = _LegalReplyPrefixes(3, [[[5], [6]], [[1, 2]]], {9})
    assert allowed(0, _FakeIds([0, 7, 7])) == [5, 6]
    assert allowed(1, _FakeIds([7, 7, 7])) == [1]
    assert allowed(1, _FakeIds([7, 7, 7, 1])) == [2]
    assert allowed(0, _FakeIds([0, 7, 7, 5])) == [9]
    # Row 0 finished while row 1 still writes: generate pads it, and the mask must not be empty.
    assert allowed(0, _FakeIds([0, 7, 7, 5, 9])) == [9]
    assert allowed(0, _FakeIds([0, 7, 7, 1])) == []


def test_hf_backend_defers_loading_and_records_an_adapter_before_load():
    backend = HFPolicyBackend("thinkingmachines/Inkling-2-Mini", adapter_path="/tmp/a")
    assert backend._model is None and backend.adapter_path == "/tmp/a"
    backend.load_adapter("/tmp/b")
    assert backend.adapter_path == "/tmp/b" and backend._model is None
    with pytest.raises(ValueError, match="prompt mode"):
        HFPolicyBackend("m", mode="yaml")


def test_hf_backend_moves_to_the_base_an_adapter_was_trained_on(tmp_path):
    merged, same_base = tmp_path / "iter_2_adapter", tmp_path / "iter_1_adapter"
    for adapter, base in ((merged, "/work/iter_2/merged_base"), (same_base, "thinkingmachines/Inkling-2-Mini")):
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
    backend = HFPolicyBackend("thinkingmachines/Inkling-2-Mini")
    backend.load_adapter(same_base)
    assert (backend.model_name_or_path, backend.adapter_path) == ("thinkingmachines/Inkling-2-Mini", str(same_base))
    backend._model = object()
    backend.load_adapter(merged)
    assert (backend.model_name_or_path, backend.adapter_path) == ("/work/iter_2/merged_base", str(merged))
    assert backend._model is None, "the loaded model is on the old base, so it must load again"


def test_hf_backend_needs_a_mode_only_to_constrain_and_then_must_match_the_policy():
    for prompt_mode in ("json", "compact"):
        LLMActionPolicy(HFPolicyBackend("m"), prompt_mode=prompt_mode)
    with pytest.raises(ValueError, match="needs the reply format"):
        HFPolicyBackend("m", constrain_legal_actions=True)
    with pytest.raises(ValueError, match="writes 'compact' replies"):
        LLMActionPolicy(HFPolicyBackend("m", constrain_legal_actions=True, mode="compact"), prompt_mode="json")


class _ChatServer(ThreadingHTTPServer):
    """A local `/chat/completions` stand-in: records each request and answers with `status` and `reply`.

    A `status` of None closes the connection without a reply.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _ChatHandler)
        self.requests: list[dict[str, Any]] = []
        self.status: int | None = 200
        self.reply: bytes = b"{}"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1/"


class _ChatHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append({"path": self.path, "headers": dict(self.headers), "body": json.loads(body)})
        if self.server.status is None:
            self.close_connection = True
            return
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(self.server.reply)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def chat_server():
    server = _ChatServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _completion(content: str | None, **extra: Any) -> bytes:
    return json.dumps({"choices": [{"message": {"role": "assistant", "content": content}, **extra}]}).encode()


def test_openai_backend_sends_the_request_and_reads_usage(chat_server):
    chat_server.reply = json.dumps(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": '{"action": 2}'},
                    "logprobs": {"content": [{"token": "{", "logprob": -0.25}, {"token": "2", "logprob": -0.5}]},
                }
            ],
            "usage": {"prompt_tokens": 123, "completion_tokens": 7},
        }
    ).encode()
    backend = OpenAICompatibleBackend(
        chat_server.base_url, "served-model", api_key="sk-test", extra_body={"logprobs": True}, seed=4
    )
    messages = render_observation_prompt(OBSERVATION)
    result = backend.generate(messages, max_new_tokens=16, temperature=0.7, top_p=0.9, legal_action_ids=(0, 1, 2))
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ('{"action": 2}', 123, 7)
    assert result.logprobs == (-0.25, -0.5) and result.latency_s > 0.0
    [request] = chat_server.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer sk-test"
    assert request["body"] == {
        "model": "served-model",
        "messages": messages,
        "max_tokens": 16,
        "temperature": 0.7,
        "top_p": 0.9,
        "seed": 4,
        "logprobs": True,
    }


def test_openai_backend_reads_its_key_from_the_environment(chat_server, monkeypatch):
    chat_server.reply = _completion("1")
    monkeypatch.setenv("SPIRE_TEST_KEY", "sk-env")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    OpenAICompatibleBackend(chat_server.base_url, "m", api_key_env="SPIRE_TEST_KEY").generate([])
    result = OpenAICompatibleBackend(chat_server.base_url, "m").generate([])
    assert chat_server.requests[0]["headers"]["Authorization"] == "Bearer sk-env"
    assert "Authorization" not in chat_server.requests[1]["headers"]
    assert (result.text, result.prompt_tokens, result.logprobs) == ("1", None, None)


def test_openai_backend_raises_on_http_errors_and_malformed_replies(chat_server):
    backend = OpenAICompatibleBackend(chat_server.base_url, "m")
    chat_server.status, chat_server.reply = 503, b'{"error": "overloaded"}'
    with pytest.raises(PolicyBackendError, match="HTTP 503.*overloaded"):
        backend.generate([])
    chat_server.status = 200
    for reply in (b"not json", b'{"choices": []}', b'{"error": "x"}'):
        chat_server.reply = reply
        with pytest.raises(PolicyBackendError):
            backend.generate([])
    chat_server.status = None
    with pytest.raises(PolicyBackendError, match="could not reach"):
        backend.generate([])
    unreachable = OpenAICompatibleBackend("http://127.0.0.1:9", "m", timeout_s=2.0)
    with pytest.raises(PolicyBackendError, match="could not reach"):
        unreachable.generate([])


def test_openai_backend_empty_content_is_a_parse_error_not_a_crash(chat_server):
    chat_server.reply = _completion(None)
    policy = LLMActionPolicy(OpenAICompatibleBackend(chat_server.base_url, "m"))
    record = policy.decide(OBSERVATION, OBSERVATION["actions"])
    assert (record.raw_text, record.parsed.status, record.invalid_recorded) == ("", "parse_error", True)


def test_openai_backend_raises_a_backend_error_on_malformed_usage_or_logprobs(chat_server):
    backend = OpenAICompatibleBackend(chat_server.base_url, "m")
    for extra in (
        {"logprobs": {"content": [{"token": "1", "logprob": "not a number"}]}},
        {"logprobs": {"content": [{"token": "1"}]}},
        {"logprobs": "garbled"},
    ):
        chat_server.reply = _completion("1", **extra)
        with pytest.raises(PolicyBackendError, match="malformed usage or logprobs"):
            backend.generate([])
    chat_server.reply = json.dumps(
        {"choices": [{"message": {"content": "1"}}], "usage": ["not", "a", "dict"]}
    ).encode()
    with pytest.raises(PolicyBackendError, match="malformed usage or logprobs"):
        backend.generate([])


def test_render_action_reply_refuses_an_unknown_mode():
    with pytest.raises(ValueError, match="prompt mode"):
        render_action_reply(1, mode="yaml")


def test_openai_backend_refuses_repeated_fields_and_adapter_loads():
    for repeated in ({"temperature": 1.0}, {"seed": 3}):
        with pytest.raises(ValueError, match="repeats"):
            OpenAICompatibleBackend("http://x", "m", extra_body=repeated)
    for timeout_s in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="timeout_s"):
            OpenAICompatibleBackend("http://x", "m", timeout_s=timeout_s)
    with pytest.raises(NotImplementedError, match="owns its weights"):
        OpenAICompatibleBackend("http://x", "m").load_adapter("/tmp/a")


def test_seed_splits_have_their_sizes_mix_and_disjoint_seeds():
    assert (len(TRAIN_COMBAT_SPECS), len(EVAL_COMBAT_SPECS), len(A10_EVAL_COMBAT_SPECS)) == (32, 16, 16)
    assert TRAIN_COMBAT_SPECS[0].seed == "TRAIN_IC_A0_000" and TRAIN_COMBAT_SPECS[-1].seed == "TRAIN_IC_A0_031"
    assert EVAL_COMBAT_SPECS[-1].seed == "EVAL_IC_A0_015" and A10_EVAL_COMBAT_SPECS[-1].seed == "EVAL_IC_A10_015"
    for specs, ascension in ((TRAIN_COMBAT_SPECS, 0), (EVAL_COMBAT_SPECS, 0), (A10_EVAL_COMBAT_SPECS, 10)):
        assert {(spec.character, spec.act, spec.ascension) for spec in specs} == {("IRONCLAD", 0, ascension)}
        encounters = [spec.encounter for spec in specs]
        assert encounters.count("weak") == encounters.count("regular") == len(specs) // 2
    all_seeds = [spec.seed for specs in SPLITS.values() for spec in specs]
    assert len(set(all_seeds)) == len(all_seeds)
    assert_disjoint_splits(TRAIN_COMBAT_SPECS, EVAL_COMBAT_SPECS + A10_EVAL_COMBAT_SPECS)


def test_disjointness_compares_seed_strings_alone():
    leaked = replace(TRAIN_COMBAT_SPECS[5], ascension=10, encounter="regular")
    with pytest.raises(ValueError, match="TRAIN_IC_A0_005"):
        assert_disjoint_splits(TRAIN_COMBAT_SPECS, [*EVAL_COMBAT_SPECS, leaked])


def test_every_split_is_reachable_by_name():
    assert set(SPLITS) == set(get_args(Split))
    assert get_combat_specs("a10_eval") is A10_EVAL_COMBAT_SPECS
    with pytest.raises(ValueError, match="split"):
        get_combat_specs("test")


def _trace(outcome: str, reward: float, end_hp: int, statuses: list[str], tokens: int | None) -> EpisodeTrace:
    decisions = tuple(
        DecisionRecord(
            step_index=index,
            prompt=[],
            raw_text="",
            parsed=ParsedAction(action_id=None, status=status, raw_text="", parsed_value=None, error=None),
            generation=GenerationResult(text="", prompt_tokens=tokens, completion_tokens=tokens, latency_s=0.5),
            legal_action_ids=(0,),
            invalid_recorded=status != "valid",
        )
        for index, status in enumerate(statuses)
    )
    return EpisodeTrace(
        seed=f"S_{outcome}",
        character="IRONCLAD",
        ascension=0,
        act=0,
        encounter="weak",
        victory=outcome == "victory",
        defeat=outcome != "victory",
        truncated=outcome == "truncated",
        invalid_terminated=outcome == "invalid_terminated",
        reward=reward,
        reward_breakdown={},
        turns_taken=4,
        steps=statuses.count("valid"),
        start_hp=80,
        end_hp=end_hp,
        max_hp=80,
        invalid_actions=len(statuses) - statuses.count("valid"),
        parse_errors=statuses.count("parse_error"),
        illegal_action_ids=statuses.count("illegal_action_id"),
        mean_latency_s=0.5,
        total_prompt_tokens=None if tokens is None else tokens * len(statuses),
        total_completion_tokens=None if tokens is None else tokens * len(statuses),
        decisions=decisions,
    )


def test_summary_counts_each_outcome_once_and_clamps_healing():
    traces = [
        _trace("victory", 1.5, 86, ["valid", "valid"], 10),
        _trace("defeat", -3.0, 0, ["valid", "parse_error"], 10),
        _trace("truncated", -2.5, 40, ["valid"], 10),
        _trace("invalid_terminated", -3.5, 70, ["illegal_action_id", "parse_error", "parse_error"], 10),
    ]
    summary = benchmark.summarize_traces(traces)
    counts = [summary[key] for key in ("wins", "losses", "truncations", "invalid_terminations")]
    assert (summary["combats"], counts, summary["win_rate"]) == (4, [1, 1, 1, 1], 0.25)
    assert summary["mean_hp_lost"] == (0 + 80 + 40 + 10) / 4
    assert summary["std_reward"] == statistics.pstdev([1.5, -3.0, -2.5, -3.5])
    assert summary["total_decisions"] == 8
    assert (summary["parse_success_rate"], summary["illegal_action_rate"]) == (1 - 3 / 8, 1 / 8)
    assert (summary["mean_prompt_tokens"], summary["mean_latency_s"]) == (10.0, 0.5)
    assert [row["outcome"] for row in summary["per_seed"]] == ["victory", "defeat", "truncated", "invalid_terminated"]
    assert (
        benchmark.summarize_traces([*traces, _trace("victory", 2.0, 80, ["valid"], None)])["mean_prompt_tokens"]
        is None
    )
    with pytest.raises(ValueError, match="no combat"):
        benchmark.summarize_traces([])


@pytest.fixture(scope="module")
def client():
    with Sts2EngineClient() as engine_client:
        yield engine_client


@pytest.fixture
def env(client):
    with SpireEnv(client=client, max_invalid_actions=3) as spire_env:
        yield spire_env
    assert client.returncode is None


@live_engine
@pytest.mark.parametrize("mode", ["json", "compact"])
def test_live_mock_policy_plays_combats_to_the_end(env, mode):
    policy = LLMActionPolicy(MockPolicyBackend(mode=mode, seed=1), prompt_mode=mode)
    for spec in LIVE_SPECS:
        trace = run_combat_episode(env, policy, **asdict(spec))
        assert trace.victory != trace.defeat and not trace.truncated and not trace.invalid_terminated
        assert (trace.invalid_actions, trace.parse_errors, trace.illegal_action_ids) == (0, 0, 0)
        assert trace.steps == len(trace.decisions) and trace.seed == spec.seed
        assert trace.encounter == spec.encounter
        assert trace.reward == trace.reward_breakdown["total"]
        for index, record in enumerate(trace.decisions):
            assert record.step_index == index and record.parsed.status == "valid"
            assert record.parsed.action_id in record.legal_action_ids
            assert record.prompt[0]["content"] == SYSTEM_PROMPTS[mode]
        json.dumps(trace.to_dict())


@live_engine
def test_live_runner_takes_the_random_policy_as_the_plain_loop_does(env):
    trace = run_combat_episode(env, RandomLegalPolicy(3), seed="EVAL_IC_A0_002", encounter="weak")
    policy, observation, done, actions = RandomLegalPolicy(3), env.reset("EVAL_IC_A0_002"), False, []
    while not done:
        actions.append(policy.select_action(observation, env.legal_actions()))
        observation, reward, done, info = env.step(actions[-1])
    assert [record.parsed.action_id for record in trace.decisions] == actions
    assert (trace.reward, trace.end_hp, trace.turns_taken) == (reward, info["end_hp"], info["turns_taken"])
    assert trace.total_prompt_tokens is None and all(record.prompt == [] for record in trace.decisions)


@live_engine
def test_live_a_combat_finished_from_mid_state_matches_one_played_whole(env):
    whole = run_combat_episode(env, LLMActionPolicy(MockPolicyBackend(seed=4)), **asdict(LIVE_SPECS[1]))
    policy = LLMActionPolicy(MockPolicyBackend(seed=4))
    observation, prefix = env.reset(**asdict(LIVE_SPECS[1])), []
    for step_index in range(3):
        record, (observation, _, done, _) = take_decision(env, policy, observation, step_index=step_index)
        prefix.append(record)
        assert not done
    finished = run_combat_to_end(env, policy, observation, decisions=prefix)
    assert finished == replace(whole, mean_latency_s=finished.mean_latency_s, decisions=finished.decisions)
    assert [record.step_index for record in finished.decisions] == list(range(len(whole.decisions)))
    assert [record.raw_text for record in finished.decisions] == [record.raw_text for record in whole.decisions]
    with pytest.raises(ValueError, match="no legal action"):
        run_combat_to_end(env, policy, env.observation, decisions=finished.decisions)


@live_engine
def test_live_invalid_replies_are_charged_and_never_replaced(env, monkeypatch):
    reasons = []
    charge = env.record_invalid_action
    monkeypatch.setattr(env, "record_invalid_action", lambda reason: reasons.append(reason) or charge(reason))
    monkeypatch.setattr(env, "step", lambda action: pytest.fail(f"a game action {action} was taken"))
    first = env.reset(LIVE_SPECS[0].seed)
    illegal = render_action_reply(len(first["actions"]) + 5)
    backend = MockPolicyBackend(scripted_outputs=["I attack!", illegal, '{"action": "0"}'])
    trace = run_combat_episode(env, LLMActionPolicy(backend), seed=LIVE_SPECS[0].seed)
    assert trace.invalid_terminated and trace.defeat and not trace.victory
    assert (trace.steps, trace.invalid_actions, trace.parse_errors, trace.illegal_action_ids) == (0, 3, 2, 1)
    assert [record.parsed.status for record in trace.decisions] == reasons
    assert reasons == ["parse_error", "illegal_action_id", "parse_error"]
    assert all(record.invalid_recorded and record.parsed.action_id is None for record in trace.decisions)
    assert env.observation == first and trace.end_hp == trace.start_hp
    breakdown = trace.reward_breakdown
    assert breakdown["invalid_action_penalty"] == 0.5 * 3
    # Ended by invalid replies, the combat is charged every HP it started with, as a truncation is.
    assert trace.reward == pytest.approx(-2.0 - trace.start_hp / trace.max_hp - 1.5, abs=1e-12)


@live_engine
def test_live_an_invalid_reply_costs_its_penalty_and_the_combat_goes_on(env):
    backend = MockPolicyBackend(mode="compact", seed=1, scripted_outputs=["end turn"])
    trace = run_combat_episode(env, LLMActionPolicy(backend, prompt_mode="compact"), seed=LIVE_SPECS[0].seed)
    assert not trace.invalid_terminated and trace.victory != trace.defeat
    assert (trace.invalid_actions, trace.parse_errors) == (1, 1)
    assert trace.steps == len(trace.decisions) - 1
    assert trace.reward_breakdown["invalid_action_penalty"] == 0.5


@live_engine
@pytest.mark.parametrize("policy", ["random", "mock"])
def test_live_benchmark_runs_end_to_end(tmp_path, policy):
    out, trajectories = tmp_path / "summary.json", tmp_path / "traces.jsonl"
    argv = ["--policy", policy, "--split", "eval", "--num-seeds", "4", "--seed", "2"]
    assert benchmark.main([*argv, "--out", str(out), "--trajectories-out", str(trajectories)]) == 0
    summary = json.loads(out.read_text())
    assert set(summary) == SUMMARY_KEYS | {"config"} and summary["config"]["policy"] == policy
    assert summary["combats"] == 4
    assert summary["wins"] + summary["losses"] + summary["truncations"] + summary["invalid_terminations"] == 4
    assert summary["win_rate"] == summary["wins"] / 4
    assert summary["parse_success_rate"] == 1.0 and summary["illegal_action_rate"] == 0.0
    assert [row["seed"] for row in summary["per_seed"]] == [spec.seed for spec in LIVE_SPECS]
    lines = [json.loads(line) for line in trajectories.read_text().splitlines()]
    assert [line["seed"] for line in lines] == [spec.seed for spec in LIVE_SPECS]
    assert summary["total_decisions"] == sum(len(line["decisions"]) for line in lines)
    assert summary["mean_reward"] == pytest.approx(sum(line["reward"] for line in lines) / 4)


@live_engine
def test_live_benchmark_counts_invalid_replies(env, tmp_path):
    policy = LLMActionPolicy(MockPolicyBackend(seed=0, parse_error_rate=0.2, illegal_id_rate=0.1))
    trajectories = tmp_path / "traces.jsonl"
    summary = benchmark.evaluate_policy(env, policy, LIVE_SPECS, trajectories_out=trajectories)
    statuses = [
        decision["parsed"]["status"]
        for line in trajectories.read_text().splitlines()
        for decision in json.loads(line)["decisions"]
    ]
    assert statuses.count("parse_error") > 0 and statuses.count("illegal_action_id") > 0
    assert summary["parse_success_rate"] == 1.0 - statuses.count("parse_error") / len(statuses)
    assert summary["illegal_action_rate"] == statuses.count("illegal_action_id") / len(statuses)
    with pytest.raises(ValueError, match="no combat spec"):
        benchmark.evaluate_policy(env, policy, [])
