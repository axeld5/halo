"""Tests for `HFPolicyBackend.generate_batch` on a tiny random Llama: left padding, per-row masks, EOS trimming, the
one-forward path for single-token replies, and the prompt encoding and reply tokenization behind them."""

import math
import warnings
from types import SimpleNamespace

import pytest

from spire_halo.env.prompts import render_observation_prompt
from spire_halo.policies.batch_decoding import find_single_token_replies
from spire_halo.policies.hf_backend import HFPolicyBackend
from spire_halo.policies.hf_chat import (
    encode_prompt,
    encode_prompts,
    find_continuation_ids,
    resolve_continuation_ids,
)
from spire_halo.policies.parsing import parse_action

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

EOS = 1
VOCAB = 128


class _CharTokenizer:
    """One token per ASCII character, so a reply never merges into its prompt; EOS is id 1 and there is no pad."""

    pad_token = pad_token_id = None
    eos_token_id = EOS

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs) -> str:
        return "".join(f"<{message['role']}>{message['content']}" for message in messages) + "<assistant>"

    def __call__(self, text: str | list[str], *, add_special_tokens: bool) -> dict[str, list]:
        if isinstance(text, list):
            return {"input_ids": [self._encode(item, add_special_tokens) for item in text]}
        return {"input_ids": self._encode(text, add_special_tokens)}

    def _encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return [ord(char) % VOCAB for char in text]

    def decode(self, token_ids, *, skip_special_tokens: bool) -> str:
        return "".join(chr(token) for token in token_ids if not (skip_special_tokens and token == EOS))


def _backend(**kwargs) -> HFPolicyBackend:
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=4096,
        eos_token_id=EOS,
    )
    backend = HFPolicyBackend("tiny-random-llama", torch_dtype="float32", **kwargs)
    backend._model = transformers.LlamaForCausalLM(config).eval()
    backend._model.generation_config.eos_token_id = EOS
    backend._tokenizer = _CharTokenizer()
    return backend


def _prompts(legal_sets, padding):
    observations = [
        {
            "character": "IRONCLAD",
            "decision": "Combat",
            "over": False,
            "won": False,
            "in_combat": False,
            "hp": 80,
            "max_hp": 80,
            "gold": 99,
            "actions": [{"id": index, "action": "Play " + "a long card " * pad} for index in ids],
        }
        for ids, pad in zip(legal_sets, padding, strict=True)
    ]
    return [render_observation_prompt(observation, mode="compact") for observation in observations]


@pytest.mark.parametrize("mode", ["compact", "json"])
def test_constrained_batch_matches_one_prompt_at_a_time_with_each_rows_own_legal_ids(mode):
    backend = _backend(constrain_legal_actions=True, mode=mode)
    legal_sets = [[0, 1, 2], list(range(12)), [3, 7], [5, 10, 11, 13]]
    prompts = _prompts(legal_sets, (0, 9, 3, 15))
    batched = backend.generate_batch(prompts, legal_action_ids_batch=legal_sets)
    single = [backend.generate(prompt, legal_action_ids=ids) for prompt, ids in zip(prompts, legal_sets, strict=True)]
    assert len({result.prompt_tokens for result in batched}) == 4
    for ids, row, alone in zip(legal_sets, batched, single, strict=True):
        assert parse_action(row.text, ids, mode=mode).status == "valid"
        assert (row.token_ids, row.prompt_tokens, row.text) == (alone.token_ids, alone.prompt_tokens, alone.text)
        assert row.token_ids[-1] == EOS and row.completion_tokens == len(row.token_ids) == len(row.logprobs)
        assert row.logprobs == pytest.approx(alone.logprobs, abs=1e-4)
    with pytest.raises(ValueError, match="one per prompt"):
        backend.generate_batch(prompts, legal_action_ids_batch=legal_sets[:1])


def test_free_batch_matches_one_prompt_at_a_time():
    backend = _backend()
    prompts = [[{"role": "user", "content": "x" * length}] for length in (3, 40, 17)]
    batched = backend.generate_batch(prompts, max_new_tokens=12)
    for prompt, row in zip(prompts, batched, strict=True):
        alone = backend.generate(prompt, max_new_tokens=12)
        assert row.token_ids == alone.token_ids and row.logprobs == pytest.approx(alone.logprobs, abs=1e-4)
        assert row.completion_tokens == len(row.token_ids) <= 12
    assert backend.generate_batch([]) == []


def _spy_generate(backend: HFPolicyBackend) -> list[dict]:
    """Record every `model.generate` call's keyword arguments, then run it."""
    calls, generate = [], backend._model.generate

    def spy(**kwargs):
        calls.append(kwargs)
        return generate(**kwargs)

    backend._model.generate = spy
    return calls


def test_eos_comes_from_the_model_config_when_tokenizer_and_generation_config_name_none():
    backend = _backend(constrain_legal_actions=True, mode="compact")
    backend._tokenizer.eos_token_id = None
    backend._model.generation_config.eos_token_id = None
    assert backend._model.config.eos_token_id == EOS
    calls = _spy_generate(backend)
    for legal in ([0, 1, 12], [0, 1, 2]):
        [row] = backend.generate_batch(_prompts([legal], (0,)), legal_action_ids_batch=[legal])
        assert row.token_ids[-1] == EOS
    assert len(calls) == 1 and calls[0]["generation_config"].eos_token_id == [EOS]
    # A pad only the generation config lists ends no reply; one the model config declares still does.
    backend._tokenizer.pad_token_id = 5
    backend._model.generation_config.eos_token_id = [EOS, 5, 7]
    assert backend._eos_token_ids() == {EOS, 7}


def test_sampling_turns_off_the_checkpoints_top_k_and_greedy_names_only_neutral_sampling_values():
    backend = _backend()
    backend._model.generation_config.top_k = 64
    calls = _spy_generate(backend)
    prompt = [{"role": "user", "content": "xyz"}]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        backend.generate(prompt, max_new_tokens=4, temperature=1.0, top_p=0.9)
        backend.generate(prompt, max_new_tokens=4)
    sampled, greedy = (call["generation_config"] for call in calls)
    assert (sampled.top_k, sampled.top_p, sampled.do_sample, sampled.max_new_tokens) == (0, 0.9, True, 4)
    assert (greedy.do_sample, greedy.temperature, greedy.top_p, greedy.min_p) == (False, 1.0, 1.0, None)
    with pytest.raises(ValueError, match="max_new_tokens"):
        backend.generate(prompt, max_new_tokens=0)
    assert len(calls) == 2


def test_no_option_of_the_checkpoints_generation_config_reaches_the_decode():
    prompt = [{"role": "user", "content": "abcabcabc"}]
    replies = []
    for tainted in (False, True):
        backend = _backend()
        if tainted:
            for name, value in {"repetition_penalty": 1.3, "min_p": 0.2, "no_repeat_ngram_size": 2}.items():
                setattr(backend._model.generation_config, name, value)
        calls = _spy_generate(backend)
        torch.manual_seed(3)
        replies.append([backend.generate(prompt, max_new_tokens=8, temperature=t) for t in (1.0, 0.0)])
        assert [call["generation_config"].repetition_penalty for call in calls] == [1.0, 1.0]
    for clean, tainted in zip(*replies, strict=True):
        assert clean.token_ids == tainted.token_ids and clean.logprobs == pytest.approx(tainted.logprobs, abs=1e-6)


class _BosCharTokenizer(_CharTokenizer):
    """`_CharTokenizer` whose encoder prepends BOS (id 2), as Llama's post-processor does; it records every call."""

    bos_token_id = 2

    def __init__(self) -> None:
        self.calls: list[tuple[str | list[str], bool]] = []

    def __call__(self, text: str | list[str], *, add_special_tokens: bool) -> dict[str, list]:
        self.calls.append((text, add_special_tokens))
        return super().__call__(text, add_special_tokens=add_special_tokens)

    def _encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return [self.bos_token_id] * add_special_tokens + super()._encode(text, add_special_tokens)


@pytest.mark.parametrize("template_bos", ["", "\x02"])
def test_a_prompt_gets_the_bos_the_tokenizer_emits_exactly_once(template_bos):
    backend = _backend(constrain_legal_actions=True, mode="compact")
    backend._tokenizer = _BosCharTokenizer()
    render = backend._tokenizer.apply_chat_template
    backend._tokenizer.apply_chat_template = lambda *args, **kwargs: template_bos + render(*args, **kwargs)
    calls = _spy_generate(backend)
    prompt = _prompts([[0, 10]], (0,))[0]
    [row] = backend.generate_batch([prompt], legal_action_ids_batch=[[0, 10]])
    rendered = backend._tokenizer(render(prompt, tokenize=False, add_generation_prompt=True), add_special_tokens=False)
    assert calls[0]["input_ids"][0].tolist() == [2, *rendered["input_ids"]]
    assert row.prompt_tokens == len(rendered["input_ids"]) + 1 and parse_action(row.text, [0, 10], mode="compact")


def test_unload_collects_the_model_before_emptying_the_cuda_cache(monkeypatch):
    collected = []
    monkeypatch.setattr("spire_halo.policies.hf_backend.gc.collect", lambda: collected.append(True))
    backend = _backend()
    backend.unload()
    assert collected == [True] and (backend._model, backend._tokenizer) == (None, None)
    backend.unload()
    assert collected == [True]


def test_the_seed_is_applied_at_the_first_load_only(monkeypatch):
    tiny = _backend()
    seeds = []
    monkeypatch.setattr(torch, "manual_seed", seeds.append)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name: _CharTokenizer())
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda name: tiny._model.config)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda name, **kwargs: tiny._model)
    backend = HFPolicyBackend("tiny-random-llama", torch_dtype="float32", seed=7)
    for _ in range(3):
        backend.load()
        assert backend._model is tiny._model
        backend.unload()
    assert seeds == [7]


def _no_single_token_path(monkeypatch) -> None:
    monkeypatch.setattr("spire_halo.policies.hf_backend.find_single_token_replies", lambda replies_batch: None)


def test_single_token_replies_take_one_forward_that_agrees_with_generate(monkeypatch):
    backend = _backend(constrain_legal_actions=True, mode="compact")
    legal_sets = [[0, 1, 2], [3, 7], list(range(10)), [9, 5]]
    prompts = _prompts(legal_sets, (0, 9, 3, 15))
    calls = _spy_generate(backend)
    fast = backend.generate_batch(prompts, legal_action_ids_batch=legal_sets)
    assert calls == []
    _no_single_token_path(monkeypatch)
    slow = backend.generate_batch(prompts, legal_action_ids_batch=legal_sets)
    assert len(calls) == 1 and len({row.prompt_tokens for row in fast}) == 4
    for ids, prompt, row, generated in zip(legal_sets, prompts, fast, slow, strict=True):
        assert (row.token_ids, row.text, row.prompt_tokens, row.completion_tokens) == (
            generated.token_ids,
            generated.text,
            generated.prompt_tokens,
            generated.completion_tokens,
        )
        assert row.logprobs == pytest.approx(generated.logprobs, abs=1e-4) and generated.action_logprobs is None
        assert sorted(row.action_logprobs) == sorted(ids)
        assert sum(math.exp(value) for value in row.action_logprobs.values()) == pytest.approx(1.0)
        chosen = parse_action(row.text, ids, mode="compact").action_id
        assert chosen == max(row.action_logprobs, key=row.action_logprobs.get)
        assert row.logprobs[0] == pytest.approx(row.action_logprobs[chosen], abs=1e-5)
        # The unpadded prompt's last-position logits over the whole vocabulary, renormalized over the legal replies.
        input_ids = torch.tensor([encode_prompt(backend._tokenizer, prompt).input_ids])
        with torch.inference_mode():
            logits = backend._model(input_ids=input_ids).logits[0, -1]
        legal = logits[[ord(str(action)) for action in ids]].log_softmax(-1).tolist()
        assert [row.action_logprobs[action] for action in ids] == pytest.approx(legal, abs=1e-4)


def test_tied_logits_pick_the_lowest_token_id_as_generate_does(monkeypatch):
    backend = _backend(constrain_legal_actions=True, mode="compact")
    with torch.no_grad():
        backend._model.lm_head.weight.zero_()
    prompts, legal = _prompts([[7, 3, 5]], (2,)), [[7, 3, 5]]
    [fast] = backend.generate_batch(prompts, legal_action_ids_batch=legal)
    _no_single_token_path(monkeypatch)
    [generated] = backend.generate_batch(prompts, legal_action_ids_batch=legal)
    assert fast.text == generated.text == "3"
    assert fast.action_logprobs == pytest.approx(dict.fromkeys((7, 3, 5), -math.log(3)))


def test_a_row_with_a_multi_token_reply_sends_the_whole_batch_through_generate():
    backend = _backend(constrain_legal_actions=True, mode="compact")
    legal_sets = [[0, 1], [2, 12]]
    calls = _spy_generate(backend)
    results = backend.generate_batch(_prompts(legal_sets, (0, 4)), legal_action_ids_batch=legal_sets)
    assert len(calls) == 1 and [row.action_logprobs for row in results] == [None, None]
    assert all(
        parse_action(row.text, ids, mode="compact").status == "valid"
        for row, ids in zip(results, legal_sets, strict=False)
    )


def test_find_single_token_replies_needs_one_distinct_token_per_reply():
    assert find_single_token_replies([[[5], [6]], [[7]]]) == [(5, 6), (7,)]
    assert find_single_token_replies([[[5], [6, 1]]]) is None
    assert find_single_token_replies([[[5], [5]]]) is None


def test_sampled_single_token_replies_are_seeded_legal_and_top_p_filtered():
    backend = _backend(constrain_legal_actions=True, mode="compact")
    legal_sets = [list(range(10)), [2, 4, 6, 8], [1, 3], list(range(10))]
    prompts = _prompts(legal_sets, (0, 9, 3, 15))
    calls = _spy_generate(backend)

    def draw(seed: int, **options) -> list:
        torch.manual_seed(seed)
        return backend.generate_batch(prompts, legal_action_ids_batch=legal_sets, **options)

    rounds = [draw(seed, temperature=2.0) for seed in range(8)]
    assert [row.token_ids for row in draw(5, temperature=2.0)] == [row.token_ids for row in rounds[5]]
    picks = [
        [parse_action(row.text, ids, mode="compact") for row, ids in zip(rows, legal_sets, strict=False)]
        for rows in rounds
    ]
    assert all(parsed.status == "valid" for row in picks for parsed in row)
    assert len({parsed.action_id for row in picks for parsed in row[:1]}) > 1
    for row, ids in zip(rounds[0], legal_sets, strict=True):
        tempered = torch.tensor([row.action_logprobs[action] for action in ids]) / 2.0
        slot = ids.index(parse_action(row.text, ids, mode="compact").action_id)
        assert row.logprobs == pytest.approx((tempered.log_softmax(-1)[slot].item(), 0.0), abs=1e-5)
    greedy = draw(0, temperature=0.0)
    for seed in range(4):
        narrow = draw(seed, temperature=2.0, top_p=1e-6)
        assert [row.token_ids for row in narrow] == [row.token_ids for row in greedy]
        assert all(row.logprobs == (0.0, 0.0) for row in narrow)
    assert calls == []


def test_each_reply_carries_its_share_of_the_batch_time(monkeypatch):
    backend = _backend(constrain_legal_actions=True, mode="compact")
    clock = iter([0.0, 8.0])
    monkeypatch.setattr("spire_halo.policies.hf_backend.time", SimpleNamespace(perf_counter=lambda: next(clock)))
    legal_sets = [[0, 1]] * 4
    results = backend.generate_batch(_prompts(legal_sets, (0, 1, 2, 3)), legal_action_ids_batch=legal_sets)
    assert [row.latency_s for row in results] == [2.0] * 4


def test_the_bos_probe_runs_once_per_tokenizer_and_a_batch_tokenizes_in_one_call():
    tokenizer = _BosCharTokenizer()
    messages_batch = [[{"role": "user", "content": "x" * length}] for length in (1, 4, 9)]
    batch = encode_prompts(tokenizer, messages_batch)
    texts = [prompt.text for prompt in batch]
    assert tokenizer.calls == [("", True), (texts, False)]
    singles = [encode_prompt(tokenizer, messages) for messages in messages_batch * 3]
    assert singles == batch * 3 and all(prompt.input_ids == (2, *prompt.rendered_ids) for prompt in batch)
    assert [call for call in tokenizer.calls if call == ("", True)] == [("", True)]
    other = _BosCharTokenizer()
    encode_prompt(other, messages_batch[0])
    assert other.calls[0] == ("", True) and encode_prompts(tokenizer, []) == []


class _RecordingTokenizer:
    """A tokenizer that records each text it encodes and forwards everything else."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer, self.texts = tokenizer, []

    def __call__(self, text, **kwargs):
        self.texts.append(text)
        return self.tokenizer(text, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self.tokenizer, name)


def _bpe_chat_tokenizer():
    """A real BPE tokenizer with turn markers as added tokens, whose only merge joins a newline and a `0`."""
    tokenizers = pytest.importorskip("tokenizers")
    specials = ["<|user|>", "<|assistant|>", "<|end|>"]
    vocab = {token: index for index, token in enumerate([*specials, *map(chr, range(32, 127)), "\n", "\n0"])}
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(vocab, [("\n", "0")]))
    backend.add_special_tokens(specials)
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|end|>")
    tokenizer.chat_template = (
        "{% for message in messages %}<|user|>{{ message['content'] }}<|end|>{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{{ suffix }}{% endif %}"
    )
    return tokenizer


@pytest.mark.parametrize("suffix", ["", "\n"])
def test_continuations_tokenize_only_the_tail_from_the_last_added_token_and_stay_exact(suffix):
    tokenizer = _RecordingTokenizer(_bpe_chat_tokenizer())
    messages_batch = [[{"role": "user", "content": "hp 10\n" * count}] for count in (1, 5, 9)]
    prompts = encode_prompts(tokenizer, messages_batch, {"suffix": suffix})
    texts_batch = [["0", "1", "12"]] * 3
    tokenizer.texts.clear()
    resolved = resolve_continuation_ids(tokenizer, prompts, texts_batch)
    tail = "<|assistant|>" + suffix
    assert tokenizer.texts == [tail, tail + "0", tail + "1", tail + "12"]
    exact = [
        [find_continuation_ids(tokenizer, p, text) for text in texts]
        for p, texts in zip(prompts, texts_batch, strict=False)
    ]
    assert resolved == exact and (resolved[0][0] is None) == (suffix == "\n")
    assert [len(ids) for ids in resolved[0][1:]] == [1, 2]


def test_continuations_without_an_added_token_tokenize_the_whole_prompt():
    tokenizer = _CharTokenizer()
    prompts = encode_prompts(tokenizer, [[{"role": "user", "content": "abc"}]])
    resolved = resolve_continuation_ids(tokenizer, prompts, [["0", "12"]])
    assert resolved == [[find_continuation_ids(tokenizer, prompts[0], text) for text in ("0", "12")]]


def test_score_mixed_batches_restores_order_and_singleton_scores():
    backend = _backend(constrain_legal_actions=True, mode="compact", score_mixed_batches=True)
    legal = [[1, 10, 11], [4], [3, 5, 6], [0, 20], [7, 2]]
    prompts = _prompts(legal, (0, 3, 1, 4, 2))
    calls = _spy_generate(backend)
    results = backend.generate_batch(prompts, legal_action_ids_batch=legal)
    assert len(calls) == 1 and calls[0]["input_ids"].shape[0] == 5
    assert [r.action_logprobs is not None for r in results] == [False, True, True, False, True]
    for ids, prompt, row in zip(legal, prompts, results, strict=True):
        alone = backend.generate(prompt, legal_action_ids=ids)
        assert (row.token_ids, row.text, row.prompt_tokens) == (alone.token_ids, alone.text, alone.prompt_tokens)
        assert row.logprobs == pytest.approx(alone.logprobs, abs=1e-4)
        if alone.action_logprobs is not None:
            assert row.action_logprobs == pytest.approx(alone.action_logprobs, abs=1e-4)
            assert set(row.action_logprobs) == set(ids)


def test_score_mixed_batches_preserves_sampling_batch_and_draws():
    backend = _backend(constrain_legal_actions=True, mode="compact")
    legal = [[0, 1], [1, 10], [4, 5]]
    prompts = _prompts(legal, (1, 0, 3))
    options = {"legal_action_ids_batch": legal, "temperature": 0.75, "top_p": 0.95}
    state = torch.get_rng_state()
    original = backend.generate_batch(prompts, **options)
    after = torch.get_rng_state()
    torch.set_rng_state(state)
    backend.score_mixed_batches = True
    calls = _spy_generate(backend)
    enabled = backend.generate_batch(prompts, **options)
    assert len(calls) == 1 and calls[0]["input_ids"].shape[0] == 3
    assert torch.equal(after, torch.get_rng_state())
    assert [row.token_ids for row in enabled] == [row.token_ids for row in original]
    assert all(row.action_logprobs is None for row in enabled)


def test_score_mixed_batches_requires_constrained_actions():
    with pytest.raises(ValueError, match="requires constrain_legal_actions"):
        HFPolicyBackend("unused", score_mixed_batches=True)
