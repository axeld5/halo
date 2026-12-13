"""Harmony action prefixes and reusable numeric continuations."""

import hashlib

import pytest

from spire_halo.policies import hf_chat
from spire_halo.training.distill_targets import build_ce_targets, build_kl_targets

_USER = [{"role": "user", "content": "menu"}]
_START = "menu<|start|>assistant"
_FINAL = _START + "<|channel|>final<|message|>"


class HarmonyFixture:
    chat_template = "harmony fixture"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt=False, **kwargs):
        return _START if add_generation_prompt else _FINAL + messages[-1]["content"] + "<|return|>"

    def get_added_vocab(self):
        return {"<|message|>": 200008}

    def __call__(self, texts, **kwargs):
        def encode(text):
            self.calls.append(text)
            prefix, marker, suffix = text.partition("<|message|>")
            return [*prefix.encode(), *([200008] if marker else []), *suffix.encode()]

        return {"input_ids": encode(texts) if isinstance(texts, str) else [encode(text) for text in texts]}


@pytest.fixture
def tokenizer(monkeypatch):
    tk = HarmonyFixture()
    monkeypatch.setattr(hf_chat, "_GPT_OSS_TEMPLATE_SHA", hashlib.sha256(tk.chat_template.encode()).hexdigest())
    return tk


def test_harmony_action_boundary_and_targets(tokenizer):
    prompt = hf_chat.encode_prompt(tokenizer, _USER, action_reply=True)
    assert prompt.text == _FINAL
    assert hf_chat.encode_prompt(tokenizer, _USER).text == _START
    assert hf_chat.encode_prompt(tokenizer, _USER, {"chat_template": "other"}, action_reply=True).text == _START
    actions = [[{"role": "assistant", "content": text}] for text in ("0", "1", "12")]
    row = {"prompt": _USER, "completions": actions[:2], "rewards": [0.2, 0.8]}
    wide = dict(row, completions=actions[1:])
    targets = build_kl_targets([row, wide], tokenizer, max_prompt_length=128)
    assert (targets.single_token_rows, targets.fallback_rows) == (1, 1)
    assert targets.examples[0].action_token_ids == tuple(b"01")
    ce = build_ce_targets([{"messages": _USER + actions[1]}], tokenizer, max_prompt_length=128)
    assert ce.examples[0].prompt_ids == targets.examples[0].prompt_ids == prompt.input_ids
    assert ce.examples[0].reply_ids == targets.examples[0].reply_ids == tuple(b"1<|return|>")


def test_harmony_cache_matches_full_encoding_and_is_tokenizer_local(tokenizer):
    prompt = hf_chat.encode_prompt(tokenizer, _USER, action_reply=True)
    texts = ["0", "1", "12"]
    expected = [[hf_chat.find_continuation_ids(tokenizer, prompt, text) for text in texts]]
    for tk in (tokenizer, HarmonyFixture()):
        tk.calls.clear()
        for _ in range(2):
            assert hf_chat.resolve_continuation_ids(tk, [prompt], [texts]) == expected
        assert len(tk.calls) == 4
    tokenizer.chat_template = "other"
    tokenizer.calls.clear()
    for _ in range(2):
        assert hf_chat.resolve_continuation_ids(tokenizer, [prompt], [texts]) == expected
    assert len(tokenizer.calls) == 8


def test_unhashable_tokenizer_keeps_per_batch_encoding(tokenizer):
    class UnhashableFixture(HarmonyFixture):
        __hash__ = None

    prompt = hf_chat.encode_prompt(tokenizer, _USER, action_reply=True)
    tk = UnhashableFixture()
    for _ in range(2):
        assert hf_chat.resolve_continuation_ids(tk, [prompt], [["12"]]) == [[[49, 50]]]
    assert len(tk.calls) == 4


@pytest.mark.parametrize(
    ("model_type", "quant_method", "dequantize"),
    [("gpt_oss", "mxfp4", True), ("gpt_oss", None, False), ("gpt_oss", "other", False), ("other", "mxfp4", False)],
)
def test_gpt_oss_packed_experts_load_dequantized(monkeypatch, model_type, quant_method, dequantize):
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    config = transformers.PretrainedConfig()
    config.model_type = model_type
    if quant_method:
        config.quantization_config = {"quant_method": quant_method}
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda name: transformers.PreTrainedTokenizerBase()
    )
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda name: config)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda name, **kwargs: kwargs)
    _, options = hf_chat.load_hf_chat_model("snapshot", torch_dtype="bfloat16", device_map="cpu")
    assert options["torch_dtype"] == torch.bfloat16
    if dequantize:
        assert isinstance(options["quantization_config"], transformers.Mxfp4Config)
        assert options["quantization_config"].dequantize is True
    else:
        assert "quantization_config" not in options
