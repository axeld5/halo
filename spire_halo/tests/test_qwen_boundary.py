"""Qwen3 compact actions start after the template's empty thinking block."""

import hashlib

from spire_halo.policies import hf_chat
from spire_halo.tests.test_hf_backend import _CharTokenizer
from spire_halo.training.distill_targets import build_kl_targets


class _QwenTemplate(_CharTokenizer):
    chat_template = "qwen fixture"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt=False, enable_thinking=True, **kwargs):
        text = messages[0]["content"] + "<assistant>"
        if not add_generation_prompt or not enable_thinking:
            text += "<think>\n\n</think>\n\n"
        return text if add_generation_prompt else text + messages[-1]["content"] + "<end>"


def test_qwen_template_aligns_soft_targets_and_constrained_generation(monkeypatch):
    tokenizer = _QwenTemplate()
    messages = [{"role": "user", "content": "menu"}]
    original = hf_chat.encode_prompt(tokenizer, messages)
    digest = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    monkeypatch.setattr(hf_chat, "_QWEN3_TEMPLATE_SHA", digest)
    assert hf_chat.encode_prompt(tokenizer, messages) == original
    prompt = hf_chat.encode_prompts(tokenizer, [messages], action_reply=True)[0]
    assert prompt.text == original.text + "<think>\n\n</think>\n\n"
    assert hf_chat.encode_prompts(tokenizer, [messages], {"enable_thinking": True}, action_reply=True) == [original]
    assert hf_chat.encode_prompts(tokenizer, [messages], {"chat_template": "other"}, action_reply=True) == [original]
    row = {
        "prompt": messages,
        "completions": [[{"role": "assistant", "content": token}] for token in ("0", "1")],
        "rewards": [0.2, 0.8],
    }
    targets = build_kl_targets([row], tokenizer, max_prompt_length=128)
    assert targets.single_token_rows == 1
    assert targets.examples[0].prompt_ids == prompt.input_ids
