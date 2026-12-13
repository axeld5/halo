"""Constrained generation must begin where a supervised answer starts."""

import hashlib

import pytest

from spire_halo.policies import hf_chat


class TemplateFixture:
    chat_template = "fixture"

    def __init__(self, suffix):
        self.suffix = suffix

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        return messages[-1]["content"] + self.suffix

    def __call__(self, texts, **kwargs):
        return {"input_ids": [list(text.encode()) for text in texts]}


@pytest.mark.parametrize("suffix", ["", "<|message_model|><|content_text|>"])
def test_inkling_action_prefix_once(monkeypatch, suffix):
    tk = TemplateFixture(suffix)
    monkeypatch.setattr(hf_chat, "_INKLING_TEMPLATE_SHA", hashlib.sha256(tk.chat_template.encode()).hexdigest())
    user = [{"role": "user", "content": "menu"}]
    expected = "menu<|message_model|><|content_text|>"
    result = hf_chat.encode_prompt(tk, user)
    assert result.text == expected
    assert result.input_ids == tuple(expected.encode())


def test_other_templates_and_assistant_turn_unchanged(monkeypatch):
    tk = TemplateFixture("")
    user = [{"role": "user", "content": "menu"}]
    assert hf_chat.encode_prompt(tk, user).text == "menu"
    monkeypatch.setattr(hf_chat, "_INKLING_TEMPLATE_SHA", hashlib.sha256(tk.chat_template.encode()).hexdigest())
    assert hf_chat.encode_prompt(tk, user, {"chat_template": "custom"}).text == "menu"
    assert hf_chat.encode_prompt(tk, [{"role": "assistant", "content": "1"}]).text == "1"
