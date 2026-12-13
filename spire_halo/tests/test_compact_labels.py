"""Compact token labels must never alter engine indexing."""

import json
from types import SimpleNamespace

import pytest

from spire_halo.env.prompts import RUN_SYSTEM_PROMPTS
from spire_halo.policies import compact_labels as codec
from spire_halo.policies.backends import GenerationResult
from spire_halo.policies.hf_backend import HFPolicyBackend
from spire_halo.scripts.label_rows import convert
from spire_halo.scripts.stage_modal_dataset import prompt_digest


def pair(n):
    ids = list(range(n))
    prompt = [
        {"role": "system", "content": RUN_SYSTEM_PROMPTS["compact"]},
        {
            "role": "user",
            "content": "IRONCLAD Combat\nactions:\n" + "\n".join(f"{i} Use Fire Potion on Enemy [{i}]" for i in ids),
        },
    ]
    best = n - 2
    metadata = {"id": "s:1", "legal_action_ids": ids, "best_action_id": best}
    completions = [[{"role": "assistant", "content": str(i)}] for i in ids]
    return (
        {
            "prompt": prompt,
            "id": "s:1",
            "metadata": metadata,
            "rewards": [0] * best + [0.5, 0.5],
            "completions": completions,
        },
        {"messages": prompt + completions[best], "metadata": metadata},
    )


@pytest.mark.parametrize(
    "n,last", [(9, "8"), (10, "9"), (11, "A"), (12, "B"), (35, "Y"), (36, "Z"), (37, "36"), (194, "193")]
)
def test_pair(n, last):
    kl, sft = pair(n)
    soft, hard = codec.training_pair_v1(kl, sft)
    ids = kl["metadata"]["legal_action_ids"]
    assert soft["rewards"] == kl["rewards"]
    assert soft["completions"][-1][0]["content"] == last
    assert hard["messages"] == soft["prompt"] + soft["completions"][n - 2]
    for i, comp in enumerate(soft["completions"]):
        name = comp[0]["content"]
        assert codec.decode_label(" " + name + "\n", ids) == i
        assert f"\n{name} Use Fire Potion on Enemy [{i}]" in soft["prompt"][-1]["content"]
    if 11 <= n <= 36:
        with pytest.raises(ValueError):
            codec.prompt_v1(soft["prompt"], ids)
    else:
        assert (soft, hard) == (kl, sft)
    assert (kl, sft) == pair(n)


@pytest.mark.parametrize("value", ["10", "a", "00", "A.", "＋1", "Z", "A B", "-1", ""])
def test_invalid(value):
    with pytest.raises(ValueError):
        codec.decode_label(value, range(11))


@pytest.mark.parametrize("ids", [[], [1], [0, 2], [0, 0], [False, 1]])
def test_bad_ids(ids):
    with pytest.raises(ValueError):
        codec.labels(ids)


def test_alignment():
    kl, sft = pair(12)
    kl["completions"].reverse()
    with pytest.raises(ValueError):
        codec.training_pair_v1(kl, sft)
    with pytest.raises(ValueError):
        codec.prompt_v1(kl["prompt"], range(11))


def test_backend(monkeypatch):
    def generate(self, prompts, **kwargs):
        assert kwargs["legal_action_ids_batch"] == [range(12), range(37)]
        assert "A Use Fire Potion on Enemy [10]" in prompts[0][-1]["content"]
        assert "10 Use Fire Potion on Enemy [10]" in prompts[1][-1]["content"]
        return [GenerationResult(text="A", action_logprobs={10: -0.1}), GenerationResult(text="35")]

    monkeypatch.setattr(HFPolicyBackend, "generate_batch", generate)
    backend = codec.CompactLabelBackend("fake", mode="compact", constrain_legal_actions=True)
    results = backend.generate_batch(
        [pair(n)[0]["prompt"] for n in (12, 37)], legal_action_ids_batch=[range(12), range(37)]
    )
    assert [r.text for r in results] == ["10", "35"]
    assert results[0].action_logprobs == {10: -0.1}


@pytest.mark.parametrize("bad", [None, [], [1], [4, 5], [99]])
def test_bad_tokenizer(monkeypatch, bad):
    monkeypatch.setattr(codec, "resolve_continuation_ids", lambda *args: [[[1], bad]])
    backend = codec.CompactLabelBackend("fake", mode="compact", constrain_legal_actions=True)
    with pytest.raises(ValueError):
        backend._legal_reply_ids([None], [range(2)], {99})


@pytest.mark.parametrize("width", [2, 10, 11, 12, 36, 37, 194])
def test_archive_reversible_and_same_leakage_key(width):
    kl, sft = pair(width)
    for row in [kl, sft, {k: v for k, v in kl.items() if k != "metadata"}]:
        converted = codec.training_row_v1(row)
        assert codec.training_row_v1(converted, reverse=True) == row
        assert prompt_digest(row) == prompt_digest(converted)


def test_archive_cli_atomic_reversible(tmp_path):
    source, labeled, restored = (tmp_path / name for name in ("old", "new", "restored"))
    good = json.dumps(pair(12)[0]) + "\n"
    source.write_text(good + "{}\n")
    with pytest.raises(ValueError, match="row 2"):
        convert(source, labeled)
    assert not labeled.exists()
    source.write_text(good)
    convert(source, labeled)
    with pytest.raises(FileExistsError):
        convert(source, labeled)
    convert(labeled, restored, reverse=True)
    assert json.loads(restored.read_text()) == json.loads(good)


def test_reject_relabel_and_wrong_teacher_ids():
    row = pair(12)[0]
    with pytest.raises(ValueError):
        codec.training_row_v1(codec.training_row_v1(row))
    row["metadata"]["best_action_id"] = 11
    with pytest.raises(ValueError, match="Teacher"):
        codec.training_row_v1(row)
    with pytest.raises(ValueError, match="evaluation"):
        codec.training_row_v1({"prompt": row["prompt"], "legal_action_ids": list(range(12))})


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + (
            "<assistant>" if add_generation_prompt else "!"
        )

    def __call__(self, text, *, add_special_tokens):
        if isinstance(text, list):
            return {"input_ids": [list(map(ord, s)) for s in text]}
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids, *, skip_special_tokens):
        return "".join(chr(i) for i in ids if i != self.eos_token_id)


def test_soft_kl_targets_and_decimal_fallback():
    rows = [pair(n)[0] for n in (12, 37)]
    targets = codec.build_label_targets(rows, CharacterTokenizer(), max_prompt_length=4096)
    assert (targets.single_token_rows, targets.fallback_rows) == (1, 1)
    soft, hard = targets.examples
    assert soft.action_token_ids == tuple(map(ord, "0123456789AB"))
    assert soft.teacher_probs == tuple(rows[0]["rewards"])
    assert soft.reply_ids[0] == ord("A")
    assert hard.reply_ids == tuple(map(ord, "35!"))


def test_single_forward_numeric_scores():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class Model:
        device = "cpu"
        config = generation_config = SimpleNamespace(eos_token_id=1)

        def __call__(self, *, input_ids, **kwargs):
            logits = torch.zeros(len(input_ids), 1, 128)
            logits[:, :, ord("Z")] = 10
            logits[:, :, ord("A")] = 5
            return SimpleNamespace(logits=logits)

    policy = codec.CompactLabelBackend.from_loaded(
        Model(), CharacterTokenizer(), model_name_or_path="test", mode="compact", constrain_legal_actions=True
    )
    replies = policy.generate_batch(
        [pair(n)[0]["prompt"] for n in (11, 36)], legal_action_ids_batch=[range(11), range(36)]
    )
    for result, idx in zip(replies, [10, 35], strict=True):
        assert result.text == str(idx)
        assert result.token_ids == (ord(codec.ALPHABET[idx]), 1)
        assert max(result.action_logprobs, key=result.action_logprobs.get) == idx
        assert set(result.action_logprobs) == set(range(idx + 1))
