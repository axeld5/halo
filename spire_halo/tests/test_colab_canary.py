"""Tests for the soft-target distillation and the Colab canary, end to end on a tiny random Llama on CPU.

The tiny model's tokenizer has one token per character and a chat template, so every action id 0..9 is one reply
token and `10` is two; the canary trains it to the teacher's choices and scores it before and after.
"""

import json
import math
from pathlib import Path

import pytest

from spire_halo.evaluation import offline_eval
from spire_halo.evaluation.offline_eval import EVAL_ROW_KEYS
from spire_halo.policies.hf_backend import HFPolicyBackend
from spire_halo.policies.hf_chat import encode_prompt, find_continuation_ids
from spire_halo.scripts import colab_canary
from spire_halo.training.distill_loss import batch_loss_sums, collate_examples, soft_target_loss_sums
from spire_halo.training.distill_targets import (
    DistillExample,
    build_ce_targets,
    build_kl_targets,
    teacher_probs_from_rewards,
)
from spire_halo.training.soft_distill import SoftDistillConfig, resolve_lora_target_names, resolve_torch_dtype

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")

SPECIALS = ("<pad>", "<unk>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>")
CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
# Each row's teacher distribution; the rows' top actions differ, so a policy must read the prompt to agree.
TEACHER_PROBS = (
    [0.7, 0.2, 0.1],
    [0.1, 0.8, 0.1],
    [0.05, 0.15, 0.8],
    [0.1, 0.1, 0.1, 0.7],
    [0.6, 0.3, 0.05, 0.05],
    [0.2, 0.7, 0.1],
    [0.1, 0.1, 0.75, 0.05],
    [0.05, 0.05, 0.1, 0.1, 0.7],
)
TRAIN_FLAGS = ["--epochs", "40", "--lr", "2e-2", "--batch-size", "4", "--grad-accum", "1", "--lora-r", "8"]


def _build_tiny_chat_model(path: Path) -> None:
    vocab = {token: index for index, token in enumerate([*SPECIALS, *map(chr, range(32, 127)), "\n"])}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex(r"[\s\S]"), behavior="isolated")
    backend.decoder = tokenizers.decoders.Fuse()
    backend.add_special_tokens(list(SPECIALS))
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<|end|>"
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(path)
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        # At the default 0.02 the frozen head caps every logit near 0.6, so no adapter could make a reply likely.
        initializer_range=0.2,
        pad_token_id=vocab["<pad>"],
        eos_token_id=vocab["<|end|>"],
        bos_token_id=None,
    )
    model = transformers.LlamaForCausalLM(config)
    model.generation_config.eos_token_id = vocab["<|end|>"]
    model.save_pretrained(path)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tiny-chat-llama")
    _build_tiny_chat_model(path)
    return path


@pytest.fixture(scope="module")
def tokenizer(tiny_model):
    return transformers.AutoTokenizer.from_pretrained(tiny_model)


def _prompt(index: int) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "Reply with one action id."},
        # Prompts of different lengths, so every batch is left-padded in training and in decoding.
        {"role": "user", "content": f"state {index}: {'abcdefgh'[index] * (2 + 3 * index)} hp {10 + 7 * index}"},
    ]


def _grpo_row(index: int, probs: list[float], replies: list[str] | None = None) -> dict:
    replies = replies or [str(action) for action in range(len(probs))]
    completions = [[{"role": "assistant", "content": reply}] for reply in replies]
    return {"prompt": _prompt(index), "completions": completions, "rewards": probs}


def _eval_row(index: int, probs: list[float]) -> dict:
    row = {
        "id": f"SEED_{index}:0",
        "seed": f"SEED_{index}",
        "character": "IRONCLAD",
        "ascension": 0,
        "encounter": "weak",
        "step": 0,
        "prompt": _prompt(index),
        "prompt_mode": "compact",
        "legal_action_ids": list(range(len(probs))),
        "teacher_probs": probs,
        "best_action_id": probs.index(max(probs)),
        "teacher_value": 0.5,
        "teacher_entropy": -math.fsum(p * math.log(p) for p in probs),
    }
    assert set(row) == EVAL_ROW_KEYS
    return row


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def canary_data(tmp_path) -> dict[str, Path]:
    probs = [list(p) for p in TEACHER_PROBS]
    sft = [
        {"messages": [*_prompt(i), {"role": "assistant", "content": str(p.index(max(p)))}]}
        for i, p in enumerate(probs)
    ]
    return {
        "kl": _write_jsonl(tmp_path / "grpo_distill.jsonl", [_grpo_row(i, p) for i, p in enumerate(probs)]),
        "ce": _write_jsonl(tmp_path / "sft_distill.jsonl", sft),
        "eval": _write_jsonl(tmp_path / "eval_decisions.jsonl", [_eval_row(i, p) for i, p in enumerate(probs)]),
    }


# --- Teacher targets ---


def test_resolve_torch_dtype_keeps_a_named_dtype_and_picks_float32_on_cpu(monkeypatch):
    assert resolve_torch_dtype("float16") == "float16" and resolve_torch_dtype("bfloat16") == "bfloat16"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_torch_dtype("auto") == "float32"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for native_bf16, expected in ((True, "bfloat16"), (False, "float16")):
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation, b=native_bf16: b)
        assert resolve_torch_dtype("auto") == expected


def test_teacher_probs_read_probabilities_or_log_probabilities_and_nothing_else():
    assert teacher_probs_from_rewards([0.25, 0.75]) == [0.25, 0.75]
    assert teacher_probs_from_rewards([math.log(0.2), math.log(0.8)]) == pytest.approx([0.2, 0.8])
    for rewards in ([0.5, 0.6], [1.0, -1.0], [-0.1, -0.2], [], [float("nan"), 1.0]):
        with pytest.raises(ValueError, match="not a teacher distribution"):
            teacher_probs_from_rewards(rewards)


def test_kl_targets_are_soft_on_single_token_replies_and_fall_back_on_a_multi_token_one(tokenizer):
    rows = [_grpo_row(0, [0.1, 0.9]), _grpo_row(1, [0.1] * 10 + [0.0], [str(a) for a in range(11)])]
    targets = build_kl_targets(rows, tokenizer, max_prompt_length=512)
    assert (targets.single_token_rows, targets.fallback_rows) == (1, 1)
    soft, fallback = targets.examples
    prompt = encode_prompt(tokenizer, _prompt(0))
    digits = tuple(find_continuation_ids(tokenizer, prompt, str(action))[0] for action in range(2))
    end = tokenizer.convert_tokens_to_ids("<|end|>")
    assert soft.is_soft and soft.prompt_ids == prompt.input_ids and soft.action_token_ids == digits
    assert soft.reply_ids == (digits[1], end) and soft.teacher_probs == pytest.approx((0.1, 0.9))
    assert not fallback.is_soft and fallback.reply_ids == (tokenizer.convert_tokens_to_ids("0"), end)


def test_kl_targets_refuse_rows_no_soft_target_fits_and_rows_of_another_file(tokenizer):
    json_replies = ['{"action": 0}', '{"action": 1}']
    with pytest.raises(ValueError, match="--loss ce"):
        build_kl_targets([_grpo_row(0, [0.3, 0.7], json_replies)], tokenizer, max_prompt_length=512)
    with pytest.raises(ValueError, match="reads grpo_distill.jsonl rows"):
        build_kl_targets([{"messages": _prompt(0)}], tokenizer, max_prompt_length=512)
    with pytest.raises(ValueError, match="raise --max-prompt-length"):
        build_kl_targets([_grpo_row(0, [0.3, 0.7])], tokenizer, max_prompt_length=8)
    with pytest.raises(ValueError, match="assistant reply"):
        build_ce_targets([{"messages": _prompt(0)}], tokenizer, max_prompt_length=512)


def test_soft_target_loss_is_the_full_vocabulary_cross_entropy_and_its_kl_vanishes_at_the_teacher():
    probs = (0.2, 0.5, 0.3)
    soft = DistillExample(prompt_ids=(5, 6, 7), reply_ids=(11, 2), action_token_ids=(10, 11, 12), teacher_probs=probs)
    hard = DistillExample(prompt_ids=(5,), reply_ids=(13, 14, 2))
    batch = collate_examples([soft, hard], pad_id=0, device="cpu")
    assert batch["labels"].tolist() == [[-100, 11, 2], [13, 14, 2]] and batch["first"].tolist() == [1, 0]
    assert batch["input_ids"].tolist() == [[5, 6, 7, 11, 2], [0, 5, 13, 14, 2]]
    assert batch["position_ids"].tolist() == [[0, 1, 2, 3, 4], [0, 0, 1, 2, 3]]
    logits = torch.randn(2, 3, 16, generator=torch.Generator().manual_seed(0))
    sums = soft_target_loss_sums(logits, batch)
    log_q = torch.log_softmax(logits, dim=-1)
    soft_ce = -sum(p * log_q[0, 1, token] for p, token in zip(probs, (10, 11, 12), strict=True))
    hard_ce = -(log_q[0, 2, 2] + log_q[1, 0, 13] + log_q[1, 1, 14] + log_q[1, 2, 2])
    assert int(sums["terms"]) == 5 and int(sums["soft_rows"]) == 1
    assert float(sums["loss_sum"]) == pytest.approx(float(soft_ce + hard_ce), rel=1e-5)
    entropy = -math.fsum(p * math.log(p) for p in probs)
    assert float(sums["kl_sum"]) == pytest.approx(float(soft_ce) - entropy, rel=1e-5)
    # Logits equal to the teacher's log-probabilities on the legal tokens and far below elsewhere: zero KL.
    logits[0, 1] = -1e4
    logits[0, 1, [10, 11, 12]] = torch.tensor(probs).log()
    assert float(soft_target_loss_sums(logits, batch)["kl_sum"]) == pytest.approx(0.0, abs=1e-5)


def test_a_left_padded_batch_scores_each_row_as_the_row_alone(tiny_model, tokenizer):
    rows = [_grpo_row(index, list(TEACHER_PROBS[index])) for index in (0, 7, 3)]
    rows.append(_grpo_row(5, [0.1] * 10 + [0.0], [str(action) for action in range(11)]))
    examples = build_kl_targets(rows, tokenizer, max_prompt_length=512).examples
    assert len({len(example.prompt_ids) for example in examples}) == 4 and not examples[3].is_soft
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model).eval()
    with torch.no_grad():
        batch = collate_examples(examples, pad_id=0, device="cpu")
        assert (batch["attention_mask"] == 0).any()
        padded = batch_loss_sums(model, batch)
        alone = [batch_loss_sums(model, collate_examples([example], pad_id=0, device="cpu")) for example in examples]
    for key in ("loss_sum", "terms", "kl_sum", "soft_rows"):
        assert float(padded[key]) == pytest.approx(sum(float(sums[key]) for sums in alone), rel=1e-4)


class _TwoTowerModel(torch.nn.Module):
    """A vision tower and a text decoder that both hold a `q_proj`, as a multimodal checkpoint's do."""

    def __init__(self) -> None:
        super().__init__()
        layer = {name: torch.nn.Linear(4, 4) for name in ("q_proj", "o_proj", "gate_proj")}
        self.vision_tower = torch.nn.ModuleDict({"q_proj": torch.nn.Linear(4, 4)})
        self.language_model = torch.nn.ModuleDict({"layers": torch.nn.ModuleList([torch.nn.ModuleDict(layer)])})

    def get_decoder(self) -> torch.nn.Module:
        return self.language_model


def test_lora_targets_are_the_text_decoders_modules_only(tiny_model):
    names = resolve_lora_target_names(_TwoTowerModel(), ("q_proj", "o_proj"))
    assert names == ["language_model.layers.0.o_proj", "language_model.layers.0.q_proj"]
    llama = transformers.AutoModelForCausalLM.from_pretrained(tiny_model)
    names = resolve_lora_target_names(llama, ("q_proj", "v_proj"))
    assert names == [f"model.layers.{i}.self_attn.{proj}" for i in range(2) for proj in ("q_proj", "v_proj")]
    with pytest.raises(ValueError, match="--lora-targets"):
        resolve_lora_target_names(llama, ("c_attn",))


def test_soft_distill_config_refuses_a_bad_setting():
    with pytest.raises(ValueError, match="loss_type"):
        SoftDistillConfig(model_name_or_path="m", loss_type="mse")
    with pytest.raises(ValueError, match="must be >= 1"):
        SoftDistillConfig(model_name_or_path="m", epochs=0)
    with pytest.raises(ValueError, match="learning_rate > 0"):
        SoftDistillConfig(model_name_or_path="m", learning_rate=0.0)


# --- The canary, end to end on CPU ---


@pytest.mark.parametrize("loss", ["kl", "ce"])
def test_canary_distills_the_tiny_model_onto_the_teacher_and_scores_it_before_and_after(
    tiny_model, canary_data, tmp_path, loss, capsys
):
    out_dir = tmp_path / f"canary-{loss}"
    argv = [
        "--model",
        str(tiny_model),
        "--train-data",
        str(canary_data[loss]),
        "--eval-data",
        str(canary_data["eval"]),
    ]
    assert (
        colab_canary.main(["--local-reference", *argv, "--out-dir", str(out_dir), "--loss", loss, *TRAIN_FLAGS]) == 0
    )
    summary = json.loads((out_dir / colab_canary.SUMMARY_FILE).read_text())
    before, after, training = summary["baseline"], summary["trained"], summary["training"]
    assert training["dtype"] == "float32" and training["device"] == "cpu" and training["examples"] == 8
    assert training["steps"] == 40 * 2
    assert training["final_loss"] < training["initial_loss"] and training["adapter_delta"] > 0.0
    if loss == "kl":
        assert (training["single_token_rows"], training["fallback_rows"]) == (8, 0)
        assert training["final_action_kl"] < training["initial_action_kl"]
    else:
        assert training["initial_action_kl"] is None and training["single_token_rows"] == 0
    assert after["top1_teacher_agreement"] > before["top1_teacher_agreement"]
    assert after["mean_prob_regret"] < before["mean_prob_regret"]
    assert after["top1_teacher_agreement"] == 1.0 and after["parse_success_rate"] == 1.0
    table = capsys.readouterr().out
    assert "top1_teacher_agreement" in table and f"{after['top1_teacher_agreement']:.4f}" in table
    adapter = Path(training["adapter_dir"])
    config = json.loads((adapter / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == str(tiny_model) and config["r"] == 8
    # The saved adapter reloads into a fresh backend and turns the base model's reply into the teacher's choice.
    replies = []
    for adapter_path in (None, adapter):
        backend = HFPolicyBackend(str(tiny_model), adapter_path=adapter_path, torch_dtype="float32", device_map="cpu")
        replies.append(backend.generate(_prompt(2), max_new_tokens=4).text)
        backend.unload()
    assert replies[0] != "2" and replies[1] == "2"


def test_score_mixed_batches_requires_constrained_canary(tmp_path, capsys):
    argv = [
        "--model",
        "unused",
        "--train-data",
        "unused",
        "--eval-data",
        "unused",
        "--out-dir",
        str(tmp_path),
        "--score-mixed-batches",
    ]
    with pytest.raises(SystemExit):
        colab_canary._parse_args(argv)
    assert "--score-mixed-batches requires" in capsys.readouterr().err


def test_score_mixed_batches_cli_and_live_evaluation(tiny_model, tmp_path, monkeypatch):
    rows = [_eval_row(i, [1 / n] * n) for i, n in enumerate((3, 11, 2))]
    data = _write_jsonl(tmp_path / "eval.jsonl", rows)
    out = tmp_path / "summary.json"
    shared = [
        "--model",
        str(tiny_model),
        "--eval-data",
        str(data),
        "--constrain-legal-actions",
        "--score-mixed-batches",
    ]
    monkeypatch.setattr(colab_canary, "resolve_device", lambda: "cpu")
    args, inputs, mode = colab_canary._parse_args(
        [*shared, "--eval-batch-size", "3", "--train-data", str(tmp_path / "unused"), "--out-dir", str(tmp_path)]
    )
    saved = colab_canary._evaluate(args, inputs, mode, "float32")
    assert saved["scored_decisions"] == 2 and saved["mean_policy_kl"] is None
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny_model)
    live = colab_canary._live_eval_callback(args, inputs, mode)(model, tokenizer, 1)
    assert live["scored_decisions"] == 2
    assert live["mean_policy_kl_scored"] == pytest.approx(saved["mean_policy_kl_scored"], abs=1e-5)

    def load_cpu(self):
        self._model, self._tokenizer = model, tokenizer

    monkeypatch.setattr(HFPolicyBackend, "load", load_cpu)
    assert offline_eval.main([*shared, "--policy", "hf", "--batch-size", "3", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["config"]["score_mixed_batches"] is True
    assert report["scored_decisions"] == 2 and report["mean_policy_kl"] is None


def test_canary_constrained_eval_writes_only_legal_replies(tiny_model, canary_data, tmp_path):
    argv = [
        "--model",
        str(tiny_model),
        "--train-data",
        str(canary_data["kl"]),
        "--eval-data",
        str(canary_data["eval"]),
    ]
    out_dir = tmp_path / "constrained"
    assert (
        colab_canary.main(
            ["--local-reference", *argv, "--out-dir", str(out_dir), "--constrain-legal-actions", *TRAIN_FLAGS]
        )
        == 0
    )
    summary = json.loads((out_dir / colab_canary.SUMMARY_FILE).read_text())
    for scores in (summary["baseline"], summary["trained"]):
        assert scores["parse_success_rate"] == 1.0 and scores["illegal_action_rate"] == 0.0
    assert summary["trained"]["mean_prob_regret"] < summary["baseline"]["mean_prob_regret"]
    assert summary["trained"]["mean_policy_kl"] < summary["baseline"]["mean_policy_kl"]


def test_soft_target_loss_action_weight_scales_soft_term_and_rejects_non_positive(tokenizer):
    targets = build_kl_targets([_grpo_row(0, [0.7, 0.2, 0.1])], tokenizer, max_prompt_length=512)
    batch = collate_examples(targets.examples, tokenizer.pad_token_id, "cpu")
    torch.manual_seed(0)
    logits = torch.randn(1, batch["labels"].shape[1], len(tokenizer))
    base = soft_target_loss_sums(logits, batch, action_loss_weight=1.0)
    weighted = soft_target_loss_sums(logits, batch, action_loss_weight=3.0)
    assert math.isclose(float(weighted["kl_sum"]), float(base["kl_sum"]), rel_tol=1e-6)
    assert math.isclose(float(weighted["terms"]), float(base["terms"]) + 2.0, rel_tol=1e-6)
    soft_ce = float(base["kl_sum"]) + float(batch["teacher_entropy"].sum())
    assert math.isclose(float(weighted["loss_sum"]), float(base["loss_sum"]) + 2.0 * soft_ce, rel_tol=1e-5)
    with pytest.raises(ValueError, match="action_loss_weight"):
        soft_target_loss_sums(logits, batch, action_loss_weight=0.0)
    with pytest.raises(ValueError, match="action_loss_weight"):
        SoftDistillConfig(model_name_or_path="m", action_loss_weight=0.0)


def test_canary_skip_dataset_loss_and_action_weight_flags(tiny_model, canary_data, tmp_path):
    argv = [
        "--model",
        str(tiny_model),
        "--train-data",
        str(canary_data["kl"]),
        "--eval-data",
        str(canary_data["eval"]),
        "--out-dir",
        str(tmp_path / "skip"),
        "--skip-baseline-eval",
        "--skip-dataset-loss",
        "--action-loss-weight",
        "2.5",
        "--epochs",
        "2",
        "--batch-size",
        "4",
        "--grad-accum",
        "1",
        "--lora-r",
        "4",
    ]
    assert colab_canary.main(["--local-reference", *argv]) == 0
    summary = json.loads((tmp_path / "skip" / colab_canary.SUMMARY_FILE).read_text())
    training = summary["training"]
    assert training["initial_loss"] is None and training["final_loss"] is None
    assert training["initial_action_kl"] is None and training["final_action_kl"] is None
    assert training["config"]["action_loss_weight"] == 2.5 and training["config"]["skip_dataset_loss"] is True


def test_halo_loss_window_matches_one_batch():
    from spire_halo.training.halo_distill import window_terms  # noqa: PLC0415

    examples = [DistillExample((1, 2), (3, 4), (3, 5), (0.4, 0.6), 1.25), DistillExample((1,), (2, 3))]
    batches = [collate_examples([ex], 0, "cpu") for ex in examples]
    logits = torch.randn(2, 2, 6, requires_grad=True)
    full = soft_target_loss_sums(logits, collate_examples(examples, 0, "cpu"), action_loss_weight=3)
    split = sum(
        soft_target_loss_sums(logits[i : i + 1], batch, action_loss_weight=3)["loss_sum"]
        for i, batch in enumerate(batches)
    )
    denominator = window_terms(batches, 3)
    assert denominator.item() == 6.75
    torch.testing.assert_close(
        torch.autograd.grad(split / denominator, logits)[0],
        torch.autograd.grad(full["loss_sum"] / full["terms"], logits)[0],
    )


def test_halo_adapter_round_trip(tiny_model, tmp_path):
    """Run on the repository image. A missing trainer on a supported stack is a test failure."""
    _halo_round_trip(tiny_model, tmp_path, sort=False)


def test_halo_sorted_adapter_round_trip(tiny_model, tmp_path):
    _halo_round_trip(tiny_model, tmp_path, sort=True)


def _halo_round_trip(tiny_model, tmp_path, *, sort):
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("requires the Halo image's Transformers 5 stack")
    train = _write_jsonl(
        tmp_path / "train.jsonl", [dict(_grpo_row(i, p), seed=f"T{i}") for i, p in enumerate(TEACHER_PROBS[:5])]
    )
    validation = _write_jsonl(tmp_path / "validation.jsonl", [_eval_row(7, TEACHER_PROBS[7])])
    out = tmp_path / "run"
    assert (
        colab_canary.main(
            [
                "--model",
                str(tiny_model),
                "--train-data",
                str(train),
                "--eval-data",
                str(validation),
                "--out-dir",
                str(out),
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--grad-accum",
                "2",
                *(["--sort-within-update"] if sort else []),
                "--constrain-legal-actions",
            ]
        )
        == 0
    )
    summary = json.loads((out / colab_canary.SUMMARY_FILE).read_text())
    assert summary["training"]["sort_within_update"] is sort
    assert summary["training"]["trainer"] == "halo.trainers.sft.DistributedSFTTrainer"
    assert summary["training"]["steps"] == 2 and summary["training"]["adapter_delta"] > 0
    assert summary["sha256"]["adapter"] and summary["trained"]["decisions"] == 1


def test_competition_default_fails_closed_when_halo_is_missing(canary_data, tmp_path, monkeypatch):
    from spire_halo.training import halo_distill  # noqa: PLC0415

    def missing():
        raise RuntimeError("no Halo trainer")

    monkeypatch.setattr(halo_distill, "halo_classes", missing)
    validation = _write_jsonl(tmp_path / "validation.jsonl", [_eval_row(7, TEACHER_PROBS[7])])
    with pytest.raises(RuntimeError, match="no Halo trainer"):
        colab_canary.main(
            [
                "--train-data",
                str(canary_data["kl"]),
                "--eval-data",
                str(validation),
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()


def test_gemma_training_batch_matches_unpadded_losses_and_gradients(tiny_model):
    from spire_halo.training.distill_loss import gemma_training_batch  # noqa: PLC0415

    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model).eval()
    examples = [
        DistillExample((1, 2), (4, 5), (4, 6), (0.7, 0.3)),
        DistillExample((1, 3, 7, 9, 10, 3), (5, 4, 3)),
        DistillExample((1,), (3,)),
    ]

    def gradients(batches):
        loss = sum(batch_loss_sums(model, b)["loss_sum"] for b in batches)
        return loss, torch.autograd.grad(loss, tuple(model.parameters()))

    ref = gradients([collate_examples([ex], 0, "cpu") for ex in examples])
    actual = gradients([gemma_training_batch(examples, 0)])
    torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-4)


def test_training_blocks_match_full_tokenization_across_boundary(tokenizer):
    rows = [_grpo_row(i % 7, TEACHER_PROBS[i % 7]) for i in range(129)]
    rows[127] = _grpo_row(2, [0.05] * 10 + [0.5])
    messages = [row["prompt"] + row["completions"][row["rewards"].index(max(row["rewards"]))] for row in rows]
    ce = build_ce_targets([{"messages": m} for m in messages], tokenizer, max_prompt_length=512)
    kl = build_kl_targets(rows, tokenizer, max_prompt_length=512)
    assert len(ce.examples) == len(kl.examples) == 129
    assert kl.fallback_rows == 1 and not kl.examples[127].is_soft
    for dialog, hard, soft in zip(messages, ce.examples, kl.examples, strict=True):
        text = tokenizer.apply_chat_template(dialog, tokenize=False)
        full = tuple(tokenizer(text, add_special_tokens=False)["input_ids"])
        assert hard.prompt_ids + hard.reply_ids == full
        assert soft.prompt_ids == hard.prompt_ids and soft.reply_ids == hard.reply_ids
    with pytest.raises(ValueError, match="train row 128"):
        build_kl_targets([*rows[:-1], {}], tokenizer, max_prompt_length=512)


def test_initial_adapter_copies_trainable_weights_and_checks_rank(tiny_model, tmp_path):
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict  # noqa: PLC0415

    from spire_halo.training.soft_distill import initialize_lora  # noqa: PLC0415

    def make(rank):
        model = transformers.AutoModelForCausalLM.from_pretrained(str(tiny_model))
        return get_peft_model(model, LoraConfig(r=rank, target_modules=["q_proj"], task_type="CAUSAL_LM"))

    parent = make(4)
    for param in parent.parameters():
        if param.requires_grad:
            torch.nn.init.constant_(param, 0.125)
    parent.save_pretrained(tmp_path)
    child = make(4)
    info = initialize_lora(child, tmp_path)
    assert len(info["initial_adapter_sha256"]) == 64
    for name, value in get_peft_model_state_dict(child).items():
        assert value.equal(get_peft_model_state_dict(parent)[name])
    assert sum(p.requires_grad for p in child.parameters()) == sum(p.requires_grad for p in parent.parameters())
    with pytest.raises(ValueError, match="parent LoRA r"):
        initialize_lora(make(8), tmp_path)
