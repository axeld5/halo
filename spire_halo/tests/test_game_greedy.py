"""Constrained gameplay decoding on CPU without loading a checkpoint."""

from types import SimpleNamespace

import pytest

from spire_halo.infra.game_benchmark import Decision
from spire_halo.tests.test_hf_backend import _backend

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4Config"):
    pytest.skip("requires Gemma 4", allow_module_level=True)


from spire_halo.infra import game_action_benchmark as action_benchmark  # noqa: E402
from spire_halo.infra import game_greedy  # noqa: E402


@pytest.fixture
def backend():
    tiny = _backend(mode="compact", constrain_legal_actions=True)
    config = transformers.Gemma4TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        hidden_size_per_layer_input=0,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=0.1,
    )
    tiny._model = transformers.Gemma4ForConditionalGeneration(transformers.Gemma4Config(text_config=config)).eval()
    return tiny


def _prompt(i):
    return [{"role": "user", "content": "x" * i}]


def test_prefix_tree_distinguishes_eos_and_unambiguous_suffixes():
    tree = game_greedy.Menu.compile([[7], [7, 4], [8, 2, 3]], [1, 10, 123], {5, 6})
    assert tree.branches[(7,)] == [4, 5, 6]
    assert (7,) not in tree.forced
    assert tree.forced[(7, 5)] == tree.forced[(7, 6)] == 1
    assert tree.forced[(7, 4)] == 10
    assert tree.forced[(8,)] == 123
    with pytest.raises(ValueError, match="duplicate"):
        game_greedy.Menu.compile([[1], [1]], [1, 2], {5})
    with pytest.raises(ValueError, match="embedded EOS"):
        game_greedy.Menu.compile([[5]], [1], {5})


@pytest.mark.parametrize("variant", ["greedy", "prefix", "selective"])
def test_mixed_requests_match_singletons_in_both_orders(backend, variant):
    prompts = [_prompt(i) for i in (5, 60, 14, 2)]
    menus = [[7, 1, 2], [0, 1, 10, 11], [1, 16], [9, 0, 3, 7, 5, 2]]
    expected = [backend.generate(p, legal_action_ids=m).text for p, m in zip(prompts, menus, strict=True)]
    assert game_greedy.greedy_actions(backend, prompts, menus, variant=variant) == expected
    assert game_greedy.greedy_actions(backend, prompts[::-1], menus[::-1], variant=variant) == expected[::-1]


@pytest.mark.parametrize(("winner", "steps"), [("0", 1), ("1", 2), ("10", 2)])
def test_stop_after_last_required_score(backend, winner, steps):
    calls = []

    def force(module, args, output):
        calls.append(1)
        output.logits.fill_(-20)
        target = ord(winner[len(calls) - 1]) if len(calls) <= len(winner) else 1
        output.logits[0, -1, target] = 20

    handle = backend._model.register_forward_hook(force)
    try:
        prompt = _prompt(7)
        menu = [0, 1, 10]
        assert backend.generate(prompt, legal_action_ids=menu).text == winner
        assert len(calls) == len(winner) + 1
        calls.clear()
        assert game_greedy.greedy_actions(backend, [prompt], [menu], variant="prefix") == [winner]
        assert len(calls) == steps
    finally:
        handle.remove()


def test_singleton_forwards_and_ties(backend):
    shapes = []

    def capture(module, args, kwargs):
        shapes.append(tuple(kwargs["input_ids"].shape))

    handle = backend._model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with torch.no_grad():
            backend._model.lm_head.weight.zero_()
        prompts = [_prompt(2), _prompt(12)]
        assert game_greedy.greedy_actions(backend, prompts, [[9, 3], [2, 1]], variant="greedy") == ["3", "1"]
        assert [batch for batch, _ in shapes] == [1, 1]
        assert shapes[1][1] - shapes[0][1] == 10
    finally:
        handle.remove()


@pytest.mark.parametrize("lora", [False, True])
def test_selective_matches_softcapped_logits_with_active_attention_adapter(backend, lora):
    model = backend._model
    ids = torch.tensor([3, 5, 11, 8])
    tokens = torch.tensor([48, 49, 50])
    with torch.inference_mode():
        before = game_greedy._one_token(model, ids, tokens, False)
    if lora:
        peft = pytest.importorskip("peft")
        model = peft.get_peft_model(
            model,
            peft.LoraConfig(
                r=2, lora_alpha=2, init_lora_weights=False, target_modules=["v_proj"], task_type="CAUSAL_LM"
            ),
        ).eval()
    with torch.inference_mode():
        full = game_greedy._one_token(model, ids, tokens, False)
        selected = game_greedy._one_token(model, ids, tokens, True)
    if lora:
        assert not torch.equal(before, full)
    assert selected.abs().max() <= 0.1
    torch.testing.assert_close(selected, full, atol=1e-6, rtol=1e-5)


def test_selective_refuses_modified_head(backend):
    backend._model.lm_head = torch.nn.Linear(32, 128, bias=True)
    with pytest.raises(ValueError, match="unsupported output head"):
        game_greedy.greedy_actions(backend, [_prompt(1)], [[1, 2]], variant="selective")


def test_benchmark_reports_fresh_drift_and_archive_drift_separately(backend):
    groups = [[Decision("base", "seed", i, _prompt(i + 1), (0, 1), 99)] for i in range(3)]
    args = SimpleNamespace(
        tiny=False, variants=["greedy", "prefix", "selective"], layouts=["original", "mixed"], repeats=2
    )
    result = action_benchmark.benchmark(backend, groups, args)
    assert len(result["reference_vs_archive"]) == 3
    assert len(result["runs"]) == 16
    assert all(not r["differences"] for r in result["runs"])
    key = groups[0][0].key
    with pytest.raises(ValueError, match="positions"):
        action_benchmark.differences({key: 1}, {})
    assert action_benchmark.differences({key: 1}, {key: 0}) == [{"key": key, "expected": 1, "actual": 0}]


def test_invalid_inputs_fail_closed(backend):
    with pytest.raises(ValueError, match="nonempty"):
        game_greedy.greedy_actions(backend, [_prompt(1)], [[0, 0]], variant="greedy")
    with pytest.raises(ValueError, match="aligned"):
        game_greedy.greedy_actions(backend, [_prompt(1)], [], variant="greedy")
    backend._model.train()
    with pytest.raises(ValueError, match="eval"):
        game_greedy.greedy_actions(backend, [_prompt(1)], [[0, 1]], variant="greedy")


def test_projection_audit_filters_wide_and_attributes_flip(backend, monkeypatch):
    group = [Decision("base", "seed", 0, _prompt(2), (2, 1), 2), Decision("base", "seed", 1, _prompt(5), (1, 10), 10)]

    def fixed(model, ids, index, selective):
        return torch.tensor([2.0, 2.0]) if not selective else torch.tensor([1.0, 2.0])

    monkeypatch.setattr(action_benchmark, "_one_token", fixed)
    report = action_benchmark.audit_projection(backend, [group], {group[0].key})
    assert report["rows"] == report["ties"] == report["changed_logits_rows"] == 1
    assert report["min_reference_margin"] == 0
    assert report["max_abs_delta"] == 1
    assert report["flips"] == report["watched"]
    assert report["flips"][0]["key"] == group[0].key
    assert report["flips"][0]["selective"] == {"logits": {1: 1.0, 2: 2.0}, "margin": 1.0}


def test_multiple_ambiguous_first_tokens_and_forced_suffix(backend):
    calls = []

    def force(module, args, output):
        output.logits.fill_(-20)
        output.logits[0, -1, ord("2" if not calls else "0")] = 20
        calls.append(1)

    handle = backend._model.register_forward_hook(force)
    try:
        # Either first digit leaves a legal EOS competing with a suffix.
        assert game_greedy.greedy_actions(backend, [_prompt(6)], [[1, 11, 2, 203]], variant="prefix") == ["203"]
        assert len(calls) == 2
    finally:
        handle.remove()


def test_bfloat16_forward_and_unsorted_menu(backend):
    backend._model.to(torch.bfloat16)
    prompts = [_prompt(7), _prompt(17)]
    menus = [[7, 6, 3, 1], [9, 1, 7, 0]]
    expected = [backend.generate(p, legal_action_ids=m).text for p, m in zip(prompts, menus, strict=True)]
    assert game_greedy.greedy_actions(backend, prompts, menus, variant="greedy") == expected
    assert game_greedy.greedy_actions(backend, prompts, menus, variant="selective") == expected


def test_old_policy_adapter_and_generation_settings(backend):
    peft = pytest.importorskip("peft")
    backend._model = peft.get_peft_model(
        backend._model,
        peft.LoraConfig(r=2, lora_alpha=2, init_lora_weights=False, target_modules=["v_proj"], task_type="CAUSAL_LM"),
    ).eval()
    config = backend._model.generation_config
    config.do_sample = True
    config.repetition_penalty = 3.0
    config.top_k = 1
    config.eos_token_id = [1, 2]
    prompts = [_prompt(9), _prompt(20)]
    menus = [[1, 10, 11, 0], [4, 2, 0]]
    expected = [backend.generate(p, legal_action_ids=m).text for p, m in zip(prompts, menus, strict=True)]
    for variant in ["greedy", "prefix", "selective"]:
        assert game_greedy.greedy_actions(backend, prompts, menus, variant=variant) == expected


@pytest.mark.parametrize(("model_type", "lora"), [("llama", False), ("qwen3", False), ("qwen3", True)])
def test_action_only_paths_on_other_causal_models(model_type, lora):
    backend = _backend(mode="compact", constrain_legal_actions=True)
    config = transformers.AutoConfig.for_model(
        model_type,
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=model_type == "qwen3",
    )
    backend._model = transformers.AutoModelForCausalLM.from_config(config).eval()
    ids = torch.tensor([3, 5, 11, 8])
    tokens = torch.tensor([50, 49, 48])
    if lora:
        peft = pytest.importorskip("peft")
        with torch.inference_mode():
            before = game_greedy._one_token(backend._model, ids, tokens, False)
        backend._model = peft.get_peft_model(
            backend._model,
            peft.LoraConfig(
                r=2, lora_alpha=2, init_lora_weights=False, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
            ),
        ).eval()
    prompts = [_prompt(i) for i in [3, 20, 80, 5]]
    menus = [[0, 1, 2], list(range(18)), [0, 2, 7, 9], [10, 11, 12]]
    expected = [backend.generate(p, legal_action_ids=m).text for p, m in zip(prompts, menus, strict=True)]
    for variant in ["greedy", "prefix"]:
        assert game_greedy.greedy_actions(backend, prompts, menus, variant=variant) == expected
    if model_type == "llama":
        with pytest.raises(ValueError, match="requires Gemma 4"):
            game_greedy.greedy_actions(backend, prompts, menus, variant="selective")
        return
    with torch.inference_mode():
        full = game_greedy._one_token(backend._model, ids, tokens, False)
        selected = game_greedy._one_token(backend._model, ids, tokens, True)
    if lora:
        assert not torch.equal(before, full)
    torch.testing.assert_close(selected, full, atol=1e-6, rtol=1e-5)
    assert game_greedy.greedy_actions(backend, prompts, menus, variant="selective") == expected
    assert game_greedy.greedy_actions(backend, prompts[::-1], menus[::-1], variant="selective") == expected[::-1]


# Dimensions follow tests/common/models.py and tests/common/inkling2.py.
def _tiny_inkling(family):
    if family == "Inkling":
        text = {
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 512,
            "unpadded_vocab_size": 500,
            "n_routed_experts": 8,
            "n_shared_experts": 2,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "dense_intermediate_size": 128,
            "local_layer_ids": [0],
            "dense_mlp_idx": 0,
            "logits_mup_width_multiplier": 2.0,
            "sliding_window_size": 32,
            "max_position_embeddings": 256,
        }
        vision = {"temporal_patch_size": 2, "patch_size": 4, "n_layers": 4, "hidden_size": 32, "text_hidden_size": 256}
    else:
        text = {
            "hidden_size": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 32,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "vocab_size": 512,
            "unpadded_vocab_size": 500,
            "sliding_window_size": 16,
            "rel_extent": 16,
            "d_rel": 4,
            "n_layers_per_attn_res_block": 3,
        }
        if family == "Inkling2Loop":
            text.update(
                num_hidden_layers=8,
                n_layers_per_attn_res_block=2,
                loop_layer_index_start=2,
                loop_layer_index_end=6,
                loop_num_passes=3,
                loop_gate_rank=8,
            )
        vision = {
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "text_hidden_size": 128,
            "projection_hidden_dim": 32,
        }
    config = getattr(transformers, family + "Config")(text_config=dict(text, eos_token_id=1), vision_config=vision)
    model = getattr(transformers, family + "ForConditionalGeneration")(config).eval()
    model.generation_config.eos_token_id = 1
    return model


@pytest.mark.parametrize("family", ["Inkling", "Inkling2", "Inkling2Loop"])
def test_inkling_legal_rows_and_generation(family):
    tiny = _backend(mode="compact", constrain_legal_actions=True)
    model = _tiny_inkling(family)
    tiny._model = model
    prompts = [_prompt(i) for i in [3, 20, 7, 30]]
    menus = [[2, 0, 1], [9, 1, 7, 3], [0, 1, 10], list(range(18))]
    ref = [tiny.generate(p, legal_action_ids=m).text for p, m in zip(prompts, menus, strict=True)]
    assert game_greedy.greedy_actions(tiny, prompts, menus, variant="selective") == ref
    with torch.inference_mode():
        ids = torch.arange(3, 34)
        tokens = torch.tensor([0, 47, 51, 499])
        full = game_greedy._one_token(model, ids, tokens, False)
        selected = game_greedy._one_token(model, ids, tokens, True)
        torch.testing.assert_close(full, selected, atol=1e-6, rtol=1e-5)
        with pytest.raises((IndexError, RuntimeError), match="out of range|out of bounds"):
            game_greedy._one_token(model, ids, torch.tensor([500]), True)


def test_loop_projection_keeps_attention_lora_and_fp32_softcap(tmp_path):
    peft = pytest.importorskip("peft")
    # The HF loader preserves the router and message gates in FP32.
    torch.manual_seed(42)
    _tiny_inkling("Inkling2Loop").save_pretrained(tmp_path)
    model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(tmp_path, dtype=torch.bfloat16).eval()
    assert model.lm_head.weight.dtype == torch.bfloat16
    ids = torch.arange(3, 30)
    tokens = torch.tensor([48, 49, 50])
    with torch.inference_mode():
        before = game_greedy._one_token(model, ids, tokens, False)
    adapted = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=2, lora_alpha=2, init_lora_weights=False, target_modules=["v_proj.linear"], task_type="CAUSAL_LM"
        ),
    ).eval()
    with torch.inference_mode():
        full = game_greedy._one_token(adapted, ids, tokens, False)
        selected = game_greedy._one_token(adapted, ids, tokens, True)
    assert not torch.equal(before, full)
    assert selected.dtype == torch.float32
    torch.testing.assert_close(selected, full, atol=1e-6, rtol=1e-5)


def test_prefix_round_preserves_order(monkeypatch):
    sizes = []

    def choose(backend, prompts, menus, *, variant):
        assert variant == "prefix" and menus == [[n] for n in prompts]
        sizes.append(len(prompts))
        return list(map(str, prompts))

    monkeypatch.setattr(game_greedy, "greedy_actions", choose)
    for count in range(1, 9):
        prompts = list(range(count))
        assert game_greedy.prefix_round(None, prompts, [[i] for i in prompts]) == list(map(str, prompts))
    assert max(sizes) == 4
    for prompts, menus in [([], []), ([1], []), ([1] * 9, [[1]] * 9)]:
        with pytest.raises(ValueError, match="invalid gameplay round"):
            game_greedy.prefix_round(None, prompts, menus)
