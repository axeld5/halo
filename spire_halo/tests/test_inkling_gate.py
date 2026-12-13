"""Parity and isolation of the opt-in Inkling expert gate."""

import pytest

torch = pytest.importorskip("torch")
ink = pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")

from spire_halo.policies import inkling_gate as gates  # noqa: E402


def _experts():
    config = ink.Inkling2LoopTextConfig(hidden_size=32, n_routed_experts=2, moe_intermediate_size=1152)
    return torch.nn.ModuleList([ink.Inkling2LoopExperts(config) for _ in range(2)]).eval()


def test_lookup_bits_cover_each_finite_input_to_both_factors():
    gate = _experts()[0].act_fn
    lookup = gates._GateLookup(gate, 1152, torch.device("cpu"))
    x = torch.arange(-32768, 32768, dtype=torch.int16).view(torch.bfloat16)
    x = x[x.isfinite()]
    up = x.roll(15317)
    a = x.view(torch.int16).long() & 0xFFFF
    b = up.view(torch.int16).long() & 0xFFFF
    actual = (lookup.left[a] * lookup.right[b]).bfloat16()
    assert torch.equal(actual.view(torch.int16), gate(x, up).view(torch.int16))
    assert not lookup.state_dict()


def test_refuse_training_non_cuda_and_mixed_caps():
    model = _experts()
    with pytest.raises(ValueError, match="eval mode"), gates.inkling_gate_lookup(model.train()):
        pass
    with pytest.raises(ValueError, match="CUDA BF16"), gates.inkling_gate_lookup(model.eval()):
        pass
    model[1].act_fn.up_softcap.softcap += 1
    with pytest.raises(ValueError, match="softcaps"), gates.inkling_gate_lookup(model):
        pass


def test_restores_every_expert_after_failure(monkeypatch):
    model = _experts()
    original = [m.act_fn for m in model]
    candidate = torch.nn.Identity()
    monkeypatch.setattr(gates, "_warm_lookup", lambda _: candidate)
    with pytest.raises(RuntimeError, match="decode failed"), gates.inkling_gate_lookup(model):
        assert torch.is_inference_mode_enabled()
        assert all(m.act_fn is candidate for m in model)
        with pytest.raises(ValueError, match="unmodified"), gates.inkling_gate_lookup(model):
            pass
        raise RuntimeError("decode failed")
    assert [m.act_fn for m in model] == original
    assert not torch.is_inference_mode_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_triton_matches_packed_projection_bits_for_empty_and_partial_tiles():
    model = _experts().cuda().bfloat16()
    reference = model[0].act_fn
    with gates.inkling_gate_lookup(model):
        for rows in (0, 1, 8, 2496):
            packed = torch.randn((rows, 2304), device="cuda", dtype=torch.bfloat16)
            actual = model[0]._apply_gate(packed)
            expected = reference(*packed.chunk(2, dim=1))
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        with pytest.raises(ValueError, match="aligned"):
            model[0]._apply_gate(packed.float())
