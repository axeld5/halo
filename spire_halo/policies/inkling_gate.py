"""Opt-in lookup for the stateless softcapped Inkling 2 Loop expert gate during gameplay."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts, Inkling2LoopSoftcappedSwiGLU


def _bf16_values(device: torch.device) -> torch.Tensor:
    return torch.arange(65536, device=device, dtype=torch.int32).short().view(torch.bfloat16)


class _GateLookup(nn.Module):
    def __init__(self, gate: Inkling2LoopSoftcappedSwiGLU, width: int, device: torch.device):
        super().__init__()
        self.width = width
        # The two univariate factors have only 2**16 possible inputs. Preserve the reference
        # multiply order and FP32 factors until the single BF16 rounding at the output.
        x = _bf16_values(device).float()
        self.register_buffer("left", gate.gate_softcap(x) * torch.sigmoid(x), persistent=False)
        self.register_buffer("right", gate.up_softcap(x), persistent=False)

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        from spire_halo.policies.inkling_gate_kernel import lookup  # noqa: PLC0415

        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Inkling lookup requires inference")
        # Keep the JIT signature identical to warm-up, including alignment and signed 32-bit offsets.
        if (
            gate.ndim != 2
            or gate.shape != up.shape
            or gate.shape[1] != self.width
            or gate.stride() != (2 * self.width, 1)
            or gate.stride() != up.stride()
            or gate.device != self.left.device
            or up.device != self.left.device
            or gate.dtype != torch.bfloat16
            or up.dtype != torch.bfloat16
            or gate.data_ptr() % 16
            or up.data_ptr() % 16
            or gate.numel() >= 2**30
        ):
            raise ValueError("expected aligned BF16 halves of a packed Inkling expert projection")
        out = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
        if n := gate.numel():
            lookup[((n + 511) // 512,)](gate, up, self.left, self.right, out, n, self.width, 512)
        return out


def _warm_lookup(expert: Inkling2LoopExperts) -> _GateLookup:
    weight = expert.gate_up_proj
    width = expert.intermediate_dim
    if weight.device.type != "cuda" or weight.dtype != torch.bfloat16 or width <= 0 or width % 16:
        raise ValueError("expected CUDA BF16 Inkling experts with width divisible by 16")
    candidate = _GateLookup(expert.act_fn, width, weight.device).eval()
    x = _bf16_values(weight.device)
    x = x[x.isfinite()]
    padded = nn.functional.pad(x, (0, -x.numel() % width)).view(-1, width)
    pair = torch.cat((padded, padded.flip(0)), dim=1).chunk(2, dim=1)
    expected = expert.act_fn(*pair)
    actual = candidate(*pair)
    if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
        raise RuntimeError("Inkling lookup failed BF16 gate parity during warm-up")
    return candidate


@contextmanager
def inkling_gate_lookup(model: nn.Module) -> Iterator[None]:
    """Temporarily enable a shared lookup on an exclusively owned, single-device model in eval mode."""
    experts = [m for m in model.modules() if type(m) is Inkling2LoopExperts]
    if not experts or model.training or any(m.training for m in experts):
        raise ValueError("expected an Inkling 2 Loop model in eval mode")
    originals = [m.act_fn for m in experts]
    if any(type(gate) is not Inkling2LoopSoftcappedSwiGLU for gate in originals):
        raise ValueError("expected unmodified Inkling expert gates")
    signatures = {
        (
            m.gate_up_proj.device,
            m.gate_up_proj.dtype,
            m.intermediate_dim,
            m.act_fn.gate_softcap.softcap,
            m.act_fn.up_softcap.softcap,
        )
        for m in experts
    }
    if len(signatures) != 1:
        raise ValueError("Inkling expert device, dtype, width and softcaps must agree")
    with torch.inference_mode(), torch.cuda.device_of(experts[0].gate_up_proj):
        candidate = _warm_lookup(experts[0])
        try:
            for expert in experts:
                expert.act_fn = candidate
            yield
        finally:
            for expert, gate in zip(experts, originals, strict=True):
                expert.act_fn = gate
