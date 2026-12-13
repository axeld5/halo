import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from spire_halo.training.distill_loss import batch_loss_sums, collate_examples, gemma_training_batch
from spire_halo.training.distill_targets import DistillExample


def test_right_padding_preserves_qwen_loss_and_gradients():
    torch.manual_seed(42)
    m = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=96,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=128,
        )
    ).eval()
    examples = [
        DistillExample((1, 2), (4, 5), (4, 6), (0.7, 0.3)),
        DistillExample((1, 3, 7, 9, 10, 3), (5, 4, 3)),
        DistillExample((1,), (3,)),
    ]

    def evaluate(bs):
        loss = sum(batch_loss_sums(m, b)["loss_sum"] for b in bs)
        return loss, torch.autograd.grad(loss, tuple(m.parameters()))

    a = evaluate([collate_examples([ex], 0, "cpu") for ex in examples])
    b = evaluate([gemma_training_batch(examples, 0)])
    torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)
