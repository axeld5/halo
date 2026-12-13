"""Local checks of the Halo distillation options, without training or loading weights."""

import json

import pytest

from spire_halo.infra.colocated import LocalChooser
from spire_halo.policies.compact_labels import CompactLabelBackend
from spire_halo.scripts import colab_canary
from spire_halo.training.distill_loss import collate_examples, soft_target_loss_sums
from spire_halo.training.distill_targets import DistillExample
from spire_halo.training.halo_distill import WindowSampler, check_resume_options, checkpoint_options, rebatch
from spire_halo.training.soft_distill import SoftDistillConfig


@pytest.mark.parametrize("factor", [0.0, 0.25, 1.0])
def test_legal_loss_and_gradients(factor):
    torch = pytest.importorskip("torch")
    examples = [
        DistillExample((1,), (2, 4), (2, 3, 0), (0.75, 0.25, 0.0), 2.0),
        DistillExample((1,), (1,), (1,), (1.0,)),
        DistillExample((1,), (3,)),
    ]
    batch = collate_examples(examples, 0, "cpu")
    scores = torch.randn(3, 2, 5, generator=torch.Generator().manual_seed(7), requires_grad=True)
    result = soft_target_loss_sums(scores, batch, legal_mass_weight=factor)
    full = scores.log_softmax(-1)
    legal = scores[0, 0, [2, 3, 0]].log_softmax(-1)
    hard = -full[0, 1, 4] - full[2, 1, 3]
    target = torch.tensor([0.75, 0.25])
    expected = hard - 2 * target.dot((1 - factor) * legal[:2] + factor * full[0, 0, 2:4]) - factor * full[1, 1, 1]
    torch.testing.assert_close(result["loss_sum"], expected)
    torch.testing.assert_close(
        torch.autograd.grad(result["loss_sum"], scores)[0], torch.autograd.grad(expected, scores)[0]
    )
    torch.testing.assert_close(result["kl_sum"], soft_target_loss_sums(scores, batch)["kl_sum"])
    assert result["terms"] == 5


@pytest.mark.parametrize("n", [1, 8, 9, 11, 15, 16])
def test_split_preserves_rows_and_bounds(n):
    lengths = [2] * 11 + [11] * 5
    batches = [{"indices": list(range(i, min(i + 8, n)))} for i in range(0, n, 8)]
    parts = rebatch(batches, lengths, 8, 12)
    assert len(parts) == len(batches)
    assert sum(parts, []) == list(range(n))
    assert all(0 < len(b) <= 12 and len(b) * lengths[b[-1]] <= 8 * lengths[n - 1] for b in parts)
    if n == 16:
        assert list(map(len, parts)) == [11, 5]


def test_buckets_replay_and_cover_partial_epoch():
    class Order(list):
        def set_epoch(self, epoch):
            pass

    lengths = list(reversed(range(105)))
    sampler = WindowSampler(Order(range(105)), lengths, 8, 4)
    indices = list(sampler)
    assert sorted(indices) == list(range(105))
    assert indices == list(sampler)
    for i in range(0, len(indices), 8):
        rows = indices[i : i + 8]
        assert rows == sorted(rows, key=lengths.__getitem__)


def test_legacy_and_matching_resume(tmp_path):
    base = SoftDistillConfig("model")
    options = SoftDistillConfig("model", legal_mass_weight=0.25)
    check_resume_options(tmp_path, base)
    with pytest.raises(ValueError, match="fresh"):
        check_resume_options(tmp_path, options)
    (tmp_path / "distill_options.json").write_text(json.dumps(checkpoint_options(options)))
    check_resume_options(tmp_path, options)
    with pytest.raises(ValueError, match="differ"):
        check_resume_options(tmp_path, base)


@pytest.mark.parametrize(
    "opts",
    [
        {"legal_mass_weight": float("nan")},
        {"loss_type": "ce", "legal_mass_weight": 0},
        {"bucket_updates": 2},
        {"adaptive_max_rows": 6, "sort_within_update": True},
    ],
)
def test_invalid_config(opts):
    with pytest.raises(ValueError):
        SoftDistillConfig("model", **opts)


def test_labels_stay_on_reference_decoder():
    backend = CompactLabelBackend("unused", mode="compact", constrain_legal_actions=True)
    assert LocalChooser(backend).backend is backend
    with pytest.raises(ValueError, match="reference"):
        LocalChooser(backend, decoder="prefix")


def test_labels_require_compatible_evaluation(monkeypatch):
    monkeypatch.setattr(colab_canary, "read_eval_rows", lambda _: [{"prompt_mode": "compact"}])
    args = ["--train-data", "data", "--eval-data", "dev", "--out-dir", "out", "--compact-labels", "--halo"]
    with pytest.raises(SystemExit):
        colab_canary._parse_args(args)
    parsed, _, _ = colab_canary._parse_args([*args, "--constrain-legal-actions", "--loss", "kl"])
    assert parsed.compact_labels
