"""Halo accumulation windows retain their shuffled membership across epochs and resume."""

import pytest

from spire_halo.training.halo_distill import WindowSampler


def test_window_order_and_resume():
    torch = pytest.importorskip("torch")
    accelerate = pytest.importorskip("accelerate.data_loader")
    # Same shape as the matched training plans. The last update has 4 + 1 rows.
    lengths = [(i * 13) % 437 + 1 for i in range(22437)]
    generator = torch.Generator()
    sampler = torch.utils.data.RandomSampler(lengths, generator=generator)
    sampler.set_epoch = lambda epoch: generator.manual_seed(42 + epoch)
    ordered = WindowSampler(sampler, lengths, 16)
    assert len(ordered) == len(lengths)
    expected = accelerate.SeedableRandomSampler(lengths, data_seed=42)
    for epoch in (0, 1, 0):
        ordered.set_epoch(epoch)
        expected.set_epoch(epoch)
        actual, reference = list(ordered), list(expected)
        assert len(actual) == len(reference)
        for i in range(0, len(actual), 16):
            assert actual[i : i + 16] == sorted(reference[i : i + 16], key=lengths.__getitem__)
        ordered.set_epoch(epoch)
        batches = torch.utils.data.BatchSampler(ordered, batch_size=4, drop_last=False)
        skipped = accelerate.SkipBatchSampler(batches, skip_batches=250 * 4)
        assert [index for batch in skipped for index in batch] == actual[4000:]


def test_requires_epoch_support():
    with pytest.raises(ValueError, match="epoch"):
        WindowSampler(range(10), list(range(10)), 4)
