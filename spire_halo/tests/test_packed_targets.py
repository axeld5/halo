"""Verify lossless token records, integrity checks and bounded Blackwell runs."""

import hashlib

import pytest

from spire_halo.infra.gemma_scale import recipe
from spire_halo.infra.gemma_scale_job import command
from spire_halo.training.distill_targets import DistillExample
from spire_halo.training.packed_targets import PackedExamples, encode_block, load_packed

SOFT = DistillExample((7, 8), (9, 10), (9, 11), (0.75, 0.25))
HARD = DistillExample((0,), (8, 9))


def test_cache_round_trip(tmp_path):
    train = tmp_path / "source"
    train.write_bytes(b"source")
    cache = tmp_path / "targets.bin"
    cache.write_bytes(encode_block([SOFT, HARD]) + encode_block([HARD]))
    files = {f.name: {"sha256": hashlib.sha256(f.read_bytes()).hexdigest()} for f in (train, cache)}
    view = {"files": files, "train": train.name, "retained": 3, "soft": 1, "tokens": 10}
    targets = load_packed(train, cache, view)
    assert list(targets.examples) == [SOFT, HARD, HARD]
    assert targets.single_token_rows == 1 and targets.fallback_rows == 2
    assert list(targets.examples.lengths) == [4, 3, 3]
    with pytest.raises(ValueError, match="coverage"):
        load_packed(train, cache, view | {"tokens": 9})
    cache.write_bytes(encode_block([SOFT]))
    with pytest.raises(ValueError, match="cache changed"):
        load_packed(train, cache, view)
    train.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source KL"):
        load_packed(train, cache, view)


def test_malformed_cache():
    data = encode_block([HARD])
    for malformed in (data[:-1], data + b"x", data[:8] + b"\x01" + data[9:], b""):
        with pytest.raises(ValueError):
            PackedExamples(malformed, 1)


@pytest.mark.parametrize(("name", "steps", "last"), [("nested_180000", 11250, 16), ("nested_595579", 37224, 11)])
def test_long_plans(name, steps, last):
    cfg = recipe(name, "kl", 1, microbatch=8, sort_within_update=True)
    assert (cfg["steps"], cfg["last_update"]) == (steps, last)
    args = command(cfg, "train", "dev", "out", None)
    assert args[args.index("--packed-plan") + 1] == "out/plan.json"
    assert "--halo" in args and "--sort-within-update" in args
    for loss, epochs, batch in [("ce", 1, 8), ("kl", 2, 8), ("kl", 1, 4)]:
        with pytest.raises(ValueError, match="Long plans"):
            recipe(name, loss, epochs, microbatch=batch, sort_within_update=True)
