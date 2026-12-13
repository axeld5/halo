"""Read immutable pretokenized KL blocks with one byte buffer and a compact random access index."""

import hashlib
import struct
from array import array
from collections.abc import Sequence
from pathlib import Path

from spire_halo.scripts.stage_modal_dataset import sha256_file
from spire_halo.training.distill_targets import DistillExample, DistillTargets

BLOCK = struct.Struct("<II")
ENTRY = struct.Struct("<IIH")
HEADER = struct.Struct("<HHHd")


class PackedExamples(Sequence[DistillExample]):
    def __init__(self, data: bytes, count: int):
        self.data = data
        self.offsets = array("Q")
        self.lengths = array("H")
        self.soft = 0
        pos = 0
        while pos < len(data):
            if len(data) - pos < BLOCK.size:
                raise ValueError("Incomplete block header")
            size, block_bytes = BLOCK.unpack_from(data, pos)
            pos += BLOCK.size
            start = pos + size * ENTRY.size
            end = pos + block_bytes
            if not 0 < size <= 4096 or end > len(data) or start >= end:
                raise ValueError("Invalid cache block")
            cursor = start
            for j in range(size):
                offset, nbytes, length = ENTRY.unpack_from(data, pos + j * ENTRY.size)
                if cursor != start + offset or cursor + nbytes > end or nbytes < HEADER.size:
                    raise ValueError("Inconsistent cache offsets")
                p, r, a, weight = HEADER.unpack_from(data, cursor)
                if (
                    not 0 < p <= 4096
                    or not r
                    or p + r != length
                    or weight != 1
                    or nbytes != HEADER.size + length * 4 + a * 12
                ):
                    raise ValueError("Invalid cache record")
                self.soft += int(a > 0)
                self.offsets.append(cursor)
                self.lengths.append(length)
                cursor += nbytes
            if cursor != end:
                raise ValueError("Unexpected trailing cache bytes")
            pos = end
        if len(self) != count:
            raise ValueError("Unexpected row count")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        pos = self.offsets[index]
        p, r, a, w = HEADER.unpack_from(self.data, pos)
        ids = struct.unpack_from(f"<{p + r + a}I{a}d", self.data, pos + HEADER.size)
        return DistillExample(ids[:p], ids[p : p + r], ids[p + r : p + r + a], ids[p + r + a :], w)


def load_packed(train: Path, cache: Path, spec: dict) -> DistillTargets:
    if sha256_file(train) != spec["files"][spec["train"]]["sha256"]:
        raise ValueError("Source KL file changed")
    data = cache.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["files"]["targets.bin"]["sha256"]:
        raise ValueError("Token cache changed")
    examples = PackedExamples(data, spec["retained"])
    if examples.soft != spec["soft"] or sum(examples.lengths) != spec["tokens"]:
        raise ValueError("Unexpected token coverage")
    return DistillTargets(examples, examples.soft, len(examples) - examples.soft)


def encode_block(rows):
    """Encode one block without loss of precision in the teacher distribution."""
    if not 0 < len(rows) <= 4096:
        raise ValueError("Invalid cache block size")
    index, data = bytearray(), bytearray()
    for example in rows:
        prompt, reply, actions = example.prompt_ids, example.reply_ids, example.action_token_ids
        length = len(prompt) + len(reply)
        offset = len(data)
        data.extend(HEADER.pack(len(prompt), len(reply), len(actions), example.sample_weight))
        data.extend(
            struct.pack(f"<{length + len(actions)}I{len(actions)}d", *prompt, *reply, *actions, *example.teacher_probs)
        )
        index.extend(ENTRY.pack(offset, len(data) - offset, length))
    return BLOCK.pack(len(rows), len(index) + len(data)) + index + data
