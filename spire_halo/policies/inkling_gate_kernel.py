"""One packed expert projection per row, with gate and up halves separated by WIDTH."""

import triton
import triton.language as tl


@triton.jit
def lookup(gate, up, left, right, out, n, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    offset = (i // WIDTH) * (2 * WIDTH) + i % WIDTH
    a = tl.load(gate + offset, valid, other=0).to(tl.uint16, bitcast=True).to(tl.int32)
    b = tl.load(up + offset, valid, other=0).to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(out + i, tl.load(left + a) * tl.load(right + b), valid)
