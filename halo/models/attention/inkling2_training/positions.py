"""The near kernels read the start of each query's document."""

import triton
import triton.language as tl


@triton.jit
def document_start(First, batch, rows, length, ZERO_START: tl.constexpr):
    if ZERO_START:
        return tl.full(rows.shape, 0, tl.int32)
    return tl.load(First + batch * length + rows, rows < length, other=0)
