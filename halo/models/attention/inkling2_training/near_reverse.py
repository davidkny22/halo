"""A key tile publishes each local score gradient for the query and distance adjoints."""

import triton
import triton.language as tl

from halo.models.attention.inkling2_training.positions import document_start


@triton.jit(do_not_specialize=["N", "START", "SPAN"], do_not_specialize_on_alignment=["N", "START", "SPAN"])
def _reverse_keys(
    Q,
    K,
    V,
    Plane,
    U,
    LSE,
    Delta,
    First,
    DK,
    DV,
    N,
    START,
    SPAN,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    ADD_EXISTING: tl.constexpr,
    ZERO_START: tl.constexpr,
):
    col0 = tl.program_id(0) * BN + tl.maximum(0, START - E + 1) // BN * BN
    owner = tl.program_id(1)
    batch, kv_head = owner // HK, owner % HK
    cols = col0 + tl.arange(0, BN)
    dims = tl.arange(0, D)
    key_row = (batch.to(tl.int64) * N + cols) * HK + kv_head
    ptrs = key_row[:, None] * D + dims[None, :]
    k = tl.load(K + ptrs, cols[:, None] < N, other=0.0)
    v = tl.load(V + ptrs, cols[:, None] < N, other=0.0)
    dk = tl.full((BN, D), 0.0, tl.float32)
    dv = tl.full((BN, D), 0.0, tl.float32)
    begin = tl.maximum(START, col0 // BM * BM)
    end = tl.minimum(START + SPAN, tl.minimum(N, col0 + BN + E - 1))
    for group in range(H // HK):
        head = kv_head * (H // HK) + group
        for row0 in range(begin, end, BM):
            rows = row0 + tl.arange(0, BM)
            flat = (batch.to(tl.int64) * N + rows) * H + head
            plane_row = (batch.to(tl.int64) * SPAN + rows - START) * H + head
            first = document_start(First, batch, rows, N, ZERO_START)
            q = tl.load(Q + flat[:, None] * D + dims[None, :], rows[:, None] < N, other=0.0)
            u = tl.load(U + flat[:, None] * D + dims[None, :], rows[:, None] < N, other=0.0)
            norm = tl.load(LSE + flat, rows < N, other=0.0)
            delta = tl.load(Delta + flat, rows < N, other=0.0)
            distance = rows[:, None] - cols[None, :]
            band = (distance >= 0) & (distance < E)
            physical = band & (rows[:, None] < N) & (cols[None, :] < N)
            keep = physical & (cols[None, :] >= first[:, None])
            bias = tl.load(Plane + plane_row[:, None] * E + distance, keep, other=0.0)
            score = tl.dot(q, tl.trans(k)) * SCALE + bias.to(tl.float32)
            probability = tl.exp(tl.where(keep, score - norm[:, None], -float("inf")))
            dp = tl.dot(u, tl.trans(v))
            ds = probability * (dp - delta[:, None])
            # Cross-document distances in the physical band must overwrite the old relative logits with zero.
            tl.store(Plane + plane_row[:, None] * E + distance, ds, physical)
            dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk)
            dv = tl.dot(tl.trans(probability.to(u.dtype)), u, dv)
    dk *= SCALE
    write = (cols >= tl.maximum(0, START - E + 1)) & (cols < START + SPAN)
    overlap = write if ADD_EXISTING else write & (cols < START)
    dk += tl.load(DK + ptrs, overlap[:, None], other=0.0).to(tl.float32)
    dv += tl.load(DV + ptrs, overlap[:, None], other=0.0).to(tl.float32)
    tl.store(DK + ptrs, dk, write[:, None])
    tl.store(DV + ptrs, dv, write[:, None])


@triton.jit(do_not_specialize=["SPAN"])
def _zero_missing(Plane, SPAN, START, H: tl.constexpr, E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(2) * BN + tl.arange(0, BN)
    owner = tl.program_id(1)
    flat = ((owner // H).to(tl.int64) * SPAN + rows) * H + owner % H
    tl.store(
        Plane + flat[:, None] * E + cols[None, :],
        0.0,
        (rows[:, None] < SPAN) & (cols[None, :] < E) & (cols[None, :] > START + rows[:, None]),
    )


@triton.jit(do_not_specialize=["N", "START", "SPAN"], do_not_specialize_on_alignment=["N", "START", "SPAN"])
def _query_from_adjoint(
    Plane,
    K,
    DQ,
    N,
    START,
    SPAN,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    ADD: tl.constexpr,
):
    q0 = START + tl.program_id(0) * BM
    owner = tl.program_id(1)
    b, h = owner // H, owner % H
    rows = q0 + tl.arange(0, BM)
    dims = tl.arange(0, D)
    zrow = (b.to(tl.int64) * SPAN + rows - START) * H + h
    acc = tl.full((BM, D), 0.0, tl.float32)
    begin = tl.maximum(0, q0 - E + 1) // BN * BN
    for k0 in range(begin, tl.minimum(N, q0 + BM), BN):
        cols = k0 + tl.arange(0, BN)
        dist = rows[:, None] - cols[None, :]
        allowed = (rows[:, None] < START + SPAN) & (cols[None, :] < N) & (dist >= 0) & (dist < E)
        ds = tl.load(Plane + zrow[:, None] * E + dist, allowed, other=0.0)
        key = ((b.to(tl.int64) * N + cols) * HK + h // (H // HK))[:, None] * D + dims[None, :]
        kv = tl.load(K + key, cols[:, None] < N, other=0.0)
        acc = tl.dot(ds, kv, acc)
    dst = ((b.to(tl.int64) * N + rows) * H + h)[:, None] * D + dims[None, :]
    acc *= D**-0.5
    if ADD:
        acc += tl.load(DQ + dst, rows[:, None] < START + SPAN, other=0.0)
    tl.store(DQ + dst, acc, rows[:, None] < START + SPAN)


def backward_band(q, k, v, plane, scaled, lse, delta, first, dq, dk, dv, start, end, native_first):
    """Publish the private slab gradients, contract dQ and clear the unused distance columns."""
    batch, length, heads, width = q.shape
    kv_heads, extent = k.shape[2], plane.shape[-1]
    span = end - start
    first_key_tile = max(0, start - extent + 1) // 64
    key_tiles = triton.cdiv(end, 64) - first_key_tile
    _reverse_keys[(key_tiles, batch * kv_heads, 1)](
        q,
        k,
        v,
        plane,
        scaled,
        lse,
        delta,
        first,
        dk,
        dv,
        length,
        start,
        span,
        heads,
        kv_heads,
        width,
        extent,
        width**-0.5,
        64,
        64,
        native_first,
        first.shape[1] == 0,
        num_warps=4,
        num_stages=1,
    )
    _query_from_adjoint[(triton.cdiv(span, 64), batch * heads)](
        plane, k, dq, length, start, span, heads, kv_heads, width, extent, 64, 64, native_first, num_warps=8
    )
    if start < extent:
        _zero_missing[(triton.cdiv(min(span, extent - start), 64), batch * heads, triton.cdiv(extent, 64))](
            plane, span, start, heads, extent, 64, 64
        )
