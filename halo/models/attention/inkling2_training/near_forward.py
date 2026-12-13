"""Each query tile combines its biased key band with any distant real-key partial."""

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.models.attention.inkling2_training.positions import document_start
from halo.models.attention.inkling2_training.sink import key_share_fraction


@triton.jit
def _visit(
    Plane,
    K,
    V,
    KD,
    VD,
    q,
    first,
    plane_row,
    rows,
    batch,
    kv_head,
    tile,
    top,
    mass,
    acc,
    N,
    HK: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    BN: tl.constexpr,
    INTERIOR: tl.constexpr,
):
    cols = tile * BN + tl.arange(0, BN)
    distance = rows[:, None] - cols[None, :]
    if INTERIOR:
        keys = KD.load([(batch * N + tile * BN).to(tl.int32), kv_head * D])
        values = VD.load([(batch * N + tile * BN).to(tl.int32), kv_head * D])
        bias = tl.load(Plane + plane_row[:, None] * E + distance)
        scores = (tl.dot(q, tl.trans(keys)) * SCALE + bias) * 1.4426950408889634
    else:
        allowed = (
            (rows[:, None] < N)
            & (cols[None, :] < N)
            & (distance >= 0)
            & (distance < E)
            & (cols[None, :] >= first[:, None])
        )
        ptrs = ((batch.to(tl.int64) * N + cols) * HK + kv_head)[:, None] * D + tl.arange(0, D)[None, :]
        keys = tl.load(K + ptrs, cols[:, None] < N, other=0.0)
        values = tl.load(V + ptrs, cols[:, None] < N, other=0.0)
        bias = tl.load(Plane + plane_row[:, None] * E + distance, allowed, other=0.0).to(tl.float32)
        scores = tl.where(allowed, (tl.dot(q, tl.trans(keys)) * SCALE + bias) * 1.4426950408889634, -float("inf"))
    new_top = tl.maximum(top, tl.max(scores, axis=1))
    alpha = tl.exp2(top - new_top)
    mass *= alpha
    acc *= alpha[:, None]
    weights = tl.exp2(scores - new_top[:, None])
    mass += tl.sum(weights, axis=1)
    acc = tl.dot(weights.to(values.dtype), values, acc)
    return new_top, mass, acc


@triton.jit(do_not_specialize=["N", "START", "SPAN"], do_not_specialize_on_alignment=["N", "START", "SPAN"])
def _scan(
    Q,
    K,
    V,
    KD,
    VD,
    Plane,
    Sink,
    First,
    Out,
    LSE,
    KeyOut,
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
    ZERO_START: tl.constexpr,
    HAS_FAR: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    SAVE_KEY: tl.constexpr,
    KEY_FLOOR: tl.constexpr,
):
    row0 = tl.program_id(0) * BM + START
    owner = tl.program_id(1)
    batch, head = owner // H, owner % H
    kv_head = head // (H // HK)
    rows = row0 + tl.arange(0, BM)
    flat = (batch.to(tl.int64) * N + rows) * H + head
    plane_row = (batch.to(tl.int64) * SPAN + rows - START) * H + head
    first = document_start(First, batch, rows, N, ZERO_START)
    ptrs = flat[:, None] * D + tl.arange(0, D)[None, :]
    q = tl.load(Q + ptrs, rows[:, None] < N, other=0.0)
    top = tl.full((BM,), KEY_FLOOR * 1.4426950408889634, tl.float32)
    mass = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, D), 0.0, tl.float32)
    if HAS_FAR:
        far = tl.load(LSE + flat, rows < N, other=-float("inf")) * 1.4426950408889634
        top = tl.maximum(top, far)
        weight = tl.where(far == -float("inf"), 0.0, 1.0)
        mass = weight
        partial = tl.load(Out + ptrs, ((rows < N) & (far != -float("inf")))[:, None], other=0.0)
        acc = partial.to(tl.float32) * weight[:, None]

    low = tl.maximum(tl.min(first, axis=0), row0 - E + 1) // BN
    end = tl.cdiv(tl.maximum(0, tl.minimum(N, row0 + BM)), BN)
    begin_full = end
    end_full = end
    if row0 + BM <= N:
        upper = tl.maximum(0, tl.minimum(end, (row0 + 1) // BN))
        lower = tl.cdiv(tl.maximum(tl.max(first, axis=0), row0 + BM - E), BN)
        begin_full = tl.minimum(upper, tl.maximum(low, lower))
        end_full = tl.maximum(begin_full, upper)
    for tile in range(low, begin_full):
        top, mass, acc = _visit(
            Plane,
            K,
            V,
            KD,
            VD,
            q,
            first,
            plane_row,
            rows,
            batch,
            kv_head,
            tile,
            top,
            mass,
            acc,
            N,
            HK,
            D,
            E,
            SCALE,
            BN,
            False,
        )
    for tile in range(begin_full, end_full):
        top, mass, acc = _visit(
            Plane,
            K,
            V,
            KD,
            VD,
            q,
            first,
            plane_row,
            rows,
            batch,
            kv_head,
            tile,
            top,
            mass,
            acc,
            N,
            HK,
            D,
            E,
            SCALE,
            BN,
            True,
        )
    for tile in range(end_full, end):
        top, mass, acc = _visit(
            Plane,
            K,
            V,
            KD,
            VD,
            q,
            first,
            plane_row,
            rows,
            batch,
            kv_head,
            tile,
            top,
            mass,
            acc,
            N,
            HK,
            D,
            E,
            SCALE,
            BN,
            False,
        )

    denominator = tl.where(mass > 0.0, mass, 1.0)
    log_mass = tl.where(mass > 0.0, (top + tl.log2(denominator)) * 0.6931471805599453, -float("inf"))
    sink = tl.load(Sink + flat, rows < N, other=0.0).to(tl.float32)
    share = key_share_fraction(log_mass - sink)
    key_output = (acc / denominator[:, None]).to(tl.bfloat16)
    if SAVE_KEY:
        tl.store(KeyOut + ptrs, key_output, rows[:, None] < N)
    tl.store(Out + ptrs, key_output.to(tl.float32) * share[:, None], rows[:, None] < N)
    if WRITE_LSE:
        tl.store(LSE + flat, log_mass, rows < N)


def forward_band(q, k, v, plane, sink, first, out, lse, start, span, has_far, write_lse, key_output, key_floor):
    """Write one query slab into the output and the requested checkpoint state."""
    batch, length, heads, width = q.shape
    kv_heads = k.shape[2]
    shape = [batch * length, kv_heads * width]
    kd, vd = (TensorDescriptor(t.view(*shape), shape, [kv_heads * width, 1], [64, width]) for t in (k, v))
    _scan[(triton.cdiv(span, 64), batch * heads)](
        q,
        k,
        v,
        kd,
        vd,
        plane,
        sink,
        first,
        out,
        lse,
        out if key_output is None else key_output,
        length,
        start,
        span,
        heads,
        kv_heads,
        width,
        plane.shape[-1],
        width**-0.5,
        64,
        64,
        first.shape[1] == 0,
        has_far,
        write_lse,
        key_output is not None,
        key_floor,
        num_warps=4,
        num_stages=2,
        num_ctas=1,
    )
