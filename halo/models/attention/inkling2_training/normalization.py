"""The forward and backward range checks bound the rounding error in the softmax normalization."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["QROWS", "KROWS"], do_not_specialize_on_alignment=["QROWS", "KROWS"])
def _range_flag(
    Q,
    K,
    V,
    X,
    W,
    S,
    Flag,
    QROWS,
    KROWS,
    D: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    BOUND: tl.constexpr,
    M: tl.constexpr,
):
    pid = tl.program_id(0)
    nq = tl.cdiv(QROWS, M)
    nk = tl.cdiv(KROWS, M)
    if pid < nq:
        row = pid * M + tl.arange(0, M)
        q = tl.load(Q + row[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :], row[:, None] < QROWS, other=0.0).to(
            tl.float32
        )
        s = tl.load(S + row, row < QROWS, other=0.0).to(tl.float32)
        acceptable = (tl.sum(q * q, 1) <= (BOUND / 4) * (D**0.5)) & (tl.abs(s) <= BOUND / 2)
        x = tl.load(X + row[:, None].to(tl.int64) * R + tl.arange(0, R)[None, :], row[:, None] < QROWS, other=0.0).to(
            tl.float32
        )
        acceptable &= tl.sum(x * x, 1) <= BOUND / 4
        bad = tl.sum((~acceptable).to(tl.int32), 0) != 0
    elif pid < nq + nk:
        row = (pid - nq) * M + tl.arange(0, M)
        offsets = row[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :]
        k = tl.load(K + offsets, row[:, None] < KROWS, other=0.0).to(tl.float32)
        v = tl.load(V + offsets, row[:, None] < KROWS, other=0.0).to(tl.float32)
        acceptable = (tl.sum(k * k, 1) <= (BOUND / 4) * (D**0.5)) & (
            tl.sum((~(tl.abs(v) <= BOUND * BOUND)).to(tl.int32), 1) == 0
        )
        bad = tl.sum((~acceptable).to(tl.int32), 0) != 0
    else:
        flat = (pid - nq - nk) * (M * R) + tl.arange(0, M * R)
        w = tl.load(W + flat, flat < R * E, other=0.0).to(tl.float32)
        bad = tl.sum((~(tl.abs(w) <= (BOUND / (4 * R)) ** 0.5)).to(tl.int32), 0) != 0
    tl.atomic_or(Flag, 1, mask=bad, sem="relaxed")


def normalization_bound():
    return torch.finfo(torch.bfloat16).eps / (64 * torch.finfo(torch.float32).eps)


def is_normalization_safe(q, k, v, x, w, s):
    bound = normalization_bound()
    width, features, extent = q.shape[-1], w.shape[0], w.shape[1]
    query_rows, key_rows = q.numel() // width, k.numel() // width
    block = 16
    programs = triton.cdiv(query_rows, block) + triton.cdiv(key_rows, block) + triton.cdiv(w.numel(), block * features)
    flag = torch.zeros((), device=q.device, dtype=torch.int32)
    _range_flag[(programs,)](q, k, v, x, w, s, flag, query_rows, key_rows, width, features, extent, bound, block)
    return flag.item() == 0


@triton.jit(do_not_specialize=["N"], do_not_specialize_on_alignment=["N"])
def _adjoint_flag(U, Flag, N, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    indices = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(U + indices, indices < N, other=0.0).to(tl.float32)
    bad = tl.sum((~(tl.abs(values) <= LIMIT)).to(tl.int32), 0) != 0
    tl.atomic_or(Flag, 1, mask=bad, sem="relaxed")


def is_upstream_safe(upstream):
    limit = normalization_bound() ** 2
    flag = torch.zeros((), device=upstream.device, dtype=torch.int32)
    block = 1024
    _adjoint_flag[(triton.cdiv(upstream.numel(), block),)](upstream, flag, upstream.numel(), limit, block)
    return flag.item() == 0
