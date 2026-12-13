"""The sink shares the softmax mass with the real keys and contributes its own gradient."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def key_share_fraction(logit):
    return tl.math.div_rn(1.0, 1.0 + libdevice.exp(-logit))


@triton.jit(do_not_specialize=["ROWS"], do_not_specialize_on_alignment=["ROWS"])
def _key_gate_terms(
    KeyOut, U, Sink, LK, Scaled, DL, Delta, DSink, ROWS, D: tl.constexpr, M: tl.constexpr, KEEP_DL: tl.constexpr
):
    rows = tl.program_id(0) * M + tl.arange(0, M)
    ix = rows[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :]
    o = tl.load(KeyOut + ix, rows[:, None] < ROWS, other=0.0).to(tl.float32)
    u = tl.load(U + ix, rows[:, None] < ROWS, other=0.0).to(tl.float32)
    lk = tl.load(LK + rows, rows < ROWS, other=-float("inf"))
    s = tl.load(Sink + rows, rows < ROWS, other=0.0).to(tl.float32)
    a = key_share_fraction(lk - s)
    scaled = (u * a[:, None]).to(tl.bfloat16)
    da = tl.sum(u * o, axis=1)
    dl = (da * (1.0 - a)) * a
    delta = tl.sum(scaled.to(tl.float32) * o, axis=1) - dl
    tl.store(Scaled + ix, scaled, rows[:, None] < ROWS)
    tl.store(Delta + rows, delta, rows < ROWS)
    tl.store(DSink + rows, -dl, rows < ROWS)
    if KEEP_DL:
        tl.store(DL + rows, dl, rows < ROWS)


def split_sink_gradient(key_output, upstream, sink, log_mass, has_distant):
    """Return the scaled upstream gradient, row correction, sink gradient and optional native log-mass gradient."""
    rows = sink.numel()
    width = upstream.shape[-1]
    scaled = torch.empty_like(upstream)
    delta = torch.empty_like(sink, dtype=torch.float32)
    sink_grad = torch.empty_like(sink)
    log_grad = torch.empty_like(delta) if has_distant else None
    _key_gate_terms[(triton.cdiv(rows, 16),)](
        key_output,
        upstream,
        sink,
        log_mass,
        scaled,
        delta if log_grad is None else log_grad,
        delta,
        sink_grad,
        rows,
        width,
        16,
        has_distant,
    )
    return scaled, delta, sink_grad, log_grad
