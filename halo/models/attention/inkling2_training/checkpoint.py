"""Checkpointed training attention retains the real-key context and its natural-log partition for backward."""

import torch
from torch.autograd.function import once_differentiable

from halo.models.attention.inkling2_training.distance_projection import finish_slab, project_slab
from halo.models.attention.inkling2_training.distant import (
    backward_distant,
    forward_distant,
    uses_early_distant_reverse,
)
from halo.models.attention.inkling2_training.near_forward import forward_band
from halo.models.attention.inkling2_training.near_reverse import backward_band
from halo.models.attention.inkling2_training.normalization import is_upstream_safe, normalization_bound
from halo.models.attention.inkling2_training.row_plan import RowPlan
from halo.models.attention.inkling2_training.sink import split_sink_gradient

_SLAB_EXTENTS = 16


def _forward(q, k, v, features, table, sink, first, segments, interface, record):
    length = q.shape[1]
    capacity = _SLAB_EXTENTS * table.shape[1]
    out = torch.empty_like(q)
    write_lse = record or bool(segments)
    log_mass = torch.empty_like(sink, dtype=torch.float32) if write_lse else sink
    if segments:
        forward_distant(interface, q, k, v, segments, out, log_mass)
    key_out = torch.empty_like(q) if record else None
    floor = -2 * normalization_bound()
    for start in range(0, length, capacity):
        end = min(start + capacity, length)
        plane = project_slab(features[:, start:end], table, capacity)
        forward_band(
            q, k, v, plane, sink, first, out, log_mass, start, end - start, bool(segments), write_lse, key_out, floor
        )
        del plane
    return out, key_out, log_mass


def _stock_adjoint(recover, operands, positions, upstream):
    with torch.enable_grad():
        leaves = tuple(t.detach().requires_grad_(True) for t in operands)
        out = recover(*leaves, positions)
        edge = torch.autograd.graph.get_gradient_edge(out)
        del out
        return torch.autograd.grad(edge, leaves, upstream, create_graph=False)


class _CheckpointAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, features, table, sink, first, segments, interface, recover):
        out, key_out, log_mass = _forward(q, k, v, features, table, sink, first, segments, interface, True)
        ctx.save_for_backward(q, k, v, features, table, sink, first, key_out, log_mass)
        ctx.segments, ctx.interface, ctx.recover = segments, interface, recover
        ctx.early = uses_early_distant_reverse(q, k, table, segments, _SLAB_EXTENTS * table.shape[1])
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, features, table, sink, first, key_out, log_mass = ctx.saved_tensors
        upstream = grad.contiguous()
        if not is_upstream_safe(upstream):
            positions = RowPlan(first, ctx.segments).stock_positions()
            ctx.maybe_clear_saved_tensors()
            del key_out, log_mass, first
            gradients = _stock_adjoint(ctx.recover, (q, k, v, features, table, sink), positions, upstream)
            return (*gradients, None, None, None, None)

        scaled, delta, dsink, log_grad = split_sink_gradient(key_out, upstream, sink, log_mass, bool(ctx.segments))
        del upstream
        if ctx.early:
            dq, dk, dv = (torch.zeros_like(t) for t in (q, k, v))
            backward_distant(
                ctx.interface, q, k, v, key_out, scaled, log_mass, log_grad, ctx.segments, dq, dk, dv, True
            )
        else:
            dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        batch, length = q.shape[:2]
        capacity = _SLAB_EXTENTS * table.shape[1]
        sole = batch == 1 and length <= capacity
        dx = torch.empty_like(features)
        dw = torch.empty_like(table) if sole else torch.zeros_like(table, dtype=torch.float32)
        for start in range(0, length, capacity):
            end = min(start + capacity, length)
            rows = features[:, start:end]
            plane = project_slab(rows, table, capacity)
            backward_band(q, k, v, plane, scaled, log_mass, delta, first, dq, dk, dv, start, end, ctx.early)
            finish_slab(rows, table, plane, dx[:, start:end], dw, capacity, sole)
            del plane
        if ctx.segments and not ctx.early:
            backward_distant(
                ctx.interface, q, k, v, key_out, scaled, log_mass, log_grad, ctx.segments, dq, dk, dv, False
            )
        return dq, dk, dv, dx, dw.to(table.dtype), dsink, None, None, None, None


def checkpoint_attention(q, k, v, features, table, sink, plan, interface, recover):
    """Compute an admitted attention call and its first-order derivatives for the trainable inputs."""
    operands = (q, k, v, features, table, sink)
    if torch.is_grad_enabled() and any(t.requires_grad for t in operands):
        leaves = tuple(t if t.requires_grad else t.detach().requires_grad_() for t in operands)
        return _CheckpointAttention.apply(*leaves, plan.first, plan.segments, interface, recover)
    with torch.set_grad_enabled(False):
        return _forward(*operands, plan.first, plan.segments, interface, False)[0]
