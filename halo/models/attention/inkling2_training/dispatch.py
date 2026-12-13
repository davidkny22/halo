"""Map public attention operands to the selected Blackwell call and evaluate the admitted batch form."""

import torch

from halo.models.attention.inkling2_training.checkpoint import checkpoint_attention
from halo.models.attention.inkling2_training.distance_projection import SLAB_EXTENTS
from halo.models.attention.inkling2_training.distant import uses_early_distant_reverse
from halo.models.attention.inkling2_training.normalization import is_normalization_safe


def map_operands(query, key, value, features, table, sinks):
    q, k, v = (t.transpose(1, 2).contiguous() for t in (query, key, value))
    return q, k, v, features.contiguous(), table, sinks.squeeze(-1).transpose(1, 2).contiguous()


def _aligned(tensor):
    return (
        tensor.data_ptr() % 16 == 0
        and tensor.stride(-1) == 1
        and all(
            size == 1 or (stride * tensor.element_size()) % 16 == 0
            for size, stride in zip(tensor.shape[:-1], tensor.stride()[:-1], strict=True)
        )
    )


def supports_storage(operands, plan, together):
    q, k, v, _, table, _ = operands
    if not _aligned(k) or not _aligned(v):
        return False
    physical = plan.together if together else plan.single
    if not physical.segments:
        return True
    # Token and head strides preserve the aligned base at every segment start.
    if not _aligned(q) or 0 in q.stride():
        return False
    if 0 in k.stride() or 0 in v.stride():
        physical_q = q if together else q[:1]
        physical_k = k if together else k[:1]
        return not uses_early_distant_reverse(
            physical_q, physical_k, table, physical.segments, SLAB_EXTENTS * table.shape[1]
        )
    return True


def run_batch(operands, plan, together, interface, positions, public_inputs, stock, recover):
    """Return the output and whether at least one physical call ran the training kernel."""
    q, k, v, features, table, sink = operands
    batch = q.shape[0]
    if batch == 1 or together:
        if not is_normalization_safe(*operands):
            return None, False
        return checkpoint_attention(*operands, plan.together, interface, recover), True

    outputs = []
    served = False
    stock_rows = None
    rows = zip(*(t.split(1, dim=0) for t in (q, k, v, features, sink)), strict=True)
    for index, (qr, kr, vr, xr, sr) in enumerate(rows):
        row = (qr, kr, vr, xr, table, sr)
        if is_normalization_safe(*row):
            outputs.append(checkpoint_attention(*row, plan.single, interface, recover))
            served = True
        else:
            if stock_rows is None:
                stock_rows = tuple(t.split(1, dim=0) for t in public_inputs)
            query, key, value, relative, sinks = (parts[index] for parts in stock_rows)
            row_positions = positions
            if positions is not None and positions.ndim == 2 and positions.shape[0] == batch:
                row_positions = positions[index : index + 1]
            outputs.append(stock(query, key, value, relative, table, sinks, row_positions))
    return torch.cat(outputs, dim=0), served
