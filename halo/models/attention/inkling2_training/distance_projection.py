"""These projections map query features to relative logits and return the feature and table gradients."""

import torch
import triton
import triton.language as tl

SLAB_EXTENTS = 16


@triton.jit(do_not_specialize=["ROWS"], do_not_specialize_on_alignment=["ROWS"])
def _project(Rows, Weight, Plane, ROWS, R: tl.constexpr, E: tl.constexpr, BR: tl.constexpr, BE: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BE + tl.arange(0, BE)
    channels = tl.arange(0, R)
    x = tl.load(Rows + rows[:, None].to(tl.int64) * R + channels[None, :], rows[:, None] < ROWS, other=0.0)
    w = tl.load(Weight + channels[:, None] * E + cols[None, :])
    z = tl.dot(x, w)
    tl.store(Plane + rows[:, None].to(tl.int64) * E + cols[None, :], z, rows[:, None] < ROWS)


@triton.jit(do_not_specialize=["ROWS"], do_not_specialize_on_alignment=["ROWS"])
def _feature_grad(Plane, Weight, DR, ROWS, R: tl.constexpr, E: tl.constexpr, BR: tl.constexpr, BE: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    channels = tl.arange(0, R)
    acc = tl.full((BR, R), 0.0, tl.float32)
    for start in range(0, E, BE):
        cols = start + tl.arange(0, BE)
        p = tl.load(Plane + rows[:, None].to(tl.int64) * E + cols[None, :], rows[:, None] < ROWS, other=0.0)
        w = tl.load(Weight + channels[:, None] * E + cols[None, :])
        acc = tl.dot(p, tl.trans(w), acc)
    tl.store(DR + rows[:, None].to(tl.int64) * R + channels[None, :], acc, rows[:, None] < ROWS)


@triton.jit
def _partial_pointers(Plane, start, tile, channels, cols, E: tl.constexpr, BE: tl.constexpr):
    # A float spans two adjacent bf16 distance columns. Both belong to the same column tile.
    rows = start + 2 * channels[:, None] + cols[None, :] // (BE // 2)
    index = rows.to(tl.int64) * E + tile + 2 * (cols[None, :] % (BE // 2))
    return tl.cast(Plane + index, tl.pointer_type(tl.float32))


@triton.jit(do_not_specialize=["ROWS", "CHUNKS"], do_not_specialize_on_alignment=["ROWS", "CHUNKS"])
def _table_grad(
    Rows,
    Plane,
    DW,
    ROWS,
    CHUNKS,
    R: tl.constexpr,
    E: tl.constexpr,
    CHUNK: tl.constexpr,
    BR: tl.constexpr,
    BE: tl.constexpr,
    DIRECT: tl.constexpr,
):
    chunk = tl.program_id(0)
    tile = tl.program_id(1) * BE
    channels, cols = tl.arange(0, R), tl.arange(0, BE)
    start = chunk * CHUNK
    stop = tl.where(chunk + 1 == CHUNKS, ROWS, start + CHUNK)
    acc = tl.full((R, BE), 0.0, tl.float32)
    for base in range(start, stop, BR):
        rows = base + tl.arange(0, BR)
        rr = tl.load(Rows + rows[:, None].to(tl.int64) * R + channels[None, :], rows[:, None] < stop, other=0.0)
        gg = tl.load(Plane + rows[:, None].to(tl.int64) * E + tile + cols[None, :], rows[:, None] < stop, other=0.0)
        acc = tl.dot(tl.trans(rr), gg, acc)
    if DIRECT:
        tl.store(DW + channels[:, None] * E + tile + cols[None, :], acc)
    else:
        tl.store(_partial_pointers(Plane, start, tile, channels, cols, E, BE), acc)


@triton.jit(do_not_specialize=["CHUNKS"], do_not_specialize_on_alignment=["CHUNKS"])
def _fold(Plane, DW, CHUNKS, R: tl.constexpr, E: tl.constexpr, CHUNK: tl.constexpr, BE: tl.constexpr):
    tile = tl.program_id(0) * BE
    channels, cols = tl.arange(0, R), tl.arange(0, BE)
    acc = tl.full((R, BE), 0.0, tl.float32)
    for chunk in range(CHUNKS):
        acc += tl.load(_partial_pointers(Plane, chunk * CHUNK, tile, channels, cols, E, BE))
    tl.store(DW + channels[:, None] * E + tile + cols[None, :], acc)


def project_slab(rows, table, capacity):
    """Form the compact distance logits for the query rows in one slab."""
    batch, count, heads, width = rows.shape
    extent = table.shape[1]
    features = rows if count == capacity else rows.contiguous()
    plane = torch.empty((batch, count, heads, extent), dtype=rows.dtype, device=rows.device)
    if count == capacity:
        for row in range(batch):
            torch.mm(rows[row].reshape(-1, width), table, out=plane[row].view(count * heads, -1))
    else:
        count_flat = rows.numel() // width
        _project[(triton.cdiv(count_flat, 64), extent // 64)](
            features, table, plane, count_flat, width, extent, 64, 64, num_warps=4, num_stages=1
        )
    return plane


def finish_slab(rows, table, plane, feature_grad, table_grad, capacity, sole):
    """Consume the published distance gradients before their storage is reused for table reduction."""
    batch, count, heads, width = rows.shape
    extent = table.shape[1]
    if count == capacity:
        for row in range(batch):
            grad = plane[row].view(count * heads, -1)
            features = rows[row].reshape(count * heads, width)
            torch.mm(grad, table.T, out=feature_grad[row].view(count * heads, width))
            contribution = torch.mm(features.T, grad, out_dtype=torch.float32)
            if sole:
                table_grad.copy_(contribution)
            else:
                table_grad.add_(contribution)
        return

    features = rows.contiguous()
    count_flat = features.numel() // width
    chunks = max(1, count_flat // 2048)
    local_features = feature_grad if feature_grad.is_contiguous() else torch.empty_like(features)
    local_table = table_grad if sole else torch.empty_like(table, dtype=torch.float32)
    _feature_grad[(triton.cdiv(count_flat, 64),)](
        plane, table, local_features, count_flat, width, extent, 64, 64, num_warps=4
    )
    _table_grad[(chunks, extent // 64)](
        features,
        plane,
        local_table,
        count_flat,
        chunks,
        width,
        extent,
        2048,
        64,
        64,
        chunks == 1,
        num_warps=4,
        num_stages=1,
    )
    if chunks > 1:
        _fold[(extent // 64,)](plane, local_table, chunks, width, extent, 2048, 64, num_warps=4)
    if local_features.data_ptr() != feature_grad.data_ptr():
        feature_grad.copy_(local_features)
    if not sole:
        table_grad.add_(local_table)
