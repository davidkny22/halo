"""Full attention evaluates keys beyond the relative extent with the measured CuTe primitive."""

import functools
import hashlib
import inspect
from importlib.resources import files
from pathlib import Path

import torch


@functools.cache
def get_distant_interface():
    """Return the native interface when its source matches the qualified implementation."""
    try:
        from flash_attn.cute import interface  # noqa: PLC0415

        source = inspect.getsourcefile(interface)
        if source is None:
            return None
        expected = files(__package__).joinpath("flash_attention.sha256").read_text(encoding="ascii").strip()
        with Path(source).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
    except (ImportError, OSError):
        return None
    return interface if actual == expected else None


def forward_distant(interface, q, k, v, segments, out, log_mass):
    """Write the native context into its final query slice and record the natural-log mass."""
    log_mass.fill_(-torch.inf)
    for segment in segments:
        row, queries, keys = segment.slices()
        destination = out[row, queries]
        part, norm = interface._flash_attn_fwd(
            q[row, queries],
            k[row, keys],
            v[row, keys],
            softmax_scale=q.shape[-1] ** -0.5,
            causal=True,
            return_lse=True,
            out=destination,
            lse=None,
        )[:2]
        if part.data_ptr() != destination.data_ptr():
            raise RuntimeError("The distant attention forward must use its supplied output.")
        log_mass[row, queries] = norm.transpose(1, 2)


def uses_early_distant_reverse(q, k, table, segments, capacity):
    """Choose early placement when the measured native workspace reaches the cost of the live slab."""
    if q.shape[0] != 1 or len(segments) != 1:
        return False
    batch, length, heads, width = q.shape
    kv_heads = k.shape[2]
    features, extent = table.shape
    segment = segments[0]
    if (segment.query_start, segment.query_end, segment.key_start, segment.key_end) != (
        extent,
        length,
        0,
        length - extent,
    ):
        return False
    size = q.element_size()
    native = (size + 4) * width * (heads * (length - extent) + 2 * kv_heads * (length - extent))
    slab = size * batch * min(length, capacity) * heads * extent
    kv_margin = 2 * (4 - size) * batch * length * kv_heads * width
    tail = size * batch * (length % capacity) * heads * features + 8 * features * extent
    return native >= slab + kv_margin + tail


def backward_distant(interface, q, k, v, key_out, scaled, log_mass, log_grad, segments, dq, dk, dv, early):
    """Place the native gradients before the near pass or add them into the completed near gradients."""
    for segment in segments:
        row, queries, keys = segment.slices()
        targets = (dq[row, queries], dk[row, keys], dv[row, keys])
        q_dest, k_dest, v_dest = targets if early else (None, None, None)
        grads = interface._flash_attn_bwd(
            q[row, queries],
            k[row, keys],
            v[row, keys],
            key_out[row, queries],
            scaled[row, queries],
            log_mass[row, queries].transpose(1, 2).contiguous(),
            softmax_scale=q.shape[-1] ** -0.5,
            causal=True,
            deterministic=False,
            dq=q_dest,
            dk=k_dest,
            dv=v_dest,
            dlse=log_grad[row, queries].transpose(1, 2).contiguous(),
        )[:3]
        if early:
            if any(actual.data_ptr() != target.data_ptr() for actual, target in zip(grads, targets, strict=True)):
                raise RuntimeError("The distant attention backward must use its supplied gradient destinations.")
        else:
            for target, grad in zip(targets, grads, strict=True):
                target.add_(grad)
