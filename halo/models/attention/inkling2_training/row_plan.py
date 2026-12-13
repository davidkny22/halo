"""A row plan records document starts and the distant causal triangles for one batch."""

from typing import NamedTuple

import numpy as np
import torch

from halo.models.segment_markers import positions_restart


class DistantSegment(NamedTuple):
    row: int
    query_start: int
    query_end: int
    key_start: int
    key_end: int

    def slices(self):
        return (
            slice(self.row, self.row + 1),
            slice(self.query_start, self.query_end),
            slice(self.key_start, self.key_end),
        )


class RowPlan(NamedTuple):
    first: torch.Tensor
    segments: tuple[DistantSegment, ...]

    def stock_positions(self):
        """Recover the saved reset markers for a stock backward."""
        if self.first.shape[1] == 0:
            return None
        columns = torch.arange(self.first.shape[1], dtype=self.first.dtype, device=self.first.device)
        return (self.first != columns).to(torch.uint8)


class BatchPlan(NamedTuple):
    together: RowPlan
    single: RowPlan

    @property
    def packed(self):
        return self.single.first.shape[1] != 0


def _distant_segments(host, extent):
    segments = []
    for row, positions in enumerate(host):
        boundaries = np.r_[0, np.flatnonzero(positions[1:] == 0) + 1, len(positions)]
        for index in np.flatnonzero(np.diff(boundaries) > extent):
            start = int(boundaries[index])
            stop = int(boundaries[index + 1])
            segments.append(DistantSegment(row, start + extent, stop, start, stop - extent))
    return tuple(segments)


def build_row_plan(positions, window, batch, length, extent, device):
    """Prepare the unpadded row layouts. A multirow batch containing a restart stays on stock."""
    if positions is None:
        positions = torch.arange(length, device=device).unsqueeze(0)
    elif positions.ndim == 1:
        positions = positions.unsqueeze(0)
    host = None
    if window is None and length > extent:
        host = positions.detach().cpu().numpy()
        packed = bool(np.any(host[:, 1:] == 0))
    else:
        packed = positions_restart(positions)
    if packed and batch != 1:
        return None
    segments = () if host is None else _distant_segments(host, extent)
    if packed:
        columns = torch.arange(length, device=device, dtype=torch.int32)
        first = torch.where(positions == 0, columns, 0).cummax(dim=1).values.contiguous()
    else:
        first = torch.empty((positions.shape[0], 0), dtype=torch.int32, device=device)
    if batch == 1:
        row = RowPlan(first, segments)
        return BatchPlan(row, row)

    single = RowPlan(first[:1], tuple(seg for seg in segments if seg.row == 0))
    if positions.shape[0] == 1:
        first = first.expand(batch, -1).contiguous()
        segments = tuple(seg._replace(row=index) for index in range(batch) for seg in segments)
    return BatchPlan(RowPlan(first, segments), single)
