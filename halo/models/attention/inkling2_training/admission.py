"""The B300 backend and route logs belong to the registered Inkling 2 attention entry."""

import functools

import torch

from halo.hardware import detect_gpu_model
from halo.log import info_logger
from halo.models.attention.inkling2_training.distant import get_distant_interface

logger = info_logger(__name__)

_POSITION_DTYPES = frozenset(
    (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.uint16, torch.uint32, torch.uint64)
)
stock_reasons: set[tuple[str, str]] = set()
served_routes: set[tuple[str, str, str]] = set()


@functools.cache
def get_training_backend(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (10, 3) or detect_gpu_model() != "B300":
        return None
    interface = get_distant_interface()
    if interface is None:
        return None
    from halo.models.attention.inkling2_training import dispatch  # noqa: PLC0415

    return dispatch, interface


def supports_positions(positions, device, batch, length):
    return positions is None or (
        positions.device == device
        and positions.layout == torch.strided
        and positions.dtype in _POSITION_DTYPES
        and tuple(positions.shape) in ((length,), (1, length), (batch, length))
    )


def log_stock(reason, surface, length, batch):
    key = (reason, surface)
    if key not in stock_reasons:
        stock_reasons.add(key)
        logger.info(
            "Inkling 2 attention used stock for %s at length %d, batch %d (%s).", surface, length, batch, reason
        )


def log_served(surface, length, batch, layout, form):
    key = (surface, form, layout)
    if key not in served_routes:
        served_routes.add(key)
        logger.info(
            "Inkling 2 attention served %s at length %d, batch %d, layout %s, form %s.",
            surface,
            length,
            batch,
            layout,
            form,
        )
