"""FlashAttention follows the deterministic setting shared with transformers."""

import os

FLASH_ATTENTION_DETERMINISTIC_ENV = "FLASH_ATTENTION_DETERMINISTIC"


def flash_attention_deterministic() -> bool:
    """Return whether transformers requests deterministic FlashAttention."""
    return os.environ.get(FLASH_ATTENTION_DETERMINISTIC_ENV, "0") == "1"
