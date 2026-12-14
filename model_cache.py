"""Centralized, thread-safe model cache with idle VRAM unloading.

Replaces per-profile ``@functools.cache`` decorators so that GPU models
(Cellpose-SAM, dhcl8881 ResNet/UNet) can be unloaded cleanly after a
configurable idle period, releasing both VRAM and host RAM.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from typing import Any, Callable, TypeVar

from torch_runtime import loaded_torch

log = logging.getLogger(__name__)
T = TypeVar("T")


def _release_cuda_memory() -> None:
    """Run garbage collection and return freed CUDA blocks to the driver.

    torch is only consulted if an analysis already imported it, and CUDA only if it was initialised:
    releasing must never be what loads either of them.
    """
    gc.collect()
    torch = loaded_torch()
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        ipc_collect = getattr(torch.cuda, "ipc_collect", None)
        if callable(ipc_collect):
            ipc_collect()


class ModelCache:
    """Thread-safe key-value cache for heavy ML models with explicit unload."""

    def __init__(
        self,
        release_fn: Callable[[], None] = _release_cuda_memory,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, Any] = {}
        self._last_used_at: float | None = None
        self._release_fn = release_fn
        self._clock = clock

    def get_or_load(self, key: str, loader: Callable[[], T]) -> T:
        """Return cached model for *key*, loading and caching it on first use."""
        with self._lock:
            if key in self._entries:
                self._last_used_at = self._clock()
                return self._entries[key]
            model = loader()
            self._entries[key] = model
            self._last_used_at = self._clock()
            return model

    def unload_all(self, reason: str = "idle") -> int:
        """Drop all cached model references and reclaim GPU/CPU memory."""
        with self._lock:
            count = len(self._entries)
            if count == 0:
                return 0
            keys = tuple(self._entries.keys())
            self._entries.clear()
            self._last_used_at = None
        self._release_fn()
        log.info("Unloaded %d cached model(s) (%s): %s", count, reason, ", ".join(keys))
        return count

    def loaded_keys(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._entries.keys())

    @property
    def last_used_at(self) -> float | None:
        with self._lock:
            return self._last_used_at


MODEL_CACHE = ModelCache()
