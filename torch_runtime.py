"""Lazy PyTorch access and CPU thread-pool limits.

Importing torch costs ~700 MB of committed memory (and torchvision, via torch._dynamo, more), and
initialising CUDA another ~400 MB, so nothing imports torch until an analysis that runs a model
needs it. Everything that needs torch goes through import_torch(), which also applies the
configured thread counts once.
"""
from __future__ import annotations

import functools
import importlib.metadata
import logging
import os
import re
import sys
import threading

log = logging.getLogger(__name__)
_lock = threading.Lock()
_configured = False
_UNKNOWN = object()


def configure_blas_env(app_cfg):
    """Cap OpenBLAS threads (numpy, scipy) before numpy is imported.

    OpenBLAS reserves ~29 MB per thread at import; the analyses only use it for tiny vectors, so
    more threads cost memory without speed. An OPENBLAS_NUM_THREADS already set by the user wins.
    """
    n = int(app_cfg.get("blas_threads", 1) or 0)
    if n > 0:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n))


def torch_threads(app_cfg):
    """torch CPU threads: app.torch_threads, or PyTorch's own default (physical cores) when 0/absent."""
    n = int(app_cfg.get("torch_threads", 0) or 0)
    if n > 0:
        return n
    try:
        import psutil
        return psutil.cpu_count(logical=False) or os.cpu_count() or 1
    except Exception:
        return os.cpu_count() or 1


def import_torch():
    """Import torch on first use and apply app.torch_threads / app.torch_interop_threads once."""
    global _configured
    import torch
    if _configured:
        return torch
    with _lock:
        if not _configured:
            from config import get_config
            app_cfg = get_config()["app"]
            n = torch_threads(app_cfg)
            if torch.get_num_threads() != n:
                torch.set_num_threads(n)
            interop = int(app_cfg.get("torch_interop_threads", 0) or 0)
            if interop > 0:
                try:  # only possible before any inter-op work has started
                    torch.set_num_interop_threads(interop)
                except RuntimeError as e:
                    log.debug("torch inter-op threads left unchanged: %s", e)
            _configured = True
            log.info("PyTorch loaded (%d CPU threads)", torch.get_num_threads())
    return torch


def loaded_torch():
    """torch if something already imported it, else None (never imports it)."""
    return sys.modules.get("torch")


def release_cuda_cache():
    """torch.cuda.empty_cache() if CUDA was ever initialised in this process; never imports torch."""
    torch = loaded_torch()
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def is_cuda_oom(exc):
    """True for torch.cuda.OutOfMemoryError (which can only be raised once torch is loaded)."""
    torch = loaded_torch()
    return torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError)


def device_name():
    """GPU the models run on, or None for the CPU: torch.cuda.get_device_name(0) if torch.cuda.is_available().

    Until torch is loaded the same answer comes from NVML (already used by the hardware monitor),
    so showing it does not cost a torch import. When NVML cannot answer unambiguously (several
    GPUs, CUDA_VISIBLE_DEVICES set, driver older than torch's CUDA, ...) torch is asked.
    """
    torch = loaded_torch()
    if torch is None:
        probed = _nvml_device_name()
        if probed is not _UNKNOWN:
            return probed
        torch = import_torch()
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


@functools.lru_cache(maxsize=1)
def _torch_cuda_version():
    """CUDA version torch was built for, e.g. 12060 for 2.11.0+cu126, without importing torch; None if CPU/unknown."""
    try:
        m = re.search(r"\+cu(\d+)(\d)$", importlib.metadata.version("torch"))
    except importlib.metadata.PackageNotFoundError:
        return None
    return int(m[1]) * 1000 + int(m[2]) * 10 if m else None


@functools.lru_cache(maxsize=1)
def _nvml_device_name():
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None or os.environ.get("CUDA_DEVICE_ORDER"):
        return _UNKNOWN
    built_for = _torch_cuda_version()
    if built_for is None:
        return _UNKNOWN
    try:
        import pynvml
    except ImportError:
        return _UNKNOWN
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError_LibraryNotFound:
        return None  # no NVIDIA driver: torch.cuda.is_available() is False too
    except Exception:
        return _UNKNOWN
    try:
        if pynvml.nvmlDeviceGetCount() != 1:
            return _UNKNOWN  # NVML (PCI) and CUDA (fastest first) may order several GPUs differently
        if pynvml.nvmlSystemGetCudaDriverVersion() < built_for:
            return _UNKNOWN
        name = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0))
        return name.decode("utf-8", errors="replace") if isinstance(name, bytes) else str(name)
    except Exception:
        return _UNKNOWN
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
