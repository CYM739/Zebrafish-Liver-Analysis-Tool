"""Lightweight GPU/CPU/RAM hardware telemetry for the web UI monitor bar.

Uses ``nvidia-ml-py`` (NVML) for NVIDIA GPUs and ``psutil`` for CPU/RAM.
Both dependencies and hardware sensors are optional at runtime: if a host has
no NVIDIA GPU or the OS does not expose CPU temperature (typical on Windows),
the corresponding fields gracefully report ``None`` without raising.
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

log = logging.getLogger(__name__)

_BYTES_PER_GIB = 1024 ** 3
_CPU_TEMP_SENSOR_KEYS = ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz")


@dataclass(frozen=True)
class HardwareMonitorConfig:
    """Validated settings for the UI hardware monitor strip."""

    enabled: bool = True
    poll_interval_s: float = 3.0
    gpu_temp_warn_c: float = 72.0
    gpu_temp_hot_c: float = 80.0
    cpu_temp_warn_c: float = 75.0
    cpu_temp_hot_c: float = 85.0

    def __post_init__(self) -> None:
        if self.poll_interval_s <= 0:
            raise ValueError("hardware_monitor.poll_interval_s must be positive")
        if self.gpu_temp_warn_c >= self.gpu_temp_hot_c:
            raise ValueError("hardware_monitor.gpu_temp_warn_c must be < gpu_temp_hot_c")
        if self.cpu_temp_warn_c >= self.cpu_temp_hot_c:
            raise ValueError("hardware_monitor.cpu_temp_warn_c must be < cpu_temp_hot_c")

    @classmethod
    def from_app_config(cls, app_cfg: dict[str, Any]) -> "HardwareMonitorConfig":
        raw = app_cfg.get("hardware_monitor") or {}
        if not isinstance(raw, dict):
            raise ValueError("app.hardware_monitor must be a mapping")
        return cls(
            enabled=bool(raw.get("enabled", True)),
            poll_interval_s=float(raw.get("poll_interval_s", 3.0)),
            gpu_temp_warn_c=float(raw.get("gpu_temp_warn_c", 72.0)),
            gpu_temp_hot_c=float(raw.get("gpu_temp_hot_c", 80.0)),
            cpu_temp_warn_c=float(raw.get("cpu_temp_warn_c", 75.0)),
            cpu_temp_hot_c=float(raw.get("cpu_temp_hot_c", 85.0)),
        )


@dataclass(frozen=True)
class GpuTelemetry:
    index: int
    name: str
    temp_c: float | None
    util_pct: float | None
    vram_used_gb: float | None
    vram_total_gb: float | None
    power_w: float | None
    power_limit_w: float | None


@dataclass(frozen=True)
class CpuTelemetry:
    util_pct: float
    ram_used_gb: float
    ram_total_gb: float
    ram_pct: float
    temp_c: float | None = None


@dataclass(frozen=True)
class HardwareSnapshot:
    gpus: tuple[GpuTelemetry, ...]
    cpu: CpuTelemetry | None
    captured_at: float


class GpuProbe(Protocol):
    def read(self) -> tuple[GpuTelemetry, ...]: ...


class CpuProbe(Protocol):
    def read(self) -> CpuTelemetry | None: ...


def _safe_nvml_call(fn: Callable[[], Any], default: Any = None) -> Any:
    """Call an optional NVML getter; some GPUs do not support every metric (e.g. power)."""
    try:
        return fn()
    except Exception:
        return default


class NvmlGpuProbe:
    """Direct NVML telemetry probe (avoids spawning nvidia-smi subprocesses)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._nvml: Any = None
        self._initialized = False
        self._disabled = False

    def _ensure_init(self) -> bool:
        if self._initialized:
            return True
        if self._disabled:
            return False
        try:
            import pynvml  # provided by nvidia-ml-py
        except ImportError:
            log.info("GPU monitor disabled: nvidia-ml-py is not installed")
            self._disabled = True
            return False
        try:
            pynvml.nvmlInit()
        except Exception as exc:
            log.info("GPU monitor disabled: NVML initialization failed (%s)", exc)
            self._disabled = True
            return False
        self._nvml = pynvml
        self._initialized = True
        atexit.register(self.close)
        return True

    def close(self) -> None:
        with self._lock:
            if self._initialized and self._nvml is not None:
                try:
                    self._nvml.nvmlShutdown()
                except Exception:
                    pass
                self._initialized = False

    def read(self) -> tuple[GpuTelemetry, ...]:
        with self._lock:
            if not self._ensure_init():
                return ()
            nvml = self._nvml
            try:
                count = int(nvml.nvmlDeviceGetCount())
            except Exception as exc:
                log.warning("NVML device enumeration failed: %s", exc)
                return ()

            out: list[GpuTelemetry] = []
            for idx in range(count):
                try:
                    handle = nvml.nvmlDeviceGetHandleByIndex(idx)
                    raw_name = nvml.nvmlDeviceGetName(handle)
                    name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
                except Exception as exc:
                    log.warning("NVML handle %d failed: %s", idx, exc)
                    continue

                temp = _safe_nvml_call(lambda h=handle: float(nvml.nvmlDeviceGetTemperature(h, nvml.NVML_TEMPERATURE_GPU)))
                util_obj = _safe_nvml_call(lambda h=handle: nvml.nvmlDeviceGetUtilizationRates(h))
                util_pct = float(util_obj.gpu) if util_obj is not None else None

                mem = _safe_nvml_call(lambda h=handle: nvml.nvmlDeviceGetMemoryInfo(h))
                vram_used_gb = round(mem.used / _BYTES_PER_GIB, 2) if mem is not None else None
                vram_total_gb = round(mem.total / _BYTES_PER_GIB, 2) if mem is not None else None

                power_mw = _safe_nvml_call(lambda h=handle: nvml.nvmlDeviceGetPowerUsage(h))
                limit_mw = _safe_nvml_call(lambda h=handle: nvml.nvmlDeviceGetEnforcedPowerLimit(h))
                power_w = round(power_mw / 1000.0, 1) if power_mw is not None else None
                power_limit_w = round(limit_mw / 1000.0, 1) if limit_mw is not None else None

                out.append(GpuTelemetry(
                    index=idx,
                    name=name,
                    temp_c=temp,
                    util_pct=util_pct,
                    vram_used_gb=vram_used_gb,
                    vram_total_gb=vram_total_gb,
                    power_w=power_w,
                    power_limit_w=power_limit_w,
                ))
            return tuple(out)


class PsutilCpuProbe:
    """Non-blocking CPU/RAM probe with best-effort CPU temperature (Linux/FreeBSD)."""

    def __init__(self) -> None:
        self._psutil: Any = None
        self._disabled = False
        self._primed = False

    def _ensure_import(self) -> bool:
        if self._psutil is not None:
            return True
        if self._disabled:
            return False
        try:
            import psutil
        except ImportError:
            log.info("CPU/RAM monitor disabled: psutil is not installed")
            self._disabled = True
            return False
        self._psutil = psutil
        # Prime cpu_percent so the first UI poll returns a real delta rather than 0.0.
        try:
            psutil.cpu_percent(interval=None)
            self._primed = True
        except Exception:
            pass
        return True

    def _read_cpu_temp(self) -> float | None:
        sensors_fn = getattr(self._psutil, "sensors_temperatures", None)
        if sensors_fn is None:
            return None
        try:
            readings = sensors_fn() or {}
        except Exception:
            return None
        for key in _CPU_TEMP_SENSOR_KEYS:
            entries = readings.get(key)
            if entries:
                temps = [e.current for e in entries if getattr(e, "current", None) is not None and e.current > 0]
                if temps:
                    return round(max(temps), 1)
        for entries in readings.values():
            temps = [e.current for e in entries if getattr(e, "current", None) is not None and e.current > 0]
            if temps:
                return round(max(temps), 1)
        return None

    def read(self) -> CpuTelemetry | None:
        if not self._ensure_import():
            return None
        psutil = self._psutil
        try:
            util_pct = float(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            return CpuTelemetry(
                util_pct=round(util_pct, 1),
                ram_used_gb=round(vm.used / _BYTES_PER_GIB, 1),
                ram_total_gb=round(vm.total / _BYTES_PER_GIB, 1),
                ram_pct=round(float(vm.percent), 1),
                temp_c=self._read_cpu_temp(),
            )
        except Exception as exc:
            log.warning("CPU/RAM telemetry read failed: %s", exc)
            return None


def temp_level(temp_c: float | None, warn_c: float, hot_c: float) -> str:
    """Classify a temperature reading into 'ok', 'warn', 'hot', or 'na'."""
    if temp_c is None:
        return "na"
    if temp_c >= hot_c:
        return "hot"
    if temp_c >= warn_c:
        return "warn"
    return "ok"


class HardwareMonitor:
    """Coordinates GPU and CPU/RAM probes into a single UI-ready snapshot."""

    def __init__(
        self,
        config: HardwareMonitorConfig | None = None,
        gpu_probe: GpuProbe | None = None,
        cpu_probe: CpuProbe | None = None,
    ) -> None:
        self.config = config or HardwareMonitorConfig()
        self._gpu_probe = gpu_probe if gpu_probe is not None else NvmlGpuProbe()
        self._cpu_probe = cpu_probe if cpu_probe is not None else PsutilCpuProbe()

    def snapshot(self) -> HardwareSnapshot:
        if not self.config.enabled:
            return HardwareSnapshot(gpus=(), cpu=None, captured_at=time.time())
        gpus = self._gpu_probe.read()
        cpu = self._cpu_probe.read()
        return HardwareSnapshot(gpus=gpus, cpu=cpu, captured_at=time.time())
