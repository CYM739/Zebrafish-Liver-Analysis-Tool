"""Server-side storage for user-defined Advanced Settings presets.

Presets are grouped by scope ("<tab_prefix>:<profile>") and persisted as JSON so
they survive restarts and can be shared across a lab LAN.
"""
import json
import logging
import os
import tempfile
import threading
from pathlib import Path

log = logging.getLogger(__name__)
DEFAULT_PRESET = "__default__"
_DEFAULT_PATH = Path(__file__).parent / "presets.json"


class PresetStore:
    """Thread-safe JSON store for parameter presets, with atomic writes."""

    def __init__(self, path=_DEFAULT_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()

    def _read(self) -> dict[str, dict[str, dict]]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            log.error("Failed to read presets from %s: %s", self.path, e)
            return {}
        if not isinstance(data, dict):
            log.error("Invalid presets format in %s (expected JSON object)", self.path)
            return {}
        return data

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".presets_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self.path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def list_names(self, scope: str) -> list[str]:
        with self._lock:
            scoped = self._read().get(scope, {})
            return sorted(scoped.keys()) if isinstance(scoped, dict) else []

    def get(self, scope: str, name: str) -> dict | None:
        if not name or name == DEFAULT_PRESET:
            return None
        with self._lock:
            scoped = self._read().get(scope, {})
            return scoped.get(name) if isinstance(scoped, dict) else None

    def save(self, scope: str, name: str, values: dict) -> str:
        clean = (name or "").strip()
        if not clean or clean == DEFAULT_PRESET:
            raise ValueError("Preset name cannot be empty or reserved")
        with self._lock:
            data = self._read()
            scoped = data.setdefault(scope, {})
            scoped[clean] = values
            self._write(data)
        log.info("Saved preset '%s' for %s", clean, scope)
        return clean

    def delete(self, scope: str, name: str) -> bool:
        if not name or name == DEFAULT_PRESET:
            return False
        with self._lock:
            data = self._read()
            scoped = data.get(scope)
            if not isinstance(scoped, dict) or name not in scoped:
                return False
            del scoped[name]
            if not scoped:
                del data[scope]
            self._write(data)
        log.info("Deleted preset '%s' for %s", name, scope)
        return True
