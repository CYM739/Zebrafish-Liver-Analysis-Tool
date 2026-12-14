"""Persistent run storage and single-worker background job queue for Gradio analyses.

Separates analysis execution and result persistence from browser WebSocket sessions so that:
- Reloading a tab or Edge sleeping a tab never loses in-progress or completed results.
- Closing the browser mid-run lets the server finish and pack the ZIP in the background.
- Concurrent submissions queue cleanly on a single FIFO worker (preventing GPU OOM).
- Running or queued jobs can be cancelled gracefully.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import queue
import re
import secrets
import shutil
import string
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

log = logging.getLogger(__name__)

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
TERMINAL_STATUSES = frozenset({"done", "failed", "cancelled", "interrupted"})
ACTIVE_STATUSES = frozenset({"queued", "running", "cancelling"})


class JobCancelled(Exception):
    """Raised inside a worker at safe checkpoints when a user cancels the job."""


_RECENT_LIST_DEFAULT = 20  # recent runs listed in the UI when max_saved_runs is 0 (no limit on disk)


@dataclasses.dataclass(frozen=True)
class JobConfig:
    """Validated configuration for RunStore and JobManager."""

    results_dir: Path = Path("runs")
    retention_hours: float = 72.0
    max_saved_runs: int = 20
    cleanup_inputs_after_run: bool = True
    poll_interval_s: float = 1.5
    max_browser_history: int = 10
    model_idle_unload_s: float = 300.0

    def __post_init__(self) -> None:
        if self.retention_hours < 0:  # 0 = keep runs regardless of age
            raise ValueError(f"retention_hours must be >= 0, got {self.retention_hours}")
        if self.max_saved_runs < 0:  # 0 = keep any number of runs
            raise ValueError(f"max_saved_runs must be >= 0, got {self.max_saved_runs}")
        if self.poll_interval_s < 0.2:
            raise ValueError(f"poll_interval_s must be >= 0.2, got {self.poll_interval_s}")
        if self.max_browser_history < 1:
            raise ValueError(f"max_browser_history must be >= 1, got {self.max_browser_history}")
        if self.model_idle_unload_s < 0:
            raise ValueError(f"model_idle_unload_s must be >= 0, got {self.model_idle_unload_s}")

    @classmethod
    def from_app_config(cls, app_cfg: dict[str, Any], base_dir: Path | None = None) -> JobConfig:
        raw_dir = Path(app_cfg.get("results_dir", "runs"))
        if not raw_dir.is_absolute() and base_dir is not None:
            raw_dir = base_dir / raw_dir
        # Backward compatibility if only result_retention_minutes is configured
        if "result_retention_hours" in app_cfg:
            retention_h = float(app_cfg["result_retention_hours"])
        elif "result_retention_minutes" in app_cfg:
            retention_h = float(app_cfg["result_retention_minutes"]) / 60.0
        else:
            retention_h = 72.0
        return cls(
            results_dir=raw_dir.resolve(),
            retention_hours=retention_h,
            max_saved_runs=int(app_cfg.get("max_saved_runs", 20)),
            cleanup_inputs_after_run=bool(app_cfg.get("cleanup_inputs_after_run", True)),
            poll_interval_s=float(app_cfg.get("job_poll_interval_s", 1.5)),
            max_browser_history=int(app_cfg.get("max_browser_history", 10)),
            model_idle_unload_s=float(app_cfg.get("model_idle_unload_s", 300.0)),
        )


def _valid_run_id(run_id: str | None) -> bool:
    return bool(run_id and isinstance(run_id, str) and _RUN_ID_RE.fullmatch(run_id))


def _stage_file(src: Path, dst_dir: Path) -> Path:
    """Link or copy an uploaded file into the run's private inputs folder."""
    dst = dst_dir / src.name
    stem, suffix = src.stem, src.suffix
    counter = 1
    while dst.exists():
        dst = dst_dir / f"{stem}_{counter}{suffix}"
        counter += 1
    try:
        os.link(src, dst)  # zero-copy on same volume
    except OSError:
        shutil.copy2(src, dst)
    return dst


class RunStore:
    """Disk-backed manifest & artifact storage under a dedicated root directory."""

    def __init__(self, cfg: JobConfig):
        self.cfg = cfg
        self.root = cfg.results_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._io_lock = threading.Lock()

    def browser_secret(self) -> str:
        """Stable secret for Gradio BrowserState so localStorage survives server restarts."""
        secret_path = self.root / ".browser_secret"
        with self._io_lock:
            if secret_path.exists():
                val = secret_path.read_text(encoding="utf-8").strip()
                if len(val) >= 16:
                    return val
            alphabet = string.ascii_letters + string.digits
            val = "".join(secrets.choice(alphabet) for _ in range(32))
            secret_path.write_text(val, encoding="utf-8")
            return val

    def run_dir(self, run_id: str) -> Path:
        if not _valid_run_id(run_id):
            raise ValueError(f"Invalid run_id: {run_id!r}")
        return self.root / run_id

    def manifest_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "manifest.json"

    def new_run_id(self) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{ts}_{secrets.token_hex(3)}"

    def create_run(
        self,
        tab_prefix: str,
        profile: str,
        input_jobs: list[tuple[str, str | None]],
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, Path, list[tuple[str, str | None]]]:
        """Allocate a run directory, stage uploaded inputs, and write initial queued manifest."""
        run_id = self.new_run_id()
        rdir = self.run_dir(run_id)
        inputs_dir = rdir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=False)

        staged: list[tuple[str, str | None]] = []
        file_names: list[str] = []
        try:
            for src_path, cell_type in input_jobs:
                src = Path(src_path)
                if not src.exists():
                    raise FileNotFoundError(f"Uploaded file no longer exists: {src}")
                dst = _stage_file(src, inputs_dir)
                staged.append((str(dst), cell_type))
                file_names.append(src.name)

            now = time.time()
            manifest: dict[str, Any] = {
                "run_id": run_id,
                "tab": tab_prefix,
                "profile": profile,
                "status": "queued",
                "created_at": now,
                "created_iso": datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": now,
                "finished_at": None,
                "n_files": len(staged),
                "file_names": file_names[:10],
                "fraction": 0.0,
                "message": "",
                "error": None,
                "metadata": metadata or {},
                "outputs": None,
            }
            self.write_manifest(run_id, manifest)
        except Exception:
            shutil.rmtree(rdir, ignore_errors=True)
            raise
        return run_id, rdir, staged

    def write_manifest(self, run_id: str, manifest: dict[str, Any]) -> None:
        """Atomically persist manifest.json to avoid partial reads."""
        path = self.manifest_path(run_id)
        tmp_path = path.with_suffix(".json.tmp")
        payload = json.dumps(manifest, indent=2, ensure_ascii=False)
        with self._io_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(payload, encoding="utf-8")
            # On Windows, os.replace fails with WinError 5 while another process
            # (antivirus, search indexer, cloud sync) briefly holds manifest.json open.
            # Retry with backoff, then fall back to a direct (non-atomic) write.
            delay = 0.02
            for _ in range(8):
                try:
                    os.replace(tmp_path, path)
                    return
                except PermissionError:
                    time.sleep(delay)
                    delay = min(delay * 2, 0.5)
            try:
                path.write_text(payload, encoding="utf-8")
            finally:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def read_manifest(self, run_id: str | None) -> dict[str, Any] | None:
        if not _valid_run_id(run_id):
            return None
        path = self.manifest_path(run_id)
        if not path.exists():
            return None
        try:
            # Hold the IO lock so a reader never has manifest.json open while
            # write_manifest is replacing it (that open handle blocks os.replace on Windows).
            with self._io_lock:
                text = path.read_text(encoding="utf-8")
            return json.loads(text)
        except (OSError, json.JSONDecodeError) as e:
            log.warning("Failed to read manifest for %s: %s", run_id, e)
            return None

    def list_manifests(self, tab_prefix: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        """List persisted run manifests on disk, newest first."""
        manifests: list[dict[str, Any]] = []
        if not self.root.exists():
            return manifests
        for child in self.root.iterdir():
            if not child.is_dir() or not _valid_run_id(child.name):
                continue
            manifest = self.read_manifest(child.name)
            if manifest is None:
                continue
            if tab_prefix is not None and manifest.get("tab") != tab_prefix:
                continue
            manifests.append(manifest)
        manifests.sort(key=lambda m: float(m.get("created_at") or 0.0), reverse=True)
        return manifests[:limit] if limit is not None else manifests

    def cleanup_inputs(self, run_id: str) -> None:
        if not self.cfg.cleanup_inputs_after_run:
            return
        inputs_dir = self.run_dir(run_id) / "inputs"
        if inputs_dir.exists():
            shutil.rmtree(inputs_dir, ignore_errors=True)

    def recover_interrupted(self) -> int:
        """Mark leftover queued/running manifests from a prior server process as interrupted."""
        count = 0
        for child in self.root.iterdir():
            if not child.is_dir() or not _valid_run_id(child.name):
                continue
            manifest = self.read_manifest(child.name)
            if not manifest:
                continue
            if manifest.get("status") in ACTIVE_STATUSES:
                manifest["status"] = "interrupted"
                manifest["updated_at"] = time.time()
                manifest["finished_at"] = manifest["updated_at"]
                self.write_manifest(child.name, manifest)
                self.cleanup_inputs(child.name)
                count += 1
        if count:
            log.info("Marked %d interrupted run(s) from previous server session.", count)
        return count

    def prune(self, active_run_ids: set[str] | None = None) -> int:
        """Remove expired runs and enforce max_saved_runs on non-active directories (either limit 0 = off)."""
        active = active_run_ids or set()
        now = time.time()
        max_age_s = self.cfg.retention_hours * 3600.0
        entries: list[tuple[float, Path]] = []
        removed = 0

        for child in self.root.iterdir():
            if not child.is_dir() or not _valid_run_id(child.name):
                continue
            if child.name in active:
                continue
            manifest = self.read_manifest(child.name)
            if manifest and manifest.get("status") in ACTIVE_STATUSES:
                continue
            ts = float(manifest.get("created_at", child.stat().st_mtime)) if manifest else child.stat().st_mtime
            if max_age_s and now - ts > max_age_s:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
            else:
                entries.append((ts, child))

        entries.sort(key=lambda item: item[0], reverse=True)
        for _, stale_dir in entries[self.cfg.max_saved_runs or len(entries) :]:
            shutil.rmtree(stale_dir, ignore_errors=True)
            removed += 1
        return removed


@dataclasses.dataclass
class _LiveJob:
    run_id: str
    manifest: dict[str, Any]
    worker_fn: Callable[[Path, list[tuple[str, str | None]], Callable[[], bool], Callable[[float, str], None]], dict[str, Any]]
    run_dir: Path
    staged_files: list[tuple[str, str | None]]
    cancel_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    last_flush: float = 0.0


class JobManager:
    """Single-worker FIFO background executor backed by RunStore."""

    def __init__(
        self,
        store: RunStore,
        flush_interval_s: float = 2.0,
        on_idle: Callable[[], Any] | None = None,
    ):
        self.store = store
        self._flush_interval_s = flush_interval_s
        self._on_idle = on_idle
        self._lock = threading.RLock()
        self._jobs: dict[str, _LiveJob] = {}
        self._pending_order: list[str] = []
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._shutdown = threading.Event()
        self._needs_idle_cleanup = False

        self.store.recover_interrupted()
        self.store.prune()

        self._worker = threading.Thread(target=self._run_loop, name="nhri-job-worker", daemon=True)
        self._worker.start()

    def submit(
        self,
        tab_prefix: str,
        profile: str,
        input_jobs: list[tuple[str, str | None]],
        worker_fn: Callable[[Path, list[tuple[str, str | None]], Callable[[], bool], Callable[[float, str], None]], dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        run_id, run_dir, staged = self.store.create_run(tab_prefix, profile, input_jobs, metadata=metadata)
        manifest = self.store.read_manifest(run_id)
        assert manifest is not None
        live = _LiveJob(
            run_id=run_id,
            manifest=manifest,
            worker_fn=worker_fn,
            run_dir=run_dir,
            staged_files=staged,
        )
        with self._lock:
            self._jobs[run_id] = live
            self._pending_order.append(run_id)
        self._queue.put(run_id)
        log.info("Submitted background job %s (tab=%s, files=%d)", run_id, tab_prefix, len(staged))
        return run_id

    def cancel(self, run_id: str | None) -> str | None:
        if not _valid_run_id(run_id):
            return None
        with self._lock:
            live = self._jobs.get(run_id)
            if live is None:
                manifest = self.store.read_manifest(run_id)
                return manifest.get("status") if manifest else None
            status = live.manifest["status"]
            if status in TERMINAL_STATUSES:
                return status
            live.cancel_event.set()
            if status == "queued":
                live.manifest["status"] = "cancelled"
                live.manifest["updated_at"] = time.time()
                live.manifest["finished_at"] = live.manifest["updated_at"]
                if run_id in self._pending_order:
                    self._pending_order.remove(run_id)
                self.store.write_manifest(run_id, live.manifest)
                self.store.cleanup_inputs(run_id)
                self._jobs.pop(run_id, None)
                return "cancelled"
            live.manifest["status"] = "cancelling"
            live.manifest["updated_at"] = time.time()
            self.store.write_manifest(run_id, live.manifest)
            return "cancelling"

    def get_status(self, run_id: str | None) -> dict[str, Any] | None:
        if not _valid_run_id(run_id):
            return None
        with self._lock:
            live = self._jobs.get(run_id)
            if live is not None:
                snap = dict(live.manifest)
                if snap["status"] == "queued" and run_id in self._pending_order:
                    snap["queue_pos"] = self._pending_order.index(run_id) + 1
                else:
                    snap["queue_pos"] = 0
                return snap
        manifest = self.store.read_manifest(run_id)
        if manifest is not None:
            manifest["queue_pos"] = 0
        return manifest

    def list_statuses(self, run_ids: list[str], tab_prefix: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rid in run_ids:
            if rid in seen:
                continue
            seen.add(rid)
            st = self.get_status(rid)
            if st is None:
                continue
            if tab_prefix is not None and st.get("tab") != tab_prefix:
                continue
            out.append(st)
        return out

    def list_recent(self, tab_prefix: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        """List recent server-wide runs (active + persisted) for a tab, newest first."""
        cap = (self.store.cfg.max_saved_runs or _RECENT_LIST_DEFAULT) if limit is None else limit
        by_id: dict[str, dict[str, Any]] = {}
        for manifest in self.store.list_manifests(tab_prefix=tab_prefix):
            rid = manifest.get("run_id")
            if rid:
                manifest["queue_pos"] = 0
                by_id[rid] = manifest
        with self._lock:
            for rid, live in self._jobs.items():
                if tab_prefix is not None and live.manifest.get("tab") != tab_prefix:
                    continue
                snap = dict(live.manifest)
                snap["queue_pos"] = (
                    self._pending_order.index(rid) + 1
                    if snap.get("status") == "queued" and rid in self._pending_order
                    else 0
                )
                by_id[rid] = snap
        ordered = sorted(by_id.values(), key=lambda m: float(m.get("created_at") or 0.0), reverse=True)
        return ordered[:cap] if cap is not None else ordered

    def load_outputs(
        self,
        run_id: str | None,
        lang: str,
        localize_fn: Callable[[pd.DataFrame, str], pd.DataFrame],
    ) -> dict[str, Any] | None:
        """Reconstruct Gradio tab outputs from a completed run's manifest on disk."""
        st = self.get_status(run_id)
        if not st or not st.get("outputs"):
            return None
        raw = st["outputs"]

        def existing_gallery(items: list[list[str]] | list[tuple[str, str]]) -> list[tuple[str, str]]:
            return [(p, cap) for p, cap in items if Path(p).exists()]

        def load_table(csv_path: str | None) -> pd.DataFrame:
            if not csv_path or not Path(csv_path).exists():
                return pd.DataFrame()
            df = pd.read_csv(csv_path)
            return localize_fn(df, lang) if not df.empty else df

        csvs = [p for p in (raw.get("csv") or []) if Path(p).exists()]
        zip_path = raw.get("zip")
        if zip_path and not Path(zip_path).exists():
            zip_path = None

        return {
            "warnings": raw.get("warnings", ""),
            "gallery": existing_gallery(raw.get("gallery") or []),
            "crops": existing_gallery(raw.get("crops") or []),
            "summary": load_table(raw.get("summary_csv")),
            "details": load_table(raw.get("details_csv")),
            "csv": csvs or None,
            "zip": zip_path,
        }

    def shutdown(self, wait: bool = True) -> None:
        self._shutdown.set()
        self._queue.put(None)
        if wait and self._worker.is_alive():
            self._worker.join(timeout=5.0)

    def _active_ids(self) -> set[str]:
        with self._lock:
            return {
                rid for rid, j in self._jobs.items() if j.manifest.get("status") in ACTIVE_STATUSES
            }

    def _run_loop(self) -> None:
        idle_s = self.store.cfg.model_idle_unload_s
        while not self._shutdown.is_set():
            timeout = idle_s if (self._needs_idle_cleanup and idle_s > 0 and self._on_idle is not None) else None
            try:
                run_id = self._queue.get(timeout=timeout)
            except queue.Empty:
                self._needs_idle_cleanup = False
                if self._on_idle is not None:
                    try:
                        self._on_idle()
                    except Exception:
                        log.exception("Idle cleanup callback failed")
                continue
            if run_id is None:
                self._queue.task_done()
                break
            try:
                self._execute(run_id)
            finally:
                self._needs_idle_cleanup = True
                self._queue.task_done()
                self.store.prune(self._active_ids())

    def _execute(self, run_id: str) -> None:
        with self._lock:
            live = self._jobs.get(run_id)
            if live is None:
                return
            if run_id in self._pending_order:
                self._pending_order.remove(run_id)
            if live.cancel_event.is_set() or live.manifest["status"] == "cancelled":
                live.manifest["status"] = "cancelled"
                live.manifest["updated_at"] = time.time()
                live.manifest["finished_at"] = live.manifest["updated_at"]
                self.store.write_manifest(run_id, live.manifest)
                self.store.cleanup_inputs(run_id)
                return
            live.manifest["status"] = "running"
            live.manifest["updated_at"] = time.time()
            self.store.write_manifest(run_id, live.manifest)

        def is_cancelled() -> bool:
            return live.cancel_event.is_set() or self._shutdown.is_set()

        def on_progress(fraction: float, message: str) -> None:
            now = time.time()
            with self._lock:
                live.manifest["fraction"] = float(min(max(fraction, 0.0), 1.0))
                live.manifest["message"] = str(message)
                live.manifest["updated_at"] = now
                if now - live.last_flush >= self._flush_interval_s:
                    live.last_flush = now
                    try:
                        self.store.write_manifest(run_id, live.manifest)
                    except OSError as e:
                        # A progress snapshot is best-effort; never let it kill the job.
                        log.warning("Progress manifest write failed for %s: %s", run_id, e)

        try:
            outputs = live.worker_fn(live.run_dir, live.staged_files, is_cancelled, on_progress)
            now = time.time()
            with self._lock:
                if live.cancel_event.is_set():
                    live.manifest["status"] = "cancelled"
                else:
                    live.manifest["status"] = "done"
                    live.manifest["fraction"] = 1.0
                    live.manifest["outputs"] = outputs
                live.manifest["updated_at"] = now
                live.manifest["finished_at"] = now
                self.store.write_manifest(run_id, live.manifest)
            log.info("Background job %s finished with status=%s", run_id, live.manifest["status"])
        except JobCancelled:
            now = time.time()
            with self._lock:
                live.manifest["status"] = "cancelled"
                live.manifest["updated_at"] = now
                live.manifest["finished_at"] = now
                self.store.write_manifest(run_id, live.manifest)
            log.info("Background job %s cancelled by user", run_id)
        except Exception as exc:
            now = time.time()
            log.exception("Background job %s failed", run_id)
            with self._lock:
                live.manifest["status"] = "failed"
                live.manifest["error"] = f"{type(exc).__name__}: {exc}"
                live.manifest["updated_at"] = now
                live.manifest["finished_at"] = now
                try:
                    self.store.write_manifest(run_id, live.manifest)
                except OSError as e:
                    log.error("Could not persist failed manifest for %s: %s", run_id, e)
        finally:
            self.store.cleanup_inputs(run_id)
            with self._lock:
                self._jobs.pop(run_id, None)
