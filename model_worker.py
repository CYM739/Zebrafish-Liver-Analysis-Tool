"""Separate process for analyses that run a neural network (the cell analyses).

torch, CUDA and the cuDNN/cuBLAS kernels take ~2.5 GB of host memory once a model has run, and a process
cannot give that back. So model analyses run in this worker process, which keeps its models loaded between
jobs and is shut down when the server has been idle for app.model_idle_unload_s, returning all of it.

The server talks to it over two local pipes (multiprocessing.connection, authenticated): commands to the
worker ("run" / "cancel" / "stop") and events back ("progress" / "done" / "cancelled" / "error"). The worker
exits by itself when the server goes away (its command pipe closes), so it is never left running alone.

Run as a script (python model_worker.py) by ModelWorker; it imports analysis.py, never app.py.
"""
from __future__ import annotations

import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

log = logging.getLogger(__name__)
_ADDR_ENV, _KEY_ENV = "NHRI_MODEL_WORKER_ADDR", "NHRI_MODEL_WORKER_KEY"
_SCRIPT = Path(__file__).resolve()


class ModelWorkerDied(RuntimeError):
    """The worker process ended in the middle of a job (crash, killed, out of memory)."""


def _inheritable(stream):
    """The server's own stdout/stderr for the worker (its log lines then land in the same console or tray.log),
    or DEVNULL when there is none (pythonw)."""
    try:
        stream.flush()
        stream.fileno()
        return stream
    except (AttributeError, OSError, ValueError):
        return subprocess.DEVNULL


def _remote_error(type_name: str, message: str) -> Exception:
    """An exception named like the worker's, with its message: "Name: message" reads the same in the run's
    manifest as for an in-process run, without unpickling the original class (which could import torch here)."""
    return type(type_name, (RuntimeError,), {"__module__": "model_worker.remote"})(message)


class ModelWorker:
    """Server side: starts the worker on demand, runs one job at a time in it, stops it when idle."""

    def __init__(self, start_timeout_s: float = 120.0):
        self._lock = threading.Lock()  # one job at a time (JobManager has a single worker thread anyway)
        self._state_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._cmd = None
        self._evt = None
        self._start_timeout_s = start_timeout_s

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _start(self) -> None:
        key = secrets.token_bytes(32)
        listener = Listener(authkey=key)  # named pipe on Windows, Unix socket elsewhere
        env = dict(os.environ, **{_ADDR_ENV: str(listener.address), _KEY_ENV: key.hex()})
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console window when the server has none
        proc = subprocess.Popen([sys.executable, str(_SCRIPT)], cwd=str(_SCRIPT.parent), env=env, creationflags=flags,
                                stdin=subprocess.DEVNULL, stdout=_inheritable(sys.stdout), stderr=_inheritable(sys.stderr))
        accepted: list = []

        def accept():
            try:
                accepted.append(listener.accept())  # commands
                accepted.append(listener.accept())  # events
            except Exception as e:  # listener closed after a timeout, or a failed handshake
                accepted.append(e)

        acceptor = threading.Thread(target=accept, daemon=True)
        acceptor.start()
        acceptor.join(self._start_timeout_s)
        listener.close()
        if len(accepted) != 2 or not all(hasattr(c, "send") for c in accepted):
            proc.kill()
            raise ModelWorkerDied(f"model worker did not start (exit code {proc.poll()})")
        with self._state_lock:
            self._proc, (self._cmd, self._evt) = proc, accepted
        log.info("Model worker process started (pid %d)", proc.pid)

    def run(self, kwargs: dict, is_cancelled, on_progress) -> dict:
        """Run analysis.execute_tab_run(**kwargs) in the worker, relaying progress and cancellation.
        Raises JobCancelled, the job's own exception, or ModelWorkerDied like an in-process run would."""
        from jobs import JobCancelled
        with self._lock:
            if not self.running:
                self._close_pipes()
                self._start()
            self._cmd.send(("run", kwargs))
            cancel_sent = False
            while True:
                if not cancel_sent and is_cancelled():
                    self._cmd.send(("cancel",))
                    cancel_sent = True
                try:
                    if not self._evt.poll(0.2):
                        if not self.running:
                            raise EOFError
                        continue
                    msg = self._evt.recv()
                except (EOFError, OSError):
                    code = self._reap()
                    raise ModelWorkerDied(f"model worker process ended during the analysis (exit code {code})")
                kind = msg[0]
                if kind == "progress":
                    on_progress(msg[1], msg[2])
                elif kind == "done":
                    return msg[1]
                elif kind == "cancelled":
                    raise JobCancelled()
                elif kind == "error":
                    raise _remote_error(msg[1], msg[2])

    def shutdown(self, reason: str = "idle", timeout_s: float = 15.0) -> bool:
        """Stop the worker process (returning all its memory). False if none was running or it is busy."""
        if not self._lock.acquire(blocking=False):
            return False  # a job is running: never stop it from under the job
        try:
            if not self.running:
                self._close_pipes()
                return False
            pid = self._proc.pid
            try:
                self._cmd.send(("stop",))
                self._proc.wait(timeout_s)
            except Exception:
                self._proc.kill()
                self._proc.wait(5)
            self._close_pipes()
            log.info("Model worker process stopped (pid %d, %s)", pid, reason)
            return True
        finally:
            self._lock.release()

    def _reap(self):
        """Exit code of a worker whose pipe broke (killed if it lingers), after closing the pipes."""
        code = None
        if self._proc is not None:
            try:
                code = self._proc.wait(10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                code = self._proc.wait(5)
        self._close_pipes()
        return code

    def _close_pipes(self) -> None:
        with self._state_lock:
            for c in (self._cmd, self._evt):
                try:
                    c is not None and c.close()
                except OSError:
                    pass
            self._cmd = self._evt = None
            if self._proc is not None and self._proc.poll() is not None:
                self._proc = None


# --------------------------------------------------------------------------------------------- worker process
def _worker_main() -> None:
    address, key = os.environ.pop(_ADDR_ENV), bytes.fromhex(os.environ.pop(_KEY_ENV))
    cmd = Client(address, authkey=key)
    evt = Client(address, authkey=key)

    sys.path.insert(0, str(_SCRIPT.parent))
    from config import get_config
    from torch_runtime import configure_blas_env
    configure_blas_env(get_config()["app"])  # before numpy (normally inherited from the server already)
    from logs import configure_logging
    configure_logging()
    from analysis import execute_tab_run
    from jobs import JobCancelled
    from torch_runtime import release_cuda_cache

    send_lock = threading.Lock()

    def send(msg):
        with send_lock:
            evt.send(msg)

    jobs: list = []
    job_ready = threading.Condition()
    cancel = threading.Event()

    def read_commands():  # own thread, so "cancel" arrives while a job runs
        while True:
            try:
                msg = cmd.recv()
            except (EOFError, OSError):
                os._exit(0)  # the server is gone: never outlive it
            if msg[0] == "cancel":
                cancel.set()
            else:
                with job_ready:
                    jobs.append(msg)
                    job_ready.notify()

    threading.Thread(target=read_commands, name="nhri-worker-commands", daemon=True).start()
    log.info("Model worker ready (pid %d)", os.getpid())
    while True:
        with job_ready:
            while not jobs:
                job_ready.wait()
            msg = jobs.pop(0)
        if msg[0] == "stop":
            break
        cancel.clear()
        try:
            out = execute_tab_run(**msg[1], is_cancelled=cancel.is_set,
                                  on_progress=lambda fraction, text: send(("progress", fraction, text)))
            send(("done", out))
        except JobCancelled:
            release_cuda_cache()
            send(("cancelled",))
        except Exception as e:
            log.exception("Model worker job failed")
            send(("error", type(e).__name__, str(e)))
    evt.close()
    time.sleep(0.1)
    os._exit(0)  # skip interpreter teardown of torch/CUDA: the OS reclaims everything at once


if __name__ == "__main__":
    _worker_main()
