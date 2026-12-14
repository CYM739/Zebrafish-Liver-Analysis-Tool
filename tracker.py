"""Live progress of one request: which file, image, layer and stage, time spent, and a hint when a step stalls.

Analyses call report(); it does nothing outside a Tracker. A heartbeat thread redraws the progress bar every
second, so the elapsed time keeps moving while a model is busy and the stall hint can appear in the middle of a
step. A stall cannot be told apart from a very slow step, and the hint says so.
"""
import contextvars
import logging
import threading
import time

from i18n import t

log = logging.getLogger(__name__)
_current = contextvars.ContextVar("tracker", default=None)
_SLOW_FACTOR = 3  # a step is also allowed this many times the longest earlier step of the same stage


def report(stage, fraction=None, slow_ok=0, **args):
    """Tell the active Tracker what is running: i18n key stage formatted with args. fraction is how far the
    current image has got (0-1); slow_ok raises the stall threshold (s) of a step known to take long."""
    tracker = _current.get()
    if tracker:
        tracker.step(stage, fraction, slow_ok, args)


def duration(seconds, lang):
    minutes, seconds = divmod(int(seconds), 60)
    return t("time_min_sec", lang, m=minutes, s=seconds) if minutes else t("time_sec", lang, s=seconds)


class Tracker:
    """Context manager around one request. show(fraction, text) draws the progress bar; units is the total work
    (one per image layer)."""

    def __init__(self, show, lang, units, stall_s, device="", interval=1.0, clock=time.monotonic):
        self.show, self.lang, self.units, self.stall_s = show, lang, max(units, 1), stall_s
        self.device, self.interval, self.clock = device, interval, clock
        self.done = self.weight = self.fraction = 0.0
        self.where = []  # file / image labels
        self.key, self.args, self.slow_ok, self.warned = None, {}, 0, False
        self.started = self.step_started = clock()
        self.work_started = None  # (time, units done) at the first measured progress, for the time left
        self.longest = {}  # stage -> longest finished step (s)
        self._lock = threading.RLock()
        self._stop = threading.Event()

    def __enter__(self):
        self._token = _current.set(self)
        # Gradio finds the request through context variables, so the thread needs a copy of this context
        context = contextvars.copy_context()
        self._thread = threading.Thread(target=context.run, args=(self._beat,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        _current.reset(self._token)

    def _beat(self):
        while not self._stop.wait(self.interval):
            self.draw()

    def image(self, labels, weight):
        """Start the next image: labels (e.g. file, series) and its number of work units."""
        with self._lock:
            self.where, self.weight, self.fraction = list(labels), weight, 0.0

    def finish_image(self):
        with self._lock:
            self.done += self.weight
            self.weight = self.fraction = 0.0

    def step(self, stage, fraction=None, slow_ok=0, args=None):
        with self._lock:
            now = self.clock()
            if self.key:
                self.longest[self.key] = max(self.longest.get(self.key, 0), now - self.step_started)
            self.key, self.args, self.slow_ok = stage, args or {}, slow_ok
            self.step_started, self.warned = now, False
            if stage.startswith("stage_model"):  # loading is not part of the rate behind the time left
                self.work_started = None
            if fraction is not None:
                self.fraction = min(max(fraction, 0.0), 1.0)
                if self.work_started is None:
                    self.work_started = (now, self.overall_units())
            log.info("%s", self.location("en"))
            self.draw()

    def overall_units(self):
        return min(self.done + self.weight * self.fraction, self.units)

    def location(self, lang=None):
        """Where the run is now, e.g. "File 1/2: a.lif · Layer 3/35: segmenting nuclei"."""
        lang = lang or self.lang
        stage = [t(self.key, lang, **self.args)] if self.key else []
        return " · ".join(self.where + stage)

    def stall_limit(self):
        return max(self.stall_s, self.slow_ok, _SLOW_FACTOR * self.longest.get(self.key, 0))

    def text(self):
        now = self.clock()
        in_step = now - self.step_started
        parts = [self.location(), t("progress_times", self.lang, step=duration(in_step, self.lang),
                                    total=duration(now - self.started, self.lang))]
        stalled = in_step > self.stall_limit()
        if self.work_started and not stalled:  # an estimate means nothing while stuck
            since, units_then = self.work_started
            gained = self.overall_units() - units_then
            if gained >= 1:  # estimate only after a whole layer's worth of work
                left = (now - since) / gained * (self.units - self.overall_units())
                if left >= 1:
                    parts.append(t("progress_left", self.lang, left=duration(left, self.lang)))
        if self.device:
            parts.append(self.device)
        if stalled:
            parts.insert(0, t("progress_stalled", self.lang, step=duration(in_step, self.lang)))
        return " · ".join(p for p in parts if p)

    def draw(self):
        with self._lock:
            if self.clock() - self.step_started > self.stall_limit() and not self.warned:
                self.warned = True
                log.warning("No progress for %.0f s at: %s (still running, or stuck)",
                            self.clock() - self.step_started, self.location("en"))
            # 100% is left for the finished results
            self.show(min(self.overall_units() / self.units, 0.99), self.text())
