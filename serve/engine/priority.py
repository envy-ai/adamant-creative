"""Single-session scheduling. Only a parked engine can lend its protocol to a foreground reader."""
from contextlib import contextmanager
import itertools
import threading
import time
from typing import NamedTuple


BACKGROUND = object()
BACKGROUND_PROGRESS = object()
_ids = itertools.count(1)


class ProgressEvent(NamedTuple):
    state: str
    phase: str
    prompt_tokens: int
    completed_tokens: int
    cached_tokens: int
    fresh_tokens: int


class BackgroundProgress:
    """One HTTP request, including any extra engine runs to finish thinking or a tool call."""

    def __init__(self):
        self.total = self.cached = self.completed = 0

    def event(self, state):
        phase = "decode" if self.completed == self.total else "prefill"
        return ProgressEvent(state, phase, self.total, self.completed, self.cached, self.completed - self.cached)

    def start(self, total, cached):
        if self.total or not 0 <= cached < total:
            return
        self.total = total
        self.cached = self.completed = cached
        yield self.event("prefill")

    def advance(self, position, total):
        # PP positions include reused tokens. The last input row is committed by the first decode window.
        if total == self.total and self.completed < position < total:
            self.completed = position
            return self.event("prefill")

    def decode(self):
        if self.completed < self.total:
            self.completed = self.total
            yield self.event("decode")


class PriorityGate:
    def __init__(self):
        self.cv = threading.Condition()
        self.foreground = 0
        self.holds = 0
        self.running = False
        self.background = False
        self.paused = False
        self.interrupt = threading.Event()

    def turn(self, fifo, background, cancel, beat):
        """Return an ExitStack-compatible release callback, or None on cancellation."""
        with self.cv:
            if not background:
                self.foreground += 1
                self.interrupt.set()
        admitted = ready = False
        try:
            while not cancel.is_set():
                with self.cv:
                    if background:
                        ready = not (self.foreground or self.holds or self.background)
                    else:
                        ready = not self.running and (not self.background or self.paused)
                    if ready:
                        borrowed = self.paused
                        if background:
                            self.background = True
                        else:
                            self.running = True
                        break
                    notified = self.cv.wait(beat)
                if not notified and not cancel.is_set():
                    yield "ping", None
            else:
                return None
            if not borrowed:
                while not fifo.acquire(timeout=beat):
                    if cancel.is_set():
                        return None
                    yield "ping", None
            admitted = True

            def release():
                if not borrowed:
                    fifo.release()
                with self.cv:
                    if background:
                        self.background = False
                    else:
                        self.running = False
                        self._depart()
                    self.cv.notify_all()
            return release
        finally:
            if not admitted:
                with self.cv:
                    if ready:
                        if background:
                            self.background = False
                        else:
                            self.running = False
                    if not background:
                        self._depart()
                    self.cv.notify_all()

    def acquire_foreground(self, fifo, cancel, beat):
        turn = self.turn(fifo, False, cancel, beat)
        while True:
            try:
                next(turn)
            except StopIteration as result:
                return result.value

    @contextmanager
    def foreground_turn(self, fifo):
        release = self.acquire_foreground(fifo, threading.Event(), 1)
        try:
            yield
        finally:
            release()

    @contextmanager
    def background_hold(self):
        """Interrupt and bar background work without taking an engine turn."""
        with self.cv:
            self.holds += 1
            self.interrupt.set()
            self.cv.notify_all()
        try:
            yield
        finally:
            with self.cv:
                self.holds -= 1
                if not (self.foreground or self.holds):
                    self.interrupt.clear()
                self.cv.notify_all()

    def _depart(self):
        self.foreground -= 1
        if not (self.foreground or self.holds):
            self.interrupt.clear()

    def park(self, paused=None, *, cancel=None):
        """On generator close still wait for the foreground reader before sending cancellation."""
        with self.cv:
            self.paused = True
            self.cv.notify_all()
        try:
            if paused is not None:
                yield paused
            beat = time.monotonic()
            while True:
                with self.cv:
                    # A disconnected background client may discard its state even during a hold.
                    if self.cv.wait_for(lambda: not self.foreground and
                                        (not self.holds or (cancel is not None and cancel.is_set())), 0.5):
                        self.paused = False
                        return
                if time.monotonic() - beat >= 5:
                    beat = time.monotonic()
                    yield None
        finally:
            with self.cv:
                self.paused = False
                self.cv.wait_for(lambda: not self.running)

    @staticmethod
    def ticket():
        return next(_ids)
