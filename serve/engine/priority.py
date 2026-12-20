"""Single-session scheduling. Only a parked engine can lend its protocol to a foreground reader."""
from contextlib import contextmanager
import itertools
import threading


BACKGROUND = object()
_ids = itertools.count(1)


class PriorityGate:
    def __init__(self):
        self.cv = threading.Condition()
        self.foreground = 0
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
                        ready = not (self.foreground or self.background)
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

    def _depart(self):
        self.foreground -= 1
        if not self.foreground:
            self.interrupt.clear()

    def park(self):
        """On generator close still wait for the foreground reader before sending cancellation."""
        with self.cv:
            self.paused = True
            self.cv.notify_all()
        try:
            while True:
                with self.cv:
                    if self.cv.wait_for(lambda: not self.foreground, 5):
                        self.paused = False
                        return
                yield None
        finally:
            with self.cv:
                self.paused = False
                self.cv.wait_for(lambda: not self.running)

    @staticmethod
    def ticket():
        return next(_ids)
