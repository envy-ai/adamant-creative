"""CPU protocol tests. The scripted peer exercises the real single-reader handoff."""
import queue
import random
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from serve.api.prefix import REQUEST_KEY as PIN
from serve.engine.priority import BACKGROUND, PriorityGate
from serve.engine.process import ProcessEngine


class Peer:
    def __init__(self):
        self.lines = queue.Queue()
        self.commands = []
        self.count = 0
        self.seed = 0
        self.parked = False
        self.stage = threading.Event()
        self.release = threading.Event()

    def flush(self):
        pass

    def send(self, line):
        self.lines.put(line + "\n")

    def write(self, msg):
        if msg.startswith("BACKGROUND "):
            header, msg = msg.split("\n", 1)
            self.commands.append(header)
            self.ticket = header.split()[1]
        self.commands.append(msg.strip())
        cmd, *args = msg.split()
        if cmd == "GEN" and not self.parked:
            self.seed = int(next(t[5:] for t in args if t.startswith("seed=")))
            self.rng = random.Random(self.seed)
            self.send("PP 512 1024 1 1")
            self.stage.set()
        elif cmd == "INTERRUPT":
            assert args == [self.ticket]
            self.parked = True
            self.send("PARKED")
        elif cmd == "GEN":
            self.send("T 777")
            self.send("DONE 1 10 1 1 stop 0 0 8")
        elif cmd == "CONTINUE":
            assert self.parked
            self.parked = False
            self.count += 1
            self.send(f"T {self.rng.randrange(100)}")
            if self.count == 3:
                self.send("DONE 3 1024 1 1 stop 0 0 0")
        elif cmd == "ABANDON":
            self.send("DONE 0 1024 0 0 cancel 0 0 0")
        elif cmd != "BGCANCEL":
            raise AssertionError(msg)


class Priority(unittest.TestCase):
    def setUp(self):
        self.gate = PriorityGate()
        self.fifo = threading.Lock()
        self.peer = Peer()
        self.cancel = threading.Event()
        engine = self.engine = ProcessEngine.__new__(ProcessEngine)
        engine.proc = SimpleNamespace(stdin=self.peer, poll=lambda: None)
        engine.lines = self.peer.lines
        engine.info = {"priority": 1, "prefix_pin": 1}
        engine.last = None
        engine.silence_s = 3
        engine.can_stop = True

    def turn(self, background):
        gen = self.gate.turn(self.fifo, background, threading.Event(), .02)
        while True:
            try:
                next(gen)
            except StopIteration as e:
                return e.value

    def foreground(self, size, block=False):
        release = self.turn(False)
        try:
            self.assertTrue(self.gate.paused)
            self.assertTrue(self.fifo.locked())
            if block:
                self.peer.stage.set()
                self.assertTrue(self.peer.release.wait(3))
            result = list(self.engine.generate([5]*size, 1, {PIN: 8}, threading.Event()))
            self.assertEqual(self.engine.last['reused'], 8)
            return result
        finally:
            release()

    def stream(self):
        return self.engine.generate([3]*1024, 3, {BACKGROUND: self.gate, "seed": 13}, self.cancel)

    def test_repeated_pause_seed_order_and_pin(self):
        release = self.turn(True)
        bg = self.stream()
        self.assertIsNone(next(bg))
        tokens = []
        with ThreadPoolExecutor(2) as pool:
            for size in (10, 4096, 1024):
                f = pool.submit(self.foreground, size)
                self.assertTrue(self.gate.interrupt.wait(2))
                tokens.append(next(bg))
                self.assertEqual(f.result(timeout=2), [777])
                self.assertIsNone(self.engine.last)
            self.assertEqual(list(bg), [])
        release()
        reference = random.Random(13)
        self.assertEqual(tokens, [reference.randrange(100) for _ in range(3)])
        self.assertEqual(self.peer.commands.count("CONTINUE"), 3)
        self.assertEqual(sum("pin=8" in s for s in self.peer.commands), 3)
        self.assertEqual(sum("seed=13" in s for s in self.peer.commands), 1)
        self.assertEqual(self.engine.last['generated'], 3)
        self.assertTrue(self.peer.lines.empty())

    def test_cancel_parked_waits_for_foreground(self):
        release = self.turn(True)
        bg = self.stream()
        next(bg)
        self.peer.stage.clear()
        with ThreadPoolExecutor(3) as pool:
            first = pool.submit(self.foreground, 16, True)
            self.assertTrue(self.gate.interrupt.wait(2))
            stream = pool.submit(list, bg)
            self.assertTrue(self.peer.stage.wait(2))
            second = pool.submit(self.foreground, 16)
            with self.gate.cv:
                self.assertTrue(self.gate.cv.wait_for(lambda: self.gate.foreground == 2, 2))
            self.cancel.set()
            self.peer.release.set()
            self.assertEqual(first.result(3), [777])
            self.assertEqual(second.result(3), [777])
            self.assertEqual(stream.result(3), [])
        release()
        self.assertEqual(self.peer.commands[-1], "ABANDON")
        self.assertNotIn("STOP", self.peer.commands)
        self.assertEqual(self.engine.last['finish'], 'cancel')
        self.assertTrue(self.peer.lines.empty())

    def test_disconnect_racing_park(self):
        release = self.turn(True)
        bg = self.stream()
        next(bg)
        self.peer.send("PARKED")
        bg.close()
        release()
        self.assertTrue(self.peer.commands[-2].startswith("BGCANCEL "))
        self.assertEqual(self.peer.commands[-1], "ABANDON")
        self.assertFalse(self.fifo.locked())
        self.assertTrue(self.peer.lines.empty())

    def test_queued_disconnect_and_second_background(self):
        release = self.turn(True)
        another = self.gate.turn(self.fifo, True, threading.Event(), .001)
        fg = self.gate.turn(self.fifo, False, threading.Event(), .001)
        self.assertEqual(next(another)[0], "ping")
        self.assertFalse(self.gate.interrupt.is_set())
        self.assertEqual(next(fg)[0], "ping")
        self.assertTrue(self.gate.interrupt.is_set())
        fg.close()
        another.close()
        self.assertFalse(self.gate.interrupt.is_set())
        self.assertTrue(self.gate.background)
        release()
        self.assertFalse(self.fifo.locked())
