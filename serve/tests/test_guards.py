import io
import threading
import unittest
from unittest.mock import Mock, patch

from serve.engine.errors import EngineError
from serve.engine.guards import GUARD_KEY, GUARD_PROGRESS, GuardSession
from serve.engine.process import ProcessEngine
from serve.util.text import ByteTokenizer


def token(char):
    return {"id": ord(char), "logprob": -0.1, "top": []}


class GuardTests(unittest.TestCase):
    def session(self):
        return GuardSession("unused", ByteTokenizer(), {}, {257}, 20, False)

    def test_release_and_terminal_preserve_raw_samples(self):
        guard = self.session()
        guard.ask = Mock(side_effect=[{"release": 0}, {"release": 2}, {"release": 2, "done": True}])
        a, b = token("a"), token("b")
        eos = {"id": 257, "logprob": -0.2, "top": []}
        self.assertEqual(guard.step(a, 19, False), ("GKEEP", []))
        self.assertEqual(guard.step(b, 18, False), ("GKEEP", [a, b]))
        self.assertEqual(guard.step(eos, 17, True), ("GEND", [eos]))
        self.assertEqual(guard.ask.call_args.kwargs["op"], "terminal")

    def test_rewind_acknowledges_retokenized_correction(self):
        guard = self.session()
        guard.ask = Mock(side_effect=[{"release": 0, "correction": {"keep": 0, "text": "xy"}}, {"release": 0}])
        reply, approved = guard.step(token("a"), 19, False)
        self.assertEqual(reply, "GCHANGE 0 0 1 120 121")
        self.assertEqual(approved, [])
        self.assertEqual([s["id"] for s in guard.journal], [120, 121])
        self.assertEqual(guard.ask.call_args.kwargs["op"], "replace")
        self.assertEqual(guard.ask.call_args.kwargs["remainingTokens"], 18)

    def test_rejects_invalid_release_and_rewind(self):
        guard = self.session()
        guard.ask = Mock(return_value={"release": 2})
        with self.assertRaises(EngineError):
            guard.step(token("a"), 19, False)
        guard = self.session()
        guard.ask = Mock(return_value={"release": 1, "correction": {"keep": 0, "text": "x"}})
        with self.assertRaises(EngineError):
            guard.step(token("a"), 19, False)

    def test_sampling_enables_guard_and_alternatives(self):
        keys = ProcessEngine.sampling_keys({GUARD_KEY: True})
        self.assertIn("guard=1", keys)
        self.assertIn("logprobs=20", keys)

    def test_buffered_steps_report_progress_without_releasing_a_draft(self):
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.silence_s = 0
        engine.proc = Mock(stdin=io.StringIO())
        engine.lines = Mock()
        engine.lines.get.side_effect = [
            "TL 65 -0.1", "GUARD 2 0", "TL 66 -0.1", "GUARD 1 0",
            "TL 67 -0.1", "GUARD 0 0", "DONE 3 1 1.0 1.0 length 0 0 0"]
        engine._send = Mock()
        guard = Mock(done=True)
        guard.step.side_effect = [("GKEEP", []), ("GKEEP", []), ("GLENGTH", [token("C")])]
        with patch("serve.engine.process.time.monotonic", side_effect=[0, 0, 1, 2, 2.1, 2.2, 3, 4, 5]):
            events = list(engine._generate_single([1], 3, {GUARD_KEY: guard}, threading.Event(),
                                                  None, None, guard))
        self.assertEqual(events, [GUARD_PROGRESS, ord("C")])


if __name__ == "__main__":
    unittest.main()
