import io
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from serve.api.logprobs import SLOP_RAW_KEY, parse_sample
from serve.engine.errors import EngineError
from serve.engine.guards import GUARD_KEY, GuardSession
from serve.engine.process import ProcessEngine
from serve.util.text import ByteTokenizer


class RawProtocolTests(unittest.TestCase):
    def test_scored_sample_requires_finite_raw_only_when_opted_in(self):
        self.assertEqual(parse_sample('TL 65 -0.5 66:-1 raw:3.25', raw_expected=True),
                         {'id': 65, 'logprob': -0.5, 'top': [(66, -1.0)], 'raw_logit': 3.25})
        self.assertEqual(parse_sample('TL 65 -0.5'), {'id': 65, 'logprob': -0.5, 'top': []})
        for line in ['TL 65 -0.5', 'TL 65 -0.5 raw:nan', 'TL 65 -0.5 raw:inf',
                     'TL 65 -0.5 other:2', 'TL 65 -0.5 raw:bad']:
            with self.subTest(line=line), self.assertRaises(EngineError):
                parse_sample(line, raw_expected=True)

    def test_opt_in_sampling_keys_and_queued_guarded_and_ordinary_records(self):
        keys = ProcessEngine.sampling_keys({SLOP_RAW_KEY: True})
        self.assertIn('raw_logit=1', keys)
        self.assertNotIn('raw_logit', ProcessEngine.sampling_keys({}))
        self.assertNotIn('raw_logit', ProcessEngine.sampling_keys({'_slop_raw': True}))
        for guarded in (False, True):
            engine = ProcessEngine.__new__(ProcessEngine)
            engine.batch, engine.silence_s = 0, 0
            engine.lines = queue.Queue()
            engine.proc = SimpleNamespace(stdin=io.StringIO())
            engine.alive = lambda: True
            engine._parse_done = lambda line: None
            engine._send = Mock()
            engine.lines.put('TL 65 -0.5 66:-1 raw:3.25\n')
            if guarded:
                engine.lines.put('GUARD 1 0\n')
            engine.lines.put('DONE\n')
            guard = Mock(done=True)
            guard.step.return_value = ('GKEEP', [{'id': 65, 'logprob': -0.5,
                                                  'top': [(66, -1.0)], 'raw_logit': 3.25}])
            sampling = {SLOP_RAW_KEY: True, 'top_logprobs': 1}
            if guarded:
                sampling[GUARD_KEY] = guard
            samples = list(engine._generate_single([1], 2, sampling, threading.Event(), None, None,
                                                    guard if guarded else None))
            self.assertEqual(samples, [{'id': 65, 'logprob': -0.5,
                                        'top': [(66, -1.0)], 'raw_logit': 3.25}])

    def test_unavailable_and_batched_raw_fail_before_writing(self):
        for info, batch in [({}, 0), ({'raw_logit': 1}, 2)]:
            engine = ProcessEngine.__new__(ProcessEngine)
            engine.info, engine.batch = info, batch
            engine.proc = SimpleNamespace(stdin=io.StringIO())
            engine.alive = lambda: True
            with self.subTest(info=info, batch=batch), self.assertRaises(ValueError):
                list(engine.generate([1], 1, {SLOP_RAW_KEY: True}, threading.Event()))
            self.assertEqual(engine.proc.stdin.getvalue(), '')

    def test_guard_forwards_final_worker_statistics_to_report(self):
        report = Mock()
        guard = GuardSession('unused', ByteTokenizer(), {}, {257}, 20, False, report=report)
        stats = {'slopSegments': ['ok'], 'slopRanges': [[0, 2]], 'slopEvents': []}
        guard.ask = Mock(side_effect=[{'release': 1}, {'release': 1, 'done': True, **stats}])
        sample = {'id': 111, 'logprob': -0.1, 'top': []}
        guard.step(sample, 19, False)
        guard.step({'id': 257, 'logprob': -0.1, 'top': []}, 18, True)
        report.guard_result.assert_called_once_with({'release': 1, 'done': True, **stats})


if __name__ == '__main__':
    unittest.main()
