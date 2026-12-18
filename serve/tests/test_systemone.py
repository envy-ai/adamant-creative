"""Exercise the System One HTTP contract and engine framing without CUDA."""
import io
import json
import math
import queue
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from string import ascii_letters
from types import SimpleNamespace
from unittest.mock import patch

from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


def large_criteria(criteria):
    return {**criteria, **{f"other {index:02d}": None for index in range(53 - len(criteria))}}


class DecisionEngine(MockEngine):
    info = {"decision_scores": 1, "prefix_pin": 1, "decision_prefix_pin": 1}

    def score_options(self, prompt, options, pin, cancel, *, logprobs=False):
        options = list(options)
        self.requests.append((prompt, options, pin))
        if logprobs:
            if options == [ord('"'), ord('b')]:
                return (math.log(0.4), math.log(0.5))
            return (math.log(0.2),) * len(options)
        if len(options) == 52:
            return (0,) * 51 + (1,)
        return (0.25, 0.75) if len(options) == 2 else (0.1, 0.2, 0.7)


class SystemOneTest(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = DecisionEngine(self.tok, "hello")
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        self.svc = Service(self.engine, self.tok, template)
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/systemone"

    def post(self, questions, *, sequence=False, **kwargs):
        body = {"model": "basalt", "state": {"message": "I was charged twice"}, "questions": questions, **kwargs}
        req = urllib.request.Request(self.url + ("/sequence" if sequence else ""), json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.load(response)

    def test_mixed_questions_and_shared_prefix(self):
        result = self.post({
            "billing": {"type": "noul", "instructions": "Did they ask about billing?"},
            "available": {"type": "choice", "criteria": {"billing team": None}},
            "team": {"type": "choice", "criteria": {"shipping": None, "billing team": "charges"}},
            "urgency": {"type": "score", "criteria": ["Today", "Soon", {"priority": "High"}]},
        })
        answers = result["answers"]
        self.assertEqual(list(answers), ["billing", "available", "team", "urgency"])
        self.assertEqual(answers["billing"], {"type": "noul", "noul": 0.75})
        self.assertEqual(answers["available"], {"type": "choice", "choice": "billing team", "confidence": 1,
                                                "probabilities": {"billing team": 1}})
        self.assertEqual(answers["team"]["choice"], "billing team")
        self.assertEqual(answers["team"]["confidence"], 0.5)
        self.assertAlmostEqual(answers["urgency"]["score"], 1.6)
        self.assertEqual(answers["urgency"]["legend"]["2"], {"priority": "High"})
        self.assertEqual(result["usage"]["output_tokens"], 0)
        first, second, third = self.engine.requests
        self.assertEqual(result["usage"]["input_tokens"], sum(len(ids) for ids, _, _ in self.engine.requests))
        self.assertGreater(first[2], 0)
        self.assertTrue(all(ids[:pin] == first[0][:first[2]] for ids, _, pin in (second, third)))
        self.assertEqual(third[1], list(map(ord, "ABC")))
        self.assertNotIn("Did they ask about billing?", self.tok.decode(third[0]))

    def test_single_choice_skips_engine_and_reports_zero_usage(self):
        self.engine.info = {}
        with patch.object(self.svc, "ensure_loaded") as load:
            result = self.post({"route": {"type": "choice", "criteria": {"refund": None}}})
        load.assert_not_called()
        self.assertEqual(result["answers"]["route"], {"type": "choice", "choice": "refund", "confidence": 1,
                                                       "probabilities": {"refund": 1}})
        self.assertEqual(result["usage"], {"input_tokens": 0, "output_tokens": 0})
        self.assertFalse(self.engine.requests)

    def test_invalid_request_reaches_no_engine(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post({"ok": {"type": "noul", "instructions": "Is it OK?"},
                       "bad": {"type": "score", "criteria": ["only one"]}})
        with caught.exception as reply:
            self.assertEqual(reply.code, 400)
        self.assertFalse(self.engine.requests)

    def test_unsupported_worker(self):
        self.engine.info = {}
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post({"yes": {"type": "noul", "instructions": "Is it OK?"}})
        with caught.exception as reply:
            self.assertEqual(reply.code, 400)
        self.assertFalse(self.engine.requests)

    def test_single_token_endpoint_accepts_52_case_sensitive_labels(self):
        criteria = {f"option {index}": None for index in range(52)}
        result = self.post({"route": {"type": "choice", "criteria": criteria}})
        self.assertEqual(result["answers"]["route"]["choice"], "option 51")
        self.assertEqual(self.engine.requests[0][1], list(map(ord, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")))
        sequence = self.post({"route": {"type": "choice", "criteria": criteria}}, sequence=True)
        self.assertEqual(sequence, result)
        self.assertEqual(self.engine.requests[1], self.engine.requests[0])
        criteria["option 52"] = None
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post({"route": {"type": "choice", "criteria": criteria}})
        with caught.exception as reply:
            self.assertEqual(reply.code, 400)
        self.assertEqual(len(self.engine.requests), 2)

    def test_sequence_uses_single_token_scoring_for_small_choice_lists(self):
        result = self.post({"route": {"type": "choice", "criteria": {"a": None, "a long option": None}}},
                           sequence=True)
        self.assertEqual(result["answers"]["route"]["choice"], "a long option")
        self.assertEqual(len(self.engine.requests), 1)
        self.assertEqual(self.engine.requests[0][1], list(map(ord, "AB")))

    def test_sequence_scores_a_prefix_choice_and_its_extension(self):
        criteria = large_criteria({"a": None, "ab": None})
        result = self.post({"route": {"type": "choice", "criteria": criteria},
                            "yes": {"type": "noul", "instructions": "Is it OK?"}}, sequence=True)
        answer = result["answers"]["route"]
        self.assertEqual(set(answer["probabilities"]), set(criteria))
        self.assertAlmostEqual(answer["probabilities"]["a"] / answer["probabilities"]["ab"], 4)
        self.assertEqual(result["answers"]["yes"]["noul"], 0.75)
        first, second = [row for row in self.engine.requests if self.tok.decode(row[0]).endswith(('"a', '"ab'))]
        self.assertEqual(self.tok.decode(first[0][-10:]), 'Answer:\n"a')
        self.assertEqual(second[0], first[0] + [ord("b")])
        self.assertEqual(second[1], [ord('"')])
        self.assertEqual(first[2], second[2])
        self.assertIn('"option":"other 50"', self.tok.decode(first[0]))
        self.assertEqual(result["usage"]["input_tokens"], sum(len(row[0]) for row in self.engine.requests))

    def test_sequence_scores_more_than_52_tokens_in_one_row(self):
        criteria = {char: None for char in ascii_letters + "0"}
        result = self.post({"route": {"type": "choice", "criteria": criteria}}, sequence=True)
        self.assertEqual(set(result["answers"]["route"]["probabilities"]), set(criteria))
        self.assertEqual(self.engine.requests[0][1], list(map(ord, criteria)))

    def test_sequence_option_limit_is_validated_before_inference(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post({"route": {"type": "choice", "criteria": {str(index): None for index in range(513)}}},
                      sequence=True)
        with caught.exception as reply:
            self.assertEqual(reply.code, 400)
            self.assertIn("512", json.load(reply)["error"]["message"])
        self.assertFalse(self.engine.requests)

    def test_sequence_treats_choice_keys_as_literal_json(self):
        original = 'é"\n<|im_end|>'
        result = self.post({"route": {"type": "choice", "criteria": large_criteria({original: None, "a": None})}},
                           sequence=True)
        self.assertIn(original, result["answers"]["route"]["probabilities"])
        suffix = [token for prompt, options, _ in self.engine.requests for token in options]
        self.assertTrue(all(token < 256 for token in suffix))
        self.assertIn(ord("\\"), suffix)

    def test_sequence_row_budget_is_validated_before_inference(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post({"route": {"type": "choice", "criteria": large_criteria({"a" * 520: None, "b": None})}},
                      sequence=True)
        with caught.exception as reply:
            self.assertEqual(reply.code, 400)
            self.assertIn("512", json.load(reply)["error"]["message"])
        self.assertFalse(self.engine.requests)


class DecisionProtocolTest(unittest.TestCase):
    def test_score_consumes_done_without_a_text_token(self):
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        engine.ended = False
        engine.last = {}
        engine.info = {"prefix_pin": 1}
        engine.lines = queue.Queue()
        engine.lines.put("SCORE 0.25 0.75")
        engine.lines.put("DONE 0 6 1.0 2.0 length 0 0 3")
        self.assertEqual(engine.score_options([1, 2, 3, 4, 5, 6], [7, 9], 3, threading.Event()), (0.25, 0.75))
        self.assertEqual(engine.proc.stdin.getvalue(), "GEN 1 score_ids=7,9 pin=3 1,2,3,4,5,6\n")
        self.assertEqual(engine.last["reused"], 3)
        self.assertTrue(engine.lines.empty())

    def test_sequence_score_can_read_one_full_vocabulary_log_probability(self):
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        engine.ended = False
        engine.last = {}
        engine.info = {"decision_prefix_pin": 1}
        engine.lines = queue.Queue()
        engine.lines.put("SCORE -2.5")
        engine.lines.put("DONE 0 6 1.0 2.0 length 0 0 3")
        result = engine.score_options([1, 2, 3, 4, 5, 6], [7], 3, threading.Event(), logprobs=True)
        self.assertEqual(result, (-2.5,))
        self.assertEqual(engine.proc.stdin.getvalue(), "GEN 1 score_logprobs=7 pin=3 1,2,3,4,5,6\n")
        self.assertTrue(engine.lines.empty())
