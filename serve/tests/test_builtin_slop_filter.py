import unittest
from types import SimpleNamespace

from serve.engine.slop_filter import SlopFilter, available
from serve.util.text import ByteTokenizer


def sample(char, top=()):
    return {"id": ord(char), "logprob": -0.1, "top": list(top)}


class BuiltinSlopFilterTests(unittest.TestCase):
    def guard(self, **kwargs):
        return SlopFilter(ByteTokenizer(), {257}, False, **kwargs)

    def feed(self, guard, text):
        for char in text:
            reply, _ = guard.step(sample(char), 20, False)
            self.assertEqual(reply, "GKEEP")

    def test_replaces_completion_case_insensitive_and_folded_whitespace(self):
        guard = self.guard()
        self.feed(guard, "A  TESTAMENT\nT")
        reply, approved = guard.step(sample("O", [(257, -0.2), (ord("x"), -0.3)]), 10, False)
        self.assertEqual(reply, "GCHANGE 14 14 1 120")
        self.assertEqual(approved[0]["id"], ord("x"))
        self.assertTrue(approved[0]["guard_forced"])

    def test_stops_when_no_safe_alternative_or_budget(self):
        for remaining, top in [(10, []), (1, [(ord("x"), -0.2)])]:
            guard = self.guard()
            self.feed(guard, "a testament t")
            self.assertEqual(guard.step(sample("o", top), remaining, False), ("GEND", []))
            self.assertTrue(guard.done)

    def test_thinking_is_not_filtered_but_answer_is(self):
        guard = SlopFilter(ByteTokenizer(), {257}, True)
        self.feed(guard, "a testament to</think>a testament t")
        reply, _ = guard.step(sample("o", [(ord("x"), -0.2)]), 10, False)
        self.assertTrue(reply.startswith("GCHANGE "))

    def test_availability_requires_enabled_guard_capability_and_no_batch(self):
        service = SimpleNamespace(slop_filter=True, engine=SimpleNamespace(info={"generation_guards": 1}, batch=0))
        self.assertTrue(available(service))
        service.engine.batch = 1
        self.assertFalse(available(service))
        service.engine.batch = 0
        service.engine.info = {}
        self.assertFalse(available(service))
        service.slop_filter = False
        service.engine.info = {"generation_guards": 1}
        self.assertFalse(available(service))

class PieceTokenizer:
    special_tokens = {}

    def __init__(self, pieces):
        self.pieces = pieces

    def token_bytes(self, token_id):
        return self.pieces[token_id].encode()


class BuiltinSlopFilterTokenTests(unittest.TestCase):
    def test_replacement_does_not_join_banned_phrase(self):
        tokenizer = PieceTokenizer(['The air was thick', ' with', 'with', '.'])
        guard = SlopFilter(tokenizer, set(), False)
        guard.step({'id': 0, 'logprob': -0.1, 'top': []}, 20, False)
        reply, approved = guard.step({'id': 1, 'logprob': -0.1, 'top': [(2, -0.2), (3, -0.3)]}, 19, False)
        self.assertEqual(reply, 'GCHANGE 1 1 1 3')
        self.assertEqual(approved[0]['id'], 3)

    def test_phrase_requires_start_of_word(self):
        tokenizer = PieceTokenizer(['nothe air was thick with'])
        guard = SlopFilter(tokenizer, set(), False)
        reply, approved = guard.step({'id': 0, 'logprob': -0.1, 'top': []}, 20, False)
        self.assertEqual(reply, 'GKEEP')
        self.assertEqual(approved[0]['id'], 0)

    def test_hard_banned_alternative_is_skipped(self):
        guard = SlopFilter(ByteTokenizer(), {257}, False, banned_ids={ord('x')})
        for char in 'a testament t':
            guard.step(sample(char), 20, False)
        reply, approved = guard.step(sample('o', [(ord('x'), -0.2), (ord('y'), -0.3)]), 10, False)
        self.assertTrue(reply.endswith(' 121'))
        self.assertEqual(approved[0]['id'], ord('y'))


class BuiltinSlopFilterHTTPTests(unittest.TestCase):
    def test_health_and_request_get_live_policy(self):
        import json
        import urllib.request
        from pathlib import Path
        from serve.engine.guards import GUARD_KEY
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service

        class RecordingEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.policy = sampling[GUARD_KEY]
                yield from super().generate(ids, max_new, sampling, cancel, embeddings)

        tok = ByteTokenizer()
        engine = RecordingEngine(tok, 'Hello')
        engine.info = {'generation_guards': 1}
        svc = Service(engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / 'chat_template.jinja'))
        svc.slop_filter = True
        httpd = serve(svc, port=0)
        base = f'http://127.0.0.1:{httpd.server_address[1]}'
        try:
            with urllib.request.urlopen(base + '/health') as response:
                self.assertEqual(json.load(response)['slop_filter'], 1)
            body = {'model': 'basalt', 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 20, 'enable_thinking': False}
            request = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=30) as response:
                self.assertEqual(response.status, 200)
                json.load(response)
            self.assertIsInstance(engine.policy, SlopFilter)
        finally:
            httpd.shutdown()
            httpd.server_close()
