import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from serve.engine.slop_filter import SlopFilter, available
from serve.util.text import ByteTokenizer


def sample(char, top=()):
    return {"id": ord(char), "logprob": -0.1, "top": list(top)}


class SlopRulesTests(unittest.TestCase):
    def test_default_file_loads(self):
        from serve.engine.slop_rules import load_rules
        rules = load_rules()
        self.assertEqual(rules.words["singing"], 200)
        self.assertEqual(rules.ngrams[("above", "whisper")], 5)
        self.assertIn("gossip/gossiping/etc", rules.regexes)
        self.assertEqual(rules.words["734"], 0)
        pattern, ppm = rules.regexes["Write in English. No Chinese/Japanese/Korean characters."]
        self.assertEqual(ppm, 0)
        self.assertIsNotNone(pattern.search("汉"))

    def test_replacement_and_ordered_additions(self):
        from serve.engine.slop_rules import load_rules
        with TemporaryDirectory() as directory:
            base = Path(directory) / "base.yaml"
            first = Path(directory) / "first.yaml"
            last = Path(directory) / "last.yaml"
            base.write_text("default: 10\nslopwords:\n  apple: default\nngrams:\n  Cold Stone: 1\nregexes:\n  - {name: test, pattern: /old/, ppm: 0}\n")
            first.write_text("slopwords:\n  banana: default\n  apple: 2\n")
            last.write_text("slopwords:\n  apple: 3\nngrams:\n  cold stone: 2\nregexes:\n  - {name: test, pattern: /new/, ppm: 1}\n")
            rules = load_rules(base, [first, last])
            self.assertEqual(rules.words["apple"], 3)
            self.assertEqual(rules.words["banana"], 10)
            self.assertNotIn("singing", rules.words)
            self.assertEqual(rules.ngrams[("cold", "stone")], 2)
            pattern, ppm = rules.regexes["test"]
            self.assertEqual(ppm, 1)
            self.assertIsNotNone(pattern.search("new"))
            self.assertIsNone(pattern.search("old"))

    def test_invalid_yaml_is_rejected(self):
        from serve.engine.slop_rules import load_rules
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.yaml"
            path.write_text("slopwords: [unterminated\n")
            with self.assertRaises(ValueError):
                load_rules(path)


class SlopGuardTests(unittest.TestCase):
    def setUp(self):
        from serve.engine.slop_rules import load_rules
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name) / "rules.yaml"
        path.write_text("default: 0\nngram_default: 0\nslopwords:\n  amber: default\n"
                        "ngram_whitelist: [skeever]\nngrams:\n  'cold stone': default\n"
                        "regexes:\n  - name: forbidden\n    pattern: '/red moon/i'\n    ppm: 0\n")
        self.rules = load_rules(path)

    def guard(self, banned=()):
        return SlopFilter(ByteTokenizer(), {257}, False, banned_ids=banned, rules=self.rules)

    def test_word_boundary_does_not_match_inside_word(self):
        guard = self.guard()
        for char in "chamber ":
            reply, _ = guard.step(sample(char), 100, False)
            self.assertEqual(reply, "GKEEP")

    def test_whole_word_and_prefix(self):
        for text, blocked in (("amber ", True), ("ambergris ", False), ("chamber ", False)):
            guard = self.guard()
            replies = [guard.step(sample(c), 100, False)[0] for c in text]
            self.assertEqual(any(r != "GKEEP" for r in replies), blocked, text)

    def test_ngram_skips_whitelisted_words(self):
        guard = self.guard()
        replies = [guard.step(sample(c), 100, False)[0] for c in "cold skeever stone "]
        self.assertIn("GEND", replies)

    def test_eos_rejects_unfinished_forbidden_word(self):
        guard = self.guard()
        for char in "amber":
            guard.step(sample(char), 100, False)
        reply, approved = guard.step({"id": 257, "logprob": 0, "top": []}, 100, True)
        self.assertEqual(reply, "GEND")
        self.assertFalse(approved)

    def test_hard_ban_skips_alternative(self):
        guard = self.guard({ord("x")})
        guard.step(sample("a", [(ord("x"), -0.2), (ord("y"), -0.3)]), 100, False)
        for char in "mber":
            guard.step(sample(char), 100, False)
        reply, approved = guard.step(sample(" "), 100, False)
        self.assertTrue(reply.endswith(" 121"))
        self.assertEqual(approved[-1]["id"], ord("y"))

    def test_thinking_excluded(self):
        guard = SlopFilter(ByteTokenizer(), {257}, True, rules=self.rules)
        for char in "amber </think>amber ":
            reply, _ = guard.step(sample(char), 100, False)
        self.assertEqual(reply, "GEND")

    def test_regex_with_unicode_prefix(self):
        guard = self.guard()
        data = "é red moon".encode()
        for byte in data:
            reply, _ = guard.step({"id": byte, "logprob": -0.1, "top": []}, 100, False)
        self.assertEqual(reply, "GEND")

    def test_ppm_threshold(self):
        from serve.engine.slop_filter import _Matcher
        rules = SimpleNamespace(words={"amber": 500000}, ngrams={}, regexes={}, ignored=set())
        matcher = _Matcher(rules)
        end, state = matcher.scan("plain amber ")
        self.assertIsNone(end)
        matcher.commit(state)
        self.assertIsNotNone(matcher.scan("amber ")[0])

    def test_whitespace_alternative_cannot_join_ngram(self):
        class Pieces:
            special_tokens = {}
            def token_bytes(self, token):
                return [b"cold", b" stone ", b"stone ", b" other "][token]
        guard = SlopFilter(Pieces(), set(), False, rules=self.rules)
        guard.step({"id": 0, "logprob": -0.1, "top": []}, 100, False)
        reply, approved = guard.step({"id": 1, "logprob": -0.1, "top": [(2, -0.2), (3, -0.3)]}, 100, False)
        self.assertTrue(reply.endswith(" 3"))
        self.assertEqual(approved[-1]["id"], 3)

    def test_rollback_does_not_resend_pending_tokens(self):
        guard = self.guard()
        guard.step(sample("a", [(ord("x"), -0.2)]), 100, False)
        for char in "mber":
            guard.step(sample(char), 100, False)
        reply, approved = guard.step(sample(" "), 100, False)
        self.assertTrue(reply.startswith("GCHANGE "))
        reply, approved = guard.step(sample(" "), 100, False)
        self.assertEqual(reply, "GKEEP")
        self.assertNotIn(ord("a"), [item["id"] for item in approved])

    def test_regex_triggers_guard(self):
        guard = self.guard()
        for char in "red moo":
            self.assertEqual(guard.step(sample(char), 100, False)[0], "GKEEP")
        reply, _ = guard.step(sample("n"), 100, False)
        self.assertNotEqual(reply, "GKEEP")


class BuiltinSlopFilterHTTPTests(unittest.TestCase):
    def test_health_and_request_get_live_policy(self):
        import json
        import urllib.request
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
        from serve.engine.slop_rules import load_rules
        svc.slop_filter = load_rules()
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
