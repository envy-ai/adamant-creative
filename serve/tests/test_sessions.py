import hashlib
import http.client
import json
import unittest
from unittest.mock import patch
from pathlib import Path

from serve.api.sessions import Registry, SessionMiss, digest
from serve.config import build_parser
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer
from serve.prompt import PromptText
from tools.tokenizer import Tokenizer, BYTE_TO_UNICODE


class RegistryTests(unittest.TestCase):
    def test_cached_tokenization_matches_full_encoding_and_tokenizer_identity(self):
        tokens = list(BYTE_TO_UNICODE.values()) + ["<special>"]
        types = [1] * 256 + [3]
        tok = Tokenizer(tokens, [], token_types=types)
        other = Tokenizer(tokens, [], token_types=types)
        tx = Registry().begin("a", "m", [{"role": "user", "content": "x"}])
        text = "long input " * 120 + "<special>" + "tail text " * 120
        plain = [(text.index("<special>"), text.index("<special>") + len("<special>"))]
        expected = PromptText(tok, text, plain=plain).tokenize()
        with patch.object(tok, "_encode_plain", wraps=tok._encode_plain) as encode:
            self.assertEqual(PromptText(tok, text, plain=plain).tokenize(session=tx), expected)
            count = encode.call_count
            self.assertGreater(count, 0)
            self.assertEqual(PromptText(tok, text, plain=plain).tokenize(session=tx), expected)
            self.assertEqual(encode.call_count, count)
            self.assertEqual(PromptText(tok, text).tokenize(session=tx), PromptText(tok, text).tokenize())
        with patch.object(other, "_encode_plain", wraps=other._encode_plain) as encode_other:
            self.assertEqual(PromptText(other, text, plain=plain).tokenize(session=tx), expected)
            self.assertGreater(encode_other.call_count, 0)
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        svc = Service(MockEngine(tok, "ok", max_context=16384), tok, template)
        messages = [{"role": "user", "content": "shared " * 200}, {"role": "user", "content": "next"}]
        spec = {"messages": 1}
        self.assertEqual(svc._prefix_head(spec, messages, None, {}, False, session=tx),
                         svc._prefix_head(spec, messages, None, {}, False))
        tx.abort()

    def test_cache_configuration(self):
        args = build_parser().parse_args(["--session-cache-mib", "8", "--session-cache-count", "32",
                                          "--session-idle-seconds", "600"])
        self.assertEqual((args.session_cache_mib, args.session_cache_count, args.session_idle_seconds), (8, 32, 600))

    def test_digest_uses_javascript_utf16_key_order_and_unicode(self):
        value = {"\ue000": "雪", "😀": {"b": 0, "a": False}}
        canonical = '{"😀":{"a":false,"b":0},"":"雪"}'.encode()
        self.assertEqual(digest(value), hashlib.sha256(canonical).hexdigest())

    def test_revisions_owner_abort_and_both_bases(self):
        registry = Registry()
        original = [{"role": "user", "content": "hello"}]
        reply = {"role": "assistant", "content": "hi"}
        first = registry.begin("alice", "model", original).commit(reply)
        suffix = [{"role": "user", "content": "next"}]
        spec = {"op": "continue", "id": first["id"], "revision": first["revision"],
                "base": "input_and_reply", "messages_digest": digest(original + [reply] + suffix)}
        with self.assertRaises(SessionMiss):
            registry.resume("bob", "model", spec, suffix)
        with self.assertRaises(SessionMiss):
            registry.resume("alice", "other", spec, suffix)
        transaction = registry.resume("alice", "model", spec, suffix)
        self.assertEqual(transaction.messages, original + [reply] + suffix)
        with self.assertRaises(SessionMiss):
            registry.resume("alice", "model", spec, suffix)
        transaction.abort()
        transaction = registry.resume("alice", "model", spec, suffix)
        second = transaction.commit(None)
        self.assertEqual(second["revision"], first["revision"] + 1)
        self.assertIsNone(second["reply_digest"])
        with self.assertRaises(SessionMiss):
            registry.resume("alice", "model", spec, suffix)
        next_spec = {**spec, "revision": second["revision"], "base": "input",
                     "messages_digest": digest(transaction.messages + suffix)}
        third = registry.resume("alice", "model", next_spec, suffix)
        self.assertEqual(third.messages, original + [reply] + suffix + suffix)
        third.abort()
        registry.invalidate("model")
        with self.assertRaises(SessionMiss):
            registry.resume("alice", "model", next_spec, suffix)
        registry.release("alice", first["id"])
        registry.release("alice", first["id"])

    def test_digest_mismatch_and_capacity_eviction(self):
        registry = Registry(max_sessions=1)
        first = registry.begin("a", "m", [{"role": "user", "content": "one"}]).commit(None)
        spec = {"op": "continue", "id": first["id"], "revision": 1, "base": "input",
                "messages_digest": digest([])}
        with self.assertRaises(SessionMiss):
            registry.resume("a", "m", spec, [])
        registry.begin("a", "m", [{"role": "user", "content": "two"}]).commit(None)
        with self.assertRaises(SessionMiss):
            registry.resume("a", "m", spec, [])

    def test_expiry_and_release_are_idempotent(self):
        with patch("serve.api.sessions.time.monotonic", return_value=100) as clock:
            registry = Registry(ttl=5)
            meta = registry.begin("a", "m", [{"role": "user", "content": "x"}]).commit(None)
            spec = {"op": "continue", "id": meta["id"], "revision": 1, "base": "input",
                    "messages_digest": digest([{"role": "user", "content": "x"}])}
            clock.return_value = 106
            with self.assertRaises(SessionMiss):
                registry.resume("a", "m", spec, [])
            registry.release("a", meta["id"])
            registry.release("a", meta["id"])


class HttpTests(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        self.service = Service(MockEngine(tok, "Hello.", max_context=16384), tok, template)
        self.service.sessions = Registry()
        self.server = serve(self.service, port=0)
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def request(self, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request("GET" if body is None else "POST", path,
                               None if body is None else json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_begin_continue_miss_and_release(self):
        status, health = self.request("/health")
        self.assertEqual((status, health["tinybrain_sessions"]), (200, 1))
        messages = [{"role": "user", "content": "hello"}]
        status, first = self.request("/v1/chat/completions", {"model": "basalt", "messages": messages,
                                                            "adamant_session": {"op": "begin"}})
        self.assertEqual(status, 200, first)
        meta = first["adamant_session"]
        reply = {"role": "assistant", "content": first["choices"][0]["message"]["content"]}
        suffix = [{"role": "user", "content": "next"}]
        spec = {"op": "continue", "id": meta["id"], "revision": meta["revision"],
                "base": "input_and_reply", "messages_digest": digest(messages + [reply] + suffix)}
        status, second = self.request("/v1/adamant/sessions/continue", {"model": "basalt", "messages": suffix,
                                                                      "adamant_session": spec})
        self.assertEqual(status, 200, second)
        self.assertEqual(second["adamant_session"]["revision"], meta["revision"] + 1)
        status, missed = self.request("/v1/adamant/sessions/continue", {"model": "basalt", "messages": suffix,
                                                                      "adamant_session": spec})
        self.assertEqual(status, 409, missed)
        self.assertEqual(missed["error"]["code"], "adamant_session_miss")
        for _ in range(2):
            self.assertEqual(self.request("/v1/adamant/sessions/release", {"id": meta["id"]})[0], 200)

    def test_tool_suffix_and_prefix_match_full_request_after_failed_validation(self):
        from serve.tests.test_chat_tool_results import history
        from serve.api.prefix import REQUEST_KEY

        self.service.engine.info = {"prefix_pin": 1}
        options = {"model": "basalt", "chat_template_kwargs": {"enable_thinking": False}}
        full = history()
        path = "/v1/chat/completions"
        status, result = self.request(path, {**options, "messages": full[:1], "adamant_session": {"op": "begin"}})
        self.assertEqual(status, 200, result)
        meta = result["adamant_session"]
        spec = {"op": "continue", "id": meta["id"], "revision": 1,
                "base": "input", "messages_digest": digest(full)}
        delta = {**options, "adamant_session": spec, "messages": full[1:], "strata_prefix": {"messages": 1}}
        resume = "/v1/adamant/sessions/continue"
        self.assertEqual(self.request(resume, {**delta, "temperature": -1})[0], 400)
        self.assertEqual(len(self.service.engine.requests), 1)
        status, result = self.request(resume, delta)
        self.assertEqual(status, 200, result)
        status, reference = self.request(path, {**options, "messages": full, "strata_prefix": delta["strata_prefix"]})
        self.assertEqual(status, 200, reference)
        (ids, opts), (expected, normal) = self.service.engine.requests[-2:]
        self.assertEqual(ids, expected)
        self.assertEqual(opts[REQUEST_KEY], normal[REQUEST_KEY])
        self.assertEqual(result["usage"], reference["usage"])

    def test_each_revision_gets_its_own_guard_policy(self):
        from serve.engine.guards import GUARD_KEY

        self.service.engine.info = {"generation_guards": 1}
        self.service.guard_worker = "mock"
        options = {"model": "basalt", "chat_template_kwargs": {"enable_thinking": False}}
        messages = [{"role": "user", "content": "one"}]
        status, first = self.request("/v1/chat/completions", {
            **options, "messages": messages, "adamant_session": {"op": "begin"},
            "generation_guards": {"prefill": "<first>"}})
        self.assertEqual(status, 200, first)
        meta = first["adamant_session"]
        suffix = [{"role": "assistant", "content": "edited"}, {"role": "user", "content": "two"}]
        status, second = self.request("/v1/adamant/sessions/continue", {
            **options, "messages": suffix, "generation_guards": {"prefill": "<second>"},
            "adamant_session": {"op": "continue", "id": meta["id"], "revision": 1,
                                "base": "input", "messages_digest": digest(messages + suffix)}})
        self.assertEqual(status, 200, second)
        earlier, current = [opts[GUARD_KEY] for _, opts in self.service.engine.requests]
        self.assertIsNot(earlier, current)
        self.assertEqual(earlier.guards["prefill"], "<first>")
        self.assertEqual(current.guards["prefill"], "<second>")

    def test_native_engine_without_guard_capability_disables_sessions(self):
        self.service.engine.spawn = object()
        self.service.engine.info = {}
        self.assertEqual(self.request("/health")[1]["tinybrain_sessions"], 0)
        status, body = self.request("/v1/chat/completions", {"model": "basalt", "messages": [
            {"role": "user", "content": "hello"}], "adamant_session": {"op": "begin"}})
        self.assertEqual(status, 409, body)
        self.assertEqual(body["error"]["code"], "adamant_session_miss")

    def test_streaming_begin_has_metadata_only_in_final_chunk(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps({"model": "basalt", "stream": True,
                      "messages": [{"role": "user", "content": "hi"}],
                      "adamant_session": {"op": "begin"}}), {"Content-Type": "application/json"})
            response = c.getresponse()
            self.assertEqual(response.status, 200)
            lines = response.read().decode().splitlines()
            chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
            metadata = [chunk["adamant_session"] for chunk in chunks if "adamant_session" in chunk]
            self.assertEqual(len(metadata), 1)
            self.assertEqual(chunks[-1]["adamant_session"], metadata[0])
            self.assertEqual(metadata[0]["input_count"], 1)
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main()
