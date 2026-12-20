"""The prefix hint through the HTTP handler, including malformed streamed requests."""
import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.api.prefix import REQUEST_KEY
from serve.engine.priority import BACKGROUND
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class PrefixHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "ok", max_context=4096)
        cls.engine.info = {"prefix_pin": 1}
        cls.httpd = serve(Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")), port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}/v1/chat/completions"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, spec, *, stream=False, **fields):
        body = {"model": "basalt", "max_tokens": 4, "stream": stream,
                "messages": [{"role": "system", "content": "Long document."},
                             {"role": "user", "content": "A question."}], "strata_prefix": spec}
        body.update(fields)
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read().decode()

    def test_priority_requires_capability_and_keeps_pins_foreground(self):
        self.assertEqual(self.post(None, priority="background")[0], 400)
        self.assertEqual(self.post(None, priority="urgent")[0], 400)
        self.engine.info["priority"] = 1
        self.addCleanup(self.engine.info.pop, "priority")
        self.assertEqual(self.post({"tokens": 3}, priority="background")[0], 400)
        for streaming in (False, True):
            for priority in ("background", "foreground"):
                status, body = self.post(None, stream=streaming, priority=priority)
                self.assertEqual(status, 200, body)
                self.assertEqual(BACKGROUND in self.engine.requests[-1][1], priority == "background")
            self.assertEqual(self.post({"tokens": 3}, stream=streaming)[0], 200)
            self.assertEqual(self.engine.requests[-1][1][REQUEST_KEY], 3)

    def test_streaming_output_counts_are_opt_in(self):
        for enabled in (False, True):
            status, body = self.post(None, stream=True, stream_options={"adamant_token_counts": enabled},
                                     reasoning_effort="none")
            self.assertEqual(status, 200)
            chunks = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]
            counts = [c["adamant_completion_tokens"] for c in chunks if "adamant_completion_tokens" in c]
            self.assertEqual(counts, [1, 2] if enabled else [])
            self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 3)

    def test_hints_reach_engine_as_token_prefixes(self):
        for spec in ({"tokens": 3}, {"messages": 1}, {"message": 0, "chars": 4}):
            for stream in (False, True):
                with self.subTest(spec=spec, stream=stream):
                    self.engine.requests.clear()
                    status, body = self.post(spec, stream=stream)
                    self.assertEqual(status, 200, body)
                    ids, sampling = self.engine.requests[0]
                    pin = sampling.get(REQUEST_KEY)
                    self.assertIsInstance(pin, int)
                    self.assertGreater(pin, 0)
                    self.assertLess(pin, len(ids) - 1)
                    self.assertEqual(ProcessEngine.sampling_keys({REQUEST_KEY: pin}), f" pin={pin}")
                    if "tokens" in spec:
                        self.assertEqual(pin, spec["tokens"])

    def test_malformed_hints_fail_before_the_engine_or_stream(self):
        bad = (True, 1, "x", [], {}, {"tokens": True}, {"tokens": 0}, {"tokens": 1.0},
               {"messages": -1}, {"messages": 1, "tokens": 2}, {"message": 0},
               {"message": -1, "chars": 2}, {"message": 0, "chars": False},
               {"message": 0, "chars": 0}, {"extra": 1})
        for spec in bad:
            for stream in (False, True):
                with self.subTest(spec=spec, stream=stream):
                    self.engine.requests.clear()
                    status, body = self.post(spec, stream=stream)
                    self.assertEqual(status, 400, body)
                    self.assertIn("strata_prefix", json.loads(body)["error"]["message"])
                    self.assertEqual(self.engine.requests, [])

    def test_character_cut_respects_a_token_merge_across_the_boundary(self):
        class MergeTokenizer(ByteTokenizer):
            def encode(self, text, *args, **kwargs):
                ids = super().encode(text, *args, **kwargs)
                out = []
                while ids:
                    if ids[:2] == [ord("a"), ord("b")]:
                        out.append(1000)
                        ids = ids[2:]
                    else:
                        out.append(ids[0])
                        ids = ids[1:]
                return out

        tok = MergeTokenizer()
        engine = MockEngine(tok, "ok", max_context=4096)
        engine.info = {"prefix_pin": 1, "text_prompt": 1}
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        messages = [{"role": "user", "content": "ab question"}]
        spec = {"message": 0, "chars": 1}
        text, plain = svc.render_text(messages, None, {})
        prompt = PromptText(tok, text, plain)
        head = svc._prefix_head(spec, messages, None, {}, False)
        full = prompt.tokenize(joined_tail=True)
        common = next((i for i, (a, b) in enumerate(zip(head, full)) if a != b), min(len(head), len(full)))
        self.assertEqual(common, len(head) - 1)
        self.assertEqual(svc.resolve_prefix(spec, messages, None, {}, prompt), common)
        self.assertIsNone(prompt.n)

    def test_open_assistant_continuation_is_part_of_the_prefix(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=4096)
        engine.info = {"prefix_pin": 1, "text_prompt": 1}
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        messages = [{"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "Document and answer"}]
        spec = {"message": 1, "chars": 8}
        text, plain = svc.render_text(messages, None, {}, continue_assistant=True)
        prompt = PromptText(tok, text, plain)
        head = svc._prefix_head(spec, messages, None, {}, True)
        pin = svc.resolve_prefix(spec, messages, None, {}, prompt, continue_assistant=True)
        self.assertEqual(pin, len(head))
        self.assertEqual(head, tok.encode(text[:text.index("Document") + 8], parse_special=True))
        self.assertIsNone(prompt.n)

    def test_unusable_but_well_formed_hints_are_ignored(self):
        for spec in ({"tokens": 100000}, {"messages": 2}, {"message": 5, "chars": 1},
                     {"message": 0, "chars": 100000}, None):
            with self.subTest(spec=spec):
                self.engine.requests.clear()
                status, body = self.post(spec)
                self.assertEqual(status, 200, body)
                self.assertFalse(self.engine.requests[0][1].get(REQUEST_KEY))

    def test_source_message_cut_stops_before_results_reordered_across_it(self):
        calls = [{"id": i, "type": "function", "function": {"name": "lookup", "arguments": "{}"}} for i in ("a", "b")]
        messages = [
            {"role": "user", "content": "Look up two values."},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "b", "content": "Result B"},
            {"role": "tool", "tool_call_id": "a", "content": "Result A"},
            {"role": "user", "content": "Compare them."},
        ]
        for spec, includes_results in (({"messages": 3}, False), ({"message": 2, "chars": 8}, False),
                                       ({"messages": 4}, True)):
            with self.subTest(spec=spec):
                self.engine.requests.clear()
                status, body = self.post(spec, messages=messages)
                self.assertEqual(status, 200, body)
                ids, sampling = self.engine.requests[0]
                prompt = self.engine.tok.decode(ids)
                self.assertLess(prompt.index("Result A"), prompt.index("Result B"))
                pin = self.engine.tok.decode(ids[:sampling[REQUEST_KEY]])
                self.assertEqual("Result A" in pin, includes_results)
                self.assertEqual("Result B" in pin, includes_results)


if __name__ == "__main__":
    unittest.main()
