"""HTTP and protocol coverage for sampled token logprobs without a model."""
import io
import json
import queue
import threading
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.logprobs import parse_sample
from serve.engine.errors import EngineError
from serve.engine.mock import MockEngine
from serve.engine.guards import GUARD_PROGRESS, GuardSession
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer


class SampleEngine(MockEngine):
    def __init__(self, tok, script):
        super().__init__(tok, script, max_context=4096)
        self.info = {"logprobs": 1, "entropy_bits": 1}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if isinstance(ids, PromptText):
            self.seen_prompt = ids.text
            ids.set_counted(len(self.tok.encode(ids.text, parse_special=True)), max_new)
            ids = ids.ids()
        else:
            self.seen_prompt = self.tok.decode(ids)
        for token in super().generate(ids, max_new, sampling, cancel, embeddings):
            if sampling.get("logprobs") is True:
                top = [(ord("x"), -0.25), (255, -1.5)][:sampling.get("top_logprobs", 0)]
                yield {"id": token, "logprob": -0.75, "top": top, "entropy_bits": token / 100}
            else:
                yield token


class LogprobsHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = SampleEngine(cls.tok, "</think>\n\nAéBENDtail")
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}/v1/chat/completions"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, **kwargs):
        body = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 100, **kwargs}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read().decode()

    def test_sampling_keys(self):
        for count in (0, 1, 20):
            self.assertIn(f"logprobs={count}", ProcessEngine.sampling_keys(
                {"logprobs": True, "top_logprobs": count}).split())
        self.assertNotIn("logprobs=0", ProcessEngine.sampling_keys({}).split())
        self.assertIn("logprobs=0", ProcessEngine.sampling_keys({"logprobs": True}).split())

    def test_guard_progress_is_only_a_stream_comment(self):
        def advancing(*args, **kwargs):
            yield None
            yield GUARD_PROGRESS
            yield from generate(*args, **kwargs)

        generate = self.engine.generate
        with patch.object(self.engine, "generate", advancing):
            status, raw = self.post(stream=True)
            self.assertEqual(status, 200)
            self.assertIn(": keep-alive\n\n", raw)
            self.assertEqual(raw.count(": generation-guard-progress\n\n"), 1)
            status, raw = self.post(stream=False)
            self.assertEqual(status, 200)
            self.assertNotIn("generation-guard-progress", raw)
            self.assertIn("AéB", json.loads(raw)["choices"][0]["message"]["content"])

    def test_process_engine_reads_atomic_sample_lines(self):
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.batch, engine.silence_s = 0, 0
        engine.lines = queue.Queue()
        engine.proc = SimpleNamespace(stdin=io.StringIO())
        engine.alive = lambda: True
        engine._parse_done = lambda line: None
        engine.lines.put("TL 65 -0.75 120:-0.25 255:-1.5\n")
        engine.lines.put("DONE\n")
        samples = list(engine.generate([1, 2], 3, {"logprobs": True, "top_logprobs": 2}, threading.Event()))
        self.assertEqual(samples, [{"id": 65, "logprob": -0.75, "top": [(120, -0.25), (255, -1.5)]}])
        self.assertIn("logprobs=2", engine.proc.stdin.getvalue())
        self.assertNotIn("entropy_bits=", engine.proc.stdin.getvalue())

    def test_entropy_protocol(self):
        self.assertEqual(parse_sample("BTL 7 65 -0.5 entropy:0", entropy_expected=True),
                         {"id": 65, "logprob": -0.5, "top": [], "entropy_bits": 0.0})
        self.assertEqual(parse_sample("TL 65 -0.5 66:-1 raw:3.25 entropy:1.5", raw_expected=True,
                                      entropy_expected=True),
                         {"id": 65, "logprob": -0.5, "top": [(66, -1.0)], "raw_logit": 3.25, "entropy_bits": 1.5})
        for suffix in ("", "entropy:nan", "entropy:inf", "entropy:-1", "entropy:bad", "raw:1",
                       "entropy:1 entropy:2"):
            with self.subTest(suffix=suffix), self.assertRaises(EngineError):
                parse_sample("TL 65 -0.5 " + suffix, entropy_expected=True)
        with self.assertRaises(EngineError):
            parse_sample("TL 65 -0.5 entropy:1.5")

    def test_entropy_survives_guard_approval(self):
        guard = GuardSession("unused", self.tok, {}, {257}, 20, False)
        guard.ask = Mock(return_value={"release": 1})
        sample = parse_sample("TL 65 -0.5 entropy:1.5", entropy_expected=True)
        self.assertEqual(guard.step(sample, 19, False), ("GKEEP", [sample]))
        self.assertEqual(sample["entropy_bits"], 1.5)
        self.assertNotIn("entropy_bits", guard.ask.call_args.kwargs["sample"])
        self.assertNotIn("entropy_bits", guard.replacement({"text": "B"})[0])

    def test_tool_call_does_not_appear_in_content_logprobs(self):
        script = ("</think>\n\nbefore<tool_call>\n<function=write>\n"
                  "<parameter=path>\nnotes.txt\n</parameter>\n</function>\n</tool_call>")
        self.engine.script = self.tok.encode(script, parse_special=True) + self.tok.encode("<|im_end|>", parse_special=True)
        tools = [{"type": "function", "function": {"name": "write", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}}}}]
        try:
            status, raw = self.post(logprobs=True, tools=tools)
            self.assertEqual(status, 200, raw)
            choice = json.loads(raw)["choices"][0]
            content = choice["message"]["content"] or ""
            self.assertEqual("".join(r["token"] for r in choice["logprobs"]["content"]), content)
            self.assertIn("before", content)
            self.assertTrue(choice["message"].get("tool_calls"))
        finally:
            self.engine.script = self.engine.scripts[0]

    def test_invalid_requests_are_rejected_before_streaming(self):
        cases = [{"logprobs": 1}, {"logprobs": None}, {"top_logprobs": 0},
                 {"logprobs": True, "top_logprobs": True}, {"logprobs": True, "top_logprobs": -1},
                 {"logprobs": True, "top_logprobs": 21}, {"logprobs": True, "top_logprobs": 1.5},
                 {"logprobs": True, "response_format": {"type": "json_object"}}]
        for request in cases:
            with self.subTest(request=request):
                status, _ = self.post(stream=True, **request)
                self.assertEqual(status, 400)
        self.engine.batch = 2
        self.engine.info["logprobs"] = 0
        try:
            self.assertEqual(self.post(logprobs=True, stream=True)[0], 400)
        finally:
            self.engine.batch = 0
            self.engine.info["logprobs"] = 1

    def test_terminal_sample_and_visible_text(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, raw = self.post(logprobs=True, top_logprobs=2, stream=stream)
                self.assertEqual(status, 200, raw)
                if stream:
                    chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
                    choices = [chunk["choices"][0] for chunk in chunks]
                    text = "".join(c["delta"].get("content") or "" for c in choices)
                    records = [r for c in choices for r in (c.get("logprobs") or {}).get("content", [])]
                    terminal = choices[-1]["logprobs"]["terminal"]
                else:
                    choice = json.loads(raw)["choices"][0]
                    text = choice["message"]["content"]
                    records = choice["logprobs"]["content"]
                    terminal = choice["logprobs"]["terminal"]
                self.assertEqual(text, "AéBENDtail")
                if not stream:
                    self.assertEqual("".join(r["token"] for r in records), text)
                    split = next(r for r in records if r["token"] == "é")
                    self.assertIsNone(split["logprob"])
                    self.assertNotIn("entropy_bits", split)
                else:
                    self.assertTrue(all(r["token"] in text for r in records))
                first = next(r for r in records if r["token"] == "A")
                self.assertEqual((first["id"], first["logprob"], first["bytes"]), (65, -0.75, [65]))
                self.assertEqual([x["id"] for x in first["top_logprobs"]], [ord("x")])
                for record in records:
                    if record["id"] is not None:
                        self.assertEqual(record["entropy_bits"], record["id"] / 100)
                        self.assertTrue(all("entropy_bits" not in alt for alt in record["top_logprobs"]))
                self.assertNotIn("entropy_bits", terminal["sample"])
                self.assertEqual(terminal["reason"], "eos_token")
                self.assertIn(terminal["sample"]["id"], terminal["stop_token_ids"])
                self.assertEqual(terminal["stop_token_ids"], sorted(self.svc.stop_ids))
                self.assertEqual(terminal["sample"]["top_logprobs"][1]["bytes"], [255])
                self.assertIsNone(terminal["sample"]["top_logprobs"][1]["token"])

    def test_stop_string_does_not_leak_into_logprobs(self):
        status, raw = self.post(logprobs=True, stop="END")
        self.assertEqual(status, 200, raw)
        choice = json.loads(raw)["choices"][0]
        self.assertEqual(choice["message"]["content"], "AéB")
        self.assertEqual("".join(r["token"] for r in choice["logprobs"]["content"]), "AéB")
        self.assertEqual(choice["logprobs"]["terminal"], {"reason": "stop_sequence"})

    def test_token_limit_has_no_eos_sample(self):
        status, raw = self.post(logprobs=True, max_tokens=15)
        self.assertEqual(status, 200, raw)
        choice = json.loads(raw)["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(choice["logprobs"]["terminal"], {"reason": "token_limit"})

    def test_assistant_continuation_preserves_exact_prefix_without_echo(self):
        prefix = "Partial answer: déjà vu"
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": prefix}]
        for takes_text in (False, True):
            with self.subTest(takes_text=takes_text):
                self.engine.takes_text = takes_text
                try:
                    status, raw = self.post(messages=messages, logprobs=True)
                    self.assertEqual(status, 200, raw)
                    prompt = self.engine.seen_prompt
                    self.assertTrue(prompt.endswith(prefix), repr(prompt))
                    self.assertEqual(prompt.count(prefix), 1)
                    self.assertNotIn("<|im_end|>", prompt[prompt.rfind(prefix):])
                    content = json.loads(raw)["choices"][0]["message"]["content"]
                    self.assertNotIn(prefix, content)
                finally:
                    self.engine.takes_text = False

    def test_unrequested_logprobs_are_absent(self):
        status, raw = self.post()
        self.assertEqual(status, 200, raw)
        choice = json.loads(raw)["choices"][0]
        self.assertFalse(choice.get("logprobs"))


if __name__ == "__main__":
    unittest.main()
