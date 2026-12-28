"""Request-local SSE progress through HTTP and the actual single-reader protocol, without CUDA."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


PEER = r'''
import sys
rd = sys.stdin.buffer

def say(line):
    print(line, flush=True)

def body():
    fields = rd.readline().split()
    assert fields[0] == b"GENT"
    return rd.read(int(next(w for w in fields[2:] if b"=" not in w)))

def interrupt(ticket):
    assert rd.readline().split() == [b"INTERRUPT", ticket]
    say("PARKED")
    assert b"player" in body()
    say("PT 37 2\nRESUME 29\nPP 36 37 1 7\nREUSED 29\nT 80\nDONE 1 37 1 1 stop 0 0 29")
    assert rd.readline().strip() == b"CONTINUE"

say("INFO text_prompt=1 priority=1 prefix_pin=1")
say("READY 131072 stop")
while True:
    cmd = rd.readline().split()
    if not cmd or cmd[0] == b"QUIT":
        break
    assert cmd[0] == b"BACKGROUND"
    prompt = body()
    cached = 51712 if b"cached" in prompt else 56226 if b"repeat" in prompt else 0
    say(f"PT 56227 2\nRESUME {cached}")
    if cached < 56226:
        say(f"PL 55555 56227 1 1\nPP {cached+512} 56227 1 1")
        if b"interrupt" in prompt:
            interrupt(cmd[1])
        say("PP 56226 56227 2 1")
    say(f"REUSED {cached}\nT 65")
    if b"interrupt" in prompt:
        interrupt(cmd[1])
    say(f"T 66\nDONE 2 56227 2 1 length 0 0 {cached}")
'''


class BackgroundStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        script = Path(folder.name) / "peer.py"
        script.write_text(PEER, encoding="utf-8")
        spawn = subprocess.Popen
        with mock.patch("serve.engine.process.subprocess.Popen",
                        lambda cmd, **kw: spawn([sys.executable, str(script)], **kw)):
            engine = ProcessEngine("basalt", [])
        cls.addClassCleanup(engine.close)
        template = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        cls.service = Service(engine, ByteTokenizer(), template)
        http = serve(cls.service, port=0)
        cls.addClassCleanup(http.server_close)
        cls.addClassCleanup(http.shutdown)
        cls.url = f"http://127.0.0.1:{http.server_address[1]}"

    def post(self, prompt, **overrides):
        body = {"model": "basalt", "stream": True, "stream_options": {"include_progress": True},
                "priority": "background", "max_tokens": 2, "reasoning_effort": "none",
                "messages": [{"role": "user", "content": prompt}], **overrides}
        request = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=5)

    def stream(self, prompt, **fields):
        chunks, progress = [], []
        with self.post(prompt, **fields) as response:
            for line in response:
                if line.strip() == b"data: [DONE]":
                    break
                if not line.startswith(b"data: "):
                    continue
                chunk = json.loads(line[6:])
                self.assertNotIn("error", chunk)
                chunks.append(chunk)
                if "adamant_progress" not in chunk:
                    continue
                self.assertEqual(chunk["choices"], [{"index": 0, "delta": {}, "finish_reason": None}])
                p = chunk["adamant_progress"]
                progress.append(p)
                if "interrupt" in prompt and (p["fresh_tokens"] == 512 and p["state"] == "prefill"
                                               or p["state"] == "decode"):
                    with self.post("player", priority="foreground", stream=False, stream_options={}) as fg:
                        player = json.load(fg)
                        self.assertEqual(player["choices"][0]["message"]["content"], "P")
                        self.assertEqual(player["usage"]["prompt_tokens"], 37)
            else:
                self.fail("missing [DONE]")
        self.assertEqual(len({c["id"] for c in chunks}), 1)
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), "AB")
        counts = [c["adamant_completion_tokens"] for c in chunks if "adamant_completion_tokens" in c]
        if (fields.get("stream_options") or {}).get("adamant_token_counts"):
            self.assertEqual(counts, [1, 2])
        else:
            self.assertEqual(counts, [])
        usage = chunks[-1]["usage"]
        self.assertEqual(usage["completion_tokens"], 2)
        self.assertEqual(usage["prompt_tokens"], 56227)
        for p in progress:
            self.assertEqual(p["cached_tokens"], usage["prompt_tokens_details"]["cached_tokens"])
            self.assertEqual(p["prompt_tokens"], 56227)
            self.assertEqual(p["fresh_tokens"], p["completed_tokens"] - p["cached_tokens"])
        return [(p["state"], p["phase"], p["completed_tokens"]) for p in progress]

    def test_cold_and_full_hit(self):
        self.assertEqual(self.stream("cold"), [("prefill", "prefill", n) for n in (0, 512, 56226)]
                         + [("decode", "decode", 56227)])
        self.assertEqual(self.stream("repeat"), [("prefill", "prefill", 56226), ("decode", "decode", 56227)])

    def test_foreground_during_cached_prefill_and_decode(self):
        options = {"include_progress": True, "adamant_token_counts": True}
        self.assertEqual(self.stream("cached interrupt", stream_options=options), [
            ("prefill", "prefill", 51712), ("prefill", "prefill", 52224),
            ("paused", "prefill", 52224), ("resumed", "prefill", 52224),
            ("prefill", "prefill", 56226), ("decode", "decode", 56227),
            ("paused", "decode", 56227), ("resumed", "decode", 56227)])

    def test_opt_in(self):
        with urllib.request.urlopen(self.url + "/health", timeout=5) as reply:
            health = json.load(reply)
            self.assertEqual(health["background_progress"], 1)
            self.assertEqual(health["background_hold"], 1)
        for options in (None, {"include_usage": True}, {"include_progress": False}):
            self.assertEqual(self.stream("cold", stream_options=options), [])
        for fields in ({"stream": False}, {"priority": "foreground"}, {"stream_options": {"include_progress": 1}}):
            with self.assertRaises(urllib.error.HTTPError) as exc:
                self.post("cold", **fields)
            with exc.exception as error:
                self.assertEqual(error.code, 400)
                self.assertIn("include_progress", error.read().decode())

    def test_hold_acknowledges_before_disconnect_and_releases_gate(self):
        request = urllib.request.Request(self.url + "/v1/adamant/background/hold", data=b"{}",
                                         headers={"Content-Type": "application/json"})
        response = urllib.request.urlopen(request, timeout=5)
        gate = self.service.priority
        try:
            self.assertEqual(response.status, 200)
            self.assertIn("text/event-stream", response.headers["Content-Type"])
            with gate.cv:
                self.assertEqual(gate.holds, 1)
        finally:
            response.close()
        with gate.cv:
            self.assertTrue(gate.cv.wait_for(lambda: gate.holds == 0, 6), "disconnect must release hold")

    def test_hold_rejects_nonempty_request(self):
        request = urllib.request.Request(self.url + "/v1/adamant/background/hold", data=b'{"unexpected":true}',
                                         headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=5)
        with caught.exception as error:
            self.assertEqual(error.code, 400)
