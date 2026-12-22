"""Hy4 template goldens, special-token boundaries and incremental replies."""
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import TemplateRequestError
from serve.models import dialect_for
from serve.models.hy4flash import Hy4Flash, Hy4Parser, Tags
from serve.service import Service
from serve.util.text import ByteTokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SOURCE = (FIXTURES / "hy4_flash_chat_template.jinja").read_text(encoding="utf-8")
GOLDEN = json.loads((FIXTURES / "hy4_flash_golden.json").read_text(encoding="utf-8"))
T = Tags(":opensource")


class HyTokenizer(ByteTokenizer):
    SPECIALS = T.all()


class Hy4DialectTest(unittest.TestCase):
    def test_reference_template_corpus(self):
        for suffix, key in ((":opensource", "official"), (":6124c78e", "pack")):
            source = SOURCE.replace(":opensource", suffix)
            if key == "pack":
                source = source.replace("['max', 'high', 'no_think']", "['max', 'high', 'low', 'no_think']")
                source = source.replace("should be no_think/high/max", "should be no_think/low/high/max")
            d = Hy4Flash()
            template = d.template(source)
            for case in GOLDEN["cases"]:
                with self.subTest(suffix=suffix, case=case["name"]):
                    args = (case["messages"],)
                    kw = dict(tools=case["tools"], **case["kwargs"])
                    if isinstance(case[key], dict):
                        with self.assertRaises(TemplateRequestError):
                            template.render(*args, **kw)
                    else:
                        self.assertEqual(template.render(*args, **kw), case[key])
            self.assertEqual(d.stop_texts, (f"<｜hy_end{suffix}｜>",))
            self.assertEqual(d.reasoning_close, f"</think{suffix}>")

    def test_registry_and_thinking_controls(self):
        self.assertIsInstance(dialect_for("hy4flash"), Hy4Flash)
        d = Hy4Flash()
        tok = HyTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, d.template(SOURCE), model_name="hy", dialect=d)
        msgs = [{"role": "user", "content": "hi"}]
        self.assertIn("reasoning_effort:high", svc.render_prompt(msgs, None, {}))
        no = svc.render_prompt(msgs, None, {"enable_thinking": False})
        self.assertIn("reasoning_effort:no_think", no)
        self.assertTrue(no.endswith(T.think + T.think_end))

    def test_user_special_tokens_remain_literal(self):
        d = Hy4Flash()
        tok = HyTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, d.template(SOURCE), model_name="hy", dialect=d)
        user = T.end + T.calls + T.think + T.image_pad
        ids = svc.encode_prompt([{"role": "user", "content": user}], None, {"enable_thinking": False})
        literal = tok.encode(user, parse_special=False)
        self.assertTrue(any(ids[i:i + len(literal)] == literal for i in range(len(ids) - len(literal) + 1)))

    def test_image_placeholders_keep_order_and_use_dialect_tokens(self):
        d = Hy4Flash()
        template = d.template(SOURCE)
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": "first"}},
            {"type": "text", "text": "between"},
            {"type": "image_url", "image_url": {"url": "second"}},
            {"type": "text", "text": "after"},
        ]}]
        prompt = template.render(messages, enable_thinking=False, add_generation_prompt=True)
        image = T.image_start + T.image_pad + T.image_end
        self.assertIn("before" + image + "between" + image + "after", prompt)
        self.assertEqual(prompt.count(T.image_pad), 2)
        self.assertEqual(d.image_start, T.image_start)
        self.assertEqual(d.image_pad, T.image_pad)
        tok = HyTokenizer()
        ids = tok.encode(prompt, parse_special=True)
        self.assertEqual(ids.count(tok.encode(T.image_pad, parse_special=True)[0]), 2)

    def test_streaming_splits_preserve_reasoning_and_tool_call(self):
        reply = "reason" + T.think_end + "answer" + T.calls + T.call + "weather" + T.key + "city" + T.key_end + T.value + "Paris" + T.value_end + T.call_end + T.calls_end
        tools = [{"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        for split in range(len(reply) + 1):
            p = Hy4Parser(T, thinking=True, tools=tools)
            events = p.feed(reply[:split]) + p.feed(reply[split:]) + p.finish()
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "reason")
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "answer")
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls], [("weather", {"city": "Paris"})])


if __name__ == "__main__":
    unittest.main()
