"""The Qwen dialect: the model's Jinja chat template and `<tool_call><function=...>` calls."""
from __future__ import annotations

from serve import frontend
from serve.models import Dialect
from serve.util.text import IM_END


class Qwen4Exp(Dialect):
    name = "qwen4exp"
    stop_texts = (IM_END, "<|endoftext|>")
    reasoning_close = "\n</think>\n\n"
    effort_turn = "<|im_start|>system\n{}<|im_end|>\n"

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return frontend.OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return frontend.CALL_START + (f"\n<function={name}>\n" if name else "\n<function=")


class Qwen4Parser(frontend.OutputParser):
    def _quoted_think_end(self, i):
        return False


class Qwen4(Qwen4Exp):
    name = "qwen4"
    reasoning_close = "</think>"
    effort_turn = ""

    def effort_level(self, level):
        return "high" if level in ("medium", "high") else super().effort_level(level)

    def parser(self, thinking, tools, stream_tools=True):
        return Qwen4Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)
