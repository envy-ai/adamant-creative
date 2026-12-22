"""Per-model chat dialects: how a model's prompt is rendered, its output parsed and its turn ended.

The server picks one from the model file's architecture; a file of an unknown architecture is refused.
"""
from __future__ import annotations


class Dialect:
    name = ""
    stop_texts: tuple[str, ...] = ()        # texts that end the model's turn
    reasoning_close = ""                    # closes thinking the model left open, or that reached its budget or repeats one token
    call_newlines = 2
    forced_call_ends_reply = False          # a named tool_choice ends the reply after its one call
    nothink_lead = ""                       # text between a no-thinking prompt and a forced call's opening
    image_pad = "<|image_pad|>"             # the prompt token that stands for one row of an image's embeddings
    image_start = "<|vision_start|>"        # the token an image's pad run follows ("" : every pad is an image row)
    vision_layers_key = ""
    in_engine_vision = False                # the image encoder always lives in the engine (only --vision dynamic)
    effort_turn = ""                        # a trailing turn that states the reasoning effort ("{}" for its text)

    def template_kwargs(self, kwargs):
        return kwargs

    def effort_level(self, level):
        """The frontend's reasoning level (low, medium, high, max or a number) as this model's template takes it."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return "xhigh" if level in ("high", "max") else level

    def format_kwargs(self, response_format):
        return {}

    def template(self, source: str):
        """The prompt renderer: an object with `render(messages, tools=, add_generation_prompt=, **kwargs)` and
        `source`. `source` is the model's exported template text, which a dialect may ignore."""
        raise NotImplementedError

    def parser(self, thinking: bool, tools: list[dict] | None, stream_tools: bool = True):
        """An incremental output parser: `feed(text)` and `finish()` return events; `state` and `buf` tell the
        server where it is."""
        raise NotImplementedError

    def literal_tags(self, controls) -> dict[str, str]:
        """Texts that stay plain text inside a message, with the private-use mark standing for each while the
        prompt is rendered."""
        raise NotImplementedError

    def forced_opening(self, name: str | None) -> str:
        """The text that opens a call to tool `name` (None: any tool), for a forced tool choice."""
        raise NotImplementedError


def dialect_for(arch: str | None, tokenizer_pre: str | None = None) -> Dialect:
    """The dialect of a model file's architecture; None (no file: the mock engine) is the plain chat-template one."""
    if arch == "qwen4exp" and tokenizer_pre == "qwen4":
        from serve.models.qwen4exp import Qwen4
        return Qwen4()
    if arch in ("hy4flash", "hy_v4_flash"):
        from serve.models.hy4flash import Hy4Flash
        return Hy4Flash()
    if arch == "deepseek41":
        from serve.models.deepseek41 import DeepSeek41
        return DeepSeek41()
    if arch == "mistral5":
        from serve.models.mistral5 import Mistral5
        return Mistral5()
    if arch == "qwen35moe":
        from serve.models.qwen35moe import Qwen35Moe
        return Qwen35Moe()
    if arch in ("qwen4exp", None):
        from serve.models.qwen4exp import Qwen4Exp
        return Qwen4Exp()
    raise ValueError(f"no dialect for architecture {arch!r}")
