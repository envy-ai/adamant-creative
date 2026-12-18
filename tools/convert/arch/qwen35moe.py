"""Qwen3.5 MoE packs use the original GGUF weights and its matching projector."""
from pathlib import Path

from . import Arch, register


class Qwen35Moe(Arch):
    name = "qwen35moe"
    side_sections = False
    verbatim_gguf = True
    mmproj_only = True
    projector_type = "qwen3vl_merger"

    def default_name(self, first_gguf, kv, sections_from=False):
        return Path(first_gguf).stem


register(Qwen35Moe())
