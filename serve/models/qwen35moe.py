"""Qwen3.5 MoE uses the Qwen chat syntax and in-engine image encoding."""
from serve.models.qwen4exp import Qwen4Exp


class Qwen35Moe(Qwen4Exp):
    name = "qwen35moe"
    in_engine_vision = True
    effort_turn = ""
