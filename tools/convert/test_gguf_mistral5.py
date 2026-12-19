"""The NemoChonk GGUF packer must preserve the stored blocks, including experts."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import BLOCK_GEOMETRY
from gguf_writer import GGUFWriter
from model_file import ModelFile


class NemoChonkGGUFTest(unittest.TestCase):
    def test_lossless_pack(self):
        g = GGUFWriter()
        g.add("general.architecture", "nemochonk")
        g.add("tokenizer.ggml.model", "gpt2")
        g.add("tokenizer.ggml.pre", "tekken-num3")
        g.add("tokenizer.ggml.tokens", list("abcdefghijklmnop"))
        g.add("tokenizer.ggml.merges", [], "array:string")
        g.add("tokenizer.ggml.token_type", [1] * 16)
        g.add("tokenizer.chat_template", "{{ messages }}")
        E, heads, gdp_heads, N = 256, 1, 4, 32
        for key, value in {
            "embedding_length": E, "vocab_size": 16, "block_count": 2, "context_length": 4096,
            "attention.head_count": heads, "attention.head_count_kv": [0, 1], "attention.key_length": 256,
            "attention.value_length": 256, "attention.indexer.head_count": 4, "attention.indexer.key_length": 128,
            "attention.indexer.top_k": 2048, "attention.layer_norm_rms_epsilon": 1e-5,
            "attention.layer_norm_epsilon": 1e-6, "ssm.group_count": gdp_heads, "ssm.state_size": 128,
            "ssm.inner_size": gdp_heads * 64, "ssm.time_step_rank": gdp_heads, "ssm.conv_kernel": 4,
            "hyper_connection.count": 3, "expert_count": N, "expert_used_count": 10, "expert_shared_count": 1,
            "expert_gating_func": 2, "expert_weights_norm": True, "router_bias_space": "score",
            "moe_latent_size": E, "feed_forward_length": [E, 0], "expert_feed_forward_length": [0, E],
            "expert_weights_scale": 3.16,
        }.items():
            g.add("nemochonk." + key, value)
        rng = np.random.default_rng(0)
        raw = {}

        def add(name, shape, typ="F32"):
            block, size = BLOCK_GEOMETRY[typ]
            data = rng.bytes(math.prod(shape) // block * size)
            g.add_raw(name, list(shape), typ, data)
            raw[name] = data

        add("token_embd.weight", (E, 16), "Q8_0")
        add("output.weight", (E, 16), "Q8_0")
        add("output_norm.weight", (E,))
        add("hc_head_read.weight", (3,))
        for i in range(2):
            b = f"blk.{i}."
            for port in ("attn", "ffn"):
                add(b + port + "_norm.weight", (E,))
                add(b + f"hc_{port}_read.weight", (3,))
                add(b + f"hc_{port}_write.weight", (3,))
                add(b + f"hc_{port}_mix.weight", (3, 3))
            if i == 0:
                for p, width in (("q", 512), ("k", 1536), ("v", 768), ("gate", 256)):
                    add(b + f"attn_{p}.weight", (E, width), "Q6_K")
                add(b + "attn_output.weight", (256, E), "Q6_K")
                add(b + "ssm_alpha.weight", (E, gdp_heads), "BF16")
                add(b + "ssm_beta.weight", (E, gdp_heads * 3), "BF16")
                add(b + "ssm_conv1d.weight", (4, 2816))
                add(b + "ssm_a.weight", (gdp_heads,))
                add(b + "ssm_dt.bias", (gdp_heads,))
                add(b + "ssm_norm.weight", (256,))
                add(b + "ffn_up.weight", (E, E), "Q8_0")
                add(b + "ffn_down.weight", (E, E), "Q8_0")
            else:
                for p in ("q", "k", "v", "output"):
                    add(b + f"attn_{p}.weight", (E, E), "Q6_K")
                add(b + "indexer.attn_q_b.weight", (E, 512), "BF16")
                add(b + "indexer.attn_k.weight", (E, 128), "BF16")
                add(b + "indexer.proj.weight", (E, 4))
                for p, size in (("q", E), ("k", 128)):
                    add(b + f"indexer.{p}_norm.weight", (size,))
                    add(b + f"indexer.{p}_norm.bias", (size,))
                add(b + "hc_moe_read.weight", (3,))
                add(b + "ffn_pre_exp_norm.weight", (E,))
                add(b + "exp_probs_b.bias", (N,))
                add(b + "ffn_routed_norm.weight", (E,))
                add(b + "ffn_gate_inp.weight", (E, N))
                for p in ("latent_up", "latent_down", "up_shexp", "down_shexp"):
                    add(b + f"ffn_{p}.weight", (E, E), "Q8_0")
                for p in ("up", "down"):
                    add(b + f"ffn_{p}_exps.weight", (E, E, N), "MXFP4")
        with tempfile.TemporaryDirectory() as tmp:
            source = g.write(Path(tmp) / "source.gguf")
            out = Path(tmp) / "out.basalt"
            script = Path(__file__).with_name("convert.py")
            cmd = [sys.executable, str(script), "--gguf", str(source), "--out"]
            subprocess.run(cmd + [str(out)], check=True, capture_output=True)
            m = ModelFile(str(out))
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["gguf_kv"]["mistral5.layer_pattern"], "M-*E")
            self.assertEqual(meta["gguf_kv"]["mistral5.gguf_layout"], 1)
            self.assertEqual(m.read("tokenizer/chat_template.jinja"), b"{{ messages }}")
            pool = m.read("gguf")

            def packed(name, typ):
                t = meta["tensors"][name]
                self.assertEqual(t["type"], typ)
                return pool[t["offset"]:t["offset"] + t["bytes"]]

            self.assertEqual(packed("token_embd", "Q8_0"), raw["token_embd.weight"])
            self.assertEqual(packed("blk.0.gdp_in", "Q6_K"),
                             b"".join(raw[f"blk.0.attn_{p}.weight"] for p in ("q", "k", "v", "gate")))
            self.assertEqual(packed("blk.0.gdp_ab", "BF16"), raw["blk.0.ssm_alpha.weight"] + raw["blk.0.ssm_beta.weight"])
            self.assertEqual(packed("blk.0.gdp_a_log", "F32"), raw["blk.0.ssm_a.weight"])
            self.assertEqual(packed("blk.1.ffn_retain", "F32"), raw["blk.0.hc_ffn_mix.weight"])
            key = np.frombuffer(raw["blk.1.indexer.attn_k.weight"], dtype="<u2").astype("<u4") << 16
            self.assertEqual(packed("blk.2.idx_kw", "F32"), key.tobytes() + raw["blk.1.indexer.proj.weight"] + bytes(12 * E * 4))
            self.assertEqual(packed("blk.2.moe_router", "F32"), raw["blk.1.ffn_gate_inp.weight"])
            self.assertEqual(packed("blk.2.moe_lat_up", "Q8_0"), raw["blk.1.ffn_latent_up.weight"])
            up, down = (raw[f"blk.1.ffn_{p}_exps.weight"] for p in ("up", "down"))
            part = len(up) // N
            self.assertEqual(m.read("experts"), b"".join(up[i:i+part] + down[i:i+part] for i in range(0, len(up), part)))
            self.assertEqual(m.read("experts.layout"), f"0 39 39 0 {2*part}\n".encode())
            before = source.stat().st_size
            bad = subprocess.run(cmd + [str(source), "--force"], capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(source.stat().st_size, before)
