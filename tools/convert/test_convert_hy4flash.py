"""A tiny synthetic hy_v4_flash GGUF converted end to end: sections, the expert layout (layer 0 is dense), the 3-D tensors, the
Engram section, the next-n block's mtp/* sections, the Hugging Face metadata, and tools/convert/verify_pack.py on the result."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
from gguf_writer import GGUFWriter, TYPE_IDS  # noqa: E402
from model_file import SECTION_ALIGN, ModelFile  # noqa: E402

N_EXPERT, N_BLOCKS, ROWS, WIDTH = 4, 4, 8, 96     # blocks 0 (dense), 1, 2 (MoE), 3 (next-n)
BLOCK = {"Q3_K": 110, "Q4_K": 144, "Q6_K": 210, "Q8_0": 34}
DOWN = {1: "Q3_K", 2: "Q4_K"}
TYPE_ID = {"Q3_K": 11, "Q4_K": 12, "Q6_K": 14}
P = "hy_v4_flash."
TEMPLATE = "{{ messages }}"


class Hy4FlashTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        rng = np.random.default_rng(3)
        g = GGUFWriter()
        g.add("general.architecture", "hy_v4_flash")
        g.add("general.name", "Huggingface")
        g.add(P + "block_count", N_BLOCKS, "u32")
        g.add(P + "embedding_length", 256, "u32")
        g.add(P + "vocab_size", 4, "u32")
        g.add(P + "expert_count", N_EXPERT, "u32")
        g.add(P + "nextn_predict_layers", 1, "u32")
        g.add(P + "attention.head_count", [2, 2, 4, 2], "array:u32")
        g.add(P + "embedding_length_per_layer_input", WIDTH, "u32")
        g.add(P + "ple.layers", [1, 11, 21, 31], "array:u32")
        g.add(P + "ple.ngram_size", 2, "u32")
        g.add(P + "ple.heads_per_ngram", 2, "u32")
        g.add(P + "ple.layer_multipliers", [7, 11, 13, 17], "array:u64")
        g.add(P + "ple.head_offsets", list(range(8)), "array:u64")
        g.add(P + "ple.head_vocab_sizes", [1] * 8, "array:u64")
        g.add(P + "engram.pad_token_id", 2, "u32")
        g.add(P + "engram.token_map", [0, 1, 2, 3], "array:u32")
        g.add("tokenizer.ggml.tokens", ["a", "b", "c", "d"])
        g.add("tokenizer.chat_template", TEMPLATE)
        self.raw = {}

        def raw(name, shape, ty, n_blocks=None):
            """n_blocks blocks of a quantized type, or one value per element for BF16 and F8_E4M3_RAW (n_blocks = values)."""
            if ty in ("BF16", "F8_E4M3_RAW"):
                n = n_blocks if n_blocks is not None else int(np.prod(shape))
                data = rng.bytes(n * (2 if ty == "BF16" else 1))
            else:
                data = rng.bytes(BLOCK[ty] * n_blocks)
            self.raw[name] = data
            g.add_raw(name, shape, ty, data)

        g.add_f32("output_norm.weight", rng.standard_normal(8))
        raw("token_embd.weight", [256, 3], "Q8_0", 24)
        raw("output.weight", [8, 4], "BF16")
        raw("per_layer_token_embd.weight", [WIDTH, ROWS], "F8_E4M3_RAW")
        for l in range(N_BLOCKS):
            g.add_f32(f"blk.{l}.attn_norm.weight", rng.standard_normal(8))
            if l == 0:
                raw("blk.0.ffn_gate.weight", [256, 2], "Q8_0", 16)
            else:
                g.add_f32(f"blk.{l}.ffn_gate_inp.weight", rng.standard_normal((8, N_EXPERT)))
            if l < N_BLOCKS - 1:
                raw(f"blk.{l}.attn_k_b.weight", [64, 2, 2], "Q8_0", 8)
            else:       # the next-n block is BF16
                raw(f"blk.{l}.attn_k_b.weight", [64, 2, 2], "BF16")
                raw(f"blk.{l}.nextn.eh_proj.weight", [16, 4], "BF16")
            for role in ("gate", "up", "down"):
                if l == 0:
                    continue
                ty = "BF16" if l == N_BLOCKS - 1 else DOWN[l] if role == "down" else "Q3_K"
                if ty == "BF16":
                    raw(f"blk.{l}.ffn_{role}_exps.weight", [256, 2, N_EXPERT], ty, 512 * N_EXPERT)
                else:
                    raw(f"blk.{l}.ffn_{role}_exps.weight", [256, 2, N_EXPERT], ty, 2 * N_EXPERT)
        with patch.dict(TYPE_IDS, {"Q3_K": 11, "F8_E4M3_RAW": 43}):
            self.gguf = g.write(self.t / "hy-00001-of-00001.gguf")
        self.hf = self.t / "hf"
        self.hf.mkdir()
        (self.hf / "LICENSE").write_text("Tencent Hy License, Version 1.0\n")
        rp = {"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"}
        (self.hf / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "text_config": {
            "rope_parameters": {"sliding_attention": rp, "deepseek_sparse_attention": rp}}}))
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "vocab.json").write_text(json.dumps({"a": 0, "b": 1, "c": 2, "d": 3}))
            (d / "merges.txt").write_text("")
            (d / "token_type.json").write_text("[1,1,1,1]")
            (d / "tokenizer.json").write_text("{}")
            (d / "chat_template.jinja").write_text(TEMPLATE)
            return sorted(d.iterdir())
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def args(self, **kw):
        d = dict(gguf=[str(self.gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, name="Tiny", compat_bf16=False, no_vision=False, force=False, sections_from=None,
                 hf_dir=str(self.hf), profile=None, profile_from=None, hc8=None, ablation=None)
        d.update(kw)
        return type("A", (), d)()

    def build(self):
        convert.convert(self.args())
        return ModelFile(str(self.t / "out.basalt"))

    def test_experts_preserve_q3_bytes_and_offsets(self):
        m = self.build()
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["arch"], "hy4flash")
        self.assertEqual(m.read("engram"), self.raw["per_layer_token_embd.weight"])
        lines = m.read("experts.layout").decode().splitlines()[1:]
        out, off = m.read("experts"), 0
        self.assertEqual(len(lines), 2)
        for line, layer in zip(lines, (1, 2)):
            sizes = {r: BLOCK[DOWN[layer] if r == "down" else "Q3_K"] * 2 for r in ("gate", "up", "down")}
            blob = sum(sizes.values())
            self.assertEqual(line, f"{layer} 11 {TYPE_ID[DOWN[layer]]} {off} {blob}")
            for expert in range(N_EXPERT):
                want = b"".join(self.raw[f"blk.{layer}.ffn_{role}_exps.weight"][expert * sizes[role]:(expert + 1) * sizes[role]] for role in ("gate", "up", "down"))
                self.assertEqual(out[off + expert * blob:off + (expert + 1) * blob], want)
            off += blob * N_EXPERT
        self.assertEqual(len(out), off)
        for name in m.names():
            self.assertTrue(m.verify(name), name)

    def test_ablation_geometry_and_bytes(self):
        path = self.t / "ablation.bin"
        data = struct.pack("<4I", N_BLOCKS, 4, 2, 256) + bytes(4 * N_BLOCKS * 4 * 2 * 256)
        path.write_bytes(data)
        convert.convert(self.args(ablation=str(path)))
        m = ModelFile(str(self.t / "out.basalt"))
        self.assertEqual(m.read("ablation"), data)
        self.assertEqual(json.loads(m.read("meta"))["ablation"]["shape"], [N_BLOCKS, 4, 2, 256])
        path.write_bytes(data[:-1])
        with self.assertRaises(SystemExit):
            convert.convert(self.args(ablation=str(path), out=str(self.t / "bad.basalt")))


if __name__ == "__main__":
    unittest.main()
