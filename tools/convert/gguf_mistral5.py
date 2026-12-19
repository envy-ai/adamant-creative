"""Lossless packing of NemoChonk text and Pixtral GGUF weights into the mistral5 adapter's layout."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from gguf_reader import GGUFFile, GGML_TYPES
from model_file import ModelWriter, Stream, TENSOR_ALIGN
from model_sections import ConvertError
import tokenizer

F32, BF16, Q8_0, Q6_K, MXFP4 = 0, 30, 8, 14, 39


def _require(ok, message):
    if not ok:
        raise ConvertError(message)


class TensorPlan:
    def __init__(self, source):
        self.source = source
        self.gguf = GGUFFile(source)
        self.tensors = {t.name: t for t in self.gguf.tensors}
        _require(len(self.tensors) == len(self.gguf.tensors), "duplicate GGUF tensor names")
        self.used = set()
        self.items = []

    def check_used(self):
        _require(self.used == self.tensors.keys(),
                 f"unhandled tensors in {self.source}: {sorted(self.tensors.keys() - self.used)}")

    def check_payload(self):
        end = max(self.gguf.data_start + t.offset + t.expected_bytes() for t in self.tensors.values())
        _require(self.source.stat().st_size >= end, f"{self.source}: truncated GGUF weights")

    def take(self, name, shape, types):
        t = self.tensors.get(name)
        shape = list(shape)
        _require(t is not None and name not in self.used, f"missing or repeated tensor {name}")
        _require(t.shape[:len(shape)] == shape and all(d == 1 for d in t.shape[len(shape):]) and
                 t.type_id in types and t.expected_bytes() is not None,
                 f"{name}: expected shape {shape} and types {types}, got {t.shape} {t.type_name}")
        self.used.add(name)
        return t

    def region(self, t):
        return self.source, self.gguf.data_start + t.offset, t.expected_bytes()

    def copy(self, dest, src, shape, types):
        t = self.take(src, shape, types)
        self.items.append((dest, t.type_id, shape, self.region(t)))

    def concat(self, dest, src, width, sizes, types):
        tensors = [self.take(name, (width, rows), types) for name, rows in zip(src, sizes)]
        typ = tensors[0].type_id
        _require(all(t.type_id == typ for t in tensors), f"{dest}: concatenated rows need a common stored format")
        chunks = (b for t in tensors for b in self.read_region(*self.region(t)))
        self.items.append((dest, typ, (width, sum(sizes)), Stream(sum(t.expected_bytes() for t in tensors), chunks)))

    @staticmethod
    def read_region(path, offset, size):
        with open(path, "rb") as f:
            f.seek(offset)
            while size:
                data = f.read(min(size, 8 << 20))
                _require(data, f"{path}: truncated tensor at {f.tell()}")
                size -= len(data)
                yield data


class Plan(TensorPlan):
    def __init__(self, source):
        super().__init__(source)
        self.experts = []
        self.kv = self.metadata()
        self.build()
        self.check_used()

    def metadata(self):
        md = self.gguf.metadata
        k = lambda name: md["nemochonk." + name]
        _require(md.get("general.architecture") == "nemochonk", "expected a NemoChonk GGUF")
        _require(md.get("split.count", 1) == 1 and not md.get("nemochonk.nextn_predict_layers", 0),
                 "expected a complete NemoChonk text trunk")
        _require(md.get("tokenizer.ggml.pre") == "tekken-num3", "expected the Tekken num3 tokenizer")
        self.E, self.V = k("embedding_length"), k("vocab_size")
        self.heads, self.hd = k("attention.head_count"), k("attention.key_length")
        self.idx_heads, self.idx_dim = k("attention.indexer.head_count"), k("attention.indexer.key_length")
        self.gdp_heads, self.gdp_k = k("ssm.group_count"), k("ssm.state_size")
        self.gdp_n, self.conv = 3, k("ssm.conv_kernel")
        _require(self.gdp_heads > 0, "NemoChonk must have recurrent heads")
        self.gdp_v = k("ssm.inner_size") // self.gdp_heads
        self.streams = k("hyper_connection.count")
        self.N, self.used_experts = k("expert_count"), k("expert_used_count")
        self.L = k("moe_latent_size")
        self.kv_heads, self.ff, self.ff_exp = (k("attention.head_count_kv"), k("feed_forward_length"),
                                              k("expert_feed_forward_length"))
        count = k("block_count")
        _require(all(isinstance(a, list) and len(a) == count for a in (self.kv_heads, self.ff, self.ff_exp)),
                 "NemoChonk per-layer metadata has inconsistent lengths")
        ffs = set(self.ff) - {0}
        ffexps = set(self.ff_exp) - {0}
        _require(len(ffs) == len(ffexps) == 1 and not any(a and b for a, b in zip(self.ff, self.ff_exp)),
                 "unsupported NemoChonk feed-forward geometry")
        self.F, self.X = ffs.pop(), ffexps.pop()
        _require(self.E > 0 and self.E % 256 == 0 and self.V > 0 and self.V % 16 == 0 and
                 len(md["tokenizer.ggml.tokens"]) == self.V and self.F % 256 == 0 and self.X % 256 == 0 and
                 self.L > 0 and self.L % 256 == 0 and self.N > 0 and self.N % 32 == 0 and self.N <= 512 and
                 0 < self.used_experts <= min(16, self.N) and self.streams == 3 and self.gdp_heads > 0 and
                 self.gdp_k == 128 and self.gdp_v == 64 and self.conv == 4 and k("ssm.time_step_rank") == self.gdp_heads and
                 k("ssm.inner_size") == self.gdp_heads * self.gdp_v and not md.get("nemochonk.ssm.decay_min", 0) and
                 0 < self.heads <= 16 and self.hd == k("attention.value_length") == 256 and
                 0 < self.idx_heads <= 8 and self.idx_dim == 128 and k("attention.indexer.top_k") > 0 and
                 k("attention.indexer.top_k") % 128 == 0 and all(h in (0, 1) for h in self.kv_heads) and
                 k("expert_shared_count") == 1 and k("expert_gating_func") == 2 and k("expert_weights_norm") and
                 k("router_bias_space") == "score", "unsupported NemoChonk geometry or routing")
        pattern = "".join(("M" if h == 0 else "*") + ("-" if f else "E" if x else "")
                          for h, f, x in zip(self.kv_heads, self.ff, self.ff_exp))
        kv = {key: value for key, value in md.items() if not key.startswith("nemochonk.")}
        kv.update({"general.architecture": "mistral5", "tokenizer.ggml.pre": "mistral5"})
        geometry = {
            "gguf_layout": 1, "block_count": len(pattern), "layer_pattern": pattern,
            "embedding_length": self.E, "vocab_size": self.V, "context_length": k("context_length"),
            "feed_forward_length": self.F, "attention.head_count": self.heads,
            "attention.head_count_kv": 1, "attention.key_length": self.hd,
            "attention.layer_norm_rms_epsilon": k("attention.layer_norm_rms_epsilon"),
            "attention.indexer.head_count": self.idx_heads, "attention.indexer.key_length": self.idx_dim,
            "attention.indexer.top_k": k("attention.indexer.top_k"),
            "attention.indexer.layer_norm_epsilon": k("attention.layer_norm_epsilon"),
            "gdp.head_count": self.gdp_heads, "gdp.key_length": self.gdp_k, "gdp.value_length": self.gdp_v,
            "gdp.householder_count": self.gdp_n, "gdp.conv_kernel": self.conv,
            "residual.stream_count": self.streams, "residual.max_forget": 0,
            "expert_count": self.N, "expert_used_count": self.used_experts, "expert_shared_count": 1,
            "expert_feed_forward_length": self.X, "expert_latent_length": self.L,
            "expert_weights_scale": k("expert_weights_scale"), "expert_layer_count": pattern.count("E"),
            "activation_clamp": 16, "nextn_predict_layers": 0, "nextn_depth": 0,
        }
        kv.update({"mistral5." + key: value for key, value in geometry.items()})
        return kv

    def indexer_kw(self, dest, src):
        key = self.take(src + "indexer.attn_k.weight", (self.E, self.idx_dim), (BF16,))
        weight = self.take(src + "indexer.proj.weight", (self.E, self.idx_heads), (F32,))
        rows = 16 * ((self.idx_dim + self.idx_heads + 15) // 16)

        def chunks():
            # Preserve all source bits, widening BF16 exactly to a common FP32 matrix.
            raw = b"".join(self.read_region(*self.region(key)))
            yield (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).tobytes()
            yield from self.read_region(*self.region(weight))
            yield bytes((rows - self.idx_dim - self.idx_heads) * self.E * 4)

        self.items.append((dest, F32, (self.E, rows), Stream(rows * self.E * 4, chunks())))

    def ports(self, dest, src, port):
        for d, s, shape in (("read", "read", (self.streams,)), ("write", "write", (self.streams,)),
                            ("retain", "mix", (self.streams, self.streams))):
            self.copy(dest + port + "_" + d, src + f"hc_{port}_{s}.weight", shape, (F32,))

    def build(self):
        E, L, X = self.E, self.L, self.X
        dense = (Q6_K, Q8_0, BF16)
        self.copy("token_embd", "token_embd.weight", (E, self.V), (Q8_0, BF16))
        self.copy("output", "output.weight", (E, self.V), dense)
        self.copy("output_norm", "output_norm.weight", (E,), (F32,))
        self.copy("readout", "hc_head_read.weight", (self.streams,), (F32,))
        block = 0
        for i, (head, ff, exp) in enumerate(zip(self.kv_heads, self.ff, self.ff_exp)):
            src, dest = f"blk.{i}.", f"blk.{block}."
            self.copy(dest + "attn_norm", src + "attn_norm.weight", (E,), (F32,))
            self.ports(dest, src, "attn")
            if head == 0:
                H, N, K, V = self.gdp_heads, self.gdp_n, self.gdp_k, self.gdp_v
                q, k, v, gate = H*K, H*N*K, H*N*V, H*V
                self.concat(dest + "gdp_in", [src + "attn_" + n + ".weight" for n in ("q", "k", "v", "gate")],
                            E, (q, k, v, gate), dense)
                self.copy(dest + "gdp_out", src + "attn_output.weight", (gate, E), dense)
                self.concat(dest + "gdp_ab", [src + "ssm_alpha.weight", src + "ssm_beta.weight"], E, (H, H*N), (BF16,))
                for d, s, shape in (("conv", "conv1d.weight", (self.conv, q+k+v)), ("a_log", "a.weight", (H,)),
                                    ("dt_bias", "dt.bias", (H,)), ("norm", "norm.weight", (gate,))):
                    self.copy(dest + "gdp_" + d, src + "ssm_" + s, shape, (F32,))
            else:
                q = self.heads * self.hd
                self.concat(dest + "attn_qkv", [src + "attn_" + n + ".weight" for n in ("q", "k", "v")],
                            E, (q, self.hd, self.hd), dense)
                self.copy(dest + "attn_out", src + "attn_output.weight", (q, E), dense)
                self.copy(dest + "idx_q", src + "indexer.attn_q_b.weight", (E, self.idx_dim*self.idx_heads), (BF16,))
                self.indexer_kw(dest + "idx_kw", src)
                for d, width in (("q", E), ("k", self.idx_dim)):
                    self.copy(dest + f"idx_{d}_norm", src + f"indexer.{d}_norm.weight", (width,), (F32,))
                    self.copy(dest + f"idx_{d}_norm_b", src + f"indexer.{d}_norm.bias", (width,), (F32,))
            block += 1
            if not (ff or exp):
                continue
            if ff:
                dest = f"blk.{block}."
            self.copy(dest + "ffn_norm", src + "ffn_norm.weight", (E,), (F32,))
            self.ports(dest, src, "ffn")
            if ff:
                self.copy(dest + "ffn_up", src + "ffn_up.weight", (E, ff), dense)
                self.copy(dest + "ffn_down", src + "ffn_down.weight", (ff, E), dense)
            else:
                for d, s, shape, types in (
                    ("moe_read", "hc_moe_read.weight", (self.streams,), (F32,)),
                    ("moe_norm", "ffn_pre_exp_norm.weight", (E,), (F32,)),
                    ("moe_router_bias", "exp_probs_b.bias", (self.N,), (F32,)),
                    ("moe_lat_norm", "ffn_routed_norm.weight", (L,), (F32,)),
                    ("moe_router", "ffn_gate_inp.weight", (E, self.N), (F32, BF16)),
                    ("moe_lat_down", "ffn_latent_down.weight", (E, L), dense),
                    ("moe_lat_up", "ffn_latent_up.weight", (L, E), dense),
                    ("shexp_up", "ffn_up_shexp.weight", (E, X), dense),
                    ("shexp_down", "ffn_down_shexp.weight", (X, E), dense),
                ):
                    self.copy(dest + d, src + s, shape, types)
                up = self.take(src + "ffn_up_exps.weight", (L, X, self.N), (MXFP4,))
                down = self.take(src + "ffn_down_exps.weight", (X, L, self.N), (MXFP4,))
                self.experts.append((up, down))
            block += 1

    def expert_chunks(self):
        with self.source.open("rb") as f:
            for up, down in self.experts:
                for expert in range(self.N):
                    for t in (up, down):
                        size = t.expected_bytes() // self.N
                        f.seek(self.gguf.data_start + t.offset + expert * size)
                        data = f.read(size)
                        _require(len(data) == size, f"{t.name}: truncated expert {expert}")
                        yield data

    def experts_layout(self):
        offset, lines = 0, []
        for i, (up, down) in enumerate(self.experts):
            size = (up.expected_bytes() + down.expected_bytes()) // self.N
            lines.append(f"{i} {MXFP4} {MXFP4} {offset} {size}\n")
            offset += size * self.N
        return "".join(lines).encode(), offset


class PixtralPlan(TensorPlan):
    def __init__(self, source, text):
        super().__init__(source)
        md = self.gguf.metadata
        k = lambda name: md["clip.vision." + name]
        _require(md.get("general.architecture") == "clip" and md.get("general.type") == "mmproj" and
                 md.get("clip.projector_type") == "pixtral" and
                 md.get("clip.has_vision_encoder") and md.get("clip.use_silu") and
                 k("projection_dim") == text.E and k("image_resize_algo") == "bicubic_opencv",
                 f"{source}: expected a compatible Pixtral vision projector")
        W, F, heads, layers = (k("embedding_length"), k("feed_forward_length"),
                               k("attention.head_count"), k("block_count"))
        patch, merge, image = k("patch_size"), k("spatial_merge_size"), k("image_size")
        eps, theta = k("attention.layer_norm_epsilon"), md["clip.rope.freq_base"]
        _require(0 < W <= 8192 and W % 256 == 0 and F > 0 and heads > 0 and W == heads * 128 and layers > 0 and
                 patch == 14 and merge == 2 and 0 < image <= 1540 and k("preproc_image_size") == image and
                 0 < eps and 0 < theta and
                 np.allclose(k("image_mean"), [0.48145466, 0.4578275, 0.40821073], rtol=0, atol=1e-7) and
                 np.allclose(k("image_std"), [0.26862954, 0.26130258, 0.27577711], rtol=0, atol=1e-7),
                 f"{source}: unsupported Pixtral geometry or preprocessing")
        tokens = text.kv["tokenizer.ggml.tokens"]
        token_ids = {k: tokens.index(k) for k in ("[IMG]", "[IMG_BREAK]", "[IMG_END]")}
        self.kv = {"block_count": layers, "embedding_length": W, "feed_forward_length": F,
                   "head_count": heads, "patch_size": patch, "image_size": image, "spatial_merge_size": merge,
                   "rope.freq_base": theta, "layer_norm_rms_epsilon": eps,
                   "image_token_id": token_ids["[IMG]"], "image_break_token_id": token_ids["[IMG_BREAK]"],
                   "image_end_token_id": token_ids["[IMG_END]"]}
        self.copy("v.patch_embd", "v.patch_embd.weight", (patch, patch, 3, W), (F32, BF16))
        self.copy("v.ln_pre", "v.pre_ln.weight", (W,), (F32,))
        self.copy("v.pre_proj_norm", "mm.input_norm.weight", (W,), (F32,))
        self.copy("v.merger", "mm.patch_merger.weight", (W * merge * merge, W), (F32, BF16))
        self.copy("v.adapter_in", "mm.1.weight", (W, text.E), (BF16,))
        self.copy("v.adapter_out", "mm.2.weight", (text.E, text.E), (BF16,))
        self.copy("v.img_break", "v.token_embd.img_break", (text.E,), (F32,))
        for layer in range(layers):
            b = f"v.blk.{layer}."
            self.concat(b + "attn_qkv", [b + "attn_" + p + ".weight" for p in ("q", "k", "v")], W, (W, W, W), (BF16,))
            self.copy(b + "attn_out", b + "attn_out.weight", (W, W), (BF16,))
            self.concat(b + "ffn_gate_up", [b + "ffn_gate.weight", b + "ffn_up.weight"], W, (F, F), (BF16,))
            self.copy(b + "ffn_down", b + "ffn_down.weight", (F, W), (BF16,))
            self.copy(b + "attn_norm", b + "ln1.weight", (W,), (F32,))
            self.copy(b + "ffn_norm", b + "ln2.weight", (W,), (F32,))
        self.check_used()


def build(a, Job, DryWriter, source_record, json_safe, die):
    if len(a.gguf) != 1 or any((a.mtp_source, a.mtp_dense, a.draft_vocab, a.sections_from,
                               a.compat_bf16, a.checkpoint)):
        die("NemoChonk GGUF conversion takes one text GGUF, optional --mmproj, --out, --name, --no-vision, --dry-run and --force")
    source, out = Path(a.gguf[0]), Path(a.out)
    if a.mmproj and a.no_vision:
        die("--mmproj and --no-vision are mutually exclusive")
    sources = [source] + ([Path(a.mmproj)] if a.mmproj else [])
    for p in sources:
        if p.resolve() == out.resolve() or (out.exists() and p.is_file() and os.path.samefile(p, out)):
            die("--out must differ from the input GGUF files")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    partial = None
    w = None
    try:
        plan = Plan(source)
        projector = PixtralPlan(sources[1], plan) if a.mmproj else None
        if projector:
            plan.kv.update({"mistral5.vision." + k: v for k, v in projector.kv.items()})
        if not a.dry_run:
            plan.check_payload()
            if projector:
                projector.check_payload()
            fd, temp = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".partial", dir=out.parent)
            os.close(fd)
            partial = Path(temp)
        w = DryWriter() if a.dry_run else ModelWriter(str(partial))
        job = Job(w)
        name = a.name or plan.kv.get("general.name", source.stem)
        with tempfile.TemporaryDirectory() as tmp:
            plan.kv["general.name"] = name
            tokenizer.extract_metadata(plan.kv, tmp)
            for p in sorted((Path(tmp) / "tokenizer").iterdir()):
                job.file(f"tokenizer/{p.name}", p)
            layout, expert_bytes = plan.experts_layout()
            job.chunks("experts", plan.expert_chunks(), size=expert_bytes)
            job.bytes("experts.layout", layout)
            t = time.time()
            items = plan.items + (projector.items if projector else [])
            offsets = w.add_parts("gguf", [p for _, _, _, p in items], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tensors = {}
            for (n, typ, shape, part), offset in zip(items, offsets):
                size = part.size if isinstance(part, Stream) else part[2]
                tensors[n] = {"type": GGML_TYPES[typ], "type_id": typ, "shape": list(shape), "bytes": size, "offset": offset}
            meta = {"format": "basalt", "version": 2, "arch": "mistral5", "name": name,
                    "sources": [source_record(p) for p in sources], "converter": {"tool": "tools/convert/convert.py"},
                    "gguf_kv": {k: json_safe(v) for k, v in plan.kv.items()}, "tensors": tensors}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        w.close()
        if a.dry_run:
            for section, offset, size, _ in w.entries:
                print(f"  {section:<30} offset {offset:>15,} size {size:>15,}")
        elif a.force:
            os.replace(partial, out)
        elif os.name == "nt":
            os.rename(partial, out)
        else:
            os.link(partial, out)
        if not a.dry_run:
            print(f"done: {out}")
    except (ConvertError, KeyError, ValueError, OSError) as e:
        die(str(e))
    finally:
        if partial is not None:
            if w is not None and not w.f.closed:
                w.f.close()
            partial.unlink(missing_ok=True)
