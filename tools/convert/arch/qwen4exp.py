"""Flash-Next (and any architecture without its own entry)."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

from . import Arch, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized)
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        return self.form_of(name) is None or (name == "blk.1.ple_key.weight" and type_name in NATIVE_PLE_KEY)

    def split_source(self, model, kv):
        """llama.cpp's converter writes the matmuls that read one input as one weight [a | b] (rows of a, then rows of b) when the
        checkpoint is not pre-quantized: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`. The pack
        keeps them apart as Flash-Next's GGUFs did: each half is the rows of the merged tensor, a view of the same bytes."""
        from model_sections import ConvertError

        draft_count = int(kv.get("qwen4exp.nextn_predict_layers", 0))
        draft_layers = set()
        if draft_count:
            block_count = int(kv.get("qwen4exp.block_count", 0))
            main_count = block_count - draft_count
            draft_layers = {
                int(match[1]) for name in model.where
                if (match := re.match(r"blk\.(\d+)\.nextn\.", name))
            }
            if not 0 < draft_count < block_count or draft_layers != set(range(main_count, block_count)):
                raise ConvertError("Qwen4 draft tensors do not match the trailing blocks declared in the metadata")
            for key in ("qwen4exp.attention.compress_ratios", "qwen4exp.attention.recurrent_layers"):
                if key in kv:
                    if len(kv[key]) not in (main_count, block_count):
                        raise ConvertError(f"{key}: expected {main_count} or {block_count} entries")
                    kv[key] = kv[key][:main_count]
            kv["qwen4exp.block_count"] = main_count
            kv["qwen4exp.nextn_predict_layers"] = 0

        S = int(kv.get("qwen4exp.ssm.state_size", 0))
        k_heads, v_heads = int(kv.get("qwen4exp.ssm.group_count", 0)), int(kv.get("qwen4exp.ssm.time_step_rank", 0))
        lowrank, hc = int(kv.get("qwen4exp.hyper_connection.low_rank", 0)), int(kv.get("qwen4exp.hyper_connection.count", 0))
        halves = {"attn_qkv_gate": (("attn_qkv", 2 * k_heads * S + v_heads * S), ("attn_gate", v_heads * S)),
                  "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
                  "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc)),
                  "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc))}
        where = {}
        for name, (g, t, p) in model.where.items():
            layer = re.match(r"blk\.(\d+)\.", name) if draft_layers else None
            if layer and int(layer[1]) in draft_layers:
                continue
            m = re.fullmatch(r"(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight", name)
            if m is None:
                where[name] = (g, t, p)
                continue
            rows = t.shape[1] if len(t.shape) == 2 else 0
            parts = halves[m.group(2)]
            if rows != sum(r for _, r in parts) or t.expected_bytes() is None or t.expected_bytes() % rows:
                raise ConvertError(f"{name}: [{', '.join(str(d) for d in t.shape)}] does not hold {parts[0][1]} + {parts[1][1]} rows "
                                   f"(check the ssm, hyper_connection keys)")
            row_bytes = t.expected_bytes() // rows
            at = 0
            for part, n in parts:
                where[m.group(1) + part + ".weight"] = (g, dataclasses.replace(
                    t, name=m.group(1) + part + ".weight", shape=[t.shape[0], n], offset=t.offset + at * row_bytes), p)
                at += n
        model.where.clear()
        model.where.update(where)

    def license(self, kv):
        """The model's license, with its full text (the license requires it in every copy)."""
        if kv.get("general.license") == "apache-2.0" or kv.get("qwen4exp.embedding_length") == 2048:
            text = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
            lic = {"name": "Apache License 2.0", "text": text}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        if kv.get("qwen4exp.embedding_length") == 2048:
            return kv.get("general.name") or Path(first_gguf).stem
        if sections_from:
            return "Qwen3.8-Flash-Next " + Path(first_gguf).name.split("Next-")[-1].split("-0000")[0]
        return "Qwen3.8-Flash-Next IQ3_XXS"


register(Qwen4Exp())
