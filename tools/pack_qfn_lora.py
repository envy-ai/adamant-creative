"""Pack a full IQ3-LoRA-v1 rank-8 adapter for Adamant, without touching the base model."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from safetensors import safe_open


def targets():
    for layer in range(48):
        prefix = f"model.layers.{layer}."
        if layer % 4 == 3:
            for op in "qkvo":
                yield prefix + f"self_attn.{op}_proj"
        else:
            for op in ("in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b"):
                yield prefix + "linear_attn." + op
        for op in ("gate_proj", "up_proj", "down_proj"):
            yield prefix + "mlp.shared_expert." + op
        for op in ("gate.weight", "shared_expert_gate", "experts.gate_up_proj", "experts.down_proj"):
            yield prefix + "mlp." + op
        for block in ("attn", "mlp"):
            for op in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
                yield prefix + block + "_hyper_connection." + op
        if layer == 1:
            yield prefix + "ple.key_proj"
            yield prefix + "ple.value_proj"
    yield "model.hyper_connection_mixer.input_mix_weight_down"
    yield "model.hyper_connection_mixer.input_mix_weight_up"
    yield "lm_head"


def pack(src, dest):
    meta = json.loads((src / "adapter.json").read_text())
    path = src / "adapter.safetensors"
    if (meta["format"], meta["rank"], meta["alpha"], meta["scale"], meta["minimum"]) != (
            "IQ3-LoRA-v1", 8, 16, 1, -1):
        raise ValueError("expected full IQ3-LoRA-v1 with rank 8, alpha 16 and scale 1")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("adapter SHA256 mismatch")
    mapping = meta["mapping"]
    keys = {v[k] for v in mapping.values() for k in ("A", "B")}
    with safe_open(str(path), framework="numpy") as tensors:
        if set(targets()) != set(mapping) or len(keys) != 1714 or keys != set(tensors.keys()):
            raise ValueError("expected 857 unique Qwen4Exp factor pairs")
        with dest.open("xb") as out:
            out.write(b"QFNLORA1")
            for name in targets():
                a, b = (tensors.get_tensor(mapping[name][k]) for k in ("A", "B"))
                experts = 512 if ".experts." in name else 1
                if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != 8 * experts or b.shape[1] != 8 * experts
                        or any(x.dtype != "<f4" or not np.isfinite(x).all() for x in (a, b))):
                    raise ValueError(f"invalid LoRA factors for {name}")
                out.write(struct.pack("<II", a.shape[1], b.shape[0]))
                a.tofile(out)
                # PEFT ParamWrapper stores B[out, rank, expert] and A[expert, rank, in].
                b.reshape(-1, 8, experts).transpose(2, 0, 1).copy().tofile(out)
    print(dest, meta["sha256"], dest.stat().st_size, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    pack(args.checkpoint, args.output)
