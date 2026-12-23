"""Synthetic attention calibration for Flash-Next int8-noisy, independent of model weights."""

import numpy as np


def attention(q, k, v):
    scores = q @ k.T / np.sqrt(k.shape[-1])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ v


def walsh(x):
    x = x.copy()
    for width in (1, 2, 4, 8, 16, 32, 64, 128):
        pairs = x.reshape(-1, 2, width)
        a, b = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0], pairs[:, 1] = a + b, a - b
    return x / 16


def q4(x):
    groups = walsh(x).reshape(-1, 32)
    hi, lo = groups.max(1, keepdims=True), groups.min(1, keepdims=True)
    scale = np.where(hi >= -lo, hi, lo) / -8
    codes = np.trunc(groups / scale + 8.5).clip(0, 15) - 8
    return (codes * scale.astype(np.float16)).astype(np.float16).astype(np.float32).reshape(x.shape)


def int8(x, value, layer, peak):
    groups = x.reshape(-1, 64)
    scale = (np.abs(groups).max(1, keepdims=True) / 127).astype(np.float16).astype(np.float32)
    units = groups / scale
    if peak:
        # Counter stream for head zero, seed zero.
        pos = np.arange(x.shape[0], dtype=np.uint32)[:, None]
        d = np.arange(256, dtype=np.uint32)[None, :] + 256 * value
        z = (pos * 0x85ebca6b) ^ ((layer * 0x9e3779b9) & 0xffffffff)
        z = (z ^ (z >> 16)) * 0x7feb352d
        z = (z ^ (z >> 15)) + d * 0x9e3779b9
        z = (z ^ (z >> 16)) * 0x21f0aaad
        z = (z ^ (z >> 15)) * 0x735a2d97
        u = (((z ^ (z >> 15)) >> 9).astype(np.float32) * 2 + 1 - 8388608) / 8388608
        units += (peak * np.abs(groups).mean(1, keepdims=True) / scale) * u.reshape(-1, 64)
    codes = np.rint(units).clip(-127, 127)
    return (codes * scale).astype(np.float16).astype(np.float32).reshape(x.shape)


def test_midpoint():
    rng = np.random.default_rng(20261220)
    for stress in (False, True):
        errors = []
        for i in range(8):
            q, k, v = [rng.standard_normal((n, 256), dtype=np.float32) for n in (8, 512, 512)]
            if stress:
                k[:, ::64] *= 16
                v[:, ::64] *= 16
            ref = attention(q, k, v)
            layer = i * 4 + 3
            outputs = [attention(q, int8(k, 0, layer, p), int8(v, 1, layer, p)) for p in (0, 0.1)]
            outputs.append(walsh(attention(walsh(q), q4(k), q4(v))))
            errors.append([np.mean((y - ref) ** 2) / np.mean(ref ** 2) for y in outputs])
        plain, noisy, four = np.sqrt(np.mean(errors, axis=0))
        print(f"outliers={stress}  int8={plain:.6f}  noisy={noisy:.6f}  q4_0={four:.6f}")
        assert plain < noisy < four
        if not stress:
            assert abs(noisy - (plain + four) / 2) < 0.002


if __name__ == "__main__":
    test_midpoint()
