"""Generated-token log probabilities for OpenAI Chat Completions."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

from serve.engine.errors import EngineError
from serve.util.text import ByteTokenizer


SLOP_RAW_KEY = object()


def requested(req: dict) -> bool:
    enabled = req.get("logprobs", False)
    if not isinstance(enabled, bool):
        raise ValueError("logprobs must be a boolean")
    if "top_logprobs" in req:
        top = req["top_logprobs"]
        if type(top) is not int or not 0 <= top <= 20:
            raise ValueError("top_logprobs must be an integer from 0 through 20")
        if not enabled:
            raise ValueError("top_logprobs requires logprobs: true")
    return enabled


def check_engine(engine) -> None:
    if getattr(engine, "info", {}).get("logprobs") not in (1, "1"):
        if getattr(engine, "batch", 0):
            raise ValueError("token logprobs require a single serving slot")
        raise ValueError("token logprobs are unavailable in this engine configuration")


def parse_sample(line: str, *, raw_expected: bool = False, entropy_expected: bool = False) -> dict:
    """Read a scored token from a TL or slot-tagged BTL record."""
    fields = line.split()
    try:
        start = 2 if fields[0] == "BTL" else 1
        token_id, score = int(fields[start]), float(fields[start + 1])
        sample = {"id": token_id, "logprob": score, "top": []}
        if entropy_expected:
            key, value = fields.pop().split(":")
            bits = float(value)
            if key != "entropy" or not math.isfinite(bits) or bits < 0:
                raise ValueError("missing or invalid entropy")
            sample["entropy_bits"] = bits
        if raw_expected:
            key, value = fields.pop().split(":")
            raw_logit = float(value)
            if key != "raw" or not math.isfinite(raw_logit):
                raise ValueError("missing or invalid raw logit")
            sample["raw_logit"] = raw_logit
        top = []
        for item in fields[start + 2:]:
            key, value = item.split(":")
            top.append((int(key), float(value)))
        if token_id < 0 or not math.isfinite(score) or any(i < 0 or not math.isfinite(p) for i, p in top):
            raise ValueError("negative token ID or non-finite log probability")
    except (IndexError, ValueError) as exc:
        raise EngineError(f"malformed engine token logprobs: {line[:160]!r}") from exc
    sample["top"] = top
    return sample


class VisibleLogprobs:
    """Map parser and stop-filter source offsets back to sampled token spans."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.spans = deque()
        self.end = 0
        self.pending = False

    def token_bytes(self, token_id: int) -> bytes:
        if isinstance(self.tokenizer, ByteTokenizer):
            if token_id >= 256:
                return self.tokenizer.SPECIALS[token_id - 256].encode()
            return bytes([token_id])
        return self.tokenizer.token_bytes(token_id)

    def _record(self, token_id, score):
        data = self.token_bytes(token_id)
        try:
            token = data.decode()
        except UnicodeDecodeError:
            token = None
        return {"id": token_id, "token": token, "bytes": list(data), "logprob": score}

    def _sample_record(self, sample, *, terminal=False):
        record = self._record(sample["id"], sample["logprob"])
        top = [self._record(i, score) for i, score in sample["top"]]
        record["top_logprobs"] = top if terminal else [entry for entry in top if entry["token"]]
        return record

    def terminal(self, sample, stop_ids):
        return {"reason": "eos_token", "sample": self._sample_record(sample, terminal=True),
                "stop_token_ids": sorted(stop_ids)}

    def push(self, sample, piece: str) -> None:
        if not piece:
            self.pending = True
            return
        data = self.token_bytes(sample["id"]) if sample is not None else None
        if self.pending or data != piece.encode():
            sample = None
        self.pending = False
        self.spans.append((self.end, self.end + len(piece), sample))
        self.end += len(piece)

    def discard_before(self, offset: int) -> None:
        while self.spans and self.spans[0][1] <= offset:
            self.spans.popleft()

    def annotate(self, event):
        if event.kind != "content" or not event.text:
            yield event
            return
        start, end = event.source_offset, event.source_offset + len(event.text)
        self.discard_before(start)
        cursor = start
        for lo, hi, sample in self.spans:
            if lo >= end:
                break
            begin, finish = max(lo, start), min(hi, end)
            if begin != cursor:
                raise EngineError("sampled token spans do not cover the assistant content")
            text = event.text[begin - start:finish - start]
            record = (self._sample_record(sample) if sample is not None and (begin, finish) == (lo, hi)
                      else {"id": None, "token": text, "bytes": list(text.encode()), "logprob": None,
                            "top_logprobs": []})
            if record["id"] is not None:
                for key in ("raw_logit", "entropy_bits"):
                    if key in sample:
                        record[key] = sample[key]
                if sample.get("guard_forced"):
                    record["guard_forced"] = True
            yield replace(event, text=text, source_offset=begin, logprob=record)
            cursor = finish
        if cursor != end:
            raise EngineError("sampled token spans do not cover the assistant content")
        self.discard_before(end)
