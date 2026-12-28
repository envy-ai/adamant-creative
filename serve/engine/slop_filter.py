"""Built-in English phrase guard for text Chat Completions."""
import re

from serve.api.logprobs import VisibleLogprobs
from serve.util.text import ByteTokenizer


PHRASES = (
    "a breath she didn't know she was holding",
    "a breath he didn't know he was holding",
    "a shiver ran down",
    "a testament to",
    "an unspoken understanding",
    "couldn't help but feel",
    "eyes darkened with",
    "hung heavy in the air",
    "let out a breath",
    "sent a shiver down",
    "the air crackled with",
    "the air was thick with",
    "the silence stretched",
    "with a mixture of",
    "with practiced ease",
)
_MATCH = re.compile(rb"\b(?:" + b"|".join(phrase.encode() for phrase in PHRASES) + b")")
# Keep the byte before a potential match to check the leading word boundary.
_WINDOW = max(map(len, PHRASES))


def available(service):
    engine = service.engine
    return (getattr(service, "slop_filter", False)
            and getattr(engine, "info", {}).get("generation_guards") == 1
            and not getattr(engine, "batch", 0))


class SlopFilter:
    def __init__(self, tokenizer, stop_ids, thinking, banned_ids=()):
        self.records = VisibleLogprobs(tokenizer)
        self.excluded = set(stop_ids).union(banned_ids)
        if isinstance(tokenizer, ByteTokenizer):
            self.excluded.update(range(256, 256 + len(tokenizer.SPECIALS)))
        else:
            self.excluded.update(getattr(tokenizer, "special_tokens", {}).values())
        self.thinking = thinking
        self.tail = b""
        self.count = 0
        self.done = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def _append(self, token):
        raw = self.records.token_bytes(token)
        if self.thinking:
            # The closing tag may span tokens or share one with the answer.
            draft = self.tail + raw
            _, close, answer = draft.partition(b"</think>")
            if not close:
                return draft[-7:], True
            raw = answer
            tail = b""
        else:
            tail = self.tail
        return re.sub(rb"\s+", b" ", tail + raw.lower()), False

    def step(self, sample, remaining, eos):
        if eos:
            self.done = True
            return "GEND", [sample]

        draft, thinking = self._append(sample["id"])
        reply = "GKEEP"
        match = None if thinking else _MATCH.search(draft)
        if match:
            original = self.records.token_bytes(sample["id"])
            after_word = self.tail[-1:].isalnum() and original[:1].isspace()
            # Replay consumes one action and requires room for another draw.
            if remaining > 1:
                for token, score in sample["top"]:
                    if token in self.excluded or token == sample["id"]:
                        continue
                    raw = self.records.token_bytes(token)
                    if not raw or b"<" in raw:
                        continue
                    if after_word and raw[:1].isalnum():
                        continue
                    try:
                        raw.decode()
                    except UnicodeDecodeError:
                        continue
                    alternative, _ = self._append(token)
                    # A shorter spelling of the same completion only delays the match.
                    if not _MATCH.search(alternative) and not draft[:match.end()].startswith(alternative):
                        reply = f"GCHANGE {self.count} {self.count} 1 {token}"
                        sample = {"id": token, "logprob": score, "top": sample["top"], "guard_forced": True}
                        draft = alternative
                        break
            if reply == "GKEEP":
                self.done = True
                return "GEND", []

        self.tail = draft[-_WINDOW:]
        self.thinking = thinking
        self.count += 1
        if not remaining:
            self.done = True
            reply = "GLENGTH"
        return reply, [sample]
