"""Request-local YAML matching for guarded Chat Completions."""
import codecs
from collections import Counter

from serve.api.logprobs import VisibleLogprobs
from serve.slop_scan import TOKEN, WORD
from serve.util.text import ByteTokenizer


_REGEX_WINDOW = 512


def available(service):
    engine = service.engine
    return bool(getattr(service, "slop_filter", None)
                and getattr(engine, "info", {}).get("generation_guards") == 1
                and not getattr(engine, "batch", 0))


class _Matcher:
    def __init__(self, rules):
        self.rules = rules
        self.lengths = {len(key) for key in rules.ngrams}
        self.max_length = max(self.lengths, default=0)
        self.counts = Counter()
        self.words = 0
        self.partial = ""
        self.history = ()
        self.cleaned = ""

    def scan(self, text, final=False):
        """Preview a suffix. Return the first unsafe end offset and the state to commit."""
        draft = self.partial + text
        offset = len(self.partial)
        partial = ""
        history = self.history
        hits = []

        for token in TOKEN.finditer(draft):
            if not final and token.end() == len(draft):
                partial = token[0]
                break
            key = token[0].lower()
            if key.isdecimal() and key in self.rules.words:
                hits.append((token.end() - offset, ("word", key), self.rules.words[key]))
            if key.strip("'") and key not in self.rules.ignored and self.lengths:
                history = (*history, key)[-self.max_length:]
                for size in self.lengths:
                    phrase = history[-size:]
                    if len(phrase) == size and phrase in self.rules.ngrams:
                        hits.append((token.end() - offset, ("ngram", phrase), self.rules.ngrams[phrase]))

        words = self.words
        for word in WORD.finditer(draft, 0, len(draft) - len(partial)):
            words += 1
            key = word[0].lower()
            if key in self.rules.words:
                hits.append((word.end() - offset, ("word", key), self.rules.words[key]))

        cleaned = self.cleaned + text.replace("*", "")
        boundary = len(self.cleaned)
        positions = [i for i, c in enumerate(text, 1) if c != "*"]
        for label, (pattern, ppm) in self.rules.regexes.items():
            try:
                for match in pattern.finditer(cleaned, timeout=0.05):
                    if not match[0] or match.end() <= boundary:
                        continue
                    # A trailing word boundary can disappear with the next piece.
                    if not final and match.end() == len(cleaned) and not pattern.match(
                            cleaned + "x", match.start(), timeout=0.05):
                        continue
                    hits.append((positions[match.end() - boundary - 1], ("regex", label), ppm))
            except TimeoutError as exc:
                raise ValueError(f"slop filter regex timed out: {label}") from exc

        visible_words = words + sum(1 for _ in WORD.finditer(partial))
        delta = Counter()
        for end, key, ppm in sorted(hits, key=lambda hit: hit[0]):
            delta[key] += 1
            if (self.counts[key] + delta[key]) * 1_000_000 > ppm * visible_words:
                return end, None
        return None, (words, partial, history, cleaned[-_REGEX_WINDOW:], delta)

    def commit(self, state):
        self.words, self.partial, self.history, self.cleaned, delta = state
        self.counts.update(delta)


class SlopFilter:
    def __init__(self, tokenizer, stop_ids, thinking, banned_ids=(), *, rules):
        self.records = VisibleLogprobs(tokenizer)
        self.stop_ids = set(stop_ids)
        self.excluded = self.stop_ids.union(banned_ids)
        if isinstance(tokenizer, ByteTokenizer):
            self.excluded.update(range(256, 256 + len(tokenizer.SPECIALS)))
        else:
            self.excluded.update(getattr(tokenizer, "special_tokens", {}).values())
        self.thinking = thinking
        self.tail = b""
        self.matcher = _Matcher(rules)
        self.released = 0
        self.pending = []
        self.text = ""
        self.fragments = []
        self.raw = b""
        self.shared_close = False
        self.done = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def _change(self, samples, text, remaining, approved):
        # Only the first sample's distribution is valid at this rewind point.
        first = samples[0]
        self.pending = []
        self.text = ""
        if remaining > 1 and not self.shared_close:
            for token, score in first["top"]:
                if token in self.excluded or token == first["id"]:
                    continue
                raw = self.records.token_bytes(token)
                if not raw or b"<" in raw:
                    continue
                try:
                    alternative = raw.decode()
                except UnicodeDecodeError:
                    continue
                if (text.startswith(alternative) or
                        (text[:1].isspace() and alternative[:1].isalnum()) or
                        (text[:1].isalnum() and not alternative[:1].isalnum())):
                    continue
                if self.matcher.scan(alternative, final=True)[0] is not None:
                    continue
                end, state = self.matcher.scan(alternative)
                if end is not None:
                    continue
                self.matcher.commit(state)
                approved.append({"id": token, "logprob": score, "top": first["top"], "guard_forced": True})
                reply = f"GCHANGE {self.released} {self.released} 1 {token}"
                self.released += 1
                return reply, approved
        self.done = True
        return "GEND", approved

    def step(self, sample, remaining, eos):
        eos = eos or sample["id"] in self.stop_ids
        if not eos:
            raw = self.records.token_bytes(sample["id"])
            if self.thinking:
                draft = self.tail + raw
                _, close, raw = draft.partition(b"</think>")
                if not close:
                    self.tail = draft[-7:]
                    self.released += 1
                    self.done = not remaining
                    return ("GLENGTH" if self.done else "GKEEP"), [sample]
                self.thinking = False
                self.shared_close = bool(raw)
            self.fragments.append(sample)
            self.raw += raw

        # Keep all pieces of a split code point together through a rewind.
        piece, used = codecs.utf_8_decode(self.raw, "replace", False)
        if used < len(self.raw):
            if remaining and not eos:
                return "GKEEP", []
            self.done = True
            return "GEND", [] if self.matcher.scan(self.text, final=True)[0] else self.pending

        samples = self.fragments
        self.fragments = []
        self.raw = b""
        final = eos or not remaining
        draft = self.text + piece
        end, state = self.matcher.scan(draft, final)
        # Keep an unfinished word together so punctuation cannot replace just its ending.
        if self.pending:
            continued = TOKEN.match(piece) and TOKEN.fullmatch(self.text[-1:])
            if end is not None and (end <= len(self.text) or continued):
                return self._change(self.pending, draft, remaining, [])
            if not final and ((continued and TOKEN.fullmatch(piece)) or not piece.strip("*")):
                self.pending.extend(samples)
                self.text = draft
                return "GKEEP", []

        approved = self.pending
        self.released += len(approved)
        if approved:
            self.matcher.commit(self.matcher.scan(self.text)[1])
            self.shared_close = False
        self.pending = []
        self.text = ""
        if end is not None:
            return self._change(samples, piece, remaining, approved)
        if final:
            self.done = True
            return ("GEND" if eos else "GLENGTH"), approved + ([sample] if eos else samples)

        # Keep a provisional match private until the next piece establishes its boundary.
        if state[1] or self.matcher.scan(piece, final=True)[0] is not None:
            self.pending = samples
            self.text = piece
        else:
            self.matcher.commit(state)
            self.shared_close = False
            approved.extend(samples)
            self.released += len(samples)
        return "GKEEP", approved
