"""Final visible-prose scan for the optional slop report."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
import math
import re
import shutil
import subprocess

WORD = re.compile("[a-z]+(?:'[a-z]+)?", re.I | re.ASCII)
TOKEN = re.compile("[a-z0-9']+", re.I | re.ASCII)
# Configured n-grams use the same stopwords as ai_rpg's Utils.normalizeKgramTokenSpans.
COMMON = frozenset("""a an and are as at be been being but by can did do does doing done for from had
has have having he her hers him his i if in into is it its me my mine no not of off on or our ours
out she should so than that the their theirs them then these they this those to too under up us very
was we were what when where which while who whom why will with without you your yours aren't can't
didn't doesn't don't hadn't hasn't haven't he'd he'll he's i'd i'll i'm i've isn't it'd it'll it's
let's mustn't shan't she'd she'll she's shouldn't that'd that'll that's there's they'd they'll
they're they've we'd we'll we're we've weren't what's when's where's who's why's won't wouldn't
you'd you'll you're you've""".split())
MAX_EVENTS = 200000
MAX_WINDOWS = 1000000

# Run ECMAScript expressions in a time-limited process, including on Windows.
# Send only indices back, never captures or repeated copies of the story.
_REGEX = r"""
const [defs, segments] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const hits = [];
for (const [i, [source, flags]] of defs.entries()) {
    let rx;
    try { rx = new RegExp(source, flags.includes('g') ? flags : flags + 'g'); }
    catch { process.stderr.write('invalid regex at index ' + i); process.exit(1); }
    for (const [j, text] of segments.entries()) {
        rx.lastIndex = 0;
        let match;
        while ((match = rx.exec(text)) !== null) {
            hits.push([i, j, match.index, match[0].length]);
            if (hits.length > 200000) { process.stderr.write('too many regex hits'); process.exit(1); }
            if (!match[0].length)
                rx.lastIndex += (rx.unicode || rx.unicodeSets) && text.codePointAt(rx.lastIndex) > 65535 ? 2 : 1;
        }
    }
}
process.stdout.write(JSON.stringify(hits));
"""


def _regex_scan(defs, segments):
    if not defs:
        return []
    if not shutil.which("node"):
        raise ValueError("slop_log regex rules require Node.js on PATH")
    try:
        p = subprocess.run(["node", "--max-old-space-size=256", "-e", _REGEX],
                           input=json.dumps([defs, segments]).encode(), capture_output=True, timeout=10)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise ValueError("slop_log regex scan failed or timed out") from exc
    if p.returncode:
        raise ValueError("slop_log: " + (p.stderr[:160].decode(errors="replace") or "regex failure"))
    return json.loads(p.stdout)


@lru_cache(maxsize=8)
def _validate_regex(defs):
    _regex_scan(defs, [])


def _string(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise ValueError("slop_log requires a nonempty rule string up to 4096 characters")
    return value


class Rules:
    def __init__(self, profile):
        self.limits = {}
        self.regexes = {}
        self.lengths = set()
        if not isinstance(profile, dict):
            raise ValueError("slop_log.rules must be a JSON object")

        def entries(key):
            values = profile.get(key, [])
            if not isinstance(values, list) or len(values) > 65536:
                raise ValueError(f"slop_log.rules.{key} must be a bounded list")
            return values

        def add(kind, key, ppm):
            if type(ppm) not in (int, float) or not 0 <= ppm < math.inf:
                raise ValueError(f"slop_log: invalid ppm for {kind} {key}")
            self.limits[kind, key] = ppm

        for entry in entries("wordThresholds"):
            if not isinstance(entry, list) or len(entry) != 2:
                raise ValueError("slop_log: expected [word, ppm]")
            add("word", _string(entry[0]).lower(), entry[1])
        for rule in entries("regexDefinitions"):
            if not isinstance(rule, dict) or not isinstance(rule.get("flags", ""), str):
                raise ValueError("slop_log: invalid regex definition")
            name = _string(rule.get("name"))
            add("regex", name, rule.get("ppm"))
            source = _string(rule.get("source") or rule.get("pattern"))
            flags = rule.get("flags", "")
            if len(flags) > 8 or name in self.regexes:
                raise ValueError("slop_log: invalid regex flags or duplicate rule name")
            self.regexes[name] = source, flags
        if len(self.regexes) > 4096:
            raise ValueError("slop_log: too many regex rules")
        for rule in entries("ngramEntries"):
            tokens = rule.get("normalizedTokens") if isinstance(rule, dict) else None
            if not isinstance(tokens, list) or not 2 <= len(tokens) <= 256:
                raise ValueError("slop_log: invalid n-gram tokens")
            key = " ".join(_string(t) for t in tokens)
            if key != rule.get("normalizedNgram"):
                raise ValueError("slop_log: inconsistent normalized n-gram")
            self.lengths.add(len(tokens))
            add("ngram", key, rule.get("allowedPpm"))
        self.stopwords = COMMON.union(_string(t).lower() for t in entries("npcNameStopwords"))
        _validate_regex(tuple(self.regexes.values()))

    def scan(self, segments, discovery, minimum, tracked):
        """Yield hits in segment-local character offsets. Keep discovered phrases separate from filtered history."""
        self.words = 0
        self.windows = Counter()
        self.normalized_windows = Counter()
        self.zero_width = Counter()
        counts = Counter()
        for text in segments:
            words = [m[0].lower() for m in WORD.finditer(text)]
            self.words += len(words)
            for n in discovery:
                self.windows[n] += max(0, len(words) - n + 1)
                if sum(self.windows.values()) > MAX_WINDOWS:
                    raise ValueError("slop_log: too many n-gram windows")
                counts.update(" ".join(words[i:i+n]) for i in range(len(words) - n + 1))

        labels = self.limits.keys() | tracked
        lengths = self.lengths | {len(key.split()) for kind, key in tracked if kind == "ngram"}
        for field, text in enumerate(segments):
            words = list(WORD.finditer(text))
            for i, word in enumerate(words):
                label = word[0].lower()
                if ("word", label) in labels:
                    yield "word", label, field, word.start(), word.end(), "rule"
                for n in discovery:
                    if i + n > len(words):
                        continue
                    key = " ".join(m[0].lower() for m in words[i:i+n])
                    if counts[key] >= minimum and ("ngram", key) not in labels:
                        yield "ngram", key, field, word.start(), words[i+n-1].end(), "discovery"
            if lengths:
                tokens = [m for m in TOKEN.finditer(text) if m[0].strip("'") and m[0].lower() not in self.stopwords]
                for n in lengths:
                    self.normalized_windows[n] += max(0, len(tokens) - n + 1)
                    if sum(self.normalized_windows.values()) > MAX_WINDOWS:
                        raise ValueError("slop_log: too many configured n-gram windows")
                    for i in range(len(tokens) - n + 1):
                        key = " ".join(m[0].lower() for m in tokens[i:i+n])
                        if ("ngram", key) in labels:
                            yield "ngram", key, field, tokens[i].start(), tokens[i+n-1].end(), "rule"

        if self.regexes:
            names = list(self.regexes)
            cleaned = [text.replace("*", "") for text in segments]
            indices = {}
            for i, field, start, width in _regex_scan(list(self.regexes.values()), cleaned):
                if not width:
                    self.zero_width[names[i]] += 1
                    continue
                if field not in indices:
                    indices[field] = [j for j, c in enumerate(segments[field]) if c != "*"
                                      for _ in range(2 if ord(c) > 65535 else 1)]
                offsets = indices[field]
                yield "regex", names[i], field, offsets[start], offsets[start+width-1] + 1, "rule"
