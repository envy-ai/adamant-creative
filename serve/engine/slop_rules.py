"""Load and merge ai_rpg slop thresholds at server startup."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import regex
import yaml

from serve import ROOT
from serve.slop_scan import COMMON, TOKEN


@dataclass
class Rules:
    words: dict[str, float] = field(default_factory=dict)
    ngrams: dict[tuple[str, ...], float] = field(default_factory=dict)
    regexes: dict[str, tuple[regex.Pattern, float]] = field(default_factory=dict)
    ignored: set[str] = field(default_factory=lambda: set(COMMON))


def _ppm(value, key, default=None):
    if isinstance(value, str) and value.strip().lower() == "default":
        value = default
    if type(value) in (int, float, str):
        try:
            number = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{key}: invalid ppm {value!r}") from exc
        if math.isfinite(number) and number >= 0:
            return number
    raise ValueError(f"{key}: expected finite nonnegative ppm, got {value!r}")


def _text(value, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key}: expected nonempty string")
    return value.strip()


def _regex(entry, index, default):
    key = f"regexes[{index}]"
    if not isinstance(entry, dict) or entry.keys() - {"name", "pattern", "ppm"}:
        raise ValueError(f"{key}: expected pattern with optional name and ppm")
    literal = _text(entry.get("pattern"), key).replace("\x08", r"\b")
    name = _text(entry.get("name", literal), f"{key}.name")
    body, _, flags = literal.rpartition("/")
    if not body.startswith("/") or len(body) < 2:
        raise ValueError(f"{key}: expected /pattern/flags for {name}")
    if set(flags) - set("dgimsu") or len(set(flags)) != len(flags):
        raise ValueError(f"{key}: invalid or unsupported regex flags {flags!r}")
    # finditer already scans globally and supplies offsets. Unicode is implicit.
    options = 0
    for flag, option in (("i", regex.I), ("m", regex.M), ("s", regex.S)):
        if flag in flags:
            options |= option
    try:
        pattern = regex.compile(body[1:], options)
    except (regex.error, OverflowError) as exc:
        raise ValueError(f"{key}: invalid regex {name}: {exc}") from exc
    return name, (pattern, _ppm(entry.get("ppm", 0), name, default))


def load_rules(base=None, additions=()):
    """Resolve defaults when each file is read, then normalize with the full whitelist."""
    rules = Rules()
    phrases = []
    default = ngram_default = None
    paths = [ROOT / "default_slop_filter.yaml" if base is None else base, *additions]
    for path in paths:
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("expected a YAML mapping")
            unknown = data.keys() - {"default", "ngram_default", "ngram_whitelist",
                                     "slopwords", "ngrams", "regexes", "forbidden_tropes"}
            if unknown:
                raise ValueError(f"unknown slop filter keys {unknown}")
            for key in ("ngram_whitelist", "regexes"):
                if not isinstance(data.get(key, []), list):
                    raise ValueError(f"{key}: expected a list")
            for key in ("slopwords", "ngrams"):
                if not isinstance(data.get(key, {}), dict):
                    raise ValueError(f"{key}: expected a mapping")
            if "default" in data:
                default = _ppm(data["default"], "default")
            if "ngram_default" in data:
                ngram_default = _ppm(data["ngram_default"], "ngram_default")
            for word in data.get("ngram_whitelist", []):
                rules.ignored.add(_text(word, "ngram_whitelist").lower())
            for word, limit in data.get("slopwords", {}).items():
                word = _text(word, "slopwords").lower()
                rules.words[word] = _ppm(limit, word, default)
            for phrase, limit in data.get("ngrams", {}).items():
                phrase = _text(phrase, "ngrams")
                phrases.append((path, phrase, _ppm(limit, phrase, ngram_default)))
            for index, entry in enumerate(data.get("regexes", [])):
                name, rule = _regex(entry, index, default)
                rules.regexes[name] = rule
        except (OSError, ValueError, yaml.YAMLError, RecursionError) as exc:
            raise ValueError(f"slop filter {path}: {exc}") from exc

    for path, phrase, limit in phrases:
        tokens = tuple(t for t in TOKEN.findall(phrase.lower())
                       if t.strip("'") and t not in rules.ignored)
        if len(tokens) < 2:
            raise ValueError(f"slop filter {path}: ngram {phrase!r} needs two non-common tokens")
        rules.ngrams[tokens] = limit
    if not (rules.words or rules.ngrams or rules.regexes):
        raise ValueError(f"slop filter {paths}: empty profile, no rules")
    return rules
