"""Request-local observation, independent of sampling policy and assistant text."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import tempfile
import uuid

from serve.api.logprobs import check_engine
from serve.slop_scan import MAX_EVENTS, Rules

SLOP_KEY = object()
MAX_BYTES = 4 << 20
MAX_LOG_BYTES = 64 << 20
_RULE_FIELDS = ("wordThresholds", "regexDefinitions", "ngramEntries", "npcNameStopwords")
_COUNTS = ("attempted", "regenerated", "allowed", "replaced", "attempts", "final")


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _digest(value):
    return sha256(_json(value).encode()).hexdigest()


def _check_keys(value, keys, label):
    if not isinstance(value, dict) or value.keys() - set(keys):
        raise ValueError(f"slop_log: {label} must be an object containing only {', '.join(keys)}")


def configure(svc, directory, rules):
    if not directory:
        raise ValueError("--slop-log-rules requires --slop-log-dir")
    root = Path(directory).resolve()
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    if not root.is_dir():
        raise ValueError("--slop-log-dir must name a directory")
    svc.slop_log_dir = root
    if rules:
        profile = json.loads(Path(rules).read_text(encoding="utf-8"))
        _check_keys(profile, _RULE_FIELDS, "rules")
        Rules(profile)
        svc.slop_log_rules = profile


def _confidence(options):
    if options is False:
        return None
    opts = {} if options is True else options
    _check_keys(opts, ("min_hits", "lower", "upper", "max_span_tokens", "context_chars"), "confidence_breaker")
    cfg = {"min_hits": 8, "max_span_tokens": 32, "context_chars": 0,
           "lower": {"metric": "probability", "value": 0.5},
           "upper": {"metric": "probability", "value": 0.999}, **opts}
    if (any(type(cfg[k]) is not int for k in ("min_hits", "max_span_tokens", "context_chars"))
            or not 1 <= cfg["min_hits"] <= cfg["max_span_tokens"] <= 1024
            or not 0 <= cfg["context_chars"] <= 1024):
        raise ValueError("slop_log: require 1 <= min_hits <= max_span_tokens <= 1024 and context_chars 0..1024")
    for key in ("lower", "upper"):
        limit = cfg[key]
        _check_keys(limit, ("metric", "value"), key)
        metric, v = limit.get("metric"), limit.get("value")
        if (metric not in ("probability", "raw_logit") or type(v) not in (int, float)
                or not -math.inf < v < math.inf or (metric == "probability" and not 0 <= v <= 1)):
            raise ValueError(f"slop_log: invalid {key} confidence threshold")
    lo, hi = cfg["lower"], cfg["upper"]
    if lo["metric"] == hi["metric"] and lo["value"] > hi["value"]:
        raise ValueError("slop_log: lower confidence threshold exceeds upper")
    return cfg


def _runs(tokens, cfg, text, ranges):
    """Only scored, contiguous visible tokens in the same prose range can form a run."""
    lo, hi = cfg["lower"], cfg["upper"]
    span, hits, last = [], 0, 0
    previous = None
    field = 0

    def close():
        if hits < cfg["min_hits"]:
            return
        kept = span[:last]
        start, end = kept[0][0], kept[-1][1]
        event = dict(kind="confidence", key=text[start:end], start=start, end=end,
                     hits=hits, paused=last-hits, token_ids=[t[2] for t in kept],
                     probabilities=[t[3] for t in kept], raw_logits=[t[4] for t in kept])
        if previous is not None:
            event["preceding_id"] = previous
        if cfg["context_chars"]:
            a, b = ranges[field]
            n = cfg["context_chars"]
            event["context"] = text[max(a, start-n):min(b, end+n)]
        yield event

    for start, end, tid, prob, raw in tokens:
        while field < len(ranges) and start >= ranges[field][1]:
            yield from close()
            span, hits, previous = [], 0, None
            field += 1
        if field == len(ranges):
            break
        if start < ranges[field][0] or end > ranges[field][1] or prob is None:
            yield from close()
            span, hits, previous = [], 0, None
            continue
        values = {"probability": prob, "raw_logit": raw}
        pause = values[hi["metric"]] > hi["value"]
        if not pause and values[lo["metric"]] < lo["value"]:
            yield from close()
            span, hits, previous = [], 0, tid
            continue
        if pause and not span:
            previous = tid
            continue
        span.append((start, end, tid, prob, raw))
        if not pause:
            hits += 1
            last = len(span)
        if len(span) == cfg["max_span_tokens"]:
            yield from close()
            span, hits, previous = [], 0, tid
    yield from close()


class SlopLog:
    @classmethod
    def create(cls, svc, req):
        opt = req.get("slop_log", False)
        if opt is False:
            return None
        if not getattr(svc, "slop_log_dir", None):
            raise ValueError("slop_log is disabled: configure --slop-log-dir")
        opts = {} if opt is True else opt
        _check_keys(opts, ("rules", "discover_ngrams", "min_occurrences", "confidence_breaker"), "settings")
        try:
            return cls(svc, req, opts)
        except OSError as exc:
            raise ValueError("slop_log: cannot write report directory") from exc

    def __init__(self, svc, req, opts):
        self.root = Path(svc.slop_log_dir)
        with tempfile.TemporaryFile(dir=self.root):
            pass
        self.guarded = "generation_guards" in req
        prose = req.get("generation_guards", {}).get("prose") or {}
        if not isinstance(prose, dict):
            raise ValueError("slop_log: invalid prose guard")
        active = {k: prose[k] for k in _RULE_FIELDS if k in prose}
        profile = opts.get("rules", active or getattr(svc, "slop_log_rules", {}))
        _check_keys(profile, _RULE_FIELDS, "rules")
        # Keep guard rules in the final scan when an observation profile adds more.
        if active and profile != active:
            profile = self._combined(active, profile)
        self.rules = Rules(profile)
        self.discovery = opts.get("discover_ngrams", [3, 4, 5, 6])
        self.minimum = opts.get("min_occurrences", 2)
        if (not isinstance(self.discovery, list)
                or any(type(n) is not int or not 2 <= n <= 16 for n in self.discovery)
                or len(set(self.discovery)) != len(self.discovery)
                or type(self.minimum) is not int or self.minimum < 1):
            raise ValueError("slop_log: use distinct n-gram lengths 2..16 and a positive integer min_occurrences")
        self.confidence = _confidence(opts.get("confidence_breaker", prose.get("confidence_breaker", False)))
        self.raw = bool(self.confidence and any(self.confidence[k]["metric"] == "raw_logit" for k in ("lower", "upper")))
        if self.confidence:
            check_engine(svc.engine)
            if req.get("response_format") or getattr(svc.engine, "batch", 0):
                raise ValueError("slop_log confidence requires unstructured single-slot generation")
            if self.raw and svc.engine.info.get("raw_logit") != 1:
                raise ValueError("slop_log: engine does not support raw_logit")
        defaults = getattr(svc, "sampling_defaults", None) or {}
        sampling = {}
        for key in ("temperature", "top_p", "top_k", "min_p", "seed",
                    "presence_penalty", "frequency_penalty", "repeat_penalty"):
            value = req.get(key) if req.get(key) is not None else defaults.get(key)
            if type(value) in (int, float):
                sampling[key] = value
        self.meta = dict(model=svc.model, guarded=self.guarded, rule_hash=_digest(profile),
                         guard_rule_hash=_digest(active) if active else None,
                         prompt_hash=_digest(req.get("messages", [])), discover_ngrams=self.discovery,
                         min_occurrences=self.minimum, confidence_breaker=self.confidence,
                         normalization_version=1, sampling=sampling)
        self.parts, self.tokens, self.guard_events = [], [], []
        self.segments, self.ranges = [], []
        self.length = self.nbytes = 0
        self.received = False
        self.limit_error = None

    @staticmethod
    def _combined(active, profile):
        a, b = Rules(active), Rules(profile)
        if a.stopwords != b.stopwords and "npcNameStopwords" in profile:
            raise ValueError("slop_log: NPC stopwords must match the guard")
        for key in a.limits.keys() & b.limits.keys():
            if key[0] == "regex" and a.regexes[key[1]] != b.regexes[key[1]]:
                raise ValueError("slop_log: conflicting regex definitions for the same name")
        # A supplemental observation rule cannot override a live threshold in the report.
        return {"wordThresholds": profile.get("wordThresholds", []) + active.get("wordThresholds", []),
                "regexDefinitions": [v for v in profile.get("regexDefinitions", []) if v["name"] not in a.regexes]
                                    + active.get("regexDefinitions", []),
                "ngramEntries": profile.get("ngramEntries", []) + active.get("ngramEntries", []),
                "npcNameStopwords": active.get("npcNameStopwords", [])}

    def content(self, text, record):
        if self.limit_error:
            return
        self.nbytes += len(text.encode())
        if self.nbytes > MAX_BYTES:
            self.limit_error = "slop_log: visible output exceeds 4 MiB"
            return
        self.parts.append(text)
        start = self.length
        self.length += len(text)
        if self.confidence:
            if len(self.tokens) >= 524288:
                self.limit_error = "slop_log: confidence token limit exceeded"
                return
            record = record or {}
            lp, raw = record.get("logprob"), record.get("raw_logit")
            prob = None if lp is None or record.get("guard_forced") or (self.raw and raw is None) else math.exp(lp)
            self.tokens.append((start, self.length, record.get("id"), prob, raw))

    def guard_result(self, result):
        if result.get("slopLogError"):
            self.limit_error = "slop_log: " + result["slopLogError"]
            return
        for key in ("slopSegments", "slopRanges", "slopEvents"):
            if not isinstance(result.get(key), list):
                raise ValueError(f"slop_log: missing worker {key}")
        self.received = True
        self.segments.extend(result["slopSegments"])
        self.ranges.extend(result["slopRanges"])
        self.guard_events.extend(result["slopEvents"])

    def _visible_ranges(self, text):
        if not self.guarded:
            return [(0, len(text))]
        points = {offset for pair in self.ranges for offset in pair}
        mapping = {}
        offset = 0
        for pos, c in enumerate(text):
            if offset in points:
                mapping[offset] = pos
            offset += 2 if ord(c) > 65535 else 1
        mapping[offset] = len(text)
        return [(mapping[a], mapping[b]) for a, b in self.ranges if a in mapping and b in mapping]

    def finish(self, finish, usage):
        run_id = "run_" + uuid.uuid4().hex
        folder = self.root / run_id
        try:
            if self.limit_error:
                raise ValueError(self.limit_error)
            folder.mkdir(mode=0o700)
            with (folder / "events.jsonl").open("x", encoding="utf-8", newline="\n") as out:
                summary = self._write(out)
            summary.update(self.meta, run_id=run_id, status="complete", finish_reason=finish,
                           usage=usage, completed_at=datetime.now(timezone.utc).isoformat())
            with (folder / "summary.tmp").open("x", encoding="utf-8") as out:
                json.dump(summary, out, ensure_ascii=False, allow_nan=False)
            (folder / "summary.tmp").replace(folder / "summary.json")
        except (OSError, ValueError) as exc:
            # A failed diagnostic must not discard a completed story or session.
            print(f"slop_log {run_id} incomplete: {exc}", file=sys.stderr, flush=True)
            return {"run_id": run_id, "status": "incomplete",
                    "error": "slop_log: report write failed" if isinstance(exc, OSError) else str(exc)}
        return {"run_id": run_id, "status": "complete",
                "files": {"events": f"{run_id}/events.jsonl", "summary": f"{run_id}/summary.json"}}

    def _write(self, out):
        text = "".join(self.parts)
        if self.guarded and not self.received:
            raise ValueError("slop_log: missing final worker statistics")
        segments = self.segments if self.guarded else [text]
        counts = {label: Counter() for label in self.rules.limits}
        variants, attempted_variants = {}, {}
        sources = {label: {"configured"} for label in self.rules.limits}
        size = emitted = 0

        def emit(event):
            nonlocal size, emitted
            line = _json(event) + "\n"
            size += len(line.encode())
            emitted += 1
            if size > MAX_LOG_BYTES or emitted > MAX_EVENTS:
                raise ValueError("slop_log: event limit exceeded")
            out.write(line)

        tracked = set()
        for e in self.guard_events:
            # The worker marks the winning intervention. Count every original observation.
            e = {**e, "selected": e["attempted"], "attempted": e.get("id") == e.get("occurrenceId")}
            emit({**e, "view": "draft", "offset_unit": "utf16"})
            if e.get("zeroWidth"):
                continue
            key = e["kind"], e["key"]
            tracked.add(key)
            row = counts.setdefault(key, Counter())
            for field in _COUNTS[:-1]:
                row[field] += int(e.get(field, 0))
            sources.setdefault(key, set()).update(e.get("sources", []))
            if key[0] == "regex" and e["attempted"]:
                attempted_variants.setdefault(key, Counter())[e["text"]] += 1
        for kind, key, field, start, end, source in self.rules.scan(segments, self.discovery, self.minimum, tracked):
            label = kind, key
            row = counts.setdefault(label, Counter())
            row["final"] += 1
            matched = segments[field][start:end]
            if label not in tracked:
                row["allowed"] += 1
                row["attempted"] += 1
            if kind == "regex":
                variants.setdefault(label, Counter())[matched] += 1
            if source == "discovery":
                sources.setdefault(label, set()).add("discovery")
            emit(dict(kind=kind, key=key, view="published", text=matched, segment=field,
                      start=start, end=end, offset_unit="codepoint"))
        words = self.rules.words
        rows = []
        for label, counts_by_key in counts.items():
            kind, key = label
            stats = {k: counts_by_key[k] for k in _COUNTS}
            for field in ("attempted", "final"):
                stats[field + "_ppm"] = stats[field] * 1e6 / words if words else None
            attempted = stats["attempted"]
            stats["suppression_rate"] = stats["replaced"] / attempted if attempted else None
            stats["replacements_per_10k"] = stats["replaced"] * 10000 / words if words else None
            stats.update(kind=kind, key=key, ppm_limit=self.rules.limits.get(label),
                         sources=sorted(sources.get(label, ())), observed_draft=label in tracked)
            if kind == "regex":
                stats.update(variants=variants.get(label, {}), zero_width=self.rules.zero_width[key],
                             attempted_variants=attempted_variants.get(label, variants.get(label, {})))
            if kind == "ngram":
                n = len(key.split())
                windows = (self.rules.windows if "discovery" in stats["sources"]
                           else self.rules.normalized_windows)[n]
                stats.update(n=n, repeats=max(0, stats["final"] - 1), windows=windows,
                             window_ppm=stats["final"] * 1e6 / windows if windows else None)
            rows.append(stats)
        rows.sort(key=lambda r: (-r["attempted"], -r["final"], r["kind"], r["key"]))
        confidence_runs = 0
        if self.confidence:
            for event in _runs(self.tokens, self.confidence, text, self._visible_ranges(text)):
                emit(event)
                confidence_runs += 1
        return dict(words=words, rules=rows, confidence_runs=confidence_runs, events=emitted,
                    ngram_windows=self.rules.windows, normalized_ngram_windows=self.rules.normalized_windows)
