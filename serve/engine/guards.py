"""Request-local generation policy. Only the server operator selects the worker."""
from bisect import bisect_left
import json
import queue
import subprocess
import threading

from serve.api.logprobs import VisibleLogprobs
from serve.engine.errors import EngineError
from serve.util.text import ByteTokenizer

GUARD_KEY = object()
GUARD_PROGRESS = object()


def available(service):
    return bool(getattr(service, "guard_worker", None)
                and getattr(service.engine, "info", {}).get("generation_guards") == 1
                and not getattr(service.engine, "batch", 0))


def creative_available(service):
    return available(service) and service.engine.info.get("guard_token_prefix") == 1


def _prefix_index(records):
    """Index token bytes once per loaded tokenizer. Control tokens cannot begin prose."""
    tok = records.tokenizer
    if not hasattr(tok, "_guard_prefix_index"):
        size = 256 if isinstance(tok, ByteTokenizer) else len(tok.tokens)
        special = set(getattr(tok, "special_tokens", {}).values())
        tok._guard_prefix_index = sorted((records.token_bytes(i), i) for i in range(size) if i not in special)
    return tok._guard_prefix_index


class GuardSession:
    def __init__(self, path, tokenizer, guards, stop_ids, max_tokens, thinking, *, report=None, banned_ids=()):
        self.report = report
        self.path = path
        self.records = VisibleLogprobs(tokenizer)
        self.guards = guards
        self.creative = "creative_decoding" in guards
        if self.creative:
            self.excluded_ids = set(stop_ids).union(banned_ids)
        self.stop_ids = stop_ids
        self.maximum = max_tokens
        self.thinking = thinking
        self.journal = []
        self.released = 0
        self.limit = None
        self.done = False
        self.replies = queue.Queue()

    def __enter__(self):
        self.proc = subprocess.Popen(["node", "--max-old-space-size=512", self.path],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)

        def read():
            try:
                for line in self.proc.stdout:
                    self.replies.put(line)
            finally:
                self.replies.put(None)

        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()
        try:
            init = self.ask(op="init", guards=self.guards, prefill=self.guards.get("prefill", ""),
                            max_tokens=self.maximum, startsInThinking=self.thinking,
                            stop_token_ids=sorted(self.stop_ids), **({"token_prefix": 1} if self.creative else {}),
                            **({"slopLog": True} if self.report else {}))
            if self.report and init.get("slopLog") is not True:
                raise ValueError("slop_log requires an updated generation guard worker")
            if self.creative:
                prefixes = init.get("prefixes")
                if (init.get("creative_decoding") != 1 or init.get("token_prefix") != 1
                        or not isinstance(prefixes, list) or not prefixes
                        or any(not isinstance(p, str) or not p for p in prefixes)):
                    raise ValueError("creative_decoding requires a worker with token prefix masking")
                self.index = _prefix_index(self.records)
                excluded = [p for p in prefixes if next(self._candidates(p), None) is None]
                if excluded:
                    self.ask(op="prefixes", excluded=excluded)
                self.prefixes = set(prefixes).difference(excluded)
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.reader.join()
        self.proc.stdout.close()
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass

    def __exit__(self, *_):
        self.close()

    def ask(self, **command):
        data = json.dumps(command, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("generation_guards exceeds 16 MiB")
        try:
            self.proc.stdin.write(data + b"\n")
            self.proc.stdin.flush()
            line = self.replies.get(timeout=10)
        except queue.Empty:
            raise EngineError("generation guard worker timed out") from None
        except OSError as exc:
            raise EngineError("generation guard worker pipe failed") from exc
        if not line:
            raise EngineError("generation guard worker exited without a reply")
        result = json.loads(line)
        if result.get("ok") is not True:
            raise ValueError("generation_guards: " + str(result.get("error", "invalid worker response")))
        return result

    def replacement(self, change):
        text = change["text"]
        if "ids" in change:
            alt = change["alternative"]
            samples = [{"id": alt["id"], "logprob": alt["logprob"],
                        "top": [(a["id"], a["logprob"]) for a in alt.get("top_logprobs", [])]}]
            if self.report:
                samples[0]["guard_forced"] = True
            if change["ids"] != [alt["id"]]:
                raise EngineError("guard alternative ID mismatch")
        else:
            samples = [{"id": i, "logprob": None, "top": []}
                       for i in self.records.tokenizer.encode(text, parse_special=False)]
        if (any(s["id"] in self.stop_ids for s in samples)
                or b"".join(self.records.token_bytes(s["id"]) for s in samples) != text.encode()):
            raise EngineError("invalid generation guard replacement bytes")
        return samples

    def _candidates(self, prefix):
        key = prefix.encode()
        for pos in range(bisect_left(self.index, (key,)), len(self.index)):
            raw, token = self.index[pos]
            if not raw.startswith(key):
                break
            if token not in self.excluded_ids:
                yield token

    def _decide_stem(self, result, remaining):
        """Reserve a masked draw after replaying only the fragment through the match."""
        stem = result["stem"]
        if (not self.creative or not isinstance(stem, dict) or stem.keys() != {"keep", "text", "prefix"}
                or type(stem["keep"]) is not int or not self.released <= stem["keep"] <= len(self.journal)
                or not isinstance(stem["text"], str)
                or bool(stem["text"]) != (stem["keep"] < len(self.journal))
                or not isinstance(stem["prefix"], str) or stem["prefix"] not in self.prefixes
                or result.get("done") or result.get("correction")):
            raise EngineError("invalid creative_decoding proposal")
        change = {"keep": stem["keep"], "text": stem["text"]}
        samples = self.replacement(change) if change["text"] else []
        accept = remaining >= (2 if samples else 1) and stem["keep"] + len(samples) < self.limit
        decision = self.ask(op="stem", accept=accept, remainingTokens=remaining)
        if ("stem" in decision or decision.get("done")
                or decision.get("correction") != (change if accept else None)):
            raise EngineError("creative_decoding decision disagrees with proposal")
        mask = sorted(self._candidates(stem["prefix"])) if accept else None
        return decision, samples if accept else None, mask

    def step(self, sample, remaining, eos):
        if self.limit is None:
            self.limit = remaining + 1
        actions = 0
        if self.done or remaining < 0:
            raise EngineError("generation guard exceeded its token budget")
        eos = eos or sample["id"] in self.stop_ids
        if eos:
            result = self.ask(op="terminal", terminal=self.records.terminal(sample, self.stop_ids),
                              finishReason="stop", remainingTokens=remaining)
        else:
            self.journal.append(sample)
            result = self.ask(op="token", sample=self.records._sample_record(sample), remainingTokens=remaining)
        start = self.released
        rewind = None
        reply = "GKEEP"
        prepared = None
        mask = None
        while True:
            release = result["release"]
            if type(release) is not int or not self.released <= release <= len(self.journal):
                raise EngineError("invalid generation guard release boundary")
            self.released = release
            if "stem" in result:
                if eos or rewind is not None or mask is not None:
                    raise EngineError("unexpected creative_decoding proposal")
                result, prepared, mask = self._decide_stem(result, remaining)
                continue
            change = result.get("correction")
            if change:
                keep = change["keep"]
                if type(keep) is not int or not release <= keep <= len(self.journal):
                    raise EngineError("invalid generation guard rewind")
                if prepared is None:
                    # A higher-priority correction supersedes the proposed next draw.
                    mask = None
                elif not prepared:
                    # A token-aligned trigger only needs a mask. No rollback or forced step.
                    prepared = None
                    result = self.ask(op="replace", samples=[], remainingTokens=remaining)
                    continue
                samples = prepared if prepared is not None else self.replacement(change)
                prepared = None
                if keep + len(samples) > self.limit:
                    raise EngineError("generation guard replacement exceeds the output limit")
                self.journal[keep:] = samples
                rewind = keep if rewind is None else min(keep, rewind)
                if not result.get("done"):
                    if not samples or not remaining:
                        raise EngineError("generation guard replacement exceeds remaining tokens")
                    # A forced prefix is one action, even when it spans several IDs.
                    actions += 1
                    remaining = min(remaining - 1, self.limit - len(self.journal))
                    result = self.ask(op="replace", samples=[self.records._sample_record(s) for s in samples],
                                      remainingTokens=remaining)
                    continue
            if result.get("done"):
                if self.report:
                    self.report.guard_result(result)
                self.done = True
                self.released = len(self.journal)
                reply = "GEND" if eos or change or remaining else "GLENGTH"
                break
            if not remaining:
                result = self.ask(op="terminal", terminal={"reason": "token_limit"},
                                  finishReason="length", remainingTokens=0)
                if not result.get("done") and not result.get("correction"):
                    raise EngineError("generation guard did not finalize the draft")
                continue
            if rewind is not None:
                branch = self.journal[rewind:]
                reply = f"GCHANGE {rewind} {start} {actions} " + " ".join(str(s["id"]) for s in branch)
            elif eos:
                raise EngineError("generation guard did not handle EOS")
            break
        if mask is not None and not self.done:
            reply = f"GMASK {len(mask)} " + " ".join(map(str, mask)) + " " + reply
        approved = self.journal[start:self.released]
        if eos and rewind is None:
            approved.append(sample)
        return reply, approved
