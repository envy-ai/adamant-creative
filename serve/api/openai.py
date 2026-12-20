"""OpenAI chat completion chunks, and their non-streaming collection."""
from __future__ import annotations

import json
import time
import uuid

from serve.frontend import Event
from serve.service import Service
from serve.slop import SLOP_KEY


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, *, session=None):
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model
    options = req.get("stream_options")
    counts = req.get("stream") and isinstance(options, dict) and options.get("adamant_token_counts") is True
    completion_tokens = None

    scored = req.get("logprobs") is True
    report = req.get(SLOP_KEY)
    internal_scores = bool(report and report.confidence)
    if internal_scores:
        req = {**req, "logprobs": True}
        if report.raw:
            from serve.api.logprobs import SLOP_RAW_KEY
            req[SLOP_RAW_KEY] = True

    def chunk(delta, finish=None, scores=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        if scores is not None:
            choice["logprobs"] = scores
        result = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                  "choices": [choice]}
        if counts and delta and completion_tokens is not None:
            result["adamant_completion_tokens"] = completion_tokens
        return result

    yield chunk({"role": "assistant", "content": ""})
    reply = [] if session is not None else None
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, scored=scored or internal_scores):
        if kind == "ping":
            yield x if req.get("stream") else None
        elif kind == "progress":
            yield {**chunk({}), "adamant_progress": x}
        elif kind == "event":
            ev: Event = x
            completion_tokens = ev.completion_tokens
            if ev.kind == "reasoning" and ev.text:
                yield chunk({"reasoning_content": ev.text})
            elif ev.kind == "content" and ev.text:
                if reply is not None:
                    reply.append(ev.text)
                record = ev.logprob
                if report:
                    report.content(ev.text, record)
                    if record and ("raw_logit" in record or "guard_forced" in record):
                        record = {k: v for k, v in record.items() if k not in ("raw_logit", "guard_forced")}
                scores = ({"content": [record]} if scored and record is not None
                          and (record["id"] is not None or not req.get("stream")) else None)
                yield chunk({"content": ev.text}, scores=scores)
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            # a call whose final tool_call never came was cut off: not "tool_calls"
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            scores = {"content": [], "terminal": x["terminal_logprobs"]} if scored else None
            last = chunk({}, finish, scores)
            last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": x["completion_tokens"],
                             "total_tokens": len(ids) + x["completion_tokens"],
                             # prompt tokens served from the conversation cache
                             "prompt_tokens_details": {"cached_tokens": min(x.get("reused") or 0, len(ids))}}
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            if report and x["finish"] != "cancel" and not cancel.is_set():
                last["slop_log"] = report.finish(finish, last["usage"])
            if session is not None and x["finish"] in ("stop", "length") and not cancel.is_set():
                # Only a plain visible reply can be omitted from a later request.
                assistant = {"role": "assistant", "content": "".join(reply)} if reply and not calls else None
                metadata = session.commit(assistant)
                if metadata is not None:
                    last["adamant_session"] = metadata
            yield last


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last = [], [], {}, None
    records, terminal = [], None
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        choice = c["choices"][0]
        d = choice["delta"]
        if scores := choice.get("logprobs"):
            records.extend(scores["content"])
            if "terminal" in scores:
                terminal = scores["terminal"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    if last["choices"][0]["finish_reason"] != "tool_calls":
        calls = [c for c in calls if _is_json(c["function"]["arguments"])]   # a call the output ended inside
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if records or terminal is not None:
        out["choices"][0]["logprobs"] = {"content": records, "terminal": terminal}
    if "adamant_session" in last:
        out["adamant_session"] = last["adamant_session"]
    if "slop_log" in last:
        out["slop_log"] = last["slop_log"]
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out
