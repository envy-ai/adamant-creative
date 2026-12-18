"""Paired writer and pattern editor for non-streaming text completions."""
from dataclasses import dataclass
import re
import time
import uuid

from serve.config import checked_sampling
from serve.engine.errors import ClientGone
from serve.frontend import openai_to_messages


_POLICY = """You are a repetition detector at a writer's cursor. The user wants their requested structure intact.
Examine the recent answer for repeated wording, sentence openings, grammatical frames and ideas.
A different noun in the same repeated sentence frame still counts. Intervene as soon as a proposed
token starts another occurrence. A repeated opener is already evidence. Do not wait for a full sentence.
Never edit required or intentional patterns, list numbers, tags, stylistic refrains or requested wording.
Only break an unrequested pattern. Leave everything else exactly alone. Preserve leading spaces.
When a token joins markup to an opener like >A, keep the > and change the opener, e.g. >The.
"""
_TOKEN = """Reply with the single character ✓ to accept the proposed token. To veto, reply directly with
the first replacement token, including any leading space it needs. Approve word fragments. No quotes, labels or explanations.
Examples of the exact response after the Decision label:
After three unrequested sentences starting with He, given Draft: He
Decision: His
After three identical phrases ending with thin, given Draft: thin
Decision: thick
After several entries opening with A, given Draft:>A
Decision:>The
For ordinary text or a required pattern, given Draft: He
Decision:✓"""
_CHUNK = """The proposed tokens are indexed from 1. Bracketed indices are labels, not part of the draft.
Reply with the single character ✓ to accept the whole draft. To veto, reply with the index of the
earliest token to change immediately followed by its replacement token, preserving any needed leading
space. For example, 3 sailor changes token 3 to " sailor". No punctuation, quotes or explanations.
After three unrequested sentences starting with He, given Draft:[1] He[2] was respond with 1 His
After three identical phrases ending with thin, given Draft:[1] thin respond with 1 thick
When the user wants the same opener, or for ordinary new text, respond with ✓
If the draft is [1] trees[2].[3] He[4] says and the previous sentences all started with He, respond with 3 His
If the draft is [1] <[2]entry[3]>A[4] man and the previous entries all started with A, respond with 3>The
"""
_ALLOWED = {"model", "messages", "max_tokens", "max_completion_tokens", "stream", "temperature",
            "top_p", "top_k", "min_p", "seed", "chat_template_kwargs", "tandem"}
_OPTIONS = {"mode", "writer_curve", "editor_curve", "trace", "verify_state"}
_CLOSE = b"</concept>"


def _options(req):
    if set(req) - _ALLOWED or req.get("stream"):
        raise ValueError("tandem requires a collected text request without additional interventions")
    opts = req.get("tandem")
    if not isinstance(opts, dict) or set(opts) - _OPTIONS:
        raise ValueError("expected tandem with mode, writer_curve, editor_curve and trace")
    mode = opts.get("mode")
    if mode not in ("off", "token", "lookahead"):
        raise ValueError("tandem.mode must be off, token or lookahead")
    if any(type(opts[k]) is not bool for k in opts if k != "mode"):
        raise ValueError("tandem switches require booleans")
    if mode == "off" and opts.get("editor_curve"):
        raise ValueError("editor_curve requires editing")
    limit = req.get("max_completion_tokens", req.get("max_tokens", 512))
    if type(limit) is not int or limit < 1:
        raise ValueError("tandem needs a positive token limit")
    if req.get("chat_template_kwargs", {}) not in ({}, {"enable_thinking": False}):
        raise ValueError("tandem only supports non-thinking prompts")
    checked_sampling(req)
    messages, _, kw = openai_to_messages(req)
    if not messages or any(m["role"] not in ("system", "user", "assistant")
                           or not isinstance(m["content"], str) or len(m) != 2 for m in messages):
        raise ValueError("tandem expects text messages")
    kw["enable_thinking"] = False
    return opts, messages, kw, limit


def _one(tok, text):
    ids = tok.encode(text)
    if len(ids) != 1 or tok.token_bytes(ids[0]) != text.encode():
        raise ValueError(f"tandem requires a single token for {text!r}")
    return ids[0]


def _curve(item):
    return (max(0, 60 - item) / 59) ** 5


@dataclass
class Verdict:
    kind: str
    reply: list
    index: int = 0
    token: int | None = None


class Editor:
    def __init__(self, svc, messages, kw, chunk, curve):
        self.tok, self.chunk, self.curve = svc.tok, chunk, curve
        self.approve = {_one(self.tok, "✓")}
        if len(self.tok.encode(" ✓")) == 1:
            self.approve.add(_one(self.tok, " ✓"))
        self.indices = {_one(self.tok, str(i)): i - 1 for i in range(1, 9)} if chunk else {}
        self.labels = [self.tok.encode(f"[{i}]") for i in range(1, 9)] if chunk else []
        self.marker = self.tok.encode("\nDraft:")
        self.special = set(self.tok.special_tokens.values()) | svc.engine.eos_ids()
        policy = _POLICY + (_CHUNK if chunk else _TOKEN)
        original = "\n".join(m["role"] + "\n" + m["content"] for m in messages)
        query = [{"role": "system", "content": policy},
                 {"role": "user", "content": f"Original request\n{original}\n\nCommitted answer\n"}]
        full = svc.encode_prompt(query, None, kw)
        end = self.tok.special_tokens.get("<|im_end|>")
        if end not in full:
            raise ValueError("tandem needs a ChatML prompt boundary")
        at = len(full) - 1 - full[::-1].index(end)
        self.prompt, self.tail = full[:at], full[at:]
        if not chunk:
            self.tail += self.tok.encode("Decision:")
        self.padding = len(self.marker) + len(self.tail) + sum(map(len, self.labels)) + 1
        self.pending = self.prompt[-1:]
        self.prior = 1.0 if curve else 0.0
        self.temporary = self.replayed = 0
        self.literals = [s.encode() for s in re.findall(r'["“]([^"”\n]{2,100})["”]', original)]

    def review(self, pair, draft, item, prefix):
        scale = _curve(item) if self.curve else 0.0
        # Only the last pending token predicts the new item.
        if scale != self.prior and len(self.pending) > 1:
            pair.step(1, self.prior, len(self.pending) - 1, self.pending[:-1])
            self.pending = self.pending[-1:]
        self.prior = scale
        proposal = list(self.marker)
        for i, token in enumerate(draft):
            if self.chunk:
                proposal.extend(self.labels[i])
            proposal.append(token)
        proposal.extend(self.tail)
        reply = [pair.step(1, scale, len(self.pending), self.pending + proposal)]
        self.temporary += len(proposal)
        if reply[0] in self.approve:
            return Verdict("approvals", reply)
        index = 0
        if self.chunk:
            index = self.indices.get(reply[0], -1)
            if not 0 <= index < len(draft):
                return Verdict("invalids", reply)
            # The first verdict was read without retaining the proposal.
            reply.append(pair.step(1, scale, 0, proposal + reply))
            self.temporary += len(proposal) + 1
            self.replayed += len(proposal)
        token = reply[-1]
        if token in self.special or token in self.approve or token == draft[index]:
            return Verdict("invalids", reply, index)
        before = bytes(prefix[-256:]) + b"".join(self.tok.token_bytes(t) for t in draft[:index])
        old, new = self.tok.token_bytes(draft[index]), self.tok.token_bytes(token)
        if (not new.strip() or any(c < 32 for c in new) or not _valid_utf8(old, new)
                or any(mark in new for mark in ("✓".encode(), "✔".encode(), "✅".encode()))
                or old[:1].isspace() != new[:1].isspace()):
            return Verdict("invalids", reply, index)
        if _protected(before, old, new, self.literals):
            return Verdict("protected", reply, index)
        return Verdict("overrides", reply, index, token)


def _valid_utf8(old, new):
    try:
        old.decode()
        new.decode()
        return True
    except UnicodeDecodeError:
        return False


def _protected(before, old, new, literals):
    # A word can share its token with the end of an opening tag.
    if (old.startswith(b">") and new.startswith(b">") and len(old) > 1
            and re.search(rb"<[A-Za-z][^<>]*$", before)):
        before, old, new = before + b">", old[1:], new[1:]
    if re.search(rb"[<>\r\n]", old + new) or before.rfind(b"<") > before.rfind(b">"):
        return True
    line = re.sub(rb"^\s*(?:<[^<>]+>\s*)+", b"", before.rsplit(b"\n", 1)[-1])
    if re.fullmatch(rb"\s*(?:\d+[.)]?)?", line) and (
            re.match(rb"\s*[\d.)#*-]", old) or re.match(rb"\s*[\d.)#*-]", new)):
        return True
    for phrase in literals:
        if any(before.endswith(phrase[:i]) and (piece.startswith(phrase[i:]) or phrase[i:].startswith(piece))
               for i in range(len(phrase)) for piece in (old, old.lstrip()) if piece):
            return True
    return False


def generate(svc, req, cancel):
    started = time.monotonic()
    opts, messages, kw, limit = _options(req)
    engine, tok = svc.engine, svc.tok
    if engine.info.get("tandem") != 1 or engine.batch != 2:
        raise ValueError("tandem needs a two-slot tandem engine")
    prompt = svc.encode_prompt(messages, None, kw)
    mode = opts["mode"]
    width = 8 if mode == "lookahead" else 1
    writer_curve = opts.get("writer_curve", False)
    editor = None if mode == "off" else Editor(svc, messages, kw, width > 1, opts.get("editor_curve", False))
    reserve = max(limit + 8, 16 if opts.get("verify_state") else 0)
    if not prompt or len(prompt) + reserve > engine.max_context or (
            editor and len(editor.prompt) + max(limit + editor.padding, reserve) > engine.max_context):
        raise ValueError("tandem prompts and temporary draft must fit each slot")
    sampling = {k: v for k, v in {**getattr(svc, "sampling_defaults", {}), **req}.items()
                if k in ("temperature", "top_k", "top_p", "min_p", "seed") and v is not None}
    stop = engine.eos_ids()
    stats = dict(mode=mode, writer_curve=writer_curve, editor_curve=bool(editor and editor.curve),
                 decisions=0, approvals=0, overrides=0, invalids=0, protected=0, rollbacks=0,
                 discarded_tokens=0, writer_replay_tokens=0, proposed_tokens=0,
                 editor_prompt_tokens=len(editor.prompt) if editor else 0)
    trace = [] if opts.get("trace") else None
    out, data = [], bytearray()
    item, pending, finish = 1, prompt[-1], "length"
    if cancel.is_set():
        raise ClientGone
    with engine.tandem(cancel) as pair:
        pair.admit(0, prompt, limit, sampling, writer_curve)
        if editor:
            pair.admit(1, editor.prompt, limit, {"temperature": 0}, editor.curve)
        if opts.get("verify_state"):
            stats["state_checks"] = [pair.verify(0, prompt, float(writer_curve))]
            if editor:
                stats["state_checks"].append(pair.verify(1, editor.prompt, float(editor.curve)))
        stats["ready_seconds"] = time.monotonic() - started
        while len(out) < limit:
            if cancel.is_set():
                raise ClientGone
            scale = _curve(item) if writer_curve else 0.0
            draft, chunk = [], bytearray()
            if width > 1:
                pair.save(0)
            eos = False
            for _ in range(min(width, limit - len(out))):
                proposed = pair.step(0, scale, 1, [draft[-1] if draft else pending])
                if proposed in stop:
                    eos = True
                    break
                draft.append(proposed)
                chunk.extend(tok.token_bytes(proposed))
                if _CLOSE in data[-(len(_CLOSE) - 1):] + chunk:
                    break
            if not draft:
                finish = "stop"
                break
            stats["proposed_tokens"] += len(draft)
            accepted = draft
            if editor:
                verdict = editor.review(pair, draft, item, data)
                stats["decisions"] += 1
                stats[verdict.kind] += 1
                if verdict.token is not None:
                    accepted = draft[:verdict.index] + [verdict.token]
                    stats["discarded_tokens"] += len(draft) - len(accepted)
                    if len(accepted) < len(draft) or eos:
                        pair.restore(0)
                        replay = [pending] + draft[:verdict.index]
                        pair.step(0, scale, len(replay), replay)
                        stats["writer_replay_tokens"] += len(replay)
                        stats["rollbacks"] += 1
                    eos = False
                editor.pending = accepted
                if trace is not None:
                    trace.append(dict(at=len(out), item=item, draft=draft, reply=verdict.reply,
                                      decision=verdict.kind, index=verdict.index, committed=accepted,
                                      writer_scale=scale, editor_scale=editor.prior))
            pending = accepted[-1]
            out.extend(accepted)
            part = b"".join(tok.token_bytes(t) for t in accepted)
            item += (data[-(len(_CLOSE) - 1):] + part).count(_CLOSE)
            data.extend(part)
            if eos:
                finish = "stop"
                break
    elapsed = time.monotonic() - started
    stats.update(committed_tokens=len(out), completed_concepts=item - 1, seconds=elapsed,
                 editor_temporary_tokens=editor.temporary if editor else 0,
                 editor_replayed_tokens=editor.replayed if editor else 0)
    if trace is not None:
        stats.update(trace=trace, token_ids=out, prompt_ids=prompt,
                     editor_prompt_ids=editor.prompt if editor else [])
    return {"id": "chatcmpl-" + uuid.uuid4().hex, "model": svc.model, "object": "chat.completion",
            "created": int(time.time()), "tandem": stats,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": tok.decode(out)},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(out),
                      "total_tokens": len(prompt) + len(out)}}
