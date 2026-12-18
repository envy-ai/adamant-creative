"""Bounded request-local staging for continuation transcripts."""

import hashlib
import hmac
import json
import math
import re
import secrets
import sys
import threading
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass, field


MAX_SAFE_INTEGER = (1 << 53) - 1
DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
MIN_PLAIN_CACHE_CHARS = 1024
MAX_PLAIN_CACHE_BYTES = 8 * 1024 * 1024


class SessionMiss(ValueError):
    """The requested session cannot be used before dispatch."""

    def __init__(self, message="Adamant session unavailable"):
        super().__init__(message)


def _canonical(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, float)):
        if abs(value) <= MAX_SAFE_INTEGER and (isinstance(value, int) or value.is_integer()):
            return int(value)
        raise ValueError("session JSON numbers must be safe integers")
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        keys = sorted(value, key=lambda key: key.encode("utf-16-be", "surrogatepass"))
        return {key: _canonical(value[key]) for key in keys}
    raise ValueError("session values must be JSON values with string object keys")


def _compact(value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        # Normalize surrogate pairs and escape lone surrogates as JSON.stringify does.
        text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")
        return text.encode("utf-8", "backslashreplace")


def digest(value):
    """SHA-256 over compact JSON with recursively UTF-16-ordered object keys."""
    try:
        return hashlib.sha256(_compact(_canonical(value))).hexdigest()
    except RecursionError as exc:
        raise ValueError("session JSON nesting is too deep") from exc


def _check_messages(messages):
    if not isinstance(messages, list) or any(not isinstance(message, dict) for message in messages):
        raise ValueError("session messages must be an array of objects")


class _Transaction:
    def __init__(self, registry, session_id, body, messages_digest):
        self.messages = json.loads(body)
        self._registry = registry
        self._id = session_id
        self._body = body
        self._messages_digest = messages_digest
        self._input_count = len(self.messages)

    def commit(self, reply):
        return self._registry._commit(self, reply)

    def abort(self):
        self._registry._abort(self)

    def encode_plain(self, tokenizer_key, text, encode):
        if len(text) < MIN_PLAIN_CACHE_CHARS:
            return encode(text)
        return self._registry._encode_plain(self, tokenizer_key, text, encode)


@dataclass
class _Entry:
    owner: object
    model: object
    expires: float
    revision: int = 0
    input_body: bytes = b""
    reply_body: bytes = b""
    pending: _Transaction | None = None
    plain_key: object = None
    plain_cache: OrderedDict = field(default_factory=OrderedDict)
    plain_bytes: int = 0

    @property
    def size(self):
        return len(self.input_body) + len(self.reply_body)


class Registry:
    def __init__(self, max_bytes=64 * 1024 * 1024, max_sessions=128, ttl=900):
        if (type(max_bytes) is not int or max_bytes <= 0 or type(max_sessions) is not int
                or max_sessions <= 0 or type(ttl) not in (int, float) or not math.isfinite(ttl) or ttl <= 0):
            raise ValueError("session byte, count and lifetime limits must be positive")
        self._max_bytes = max_bytes
        self._max_sessions = max_sessions
        self._ttl = ttl
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def begin(self, owner, model, messages):
        _check_messages(messages)
        intended = digest(messages)
        body = _compact(messages)
        with self._lock:
            self._expire()
            if not self._reserve(len(body), 1):
                raise SessionMiss()
            session_id = secrets.token_urlsafe(32)
            while session_id in self._entries:
                session_id = secrets.token_urlsafe(32)
            transaction = _Transaction(self, session_id, body, intended)
            self._entries[session_id] = _Entry(owner, model, 0, pending=transaction)
            self._bytes += len(body)
            return transaction

    def resume(self, owner, model, spec, suffix):
        _check_messages(suffix)
        if not isinstance(spec, dict) or spec.get("op") != "continue":
            raise ValueError("adamant_session.op must be continue")
        session_id = spec.get("id")
        revision = spec.get("revision")
        base = spec.get("base")
        intended = spec.get("messages_digest")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("adamant_session.id must be a nonempty string")
        if type(revision) is not int or not 0 < revision <= MAX_SAFE_INTEGER:
            raise ValueError("adamant_session.revision must be a positive safe integer")
        if base not in ("input", "input_and_reply"):
            raise ValueError("adamant_session.base must be input or input_and_reply")
        if not isinstance(intended, str) or not DIGEST_PATTERN.fullmatch(intended):
            raise ValueError("adamant_session.messages_digest must be a SHA-256 hex digest")

        with self._lock:
            self._expire()
            entry = self._entries.get(session_id)
            if (entry is None or entry.owner != owner or entry.model != model or entry.revision != revision
                    or entry.pending is not None or (base == "input_and_reply" and not entry.reply_body)):
                raise SessionMiss()
            input_body = entry.input_body
            reply_body = entry.reply_body if base == "input_and_reply" else b""
        messages = json.loads(input_body)
        if reply_body:
            messages.append(json.loads(reply_body))
        messages.extend(suffix)
        if not hmac.compare_digest(digest(messages), intended):
            raise SessionMiss()
        body = _compact(messages)
        transaction = _Transaction(self, session_id, body, intended)
        with self._lock:
            self._expire()
            if (self._entries.get(session_id) is not entry or entry.revision != revision
                    or entry.pending is not None or not self._reserve(len(body), 0, session_id)):
                raise SessionMiss()
            entry.pending = transaction
            self._bytes += len(body)
            return transaction

    def release(self, owner, session_id):
        if not isinstance(session_id, str):
            raise ValueError("adamant_session.id must be a string")
        with self._lock:
            entry = self._entries.get(session_id)
            if entry is not None and entry.owner == owner:
                self._drop(session_id)

    def invalidate(self, model):
        with self._lock:
            for session_id, entry in tuple(self._entries.items()):
                if entry.model == model:
                    self._drop(session_id)

    def _commit(self, transaction, reply):
        try:
            if reply is not None and not isinstance(reply, dict):
                raise ValueError("session reply must be an object")
            reply_digest = digest(reply) if reply is not None else None
            reply_body = _compact(reply) if reply is not None else b""
        except ValueError:
            self._abort(transaction)
            return None
        with self._lock:
            self._expire()
            session_id = transaction._id
            entry = self._entries.get(session_id)
            if entry is None or entry.pending is not transaction:
                return None
            extra = len(reply_body) - entry.size
            if not self._reserve(extra, 0, session_id):
                self._discard_pending(session_id, entry)
                return None
            self._bytes += extra
            entry.input_body = transaction._body
            entry.reply_body = reply_body
            entry.revision += 1
            entry.pending = None
            transaction._body = None
            self._touch(session_id, entry)
            return {
                "id": session_id, "revision": entry.revision, "input_count": transaction._input_count,
                "messages_digest": transaction._messages_digest, "reply_digest": reply_digest,
            }

    def _abort(self, transaction):
        with self._lock:
            entry = self._entries.get(transaction._id)
            if entry is not None and entry.pending is transaction:
                self._discard_pending(transaction._id, entry)

    def _discard_pending(self, session_id, entry):
        if entry.revision == 0:
            self._drop(session_id)
            return
        self._bytes -= len(entry.pending._body)
        entry.pending._body = None
        entry.pending = None
        self._touch(session_id, entry)

    def _touch(self, session_id, entry):
        entry.expires = time.monotonic() + self._ttl
        self._entries.move_to_end(session_id)

    def _expire(self):
        now = time.monotonic()
        for session_id, entry in tuple(self._entries.items()):
            if entry.pending is None and entry.expires <= now:
                self._drop(session_id)

    def _encode_plain(self, transaction, tokenizer_key, text, encode):
        with self._lock:
            entry = self._entries.get(transaction._id)
            if entry is not None and entry.pending is transaction and entry.plain_key is tokenizer_key:
                packed = entry.plain_cache.get(text)
                if packed is not None:
                    entry.plain_cache.move_to_end(text)
                    return memoryview(packed).cast("I")
        ids = encode(text)
        if sys.getsizeof(text) + len(ids) * array("I").itemsize > MAX_PLAIN_CACHE_BYTES:
            return ids
        packed = array("I", ids).tobytes()
        size = sys.getsizeof(text) + sys.getsizeof(packed)
        with self._lock:
            entry = self._entries.get(transaction._id)
            if entry is None or entry.pending is not transaction:
                return ids
            if entry.plain_key is not tokenizer_key:
                self._clear_plain(entry)
                entry.plain_key = tokenizer_key
            if text in entry.plain_cache:
                return ids
            room = min(MAX_PLAIN_CACHE_BYTES, self._max_bytes - self._bytes + entry.plain_bytes)
            if size > room:
                return ids
            while entry.plain_bytes + size > room:
                self._evict_plain(entry)
            entry.plain_cache[text] = packed
            entry.plain_bytes += size
            self._bytes += size
        return ids

    def _evict_plain(self, entry):
        text, packed = entry.plain_cache.popitem(last=False)
        size = sys.getsizeof(text) + sys.getsizeof(packed)
        entry.plain_bytes -= size
        self._bytes -= size

    def _clear_plain(self, entry):
        self._bytes -= entry.plain_bytes
        entry.plain_cache.clear()
        entry.plain_bytes = 0
        entry.plain_key = None

    def _reserve(self, size, count, protected=None):
        # Optional token data yields before admitting a transcript or removing another session.
        if self._bytes + size > self._max_bytes:
            for entry in self._entries.values():
                while entry.plain_cache and self._bytes + size > self._max_bytes:
                    self._evict_plain(entry)
                if self._bytes + size <= self._max_bytes:
                    break
        total_bytes = self._bytes + size
        total_count = len(self._entries) + count
        victims = []
        for session_id, entry in self._entries.items():
            if total_bytes <= self._max_bytes and total_count <= self._max_sessions:
                break
            if session_id != protected and entry.pending is None:
                victims.append(session_id)
                total_bytes -= entry.size + entry.plain_bytes
                total_count -= 1
        if total_bytes > self._max_bytes or total_count > self._max_sessions:
            return False
        for session_id in victims:
            self._drop(session_id)
        return True

    def _drop(self, session_id):
        entry = self._entries.pop(session_id)
        self._bytes -= entry.size
        self._clear_plain(entry)
        if entry.pending is not None:
            self._bytes -= len(entry.pending._body)
            entry.pending._body = None
