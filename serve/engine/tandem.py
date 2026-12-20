"""Manual decoding on two exclusively held engine slots."""
from __future__ import annotations

import math
import queue
import time

from serve.engine.errors import ClientGone, EngineDied, EngineError


class TandemPair:
    def __init__(self, engine, cancel, request_err):
        self.engine = engine
        self.cancel = cancel
        self.request_err = request_err
        self.born = engine.gen
        self.positions: dict[int, int] = {}
        self.saved: dict[int, int] = {}
        self.opened = False

    def _alive(self):
        return self.engine.gen == self.born and self.engine.alive()

    def _check_cancel(self):
        if self.cancel.is_set():
            raise ClientGone

    def _request(self, command: str, expected: str) -> list[str]:
        # Each command is drained through its reply even if the client cancels.
        if not self._alive():
            raise EngineDied("the tandem engine stopped")
        self.engine._send(command)
        heard = time.monotonic()
        while True:
            if not self._alive():
                raise EngineDied("the tandem engine stopped")
            if self.engine.silence_s and time.monotonic() - heard > self.engine.silence_s:
                raise self.engine._silent(f"tandem {command.split()[0]} timed out")
            try:
                line = self.engine.lines.get(timeout=0.5)
            except queue.Empty:
                continue
            if line is None:
                raise EngineDied("the tandem engine stopped")
            fields = line.split()
            if not fields:
                continue
            kind = fields[0]
            if kind == expected:
                return fields[1:]
            if kind == "ERR":
                raise self.request_err(line[4:].strip())
            if expected == "BADM" and kind in ("PP", "PL", "PT", "RESUME", "REUSED", "DONE"):
                heard = time.monotonic()
                continue
            if kind in ("TREADY", "TPICK", "TPOS", "TENDED", "BADM", "T", "TL", "BT", "BTL",
                        "SCORE", "BSCORE", "BDONE", "YIELDED", "VRAM", "ENC", "DONE"):
                raise self.engine._silent(f"unexpected tandem reply {kind} to {command.split()[0]}")

    def _check_open(self, slot):
        if not self.opened:
            raise EngineError("the tandem session is closed")
        if slot not in (0, 1):
            raise ValueError("tandem slot must be 0 or 1")
        self._check_cancel()

    def _ints(self, fields: list[str], count: int) -> list[int]:
        if len(fields) != count or not all(field.isdecimal() for field in fields):
            raise EngineError("malformed tandem reply")
        return [int(field) for field in fields]

    def begin(self):
        self._check_cancel()
        fields = self._request("TBEGIN", "TREADY")
        self.opened = True
        self._ints(fields, 0)
        self._check_cancel()

    def admit(self, slot: int, ids, max_new: int, sampling: dict, steer: bool):
        self._check_open(slot)
        if slot in self.positions:
            raise ValueError("the tandem slot already has a prompt")
        tokens = list(ids)
        if not tokens or max_new < 1:
            raise ValueError("tandem admission requires a prompt and a positive token budget")
        keys = self.engine.sampling_keys({**(sampling or {}), "experimental_speed_projection": bool(steer)})
        command = f"BGEN {slot} {int(max_new)}{keys} " + ",".join(str(int(token)) for token in tokens)
        fields = self._request(command, "BADM")
        if self._ints(fields, 2) != [slot, 2]:
            raise EngineError("tandem admission must continue without a sampled token")
        self.positions[slot] = len(tokens) - 1
        self.saved.pop(slot, None)
        self._check_cancel()

    def step(self, slot: int, multiplier: float, keep: int, ids) -> int:
        self._check_open(slot)
        if slot not in self.positions:
            raise ValueError("the tandem slot has no prompt")
        tokens = list(ids)
        if not tokens or not isinstance(keep, int) or not 0 <= keep <= len(tokens):
            raise ValueError("invalid tandem step row count")
        if not math.isfinite(multiplier) or not 0 <= multiplier <= 1:
            raise ValueError("tandem multiplier must be in [0, 1]")
        command = f"TSTEP {slot} {float(multiplier)!r} {keep} " + " ".join(str(int(token)) for token in tokens)
        token, pos = self._ints(self._request(command, "TPICK"), 2)
        if pos != self.positions[slot] + keep:
            raise EngineError("tandem step returned an unexpected position")
        self.positions[slot] = pos
        self._check_cancel()
        return token

    def save(self, slot: int):
        self._check_open(slot)
        if slot not in self.positions:
            raise ValueError("the tandem slot has no prompt")
        pos, = self._ints(self._request(f"TSAVE {slot}", "TPOS"), 1)
        if pos != self.positions[slot]:
            raise EngineError("tandem save returned an unexpected position")
        self.saved[slot] = pos
        self._check_cancel()

    def restore(self, slot: int):
        self._check_open(slot)
        if slot not in self.saved:
            raise ValueError("the tandem slot has no saved position")
        pos, = self._ints(self._request(f"TRESTORE {slot}", "TPOS"), 1)
        if pos != self.saved[slot]:
            raise EngineError("tandem restore returned an unexpected position")
        self.positions[slot] = pos
        self._check_cancel()

    def verify(self, slot, prompt, scale):
        """Check retained slot state after temporary and explicitly rolled-back branches."""
        def digest():
            fields = self._request(f"TDIGEST {slot}", "TDIG")
            if len(fields) != 4 or self._ints(fields[:2], 2) != [slot, self.positions[slot]]:
                raise EngineError("invalid slot digest")
            return fields[2:]

        tokens = prompt[-16:]
        before = digest()
        self.save(slot)
        self.step(slot, scale, len(tokens), tokens)
        self.restore(slot)
        if before != digest():
            raise EngineError("writer rollback changed committed state")
        self.step(slot, scale, 0, tokens)
        if before != digest():
            raise EngineError("editor temporary input changed committed state")
        # Compare identical committed prefixes with and without a temporary suffix.
        self.step(slot, scale, 1, tokens[:1])
        clean = digest()
        self.restore(slot)
        self.step(slot, scale, 1, tokens)
        if clean != digest():
            raise EngineError("temporary suffix changed the retained prefix")
        self.restore(slot)
        return {"slot": slot, "position": self.positions[slot], "original": before, "retained": clean}

    def close(self):
        if not self.opened:
            return
        self.opened = False
        if not self._alive():
            return
        try:
            self._ints(self._request("TEND", "TENDED"), 0)
        except (ValueError, EngineDied) as error:
            if self._alive():
                raise self.engine._silent(f"tandem cleanup failed: {error}") from error
            raise
