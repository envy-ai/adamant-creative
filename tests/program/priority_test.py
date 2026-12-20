"""Opt-in real-engine priority parity and latency check. Requires an idle GPU."""
import argparse
import json
import queue
import subprocess
import threading
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--power-w", required=True, type=int)
    ap.add_argument("--tokens", type=int, default=60589)
    ap.add_argument("--seed", type=int, default=428)
    ap.add_argument("options", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    if args.tokens < 2048 or args.power_w <= 0 or args.options[:1] != ["--"]:
        ap.error("supply at least 2048 tokens, a positive power limit and engine flags after --")
    command = [args.engine, "--serve", *args.options[1:]]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    lines = queue.Queue()

    def pump():
        for line in proc.stdout:
            if line.strip():
                lines.put(line.split())
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()

    def send(cmd):
        print(cmd, file=proc.stdin, flush=True)

    def read():
        row = lines.get(timeout=300)
        if not row or row[0] == "ERR":
            raise RuntimeError(f"unexpected native reply {row}")
        return row

    # Two divergent turns with only the pinned scene in common.
    prefix = ",".join(str(100 + i % 73) for i in range(args.tokens // 2))
    pin = args.tokens // 2

    def foreground(turn):
        first = None
        send(f"GEN 1 temperature=0 pin={pin} {prefix},{2000+turn},100,101")
        while True:
            row = read()
            if row[0] == "T":
                first = time.monotonic()
            if row[0] == "DONE":
                if first is None:
                    raise AssertionError("foreground ended before a visible token")
                if turn and int(row[8]) < pin:
                    raise AssertionError(f"lost pin on turn {turn}, reused {row[8]}")
                return first

    prompt = [500 + i % 127 for i in range(args.tokens)]
    sample = f"seed={args.seed} temperature=0.7 top_k=32 penalty_last_n=64 penalty_repeat=1.05 relax=0"
    delays = []
    donor_boundaries = set()
    cold_background_positions = []

    def background(ticket, ids, *, interrupt=False, shared=0, count=128):
        send(f"BACKGROUND {ticket}\nGEN {count} {sample} " + ",".join(map(str, ids)))
        nonlocal donor_boundaries, cold_background_positions
        reused = None
        boundaries = set()
        positions = []
        out = []
        started = time.monotonic()
        last = pauses = replay = 0
        waiting = False
        first_park_pp = None
        while True:
            row = read()
            if row[0] == "RESUME":
                reused = last = int(row[1])
            if row[0] == "PP":
                pos = int(row[1])
                positions.append(pos)
                replay += max(last - pos, 0)
                end = len(ids) - 1
                if pos < end and end >= 1024 and (pos - last >= (end + 7) // 8 or
                        any(last < end * f // 64 <= pos for f in (32, 48, 56, 58, 60, 61, 62, 63))):
                    boundaries.add(pos)
                last = pos
            if row[0] == "T":
                out.append(int(row[1]))
            if row[0] == "PARKED":
                if not waiting:
                    raise AssertionError("unsolicited switch")
                if pauses == 0:
                    first_park_pp = len(positions)
                delays.append(1000 * (foreground(pauses + 2) - submitted))
                pauses += 1
                waiting = False
                send("CONTINUE")
            if row[0] == "DONE":
                if (int(row[1]) != len(out) or int(row[8]) != reused or int(row[14]) != len(ids) - reused
                        or replay or (interrupt and pauses != 3)):
                    raise AssertionError((row, len(out), replay, pauses))
                if not 0 <= reused <= shared:
                    raise AssertionError(f"shared {shared}, reused {reused}")
                if shared and shared != len(ids) - 1:
                    expected = max((pos for pos in donor_boundaries if pos <= shared), default=0)
                    if reused != expected:
                        raise AssertionError(f"expected checkpoint {expected}, got {reused}: {donor_boundaries}")
                donor_boundaries = set(sorted({pos for pos in donor_boundaries if pos <= reused} | boundaries)[-8:])
                donor_boundaries.add(len(ids) - 1)
                if ticket == 1:
                    cold_background_positions = positions
                if ticket == 3:
                    if positions != cold_background_positions:
                        raise AssertionError(f"interrupted chunks differ: {positions} vs {cold_background_positions}")
                    if len(positions) >= 3 and not 0 < first_park_pp < len(positions):
                        raise AssertionError(f"first pause was outside intermediate prefill: {first_park_pp}, {positions}")
                if shared == len(ids) - 1 and reused != shared:
                    raise AssertionError("identical prompt did not hit the last prompt row")
                print(json.dumps(dict(power_w=args.power_w, pauses=pauses, tokens=len(out),
                                      ticket=ticket, shared=shared, reused=reused, fresh=int(row[14]),
                                      wall_s=time.monotonic()-started, prompt_ms=float(row[3]),
                                      decode_ms=float(row[4]), prompt_progress_regression=replay)))
                return out
            if interrupt and not waiting and ((pauses == 0 and row[0] in ("PL", "PP")) or
                                               (pauses in (1, 2) and len(out) >= pauses * 16)):
                submitted = time.monotonic()
                send(f"INTERRUPT {ticket}")
                waiting = True

    try:
        caps = set()
        while True:
            row = read()
            if row[0] == "INFO":
                caps.update(row[1:])
            if row[0] == "READY":
                break
        if not {"priority=1", "prefix_pin=1"} <= caps:
            raise RuntimeError("single-session priority and prefix pinning required")
        # Compare cold, unpinned requests with identical IDs and no turn cuts.
        send(f"GEN 1 {sample} " + ",".join(map(str, prompt)))
        foreground_positions = []
        while True:
            row = read()
            if row[0] == "PP":
                foreground_positions.append(int(row[1]))
            if row[0] == "DONE":
                foreground_prefill_ms = float(row[3])
                if int(row[8]) != 0:
                    raise AssertionError("ordinary comparison was not cold")
                break
        # Replace the ordinary image before exercising foreground pinning.
        foreground(0)
        reference = background(1, prompt)
        if not foreground_positions or foreground_positions != cold_background_positions:
            raise AssertionError(f"prefill chunks differ: foreground={foreground_positions}, "
                                 f"background={cold_background_positions}")
        print(json.dumps(dict(power_w=args.power_w, foreground_pp=foreground_positions, background_pp=cold_background_positions,
                              foreground_prefill_ms=foreground_prefill_ms)))
        # An unrelated turn evicts the single donor for the cold preemption comparison.
        background(2, [700]*256, count=1)
        start = time.monotonic()
        control = 1000 * (foreground(1) - start)
        actual = background(3, prompt, interrupt=True)
        foreground(5)
        background(4, prompt, shared=len(prompt)-1, count=72)
        for turn, percent in enumerate((90, 96), 6):
            foreground(turn)
            shared = len(prompt)*percent//100
            prompt[shared:] = [700 + turn]*(len(prompt)-shared)
            background(turn, prompt, shared=shared, count=72)
        foreground(8)
        # Abandon a warm decode while the scene is active. Its staged prompt must be gone.
        send(f"BACKGROUND 9\nGEN 128 {sample} " + ",".join(map(str, prompt)))
        seen = 0
        parked = False
        while True:
            row = read()
            if row[0] == "T":
                seen += 1
                if seen == 1:
                    send("INTERRUPT 9")
            if row[0] == "PARKED":
                parked = True
                foreground(9)
                send("ABANDON")
            if row[0] == "DONE":
                if (not parked or row[5] != "cancel" or int(row[1]) != seen or
                        int(row[8]) != len(prompt)-1 or int(row[14]) != 1):
                    raise AssertionError(f"warm cancellation failed {row}")
                break
        foreground(10)
        background(10, prompt, count=1)
        print(json.dumps(dict(power_w=args.power_w, control_ttft_ms=control, priority_ttft_ms=delays,
                              added_ms=[d-control for d in delays], identical=reference == actual)))
        if reference != actual:
            raise AssertionError("sampled token IDs diverged")
        send("QUIT")
        if proc.wait(timeout=60):
            raise RuntimeError("engine failed at shutdown")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()


if __name__ == "__main__":
    main()
