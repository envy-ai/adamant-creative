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
    ap.add_argument("--tokens", type=int, default=8192)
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

    prompt = ",".join(str(500 + i % 127) for i in range(args.tokens))
    sample = f"seed={args.seed} temperature=0.7 top_k=32 penalty_last_n=64 penalty_repeat=1.05 relax=0"
    delays = []

    def background(ticket, interrupt):
        send(f"BACKGROUND {ticket}\nGEN 128 {sample} {prompt}")
        out = []
        started = time.monotonic()
        last = pauses = replay = 0
        waiting = False
        while True:
            row = read()
            if row[0] == "PP":
                pos = int(row[1])
                replay += max(last - pos, 0)
                last = pos
            if row[0] == "T":
                out.append(int(row[1]))
            if row[0] == "PARKED":
                if not waiting:
                    raise AssertionError("unsolicited switch")
                delays.append(1000 * (foreground(pauses + 2) - submitted))
                pauses += 1
                waiting = False
                send("CONTINUE")
            if row[0] == "DONE":
                if int(row[1]) != len(out) or int(row[14]) != args.tokens or replay or (interrupt and pauses != 3):
                    raise AssertionError((row, len(out), replay, pauses))
                print(json.dumps(dict(power_w=args.power_w, pauses=pauses, tokens=len(out),
                                      wall_s=time.monotonic()-started, prompt_ms=float(row[3]),
                                      decode_ms=float(row[4]), prompt_progress_regression=replay)))
                return out
            if interrupt and not waiting and ((pauses == 0 and row[0] == "PP") or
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
        foreground(0)
        reference = background(1, False)
        start = time.monotonic()
        control = 1000 * (foreground(1) - start)
        actual = background(2, True)
        foreground(5)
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
