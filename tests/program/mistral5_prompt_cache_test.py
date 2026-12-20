"""Exercise prompt checkpoints, suffix edits and live continuation on a Mistral 5 pack."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--spec", default="0")
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    if not args.model.is_file():
        print("SKIP: Mistral 5 pack unavailable")
        return 77

    slots = "512" if args.adaptive else "auto"
    command = [args.engine, "--model", str(args.model), "--serve", "--gpu", "0",
               "--spec", args.spec, "--expert-cache", slots, "--max-context", "4096",
               "--prompt-cache", "4", "--prompt-cache-every", "64",
               "--prompt-cache-root", "16", "--turn-token", "501"]
    if args.adaptive:
        command += ["--exp", "m5_adapt=1,m5_prefill=4096"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as proc:
        def line():
            reply = proc.stdout.readline()
            if not reply or reply.startswith("ERR"):
                raise RuntimeError(f"engine reply {reply!r}")
            return reply.strip().split()

        def generate(ids, reused):
            print("GEN 6 temperature=0", ",".join(map(str, ids)), file=proc.stdin, flush=True)
            tokens = []
            resume = None
            while True:
                fields = line()
                if fields[0] == "RESUME":
                    resume = int(fields[1])
                elif fields[0] == "T":
                    tokens.append(int(fields[1]))
                elif fields[0] == "DONE":
                    if (resume, int(fields[8]), int(fields[14])) != (reused, reused, len(ids) - reused):
                        raise AssertionError((reused, resume, fields))
                    if not tokens:
                        raise AssertionError("empty reply")
                    return tokens

        try:
            while line()[0] != "READY":
                pass
            # Two full intervals followed by a short, reversible window.
            prompt = list(range(1000, 1136))
            first = generate(prompt, 0)
            if generate(prompt, 135) != first:
                raise AssertionError("prompt rewind changed greedy output")
            generate(prompt + first + [2000], len(prompt) + len(first) - 1)
            edited = prompt[:130] + [2001, 2002, 2003]
            branch = generate(edited, 128)
            generate([3000, 3001], 0)
            if generate(edited, 0) != branch:
                raise AssertionError("edited suffix disagrees with cold read")
            root = list(range(4000, 4020))
            generate(root + [501, 6000, 6001], 0)
            generate(root + [501, 6002, 6003], len(root))
            print("QUIT", file=proc.stdin, flush=True)
            if proc.wait(timeout=60):
                raise RuntimeError("engine shutdown failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
