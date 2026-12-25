#!/usr/bin/env python3
"""tools/arena_regrow.py - the Mac's arena-regrow check (MU-2): after long conversations made the expert arena give
RAM back, it must come back while answers run, and the speed of those answers is printed.

    python tools/arena_regrow.py --config C --port 8091 --log ENGINE_LOG      # against a server that is up and loaded

tools/p3_exit.py runs it on the Mac around a server of its own; it needs only a running server, its config (the key,
never printed) and the engine's log, so the same check also runs against an older release.  The server needs
SAGUARO_CACHE_CLEAR_API=1 for the drop.

What it does: a few short answers (the speed before); the long conversations (each must find the code it was given);
if the arena did not go down by more than BACK_GB, the --more conversations; the drop of the saved conversations;
then short answers, one after another, until the arena is back or the limits are reached, and AFTER more.

The verdict is about the arena, taken WHILE ANSWERS RUN: since 1.4.0 no regrow step is taken while nothing is asked
(runtime/mem's unified_drain.hpp says why), so waiting idle and then looking proves nothing.
  PASS  the arena went down by more than BACK_GB and came back to within BACK_GB of its full size
  FAIL  it did not come back (the engine's own reasons since the drop are counted: macOS may have refused the room),
        it was never driven down, or a long conversation answered wrong or failed
The speeds are printed and saved, not judged: compare them with a run of the previous release on the same Mac.

The rules are pure functions (tools/test_arena_regrow.py).  stdlib only.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mu1_quiet as MQ  # noqa: E402

BACK_GB = 1.5            # one give-way step: "back" is within this of the full size, "driven" is further away than this
BEFORE = 3               # short answers before the long conversations
AFTER = 2                # short answers after the arena is back, for the speed
MAX_ANSWERS = 16         # answers given to the regrow at most ...
MAX_SECONDS = 420        # ... and seconds (a refused step waits up to 160 s for its next try)

# why the engine took no step, or macOS took it back: the engine log's own lines
REASONS = {
    "macOS asked for memory": r"mem\.pressure_mac_enter\{",
    "a step would reach the share where macOS last asked": r"mem\.unified_regrow_short\{",
    "macOS asked right after a step": r"mem\.unified_regrow_own_warn\{",
    "the free share fell by more than the step": r"mem\.unified_regrow_sign\{",
    "kept below the size that brought a warning": r"mem\.unified_regrow_size\{",
}


# --------------------------------------------------------------------------- the pure parts (the tests pin them)
def arena_sizes(text: str) -> list:
    """Every arena size the engine log names, in GB, in order."""
    return [float(m.group(1)) for m in MQ.ARENA_RE.finditer(text or "")]


def arena_low(before: str, during: str):
    """The smallest arena during a stretch of the log: the size it began with counts, for a stretch that names none."""
    sizes = arena_sizes(before)[-1:] + arena_sizes(during)
    return min(sizes) if sizes else None


def is_back(full: float, now: float, back_gb: float = BACK_GB) -> bool:
    return now >= full - back_gb - 1e-6


def reasons(text: str) -> dict:
    return {name: n for name, rx in REASONS.items() if (n := len(re.findall(rx, text or "")))}


def verdict(full, low, end, chats: list, why: dict, back_gb: float = BACK_GB) -> tuple:
    """-> (ok, detail)."""
    bad = [c["tag"] for c in chats if c.get("status") != 200 or c.get("needle_ok") is not True]
    if bad:
        return False, f"the long conversation(s) {', '.join(bad)} failed or did not find the code given at the start"
    if full is None or low is None or end is None:
        return False, "the engine log names no arena size - nothing was measured"
    if is_back(full, low, back_gb):
        return False, (f"the arena never went down by more than {back_gb} GB (full {full:.2f}, lowest {low:.2f} GB) - "
                       "the check was not driven; add a conversation with --more")
    if is_back(full, end, back_gb):
        return True, f"the arena came back while answers ran: full {full:.2f}, lowest {low:.2f}, now {end:.2f} GB"
    said = "; ".join(f"{k} ({n}x)" for k, n in why.items()) or "the engine log gives no reason"
    return False, (f"the arena did not come back while answers ran: full {full:.2f}, lowest {low:.2f}, now {end:.2f} GB; "
                   f"since the drop: {said}")


def median_tps(answers: list):
    v = [a["decode_tps"] for a in answers if a.get("decode_tps")]
    return round(statistics.median(v), 1) if v else None


# --------------------------------------------------------------------------- the run
def ask(fn, a, **kw) -> dict:
    """One of mu1_quiet's requests, its printed JSON as a dict."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn(argparse.Namespace(config=a.config, port=a.port, **kw))
    return json.loads(out.getvalue())


def run(a, say, read_log, request=ask, now=time.time) -> dict:
    def short(name):
        r = request(MQ.cmd_fresh, a)
        r["arena_gb"] = MQ.arena_now(read_log())
        say(f"{name}: {r.get('decode_tps')} tok/s, arena {r['arena_gb']} GB"
            + (f" ({r['error']})" if r.get("error") else ""))
        return r

    before = [short(f"short answer before {i + 1}") for i in range(BEFORE)]
    head = read_log()
    full = max(arena_sizes(head), default=None)
    say(f"the arena: full {full} GB, now {MQ.arena_now(head)} GB")

    chats = []

    def long_chats(tokens):
        for n in tokens:
            tag = f"long{len(chats) + 1}"
            r = request(MQ.cmd_chat, a, tag=tag, tokens=n)
            r["tag"] = tag
            chats.append(r)
            say(f"{tag} (~{n} tokens): {json.dumps(r)}; arena {MQ.arena_now(read_log())} GB")

    def low():
        return arena_low(head, read_log()[len(head):])

    long_chats(a.tokens)
    if full is not None and is_back(full, low()):
        say("the arena has not gone down far enough: the --more conversations")
        long_chats(a.more)
    lowest = low()

    mark = len(read_log())
    say(f"the drop: {json.dumps(request(MQ.cmd_clear, a))}")
    after, t0, back_s, extra = [], now(), None, AFTER
    while extra > 0:
        after.append(short(f"short answer after {len(after) + 1}"))
        if back_s is not None:
            extra -= 1
        elif full is not None and after[-1]["arena_gb"] is not None and is_back(full, after[-1]["arena_gb"]):
            back_s = round(now() - t0, 1)
            say(f"the arena is back after {len(after)} answers, {back_s} s")
        elif len(after) >= MAX_ANSWERS or now() - t0 >= MAX_SECONDS:
            break
    text = read_log()
    why = reasons(text[mark:])
    ok, detail = verdict(full, lowest, MQ.arena_now(text), chats, why)
    doc = {"ok": ok, "detail": detail, "full_gb": full, "low_gb": lowest, "end_gb": MQ.arena_now(text),
           "back_after_s": back_s, "tps_before": median_tps(before), "tps_first_after": median_tps(after[:3]),
           "tps_last_after": median_tps(after[-3:]), "reasons": why, "before": before, "chats": chats, "after": after}
    say(f"SPEED of short answers, median tok/s: before {doc['tps_before']}, the first three after "
        f"{doc['tps_first_after']}, the last three {doc['tps_last_after']}")
    say(f"arena-regrow {'PASS' if ok else 'FAIL'}: {detail}")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def sizes(s):
        return [int(x) for x in s.split(",") if x]

    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log", required=True, help="the engine's log (the arena's sizes)")
    ap.add_argument("--tokens", type=sizes, default=[100000, 100000], help="the long conversations, prompt tokens each")
    ap.add_argument("--more", type=sizes, default=[180000],
                    help="run too when the first ones did not bring the arena down far enough")
    ap.add_argument("--steps", help="also append every line to this file")
    ap.add_argument("--json", help="write the figures to this file")
    a = ap.parse_args(argv)

    def say(line):
        line = f"{time.strftime('%H:%M:%S')} {line}"
        print(line, flush=True)
        if a.steps:
            with open(a.steps, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def read_log():
        with open(a.log, encoding="utf-8", errors="replace") as f:
            return f.read()

    doc = run(a, say, read_log)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(doc, f)
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
