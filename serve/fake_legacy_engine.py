#!/usr/bin/env python3
"""serve/fake_legacy_engine.py - a stand-in for today's maya-style engines (DS4, GLM, IK2, HY4, MM3) for
serve/test_legacy_driver.py (PLAN-migration P5 item 7): the interim line protocol on its stdin/stdout -
INFO / READY first, then GEN ... answered with a PP line, T lines and a DONE line, STOP ends the request
in flight with DONE finish=stop, QUIT (or the stdin's end) ends the engine.  CPU only: no GPU, no model,
no card.  It changes nothing the real engines do.

The answer's token ids are scripted, never random: 1000 + 100 * (the request's place) + 10 * rid + i -
so a test can tell the requests' answers apart (the rank-degradation test's arrival order, the multi
test's rid routing).  The scenario is the environment's:

  FL_TOKENS=<n>       a GEN's answer: n token lines then a DONE (default 3)
  FL_TOKEN_DELAY=<s>  seconds between the answer's token lines (the cancel test's room)
  FL_FINISH=<word>    the DONE's finish word for an answer that runs to its end (default "length")
  FL_ERR=1            the first GEN answers ERR ... instead of tokens (the engine goes on)
  FL_ERR_AFTER=<n>    n token lines then ERR ... (a request's error mid-answer)
  FL_DIE=1            the engine ends right after its READY (the crash before any output)
  FL_DIE_AFTER=<n>    the engine ends after n token lines of its answer (the crash mid-answer)
  FL_DIE_EARLY=1      the engine ends before its READY (a start that never comes up)
  FL_SILENT=1         the engine says nothing at all (the handshake's timeout)
  FL_MULTI=<n>        the READY says multi=<n> and the requests carry rid=<id> (the rid routing)

    serve/fake_legacy_engine.py --serve        (the driver's tests start it as it starts `saguaro-glm --serve`)
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time

TOKENS = int(os.environ.get("FL_TOKENS", "") or 3)
DELAY = float(os.environ.get("FL_TOKEN_DELAY", "") or 0)
FINISH = os.environ.get("FL_FINISH", "") or "length"
ERR = os.environ.get("FL_ERR", "") == "1"
ERR_AFTER = int(os.environ.get("FL_ERR_AFTER", "") or 0)
DIE = os.environ.get("FL_DIE", "") == "1"
DIE_AFTER = int(os.environ.get("FL_DIE_AFTER", "") or 0)
DIE_EARLY = os.environ.get("FL_DIE_EARLY", "") == "1"
SILENT = os.environ.get("FL_SILENT", "") == "1"
MULTI = int(os.environ.get("FL_MULTI", "") or 0)

gens: queue.Queue = queue.Queue()      # the requests the reader thread took, for the main loop
stop = threading.Event()               # a STOP / PAUSE for the request in flight
quit_ = threading.Event()              # QUIT, or the stdin's end: the engine ends
gens_done = 0                          # the requests answered so far (the scripted ids' place)


def out(s: str) -> None:
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


def reader() -> None:
    """The engine's stdin: the requests to process, the stops to honour, the end.  (The real engines read
    their stdin beside their decode; here the reader thread takes the lines and the main loop runs them.)"""
    for line in sys.stdin:
        f = line.split()
        if not f:
            continue
        if f[0] == "QUIT":
            quit_.set()
            return
        if f[0] in ("STOP", "PAUSE"):
            stop.set()
            continue
        if f[0] in ("GEN", "GENI"):
            gens.put(line)
    quit_.set()                        # the stdin closed: nothing more will come


def run_gen(line: str) -> None:
    global gens_done
    f = line.split()
    max_new = int(f[1])
    keys = {}
    for x in f[2:-1]:
        if "=" not in x:
            continue
        k, _, v = x.partition("=")
        if k:
            keys[k] = v
    rid = int(keys["rid"]) if "rid" in keys else 0
    ids = [int(x) for x in f[-1].split(",")]
    tag = f"{rid} " if rid else ""
    gens_done += 1
    stop.clear()
    if ERR and gens_done == 1:
        out(f"ERR {tag}the fake engine refuses this request")
        out(f"DONE {tag}0 {len(ids)} 0.0 0.0 stop 0 0 0 0 0")   # (maya-ds4 / maya-mm3 end with a DONE after it)
        return
    out(f"PP {tag}0 {len(ids)} 0.5 0.0 new_read={len(ids)} read_ms=0.5")
    n = min(TOKENS, max_new)
    emitted = 0
    for i in range(n):
        if stop.is_set():
            out(f"DONE {tag}{i} {len(ids)} 1.0 2.0 stop 0 0 0 0 0")
            return
        if ERR_AFTER and i >= ERR_AFTER:
            out(f"ERR {tag}the fake engine failed mid-answer")
            out(f"DONE {tag}{emitted} {len(ids)} 1.0 2.0 stop 0 0 0 0 0")
            return
        out(f"T {tag}{1000 + 100 * (gens_done - 1) + 10 * rid + i}")
        emitted += 1
        if DIE_AFTER and emitted >= DIE_AFTER:
            sys.exit(1)
        if DELAY:
            time.sleep(DELAY)
    out(f"DONE {tag}{emitted} {len(ids)} 1.0 {emitted * 2.0} {FINISH} 0 0 0 3 7")


def main() -> int:
    if SILENT:
        while not quit_.is_set():
            time.sleep(0.1)
        return 0
    if DIE_EARLY:
        sys.exit(1)
    out("INFO engine=fake engine_kind=fake version=0.0.0-fake")
    ready = "READY 4096 stop pause"
    if MULTI:
        ready += f" multi={MULTI}"
    out(ready)
    if DIE:
        sys.exit(3)
    while not quit_.is_set():
        try:
            line = gens.get(timeout=0.2)
        except queue.Empty:
            continue
        run_gen(line)
    return 0


if __name__ == "__main__":
    threading.Thread(target=reader, daemon=True).start()
    sys.exit(main())