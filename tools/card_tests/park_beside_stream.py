#!/usr/bin/env python3
"""tools/card_tests/park_beside_stream.py - the streaming client and the reader behind park_beside.sh (T4b).

The card test asks whether a decoding chat KEEPS STREAMING while another conversation gets parked beside it
(S7/S8 moved a conversation's park/restore off the serve thread; ref/REPORT-s7*, ref/REPORT-s8*).  This helper
is the part park_beside.sh cannot do in bash: it streams conversation B's long answer over SSE and, the moment
B's trigger-th token has landed, sends C1..Ck - enough short conversations to overflow the engine's slots
(k = conversations-at-once minus 1, A and B hold the rest) - so the engine MUST set A aside while B is still
streaming; afterwards it turns B's token arrival times plus the engine's log lines into the numbers the card
reads back.  park_beside.sh owns the server, the arms and the folder layout; this owns the timings.

What the first card run found (ref/ds4-run1.out, ref/mm3-run1.out) and this file fixes:

  * the 3.7 s max gap in BOTH arms was C's own 200-token PROMPT READ blocking B, not the park - so stats also
    reports B's gaps that do NOT overlap a prompt read, the windows of which it marks from the engine's
    "request N: prompt T tokens = R reused + S read in M ms" lines (a timestamped line ends a window that
    started M ms earlier);
  * the park has to be CONFIRMED beside the stream: a park NOTE with a stamp inside B's stream window means
    it landed there (ds4 prints its NOTE when the park lands).  MiniMax prints the background park's NOTE at
    the NEXT request (S7), so there the park's time is C's arrival: a NOTE stamped inside the window (the
    inline park prints at once), or at least two NOTEs with C arriving inside the window (the deferred print
    plus the end-of-run save), proves it.  Without that confirmation the verdict says INCONCLUSIVE, not PASS;
  * A's restore is read from the engine's request line for A's re-send (the last "prompt T tokens = R reused"
    line): R > 0 = restored, in addition to any restore NOTE.

Modes (one per process, so park_beside.sh can re-run any half against already-written files):

  stream   --body-b F [--body-c F ...] --out TIMINGS.json [--port 8093] [--trigger 50] [--max-tokens 600]
           POSTs F as a stream, records time.time() per chunk that carried answer text; when the trigger-th
           token arrives it POSTs every C body (non-stream) from its own thread, all concurrently, and notes
           each send / answer time.  Writes {"token_times": [...], "b_start", "b_end", "c_fired", "c_sent"
           (the first send), "c_done" (the last answer), "c_ok" (all answered 200), "c_err", "c_list", ...}.

  stats    --timings TIMINGS.json [--out KEY=FILE] [--json KEY=FILE] [--engine ds4|mm3] [--engine-log F]
           Inter-token gaps overall, before the park window (before C's request was sent) and during it
           (from c_sent to B's last token): max and p99 (nearest-rank) of each.  With --engine/--engine-log
           also "outside": the during-window gaps that do NOT overlap any prompt-read window marked from the
           engine's request lines - what the park's own stall is made of - and park_inside, whether a park
           line lands inside B's stream window (see above).  Prints the human lines, writes the key=value
           ones, and with --json also the whole dict for the test suite.

  evidence --engine ds4|mm3 --logs FILE [FILE ...] [--from N [N ...]]
           Greps the arm's log for the lines that prove which path ran: the off-thread park evidence (ds4: a
           park still landing when the conversation was asked back / conversations set aside with their card
           reads queued; mm3: the START-UP NOTE naming the pool - "conversations are set aside off the serve
           thread, into N GB of pooled RAM (SAGUARO_MM3_PARK_MB)" - which is why the log is scanned whole),
           the park NOTE ("saved a ... conversation") and A's restore: its NOTE ("took back a ...
           conversation" / "read back a saved conversation of N tokens") or the last request line reusing
           tokens.  Prints the matches, writes the flag lines offthread=/park_note=/restore=/restore_reused=.

  verdict  --on ON.stats --off OFF.stats --restored 0|1 [--gap-ratio 0.6] [--park-inside 0|1|n/a]
           PASS = A restored, a park landed inside B's stream window AND the on arm's max gap OUTSIDE C's
           prompt reads is well below the off arm's (under gap-ratio times it); FAIL = both arms streamed but
           A never restored; INCONCLUSIVE = no park was confirmed beside the stream (the numbers compare
           prompt reads, not parks); CHECK otherwise (a dead arm, or the on arm not well below).

The parsing is testable with no GPU and no server: tools/card_tests/test_park_beside.py feeds parse_sse fake
SSE lines, stats() fake timings and evidence() a fake log.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.request

DEFAULT_PORT = 8093


# ---- the streaming client -----------------------------------------------------------------------------

def parse_sse(line: str):
    """One SSE line -> None (a comment, a blank, anything unparseable), "done" for `data: [DONE]`, or the
    chunk's answer text ("" when the chunk carried none: role-only, usage-only, reasoning-only)."""
    line = line.strip()
    if not line or not line.startswith("data:"):
        return None
    payload = line[len("data:"):].strip()
    if payload == "[DONE]":
        return "done"
    try:
        obj = json.loads(payload)
    except ValueError:
        return None
    for ch in obj.get("choices") or []:
        delta = ch.get("delta") or {}
        text = delta.get("content")
        if isinstance(text, str) and text:
            return text
    return ""


def post_chat(port: int, body: dict, timeout: float = 3600.0) -> tuple[int, str]:
    """One non-stream POST to /v1/chat/completions: (HTTP code, body text).  Raises on a transport error."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def stream_chat(port: int, body: dict, timeout: float = 3600.0):
    """Yields (wall_time, text) per chunk of a streamed answer, until the stream ends."""
    body = {**body, "stream": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            ev = parse_sse(raw.decode("utf-8", "replace"))
            if ev == "done":
                return
            if isinstance(ev, str) and ev:
                yield time.time(), ev


def collect(port: int, body_b: dict, bodies_c: list[dict], trigger: int, timeout: float) -> dict:
    """Stream B, fire every C from its own thread at the trigger-th token (all of them at once, so the engine
    must make room beside the stream), return the timings dict (absolute times)."""
    times: list[float] = []
    chars = 0
    recs: list[dict] = [{"i": i, "sent": None, "done": None, "ok": False, "err": ""}
                        for i in range(len(bodies_c or []))]

    def send_c(rec: dict, body: dict):
        rec["sent"] = time.time()
        try:
            code, text = post_chat(port, {**body, "stream": False}, timeout)
            rec["ok"] = code == 200
            if not rec["ok"]:
                rec["err"] = f"HTTP {code}: {text[:300]}"
        except Exception as e:                                   # a refused/reset request is the test's finding
            rec["err"] = f"{type(e).__name__}: {e}"
        rec["done"] = time.time()

    b_start = time.time()
    ths: list[threading.Thread] = []
    b_err = ""
    try:
        for t, text in stream_chat(port, body_b, timeout):
            times.append(t)
            chars += len(text)
            if not ths and bodies_c and len(times) == trigger:
                for rec, body in zip(recs, bodies_c):
                    th = threading.Thread(target=send_c, args=(rec, body), daemon=True)
                    th.start()
                    ths.append(th)
    except Exception as e:
        b_err = f"{type(e).__name__}: {e}"
    b_end = time.time()
    for th in ths:
        th.join(timeout=timeout)
    sent = [r["sent"] for r in recs if r["sent"] is not None]
    done = [r["done"] for r in recs if r["done"] is not None]
    errs = "; ".join(f"C{r['i'] + 1}: {r['err']}" for r in recs if r["err"])
    out = {"b_start": b_start, "b_end": b_end, "token_times": times, "content_chars": chars,
           "trigger": trigger, "c_fired": bool(ths), "n_c": len(bodies_c or [])}
    out["c_sent"] = min(sent) if sent else None        # C's arrival: where the engine parks A
    out["c_done"] = max(done) if done else None
    out["c_ok"] = bool(sent) and all(r["ok"] for r in recs)
    out["c_err"] = errs
    out["c_list"] = recs
    if b_err:
        out["b_err"] = b_err
    return out


# ---- the gap stats ------------------------------------------------------------------------------------

def p99(values: list[float]) -> float | None:
    """Nearest-rank 99th percentile; None for an empty list."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(0.99 * len(s)) - 1)]


def overlaps(t_from: float, t_to: float, windows: list[tuple[float, float]]) -> bool:
    """Does the interval [t_from, t_to] overlap one of the windows (the gap's stall ran beside a prompt read)?"""
    return any(t_from < w_to and t_to > w_from for w_from, w_to in windows)


def stats(timings: dict, windows: list[tuple[float, float]] | None = None) -> dict:
    """B's inter-token gaps overall and split at the park window: before = the gap landed before C's request
    was sent, during = from c_sent to B's last token.  No c_sent (the trigger never fired) -> all "before".
    With windows (the prompt-read windows marked from the engine's request lines) also "during_outside": the
    during-window gaps that do NOT overlap a prompt read - the park's own effect, C's 200-token read aside."""
    ts = [float(t) for t in timings.get("token_times") or []]
    gaps = [(ts[i - 1], ts[i], ts[i] - ts[i - 1]) for i in range(1, len(ts))]
    c_sent = timings.get("c_sent")
    before = [g for _, t, g in gaps if c_sent is None or t < c_sent]
    during_all = [(a, t, g) for a, t, g in gaps if c_sent is not None and t >= c_sent]
    during = [g for _, _, g in during_all]
    outside = [g for a, t, g in during_all if not (windows and overlaps(a, t, windows))]
    all_g = before + during
    f = lambda xs: {"n": len(xs), "max": max(xs) if xs else None, "p99": p99(xs)}
    return {"n_tokens": len(ts), "seconds": (ts[-1] - ts[0]) if ts else 0.0,
            "c_sent": c_sent, "all": f(all_g), "before": f(before), "during": f(during),
            "during_outside": f(outside) if windows is not None else None}


def park_midstream(engine: str, timings: dict, park_times: list[float]) -> tuple[int, str]:
    """Did a park land INSIDE B's stream window?  ds4 prints its park NOTE when the park lands, so a NOTE
    stamped inside the window proves it.  MiniMax prints the background park's NOTE at the NEXT request (S7),
    so there the park's time is C's arrival: a NOTE inside the window (the inline park, the off arm) or two
    NOTEs with C arriving inside it (the deferred print plus the end-of-run save, the on arm) prove it.
    Returns (0/1, the reason line)."""
    ts = [float(t) for t in timings.get("token_times") or []]
    if not ts:
        return 0, "B streamed no tokens: no stream window to park beside"
    t0 = float(timings.get("b_start") or ts[0])
    t1 = float(timings.get("b_end") or ts[-1])
    inside = [t for t in park_times if t0 <= t <= t1]
    if inside:
        return 1, f"park NOTE(s) at {', '.join(_hms(t) for t in inside)} landed inside B's stream window"
    c_in = [t for t in ([timings.get("c_sent")] + [r.get("sent") for r in timings.get("c_list") or []])
            if t is not None and t0 <= float(t) <= t1]
    if engine == "mm3":
        if c_in and len(park_times) >= 2:
            return 1, (f"C arrived at {_hms(float(c_in[0]))} inside B's window and {len(park_times)} park "
                       "NOTE(s) are in the log: MiniMax prints the background park's NOTE at the next request "
                       "(S7), so the park's own time is C's arrival, inside the stream")
        return 0, (f"no park NOTE is stamped inside B's stream window ({_hms(t0)} .. {_hms(t1)}) and "
                   f"{len(park_times)} NOTE(s) with C's arrival inside: "
                   "the park may have waited for the switch instead of running beside the stream")
    return 0, (f"the park NOTE(s) {', '.join(_hms(t) for t in park_times) or '(none)'} all land outside "
               f"B's stream window ({_hms(t0)} .. {_hms(t1)}): the park waited for the switch, not beside it")


def _hms(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(round((t % 1) * 1000)) % 1000:03d}"


def stats_lines(s: dict) -> list[str]:
    """The key=value lines park_beside.sh reads back (and verdict compares): gaps in seconds, "" for none.
    outside_* / park_inside stay empty unless stats() ran with the engine's log (read_kv drops empty values)."""
    def v(part, key):
        x = s[part][key] if s.get(part) else None
        return "" if x is None else f"{x:.3f}"
    lines = [f"n_tokens={s['n_tokens']}", f"seconds={s['seconds']:.1f}",
             f"max_gap={v('all', 'max')}", f"p99_gap={v('all', 'p99')}",
             f"before_max_gap={v('before', 'max')}", f"before_p99_gap={v('before', 'p99')}",
             f"during_max_gap={v('during', 'max')}", f"during_p99_gap={v('during', 'p99')}",
             f"during_n={s['during']['n']}"]
    if s.get("during_outside") is not None:
        lines += [f"outside_n={s['during_outside']['n']}", f"outside_max_gap={v('during_outside', 'max')}",
                  f"outside_p99_gap={v('during_outside', 'p99')}"]
    if s.get("park_inside") is not None:
        lines.append(f"park_inside={s['park_inside']}")
    return lines


def print_stats(s: dict) -> None:
    def part(name, d):
        if not d or not d["n"]:
            print(f"  {name}: no inter-token gaps in this window")
            return
        print(f"  {name}: {d['n']} gaps, max {d['max']:.3f} s, p99 {d['p99']:.3f} s")
    print(f"B streamed {s['n_tokens']} tokens in {s['seconds']:.1f} s")
    part("before the park window", s["before"])
    part("during the park window", s["during"])
    if s.get("during_outside") is not None:
        part("outside a prompt read ", s["during_outside"])
    part("whole stream        ", s["all"])
    if s.get("park_note"):
        print(f"  {s['park_note']}")


# ---- the log evidence ---------------------------------------------------------------------------------

PATTERNS = {
    "ds4": {
        # S8: the stderr line counting conversations set aside with their card reads queued, and the one timed
        # wait ("waited N ms for a park still landing") - ref/REPORT-s8-ds4-park-offthread.md.
        "offthread": [r"for a park still landing", r"card reads queued", r"set aside\b[^\n]*\bqueued\b"],
        "park_note": [r"saved a \d+-token conversation"],
        "restore": [r"took back a (\d+)-token conversation(?:[^\n]*?; (\d+) new tokens to read)?"],
    },
    "mm3": {
        # S7: the START-UP NOTE naming the pool ("conversations are set aside off the serve thread, into 4.0
        # GB of pooled RAM (SAGUARO_MM3_PARK_MB)" - ref/mm3-run1.out; the arm writes it long before its first
        # request, which is why park_beside.sh hands evidence the WHOLE per-arm log), and the park NOTE whose
        # background print lands at the next request - ref/REPORT-s7-mm3-park-offthread.md.
        "offthread": [r"set aside off the serve thread"],
        "park_note": [r"saved a conversation of (\d+) tokens"],
        "restore": [r"read back a saved conversation of (\d+) tokens"],
    },
}

# the engine's request line, printed when a prompt read ends: "prompt T tokens = R reused + S read in M ms"
# (ds4_main.cpp / mm3_main.cpp: the "request N:" prefix only with --parallel; the window is its last M ms).
PROMPT_RX = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms")
TS_RX = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.(\d{1,3})")


def parse_ts(line: str) -> float | None:
    """The line's epoch time from its "2026-11-30 07:45:57.121" stamp (the launcher's variant of every engine
    line), or None for a line the engine wrote straight to its own stderr.  Same host as the timings'
    time.time(), same clock: the two are directly comparable."""
    m = TS_RX.search(line)
    if not m:
        return None
    try:
        base = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return None
    return base + int(m.group(2).ljust(3, "0")[:3]) / 1000.0


def scan_logs(paths: list[str], engine: str, starts: list[int] | None = None) -> dict:
    """Which park/restore lines the arm's log carries: {flag: [matched lines]}, the prompt-read windows and
    park NOTE times read off the timestamped lines, and the reused tokens of the LAST prompt line (A's
    re-send is the run's last request).  starts[i] is the 1-based line park_beside.sh wants paths[i] to
    start at (its slice); an arm's own log is fresh, so the whole of it belongs to the arm and the mm3
    start-up NOTE stays findable.
    restore_reused_max = the biggest reuse seen: a restore NOTE's, or the last request line's R."""
    pats = PATTERNS[engine]
    hits = {"offthread": [], "park_note": [], "restore": []}
    reused_max = 0
    prompt_events: list[dict] = []       # {"key", "ts", "reused", "window"}: the request lines, deduplicated
    park_times: list[float] = []
    park_seen: set[float] = set()
    windows: list[tuple[float, float]] = []
    win_seen: set[tuple[float, float]] = set()
    for i, path in enumerate(paths):
        frm = (starts[i] if starts and i < len(starts) else 1)
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                for n, line in enumerate(fh, 1):
                    if n < frm:
                        continue
                    line = line.rstrip()
                    for flag, rxs in pats.items():
                        if any(re.search(rx, line) for rx in rxs) and line not in hits[flag]:
                            hits[flag].append(line)
                            if flag == "park_note":
                                t = parse_ts(line)
                                if t is not None and t not in park_seen:
                                    park_seen.add(t)
                                    park_times.append(t)
                    if engine == "ds4":
                        m = re.search(r"took back a (\d+)-token conversation[^\n]*?(\d+) new tokens to read", line)
                        if m:
                            reused_max = max(reused_max, int(m.group(1)) - int(m.group(2)))
                    elif engine == "mm3":
                        m = re.search(r"read back a saved conversation of (\d+) tokens", line)
                        if m:
                            reused_max = max(reused_max, int(m.group(1)))
                    m = PROMPT_RX.search(line)
                    if m:
                        ts = parse_ts(line)
                        ev = {"key": (ts, m.group(1), m.group(2), m.group(4)), "ts": ts,
                              "reused": int(m.group(2))}
                        if not any(e["key"] == ev["key"] for e in prompt_events):
                            prompt_events.append(ev)
                        if ts is not None:
                            w = (ts - int(m.group(4)) / 1000.0, ts)
                            if w not in win_seen:
                                win_seen.add(w)
                                windows.append(w)
        except OSError:
            continue
    prompt_last = 0
    if prompt_events:
        timed = [e for e in prompt_events if e["ts"] is not None]
        if len(timed) == len(prompt_events):
            prompt_events = sorted(timed, key=lambda e: e["ts"])   # the last request = A's re-send
        prompt_last = prompt_events[-1]["reused"]
    return {"hits": hits, "restore_reused_max": max(reused_max, prompt_last),
            "prompt_reused_last": prompt_last, "windows": windows, "park_times": sorted(park_times)}


def evidence_lines(engine: str, scan: dict) -> list[str]:
    """The key=value flags park_beside.sh reads back: a restore counts when the run reused at least one
    token - off a restore NOTE or off A's re-send request line ("prompt T tokens = R reused + ...")."""
    return [f"offthread={1 if scan['hits']['offthread'] else 0}",
            f"park_note={1 if scan['hits']['park_note'] else 0}",
            f"restore={1 if scan['restore_reused_max'] > 0 else 0}",
            f"restore_reused={scan['restore_reused_max']}"]


def print_evidence(scan: dict) -> None:
    for flag in ("offthread", "park_note", "restore"):
        lines = scan["hits"][flag]
        print(f"  {flag}: {'found' if lines else 'NOT found'} ({len(lines)} line(s))")
        for l in lines[:8]:
            print(f"    | {l}")
    print(f"  restore reused at most {scan['restore_reused_max']} tokens"
          f" (the last request line reused {scan['prompt_reused_last']})")


# ---- the verdict ----------------------------------------------------------------------------------------

def read_kv(path: str) -> dict:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            k, _, v = line.strip().partition("=")
            if k and v:
                out[k] = v
    return out


def _gap(kv: dict, part: str):
    """The arm's max gap: the outside-read one when both stats carry it (the T4b number, the 3.7 s in
    ref/*-run1.out was C's own prompt read, not the park), the overall one for an older stats file."""
    key = "max_gap" if part == "max" else f"{part}_max_gap"
    try:
        return float(kv[key])
    except (KeyError, ValueError, TypeError):
        return None


def verdict(on: dict, off: dict, restored: int, gap_ratio: float, park_inside: str = "n/a") -> tuple[str, list[str]]:
    """PASS / INCONCLUSIVE / CHECK / FAIL and the lines that say why: A's restore, the park landing beside
    the stream, and the on arm's max gap outside C's prompt reads against the off arm's."""
    out = []
    def show(name, kv):
        outside = kv.get("outside_max_gap")
        out.append(f"  {name:4} arm: max gap {kv.get('max_gap') or '?'} s, p99 {kv.get('p99_gap') or '?'} s, "
                   f"during-window max {kv.get('during_max_gap') or '-'} s ({kv.get('during_n', '0')} gaps)"
                   + (f", outside the prompt reads {outside} s ({kv.get('outside_n', '0')} gaps)" if outside else ""))
    show("on", on)
    show("off", off)
    on_max, off_max = _gap(on, "outside") or _gap(on, "max"), _gap(off, "outside") or _gap(off, "max")
    if on_max is None or off_max is None:
        out.append("VERDICT CHECK - an arm streamed no tokens: no gaps to compare (see the logs)")
        return "CHECK", out
    if int(restored) < 1:
        out.append("VERDICT FAIL - conversation A never restored (its re-send reused no tokens: no restore "
                   "NOTE and the last request line read everything again)")
        return "FAIL", out
    if park_inside != "1":
        why = ("no park was confirmed beside the stream (park_inside=" + park_inside + "): give stats the "
               "engine log (--engine/--engine-log), and make the run overflow the slots" if park_inside == "n/a"
               else "no park line lands inside B's stream window: A was set aside at the switch, not beside B - "
               "the gaps below compare prompt reads, not parks")
        out.append(f"VERDICT INCONCLUSIVE - {why}")
        return "INCONCLUSIVE", out
    out.append(f"  on max gap {on_max:.3f} s vs off max gap {off_max:.3f} s "
               f"(PASS wants on below {gap_ratio:.2f} x off, A restored: yes, park beside the stream: yes)")
    if on_max < gap_ratio * off_max:
        out.append("VERDICT PASS - the decoding stream's worst stall outside C's prompt reads is well below the "
                   "inline park's, A restored, and a park landed inside B's stream")
        return "PASS", out
    out.append("VERDICT CHECK - the on arm's max gap (outside C's prompt reads) is not well below the off "
               "arm's: the off-thread park is not what moved the number, or C's reads crowded B differently "
               "in the two arms")
    return "CHECK", out


# ---- the CLI ---------------------------------------------------------------------------------------------

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="park_beside_stream.py", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("stream", help="stream B, fire every C at the trigger-th token, write the timings")
    s.add_argument("--body-b", required=True)
    s.add_argument("--body-c", nargs="*", default=[])
    s.add_argument("--out", required=True)
    s.add_argument("--port", type=int, default=int(__import__("os").environ.get("PORT", DEFAULT_PORT)))
    s.add_argument("--trigger", type=int, default=50)
    s.add_argument("--max-tokens", type=int, default=600)
    s.add_argument("--timeout", type=float, default=3600.0)

    st = sub.add_parser("stats", help="gap numbers from a timings file")
    st.add_argument("--timings", required=True)
    st.add_argument("--out", default="", help="write the key=value lines here")
    st.add_argument("--json", default="", help="write the whole stats dict here (for the test suite)")
    st.add_argument("--engine", choices=sorted(PATTERNS), default="",
                    help="with --engine-log: mark the prompt-read windows and confirm the park beside B")
    st.add_argument("--engine-log", default="", help="the arm's engine log (fresh per arm, scanned whole)")

    ev = sub.add_parser("evidence", help="which park/restore lines the logs carry")
    ev.add_argument("--engine", required=True, choices=sorted(PATTERNS))
    ev.add_argument("--logs", nargs="+", required=True)
    ev.add_argument("--from", dest="starts", nargs="*", type=int, default=[])
    ev.add_argument("--out", default="")

    vd = sub.add_parser("verdict", help="compare the two arms")
    vd.add_argument("--on", required=True)
    vd.add_argument("--off", required=True)
    vd.add_argument("--restored", type=int, default=0)
    vd.add_argument("--gap-ratio", type=float, default=0.6)
    vd.add_argument("--park-inside", default="n/a", help="1 when a park landed inside B's stream window")

    a = ap.parse_args(argv)
    if a.mode == "stream":
        body_b = json.load(open(a.body_b, encoding="utf-8"))
        body_b["max_tokens"] = a.max_tokens
        bodies_c = [json.load(open(f, encoding="utf-8")) for f in a.body_c]
        t = collect(a.port, body_b, bodies_c, a.trigger, a.timeout)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(t, fh, indent=1)
        n = len(t["token_times"])
        err = f" ({t['b_err']})" if t.get("b_err") else ""
        print(f"park_beside: B streamed {n} tokens over {t['b_end'] - t['b_start']:.1f} s, "
              f"{t['n_c']} C sent={t['c_sent'] is not None} ok={t['c_ok']}{err} -> {a.out}")
        return 0 if n else 1
    if a.mode == "stats":
        timings = json.load(open(a.timings, encoding="utf-8"))
        stt = stats(timings)
        if a.engine and a.engine_log:
            scan = scan_logs([a.engine_log], a.engine)
            stt = stats(timings, windows=scan["windows"])
            inside, why = park_midstream(a.engine, timings, scan["park_times"])
            stt["park_inside"] = inside
            stt["park_note"] = why
            print(f"  {len(scan['windows'])} prompt-read window(s) marked from {a.engine_log}")
        print_stats(stt)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write("\n".join(stats_lines(stt)) + "\n")
        if a.json:
            with open(a.json, "w", encoding="utf-8") as fh:
                json.dump(stt, fh, indent=1)
        return 0
    if a.mode == "evidence":
        scan = scan_logs(a.logs, a.engine, a.starts or None)
        print_evidence(scan)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write("\n".join(evidence_lines(a.engine, scan)) + "\n")
        return 0
    kind, lines = verdict(read_kv(a.on), read_kv(a.off), a.restored, a.gap_ratio, a.park_inside)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
