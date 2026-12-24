#!/usr/bin/env python3
"""tools/soak_report.py - a soak report for a production Saguaro install: is the build now running stable, and is it
no worse than the build before it?

    python3 tools/soak_report.py <engine.log> --since "YYYY-MM-DD HH:MM" [--baseline-hours 24]
                                 [--baseline-split "YYYY-MM-DD HH:MM"]...

<engine.log> is the time-stamped server/engine log a running install writes (serve/logctx.py's StampedLog: the server's
own lines and the engine's stderr, every line prefixed "YYYY-MM-DD HH:MM:SS[.mmm] "; an engine message that spans
several physical lines leaves the later ones unstamped, and an unstamped line belongs to the last stamped one - the
tool reads it that way).  The report covers two windows of the same log and sets them side by side:

  deploy    [--since, end of log]                      the window since the build under test was deployed
  baseline  [--since - --baseline-hours, --since)      the same kind of window before the deploy

--baseline-hours (default 24) is the baseline's length; --baseline-split (repeatable) cuts the baseline into
sub-windows at the given times, so a config change inside the baseline (a knob moved mid-window) reads as its own
window - mangonel 12-10 moved SAGUARO_PIPED_MTP_MAX 4->8 at 09:10, inside the 24 h before the 12:03 rc1 deploy.

What is counted, per window (the log's own lines are the only source - nothing is measured, nothing is sent):

  engine starts        the engine's "session is up" line (once per start)
  engine exits         the server's death lines - "the engine had stopped", "stopped unexpectedly", "the engine
                       exited", "killed by signal" - with their exit codes and signals pulled out
  stalls               the watchdog's "no progress" lines, and the batch stall detector's "batch: stall N ms" lines
  faults               lines carrying error|fatal|illegal|abort|out of memory|non-finite|refus (case-insensitive;
                       "[saguaro] done:" summaries are left out - an "error" answer is counted under answers - and so
                       are engine-death lines, whose signal is reported under exits, not twice here)
  answers              the "[saguaro] done: N tokens in S s (X tok/s) (reason, cancel=...)" lines, by end reason
                       (stop / length / error / cancel / ...); the decode tok/s p10 / p50 / p90 cover the answers that
                       state a rate above 0 (a 0- or 1-token answer states 0.0, which is not a decode rate)
  prompt-read speed    the engine's per-request read rate - the solo "prompt N tokens = R reused + X read in T ms
                       (P tok/s)" line and the batch "admitted beside the decoding slots: N prompt tokens (R reused)
                       read in M ms" line - as p10 / p50 / p90
  saved conversations  the engine's "conversation cache: retained K/V reused for X of its Y tokens" lines
  expert cache         the engine's "decode expert cache hit rate: H% (h hits / l lookups)" lines, summed over the
                       window (the window's own hit rate, not the mean of the per-request ones)
  batch summaries      the engine's batch timing lines and the MTP line beside them, in both shapes the engine
                       writes: the pipelined groups' ("saguaro batch (pipelined, G groups of S): N group-steps, R
                       rows in T ms = X rows/s", the layer-split installs) and the serial windows' ("saguaro batch:
                       N windows, avg R rows, ... X rows/s over T ms of wall time (admissions included)", a single
                       GPU's --batch - a Mac and every one-card install, whose batch never takes the pipelined path:
                       n_pipe is 1 there); steps, rows and ms summed (the serial line's rows are its windows x its
                       average), rows/s over the window, and the MTP acceptance ("MTP proposals accepted A of P
                       (X%)", pipelined or serial - the serial one carries no "(pipelined)" tag)

Rates are given per hour next to the raw counts, so windows of different lengths read against each other.  The deploy
window's recent exits, stalls and faults are listed (the baseline's are counted, not listed, to keep the report
short).  Read-only over the log: it is opened, never written; no request is sent, nothing is restarted.

    python -m unittest tools.test_soak_report     # offline, small fixture logs built in the test
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime

# ---- the log's shapes ---------------------------------------------------------------------------------------------

# Every line the install writes starts with its time (serve/logctx.py stamps by default); the request tags that may
# follow it are irrelevant here.  The same shape check_monitor.py reads.
STAMP_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?)\b")

# "[saguaro] done: 40 tokens in 5 s (8.0 tok/s) (stop, cancel=False), expert cache 12.3% hit"
DONE_RE = re.compile(r"\[saguaro\] done:\s*(\d+) tokens in\s*([\d.]+) s\s*"
                     r"\(([\d.]+) tok/s\)\s*\(([^,()]+),\s*cancel=(\w+)\)")

# The engine ready: "saguaro generate: session is up (engine 0.1.10)" - once per start.
START_MARK = "session is up"

# The server's death lines (serve/server.py): the engine ended.  Each carries its exit code or signal.
EXIT_MARKS = ("the engine had stopped", "stopped unexpectedly", "the engine exited", "killed by signal")
EXIT_CODE_RE = re.compile(r"exit code\s+(0[xX][0-9A-Fa-f]+|-?\d+)")
EXIT_SIG_RE = re.compile(r"killed by signal\s+(-?\d+)")

# The watchdog's stall ("saguaro serve: no progress for N s ..." / "saguaro generate: no progress for N s ...") and
# the batch stall detector's ("saguaro batch: stall N ms: <the step>").  The detector's bar is the number after
# "stall", so its start-up line ("saguaro batch: stall detector on: ...") is not counted as a stall.
STALL_MARK = "no progress"
BSTALL_RE = re.compile(r"batch: stall \d")

# A fault line, by the plan's words (case-insensitive).  "refus" catches refuse / refused / refusal.
FAULT_WORDS = ("error", "fatal", "illegal", "abort", "out of memory", "non-finite", "refus")

# The engine's per-request read, solo path (generate.cpp: "prompt 4096 tokens = 1024 reused + 3072 read in 2000 ms
# (1536.0 tok/s), 40 generated in 5000 ms (8.0 tok/s), ...").  The read part is "X" or, for a read cut, "X of Y";
# the first tok/s is the prompt-read (prefill) speed.
PREFILL_SOLO_RE = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ \d+(?: of \d+)? read in\s*[\d.]+ ms\s*"
                             r"\(([\d.]+) tok/s\)")
# ... and the batch path's admission ("slot 0 admitted beside the decoding slots: 4096 prompt tokens (1024 reused)
# read in 2000 ms after 12 ms queued; ...").  The rate is (tokens - reused) over the read ms.
PREFILL_BATCH_RE = re.compile(r"admitted beside the decoding slots:\s*(\d+) prompt tokens \((\d+) reused\)\s*"
                              r"read in\s*([\d.]+) ms")

# The saved-conversation reuse ("conversation cache: retained K/V reused for X of its Y tokens").
REUSE_RE = re.compile(r"conversation cache: retained K/V reused for (\d+) of its (\d+) tokens")

# The expert cache ("decode expert cache hit rate: 85.0% (1200 hits / 1412 lookups)").
EXPERT_RE = re.compile(r"decode expert cache hit rate:\s*([\d.]+)%\s*\((\d+) hits / (\d+) lookups\)")

# The batch summary ("saguaro batch (pipelined, 4 groups of 2): 30 group-steps, 82 rows in 7323 ms = 11.2 rows/s
# (admissions included)") ...
BATCH_RE = re.compile(r"saguaro batch \(pipelined,\s*(\d+) groups of (\d+)\):\s*(\d+) group-steps,\s*(\d+) rows in\s*"
                      r"([\d.]+) ms")
# ... and the MTP line beside it ("saguaro batch (pipelined): MTP proposals accepted 91 of 114 (79.8%); ...").
MTP_RE = re.compile(r"saguaro batch \(pipelined\): MTP proposals accepted (\d+) of (\d+) \(")

# The serial path's own two - the shape a single GPU's --batch writes (generate.cpp's batch_step: n_pipe is 1 on a
# Mac or any one-card install, so the pipelined groups never run there).  The timing line ("saguaro batch: 123
# windows, avg 2.00 rows, 15.50 ms/window = run ...; 45.6 rows/s over 2700 ms of wall time (admissions included)"):
# the windows are the steps, the rows the windows x the average, the ms the wall time.  The MTP line beside it
# carries no "(pipelined)" tag ("saguaro batch: MTP proposals accepted 91 of 114 (79.8%)").
BATCH_SERIAL_RE = re.compile(r"saguaro batch:\s*(\d+) windows,\s*avg\s*([\d.]+) rows,.*?([\d.]+) rows/s over\s*([\d.]+) ms")
MTP_SERIAL_RE = re.compile(r"saguaro batch: MTP proposals accepted (\d+) of (\d+) \(")

# ---- reading the log -----------------------------------------------------------------------------------------------


def stamp_to_epoch(text: str) -> float | None:
    """The log's local time stamp as epoch seconds (the --since time is local too: both are the install's clock)."""
    try:
        frac = 0.0
        if "." in text:
            text, f = text.split(".", 1)
            frac = float("0." + f)
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").timestamp() + frac
    except ValueError:
        return None


def since_to_epoch(text: str) -> float | None:
    """A --since / --baseline-split time ("YYYY-MM-DD HH:MM", minute precision) as epoch seconds."""
    try:
        return datetime.strptime(text.strip(), "%Y-%m-%d %H:%M").timestamp()
    except ValueError:
        return None


class Entry:
    """One log line and what it says: the time it belongs to (its own stamp, or the last stamped line's) and the
    events it carries.  An entry's `ts` is None only before the log's first stamp."""
    __slots__ = ("ts", "stamp", "events")

    def __init__(self, ts, stamp):
        self.ts = ts
        self.stamp = stamp
        self.events = []          # (kind, data); the kinds below

    def add(self, kind, data=None):
        self.events.append((kind, data))


def _f(s, default=0.0):
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def parse(text: str) -> list[Entry]:
    """The log as entries, one per line, each carrying the events its text states.  An unstamped line belongs to the
    last stamped line (the plan's rule): it keeps that line's time, so a multi-line engine message is read whole at
    the time it began.  A line before any stamp has no time (ts None): kept, but it never falls in a window."""
    entries: list[Entry] = []
    last_ts, last_stamp = None, ""
    for line in text.splitlines():
        m = STAMP_RE.match(line)
        if m:
            last_stamp = m.group(1)
            last_ts = stamp_to_epoch(last_stamp)
            body = line[m.end():].lstrip()
        else:
            body = line.strip()
        e = Entry(last_ts, last_stamp)
        if not body:
            entries.append(e)
            continue
        low = body.lower()

        if (d := DONE_RE.search(body)):                      # an answer summary: its own category, never a fault
            e.add("answer", {"tokens": int(d.group(1)), "secs": _f(d.group(2)), "rate": _f(d.group(3)),
                             "reason": d.group(4).strip(), "cancel": d.group(5).lower() == "true"})
        if START_MARK in body:
            e.add("start")
        is_exit = any(mark in low for mark in EXIT_MARKS)
        if is_exit:
            code = EXIT_CODE_RE.search(body)
            sig = EXIT_SIG_RE.search(body)
            e.add("exit", {"code": code.group(1) if code else None,
                           "signal": sig.group(1) if sig else None, "text": body})
        if STALL_MARK in low:
            e.add("stall", body)
        if BSTALL_RE.search(body):
            e.add("bstall", body)
        # a fault: one of the plan's words, and not an answer summary (counted under answers) nor an exit line - a
        # "killed by signal 6 (SIGABRT, Aborted)" death is an exit (its signal is reported there), not a second fault.
        if (not is_exit and not any(kind == "answer" for kind, _ in e.events)
                and any(w in low for w in FAULT_WORDS)):
            e.add("fault", body)
        if (p := PREFILL_SOLO_RE.search(body)):
            e.add("prefill", _f(p.group(3)))
        elif (b := PREFILL_BATCH_RE.search(body)):
            tokens, reused, ms = int(b.group(1)), int(b.group(2)), _f(b.group(3))
            if ms > 0 and tokens > reused:
                e.add("prefill", (tokens - reused) / (ms / 1000.0))
        if (r := REUSE_RE.search(body)):
            e.add("reuse", {"kept": int(r.group(1)), "total": int(r.group(2))})
        if (x := EXPERT_RE.search(body)):
            e.add("expert", {"hits": int(x.group(2)), "lookups": int(x.group(3))})
        if (bs := BATCH_RE.search(body)):
            e.add("batch", {"steps": int(bs.group(3)), "rows": int(bs.group(4)), "ms": _f(bs.group(5))})
        elif (bs := BATCH_SERIAL_RE.search(body)):
            windows, avg = int(bs.group(1)), _f(bs.group(2))
            e.add("batch", {"steps": windows, "rows": int(round(windows * avg)), "ms": _f(bs.group(4))})
        if (mt := MTP_RE.search(body)):
            e.add("mtp", {"acc": int(mt.group(1)), "prop": int(mt.group(2))})
        elif (mt := MTP_SERIAL_RE.search(body)):
            e.add("mtp", {"acc": int(mt.group(1)), "prop": int(mt.group(2))})
        entries.append(e)
    return entries


# ---- the figures of one window --------------------------------------------------------------------------------------


def aggregate(entries: list[Entry], inside) -> dict:
    """Every figure the report shows for the lines whose time `inside(ts)` accepts.  `inside` takes the entry's epoch
    (None before the first stamp: never inside)."""
    s = {"starts": 0, "exits": 0, "exit_codes": {}, "exit_signals": {}, "exit_lines": [],
         "stalls": 0, "stall_lines": [], "bstalls": 0,
         "faults": 0, "fault_lines": [],
         "answers": 0, "reasons": {}, "decode": [],
         "prefill": [], "reuse_lines": 0, "reuse_tokens": 0,
         "expert_hits": 0, "expert_lookups": 0,
         "batch_reports": 0, "batch_steps": 0, "batch_rows": 0, "batch_ms": 0.0,
         "mtp_acc": 0, "mtp_prop": 0, "unstamped": 0}
    for e in entries:
        if e.ts is None:
            s["unstamped"] += 1
            continue
        if not inside(e.ts):
            continue
        for kind, data in e.events:
            if kind == "start":
                s["starts"] += 1
            elif kind == "exit":
                s["exits"] += 1
                if data["code"] is not None:
                    s["exit_codes"][data["code"]] = s["exit_codes"].get(data["code"], 0) + 1
                if data["signal"] is not None:
                    s["exit_signals"][data["signal"]] = s["exit_signals"].get(data["signal"], 0) + 1
                s["exit_lines"].append((e.ts, data["text"]))
            elif kind == "stall":
                s["stalls"] += 1
                s["stall_lines"].append((e.ts, data))
            elif kind == "bstall":
                s["bstalls"] += 1
            elif kind == "fault":
                s["faults"] += 1
                s["fault_lines"].append((e.ts, data))
            elif kind == "answer":
                s["answers"] += 1
                s["reasons"][data["reason"]] = s["reasons"].get(data["reason"], 0) + 1
                # a 0- or 1-token answer's done line states 0.0 tok/s: that is not a decode rate, and a p10 of 0
                # would read as "answers stall" when they never decoded.  Only a stated rate above 0 is a decode.
                if data["rate"] > 0:
                    s["decode"].append(data["rate"])
            elif kind == "prefill":
                s["prefill"].append(data)
            elif kind == "reuse":
                s["reuse_lines"] += 1
                s["reuse_tokens"] += data["kept"]
            elif kind == "expert":
                s["expert_hits"] += data["hits"]
                s["expert_lookups"] += data["lookups"]
            elif kind == "batch":
                s["batch_reports"] += 1
                s["batch_steps"] += data["steps"]
                s["batch_rows"] += data["rows"]
                s["batch_ms"] += data["ms"]
            elif kind == "mtp":
                s["mtp_acc"] += data["acc"]
                s["mtp_prop"] += data["prop"]
    return s


def percentile(values: list[float], p: float) -> float | None:
    """The p-th hundredth percentile (linear interpolation between the closest ranks; numpy's default rule)."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def pct_triple(values: list[float]) -> str:
    if not values:
        return "n/a"
    return " / ".join(f"{percentile(values, p):.1f}" for p in (10, 50, 90))


# ---- the report ---------------------------------------------------------------------------------------------------


def _hours(start: float, end: float) -> float:
    return max(end - start, 0.0) / 3600.0


def _rate(count: int, hours: float) -> str:
    return f"{count / hours:.1f}/h" if hours > 0 else "n/a"


def _when(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts is not None else "?"


def _examples(lines, n):
    """The n most recent of (epoch, text) lines."""
    return sorted(lines, key=lambda t: t[0], reverse=True)[:n]


def render_window(name: str, start: float, end: float, s: dict, examples: int) -> list[str]:
    """One window's section: its bounds, its figures (counts and per-hour rates), and - when `examples` is not 0 -
    its recent exits, stalls and faults."""
    hours = _hours(start, end)
    out = [f"=== {name}: {_when(start)} -> {_when(end)} ({hours:.1f} h) ==="]

    def row(label, value):
        out.append(f"  {label:<28}{value}")

    def counted(label, count):
        row(label, f"{count:>7}  ({_rate(count, hours)})")

    counted("engine starts", s["starts"])
    exit_bits = ""
    if s["exit_codes"]:
        exit_bits += "  [" + ", ".join(f"exit code {c} x{n}" for c, n in sorted(s["exit_codes"].items())) + "]"
    if s["exit_signals"]:
        exit_bits += "  [" + ", ".join(f"signal {g} x{n}" for g, n in sorted(s["exit_signals"].items())) + "]"
    row("engine exits", f"{s['exits']:>7}  ({_rate(s['exits'], hours)})" + exit_bits)
    counted("stalls (no progress)", s["stalls"])
    counted("batch stalls", s["bstalls"])
    counted("fault lines", s["faults"])
    counted("answers", s["answers"])
    reasons = s["reasons"]
    if reasons:
        order = ["stop", "length", "error", "cancel", "disconnect", "tool_calls"]
        ordered = [r for r in order if r in reasons] + [r for r in sorted(reasons) if r not in order]
        out.append("    by end reason: " + ", ".join(f"{r} {reasons[r]}" for r in ordered))
    row("decode tok/s p10/p50/p90", pct_triple(s["decode"]))
    row("prompt-read tok/s p10/50/90", pct_triple(s["prefill"]))
    if s["expert_lookups"]:
        row("expert cache hit", f"{100.0 * s['expert_hits'] / s['expert_lookups']:.1f}%  "
                                f"({s['expert_hits']} hits / {s['expert_lookups']} lookups)")
    else:
        row("expert cache hit", "n/a (no lookups)")
    row("saved-conv reuse lines", f"{s['reuse_lines']:>7}  ({s['reuse_tokens']} tokens reused)")
    if s["batch_reports"]:
        rows_s = 1000.0 * s["batch_rows"] / s["batch_ms"] if s["batch_ms"] > 0 else 0.0
        row("batch summaries", f"{s['batch_reports']} reports, {s['batch_steps']} group-steps, "
                               f"{s['batch_rows']} rows, {rows_s:.1f} rows/s avg")
    else:
        row("batch summaries", "none")
    row("MTP drafts accepted", f"{100.0 * s['mtp_acc'] / s['mtp_prop']:.1f}%  ({s['mtp_acc']} of {s['mtp_prop']})"
        if s["mtp_prop"] else "n/a")
    if s["unstamped"]:
        out.append(f"  ({s['unstamped']} line(s) before the log's first stamp: no window)")

    if examples:
        for label, lines in (("recent engine exits", s["exit_lines"]),
                             ("recent stalls", s["stall_lines"]),
                             ("recent fault lines", s["fault_lines"])):
            top = _examples(lines, examples)
            if top:
                out.append(f"  {label}:")
                for ts, text in top:
                    out.append(f"    {_when(ts)}  {text[:160]}")
    return out


def report(entries: list[Entry], since: float, baseline_hours: float, splits: list[float],
           log_start: float | None, log_end: float | None, examples: int = 5) -> str:
    """The whole report: the log's span, the deploy window, then the baseline (one window, or one per --baseline-split
    cut).  The deploy window's end is the log's last stamp (included); the baseline's is --since (excluded)."""
    out = []
    span = (f"{_when(log_start)} -> {_when(log_end)} ({_hours(log_start, log_end):.1f} h)"
            if log_start is not None and log_end is not None else "empty")
    out.append("soak report")
    out.append(f"  log span: {span}")
    out.append(f"  deploy:   since {_when(since)}")
    out.append(f"  baseline: {baseline_hours:g} h before it"
               + (f", split at " + ", ".join(_when(x) for x in splits) if splits else ""))
    out.append("")

    end = log_end if log_end is not None else since
    deploy = aggregate(entries, lambda ts: since <= ts <= end)
    out += render_window("deploy (since the build under test)", since, end, deploy, examples)
    out.append("")

    bstart = since - baseline_hours * 3600.0
    cuts = sorted(x for x in splits if bstart < x < since)
    bounds = [bstart] + cuts + [since]
    n = len(bounds) - 1
    for i, (a, b) in enumerate(zip(bounds, bounds[1:]), 1):
        label = "baseline" if n == 1 else f"baseline {i}/{n}"
        st = aggregate(entries, lambda ts, a=a, b=b: a <= ts < b)
        out += render_window(label, a, b, st, 0)
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="a soak report for a production Saguaro install's engine log")
    ap.add_argument("log", help="the time-stamped server/engine log (serve/logctx.py's StampedLog)")
    ap.add_argument("--since", required=True, help='the deploy time, "YYYY-MM-DD HH:MM" (the install\'s local time)')
    ap.add_argument("--baseline-hours", type=float, default=24.0,
                    help="the baseline window's length in hours before --since (default 24)")
    ap.add_argument("--baseline-split", action="append", default=[], metavar="TIME",
                    help='cut the baseline at "YYYY-MM-DD HH:MM" (repeatable): a config change inside the baseline '
                         "reads as its own window")
    ap.add_argument("--examples", type=int, default=5,
                    help="how many recent exits / stalls / faults to list for the deploy window (default 5)")
    args = ap.parse_args(argv)

    since = since_to_epoch(args.since)
    if since is None:
        print(f"--since is not a time: {args.since!r} (want \"YYYY-MM-DD HH:MM\")", file=sys.stderr)
        return 2
    splits = []
    for t in args.baseline_split:
        v = since_to_epoch(t)
        if v is None:
            print(f"--baseline-split is not a time: {t!r} (want \"YYYY-MM-DD HH:MM\")", file=sys.stderr)
            return 2
        splits.append(v)
    if args.baseline_hours <= 0:
        print("--baseline-hours must be positive", file=sys.stderr)
        return 2

    try:
        with open(args.log, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError as e:
        print(f"cannot read: {e}", file=sys.stderr)
        return 2

    entries = parse(text)
    stamped = [e.ts for e in entries if e.ts is not None]
    log_start = min(stamped) if stamped else None
    log_end = max(stamped) if stamped else None
    print(report(entries, since, args.baseline_hours, splits, log_start, log_end, examples=args.examples))
    return 0


if __name__ == "__main__":
    sys.exit(main())
