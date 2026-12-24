#!/usr/bin/env python3
"""tools/measure/agent_gaps.py - the real agent gaps (D-027; PLAN-p0-agent-gaps.md, ref/PLAN-migration.md P0):
from a reply's end to the SAME conversation's next request, p50 / p90 / p99 and n per model family and per client
kind, over the last N days the data covers (default 14).  The rounded p90 is the proposed MEM-7 `recent_s`.

    python3 tools/measure/agent_gaps.py <server.log | turns.jsonl> [...] [--days 14] [--json]
    python3 tools/measure/agent_gaps.py mangonel.log mortar.log                  # each over its own last 14 days
    python3 tools/measure/agent_gaps.py a-turns.jsonl b-turns.jsonl --client-log a.log --client-log b.log

A gap needs two facts per request - when its reply ended and when the next request of the same conversation
arrived - and a conversation identity to pair them by.  The two sources give them differently:

  server log  the install's own log (the *.log the server writes, e.g. /opt/llm/saguaro/saguaro-<model>.log: the
              server's lines through StampedStdout + tee_server_log and the engine's stderr through StampedLog,
              serve/logctx.py).  A reply end is a "[saguaro] done: N tokens in T s (R tok/s) (finish, cancel=X)"
              line (serve/server.py's done print; tools/soak_report.py's DONE_RE reads the same shape); the
              request's arrival is read as the stamp minus T, but T is engine-take-to-end, not arrival-to-end
              (serve/server.py's `el = now - my_started`, my_started reassigned at :8069 to status["started"],
              set at :8048-8049 where the engine took the request, after any queue wait), so a queued request's
              arrival reads late by its queue wait.  The pairing identity is the request tag a line may carry,
              `[req <id> conv <key> slot <n>] ` (serve/logctx.py's tags()): done lines of one conversation share
              its conv key.  NOTE: the build in this tree does NOT write those tags - serve/server.py never calls
              logctx.begin() (the wiring - 9ee849e940, 2026-10-22 - never landed on this branch's first-parent
              lineage; no release tag v1.3.2-rc2..v1.3.9 carries it either) - and the real log excerpt in
              serve/fixtures/mangonel-p124q-refusals.txt shows untagged done lines.  On such a log the tool says
              so and exits 2: there is nothing to pair by.

  turn records  the schema-1 JSONL the server appends when the config says "turn_log": true
              (serve/turn_record.py; <the engine log's stem>-turns.jsonl beside it, docs/USING.md "Per-turn
              records").  One JSON line per answered turn: `conversation` (the Monitor's conversation id - the
              same number the log's "conv N: new conversation from ..." line prints), `request`, `slot`, `api`
              (openai / anthropic / web), `model`, `time` (arrival) and `end` (the turn ended).  The gap is the
              next record of the same conversation's `time` minus this record's `end` - no subtraction of a
              rounded duration, the clocks are the server's own.  Bench turns (source "bench") are left out.

  --client-log  a server log to read client identities from: its "[saguaro] conv N: new conversation from
              <api>: user-agent=... x-session-id=..." lines (serve/server.py, SAGUARO_LOG_CLIENT_META=1) name
              each NEW conversation's client; the User-Agent decides the kind (opencode / hermes / claude-code /
              web-ui for a browser / the tool's own name), else the record's route (web -> web-ui).  Only turn
              records inputs take one - the log's conv tags are history hashes, not the conversation ids the
              records and the new-conversation lines share - and the i-th --client-log pairs with the i-th
              .jsonl given (a conversation id names one server's conversation only).  Conversations the log
              never named fall back to their route.

Several files may be given (D-027 wants mangonel + mortar in one window): each is measured over its own last
--days, and the gaps pool for the final per-family / per-client / pooled numbers - the proposed recent_s is the
POOLED p90 rounded up to 30 s.  A file the tool cannot pair (an untagged log, an empty records file) is refused
on stderr by name and the rest go on; the exit is 2 only when nothing was measured.

Read-only over every file given: opened, never written; no request is sent, nothing is restarted.  The window is
--days (default 14) back from the newest gap's end in the data (a stale log measures its own last days, not
today's); the coverage the data actually spans is reported.  Gaps are kept whole - an error- or cancel-ended
turn's next request is a real gap too; --finish stop,length narrows the turn set in turns mode (and the done
reasons in log mode) when a run wants answered turns only.

    python -m unittest tools.test_agent_gaps     # offline: synthetic logs and turn records built in the test
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

# ---- the log's shapes (the same ones tools/soak_report.py reads, plus the request tag and the client line) ---------

# "2026-12-05 02:45:59.822 " - StampedLog's and StampedStdout's stamps (serve/logctx.py's stamp(ms=True));
# the millisecond part is optional (StampedStream's stamp() has none).
STAMP_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?:\.(\d+))? ")

# "[req 3f9a conv 7c21b0 slot 4] " - logctx.tags(): the req is always there when a line carries tags, the conv
# only when the request had one, the slot only once the engine took it.
TAG_RE = re.compile(r"^\[req (\S+)(?: conv (\S+))?(?: slot (\d+))?\] ")

# "[saguaro] done: 40 tokens in 5 s (8.0 tok/s) (stop, cancel=False), expert cache 12.3% hit" - the server's done
# print (serve/server.py); tools/soak_report.py's DONE_RE over the same shape.  The duration is whole seconds
# ("{el:.0f} s"), so an arrival read off it carries +/- 0.5 s.
DONE_RE = re.compile(r"\[saguaro\] done:\s*(\d+) tokens in\s*([\d.]+) s\s*"
                     r"\(([\d.]+) tok/s\)\s*\(([^,()]+),\s*cancel=(\w+)\)")

# "[saguaro] conv 4: new conversation from openai: user-agent=opencode/1.18 ai-sdk x-session-id=abc ..." - the
# once-per-NEW-conversation client identity line (SAGUARO_LOG_CLIENT_META=1, serve/server.py's _conv_open).
NEWCONV_RE = re.compile(r"\[saguaro\] conv (\d+): new conversation from (\S+?):\s*(.*)$")

# conv_meta_text's "k=v" pairs: a value may hold spaces (a User-Agent does), so a pair ends where the next
# key= begins - the keys are the header/body names client_identity() reads (lower-case, dots in metadata.*).
META_KV_RE = re.compile(r"(?:^|\s)((?:metadata\.[A-Za-z0-9_-]+|[a-z][a-z0-9_-]*))=(.*?)(?=\s(?:metadata\.[A-Za-z0-9_-]+|[a-z][a-z0-9_-]*)=|$)")


def parse_stamp(text: str) -> float | None:
    """A stamped line's time as unix seconds (the stamps are local time, as logctx writes them); None when the
    line carries no stamp (a continuation of the previous stamped one)."""
    m = STAMP_RE.match(text)
    if not m:
        return None
    try:
        base = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    ms = int(m.group(2)) / 1000.0 if m.group(2) else 0.0
    return base.timestamp() + ms


def family_of(name) -> str:
    """The model family: the first "-"-separated token of a model's API name or a log file's stem, lower-cased
    ("qwen4-35b-a3b-ud-q4_k_xl" -> "qwen4", "Qwen3.8-Flash-Next-UD-Q4_K_XL" -> "qwen3.8")."""
    s = str(name or "").strip().lower()
    if not s:
        return "unknown"
    s = re.sub(r"\.log$", "", s)
    s = re.sub(r"^saguaro-", "", s)
    tok = s.split("-", 1)[0]
    tok = re.sub(r"[^a-z0-9.]+", "", tok)
    return tok or "unknown"


def kind_from_ua(ua) -> str:
    """The client kind from a User-Agent - logctx.client_kind's rule (serve/logctx.py) plus Hermes, and a browser
    as web-ui (the log carries no Referer, so the page's route is not told)."""
    a = (ua or "").lower()
    if not a:
        return "unknown"
    if "opencode" in a:
        return "opencode"
    if "hermes" in a:
        return "hermes"
    if "claude-cli" in a or "claude-code" in a:
        return "claude-code"
    if "mozilla" in a:
        return "web-ui"
    tok = a.split("/", 1)[0].strip()
    return tok[:24] or "unknown"


def kind_from_api(api) -> str:
    """The client kind from a request's route (the turn record's `api`): the app's own page is the web UI; the
    API dialects stay one kind - which one only the log's User-Agent tells."""
    return {"web": "web-ui", "openai": "api/openai", "anthropic": "api/anthropic"}.get(str(api or ""), "unknown")


def parse_meta(text: str) -> dict:
    """conv_meta_text's pairs as a dict (a value truncated to 64 characters by the writer, spaces inside)."""
    return {m.group(1): m.group(2).strip() for m in META_KV_RE.finditer(text or "")}


# ---- the two readers -----------------------------------------------------------------------------------------------

class Done:
    """One "[saguaro] done:" line: when the reply ended, what it took, how it ended, and the pairing identities."""

    __slots__ = ("ts", "tokens", "dur", "rate", "finish", "cancel", "req", "conv", "slot")

    def __init__(self, ts, tokens, dur, rate, finish, cancel, req, conv, slot):
        self.ts, self.tokens, self.dur, self.rate = ts, tokens, dur, rate
        self.finish, self.cancel = finish, cancel
        self.req, self.conv, self.slot = req, conv, slot


class LogFacts:
    def __init__(self):
        self.dones: list[Done] = []
        self.new_convs: dict[int, str] = {}    # conversation id -> client kind (from its new-conversation line)
        self.new_conv_apis: dict[int, str] = {}
        self.first_ts: float | None = None
        self.last_ts: float | None = None


def read_log(path: str | Path) -> LogFacts:
    """The log's done lines, its request tags and its new-conversation lines.  Opened, never written."""
    facts = LogFacts()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            ts = parse_stamp(line)
            if ts is not None:
                facts.first_ts = ts if facts.first_ts is None else min(facts.first_ts, ts)
                facts.last_ts = ts if facts.last_ts is None else max(facts.last_ts, ts)
            rest = STAMP_RE.sub("", line, count=1).rstrip("\n")
            tag = TAG_RE.match(rest)
            if tag:
                rest = rest[tag.end():]
            m = DONE_RE.search(rest)
            if m:
                facts.dones.append(Done(ts, int(m.group(1)), float(m.group(2)), float(m.group(3)),
                                        m.group(4), m.group(5) == "True",
                                        tag.group(1) if tag else None,
                                        tag.group(2) if tag else None,
                                        int(tag.group(3)) if tag and tag.group(3) else None))
                continue
            nc = NEWCONV_RE.search(rest)
            if nc:
                cid = int(nc.group(1))
                meta = parse_meta(nc.group(3))
                facts.new_conv_apis[cid] = nc.group(2)
                facts.new_convs[cid] = kind_from_ua(meta.get("user-agent")) if meta.get("user-agent") \
                    else kind_from_api(nc.group(2))
    return facts


def read_turns(path: str | Path) -> list[dict]:
    """The turn records (serve/turn_record.py schema 1), server-sourced only: one dict per answered turn."""
    recs = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if not isinstance(r, dict) or r.get("source") == "bench":
                continue
            recs.append(r)
    return recs


def read_client_log(path: str | Path) -> dict[int, str]:
    """{conversation id: client kind} from a server log's new-conversation lines (SAGUARO_LOG_CLIENT_META=1)."""
    return read_log(path).new_convs


# ---- the gaps ------------------------------------------------------------------------------------------------------

class Gap:
    """One conversation's wait: from a reply's end to its next request's arrival."""

    __slots__ = ("end", "gap", "family", "kind")

    def __init__(self, end, gap, family, kind):
        self.end, self.gap, self.family, self.kind = end, gap, family, kind


def gaps_from_dones(dones: list[Done], family: str, finish: set | None) -> tuple[list[Gap], dict]:
    """Pair each done line with the same conversation's next one (by the conv tag): the next request's arrival is
    its own stamp minus its own duration.  (gaps, stats)."""
    by_conv: dict[str, list[Done]] = {}
    no_conv = 0
    for d in dones:
        if finish is not None and d.finish not in finish:
            continue
        if d.ts is None or d.conv is None:
            no_conv += 1
            continue
        by_conv.setdefault(d.conv, []).append(d)
    gaps, neg = [], 0
    for conv, ds in by_conv.items():
        ds.sort(key=lambda d: d.ts)
        for a, b in zip(ds, ds[1:]):
            arrival = b.ts - b.dur
            g = arrival - a.ts
            if g < 0:
                neg += 1
                continue
            gaps.append(Gap(a.ts, g, family, "unknown"))
    stats = {"convs": len(by_conv), "unpairable": no_conv, "negative": neg}
    return gaps, stats


def gaps_from_records(recs: list[dict], kinds: dict[int, str], finish: set | None) -> tuple[list[Gap], dict]:
    """Pair each turn record with the same conversation's next one (`conversation`): the gap is the next record's
    arrival (`time`) minus this turn's end (`end`).  (gaps, stats)."""
    by_conv: dict = {}
    skipped = 0
    for r in recs:
        if finish is not None and str(r.get("finish") or "") not in finish:
            continue
        conv, t, e = r.get("conversation"), r.get("time"), r.get("end")
        if conv is None or t is None or e is None:
            skipped += 1
            continue
        by_conv.setdefault(conv, []).append(r)
    gaps, neg = [], 0
    for conv, rs in by_conv.items():
        rs.sort(key=lambda r: r["time"])
        kind = kinds.get(conv)
        for a, b in zip(rs, rs[1:]):
            g = float(b["time"]) - float(a["end"])
            if g < 0:
                neg += 1
                continue
            gaps.append(Gap(float(a["end"]), g, family_of(a.get("model")),
                            kind if kind else kind_from_api(a.get("api"))))
    stats = {"convs": len(by_conv), "unattributable": skipped, "negative": neg}
    return gaps, stats


# ---- the numbers ---------------------------------------------------------------------------------------------------

def percentile(values: list[float], p: float) -> float | None:
    """The p-th hundredth percentile - tools/soak_report.py's rule (linear interpolation between the closest
    ranks; numpy's default)."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def bucket(gaps: list[Gap]) -> dict:
    """n / p50 / p90 / p99 of one set of gaps (seconds)."""
    vals = [g.gap for g in gaps]
    return {"n": len(vals),
            "p50": percentile(vals, 50), "p90": percentile(vals, 90), "p99": percentile(vals, 99)}


def in_window(gaps: list[Gap], days: float, anchor: float) -> list[Gap]:
    """The gaps whose reply ended within `days` of the newest end in the data."""
    cut = anchor - days * 86400.0
    return [g for g in gaps if g.end >= cut]


def propose_recent_s(p90: float | None, step: int = 30) -> int | None:
    """The proposed MEM-7 recent_s: the pooled p90 rounded UP to the next `step` seconds (a give-way window errs
    long, never short - D-027's "~p90 ... rounded")."""
    if p90 is None:
        return None
    return int(math.ceil(p90 / step) * step)


def fmt_s(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1f}"


# ---- the report ---------------------------------------------------------------------------------------------------

def render(title: str, source: str, window: dict, stats: dict, by_family: dict, by_kind: dict,
           pooled: dict, recent: int | None, notes: list) -> str:
    out = [title, f"source: {source}"]
    if window:
        out.append(f"data: {window['from']} - {window['to']} (the data spans {window['span_days']:.1f} days)")
        out.append(f"window: --days {window['days']:g}, the last {window['days']:g} ending at the newest gap "
                   f"({window['used_to']})")
    out.append(f"gaps: n={pooled['n']}" + (f" over {stats['convs']} conversation(s)" if "convs" in stats else "")
               + "".join(f", {k}={v}" for k, v in stats.items() if k != "convs" and v))
    for head, table in (("per model family", by_family), ("per client kind", by_kind)):
        out += ["", head + ":"]
        if not table:
            out.append("  (none)")
            continue
        out.append(f"  {'bucket':<16} {'n':>7} {'p50':>9} {'p90':>9} {'p99':>9}   (seconds)")
        for name in sorted(table, key=lambda k: -table[k]["n"]):
            b = table[name]
            out.append(f"  {name:<16} {b['n']:>7} {fmt_s(b['p50']):>9} {fmt_s(b['p90']):>9} {fmt_s(b['p99']):>9}")
    out += ["", f"pooled: p50 {fmt_s(pooled['p50'])} s, p90 {fmt_s(pooled['p90'])} s, p99 {fmt_s(pooled['p99'])} s"]
    out.append(f"proposed recent_s: {recent if recent is not None else 'n/a'} s"
               + (f" (the p90 {fmt_s(pooled['p90'])} s rounded up to 30 s)" if recent is not None else ""))
    if notes:
        out += ["", "notes:"] + [f"  - {n}" for n in notes]
    return "\n".join(out)


def stamp_str(ts: float | None) -> str:
    return "n/a" if ts is None else dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def group_by(gaps: list[Gap], key) -> dict:
    out: dict[str, list] = {}
    for g in gaps:
        out.setdefault(key(g), []).append(g)
    return {k: bucket(v) for k, v in out.items()}


# ---- main ----------------------------------------------------------------------------------------------------------

def measure_one(path: str, client_log: str | None, args) -> tuple[dict | None, str | None]:
    """One input file's gaps over its own last --days.  (the result dict, None) or (None, the refusal's reason)."""
    notes: list[str] = []
    p = Path(path)
    finish = set(args.finish.split(",")) if args.finish else None
    if p.suffix == ".jsonl":
        recs = read_turns(p)
        if not recs:
            return None, (f"{p}: no turn records (an empty file, or none this tool reads: bench turns are "
                          "left out)")
        kinds = read_client_log(client_log) if client_log else {}
        gaps, stats = gaps_from_records(recs, kinds, finish)
        source = f"turn records {p} ({len(recs)} server turns)" \
                 + (f", client log {client_log}" if client_log else "")
        stamps = [v for r in recs for v in (r.get("time"), r.get("end")) if v is not None]
        coverage = (min(stamps), max(stamps)) if stamps else (None, None)
        if client_log and not kinds:
            notes.append(f"{client_log} names no conversation (SAGUARO_LOG_CLIENT_META was off, or the log "
                         "covers none of these): every kind below is its route's")
        elif client_log:
            notes.append(f"client kinds joined for {len(kinds)} conversation(s) from {client_log}; the rest "
                         "are their route's")
        elif not kinds:
            notes.append("no client log given: kinds are the routes (web -> web-ui); --client-log <server.log> "
                         "splits opencode / Hermes / claude-code out of the User-Agents")
        if any(r.get("schema") not in (None, 1) for r in recs):
            notes.append("a record carries a schema other than 1: its fields may not mean what this reads")
    else:
        facts = read_log(p)
        tagged = [d for d in facts.dones if d.conv is not None]
        if not tagged:
            return None, (f"{p}: {len(facts.dones)} done line(s), none carrying a conversation identity "
                          "(no `[req ... conv ...]` tags - the build in this tree writes none, serve/logctx.py's "
                          "tags() waits on a logctx.begin() serve/server.py does not call).  There is nothing to "
                          "pair by: run the tool on the install's turn records instead (\"turn_log\": true in "
                          "the config appends <this log's stem>-turns.jsonl beside it; serve/turn_record.py, "
                          "docs/USING.md \"Per-turn records\").")
        gaps, stats = gaps_from_dones(facts.dones, args.family or family_of(p.name), finish)
        source = f"server log {p}"
        coverage = (facts.first_ts, facts.last_ts)
        if facts.new_convs:
            notes.append(f"the log names {len(facts.new_convs)} new conversation(s)' clients "
                         f"({', '.join(sorted(set(facts.new_convs.values())))}) - but its conv tags are history "
                         "hashes, not those ids: the kinds stay unknown here; --client-log over turn records "
                         "splits them")
        if not stats["convs"]:
            return None, f"{p}: no done line carries both a time and a conv tag"
    if args.family:                       # one model's files: the override names the family for all of them
        for g in gaps:
            g.family = args.family
    if not gaps:
        return None, f"{source}: no gaps to measure (every conversation answered once)"
    anchor = max(g.end for g in gaps)
    kept = in_window(gaps, args.days, anchor)
    if not kept:
        return None, f"{source}: no gap ended within {args.days:g} days of {stamp_str(anchor)}"
    span = (coverage[1] - coverage[0]) if coverage[0] is not None and coverage[1] is not None else 0.0
    window = {"from": stamp_str(coverage[0]), "to": stamp_str(coverage[1]), "days": args.days,
              "span_days": span / 86400.0, "used_to": stamp_str(anchor)}
    return {"path": str(p), "source": source, "window": window, "stats": stats,
            "by_family": group_by(kept, lambda g: g.family),
            "by_kind": group_by(kept, lambda g: g.kind),
            "pooled": bucket(kept), "notes": notes,
            "gaps": [[g.end, g.gap, g.family, g.kind] for g in kept]}, None


def run(args) -> int:
    results: list[dict] = []
    failures: list[str] = []
    turns_seen = 0
    for path in args.paths:
        client_log = None
        if path.endswith(".jsonl"):                 # the i-th --client-log pairs with the i-th records input
            if turns_seen < len(args.client_log):
                client_log = args.client_log[turns_seen]
            turns_seen += 1
        res, why = measure_one(path, client_log, args)
        if res is None:
            failures.append(why)
        else:
            results.append(res)
    for why in failures:
        print(why, file=sys.stderr)
    if not results:
        return 2
    all_gaps = [Gap(*t) for r in results for t in r["gaps"]]
    pooled_family = group_by(all_gaps, lambda g: g.family)
    pooled_kind = group_by(all_gaps, lambda g: g.kind)
    pooled = bucket(all_gaps)
    recent = propose_recent_s(pooled["p90"])
    if args.json:
        print(json.dumps({"inputs": results,
                          "pooled": {"by_family": pooled_family, "by_client_kind": pooled_kind,
                                     "pooled": pooled, "proposed_recent_s": recent},
                          "proposed_recent_s": recent, "failures": failures}, indent=1, default=str))
        return 0
    for r in results:
        print(render("agent gaps - a reply's end to the same conversation's next request", r["source"],
                     r["window"], r["stats"], r["by_family"], r["by_kind"], r["pooled"],
                     propose_recent_s(r["pooled"]["p90"]), r["notes"]))
        print()
    head = ("pooled across the inputs - the proposed MEM-7 recent_s (D-027: one window for all families, the "
            "rounded p90 of mangonel + mortar)") if len(results) > 1 else \
        "pooled - the proposed MEM-7 recent_s"
    print(render(head, " + ".join(r["path"] for r in results), {}, {}, pooled_family, pooled_kind, pooled,
                 recent, failures and [f"{len(failures)} input(s) refused, above"] or []))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="PATH",
                    help="a server log (*.log) and/or a turn records JSONL; several may be given (mangonel's "
                         "and mortar's): each is measured over its own last --days, and the gaps pool for the "
                         "final numbers")
    ap.add_argument("--client-log", action="append", default=[], metavar="SERVER.LOG",
                    help="a server log to read client identities from (its new-conversation lines, "
                         "SAGUARO_LOG_CLIENT_META=1), for turn records inputs: the i-th --client-log pairs "
                         "with the i-th .jsonl given")
    ap.add_argument("--days", type=float, default=14.0,
                    help="the window's length in days, back from the newest gap's end in the data (default 14)")
    ap.add_argument("--family", help="the model family when the name does not say (a log's stem, a record's "
                                     "`model`)")
    ap.add_argument("--finish", help="only turns ending with these reasons (comma-separated: stop,length,error,"
                                     "cancel,disconnect); default: every reason")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)
    n_jsonl = sum(1 for p in args.paths if p.endswith(".jsonl"))
    if len(args.client_log) > n_jsonl:
        ap.error("every --client-log pairs with a turn records (.jsonl) input")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
