#!/usr/bin/env python3
"""tools/card_tests/interactive_beside.py - short interactive requests measured beside agent traffic (1.4.1).

One server is to answer short voice / camera requests while agents work; this tool measures BOTH sides before
anyone changes a setup.  It talks to a RUNNING server at --url over HTTP only - stdlib only, no engine, no GPU,
no third-party package - through the one client the card tools share (picture_beside.Client); it starts and stops
nothing.  The API key (--key-file) rides only in the headers and is never printed.

The interactive side: short prompts (~200-800 tokens, the fixed set below, optionally --picture FILE on every
request), one every --every seconds, at --priority (high / normal / low, the request's own "priority" field);
--n caps the prompts a phase sends (the default 0 sends for the whole phase, cycling the set).  Per request: the
time to the first token, the tok/s after it and the total time; the report gives median, p90 and worst of each.
Errors and 503s are counted in the report, not hidden.

The agent side: --agents 0|1|2 streams, each at --agent-priority, each looping one long answer (its decode tok/s)
and one long prompt read (--read-tokens, a NEW prompt every time: the server's read speed, timings'
prompt_per_second).

One run is three phases in order - interactive alone, agents alone, both - each phase's length an option
(--phase-seconds for all three, --interactive-seconds / --agents-seconds / --both-seconds to single one out;
the default 70 s each keeps the total under the plan's 4 minutes).  A phase's end cuts whatever is still in
flight (the tool closes its own requests' connections; the server reads the drop as the client going away and
cancels its own work), and so does Ctrl-C - the run then stops cleanly, reports what it has and still writes its
JSON (exit 130).

The server's settings that matter - the model, its version, the context, its slots (conversations at once),
whether pictures are served - are recorded from /health and /metrics into the run's JSON and the report header.
Only those named settings are kept: never the API key, never anyone's prompts or conversation contents (which
the request history and conversation rows carry).

    interactive_beside.py --url http://127.0.0.1:8093 [--key-file F]
                          [--n 0] [--every 5] [--picture FILE] [--priority high]
                          [--agents 1] [--agent-priority low] [--read-tokens 60000]
                          [--phase-seconds 70] [--interactive-seconds S] [--agents-seconds S] [--both-seconds S]
                          [--out run.json] [--thinking off] [--ready-timeout 120] [--request-timeout 300]
    interactive_beside.py --compare A.json B.json [--compare-out C.json]

Exit: 0 clean, 1 some requests errored (a 4xx/5xx - counted in the report), 2 a refusal (bad arguments, no
server), 130 interrupted (Ctrl-C - the partial run is still written; a Ctrl-C while the server is still starting
up has no partial run to write, and says so).  The card run (the manager's): a TEST COPY
of the model's config on a spare port (tools/card_tests/cardrun.py's write_test_config, or the server already
up), then this tool pointed at it: --url http://127.0.0.1:<port> --out scratch/interactive.json.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import picture_beside as PB   # noqa: E402  (the one HTTP client: its Client, its filler, its wait_ready)

# The fixed set of short interactive prompts (the plan: "~200-800 tokens, fixed set in the tool").  Each is a
# voice-shaped question over deterministic filler sized into the range (~4 characters a token, the same filler
# picture_beside's checks use, so the set is fixed and reproducible without a tokenizer).
SHORT_PROMPTS = (
    ("What is the weather like outside right now? Answer in one short sentence.", 220),
    ("Remind me to stretch my back in ten minutes, and say it again when the time comes.", 300),
    ("Summarise the passage above for me as if I were five years old, in three sentences.", 420),
    ("I am hosting six people for dinner on Saturday; suggest a simple plan for the evening.", 540),
    ("Read the passage above and tell me the three most important facts it gives, one per line.", 660),
    ("Write a short poem about the season described above, then name its mood in one word.", 780),
)

PRIORITY_WORDS = ("high", "normal", "low")

# The picture formats --picture FILE may carry (the mime the data URL gets).
PICTURE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                ".webp": "image/webp", ".bmp": "image/bmp"}


# --------------------------------------------------------------------------------------------- the prompts

def picture_part(path: str) -> dict:
    """The OpenAI image part for a picture FILE on disk (the mime from its extension; the bytes go as a data URL,
    as picture_beside sends its own - no upload route, no temp file)."""
    p = Path(path)
    mime = PICTURE_MIME.get(p.suffix.lower(), "application/octet-stream")
    return {"type": "image_url",
            "image_url": {"url": f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()}}


def interactive_body(model: str, i: int, picture: str | None, priority: str | None, max_tokens: int,
                     thinking_on: bool = False) -> dict:
    """One interactive request's body: prompt i of the fixed set (cycled), the picture in front of it when given,
    the priority the plan's --priority asks for (the request's own field - R122's queue level), and the thinking
    the plan's --thinking asks for (off unless it says on - the shared client's own convention, picture_beside.py)."""
    question, target = SHORT_PROMPTS[i % len(SHORT_PROMPTS)]
    text = PB.filler(target, f"voice-{i}") + "\n" + question
    content = [{"type": "text", "text": text}]
    if picture:
        content.insert(0, picture_part(picture))
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "temperature": 0, "max_tokens": max_tokens, "stream": True,
            **(PB.THINK_OFF_KWARGS if not thinking_on else PB.THINK_ON_KWARGS)}
    if priority:
        body["priority"] = priority
    return body


# --------------------------------------------------------------------------------------------- one request

def measure_stream(client: PB.Client, body: dict, stop=None) -> dict:
    """Send one streaming request and measure it: ttft (send -> first token), tok/s after the first token, total
    (send -> end).  An HTTP error answer is the record's error (its status carried as `status`); a stop event
    closing the connection marks the record `cut` (the server cancels its own request on the drop).  Never raises
    for a refused request - the caller counts.  A record with fewer than two tokens has tok_s None, not 0.0 - one
    token carries no rate, and 0.0 would drag the summaries' worst (min) down to nothing."""
    res = {"t_sent": time.monotonic(), "t_first": None, "t_end": None, "tokens": 0, "text": [],
           "finish": None, "usage": {}, "timings": None, "error": None, "status": None, "cut": False}
    try:
        for line in client.post_stream("/v1/chat/completions", body, stop=stop):
            ln = line.strip()
            if not ln.startswith("data:"):
                continue
            payload = ln[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except ValueError:
                continue
            if isinstance(d.get("error"), dict):        # an error envelope mid-stream (the server's own words)
                res["error"] = str((d["error"] or {}).get("message") or "error in the stream")[:300]
                break
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            tok = delta.get("content") or delta.get("reasoning_content") or ""
            now = time.monotonic()
            if tok:
                res["tokens"] += 1
                if res["t_first"] is None:
                    res["t_first"] = now
                res["text"].append(tok)
            if ch.get("finish_reason"):
                res["finish"] = ch["finish_reason"]
            if isinstance(d.get("usage"), dict):
                res["usage"] = d["usage"]
            if isinstance(d.get("timings"), dict):
                res["timings"] = d["timings"]
    except PB.Refused as e:
        res["error"] = str(e)[:300]
        res["status"] = getattr(e, "status", None)
    except PB.StreamClosed:
        # The stream ended with a stop set.  That is only a cut when the answer never finished: a stream that had
        # already carried its finish_reason completed on its own and the stop merely raced it (a phase ending as
        # the last answer lands) - calling that a cut would drop a whole answer out of the ok statistics.
        if res["finish"] is None:
            res["error"] = "cut by this tool"
            res["cut"] = True
    except Exception as e:                                             # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    res["t_end"] = time.monotonic()
    res["text"] = "".join(res["text"])
    if res["t_first"] is not None:
        res["ttft"] = res["t_first"] - res["t_sent"]
        span = res["t_end"] - res["t_first"]
        res["tok_s"] = (res["tokens"] - 1) / span if res["tokens"] >= 2 and span > 0 else None
    else:
        res["ttft"] = None
        res["tok_s"] = None
    res["total"] = res["t_end"] - res["t_sent"]
    return res


# --------------------------------------------------------------------------------------------- the numbers

def percentile(values: list, q: float):
    """The q percentile, nearest rank (the smallest value at or above which the share q of the samples lies)."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def summarise(values: list, worst: str = "max") -> dict:
    """median / p90 / worst of the samples ("max" for a time, "min" for a rate); Nones when there are none.
    Rounded to 3 decimals - the JSON and the text report show the same figures."""
    if not values:
        return {"median": None, "p90": None, "worst": None, "n": 0}
    pick = max if worst == "max" else min
    return {"median": round(percentile(values, 0.5), 3), "p90": round(percentile(values, 0.9), 3),
            "worst": round(pick(values), 3), "n": len(values)}


def side_stats(recs: list, kind: str | None = None) -> dict:
    """One side's figures over its records: the counts (requests / errors / cut) with the error list, then the
    summaries of the requests that answered.  `kind` keeps only the records of that workload (the agent side's
    "answer" and "read"); None takes them all."""
    if kind is not None:
        recs = [r for r in recs if r.get("kind") == kind]
    bad = [r for r in recs if r["error"] and not r["cut"]]
    ok = [r for r in recs if not r["error"]]
    out = {"requests": len(recs), "errors": len(bad), "cut": len([r for r in recs if r["cut"]]),
           "error_list": [{"status": r["status"], "why": (r["error"] or "")[:160]} for r in bad]}
    out["ttft_s"] = summarise([r["ttft"] for r in ok if r.get("ttft") is not None])
    out["tok_s"] = summarise([r["tok_s"] for r in ok if r.get("tok_s") is not None], worst="min")
    out["total_s"] = summarise([r["total"] for r in ok if r.get("total") is not None])
    out["records"] = [{k: v for k, v in r.items() if k != "text"} for r in recs]
    return out


# --------------------------------------------------------------------------------------------- the interactive side

def run_interactive(client: PB.Client, opts, model: str, stop, deadline: float | None = None) -> list:
    """The interactive side: prompts of the fixed set (cycled), one every --every seconds (a slot missed while
    the previous answer still runs is taken as soon as it ends - the cadence never doubles up), at --priority,
    until `stop` (a Ctrl-C or the phase's end cutting the streams) or `deadline` (the phase's budget); --n caps
    the prompts when it is above 0 (the default 0 sends for the whole phase)."""
    records = []
    t0 = time.monotonic()
    i = 0
    while not stop.is_set():
        if opts.n > 0 and i >= opts.n:
            break
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            break
        delay = (t0 + i * opts.every) - now
        if delay > 0:
            wait = delay
            if deadline is not None:
                wait = min(wait, max(0.0, deadline - now))
            if stop.wait(wait):
                break
            if deadline is not None and time.monotonic() >= deadline:
                break
        body = interactive_body(model, i, opts.picture, opts.priority, opts.interactive_max_tokens,
                                thinking_on=opts.thinking == "on")
        records.append(measure_stream(client, body, stop=stop))
        i += 1
    return records


def report_side(name: str, st: dict, lines: list) -> None:
    """One side's block in the text report: the counts, the error lines (grouped), then median / p90 / worst."""
    lines.append(f"{name}: {st['requests']} requests, {st['errors']} errors, {st['cut']} cut")
    for (_status, why), n in _group_errors(st["error_list"]).items():
        lines.append(f"  error x{n}: {why}")          # the HTTP code rides in `why` for an error answer
    for label in ("ttft_s", "tok_s", "total_s"):
        s = st[label]
        if s["n"]:
            lines.append(f"  {label:8s} median {s['median']:.3f}   p90 {s['p90']:.3f}   worst {s['worst']:.3f}"
                         f"   (n={s['n']})")
        else:
            lines.append(f"  {label:8s} none answered")


def _group_errors(error_list: list) -> dict:
    from collections import Counter
    return Counter((e["status"], e["why"]) for e in error_list)


# --------------------------------------------------------------------------------------------- the agent side

# The agent workloads' asks: a long answer over a short prompt, and a long prompt read whose own answer is one
# word (the read is the workload; the answer only ends it).
ANSWER_ASK = ("Write a detailed, flowing essay of at least five hundred words about the passage above. "
              "Do not use lists.")
READ_ASK = "Reply with the single word: ready."


def agent_body(model: str, kind: str, seed: str, opts, priority: str | None) -> dict:
    """One agent request's body.  kind "answer": a short prompt and --agent-answer-tokens of answer (the decode
    workload).  kind "read": a --read-tokens prompt and a one-word answer (the read workload); `seed` differs
    every request, so every read really is a NEW prompt (the plan's "--read-tokens 60000, a new prompt every
    time").  The thinking follows --thinking, off unless it says on."""
    think = PB.THINK_OFF_KWARGS if opts.thinking != "on" else PB.THINK_ON_KWARGS
    if kind == "answer":
        text = PB.filler(400, seed) + "\n" + ANSWER_ASK
        max_tokens = opts.agent_answer_tokens
    else:
        text = PB.filler(opts.read_tokens, seed) + "\n" + READ_ASK
        max_tokens = opts.read_answer_tokens
    body = {"model": model, "messages": [{"role": "user",
                                          "content": [{"type": "text", "text": text}]}],
            "temperature": 0, "max_tokens": max_tokens, "stream": True, **think}
    if priority:
        body["priority"] = priority
    return body


def read_speed_of(rec: dict):
    """A read record's tokens per second: the server's own figure (timings' prompt_per_second - what the engine
    read and how long it took) when it reports one, else the client's own estimate - the prompt over the time to
    the first token.  The estimate carries the wait, so it is never above the server's figure; None when neither
    is there."""
    if rec.get("error"):
        return None
    timings = rec.get("timings") or {}
    value = timings.get("prompt_per_second")
    if isinstance(value, (int, float)):
        return float(value)
    usage = rec.get("usage") or {}
    prompt = usage.get("prompt_tokens")
    ttft = rec.get("ttft")
    if isinstance(prompt, int) and prompt > 0 and ttft:
        return prompt / ttft
    return None


def agent_worker(client: PB.Client, opts, model: str, halt, stop, records: list, k: int,
                 tag: str = "", deadline: float | None = None) -> None:
    """One agent stream: the long answer and the long prompt read, back to back, until `halt` is set (the
    interactive side ended / the phase ended) or `deadline` passes.  Stream k starts on the answer when k is even
    and on the read when odd, so with two agents both workloads are in flight from the start.  A `stop` closing
    the streams marks the request in flight cut - the server cancels it on the dropped connection.  `tag` (the
    phase's name) keeps every read's prompt distinct across the run's phases, so a later phase never re-reads a
    prompt the server's cache may still hold from an earlier one."""
    kind = "answer" if k % 2 == 0 else "read"
    n = 0
    while not stop.is_set() and not halt.is_set():
        if deadline is not None and time.monotonic() >= deadline:
            break
        seed = f"agent-{tag}-{opts.agents}-{k}-{n}"
        body = agent_body(model, kind, seed, opts, opts.agent_priority)
        rec = measure_stream(client, body, stop=stop)
        rec["kind"] = kind
        if kind == "read":
            rec["read_tokens"] = opts.read_tokens
        records.append(rec)
        kind = "read" if kind == "answer" else "answer"
        n += 1


def agent_stats(recs: list) -> dict:
    """The agent side's figures: the counts over all its requests, then the answer workload's (decode tok/s,
    ttft, total) and the read workload's (read speed, ttft), each with its own error accounting."""
    out = {"requests": len(recs),
           "errors": len([r for r in recs if r["error"] and not r["cut"]]),
           "cut": len([r for r in recs if r["cut"]]),
           "error_list": [{"status": r["status"], "why": (r["error"] or "")[:160]}
                          for r in recs if r["error"] and not r["cut"]]}
    out["answer"] = side_stats(recs, kind="answer")
    reads = side_stats(recs, kind="read")
    speeds = [s for s in (read_speed_of(r) for r in recs
                          if r.get("kind") == "read" and not r["error"]) if s is not None]
    reads["read_tok_s"] = summarise(speeds, worst="min")
    out["read"] = reads
    return out


def report_agents(st: dict, lines: list) -> None:
    """The agent side's block in the text report: the counts, the error lines, then the answer's decode tok/s
    and the read's read speed - the two figures the plan asks for."""
    lines.append(f"agents: {st['requests']} requests, {st['errors']} errors, {st['cut']} cut")
    for (_status, why), n in _group_errors(st["error_list"]).items():
        lines.append(f"  error x{n}: {why}")
    a = st["answer"]
    lines.append(f"  answer: {a['requests']} requests")
    for label in ("tok_s", "ttft_s", "total_s"):
        s = a[label]
        if s["n"]:
            lines.append(f"    {label:10s} median {s['median']:.3f}   p90 {s['p90']:.3f}   "
                         f"worst {s['worst']:.3f}   (n={s['n']})")
        else:
            lines.append(f"    {label:10s} none answered")
    r = st["read"]
    lines.append(f"  read: {r['requests']} requests")
    s = r["read_tok_s"]
    if s["n"]:
        lines.append(f"    {'read_tok_s':10s} median {s['median']:.3f}   p90 {s['p90']:.3f}   "
                     f"worst {s['worst']:.3f}   (n={s['n']})")
    else:
        lines.append(f"    {'read_tok_s':10s} none answered")
    s = r["ttft_s"]
    if s["n"]:
        lines.append(f"    {'ttft_s':10s} median {s['median']:.3f}   p90 {s['p90']:.3f}   "
                     f"worst {s['worst']:.3f}   (n={s['n']})")


# --------------------------------------------------------------------------------------------- the phases

# The plan's three phases in one run, in order: the interactive side alone, the agent side alone, and the two
# beside each other.  A phase with no active side (the agents' with --agents 0) is skipped.
PHASE_NAMES = ("interactive", "agents", "both")


def phase_active(opts, name: str) -> bool:
    """Whether the phase has anything to send: the interactive phase always (the interactive side is there);
    the agents' and both' phases need --agents above 0 - with no agents, "both" is the interactive phase again."""
    if name == "interactive":
        return True
    return opts.agents > 0


def phase_seconds(opts, name: str) -> float:
    """The phase's length: its own option (--interactive-seconds & co) when given, --phase-seconds otherwise."""
    v = getattr(opts, f"{name}_seconds")
    return float(opts.phase_seconds if v is None else v)


def _deadline_cutter(phase_stop, deadline: float) -> None:
    """Set the phase's stop at its deadline: the cut every request still in flight takes (the tool closes its own
    connections; the server cancels its own work on the drop), and the end of every waiting loop."""
    left = deadline - time.monotonic()
    if left > 0 and phase_stop.wait(left):
        return                                   # a Ctrl-C set it first
    phase_stop.set()


def run_phase(client: PB.Client, opts, model: str, name: str, budget: float, run_stop,
              state: dict) -> dict:
    """One phase of the run: the active side(s) for `budget` seconds.  A deadline cutter sets the phase's stop at
    the budget's end, which cuts whatever is still in flight; a Ctrl-C sets the run's stop and the same phase
    stop (the handler in main), ending the phase at once.  Returns the phase's records and figures."""
    phase_stop = threading.Event()
    state["phase_stop"] = phase_stop
    t0 = time.monotonic()
    deadline = t0 + budget
    threading.Thread(target=_deadline_cutter, args=(phase_stop, deadline), daemon=True,
                     name=f"{name}-deadline").start()
    agent_records, threads = [], []
    halt = threading.Event()
    interactive_records = []
    if phase_active(opts, "agents") and name in ("agents", "both"):
        for k in range(opts.agents):
            th = threading.Thread(target=agent_worker, daemon=True, name=f"agent{k}",
                                  args=(client, opts, model, halt, phase_stop, agent_records, k, name))
            th.start()
            threads.append(th)
    if name in ("interactive", "both"):
        interactive_records = run_interactive(client, opts, model, phase_stop, deadline=deadline)
        halt.set()                    # the interactive side is done: the agents start no more
    for th in threads:
        # the agents' loops end on the phase stop the cutter sets (or the Ctrl-C); give a cut request its moment
        th.join(timeout=max(0.0, deadline - time.monotonic()) + 10.0)
    ph = {"name": name, "budget_s": budget, "wall_s": round(time.monotonic() - t0, 2),
          "interrupted": run_stop.is_set()}
    ph["interactive"] = side_stats(interactive_records) if name in ("interactive", "both") else None
    ph["agents"] = agent_stats(agent_records) if (phase_active(opts, "agents")
                                                  and name in ("agents", "both")) else None
    return ph


# --------------------------------------------------------------------------------------------- the comparison

# The phases in the order the comparison prints them (any other phase a run carries follows).
COMPARE_PHASES = ("interactive", "agents", "both")


def phase_metrics(ph) -> dict:
    """One phase's figures as a flat {metric: value} for the side-by-side: the interactive side's ttft / tok-s /
    total medians-p90-worst and its error/cut counts, the agents' answer decode tok/s and read read_tok_s, and
    the counts.  A figure the run does not carry (a phase or side it did not run) is simply absent."""
    m = {}
    it = ph.get("interactive")
    if it:
        for stat in ("ttft_s", "tok_s", "total_s"):
            for agg in ("median", "p90", "worst"):
                v = it[stat][agg]
                if v is not None:
                    m[f"interactive.{stat}.{agg}"] = v
        m["interactive.requests"] = it["requests"]
        m["interactive.errors"] = it["errors"]
        m["interactive.cut"] = it["cut"]
    ag = ph.get("agents")
    if ag:
        for agg in ("median", "p90", "worst"):
            v = ag["answer"]["tok_s"][agg]
            if v is not None:
                m[f"agents.answer.tok_s.{agg}"] = v
            v = ag["read"]["read_tok_s"][agg]
            if v is not None:
                m[f"agents.read.read_tok_s.{agg}"] = v
        m["agents.requests"] = ag["requests"]
        m["agents.errors"] = ag["errors"]
        m["agents.cut"] = ag["cut"]
    return m


def _fmt(v):
    """A figure for the table: a float trimmed, an int as-is, a missing figure as an em dash."""
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def compare_runs(a_path: str, a: dict, b_path: str, b: dict):
    """Two runs side by side (the plan's --compare): one line per metric per phase, A's and B's figures and the
    difference B - A - for people, plus the JSON document.  A phase or side one run did not carry shows a dash
    rather than a guess."""
    lines = ["interactive_beside compare",
             f"  A: {a_path}  (model {a.get('model')}, {a.get('url')})",
             f"  B: {b_path}  (model {b.get('model')}, {b.get('url')})"]
    result = {"tool": "interactive_beside_compare", "schema": 1,
              "a": {"path": a_path, "model": a.get("model"), "url": a.get("url"), "phases": {}},
              "b": {"path": b_path, "model": b.get("model"), "url": b.get("url"), "phases": {}},
              "compare": {}}
    a_phases = {p.get("name"): p for p in a.get("phases", [])}
    b_phases = {p.get("name"): p for p in b.get("phases", [])}
    names = [n for n in COMPARE_PHASES if n in a_phases or n in b_phases]
    names += [n for n in a_phases if n not in names]
    names += [n for n in b_phases if n not in names]
    for name in names:
        ma = phase_metrics(a_phases[name]) if name in a_phases else {}
        mb = phase_metrics(b_phases[name]) if name in b_phases else {}
        result["a"]["phases"][name] = ma
        result["b"]["phases"][name] = mb
        keys = list(ma) + [k for k in mb if k not in ma]
        comp = {}
        lines.append("")
        lines.append(f"phase {name}:")
        lines.append(f"  {'metric':32} {'A':>12} {'B':>12} {'B-A':>12}")
        for k in keys:
            va, vb = ma.get(k), mb.get(k)
            diff = round(vb - va, 3) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            comp[k] = {"a": va, "b": vb, "diff": diff}
            sd = "-" if diff is None else f"{diff:+g}"
            lines.append(f"  {k:32} {_fmt(va):>12} {_fmt(vb):>12} {sd:>12}")
        result["compare"][name] = comp
    return lines, result


def run_compare(opts) -> int:
    """The --compare mode: read two run JSONs, print them side by side, write the comparison's JSON."""
    a_path, b_path = opts.compare
    docs = {}
    for label, path in (("A", a_path), ("B", b_path)):
        try:
            docs[label] = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"interactive_beside: cannot read {label} ({path}): {e}", file=sys.stderr)
            return 2
        if docs[label].get("tool") != "interactive_beside" or "phases" not in docs[label]:
            print(f"interactive_beside: {label} ({path}) is not an interactive_beside run - refusing",
                  file=sys.stderr)
            return 2
    lines, result = compare_runs(a_path, docs["A"], b_path, docs["B"])
    print("\n".join(lines), flush=True)
    out = Path(opts.compare_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"interactive_beside: JSON {out}", flush=True)
    return 0


# --------------------------------------------------------------------------------------------- the entry

def record_server_settings(client: PB.Client) -> dict:
    """The server's settings that matter for this run, read from /health and /metrics: the model, its version,
    the context window, the conversations it answers at once (its slots - what decides whether the interactive
    side and the agents truly contend) and whether pictures are served.

    Only these named settings are kept.  /health and /metrics also carry the API key's presence, the last engine
    log line, the recent request history and the conversation rows - other people's prompts and keys ride in
    those - so nothing but the whitelist below is ever recorded (the plan: never keys or prompts of others)."""
    out: dict = {}
    try:
        code, health = client.get("/health")
        if code == 200 and isinstance(health, dict):
            out["model"] = health.get("model")
            out["version"] = health.get("version")
            out["max_context"] = health.get("max_context")
            out["images"] = health.get("images")
            out["model_label"] = health.get("model_label")
            out["model_quant"] = health.get("model_quant")
            caps = health.get("capabilities")
            if isinstance(caps, dict):
                out["slots"] = caps.get("parallel")        # the conversations at once
                out["engine"] = caps.get("engine")
                if out.get("max_context") is None:
                    out["max_context"] = caps.get("max_context")
    except PB.Refused:
        pass                                               # a server without /health: the rest may still answer
    try:
        code, metrics = client.get("/metrics")
        if code == 200 and isinstance(metrics, dict):
            eng = metrics.get("engine")
            if isinstance(eng, dict):                      # the engine section only - never the request history
                out["model"] = out.get("model") or eng.get("model")
                out["version"] = out.get("version") or eng.get("saguaro_version")
                if out.get("max_context") is None:
                    out["max_context"] = eng.get("max_context")
    except PB.Refused:
        pass
    return {k: v for k, v in out.items() if v is not None}


def load_key(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="interactive_beside.py", description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="", help="the running server, e.g. http://127.0.0.1:8093 "
                                              "(required to measure; --compare A B needs no server)")
    ap.add_argument("--key-file", default="", help="a file holding the server's API key (sent, never printed)")
    ap.add_argument("--n", type=int, default=0,
                    help="the interactive side's prompts per phase (default 0: send for the whole phase, "
                         "cycling the fixed set)")
    ap.add_argument("--every", type=float, default=5.0, help="seconds between the interactive prompts (default 5)")
    ap.add_argument("--picture", default="", help="a picture FILE sent with every interactive prompt")
    ap.add_argument("--priority", choices=PRIORITY_WORDS, default="high",
                    help="the interactive requests' queue priority (default high)")
    ap.add_argument("--interactive-max-tokens", type=int, default=256,
                    help="the interactive answers' max_tokens (default 256)")
    ap.add_argument("--agents", type=int, choices=(0, 1, 2), default=0,
                    help="agent streams beside the interactive prompts (default 0)")
    ap.add_argument("--agent-priority", choices=PRIORITY_WORDS, default="low",
                    help="the agent requests' queue priority (default low)")
    ap.add_argument("--read-tokens", type=int, default=60000,
                    help="the agent read workload's prompt size in tokens (default 60000)")
    ap.add_argument("--agent-answer-tokens", type=int, default=512,
                    help="the agent answer workload's max_tokens (default 512)")
    ap.add_argument("--read-answer-tokens", type=int, default=16,
                    help="the agent read workload's one-word answer max_tokens (default 16)")
    ap.add_argument("--phase-seconds", type=float, default=70.0,
                    help="each phase's length in s (default 70; the three phases then total 210 s, under the "
                         "plan's 4 minutes)")
    ap.add_argument("--interactive-seconds", type=float, default=None,
                    help="the interactive phase's length in s (default: --phase-seconds)")
    ap.add_argument("--agents-seconds", type=float, default=None,
                    help="the agents phase's length in s (default: --phase-seconds)")
    ap.add_argument("--both-seconds", type=float, default=None,
                    help="the both phase's length in s (default: --phase-seconds)")
    ap.add_argument("--thinking", choices=("off", "on"), default="off", help="the model's thinking (default off)")
    ap.add_argument("--out", default="scratch/interactive_beside/run.json",
                    help="the run's JSON (default %(default)s)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None,
                    help="two run JSONs to print side by side (e.g. today's 9B vs the shared model); no server "
                         "is contacted in this mode")
    ap.add_argument("--compare-out", default="scratch/interactive_beside/compare.json",
                    help="the comparison's JSON (default %(default)s)")
    ap.add_argument("--ready-timeout", type=float, default=120.0, help="the /health wait in s (default 120)")
    ap.add_argument("--request-timeout", type=float, default=300.0, help="one request's limit in s (default 300)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    opts = parse_args(argv)
    if opts.compare:
        return run_compare(opts)
    if not opts.url:
        print("interactive_beside: refusing - --url is required to measure (or use --compare A B)",
              file=sys.stderr)
        return 2
    if opts.n < 0:
        print("interactive_beside: refusing - --n must be 0 (the whole phase) or more", file=sys.stderr)
        return 2
    if opts.every <= 0:
        print("interactive_beside: refusing - --every must be more than 0", file=sys.stderr)
        return 2
    if opts.picture and not Path(opts.picture).is_file():
        print(f"interactive_beside: refusing - --picture {opts.picture} is not a file", file=sys.stderr)
        return 2
    key = ""
    if opts.key_file:
        try:
            key = load_key(opts.key_file)
        except OSError as e:
            print(f"interactive_beside: cannot read --key-file {opts.key_file}: {e}", file=sys.stderr)
            return 2
    client = PB.Client(opts.url, key, opts.request_timeout)
    try:
        try:
            health = PB.wait_ready(client, opts.ready_timeout)
        except PB.Refused as e:
            print(f"interactive_beside: refusing - {e}", file=sys.stderr)
            return 2
        model = str(health.get("model") or "") or client.model_id()
        if not model:
            print("interactive_beside: refusing - the server named no model (/health, /v1/models)", file=sys.stderr)
            return 2
        # The plan's fifth piece: the server's settings that matter, recorded from /health and /metrics (model, slots,
        # version ...) - never keys or prompts of others.  Said up front and carried in the run's JSON.
        server = record_server_settings(client)
    except KeyboardInterrupt:
        # A Ctrl-C before the handler goes in (below) still has to leave cleanly: no request is in flight here, so
        # there is nothing to cancel - just say so and exit 130 like an interrupted run does, no traceback.
        print("interactive_beside: interrupted before the first request - nothing to cancel", file=sys.stderr)
        return 130
    # The phases' budgets, said up front: the plan wants the default total under 4 minutes.
    active = [n for n in PHASE_NAMES if phase_active(opts, n)]
    budgets = {n: phase_seconds(opts, n) for n in active}
    total = sum(budgets.values())
    slots = server.get("slots")
    lines = [f"interactive_beside: {opts.url} - model {model}, context {health.get('max_context') or '?'}, "
             f"version {server.get('version') or '?'}, slots {slots if slots is not None else '?'}",
             "phases: " + ", ".join(f"{n} {budgets[n]:g} s" for n in active) + f" (total {total:g} s)"]
    if total > 240:
        lines.append(f"note: the phases add up to {total:g} s - over the plan's 4-minute default")
    run_stop = threading.Event()
    state: dict = {"phase_stop": None}

    def on_signal(signum, frame):
        """Ctrl-C (or a supervisor's TERM): end the current phase at once - its stop cuts the requests in
        flight, the server cancels its own work on the dropped connections - and stop after this phase."""
        run_stop.set()
        ps = state.get("phase_stop")
        if ps is not None:
            ps.set()

    old_handlers = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    t0 = time.monotonic()
    phases = []
    try:
        for name in active:
            if run_stop.is_set():
                break
            phases.append(run_phase(client, opts, model, name, budgets[name], run_stop, state))
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)
    interrupted = run_stop.is_set()
    for ph in phases:
        lines.append(f"phase {ph['name']} ({ph['budget_s']:g} s budget, ran {ph['wall_s']:.1f} s"
                     f"{', interrupted' if ph['interrupted'] else ''}):")
        sub = []
        if ph["interactive"] is not None:
            report_side("interactive", ph["interactive"], sub)
        if ph["agents"] is not None:
            report_agents(ph["agents"], sub)
        lines.extend("  " + s for s in sub)
    lines.append(f"interactive_beside: {'interrupted, partial run' if interrupted else 'done'} in "
                 f"{time.monotonic() - t0:.0f} s")
    print("\n".join(lines), flush=True)
    errored = sum((ph["interactive"] or {}).get("errors", 0) + (ph["agents"] or {}).get("errors", 0)
                  for ph in phases)
    out = Path(opts.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tool": "interactive_beside", "schema": 2, "url": opts.url, "model": model,
                               "server": server, "options": vars(opts),
                               "wall_s": round(time.monotonic() - t0, 2),
                               "interrupted": interrupted, "phases": phases}, indent=1), encoding="utf-8")
    print(f"interactive_beside: JSON {out}", flush=True)
    if interrupted:
        return 130
    return 1 if errored else 0


if __name__ == "__main__":
    sys.exit(main())