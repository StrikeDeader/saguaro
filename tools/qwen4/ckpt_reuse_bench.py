#!/usr/bin/env python3
"""tools/qwen4/ckpt_reuse_bench.py - the SAGUARO_CKPT_LIVE_REUSE workload (PLAN-ckpt-reuse-workload): the
agent-like replay that actually fires the switch's reuse path, against any --url, reporting from the engine's
log what the 12-12 07:06 PST A/B could not see.

WHY THIS SHAPE (the firing conditions, scratch/ckpt-reuse/NOTES-firing-conditions.md, step 1 of the plan):
the switch (engines/qfn/src/core/session_dir.cpp:142) reuses a turn save's checkpoint state when it is
byte-identical to the file's previous commit's live state (session_log.cpp:660-681) - which needs

  * the conversation to continue IN PLACE (the client returns every reply verbatim, reasoning included -
    a stripped history diverges and the reuse path never sees a match),
  * the previous turn's save to have LANDED before the next one is written.  The serve path's 120 s
    write-behind delay (generate.cpp:19504) drops a pending delta save when the conversation goes on
    first (cancel_turn's only_deltas, session_dir.cpp:608-627) - with the 12-12 A/B's 3-120 s pauses
    under that delay nothing ever matched and both arms wrote identical bytes.  The A/B arms must pin
    SAGUARO_TURN_SAVE_DELAY_S=0 (both arms) or run gaps longer than the delay,
  * a file to extend: the conversation's second turn save on (the first births it), and
  * the picked checkpoint to be the current message's message-start one (the default deepest pick;
    a turn of --prompt-cache-every's 16384+ fresh tokens or --prompt-cache-tail makes a deeper one
    the deepest - no reuse for that save).

and to SEE the effect it needs evictions, because the A/B's ckpt_use=0 counted takes-over
(generate.cpp:12835), not save-side reuse: 4-8 conversations on a 2-slot host are out of their slots
most of the time, so the returns are resumes (ckpt_use kind=ram/disk/slot) and the report can say both.

The replay: --convs (default 6, the plan's 4-8) conversations, one thread each, each --turns turns with a
uniform(--gap-min, --gap-max) s tool gap between them (default 20-60 s) - a long deterministic system
prompt, a tool-result-shaped user message per turn, every streamed request's time-to-first-token measured
client-side.  Same seed, same traffic for every arm.  History handling is the reuse-critical part: the
assistant reply is appended EXACTLY as answered (no stripping), so the next request re-renders the ids the
engine saved (REPORT-ckpt-usage, history 2f2ee357cd).

What it reports (the plan's four, from the engine log + the client's own clocks):

  * ckpt_use count - the engine's stderr lines "saguaro serve: ckpt_use kind=... sub=... tokens=... end=...
    gap=... age_s=... src=... serial=... rewind=..." (generate.cpp:12837) by kind and sub, and the server's
    "INFO sess_event=ckpt_use ... sess_why=..." lines (generate.cpp:25153/:25533/:25606) by why,
  * session-file MiB written - the turn save lines' "MiB written" and "MiB already in its file"
    (session_dir.cpp:697; the reuse figure IS "already in its file" growing / "written" dropping), the
    dropped/skipped/failed lines (session_dir.cpp:585-601/:664/:713), the "appended" lines
    (session_dir.cpp:751), and - with --sessions-dir - the folder's exact byte growth across the run,
  * TTFT p50/p90 per resume - the client's streamed first-content-delta time, first turns and resumes
    (turn > 1, the after-eviction returns) separately,
  * re-read tokens - the engine's own per-request figures: RDONE "new=" (generate.cpp:27385/:28228) and
    the batch path's BRA "prompt=/reused=" (generate.cpp:18497/:21664/:22520).

The log files are read whole and unscreened for time: give each arm a fresh log (a cardrun test copy's -
the house rule), the way the A/B commands in REPORT-ckpt-reuse-workload.md do.

    # dry run: the plan only, no HTTP
    /opt/llm/saguaro/.venv/bin/python tools/qwen4/ckpt_reuse_bench.py --url http://HOST:PORT --dry-run

    # a real run against a test copy (never a production port - the tool cannot tell them apart)
    /opt/llm/saguaro/.venv/bin/python tools/qwen4/ckpt_reuse_bench.py --url http://HOST:PORT \
        --engine-log out/engine.log --serve-log out/serve.log --sessions-dir out/sessions \
        --out out/run.json

    # re-report a finished run's recorded traffic over the logs (no HTTP)
    /opt/llm/saguaro/.venv/bin/python tools/qwen4/ckpt_reuse_bench.py --report-only --requests out/run.json \
        --engine-log out/engine.log --serve-log out/serve.log

stdlib only; no GPU, no server of its own - it only speaks HTTP to --url.  Exit: 0 clean, 1 a request
failed, 2 a bad shape."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ---------------------------------------------------------------- the replay's corpus (deterministic)

# agent-shaped system-prompt lines: the tool belt, the rules, the reporting shape - the same register the
# prior save-tuning replay's filler used, drawn deterministically per (conversation, turn) so every arm
# sees identical messages.
SYSTEM_LINES = [
    "You are a background worker on a job queue. Each turn: read the new instruction, do the step,",
    "report briefly, and stop. Never ask questions; the queue ends when the instruction says so.",
    "Tools available: fetch(url), shell(cmd), read(path), write(path, text), grep(pattern, path).",
    "A tool result arrives as the next user message; treat it as ground truth for the step.",
    "Report format: one line per action taken, then a status line ending in DONE or BLOCKED.",
    "Keep every answer under 200 words. No preamble, no restating the instruction.",
    "If a step fails twice, report BLOCKED with the error text and move to the next item.",
    "The queue is ordered by age; the oldest open item is always the next one to work.",
    "Summaries must name the item id, the action, and the outcome. Nothing else.",
    "Retries are allowed once per action; a second failure is final for that turn.",
]

FILLER = [
    "The batch finished; three items were retried and two moved on.",
    "Check the queue again - the upstream job left a partial result.",
    "Summarise what changed since the last turn and what is still open.",
    "The fetch returned 404; retry with the alternate mirror and note it.",
    "Write the result to the report file and continue with the next item.",
    "Two of the shards disagree; recompute the third and compare.",
    "The schedule slipped; pull the earlier window and re-run the check.",
    "List the pending items by age and pick the oldest for the next pass.",
    "The validator rejected the last entry; show the diff and fix it.",
    "Nothing new upstream; keep the loop alive and re-check in the next turn.",
    "Compress the intermediate files and free the temporary directory.",
    "The peer node timed out; fall back to the local copy and log the fallback.",
    "Draft the status line for the dashboard from this turn's numbers.",
    "The index rebuild is halfway; report progress and the remaining shards.",
    "Close the ticket if the check passes, otherwise attach the log and keep it open.",
    "Run the consistency scan over the last hour and report any drift.",
]


def filler(conv: int, turn: int, tokens: int, seed: int) -> str:
    """~tokens of deterministic agent-shaped filler (agent_replay.py's rule: ~1.33 tokens per word)."""
    rng = random.Random(seed * 1000003 + conv * 10007 + turn * 101)
    words = max(24, tokens * 3 // 4)
    out, n = [], 0
    while n < words:
        line = rng.choice(FILLER)
        out.append(line)
        n += len(line.split())
    return "\n".join(out)


def system_prompt(tokens: int, seed: int) -> str:
    """The long system prompt: the fixed lines, then filler up to ~tokens (the root every request shares -
    the engine's chain root, generate.cpp:26826-26837)."""
    head = " ".join(SYSTEM_LINES)
    need = max(0, tokens - len(head.split()) * 4 // 3)
    body = filler(0, 999, need, seed) if need > 0 else ""
    return head + ("\n\n" + body if body else "")


def tool_message(conv: int, turn: int, tokens: int, seed: int) -> str:
    """One turn's user message, tool-result shaped: the step's result header, then the filler."""
    return f"Tool result for item conv{conv}-step{turn} (exit 0):\n" + filler(conv, turn, tokens, seed)


def gap_schedule(convs: int, turns: int, gap_min: float, gap_max: float, seed: int) -> list:
    """Each conversation's gaps, drawn from the seed alone (the prior replay's rule: same seed, same
    traffic - one RNG per conversation, the gaps only).  [conv][turn-1] is the gap BEFORE that turn
    (turn 1 has none)."""
    out = []
    for conv in range(convs):
        rng = random.Random(seed * 1000 + conv)
        out.append([0.0] + [round(rng.uniform(gap_min, gap_max), 3) for _ in range(turns - 1)])
    return out


# ---------------------------------------------------------------- HTTP (stdlib only)

def completions_url(url: str) -> str:
    u = url.rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def base_url(url: str) -> str:
    u = url.rstrip("/")
    if u.endswith("/chat/completions"):
        u = u[:-len("/chat/completions")]
    if u.endswith("/v1"):
        u = u[:-3]
    return u


def stream_chat(url: str, body: dict, api_key: str | None, timeout: float,
                on_content) -> dict:
    """One streamed /v1/chat/completions request.  on_content(text_so_far) fires on every delta that
    carries content; the first call's time is the time-to-first-token (reasoning deltas - a delta with
    no content - do not count: TTFT is the first visible token's).  Returns
    {"text": ..., "ttft_s": ..., "total_s": ..., "error": ...}."""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(completions_url(url), data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "text/event-stream")
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
    first: list = []
    t0 = time.monotonic()
    text_parts: list = []
    err: str | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    err = str(chunk["error"])[:200]
                    break
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        if not first:
                            first.append(time.monotonic())
                        text_parts.append(piece)
                        on_content("".join(text_parts))
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        err = f"{type(e).__name__}: {e}"[:200]
    t1 = time.monotonic()
    return {"text": "".join(text_parts),
            "ttft_s": round((first[0] - t0) if first else (t1 - t0), 3),
            "total_s": round(t1 - t0, 3), "error": err}


def model_id(url: str, api_key: str | None) -> str | None:
    """The server's first model id (GET <base>/v1/models), or None when it does not answer (the request
    then goes without a "model" field)."""
    try:
        req = urllib.request.Request(base_url(url) + "/v1/models")
        if api_key:
            req.add_header("Authorization", "Bearer " + api_key)
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        models = data.get("data") or []
        if models and isinstance(models[0], dict):
            return models[0].get("id")
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        pass
    return None


# ---------------------------------------------------------------- the replay

def run_replay(args, gaps: list, model: str | None, on_request=None) -> dict:
    """The replay itself: args.convs conversations, one thread each, args.turns turns with the seeded gaps
    between them.  Every request streamed; the assistant reply appended EXACTLY as answered (the
    reuse-critical rule - no stripping).  A failed request ends that conversation (its history would
    diverge); the others go on.  Returns the per-request list and the aggregates."""
    sys_prompt = system_prompt(args.sys_tokens, args.seed)
    requests: list = []
    wall0 = time.monotonic()

    def one_conv(conv: int) -> None:
        hist = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Task {conv}: work the queue; report each turn. Begin."}]
        for turn in range(1, args.turns + 1):
            gap = gaps[conv][turn - 1]
            if turn > 1:
                time.sleep(gap)                     # the tool gap: the conversation is away, the delay's target
                hist.append({"role": "user", "content": tool_message(conv, turn, args.turn_tokens, args.seed)})
            body = {"messages": hist, "max_tokens": args.max_tokens, "temperature": 0, "stream": True}
            if model:
                body["model"] = model
            t_start = time.time()
            r = stream_chat(args.url, body, args.api_key, args.timeout, lambda _s: None)
            rec = {"conv": conv, "turn": turn, "resume": turn > 1, "gap_s": gap,
                   "t_start": round(t_start, 3), "t_end": round(t_start + r["total_s"], 3),
                   "ttft_s": r["ttft_s"], "total_s": r["total_s"], "chars": len(r["text"]),
                   "err": r["error"]}
            requests.append(rec)
            if r["error"]:
                if on_request:
                    on_request(rec)
                return                              # the conversation's history is broken: it stops here
            hist.append({"role": "assistant", "content": r["text"]})
            if on_request:
                on_request(rec)

    with ThreadPoolExecutor(max_workers=max(1, args.convs)) as pool:
        list(pool.map(one_conv, range(args.convs)))

    ok = [r for r in requests if not r["err"]]
    first = agg([r["ttft_s"] for r in ok if not r["resume"]])
    ret = agg([r["ttft_s"] for r in ok if r["resume"]])
    return {"url": args.url, "model": model, "convs": args.convs, "turns": args.turns,
            "gap_min": args.gap_min, "gap_max": args.gap_max, "seed": args.seed,
            "sys_tokens": args.sys_tokens, "turn_tokens": args.turn_tokens,
            "max_tokens": args.max_tokens,
            "wall_s": round(time.monotonic() - wall0, 1),
            "errors": sum(1 for r in requests if r["err"]),
            "first_ttft": first, "resume_ttft": ret, "requests": requests}


def _pct(sorted_vals: list, q: float) -> float:
    """Nearest-rank percentile (the house rule, agent_replay's _pct)."""
    if not sorted_vals:
        return 0.0
    i = max(0, min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def agg(vals: list) -> dict:
    s = sorted(vals)
    if not s:
        return {"n": 0, "p50": 0.0, "p90": 0.0, "max": 0.0, "mean": 0.0}
    return {"n": len(s), "p50": round(_pct(s, 0.50), 3), "p90": round(_pct(s, 0.90), 3),
            "max": round(s[-1], 3), "mean": round(sum(s) / len(s), 3)}


# ---------------------------------------------------------------- the log parsers (unit-tested)
# Every regex below mirrors the engine's own printf format string, cited per parser; the lines the
# fixtures carry are reconstructed from those format strings and the in-tree test fixtures that pin
# the same shapes (serve/test_qfn_engine_stats.py, serve/test_read_rate_beats.py,
# serve/test_qfn_perreq_stats.py) - the production log the plan names is outside the worktree.

# generate.cpp:12837 (stderr): saguaro serve: ckpt_use kind=<k> sub=<s> tokens=<n> end=<n> gap=<n>
#   age_s=<f> src=<src> serial=<id> rewind=<0|1>
CKPT_USE_RE = re.compile(
    r"saguaro serve: ckpt_use kind=(\S+) sub=(\S+) tokens=(-?\d+) end=(-?\d+) gap=(-?\d+) "
    r"age_s=(-?[\d.]+) src=(\S+) serial=(\d+) rewind=(\d+)")

# session_dir.cpp:697 via generate.cpp:19495 (stderr, "saguaro serve: session dir: " prefix):
# turn save (<label>): <n> tokens, <w> MiB written, <r> MiB already in its file, <h> MiB hashed,
#   <c> MiB compared with its file, <ms> ms in the background; the capture took the serve thread <ms> ms
#   [( (whole capture) | "")]
TURN_SAVE_RE = re.compile(
    r"turn save \(([^)]+)\): (\d+) tokens, (\d+) MiB written, (\d+) MiB already in its file, "
    r"(\d+) MiB hashed, (\d+) MiB compared with its file, ([\d.]+) ms in the background; "
    r"the capture took the serve thread ([\d.]+) ms( \(whole capture\))?")

# session_dir.cpp:585/:594/:472 (dropped), :664 (skipped), :713 (failed)
TURN_SAVE_BAD_RE = re.compile(r"turn save \(([^)]+)\) (dropped|skipped|failed): (.*)")

# session_dir.cpp:751 (appended <n> tokens: <w> MiB written, <r> MiB already in its file (<t> MiB) in
#   <s> s (<d> older file(s) of it dropped))
APPENDED_RE = re.compile(
    r"appended (\d+) tokens: (\d+) MiB written, (\d+) MiB already in its file \((\d+) MiB\) "
    r"in ([\d.]+) s \((\d+) older file")

# generate.cpp:27385/:28228 (stdout): RDONE rid=<n> new=<n> ms=<f> stage_ms=<f>
RDONE_RE = re.compile(r"RDONE rid=(-?\d+) new=(\d+) ms=([\d.]+) stage_ms=([\d.]+)")

# generate.cpp:18497/:21664/:22520 (stdout): BRA <slot> 1 prompt=<n> reused=<n> read_ms=<f> wait_ms=<f>
#   [stage_ms=<f>]
BRA_RE = re.compile(r"BRA (\d+) 1 prompt=(\d+) reused=(\d+) read_ms=([\d.]+) wait_ms=([\d.]+)")

# generate.cpp:14160/:25918/:25998/:27315 (stdout): PP <pos> <total> <ms> <tok/s> [new_read=<n>
#   [read_ms=<f>]] [rid=<n>] [stage_ms=<f>]
PP_RE = re.compile(r"PP (\d+) (\d+) ([\d.]+) ([\d.]+)(?: new_read=(\d+))?(?: read_ms=([\d.]+))?"
                   r"(?: rid=(-?\d+))?(?: stage_ms=([\d.]+))?")

# session_dir.cpp:1278 (stdout, "INFO " prefix): sess_event=<what> sess_tokens=<n> sess_bytes=<n>
#   sess_ms=<f> sess_why=<why> [extra key=value ...]
SESS_EVENT_RE = re.compile(r"INFO sess_event=(\S+)(.*)")

# generate.cpp:25153/:25533/:25606: the server's ckpt_use kinds (sess_why=rewind|disk_live|disk_ckpt|
#   slot_grid) - the same SESS_EVENT_RE covers them; qfn_engine.py:858-863's human line "restore used ..."
#   and :851-852's "saved ... after its turn ..." are counted as the prior A/B did.
HUMAN_RESTORE_RE = re.compile(r"restore used ")
HUMAN_TURN_SAVED_RE = re.compile(r"after its turn \(")
HUMAN_TURN_DROPPED_RE = re.compile(r"dropped the turn save")


def parse_ckpt_use(line: str) -> dict | None:
    m = CKPT_USE_RE.search(line)
    if not m:
        return None
    return {"kind": m.group(1), "sub": m.group(2), "tokens": int(m.group(3)), "end": int(m.group(4)),
            "gap": int(m.group(5)), "age_s": float(m.group(6)), "src": m.group(7),
            "serial": int(m.group(8)), "rewind": int(m.group(9)) == 1}


def parse_turn_save(line: str) -> dict | None:
    m = TURN_SAVE_RE.search(line)
    if not m:
        return None
    return {"label": m.group(1), "tokens": int(m.group(2)), "written_mib": int(m.group(3)),
            "reused_mib": int(m.group(4)), "hashed_mib": int(m.group(5)), "compared_mib": int(m.group(6)),
            "bg_ms": float(m.group(7)), "capture_ms": float(m.group(8)),
            "whole": bool(m.group(9))}


def parse_turn_save_bad(line: str) -> dict | None:
    m = TURN_SAVE_BAD_RE.search(line)
    if not m:
        return None
    return {"label": m.group(1), "what": m.group(2), "why": m.group(3)[:200]}


def parse_appended(line: str) -> dict | None:
    m = APPENDED_RE.search(line)
    if not m:
        return None
    return {"tokens": int(m.group(1)), "written_mib": int(m.group(2)), "reused_mib": int(m.group(3)),
            "file_mib": int(m.group(4)), "s": float(m.group(5)), "dropped_files": int(m.group(6))}


def parse_rdone(line: str) -> dict | None:
    m = RDONE_RE.search(line)
    if not m:
        return None
    return {"rid": int(m.group(1)), "new": int(m.group(2)), "ms": float(m.group(3)),
            "stage_ms": float(m.group(4))}


def parse_bra(line: str) -> dict | None:
    m = BRA_RE.search(line)
    if not m:
        return None
    return {"slot": int(m.group(1)), "prompt": int(m.group(2)), "reused": int(m.group(3)),
            "read_ms": float(m.group(4)), "wait_ms": float(m.group(5))}


def parse_pp(line: str) -> dict | None:
    m = PP_RE.search(line)
    if not m:
        return None
    return {"pos": int(m.group(1)), "total": int(m.group(2)), "ms": float(m.group(3)),
            "tok_s": float(m.group(4)),
            "new_read": int(m.group(5)) if m.group(5) is not None else None,
            "read_ms": float(m.group(6)) if m.group(6) is not None else None,
            "rid": int(m.group(7)) if m.group(7) is not None else None,
            "stage_ms": float(m.group(8)) if m.group(8) is not None else None}


def parse_sess_event(line: str) -> dict | None:
    m = SESS_EVENT_RE.search(line)
    if not m:
        return None
    what, rest = m.group(1), m.group(2)
    fields = dict(re.findall(r"(\w+)=(\S+)", rest))
    return {"what": what, **fields}


def _count_by(rows: list, key: str) -> dict:
    out: dict = {}
    for r in rows:
        k = str(r.get(key))
        out[k] = out.get(k, 0) + 1
    return out


def scan_engine_log(text: str) -> dict:
    """The engine log (stderr + stdout mixed, as a cardrun test copy's engine log is): the checkpoint
    uses, the turn saves and their MiB, the re-read tokens."""
    ckpt, saves, bads, appended, rdone, bra, pp = [], [], [], [], [], [], []
    for line in text.splitlines():
        if (r := parse_ckpt_use(line)) is not None:
            ckpt.append(r)
        elif (r := parse_turn_save(line)) is not None:
            saves.append(r)
        elif (r := parse_turn_save_bad(line)) is not None:
            bads.append(r)
        elif (r := parse_appended(line)) is not None:
            appended.append(r)
        elif (r := parse_rdone(line)) is not None:
            rdone.append(r)
        elif (r := parse_bra(line)) is not None:
            bra.append(r)
        elif (r := parse_pp(line)) is not None:
            pp.append(r)
    return {
        "ckpt_use": {"total": len(ckpt), "by_kind": _count_by(ckpt, "kind"), "by_sub": _count_by(ckpt, "sub"),
                     "gap_sum": sum(r["gap"] for r in ckpt), "lines": ckpt},
        "turn_save": {"saved": len(saves), "whole": sum(1 for r in saves if r["whole"]),
                      "written_mib": sum(r["written_mib"] for r in saves),
                      "reused_mib": sum(r["reused_mib"] for r in saves),
                      "hashed_mib": sum(r["hashed_mib"] for r in saves),
                      "compared_mib": sum(r["compared_mib"] for r in saves),
                      "dropped": sum(1 for r in bads if r["what"] == "dropped"),
                      "skipped": sum(1 for r in bads if r["what"] == "skipped"),
                      "failed": sum(1 for r in bads if r["what"] == "failed"),
                      "bad": bads, "lines": saves},
        "appended": {"n": len(appended), "written_mib": sum(r["written_mib"] for r in appended),
                     "reused_mib": sum(r["reused_mib"] for r in appended)},
        "reread": {"rdone_n": len(rdone), "rdone_new": sum(r["new"] for r in rdone),
                   "bra_n": len(bra), "bra_prompt": sum(r["prompt"] for r in bra),
                   "bra_reused": sum(r["reused"] for r in bra),
                   "bra_read": sum(r["prompt"] - r["reused"] for r in bra),
                   "pp_new_read": sum(r["new_read"] or 0 for r in pp)},
    }


def scan_serve_log(text: str) -> dict:
    """The server log (stdout): the sess_event= lines by what, the ckpt_use sess_why kinds, and the
    human lines the prior A/B counted (qfn_engine.py:851-863)."""
    events, human_restore, human_saved, human_dropped = [], 0, 0, 0
    for line in text.splitlines():
        if (r := parse_sess_event(line)) is not None:
            events.append(r)
        if HUMAN_RESTORE_RE.search(line):
            human_restore += 1
        if HUMAN_TURN_SAVED_RE.search(line):
            human_saved += 1
        if HUMAN_TURN_DROPPED_RE.search(line):
            human_dropped += 1
    by_what = _count_by(events, "what")
    ckpt_why = _count_by([e for e in events if e["what"] == "ckpt_use"], "sess_why")
    return {"events": by_what, "ckpt_use_why": ckpt_why,
            "ckpt_use": by_what.get("ckpt_use", 0),
            "turn_saved": by_what.get("turn_saved", 0),
            "turn_dropped": by_what.get("turn_dropped", 0),
            "turn_skipped": by_what.get("turn_skipped", 0),
            "restored": by_what.get("restored", 0),
            "parked": by_what.get("parked", 0),
            "human_restore_used": human_restore, "human_turn_saved": human_saved,
            "human_turn_dropped": human_dropped, "events_all": events}


def folder_bytes(path: str | None) -> int:
    """The session folder's bytes on disk now (the exact written figure: what the run left behind)."""
    if not path:
        return 0
    total = 0
    try:
        for p in Path(path).rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                continue
    except OSError:
        return 0
    return total


# ---------------------------------------------------------------- the report

def build_report(replay: dict | None, engine: dict | None, serve: dict | None,
                 folder_growth_mib: float | None) -> dict:
    """The plan's four figures in one dict: ckpt_use count, session-file MiB written, TTFT p50/p90 per
    resume, re-read tokens."""
    rep: dict = {}
    if replay:
        rep["requests"] = {"n": len(replay["requests"]), "errors": replay["errors"],
                           "wall_s": replay["wall_s"]}
        rep["ttft_first"] = replay["first_ttft"]
        rep["ttft_resume"] = replay["resume_ttft"]
    if engine:
        ts = engine["turn_save"]
        rep["ckpt_use"] = engine["ckpt_use"]["total"]
        rep["ckpt_use_by_kind"] = engine["ckpt_use"]["by_kind"]
        rep["ckpt_use_by_sub"] = engine["ckpt_use"]["by_sub"]
        rep["ckpt_use_gap_sum"] = engine["ckpt_use"]["gap_sum"]
        rep["session_mib_written"] = ts["written_mib"] + engine["appended"]["written_mib"]
        rep["session_mib_already_in_file"] = ts["reused_mib"] + engine["appended"]["reused_mib"]
        rep["session_mib_hashed"] = ts["hashed_mib"]
        rep["session_mib_compared"] = ts["compared_mib"]
        rep["turn_save"] = {k: ts[k] for k in ("saved", "whole", "dropped", "skipped", "failed")}
        rep["turn_save_dropped_skipped_failed"] = (ts["dropped"], ts["skipped"], ts["failed"])
        rep["reread_tokens"] = {"rdone_new": engine["reread"]["rdone_new"],
                                "rdone_n": engine["reread"]["rdone_n"],
                                "bra_read": engine["reread"]["bra_read"],
                                "bra_prompt": engine["reread"]["bra_prompt"],
                                "bra_reused": engine["reread"]["bra_reused"],
                                "bra_n": engine["reread"]["bra_n"],
                                "pp_new_read": engine["reread"]["pp_new_read"]}
    if serve:
        rep["serve"] = {k: serve[k] for k in ("ckpt_use", "ckpt_use_why", "turn_saved", "turn_dropped",
                                              "turn_skipped", "restored", "parked", "human_restore_used",
                                              "human_turn_saved", "human_turn_dropped")}
    if folder_growth_mib is not None:
        rep["folder_growth_mib"] = folder_growth_mib
    return rep


def print_report(rep: dict) -> None:
    print()
    if "requests" in rep:
        r = rep["requests"]
        print(f"requests: {r['n']} ({r['errors']} error(s)) over {r['wall_s']:.0f} s")
        for name in ("ttft_first", "ttft_resume"):
            t = rep.get(name)
            if t:
                print(f"  {name:<12} n={t['n']:>3}  p50 {t['p50']:>8.2f} s  p90 {t['p90']:>8.2f} s  "
                      f"max {t['max']:>8.2f} s")
    if "ckpt_use" in rep:
        kinds = " ".join(f"{k}={v}" for k, v in sorted(rep.get("ckpt_use_by_kind", {}).items()))
        subs = " ".join(f"{k}={v}" for k, v in sorted(rep.get("ckpt_use_by_sub", {}).items()))
        print(f"ckpt_use: {rep['ckpt_use']}  ({kinds})  ({subs})  gap_sum={rep['ckpt_use_gap_sum']}")
    if "session_mib_written" in rep:
        ts = rep.get("turn_save", {})
        print(f"session-file MiB written: {rep['session_mib_written']}  "
              f"(already in its file: {rep['session_mib_already_in_file']}, hashed: "
              f"{rep['session_mib_hashed']}, compared: {rep['session_mib_compared']})")
        print(f"turn saves: {ts.get('saved', 0)} landed ({ts.get('whole', 0)} whole), "
              f"{ts.get('dropped', 0)} dropped, {ts.get('skipped', 0)} skipped, {ts.get('failed', 0)} failed")
    if "reread_tokens" in rep:
        rr = rep["reread_tokens"]
        print(f"re-read tokens: RDONE new={rr['rdone_new']} over {rr['rdone_n']} request(s); "
              f"BRA read={rr['bra_read']} (prompt {rr['bra_prompt']} - reused {rr['bra_reused']}, "
              f"n={rr['bra_n']}); PP new_read sum={rr['pp_new_read']}")
    if "serve" in rep:
        s = rep["serve"]
        why = " ".join(f"{k}={v}" for k, v in sorted(s["ckpt_use_why"].items()))
        print(f"serve log: sess_event ckpt_use={s['ckpt_use']} ({why})  turn_saved={s['turn_saved']} "
              f"turn_dropped={s['turn_dropped']} restored={s['restored']} parked={s['parked']}  "
              f"(human: restore used {s['human_restore_used']}, after its turn {s['human_turn_saved']})")
    if "folder_growth_mib" in rep:
        print(f"session folder growth: {rep['folder_growth_mib']:.1f} MiB (exact, on disk)")
    if "session_mib_already_in_file" in rep:
        print("the reuse's own figure: 'already in its file' GROWING and 'written' DROPPING per turn "
              "save on the SAGUARO_CKPT_LIVE_REUSE=1 arm vs the control - the ckpt_use count only says "
              "the resumes happened (it counts takes-over, not save-side reuse).")


# ---------------------------------------------------------------- the CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tools/qwen4/ckpt_reuse_bench.py",
                                 description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None,
                    help="the server's base URL (http://HOST:PORT; /v1 and /chat/completions are "
                         "completed).  A test copy's port - never a production one.")
    ap.add_argument("--model", default=None, help="the model id (default: the server's first)")
    ap.add_argument("--api-key-file", default=None, help="a file holding the API key (never printed)")
    ap.add_argument("--convs", type=int, default=6, help="conversations at once (the plan: 4-8 on a "
                                                         "2-slot host)")
    ap.add_argument("--turns", type=int, default=4, help="turns per conversation")
    ap.add_argument("--gap-min", type=float, default=20.0, help="the shortest tool gap (s)")
    ap.add_argument("--gap-max", type=float, default=60.0, help="the longest tool gap (s)")
    ap.add_argument("--sys-tokens", type=int, default=2000, help="the long system prompt, in ~tokens")
    ap.add_argument("--turn-tokens", type=int, default=400, help="each turn's tool-result message, in ~tokens")
    ap.add_argument("--max-tokens", type=int, default=256, help="each answer's cap")
    ap.add_argument("--seed", type=int, default=11, help="the replay's seed: same seed, same traffic")
    ap.add_argument("--timeout", type=float, default=600.0, help="one request's timeout (s)")
    ap.add_argument("--engine-log", default=None, help="the engine log to parse after the run "
                                                       "(fresh per arm)")
    ap.add_argument("--serve-log", default=None, help="the server log to parse after the run (stdout)")
    ap.add_argument("--sessions-dir", default=None, help="the session folder: its exact byte growth is "
                                                         "measured across the run")
    ap.add_argument("--out", default=None, help="write the whole result (traffic + report) here")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only; no HTTP, no files")
    ap.add_argument("--report-only", action="store_true",
                    help="skip the replay: take the recorded traffic from --requests (a previous run's "
                         "--out) and only parse the logs and report")
    ap.add_argument("--requests", default=None, help="with --report-only: the recorded traffic's JSON")
    return ap


def validate(a) -> str | None:
    if a.dry_run:
        return None
    if a.report_only:
        if not a.requests:
            return "--report-only needs --requests (a previous run's --out JSON)"
        return None
    if not a.url:
        return "--url is needed (or --dry-run / --report-only --requests ...)"
    return None


def check_shape(a) -> str | None:
    if a.convs < 1 or a.convs > 64:
        return f"--convs must be 1..64 (got {a.convs})"
    if a.turns < 2:
        return f"--turns must be >= 2 (got {a.turns}; one turn never reaches a turn save's reuse)"
    if a.gap_min < 0 or a.gap_max < a.gap_min:
        return f"--gap-min/--gap-max must be 0 <= min <= max (got {a.gap_min}/{a.gap_max})"
    if a.sys_tokens < 1 or a.turn_tokens < 1 or a.max_tokens < 1:
        return "token sizes must be positive"
    return None


def print_plan(a, gaps: list, model: str | None) -> None:
    print("the plan (dry run - nothing sent):")
    print(f"  server:      {a.url or '(not set)'}  ->  {completions_url(a.url) if a.url else '?'}")
    print(f"  model:       {model or '(the server\'s first, fetched at run time)'}")
    print(f"  traffic:     {a.convs} conversations x {a.turns} turns, one thread each, seed {a.seed}")
    print(f"  system:      ~{a.sys_tokens} tokens (the shared root); each turn's tool-result message "
          f"~{a.turn_tokens} tokens; each answer capped at {a.max_tokens} tokens, temperature 0, streamed")
    print(f"  tool gaps:   uniform({a.gap_min:g}, {a.gap_max:g}) s before every turn after the first, "
          f"drawn from the seed alone:")
    for conv, row in enumerate(gaps):
        print(f"    conv {conv:>2}: " + "  ".join(f"{g:g}s" for g in row[1:]))
    n = a.convs * a.turns
    resume = a.convs * (a.turns - 1)
    print(f"  requests:    {n} ({resume} resumes - turn > 1, the after-eviction returns), "
          f"wall >= ~{max(sum(row[1:]) for row in gaps):.0f} s of gaps alone")
    print(f"  history:     every reply appended EXACTLY as answered (reasoning included) - a stripped "
          f"history diverges and the reuse path never fires")
    print(f"  the switch:  SAGUARO_CKPT_LIVE_REUSE is the SERVER's env (both arms of an A/B pin "
          f"SAGUARO_TURN_SAVE_DELAY_S=0 so the previous turn's save lands - see the module docstring); "
          f"this tool only speaks HTTP and reads the logs")
    print(f"  reports:     ckpt_use count (by kind/sub + sess_why), session-file MiB written / already "
          f"in its file / hashed / compared, TTFT p50/p90 first vs resume, re-read tokens (RDONE new / "
          f"BRA prompt-reused), folder growth with --sessions-dir")
    print(f"  logs:        engine-log={a.engine_log or '(none)'}  serve-log={a.serve_log or '(none)'}  "
          f"sessions-dir={a.sessions_dir or '(none)'}  out={a.out or '(none)'}")


def main(argv: list) -> int:
    a = build_parser().parse_args(argv[1:])
    err = validate(a) or check_shape(a)
    if err:
        print(f"bad shape: {err}", file=sys.stderr)
        return 2
    gaps = gap_schedule(a.convs, a.turns, a.gap_min, a.gap_max, a.seed)
    api_key = None
    if a.api_key_file:
        try:
            api_key = Path(a.api_key_file).read_text(encoding="utf-8").strip()
        except OSError as e:
            print(f"cannot read --api-key-file: {e}", file=sys.stderr)
            return 2

    if a.dry_run:
        print_plan(a, gaps, a.model)
        return 0

    replay = None
    if a.report_only:
        try:
            loaded = json.loads(Path(a.requests).read_text(encoding="utf-8"))
            replay = loaded.get("replay", loaded) if isinstance(loaded, dict) else loaded
        except (OSError, json.JSONDecodeError) as e:
            print(f"cannot read --requests: {e}", file=sys.stderr)
            return 2
    else:
        a.api_key = api_key
        model = a.model or model_id(a.url, api_key)
        fol0 = folder_bytes(a.sessions_dir)
        replay = run_replay(a, gaps, model,
                            on_request=lambda r: print(
                                f"  conv {r['conv']:>2} turn {r['turn']}/{a.turns}"
                                f"{' (resume)' if r['resume'] else ''}: ttft {r['ttft_s']:.2f} s"
                                + (f"  ERR {r['err']}" if r["err"] else ""), flush=True))
        if a.sessions_dir:
            growth = folder_bytes(a.sessions_dir) - fol0
            replay["_folder_growth_mib"] = round(growth / (1 << 20), 1)

    engine = serve = None
    if a.engine_log:
        try:
            engine = scan_engine_log(Path(a.engine_log).read_text(encoding="utf-8", errors="replace"))
        except OSError as e:
            print(f"cannot read --engine-log: {e}", file=sys.stderr)
            return 2
    if a.serve_log:
        try:
            serve = scan_serve_log(Path(a.serve_log).read_text(encoding="utf-8", errors="replace"))
        except OSError as e:
            print(f"cannot read --serve-log: {e}", file=sys.stderr)
            return 2

    rep = build_report(replay, engine, serve,
                       replay.get("_folder_growth_mib") if replay else None)
    print_report(rep)

    if a.out:
        payload = {"replay": replay, "report": rep}
        try:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
            print(f"wrote {a.out}")
        except OSError as e:
            print(f"cannot write --out: {e}", file=sys.stderr)
            return 2
    return 1 if (replay and replay.get("errors")) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))