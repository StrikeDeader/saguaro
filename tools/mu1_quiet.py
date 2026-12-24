#!/usr/bin/env python3
"""tools/mu1_quiet.py - the MU-1 reconcile at quiet points (PLAN-p3-mu1-quiet-point): the Mac's method, in the
tree, as the stock P3 exit tool's own (tools/p3_exit.py generates the mu1-reconcile scenario around it).

The method (the manager's ruling 12-20, recorded in the Mac's REPORT-mac-mu-fixes section 6 as the deviation
from the first method - the one that read the ledger and the footprint whenever the step came):
  * a point is read only at a QUIET moment: QUIET_S (8) seconds with no arena or K/V movement in the engine log
    (a give that RAN, a regrow, a refill, a give-way, a K/V growth or give-back - gives that ran, never asks
    posted: the MAC NOTE's warn storm posts mem.pressure_mac_give every 2 s while the drain declines, and
    counting a posted ask as movement would void every point) AND the external footprint steady within 64 MiB
    over 3 s - the footprint check catches a refill still reading past its log line.  8 s is two whole report
    cycles (2 x 2.75 s) after the last movement plus margin.  The wait is bounded (240 s); a point with no
    quiet moment FAILs.
  * at each quiet point the external phys_footprint is taken against the ledger's total, the same 256 MiB bar as
    before, AND the engine's same-instant gap (saguaro_reconcile_footprint_gap_bytes - footprint - ledger, taken
    at one instant in the engine's own report) is recorded as agreeing with the external one within 64 MiB, so
    the in-engine figure is itself verified.
  * during movement (each long conversation) the engine's gap is sampled every 5 s and EVERY sample must be
    within 256 MiB - the check during movement.

The ledger is the engine's 2 s report (made in up to ~0.75 s), so it is up to ~2.75 s old when /metrics serves
it, while the arena moves GBs a second (a 14 GB regrow lands in 0.3 s and its refill reads for seconds after) -
which is why the point is only read at a quiet moment and the engine's own same-instant gap carries the movement.

The pure parts (the quiet wait, the two verdicts, the /metrics reads) take their feeds injected - the log text,
the footprint figure, the ledger, the engine gap, sleep and now are callables/values - so tools/test_p3_exit.py
pins them against fake metrics/footprint feeds with no server, no card and no ssh.  The CLI below wires the real
feeds (the install's /metrics over http with the config's key, never printed, the host's footprint tool over the
engine's pid, the engine's log) for the scenario script tools/p3_exit.py generates; its exit code is the phase's
verdict and every phase prints its sample after the SAMPLE marker for the run's results file.

    python tools/mu1_quiet.py point --config C --port 8091 --log L --pid P --name at-load
    python tools/mu1_quiet.py moving-verdict --out gap-A.txt --tol-mib 256

stdlib only: the module runs on the Mac under the install's own venv python, wherever the scenario runs it.
"""
from __future__ import annotations

import argparse
import datetime
import json
import random
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

# The bars and the timing (the manager's ruling; the same bars at the quiet points as before).
MU1_TOL_MIB = 256        # the ledger's total vs the external phys_footprint at the quiet points, and every
                         # engine-gap sample during movement (the scenario's bar, unchanged)
MU1_AGREE_MIB = 64       # the engine's same-instant gap must agree with the external diff within this
MU1_QUIET_S = 8          # quiet: no arena or K/V movement in the engine log for this many seconds
                         # (two whole report cycles, 2 x 2.75 s, after the last movement, plus margin)
MU1_STEADY_MIB = 64      # the external footprint steady within this over the settle window
MU1_SETTLE_S = 3         # the footprint's steady window; then one more report before the point is read
MU1_MAXWAIT_S = 240      # a point waits at most this long for a quiet moment; none FAILs the point
MU1_MOVE_EVERY_S = 5     # the engine's gap sample period during movement (the scenario's watcher)
MU1_NEVER = 1e9          # (the sentinel for "no movement line ever": p3lib's quiet's own)

# A movement line: a give that RAN (mem.unified_give - the drain's), a regrow, a refill, a give-way, a K/V
# growth or give-back, a coalesce, a clear, a kv_yield, a held prompt's buffers.  A POSTED ASK is not movement:
# mem.pressure_mac_give is the line the monitor posts when it asks (pressure.hpp), which the drain may decline
# (unified_drain.hpp's gates) - the MAC NOTE (PLAN-p3-mu1-quiet-point): macOS can sit in warn posting asks
# every 2 s that the drain declines, and counting posted asks would void every quiet point.  (p3lib-mufix.py's
# quiet counted the posted ask too - the pre-note method the note corrects; the ran give's mem.unified_give
# line covers the give that actually moved the arena.)
MOVE_RE = re.compile(r"mem\.unified_(give|coalesce|clear|regrow|kv_yield)|gave back|"
                     r"grew back|refills its|gave way|K/V .*(grew|gave back)|hold a prompt's buffers")
ARENA_RE = re.compile(r"(?:expert arena|the arena is) ([0-9.]+) GB")
TS_FMT = "%Y-%m-%d %H:%M:%S.%f"        # the engine log's line head (p3lib's quiet parses ln[:23] with it)

# The external footprint's own command (the kernel's phys_footprint - task_vm_info, the figure the engine's
# MEM-3 reconcile names): the host's footprint tool over the engine's pid.
FOOTPRINT_CMD_DEFAULT = "footprint -p {pid} -f bytes --noCategories"


# --------------------------------------------------------------------------- the pure parts (the tests pin them)
def last_move_ts(text, fmt: str = TS_FMT):
    """The timestamp of the last movement line in the engine log's text (the line's own head timestamp), or
    None when the log carries no movement line at all."""
    t = None
    for ln in (text or "").splitlines():
        if MOVE_RE.search(ln):
            try:
                t = datetime.datetime.strptime(ln[:23], fmt).timestamp()
            except ValueError:
                pass
    return t


def quiet_wait(read_log, read_footprint, sleep, now, quiet_s: float, maxwait_s: float,
               steady_mib: float, settle_s: float) -> dict:
    """Wait for a quiet moment (p3lib-mufix.py's quiet, in shape): quiet_s with no movement line in the engine
    log AND the external footprint steady within steady_mib over settle_s (the last movement unchanged across
    the window - a movement that starts during the check restarts it).  Bounded at maxwait_s.  The feeds are
    injected: read_log() -> the log's text, read_footprint() -> MiB or None, sleep/now.  -> the quiet dict."""
    t0 = now()
    while now() - t0 < maxwait_s:
        lm = last_move_ts(read_log())
        age = now() - lm if lm is not None else MU1_NEVER
        if age < quiet_s:
            sleep(min(quiet_s - age, 5) + 0.2)
            continue
        a = read_footprint()
        sleep(settle_s)
        b = read_footprint()
        lm2 = last_move_ts(read_log())
        if a is not None and b is not None and abs(a - b) < steady_mib and lm2 == lm:
            waited = now() - t0
            return {"quiet": True, "waited": round(waited, 1),
                    "last_move_age": round(waited - (lm - t0), 1) if lm is not None else None}
        sleep(1)
    return {"quiet": False, "waited": round(now() - t0, 1)}


def point_verdict(ledger_mib, footprint_mib, engine_gap_mib, quiet: bool,
                  tol_mib: float, agree_mib: float) -> tuple:
    """The quiet point's rule (the manager's ruling): the point is read at a quiet moment; the ledger's total
    against the external phys_footprint within tol_mib (the bar as before); and the engine's same-instant gap
    (footprint - ledger) agrees with the external diff (ledger - footprint) within agree_mib, so the in-engine
    figure is itself verified - a missing gap is a missing agreement, a FAIL.  -> (ok, detail)."""
    if not quiet:
        return False, ("the point never reached a quiet moment (no movement-free stretch with the footprint "
                       "steady) - a point read under movement is void")
    if footprint_mib is None:
        return False, "the external footprint could not be read (the footprint command failed or no engine pid)"
    if ledger_mib is None:
        return False, ("the ledger could not be read - /metrics carries no mem section and no engine parts "
                       "(the build does not report the ledger yet)")
    diff = ledger_mib - footprint_mib
    if abs(diff) > tol_mib:
        return False, (f"ledger {ledger_mib:.0f} MiB vs phys_footprint {footprint_mib:.0f} MiB: diff "
                       f"{diff:+.0f} MiB is past the {tol_mib} MiB bound")
    if engine_gap_mib is None:
        return False, ("the engine reports no saguaro_reconcile_footprint_gap_bytes - the point cannot record "
                       "the engine's gap agreeing with the external one")
    agree = -engine_gap_mib - diff
    if abs(agree) > agree_mib:
        return False, (f"the engine's gap ({engine_gap_mib:+.1f} MiB) disagrees with the external diff "
                       f"({diff:+.0f} MiB) by {agree:+.0f} MiB (bound {agree_mib} MiB)")
    return True, (f"ledger {ledger_mib:.0f} MiB, phys_footprint {footprint_mib:.0f} MiB, diff {diff:+.0f} MiB "
                  f"(bound {tol_mib} MiB); the engine's gap agrees within {agree_mib} MiB ({agree:+.0f})")


def moving_verdict(samples: list, tol_mib: float) -> tuple:
    """The check during movement (the manager's ruling): the engine's same-instant gap sampled every
    MU1_MOVE_EVERY_S while a long conversation runs; EVERY sample within tol_mib and at least one taken.
    -> (ok, detail)."""
    if not samples:
        return False, ("no engine-gap samples were taken during the movement - the check during movement was "
                       "not driven (or the build reports no saguaro_reconcile_footprint_gap_bytes)")
    worst = max(samples, key=abs)
    bad = [s for s in samples if abs(s) > tol_mib]
    if bad:
        return False, (f"{len(bad)} of {len(samples)} engine-gap samples are past {tol_mib} MiB "
                       f"(worst {worst:+.1f} MiB)")
    return True, (f"engine gap samples {len(samples)}, past {tol_mib} MiB: 0, worst {worst:+.1f} MiB")


def parse_gap(body):
    """The engine's same-instant reconcile gap in MiB off a /metrics body: the value under any key whose path
    carries 'reconcile_footprint_gap' (the engine section's saguaro_reconcile_footprint_gap_bytes - p3lib's
    gap's own walk), bytes to MiB; None when the body carries none."""
    found = []

    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, p + "." + str(k))
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, p + f"[{i}]")
        elif "reconcile_footprint_gap" in p:
            found.append(o)

    walk(body)
    if not found:
        return None
    try:
        return round(float(found[0]) / 2**20, 1)
    except (TypeError, ValueError):
        return None


def parse_ledger(body) -> tuple:
    """-> (total_mib, rows).  The mem section first ({device: {owner: bytes}} - the engine's own ledger report,
    the overhead rows included); else the gpu_map's engine parts with vision_own (the Metal engine's MU-1
    Ledger's older ride, p3lib's fallback).  The unit is the body's own: MiB when the total is already small.
    (None, {}) when neither is there."""
    mem = body.get("mem") if isinstance(body, dict) else None
    if mem:
        rows = {f"{o}@{dev}": round(b / 2**20, 1) for dev, owners in mem.items() for o, b in owners.items()}
        return round(sum(rows.values()), 1), rows
    eng = ("weights", "kv", "act", "prompt", "tp", "drafter", "pool", "helper")
    rows, tot = {}, 0
    for g in (body.get("gpu_map") or []) if isinstance(body, dict) else []:
        p = g.get("parts") or {}
        for k in eng:
            rows[f"{k}@{g.get('dev')}"] = p.get(k, 0)
            tot += p.get(k, 0)
        tot += g.get("vision_own", 0) or 0
        rows[f"vision_own@{g.get('dev')}"] = g.get("vision_own", 0)
    if not rows:
        return None, {}
    unit = 1 if tot < 10**7 else 2**20        # (MiB already, or bytes - p3lib's own)
    return round(tot / unit, 1), rows


def parse_step_facts(body) -> dict:
    """The P3 exit's metric reads off a /metrics body (p3lib's metrics' own walk): every value whose path
    carries grow_stall or step_host_seconds, by path."""
    out = {}

    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, p + "." + str(k))
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, p + f"[{i}]")
        elif any(n in p for n in ("grow_stall", "step_host_seconds")):
            out[p] = o

    walk(body)
    return out


def take_point(name, *, read_log, read_footprint, read_ledger, read_gap, sleep, now,
               quiet_s: float = MU1_QUIET_S, maxwait_s: float = MU1_MAXWAIT_S,
               steady_mib: float = MU1_STEADY_MIB, settle_s: float = MU1_SETTLE_S,
               tol_mib: float = MU1_TOL_MIB, agree_mib: float = MU1_AGREE_MIB) -> dict:
    """One quiet point, end to end (the method's heart, with every feed injected): wait for the quiet moment,
    one more report (settle_s), read the ledger, the external footprint and the engine's gap, judge.
    -> the sample dict (kind "point"), ok and detail included."""
    q = quiet_wait(read_log, read_footprint, sleep, now, quiet_s, maxwait_s, steady_mib, settle_s)
    sleep(settle_s)                       # one more report after the footprint settled (the scenario's own 3 s)
    ledger_mib, rows = read_ledger()
    footprint_mib = read_footprint()
    engine_gap_mib = read_gap()
    ok, detail = point_verdict(ledger_mib, footprint_mib, engine_gap_mib, q["quiet"], tol_mib, agree_mib)
    diff = (ledger_mib - footprint_mib) if (ledger_mib is not None and footprint_mib is not None) else None
    return {"kind": "point", "name": name, "ok": ok, "detail": detail,
            "ledger_mib": ledger_mib, "footprint_mib": footprint_mib,
            "diff_mib": round(diff, 1) if diff is not None else None,
            "engine_gap_mib": engine_gap_mib,
            "agree_mib": round(-engine_gap_mib - diff, 1)
            if (engine_gap_mib is not None and diff is not None) else None,
            "tol_mib": tol_mib, "agree_bound_mib": agree_mib, "quiet": q, "rows": rows}


def arena_now(text):
    """The arena's latest size in GB off the engine log's text (the scenario's arena_now), or None."""
    last = None
    for m in ARENA_RE.finditer(text or ""):
        last = float(m.group(1))
    return last


# --------------------------------------------------------------------------- the real feeds (the CLI's wiring)
def read_key(cfg: str) -> str:
    """The config's api_key (p3lib's key()'s shape: a string, or the first of a list), or "" - read here and
    sent as x-api-key, never printed."""
    try:
        with open(cfg, encoding="utf-8") as f:
            v = json.load(f).get("api_key")
    except (OSError, ValueError):
        return ""
    return v if isinstance(v, str) else (v[0] if isinstance(v, list) and v else "")


def http_json(url: str, key: str, body=None, timeout: float = 30, method: str | None = None):
    """-> (status, parsed body).  The config's key as x-api-key (the server also takes Authorization: Bearer);
    the request's own shape is p3lib's req()."""
    h = {"Content-Type": "application/json"}
    if key:
        h["x-api-key"] = key
    r = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                               headers=h, method=method or ("POST" if body is not None else "GET"))
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read() or b"{}")


def footprint_mib(pid, cmd: str = FOOTPRINT_CMD_DEFAULT):
    """The external phys_footprint in MiB: the host's footprint tool over the engine's pid (the "Footprint:"
    figure in bytes); None when it cannot be read (no pid, no such tool, no answer)."""
    if not pid:
        return None
    try:
        p = subprocess.run(shlex.split(cmd.format(pid=pid)), capture_output=True, text=True, timeout=60)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    for ln in (p.stdout or "").splitlines():
        f = ln.split()
        for i, t in enumerate(f[:-1]):
            if t == "Footprint:":
                try:
                    return float(f[i + 1]) / 2**20
                except ValueError:
                    return None
    return None


WORDS = ("river stone ledger arena copper violet harbor lantern meadow quartz signal orbit cedar falcon "
         "marble tundra beacon prism willow ember canyon glacier saddle thistle cobalt juniper").split()


def filler(tag: str, approx_tokens: int) -> str:
    """The scenario's filler log (p3lib's own: ~34 tokens a line on the Qwen4 tokenizer, seeded by the tag so
    the conversation is unique but reproducible)."""
    rnd = random.Random(tag)
    lines, n = [], 0
    i = 0
    while n < approx_tokens:
        ws = " ".join(rnd.choice(WORDS) for _ in range(12))
        lines.append(f"[{tag}-{i}] record {rnd.randint(10000, 99999)}: {ws}.")
        n += 34          # (measured: ~34 tokens a line on the Qwen4 tokenizer)
        i += 1
    return "\n".join(lines)


# --------------------------------------------------------------------------- the subcommands (the scenario's phases)
def cmd_up(a) -> int:
    """Wait until /v1/models answers with the key (p3lib's up); prints "up"."""
    key = read_key(a.config)
    url = f"http://127.0.0.1:{a.port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < a.timeout:
        try:
            s, d = http_json(url, key, timeout=5)
            if s == 200 and d.get("data"):
                print("up")
                return 0
        except Exception:
            pass
        time.sleep(5)
    print("not up")
    return 1


def _chat(a, content: str, max_tokens: int, timeout: float, needle: bool) -> int:
    key = read_key(a.config)
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
    body = {"model": "x", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "stream": False, "reasoning_effort": "low"}
    t0 = time.time()
    try:
        s, d = http_json(url, key, body=body, timeout=timeout)
    except Exception as e:
        print(json.dumps({"error": str(e)[:300]}))
        return 1
    u = d.get("usage") or {}
    tm = d.get("timings") or {}
    out = {"status": s, "secs": round(time.time() - t0, 1), "prompt_tokens": u.get("prompt_tokens"),
           "completion_tokens": u.get("completion_tokens"), "decode_tps": tm.get("predicted_per_second"),
           "prefill_tps": tm.get("prompt_per_second"), "cache_n": tm.get("cache_n")}
    if needle:
        out["needle_ok"] = ("KESTREL-4417" in
                            (((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""))
    print(json.dumps(out))
    return 0 if s == 200 else 1


def cmd_chat(a) -> int:
    """One conversation of ~TOKENS prompt tokens (p3lib's chat: the needle in the filler, asked at the end)."""
    content = ("Note first: the vault code is KESTREL-4417.\n\nBelow is a log. Read it, then answer the two "
               "questions at the end in one short sentence.\n\n"
               + filler(a.tag, a.tokens)
               + "\n\nQuestions: (1) which tag prefix do the records above use? (2) what is the vault code "
                 "given at the very start? Answer briefly.")
    return _chat(a, content, 400, 3600, True)


def cmd_fresh(a) -> int:
    """A short fresh chat (p3lib's fresh); prints its JSON with the decode tok/s."""
    return _chat(a, "Write a short story (about 250 words) about a lighthouse keeper who finds a message in a "
                    "bottle.", 400, 600, False)


def _metrics(a):
    return http_json(f"http://127.0.0.1:{a.port}/metrics", read_key(a.config), timeout=30)[1]


def cmd_metrics(a) -> int:
    try:
        print(json.dumps(parse_step_facts(_metrics(a))))
    except Exception as e:
        print(json.dumps({"error": str(e)[:300]}))
        return 1
    return 0


def cmd_ledger(a) -> int:
    try:
        body = _metrics(a)
    except Exception as e:
        print(json.dumps({"source": "none", "total_mib": None, "rows": {}, "error": str(e)[:300]}))
        return 1
    total, rows = parse_ledger(body)
    src = "mem" if (isinstance(body, dict) and body.get("mem")) else ("gpu_map.parts" if rows else "none")
    print(json.dumps({"source": src, "total_mib": total, "rows": rows}))
    return 0


def cmd_gap(a) -> int:
    try:
        g = parse_gap(_metrics(a))
    except Exception:
        g = None
    if a.raw:
        print("" if g is None else g)      # the watcher's own line shape: the number, or nothing
    else:
        print(json.dumps({"gap_mib": g}))
    return 0


def cmd_clear(a) -> int:
    """POST /v1/cache/clear (the drop; the scenario runs it with SAGUARO_CACHE_CLEAR_API=1)."""
    try:
        s, d = http_json(f"http://127.0.0.1:{a.port}/v1/cache/clear", read_key(a.config), body={}, timeout=60)
        print(json.dumps({"status": s, "answer": d}))
    except Exception as e:
        print(json.dumps({"error": str(e)[:300]}))
    return 0


def cmd_point(a) -> int:
    """One quiet point (the method's heart on the real feeds): wait for the quiet moment, read the ledger, the
    external footprint and the engine's gap, judge.  Prints the phase's lines and its SAMPLE; the exit code is
    the verdict.  A read that fails is the point's FAIL, never a traceback (the scenario runs on)."""
    def read_log():
        with open(a.log, errors="replace") as f:
            return f.read()

    def read_ledger():
        return parse_ledger(_metrics(a))

    def read_gap():
        return parse_gap(_metrics(a))

    try:
        s = take_point(a.name, read_log=read_log, read_footprint=lambda: footprint_mib(a.pid, a.footprint_cmd),
                       read_ledger=read_ledger, read_gap=read_gap, sleep=time.sleep, now=time.time,
                       quiet_s=a.quiet_s, maxwait_s=a.maxwait, steady_mib=a.steady_mib, settle_s=a.settle_s,
                       tol_mib=a.tol_mib, agree_mib=a.agree_mib)
    except Exception as e:
        s = {"kind": "point", "name": a.name, "ok": False,
             "detail": f"the point could not be read: {str(e)[:300]}",
             "ledger_mib": None, "footprint_mib": None, "diff_mib": None, "engine_gap_mib": None,
             "agree_mib": None, "tol_mib": a.tol_mib, "agree_bound_mib": a.agree_mib,
             "quiet": {"quiet": False}, "rows": {}}
    try:
        s["arena_gb"] = arena_now(read_log())
    except OSError:
        pass
    ls = "none" if s.get("ledger_mib") is None else f"{s['ledger_mib']:.0f}"
    fs = "none" if s.get("footprint_mib") is None else f"{s['footprint_mib']:.0f}"
    ds = "none" if s.get("diff_mib") is None else f"{s['diff_mib']:+.0f}"
    gs = "none" if s.get("engine_gap_mib") is None else f"{s['engine_gap_mib']:+.1f}"
    ags = "none" if s.get("agree_mib") is None else f"{s['agree_mib']:+.0f}"
    agree_ok = s.get("agree_mib") is not None and abs(s["agree_mib"]) <= a.agree_mib
    print(f"POINT {s['name']}: ledger {ls} MiB, phys_footprint {fs} MiB, diff {ds} MiB "
          f"(bound {a.tol_mib}) -> {'PASS' if s['ok'] else 'FAIL'}; "
          f"arena {s.get('arena_gb')} GB; quiet {json.dumps(s.get('quiet') or {})}")
    print(f"  engine gap (footprint - ledger): {gs} MiB; vs the external diff {ags} MiB "
          f"-> {'AGREE' if agree_ok else 'DISAGREE'} (bound {a.agree_mib})")
    print(f"  ledger rows: {s.get('rows') or {}}")
    if not s["ok"]:
        print(f"  why: {s['detail']}")
    print("SAMPLE " + json.dumps(s))
    return 0 if s["ok"] else 1


def cmd_moving_verdict(a) -> int:
    """The check during movement on the watched file: every engine-gap sample within the bound, at least one.
    Prints the phase's line and its SAMPLE; the exit code is the verdict (a missing or unreadable watch file
    is no samples, a FAIL)."""
    samples = []
    try:
        with open(a.out, errors="replace") as fh:
            for ln in fh:
                parts = ln.split()
                if len(parts) == 2:
                    try:
                        samples.append(float(parts[1]))
                    except ValueError:
                        pass
    except OSError:
        pass
    ok, detail = moving_verdict(samples, a.tol_mib)
    worst = max(samples, key=abs) if samples else None
    print(f"MOVING {a.tag}: {detail} -> {'PASS' if ok else 'FAIL'}")
    print("SAMPLE " + json.dumps({"kind": "moving", "tag": a.tag, "ok": ok, "detail": detail,
                                  "n": len(samples), "worst_mib": worst, "tol_mib": a.tol_mib}))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--port", type=int, required=True)
        p.set_defaults(fn=fn)
        return p

    p = add("up", cmd_up)
    p.add_argument("--timeout", type=float, default=900)
    p = add("chat", cmd_chat)
    p.add_argument("--tag", required=True)
    p.add_argument("--tokens", type=int, required=True)
    add("fresh", cmd_fresh)
    add("metrics", cmd_metrics)
    add("ledger", cmd_ledger)
    p = add("gap", cmd_gap)
    p.add_argument("--raw", action="store_true", help="the gap in MiB alone (the watcher's line shape)")
    add("clear", cmd_clear)

    p = sub.add_parser("point")
    p.add_argument("--config", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--log", required=True, help="the engine's log (the movement lines)")
    p.add_argument("--pid", default="", help="the engine's pid (the external footprint's)")
    p.add_argument("--name", required=True)
    p.add_argument("--quiet-s", type=float, default=MU1_QUIET_S)
    p.add_argument("--maxwait", type=float, default=MU1_MAXWAIT_S)
    p.add_argument("--steady-mib", type=float, default=MU1_STEADY_MIB)
    p.add_argument("--settle-s", type=float, default=MU1_SETTLE_S)
    p.add_argument("--tol-mib", type=float, default=MU1_TOL_MIB)
    p.add_argument("--agree-mib", type=float, default=MU1_AGREE_MIB)
    p.add_argument("--footprint-cmd", default=FOOTPRINT_CMD_DEFAULT)
    p.set_defaults(fn=cmd_point)

    p = sub.add_parser("moving-verdict")
    p.add_argument("--out", required=True, help="the watcher's gap file (one 'ts gap' line per sample)")
    p.add_argument("--tag", required=True)
    p.add_argument("--tol-mib", type=float, default=MU1_TOL_MIB)
    p.set_defaults(fn=cmd_moving_verdict)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())