#!/usr/bin/env python3
"""tools/card_tests/elastic_start.py - the 12-02 elastic-start check as a tool: the engine says its K/V
grows, the load pays only the start span, and an 8K read makes the cache actually grow on the card.

    ./tools/card_tests/elastic_start.py CONFIG --port 8091 [--tokens 8000] [--ctx 262144]
                                              [--out scratch/elastic-start]

The hand run (ref/mortar-l11.sh on the RX 9070 XT): raise --ctx / --max-context to the ceiling (NEVER below
the prompt - cardrun.raise_context only ever raises), read the engine's elastic line (`ling elastic:
kv=on yarn=...`, src/ling/ling_model.cu; the other engines say their own words, and an engine whose start is
elastic may say nothing at all - only an OFF line, e.g. `kv=off (no CUDA virtual memory management)` or
`elastic KV rows off`, condemns the start), take the card's VRAM after the load, ask one ~--tokens question,
take the VRAM again: the K/V footprint must have GROWN across the read (the elastic rule: context not in use
costs nothing, so a fresh chat starts at the 4,096-position span and the read pays for what it reads).

The VRAM figures come from the server's own /metrics gpu_map (the engine's VRAM lines joined with NVML -
serve/gpu_map.py) where the engine prints them; otherwise from the card's own tool (nvidia-smi, rocm-smi),
the way the hand run read them.  The grow prefers the engine's own `kv` part, else the card's used bytes.

PASS (one line, with the evidence): no elastic-OFF line, the 8K read answered, and the footprint after the
read is above the one after the load; the elastic line, both VRAM figures and any grow / refusal lines the
engine logged ride along as the evidence.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402
import park_build                  # noqa: E402

GROW_RE = re.compile(r"grow|granule|back a", re.I)
REFUSE_RE = re.compile(r"refus", re.I)


def elastic_evidence(engine_log: str) -> dict:
    """The engine's elastic words: its lines, whether one says the start is OFF, and its grow / refusal
    counts.  Recorded log snippets are what the CPU test feeds this."""
    lines = [ln for ln in engine_log.splitlines() if "elastic" in ln.lower()]
    # the OFF words the engines actually say: ling's `kv=off (no CUDA virtual memory management)`
    # (src/ling/ling_model.cu:1259), hy4's `NOTE elastic KV rows off: ...` (src/hy4/hy4_model.cu:4312).
    # A loose " off" substring would false-FAIL an elastic line that merely mentions some other switch
    # being off (a future "... dropout off" start).
    off = [ln for ln in lines if "kv=off" in ln or "off:" in ln.lower() or "rows off" in ln.lower()]
    on = [ln for ln in lines if ln not in off]
    return {"lines": lines, "off_lines": off, "said_on": bool(on),
            "grow_lines": [ln for ln in engine_log.splitlines() if GROW_RE.search(ln)],
            "refuse_lines": [ln for ln in engine_log.splitlines() if REFUSE_RE.search(ln)]}


def vram_from_metrics(metrics: dict) -> dict | None:
    """(used bytes, kv bytes or None) from GET /metrics' gpu_map - the engine's own VRAM lines; None when
    the engine prints none (Ling) and the map is absent."""
    cards = metrics.get("gpu_map")
    if not cards:
        return None
    used = kv = 0
    for c in cards:
        parts = c.get("parts") or {}
        used += sum(int(v or 0) for v in parts.values())
        kv += int(parts.get("kv") or 0)
    return {"used": used, "kv": kv, "source": "metrics"}


def parse_smi_values(out: str) -> list:
    """The MiB figures nvidia-smi --format=csv,noheader,nounits prints: ONE ROW PER GPU, newline separated
    (splitting on "," alone leaves a multi-GPU box's "123\\n456" as one non-numeric token - every figure
    lost, and the tool falls to rocm-smi and FAILs a healthy CUDA start)."""
    return [float(x) for x in out.split() if x.replace(".", "", 1).isdigit()]


def vram_from_smi() -> dict | None:
    """(used bytes, kv None) from the card's own tool - ref/mortar-l11.sh read rocm-smi the same way; the
    tool runs on the card box, never here."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        vals = parse_smi_values(out)
        if vals:
            return {"used": int(sum(vals) * 2**20), "kv": None, "source": "nvidia-smi"}
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        out = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"],
                             capture_output=True, text=True, timeout=20).stdout
        d = json.loads(out)
        used = sum(int(v.get("VRAM Total Used Memory (B)", 0)) for v in d.values() if isinstance(v, dict))
        if used:
            return {"used": used, "kv": None, "source": "rocm-smi"}
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def vram_used(port: int) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as r:
            m = vram_from_metrics(json.loads(r.read()))
        if m:
            return m
    except Exception:
        pass
    return vram_from_smi()


def elastic_verdict(res: dict) -> tuple:
    """(ok, the one-line evidence)."""
    ev = res["evidence"]
    bad = []
    if ev["off_lines"]:
        bad.append(f"the start is not elastic: {ev['off_lines'][-1].strip()[:120]}")
    if not res["answered"]:
        bad.append("the long read did not answer")
    if res["before"] is None or res["after"] is None:
        bad.append("no VRAM figure (the engine prints no VRAM lines and no card tool answered)")
    elif res["before"]["source"] != res["after"]["source"]:
        # vram_used prefers /metrics and falls back to the card tool per call: a metrics answer at the
        # load against a whole-card used figure after the read (or the reverse) is not a comparison
        bad.append(f"the before/after figures come from different sources "
                   f"({res['before']['source']} vs {res['after']['source']}) - not comparable")
    elif res["after"]["used"] <= res["before"]["used"]:
        bad.append(f"the footprint did not grow across the read: {res['before']['used']} -> "
                   f"{res['after']['used']} bytes ({res['before']['source']})")
    g = (f"kv {res['before']['kv']} -> {res['after']['kv']}"
         if res["before"] and res["after"] and res["before"].get("kv") is not None else
         (f"used {res['before']['used']} -> {res['after']['used']}" if res["before"] and res["after"] else ""))
    line = (f"elastic line: {ev['lines'][-1].strip()[:120] if ev['lines'] else 'none said'}; "
            f"said on: {ev['said_on']}; "
            f"VRAM after load {res['before'] and res['before']['used']} / after the read "
            f"{res['after'] and res['after']['used']} ({g}, source "
            f"{res['before'] and res['before']['source']}); read {res['prompt_tokens']} tokens answered "
            f"{res['tail']!r}; grow lines {len(ev['grow_lines'])}, refusals {len(ev['refuse_lines'])}")
    return (not bad, line if not bad else "; ".join(bad) + " | " + line)


def main(argv: list) -> int:
    a = cardrun.parse_common("elastic-start", argv, desc=__doc__, extra=[
        (["--tokens"], {"type": int, "default": 8000,
                        "help": "the read's prompt size in tokens (default %(default)s)"}),
        (["--ctx"], {"type": int, "default": 0,
                     "help": "raise --ctx / --max-context to N (never below what the config says)"}),
        (["--max-tokens"], {"type": int, "default": 80, "help": "the answer's cap"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    srv = None
    res = {"answered": False, "tail": "", "prompt_tokens": 0, "before": None, "after": None,
           "evidence": {"lines": [], "off_lines": [], "said_on": False, "grow_lines": [], "refuse_lines": []}}
    try:
        cfg_path, tc, exe = cardrun.write_test_config(Path(a.config), out, a.port)
        if a.ctx:
            cardrun.raise_context(tc, a.ctx)
            cfg_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
        print(f"elastic-start: config {a.config} -> {cfg_path} on :{a.port}, exe {exe}, out {out}", flush=True)
        srv = cardrun.CardServer(cfg_path, a.port, out)
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(a.port)
        res["before"] = vram_used(a.port)
        park_build.MAX_TOKENS = a.max_tokens
        msgs, count = park_build.build(a.tokens, "c1-elastic", "Summarise this reference in one sentence.",
                                       "", park_build.measure_with_server(a.port))
        res["prompt_tokens"] = count
        _, mml = cardrun.tokenize_count(a.port, msgs)
        why = cardrun.context_guard(mml or 0, count, a.max_tokens) if mml else ""
        if why:
            return cardrun.verdict(False, why)
        reply = cardrun.ask(a.port, {"model": model, "messages": msgs, "max_tokens": a.max_tokens,
                                     "temperature": 0,
                                     # the check is the elastic grow, not the answer: a thinking model can spend
                                     # max_tokens on its reasoning (content '' - the b10 G4 run on mangonel)
                                     "chat_template_kwargs": {"enable_thinking": False}})
        text, finish, _ = cardrun.answer_of(reply)
        res["answered"], res["tail"] = bool(text), text[-40:]
        # the engine renews its /metrics figure at most every SAGUARO_VRAM_REPORT_S (5 s): a grow just before the
        # answer's end shows in the next one
        end = time.time() + 12
        while True:
            res["after"] = vram_used(a.port)
            if not (res["before"] and res["after"]) or res["after"]["used"] > res["before"]["used"] or time.time() > end:
                break
            time.sleep(1)
        # both logs: an engine says its elastic words on its own stderr, and a NOTE wire line (hy4's
        # "elastic KV rows off") reaches the serve log as "[saguaro] ..." instead
        res["evidence"] = elastic_evidence(srv.read_engine_log() + "\n" + srv.read_serve_log())
    except Exception as e:
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")
    finally:
        if srv is not None:
            srv.stop()
    ok, line = elastic_verdict(res)
    return cardrun.verdict(ok, line)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
