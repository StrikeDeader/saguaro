#!/usr/bin/env python3
"""tools/card_tests/pause.py - the 12-02 pause check as a tool: a low-priority request cut by a normal one,
mid-ANSWER or mid-READ, must finish with exactly what an uncut control answers.

    ./tools/card_tests/pause.py CONFIG --port 8091 [--mode answer|read] [--out scratch/pause]

The hand run (ref/pause_check.py) measured three things and printed them as one JSON line; this tool keeps
the measurement and adds the log lines the mechanism relies on, from the test copy's own serve log:

  * mode answer: the cut comes once the low answer has written --fire-at (30) tokens - the server's line is
    `[saguaro] priority: a low answer paused at N tokens for a normal-priority request (M waiting)`;
  * mode read: the cut comes --fire-s (3) s into the low request's prompt read (a ~--tokens (8000) token
    prompt, sized by the server's own /tokenize) - the lines are `a low prompt read paused at X of Y prompt
    tokens ...` and, on the resume, `the low prompt read continued: K of Y tokens reused` (or the
    numberless wording for an engine that reports no figure over the pipe).

PASS (one line, with the evidence): the low request finished, its answer is identical to the uncut control's
(temperature 0), the normal request that cut it answered, the pause line for the mode is in the log, and in
read mode the resume line is too.  The engine must say `pause` on its READY for the cut to land at all - a
missing pause line is the FAIL, named as such.  The test copy pins expert residency (PLAN-g4-pin-residency
item 1: cardrun.test_config's pin_residency - --adapt-every 0 --pcie-frac 0 --prefill 2048,
SAGUARO_ELASTIC_SLOTS_GIVE=0, no --expert-profile-save), so on a card that does not hold every expert the
two answers are comparable at all; and when they still differ the control is re-run once (item 3): control
!= control is the box's residency floor - a NOTE with both answers, never the pause's FAIL.  Nothing is
benchmarked; the server it starts is a test copy (tools/card_tests/cardrun.py) and it is stopped by port
owner on the way out.
"""
from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402
import park_build                  # noqa: E402  (the filler prompt, sized by the server's /tokenize)

LOW_QUESTION = "List twenty fruits, one per line."
NORMAL_QUESTION = "What is 17 * 3? Answer with the number only."

ANSWER_PAUSE_RE = re.compile(r"\[saguaro\] priority: a low answer paused at (\d+) tokens for a "
                             r"normal-priority request")
READ_PAUSE_RE = re.compile(r"\[saguaro\] priority: a low prompt read paused at ([\d,]+) of ([\d,]+) "
                           r"prompt tokens")
READ_CONTINUE_RE = re.compile(r"\[saguaro\] priority: the low prompt read continued: ([\d,]+) of ([\d,]+) "
                              r"tokens reused")
READ_KEPT_RE = re.compile(r"\[saguaro\] priority: the low prompt read continues from where the engine kept it")


def pause_evidence(serve_log: str, mode: str) -> dict:
    """What the serve log says about the cut (recorded snippets are what the CPU test feeds this)."""
    out = {"pause_line": None, "continue_line": None, "paused": False, "continued": False}
    rx = ANSWER_PAUSE_RE if mode == "answer" else READ_PAUSE_RE
    m = list(rx.finditer(serve_log))
    if m:
        out["pause_line"], out["paused"] = m[-1].group(0), True
    if mode == "read":
        m = list(READ_CONTINUE_RE.finditer(serve_log)) or list(READ_KEPT_RE.finditer(serve_log))
        if m:
            out["continue_line"], out["continued"] = m[-1].group(0), True
    return out


def pause_verdict(res: dict) -> tuple:
    """(ok, the one-line evidence) from the measurement and the log evidence.  A cut-vs-control mismatch
    whose control re-run also differs (residency_floor: PLAN-g4-pin-residency item 3) is a NOTE - this
    box's answers are not reproducible to the byte here, so the mismatch is the residency floor, not the
    pause - and still passes; without the re-run's proof it stays the FAIL."""
    ev = res["evidence"]
    bad = []
    note = ""
    if not res["low_answered"]:
        bad.append("the low request did not answer")
    if not res["same_as_control"]:
        if res.get("residency_floor"):
            note = (f"NOTE: residency floor - the control's own two runs differ (control tail "
                    f"{res['control_tail'][-40:]!r}, control re-run tail {res['control2_tail'][-40:]!r}; "
                    f"the cut's tail {res['low_tail'][-40:]!r}), so the mismatch is the box's answer "
                    "floor, not the pause")
        else:
            bad.append(f"the cut answer differs from the control (low tail {res['low_tail'][-40:]!r}, "
                       f"control tail {res['control_tail'][-40:]!r})")
    if res["normal_answer"] is None:
        err = res.get("normal_error")
        bad.append("the normal request that cut it did not answer" + (f" ({err})" if err else ""))
    if not ev["paused"]:
        bad.append(f"no '{'answer paused' if res['mode'] == 'answer' else 'prompt read paused'}' line - "
                   "the cut never landed (does the engine's READY say pause?)")
    if res["mode"] == "read" and not ev["continued"]:
        bad.append("no 'prompt read continued' line - the kept read never resumed")
    line = (f"mode {res['mode']}: low {res['low_tokens']} tokens, {res['low_tokens_while_normal_ran']} "
            f"while the normal ran ({res['normal_s']} s, answered {res['normal_answer']!r}); "
            f"pause: {ev['pause_line'] or 'none'}; resume: {ev['continue_line'] or 'none'}; "
            f"same as control: {res['same_as_control']}")
    if bad:
        return (False, "; ".join(bad) + " | " + line)
    return (True, (note + " | " if note else "") + line)


def main(argv: list) -> int:
    a = cardrun.parse_common("pause", argv, desc=__doc__, extra=[
        (["--mode"], {"choices": ["answer", "read"], "default": "answer",
                      "help": "cut the low request mid-answer (its 30th token) or mid-read (3 s in)"}),
        (["--tokens"], {"type": int, "default": 8000,
                        "help": "read mode: the low prompt's size in tokens (default %(default)s)"}),
        (["--fire-at"], {"type": int, "default": 30, "help": "answer mode: cut after N low tokens"}),
        (["--fire-s"], {"type": float, "default": 3.0, "help": "read mode: cut N s into the read"}),
        (["--max-tokens"], {"type": int, "default": 160, "help": "the low answer's cap"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    srv = None
    try:
        cfg_path, tc, exe = cardrun.write_test_config(Path(a.config), out, a.port, pin_residency=True)
        print(f"pause: config {a.config} -> {cfg_path} on :{a.port}, exe {exe}, out {out}", flush=True)
        srv = cardrun.CardServer(cfg_path, a.port, out)
        res = {"mode": a.mode, "low_tokens": 0, "low_tokens_while_normal_ran": None, "normal_answer": None,
               "normal_s": 0.0, "same_as_control": False, "low_answered": False, "normal_error": None,
               "low_tail": "", "control_tail": "", "control2_tail": "", "residency_floor": False,
               "evidence": {}}
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(a.port)
        if a.mode == "read":
            park_build.MAX_TOKENS = a.max_tokens      # the cap park_build sizes under: prompt + answer + slack
            msgs, count = park_build.build(a.tokens, "c1-pause", "Summarise this reference in one sentence.",
                                           "", park_build.measure_with_server(a.port))
        else:
            msgs, count = [{"role": "user", "content": LOW_QUESTION}], 0
        base = {"model": model, "messages": msgs}
        low = dict(base, temperature=0, max_tokens=a.max_tokens, priority="low")
        times, normal = [], {}
        fired = threading.Event()

        def fire():
            fired.set()
            normal["t0"] = time.monotonic()
            try:
                reply = cardrun.ask(a.port, {"model": model, "messages": [{"role": "user", "content": NORMAL_QUESTION}],
                                             "max_tokens": 400, "temperature": 0})
                normal["t1"] = time.monotonic()
                normal["text"] = (cardrun.answer_of(reply)[0] or "")[-20:]
            except Exception as e:
                # the cut request itself failed: say so NOW - otherwise t1 never lands and main waits
                # the full 900 s loop before the FAIL, the error only a thread traceback on stderr
                normal["err"] = f"{type(e).__name__}: {e}"

        def on_tok(n, t):
            times.append(t)
            if a.mode == "answer" and n == a.fire_at and not fired.is_set():
                threading.Thread(target=fire, daemon=True).start()

        if a.mode == "read":
            threading.Timer(a.fire_s, fire).start()
        low_text = cardrun.stream_tokens(a.port, low, on_tok)
        res["low_tokens"], res["low_answered"] = len(times), bool(low_text)
        res["low_tail"] = low_text[-60:]
        t_wait = time.monotonic()
        while "t1" not in normal and "err" not in normal and time.monotonic() - t_wait < 900:
            time.sleep(0.5)
        if "t0" in normal and "t1" in normal:
            inside = [t for t in times if normal["t0"] + 0.5 < t < normal["t1"] - 0.5]
            res["low_tokens_while_normal_ran"] = len(inside)
            res["normal_s"] = round(normal["t1"] - normal["t0"], 1)
            res["normal_answer"] = normal.get("text")
        res["normal_error"] = normal.get("err")
        control = cardrun.stream_tokens(a.port, dict(base, temperature=0, max_tokens=a.max_tokens),
                                        lambda n, t: None)
        res["control_tail"] = control[-60:]
        res["same_as_control"] = bool(low_text) and low_text == control
        if not res["same_as_control"] and low_text:
            # PLAN-g4-pin-residency item 3: a mismatch re-runs the control once - control != control is
            # the box's residency floor (ref/REPORT.md's mortar diagnosis: residency drifting between
            # requests parts greedy answers at near-ties, control vs control too), not the pause's FAIL
            control2 = cardrun.stream_tokens(a.port, dict(base, temperature=0, max_tokens=a.max_tokens),
                                             lambda n, t: None)
            res["control2_tail"] = control2[-60:]
            res["residency_floor"] = control2 != control
        res["evidence"] = pause_evidence(srv.read_serve_log(), a.mode)
    except Exception as e:
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")
    finally:
        if srv is not None:
            srv.stop()
    ok, line = pause_verdict(res)
    return cardrun.verdict(ok, line)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
