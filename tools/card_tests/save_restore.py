#!/usr/bin/env python3
"""tools/card_tests/save_restore.py - the 12-02 save/restore check as a tool: a conversation the engine had
to put aside is read back from disk after a server restart, and the next turn pays only for what is new.

    ./tools/card_tests/save_restore.py CONFIG --port 8091 [--tokens 3000] [--kv-streaming on|off]
                                            [--out scratch/save-restore]

The hand runs (ref/mortar-h5.sh, ref/mortar-batch129b.sh's m2 rows):

  1. turn 1: a ~--tokens token conversation asked once (temperature 0, 48 tokens);
  2. a displacing chat ("Name three colours.") - the conversation that does not continue it is the one the
     engine saves (its slot folder, moved under --out by the test copy: the live box's saved conversations
     are never touched);
  3. the server restarts (stop by port owner, start the same test config over - the slot folder stays);
  4. turn 2 replays turn 1's messages, the assistant's answer and "Now in five words." - it must READ THE
     CONVERSATION BACK: the engine's own line `read back a saved conversation of N tokens in T s`
     (src/mm3/mm3_main.cpp, src/hy4/hy4_main.cpp; QFN says it as its session events, serve/qfn_engine.py:
     "reading a ... conversation back from disk" / "switched to ... from disk"), and the answer's usage
     carries prompt_tokens_details.cached_tokens > 0 (serve/server.py: the part of the prompt the
     conversation cache already held).

PASS (one line, with the evidence): both turns answered, the read-back line is in the logs, and turn 2's
cached_tokens > 0.  --kv-streaming on|off sets the flag WITH its value (the lesson: a bare --kv-streaming
swallows the next argument); the prompt is sized by the server's /tokenize under its own max_model_len, so
--max-context is never shrunk below it.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402
import park_build                  # noqa: E402

DISPLACE = "Name three colours."
TURN2 = "Now in five words."

READBACK_RE = re.compile(r"read back a saved conversation of (\d+) tokens in ([\d.]+) s")
QFN_READ_RE = re.compile(r"sessions: (?:reading .*? back from disk|switched to .*? from disk)")
QFN_SAVE_RE = re.compile(r"sessions: saved .*?(?: to disk| after its turn)")
# the answers are 48 tokens: a thinking model would spend them all on its reasoning (content '', finish length -
# the b10 G4 run on mortar's Qwen4), so both turns ask with the thinking off; the check is the save, not the answer
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
# the engines' own save gates say why they ignore the slot folder: hy4 with KV streaming or a drafter
# (src/hy4/hy4_main.cpp:983), mm3 with --tp or the drafter (src/mm3/mm3_state_gate.hpp:31-32) - both
# end their note with "<FAMILY>_SLOT_DIR ignored"
GATE_RE = re.compile(r"SLOT_DIR ignored")


def readback_evidence(engine_log: str, serve_log: str) -> dict:
    """The save and the read-back as the logs say them (recorded snippets are what the CPU test feeds this)."""
    out = {"read_line": None, "save_line": None, "gate_line": None}
    for log in (engine_log, serve_log):
        m = list(READBACK_RE.finditer(log)) or list(QFN_READ_RE.finditer(log))
        if m and out["read_line"] is None:
            out["read_line"] = m[-1].group(0)
        m = list(QFN_SAVE_RE.finditer(log))
        if m and out["save_line"] is None:
            out["save_line"] = m[-1].group(0)
        if out["gate_line"] is None:
            for ln in log.splitlines():
                if GATE_RE.search(ln):
                    out["gate_line"] = ln.strip()
                    break
    return out


def save_verdict(res: dict) -> tuple:
    """(ok, the one-line evidence)."""
    bad = []
    if not res["turn1_answered"]:
        bad.append("turn 1 did not answer")
    if not res["turn2_answered"]:
        bad.append("turn 2 after the restart did not answer")
    if res["read_line"] is None:
        if res.get("gate_line"):
            # the engine said at the load it saves nothing (KV streaming / drafter / --tp): name its
            # words instead of blaming the restart
            bad.append(f"the engine says it saves no conversations: {res['gate_line'][:160]}")
        else:
            bad.append("no 'read back a saved conversation' line - the restart did not read it back")
    if not res["cached_tokens"]:
        bad.append("turn 2's usage carries no cached_tokens - the prompt was read again, not restored")
    line = (f"turn 1 {res['turn1_tokens']} prompt tokens answered {res['turn1_tail']!r}; turn 2 after the "
            f"restart: cached_tokens {res['cached_tokens']}, answered {res['turn2_tail']!r}; "
            f"save: {res['save_line'] or 'none'}; read back: {res['read_line'] or 'none'}; "
            f"slot files: {res['slot_files']}")
    return (not bad, line if not bad else "; ".join(bad) + " | " + line)


def set_kv_streaming(cfg: dict, mode: str) -> None:
    """--kv-streaming WITH its value (the lesson): set it in the test config's args, replacing a bare or
    differing one."""
    args = list(cfg.get("args") or [])
    if "--kv-streaming" in args:
        i = args.index("--kv-streaming") + 1
        if i < len(args) and not str(args[i]).startswith("-"):
            args[i] = mode
        else:                                   # the bare flag: give it its value where it stands
            args.insert(i, mode)
    else:
        args += ["--kv-streaming", mode]
    cfg["args"] = args


def main(argv: list) -> int:
    a = cardrun.parse_common("save-restore", argv, desc=__doc__, extra=[
        (["--tokens"], {"type": int, "default": 3000,
                        "help": "turn 1's conversation size in tokens (default %(default)s)"}),
        (["--kv-streaming"], {"choices": ["on", "off"], "default": None,
                              "help": "set --kv-streaming on|off (with its value) on the test copy"}),
        (["--max-tokens"], {"type": int, "default": 48, "help": "each turn's answer cap"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    srv = None
    try:
        cfg_path, tc, exe = cardrun.write_test_config(Path(a.config), out, a.port)
        slot = cardrun.ensure_slot_dir(tc, out)
        if a.kv_streaming:
            set_kv_streaming(tc, a.kv_streaming)
        cfg_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
        print(f"save-restore: config {a.config} -> {cfg_path} on :{a.port}, exe {exe}, "
              f"saved conversations in {slot}, out {out}", flush=True)
        srv = cardrun.CardServer(cfg_path, a.port, out)
        res = {"turn1_answered": False, "turn2_answered": False, "turn1_tokens": 0, "turn1_tail": "",
               "turn2_tail": "", "cached_tokens": 0, "read_line": None, "save_line": None,
               "gate_line": None, "slot_files": 0}
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(a.port)
        park_build.MAX_TOKENS = a.max_tokens          # the cap park_build sizes the prompt under
        msgs, count = park_build.build(a.tokens, "c1-save", "Summarise this reference in one sentence.",
                                       "", park_build.measure_with_server(a.port))
        res["turn1_tokens"] = count
        r1 = cardrun.ask(a.port, {"model": model, "messages": msgs, "max_tokens": a.max_tokens,
                                  "temperature": 0, **NO_THINK})
        ans1, _, _ = cardrun.answer_of(r1)
        res["turn1_answered"], res["turn1_tail"] = bool(ans1), ans1[-40:]
        cardrun.ask(a.port, {"model": model, "messages": [{"role": "user", "content": DISPLACE}],
                             "max_tokens": 40, **NO_THINK})
        srv.restart()
        msgs2 = msgs + [{"role": "assistant", "content": ans1}, {"role": "user", "content": TURN2}]
        r2 = cardrun.ask(a.port, {"model": model, "messages": msgs2, "max_tokens": a.max_tokens,
                                  "temperature": 0, **NO_THINK})
        ans2, _, cached = cardrun.answer_of(r2)
        res["turn2_answered"], res["turn2_tail"], res["cached_tokens"] = bool(ans2), ans2[-40:], cached
        ev = readback_evidence(srv.read_engine_log(), srv.read_serve_log())
        res["read_line"], res["save_line"], res["gate_line"] = ev["read_line"], ev["save_line"], ev["gate_line"]
        slot_dir = Path(slot)
        res["slot_files"] = len(list(slot_dir.glob("*"))) if slot_dir.is_dir() else 0
    except Exception as e:
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")
    finally:
        if srv is not None:
            srv.stop()
    ok, line = save_verdict(res)
    return cardrun.verdict(ok, line)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
