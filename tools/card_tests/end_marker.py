#!/usr/bin/env python3
"""tools/card_tests/end_marker.py - the 12-02 end-marker check as a tool: a short question must end its
answer NATURALLY (finish_reason "stop"), with the model's own turn marker never leaking into the text.

    ./tools/card_tests/end_marker.py CONFIG --port 8091 [--marker TEXT ...] [--out scratch/end-marker]

The hand run (ref/mortar-batch129b.sh's l10 rows) asked Ling two short questions and grepped the answers for
`role_end`: past the trained length the 12-02 run let the marker's TEXT through into the answer (the engine
stops on the token but the wire sends it; serve/server.py's stop lists - stop_ids / stop_texts - are what
catch it, and Ling's <|role_end|> joined them for exactly that incident).

The marker is the family's (cardrun.END_MARKERS: Ling's <|role_end|>, GLM's <|user|>, DeepSeek's
<｜end▁of▁sentence｜>, MiniMax's [e~[, Hy4's <｜hy_end:..｜> - whose tag no fixed string can name - Inkling's
<|content_model_end_sampling|>, QFN's <|endoftext|>); --marker adds one.  Whatever the family, an answer
that carries ANY special-token-shaped text (`<| ... |>` / `<｜ ... ｜>`) leaked its turn boundary, so the
check fails on that shape too - the hy4-tagged case the fixed list cannot spell.

PASS (one line, per question): the answer is not empty, its finish_reason is "stop" (a natural stop, not
"length"), and no marker or token-shaped text is in it.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun                     # noqa: E402

QUESTIONS = ["What is 17 * 3? Answer with the number only.", "Say hello in one short sentence."]

# any special-token-shaped text: the turn markers' own shape, the tagged (hy4) case included
MARKER_LEAK_RE = re.compile(r"<\|[^|<>]{0,64}\|>|<｜[^｜<>]{0,64}｜>")


def marker_evidence(answers: list, markers: list) -> dict:
    """Per answer ({"content", "finish"}): the marker or token-shaped text it carries, if any.  Recorded
    answers are what the CPU test feeds this."""
    rows = []
    for q, a in answers:
        text = a.get("content") or ""
        hit = next((m for m in markers if m in text), None)
        leak = MARKER_LEAK_RE.search(text)
        rows.append({"q": q, "finish": a.get("finish"), "marker": hit,
                     "leak": leak.group(0) if leak else None, "tail": text[-40:]})
    return {"rows": rows, "markers": markers}


def end_marker_verdict(res: dict) -> tuple:
    """(ok, the one-line evidence)."""
    bad = []
    for r in res["rows"]:
        if not r["tail"]:          # marker_evidence rows carry the tail, never a "content" key
            bad.append(f"{r['q']!r}: no answer")
        if r["finish"] != "stop":
            bad.append(f"{r['q']!r}: finish_reason {r['finish']!r}, not a natural stop")
        if r["marker"]:
            bad.append(f"{r['q']!r}: the turn marker {r['marker']!r} is in the text")
        elif r["leak"]:
            bad.append(f"{r['q']!r}: token-shaped text {r['leak']!r} in the answer")
    line = "; ".join(f"{r['q'][:24]}...: finish {r['finish']}, tail {r['tail']!r}"
                     + (f", marker {r['marker'] or r['leak']}" if (r["marker"] or r["leak"]) else ", no marker")
                     for r in res["rows"])
    return (not bad, line if not bad else "; ".join(bad) + " | " + line)


def main(argv: list) -> int:
    a = cardrun.parse_common("end-marker", argv, desc=__doc__, extra=[
        (["--marker"], {"action": "append", "default": [],
                        "help": "an extra turn-marker text to fail on (repeatable)"}),
        (["--max-tokens"], {"type": int, "default": 600, "help": "each question's answer cap"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    srv = None
    try:
        cfg_path, tc, exe = cardrun.write_test_config(Path(a.config), out, a.port)
        markers = cardrun.END_MARKERS.get(cardrun.family_of(tc), []) + list(a.marker)
        print(f"end-marker: config {a.config} -> {cfg_path} on :{a.port}, exe {exe}, "
              f"markers {markers}, out {out}", flush=True)
        srv = cardrun.CardServer(cfg_path, a.port, out)
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(a.port)
        answers = []
        for q in QUESTIONS:
            reply = cardrun.ask(a.port, {"model": model, "temperature": 0, "max_tokens": a.max_tokens,
                                         "messages": [{"role": "user", "content": q}]})
            text, finish, _ = cardrun.answer_of(reply)
            answers.append((q, {"content": text, "finish": finish}))
        res = marker_evidence(answers, markers)
    except Exception as e:
        return cardrun.verdict(False, f"{type(e).__name__}: {e}")
    finally:
        if srv is not None:
            srv.stop()
    ok, line = end_marker_verdict(res)
    return cardrun.verdict(ok, line)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
