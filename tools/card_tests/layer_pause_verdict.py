#!/usr/bin/env python3
"""tools/card_tests/layer_pause_verdict.py - P125j's verdict, pure and on CPU (PLAN-layer-pause-test-142).

The layer-pause check compares the cut read's answer with the uninterrupted control's answer, character by
character, at temperature 0.  Rounding-level differences are allowed in this project, and the two reads CAN
differ at rounding level (the resumed read's chunk grid starts inside the old run's - layer_pause.hpp's
Point.chunk note; the experts' residency differs between the two engine starts; the CPU/card expert split
is measured from timing), so a differing text alone is no FAIL any more:

  * a differing round is re-run - the pair (a fresh cut read and a fresh control) is asked again, at most
    2 more rounds, inside the same script run (the engine restarts between rounds because the control and
    the cut read each need a session dir the other's saved conversation cannot poison);
  * FAIL only when the pair differs in EVERY round, or an answer is broken (empty, one fragment repeated
    back to back, nothing reused - M = 0; the read counts are the script's own checks, which fail earlier);
  * otherwise PASS with a NOTE naming the first differing character (the rounding-level difference).
  * When the server returns top logprobs, the first differing TOKEN is judged by them instead: the two
    candidates' logprob gap under TIE_GAP nats is a near tie - a NOTE, the pause is not at fault; a large
    gap is a FAIL at once (the answers diverged for real).  A run whose server gives no logprobs falls
    back to the rounds alone, and the verdict says so.

The module is pure (no card, no server, no environment): judge_round() takes two response objects and
decide() takes the rounds.  layer_pause.sh calls it through the CLI below; test_layer_pause_verdict.py
walks the scenarios with made-up answers.

    layer_pause_verdict.py judge --cut resp_L.json --control resp_C.json [--reused M]
        exit 0 the answers are identical; 5 a near tie by logprobs (PASS with a NOTE);
        3 they differ, not broken, no logprob verdict (retry the pair);
        4 an answer is broken (FAIL);  6 a large logprob gap (FAIL at once);  2 a file cannot be read.
    layer_pause_verdict.py decide --pair CUT.json:CONTROL.json[:M] [--pair ...]
        the whole verdict over the rounds: exit 0 PASS (a NOTE line when a round differed first),
        exit 1 FAIL.  Each --pair adds one round, in order; M (an integer) is the round's "reused" figure.
"""
from __future__ import annotations

import argparse
import json
import sys

SAME = 0        # the round's answers are identical
DIFFER = 3      # they differ, nothing broken, no logprob verdict: retry the pair
BROKEN = 4      # an answer is broken: FAIL
TIE = 5         # the logprobs call the first differing token a near tie: PASS with a NOTE
BIG_GAP = 6     # the logprobs call it a large gap: FAIL at once

TIE_GAP = 0.1   # nats: the two candidates of the first differing token within this are a near tie
                # (a rounding-level difference flips the pick only here; decided, 12-25: exp(-0.1) is a
                # ~10% probability ratio, above the noise two reads' kernels make at a tie, far below a
                # real divergence)
FLOOR = -5000.0     # the server's LOGPROB_FLOOR is -9999: a token the model gives no chance - no verdict


def answer_of(resp: dict) -> str:
    """The answer's text the way the check has always read it: the reasoning, a NUL, the content (a thinking
    model's 64 tokens are all reasoning, content null on both sides)."""
    m = resp["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")


def lp_entries(resp: dict) -> list:
    """The response's per-token logprob entries, reasoning first then content - the order the answer's text
    is in.  Empty when the server returned none (an engine that does not do logprobs)."""
    lp = (resp.get("choices") or [{}])[0].get("logprobs") or {}
    return list(lp.get("reasoning_content") or []) + list(lp.get("content") or [])


def broken_answer(text: str):
    """Why `text` is a broken answer, or None.  Broken: empty, or one fragment repeated back to back (the
    degeneration loop) - one character at least 6 times in a row, or a fragment of at least 2 characters
    seen at least 3 times in a row, anywhere in the answer."""
    t = text.replace("\x00", "").strip()
    if not t:
        return "the answer is empty"
    n = len(t)
    run = best = 1
    for i in range(1, n):
        run = run + 1 if t[i] == t[i - 1] else 1
        best = max(best, run)
    if best >= 6:
        return f"the answer repeats one character over and over ({best} in a row)"
    for p in range(2, n // 3 + 1):
        for i in range(n - 3 * p + 1):
            f = t[i:i + p]
            if t[i + p:i + 2 * p] == f and t[i + 2 * p:i + 3 * p] == f:
                return (f"the answer repeats one fragment over and over "
                        f"({f!r} three times in a row at char {i})")
    return None


def first_diff(a: str, b: str) -> int:
    for k in range(min(len(a), len(b))):
        if a[k] != b[k]:
            return k
    return min(len(a), len(b))


def lp_judge(ea: list, eb: list, tie_gap: float = TIE_GAP):
    """(judged, gap, detail) for the first differing token of two runs' entry lists.  The first position
    where the two runs picked different tokens is the fork; each run's own top_logprobs list is looked up
    for the other run's pick, and the LARGEST gap found is the tie's measure (a fork is a near tie only
    while every run that sees both candidates sees them close - one run seeing them far apart means the
    two reads' computations really diverged there).  judged is False when the token streams do not fork, a
    candidate is not on a list, or a logprob is the server's no-chance floor (then the rounds judge)."""
    if not ea or not eb:
        return False, None, "the server returned no top logprobs for these answers"
    k = next((k for k in range(min(len(ea), len(eb)))
              if ea[k].get("token") != eb[k].get("token")), None)
    if k is None:
        return False, None, "the two token streams do not differ where the texts do"
    gaps = []
    for mine, other in ((ea, eb[k]), (eb, ea[k])):
        e = mine[k]
        chosen, alt_lps = e.get("logprob"), e.get("top_logprobs") or []
        if chosen is None or chosen <= FLOOR:
            continue
        for alt in alt_lps:
            if alt.get("token") == other.get("token") and (alt.get("logprob") or -1e9) > FLOOR:
                gaps.append(abs(chosen - alt["logprob"]))
    if not gaps:
        return False, None, f"the first differing token (#{k}) is not on the top-logprobs lists"
    gap = max(gaps)
    return True, gap, f"the first differing token is #{k}: the two answers' candidates sit {gap:.4f} nats apart"


def judge_round(cut: dict, control: dict, reused=None):
    """One round: (rc, lines, char).  rc is one of SAME/DIFFER/BROKEN/TIE/BIG_GAP; char is the first
    differing character's index when the texts differ (None otherwise) - what the NOTE names."""
    lines = []
    a, b = answer_of(cut), answer_of(control)
    char = None
    why = broken_answer(a) or broken_answer(b)
    if reused is not None and reused <= 0:
        why = why or f"the resumed read reused nothing (M = {reused})"
    if why:
        lines.append(f"FAIL: a broken answer - {why}")
        return BROKEN, lines, char
    if a == b:
        lines.append(f"answers identical ({len(a)} chars)")
        return SAME, lines, char
    char = first_diff(a, b)
    judged, gap, detail = lp_judge(lp_entries(cut), lp_entries(control))
    if judged and gap < TIE_GAP:
        lines.append(detail)
        lines.append(f"NOTE: a near tie at the first differing token (gap {gap:.4f} < {TIE_GAP} nats): "
                     "a rounding-level difference, judged by the server's top logprobs - not the pause's fault")
        return TIE, lines, char
    if judged:
        lines.append(detail)
        lines.append(f"FAIL: the first differing token is no near tie (gap {gap:.4f} >= {TIE_GAP} nats): "
                     "the two answers diverged for real")
        return BIG_GAP, lines, char
    lines.append(f"answers differ at char {char}:")
    lines.append(f"  cut:  {a[:char + 40]!r}")
    lines.append(f"  plain: {b[:char + 40]!r}")
    lines.append(detail)
    lines.append("(the pair is re-run: a differing text alone is no FAIL - PLAN-layer-pause-test-142)")
    return DIFFER, lines, char


def decide(rounds):
    """The whole verdict over the rounds: [(rc, lines, char), ...] -> (rc, lines), rc 0 PASS / 1 FAIL.
    A broken answer or a large logprob gap fails at once; a near tie passes with the logprobs said; a round
    that reproduces passes, with a NOTE naming the first differing character when an earlier round
    differed; differing in every round fails."""
    for n, (rc, lines, _) in enumerate(rounds, 1):
        if rc in (BROKEN, BIG_GAP):
            return 1, [f"round {n}: " + x for x in lines]
    for n, (rc, lines, _) in enumerate(rounds, 1):
        if rc == TIE:
            return 0, [f"round {n}: " + x for x in lines]
    first_differ = next((n for n, (rc, _, _) in enumerate(rounds, 1) if rc == DIFFER), None)
    for n, (rc, lines, char) in enumerate(rounds, 1):
        if rc == SAME:
            out = [f"round {n}: " + x for x in lines]
            if first_differ is not None:
                out.append(f"NOTE: round {first_differ}'s answers differed first, at char {rounds[first_differ - 1][2]} "
                           "- a rounding-level difference, allowed in this project - and round "
                           f"{n} reproduced: the pause is not at fault")
            return 0, out
    return 1, [f"FAIL: the cut answer differs from the control in every round ({len(rounds)}) - "
               "the answers above differ for real, not at a near tie"]


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge", help="one round's verdict")
    j.add_argument("--cut", required=True)
    j.add_argument("--control", required=True)
    j.add_argument("--reused", type=int, default=None, help="the round's 'tokens reused' figure (M); 0 or less is broken")
    d = sub.add_parser("decide", help="the whole verdict over the rounds")
    d.add_argument("--pair", action="append", required=True, metavar="CUT:CONTROL[:M]",
                   help="one round's cut and control response files, with the round's reused figure optional")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "judge":
            rc, lines, _ = judge_round(load(a.cut), load(a.control), a.reused)
            for x in lines:
                print(x)
            return rc
        rounds = []
        for pair in a.pair:
            parts = pair.rsplit(":", 2)
            if len(parts) == 2:
                rounds.append(judge_round(load(parts[0]), load(parts[1])))
            else:
                rounds.append(judge_round(load(parts[0]), load(parts[1]), int(parts[2]) if parts[2] else None))
        rc, lines = decide(rounds)
        for x in lines:
            print(x)
        return rc
    except (OSError, ValueError, KeyError, IndexError) as e:
        print(f"the verdict could not run: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())