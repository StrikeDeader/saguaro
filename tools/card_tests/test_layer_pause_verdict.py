#!/usr/bin/env python3
"""tools/card_tests/test_layer_pause_verdict.py - P125j's verdict, on CPU, with made-up answers (PLAN-layer-
pause-test-142: a differing text alone is no FAIL - the check failed ~1 run in 9 on rounding-level wording
splits at near ties, ref/rc1-round7-FAIL.txt).  No card, no server, no GPU: the scenarios the plan names -
the same; one near tie in 3 rounds; differs in all; broken text; nothing reused - plus the logprob fork
judgement and the CLI's exit codes.

    /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_layer_pause_verdict.py     (or python3)"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layer_pause_verdict as V           # noqa: E402

CUT = "The user has sent an enormous block of random NATO-alphabet words"
PLAIN = "The user has sent a massive block of seemingly random words"


def resp(text, lp=None):
    """A /v1/chat/completions answer the way the script's asks save it (the reasoning carries the text: a
    thinking model's 64 tokens are all reasoning, content null)."""
    r = {"choices": [{"message": {"reasoning_content": text, "content": None}}]}
    if lp is not None:
        r["choices"][0]["logprobs"] = {"content": lp}
    return r


def lp_run(token, alt, alt_lp, own_lp):
    """One run's entry list for a one-token fork: `token` chosen at `own_lp`, the other candidate `alt`
    listed at `alt_lp`."""
    return [{"token": token, "logprob": own_lp,
             "top_logprobs": [{"token": token, "logprob": own_lp}, {"token": alt, "logprob": alt_lp}]}]


class Rounds(unittest.TestCase):
    def test_the_same_answer_passes(self):
        rc, lines, _ = V.judge_round(resp("the same answer"), resp("the same answer"))
        self.assertEqual(rc, V.SAME)
        self.assertIn("answers identical", lines[0])

    def test_one_near_tie_in_three_rounds_passes_with_a_note(self):
        # round 1 parts at a near tie, round 2 parts again, round 3 reproduces: the pair is not broken,
        # the difference is this box's answer floor at a near tie - PASS, the NOTE names the first char
        r1 = V.judge_round(resp(CUT), resp(PLAIN))
        r2 = V.judge_round(resp("an enormous block"), resp("a massive block"))
        r3 = V.judge_round(resp("the same answer both rounds"), resp("the same answer both rounds"))
        self.assertEqual([r[0] for r in (r1, r2, r3)], [V.DIFFER, V.DIFFER, V.SAME])
        rc, lines = V.decide([r1, r2, r3])
        self.assertEqual(rc, 0)
        note = [x for x in lines if x.startswith("NOTE:")]
        self.assertEqual(len(note), 1, lines)
        self.assertIn("at char 19", note[0])          # CUT and PLAIN part at char 19 ("an" vs "a m")
        self.assertIn("round 3 reproduced", note[0])

    def test_differing_in_every_round_fails(self):
        rounds = [V.judge_round(resp(CUT), resp(PLAIN)),
                  V.judge_round(resp("an enormous block"), resp("a massive block")),
                  V.judge_round(resp("a third answer"), resp("a fourth answer"))]
        self.assertEqual([r[0] for r in rounds], [V.DIFFER] * 3)
        rc, lines = V.decide(rounds)
        self.assertEqual(rc, 1)
        self.assertTrue(any("every round" in x for x in lines), lines)

    def test_broken_text_fails_the_round_and_the_verdict(self):
        # empty ...
        rc, lines, _ = V.judge_round(resp(""), resp("an answer"))
        self.assertEqual(rc, V.BROKEN)
        self.assertIn("empty", lines[0])
        # ... and one fragment repeated back to back (the degeneration loop), on either side
        loop = "the the the the the the the"
        self.assertIsNotNone(V.broken_answer(loop))
        rc, lines, _ = V.judge_round(resp(loop), resp("an answer"))
        self.assertEqual(rc, V.BROKEN)
        self.assertIn("repeats one fragment", lines[0])
        rc, _, _ = V.judge_round(resp("an answer"), resp(loop + " and more words after the loop ends here"))
        self.assertEqual(rc, V.BROKEN)
        # a normal answer is not broken
        self.assertIsNone(V.broken_answer("The user has sent an enormous block of random NATO-alphabet words"))
        self.assertIsNone(V.broken_answer("OK. Done. The end."))
        # and decide fails on it without waiting for the other rounds
        rc, lines = V.decide([V.judge_round(resp(CUT), resp(PLAIN)), V.judge_round(resp(""), resp(loop))])
        self.assertEqual(rc, 1)
        self.assertTrue(any("broken" in x for x in lines), lines)

    def test_nothing_reused_fails_the_round(self):
        rc, lines, _ = V.judge_round(resp("an answer"), resp("another answer"), reused=0)
        self.assertEqual(rc, V.BROKEN)
        self.assertIn("reused nothing", lines[0])
        rc, _, _ = V.judge_round(resp("an answer"), resp("another answer"), reused=47104)
        self.assertEqual(rc, V.DIFFER)               # a healthy M: the round judges on its own
        rc, lines = V.decide([V.judge_round(resp(CUT), resp(PLAIN), reused=0)])
        self.assertEqual(rc, 1)


class LogprobsJudge(unittest.TestCase):
    def test_a_near_tie_passes_with_a_note_and_says_it_was_judged_by_logprobs(self):
        cut = resp(CUT, lp=lp_run("enormous", "massive", -0.14, -0.10))
        plain = resp(PLAIN, lp=lp_run("massive", "enormous", -0.23, -0.20))
        rc, lines, _ = V.judge_round(cut, plain)
        self.assertEqual(rc, V.TIE)
        self.assertTrue(any("near tie" in x and "logprobs" in x for x in lines), lines)
        rc, lines = V.decide([V.judge_round(cut, plain)])
        self.assertEqual(rc, 0)
        self.assertTrue(any("near tie" in x for x in lines), lines)

    def test_a_large_gap_fails_at_once(self):
        cut = resp(CUT, lp=lp_run("enormous", "massive", -0.14, -0.10))
        plain = resp(PLAIN, lp=lp_run("massive", "enormous", -4.0, -0.20))   # this run sees them far apart
        rc, lines, _ = V.judge_round(cut, plain)
        self.assertEqual(rc, V.BIG_GAP)
        self.assertTrue(any("no near tie" in x for x in lines), lines)
        rc, _ = V.decide([V.judge_round(resp(CUT), resp(PLAIN)), V.judge_round(cut, plain)])
        self.assertEqual(rc, 1)                      # even a round that differed before cannot save it

    def test_no_logprobs_falls_back_to_the_rounds_and_says_so(self):
        rc, lines, _ = V.judge_round(resp(CUT), resp(PLAIN))
        self.assertEqual(rc, V.DIFFER)
        self.assertTrue(any("no top logprobs" in x for x in lines), lines)

    def test_a_floor_logprob_is_no_verdict(self):
        # the server's no-chance floor (-9999) on both runs' alternatives: no gap to judge - the rounds judge
        cut = resp(CUT, lp=lp_run("enormous", "massive", -9999.0, -0.10))
        plain = resp(PLAIN, lp=lp_run("massive", "enormous", -9999.0, -0.20))
        rc, lines, _ = V.judge_round(cut, plain)
        self.assertEqual(rc, V.DIFFER)
        self.assertTrue(any("not on the top-logprobs lists" in x for x in lines), lines)


class Cli(unittest.TestCase):
    OUT = HERE.parent.parent / "scratch" / "test_layer_pause_verdict_cli"

    def write(self, name, obj):
        self.OUT.mkdir(parents=True, exist_ok=True)
        p = self.OUT / name
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(HERE / "layer_pause_verdict.py"), *map(str, args)],
                              capture_output=True, text=True, timeout=60)

    def test_judge_and_decide_exit_codes_on_files(self):
        a = self.write("L.json", resp(CUT))
        c = self.write("C.json", resp(PLAIN))
        r = self.run_cli("judge", "--cut", a, "--control", c)
        self.assertEqual(r.returncode, V.DIFFER, r.stdout + r.stderr)
        r = self.run_cli("judge", "--cut", a, "--control", a)
        self.assertEqual(r.returncode, V.SAME, r.stdout + r.stderr)
        r = self.run_cli("judge", "--cut", a, "--control", c, "--reused", "0")
        self.assertEqual(r.returncode, V.BROKEN, r.stdout + r.stderr)
        r = self.run_cli("decide", "--pair", f"{a}:{c}:47104", "--pair", f"{a}:{a}:47104")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("NOTE", r.stdout)
        r = self.run_cli("judge", "--cut", self.OUT / "missing.json", "--control", c)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)   # an unreadable file: the script fails it


if __name__ == "__main__":
    unittest.main(verbosity=2)