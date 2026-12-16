"""tools/card_tests/test_dspark1214_arms.py - the 1214 DSpark card arms (tools/card_tests/dspark1214_arms.py):
the arm args' --parallel / --dspark surgery, the verdict pinned by RECORDED engine logs shaped like the real ones
- the engine's STDERR lines only (src/ds4/ds4_main.cpp:2571 / :2579 / :2584, ds4_model.cu:9593; the engine's
stdout DONE / DP lines and the VRAM panel are consumed in-process by serve/server.py's _pump and never reach
engine.log - REVIEW-RESULT's HIGH-1) - the natural-stop gate on the HTTP answers' finish_reason, the drafter's
VRAM bytes on a GET /metrics gpu_map split, the DRAFT_VRAM cap and CPU-lane lines and the no-drafter refusal -
and the grade's PASS / FAIL cases.  CPU only: no server, no card, no GPU, every temp file under the worktree's
scratch/.

    python3 tools/card_tests/test_dspark1214_arms.py -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dspark1214_arms as arms    # noqa: E402

ANS = [("answer one", "stop")]
VRAM = {0: {"total": 15360, "free": 2048, "drafter": 2500000000}}


def single_log(gen=256, dms=4000.0, acc=180, off=640, ds_acc=150, ds_off=600, cap=True, picks=True):
    """One arm's engine log as a real one holds it - the single-request path's stderr lines only
    (src/ds4/ds4_main.cpp:2571 serve, :2579 kept with the DSpark split, :2584 the CPU lane, ds4_model.cu:9593 the
    cap): the serve line, the kept line when drafts were offered, the DRAFT_VRAM figures."""
    lines = []
    if cap:
        lines.append("saguaro ds4: DSpark block 0: 32 of its 128 experts' slots in VRAM, at most 32 "
                     "(DS4_DRAFT_VRAM), the profile's hottest; the rest on the CPU lane")
    lines.append("saguaro ds4 serve: prompt 120 tokens = 0 reused + 120 read in 800 ms (150.0 tok/s), "
                 f"{gen} generated in {dms:.0f} ms (64.00 tok/s); CPU lane 90.0% of the experts")
    if ds_off:
        lines.append(f"saguaro ds4 serve: drafts {acc} of {off} kept (DSpark {ds_acc} of {ds_off}); pos=...")
    if picks:
        lines.append("saguaro ds4 serve: drafter experts: 300 picks, 120 of them on the CPU lane (this "
                     "request's decode; DS4_DRAFT_VRAM)")
    return "\n".join(lines)


def parallel_log(rid=3, gen=256, dms=4000.0, acc=170, off=600, ds_acc=140, ds_off=560):
    """One arm's engine log, the --parallel path's lines (src/ds4/ds4_main.cpp:2925-2932): the per-request stderr
    line carrying the figures and the drafts with the DSpark split."""
    return ("saguaro ds4 serve: request %d: prompt 120 tokens = 0 reused + 120 read in 800 ms (150.0 tok/s), "
            "%d generated in %.0f ms (64.00 tok/s, 2 conversations running; drafts %d of %d kept, "
            "DSpark %d of %d)\n" % (rid, gen, dms, acc, off, ds_acc, ds_off))


class ArmArgs(unittest.TestCase):
    def test_set_arm_args_replaces_then_appends(self):
        self.assertEqual(arms.set_arm_args(["--pack", "p", "--parallel", "4", "--dspark", "none"], 2, "on"),
                         ["--pack", "p", "--parallel", "2", "--dspark", "on"])
        self.assertEqual(arms.set_arm_args(["--pack", "p"], 1, "off"),
                         ["--pack", "p", "--parallel", "1", "--dspark", "off"])
        self.assertEqual(arms.set_arm_args(["--dspark", "on"], 4, "off"),
                         ["--dspark", "off", "--parallel", "4"])


class ParseFacts(unittest.TestCase):
    def test_the_single_path(self):
        f = arms.parse_facts(single_log(), ANS, vram=VRAM)
        self.assertEqual((f["generated"], f["serve_lines"]), (256, 1))
        self.assertEqual((f["ds_accepted"], f["ds_offered"]), (150, 600))     # (the kept line's DSpark split)
        self.assertEqual((f["accepted"], f["offered"]), (180, 640))           # (the kept line's totals, lookup included)
        self.assertEqual(f["caps"], [(0, 32, 128, 32)])
        self.assertEqual((f["draft_picks"], f["cpu_lane"]), (300, 120))
        self.assertEqual(f["vram"][0]["drafter"], 2500000000)                 # (the GET /metrics gpu_map split)
        self.assertFalse(f["no_drafter"])
        self.assertTrue(f["answered"])
        self.assertAlmostEqual(arms.tok_s(f), 256 / 4.0, places=3)
        self.assertEqual(arms.acceptance(f), "150/600 (25%)")

    def test_the_parallel_path(self):
        f = arms.parse_facts(parallel_log(), ANS)
        self.assertEqual((f["ds_accepted"], f["ds_offered"]), (140, 560))     # (the request line's split)
        self.assertEqual((f["generated"], f["serve_lines"]), (256, 1))
        self.assertEqual((f["accepted"], f["offered"]), (170, 600))
        self.assertTrue(f["answered"])

    def test_no_draft_lines_means_nothing_offered(self):
        # (the --dspark none arm: the drafter not even loaded, no kept line, no cap line)
        log = ("saguaro ds4 serve: prompt 120 tokens = 0 reused + 120 read in 800 ms (150.0 tok/s), "
               "256 generated in 4000 ms (64.00 tok/s); CPU lane 0.0% of the experts")
        f = arms.parse_facts(log, ANS)
        self.assertEqual((f["ds_accepted"], f["ds_offered"]), (0, 0))
        self.assertEqual((f["accepted"], f["offered"]), (0, 0))
        self.assertTrue(f["answered"])

    def test_the_refusal_and_an_unnatural_stop(self):
        log = single_log(acc=0, off=0, ds_acc=0, ds_off=0, picks=False).replace(
            "saguaro ds4 serve: prompt",
            "saguaro ds4: warning: --dspark on, but this pack has no DSpark drafter blocks (mtp.* tensors): "
            "decoding with prompt lookup only (no drafter)\nsaguaro ds4 serve: prompt")
        f = arms.parse_facts(log, ANS)
        self.assertTrue(f["no_drafter"])
        self.assertTrue(f["answered"])                        # (the refusal alone does not unanswer an arm)
        f = arms.parse_facts(single_log(), [("answer one", "length")])
        self.assertFalse(f["answered"])                        # (an HTTP length stop is not a natural one)
        f = arms.parse_facts(single_log(), [("  ", "stop")])
        self.assertFalse(f["answered"])                        # (an empty answer)
        f = arms.parse_facts(single_log(), ANS + [("answer two", "stop")])
        self.assertFalse(f["answered"])                        # (one serve line for two answers asked: a request died)

    def test_tok_s_without_decode_time(self):
        self.assertIsNone(arms.tok_s({"generated": 0, "decode_ms": 0}))

    def test_vram_from_metrics(self):
        m = {"gpu_map": [{"dev": 0, "total": 15360, "free": 2048, "drafter": 2500000000, "parts": {"drafter": 1}},
                         {"dev": 1, "total": 15360, "free": 2048, "drafter": 0}]}
        v = arms.vram_from_metrics(m)
        self.assertEqual(v[0]["drafter"], 2500000000)
        self.assertEqual(v[1]["drafter"], 0)
        self.assertEqual(v[0]["total"], 15360)
        self.assertEqual(arms.vram_from_metrics({}), {})
        self.assertEqual(arms.vram_from_metrics(None), {})


class Grade(unittest.TestCase):
    def facts(self, par=1, on=True):
        if on:
            return arms.parse_facts(single_log(), ANS, vram=VRAM)
        return arms.parse_facts(single_log(acc=0, off=0, ds_acc=0, ds_off=0, picks=False), ANS)

    def test_pass_the_pair_answered_and_the_arms_differ_only_by_dspark(self):
        results = {(1, "off"): self.facts(on=False), (1, "on"): self.facts(on=True)}
        ok, line = arms.grade(results, [1], ["off", "on"])
        self.assertTrue(ok, line)
        self.assertIn("150/600 (25%)", line)
        self.assertIn("answers match", line)
        self.assertIn("drafter VRAM 2500 MB", line)
        self.assertIn("120 of 300 drafter picks on the CPU lane", line)

    def test_fail_the_on_arm_never_drafted(self):
        results = {(1, "off"): self.facts(on=False),
                   (1, "on"): arms.parse_facts(single_log(acc=0, off=0, ds_acc=0, ds_off=0, picks=False), ANS)}
        ok, line = arms.grade(results, [1], ["off", "on"])
        self.assertFalse(ok)
        self.assertIn("never proposed", line)

    def test_fail_the_on_arm_refused_the_drafter(self):
        log = single_log(acc=0, off=0, ds_acc=0, ds_off=0, picks=False).replace(
            "saguaro ds4 serve: prompt",
            "saguaro ds4: warning: --dspark on, but this pack has no DSpark drafter blocks (mtp.* tensors): "
            "decoding with prompt lookup only (no drafter)\nsaguaro ds4 serve: prompt")
        results = {(1, "off"): self.facts(on=False), (1, "on"): arms.parse_facts(log, ANS)}
        ok, line = arms.grade(results, [1], ["off", "on"])
        self.assertFalse(ok)
        self.assertIn("refused the drafter", line)

    def test_fail_the_off_arm_drafted_too(self):
        results = {(1, "off"): self.facts(on=True), (1, "on"): self.facts(on=True)}
        ok, line = arms.grade(results, [1], ["off", "on"])
        self.assertFalse(ok)
        self.assertIn("the two arms are the same run", line)

    def test_fail_an_arm_that_did_not_answer(self):
        on = arms.parse_facts(single_log(), [("answer one", "length")])
        results = {(1, "off"): self.facts(on=False), (1, "on"): on}
        ok, line = arms.grade(results, [1], ["off", "on"])
        self.assertFalse(ok)
        self.assertIn("did not answer", line)

    def test_answers_differ_are_reported_not_gated(self):
        off_log = single_log(acc=0, off=0, ds_acc=0, ds_off=0, picks=False, cap=False)
        two = off_log + "\n" + off_log                      # (two chats asked, two serve lines, no drafts)
        on_two = single_log() + "\n" + single_log()
        off = arms.parse_facts(two, [("a", "stop"), ("b", "stop")])
        on = arms.parse_facts(on_two, [("a", "stop"), ("c", "stop")])
        self.assertTrue(off["answered"] and on["answered"])
        ok, line = arms.grade({(1, "off"): off, (1, "on"): on}, [1], ["off", "on"])
        self.assertTrue(ok, line)
        self.assertIn("differ", line)

    def test_none_on_is_the_baseline_the_grader_reads(self):
        # (NIT-1: grade reads --drafting-list's own modes - the 'none' baseline MEDIUM-1 asks for grades, and the
        # stock config's own 'none,on' does not fail spuriously)
        results = {(1, "none"): self.facts(on=False), (1, "on"): self.facts(on=True)}
        ok, line = arms.grade(results, [1], ["none", "on"])
        self.assertTrue(ok, line)
        self.assertIn("150/600 (25%)", line)
        self.assertIn("answers match", line)

    def test_a_longer_list_grades_every_arm(self):
        # (a longer --drafting-list runs and pays a server start for arms grade must not drop silently)
        results = {(1, "none"): self.facts(on=False), (1, "off"): self.facts(on=False),
                   (1, "on"): self.facts(on=True)}
        ok, line = arms.grade(results, [1], ["none", "off", "on"])
        self.assertTrue(ok, line)
        self.assertIn("p1: none: drafts none offered", line)     # (the baseline's line, vs off AND vs on)
        self.assertIn("|  off:", line)
        self.assertIn("|  on:", line)
        self.assertIn("150/600 (25%)", line)

    def test_a_missing_arm_still_fails(self):
        ok, line = arms.grade({(1, "none"): self.facts(on=False)}, [1], ["none", "on"])
        self.assertFalse(ok)
        self.assertIn("the arm did not run", line)


if __name__ == "__main__":
    unittest.main()