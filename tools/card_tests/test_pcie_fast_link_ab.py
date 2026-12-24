#!/usr/bin/env python3
"""tools/card_tests/test_pcie_fast_link_ab.py - the SAGUARO_PCIE_FAST_LINK card A/B tool's pure halves on
CPU, with no card, no server and no GPU (the house's shape for the card checks, test_card_checks.py): the
rule's gate constants pinned to the engine's header (the tool mirrors them and must not drift), the log
parsing on RECORDED engine-log snippets (the line shapes of generate.cpp's pcie_frac block, its INFO line,
PcieAuto's refinement line and its DONE line), and the verdict over recorded (off, on) pairs - the fast
link's engagement, the slow link's guard, the unreadable pairs.

    python3 -m unittest tools.card_tests.test_pcie_fast_link_ab -v      (or python3 this file)
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import pcie_fast_link_ab as ab    # noqa: E402

HEADER = ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "core" / "pcie_fast_link.hpp"

# recorded snippets, the line shapes of engines/qfn/src/program/generate.cpp: the start-up probe block's
# three lines, the INFO printf's pcie_frac=, PcieAuto's refinement line, the DONE line
OFF_FAST = """\
saguaro generate: PCIe probe: 28.9 GB/s host->device (best of 27.4 28.9 28.1 28.6) -> pcie_frac 0.55 (default 0.55)
INFO logit_bias=1 context=16384 kv=q4_0 expert_slots=502 expert_cache_mib=9216 pool_workers=15 pcie_frac=0.55 spec_min_p=0.50 engine=1.3.6-dev
saguaro serve: PCIe share: the CPU pool takes 62 us per missed expert (34.0 GB/s of expert bytes), the link 28.9 GB/s -> pcie_frac 0.30 (was 0.55; --pcie-frac N fixes it, SAGUARO_PCIE_FRAC_DEFAULT=old keeps the start-up rule)
DONE 256 120 45.2 1234.5 stop 0 0 0 0 0 0 0 0.0 120 0 chunk=1 experts_streamed=0
"""
ON_FAST = """\
saguaro generate: PCIe probe: 28.9 GB/s host->device (best of 27.9 28.9 28.4 28.7) -> pcie_frac 1.00 (SAGUARO_PCIE_FAST_LINK=1, link >= 20 GB/s; pass --pcie-frac to override)
INFO logit_bias=1 context=16384 kv=q4_0 expert_slots=502 expert_cache_mib=9216 pool_workers=15 pcie_frac=1.00 spec_min_p=0.50 engine=1.3.6-dev
DONE 256 120 45.1 980.3 stop 0 0 0 0 0 0 0 0.0 120 0 chunk=1 experts_streamed=0
"""
SLOW = """\
saguaro generate: PCIe probe: 15.8 GB/s host->device (best of 15.8 15.7 15.8 15.6) -> pcie_frac 0.43 (default 0.55)
INFO logit_bias=1 context=16384 kv=q4_0 expert_slots=502 expert_cache_mib=9216 pool_workers=15 pcie_frac=0.43 spec_min_p=0.50 engine=1.3.6-dev
DONE 256 120 45.2 2100.0 stop 0 0 0 0 0 0 0 0.0 120 0 chunk=1 experts_streamed=0
"""
PROBE_FAILED = """\
saguaro generate: PCIe probe failed -> pcie_frac default 0.55
INFO logit_bias=1 context=16384 kv=q4_0 pool_workers=15 pcie_frac=0.55 spec_min_p=0.50 engine=1.3.6-dev
DONE 256 120 45.2 1234.5 stop 0 0 0 0 0 0 0 0.0 120 0 chunk=1 experts_streamed=0
"""
ANS = [("VRAM is the card's own memory. A model cares because its weights must fit. #1 cache #2 sharding #3 streaming", "stop")]


def facts(log: str) -> dict:
    return ab.parse_run(log, ANS)


class Constants(unittest.TestCase):
    def test_the_tool_s_gate_is_the_header_s(self):
        text = HEADER.read_text(encoding="utf-8")
        m = re.search(r"kPcieFastLinkMinGbps\s*=\s*([\d.]+)", text)
        self.assertIsNotNone(m, "the header no longer names kPcieFastLinkMinGbps - update the tool's mirror")
        self.assertEqual(float(m.group(1)), ab.kPcieFastLinkMinGbps)
        r = re.search(r"kPcieFastLinkRatio\s*=\s*([\d.]+)", text)
        self.assertIsNotNone(r, "the header no longer names kPcieFastLinkRatio")
        self.assertAlmostEqual(float(r.group(1)), 0.75)


class ParseRun(unittest.TestCase):
    def test_the_off_arm_fast_link(self):
        f = facts(OFF_FAST)
        self.assertTrue(f["probed"])
        self.assertAlmostEqual(f["link_gbps"], 28.9)
        self.assertAlmostEqual(f["frac"], 0.55)
        self.assertFalse(f["fast_fired"])
        self.assertAlmostEqual(f["info_frac"], 0.55)
        self.assertEqual(len(f["refined"]), 1)
        self.assertAlmostEqual(f["refined"][0]["frac"], 0.30)
        self.assertAlmostEqual(f["refined"][0]["was"], 0.55)
        self.assertAlmostEqual(f["refined"][0]["rate"], 34.0)
        self.assertTrue(f["answered"])
        self.assertAlmostEqual(ab.tok_s(f), 256 / 1.2345)

    def test_the_on_arm_fast_link_jumped(self):
        f = facts(ON_FAST)
        self.assertTrue(f["probed"])
        self.assertAlmostEqual(f["link_gbps"], 28.9)
        self.assertAlmostEqual(f["frac"], 1.0)
        self.assertTrue(f["fast_fired"])
        self.assertAlmostEqual(f["info_frac"], 1.0)
        self.assertEqual(f["refined"], [])          # pcie_frac_auto=false: nothing refines a 1.00
        self.assertAlmostEqual(ab.tok_s(f), 256 / 0.9803)

    def test_a_slow_link_keeps_the_startup_rule(self):
        f = facts(SLOW)
        self.assertTrue(f["probed"])
        self.assertAlmostEqual(f["link_gbps"], 15.8)
        self.assertAlmostEqual(f["frac"], 0.43)     # 0.55 * 15.8/20, the proportional rule
        self.assertFalse(f["fast_fired"])

    def test_a_failed_probe_is_not_a_probe(self):
        f = facts(PROBE_FAILED)
        self.assertFalse(f["probed"])
        self.assertIsNone(f["link_gbps"])
        self.assertAlmostEqual(f["frac"], 0.55)
        self.assertFalse(f["fast_fired"])

    def test_an_empty_log_reads_as_nothing(self):
        f = ab.parse_run("", [])
        self.assertFalse(f["probed"])
        self.assertFalse(f["answered"])
        self.assertIsNone(ab.tok_s(f))


class Judge(unittest.TestCase):
    def judge(self, off_log: str, on_log: str, split: bool = False):
        return ab.judge([(facts(off_log), facts(on_log))], split)

    def test_fast_link_single_gpu_the_rule_must_fire(self):
        ok, line = self.judge(OFF_FAST, ON_FAST)
        self.assertTrue(ok, line)
        self.assertIn("decode +25", line)            # 261.2 vs 207.4 tok/s
        self.assertNotIn("answers moved", line)

    def test_fast_link_but_no_jump_is_a_fail(self):
        ok, line = self.judge(OFF_FAST, OFF_FAST)
        self.assertFalse(ok)
        self.assertIn("did not jump", line)

    def test_a_split_is_a_noop_not_a_fail(self):
        ok, line = self.judge(OFF_FAST, OFF_FAST, split=True)
        self.assertTrue(ok, line)
        self.assertIn("single-GPU by design", line)

    def test_slow_link_the_guard_holds(self):
        ok, line = self.judge(SLOW, SLOW)
        self.assertTrue(ok, line)
        self.assertIn("the guard held", line)
        self.assertNotIn("decode", line)             # a slow link measures nothing: the guard is the point

    def test_slow_link_the_switch_s_line_is_a_fail(self):
        ok, line = self.judge(SLOW, ON_FAST.replace("28.9", "15.8"))
        self.assertFalse(ok)
        self.assertIn("the gate broke", line)

    def test_slow_link_a_drifted_start_share_is_reported_not_failed(self):
        drifted = SLOW.replace("pcie_frac 0.43 (default 0.55)", "pcie_frac 0.35 (default 0.55)")
        ok, line = self.judge(SLOW, drifted)
        self.assertTrue(ok, line)
        self.assertIn("drifted", line)
        self.assertIn("0.43 -> 0.35", line)

    def test_slow_link_a_probe_noise_step_holds_the_guard(self):
        noisy = SLOW.replace("pcie_frac 0.43 (default 0.55)", "pcie_frac 0.44 (default 0.55)")
        ok, line = self.judge(SLOW, noisy)
        self.assertTrue(ok, line)
        self.assertIn("the guard held", line)
        self.assertNotIn("drifted", line)

    def test_no_probe_in_either_arm_is_a_fail(self):
        ok, line = self.judge(PROBE_FAILED, PROBE_FAILED)
        self.assertFalse(ok)
        self.assertIn("unreadable", line)

    def test_a_probe_in_only_one_arm_is_a_fail(self):
        ok, line = self.judge(OFF_FAST, PROBE_FAILED)
        self.assertFalse(ok)
        self.assertIn("only one arm", line)

    def test_answers_moved_on_a_fast_link_is_reported_not_failed(self):
        off, on = facts(OFF_FAST), facts(ON_FAST)
        on["answers"] = ["a different answer"]
        ok, line = ab.judge([(off, on)], False)
        self.assertTrue(ok, line)
        self.assertIn("answers moved", line)
        self.assertIn("not bit-identical", line)

    def test_an_unanswered_arm_is_a_fail(self):
        off, on = facts(OFF_FAST), facts(ON_FAST)
        on["answered"] = False
        on["finish"] = "cancel"
        ok, line = ab.judge([(off, on)], False)
        self.assertFalse(ok)
        self.assertIn("did not answer", line)

    def test_several_pairs_median(self):
        pairs = [(facts(OFF_FAST), facts(ON_FAST)), (facts(OFF_FAST), facts(ON_FAST)),
                 (facts(OFF_FAST), facts(ON_FAST))]
        ok, line = ab.judge(pairs, False)
        self.assertTrue(ok, line)
        self.assertIn("median of 3", line)


if __name__ == "__main__":
    unittest.main(verbosity=2)
