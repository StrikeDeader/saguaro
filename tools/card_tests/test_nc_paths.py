#!/usr/bin/env python3
"""tools/card_tests/test_nc_paths.py - nc_paths.py's own arithmetic on fake answers, no card, no GPU.

Pins: arm_env (plain all-off, each single flips exactly its switch, all is STEP=2 plus the rest,
unknown arm refuses), apply_env restores, step_ms (gaps only, the first token carries the read),
median, read_tok_s, top1_agreement (top_logprobs[0] by key, positions with no top skipped),
summarize (KL / top-1 pass-through, percentages, read tok/s from the timed ask), format_table
(one row per arm, em dash for missing).

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_nc_paths.py
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nc_paths as NP  # noqa: E402


def row(top, token="x"):
    return {"token": token, "logprob": -0.1, "top": top}


class ArmEnv(unittest.TestCase):
    def test_plain_is_all_off(self):
        self.assertEqual(NP.arm_env("plain"), {k: "0" for k in NP.SWITCHES})

    def test_each_single_flips_exactly_its_switch(self):
        for name, flip in NP.SINGLES.items():
            env = NP.arm_env(name)
            self.assertEqual(len(flip), 1)
            for k, v in NP.plain_env().items():
                self.assertEqual(env[k], flip.get(k, v), f"{name} {k}")

    def test_all_is_recorded_plus_everything_else(self):
        env = NP.arm_env("all")
        self.assertEqual(env["NEMOCHONK_STEP"], "2")
        for k in NP.SWITCHES:
            if k != "NEMOCHONK_STEP":
                self.assertEqual(env[k], "1", k)

    def test_unknown_arm_refuses(self):
        with self.assertRaises(ValueError):
            NP.arm_env("nope")

    def test_apply_env_restores(self):
        os.environ["NEMOCHONK_MMVQ"] = "7"
        os.environ.pop("NEMOCHONK_PICKS", None)
        with NP.apply_env({"NEMOCHONK_MMVQ": "1", "NEMOCHONK_PICKS": "1"}):
            self.assertEqual(os.environ["NEMOCHONK_MMVQ"], "1")
            self.assertEqual(os.environ["NEMOCHONK_PICKS"], "1")
        self.assertEqual(os.environ["NEMOCHONK_MMVQ"], "7")
        self.assertNotIn("NEMOCHONK_PICKS", os.environ)


class StepMath(unittest.TestCase):
    def test_step_ms_is_the_mean_gap(self):
        self.assertAlmostEqual(NP.step_ms([10.0, 10.1, 10.4, 10.5]), 166.6667, places=3)

    def test_step_ms_needs_two_tokens(self):
        self.assertIsNone(NP.step_ms([]))
        self.assertIsNone(NP.step_ms([10.0]))

    def test_median_odd_and_even(self):
        self.assertEqual(NP.median([3.0, 1.0, 2.0]), 2.0)
        self.assertEqual(NP.median([1.0, 4.0]), 2.5)
        self.assertIsNone(NP.median([]))

    def test_read_tok_s(self):
        self.assertEqual(NP.read_tok_s(4000, 2.0), 2000.0)
        self.assertIsNone(NP.read_tok_s(0, 2.0))
        self.assertIsNone(NP.read_tok_s(4000, 0.0))


class Top1(unittest.TestCase):
    def test_top1_agreement_by_key(self):
        a = [row([("a", -0.1)]), row([("b", -0.1)]), row([("c", -0.1)])]
        b = [row([("a", -0.2)]), row([("x", -0.2)]), row([("c", -0.2)])]
        self.assertAlmostEqual(NP.top1_agreement(a, b), 200.0 / 3.0)

    def test_positions_without_a_top_are_skipped(self):
        a = [row([("a", -0.1)]), row([])]
        b = [row([("a", -0.1)]), row([("b", -0.1)])]
        self.assertEqual(NP.top1_agreement(a, b), 100.0)

    def test_no_positions(self):
        self.assertIsNone(NP.top1_agreement([], [row([("a", -0.1)])]))


class SummarizeAndTable(unittest.TestCase):
    def test_summarize_passes_kl_and_derives_percentages(self):
        s = NP.summarize("MMVQ", {"mean_kl": 0.01, "max_kl": 0.03, "same_top1": 3, "compared": 4},
                         75.0, 300.0, 250.0, 12000.0, 4000, 12.0)
        self.assertEqual(s["arm"], "MMVQ")
        self.assertEqual(s["mean_kl"], 0.01)
        self.assertEqual(s["read_tok_s"], 4000 / 12.0)
        self.assertEqual(s["sampled_top1_pct"], 75.0)
        self.assertEqual(s["compared"], 4)

    def test_summarize_without_a_read(self):
        s = NP.summarize("plain", {"mean_kl": 0.0, "max_kl": 0.0, "same_top1": 0, "compared": 0},
                         None, 100.0, None, None, 0, 0.0)
        self.assertIsNone(s["read_tok_s"])
        self.assertIsNone(s["sampled_top1_pct"])

    def test_format_table_one_row_per_arm(self):
        rows = [
            NP.summarize("plain", {"mean_kl": 0.0, "max_kl": 0.0, "same_top1": 5, "compared": 5},
                         100.0, 100.0, 40.0, 1000.0, 4000, 1.0),
            NP.summarize("STEP", {"mean_kl": 0.001, "max_kl": 0.002, "same_top1": 4, "compared": 5},
                         80.0, 50.0, 30.0, None, 4000, 0.0),
        ]
        lines = NP.format_table(rows).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertIn("| plain | 100.00 | 40.00 | 1000.00 | 4000.0 |", lines[2])
        self.assertIn("| STEP | 50.00 | 30.00 | — | — |", lines[3])


if __name__ == "__main__":
    unittest.main()
