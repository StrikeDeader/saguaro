"""tools/glimmer/test_slice_share.py - the dense CPU slice's share-vs-overlap model's pins (GL0.9).

CPU only, no engine, no GPU: python3 -m unittest tools.glimmer.test_slice_share  (or run this file
directly).  The model (slice_share.py) is the tuning row's cpu_slice_share's planner: the plan's own
mortar figures (ref/PLAN-glimmer.md:291-292) calibrate it, the mortar card batch's measurements
replace them, and the tuning row's initial (Q8a's 10%) must hide under the plan's calibration.
"""
from __future__ import annotations

import pathlib
import sys
import tomllib
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from glimmer import slice_share as SS  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]


class GeometryTests(unittest.TestCase):
    def test_the_full_ffn_is_three_matrix_products(self):
        # gate + up over n_ff rows of n_embd, the partial down over n_embd rows of n_ff
        self.assertEqual(SS.ffn_macs(1.0), 3 * SS.N_FF * SS.N_EMBD)
        self.assertEqual(SS.N_EMBD, 6656)     # ref/PLAN-glimmer.md section 3's SwiGLU
        self.assertEqual(SS.N_FF, 19968)

    def test_the_share_is_linear(self):
        full = SS.ffn_macs(1.0)
        for s in (0.05, 0.10, 0.25, 0.5):
            self.assertEqual(SS.ffn_macs(s), int(round(s * full)))

    def test_rows_for_share(self):
        self.assertEqual(SS.rows_for_share(0.0), 0)
        self.assertEqual(SS.rows_for_share(1.0), SS.N_FF)
        self.assertEqual(SS.rows_for_share(0.10), 1997)      # round(0.10 * 19968)
        self.assertEqual(SS.rows_for_share(1e-9), 1)          # a positive share is a row
        with self.assertRaises(ValueError):
            SS.rows_for_share(1.5)

    def test_rows_for_share_q8(self):
        # the q8_1 form (ffn_share_q) refuses a window that is not a multiple of 32 rows
        # (cpu_slice.cpp's throw): rows_for_share_q8 rounds to one (NITS-141 gl0-9-tuning M1)
        self.assertEqual(SS.rows_for_share_q8(0.0), 0)
        self.assertEqual(SS.rows_for_share_q8(1.0), SS.N_FF)   # 19968 is a multiple of 32
        self.assertEqual(SS.rows_for_share_q8(0.10), 1984)     # 1997 -> 62 * 32
        self.assertEqual(SS.rows_for_share_q8(0.05), 992)      # 998 -> 31 * 32
        self.assertEqual(SS.rows_for_share_q8(1e-9), 32)       # a positive share is a block
        for s in (0.05, 0.10, 0.15, 0.20, 0.25):               # the batch's shares
            self.assertEqual(SS.rows_for_share_q8(s) % 32, 0)
        with self.assertRaises(ValueError):
            SS.rows_for_share_q8(1.5)

    def test_the_refusals(self):
        with self.assertRaises(ValueError):
            SS.ffn_macs(-0.1)
        with self.assertRaises(ValueError):
            SS.ffn_macs(1.1)
        with self.assertRaises(ValueError):
            SS.macs_per_ms_from_stats(0.0, 100)
        with self.assertRaises(ValueError):
            SS.macs_per_ms_from_stats(1.0, 0)
        with self.assertRaises(ValueError):
            SS.max_hiding_share(-1.0, 1.0)
        with self.assertRaises(ValueError):
            SS.cpu_ms(0.1, 0.0)


class ModelTests(unittest.TestCase):
    def setUp(self):
        # the plan's initial calibration: 19 ms a step's share at 10% on the 9800X3D
        self.mpm = SS.macs_per_ms_from_stats(SS.MORTAR_CPU_MS_AT_10PCT, SS.ffn_macs(0.10))

    def test_the_crossover_is_the_plans(self):
        # 24 ms a card step / 19 ms a 10% CPU share -> the crossover near 12.6%
        s_star = SS.max_hiding_share(SS.MORTAR_CARD_MS, self.mpm)
        self.assertAlmostEqual(s_star, 24.0 / 19.0 * 0.10, delta=1e-3)

    def test_the_step_is_the_overlap(self):
        below = SS.cpu_ms(0.05, self.mpm)
        self.assertLess(below, SS.MORTAR_CARD_MS)
        self.assertEqual(SS.step_ms(SS.MORTAR_CARD_MS, below), SS.MORTAR_CARD_MS)
        above = SS.cpu_ms(0.25, self.mpm)
        self.assertGreater(above, SS.MORTAR_CARD_MS)
        self.assertEqual(SS.step_ms(SS.MORTAR_CARD_MS, above), above)
        # at the crossover the two are equal
        s_star = SS.max_hiding_share(SS.MORTAR_CARD_MS, self.mpm)
        self.assertAlmostEqual(SS.cpu_ms(s_star, self.mpm), SS.MORTAR_CARD_MS, places=6)

    def test_the_plans_two_rows(self):
        # (a) ~10% hides: the step is the card's ~24 ms.  (b) ~25% does not: the step is the CPU's
        # ~47.5 ms -> ~21 tok/s, the plan's ~20 CPU-bound figure (its overhead inside).
        rows = SS.evaluate(SS.MORTAR_CARD_MS, self.mpm, [0.10, 0.25])
        a, b = rows
        self.assertTrue(a["hides"])
        self.assertAlmostEqual(a["step_ms"], 24.0, places=6)
        self.assertFalse(b["hides"])
        self.assertAlmostEqual(b["step_ms"], 47.5, places=6)
        tok_s = 1000.0 / b["step_ms"]
        self.assertAlmostEqual(tok_s, 1000.0 / 47.5, places=6)
        self.assertTrue(19.0 <= tok_s <= 22.0, f"the plan's ~20 CPU-bound band: {tok_s}")

    def test_the_mortar_calibration_is_the_rows(self):
        cal = SS.mortar_initial_calibration()
        self.assertAlmostEqual(cal["card_ms"], 24.0)
        self.assertLess(cal["max_hiding_share"], 0.15)        # Q8a's 10% hides with margin
        self.assertGreater(cal["max_hiding_share"], 0.10)

    def test_the_tuning_rows_initial_hides_under_the_calibration(self):
        # tuning/glimmer.toml's x86_64 row's cpu_slice_share = 0.10 (Q8a's initial) must hide under
        # the plan's calibration - the row and the model cannot drift apart.
        data = tomllib.loads((ROOT / "tuning" / "glimmer.toml").read_text(encoding="utf-8"))
        row = next(r for r in data["row"] if r["arch"] == "x86_64")
        share = row["values"]["cpu_slice_share"]
        cal = SS.mortar_initial_calibration()
        self.assertLessEqual(share, cal["max_hiding_share"])
        self.assertEqual(share, 0.10)


if __name__ == "__main__":
    unittest.main(verbosity=2)