"""graphs: the braille encoder and the exact output of every graph mode for fixed inputs, plus the
bar meter.  All widths fixed.  No terminal needed.

    python -m unittest tools.saguaro_top.test_graphs
"""
from __future__ import annotations

import unittest

from tools.saguaro_top import graphs as g


class Braille(unittest.TestCase):
    def test_one_cell_up(self):
        # sample 0 low (left dot, bottom row = dot 7), sample 1 high (right dot, top row = dot 4)
        self.assertEqual(g.braille([0, 1], 1), "\u2848")

    def test_one_cell_down(self):
        self.assertEqual(g.braille([1, 0], 1), "\u2881")

    def test_flat_rides_the_middle(self):
        self.assertEqual(g.braille([5, 5, 5, 5], 2), "\u2824\u2824")   # dots 3 + 5 in every cell

    def test_ramp_of_six_over_three_cells(self):
        self.assertEqual(g.braille(list(range(6)), 3), "\u2860\u2814\u280a")

    def test_gap_sample(self):
        self.assertEqual(g.braille([None, 1], 1), "\u2820")            # left half stays empty

    def test_two_rows_and_area(self):
        self.assertEqual(g.braille([0, 1, 0, 1], 4, 2),
                         ["  \u2808\u2808", "  \u2840\u2840"])
        self.assertEqual(g.braille([0, 1, 0, 1], 4, 2, area=True),
                         ["  \u28b8\u28b8", "  \u28f8\u28f8"])

    def test_no_data_is_blanks(self):
        self.assertEqual(g.braille([], 3), "   ")
        self.assertEqual(g.braille([None, None, None], 3), "   ")


class Widths(unittest.TestCase):
    def test_every_mode_exact_width(self):
        for series in ([], [1], [1, 2, 3], [None, 5, None, 9, 7], list(range(200))):
            for width in (0, 1, 7, 40):
                self.assertEqual(len(g.braille(series, width)), width, f"braille {series}")
                self.assertEqual(len(g.block(series, width)), width)
                self.assertEqual(len(g.ascii_graph(series, width)), width)
                self.assertEqual(len(g.bar(3, 0, 10, width, "block")), width)
                self.assertEqual(len(g.bar(None, 0, 10, width, "ascii")), width)

    def test_short_series_keeps_newest_at_the_right(self):
        self.assertEqual(g.block([1], 3), "  \u2581")                  # two gap cells, then the value
        self.assertEqual(g.block([0, 1, 0, 1, 0, 1], 2), "\u2581\u2588")  # oldest fall off the left


class BlockAndAscii(unittest.TestCase):
    def test_block_levels(self):
        self.assertEqual(g.block([0, 1, 0, 1], 4), "\u2581\u2588\u2581\u2588")   # ▁█▁█
        self.assertEqual(g.block(list(range(8)), 8), "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588")
        self.assertEqual(g.block([7, 7], 2), "\u2581\u2581")            # flat: the bottom level

    def test_ascii_levels(self):
        self.assertEqual(g.ascii_graph([0, 1, 0, 1], 4), ".@.@")
        self.assertEqual(g.ascii_graph([3, 3, 3], 4), " ...")           # flat is '.', a gap is ' '
        self.assertEqual(g.ascii_graph([None, None], 2), "  ")


class Bar(unittest.TestCase):
    def test_block_and_braille_modes(self):
        self.assertEqual(g.bar(40, 0, 100, 10, "block"), "\u2588\u2588\u2588\u2588\u2591\u2591\u2591\u2591\u2591\u2591")
        self.assertEqual(g.bar(40, 0, 100, 10, "braille"), "\u2588\u2588\u2588\u2588\u2591\u2591\u2591\u2591\u2591\u2591")

    def test_ascii_mode(self):
        self.assertEqual(g.bar(40, 0, 100, 10, "ascii"), "####......")

    def test_empty_and_clamped(self):
        self.assertEqual(g.bar(None, 0, 100, 6, "ascii"), "......")
        self.assertEqual(g.bar(-5, 0, 100, 4, "ascii"), "....")
        self.assertEqual(g.bar(500, 0, 100, 4, "ascii"), "####")
        self.assertEqual(g.bar(3, 5, 5, 4, "ascii"), "....")            # hi <= lo: empty track


class Dispatch(unittest.TestCase):
    def test_spark_follows_the_mode(self):
        self.assertEqual(g.spark([0, 1, 0, 1], 4, "block"), "\u2581\u2588\u2581\u2588")
        self.assertEqual(g.spark([0, 1], 1, "braille"), "\u2848")
        self.assertEqual(g.spark([0, 1, 0, 1], 4, "ascii"), ".@.@")
        with self.assertRaises(ValueError):
            g.spark([1], 1, "dots")
        with self.assertRaises(ValueError):
            g.bar(1, 0, 2, 4, "dots")


if __name__ == "__main__":
    unittest.main()
