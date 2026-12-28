"""tools/test_setup_menus.py - the 12-22 menu's interactive layer, checked on fakes (CPU only; no GPU, no engine,
no download, no card): the geometry hold (choose_nemochonk_geometry), both pack menus (choose_nemochonk_pack /
choose_glimmer_pack over the shared _menu_screen), the fit line (menu_budget_bytes: the cards' VRAM + this PC's
RAM, SAGUARO's mem_gb patched to a 40 GiB machine) and the about lines.

    python -m unittest tools.test_setup_menus

REVIEW-RESULT nit 2: the choosers were exercised only by scratch/smoke_menu.py, and scratch/ is gitignored - this
is that smoke committed, plus the FIX-FIRST case the smoke did not cover (an offered geometry named by --model
wins over a stale setup-before record: geo nano + installer nemochonk_geometry flash returns nano; the dead end
before the fix refused it and pointed at the command that had just failed).  choose/ask/warn/fail are faked: the
menu's screens are recorded, never shown.

CPU only; no GPU, no engine, no download, no card.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import saguaro as maya  # noqa: E402  (the menu's home)

SMALL = {"gpus": [{"index": 0, "vram_gb": 4.0}]}    # (4 GiB VRAM + 40 GiB RAM = 44 GiB: UD-Q8_K_XL is over)
BIG = {"gpus": [{"index": 0, "vram_gb": 64.0}]}


def fake_args(yes=False, **kw):
    """The setup's `a` for the choosers: the fields they read (nc_geometry, yes)."""
    return SimpleNamespace(yes=yes, **kw)


def next_pick(options, picks, default):
    """The fake choose(): the scripted pick by shown label when there is one, else the default row."""
    labels = [o[0] for o in options]
    try:
        want = next(picks)
    except StopIteration:
        want = None
    return labels.index(want) if want in labels else default


class MenuCase(unittest.TestCase):
    """The choosers' fakes: choose scripted per test, ask answered, warn recorded, fail refused and recorded."""

    answer = "y"                                    # (the confirm's answer; a test that says no sets "n")

    def setUp(self):
        self.warns = []
        self.asks = []
        self.refusals = []
        self.screens = []                           # (the shown labels of each choose() screen)
        self.screen_rows = []                       # (the full rows of each choose() screen)
        for name, fn in (("warn", self._warn), ("ask", self._ask), ("fail", self._fail)):
            p = patch.object(maya, name, fn)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(maya, "mem_gb", lambda: (40.0, 40.0))
        p.start()
        self.addCleanup(p.stop)

    def _warn(self, msg):
        self.warns.append(msg)

    def _ask(self, q, choices, default, yes):
        self.asks.append((q, default))
        return self.answer

    def _fail(self, msg, hint=None):
        self.refusals.append((msg, hint))
        raise SystemExit(1)                         # (fail(): the setup stops)

    def script(self, *labels):
        """Script choose(): the labels picked in order, the default row once they run out; screens recorded."""
        picks = iter(labels)

        def pick(question, intro, options, default, yes, outro=()):
            self.screens.append([o[0] for o in options])
            self.screen_rows.append(options)
            return next_pick(options, picks, default)

        p = patch.object(maya, "choose", pick)
        p.start()
        self.addCleanup(p.stop)

    def forbid_choose(self):
        """choose() must never run (one geometry offered: nothing to ask)."""
        def boom(*a, **kw):
            raise AssertionError("the menu asked although one geometry is offered")

        p = patch.object(maya, "choose", boom)
        p.start()
        self.addCleanup(p.stop)


class TestGeometryHold(MenuCase):
    """choose_nemochonk_geometry: the catalog's offered geometries only; the plan's stops stand (row 5)."""

    def setUp(self):
        super().setUp()
        self.forbid_choose()

    def test_the_geometry_named_wins_over_a_stale_record(self):
        # (the FIX-FIRST case: --model nemochonk-nano meets an installer record of flash - a PC that set up Flash
        #  on an older build carrying the old offer.  Before the fix the loop refused the stale "before" value
        #  even though the named geometry was offered, and its own guidance pointed at the command that failed.)
        self.assertEqual(maya.choose_nemochonk_geometry(fake_args(nc_geometry="nano"),
                                                        {"installer": {"nemochonk_geometry": "flash"}}), "nano")
        self.assertEqual(self.refusals, [], "the named offered geometry must not be refused")

    def test_flash_named_stops(self):
        with self.assertRaises(SystemExit):
            maya.choose_nemochonk_geometry(fake_args(nc_geometry="flash"), {})
        self.assertIn("flash", self.refusals[0][0])
        self.assertIn("not offered in this release", self.refusals[0][0])
        self.assertIn("--model nemochonk-nano", self.refusals[0][1])   # (the guidance works: nano is offered)

    def test_a_setup_before_of_flash_stops(self):
        with self.assertRaises(SystemExit):
            maya.choose_nemochonk_geometry(fake_args(), {"installer": {"nemochonk_geometry": "flash"}})
        self.assertIn("flash", self.refusals[0][0])

    def test_flash_named_over_a_before_of_nano_stops(self):
        # (the explicit naming decides: --model nemochonk-flash stops even when the setup before was Nano)
        with self.assertRaises(SystemExit):
            maya.choose_nemochonk_geometry(fake_args(nc_geometry="flash"),
                                           {"installer": {"nemochonk_geometry": "nano"}})
        self.assertIn("flash", self.refusals[0][0])

    def test_nothing_named_the_one_offered_geometry_is_kept(self):
        self.assertEqual(maya.choose_nemochonk_geometry(fake_args(), {}), "nano")
        self.assertEqual(maya.choose_nemochonk_geometry(fake_args(nc_geometry="nano"), {}), "nano")
        self.assertEqual(maya.choose_nemochonk_geometry(fake_args(), {"installer": {"nemochonk_geometry": "nano"}}),
                         "nano")
        self.assertEqual(self.refusals, [])

    def test_a_name_that_is_not_a_geometry_is_not_refused_by_the_hold(self):
        # (the hold refuses the catalog's geometries it does not offer; an unknown --model name never reaches
        #  here - model_option stops it first - and is not refused by the chooser)
        self.assertEqual(maya.choose_nemochonk_geometry(fake_args(nc_geometry="no-such-geometry"), {}), "nano")
        self.assertEqual(self.refusals, [])


class TestNemochonkMenu(MenuCase):
    """choose_nemochonk_pack: the first screen, \"more published files\", the fit warn + confirm."""

    def test_first_screen_more_and_the_fit_confirm(self):
        self.script("more published files", "UD-Q8_K_XL")
        got = maya.choose_nemochonk_pack(fake_args(), {}, "nano", SMALL)
        self.assertEqual(got, "ud_q8_k_xl")
        self.assertEqual(self.screens[0], ["Q2_K", "MXFP4", "more published files", "all files"])
        self.assertEqual(self.screens[1], ["UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q8_K_XL", "all files"])
        self.assertTrue(any("bigger than this PC's memory" in w for w in self.warns), self.warns)
        self.assertTrue(self.asks)
        self.assertEqual(self.asks[0][1], "n")                          # (the confirm's default is "n": back to the menu)

    def test_all_files_opens_the_tree_for_the_covered_geometry(self):
        # (REVIEW-RESULT F1 / manager decision 3: the tree goes under the packs as "all files" - the curated
        #  picks, this PC's recommendation first and marked; a pack the tree offers comes back as the menu's
        #  own answer, through its size warning + confirm)
        self.script("all files")
        got = maya.choose_nemochonk_pack(fake_args(), {}, "nano", BIG)
        self.assertEqual(got, "q2_k")                            # (the tree's rec - the first screen's default)
        self.assertTrue(self.screens[1][0].endswith(" *"), self.screens[1])   # (the recommendation, marked)

    def test_flash_keeps_the_flat_menu(self):
        # (the tree's catalog is Nano's - its files' names carry the geometry; Flash must never show Nano's
        #  files under it, offered or not)
        self.script("q2_k")
        got = maya.choose_nemochonk_pack(fake_args(), {}, "flash", BIG)
        self.assertEqual(got, "q2_k")
        self.assertNotIn("all files", self.screens[0])

    def test_a_pack_that_fits_takes_no_confirm(self):
        self.script("MXFP4")
        got = maya.choose_nemochonk_pack(fake_args(), {}, "nano", BIG)
        self.assertEqual(got, "mxfp4")
        self.assertEqual(self.warns, [])
        self.assertEqual(self.asks, [])

    def test_the_confirm_no_returns_to_the_menu(self):
        self.answer = "n"
        self.script("more published files", "UD-Q8_K_XL", "UD-Q2_K_XL")
        got = maya.choose_nemochonk_pack(fake_args(), {}, "nano", SMALL)
        self.assertEqual(got, "ud_q2_k_xl")
        self.assertEqual(len(self.warns), 1)                             # (the refused pick warned once; the next fits)

    def test_the_setup_before_s_pack_is_the_menu_s_default(self):
        self.script()
        got = maya.choose_nemochonk_pack(fake_args(), {"installer": {"quant": "q2_k"}}, "nano", BIG)
        self.assertEqual(got, "q2_k")
        self.assertEqual(self.screens, [["Q2_K", "MXFP4", "more published files", "all files"]])   # (q2_k is the default row)

    def test_the_rows_carry_the_sizes_and_the_fit_line(self):
        self.script()
        maya.choose_nemochonk_pack(fake_args(), {}, "nano", SMALL)
        # (the rows of the screen choose() was shown: the main file's size with the MTP head's beside it, and
        #  whether the file fits this PC)
        by = {r[0]: r for r in self.screen_rows[-1]}
        self.assertEqual(by["Q2_K"][1], "44.2 GB + 3.5 GB MTP head")
        self.assertIn("fits this PC", by["Q2_K"][2])
        self.assertIn("bigger than this PC's memory", by["MXFP4"][2])
        self.assertIn("more published files", by)
        self.assertIsNone(by["more published files"][1])


class TestGlimmerMenu(MenuCase):
    """choose_glimmer_pack: the six packs, the first screen's three, the same menu on every PC."""

    def test_first_screen_rows_and_default(self):
        self.script()
        got = maya.choose_glimmer_pack(fake_args(), {}, BIG)
        self.assertEqual(got, "int4_q4_k")                               # (the default: Meta's INT4 Q4_K)
        self.assertEqual(self.screens[0], ["INT4 Q4_K", "UD-Q5_K_M", "Q8_0", "more published files", "all files"])

    def test_all_files_opens_the_tree(self):
        # (REVIEW-RESULT F1 / manager decision 3: the tree goes under the packs as "all files" - every file of
        #  every quant maker, this PC's recommendation first and marked; a pack the tree offers comes back as
        #  the menu's own answer, through its size warning + confirm)
        self.script("all files")
        got = maya.choose_glimmer_pack(fake_args(), {}, BIG)
        self.assertEqual(got, "int4_q4_k")                       # (the tree's rec - the setup's default)
        self.assertTrue(self.screens[1][0].endswith(" *"), self.screens[1])   # (the recommendation, marked)

    def test_a_catalog_file_from_the_tree_ends_the_setup_with_the_open_item(self):
        # (item 4's path: a file the setup does not pack as a pack - UD-IQ4_XS, released from held by F2 - is
        #  taken with its companions and the setup ends with the open-item note; tree_route, under --preview
        #  the download is said, never done)
        self.script("all files", "UD-IQ4_XS")
        ended = []
        orig = maya.tree_leaf_take
        maya.tree_leaf_take = lambda a, model_id, leaf, why: ended.append((model_id, leaf))
        try:
            with self.assertRaises(SystemExit):
                maya.choose_glimmer_pack(fake_args(), {}, BIG)
        finally:
            maya.tree_leaf_take = orig
        self.assertEqual(ended, [("glimmer", "unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ4_XS")])

    def test_the_setup_before_s_pack_is_kept_as_the_default(self):
        self.script()
        got = maya.choose_glimmer_pack(fake_args(), {"installer": {"quant": "ud_q5_k_m"}}, BIG)
        self.assertEqual(got, "ud_q5_k_m")

    def test_drill_down_reaches_the_rest(self):
        self.script("more published files", "UD-Q6_K_XL")
        got = maya.choose_glimmer_pack(fake_args(), {}, BIG)
        self.assertEqual(got, "ud_q6_k_xl")

    def test_the_rows_carry_both_sizes(self):
        self.script()
        maya.choose_glimmer_pack(fake_args(), {}, BIG)
        by = {r[0]: r for r in self.screen_rows[-1]}
        self.assertEqual(by["INT4 Q4_K"][1], "15.7 GB + 1.9 GB DFlash-2 drafter")
        self.assertEqual(by["Q8_0"][1], "29.6 GB + 3.0 GB DFlash-2 drafter")

    def test_a_mac_budget_is_the_working_set_not_working_set_plus_ram(self):
        # (unified memory: a 16 GB Mac's GPU gets 13.6 GB - that is not in addition to the 40 GiB the
        #  mem_gb patch pretends this machine has; Q8_0 and even INT4 Q4_K warn, named by the working set)
        mac = {"backend": "metal", "gpus": [{"index": 0, "vram_gb": 13.6}]}
        self.assertAlmostEqual(maya.menu_budget_bytes(mac), 13.6 * (1 << 30))
        self.script("Q8_0")
        self.assertEqual(maya.choose_glimmer_pack(fake_args(), {}, mac), "q8_0")
        self.assertTrue(any("bigger than this PC's memory" in w and "Metal's working set" in w
                            for w in self.warns), self.warns)
        self.assertTrue(self.asks)


class TestAboutLines(unittest.TestCase):
    """The two families' about lines: the menu, text only, Flash unoffered."""

    def test_nemochonk_about(self):
        a = maya.nemochonk_about()
        self.assertIn("more published files", a)
        self.assertIn("text only", a)
        self.assertIn("not offered in this release", a)
        self.assertIn("UD-Q2_K_XL", a)
        self.assertIn("UD-Q3_K_XL", a)
        self.assertIn("UD-Q8_K_XL", a)
        self.assertIn("Flash", a)

    def test_glimmer_about(self):
        g = maya.glimmer_about()
        self.assertIn("more published files", g)
        self.assertIn("reads pictures and video", g)   # (gl-pictures-141: the default pack's mmproj)
        self.assertIn("INT4 Q4_K", g)


if __name__ == "__main__":
    unittest.main()