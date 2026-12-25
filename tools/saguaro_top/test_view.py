"""view: the whole screen, rendered from the real payload ref/metrics-mangonel.json.

Golden text files at 80x24, 120x40 and 200x60 for every colour level x graph mode (36 of them,
goldens/<size>-<level>-<graph>.txt); the 'none' goldens must carry no escape codes at all, so a
plain VT100 gets plain text.  Plus the layout disciplines: a frame is always exactly `height`
lines of at most `width` cells; sections drop in the fixed order system -> Experts/Context ->
Conversations on short screens, and 80x24 still shows header, Throughput, Now and GPUs; and
successive payloads with changing values render at exactly the same widths and rows - nothing
jumps (ref/PROPOSAL.md).

    python -m unittest tools.saguaro_top.test_view

To re-pin the goldens after an intended layout change:
    SAGUARO_TOP_GOLDENS_UPDATE=1 python -m unittest tools.saguaro_top.test_view
"""
from __future__ import annotations

import copy
import json
import os
import unittest
from pathlib import Path

from tools.saguaro_top import view
from tools.saguaro_top.render import Renderer, strip_ansi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLDENS = HERE / "goldens"
SIZES = ((80, 24), (120, 40), (200, 60))
LEVELS = ("truecolor", "256", "16", "none")
GRAPHS = ("braille", "block", "ascii")
UPDATE = os.environ.get("SAGUARO_TOP_GOLDENS_UPDATE") == "1"

BRAILLE = "\u2800\u28ff"
BLOCKS = "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"


def payload():
    m = json.loads((HERE / "fixtures" / "metrics-mangonel.json").read_text(encoding="utf-8"))
    h = json.loads((HERE / "fixtures" / "health-mangonel.json").read_text(encoding="utf-8"))
    return m, h


def mutate(m: dict) -> dict:
    """The same engine a few seconds on: values change, magnitudes change, a GPU kind loses the
    figures NVML could not read - the geometry must not."""
    b = copy.deepcopy(m)
    b["live"]["tok_s"] = 7.1
    b["live"]["prefill_tok_s"] = 1577.5
    b["live"]["writing"] = 0
    b["live"]["reading_n"] = 1
    b["live"]["queued"] = 12
    for c in b["live"]["chats"]:
        c["generated"] = 15497
        c["elapsed_s"] = 3661.2
        c["tok_s"] = 106.8
        c["max_tokens"] = 999999
    b["live"]["chats"][0]["paused_for_priority"] = True
    for c in b["live"]["conversations"]:
        if c.get("idle_s") is not None:
            c["idle_s"] = 9500.5
    b["context"]["used"]["tokens"] = 999
    b["context"]["free"] = 8388009
    b["context"]["parked"]["tokens"] = 12
    b["context"]["parked"]["conversations"] = 1
    b["tiers"]["now"].update(vram_used=999.5, ram_used=0.0, tok_s=5.55,
                             ram_fetch=999.9, disk=8888.0)
    b["hardware"].update(cpu=5.0, ram_used=1024, ram_total=2748779069440, gpu_power=12345.0,
                         gpu_temp=None, gpu_util=1000.0, gpu_power_limit=None,
                         gpu_pcie_rx_mb=123456789.0)
    g0 = b["hardware"]["gpus"][0]
    g0.update(util=37.0, power=1234.5, power_limit=1200.0, temp=101, pcie_rx_mb=12345678.0)
    for g in b["hardware"]["gpus"][1:]:
        g.update(util=None, power=None, power_limit=None, temp=None, pcie_rx_mb=None)
    b["gpu_map"] = []
    b["totals"]["requests"] = 9999999
    b["totals"]["peak_prefill_engine"]["tok_s"] = 5.0
    return b


def widths(lines):
    return [len(strip_ansi(s)) for s in lines]


class Goldens(unittest.TestCase):
    def test_frame_matches_the_golden(self):
        m, h = payload()
        GOLDENS.mkdir(exist_ok=True)
        for (w, hh) in SIZES:
            for lvl in LEVELS:
                for graph in GRAPHS:
                    lines = view.build(m, h, Renderer(lvl), graph, w, hh)
                    text = "\n".join(lines) + "\n"
                    path = GOLDENS / f"{w}x{hh}-{lvl}-{graph}.txt"
                    if UPDATE:
                        path.write_text(text, encoding="utf-8")
                        continue
                    self.assertTrue(path.exists(), f"{path.name} missing - run with "
                                                   "SAGUARO_TOP_GOLDENS_UPDATE=1")
                    self.assertEqual(path.read_text(encoding="utf-8"), text, path.name)

    def test_frame_shape(self):
        m, h = payload()
        for (w, hh) in SIZES:
            for lvl in LEVELS:
                for graph in GRAPHS:
                    lines = view.build(m, h, Renderer(lvl), graph, w, hh)
                    self.assertEqual(len(lines), hh, f"{w}x{hh} {lvl} {graph}")
                    for i, s in enumerate(lines):
                        self.assertLessEqual(len(strip_ansi(s)), w,
                                             f"{w}x{hh} {lvl} {graph} line {i}")

    def test_none_level_has_no_escape_codes(self):
        m, h = payload()
        for (w, hh) in SIZES:
            for graph in GRAPHS:
                path = GOLDENS / f"{w}x{hh}-none-{graph}.txt"
                if UPDATE:
                    self.skipTest("updating goldens")
                self.assertNotIn("\x1b", path.read_text(encoding="utf-8"), path.name)

    def test_visible_text_is_the_same_at_every_colour_level(self):
        m, h = payload()
        for payload_pair in (m, mutate(m)):
            for (w, hh) in SIZES:
                for graph in GRAPHS:
                    base = [strip_ansi(s) for s in
                            view.build(payload_pair, h, Renderer("none"), graph, w, hh)]
                    for lvl in ("truecolor", "256", "16"):
                        got = [strip_ansi(s) for s in
                               view.build(payload_pair, h, Renderer(lvl), graph, w, hh)]
                        self.assertEqual(base, got, f"{w}x{hh} {graph} {lvl}")

    def test_no_dangling_escape_sequences(self):
        m, h = payload()
        for (w, hh) in SIZES:
            for lvl in ("truecolor", "256", "16"):
                for graph in GRAPHS:
                    for i, s in enumerate(view.build(m, h, Renderer(lvl), graph, w, hh)):
                        self.assertNotIn("\x1b", strip_ansi(s),
                                         f"{w}x{hh} {lvl} {graph} line {i}")

    def test_colour_levels_do_carry_escapes(self):
        m, h = payload()
        lines = view.build(m, h, Renderer("truecolor"), "braille", 120, 40)
        self.assertTrue(any("\x1b[" in s for s in lines))

    def test_graph_kinds_land_in_the_frames(self):
        m, h = payload()
        for (w, hh) in SIZES:
            bra = "\n".join(view.build(m, h, Renderer("none"), "braille", w, hh))
            blk = "\n".join(view.build(m, h, Renderer("none"), "block", w, hh))
            asc = "\n".join(view.build(m, h, Renderer("none"), "ascii", w, hh))
            self.assertTrue(any(BRAILLE[0] <= c <= BRAILLE[1] for c in bra))
            self.assertTrue(any(c in BLOCKS for c in blk))
            self.assertFalse(any(BRAILLE[0] <= c <= BRAILLE[1] or c in BLOCKS
                                 or c in "\u2591\u2592\u2593\u2588" for c in asc))


class Drops(unittest.TestCase):
    def test_minimum_80x24_keeps_the_kept_sections(self):
        m, h = payload()
        lines = view.build(m, h, Renderer("none"), "ascii", 80, 24)
        text = "\n".join(lines)
        self.assertIn("saguaro-monitor", text)
        self.assertIn("DECODE", text)
        self.assertIn("NOW", text)
        self.assertIn("GPU 0", text)
        self.assertNotIn("CONVERSATION", text)
        self.assertNotIn("EXPERTS", text)
        self.assertNotIn("SYSTEM", text)

    def test_drop_order_is_fixed(self):
        m, h = payload()
        seen = []
        for hh in (24, 26, 29, 31, 32, 40):
            text = "\n".join(view.build(m, h, Renderer("none"), "ascii", 120, hh))
            seen.append((hh, "SYSTEM" in text, "EXPERTS" in text, "CONVERSATION" in text,
                         "GPU 0" in text))
        #                       SYSTEM   MEM      CONVS    GPUs kept throughout
        self.assertEqual(seen, [(24, False, False, False, True),
                                (26, False, False, False, True),
                                (29, False, False, True, True),
                                (31, False, True, True, True),
                                (32, True, True, True, True),
                                (40, True, True, True, True)])

    def test_many_requests_and_gpus_still_fit(self):
        m, h = payload()
        m["live"]["chats"] = m["live"]["chats"] * 5
        m["live"]["writing"] = 10
        lines = view.build(m, h, Renderer("none"), "ascii", 80, 24)
        self.assertEqual(len(lines), 24)
        text = "\n".join(lines)
        self.assertIn("more", text)
        self.assertIn("GPU 0", text)
        self.assertIn("Queued", text)

    def test_hundreds_of_requests_still_keep_the_gpu_section(self):
        m, h = payload()
        m["live"]["chats"] = m["live"]["chats"] * 40
        m["live"]["writing"] = 80
        lines = view.build(m, h, Renderer("none"), "ascii", 80, 24)
        self.assertEqual(len(lines), 24)
        text = "\n".join(lines)
        self.assertIn("NOW", text)
        self.assertIn("Queued", text)
        self.assertIn("more", text)                       # the Now rows trimmed, with +N more
        self.assertIn("GPU 0", text)                      # the GPU section never hard-truncates
        self.assertIn("All", text)


class NothingJumps(unittest.TestCase):
    def test_same_layout_for_changing_payloads(self):
        m, h = payload()
        b = mutate(m)
        for graph in ("braille", "ascii"):
            for (w, hh) in SIZES + ((80, 30), (90, 25)):
                fa = view.build(m, h, Renderer("none"), graph, w, hh)
                fb = view.build(b, h, Renderer("none"), graph, w, hh)
                self.assertEqual(widths(fa), widths(fb), f"{w}x{hh} {graph}")
                for i, (x, y) in enumerate(zip(fa, fb)):
                    self.assertEqual("\x1b" in x, "\x1b" in y, f"{w}x{hh} line {i}")

    def test_mutated_payload_never_overflows(self):
        m, h = payload()
        b = mutate(m)
        for (w, hh) in SIZES:
            for lvl in LEVELS:
                for graph in GRAPHS:
                    for i, s in enumerate(view.build(b, h, Renderer(lvl), graph, w, hh)):
                        self.assertLessEqual(len(strip_ansi(s)), w,
                                             f"{w}x{hh} {lvl} {graph} line {i}")

    def test_the_pill_never_changes_width(self):
        m, h = payload()
        states = []
        for mod in ("writing", "reading", "paused", "idle"):
            x = copy.deepcopy(m)
            x["live"]["writing"] = 2 if mod == "writing" else 0
            x["live"]["reading_n"] = 1 if mod == "reading" else 0
            for c in x["live"]["chats"]:
                c["paused_for_priority"] = mod == "paused"
            states.append(x)
        pills = []
        for x in states:
            line = view.build(x, h, Renderer("none"), "ascii", 80, 24)[0]
            pills.append(line[line.index("["):line.index("]") + 1])
        line = view.build(None, h, Renderer("none"), "ascii", 80, 24,
                          "connection refused: 127.0.0.1") [0]
        pills.append(line[line.index("["):line.index("]") + 1])
        self.assertEqual(len(set(pills)), 5, pills)          # all different words...
        self.assertEqual(len({len(p) for p in pills}), 1, pills)  # ...all the same width


class Footer(unittest.TestCase):
    """CLI3: the footer line (the keys' help / paused strip) pins the last line; the frame
    stays exactly `height` lines and nothing above it moves when the sections still fit."""

    def test_footer_keeps_the_height_and_the_layout(self):
        m, h = payload()
        for (w, hh) in ((80, 24), (120, 40)):
            base = view.build(m, h, Renderer("none"), "ascii", w, hh)
            got = view.build(m, h, Renderer("none"), "ascii", w, hh,
                             footer="q quit  -  p resume")
            self.assertEqual(len(got), hh, f"{w}x{hh}")
            self.assertEqual(strip_ansi(got[-1]), "q quit  -  p resume")
            self.assertEqual(got[:hh - 1], base[:hh - 1], f"{w}x{hh} above the footer")

    def test_footer_is_cut_to_the_width_and_styled_like_the_rest(self):
        m, h = payload()
        long = "q quit  ·  c colours: truecolor  ·  g graph: braille  ·  p pause  ·  ? help"
        self.assertGreater(len(long), 40)
        for lvl in ("none", "16", "truecolor"):
            got = view.build(m, h, Renderer(lvl), "ascii", 40, 40, footer=long)
            vis = strip_ansi(got[-1])
            self.assertEqual(len(vis), 40, lvl)
            self.assertTrue(vis.endswith("\u2026" if len(long) <= 40 else ">"),
                            lvl)                                    # ascii graph: ">" cut
            self.assertEqual("\x1b" in got[-1], lvl != "none", lvl)
            self.assertFalse("\x1b" in vis, lvl)         # no escape hides inside the text

    def test_footer_survives_the_disconnected_frame(self):
        m, h = payload()
        got = view.build(m, h, Renderer("none"), "ascii", 80, 24, "connection refused",
                         footer="paused - p resumes")
        self.assertEqual(len(got), 24)
        self.assertIn("down", got[0])
        self.assertEqual(strip_ansi(got[-1]), "paused - p resumes")


class Disconnected(unittest.TestCase):
    def test_layout_survives_a_lost_server(self):
        m, h = payload()
        good = view.build(m, h, Renderer("none"), "ascii", 120, 40)
        lost = view.build(m, h, Renderer("none"), "ascii", 120, 40, "connection refused")
        self.assertEqual(widths(good), widths(lost))
        self.assertIn("down", lost[0])
        first = view.build(None, h, Renderer("none"), "ascii", 120, 40,
                           "no route to host")
        self.assertEqual(len(first), 40)
        self.assertIn("down", first[0])


class Parked(unittest.TestCase):
    """The CONTEXT row's parked slot with a payload that has nothing parked (the same mangonel
    fixture with the context's parked figures zeroed or dropped): a clean fixed-width "0 parked",
    never "- ... \u00d7-", and the rest of the row keeps its columns."""

    def test_no_parked_conversations_get_a_clean_slot(self):
        m, h = payload()
        variants = ({}, {"tokens": None, "conversations": None},
                    {"tokens": 0, "conversations": 0, "bytes": 0})
        for i, parked in enumerate(variants):
            b = copy.deepcopy(m)
            b["context"]["parked"] = parked
            for (w, hh) in ((120, 40), (200, 60)):
                base = next(s for s in view.build(m, h, Renderer("none"), "ascii", w, hh)
                            if "CONTEXT" in s)
                got = next(s for s in view.build(b, h, Renderer("none"), "ascii", w, hh)
                           if "CONTEXT" in s)
                self.assertIn("0 parked", got, f"variant {i} {w}x{hh}")
                self.assertNotIn("\u00d7-", got, f"variant {i} {w}x{hh}")
                self.assertNotIn("- parked", got, f"variant {i} {w}x{hh}")
                self.assertEqual(len(base), len(got), f"variant {i} {w}x{hh}")
                self.assertEqual(base.rindex(" free"), got.rindex(" free"),
                                 f"variant {i} {w}x{hh}")


if __name__ == "__main__":
    unittest.main()
