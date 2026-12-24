"""caps.detect over environment combinations: COLORTERM/TERM/NO_COLOR, isatty, the --colors and
--graph overrides, --vt100.  No terminal needed - everything is passed in.

    python -m unittest tools.saguaro_top.test_caps
"""
from __future__ import annotations

import unittest

from tools.saguaro_top import caps


class ColorLevel(unittest.TestCase):
    def test_truecolor(self):
        env = {"COLORTERM": "truecolor", "TERM": "xterm-256color"}
        self.assertEqual(caps.detect_color_level(env, True), "truecolor")
        self.assertEqual(caps.detect_color_level({"COLORTERM": "24bit", "TERM": "alacritty"}, True),
                         "truecolor")

    def test_256(self):
        self.assertEqual(caps.detect_color_level({"TERM": "xterm-256color"}, True), "256")
        self.assertEqual(caps.detect_color_level({"TERM": "screen-256color"}, True), "256")

    def test_16(self):
        self.assertEqual(caps.detect_color_level({"TERM": "xterm"}, True), "16")
        self.assertEqual(caps.detect_color_level({"TERM": "linux"}, True), "16")
        self.assertEqual(caps.detect_color_level({"TERM": "foot"}, True), "16")

    def test_none(self):
        self.assertEqual(caps.detect_color_level({}, True), "none")                    # no TERM
        self.assertEqual(caps.detect_color_level({"TERM": "dumb"}, True), "none")
        self.assertEqual(caps.detect_color_level({"TERM": "vt100"}, True), "none")     # DEC: no colour
        self.assertEqual(caps.detect_color_level({"TERM": "vt220"}, True), "none")
        self.assertEqual(caps.detect_color_level({"TERM": "xterm-256color", "NO_COLOR": "1"}, True),
                         "none")
        self.assertEqual(caps.detect_color_level({"TERM": "xterm-256color", "NO_COLOR": ""}, True),
                         "256")                                                        # empty: not set

    def test_pipe_never_colours(self):
        env = {"COLORTERM": "truecolor", "TERM": "xterm-256color"}
        self.assertEqual(caps.detect_color_level(env, False), "none")

    def test_override_wins(self):
        env = {"COLORTERM": "truecolor", "TERM": "xterm-256color"}
        self.assertEqual(caps.detect_color_level(env, True, "16"), "16")
        self.assertEqual(caps.detect_color_level(env, False, "256"), "256")            # --colors on a pipe
        with self.assertRaises(ValueError):
            caps.detect_color_level(env, True, "rainbow")


class GraphMode(unittest.TestCase):
    def test_utf8_bring_braille(self):
        self.assertEqual(caps.detect_graph(True, False, None, "UTF-8"), "braille")
        self.assertEqual(caps.detect_graph(True, False, None, "utf-8"), "braille")

    def test_not_utf8_falls_to_ascii(self):
        self.assertEqual(caps.detect_graph(True, False, None, "cp437"), "ascii")
        self.assertEqual(caps.detect_graph(True, True, None, "UTF-8"), "ascii")        # --vt100
        self.assertEqual(caps.detect_graph(False, False, None, "UTF-8"), "ascii")      # a pipe

    def test_override_wins(self):
        self.assertEqual(caps.detect_graph(True, False, "block", "UTF-8"), "block")
        self.assertEqual(caps.detect_graph(True, True, "braille", "cp437"), "braille")  # --vt100 --graph braille
        with self.assertRaises(ValueError):
            caps.detect_graph(True, False, "dots", "UTF-8")


class DetectAll(unittest.TestCase):
    def test_env_combination(self):
        env = {"COLORTERM": "truecolor", "TERM": "xterm-256color"}
        c = caps.detect(env=env, is_tty=True, encoding="UTF-8")
        self.assertEqual((c.color_level, c.graph, c.vt100), ("truecolor", "braille", False))

    def test_vintage_vt100_mode(self):
        c = caps.detect(env={"COLORTERM": "truecolor", "TERM": "xterm-256color"}, is_tty=True,
                        vt100=True, encoding="UTF-8")
        self.assertEqual((c.color_level, c.graph, c.vt100), ("none", "ascii", True))

    def test_vintage_overrides_still_win(self):
        c = caps.detect(env={"TERM": "vt100"}, is_tty=True, colors="16", graph="block", vt100=True,
                        encoding="UTF-8")
        self.assertEqual((c.color_level, c.graph, c.vt100), ("16", "block", True))

    def test_dumb_pipe(self):
        c = caps.detect(env={"TERM": "dumb"}, is_tty=False, encoding="UTF-8")
        self.assertEqual((c.color_level, c.graph), ("none", "ascii"))


class Utf8Output(unittest.TestCase):
    def test_names(self):
        self.assertTrue(caps.utf8_output("UTF-8"))
        self.assertTrue(caps.utf8_output("utf_8"))
        self.assertFalse(caps.utf8_output("ascii"))
        self.assertFalse(caps.utf8_output("latin-1"))


if __name__ == "__main__":
    unittest.main()


class Utf8Locale(unittest.TestCase):
    def test_locale_fallback_reads_utf_dash_8(self):
        from unittest import mock
        for loc in ("en_US.UTF-8", "C.utf8", "de_DE.utf-8"):
            with mock.patch.dict(caps.os.environ, {"LC_ALL": "", "LC_CTYPE": "", "LANG": loc}):
                self.assertTrue(caps.utf8_output(encoding=""), loc)
        with mock.patch.dict(caps.os.environ, {"LC_ALL": "", "LC_CTYPE": "", "LANG": "C"}):
            self.assertFalse(caps.utf8_output(encoding=""))
