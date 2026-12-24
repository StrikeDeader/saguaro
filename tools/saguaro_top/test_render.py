"""render: the palette (serve/web/tokens.css dark tokens) at each colour level, and the attributes.
Exact escape strings for fixed inputs.  No terminal needed.

    python -m unittest tools.saguaro_top.test_render
"""
from __future__ import annotations

import unittest

from tools.saguaro_top import render

# the dark :root block of serve/web/tokens.css, quoted straight from the file
TOKENS = {
    "ink": "#f3ece4", "ink_soft": "#d8ccbf", "ink_muted": "#ab9b8b",
    "accent": "#62bd7c", "accent_text": "#93d8a7",
    "info": "#38bdf8", "info_text": "#7dd3fc", "ok": "#34d399",
    "warn": "#fbbf24", "danger": "#fb7185", "focus": "#f59e6b", "line": "#372e27",
}

# serve/web/monitor.css :144-146 - the dark .gpumap part colours (the GPU memory bars)
GM_TOKENS = {
    "gm_weights": "#3987e5", "gm_kv": "#199e70", "gm_act": "#c98500",
    "gm_prompt": "#1aa3be", "gm_tp": "#5566d0", "gm_drafter": "#d55181",
    "gm_pool": "#62bd7c",     # var(--st-accent)
    "gm_helper": "#a273d1", "gm_vision": "#008300", "gm_other": "#d95926",
    "gm_used": "#62bd7c",     # var(--st-accent)
}
# --gm-rest: color-mix(in srgb, --st-ink-muted 60%, --st-surface-3): #ab9b8b 60% over #3b322b
GM_REST = "#7e7165"

# what each part role must land on at the sixteen
GM_SIXTEEN = {
    "gm_weights": 94, "gm_kv": 36, "gm_act": 93, "gm_prompt": 96, "gm_tp": 94,
    "gm_drafter": 95, "gm_pool": 92, "gm_helper": 95, "gm_vision": 32, "gm_other": 33,
    "gm_rest": 90, "gm_used": 92,
}

# what each role must land on at the sixteen (hue-safe: green stays green, red stays red)
SIXTEEN = {
    "ink": 97, "ink_soft": 37, "ink_muted": 90, "accent": 92, "accent_text": 92, "info": 96,
    "info_text": 96, "ok": 36, "warn": 93, "danger": 91, "focus": 93, "line": 30,
}
# and at the 256 (nearest of the 6x6x6 cube / grey ramp, computed once and pinned)
TWO56 = {
    "ink": 255, "ink_soft": 252, "ink_muted": 138, "accent": 72, "accent_text": 115, "info": 75,
    "info_text": 117, "ok": 78, "warn": 214, "danger": 204, "focus": 215, "line": 236,
}


class Palette(unittest.TestCase):
    def test_rgb_matches_the_css_tokens(self):
        for role, hexv in TOKENS.items():
            want = tuple(int(hexv[i:i + 2], 16) for i in (1, 3, 5))
            self.assertEqual(render.PALETTE[role], want, role)

    def test_gpu_part_rgb_matches_the_css_tokens(self):
        for role, hexv in GM_TOKENS.items():
            want = tuple(int(hexv[i:i + 2], 16) for i in (1, 3, 5))
            self.assertEqual(render.PALETTE[role], want, role)
        want = tuple(int(GM_REST[i:i + 2], 16) for i in (1, 3, 5))
        self.assertEqual(render.PALETTE["gm_rest"], want)


class Levels(unittest.TestCase):
    def test_truecolor_escapes(self):
        r = render.Renderer("truecolor")
        self.assertEqual(r.fg("accent"), "\x1b[38;2;98;189;124m")
        self.assertEqual(r.fg("ink"), "\x1b[38;2;243;236;228m")

    def test_256_escapes(self):
        r = render.Renderer("256")
        for role, n in TWO56.items():
            self.assertEqual(r.fg(role), f"\x1b[38;5;{n}m", role)

    def test_16_escapes(self):
        r = render.Renderer("16")
        for role, code in SIXTEEN.items():
            self.assertEqual(r.fg(role), f"\x1b[{code}m", role)

    def test_16_gpu_part_escapes(self):
        r = render.Renderer("16")
        for role, code in GM_SIXTEEN.items():
            self.assertEqual(r.fg(role), f"\x1b[{code}m", role)

    def test_16_keeps_hues(self):
        greyish = {30, 37, 90, 97}
        for role in ("accent", "ok", "info", "warn", "danger"):
            self.assertNotIn(SIXTEEN[role], greyish, f"{role} turned grey")

    def test_none_has_no_escapes(self):
        r = render.Renderer("none")
        self.assertEqual(r.fg("accent"), "")
        self.assertEqual(r.text("136.8", role="accent", bold=True), "136.8")


class Text(unittest.TestCase):
    def test_text_wraps_and_resets(self):
        r = render.Renderer("truecolor")
        self.assertEqual(r.text("49.6", "accent"),
                         "\x1b[38;2;98;189;124m49.6\x1b[0m")
        self.assertEqual(r.text("Idle", bold=True), "\x1b[1mIdle\x1b[0m")
        self.assertEqual(r.text("45%", "warn", bold=True, dim=True),
                         "\x1b[38;2;251;191;36;1;2m45%\x1b[0m")
        self.assertEqual(render.strip_ansi(r.text("49.6", "accent", dim=True)), "49.6")

    def test_vt100_attributes(self):
        r = render.Renderer("16", vt100=True)
        self.assertEqual(r.reset, "\x1b[m")
        self.assertEqual(r.text("now", bold=True), "\x1b[1mnow\x1b[m")   # VT100 has bold
        self.assertEqual(r.text("dim", dim=True), "dim")                 # ...but no dim
        self.assertEqual(r.text("x", "accent", bold=True), "\x1b[92;1mx\x1b[m")

    def test_visible_width(self):
        r = render.Renderer("256")
        self.assertEqual(render.visible_width(r.text(" 52.0", "ink")), 5)

    def test_bad_level(self):
        with self.assertRaises(ValueError):
            render.Renderer("18")


if __name__ == "__main__":
    unittest.main()
