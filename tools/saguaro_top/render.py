"""tools/saguaro_top/render.py - one palette, four colour levels (CLI1 step 2).

The colours are the web Monitor's dark-theme tokens (serve/web/tokens.css, the :root block): ink,
ink-soft, ink-muted, the saguaro green accent, info blue, ok green, warn amber, danger red, the
sunset focus orange.  The Monitor's colour rules come along (PROPOSAL.md #7): the green accent is
decode and anything in VRAM, info blue is prefill and RAM, warn amber is SSD and parked, status
colour lives in the badge only, temperatures at 80 C and up go danger.

Renderer maps every role rgb to what the terminal can draw:
  truecolor  ESC [ 38 ; 2 ; r ; g ; b m
  256        the nearer of the 6x6x6 cube and the 24-step grey ramp, ESC [ 38 ; 5 ; n m
  16         the nearest of the sixteen base colours, ESC [ 30-37 / 90-97 m
  none       no escapes at all
Attributes: bold is ESC [ 1 m everywhere that has attributes; dim is ESC [ 2 m except in vt100
mode, where a real VT100 has no dim (bold stands for bright there, and reset is ESC [ m).
"""
from __future__ import annotations

import re

# serve/web/tokens.css :45-60 (the dark :root block)
PALETTE = {
    "ink":         (0xF3, 0xEC, 0xE4),   # --st-ink
    "ink_soft":    (0xD8, 0xCC, 0xBF),   # --st-ink-soft
    "ink_muted":   (0xAB, 0x9B, 0x8B),   # --st-ink-muted
    "accent":      (0x62, 0xBD, 0x7C),   # --st-accent (saguaro green: decode, in VRAM)
    "accent_text": (0x93, 0xD8, 0xA7),   # --st-accent-text
    "info":        (0x38, 0xBD, 0xF8),   # --st-info (prefill, RAM)
    "info_text":   (0x7D, 0xD3, 0xFC),   # --st-info-text
    "ok":          (0x34, 0xD3, 0x99),   # --st-ok
    "warn":        (0xFB, 0xBF, 0x24),   # --st-warn (SSD, parked)
    "danger":      (0xFB, 0x71, 0x85),   # --st-danger (temperature >= 80 C, faults)
    "focus":       (0xF5, 0x9E, 0x6B),   # --st-focus (sunset orange)
    "line":        (0x37, 0x2E, 0x27),   # --st-line (rules between sections)
}

# serve/web/monitor.css :144-146 - the dark .gpumap part colours (the GPU memory bars)
PART_PALETTE = {
    "gm_weights":  (0x39, 0x87, 0xE5),   # --gm-weights
    "gm_kv":       (0x19, 0x9E, 0x70),   # --gm-kv
    "gm_act":      (0xC9, 0x85, 0x00),   # --gm-act
    "gm_prompt":   (0x1A, 0xA3, 0xBE),   # --gm-prompt
    "gm_tp":       (0x55, 0x66, 0xD0),   # --gm-tp
    "gm_drafter":  (0xD5, 0x51, 0x81),   # --gm-drafter
    "gm_pool":     (0x62, 0xBD, 0x7C),   # --gm-pool = --st-accent
    "gm_helper":   (0xA2, 0x73, 0xD1),   # --gm-helper
    "gm_vision":   (0x00, 0x83, 0x00),   # --gm-vision
    "gm_other":    (0xD9, 0x59, 0x26),   # --gm-other
    "gm_rest":     (0x7E, 0x71, 0x65),   # --gm-rest: ink-muted 60% over surface-3
    "gm_used":     (0x62, 0xBD, 0x7C),   # --gm-used = --st-accent
}
PALETTE.update(PART_PALETTE)

XTERM16 = [                                        # the base sixteen, by SGR code order
    (0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0), (0, 0, 128), (128, 0, 128),
    (0, 128, 128), (192, 192, 192), (128, 128, 128), (255, 0, 0), (0, 255, 0), (255, 255, 0),
    (0, 0, 255), (255, 0, 255), (0, 255, 255), (255, 255, 255),
]
FG16 = [30, 31, 32, 33, 34, 35, 36, 37, 90, 91, 92, 93, 94, 95, 96, 97]
CUBE_LEVELS = (0, 95, 135, 175, 215, 255)          # xterm 256's 6x6x6 colour cube

# the sixteen, chosen per role rather than nearest-by-distance: Euclidean nearest puts the
# saguaro green and the danger red onto greys, and a monitor that turns green text grey lies.
FG16_OF_ROLE = {
    "ink": 97, "ink_soft": 37, "ink_muted": 90,
    "accent": 92, "accent_text": 92, "info": 96, "info_text": 96, "ok": 36,
    "warn": 93, "danger": 91, "focus": 93, "line": 30,
    "gm_weights": 94, "gm_kv": 36, "gm_act": 93, "gm_prompt": 96, "gm_tp": 94,
    "gm_drafter": 95, "gm_pool": 92, "gm_helper": 95, "gm_vision": 32, "gm_other": 33,
    "gm_rest": 90, "gm_used": 92,
}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    """The text as it lands in cells: every escape run cut out."""
    return ANSI_RE.sub("", s)


def visible_width(s: str) -> int:
    return len(strip_ansi(s))


def _d2(a, b) -> int:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def rgb_to_xterm256(rgb: tuple[int, int, int]) -> int:
    """The nearer of the 6x6x6 cube and the grey ramp (16-231 are the cube, 232-255 the ramp)."""
    idx = [min(range(6), key=lambda i: abs(c - CUBE_LEVELS[i])) for c in rgb]
    cube = 16 + 36 * idx[0] + 6 * idx[1] + idx[2]
    cube_rgb = tuple(CUBE_LEVELS[i] for i in idx)
    gray_i = min(range(24), key=lambda i: _d2(rgb, (8 + 10 * i,) * 3))
    gray = 232 + gray_i
    gray_v = 8 + 10 * gray_i
    return cube if _d2(rgb, cube_rgb) <= _d2(rgb, (gray_v, gray_v, gray_v)) else gray


def rgb_to_16(rgb: tuple[int, int, int], role: str | None = None) -> int:
    """A base-sixteen SGR foreground code: the role's own pick when there is one (hue-safe),
    otherwise the nearest of the sixteen."""
    if role in FG16_OF_ROLE:
        return FG16_OF_ROLE[role]
    best = min(range(16), key=lambda i: _d2(rgb, XTERM16[i]))
    return FG16[best]


class Renderer:
    def __init__(self, color_level: str = "truecolor", vt100: bool = False):
        if color_level not in ("truecolor", "256", "16", "none"):
            raise ValueError(f"unknown colour level {color_level!r}")
        self.color_level = color_level
        self.vt100 = vt100

    @property
    def reset(self) -> str:
        return "\x1b[m" if self.vt100 else "\x1b[0m"

    def fg(self, role: str) -> str:
        """The set-foreground escape for a palette role ("" when colour is off)."""
        if self.color_level == "none":
            return ""
        rgb = PALETTE[role]
        if self.color_level == "truecolor":
            return f"\x1b[38;2;{rgb[0]};{rgb[1]};{rgb[2]}m"
        if self.color_level == "256":
            return f"\x1b[38;5;{rgb_to_xterm256(rgb)}m"
        return f"\x1b[{rgb_to_16(rgb, role)}m"

    def text(self, s: str, role: str | None = None, bold: bool = False,
             dim: bool = False) -> str:
        if self.color_level == "none":                 # no colour, and no attributes either:
            return s                                   # "none" means the terminal gets plain text
        codes = []
        if role:
            rgb = PALETTE[role]
            if self.color_level == "truecolor":
                codes.append(f"38;2;{rgb[0]};{rgb[1]};{rgb[2]}")
            elif self.color_level == "256":
                codes.append(f"38;5;{rgb_to_xterm256(rgb)}")
            else:
                codes.append(str(rgb_to_16(rgb, role)))
        if bold:
            codes.append("1")
        if dim and not self.vt100 and self.color_level != "none":
            codes.append("2")
        if not codes:
            return s
        return f"\x1b[{';'.join(codes)}m{s}{self.reset}"
