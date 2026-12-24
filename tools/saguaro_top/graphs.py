"""tools/saguaro_top/graphs.py - graph primitives, fixed width in every mode (CLI1 step 3).

A sparkline of `width` cells, three ways:
  braille  one cell carries 2 sample columns x 4 dot rows (btop's high-resolution line),
  block    one cell per sample, eight levels of the lower eighth blocks,
  ascii    one cell per sample, ten levels drawn from " .:-=+*#%@".
None in the series is a gap: that sample draws nothing.  A series shorter than the graph keeps its
newest samples at the right edge and pads blanks on the left; longer, the oldest samples fall off.
Whatever comes in, exactly `width` characters come out - the layout never moves (ref/PROPOSAL.md).

bar() is the horizontal meter: block/braille modes get █ over ░, the ascii mode # over dots.
"""
from __future__ import annotations

BRAILLE_BASE = 0x2800
# bits of the dot in the left / right column of a braille cell, row 0 (top) .. row 3 (bottom):
# dots 1,2,3 + 7 left, dots 4,5,6 + 8 right (Unicode braille patterns)
LEFT_BITS = (0x01, 0x02, 0x04, 0x40)
RIGHT_BITS = (0x08, 0x10, 0x20, 0x80)
BLOCK_LEVELS = "▁▂▃▄▅▆▇█"
ASCII_LEVELS = " .:-=+*#%@"


def _window(series: list, slots: int) -> list:
    if slots <= 0:
        return []
    if not series:
        return [None] * slots
    if len(series) >= slots:
        return list(series[-slots:])
    return [None] * (slots - len(series)) + list(series)      # newest at the right edge


def _scale(series: list) -> tuple[float, float] | None:
    vals = [v for v in series if v is not None]
    if not vals:
        return None
    return (min(vals), max(vals))


def _y(v: float, lo: float, hi: float, rows: int) -> int:
    """The dot row from the bottom for a value; a flat series rides the middle."""
    if hi == lo:
        return (rows - 1) // 2
    return round((v - lo) * (rows - 1) / (hi - lo))


def braille(series, width: int, height: int = 1, area: bool = False):
    """height text rows of width cells (a str when height == 1, else a list of height strings,
    top row first).  Each cell holds 2 sample columns x 4 dot rows."""
    rows = 4 * height
    slots = 2 * width
    vals = _window(series, slots)
    sc = _scale(vals)
    if sc is None:
        return " " * width if height == 1 else [" " * width] * height
    lo, hi = sc
    cells = [[0] * width for _ in range(height)]
    for s in range(slots):
        v = vals[s]
        if v is None:
            continue
        y = _y(v, lo, hi, rows)                            # dot row from the bottom
        r0 = rows - 1 - y                                  # first dot row to mark, from the top
        table = LEFT_BITS if s % 2 == 0 else RIGHT_BITS
        col = s // 2
        for r in range(r0, rows if area else r0 + 1):      # area: down to the baseline
            cells[r // 4][col] |= table[r % 4]
    lines = ["".join(chr(BRAILLE_BASE + b) if b else " " for b in row) for row in cells]
    return lines[0] if height == 1 else lines


def block(series, width: int) -> str:
    vals = _window(series, width)
    sc = _scale(vals)
    if sc is None:
        return " " * width
    lo, hi = sc
    out = []
    for v in vals:
        if v is None:
            out.append(" ")
            continue
        i = 0 if hi == lo else round((v - lo) * 7 / (hi - lo))
        out.append(BLOCK_LEVELS[i])
    return "".join(out)


def ascii_graph(series, width: int) -> str:
    vals = _window(series, width)
    sc = _scale(vals)
    if sc is None:
        return " " * width
    lo, hi = sc
    last = len(ASCII_LEVELS) - 1
    out = []
    for v in vals:
        if v is None:
            out.append(" ")
            continue
        # level 0 of the ramp is a space - that is the gap's char - so real samples start at 1
        i = 1 if hi == lo else 1 + round((v - lo) * (last - 1) / (hi - lo))
        out.append(ASCII_LEVELS[i])
    return "".join(out)


def spark(series, width: int, mode: str, height: int = 1):
    if mode == "braille":
        return braille(series, width, height)
    if mode == "block":
        return block(series, width)
    if mode == "ascii":
        return ascii_graph(series, width)
    raise ValueError(f"unknown graph mode {mode!r}")


def bar(value, lo: float, hi: float, width: int, mode: str) -> str:
    """A horizontal meter of exactly `width` cells; value None draws an empty track."""
    if mode in ("braille", "block"):
        fill, blank = "█", "░"
    elif mode == "ascii":
        fill, blank = "#", "."
    else:
        raise ValueError(f"unknown graph mode {mode!r}")
    if value is None or hi <= lo:
        frac = 0.0
    else:
        frac = min(1.0, max(0.0, (value - lo) / (hi - lo)))
    n = round(frac * width)
    return fill * n + blank * (width - n)
