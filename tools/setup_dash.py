"""The dashboard on Saguaro's screen once it runs (setup_tui.py) - and the same dashboard standalone, attached to a
running server (tools/saguaro_top/main.py: `./saguaro.sh monitor`).  Its sections follow the web Monitor's structure
and wording (serve/web/monitor.js, read from the server's GET /metrics once a second): a numbers card (the decode
and prefill speeds big, per chat against the engine total, the drafts kept and the cache hit), NOW (what every
running request is doing, with its priority), the Conversations and Recent requests tables (one row a conversation,
live / parked / on disk, context used, reused %, took m:ss), the Context card (used against the ceiling, the K/V
split VRAM / RAM, parked), the Experts card (where the tiers live, per engine), the GPUs and the system strip.
Fixed-width slots, nothing jumps; in binsider's boxes and the dashboard's desert colours (setup_look.py).  The graphs
draw blocks; b switches them to btop-style braille (two samples a character, graphs.braille() reused from the plain
monitor) and back.  While the model loads, a box of its
own instead: how far the start is (the engine log's warm-up of each GPU's experts), which GPU, how long."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from datetime import datetime

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Center, Horizontal, Vertical, VerticalScroll
from textual.widgets import Static

from saguaro_top import graphs as top_graphs
from setup_bridge import LoadWatch
from setup_look import (ACCENT, ACCENT_TEXT, DANGER, EDGE, FAINT, INFO_TEXT, INK, INK_SOFT, LINE, MUTED, OK,
                        QUADRANTS, SCREEN_VARS, THEME, WARN, Card, bar, clock, gradient, hints, serving_card, title)

# font8x8's digits (public domain, as the logo's letters), for the throughput in big
DIGITS = {"0": (0x3E, 0x63, 0x73, 0x7B, 0x6F, 0x67, 0x3E, 0x00), "1": (0x0C, 0x0E, 0x0C, 0x0C, 0x0C, 0x0C, 0x3F, 0x00),
          "2": (0x1E, 0x33, 0x30, 0x1C, 0x06, 0x33, 0x3F, 0x00), "3": (0x1E, 0x33, 0x30, 0x1C, 0x30, 0x33, 0x1E, 0x00),
          "4": (0x38, 0x3C, 0x36, 0x33, 0x7F, 0x30, 0x78, 0x00), "5": (0x3F, 0x03, 0x1F, 0x30, 0x30, 0x33, 0x1E, 0x00),
          "6": (0x1C, 0x06, 0x03, 0x1F, 0x33, 0x33, 0x1E, 0x00), "7": (0x3F, 0x33, 0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x00),
          "8": (0x1E, 0x33, 0x33, 0x1E, 0x33, 0x33, 0x1E, 0x00), "9": (0x1E, 0x33, 0x33, 0x3E, 0x30, 0x18, 0x0E, 0x00),
          ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00), "-": (0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x00),
           " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
           "%": (0x00, 0x63, 0x33, 0x18, 0x0C, 0x66, 0x63, 0x00),
           "k": (0x02, 0x02, 0x12, 0x0A, 0x06, 0x0A, 0x12, 0x00)}   # (S13 review: the big digits take a k past 999.9)
BLOCKS = "▁▂▃▄▅▆▇█"
TIERS = (("ram_fetch", "From RAM", INFO_TEXT, "/tok"), ("disk", "From SSD", WARN, "/tok"),
         ("promo", "Promoted", ACCENT, "/tok"))   # per token
# DeepSeek's (maya-ds4): experts the CPU lane computed, MB the storage read (Linux), the cache's moves, the n-gram
# memory's (Engram) read time - each a token
TIERS_DS4 = (("cpu", "On the CPU", INFO_TEXT, "/tok"), ("disk_mb", "Disk reads", WARN, " MB/tok"),
             ("promo", "Promoted", ACCENT, "/tok"), ("engram_ms", "N-gram memory", ACCENT, " ms/tok"))
# MiniMax's (maya-mm3): GLM's keys, but the experts VRAM does not hold are computed on the CPU from pinned RAM
TIERS_MM3 = (("ram_fetch", "On the CPU", INFO_TEXT, "/tok"), ("disk", "From SSD", WARN, "/tok"),
             ("promo", "Promoted", ACCENT, "/tok"))
# Hy4-Flash's (saguaro-hy4): the experts VRAM does not hold are computed on the CPU from RAM; its n-gram table's read
TIERS_HY4 = (("cpu", "On the CPU", INFO_TEXT, "/tok"), ("engram_ms", "N-gram memory", ACCENT, " ms/tok"))
# Qwen3.8-Flash-Next's (saguaro-qfn, the web monitor.js qfn set): the CPU computes the experts VRAM does not hold,
# from RAM or read from the model file
TIERS_QFN = (("promo", "Promoted", ACCENT, "/tok"), ("ram_fetch", "From RAM", INFO_TEXT, "/tok"),
             ("disk", "From SSD", WARN, "/tok"))
TIPS = {   # the Monitor's advice under the tiers, said shorter as the box narrows (one line: the longest that fits)
    "disk": ("Many experts are read from the SSD for every token: more RAM, a smaller model or a shorter context "
             "makes answers faster.", "Many experts come from the SSD: more RAM or a shorter context is faster.",
             "Experts come from the SSD: more RAM helps."),
    "ram": ("Most misses come from RAM over PCIe: more VRAM (or a second GPU) keeps more experts on the card.",
            "Most misses come from RAM: more VRAM keeps more experts on the GPU.",
            "Misses come from RAM: more VRAM helps."),
    "ds4_disk": ("Much of every token is read from the SSD: more RAM keeps more of the model's experts cached, and "
                 "answers get faster.", "Much of every token comes from the SSD: more RAM is faster.",
                 "Reads from the SSD: more RAM helps."),
    "ds4_cpu": ("Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card.",
                "Most experts run on the CPU: more VRAM keeps more on the GPU.", "CPU-bound: more VRAM helps.")}
FINISH = {"stop": ("Done", OK), "length": ("Max tokens", INK_SOFT), "cancel": ("Stopped", WARN),
          "disconnect": ("Closed", WARN), "error": ("Error", DANGER)}
API = {"web": "Chat", "openai": "OpenAI", "anthropic": "Anthropic"}


def num(n):
    """A number from /metrics - the engine's INFO facts come as text ("107.8") - else None."""
    try:
        return None if n is None or isinstance(n, bool) else float(n)
    except (TypeError, ValueError):
        return None


def fmt(n, d: int = 0) -> str:
    n = num(n)
    return "–" if n is None else f"{n:,.{d}f}"


def kfmt(n) -> str:
    return "–" if n is None else f"{n / 1000:,.{0 if n >= 10000 else 1}f}k" if n >= 1000 else fmt(n)


def ctxfmt(n) -> str:
    return f"{n // 1024}K" if n and n % 1024 == 0 else kfmt(n)


def gb(b, d: int = 1) -> str:                           # binary GB, as the web Monitor shows memory
    return "–" if b is None else fmt(b / 2**30, d)


def compact(n) -> str:                                  # token counts at 3 significant figures (the web compact())
    if n is None:
        return "–"
    n = float(n)
    neg, a = n < 0, abs(float(n))
    for scale, unit in ((1e6, "M"), (1e3, "k")):
        if a >= scale:
            v = a / scale
            s = f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")
            if len(s) > 4:
                s = "999"
            return ("-" + s if neg else s) + unit
    s = f"{n:.0f}"
    return s if len(s) <= 5 else "-999M" if neg else "999M"


def dur(s) -> str:                                      # durations m:ss / h:mm:ss in the TIME column's fixed 8
    if s is None:
        return "–"
    s = int(round(s))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    # (past 99 h the cell reads its top - "99:00:47" for 101 h would look like a real clock; the 8 cells hold)
    return "99:59:59" if h > 99 else (f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}")


def ago_s(s) -> str:                                    # ages compact: 45s, 2m, 1h 34m (the web agoShort())
    if s is None:
        return "–"
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    # (past 999 h the same top as dur's: the honest clamp, and the TIME cell stays 8)
    return "999h 59m" if s >= 1000 * 3600 else f"{s // 3600}h {(s % 3600) // 60}m"


# the priority badge (the web PRIO, task f1): H / N / L in one cell; "set here" gets the dot
PRIO = {"high": ("H", ACCENT_TEXT), "normal": ("N", INK_SOFT), "low": ("L", MUTED)}
# the state words of a running chat / conversation (the web CHAT_STATES / CONV_STATES)
STATE = {"queued": ("Queued", MUTED), "waiting": ("Waiting", MUTED), "reading": ("Reading", INFO_TEXT),
         "thinking": ("Thinking", ACCENT_TEXT), "writing": ("Writing", ACCENT_TEXT), "tool": ("Tool call", WARN)}
PAUSED = ("Paused", WARN)
# S13: every column of every table a fixed width - the longest value it can ever hold (STATE "Tool call"; PRIORITY
# "Normal" and its dot; #ID "12345" with its hash; CTX "10.0M" (compact's widest); CACHE "999.9 GB"; OUT "99.9M out";
# TOK/S "999.9" or a k suffix; TIME "99:59:59"), the header and the rows built from this one table.  A value that
# could still grow (turn counts, huge rates) shortens to k/M instead of widening the column, and the CONVERSATION
# column is the only one that flexes.  The NOW rows use the same state / id / rate / time slots.
CW = {"state": 9, "prio": 8, "id": 6, "turns": 5, "ctx": 5, "cache": 8, "out": 9, "rate": 5, "time": 8}
CW_FIXED = sum(CW.values()) + len(CW) + 1               # the fixed cells, their separating spaces, the leading one


# the same three levels in their Monitor words (the web badge is H / N / L with the words only in its tooltip, which a
# terminal has no way to show): the Conversations table's column says High / Normal / Low, "–" when the row has none
PRIO_WORD = {"high": "High", "normal": "Normal", "low": "Low"}
PRIO_W = CW["prio"]                                     # (the column's fixed width: "Normal" and its dot fit in it)


def prio_tag(p, set_here: bool = False) -> str:         # the priority badge (the web PRIO, task f1): H / N / L in
    x = PRIO.get(p)                                      # a fixed 2-cell slot ("set here" gets the dot)
    return "– " if not x else x[0] + ("•" if set_here else " ")


def prio_word(p, set_here: bool = False) -> str:        # the priority spelled out in the web's words, in the fixed
    w = PRIO_WORD.get(p)                                 # PRIO_W-cell slot ("set here" gets the same dot, and a row
    return ("–" if not w else w + ("•" if set_here else "")).ljust(PRIO_W)   # with none keeps its dash)


def prio_role(p) -> str:
    return PRIO.get(p, ("", MUTED))[1]


def meter(frac, width: int, role: str) -> Text:         # a progress meter (the web .nmeter): accent on a faint track
    done = round(min(max(frac or 0.0, 0.0), 1.0) * width)
    return Text.assemble(("█" * done, role), ("░" * (width - done), LINE))


def seg_bar(segs, total, width: int) -> Text:
    """One bar of exactly `width` cells split by the segment's share (the web .sbar); what no segment claims draws
    as the track."""
    segs = [(max(0.0, float(v or 0.0)), role) for v, role in segs]
    whole = max(float(total or 0.0), sum(v for v, _ in segs))
    if width <= 0:
        return Text("")
    if whole <= 0 or not any(v > 0 for v, _ in segs):
        return Text("░" * width, LINE)
    floats = [(v / whole) * width for v, _ in segs]
    counts = [int(f) for f in floats]
    left = width - sum(counts)
    for i in sorted(range(len(segs)), key=lambda k: floats[k] - int(floats[k]), reverse=True):
        if left <= 0:
            break
        counts[i] += 1
        left -= 1
    out = [("█" * c, role) for c, (_, role) in zip(counts, segs)]
    if left > 0:
        out.append(("░" * left, LINE))
    return Text.assemble(*out)


def big(s: str) -> list:
    """`s` (digits, ".", "-") in font8x8, 2 x 2 pixels to a character; a "." keeps only its own two columns."""
    rows = [""] * 4
    for c in s:
        px = [[DIGITS[c][r] >> b & 1 for b in range(8)] for r in range(8)]
        cells = range(1, 2) if c == "." else range(4)
        for i, r in enumerate(range(0, 8, 2)):
            rows[i] += "".join(QUADRANTS[px[r][2 * x] | px[r][2 * x + 1] << 1 | px[r + 1][2 * x] << 2 |
                                         px[r + 1][2 * x + 1] << 3] for x in cells)
    return rows


# The graphs draw blocks by default (Ken 12-02); b cycles to btop-style braille (graphs.braille(): 2 sample columns
# x 4 dot rows a cell) and back, as the plain monitor's g cycles its modes.
GRAPH_MODES = ("block", "braille")
_graph_mode = None


def graph_mode() -> str:
    """The graphs' drawing mode: the blocks by default; b in the dashboard cycles block / braille (and --graph pins
    it from the monitor's command line)."""
    global _graph_mode
    if _graph_mode is None:
        _graph_mode = "block"   # (Ken 12-02: the bars by default; b switches to braille)
    return _graph_mode


def set_graph_mode(mode: str) -> str:
    global _graph_mode
    if mode not in GRAPH_MODES:
        raise ValueError(f"unknown graph mode {mode!r}; want one of {'|'.join(GRAPH_MODES)}")
    _graph_mode = mode
    return mode


def cycle_graph_mode() -> str:
    """b: braille becomes block and block becomes braille (the plain monitor's g, between the two the dashboard
    has)."""
    global _graph_mode
    graph_mode()                                              # (detect first: the cycle starts from what shows)
    _graph_mode = GRAPH_MODES[(GRAPH_MODES.index(_graph_mode) + 1) % len(GRAPH_MODES)]
    return _graph_mode


def spark_braille(values, width: int, color: str | None = None, height: int = 1) -> Text:
    """The braille form of spark(): graphs.braille() draws the dots (2 sample columns x 4 dot rows a cell, a
    `height`-row graph has 4 x height dot levels - two rows match the blocks' 8 levels).  One cell is two samples,
    so its colour is what the block sparkline would give the higher of the two: faint while neither rises, the
    graph's colour from the moment one does."""
    if width <= 0:
        return Text("")
    v = [None if x is None else float(x) for x in (values or [])]
    drawn = top_graphs.braille(v, width, height, area=True)   # (filled to the baseline, as btop draws it)
    win = top_graphs._window(v, 2 * width)                    # the samples that went into the cells (newest right)
    t = Text()
    for r, line in enumerate([drawn] if height == 1 else drawn):
        if r:
            t.append("\n")
        for i, ch in enumerate(line):
            hi = max((x for x in win[2 * i:2 * i + 2] if x is not None), default=None)
            t.append(ch, FAINT if hi is None or hi <= 0 else color or ACCENT)
    return t


def spark(values, width: int, top=None, color: str | None = None, tall: bool = False) -> Text:
    """A sparkline of the last minute, one character a column (the newest on the right); nothing to draw: a faint
    baseline.  In braille mode the same width holds twice the history (two samples a character), and a tall graph -
    the Throughput card's tok/s - takes the 2-row form: 8 dot levels, matching the 8 block levels.  (The dots scale
    over the window's own low and high, the btop way; the `top` hint is the block form's.)"""
    if graph_mode() == "braille":
        return spark_braille(values, width, color=color, height=2 if tall else 1)
    v = [0.0 if x is None else float(x) for x in (values or [])]
    if len(v) > width:                                  # (more samples than columns: each column's peak)
        step = len(v) / width
        v = [max(v[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]) for i in range(width)]
    hi = max([top or 0.0, *v, 1e-9])
    t = Text(" " * (width - len(v)))
    for i, x in enumerate(v):
        level = min(len(BLOCKS) - 1, int(x / hi * (len(BLOCKS) - 1) + 0.5)) if x > 0 else -1
        t.append(BLOCKS[max(level, 0)], FAINT if level < 0 else color or ACCENT)   # (the web sparkline: accent)
    return t


def prefill_rate(r: dict):
    """A request's prefill: the server's figure, else (as the web Monitor) the tokens it read over its prompt time."""
    if r.get("prefill_tok_s") is not None:
        return r["prefill_tok_s"]
    read = (r.get("prompt_tokens") or 0) - (r.get("reused") or 0)
    return read / (r["prompt_ms"] / 1000) if (r.get("prompt_ms") or 0) > 0 and read > 0 else None


def clip(s: str, width: int) -> str:
    return s if len(s) <= width else s[:max(0, width - 1)] + "…"


def field(s: str, w: int) -> str:                       # a cell of exactly w cells: a value is never allowed to
    return f"{clip(s, w):>{w}}"                         # widen a row (shorter: the number formats compact first)


def nfix(v, w: int, d: int = 0) -> str:                 # a number in a fixed w-cell field: the commas of fmt while
    if v is None:                                       # they fit, a k/M suffix the moment they stop fitting - so
        return field("–", w)                            # 9.9 -> 10.0 -> 100 -> 1,234 never moves what follows it
    s = fmt(v, d)
    return field(s if len(s) <= w else compact(v), w)


def gbfix(b, w: int = CW["cache"]) -> str:              # a cache size in a fixed field: 1-decimal GB to 999.9,
    if b is None:                                       # TB above it (a petabyte of K/V clamps rather than
        return field("–", w)                            # widening the column)
    g = float(b) / 2**30
    return field(f"{g:.1f} GB" if g < 1000 else f"{min(g / 1024, 999.9):.1f} TB", w)


def _rate(v) -> str:                                    # a tok/s in a fixed 5-cell field (the web .slot.w5): the
    if v is None:                                       # decimal while it fits, a k suffix for a prefill speed
        return field("–", CW["rate"])                   # past 999.9
    s = f"{float(v):.1f}"
    return field(s if len(s) <= CW["rate"] else compact(v), CW["rate"])


def _words(c) -> str:                                   # a conversation's first words, as the web shows them
    w = (c or {}).get("words") or ""
    return w[1:] if w.startswith('"') else w


def label(k: str, v, unit: str = "", width: int = 0) -> Text:
    return Text.assemble((f"{k}  ".ljust(width), MUTED), (v if isinstance(v, str) else fmt(v), f"bold {INK}"),
                         (unit if unit == "%" else f" {unit}" if unit else "", MUTED))


def shape(content):
    """What decides a box's height, without drawing it: the lines of a text, the rows of a table, the parts of a group
    (None: not known - the box is laid out)."""
    if isinstance(content, Text):
        return content.plain.count("\n")
    if isinstance(content, Table):
        return ("table", content.row_count)
    if isinstance(content, Group):
        parts = tuple(shape(r) for r in content.renderables)
        return None if None in parts else parts
    return None


def speed(m: dict, width: int):
    """The Throughput card (the web Monitor's m1): the decode speed in big - the engine's total while several chats
    write, one answer's own otherwise, the last answer's when idle - prefill beside it, both with their last minute,
    and four fixed KPIs. The labels never change; the state's wording lives in the Now card."""
    live, h, eng, totals = m.get("live") or {}, m.get("history") or {}, m.get("engine") or {}, m.get("totals") or {}
    last = (m.get("requests") or [None])[0]
    tn = (m.get("tiers") or {}).get("now")
    gen, many = live.get("state") == "generating", (live.get("active") or 0) > 1
    rate = (h["tok_s"][-1] if many and h.get("tok_s") else live.get("tok_s") if gen
            else last and last.get("decode_tok_s"))
    reading_n = live.get("reading_n") or 0
    prefill = (live.get("prefill_tok_s") if reading_n else last and prefill_rate(last)) or None
    pk = {k: (totals.get(k) or {}).get("tok_s") for k in ("peak_decode", "peak_prefill",
                                                          "peak_decode_engine", "peak_prefill_engine")}
    chats = live.get("writing") if live.get("writing") is not None else (live.get("active") or 0)
    # (S13: every number on the card's lines a fixed field - the big digits sit in five glyphs and the words beside
    # and under them never move, whatever the speed: 9.9, 10.0, 100 and 1.23k all take the same room)
    r5 = nfix(rate, 5, 1)
    dg = "-" if rate is None else f"{float(rate):.1f}"
    if len(dg) > 5:                                     # (S13 review: past 999.9 the big digits take the k suffix
        dg = f"{min(float(rate), 99900.0) / 1000:.1f}k"  #  the plan orders - twelve chats of a fast small model
    digits = big(" " * (5 - len(dg)) + dg)               #  really read 1,200 - never a "999.9" that lies by hundreds;
    #  always four full glyphs and the dot's: the five glyph cells keep their room whatever the speed is)
    p_d, p_e = nfix(pk["peak_decode"] or None, 5, 1), \
        nfix(pk["peak_decode_engine"] or None, 5, 1) if pk["peak_decode_engine"] else None
    both = f"{nfix(chats, 2)} chats" if gen or many else f"last {r5}"
    budget = width - 2                                  # (a full box line each: fixed templates, never a wrap)
    d_sub = Text.assemble((both, MUTED), (" · peak ", MUTED), (p_d, INK))
    if p_e and len(f"{both} · peak {p_d} · all chats {p_e}") <= budget:   # the engine total when there is room
        d_sub.append_text(Text.assemble((" · all chats ", MUTED), (p_e, INK)))
    p_p = nfix(pk["peak_prefill"] or None, 5)
    pv = nfix(prefill or None, 5)
    last_t = f"{nfix(reading_n, 2)} chats" if reading_n else "last " + nfix(prefill or None, 5)
    pre = Text.assemble(("prefill ", MUTED), (pv, f"bold {INK}"), (" tok/s", MUTED))
    if len(f"prefill {pv} tok/s · {last_t} · peak {p_p}") <= budget:
        pre.append_text(Text.assemble((f" · {last_t}", MUTED)))
    pre.append_text(Text.assemble((" · peak ", MUTED), (p_p, INK)))
    lines = [Text.assemble(gradient(row, "bold"), "   ", Text("tok/s", f"bold {MUTED}") if not i else "")
             for i, row in enumerate(digits)]
    lines += [d_sub, pre]
    lines.append(spark(h.get("tok_s"), width, color=ACCENT, tall=True))   # (the hero graph: the 2-row braille form)
    lines.append(spark(h.get("prefill_tok_s"), width, color=INFO_TEXT))
    fresh = bool(tn and tn.get("time") and time.time() - tn["time"] <= 30)
    ms = tn.get("ms_tok") if (gen and tn and tn.get("ms_tok")) else (1000 / rate if rate else None)
    hit = tn.get("vram_hit") if fresh else last and last.get("hit_rate")
    acc, off = ((tn.get("draft_acc"), tn.get("draft_off")) if (fresh and tn and tn.get("draft_off"))
                else (last and last.get("drafts_accepted"), last and last.get("drafts_offered")))
    spec_off = live.get("spec_off") if gen or reading_n else bool(last and last.get("spec_off"))
    kept = "off" if spec_off else f"{100 * acc / off:.0f}%" if (acc is not None and off) else "–"
    # (the four KPIs: the numbers sit in fixed fields, so the second column never slides when the first's change)
    grid = Table.grid(expand=True, padding=(0, 2))
    hit_n = num(hit)                                    # (the engine's facts can come as text: num() reads them;
    hit_fix = nfix(100 * hit_n if hit_n is not None else None, 5, 1)   #  not `h` - that name is the history dict)
    grid.add_row(label("Time/token", nfix(ms, 5, 1), "ms"), label("VRAM hit", hit_fix, "%"))
    grid.add_row(label("Drafts kept", field(kept, 4)), label("Requests", nfix(totals.get("requests") or None, 5)))
    return Group(*lines, grid)


def now(m: dict, width: int):
    """The Now card (the web Monitor's m2): the Writing / Reading / Queued counters and one fixed-column row per
    running request - what it is doing (reading N of M, thinking, writing, a tool call), its priority, its
    progress. Nothing running: the last answer in the same box."""
    live = m.get("live") or {}
    words = {c.get("id"): _words(c) for c in live.get("conversations") or []}
    chats = sorted(live.get("chats") or [], key=lambda c: -(c.get("elapsed_s") or 0))   # oldest start first
    n = {"writing": 0, "reading": 0, "queued": 0}
    for c in chats:
        n[c.get("state") if c.get("state") in ("queued", "reading") else "writing"] += 1
    cnt = [("Writing", live.get("writing") if live.get("writing") is not None else n["writing"]),
           ("Reading", live.get("reading_n") if live.get("reading_n") is not None else n["reading"]),
           ("Queued", live.get("queued") if live.get("queued") is not None else n["queued"])]
    # (the counts sit in fixed 2-cell fields too: a bigger number never lengthens the line - and past 99 the field
    # reads "99+" rather than silently showing a count that isn't the count)
    def cnt_cell(v):
        iv = int(num(v) or 0)
        return "99+" if iv > 99 else f"{iv:>2}"
    out = [Text.assemble(*sum(([("  " + k + " ", MUTED), (cnt_cell(v), f"bold {INK}" if v else FAINT)]
                                for k, v in cnt), []))]
    for c in chats:
        paused = bool(c.get("paused_for_priority"))
        word, tone = PAUSED if paused else STATE.get(c.get("state") or "", (c.get("state") or "idle", MUTED))
        reading, queued = c.get("state") == "reading", c.get("state") == "queued"
        who = f"#{c['conv']} " if c.get("conv") is not None else ""
        words_s = words.get(c.get("conv")) or API.get(c.get("label"), c.get("label") or "")
        rate = None if paused else (c.get("prefill_tok_s") if reading else c.get("tok_s"))
        frac = ((c.get("prompt_read") or 0) / max(1, c.get("prompt_total") or 1) if reading
                else None if queued else (c.get("generated") or 0) / max(1, c.get("max_tokens") or 1))
        if c.get("read_new") is not None:
            meta = ("staging · " if c.get("read_stage") == "stage" else "") + compact(c.get("read_done") or 0)
            dim = f" / {compact(c.get('read_new'))}"
        elif reading and c.get("prompt_total"):
            meta, dim = compact(c.get("prompt_read") or 0), f" / {compact(c.get('prompt_total'))}"
        elif queued:
            meta, dim = compact(c.get("prompt_tokens")) if c.get("prompt_tokens") else "–", \
                " in line" if c.get("prompt_tokens") else ""
        elif reading:
            meta, dim = compact(c.get("prompt_tokens")), ""
        else:
            meta = compact(c.get("generated") or 0)
            dim = f" / {compact(c.get('max_tokens'))}" if c.get("max_tokens") else ""
        meta2 = clip(meta + (dim.replace(" / ", "/") if dim.startswith(" /") else dim), 12)
        show_meta, show_meter, show_words = width >= 49, width >= 60, width >= 70
        cid = clip(str(c["conv"]) if c.get("conv") is not None else "–", CW["id"] - 1)
        # (the meta slot counts as its full 12 cells whatever it holds: every row's rate, meter, meta and time
        # then start where the rows above start, and a full row is one cell narrower than the box it stands in)
        vw = width - 37 - (13 if show_meta else 0) - (11 if show_meter else 0)
        parts = [(f" {clip(word, CW['state']):<{CW['state']}}", tone), " ",
                 (prio_tag(c.get("priority")), prio_role(c.get("priority"))), " ",
                 (f"#{cid:<{CW['id'] - 1}} ", INK if c.get("conv") is not None else MUTED)]
        if show_words:
            parts.append((clip(words_s or who, max(vw, 4)).ljust(max(vw, 4)), INK))
        parts.append((f" {_rate(rate)}", tone if not paused else MUTED))
        if show_meter:
            parts += [" ", meter(frac, 10, INFO_TEXT if reading else WARN if paused else ACCENT)]
        if show_meta:
            parts.append((f" {meta2:<12}", INK))
        parts.append((f" {field(dur(c.get('elapsed_s')), CW['time'])}", MUTED))
        out.append(Text.assemble(*parts))
    if not chats:
        last = (m.get("requests") or [None])[0]
        out.append(Text(f"  Nothing running" + (f" · last answer {fmt(last.get('output_tokens'))} tokens · "
                                                f"{fmt(last.get('decode_tok_s'), 1)} tok/s · "
                                                f"{dur(last.get('duration_s'))}" if last else " · no request yet"),
                        MUTED))
    return Group(*out)


def _conv_row(c, vw: int) -> Text:
    """One Conversations row: the state (turn / idle / on disk), priority, context used, cache, took m:ss."""
    t = c.get("turn") or {}
    active = bool(t.get("state"))
    if t:
        word, tone = PAUSED if t.get("paused_for_priority") else STATE.get(t.get("state"), (t.get("state"), MUTED))
    else:
        word, tone = (("On disk", WARN) if c.get("state") == "on_disk" else ("Idle", MUTED))
    speed_ = (None if not active or t.get("paused_for_priority")
              else t.get("prefill_tok_s") if word == "Reading" else t.get("tok_s"))
    out = t.get("generated") if active else c.get("out_last")
    out_s = "–" if out is None else compact(out) if active else f"{compact(out)} out"
    cache = ((c.get("cache_vram_bytes") or 0) + (c.get("cache_ram_bytes") or 0)) or None
    time_s = dur(t.get("elapsed_s")) if active else ago_s(c.get("idle_s"))
    prio = c.get("priority_set") and c.get("priority") or t.get("priority") or c.get("priority")
    return Text.assemble((f" {clip(word, CW['state']):<{CW['state']}}", tone), " ",
                         (prio_word(prio, bool(c.get("priority_set"))), prio_role(prio)), " ",
                         (f"#{clip(str(c.get('id', '–')), CW['id'] - 1):<{CW['id'] - 1}} ", INK),
                         (clip(_words(c), vw).ljust(vw), INK if active else MUTED),   # (filled to the cell:
                         (f" {nfix(c.get('turns'), CW['turns'])}", INK),               # nothing after it may shift)
                         (f" {field(compact(c.get('context_used')), CW['ctx'])}", INK),
                         (f" {gbfix(cache)}", INK),
                         (f" {field(out_s, CW['out'])}", INK if active else MUTED),
                         (f" {_rate(speed_)}", tone if active else MUTED),
                         (f" {field(time_s, CW['time'])}", MUTED))


def convs(m: dict, width: int):
    """The Conversations table (the web Monitor's m3): one row per conversation - live, parked in RAM, on disk -
    five at most, active first; the resting idle ones fold behind 'N more idle'.  Its priority column spells the
    level out (High / Normal / Low, "–" when the row carries none) in a fixed PRIO_W cells: a terminal has no
    tooltip for the web badge's H / N / L, and the column never changes width."""
    allc = (m.get("live") or {}).get("conversations") or []
    if not allc:
        return Text("No conversations yet: they show here as chats open.", MUTED)
    run = [c for c in allc if c.get("turn")]
    idle = [c for c in allc if not c.get("turn")]
    shown = run + idle[:max(0, 5 - len(run))]
    more = allc[len(shown):]
    # the slots beside the words: every slot a fixed CW cell (S13), the words column the only flex; a narrow box
    # shortens the words column and its header word (never a slot), so a whole row still fits the 80 columns the
    # screen folds at
    vw = max(width - CW_FIXED - 1, 1)
    wc = clip("CONVERSATION" if vw >= 12 else "CONV", vw)
    out = [Text(f" {'STATE':<{CW['state']}} {'PRIORITY':<{CW['prio']}} {'#ID':<{CW['id']}} {wc:<{vw}}"
                f" {'TURNS':>{CW['turns']}} {'CTX':>{CW['ctx']}} {'CACHE GB':>{CW['cache']}}"
                f" {'OUT':>{CW['out']}} {'TOK/S':>{CW['rate']}} {'TIME':>{CW['time']}}", f"bold {MUTED}")]
    out.extend(_conv_row(c, vw) for c in shown)
    if more:
        out.append(Text(f"  {sum(1 for c in more if not c.get('turn'))} more idle", FAINT))
    return Group(*out)


def ctx(m: dict, width: int):
    """The Context card (the web Monitor's m5): the engine's context in use over the ceiling it is under, the K/V
    split between VRAM and RAM, the conversations parked in RAM. Without the engine's own lines, the newest
    request's positions over the model's context."""
    eng, live = m.get("engine") or {}, m.get("live") or {}
    maxc = eng.get("max_context") or 0
    if not maxc:
        return Text("The engine tells its context when it reports its sizes.", f"italic {MUTED}")
    C = m.get("context") or {}
    if C.get("capacity"):
        cap, cu, pk, free = C["capacity"], C.get("used") or {}, C.get("parked") or {}, C.get("free") or 0
        cap_tok = cap.get("tokens") or 1
        used, pct = cu.get("tokens") or 0, 100 * (cu.get("tokens") or 0) / cap_tok
        limit = (f"limit memory ({cap.get('which') or 'the engine'})" if cap.get("kind") == "memory"
                 else f"limit {fmt(cap.get('slots'))} × {ctxfmt(cap.get('max_context'))} positions")
        rows = []
        for lbl, k, b, tone, chats_n in [("In VRAM", cu.get("vram_tokens"), cu.get("vram_bytes"), ACCENT, None),
                                         ("Streamed in RAM", cu.get("ram_tokens"), cu.get("ram_bytes"),
                                          INFO_TEXT, None),
                                         ("Parked in RAM", pk.get("tokens"), pk.get("bytes"), WARN,
                                          pk.get("conversations")),
                                         ("Free", free, None, MUTED, None)]:
            extra = f" · {fmt(chats_n)} chats" if chats_n else ""
            rows.append(Text.assemble((("■ " if tone != MUTED else "· "), tone), (f"{lbl:<16}", MUTED),
                                      (f"{compact(k):>6}", INK),
                                      (f" · {gb(b)} GB" if b else ("" if lbl == "Free" else " · –"), MUTED),
                                      (extra, MUTED)))
        head = Text.assemble((compact(used), f"bold {INK}"), (f" / {compact(cap_tok)} tokens", MUTED),
                             (f"   {pct:.1f}%", f"bold {INK}"))
        if len(head.plain) + len(limit) + 2 <= width:            # (fixed lines: the limit note, or nothing)
            head.append_text(Text.assemble(("  ", MUTED), (limit, f"italic {FAINT}")))
        return Group(head, seg_bar([(cu.get("vram_tokens"), ACCENT), (cu.get("ram_tokens"), INFO_TEXT),
                                    (pk.get("tokens"), WARN)], cap_tok, width), *rows)
    running = live.get("state") in ("reading", "generating")
    last = (m.get("requests") or [None])[0]
    if running:
        prompt, reused, written = (live.get("prompt_tokens") or 0), live.get("prompt_reused"), \
            live.get("generated") or 0
        what = "the newest of the answers being written" if (live.get("active") or 0) > 1 else "the request answered"
    elif last:
        prompt, reused, written = last.get("prompt_tokens") or 0, last.get("reused"), last.get("output_tokens") or 0
        what = "the last request"
    else:
        prompt, reused, written, what = 0, None, 0, ""
    r = None if reused is None else min(reused, prompt)
    used, free = min(maxc, prompt + written), max(0, maxc - prompt - written)
    win = eng.get("kv_resident") or 0
    segs = ([("Reused", r, INFO_TEXT)] if r else []) + \
           [("Read new", prompt - (r or 0), ACCENT), ("Written", written, ACCENT_TEXT)]
    head = Text.assemble((compact(used), f"bold {INK}"), (f" / {ctxfmt(maxc)} tokens", MUTED),
                         (f"   {100 * used / maxc:.1f}%", f"bold {INK}"),
                         (f"  {what}" + (f" · VRAM window {ctxfmt(win)}" if 0 < win < maxc else ""),
                          f"italic {FAINT}"))
    legend = Text.assemble(*sum([[("■ ", tone), (f"{lbl} ", MUTED), (compact(k), INK), ("   ", MUTED)]
                                 for lbl, k, tone in segs], []))
    legend.append(Text.assemble(("· Free ", MUTED), (compact(free), INK)))
    return Group(head, seg_bar([(k, tone) for _, k, tone in segs], maxc, width), legend)


def tiers(m: dict, width: int):
    """Where the experts live (the GLM engine's STAT lines): the bar, how many each tier holds, what a token takes
    from RAM and the SSD - and the Monitor's advice when the numbers call for it."""
    t, eng = m.get("tiers") or {}, m.get("engine") or {}
    n, h = t.get("now"), t.get("history") or {}
    if not n:
        if eng.get("engine_kind") == "ik2":            # (saguaro-ik2 writes no STAT lines: nothing comes later)
            return Text("Inkling 2's engine reports no expert counts: on two cards they are all in VRAM, on one 16 GB "
                        "card the rest is streamed from RAM.", f"italic {MUTED}")
        return Text("The engine tells where its experts live while it writes an answer.", f"italic {MUTED}")
    ds4 = eng.get("engine_kind") == "ds4"
    hy4 = eng.get("engine_kind") == "hy4"
    tier = ds4 and int(eng.get("ram_experts") or 0) > 0
    if hy4:   # Hy4-Flash: the experts in VRAM (INFO vram_slots), the others in RAM for the CPU lane - none on the SSD
        vu = int(eng.get("vram_slots") or 0)
        total = max(1, int(eng.get("experts") or 0), vu)
        ru, disk = total - vu, 0
    elif ds4:   # DeepSeek: the VRAM slots, the RAM tier's (when on), the rest read in place from the model's files
        vu = int(eng.get("expert_slots") or 0)
        ru = int(eng.get("ram_experts") or 0) if tier else int(eng.get("cpu_experts") or 0)
        disk = max(0, int(eng.get("cpu_experts") or 0) - ru) if tier else 0
        total = max(1, vu + ru + disk)
    else:
        vu, ru = n.get("vram_used") or 0, n.get("ram_used") or 0
        total = eng.get("experts") or max(1, vu + ru)
        disk = max(0, total - vu - ru)
    whole = max(total, vu + ru)                         # (the RAM tier can hold experts VRAM has too: never wider)
    cols = [round(width * vu / whole)]
    cols.append(min(width - cols[0], round(width * ru / whole)))
    line = Text.assemble(("█" * cols[0], ACCENT), ("█" * cols[1], INFO_TEXT),
                         ("█" * max(0, width - sum(cols)), WARN))
    legend = Table.grid(padding=(0, 1))
    parts = ((ACCENT, "VRAM", vu, ""), (INFO_TEXT, "RAM (run on the CPU)", ru, "")) if hy4 else \
        (((ACCENT, "VRAM", vu, ""), (INFO_TEXT, "Pinned RAM", ru, ""), (WARN, "SSD only", disk, "")) if tier else
             ((ACCENT, "VRAM", vu, ""), (INFO_TEXT, "RAM cache / SSD (in place)", ru, ""))) if ds4 else \
        ((ACCENT, "VRAM", vu, f" · {fmt(n.get('vram_gb'), 1)} GB"),
         (INFO_TEXT, "Pinned RAM", ru, f" · {fmt(n.get('ram_gb'), 1)} GB"), (WARN, "SSD only", disk, ""))
    for color, what, k, extra in parts:
        legend.add_row(Text("■", color), Text(what, MUTED), Text(fmt(k), f"bold {INK}"), Text("experts" + extra, MUTED))
    rows = Table.grid(padding=(0, 2))
    mm3 = eng.get("engine_kind") in ("mm3", "qfn")   # (MiniMax and QFN: the CPU computes the others)
    qfn = eng.get("engine_kind") == "qfn"
    for key, name, color, unit in (TIERS_HY4 if hy4 else TIERS_DS4 if ds4 else TIERS_QFN if qfn
                                   else TIERS_MM3 if mm3 else TIERS):
        rows.add_row(Text(name, MUTED), Text.assemble((fmt(n.get(key), 2), f"bold {INK}"), (unit, MUTED)),
                     spark(h.get(key), max(8, width - 32), color=color))
    stale = time.time() - (n.get("time") or 0) > 30
    if hy4:
        tips = () if stale or (n.get("vram_hit") or 1) >= 0.5 else TIPS["ds4_cpu"]
    elif ds4:
        tips = () if stale else TIPS["ds4_disk"] if (n.get("disk_mb") or 0) >= 500 else \
            TIPS["ds4_cpu"] if (n.get("vram_hit") or 1) < 0.5 else ()
    elif mm3:
        tips = () if stale else TIPS["disk"] if (n.get("disk") or 0) >= 3 else \
            TIPS["ds4_cpu"] if (n.get("vram_hit") or 1) < 0.5 else ()
    else:
        tips = () if stale else TIPS["disk"] if (n.get("disk") or 0) >= 3 else \
            TIPS["ram"] if (n.get("vram_hit") or 1) < 0.85 and (n.get("ram_fetch") or 0) >= 4 else ()
    tip = next((t for t in tips if len(t) <= width), tips[-1] if tips else "")   # (one line: the longest that fits)
    return Group(line, legend, Text(""), rows,
                 *([Text(tip, f"italic {INK_SOFT}", no_wrap=True, overflow="ellipsis")] if tip else []))


def tiers_sub(m: dict) -> Text:
    n, eng = (m.get("tiers") or {}).get("now"), m.get("engine") or {}
    if not n:
        return Text("")
    age = time.time() - (n.get("time") or 0)
    return Text(f"last reading {clock(age)} ago" if age > 30 else f"live · {fmt(eng.get('experts'))} routed experts",
                f"italic {FAINT}")


# S13: the GPUs table's fixed cells: Load bar + share + " mean", VRAM "999.9 / 1,024 GB", Power "1,000 / 1,000 W",
# Temp "100 °C", PCIe "Gen5 x16 · 99,999 MB/s" (a rate past it takes the k suffix) - only the GPU's name flexes
GW = {"Load": 20, "VRAM": 18, "Power": 17, "Temp": 6, "PCIe": 22}
# S13 review: the same gate as the requests table - Rich counts a fixed column at w + the 1-cell padding each side
# (edges shared) and the flexing name its share, so the numbers draw whole only from 96 cells; a narrower box drops
# the Load bar (20 cells) and then PCIe (22) rather than let the even-reduce clip what the cells just formatted.
GPU_LAYOUTS = (("GPU", "Load", "VRAM", "Power", "Temp", "PCIe"),
               ("GPU", "VRAM", "Power", "Temp", "PCIe"),
               ("GPU", "VRAM", "Power", "Temp"))


def gpu_fit(cols) -> int:                               # cells the table needs: the fixed widths, the shared
    return sum(GW[c] for c in cols if c in GW) + 2 * len(cols) + 1       # padding, and room for the "GPU" header


def gpus(m: dict, width: int = 120) -> Table:
    """One row a GPU: its load, memory, power, temperature and PCIe link (the Monitor's GPUs table) - every
    numeric column a fixed width, so a changing reading never moves the columns beside it; a box too narrow for
    the whole set drops the Load bar and then the PCIe link (gpu_fit) rather than clip a number."""
    hw, st = m.get("hardware") or {}, m.get("hardware_static") or {}
    cards = hw.get("gpus") or ([{"index": "", **{k[4:]: v for k, v in hw.items() if k.startswith("gpu_")}}]
                               if hw.get("gpu_mem_total") else [])   # (one card: the server sends its gpu_* only)
    names = (st.get("gpu_name") or "").split(" + ")

    def gib(v, w: int, d: int = 1) -> str:              # memory in a fixed field, as the web shows it: GB
        x = num(v)
        return nfix(None if x is None else x / 2**30, w, d)

    cols = next((c for c in GPU_LAYOUTS if width >= gpu_fit(c)), GPU_LAYOUTS[-1])
    t = Table(box=None, expand=True, padding=(0, 1), header_style=f"bold {MUTED}", pad_edge=False)
    for col in cols:
        w = GW.get(col)
        t.add_column(col, justify="right" if w and col != "Load" else "left", no_wrap=True,
                     width=w, ratio=1 if w is None else None, overflow="ellipsis")
    for i, g in enumerate(cards):
        name = names[i] if len(names) == len(cards) else ""
        name = name.replace("NVIDIA ", "").replace("GeForce ", "").replace("AMD ", "").replace("Radeon ", "")
        util, temp = g.get("util"), g.get("temp")
        gen = g.get("pcie_gen_max") or g.get("pcie_gen")
        rx = g.get("pcie_rx_mb")
        cell = {"GPU": Text.assemble((f"{g.get('index')} ", f"bold {INK}"), (name, MUTED)),
                "Load": Text.assemble(bar((util or 0) / 100, 10), (f" {fmt(util):>3}%", INK)),
                "VRAM": Text.assemble((gib(g.get("mem_used"), 7), INK),
                                      (f" / {gib(g.get('mem_total'), 5, 0)} GB", MUTED)),
                "Power": Text.assemble((nfix(g.get("power"), 6), INK),
                                       (f" / {nfix(g.get('power_limit'), 6)} W", MUTED)),
                "Temp": Text(f"{nfix(temp, 3)} °C",
                             DANGER if (temp or 0) >= 87 else WARN if (temp or 0) >= 80 else INK),
                "PCIe": Text.assemble((f"Gen{gen}" if gen else "–", INK),
                                      (f" x{g.get('pcie_width')}" if g.get("pcie_width") else "", MUTED),
                                      (f" · {nfix(rx, 6, 1 if rx is not None and rx < 10 else 0)} MB/s"
                                       if rx is not None else "", MUTED))}
        t.add_row(*[cell[c] for c in cols])
    if not cards:
        t.add_row(Text("no GPU readings (nvidia-smi / NVML did not answer)", MUTED), *[""] * (len(cols) - 1))
        return t
    def agg(key, how):                                      # the web "All" row: what the GPU tiles used to carry
        v = [g.get(key) for g in cards if g.get(key) is not None]
        if not v:
            return None
        return sum(v) / len(v) if how == "avg" else max(v) if how == "max" else sum(v)
    util = hw.get("gpu_util") if hw.get("gpu_util") is not None else agg("util", "avg")
    temp = hw.get("gpu_temp") if hw.get("gpu_temp") is not None else agg("temp", "max")
    pw, plim = (hw.get("gpu_power"), hw.get("gpu_power_limit"))
    pw = pw if pw is not None else agg("power", "sum")
    plim = plim if plim is not None else agg("power_limit", "sum")
    rx = hw.get("gpu_pcie_rx_mb") if hw.get("gpu_pcie_rx_mb") is not None else agg("pcie_rx_mb", "sum")
    gen = hw.get("gpu_pcie_gen_max") or hw.get("gpu_pcie_gen")
    cell = {"GPU": Text("All", f"bold {INK}"),
            "Load": Text.assemble(bar((util or 0) / 100, 10), (f" {fmt(util):>3}%", INK), (" mean", MUTED)),
            "VRAM": Text.assemble((gib(hw.get("gpu_mem_used"), 7), INK),
                                  (f" / {gib(hw.get('gpu_mem_total'), 5, 0)} GB", MUTED)),
            "Power": Text.assemble((nfix(pw, 6), INK), (f" / {nfix(plim, 6)} W", MUTED)),
            "Temp": Text(f"{nfix(temp, 3)} °C",
                         DANGER if (temp or 0) >= 87 else WARN if (temp or 0) >= 80 else INK),
            "PCIe": Text.assemble((f"Gen{gen}" if gen else "–", INK),
                                  (f" · {nfix(rx, 6, 1 if rx is not None and rx < 10 else 0)} MB/s"
                                   if rx is not None else "", MUTED))}
    t.add_row(*[cell[c] for c in cols])
    return t


def hardware(m: dict, width: int) -> Table:
    """The System strip: the GPUs together (load, memory, the hottest, power, PCIe), then the CPU, RAM and disk -
    each with its last minute. The web Monitor dropped the VRAM and temperature tiles here (the GPU table carries
    them per card and in its totals row); this screen keeps all eight, so nothing it showed before is lost."""
    hw, st, h, eng = (m.get(k) or {} for k in ("hardware", "hardware_static", "history", "engine"))

    def rate(mb):
        return "–" if mb is None else f"{mb / 1024:.1f} GB/s" if mb >= 1000 else f"{mb:,.{1 if mb < 10 else 0}f} MB/s"
    n = len(hw.get("gpus") or [])
    tiles = [("GPU load", fmt(hw.get("gpu_util")), "%", f"mean of {n} cards" if n > 1 else "", h.get("gpu_util"), 100),
             ("VRAM", gb(hw.get("gpu_mem_used")), f"/ {gb(hw.get('gpu_mem_total'), 0)} GB",
              f"{fmt(eng.get('expert_slots'))} experts cached" if eng.get("expert_slots") else "",
              h.get("gpu_mem_used"), hw.get("gpu_mem_total")),
             ("Temperature", fmt(hw.get("gpu_temp")), "°C", "the hottest card" if n > 1 else "", h.get("gpu_temp"), 90),
             ("Power", fmt(hw.get("gpu_power")), "W", f"of {fmt(hw.get('gpu_power_limit'))} W" if
              hw.get("gpu_power_limit") else "", h.get("gpu_power"), hw.get("gpu_power_limit")),
             ("PCIe", f"Gen{hw.get('gpu_pcie_gen_max') or hw.get('gpu_pcie_gen') or '?'}",
              f"x{hw.get('gpu_pcie_width')}" if hw.get("gpu_pcie_width") else "",
              f"to GPU {rate(hw.get('gpu_pcie_rx_mb'))}", h.get("gpu_pcie_rx_mb"), None),
             ("CPU", fmt(hw.get("cpu")), "%", f"{st.get('cores')} cores · {st.get('threads')} threads"
              if st.get("threads") else "", h.get("cpu"), 100),
             ("RAM", gb(hw.get("ram_used")), f"/ {gb(hw.get('ram_total'), 0)} GB",
              f"{fmt(eng.get('ram_gb'), 1)} GB pinned for experts" if eng.get("ram_gb") else "", h.get("ram_used"),
              hw.get("ram_total")),
             ("Disk read", rate(hw.get("disk_read_mb")), "", f"write {fmt(hw.get('disk_write_mb'), 1)} MB/s"
              if hw.get("disk_write_mb") is not None else "", h.get("disk_read_mb"), None)]
    per_row = 4 if width >= 96 else 2
    cell = max(10, width // per_row - 3)
    grid = Table.grid(expand=True, padding=(0, 3))
    for _ in range(per_row):
        grid.add_column(ratio=1)
    cells = [Text("\n").join([Text(k, MUTED), label("", v, u)[2:], Text(clip(sub or " ", cell), FAINT),
                              spark(hist, cell, top)]) for k, v, u, sub, hist, top in tiles]
    for i in range(0, len(cells), per_row):
        grid.add_row(*cells[i:i + per_row])
        if i + per_row < len(cells):
            grid.add_row(*([Text("")] * per_row))
    return grid


# S13: the Recent requests table's fixed cells: "999,999" tokens with their commas until they leave the field
# (then a k/M suffix), "999.9" tok/s, "100.0%", took up to "99:59:59"; status and API words are cut to their cell
RW = {"P": 2, "Time": 8, "Status": 10, "API": 9, "Prompt": 9, "Reused": 6, "Prefill": 9, "Output": 9,
      "Decode": 7, "VRAM hit": 8, "Took": 8}
# S13 review: Rich measures a fixed column at w + the 1-cell padding each side (the table's edges share theirs), so
# the whole set needs sum(RW) + 2n - 2 = 105 cells; a box under that made Rich's even-reduce shrink the fixed
# columns and "…" the numbers the cells just padded. The table therefore drops whole columns (widest first) down
# a ladder instead: 105 all, 83 without API and Prefill, 73 and 61 without VRAM hit and Status too.
REQ_COLS = ("P", "Time", "Status", "API", "Prompt", "Reused", "Prefill", "Output", "Decode", "VRAM hit", "Took")
REQ_LAYOUTS = (REQ_COLS,
               tuple(c for c in REQ_COLS if c not in ("API", "Prefill")),
               tuple(c for c in REQ_COLS if c not in ("API", "Prefill", "VRAM hit")),
               tuple(c for c in REQ_COLS if c not in ("API", "Prefill", "VRAM hit", "Status")))


def req_fit(cols) -> int:                               # cells a fixed set needs: the widths and the shared padding
    return sum(RW[c] for c in cols) + 2 * len(cols) - 2


def requests(m: dict, width: int, rows: int = 8):
    """The last requests, the newest first (the web Requests table: Prio | Time | Status | API | Prompt | Reused |
    Prefill | Output | Decode | VRAM hit | Took), and the totals strip since the start."""
    reqs, t = m.get("requests") or [], m.get("totals") or {}
    if not reqs:
        return Text("No requests yet: they show here as the dashboard's chat and the API send them.", MUTED)
    cols = next((c for c in REQ_LAYOUTS if width >= req_fit(c)), REQ_LAYOUTS[-1])
    table = Table(box=None, expand=True, padding=(0, 1), header_style=f"bold {MUTED}", pad_edge=False)
    for col in cols:
        table.add_column(col, justify="left" if col in ("Time", "Status", "API") else "right", no_wrap=True,
                         width=RW[col], overflow="ellipsis")      # (S13: every column its fixed cell)
    for r in reqs[:rows]:
        status, tone = FINISH.get(r.get("finish"), (r.get("finish") or "–", INK))
        pre, hit, pr = prefill_rate(r), r.get("hit_rate"), r.get("priority")
        reused = (f"{100 * r['reused'] / r['prompt_tokens']:.1f}%"
                  if r.get("reused") is not None and r.get("prompt_tokens") else "–")
        cell = {"P": Text(prio_tag(pr), prio_role(pr)),
                "Time": Text(datetime.fromtimestamp(r.get("time") or 0).strftime("%H:%M:%S"), MUTED),
                "Status": Text(clip(status, RW["Status"]), tone),
                "API": Text(API.get(r.get("api"), r.get("api") or ""), MUTED),
                "Prompt": nfix(r.get("prompt_tokens"), RW["Prompt"]), "Reused": reused,
                "Prefill": nfix(pre, RW["Prefill"]), "Output": nfix(r.get("output_tokens"), RW["Output"]),
                "Decode": Text(nfix(r.get("decode_tok_s"), RW["Decode"], 1), f"bold {INK}"),
                "VRAM hit": "–" if hit is None else f"{100 * hit:.1f}%", "Took": dur(r.get("duration_s"))}
        table.add_row(*[cell[c] for c in cols])
    out = [table]
    if t.get("requests"):
        out.append(totals_strip(m))
    return Group(*out)


def totals_strip(m: dict) -> Text:
    """The Requests footer (the web totalsStrip): "Since Sat 15:31 · Read 798k at 241 tok/s · Reused 115M ·
    Written 441k at 51.0 tok/s" - and the loop guard's count when it saw anything."""
    t, lg = m.get("totals") or {}, m.get("loop_guard") or {}
    read = (t.get("prompt_tokens") or 0) - (t.get("reused") or 0)
    read_s = t.get("read_s") if t.get("read_s") is not None else (t.get("prompt_ms") or 0) / 1000
    write_s = t.get("decode_s") if t.get("decode_s") is not None else (t.get("decode_ms") or 0) / 1000
    since = datetime.fromtimestamp(t.get("since") or 0).strftime("%a %H:%M")
    parts = [Text("Since ", MUTED), Text(since, INK), Text(" · Read ", MUTED), Text(compact(read), INK)]
    if read_s > 0 and read > 0:
        parts += [Text(" at ", MUTED), Text(fmt(read / read_s), INK), Text(" tok/s", MUTED)]
    parts += [Text(" · Reused ", MUTED), Text(compact(t.get("reused")), INK),
              Text(" · Written ", MUTED), Text(compact(t.get("output_tokens")), INK)]
    if write_s > 0 and t.get("output_tokens"):
        parts += [Text(" at ", MUTED), Text(fmt(t["output_tokens"] / write_s, 1), INK), Text(" tok/s", MUTED)]
    if lg.get("tool_repeats"):
        parts += [Text(" · Loop guard ", MUTED), Text(fmt(lg["tool_repeats"]), INK),
                  Text(" repeated tool call" + ("" if lg["tool_repeats"] == 1 else "s"), MUTED)]
    elif lg.get("detected"):
        parts += [Text(" · Loop guard ", MUTED), Text(fmt(lg["detected"]), INK), Text(" loops seen", MUTED)]
    return Text.assemble(*parts)


def banners(m: dict, fails: int) -> Text:
    """What the Monitor puts above everything: a reload, a hot GPU, a server that stopped answering."""
    out = []
    rl = m.get("reload") or {}
    if rl.get("state") in ("waiting", "running"):
        out.append((f"Reloading the model with a {ctxfmt(rl.get('to'))} context: requests wait until it is back.",
                    INFO_TEXT))
    for g in (m.get("hardware") or {}).get("gpus") or []:
        if (g.get("temp") or 0) >= 87:
            out.append((f"GPU {g.get('index')} is at {fmt(g['temp'])} °C: it may slow itself down to cool off.", WARN))
    if fails >= 3:
        out.append(("The server does not answer: these numbers are from before.", DANGER))
    return Text("\n").join(Text.assemble(("! ", f"bold {tone}"), (msg, tone)) for msg, tone in out)


def loading(w: LoadWatch, width: int):
    """The box while the model loads: the share in big, what the engine does now, the time, and each GPU's part."""
    frac, took = w.fraction(), time.monotonic() - w.t0
    n, parts = len(w.gpus), w.parts

    def gpu(k):
        return f"GPU {w.gpus[k]}" if k < n else f"part {k + 1}"
    now = [k for k in sorted(parts) if parts[k][0] < parts[k][1]]   # (the GPU warming now; before it starts: the next)
    if w.path is None:                                   # (the attached viewer: no engine log, only the server)
        what = "waiting for the server - the model may still be loading"
    elif not parts:
        what = "reading the model's weights"
    elif len(parts) >= n and not now:
        what = "the engine's last checks - almost ready"
    else:
        k = now[-1] if now else max(parts) + 1
        what = f"warming the experts on {gpu(k)}" + (f" (part {k + 1} of {n})" if n > 1 else "")
    left = f" · about {clock(took * (1 - frac) / frac)} left" if frac and 0.03 < frac < 1 and took > 10 else ""
    warm, (total, known) = sum(done for done, _ in parts.values()), w.total()
    of = f"{fmt(total, 1)}" if known else f"about {fmt(total)}"
    side = [Text(f"{fmt(warm, 1)} of {of} GB of experts warm" if total else "Starting the engine",
                 f"bold {INK}"), Text(what[:1].upper() + what[1:], INK_SOFT),
            Text(f"{clock(took)} so far{left}", MUTED), Text("")]
    if frac is None:                                    # (no engine log: the time only)
        return Group(*side[:3])
    lines = [Text.assemble(gradient(row, "bold"), "    ", s) for row, s in zip(big(f"{round(frac * 100)}%"), side)]
    rows = Table.grid(padding=(0, 2))
    for k in range(max(n, len(parts))):
        done, whole = parts.get(k, (0.0, 0.0))
        state = Text("waiting", FAINT) if k not in parts else \
            Text.assemble(("✓ ", OK), (f"{fmt(whole, 1)} GB", INK)) if done >= whole else \
            Text(f"{fmt(done, 1)} of {fmt(whole, 1)} GB", INK)
        rows.add_row(Text(gpu(k), INK if k in parts else MUTED), bar(done / whole if whole else 0.0, 24), state)
    return Group(*lines, Text(""), bar(frac, width), Text(""), rows, Text(""),
                 Text("The engine reads the experts into RAM and VRAM: the PC can be slow until the model is ready.",
                      f"italic {MUTED}"))


class Dashboard(VerticalScroll):
    """The boxes above, filled from GET /metrics once a second while they show."""

    SCOPED_CSS = False                                  # (.narrow is the screen's: the top boxes stack on 80 columns)
    BINDINGS = [Binding("b", "graphs", show=False)]     # (T1: b cycles the graphs braille / block, the plain g)
    DEFAULT_CSS = """
    Dashboard { height: 1fr; scrollbar-size-vertical: 1; scrollbar-color: $maya-edge;
                scrollbar-background: $background; }
    Dashboard Static { height: auto; }
    #dash-banner { margin-bottom: 1; }
    #dash-load { width: 90; max-width: 100%; border: solid $maya-line; padding: 1 2; margin-bottom: 1;
                 border-title-align: center; }
    #dash-card { width: 76; max-width: 100%; height: auto; border: solid $maya-line; padding: 0 1; margin-bottom: 1; }
    #dash-row, #dash-row2 { height: auto; }
    #dash-speed, #dash-now, #dash-convs, #dash-context, #dash-tiers, #dash-gpus, #dash-hw, #dash-reqs {
                 border: solid $maya-line; padding: 0 1; margin-bottom: 1; border-title-align: center;
                 border-subtitle-align: right; }
    #dash-speed, #dash-now, #dash-context, #dash-tiers { width: 1fr; }
    #dash-speed, #dash-context { margin-right: 1; }
    .narrow #dash-row, .narrow #dash-row2 { layout: vertical; }
    .narrow #dash-speed, .narrow #dash-context { margin-right: 0; }
    """

    def compose(self) -> ComposeResult:
        yield Static(id="dash-banner")
        with Center():
            yield Card(id="dash-card")
        with Center():
            yield Static(id="dash-load")
        with Horizontal(id="dash-row"):                  # the numbers and NOW, as the web mon__top
            yield Static(id="dash-speed")
            yield Static(id="dash-now")
        yield Static(id="dash-convs")                    # the conversations: one row per conversation
        with Horizontal(id="dash-row2"):                 # context and experts, as the web row2
            yield Static(id="dash-context")
            yield Static(id="dash-tiers")
        yield Static(id="dash-gpus")
        yield Static(id="dash-hw")
        yield Static(id="dash-reqs")

    def on_mount(self) -> None:
        self.metrics, self.fails, self.drawn, self.load = None, 0, None, LoadWatch(None, [])
        self.noted = None                               # the banner's notes as drawn
        self.shapes, self.puts = {}, {}                 # each box's shape as drawn (put), and how often it was drawn
        for box, name in (("load", "Loading the model"), ("speed", "Throughput"), ("now", "Now"),
                          ("convs", "Conversations"), ("context", "Context"), ("tiers", "Experts"),
                          ("gpus", "GPUs"), ("hw", "System"), ("reqs", "Recent requests")):
            self.query_one(f"#dash-{box}").border_title = title(name)
        self.query_one("#dash-banner").display = False
        self.set_interval(1.0, self.draw)

    def follow(self, url: str, key: str = "", log=None, gpus=(), vram=None) -> None:
        """GET /metrics once a second from now on, in a thread: the screen never waits for the server.  log, gpus, vram:
        the engine log, the start's GPUs and their VRAM, for the loading box (LoadWatch)."""
        self.load = LoadWatch(log, gpus, vram)

        def poll():
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
            while True:
                try:
                    with urllib.request.urlopen(req, timeout=3) as r:
                        self.metrics, self.fails = json.loads(r.read()), 0
                except (OSError, ValueError):
                    self.fails += 1
                time.sleep(1)
        threading.Thread(target=poll, name="dashboard", daemon=True).start()

    def action_graphs(self) -> None:
        """b: cycle the graphs between braille and block and draw the boxes again at once (the shape of every box
        holding a graph changes with it, so put() lays those out anew)."""
        cycle_graph_mode()
        self.drawn = None                               # (the next draw() is a new reading even on the same one)
        self.draw()

    def draw(self) -> None:
        if not self.display:
            return
        starting = (getattr(self.app, "serving", None) or {}).get("state") != "ready"   # (no numbers before it is)
        for box in ("#dash-row", "#dash-convs", "#dash-row2", "#dash-gpus", "#dash-hw", "#dash-reqs"):
            self.query_one(box).display = not starting
        self.query_one("#dash-load").display = starting
        if starting:
            self.load.read()
            self.query_one("#dash-banner").display = False
            width = min(84, self.size.width - 12)
            self.query_one("#dash-load", Static).update(loading(self.load, width))
            return
        m = self.metrics
        if m is None or (m is self.drawn and self.fails < 3):
            return
        self.drawn = m
        try:
            self.fill(m)
        except Exception as e:                         # noqa: BLE001 - numbers it cannot show never stop the screen
            self.noted = None
            self.query_one("#dash-banner", Static).update(Text(f"! the dashboard could not show these numbers ({e})",
                                                               DANGER))
            self.query_one("#dash-banner").display = True

    def fill(self, m: dict) -> None:
        half = (self.size.width - 1) // (1 if self.screen.has_class("narrow") else 2) - 4
        full = self.size.width - 5
        note = banners(m, self.fails)
        if note != self.noted:                          # (the same notes, or none, every second: nothing to lay out)
            self.noted = note
            self.query_one("#dash-banner", Static).update(note)
            self.query_one("#dash-banner").display = bool(note.plain)
        self.put("#dash-speed", speed(m, half))
        self.put("#dash-now", now(m, half))
        slots = ((m.get("context") or {}).get("capacity") or {}).get("slots")
        self.query_one("#dash-now").border_subtitle = Text(f"{fmt(slots)} slots" if slots else "", f"italic {FAINT}")
        self.put("#dash-convs", convs(m, full))
        allc = (m.get("live") or {}).get("conversations") or []
        n_run = sum(1 for c in allc if c.get("turn"))
        self.query_one("#dash-convs").border_subtitle = Text(
            f"{fmt(n_run) if n_run else 'none'} active · {fmt(len(allc))} in slots or parked" if allc else "",
            f"italic {FAINT}")
        self.put("#dash-context", ctx(m, half))
        self.put("#dash-tiers", tiers(m, half))
        self.query_one("#dash-tiers").border_subtitle = tiers_sub(m)
        gpu_count = len((m.get("hardware") or {}).get("gpus") or [])
        self.query_one("#dash-gpus").border_subtitle = Text(f"{gpu_count} cards" if gpu_count > 1 else "",
                                                            f"italic {FAINT}")
        self.put("#dash-gpus", gpus(m, full))
        self.put("#dash-hw", hardware(m, full))
        self.put("#dash-reqs", requests(m, full))

    def put(self, box: str, content) -> None:
        """A box's new numbers.  The screen is laid out again only when the box's shape changed (the lines of its text,
        the rows of its table, its width): a new reading of the same boxes - once a second, all day - only draws them,
        and the layout of the whole screen was most of an idle dashboard's CPU.  Every tenth reading is laid out all
        the same, so a line that wrapped differently never stays wrong for long."""
        w = self.query_one(box, Static)
        key = (shape(content), w.content_size.width)
        n = self.puts.get(box, 0) + 1
        self.puts[box] = n
        same = key[0] is not None and self.shapes.get(box) == key and n % 10 != 0
        self.shapes[box] = key
        w.update(content, layout=not same)


class MonitorApp(App):
    """    `./saguaro.sh monitor`: the Dashboard above as an app of its own, attached to a running server - the same
    look as Saguaro's screen and the same one-second poll of its GET /metrics (the model is never woken: both
    /health and /metrics answer from the server's bookkeeping).  The loading box shows while the attached server
    still has no numbers; q quits, b cycles the graphs braille / block (the plain monitor's g)."""

    CSS = """
    Screen { background: $background; }
    #frame { height: 1fr; border: solid $maya-edge; border-title-align: center; border-subtitle-align: center;
             padding: 0 1; }
    """
    BINDINGS = [Binding("q", "quit", show=False), Binding("ctrl+c", "quit", show=False, priority=True),
                Binding("b", "graphs", show=False)]      # (the fallback when the Dashboard itself is not focused)
    ENABLE_COMMAND_PALETTE = False
    TITLE = "saguaro-monitor"

    def __init__(self, base: str, key: str = "", interval: float = 1.0, graph: str | None = None):
        super().__init__()
        self.base, self.key = base.rstrip("/"), key
        self.interval = max(0.2, interval)
        if graph in GRAPH_MODES:                         # (--graph braille|block pins the screen's graphs; an
            set_graph_mode(graph)                        #  ascii request stays the plain renderer's own mode)
        self.serving = {"state": "Loading the model", "since": time.monotonic(), "speed": None, "model": "",
                        "name": None, "quant": None, "context": None, "dashboard": self.base + "/",
                        "api": self.base + "/v1"}

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **SCREEN_VARS}

    def compose(self) -> ComposeResult:
        with Vertical(id="frame"):
            yield Dashboard(id="dash")

    def on_mount(self) -> None:
        self.register_theme(THEME)
        self.theme = "desert"
        frame = self.query_one("#frame")
        frame.border_title = Text.assemble(("│", EDGE), ("saguaro-monitor", f"bold {INK}"),
                                           ("│", EDGE))
        frame.border_subtitle = hints(("q", "Quit"), ("b", "Graphs"), ("↑↓", "Scroll"))
        self.query_one(Dashboard).follow(self.base + "/metrics", self.key)
        self.set_interval(self.interval, self.tick)

    def action_graphs(self) -> None:
        self.query_one(Dashboard).action_graphs()

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(event.size.width < 100, "narrow")

    def tick(self) -> None:
        """The card above the boxes, from the newest reading: the model, the dashboard and API URLs, the state -
        the same card the foreground screen draws (setup_look.serving_card)."""
        m = self.query_one(Dashboard).metrics
        s = self.serving
        if m is not None:
            eng = m.get("engine") or {}
            last = (m.get("requests") or [None])[0]
            s.update(model=eng.get("model") or s["model"], name=eng.get("model_name_pretty") or s.get("name"),
                     quant=eng.get("model_quant") or s.get("quant"),
                     context=eng.get("max_context") or s.get("context"),
                     state="ready", speed=(f"{last['output_tokens']} tokens at {last['decode_tok_s']} tok/s"
                                           if last and last.get("output_tokens") and last.get("decode_tok_s")
                                           else s["speed"]))
        self.query_one("#dash-card", Card).show(serving_card(s, "●"))
