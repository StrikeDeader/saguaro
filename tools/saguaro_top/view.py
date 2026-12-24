"""tools/saguaro_top/view.py - the screen: the Monitor's sections on a terminal grid (CLI2).

The sections and their discipline follow ref/PROPOSAL.md / ref/ADDENDUM.md as the redesigned web
Monitor lays them out, adapted to a terminal grid: a header (model · quant · GPUs · version with a
fixed-width state pill: Writing N / Reading / Idle / Paused), Throughput (decode and prefill tok/s
as big numbers with their history graphs and peaks, and the KPI strip), Now (the Writing/Reading/
Queued counters plus one fixed-column row per active request: state, priority H/N/L, progress),
Conversations (the web table's fixed columns: State, Conversation, Turns, Context, Cache, Output,
tok/s, Time), GPUs (a row per GPU: the memory bar by part, used GB, load, power, temp, PCIe, with
'-' where a GPU kind lacks a figure - ADDENDUM #8), Experts and Context (headline numbers plus one
segmented bar each), and the system strip (CPU, RAM, disk).

Nothing jumps: every live figure sits in a fixed-width slot with one unit and one precision
(MB/s 0 dp with separators, GB 1 dp, percentages fixed, durations m:ss / h:mm:ss, token counts
compact 3 s.f.), '-' sits in the same slot when a value does not apply, rows never appear or
disappear on state changes, status colour lives only in the badge, and temperatures at 80 C and up
go danger red. When the screen is short whole sections drop in a fixed order - the system strip,
Experts and Context, Conversations - and only then do the Now and GPU rows trim with a "+N more"
line; the minimum 80x24 layout still shows header, Throughput, Now and GPUs.
"""
from __future__ import annotations

from . import graphs
from .render import ANSI_RE, Renderer, visible_width

PRIO = {"high": ("H", "accent"), "normal": ("N", "ink_soft"), "low": ("L", "ink_muted")}

# the GPU memory bar's parts, in the web .gpumap order (monitor.css) with their colour roles
GPU_PARTS = (("weights", "gm_weights"), ("kv", "gm_kv"), ("act", "gm_act"),
             ("prompt", "gm_prompt"), ("tp", "gm_tp"), ("drafter", "gm_drafter"),
             ("pool", "gm_pool"), ("helper", "gm_helper"), ("vision", "gm_vision"),
             ("rest", "gm_rest"), ("other", "gm_other"))

MAX_CONV_ROWS = 5


# ---- formatters: one unit, one precision, fixed slots (PROPOSAL.md #2-3) -------------------------

def compact(n) -> str:
    """Token counts at 3 significant figures in at most 5 cells: 334k, 1.62M; a negative
    keeps its sign inside the same 5 cells (one less digit rather than an overflow)."""
    if n is None:
        return "-"
    n = float(n)
    neg = n < 0
    a = abs(n)
    for scale, unit in ((1e6, "M"), (1e3, "k")):
        if a >= scale:
            v = a / scale
            if neg:
                s = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
                return "-" + (s if len(s) <= 3 else "999") + unit
            s = f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")
            if len(s) > 4:                                      # 9.999 -> "10.00" rounds up
                s = f"{v:.0f}"
                if len(s) > 3:                                  # a trillion tokens: 999M
                    s = "999"
            return s + unit
    return f"{n:.0f}"


def mbps(v) -> str:
    """Always MB/s, 0 decimals, thousands separators."""
    return "-" if v is None else f"{v:,.0f}"


def gb(b, digits: int = 1) -> str:
    return "-" if b is None else f"{b / 2**30:.{digits}f}"


def pct(frac, digits: int = 1) -> str:
    return "-" if frac is None else f"{100.0 * frac:.{digits}f}"


def num(v, digits: int = 1) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def clock(s) -> str:
    """Durations as m:ss, or h:mm:ss past an hour."""
    if s is None:
        return "-"
    s = int(round(s))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def ago(s) -> str:
    """Ages compact: 45s, 2m, 1h 34m."""
    if s is None:
        return "-"
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    return f"{s // 3600}h {(s % 3600) // 60}m"


def _rate(v) -> str:
    """A tok/s in a 6-cell slot; silly magnitudes compact instead of overflowing."""
    s = num(v, 1)
    return s if len(s) <= 6 else compact(v)


def _f5(v) -> str:
    """A 1-decimal figure in a 5-cell slot; silly magnitudes compact instead of overflowing."""
    s = num(v, 1)
    return s if len(s) <= 5 else compact(v)


def _m5(v) -> str:
    """An MB/s figure in a 5-cell slot."""
    s = mbps(v)
    return s if len(s) <= 5 else compact(v)


def _slot(v, digits: int, cells: int, sep: bool = False) -> str:
    """A figure in at most `cells`, never overflowing the slot and shifting the columns:
    drop the decimals, then go compact."""
    if v is None:
        return "-"
    s = f"{v:,.{digits}f}" if sep else f"{v:.{digits}f}"
    if len(s) <= cells:
        return s
    s = f"{v:,.0f}" if sep else f"{v:.0f}"
    if len(s) <= cells:
        return s
    s = compact(v)
    return s if len(s) <= cells else s[:cells]


def _cnt(v, cells: int) -> str:
    """A small count in at most `cells`: clamped at 99/999 rather than shifting the columns
    at absurd magnitudes."""
    s = str(int(v or 0))
    return s if len(s) <= cells else "9" * cells


def _txt(rend: Renderer, s: str, role: str | None = None, bold: bool = False) -> str:
    return rend.text(s, role, bold)


def _lbl(rend: Renderer, s: str) -> str:
    return rend.text(s, "ink_muted")


def _cut(rend: Renderer, s: str, n: int, uni: bool) -> str:
    """At most n visible cells, with an ellipsis when it was cut: ANSI escapes never count
    towards the width, and a cut that lands inside a styled run keeps the ellipsis in that
    style and closes it with the renderer's reset (never a half-written escape)."""
    if visible_width(s) <= n:
        return s
    if n <= 1:
        return ("\u2026" if uni else ">") if n == 1 else ""
    out: list[str] = []
    styled = False
    vis = 0
    i = 0
    while i < len(s):
        m = ANSI_RE.match(s, i)
        if m:
            seq = m.group()
            if seq.endswith("m"):
                styled = seq not in ("\x1b[0m", "\x1b[m")
            out.append(seq)
            i = m.end()
            continue
        if vis == n - 1:
            break
        out.append(s[i])
        vis += 1
        i += 1
    out.append("\u2026" if uni else ">")
    if styled:
        out.append(rend.reset)
    return "".join(out)


def _seg_bar(items, total, width: int, rend: Renderer, graph: str) -> str:
    """A bar of exactly `width` cells split into the parts of `items` [(value, role)], sized by
    largest remainder; what no part claims (free memory, free context) draws as the track."""
    fill, blank = ("█", "░") if graph != "ascii" else ("#", ".")
    parts = [(max(0.0, float(v or 0.0)), role) for v, role in items]
    out = []
    if width > 0:
        if total and total > 0 and any(v > 0 for v, _ in parts):
            floats = [(v / total) * width for v, _ in parts]
            counts = [max(0, int(f)) for f in floats]
            while sum(counts) > width:                       # parts that overfill still fit
                counts[max(range(len(counts)), key=lambda i: counts[i])] -= 1
            left = width - sum(counts)
            order = sorted(range(len(parts)), key=lambda i: floats[i] - int(floats[i]),
                           reverse=True)
            for i in order:                                  # biggest fractions get the leftovers
                if left <= 0:
                    break
                counts[i] += 1
                left -= 1
            for (v, role), c in zip(parts, counts):
                if c > 0:
                    out.append(rend.text(fill * c, role))
            if left > 0:
                out.append(rend.text(blank * left, "line"))
        else:
            out.append(rend.text(blank * width, "line"))
    return "".join(out)


# ---- sections ------------------------------------------------------------------------------------

def _state_of(live: dict) -> tuple[str, int, str]:
    """The pill's (word, count, role): Writing N / Reading N / Paused N / Idle."""
    nw, nr = live.get("writing") or 0, live.get("reading_n") or 0
    paused = sum(1 for c in live.get("chats") or [] if c.get("paused_for_priority")) \
        or (1 if live.get("paused_for_priority") else 0)
    if nw:
        return "Writing", nw, "accent"
    if nr:
        return "Reading", nr, "info"
    if paused:
        return "Paused", paused, "warn"
    return "Idle", 0, "ink_muted"


def _pill(rend: Renderer, live: dict, gone: bool, error: str | None) -> str:
    """One fixed-width pill (ADDENDUM: state never changes geometry)."""
    if gone:
        short = (error or "").split(": ", 1)[-1]             # the reason, not the whole URL
        body = (f"down {short}" if short else "disconnected")[:14]
        return _txt(rend, f"[ {body:<14}]", "danger", True)
    word, n, role = _state_of(live)
    body = (f"{word} · {n}" if n else word)[:14]
    return _txt(rend, f"[ {body:<14}]", role, True)


def _gpu_names(name, count) -> str:
    if not name:
        return ""
    uniq = list(dict.fromkeys(p.strip() for p in name.split("+")))
    if len(uniq) == 1 and (count or 1) > 1:
        return f"{count} \u00d7 {uniq[0]}"
    return f"{count} \u00d7 " + ", ".join(uniq) if count else name


def _sec_head(rend, m, health, width, gone, error) -> list[str]:
    eng = m.get("engine") or {}
    hard = m.get("hardware") or {}
    static = m.get("hardware_static") or {}
    sv = (health or {}).get("version") or eng.get("saguaro_version") or "-"
    model = eng.get("model_name_pretty") or (health or {}).get("model_name_pretty") or "-"
    quant = eng.get("model_quant") or (health or {}).get("model_quant") or ""
    parts = _gpu_names(static.get("gpu_name"), static.get("gpu_count"))
    pcie = ""
    g, w_ = hard.get("gpu_pcie_gen"), hard.get("gpu_pcie_width")
    if g and w_:
        pcie = f"PCIe Gen{g} x{w_}"
    pill = _pill(rend, m.get("live") or {}, gone, error)
    room = width - 17 - 1                                   # the pill is a fixed 17 cells
    title, rest = "saguaro-monitor", f" Saguaro {sv}"
    if len(title) + len(rest) > room:
        rest = _cut(rend, rest, max(room - len(title) - 1, 0), True)
    left = _txt(rend, title, "accent", True) + _lbl(rend, rest)
    gap = max(width - len(title) - len(rest) - 17, 1)
    line1 = left + " " * gap + pill
    model_line = " \u00b7 ".join(p for p in (model, quant, parts, pcie) if p and p != "-")
    return [line1, _lbl(rend, _cut(rend, model_line, width, True))]


def _sec_throughput(rend, m, graph, width, uni) -> list[str]:
    live = m.get("live") or {}
    eng = m.get("engine") or {}
    tiers = m.get("tiers") or {}
    now = tiers.get("now") or {}
    totals = m.get("totals") or {}
    hard = m.get("hardware") or {}
    hist = m.get("history") or {}
    half = max(width // 2, 16)
    cols = max(width - 1, 10)
    dec, pf = live.get("tok_s"), live.get("prefill_tok_s")
    peak_d = (totals.get("peak_decode_engine") or {}).get("tok_s")
    peak_p = (totals.get("peak_prefill_engine") or {}).get("tok_s")
    chats_n = live.get("writing") or live.get("active") or 0
    lines = [
        _lbl(rend, _cut(rend, f"DECODE \u00b7 TOK/S".ljust(half) + "PREFILL \u00b7 TOK/S",
                        width, uni)),
        " " + _txt(rend, _cut(rend, num(dec, 1), half - 1, uni).ljust(half - 1), "accent", True)
        + _txt(rend, _cut(rend, num(pf, 1), 11, uni).ljust(11), "info", True),
        _lbl(rend, _cut(rend, f"{_cnt(chats_n, 2):>2} chats \u00b7 peak {compact(peak_d):>5} \u00b7 "
                              f"all chats "
                              f"{_rate(hard.get('tok_s_mean')):>6}".ljust(half)
                              + f"last {_rate(live.get('prefill_tok_s_mean')):>6} \u00b7 peak "
                                f"{compact(peak_p):>5}", width, uni)),
    ]
    drafter = (eng.get("drafting") or "mtp").upper()
    kpi = (f" {_lbl(rend, 'Time/token')} {num(now.get('ms_tok'), 1):>6}"
           f"  {_lbl(rend, 'VRAM hit')} {pct(now.get('vram_hit'), 1):>6}%"
           f"  {_lbl(rend, drafter + ' kept')}"
           f" {_cnt(now.get('draft_acc'), 3):>3}/{_cnt(now.get('draft_off'), 3):<3}"
           f"  {_lbl(rend, 'Requests')} {compact(totals.get('requests')):>6}")
    chart_d = graphs.spark((tiers.get("history") or {}).get("tok_s") or hist.get("tok_s") or [],
                           cols, graph)
    chart_p = graphs.spark(hist.get("prefill_tok_s") or [], cols, graph)
    return lines + [" " + _txt(rend, chart_d, "accent"),
                    " " + _txt(rend, chart_p, "info"),
                    _cut(rend, kpi, width, True)]


def _state_badge(rend: Renderer, word: str) -> str:
    role = {"writing": "accent", "thinking": "accent", "reading": "info",
            "paused": "warn"}.get(word, "ink_muted")
    return _txt(rend, f"{word:<8}", role)


def _sec_now(rend, m, graph, width, cap, uni) -> list[str]:
    live = m.get("live") or {}
    conv_words = {c.get("id"): c.get("words") or "" for c in live.get("conversations") or []}
    chats = live.get("chats") or []
    nw, nr = live.get("writing") or 0, live.get("reading_n") or 0
    nq = live.get("queued") or 0
    counters = (f" {_lbl(rend, 'NOW')}   {_lbl(rend, 'Writing')} {nw:>2}"
                f"  {_lbl(rend, 'Reading')} {nr:>2}  {_lbl(rend, 'Queued')} {nq:>2}")
    lines = [_cut(rend, counters, width, True)]
    shown = chats[:cap] if cap < len(chats) else chats
    for c in shown:
        word = "paused" if c.get("paused_for_priority") else (c.get("state") or "idle")
        reading = word == "reading"
        pr = PRIO.get(c.get("priority") or "normal", PRIO["normal"])
        conv = c.get("conv")
        words = conv_words.get(conv) or c.get("label") or ""
        speed = c.get("prefill_tok_s") if reading else c.get("tok_s")
        done, whole = ((c.get("prompt_read"), c.get("prompt_total")) if reading
                       else (c.get("generated"), c.get("max_tokens")))
        bar_role = "info" if reading else ("warn" if word == "paused" else "accent")
        fixed = 1 + 8 + 1 + 1 + 1 + 5 + 1 + 6 + 1 + 10 + 1 + 5 + 1 + 5 + 1 + 7 + 1
        vw = max(width - fixed, 4)
        row = (f" {_state_badge(rend, word)} {rend.text(pr[0], pr[1])}"
         f" #{_cut(rend, str(conv) if conv is not None else '-', 4, uni):<4} "
         + _cut(rend, words, vw, uni).ljust(vw) + " "
               + _txt(rend, _rate(speed).rjust(6), bar_role) + " "
               + graphs.bar(done, 0, whole or 0, 10, graph) + " "
               + f"{_cut(rend, compact(done), 5, uni):>5}/{_cut(rend, compact(whole), 5, uni):<5}"
               f" {_cut(rend, clock(c.get('elapsed_s')), 7, uni):>7}")
        lines.append(row)
    if len(chats) > cap:
        lines.append(_lbl(rend, f"  +{len(chats) - cap} more"))
    elif not chats:
        last = (live.get("ended") or [{}])[0]
        lines.append(_lbl(rend, _cut(rend, f"  Nothing running \u00b7 last answer "
                                           f"{compact(last.get('generated'))} tok \u00b7 "
                                           f"{_rate(last.get('tok_s'))} tok/s \u00b7 "
                                           f"{clock(last.get('elapsed_s'))}", width, uni)))
    return lines


def _conv_row(rend, c, vw, uni) -> str:
    t = c.get("turn") or {}
    active = bool(t.get("state"))
    word = ("paused" if t.get("paused_for_priority") else (t.get("state") or "Idle"))
    p = PRIO.get(t.get("priority") or c.get("priority") or "", None)
    prio = rend.text(p[0], p[1]) if p else "-"
    if active:
        speed = t.get("prefill_tok_s") if word == "reading" else t.get("tok_s")
        out = t.get("generated")
        time_s = clock(t.get("elapsed_s"))
    else:
        speed, out = None, c.get("out_last")
        time_s = ago(c.get("idle_s"))
    v, r = c.get("cache_vram_bytes"), c.get("cache_ram_bytes")
    cache = "-" if (v is None and r is None) else f"{gb(v or 0)}+{gb(r or 0)}"
    role = {"writing": "accent", "thinking": "accent", "reading": "info",
            "paused": "warn"}.get(word, "ink_muted")
    turns_s = str(c.get("turns")) if c.get("turns") is not None else "-"
    return (f" {_txt(rend, f'{word:<8}', role)} {prio} "
            f"#{_cut(rend, str(c.get('id', '-')), 4, uni):<4} "
            + _cut(rend, c.get("words") or "", vw, uni).ljust(vw) + " "
            + f"{_cut(rend, turns_s, 5, uni):>5}"
            + f" {_cut(rend, compact(c.get('context_used')), 6, uni):>6}"
            + f" {_cut(rend, cache, 9, uni):>9}"
            + f" {_cut(rend, compact(out), 5, uni):>5}"
            + f" {_txt(rend, _rate(speed).rjust(6), role if active else 'ink_muted')}"
            + f" {_cut(rend, time_s, 6, uni):>6}")


def _sec_convs(rend, m, width, uni) -> list[str]:
    convs = list((m.get("live") or {}).get("conversations") or [])
    act = [c for c in convs if c.get("turn")]
    idle = sorted((c for c in convs if not c.get("turn")),
                  key=lambda c: c.get("idle_s") if c.get("idle_s") is not None else 1e18)
    rows = act + idle
    vw = max(width - 61, 4)
    head = _lbl(rend, _cut(rend, f" {'STATE':<8} {'P'} {'#ID':<5} {'CONVERSATION':<{vw}}"
                                 f" {'TURNS':>5} {'CTX':>6} {'CACHE':>9} {'OUT':>5} {'TOK/S':>6}"
                                 f" {'TIME':>6}", width, uni))
    out = [head]
    for c in rows[:MAX_CONV_ROWS]:
        out.append(_conv_row(rend, c, vw, uni))
    if len(rows) > MAX_CONV_ROWS:
        out.append(_lbl(rend, f"  +{len(rows) - MAX_CONV_ROWS} more conversations"))
    elif not rows:
        out.append(_lbl(rend, "  no conversations"))
    return out


def _sec_gpus(rend, m, graph, width, cap, uni) -> list[str]:
    hard = m.get("hardware") or {}
    gpus = hard.get("gpus") or []
    parts_by_dev = {g.get("dev") or g.get("index"): g.get("parts") or {}
                    for g in m.get("gpu_map") or []}
    layers_by_dev = {g.get("dev") or g.get("index"): g.get("layers") or []
                     for g in m.get("gpu_map") or []}
    deg = "\u00b0C" if uni else "C"
    head = _lbl(rend, _cut(rend, f" GPU   {'LAYERS':<6} {'MEMORY':<16} {'USED GB':>9}"
                                 f" {'LOAD':>4} {'POWER W':>8} {'TEMP':>6} {'PCIe MB/s':>9}",
                                 width, uni))
    lines = [head] if gpus else []
    shown = gpus[:cap] if cap < len(gpus) else gpus
    for gpu in shown:
        i = gpu.get("index", 0)
        tot, mu = gpu.get("mem_total"), gpu.get("mem_used")
        parts = parts_by_dev.get(gpu.get("dev", i), {})
        bar_w = min(16, max(6, width - 60))
        lay = layers_by_dev.get(gpu.get("dev", i)) or []
        lay_s = f"{lay[0]}-{lay[1]}" if len(lay) >= 2 else "-"
        util, temp = gpu.get("util"), gpu.get("temp")
        pw, lim = gpu.get("power"), gpu.get("power_limit")
        temp_s = "-" if temp is None else f"{temp}{deg}"
        temp_role = "danger" if (temp is not None and temp >= 80) else "ink"
        lines.append(
            f" {_txt(rend, f'GPU {i:<2}', 'ink_soft')} {_cut(rend, lay_s, 6, uni):<6}"
            + " " + _seg_bar([(parts.get(k), role) for k, role in GPU_PARTS], tot, bar_w,
                             rend, graph)
            + f" {_cut(rend, gb(mu), 4, uni):>4}/{_cut(rend, gb(tot), 4, uni):<4}"
            + f" {('-' if util is None else f'{_slot(util, 0, 3)}%'):>4}"
            + f" {_slot(pw, 1, 4):>4}/{_slot(lim, 0, 3):<3}"
            + f" {_txt(rend, f'{temp_s:>6}', temp_role)}"
            + f" {_slot(gpu.get('pcie_rx_mb'), 0, 9, sep=True):>9}")
    if len(gpus) > cap:
        lines.append(_lbl(rend, f"  +{len(gpus) - cap} more GPUs"))
    elif gpus:
        sums = {k: sum((parts_by_dev.get(g.get("dev", g.get("index")), {}).get(k) or 0)
                       for g in gpus) for k, _ in GPU_PARTS}
        tot_all = hard.get("gpu_mem_total")
        t_all = hard.get("gpu_temp")
        lines.append(
            _lbl(rend, f" {'All':<6} {'':<6}")
            + " " + _seg_bar([(sums.get(k), role) for k, role in GPU_PARTS], tot_all,
                             min(16, max(6, width - 60)), rend, graph)
            + f" {gb(hard.get('gpu_mem_used')):>4}/{gb(tot_all):<4}"
            + f" {_slot(hard.get('gpu_util'), 0, 4):>4}%"
            + f" {_slot(hard.get('gpu_power'), 0, 4):>4}"
            + f"/{_slot(hard.get('gpu_power_limit'), 0, 3):<3}"
            + f" {(f'{t_all}{deg}' if t_all is not None else '-'):>6}"
            + f" {_slot(hard.get('gpu_pcie_rx_mb'), 0, 9, sep=True):>9}")
    return lines


def _sec_memory(rend, m, graph, width, uni) -> list[str]:
    eng = m.get("engine") or {}
    tiers = m.get("tiers") or {}
    now = tiers.get("now") or {}
    ctx = m.get("context") or {}
    experts = eng.get("experts") or 0
    vram_used, ram_used = now.get("vram_used"), now.get("ram_used")
    frac = (vram_used / experts) if (vram_used is not None and experts) else None
    bw = min(max(width - 72, 8), 120)
    experts_line = (f" {_txt(rend, 'EXPERTS', 'ink_soft')}"
                    f" {pct(frac, 1):>5}% VRAM "
                    + _seg_bar([(vram_used, "gm_pool"), (ram_used, "info")], experts or None,
                               bw, rend, graph)
                    + f" {_rate(now.get('tok_s')).rjust(6)} tok/s"
                    + f" \u00b7 {_f5(now.get('ram_fetch')):>5} ms/tok RAM"
                    + f" \u00b7 {_f5(now.get('disk')):>5} tok/s SSD")
    cap = ((ctx.get("capacity") or {}).get("tokens")) or 0
    used = (ctx.get("used") or {}).get("tokens") or 0
    vram_t = (ctx.get("used") or {}).get("vram_tokens")
    ram_t = (ctx.get("used") or {}).get("ram_tokens")
    parked = ctx.get("parked") or {}
    free = ctx.get("free")
    pk_n, pk_t = parked.get("conversations"), parked.get("tokens")
    pk = (f"{compact(pk_t):>5} parked \u00d7{(_cnt(pk_n, 2) if pk_n else '-'):<2}"
          if (pk_n or pk_t) else f"{'0 parked':<16}")
    tail = (f" {compact(vram_t):>5} VRAM {compact(ram_t):>5} RAM"
            f" {pk}")
    show_free = free is not None and 28 + 8 + len(tail) + 11 <= width
    if show_free:
        tail += f" {compact(free):>5} free"
    bw2 = min(max(width - 28 - len(tail), 8), 120)
    ctx_line = (f" {_txt(rend, 'CONTEXT', 'ink_soft')}"
                f" {pct((used / cap) if cap else None, 1):>5}%"
                f" {compact(used):>5}/{compact(cap)} "
                + _seg_bar([(vram_t, "gm_pool"), (ram_t, "info"),
                            (parked.get("tokens"), "warn")], cap or None, bw2, rend, graph)
                + tail)
    return [_cut(rend, experts_line, width, uni), _cut(rend, ctx_line, width, uni)]


def _sec_system(rend, m, width, uni) -> list[str]:
    hard = m.get("hardware") or {}
    line = (f" {_txt(rend, 'SYSTEM', 'ink_soft')}"
            f" CPU {num(hard.get('cpu'), 0):>3}%"
            f" \u00b7 RAM {gb(hard.get('ram_used')):>5}/{gb(hard.get('ram_total'), 1):>6} GB"
            f" \u00b7 disk r {_m5(hard.get('disk_read_mb')):>5} w {_m5(hard.get('disk_write_mb')):>5} MB/s")
    return [_cut(rend, line, width, uni)]


# ---- the frame -----------------------------------------------------------------------------------

def build(metrics: dict | None, health: dict | None, rend: Renderer, graph: str,
          width: int, height: int, error: str | None = None,
          footer: str | None = None) -> list[str]:
    """Exactly `height` styled lines for a `width`-column terminal.  metrics None (or `error`
    set) keeps the whole layout and marks the pill disconnected: nothing else moves.
    `footer` (CLI3: the keys' help / paused line) pins one muted line to the bottom; the
    sections then get `height - 1` lines, and the frame is still exactly `height`."""
    uni = graph != "ascii"                                  # braille/blocks came from UTF-8 stdout
    m = metrics or {}
    gone = error is not None
    room = height - 1 if footer is not None else height     # the footer keeps the last line

    head = _sec_head(rend, m, health, width, gone, error)
    thru = _sec_throughput(rend, m, graph, width, uni)
    mem = _sec_memory(rend, m, graph, width, uni)
    system = _sec_system(rend, m, width, uni)

    inc_sys = inc_mem = inc_convs = True
    now_cap, gpu_cap = len(((m.get("live") or {}).get("chats") or [])), len(
        (m.get("hardware") or {}).get("gpus") or [])

    def assemble() -> list[str]:
        lines = list(head)
        lines += [""] + thru
        lines += [""] + _sec_now(rend, m, graph, width, now_cap, uni)
        if inc_convs:
            lines += [""] + _sec_convs(rend, m, width, uni)
        lines += [""] + _sec_gpus(rend, m, graph, width, gpu_cap, uni)
        if inc_mem:
            lines += [""] + mem
        if inc_sys:
            lines += system
        return lines

    while True:                                            # a fixed drop order, then row trims:
        lines = assemble()                                 #  every pass drops or trims one row,
        if len(lines) <= room:                             #  so it ends even with hundreds of
            break                                          #  chats - no silent hard truncation
        if inc_sys:
            inc_sys = False
        elif inc_mem:
            inc_mem = False
        elif inc_convs:
            inc_convs = False
        elif now_cap > 0:
            now_cap -= 1
        elif gpu_cap > 0:
            gpu_cap -= 1
        else:
            break
    out = lines[:room]
    out += [""] * (room - len(out))
    if footer is not None:
        out.append(_cut(rend, _txt(rend, footer, "ink_soft"), width, uni))
    return out
