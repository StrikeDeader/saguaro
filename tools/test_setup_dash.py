"""tools/test_setup_dash.py - Saguaro's dashboard on its screen (setup_dash.py): the Monitor's numbers from a GET /metrics
like the server's, the screen's switch from the setup to the dashboard and its log, and ./saguaro.sh's start on the screen
(the real engine's server, no setup steps).  Its sections mirror the web Monitor's (serve/web/monitor.js): tested against
its own snapshot of the running model, serve/fixtures/metrics-mangonel.json, and attached to a fake /metrics server.
No GPU, no real network; needs Textual (skipped without it)."""
from pathlib import Path
import io
import json
import os
import sys
import tempfile
import time
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import saguaro as maya  # noqa: E402
import setup as S  # noqa: E402
from setup_bridge import Bridge  # noqa: E402
try:
    from rich.console import Console
    from rich.text import Text
    import setup_dash as D
    import setup_tui as T
except ImportError:
    D = T = None

NOW = time.time()
GPU = {"util": 41, "mem_used": 14 * 2**30, "mem_total": 16 * 2**30, "temp": 61, "power": 88.0, "power_limit": 180.0,
       "pcie_gen": 4, "pcie_gen_max": 5, "pcie_width": 8, "pcie_rx_mb": 3100.0}
METRICS = {   # GET /metrics as the server sends it (serve/server.py, metrics) - two GPUs, an answer being written
    "engine": {"model": "glm-5.3-flash", "max_context": 32768, "experts": 19456, "expert_slots": 5248, "ram_gb": 92.8},
    "live": {"state": "generating", "queued": 0, "phase": "answering", "prompt_tokens": 2048, "generated": 312,
             "max_tokens": 600, "elapsed_s": 11.0, "tok_s": 28.5, "prefill_tok_s_mean": 410.0},
    "tiers": {"now": {"tok_s": 28.4, "ms_tok": 35.1, "vram_hit": 0.912, "ram_fetch": 0.62, "disk": 0.08,
                      "promo": 0.21, "vram_used": 5210, "ram_used": 11850, "vram_gb": 40.2, "ram_gb": 91.4,
                      "time": NOW},
              "history": {"ram_fetch": [0.5, 0.7, 0.6], "disk": [0, 0.1, 0], "promo": [0.2, 0.3, 0.2]}},
    "requests": [{"time": NOW - 60, "duration_s": 17.2, "finish": "stop", "api": "openai", "prefill_tok_s": 382.9,
                  "prompt_tokens": 1533, "reused": 0, "output_tokens": 234, "decode_tok_s": 18.5, "hit_rate": 0.92}],
    "totals": {"since": NOW - 600, "requests": 1, "prompt_tokens": 1533, "reused": 0, "output_tokens": 234,
               "prompt_ms": 4003.6, "decode_ms": 12586.5},
    "hardware": {"gpu_util": 41, "gpu_mem_used": 28 * 2**30, "gpu_mem_total": 32 * 2**30, "gpu_temp": 61,
                 "gpu_power": 176.0, "gpu_power_limit": 360.0, "gpu_pcie_gen_max": 5, "gpu_pcie_width": 8,
                 "gpu_pcie_rx_mb": 6200.0, "cpu": 34.0, "ram_used": 140 * 2**30, "ram_total": 251 * 2**30,
                 "disk_read_mb": 12.0, "disk_write_mb": 0.4,
                 "gpus": [dict(GPU, index=0), dict(GPU, index=1, temp=88)]},
    "hardware_static": {"gpu_name": "NVIDIA GeForce RTX 5060 Ti + NVIDIA GeForce RTX 3090", "cores": 88,
                        "threads": 88},
    "history": {"tok_s": [0, 12.0, 27.0, 28.5], "gpu_util": [10, 40, 41], "cpu": [30, 34], "ram_used": [1, 2]},
    "reload": None, "time": NOW}


def text(renderable, width: int = 120) -> str:
    console = Console(file=io.StringIO(), width=width, record=True, color_system=None)
    console.print(renderable)
    return console.export_text()


@unittest.skipIf(T is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class Boxes(unittest.TestCase):
    """Each box from GET /metrics, as the web Monitor computes it (serve/web/app.js)."""

    def setUp(self):
        METRICS["tiers"]["now"]["time"] = time.time()   # (a fresh reading: older than 30 s is "the last answer's")

    def test_throughput(self):
        out = text(D.speed(METRICS, 56))
        for want in ("tok/s", "chats · peak     –", "prefill   383", "Time/token", "35.1", "91.2%", "Drafts kept",
                     "Requests"):
            self.assertIn(want, out)
        self.assertEqual(len(D.big("28.5")), 4)          # (the speed in font8x8, as the logo)
        self.assertNotIn("writing now", out)             # (m1: the state's wording lives in Now)

    def test_now_counters_and_rows(self):
        """m2: the counters, and one row per running request with its priority, progress and elapsed."""
        m = dict(METRICS, live=dict(METRICS["live"], active=1, writing=1,
                                    chats=[{"state": "thinking", "conv": 3, "priority": "high", "tok_s": 28.5,
                                            "generated": 312, "max_tokens": 600, "elapsed_s": 11.0}],
                                    conversations=[{"id": 3, "words": '"fix the build"'}]))
        out = text(D.now(m, 76))
        for want in ("Writing", "Thinking", "H", "#3", "28.5", "312/600", "0:11", "fix the build"):
            self.assertIn(want, out)
        out = text(D.now(METRICS, 76))                   # (nothing running: the last answer, same box)
        self.assertIn("Nothing running", out)
        self.assertIn("234 tokens", out)

    def test_where_the_experts_live(self):
        out = text(D.tiers(METRICS, 56))
        for want in ("VRAM", "5,210", "40.2 GB", "Pinned RAM", "11,850", "SSD only", "2,396", "From RAM", "0.62"):
            self.assertIn(want, out)
        self.assertIn("live · 19,456 routed experts", D.tiers_sub(METRICS).plain)
        self.assertIn("while it writes", text(D.tiers({"engine": {}}, 56)))    # (the mock engine: no tiers)

    def test_hy4_and_inkling_tiers(self):
        """Hy4-Flash: VRAM and the CPU's RAM from its INFO counts, its two per-token figures; Inkling 2 (no STAT
        lines): a plain line, not a wait for numbers that never come."""
        import time as _t
        m = {"engine": {"engine_kind": "hy4", "experts": 20992, "vram_slots": 14678},
             "tiers": {"now": {"time": _t.time(), "cpu": 0.86, "engram_ms": 0.41, "vram_hit": 0.946}, "history": {}}}
        out = text(D.tiers(m, 56))
        for part in ("14,678", "6,314", "RAM (run on the CPU)", "On the CPU", "N-gram memory"):
            self.assertIn(part, out)
        self.assertNotIn("SSD", out)
        out = text(D.tiers({"engine": {"engine_kind": "ik2", "gpus": 1}}, 56), 200)
        self.assertIn("Inkling 2's engine reports no expert counts", out)

    def test_the_tiers_bar_fits_when_the_tiers_overlap(self):   # (Maya-L on 9 GPUs: 10,813 + 1,571 of 12,096)
        now = {**METRICS["tiers"]["now"], "vram_used": 10813, "ram_used": 1571}
        m = {**METRICS, "engine": {**METRICS["engine"], "experts": 12096}, "tiers": {**METRICS["tiers"], "now": now}}
        for width in (103, 61, 42):
            first, second = text(D.tiers(m, width), width).split("\n")[:2]
            self.assertEqual(len(first.rstrip()), width)
            self.assertTrue(second.startswith("■"), second)        # (the legend next: nothing of the bar wrapped)

    def test_the_tiers_advice_fits_on_one_line(self):          # (a word of it on a line of its own: no more)
        m = {**METRICS, "tiers": {**METRICS["tiers"], "now": {**METRICS["tiers"]["now"], "vram_hit": 0.33,
                                                                 "ram_fetch": 19.8}}}
        for width, said in ((120, 0), (92, 1), (42, 2), (30, 2)):
            out = text(D.tiers(m, width), width + 2).rstrip("\n").split("\n")
            tip = D.TIPS["ram"][said]
            self.assertTrue(out[-1].strip() == tip if len(tip) <= width else out[-1].strip().endswith("…"), out[-1])
            self.assertIn(out[-1].strip()[:20], tip)

    def test_gpus_hardware_requests_and_banners(self):
        gpus = text(D.gpus(METRICS))
        for want in ("RTX 5060 Ti", "RTX 3090", "41%", "14.0 /    16 GB", "88 /    180 W", "Gen5 x8", "3,100 MB/s",
                     "All"):
            self.assertIn(want, gpus)
        hw = text(D.hardware(METRICS, 116))
        for want in ("GPU load", "41%", "28.0 / 32 GB", "5,248 experts cached", "CPU", "88 cores", "RAM",
                     "92.8 GB pinned", "6.1 GB/s"):
            self.assertIn(want, hw)
        reqs = text(D.requests(METRICS, 116))
        for want in ("Done", "OpenAI", "1,533", "234", "18.5", "92.0%", "0:17", "Since", "Read 1.53k", "Reused 0"):
            self.assertIn(want, reqs)
        self.assertIn("GPU 1 is at 88 °C", D.banners(METRICS, 0).plain)
        self.assertIn("does not answer", D.banners(METRICS, 3).plain)

    def test_context_card(self):
        """m5: the engine's context over its ceiling, the K/V split, the parked conversations."""
        out = text(D.ctx(METRICS, 56))
        for want in ("2.36k / 32K tokens", "7.2%", "the request answered"):
            self.assertIn(want, out)                     # (no engine context lines: the newest-request fallback)
        m = dict(METRICS, context={"capacity": {"tokens": 8388608, "kind": "positional", "slots": 8,
                                                "max_context": 1048576},
                                   "used": {"tokens": 1615791, "vram_tokens": 300169, "ram_tokens": 1315622,
                                            "vram_bytes": 3803741568, "ram_bytes": 16671561984},
                                   "parked": {"tokens": 2215558, "bytes": 28075559464, "conversations": 9},
                                   "free": 4557259})
        out = text(D.ctx(m, 56))
        for want in ("1.62M / 8.39M tokens", "19.3%", "In VRAM", "Streamed in RAM", "Parked in RAM", "9 chats",
                     "Free", "3.5 GB", "26.1 GB"):
            self.assertIn(want, out)

    def test_an_empty_server_is_no_error(self):            # (before the first request, or a server just started)
        empty = {"engine": {}, "live": {"state": "idle"}, "hardware": {}, "history": {}}
        for box in (D.speed(empty, 40), D.tiers(empty, 40), D.gpus(empty), D.hardware(empty, 80),
                    D.requests(empty, 80)):
            text(box)

    def test_one_gpu_and_a_request_without_its_prefill(self):  # (a one-card server: gpu_* only; older requests)
        hw = {k: v for k, v in METRICS["hardware"].items() if k != "gpus"}
        m = dict(METRICS, hardware=hw, hardware_static={"gpu_name": "NVIDIA GeForce RTX 3090"},
                 requests=[dict(METRICS["requests"][0], prefill_tok_s=None, prompt_ms=4000.0)])
        self.assertIn("RTX 3090", text(D.gpus(m)))
        self.assertIn("28.0 /    32 GB", text(D.gpus(m)))
        self.assertIn("383", text(D.requests(m, 116)))          # 1,533 tokens read in 4 s

    def test_the_conversations_priority_is_spelled_out(self):   # (a terminal has no tooltip for the web's H / N / L)
        """m3: the priority column says High / Normal / Low in a fixed slot, "set here" keeps its dot, and a row
        that carries no priority keeps its dash."""
        convs = [{"id": i, "words": f'"w{i}"', "turns": 1, "priority": p, "priority_set": s}
                 for i, (p, s) in enumerate((("high", True), ("normal", False), ("low", True), (None, False)), 1)]
        lines = text(D.convs({"live": {"conversations": convs}}, 112)).splitlines()
        self.assertEqual(lines[0].index("PRIORITY"), lines[1].index("High"))     # (the word starts the header's slot)
        self.assertIn("High•", lines[1])                     # (the dot: the level was set on this conversation)
        self.assertIn("Normal ", lines[2])
        self.assertIn("Low•", lines[3])
        self.assertIn("Idle", lines[4])
        self.assertEqual({l.index("#") for l in lines[:5]}, {lines[0].index("#ID")})   # (the column never moves)

    def test_a_boxes_shape_is_what_decides_its_layout(self):   # (put: laid out again only when it changes)
        a, b = D.speed(METRICS, 50), D.speed(dict(METRICS, live=dict(METRICS["live"], tok_s=31.0)), 50)
        self.assertEqual(D.shape(a), D.shape(b))                # a new reading of the same box: the same shape
        self.assertIsNotNone(D.shape(a))
        self.assertIsNotNone(D.shape(D.gpus(METRICS)))
        self.assertNotEqual(D.shape(D.gpus(METRICS)), D.shape(D.gpus(dict(METRICS, hardware=dict(METRICS["hardware"], gpus=[GPU])))))
        self.assertEqual(D.shape(Text("a\nb")), 1)
        self.assertIsNone(D.shape("not a renderable we know"))


    def test_the_engines_facts_come_as_text(self):           # (its INFO line: "ram_gb": "107.8", as the server sends)
        m = dict(METRICS, engine=dict(METRICS["engine"], ram_gb="107.8", vram_gb="12.3"))
        self.assertIn("107.8 GB pinned", text(D.hardware(m, 116)))
        self.assertIn("107.8 GB pinned for …", text(D.hardware(m, 96)))         # (a card too narrow: cut, marked)


@unittest.skipIf(D is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class FixedColumns(unittest.TestCase):
    """S13: the tables never shift as the numbers change.  Rendered with every state word, every priority and
    the shortest and longest value each column can ever hold, at 80 / 120 / 200 columns: every row is as wide as
    its header, every column starts and ends where the header's word does (styles stripped), and the cells between
    them are separated by the one space the width table promises - so no value can lean on its neighbour."""

    WIDTHS = (80, 120, 200)

    @staticmethod
    def grid(cells):
        """(the space between every pair of cells, and the line's width) for cells joined by one space with a
        leading one: the same layout both the header and the rows are built from."""
        seps, x = [0], 1
        for w in cells:
            x += w
            seps.append(x)
            x += 1
        return seps[:-1], x - 1

    def conversations(self):
        """One conversation per state word and priority, each once with the tiny values and once with the
        longest each column can ever hold (plus Paused, Idle and On disk rows)."""
        def conv(tiny, st=None, paused=False, p="high", s=True, disk=False):
            c = {"id": 3 if tiny else 99999, "words": '"go"' if tiny else '"' + "w" * 90 + '"',
                 "turns": 1 if tiny else 99999999, "priority": p, "priority_set": s,
                 "context_used": 5 if tiny else 10 ** 7,
                 "cache_vram_bytes": 2 ** 30 if tiny else 999 * 2 ** 30,
                 "cache_ram_bytes": 0 if tiny else 999 * 2 ** 30, "idle_s": 59 if tiny else 10 ** 7}
            if disk:
                c["state"] = "on_disk"
            elif st is None:
                c["out_last"] = 7 if tiny else 999999999
            else:
                c["turn"] = {"state": st, "paused_for_priority": paused, "elapsed_s": 5 if tiny else 99 * 3600 + 59,
                             "generated": 7 if tiny else 999999999, "tok_s": 0.1 if tiny else 12345.6,
                             "prefill_tok_s": 0.1 if tiny else 12345.6}
            return c
        cases = [conv(t, st) for st in ("queued", "waiting", "reading", "thinking", "writing", "tool")
                 for t in (True, False)]
        cases += [conv(t, p=p, s=s) for p, s in (("high", True), ("normal", False), ("low", True), (None, False))
                  for t in (True, False)]
        cases += [conv(t, st="writing", paused=True) for t in (True, False)]
        cases += [conv(t, disk=True) for t in (True, False)]
        return cases

    def check(self, lines, cells):
        """every line as wide as the widest, and a space at every separating cell the width table names"""
        seps, w = self.grid(cells)
        self.assertEqual({len(l) for l in lines}, {w}, lines)
        for l in lines:
            for x in seps:
                self.assertEqual(l[x], " ", (l, x))

    def test_the_conversations_columns_never_move(self):
        cw = D.CW
        for width in self.WIDTHS:
            vw = max(width - 5 - D.CW_FIXED - 1, 1)                 # (the same fill the box itself computes)
            cells = (cw["state"], cw["prio"], cw["id"], vw, cw["turns"], cw["ctx"], cw["cache"], cw["out"],
                     cw["rate"], cw["time"])
            convs = self.conversations()
            for i in range(0, len(convs), 5):                       # (five rows at most: the fold, as live)
                lines = text(D.convs({"live": {"conversations": convs[i:i + 5]}}, width - 5),
                             width).rstrip().splitlines()
                self.check(lines, cells)                            # (rows and header the same grid)
                head = lines[0]
                self.assertEqual(head.index("STATE"), 1)
                self.assertEqual(head.index("PRIORITY"), 1 + cw["state"] + 1)
                self.assertEqual(head.index("#ID"), 1 + cw["state"] + 1 + cw["prio"] + 1)
                wc_at = 1 + cw["state"] + 1 + cw["prio"] + 1 + cw["id"] + 1
                if vw >= 12:
                    self.assertEqual(head.index("CONVERSATION"), wc_at)
                elif vw >= 4:
                    self.assertEqual(head.index("CONV"), wc_at)     # (narrower: the word gives cells, never a slot)
                end = wc_at + vw
                for word, k in (("TURNS", "turns"), ("CTX", "ctx"), ("CACHE GB", "cache"), ("OUT", "out"),
                                ("TOK/S", "rate"), ("TIME", "time")):
                    end += 1 + cw[k]
                    self.assertEqual(head.index(word) + len(word), end)   # (right-aligned headers end where the
                    # (width table says, whatever value rides in the column below them)

    def test_the_now_rows_never_move(self):
        cw = D.CW
        for width in self.WIDTHS:
            vw = max(width - 61, 1)                                 # (the same fill the rows themselves use)
            cells = (cw["state"], 2, cw["id"], vw, cw["rate"], 10, 12, cw["time"])
            for short in (True, False):
                chats = [{"state": st, "conv": 3 if short else 99999, "priority": p,
                          "tok_s": 0.1 if short else 12345.6, "prefill_tok_s": 0.1 if short else 12345.6,
                          "generated": 7 if short else 99999999, "max_tokens": 600 if short else 999999999,
                          "prompt_tokens": 5 if short else 99999999, "prompt_total": 100 if short else 99999999,
                          "prompt_read": 1 if short else 99999999, "read_new": None if short else 9999999,
                          "read_done": 0 if short else 9999999, "read_stage": "stage",
                          "elapsed_s": 5 if short else 99 * 3600 + 59, "paused_for_priority": paused}
                         for st, p, paused in (("writing", "high", False), ("tool", "normal", False),
                                               ("reading", "low", False), ("queued", None, False),
                                               ("thinking", None, True))]
                m = {"live": {"state": "generating", "writing": 1 if short else 99, "reading_n": 0, "queued": 0,
                              "active": 5, "chats": chats,
                              "conversations": [{"id": c["conv"], "words": '"go"' if short else '"' + "w" * 90 + '"'}
                                                for c in chats]}}
                lines = text(D.now(m, width), width).rstrip().splitlines()[1:]   # (the counters line: not a row)
                self.check(lines, cells)

    def test_the_card_lines_hold_their_length(self):
        """Ken's follow-up: numbers changing must not alter a line's length either - the Throughput card's
        DECODE / PREFILL lines and its four KPIs with the smallest and the largest value each holds."""
        def m(rate, peak, prefill, hit, requests_, chats):
            return {"engine": {}, "live": {"state": "generating", "active": chats, "writing": chats,
                                           "tok_s": rate, "prefill_tok_s": prefill, "reading_n": 0},
                    "history": {"tok_s": [rate], "prefill_tok_s": [prefill]},
                    "totals": {"requests": requests_,
                               "peak_decode": ({"tok_s": peak} if peak else None),
                               "peak_prefill": ({"tok_s": peak} if peak else None)},
                    "tiers": {"now": {"time": time.time(), "ms_tok": 1000 / rate if rate else None,
                                      "vram_hit": hit, "draft_acc": 1, "draft_off": 2}},
                    "requests": [{"decode_tok_s": rate, "prefill_tok_s": prefill, "output_tokens": 234,
                                  "hit_rate": hit}]}
        small, big = m(0.1, None, 0.05, 0.0, 0, 1), m(1234.5, 1234567.0, 9876543.0, 1.0, 123456789, 12)
        a, b = text(D.speed(small, 56)).splitlines(), text(D.speed(big, 56)).splitlines()
        self.assertEqual(len(a), len(b))
        self.assertEqual([len(x) for x in a], [len(x) for x in b])    # every line: the same line, the same width
        # (S13 review: past 999.9 the big digits take the k suffix the plan orders - twelve chats of a fast small
        # model really do read 1,200 - and never a "999.9" that lies by hundreds; the five glyphs keep their room)
        self.assertIn("k", D.DIGITS)                                  # (font8x8's k, added for it)
        self.assertEqual(len(D.big("1.2k")), 4)
        for rate in (1000.0, 1500.0, 9876543.0):
            k = text(D.speed(m(rate, None, None, 0.5, 10, 12), 56)).splitlines()
            self.assertEqual([len(x) for x in k[:4]], [len(x) for x in a[:4]])

    def test_the_clamps_read_their_top(self):
        """S13 review: a duration past the field's top reads the top - "99:00:47" for 101 h would look like a real
        clock - and a NOW counter past its 2 cells reads "99+" rather than a count that is not the count."""
        self.assertEqual(D.dur(101 * 3600 + 47), "99:59:59")
        self.assertEqual(D.dur(99 * 3600 + 59), "99:00:59")          # (the last honest reading under the top)
        self.assertEqual(D.dur(3661), "1:01:01")
        self.assertEqual(D.ago_s(1000 * 3600), "999h 59m")
        self.assertEqual(D.ago_s(3725), "1h 2m")
        m = {"live": {"state": "generating", "writing": 123, "reading_n": 5, "queued": 4, "chats": [],
                      "conversations": []}}
        out = text(D.now(m, 76)).splitlines()[0]
        self.assertIn("Writing 99+", out)                              # (the honest cap; the line stays fixed)
        self.assertIn("Reading  5", out)

    def test_the_request_and_gpu_columns_never_move(self):
        """The two Rich tables: the same rows with the smallest and the largest values render with their columns
        at the same places (the lines match in length, reading by reading)."""
        one = dict(METRICS["requests"][0])
        small = dict(one, prompt_tokens=5, reused=0, output_tokens=1, decode_tok_s=0.1, hit_rate=0.0,
                     duration_s=0.4, prefill_tok_s=0.05)
        huge = dict(one, prompt_tokens=123456789, reused=123456789, output_tokens=99999999,
                    decode_tok_s=123456.7, hit_rate=1.0, duration_s=99 * 3600 + 59, prefill_tok_s=123456789.0)
        r1 = text(D.requests({"requests": [small, huge], "totals": {"requests": 1}}, 116), 116).splitlines()
        r2 = text(D.requests({"requests": [huge, small], "totals": {"requests": 1}}, 116), 116).splitlines()
        self.assertEqual([len(l) for l in r1], [len(l) for l in r2])
        g1 = {"hardware": dict(METRICS["hardware"], gpus=[dict(GPU, util=0, temp=0, power=0.0, mem_used=0,
                                                               pcie_rx_mb=0.04)])}
        g2 = {"hardware": dict(METRICS["hardware"], gpus=[dict(GPU, util=100, temp=99, power=1999.0,
                                                               mem_used=1024 * 2 ** 30, pcie_rx_mb=99999.0)])}
        t1, t2 = text(D.gpus(g1)).splitlines(), text(D.gpus(g2)).splitlines()
        self.assertEqual([len(l) for l in t1], [len(l) for l in t2])

    def test_the_rich_tables_never_ellipsize_their_own_numbers(self):
        """S13 review: the fixed cells only draw whole when the box can hold them - at every width a real monitor
        gives these boxes (80 / 90 / 100 / 116 columns) no number and no header word shows as "…"; what does not
        fit is a whole column given up (API and Prefill, the Load bar), never a digit."""
        one = dict(METRICS["requests"][0])
        small = dict(one, prompt_tokens=5, reused=0, output_tokens=1, decode_tok_s=0.1, hit_rate=0.0,
                     duration_s=0.4, prefill_tok_s=0.05)
        huge = dict(one, prompt_tokens=123456789, reused=123456789, output_tokens=99999999,
                    decode_tok_s=123456.7, hit_rate=1.0, duration_s=99 * 3600 + 59, prefill_tok_s=123456789.0)
        g_small = {"hardware": dict(METRICS["hardware"], gpus=[dict(GPU, util=0, temp=0, power=0.0, mem_used=0,
                                                                    pcie_rx_mb=0.04)])}
        g_huge = {"hardware": dict(METRICS["hardware"], gpus=[dict(GPU, util=100, temp=99, power=1999.0,
                                                                   mem_used=1024 * 2 ** 30, pcie_rx_mb=99999.0)])}
        for width in (80, 90, 100, 116):
            for order in ([small, huge], [huge, small]):
                out = text(D.requests({"requests": order, "totals": {"requests": 1}}, width), width)
                self.assertNotIn("…", out)               # (no cell of its own truncated at this box)
            head = text(D.requests({"requests": [small, huge], "totals": {}}, width), width).splitlines()[0]
            for word in ("Prompt", "Reused", "Output", "Decode", "Took"):     # (the whole columns stay everywhere)
                self.assertIn(word, head)
            api = "API" in head                          # (the set the box cannot hold is given up whole)
            self.assertEqual(api, width >= D.req_fit(D.REQ_LAYOUTS[0]), (width, head))
            outs = [text(D.gpus(g, width), width) for g in (g_small, g_huge)]
            for out in outs:
                self.assertNotIn("…", out)
            self.assertEqual([len(l) for l in outs[0].splitlines()],
                             [len(l) for l in outs[1].splitlines()])          # (the grid: same rows, same places)
            head = outs[0].splitlines()[0]
            self.assertTrue(head.startswith("GPU "), head)                    # (no cut header word)
            self.assertEqual("Load" in head, width >= D.gpu_fit(D.GPU_LAYOUTS[0]), (width, head))


@unittest.skipIf(T is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class Screen(unittest.IsolatedAsyncioTestCase):
    async def test_maya_running_shows_the_dashboard_and_tab_its_log(self):
        server = "import time\nprint('ready: http://127.0.0.1:9/v1')\nprint('[saguaro] a log line')\ntime.sleep(30)"
        info = {"model": "glm-5.3-flash", "quant": "Maya-L", "context": "32768", "dashboard": "http://127.0.0.1:9/",
                "api": "http://127.0.0.1:9/v1", "log": None, "key": ""}
        with tempfile.TemporaryDirectory() as d:
            bridge = Bridge(Path(d) / "setup.log")
            S.UI = bridge
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            app = T.SetupApp(bridge, lambda: S.UI.serve([sys.executable, "-c", server], env, info), "1.0", "./saguaro.sh",
                             Path(d) / "setup.log")
            try:
                async with app.run_test(size=(120, 40)) as pilot:
                    t0 = time.time()
                    while app.state[T.SERVE] != "ready":
                        self.assertLess(time.time() - t0, 20, "the stand-in server did not get ready")
                        await pilot.pause(0.05)
                    dash = app.query_one(T.Dashboard)
                    dash.metrics = METRICS                  # (as its poll would read it from the server)
                    await pilot.pause(1.3)
                    self.assertTrue(dash.display)
                    self.assertFalse(app.query_one("#page").display)
                    self.assertIs(dash.drawn, METRICS)
                    await pilot.press("tab")                # the server's log
                    await pilot.pause(0.2)
                    self.assertEqual(app.view, T.LOG)
                    self.assertTrue(app.query_one("#page").display)
                    self.assertIn("[saguaro] a log line", "\n".join(x.text for x in app.query_one("#output").lines))
                    await pilot.press("escape")             # back to the dashboard
                    await pilot.pause(0.1)
                    self.assertIsNone(app.view)
                    self.assertTrue(dash.display)
                    await pilot.press("ctrl+c", "ctrl+c")
                bridge.finish(10)
            finally:
                S.UI = None
                bridge.log.close()


@unittest.skipIf(T is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class IdleScreen(unittest.IsolatedAsyncioTestCase):
    """Issue #685: a screen with Saguaro ready and no request does as little as it shows - the card's clock once a second
    (not the spinner's eight), the setup's events looked for less often, and a new reading of the dashboard's boxes
    drawn without laying the whole screen out again."""

    async def test_ready_and_quiet_slows_the_timers_and_lays_out_rarely(self):
        server = "import time\nprint('ready: http://127.0.0.1:9/v1')\ntime.sleep(60)"
        info = {"model": "glm-5.3-flash", "quant": "Maya-L", "context": "32768", "dashboard": "http://127.0.0.1:9/",
                "api": "http://127.0.0.1:9/v1", "log": None, "key": ""}
        with tempfile.TemporaryDirectory() as d:
            bridge = Bridge(Path(d) / "setup.log")
            S.UI = bridge
            app = T.SetupApp(bridge, lambda: S.UI.serve([sys.executable, "-c", server], dict(os.environ, PYTHONUNBUFFERED="1"),
                                                        info), "1.0", "./saguaro.sh", Path(d) / "setup.log")
            try:
                async with app.run_test(size=(120, 40)) as pilot:
                    t0 = time.time()
                    while app.state[T.SERVE] != "ready":
                        self.assertLess(time.time() - t0, 20, "the stand-in server did not get ready")
                        await pilot.pause(0.05)
                    self.assertFalse(app.animating())
                    # (the timers slow themselves only once they have been quiet a while - twenty drains without
                    # work: a second of them at the quick rate.  Wait for that, not for a fixed pause: on a loaded
                    # box every timer runs late, and a sleep that races it fails the check it means to prove)
                    t0 = time.time()
                    while app.tick_every != T.IDLE_TICK_S or app.drain_every != T.IDLE_DRAIN_S:
                        self.assertLess(time.time() - t0, 10, "the idle timers never slowed down")
                        await pilot.pause(0.05)
                    self.assertEqual(app.tick_every, T.IDLE_TICK_S)             # the clock: once a second
                    self.assertEqual(app.drain_every, T.IDLE_DRAIN_S)           # nothing comes in: four looks a second
                    # a model loading again moves the spinner: the timer is quick at once
                    app.serving["state"] = "Reloading the model"
                    self.assertTrue(app.animating())
                    app.set_tick(T.TICK_S)
                    self.assertEqual(app.tick_every, T.TICK_S)
                    app.serving["state"] = "ready"
                    # the dashboard's boxes: the same shape is only drawn, a new one (or every tenth reading) laid out
                    dash = app.query_one(T.Dashboard)
                    seen = []
                    real = T.Dashboard.put.__globals__["Static"].update
                    def spy(widget, content="", *, layout=True):
                        seen.append((widget.id, layout))
                        return real(widget, content, layout=layout)
                    with patch.object(T.Dashboard.put.__globals__["Static"], "update", spy):
                        dash.puts.clear()
                        dash.shapes.clear()
                        for _ in range(12):
                            dash.put("#dash-gpus", D.gpus(METRICS))
                        one = [lay for i, lay in seen if i == "dash-gpus"]
                        self.assertEqual(one[0], True)                          # the first: no shape known yet
                        self.assertEqual(one[1:9], [False] * 8)                 # the same shape: drawn only
                        self.assertEqual(one[9], True)                          # every tenth: laid out all the same
                        seen.clear()
                        dash.put("#dash-gpus", D.gpus(dict(METRICS, hardware=dict(METRICS["hardware"], gpus=[GPU]))))
                        self.assertEqual([lay for i, lay in seen], [True])      # fewer cards: a new shape
                    await pilot.press("ctrl+c", "ctrl+c")
                bridge.finish(10)
            finally:
                S.UI = None
                bridge.log.close()


@unittest.skipIf(T is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class Loading(unittest.TestCase):
    """The model's start in the loading box: the engine log's warm-up of each GPU's experts as one share (by GB; the
    GPUs not started yet count as the mean), from where the log stood when the start began."""

    def watch(self, lines, gpus=(3, 0, 1), vram=None):
        log = Path(tempfile.mkdtemp()) / "maya-maya-l.log"
        log.write_text("glm fast: CUDA0 warming the expert tiers 100% (25.0 of 25.0 GB, 50 s)\n")   # an earlier start's
        w = D.LoadWatch(str(log), list(gpus), vram)
        with open(log, "a", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))
        w.read()
        return w

    def test_the_share_across_the_gpus(self):
        self.assertEqual(self.watch([]).fraction(), 0.0)          # (the earlier start's 100% does not count)
        w = self.watch(["glm fast: CUDA0 warming the expert tiers 50% (10.0 of 20.0 GB, 9 s)"])
        self.assertAlmostEqual(w.fraction(), 10 / 60)              # 20 GB known; the other two: 20 each
        w = self.watch(["glm fast: CUDA0 tiers warm: 2016 experts (20.0 GB) in 50 s (0.50 GB/s)",
                        "glm fast: CUDA1 warming the expert tiers 50% (5.0 of 10.0 GB, 4 s)"])
        self.assertAlmostEqual(w.fraction(), 25 / 45)              # 20 + 5 of 20 + 10 + the mean, 15
        out = text(D.loading(w, 60))
        for want in ("25.0 of about 45 GB of experts warm", "Warming the experts on GPU 0 (part 2 of 3)", "GPU 3",
                     "✓ 20.0 GB", "5.0 of 10.0 GB", "waiting"):
            self.assertIn(want, out)
        w.reset()                                                   # (a reload: from 0% again)
        self.assertEqual(w.fraction(), 0.0)

    def test_a_gpu_not_started_yet_counts_by_its_vram(self):  # (Maya-L on the 3090 + 8x 16 GB: 148.3 GB, never 225)
        gpus, vram = [3, 0, 1, 2, 4, 5, 6, 7, 8], {3: 24.0, **{g: 16.0 for g in (0, 1, 2, 4, 5, 6, 7, 8)}}
        w = self.watch(["glm fast: CUDA0 tiers warm: 2016 experts (25.0 GB) in 50 s (0.50 GB/s)"], gpus, vram)
        total, known = w.total()
        self.assertAlmostEqual(total, 25 + 8 * 16 * 25 / 24)       # the 3090's 25 GB per its 24 GB, on each 16 GB
        self.assertFalse(known)
        self.assertIn("25.0 of about 158 GB of experts warm", text(D.loading(w, 60)))
        sizes = (25.0, 13.4, 13.4, 16.8, 13.4, 16.8, 13.4, 16.8, 19.3)
        w = self.watch([f"glm fast: CUDA{k} tiers warm: 1152 experts ({gb} GB) in 30 s (0.45 GB/s)"
                        for k, gb in enumerate(sizes)], gpus, vram)
        self.assertAlmostEqual(w.total()[0], 148.3)
        self.assertTrue(w.total()[1])
        self.assertIn("148.3 of 148.3 GB of experts warm", text(D.loading(w, 60)))   # (all known: no "about")

    def test_before_the_warm_up_after_it_and_without_a_log(self):
        self.assertIn("Reading the model's weights", text(D.loading(self.watch([]), 60)))
        w = self.watch([f"glm fast: CUDA{k} tiers warm: 1152 experts (13.4 GB) in 30 s (0.45 GB/s)" for k in range(3)])
        self.assertEqual(w.fraction(), 1.0)
        self.assertIn("almost ready", text(D.loading(w, 60)))
        blind = D.LoadWatch(None, [0])
        self.assertIsNone(blind.fraction())
        self.assertIn("so far", text(D.loading(blind, 60)))


@unittest.skipIf(T is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class Start(unittest.IsolatedAsyncioTestCase):
    """./saguaro.sh on an installed Saguaro: the real engine (server.py with its --config) on the screen - the dashboard and
    log, without the setup's steps or its log; --plain (or no terminal): in the terminal as before."""

    def setUp(self):
        # (a box that serves other work holds its cards: the start's card-hold check must not read the box's own
        # folder - an empty SAGUARO_HOLD_DIR, the way test_card_hold.py isolates it, keeps notes and refusals out)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        patcher = patch.dict(os.environ, {"SAGUARO_HOLD_DIR": d.name})
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_a_start_runs_the_engine_on_the_screen(self):
        got, served = {}, []
        cmd = [sys.executable, "serve/server.py", "--config", "maya-test.json"]
        ui = SimpleNamespace(serve=lambda c, env, info: served.append((c, info)) or 0)

        def run(body, version, log_path, me, steps=True):
            got.update(log=log_path, steps=steps)
            return body()
        with patch.object(maya, "setup_screen", return_value=True), patch("setup_tui.run", side_effect=run), \
                patch.object(maya, "server_command", return_value=(cmd, {}, {"dashboard": "http://127.0.0.1:9/"})), \
                patch.object(maya.S, "UI", ui), patch.object(maya, "run_server") as plain:
            self.assertEqual(maya.start(Path("maya-test.json"), SimpleNamespace(plain=False, yes=True)), 0)
        self.assertEqual(served[0][0], cmd)
        self.assertEqual(got, {"log": None, "steps": False})   # (the setup's log stays the setup's)
        plain.assert_not_called()

    def test_plain_starts_in_the_terminal(self):
        with patch.object(maya, "setup_screen", return_value=False), \
                patch.object(maya, "server_command", return_value=(["server"], {}, {})), \
                patch.object(maya, "run_server", return_value=0) as plain, patch("setup_tui.run") as screen:
            self.assertEqual(maya.start(Path("maya-test.json"), SimpleNamespace(plain=True, yes=False)), 0)
        plain.assert_called_once()
        screen.assert_not_called()
        self.assertFalse(maya.setup_screen(SimpleNamespace(plain=True, yes=False), asks=False))

    async def test_the_loading_box_until_ready_and_a_failure_on_the_log_page(self):
        # (each step of the stand-in waits for a flag file the test writes: no sleeps to race a loaded box)
        flags = Path(tempfile.mkdtemp())
        server = ("import os, sys, time\nw = lambda f: [time.sleep(0.02) for _ in iter(lambda: os.path.exists(f), True)]\n"
                  f"w({str(flags / 'ready')!r})\nprint('ready: http://127.0.0.1:9/v1')\n"
                  f"w({str(flags / 'end')!r})\nsys.exit(3)")
        info = {"model": "glm-5.3-flash", "dashboard": "http://127.0.0.1:9/", "api": "http://127.0.0.1:9/v1",
                "log": None, "key": "", "gpus": [0]}

        def body():
            rc = S.UI.serve([sys.executable, "-c", server], dict(os.environ, PYTHONUNBUFFERED="1"), info)
            S.fail(f"Saguaro stopped: its server ended with exit code {rc}", "the reason is in its output")
        bridge = Bridge(None)
        S.UI = bridge
        app = T.SetupApp(bridge, body, "1.0", "./saguaro.sh", None, steps=False)
        try:
            async with app.run_test(size=(120, 40)) as pilot:
                async def until(cond):
                    t0 = time.time()
                    while not cond():
                        self.assertLess(time.time() - t0, 20)
                        await pilot.pause(0.05)
                await until(lambda: app.serving is not None)
                await pilot.pause(1.1)
                self.assertTrue(app.query_one("#dash-load").display)       # loading: the box, not the numbers
                self.assertFalse(app.query_one("#dash-gpus").display)
                (flags / "ready").touch()
                await until(lambda: app.state[T.SERVE] == "ready")
                await pilot.pause(1.1)
                self.assertFalse(app.query_one("#dash-load").display)
                self.assertTrue(app.query_one("#dash-gpus").display)
                (flags / "end").touch()
                await until(lambda: app.pending is not None)               # the server ended: the failure ...
                self.assertEqual(app.view, T.LOG)                          # ... on the log's page, in sight
                self.assertTrue(app.query_one("#page").display)
                self.assertIn("Saguaro stopped", str(app.query_one("#ask").border_title))   # (not the setup)
                await pilot.press("enter")
            self.assertEqual(app.return_value[0], "fail")
        finally:
            (flags / "ready").touch()
            (flags / "end").touch()
            S.UI = None
            bridge.log.close()

    def test_a_failed_start_says_its_engine_s_last_line_and_not_setup_stopped(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "maya.log"
            log.write_text("saguaro generate: an earlier start's error\n")

            def serve(cmd, env, info):
                with open(log, "a") as f:
                    f.write("glm fast: CUDA8 tiers warm: 1440 experts (19.3 GB)\n"
                            "saguaro generate: pack: out of memory\n")
                return 1
            failed = []
            ui = SimpleNamespace(serve=serve, fail=lambda m, h: failed.append((m, h)), say=lambda m: True)
            with patch.object(maya, "server_command", return_value=([], {}, {"log": str(log)})), \
                    patch.object(S, "UI", ui), self.assertRaises(SystemExit):
                maya.serve_on_screen(Path("maya-test.json"), SimpleNamespace())
        self.assertIn("its engine's last line: saguaro generate: pack: out of memory", failed[0][1])
        self.assertNotIn("earlier", failed[0][1])
        app = SimpleNamespace(run=lambda: ("fail", failed[0]), serving={"state": "starting"}, served=[])
        out = io.StringIO()
        try:
            with patch.object(T, "SetupApp", return_value=app), patch("sys.stdout", out), self.assertRaises(SystemExit):
                T.run(lambda: None, "1.0", None, "./saguaro.sh", steps=False)
        finally:
            S.UI = None
        self.assertIn("pack: out of memory", out.getvalue())
        self.assertNotIn("Setup stopped", out.getvalue())          # (Saguaro's server stopped, not the setup)

    async def test_only_maya_s_tabs_and_starting_maya_before_it_runs(self):
        server = "import time\nprint('ready: http://127.0.0.1:9/v1')\ntime.sleep(30)"
        info = {"model": "glm-5.3-flash", "quant": "Maya-L", "context": "32768", "dashboard": "http://127.0.0.1:9/",
                "api": "http://127.0.0.1:9/v1", "log": None, "key": ""}

        seen = threading.Event()

        def body():
            seen.wait(30)                                       # (what runs before Saguaro: an engine update's compile)
            return S.UI.serve([sys.executable, "-c", server], dict(os.environ, PYTHONUNBUFFERED="1"), info)
        bridge = Bridge(None)
        S.UI = bridge
        app = T.SetupApp(bridge, body, "1.0", "./saguaro.sh", None, steps=False)
        try:
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause(0.2)
                try:
                    self.assertIn("Starting Saguaro", app.query_one("#card").plain)
                finally:
                    seen.set()
                t0 = time.time()
                while app.state[T.SERVE] != "ready":
                    self.assertLess(time.time() - t0, 20, "the stand-in server did not get ready")
                    await pilot.pause(0.05)
                app.draw_tabs()
                tabs = app.query_one("#tabs").content.plain
                self.assertIn("Dashboard", tabs)
                self.assertNotIn("This PC", tabs)
                self.assertTrue(app.query_one("#dash").display)
                await pilot.press("ctrl+c", "ctrl+c")
            bridge.finish(10)
        finally:
            S.UI = None
            bridge.log.close()


FIXTURE = Path(__file__).resolve().parents[1] / "serve" / "fixtures" / "metrics-mangonel.json"
GOLDEN = Path(__file__).resolve().parent / "goldens" / "dashboard-mangonel.txt"


@unittest.skipIf(D is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class Mangonel(unittest.TestCase):
    """The dashboard against the reference rig's real /metrics (the web Monitor's own fixture): the wording and
    figures the page shows, mirrored line for line."""

    @classmethod
    def setUpClass(cls):
        cls.m = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_the_numbers_card(self):                     # (m1)
        out = text(D.speed(self.m, 56))
        for want in (" 2 chats · peak  71.7 · all chats 106.8", "prefill   200 tok/s · last   200 · peak 1,578",
                     "Time/token", "16.3", "VRAM hit", "95.9%", "Drafts kept", "54%", "Requests", "743"):
            self.assertIn(want, out)

    def test_now_per_request_with_priority(self):        # (m2)
        out = text(D.now(self.m, 76))
        for want in ("Writing", "Reading", "Queued", "Thinking", "#11", "#10", "21.7", "27.9", "136/32.0k",
                     "0:11", "0:06", "Read ./PLAN-"):
            self.assertIn(want, out)

    def test_the_conversations_table(self):              # (m3)
        out = text(D.convs(self.m, 116))
        for want in ("STATE", "PRIORITY", "TURNS", "CTX", "CACHE GB", "OUT", "TOK/S", "TIME",
                     "Thinking  Normal   #11", "Idle", "338", "328k", "3.9 GB", "448 out", "2m", "30m", "47m",
                     "5 more idle"):
            self.assertIn(want, out)
        self.assertNotIn("#1 ", out)                     # (active rows first, and five rows at most)
        self.assertNotIn(" N  #", out)                   # (the badge letter in a word's place: not on this screen)

    def test_the_requests_table(self):                   # (m3: reused %, took m:ss, the totals strip)
        out = text(D.requests(self.m, 116))
        for want in ("N", "0:57", "99.2%", "1,497", "29.2", "95.9%", "Done", "OpenAI"):
            self.assertIn(want, out)
        foot = D.totals_strip(self.m).plain
        for want in ("Since", "Read 798k at 241 tok/s", "Reused 115M", "Written 441k at 51.0 tok/s",
                     "Loop guard 1 repeated tool call"):
            self.assertIn(want, foot)

    def test_context_and_experts(self):                  # (m4's GPU rows and m5's cards)
        ctx = text(D.ctx(self.m, 56))
        for want in ("1.62M / 8.39M tokens", "19.3%", "limit 8 × 1024K positions", "In VRAM", "Streamed in RAM",
                     "Parked in RAM", "9 chats", "Free"):
            self.assertIn(want, ctx)
        exp = text(D.tiers(self.m, 56))
        for want in ("VRAM", "16,677", "Pinned RAM", "7,899", "Promoted", "From RAM", "12.08", "From SSD"):
            self.assertIn(want, exp)
        gpus = text(D.gpus(self.m))
        for want in ("Tesla T4", "All", "62.9 /    64 GB", "233 /    280 W", "293 MB/s"):
            self.assertIn(want, gpus)

    def test_it_folds_to_80_columns(self):               # (fixed widths to the end: no wrapping rows)
        for width in (80, 95, 115):
            for box in (D.speed(self.m, (width - 1) // 2 - 4), D.now(self.m, (width - 1) // 2 - 4),
                        D.convs(self.m, width - 5), D.ctx(self.m, (width - 1) // 2 - 4)):
                lines = text(box, width).splitlines()
                self.assertTrue(lines and all(len(line) <= width for line in lines), (width, lines[:2]))


@unittest.skipIf(D is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class GraphModes(unittest.TestCase):
    """T1: the dashboard's graphs in the plain monitor's braille - graphs.braille() reused (two sample columns
    in one cell, so a graph holds twice the history at the same width), each cell coloured the way the block
    sparkline colours its sample, by the higher of the two samples it carries, the Throughput card's tok/s in
    the 2-row form (8 dot levels, the blocks' 8), b cycling braille / block, the default from the caps rule -
    and the two forms of one known series pinned as goldens, the Snapshot way."""

    SERIES = [2.0, 5.0, 1.0, 8.0, 3.0, 0.0, None, 6.5, 4.0, 4.0, 7.0, 2.0, 9.0, 0.0, 1.5, 5.0]
    GOLDEN = {"braille": Path(__file__).resolve().parent / "goldens" / "dashboard-graphs-braille.txt",
              "block": Path(__file__).resolve().parent / "goldens" / "dashboard-graphs-block.txt"}

    def setUp(self):
        self.was = D._graph_mode

    def tearDown(self):
        D._graph_mode = self.was

    @staticmethod
    def plain(renderable, width: int = 8) -> str:
        console = Console(file=io.StringIO(), width=width, record=True, color_system=None)
        console.print(renderable)
        return "\n".join(line.rstrip() for line in console.export_text().splitlines())

    def test_the_dots_come_from_graphs_braille(self):
        """Two samples a character: the braille spark is graphs.braille()'s own output - the whole 16-sample
        series inside 8 cells, where the block form holds 8 samples at that width."""
        from saguaro_top import graphs as G
        D.set_graph_mode("braille")
        self.assertEqual(D.spark(self.SERIES, 8).plain, G.braille(self.SERIES, 8, area=True))   # (filled: 9a3630eb9)
        self.assertEqual(len(D.spark(self.SERIES, 8).plain), 8)
        D.set_graph_mode("block")
        self.assertEqual(len(D.spark(self.SERIES, 8).plain), 8)               # (same width, half the history)
        D.set_graph_mode("braille")
        self.assertEqual(D.spark([], 8).plain, " " * 8)                       # (nothing to draw: blanks, both ways)

    def test_the_higher_of_the_two_samples_picks_the_colour(self):
        """As the block sparkline colours each sample (faint while it does not rise, the graph's colour once it
        does): a cell carries two samples, so its colour is the higher one's."""
        D.set_graph_mode("braille")
        t = D.spark([0.0, 3.0, 0.0, 0.0, None, 2.0, 0.0, None], 4, color="#ff0000")
        self.assertEqual([s.style for s in t.spans], ["#ff0000", D.FAINT, "#ff0000", D.FAINT])
        self.assertEqual([s.style for s in D.spark([1.0, 2.0], 1).spans], [D.ACCENT])   # (the web sparkline's accent)

    def test_the_tall_form_is_two_rows_of_eight_levels(self):
        from saguaro_top import graphs as G
        D.set_graph_mode("braille")
        self.assertEqual(D.spark(self.SERIES, 8, tall=True).plain.split("\n"), G.braille(self.SERIES, 8, 2, area=True))
        D.set_graph_mode("block")
        self.assertNotIn("\n", D.spark(self.SERIES, 8, tall=True).plain)      # (blocks keep their one row: their
        # (8 levels are already in it, and the boxes around them are built one line a row)

    def test_b_cycles_and_the_mode_must_be_known(self):
        D.set_graph_mode("braille")
        self.assertEqual(D.cycle_graph_mode(), "block")
        self.assertEqual(D.cycle_graph_mode(), "braille")
        with self.assertRaises(ValueError):
            D.set_graph_mode("dots")

    def test_the_default_is_the_blocks(self):
        """the dashboard draws its bars by default, UTF-8 or not (Ken 12-02); braille only when b asks for it."""
        D._graph_mode = None
        self.assertEqual(D.graph_mode(), "block")

    def test_the_throughput_takes_the_second_row_for_its_hero(self):
        """The card's tok/s graph grows one line in braille (the 2-row form); everything else the card holds -
        digits, sub lines, the prefill spark - is the line it was, and the card keeps folding to 80 columns."""
        D.set_graph_mode("block")
        blocky = text(D.speed(METRICS, 56)).splitlines()
        tier_block = text(D.tiers(METRICS, 56)).splitlines()
        hw_block = text(D.hardware(METRICS, 116)).splitlines()
        D.set_graph_mode("braille")
        brai = text(D.speed(METRICS, 56)).splitlines()
        self.assertEqual(len(brai), len(blocky) + 1)
        self.assertEqual([len(x) for x in brai[:4]], [len(x) for x in blocky[:4]])     # (the big digits: as they
        # were)
        self.assertTrue(any(any("\u2800" <= c <= "\u28ff" for c in line) for line in brai))
        # (where the layout has no room it stays one row: the Experts card's tier sparks and the System strip's
        #  tiles hold the same lines in both modes - a taller one there would retower the whole grid)
        self.assertEqual(len(text(D.tiers(METRICS, 56)).splitlines()), len(tier_block))
        self.assertEqual(len(text(D.hardware(METRICS, 116)).splitlines()), len(hw_block))

    def test_the_two_forms_are_pinned(self):
        """Goldens of the known series (tools/saguaro_top/goldens style): pin with
        SAGUARO_SNAPSHOT=1 python tools/test_setup_dash.py, compare otherwise."""
        for mode in ("braille", "block"):
            D.set_graph_mode(mode)
            out = [f"== spark one row ({mode}) ==", self.plain(D.spark(self.SERIES, 8))]
            if mode == "braille":
                out += ["== spark two rows (braille) ==", self.plain(D.spark(self.SERIES, 8, tall=True))]
            out = "\n".join(out) + "\n"
            path = self.GOLDEN[mode]
            if os.environ.get("SAGUARO_SNAPSHOT"):
                path.parent.mkdir(exist_ok=True)
                path.write_text(out, encoding="utf-8")
                continue
            self.assertTrue(path.exists(), f"no golden pinned: run with SAGUARO_SNAPSHOT=1 to write {path}")
            self.assertEqual(out.splitlines(), path.read_text(encoding="utf-8").splitlines())


@unittest.skipIf(D is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class Snapshot(unittest.TestCase):
    """A snapshot of the rendered text of the whole screen's worth of boxes against the fixture: pin it with
    SAGUARO_SNAPSHOT=1 tools/... python tools/test_setup_dash.py, compare otherwise.  The graphs are pinned in
    their block form (T1's braille goldens have a class of their own below), so the snapshot does not turn on
    whatever locale the test process runs under."""

    @classmethod
    def setUpClass(cls):
        cls.m = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def setUp(self):
        self.was = D._graph_mode
        D.set_graph_mode("block")

    def tearDown(self):
        D._graph_mode = self.was

    def plain_all(self, width: int = 96) -> str:
        secs = (("throughput", D.speed(self.m, width // 2)), ("now", D.now(self.m, width // 2)),
                ("conversations", D.convs(self.m, width - 4)), ("context", D.ctx(self.m, width // 2)),
                ("experts", D.tiers(self.m, width // 2)), ("gpus", D.gpus(self.m, width)))   # (96: the full set fits)
        return "".join(f"== {name} ==\n{text(box, width)}" for name, box in secs)

    def test_the_rendered_text_is_the_pinned_one(self):
        out = self.plain_all()
        if os.environ.get("SAGUARO_SNAPSHOT"):
            GOLDEN.parent.mkdir(exist_ok=True)
            GOLDEN.write_text(out, encoding="utf-8")
            return
        if not GOLDEN.exists():
            self.fail(f"no snapshot pinned: run with SAGUARO_SNAPSHOT=1 once to write {GOLDEN}")
        self.assertEqual(out.splitlines(), GOLDEN.read_text(encoding="utf-8").splitlines())


@unittest.skipIf(T is None, "Textual is not installed (./saguaro.sh --setup installs it)")
class Attach(unittest.IsolatedAsyncioTestCase):
    """`./saguaro.sh monitor` as the dashboard attached to a running server (S10): it polls GET /metrics once a
    second, shows the numbers when the server answers and the loading box while it does not, and q quits."""

    def server(self, gate=None):
        """the fake server; with `gate` (a threading.Event) it answers nothing until the test sets it - the state
        before the first reading is then seen however slowly the app starts (no race on a loaded box)"""
        import http.server
        import threading

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if gate is not None:
                    gate.wait(30)
                body = FIXTURE.read_bytes() if self.path == "/metrics" else b'{"status": "ready"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd

    async def test_the_dashboard_attaches_and_q_quits(self):
        import threading
        gate = threading.Event()
        httpd = self.server(gate)
        app = D.MonitorApp(f"http://127.0.0.1:{httpd.server_port}", "K", 0.2)
        try:
            async with app.run_test(size=(120, 40)) as pilot:
                self.assertEqual(app.serving["state"], "Loading the model")   # (until the first reading)
                gate.set()
                t0 = time.time()
                while app.query_one(D.Dashboard).drawn is None:
                    self.assertLess(time.time() - t0, 20, "the dashboard never got a reading")
                    await pilot.pause(0.1)
                await pilot.pause(0.4)
                self.assertEqual(app.serving["state"], "ready")
                self.assertFalse(app.query_one("#dash-load").display)
                self.assertTrue(app.query_one("#dash-gpus").display)
                self.assertIn("Tesla T4", text(app.query_one("#dash-gpus").content))
                self.assertIn("http://127.0.0.1:", app.query_one("#dash-card").plain)   # (the URL stays on it)
                # (the card names the model as the web Monitor's header does - model_name_pretty, the quant as the
                # server named it, and the context in the web's words: 1M, not 1024K)
                self.assertIn("Model: Qwen3.8 Flash Next · UD-Q4_K_XL · 1M context",
                              app.query_one("#dash-card").plain)
                # T1: b cycles the graphs braille / block (the plain monitor's g) - the boxes draw again at once
                was = D._graph_mode
                try:
                    D.set_graph_mode("braille")
                    await pilot.pause(1.3)                       # (the next second's draw takes the new form)
                    dots = lambda s: any("\u2800" <= c <= "\u28ff" for c in s)   # noqa: E731
                    self.assertTrue(dots(text(app.query_one("#dash-speed").content)))   # (the dots show)
                    await pilot.press("b")
                    await pilot.pause(0.3)
                    self.assertEqual(D.graph_mode(), "block")
                    out = text(app.query_one("#dash-speed").content)
                    self.assertFalse(dots(out), out)
                    self.assertTrue(any(c in D.BLOCKS for c in out), out)         # (the blocks, redrawn at once)
                    await pilot.press("b")
                    self.assertEqual(D.graph_mode(), "braille")
                finally:
                    D._graph_mode = was
                await pilot.press("q")
        finally:
            gate.set()
            httpd.shutdown()

    async def test_a_server_still_loading_shows_the_loading_box(self):
        app = D.MonitorApp("http://127.0.0.1:1", "", 0.2)     # (a closed port: nothing answers)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause(1.3)                                      # (the screen draws once a second)
            self.assertTrue(app.query_one("#dash-load").display)
            self.assertFalse(app.query_one("#dash-row").display)
            self.assertIn("aiting for the server", text(app.query_one("#dash-load").content))
            await pilot.press("q")


if __name__ == "__main__":
    unittest.main()
