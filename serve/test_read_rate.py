"""serve/test_read_rate.py - the engine-total prompt READ rate (the Monitor's live Prefill), its peak, and the
totals' wall-time denominators.  The bug: live.prefill_tok_s_mean was ONE request's engine-reported mean, picked by
whichever request last wrote the field - under several chats it was another chat's number or 0, and mixed with
decode time; the totals divided read tokens by the SUMMED prompt_ms of overlapping requests, which is not wall time.

    cd serve && python -m unittest -q test_read_rate
"""
from __future__ import annotations

import io
import itertools
import json
import queue
import sys
import threading
import time
import unittest
import unittest.mock
import urllib.request
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, RATE_WINDOW_S,  # noqa: E402
                          RequestStat, Service, StrataEngine, _qfn_engine_class, serve)
from tools import engine_lines  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096


def make_svc():
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "x", max_context=CTX), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))


def reader(stat):
    stat.started = 1.0
    stat.at_engine = True
    return stat


class ReadWindowSums(unittest.TestCase):
    """_prefill_tok_s(): the engine-total READ rate - PLAN-f8's per-second sample of the tokens actually
    finished (every chat's read steps add into the one count) - and 0.0 while nothing reads."""

    def setUp(self):
        self.svc = make_svc()
        self.t = [1000.0]
        self.clock = unittest.mock.patch("serve.server.time.time", lambda: self.t[0])
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def start_marker(self, *stats):
        # what the engine's start hook does: the read's interval (and the window's count) starts where the engine
        # took it - a wait before that is no read time
        for st in stats:
            self.svc._read_start(st)

    def test_two_overlapping_reads_sum(self):
        # what the two chats really read adds up in the one window: 600 tokens by one and 400 by the other over
        # the same 2 s read as one engine at 500 - neither chat's own figures alone say so
        svc = self.svc
        a, b = reader(RequestStat()), reader(RequestStat())
        svc.running.update({a, b})
        svc.status.update(busy=True)
        self.start_marker(a, b)
        svc._note_read(a, 600)
        svc._note_read(b, 400)
        self.t[0] += 2.0
        self.assertEqual(svc._prefill_tok_s(), 500.0)
        live = svc.metrics()["live"]
        self.assertEqual((live["state"], live["reading_n"], live["prefill_tok_s"]), ("reading", 2, 500.0))

    def test_reads_sum_without_any_engine_rate(self):
        # QFN's slot admits (BRP lines) carry no usable rate and none is asked for: the live figure is the
        # window's own count over the time it took - 400 read by one and 400 by the other in the same second
        # read as one engine at 800
        svc = self.svc
        a, b = reader(RequestStat()), reader(RequestStat())
        svc.running.update({a, b})
        svc.status.update(busy=True)
        self.start_marker(a, b)
        svc._note_read(a, 400)
        svc._note_read(b, 400)
        self.t[0] += 1.0
        self.assertEqual(svc._prefill_tok_s(), 800.0)
        self.assertTrue(a.read_shared and b.read_shared)  # both read beside the other: their rows get the shared label

    def test_zero_while_nothing_reads(self):
        svc = self.svc
        a = reader(RequestStat())
        svc.running.add(a)
        svc.status.update(busy=True)
        svc._note_read(a, 500)
        self.t[0] += 1.0
        svc._note_read(a, 900)                            # 400 read in the last second: a live rate exists
        self.assertGreater(svc._prefill_tok_s(), 0.0)
        a.first_token = self.t[0]                         # the answer started: no one reads now - the sample
        self.assertGreater(svc._prefill_tok_s(), 0.0)     #  of the second the read ran in stands for its second
        self.t[0] += 1.0                                  # (f8: a read shorter than a second must still show)
        self.assertEqual(svc._prefill_tok_s(), 0.0)       # a second with nothing read: 0
        svc.status["busy"] = False                        # and the whole server idle
        self.assertEqual(svc._prefill_tok_s(), 0.0)

    def test_a_new_read_of_the_same_request_recounts(self):
        svc = self.svc
        a = reader(RequestStat())
        svc.running.add(a)
        svc.status.update(busy=True)
        svc._note_read(a, 800)
        self.t[0] += 1.0
        svc._note_read(a, 200)                    # below the last position: the engine reads the prompt again
        self.assertEqual(a.read_pos, 200)         # (a retry, a fair slice's next leg: counted from there)
        self.assertEqual(svc._read_counted(a), 1000)  # (the old read closed with its 800, the retry adds its 200)

    def test_a_read_stalled_past_the_window_gives_no_rate(self):
        # a read that pauses (for another chat, slow media) and lands no token afterwards: the per-second
        # grid samples the silent second as 0 - no rate, and the empty grid must not raise (its every-second
        # poll is /metrics itself)
        svc = self.svc
        a = reader(RequestStat())
        svc.running.add(a)
        svc.status.update(busy=True)
        self.start_marker(a)
        svc._note_read(a, 500)
        self.t[0] += 1.0
        self.assertGreater(svc._prefill_tok_s(), 0.0)      # the 500 tokens booked, sampled as they finished
        for _ in range(int(RATE_WINDOW_S) + 1):            # then the read stalls: each second samples 0
            self.t[0] += 1.0
            self.assertEqual(svc._prefill_tok_s(), 0.0)
        self.assertEqual(svc.metrics()["live"]["prefill_tok_s"], 0.0)


class PeakPrefill(unittest.TestCase):
    """totals.peak_prefill - PLAN-f8: the highest per-second READ sample seen, ungated (no minimum window, no
    minimum tokens - with correct per-second data the peak comes out right on its own); one read's own sample
    lands on peak_prefill, the summed engine-total sample on peak_prefill_engine, never the reverse."""

    def test_kept_and_smaller_rates_do_not_replace_it(self):
        svc = make_svc()
        svc._note_peak_read(800.0, 8000, 100.0)                  # a per-second sample of 800 tok/s: recorded
        first = svc.totals["peak_prefill"]
        self.assertEqual(first, {"tok_s": 800.0, "tokens": 8000, "time": 100.0})
        svc._note_peak_read(500.0, 10000, 300.0)                 # a slower sample: the peak stands
        self.assertEqual(svc.totals["peak_prefill"], first)
        svc._note_peak_read(1200.0, 12000, 400.0)                # a faster one beats it - no minimum gate
        self.assertEqual(svc.totals["peak_prefill"]["tok_s"], 1200.0)
        svc._note_peak_read(900.0, 9000, 500.0, engine=True)     # the engine total is a separate, labelled figure
        self.assertEqual(svc.totals["peak_prefill"]["tok_s"], 1200.0)
        self.assertEqual(svc.totals["peak_prefill_engine"]["tok_s"], 900.0)

    def test_live_samples_record_the_engine_peak(self):
        # the live peak is the highest per-second sample of the engine total - a stalled read's seconds sample
        # 0 and never touch it; the summed figure is an ENGINE TOTAL (peak_prefill_engine), one read's own
        # sample its peak (peak_prefill)
        svc = make_svc()
        svc.status.update(busy=True)
        t = [1000.0]
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            a = reader(RequestStat())
            svc.running.add(a)
            svc._read_start(a)                        # (the read's interval starts where the engine took it)
            svc._note_read(a, 100)
            t[0] += 1.0
            self.assertAlmostEqual(svc._prefill_tok_s(), 100.0)   # the first second's sample
            self.assertAlmostEqual(svc.totals["peak_prefill_engine"]["tok_s"], 100.0)
            self.assertAlmostEqual(svc.totals["peak_prefill"]["tok_s"], 100.0)   # the read's own sample
            svc._note_read(a, 500)                    # the read speeds up: 400 more in the next second
            t[0] += 1.0
            self.assertAlmostEqual(svc._prefill_tok_s(), 400.0)
            peak = svc.totals["peak_prefill_engine"]
            self.assertEqual((peak["tok_s"], peak["tokens"]), (400.0, 400))
            self.assertEqual(svc.totals["peak_prefill"]["tokens"], 400)
            t[0] += 6.0                               # nothing read since: the grid samples 0
            self.assertEqual(svc._prefill_tok_s(), 0.0)
            self.assertEqual(svc.totals["peak_prefill_engine"]["tok_s"], 400.0)   # the peak keeps it

    def test_a_finished_read_records_it(self):
        # the done path records the rate the row shows: a read's own per-second samples go through
        # _note_peak_read - the highest one is the peak, no minimum gate (PLAN-f8)
        svc = make_svc()
        svc._note_peak_read(400.0, 400, 100.0)
        self.assertEqual(svc.totals["peak_prefill"]["tok_s"], 400.0)   # even a small second counts
        svc._note_peak_read(2000.0, 1000, 100.5)
        self.assertEqual(svc.totals["peak_prefill"]["tok_s"], 2000.0)  # a faster sample beats it
        svc._note_peak_read(900.0, 900, 101.0)
        self.assertEqual(svc.totals["peak_prefill"]["tok_s"], 2000.0)  # a slower one doesn't replace it


class WallTimeTotals(unittest.TestCase):
    """totals read_s / decode_s: the wall seconds with at least one prompt reading / one answer writing -
    two chats overlapping add the same second ONCE, not twice (summed prompt_ms/decode_ms did)."""

    def test_overlap_counts_wall_time_once(self):
        svc = make_svc()
        a, b = reader(RequestStat()), reader(RequestStat())
        svc.running.update({a, b})
        svc.status.update(busy=True)
        svc._wall_tick()                          # two chats read: one shared reading second runs
        time.sleep(0.06)
        read_s = svc.metrics()["totals"]["read_s"]
        self.assertGreater(read_s, 0.0)
        self.assertLess(read_s, 0.4)              # wall time, not 2 x it (no sleeps in the copy path)
        a.first_token = b.first_token = time.time()
        svc._wall_tick()                          # both answered: the read clock closes, the write clock opens
        closed = svc.metrics()["totals"]["read_s"]
        time.sleep(0.03)
        m = svc.metrics()["totals"]
        self.assertLessEqual(m["read_s"], closed + 1e-6)     # nothing reads anymore
        self.assertGreater(m["decode_s"], 0.0)
        for r in (a, b):
            r.at_engine = False                   # both gave the engine back: both clocks close
            svc._wall_tick()
        self.assertLess(svc.metrics()["totals"]["decode_s"], 0.4)

    def test_engine_ms_stay_as_they_were(self):
        # the totals keep summing the engines' own prompt_ms/decode_ms (Prometheus' llamacpp: counters keep that
        # meaning); the wall clocks are separate fields the Monitor's totals line divides by
        svc = make_svc()
        self.assertEqual((svc.totals["prompt_ms"], svc.totals["decode_ms"]), (0.0, 0.0))
        self.assertNotIn("read_s", svc.totals)    # until a metrics() call adds the computed one
        t = svc.metrics()["totals"]
        self.assertIn("read_s", t)
        self.assertIn("decode_s", t)


class StrataEngineReadHook(unittest.TestCase):
    """The maya line driver counts its PP lines into the service: the hook installed by run() sees each step with
    the reused prefix taken out, and the engine's own mean beside it."""

    def engine(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.proc = SimpleNamespace(stdin=io.StringIO())
        eng.lines = queue.Queue()
        eng.can_stop = False
        eng.max_context = 262144
        eng._tls = threading.local()
        return eng

    def run_lines(self, eng, lines):
        for ln in lines:
            eng.lines.put(ln)
        gen = eng.generate([1], 1, {}, threading.Event())
        out = []
        try:
            while True:
                out.append(next(gen))
        except StopIteration:
            pass
        return out

    def test_pp_steps_exclude_the_reused_prefix(self):
        eng = self.engine()
        got = []
        eng._tls.on_read = lambda n, ts=None: got.append((n, ts))
        #            PP <read> <total> <ms> <mean> <reuse>: 3000 of 8000, 2000 the cache held -> 1000 read
        self.run_lines(eng, ["PP 3000 8000 1000.0 600.0 2000", "PP 5000 8000 2000.0 700.0 2000",
                             "DONE 1 8000 100 10 stop 0 0 2000"])
        self.assertEqual(got, [(1000, 600.0), (3000, 700.0)])

    def test_a_service_counts_the_steps_end_to_end(self):
        # the full path of one real read: PP lines -> the hook run() installs -> the window -> the live figure:
        # the tokens really read, over the span the window spans
        svc = make_svc()
        eng = self.engine()
        svc.engine = eng
        t = [1000.0]
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            stat = reader(RequestStat())
            svc.running.add(stat)
            svc.status.update(busy=True)
            eng._tls.on_read = lambda n, ts=None: svc._note_read(stat, n, ts)   # (no start hook: the first PP
            # step opens the read's interval - the per-second grid samples this read's bookings as they land)
            self.run_lines(eng, ["PP 4000 6000 2000.0 2000.0 2000", "PP 6000 6000 2500.0 2400.0 2000",
                                 "DONE 1 6000 100 10 stop 0 0 2000"])
            self.assertEqual(stat.read_pos, 4000)            # 6000 read, 2000 reused
            self.assertIsNotNone(stat.read_t0)
            t[0] += 2.0
            self.assertEqual(svc._prefill_tok_s(), 4000 / 2.0)   # 4000 really read over the 2 s span
            # PLAN-f8: the peak is the highest per-second sample - no minimum window, no minimum tokens:
            # this read's own sample (2000 tok/s) is already the peak, and the engine total's sample lands
            # on peak_prefill_engine alongside it (this old line format carries no per-read clock)
            self.assertEqual(svc.totals["peak_prefill"]["tok_s"], 2000.0)
            self.assertEqual(svc.totals["peak_prefill_engine"]["tok_s"], 2000.0)
            t[0] += 2.5                                           # steps keep landing as the read goes on
            eng._tls.on_read(5000, 2200.0)                        # (a mid-progress step at 1004.5)
            t[0] += 1.5                                           # 1000 more booked, the quiet gap re-anchored
            self.assertAlmostEqual(svc._prefill_tok_s(), 1000 / 1.5)   # (1000 over the 1.5 s since the step -
            #  the 2.5 s of nothing before it dilute nothing)
            self.assertEqual(svc.totals["peak_prefill"]["tok_s"], 2000.0)   # the slower sample doesn't replace it
            self.assertEqual(svc.totals["peak_prefill_engine"]["tok_s"], 2000.0)


    def test_multi_pp_line_counts_too(self):
        # the batch driver's PP line carries the rid: `PP <rid> <read> <total> <ms> <mean> <reuse>` - same count
        eng = self.engine()
        eng.multi = 2
        eng._rids = itertools.count(1)
        eng._routes, eng._routes_lock, eng._sent = {}, threading.Lock(), {}
        got = []
        eng._tls.on_read = lambda n, ts=None: got.append((n, ts))
        gen = eng._generate_multi(list(range(5)), 1, {}, threading.Event())

        def feed():
            q = None
            while q is None:
                with eng._routes_lock:
                    q = eng._routes.get(1)
                time.sleep(0.005)
            q.put("PP 1 3000 8000 1000.0 600.0 2000")
            q.put("PP 1 5000 8000 2000.0 700.0 2000")
            q.put("DONE 1 2 8000 3.0 2.0 length 0 0 2000")

        th = threading.Thread(target=feed, daemon=True)
        th.start()
        list(gen)
        self.assertEqual(got, [(1000, 600.0), (3000, 700.0)])


class QfnAdmissionReads(unittest.TestCase):
    """The real agents case (live log 11-19): almost every read is a QFN batch ADMISSION read beside the decoding
    slots - `slot 7 admitted beside the decoding slots: 196374 prompt tokens (195936 reused) read in 9897 ms` - and
    the Monitor showed no Prefill figure for it.  The adapter's slot-queue view counts the BRP steps' position
    DELTAS since the read's first one (real reads - their reported rates are never used), and the BRA line's
    figures make the exact count (prompt - reused, the total topping up what the steps counted); that stands for
    the 2..431 token "one fast chunk" follow-up reads too."""

    def engine(self, svc=None, stat=None, slot=7):
        cls = _qfn_engine_class()
        eng = cls.__new__(cls)
        eng._tls = threading.local()
        eng.slot_q = {slot: queue.Queue()}
        got = []
        if svc is not None:
            eng._tls.on_read = lambda n, ts=None, ex=False, pv=False, rms=None: svc._note_read(stat, n, ts, ex, pv, rms)
        else:
            eng._tls.on_read = lambda n, ts=None, ex=False, pv=False, rms=None: got.append((n, ts, ex, pv, rms))
        return eng, got

    @staticmethod
    def drain(eng, live=None, slot=7):
        it = eng._admission_wait(slot, threading.Event(), live if live is not None else
                                 {"state": "reading", "prompt_read": 0})
        res = None
        try:
            while True:
                next(it)
        except StopIteration as e:
            res = e.value
        return res

    def reading(self, svc, stat):
        svc.status.update(busy=True)
        svc.running.add(stat)
        return stat

    @staticmethod
    def start_marker(svc, stat, t):
        svc._read_start(stat)                         # (the engine's own start hook: its read time, and the
                                                      #  window's count for it, start there)

    def test_big_reuse_admission_counts_exactly_the_new_tokens(self):
        # the steps count positions since the read's first one (0, then 200) and the BRA line tops the count up
        # to prompt - reused, exactly; the window's figure is that count over its real span, not a reported rate
        svc = make_svc()
        t = [1000.0]
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            stat = self.reading(svc, reader(RequestStat()))
            self.start_marker(svc, stat, t)
            eng, got = self.engine(svc, stat)
            for ln in ("BRP 7 100 438 2000.0 44.2", "BRP 7 300 438 6000.0 44.2",
                       "BRA 7 1 prompt=196374 reused=195936 read_ms=9897 wait_ms=75"):
                eng.slot_q[7].put(ln)
            res = self.drain(eng)
            self.assertTrue(res["start"])
            self.assertEqual(stat.read_pos, 438)              # prompt - reused, exactly
            self.assertEqual(svc._read_counted(stat), 438)    # the engine-total window saw the same
            t[0] += 2.0
            # the live figure is the tokens that landed over the engine's own time for them (the lines' own 44.2),
            # and that sample is the peak (no minimum gate any more)
            self.assertAlmostEqual(svc._prefill_tok_s(), 438 / 9.897, places=3)
            self.assertAlmostEqual(svc.totals["peak_prefill"]["tok_s"], 44.3)

    def test_provisional_steps_never_count_as_reads_they_may_be_positions(self):
        # a BRP line is the read's start (its position may count from the prompt's start): a delta of 0 leaves
        # nothing in the sum until the steps move, and its reported rate is never used
        svc = make_svc()
        stat = self.reading(svc, reader(RequestStat()))
        eng, got = self.engine(svc, stat)
        eng.slot_q[7].put("BRP 7 96000 196374 5000.0 8000.0")       # the read's start: counts nothing
        self.assertEqual(svc._read_counted(stat), 0)                # nothing counted yet
        eng.slot_q[7].put("BRA 7 1 prompt=196374 reused=195936 read_ms=9897 wait_ms=75")
        self.drain(eng)
        self.assertEqual((stat.read_pos, svc._read_counted(stat)), (438, 438))
        self.assertIsNone(svc.totals["peak_prefill"])               # the 8000 tok/s on the line made no peak either

    def test_one_fast_chunk_2_to_431_tokens(self):
        # a follow-up read that finishes before its first BRP line: the BRA figures alone say it - and they must show
        svc = make_svc()
        t = [1000.0]
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            stat = self.reading(svc, reader(RequestStat()))
            self.start_marker(svc, stat, t)
            eng, got = self.engine(svc, stat)
            eng.slot_q[7].put("BRA 7 1 prompt=1220 reused=789 read_ms=33 wait_ms=5")
            self.drain(eng)
            self.assertEqual((stat.read_pos, svc._read_counted(stat)), (431, 431))
            t[0] += 1.0
            # PLAN-f8: the per-second sample of the tokens that landed - 431 over the second since the BRA
            # (the read's own 33 ms ride in the engine pair for the DONE row's figure, not in the live sample)
            self.assertAlmostEqual(svc._prefill_tok_s(), 431.0, places=0)
            self.assertAlmostEqual(svc.totals["peak_prefill"]["tok_s"], 431.0)

    def test_legs_of_one_request_add_up(self):
        # after a fair slice the same request is admitted again (the held prefix reused): the legs' reads add up
        svc = make_svc()
        stat = self.reading(svc, reader(RequestStat()))
        eng, got = self.engine(svc, stat)
        eng.slot_q[7].put("BRA 7 1 prompt=5000 reused=0 read_ms=100 wait_ms=0")
        self.drain(eng)
        eng.slot_q[7].put("BRA 7 1 prompt=5020 reused=5000 read_ms=40 wait_ms=0")
        self.drain(eng)
        self.assertEqual((stat.read_pos, svc._read_counted(stat)), (5020, 5020))
        # f8: a BRA's figure over its 0.1 s leg is never a peak by itself - the peaks are the per-second
        # samples' (none taken here: nothing polled)
        self.assertIsNone(svc.totals["peak_prefill"])
        self.assertIsNone(svc.totals["peak_prefill_engine"])

    def test_lines_and_return_value_pass_through(self):
        eng, got = self.engine()
        for ln in ("BRP 7 400 5000 700.0 900.0", "BRP 7 1200 5000 1400.0 900.0",
                   "BRA 7 1 prompt=5000 reused=2000 read_ms=1400 wait_ms=5"):
            eng.slot_q[7].put(ln)
        live = {"state": "reading", "prompt_read": 0, "prompt_tokens": 5000}
        res = self.drain(eng, live)
        self.assertEqual(got, [(0, None, False, False, None), (800, None, False, False, None),   # position deltas
                               (3000, 3000 / 1.4, True, False, 1400.0)])                         # since the first
        #  BRP; the BRA total, its own read_ms riding along (old-format lines: the fallback paths)
        self.assertTrue(res["start"])
        self.assertEqual(res["figures"]["prompt_read"], 3000)       # the driver's own figures, untouched
        self.assertEqual(live["prompt_read"], 1200)                 # written through by the driver itself
        self.assertIs(type(eng.slot_q[7]), queue.Queue)             # the queue restored after the wait

    def test_a_refused_admission_counts_nothing(self):
        # the read's first BRP is its start (a delta of 0 counts nothing) and the refusal line (BRA ... 0)
        # brings no total: the engine-total window stays empty
        svc = make_svc()
        stat = self.reading(svc, reader(RequestStat()))
        eng, got = self.engine()
        eng._tls.on_read = lambda n, ts=None, ex=False, pv=False: (got.append(n), svc._note_read(stat, n, ts, ex, pv))
        eng.slot_q[7].put("BRP 7 200 5000 400.0 500.0")
        eng.slot_q[7].put("BRA 7 0 no-room")
        res = self.drain(eng)
        self.assertFalse(res["start"])
        self.assertEqual(got, [0])                                  # only the start: never a count
        self.assertEqual((stat.read_pos, svc._read_counted(stat)), (0, 0))   # a refused admission counts nothing

    def test_no_hook_passes_through(self):
        cls = _qfn_engine_class()
        eng = cls.__new__(cls)
        eng._tls = threading.local()
        q0 = queue.Queue()
        eng.slot_q = {0: q0}
        q0.put("BRA 0 0 no-room")
        res = self.drain(eng, slot=0)
        self.assertFalse(res["start"])
        self.assertIs(eng.slot_q[0], q0)


class ReadsSpreadOverTheirTime(unittest.TestCase):
    """Live 08:58:34 (11-20): three QFN admissions ended within 1 s - 10624 new tokens in 26.9 s, 10608 in 27.1 s,
    524 in 21.5 s: about 810 tok/s of real reading together.  BRP progress was sparse, so most tokens arrived in
    the BRA top-ups at the END, and the 5 s window read them all in one second: 11518 tokens -> peak 1536.7, twice
    too high.  PLAN-f8: the per-second grid samples each read's bookings over the span they actually cover - the
    summed figure is the engine total's own sample, each read's its own."""

    def test_three_reads_ending_in_one_second_read_at_their_true_speed(self):
        svc = make_svc()
        t = [1000.0]
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            stats = []
            for t0, t_end, n_read in ((0.0, 26.9, 10624), (0.2, 27.1, 10608), (5.6, 21.5, 524)):
                st = reader(RequestStat())
                svc.running.add(st)
                t[0] = 1000.0 + t0
                svc._read_start(st)                       # (the engine took it: the read's interval opens)
                t[0] = 1000.0 + t0 + 1.0                  # (a sparse BRP step mid-read...)
                svc._note_read(st, 400)
                t[0] = 1000.0 + t_end                     # (...and the BRA top-up at the real end - all three of
                svc._note_read(st, n_read, None, True)    #  those land within 0.2 s of each other)
                stats.append(st)
            svc.status.update(busy=True)
            t[0] = 1027.4                                 # (the grid samples 0.3 s after the last top-up)
            rate = svc._prefill_tok_s()
            self.assertGreater(rate, 500.0)               # (their true shared ~810...)
            self.assertLess(rate, 1100.0)                 # (...never the 11518 -> 1536.7 of before)
            # PLAN-f8: the summed figure is the engine TOTAL's sample over the span it covers (21,756 tokens
            # over the 26.4 s since the first step landed) - it lands on peak_prefill_engine, labelled, and
            # never poses as one read's peak; each read's own sample (~402 tok/s over its own ~26 s span) is
            # peak_prefill - both far under the 11,518 -> 1536.7 of the old window
            epeak = svc.totals["peak_prefill_engine"]
            self.assertIsNotNone(epeak)
            self.assertLess(epeak["tok_s"], 1536.0)
            self.assertGreater(epeak["tok_s"], 500.0)
            self.assertLess(svc.totals["peak_prefill"]["tok_s"], 500.0)
            self.assertEqual(svc._read_counted(stats[0]), 10624)   # (the exact counts stand, per read)


class PrometheusPeak(unittest.TestCase):
    def test_peak_prefill_gauge(self):
        svc = make_svc()
        # P124v: a peak needs the minimum window too (1000 tok/s over >= 5 s: 5000 tokens read)
        svc._note_peak_read(900.0, 5000, 100.0)
        prom = svc.prometheus()
        self.assertIn("maya:prefill_peak_tokens_seconds 900.0", prom)

    def test_the_engine_total_peaks_are_their_own_labelled_gauges(self):
        # the summed-over-chats figures (Ken: mangonel's 94.7 "peak decode" was two answers of ~64 added up)
        # are kept on their own, separately labelled gauges - never on the per-answer ones
        svc = make_svc()
        svc._note_peak(128.7, 2600, 100.0, engine=True)          # two chats writing at ~64 tok/s each
        svc._note_peak_read(6300.0, 31500, 100.0, span=5.0, engine=True)   # three reads at ~2100 together
        prom = svc.prometheus()
        self.assertIn("maya:decode_engine_peak_tokens_seconds 128.7", prom)
        self.assertIn("maya:prefill_engine_peak_tokens_seconds 6300.0", prom)
        self.assertEqual((svc.totals["peak_decode"] or {}).get("tok_s"), None)
        self.assertEqual((svc.totals["peak_prefill"] or {}).get("tok_s"), None)


class ReadEmittingEngine(MockEngine):
    """A mock engine that reports prompt-read steps the way the maya line's PP lines do: through the on_read hook
    run() installs on the engine's thread-local, in pieces, with the engine's mean beside them (None: this mock
    reports no rate of its own, so the server times the intervals itself)."""

    def __init__(self, tok, script, step=64, **kw):
        super().__init__(tok, script, **kw)
        self._tls = threading.local()
        self.step = step

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        cb = getattr(self._tls, "on_read", None)
        if cb:
            done = 0
            while done < len(ids):
                done = min(len(ids), done + self.step)
                cb(done, None)
                time.sleep(0.02)                      # (the reading takes wall time, like a chunk does)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class ThroughRun(unittest.TestCase):
    """The full wiring over real HTTP: run() installs the hook, the read steps count, overlapping chats get the
    summed rate and the shared label, and the totals' read_s is wall time."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = ReadEmittingEngine(self.tok, "ok", max_context=CTX, delay_s=0.02)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.fifo.set_capacity(2)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, text):
        body = json.dumps({"max_tokens": 4, "temperature": 0,
                           "messages": [{"role": "user", "content": text}]}).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=30).read())

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=10) as r:
            return json.loads(r.read())

    def test_two_overlapping_reads_over_http(self):
        outs = {}

        def one(k, text):
            outs[k] = self.post(text)

        # two chats of ~300 prompt bytes, read in 64-token pieces: their reads overlap (the FIFO has 2 places)
        ths = [threading.Thread(target=one, args=(k, "abcdefgh" * 40)) for k in (1, 2)]
        for th in ths:
            th.start()
        for th in ths:
            th.join(30)
        self.assertEqual(len(outs), 2)
        m = self.metrics()
        rows = m["requests"]
        self.assertEqual(len(rows), 2)
        for row in rows:                              # each read ~320 tokens, both beside the other
            self.assertGreater(row["prompt_tokens"], 250)
            self.assertTrue(row["prefill_shared"], row)
            self.assertIsNotNone(row["prefill_tok_s"])
            self.assertGreater(row["prefill_tok_s"], 0.0)
        t = m["totals"]
        self.assertGreater(t["read_s"], 0.0)          # wall seconds with a prompt reading
        self.assertGreater(t["decode_s"], 0.0)        # ... and with an answer writing
        self.assertEqual(t["prompt_tokens"] - t["reused"], sum(r["prompt_tokens"] for r in rows))


if __name__ == "__main__":
    unittest.main()


class ReadCountedQueueStaysAQueue(unittest.TestCase):
    """Live 11-19: the QFN pump puts into slot_q[slot] while a request waits through the counting view - the puts must reach it."""

    def test_the_wrapped_slot_queue_takes_puts(self):
        # (was a pin over server.py's source; P1 item 7: it runs - the real _admission_wait wraps the
        # placement's queue (live["q"]) in its counting view while the request waits, and the pump-side puts
        # land in the queue underneath (eng.slot_q[slot], untouched) and reach the waiting request: the view
        # only intercepts get(), and the placement's real queue is back in live["q"] when the wait ends.)
        svc = make_svc()
        cls = _qfn_engine_class()
        eng = cls.__new__(cls)
        q0 = queue.Queue()
        eng.slot_q = {3: q0}
        eng._tls = threading.local()
        eng.read_live = {"solo": None, "slots": {}}
        stat = reader(RequestStat())
        svc.status.update(busy=True)
        svc.running.add(stat)
        eng._tls.on_read = lambda n, ts=None, ex=False, prov=False, rms=None: svc._note_read(
            stat, n, ts, ex, prov, rms)
        eng._tls.on_read_start = lambda: svc._read_start(stat)

        live = {"state": "reading", "prompt_read": 0, "q": q0}
        it = eng._admission_wait(3, threading.Event(), live)
        saw_view = []

        def pump():
            time.sleep(0.3)                            # (the generator's first advance installs the view)
            saw_view.append(type(live["q"]).__name__ == "_ReadCounted")
            eng.slot_q[3].put("BRP 3 2000 8000 500 4000.0 new_read=2000 read_ms=500.0")   # (the pump's put:
            eng.slot_q[3].put("BRA 3 1 prompt=5000 reused=0 read_ms=1000 wait_ms=20")      #  the slot's queue)

        t = threading.Thread(target=pump)
        t.start()
        try:
            while True:
                next(it)
        except StopIteration:
            pass
        finally:
            t.join(timeout=10)
        self.assertEqual(saw_view, [True], "the pump put before the counting view was installed")
        self.assertEqual(svc._read_counted(stat), 5000)     # (the waiting request read them: the view counted)
        self.assertIs(eng.slot_q[3], q0)                    # (the pump's queue is never swapped for the view)
        self.assertIs(live["q"], q0)                        # (the view is off after the wait: the real queue stands)


class OnReadTakesTheProvisionalFlag(unittest.TestCase):
    """Live 11-19: the QFN view calls on_read(n, rate, False, True); the 4th argument must be `prov`, not the stat.
    PLAN-qfn-per-request-read-stats: the 5th is read_ms - the engine's own clock for this request's read."""

    def test_the_engine_side_positional_call_lands_prov_and_rms_on_its_stat(self):
        # (was a pin over server.py's lambda; P1 item 7: it runs - the real request path installs the hook on
        # the engine's thread-local, and an engine-side call with the view's positional shape lands its 4th
        # argument as prov and its 5th as read_ms on THIS request's stat.)
        tok = ByteTokenizer()

        class Positional(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                hook = getattr(getattr(self, "_tls", None), "on_read", None)
                if hook is not None:
                    hook(1200, 600.0, False, True)             # (a slot admission's step: the 4th argument is prov)
                    hook(1200, 600.0, False, False, 2000.0)    # (a counted step with the engine's own clock)
                yield from super().generate(ids, max_new, sampling, cancel, embeddings)

        eng = Positional(tok, "x", max_context=CTX)
        eng._tls = threading.local()
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        list(svc.run(tok.encode("hi"), False, None, 20, {}, threading.Event()))
        stat = svc.latest_request
        self.assertTrue(stat.read_prov)                        # (the prov step: a position, it opened the span)
        self.assertEqual((stat.read_eng_n, stat.read_eng_ms), (1200, 2000.0))   # (the 5th argument: its own clock)


class StraddlingStepIsSpread(unittest.TestCase):
    """Live 11-20 15:23: steps 8192 (t=0) -> 16384 (t=4.1) -> 21595 (t=7.7); a 5 s window at t=7.7 must read ~1740 tok/s
    (13403 tokens over 7.7 s, the straddling step counted for its share), never 13403 / 5 = 2680."""

    def test_window_counts_only_the_part_inside(self):
        w0, steps = 7.7 - 5.0, [(0.0, 8192), (4.1, 16384), (7.7, 21595)]
        lo_n, lo_t, first_in = 0, 0.0, None
        for te, ne in steps:
            if te > w0:
                first_in = (te, ne); break
            lo_n, lo_t = ne, te
        te1, ne1 = first_in
        part = (ne1 - lo_n) * ((te1 - max(lo_t, w0)) / (te1 - lo_t))
        rate = ((steps[-1][1] - ne1) + part) / 5.0
        self.assertLess(rate, 2000)
        self.assertGreater(rate, 1500)


# (qfn_harness - the QFN driver's solo GEN path over canned lines - went with that path: PLAN-p3-delete-solo-session;
#  RestoredConversationIsNotARead and the solo_* cases below with it.  The slot reads' counts are the BRP/BRA cases.)


class PerRequestEngineStats(unittest.TestCase):
    """PLAN-qfn-per-request-read-stats: the engine reports every read for ITS request - `PP ... new_read= read_ms=`
    and the closing `RDONE rid= new= ms=` (the slot lines' BRP say the same) - and the adapter feeds those
    straight in: no RESUME base, no first-position deltas, no shared reader's rate.  A restored conversation's
    positions (which looked like reads: the 596/596 rows, the 6622 and 2680 tok/s peaks) count nothing; only
    new_read over read_ms does - per chat, summed for the live total, and the peak comes from those."""

    def test_qwen4_runtime_lines_count_their_read(self):
        # (the driver half - the solo PP lines counted by the GEN path - went with that path, PLAN-p3-delete-solo-
        #  session; the engine's own PP and RDONE statements still run here, host-compiled over stubbed read figures)
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        text = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        pp = engine_lines.between(text, 'strata::platform::protocol_printf("PP %lld %lld %.0f %.1f new_read=%lld read_ms=%.1f rid=%lld'
                                        ' stage_ms=%.1f\\n", (long long) done,', "pp_stage_ms());")
        rdone = engine_lines.between(text, 'strata::platform::protocol_printf("RDONE rid=%lld new=%lld ms=%.1f stage_ms=%.1f\\n",'
                                           ' (long long) pp_rid,', "pp_stage_ms());")
        fixture = r'''
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <saguaro_qfn/platform/protocol_out.hpp>   // (the engine's own writer: before protocol_init() it writes fd 1, the captured stdout)
long long pp_rid = 0, pp_total = 6000, pp_from = 0;
std::atomic<long long> pp_run_us{2400000};
double pp_running_ms() { return 2400.0; }
double pp_stage_ms() { return 12.5; }
int main() {
    const int64_t done = 6000, n = 6000, resume = 0;
    const double ms = 2500.0;
PP
RDONE
    return 0;
}
'''.replace("PP", pp).replace("RDONE", rdone)
        run = engine_lines.run_fixture(fixture, includes=(ROOT / "engines" / "qfn" / "include",))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(),
                         ["PP 6000 6000 2500 2400.0 new_read=6000 read_ms=2400.0 rid=0 stage_ms=12.5",
                          "RDONE rid=0 new=6000 ms=2400.0 stage_ms=12.5"], run.stdout)

    def test_two_concurrent_admissions_keep_their_own_rates(self):
        # the 596/596 bug: two chats reading at once must not share one reader's rate.  Chat a reads 438 tokens
        # of its restored conversation in 0.9 s of real reading; chat b reads 10,000 fresh tokens in 2 s:
        # their rows say ~487 and 5000, and the engine-total window sums both counts.
        svc = make_svc()
        t = [1000.0]
        cls = _qfn_engine_class()
        eng = cls.__new__(cls)
        eng.slot_q = {1: queue.Queue(), 2: queue.Queue()}
        eng._tls = threading.local()
        a, b = reader(RequestStat()), reader(RequestStat())
        eng.slot_q[1].put("BRP 1 196374 196374 900 486.7 new_read=438 read_ms=900.0")
        eng.slot_q[1].put("BRA 1 1 prompt=196374 reused=195936 read_ms=900 wait_ms=10")
        eng.slot_q[2].put("BRP 2 5000 10000 1000 5000.0 new_read=5000 read_ms=1000.0")
        eng.slot_q[2].put("BRA 2 1 prompt=10000 reused=0 read_ms=2000 wait_ms=5")

        def one(st):
            slot = 1 if st is a else 2
            eng._tls.on_read = lambda n, ts=None, ex=False, prov=False, rms=None: svc._note_read(
                st, n, ts, ex, prov, rms)
            eng._tls.on_read_start = lambda st=st: svc._read_start(st)
            it = eng._admission_wait(slot, threading.Event(), {"state": "reading", "prompt_read": 0})
            try:
                while True:
                    next(it)
            except StopIteration:
                pass

        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            svc.status.update(busy=True)
            svc.running.update({a, b})
            ths = [threading.Thread(target=one, args=(st,), daemon=True) for st in (a, b)]
            for th in ths:
                th.start()
            for th in ths:
                th.join(10)
            self.assertEqual((svc._read_counted(a), svc._read_counted(b)), (438, 10000))
            t[0] += 1.0
            total = svc._prefill_tok_s()   # PLAN-f8: the poll runs the per-second samples for every read
            self.assertAlmostEqual(total, 10438.0)                            # the engine total: the SUM of
            #  the two reads' tokens, each sampled over the second it landed in - never one shared number
            self.assertAlmostEqual(svc._own_read_rate(a, t[0], 0), 438.0)     # ITS read's own sample
            self.assertAlmostEqual(svc._own_read_rate(b, t[0], 0), 10000.0)   # (438 and 10000, not shared)
            self.assertNotEqual(a.read_eng_ms, b.read_eng_ms)

    def test_convs_list_computes_the_reading_rows_own_rate(self):
        # the review finding (11-21): _convs_list must compute every live row's own read rate - with the
        # n_own assignment stuck inside the "writing" branch, a reading row raised UnboundLocalError (GET
        # /metrics died while a chat read - exactly when the figure matters) or took the previous row's
        # stale count; every row now reads its own, like _chats_list does
        svc = make_svc()
        t = [1000.0]
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            r = reader(RequestStat())              # reading, engine fields: 1000 tokens in 2000 ms = 500
            r.started, r.prompt_tokens = t[0] - 2.0, 5000
            w = reader(RequestStat())              # writing: its row is reached first in the loop
            w.started, w.first_token, w.prompt_tokens = t[0] - 9.0, t[0] - 4.0, 700
            svc.running.update({r, w})
            svc.status.update(busy=True)
            with svc.status_lock:
                r.conv = svc._conv_open(list(range(5000)), "openai", "read me", r)
                w.conv = svc._conv_open(list(range(700)), "openai", "write me", w)   # (LRU: w's row first)
            svc._read_start(r)                             # (each takes the status_lock itself)
            svc._note_read(r, 1000, 500.0, False, False, 2000.0)
            t[0] += 1.0                                    # (the Monitor's poll runs the per-second samples)
            rows = {e["id"]: e for e in svc.metrics()["live"]["conversations"]}
            er, ew = rows[r.conv.id], rows[w.conv.id]
            self.assertEqual(er["state"], "reading")
            self.assertEqual(er["turn"]["prefill_tok_s"], 500.0)   # ITS own rate (1000 in 2000 ms), not a stale row
            self.assertEqual(ew["state"], "writing")
            self.assertIsNone(ew["turn"]["prefill_tok_s"])         # (its answer is written: no read rate)

    def test_a_held_read_counts_only_its_running_time(self):
        # a read paused between its legs (BYIELD / a shorter admission first): read_ms is the time the read
        # actually ran; the time it spent held stays out.  The legs add up in the count and in the clock.
        svc = make_svc()
        t = [1000.0]
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            stat = reader(RequestStat())
            svc.status.update(busy=True)
            svc.running.add(stat)
            cls = _qfn_engine_class()
            eng = cls.__new__(cls)
            eng.slot_q = {7: queue.Queue()}
            eng._tls = threading.local()
            eng._tls.on_read = lambda n, ts=None, ex=False, prov=False, rms=None: svc._note_read(
                stat, n, ts, ex, prov, rms)
            eng._tls.on_read_start = lambda: svc._read_start(stat)

            def drain():
                it = eng._admission_wait(7, threading.Event(), {"state": "reading", "prompt_read": 0})
                try:
                    while True:
                        next(it)
                except StopIteration:
                    pass

            eng.slot_q[7].put("BRP 7 2000 8000 500 4000.0 new_read=2000 read_ms=500.0")
            eng.slot_q[7].put("BRA 7 1 prompt=5000 reused=0 read_ms=1000 wait_ms=20")   # (leg 1, then a BYIELD)
            drain()
            t[0] += 4.0                                        # the read sits held for a while (queue + hold):
            eng.slot_q[7].put("BRP 7 6000 8000 200 5000.0 new_read=1000 read_ms=200.0")
            eng.slot_q[7].put("BRA 7 1 prompt=8000 reused=5000 read_ms=400 wait_ms=10")  # (leg 2: the rest)
            drain()
            self.assertEqual(svc._read_counted(stat), 8000)     # its tokens: 5000 + 3000
            self.assertEqual(stat.read_engine, (8000, 1400.0))  # its own time: 1000 + 400 ms, not the held minute
            # PLAN-f8: the live figure is the per-second sample of the tokens that landed - 8000 over the 4 s
            #  the grid spans (the held seconds are in that span: a read that is not running shows that,
            #  never the engine clock's 8000 / 1.4 - which is the DONE row's figure, from read_engine)
            self.assertAlmostEqual(svc._prefill_tok_s(), 8000 / 4.0)
