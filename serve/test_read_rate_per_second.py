"""serve/test_read_rate_per_second.py - PLAN-f8: the live read / write rates are per-second samples of the tokens
actually finished, and the peaks are the highest samples seen.

A fake engine stream of recorded engine lines (QFN's RHB shapes, the engine's own clocks in ms) driven
through the REAL driver's parse (eng._rhb) and the REAL Service's hooks (on_hb / on_read / _note): two overlapping
reads with RHB every 0.25 s, a 10 s stall, a single-chunk 3000-token read, a decode beside a read - asserting the
series the graph gets (metrics' live.prefill_tok_s / live.tok_s, the chat rows' own figures) and the peaks:

- the read advances AS IT HAPPENS: a single-chunk read's done= stands at 0 until its chunk retires, and its tokens
  are booked layer by layer from the beat's pass= share - the series shows the read's rate throughout, never ~0
  then a spike when the chunk (or the read) ends,
- a second in which nothing advanced samples 0: a stall shows 0, never a frozen figure,
- the peaks are the highest per-second samples seen - ungated (no minimum tokens, no minimum window).

    python -m unittest serve.test_read_rate_per_second -v
"""
from __future__ import annotations

import queue
import sys
import threading
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, RATE_SAMPLE_S, RequestStat, Service,  # noqa: E402
                          _qfn_engine_class)

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096


def make_svc():
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "x", max_context=CTX), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))


class ReadingEngine:
    """The fake engine stream: recorded lines through the real driver's parse (feed -> _rhb + the slot's queue) and
    the real _admission_wait view (step -> the hooks run() installs: on_hb per RHB, on_read per BRP / BRA).  The
    server's clock is the test's mocked one; the driver's own read_live stamps ride the real time (only its
    monotonic order matters there)."""

    def __init__(self, svc, slots=(7,)):
        self.svc = svc
        self.eng = _qfn_engine_class().__new__(_qfn_engine_class())
        self.eng._tls = threading.local()
        self.eng.slot_q = [queue.Queue() for _ in range(max(slots) + 1)]
        self.eng.read_live = {"solo": None, "slots": {}}
        self.hooked, self.active = {}, slots[0]

    def watch(self, slot, stat):
        """The hooks run() installs on the engine's thread-local: every line of this slot's read is booked to stat."""
        self.hooked[slot] = stat
        tls = self.eng._tls
        tls.on_read_start = lambda: self.svc._read_start(self.hooked[self.active])
        tls.on_read = lambda n, ts=None, ex=False, pv=False, rms=None: \
            self.svc._note_read(self.hooked[self.active], n, ts, ex, pv, rms)
        tls.on_hb = lambda d: self.svc._note_hb_safe(self.hooked.get(d["slot"], self.hooked[self.active]), d)

    def feed(self, slot, line):
        if line.startswith("RHB "):
            self.eng._rhb(line)                          # (the pump parses before it routes)
        self.eng.slot_q[slot].put(line)

    def wait(self, slot):
        return self.eng._admission_wait(slot, threading.Event(),
                                         {"state": "reading", "prompt_read": 0, "prompt_tokens": 0})

    def step(self, it, slot=7):
        self.active = slot
        try:
            next(it)
            return None
        except StopIteration as e:
            return e.value


class Base(unittest.TestCase):
    """Mocked clock + a busy server: the reads run on fake slots, the graph polls metrics() every 0.25 s."""

    def setUp(self):
        self.svc = make_svc()
        self.t = [1000.0]
        self.clock = unittest.mock.patch("serve.server.time.time", lambda: self.t[0])
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.svc.status.update(busy=True)

    def tick(self, s=0.25):
        self.t[0] += s

    def reading(self, stat=None, sid=None):
        stat = stat or RequestStat()
        stat.started, stat.at_engine, stat.id = 1.0, True, sid
        self.svc.running.add(stat)
        return stat

    def live(self):
        return self.svc.metrics()["live"]

    def row(self, sid):
        return next(c for c in self.svc.metrics()["live"]["chats"] if c["id"] == sid)

    def hb(self, slot, done, new, reused, k, layers, ms, chunk, pos0):
        """One recorded RHB line (QFN's shape, one card): the read's own clock in ms, pass=<k>/<layers> the layers the
        chunks in flight have passed, pos0=/chunk= the unit in flight."""
        return (f"RHB rid=0 stage=read done={done} new={new} reused={reused} pass={k}/{layers} "
                f"ms={ms} stage_ms=0 pos0={pos0} chunk={chunk} slot={slot}")

    def assert_series(self, series, value, tol=1.0, skip=1):
        """Every sample from `skip` on is `value` (the first sample is the anchoring window: its own width)."""
        for i, v in enumerate(series[skip:]):
            self.assertAlmostEqual(v, value, delta=tol, msg=f"sample {i + skip}: {v}, expected ~{value}")


class TwoOverlappingReads(Base):
    """Two reads beating every 0.25 s - a's 4000-token read at 400 tok/s (one 4000-token chunk, 40 layers, 100
    tokens a layer), b's 2000-token read at 200: the engine total shows their sum from the first sampled second
    on, each chat its own, and NEITHER read's end spikes anything: its tokens were booked second by second while
    it ran (the graph's ~0-then-spike is gone)."""

    def test_the_series_shows_the_reads_as_they_happen(self):
        eng = ReadingEngine(self.svc, slots=(7, 8))
        a, b = self.reading(sid="a"), self.reading(sid="b")
        eng.watch(7, a)
        eng.watch(8, b)
        it7, it8 = eng.wait(7), eng.wait(8)
        series, ra, rb = [], [], []
        for k in range(1, 41):                          # 40 beats a 0.25 s apart: 10 s of reading
            ms = 250 * k
            eng.feed(7, self.hb(7, 0, 4000, 0, k, 40, ms, 4000, 0))    # a: done stands at 0 - the one chunk is
            eng.feed(8, self.hb(8, 0, 2000, 0, k, 40, ms, 2000, 0))    #  in flight; the pass= share books it
            self.assertIsNone(eng.step(it7, 7))
            self.assertIsNone(eng.step(it8, 8))
            self.tick()
            m = self.live()
            series.append(m["prefill_tok_s"])
            ra.append(self.row("a")["prefill_tok_s"])
            rb.append(self.row("b")["prefill_tok_s"])
        # the first sampled second is the anchoring window (its own width); from the second on: the sustained sum
        first = next(i for i, v in enumerate(series) if v)
        self.assert_series(series[first:], 600.0)
        self.assert_series(ra[first:], 400.0)
        self.assert_series(rb[first:], 200.0)
        # no spike at either read's end: the BRA books nothing over what the beats booked - and the series
        # drains to 0 within its next sample (the last value stands between samples, at most a second)
        eng.feed(7, "BRA 7 1 prompt=4000 reused=0 read_ms=10000.0 stage_ms=0 wait_ms=1")
        eng.feed(8, "BRA 8 1 prompt=2000 reused=0 read_ms=10000.0 stage_ms=0 wait_ms=1")
        self.assertTrue(eng.step(it7, 7)["start"])
        self.assertTrue(eng.step(it8, 8)["start"])
        zeroed = False
        for _ in range(8):                              # the polls after the reads ended: 0 within a second,
            self.tick()                                 #  and nothing comes back over it
            v = self.live()["prefill_tok_s"]
            if v == 0.0:
                zeroed = True
            else:
                self.assertFalse(zeroed, f"the read series came back after draining: {v}")
        self.assertTrue(zeroed)
        # the peaks are the highest samples seen: the engine total's and each chat's own (ungated)
        self.assertAlmostEqual(self.svc.totals["peak_prefill_engine"]["tok_s"], 600.0, delta=1.0)
        self.assertAlmostEqual(self.svc.totals["peak_prefill"]["tok_s"], 400.0, delta=1.0)
        self.assertEqual((self.svc._read_counted(a), self.svc._read_counted(b)), (4000, 2000))


class TenSecondStall(Base):
    """The reads stop mid-way (a wedge, a queue behind a restore): with nothing advancing, every sampled second
    reads 0 - a stall shows as 0, never averaged away into a frozen figure - and the peaks it earned stand."""

    def test_a_stall_samples_zero(self):
        eng = ReadingEngine(self.svc)
        a = self.reading(sid="a")
        eng.watch(7, a)
        it = eng.wait(7)
        for k in range(1, 21):                          # 5 s of reading at 400 tok/s
            eng.feed(7, self.hb(7, 0, 4000, 0, k, 40, 250 * k, 4000, 0))
            self.assertIsNone(eng.step(it))
            self.tick()
            self.live()
        self.assertAlmostEqual(self.live()["prefill_tok_s"], 400.0, delta=1.0)
        peak = self.svc.totals["peak_prefill_engine"]
        for i in range(40):                             # the 10 s stall: the engine is quiet, the poll goes on
            self.tick()
            v = self.live()["prefill_tok_s"]
            if i >= 3:                                  # (the first stall sample lands a second after the last
                self.assertEqual(v, 0.0, f"stall sample {i}: {v} - a frozen figure")   #  beat: the grid drains)
                self.assertEqual(self.row("a")["prefill_tok_s"], None,
                                 f"stall sample {i}: the row froze")
        self.assertEqual(self.svc.totals["peak_prefill_engine"], peak)   # the earned peak stands
        self.assertEqual(a.read_rate_1s, 0.0)


class SingleChunkRead(Base):
    """A read that is ONE chunk (3000 tokens at depth: done= stands at 0 until the chunk retires) - the shape the
    old per-chunk counting could not give per-second data for.  Booked from the beats' pass= share layer by
    layer, the series shows the read's true rate the whole way and the BRA closes it with nothing left over."""

    def test_the_chunk_is_counted_layer_by_layer_while_it_runs(self):
        eng = ReadingEngine(self.svc)
        c = self.reading(sid="c")
        eng.watch(7, c)
        it = eng.wait(7)
        series = []
        for k in range(1, 41):                          # 10 s: 3000 tokens, 40 layers, 75 a layer, 300 tok/s
            eng.feed(7, self.hb(7, 0, 3000, 0, k, 40, 250 * k, 3000, 0))
            self.assertIsNone(eng.step(it))
            self.tick()
            series.append(self.live()["prefill_tok_s"])
            self.assertLessEqual(abs(c.read_pos - 75 * k), 1,   # booked by the share, layer by layer - not at
                                 f"beat {k}: read_pos {c.read_pos}")   #  the end (the share's int() floors by <=1)
        first = next(i for i, v in enumerate(series) if v)
        self.assert_series(series[first:], 300.0)
        eng.feed(7, "BRA 7 1 prompt=3000 reused=0 read_ms=10000.0 stage_ms=0 wait_ms=1")
        self.assertTrue(eng.step(it)["start"])
        self.assertEqual(self.svc._read_counted(c), 3000)      # the BRA tops up nothing: the beats booked it all
        self.assertAlmostEqual(self.svc.totals["peak_prefill"]["tok_s"], 300.0, delta=1.0)
        self.assertAlmostEqual(self.svc.totals["peak_prefill_engine"]["tok_s"], 300.0, delta=1.0)

    def test_an_engine_without_beats_lands_the_read_where_it_can(self):
        """The fallback, pinned: an engine that prints no RHB (a pre-P124v one) gives the server nothing until
        its BRA - the read's tokens are then booked in the second the BRA lands, at the rate they were read at
        (3000 in the engine's own 6 s), never as 3000 in one second."""
        eng = ReadingEngine(self.svc)
        c = self.reading(sid="c")
        eng.watch(7, c)
        it = eng.wait(7)
        for _ in range(24):                             # 6 s: silence - nothing read yet, the series is 0
            self.tick()
            self.assertEqual(self.live()["prefill_tok_s"], 0.0)
        eng.feed(7, "BRA 7 1 prompt=3000 reused=0 read_ms=6000.0 stage_ms=0 wait_ms=1")
        self.assertTrue(eng.step(it)["start"])
        t_bra = self.t[0]
        v = None
        for _ in range(6):                              # the sample that holds the 3000 booked tokens
            self.tick()
            v = self.live()["prefill_tok_s"]
            if v:
                break
        self.assertIsNotNone(v)
        self.assertAlmostEqual(v, 500.0, delta=1.0)
        while self.t[0] < t_bra + 2.5:                  # the chat's own grid samples a second after its booking
            self.tick()
            self.live()
        self.assertAlmostEqual(self.svc.totals["peak_prefill"]["tok_s"], 500.0, delta=1.0)
        self.assertEqual(self.live()["prefill_tok_s"], 0.0)         # (the read is over: its rate does not stand on)


class WholeChunks(Base):
    """Metal: no beat inside a chunk - 2,048 tokens land every ~4 s (the M2 Max at 126,976 of 260,827 tokens, 12-23: the
    log said 2,033 tok/s in the second a chunk landed and nothing in the others, for a read of ~500)."""

    CHUNK, MS = 2048, 4096                              # 500 tok/s

    def read(self, eng, it, slot, n, ms0=0):
        """One chunk: 16 quiet polls, then its line; the engine total's series and the chat's own rate."""
        out = []
        for i in range(16):
            self.t[0] += self.MS / 16000.0
            if i == 15:
                eng.feed(slot, self.hb(slot, n * self.CHUNK, 65536, 0, 0, 40, ms0 + n * self.MS, self.CHUNK, n * self.CHUNK))
                self.assertIsNone(eng.step(it, slot))
            out.append(self.live()["prefill_tok_s"])
        return out

    def test_the_rate_is_the_chunk_over_its_own_time(self):
        eng = ReadingEngine(self.svc)
        a = self.reading(sid="a")
        eng.watch(7, a)
        it = eng.wait(7)
        series = [v for n in range(1, 9) for v in self.read(eng, it, 7, n)]
        first = next(i for i, v in enumerate(series) if v)
        self.assertLess(first, 2 * 16)
        self.assert_series(series[first:], 500.0, skip=0)            # steady: no 2,048, and no 0 between the chunks
        self.assertAlmostEqual(self.row("a")["prefill_tok_s"], 500.0, delta=1.0)
        for k in ("peak_prefill", "peak_prefill_engine"):
            self.assertAlmostEqual(self.svc.totals[k]["tok_s"], 500.0, delta=1.0)
        self.assertEqual(self.svc._read_counted(a), 8 * self.CHUNK)
        for _ in range(28):                                          # 7 s without a chunk: it has stalled
            self.tick()
            v = self.live()["prefill_tok_s"]
        self.assertEqual(v, 0.0)

    def test_a_pause_is_not_read_time(self):
        eng = ReadingEngine(self.svc)
        a = self.reading(sid="a")
        eng.watch(7, a)
        it = eng.wait(7)
        for n in (1, 2, 3):
            self.read(eng, it, 7, n)
        self.t[0] += 60.0                                            # held (another chat goes first): the engine's clock stands
        self.live()
        self.read(eng, it, 7, 4)
        self.t[0] += 1.0
        self.live()
        self.assertAlmostEqual(self.row("a")["prefill_tok_s"], 500.0, delta=1.0)


class DecodeBesideARead(Base):
    """The agents' shape: one chat answers (writes) beside another that keeps reading.  Each activity samples
    on its own counter: the write series is the tokens emitted per second, the read series the reads' booked
    tokens per second, and neither bleeds into the other."""

    def test_the_write_and_read_series_are_their_own(self):
        eng = ReadingEngine(self.svc, slots=(7, 8))
        a, b = self.reading(sid="a"), self.reading(sid="b")
        eng.watch(7, a)
        eng.watch(8, b)
        it7, it8 = eng.wait(7), eng.wait(8)
        rseries, wseries = [], []
        w = 0
        for k in range(1, 81):                          # 20 s: b reads 3000 tokens at 150 (pass every other
            ms = 250 * k                                #  beat: 75 a layer, 40 layers); a reads 2000 at 200
            eng.feed(8, self.hb(8, 0, 3000, 0, k // 2, 40, ms, 3000, 0))
            self.assertIsNone(eng.step(it8, 8))
            if k <= 40:
                eng.feed(7, self.hb(7, 0, 2000, 0, k, 40, ms, 2000, 0))
                self.assertIsNone(eng.step(it7, 7))
            elif k == 41:
                eng.feed(7, "BRA 7 1 prompt=2000 reused=0 read_ms=10000.0 stage_ms=0 wait_ms=1")
                self.assertTrue(eng.step(it7, 7)["start"])
            elif k <= 61:                               # a answers: 10 tokens every 0.25 s = 40 tok/s
                w += 10
                self.svc._note(w, [], a)
            self.tick()
            m = self.live()
            rseries.append((k, m["prefill_tok_s"], m["tok_s"]))
        # b reads alone after a's read ended (k > 40); a writes beside it (k 41..61)
        r_first = next(i for i, (_, v, _) in enumerate(rseries) if v)
        for k, rv, wv in rseries[r_first:40]:
            self.assertAlmostEqual(rv, 350.0, delta=1.0, msg=f"k={k}: read series {rv}")   # a 200 + b 150
        for k, rv, wv in rseries[45:60]:
            self.assertAlmostEqual(rv, 150.0, delta=1.0, msg=f"k={k}: read series {rv} - a's read is over")
            self.assertAlmostEqual(wv, 40.0, delta=1.0, msg=f"k={k}: write series {wv}")
        for k, rv, wv in rseries[65:]:
            self.assertAlmostEqual(rv, 150.0, delta=1.0)
            self.assertAlmostEqual(wv, 0.0, delta=1.0,   # a stopped writing: its write series drains to 0
                                   msg=f"k={k}: the write series says {wv}")
        # the peaks: the highest samples seen, each activity's own - ungated
        self.assertAlmostEqual(self.svc.totals["peak_prefill_engine"]["tok_s"], 350.0, delta=1.0)
        self.assertAlmostEqual(self.svc.totals["peak_prefill"]["tok_s"], 200.0, delta=1.0)   # a's own read
        self.assertAlmostEqual(self.svc.totals["peak_decode"]["tok_s"], 40.0, delta=1.0)     # a's own answer
        self.assertAlmostEqual(self.svc.totals["peak_decode_engine"]["tok_s"], 40.0, delta=1.0)
        self.assertAlmostEqual(a.write_rate_1s, 0.0, delta=1.0)   # drained: a wrote nothing for the last seconds
        self.assertAlmostEqual(b.read_rate_1s, 150.0, delta=1.0)


class SampleCadence(Base):
    """One sample per RATE_SAMPLE_S second (the plan's cadence): the chat's sampling grid steps exactly once a
    second however often the graph polls, and between two steps the series' value stands."""

    def test_one_sample_a_second(self):
        eng = ReadingEngine(self.svc)
        a = self.reading(sid="a")
        eng.watch(7, a)
        it = eng.wait(7)
        stamps, series = set(), []
        for k in range(1, 13):                          # 3 s of beats at 400 tok/s, polled every 0.25 s
            eng.feed(7, self.hb(7, 0, 4000, 0, k, 40, 250 * k, 4000, 0))
            self.assertIsNone(eng.step(it))
            self.tick()
            series.append(self.live()["prefill_tok_s"])
            stamps.add(a.rs_read.at)                    # (the chat's grid: one step per sampled second)
        self.assertEqual(stamps, {1000.0, 1001.0, 1002.0, 1003.0},
                         f"the grid sampled {len(stamps) - 1} times in 3 s - not one a second")
        self.assertEqual(series[0], 0.0)                # (no sample yet at the first poll)
        self.assert_series(series, 400.0, skip=4)       # (the sustained rate from the first sample on)
        self.assertAlmostEqual(a.read_rate_1s, 400.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()