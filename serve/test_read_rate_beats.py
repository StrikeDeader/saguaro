"""serve/test_read_rate_beats.py - PLAN-pa10 (parity item 10): the live read-progress beats inside a chunk for the
non-QFN engines, replayed per engine through the rate code.

QFN prints RHB beats several times a second during a prompt read and the server turns them into the live
per-second read rate; GLM, DS4/ERNIE, MM3, Hy4, IK2 and Ling printed progress only per chunk (or not at all), so
the web graph showed bursts for them.  Each engine's chunk loop now prints the same beat (the shared helper,
include/saguaro/program/read_beat.hpp), and serve/server.py's StrataEngine parses it (_rhb) into Service._note_hb.

A synthetic beat stream per engine - the exact line shapes that engine's wiring prints (the mid-run callback's
pos0=-1 chunk=0, the chunk loop's named unit) - driven through the REAL driver parse (StrataEngine's RHB branches
and _route) and the REAL Service's hooks (on_hb -> _note_hb -> _note_read -> _book_read), the clock mocked:

- every beat's tokens land in the request's read (read_pos at the read's end), the engine pair stands at the
  last beat's done / read time, for all six engines solo and the five with --parallel multi,
- the parse: the full line's fields, the chunk-less shape, done= belted per read (a figure back down never books,
  a new read starts the belt over, rids keep their own), a malformed line read as none,
- _route tags multi's beats to their request's queue by rid= (a gone request's beat dropped, as its T / PP lines),
- the booked tokens are the live figure: a beat stream's readout is the tokens over the read's span (the PP
  test's shape with RHB lines), and the peak is the highest per-second sample.

    cd serve && python -m unittest -q test_read_rate_beats
"""
from __future__ import annotations

import io
import itertools
import queue
import sys
import threading
import time
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, RequestStat, Service,  # noqa: E402
                          StrataEngine)

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096

# the six engines and the beat shapes their chunk loops print: (solo names the unit?, multi rid, multi names the
# unit?) - Hy4 has no --parallel (solo only); GLM/DS4/Ling beat from mid-run progress callbacks (no unit named),
# MM3's solo pp_line likewise while its --parallel loop names the chunk, IK2 names every pass, GLM's token path
# names its 8-token chunks (the batched path's callback, replayed here, does not).
ENGINES = {
    "glm": (False, 3, False),
    "ds4": (False, 3, False),
    "mm3": (False, 3, True),
    "hy4": (True, None, None),
    "ik2": (True, 3, True),
    "ling": (False, 3, False),
}


def make_svc():
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "x", max_context=CTX), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))


def beats(rid=0, new=4000, reused=0, n=8, chunked=False, chunk=512):
    """The synthetic RHB stream: done climbing to `new` over n beats, the engine's own ms clock with each (250 ms
    apart - the helper's 230 ms gate lets every one through), `chunked`: the chunk loop's named unit (pass=1/1,
    pos0 = the unit's first token), else the mid-run callback's pos0=-1 chunk=0."""
    out = []
    for i in range(1, n + 1):
        done = new * i // n
        ms = 250.0 * i
        if chunked:
            pos0 = reused + done - chunk
            out.append(f"RHB rid={rid} stage=read done={done} new={new} reused={reused} pass=1/1 ms={ms:.0f} "
                       f"stage_ms=0 pos0={pos0} chunk={chunk}")
        else:
            out.append(f"RHB rid={rid} stage=read done={done} new={new} reused={reused} pass=0/0 ms={ms:.0f} "
                       f"stage_ms=0 pos0=-1 chunk=0")
    return out


def reader(stat):
    stat.started = 1.0
    stat.at_engine = True
    return stat


class FakeEngineMixin:
    def engine(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.proc = SimpleNamespace(stdin=io.StringIO())
        eng.lines = queue.Queue()
        eng.can_stop = False
        eng.max_context = 262144
        eng._tls = threading.local()
        return eng


class RhbParse(FakeEngineMixin, unittest.TestCase):
    """StrataEngine._rhb: the line's fields, the belt, the malformed line."""

    def test_full_line(self):
        eng = self.engine()
        hb = eng._rhb("RHB rid=3 stage=read done=1500 new=4000 reused=1000 pass=1/1 ms=2500 stage_ms=500 "
                      "pos0=2048 chunk=2048")
        self.assertEqual(hb["done"], 1500)
        self.assertEqual(hb["new"], 4000)
        self.assertEqual(hb["reused"], 1000)
        self.assertEqual(hb["ms"], 2500.0)
        self.assertEqual(hb["stage_ms"], 500.0)
        self.assertEqual(hb["rt"], 2000.0)              # the read's own time: staging left out
        self.assertEqual(hb["pass"], [1, 1])
        self.assertEqual(hb["chunk"], 2048)
        self.assertEqual(hb["pos0"], 2048)
        self.assertEqual(hb["rid"], 3)
        self.assertEqual(hb["stage"], "read")
        self.assertIsNone(hb["slot"])

    def test_chunkless_shape(self):
        eng = self.engine()
        hb = eng._rhb("RHB rid=0 stage=read done=500 new=4000 reused=0 pass=0/0 ms=250 stage_ms=0 pos0=-1 chunk=0")
        self.assertEqual(hb["pos0"], -1)                # no unit in flight (the mid-run callback's shape)
        self.assertEqual(hb["chunk"], 0)
        self.assertEqual(hb["pass"], [0, 0])

    def test_belt_per_read(self):
        eng = self.engine()
        eng._rhb("RHB rid=0 stage=read done=500 new=1000 reused=0 pass=0/0 ms=100 stage_ms=0 pos0=-1 chunk=0")
        again = eng._rhb("RHB rid=0 stage=read done=300 new=1000 reused=0 pass=0/0 ms=200 stage_ms=0 pos0=-1 chunk=0")
        self.assertEqual(again["done"], 500)            # a figure back down: the belt holds the max
        fresh = eng._rhb("RHB rid=0 stage=read done=300 new=2000 reused=0 pass=0/0 ms=300 stage_ms=0 pos0=-1 chunk=0")
        self.assertEqual(fresh["done"], 300)            # a new read (another new=): the belt starts over
        other = eng._rhb("RHB rid=1 stage=read done=100 new=1000 reused=0 pass=0/0 ms=100 stage_ms=0 pos0=-1 chunk=0")
        self.assertEqual(other["done"], 100)            # another rid keeps its own belt
        eng._rhb_reset(0)                               # a request starts on rid 0 (a solo engine's next one)
        nxt = eng._rhb("RHB rid=0 stage=read done=100 new=2000 reused=0 pass=0/0 ms=50 stage_ms=0 pos0=-1 chunk=0")
        self.assertEqual(nxt["done"], 100)              # the same size of read: its belt started over

    def test_malformed_is_none(self):
        eng = self.engine()
        self.assertIsNone(eng._rhb("RHB done=x new=1 reused=0 ms=1"))
        self.assertIsNone(eng._rhb("RHB stage=read done=1 new=1"))
        self.assertIsNone(eng._rhb("RHB"))


class SoloReplay(FakeEngineMixin, unittest.TestCase):
    """Each engine's solo beat stream through the real generate loop's RHB branch into _note_hb: every beat's
    tokens land in the read, the engine pair stands at the last beat's done / read time."""

    def solo(self, name):
        chunked, _, _ = ENGINES[name]
        svc = make_svc()
        eng = self.engine()
        svc.engine = eng
        stat = reader(RequestStat())
        svc.running.add(stat)
        svc.status.update(busy=True)
        eng._tls.on_hb = lambda d, st=stat: svc._note_hb_safe(st, d)
        t = [1000.0]
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            svc._read_start(stat)
            for ln in beats(new=4000, reused=1000, chunked=chunked) + ["DONE 1 4000 100 10 stop 0 0 1000"]:
                eng.lines.put(ln)
            gen = eng.generate([1], 1, {}, threading.Event())
            for _ in gen:
                pass
        self.assertEqual(stat.read_pos, 4000)           # done= is the new tokens: the reused base is out
        self.assertEqual(stat.read_eng_n, 4000)         # the engine's own pair: its tokens over its own clock
        self.assertAlmostEqual(stat.read_eng_ms, 2000.0)   # (the last beat's ms, stage_ms 0)
        self.assertEqual(stat.restore_ms, None)         # (nothing staged: no stage_ms said)

    def test_glm(self):
        self.solo("glm")

    def test_ds4(self):
        self.solo("ds4")

    def test_mm3(self):
        self.solo("mm3")

    def test_hy4(self):
        self.solo("hy4")

    def test_ik2(self):
        self.solo("ik2")

    def test_ling(self):
        self.solo("ling")


class MultiReplay(FakeEngineMixin, unittest.TestCase):
    """The --parallel engines' beat streams: _route tags them to their request's queue, _generate_multi's RHB
    branch books them through the hook run() installs.  (Hy4 has no --parallel: solo only.)"""

    def multi(self, name):
        _, rid, chunked = ENGINES[name]
        eng = self.engine()
        eng.multi = 2
        eng._rids = itertools.count(1)
        eng._routes, eng._routes_lock, eng._sent = {}, threading.Lock(), {}
        got = []
        eng._tls.on_hb = lambda d: got.append(d)
        gen = eng._generate_multi(list(range(5)), 1, {}, threading.Event())

        def feed():
            q = None
            while q is None:
                with eng._routes_lock:
                    q = eng._routes.get(1)
                time.sleep(0.005)
            for ln in beats(rid=rid, new=4000, reused=0, chunked=chunked):
                q.put(ln)
            q.put(f"DONE {rid} 2 4000 3.0 2.0 length 0 0 0")

        th = threading.Thread(target=feed, daemon=True)
        th.start()
        list(gen)
        self.assertEqual([h["done"] for h in got], [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000])
        self.assertTrue(all(h["rid"] == rid and h["new"] == 4000 for h in got))

    def test_glm_multi(self):
        self.multi("glm")

    def test_ds4_multi(self):
        self.multi("ds4")

    def test_mm3_multi(self):
        self.multi("mm3")

    def test_ik2_multi(self):
        self.multi("ik2")

    def test_ling_multi(self):
        self.multi("ling")

    def test_route_tags_beats_to_their_request(self):
        eng = self.engine()
        eng.multi = 2
        eng._routes, eng._routes_lock, eng._sent = {}, threading.Lock(), {}
        q = queue.Queue()
        with eng._routes_lock:
            eng._routes[3] = q
        ln = "RHB rid=3 stage=read done=100 new=4000 reused=0 pass=0/0 ms=250 stage_ms=0 pos0=-1 chunk=0"
        self.assertTrue(eng._route(ln))
        self.assertEqual(q.get_nowait(), ln)            # the request's own queue takes it
        self.assertTrue(eng._route("RHB rid=9 " + ln.split(" ", 1)[1]))   # (a gone request's beat: dropped)
        self.assertTrue(eng._route(ln.replace("rid=3 ", "")))             # (untagged: taken, reaches nobody)
        self.assertTrue(q.empty())


class BeatReadout(FakeEngineMixin, unittest.TestCase):
    """The booked tokens are the live figure (PLAN-f8's per-second sample): a GLM stream's beats read as the
    tokens over the read's span, and the peak is the highest sample - the PP test's shape with RHB lines."""

    def test_beats_book_the_live_read_rate(self):
        svc = make_svc()
        eng = self.engine()
        svc.engine = eng
        t = [1000.0]
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            stat = reader(RequestStat())
            svc.running.add(stat)
            svc.status.update(busy=True)
            eng._tls.on_hb = lambda d, st=stat: svc._note_hb_safe(st, d)
            svc._read_start(stat)
            for ln in beats(new=4000, reused=0) + ["DONE 1 4000 100 10 stop 0 0 0"]:
                eng.lines.put(ln)
            gen = eng.generate([1], 1, {}, threading.Event())
            for _ in gen:
                pass
            self.assertEqual(stat.read_pos, 4000)
            t[0] += 2.0
            self.assertEqual(svc._prefill_tok_s(), 4000 / 2.0)   # the read's tokens over its span
            self.assertEqual(svc.totals["peak_prefill"]["tok_s"], 4000 / 2.0)
            self.assertEqual(svc.totals["peak_prefill_engine"]["tok_s"], 4000 / 2.0)


class WithinChunk(FakeEngineMixin, unittest.TestCase):
    """int-134 card smoke: the engines' PP lines come at chunk ends (5-24 s apart on T4s) - the RHB beats from inside
    the chunk (read_layers.hpp's layer ticks) must move the live read rate between them, every sampled second."""

    def test_beats_move_the_rate_between_chunk_ends(self):
        svc = make_svc()
        eng = self.engine()
        svc.engine = eng
        t = [1000.0]
        rates = []
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            stat = reader(RequestStat())
            svc.running.add(stat)
            svc.status.update(busy=True)

            def on_hb(d, st=stat):
                t[0] += 0.25                            # (a beat every 250 ms, as the helper lets them through)
                svc._note_hb_safe(st, d)
                rates.append(svc._prefill_tok_s())
            eng._tls.on_hb = on_hb
            svc._read_start(stat)
            lines = []
            for c in range(2):                          # two 4096-token chunks, 10 layer beats each, PP at the end
                for k in range(1, 11):
                    done = 4096 * c + 4096 * k // 10
                    lines.append(f"RHB rid=0 stage=read done={done} new=8192 reused=0 pass=0/0 ms={250 * (10 * c + k)} "
                                 f"stage_ms=0 pos0=-1 chunk=0")
                end = 4096 * (c + 1)
                lines.append(f"PP {end} 8192 {2500.0 * (c + 1):.1f} 1638.4 0 new_read={end} read_ms={2500.0 * (c + 1):.1f}")
            for ln in lines + ["DONE 1 8192 100 10 stop 0 0 0"]:
                eng.lines.put(ln)
            for _ in eng.generate([1], 1, {}, threading.Event()):
                pass
        self.assertEqual(stat.read_pos, 8192)
        inner = rates[4:9]                              # beats well inside the first chunk: no PP line yet
        self.assertTrue(all(r and r > 0 for r in inner), rates)


class SplitAhead(FakeEngineMixin, unittest.TestCase):
    """int-134 card (GLM's chunk-end spikes): on a split the beats' cross-card figure runs a little ahead of the
    chunk-end PP line (cards ahead of the tail count part of the next chunk).  A PP line below it is the engine
    behind its own share, not a restarted read: with the beat naming its chunk size (chunk=, pos0=-1) nothing is
    re-booked and the per-second rate stays smooth - no spike at the chunk ends."""

    def test_no_spike_at_chunk_ends(self):
        svc = make_svc()
        eng = self.engine()
        svc.engine = eng
        t = [1000.0]
        rates = []
        with unittest.mock.patch("serve.server.time.time", lambda: t[0]):
            stat = reader(RequestStat())
            svc.running.add(stat)
            svc.status.update(busy=True)

            def on_hb(d, st=stat):
                t[0] += 0.25
                svc._note_hb_safe(st, d)
                rates.append(svc._prefill_tok_s())
            eng._tls.on_hb = on_hb
            eng._tls.on_read = lambda n, ts=None, ex=False, prov=False, rms=None, st=stat: \
                svc._note_read(st, n, ts, ex, prov, rms)   # (the PP lines' hook, as run() installs it)
            svc._read_start(stat)
            lines, chunk, lead = [], 4096, 300      # (the beats lead the tail's chunk end by `lead` tokens)
            for c in range(6):
                for k in range(1, 9):
                    done = chunk * c + chunk * k // 8 + lead
                    lines.append(f"RHB rid=0 stage=read done={done} new={6 * chunk + lead} reused=0 pass=1/1 "
                                 f"ms={250 * (8 * c + k)} stage_ms=0 pos0=-1 chunk={chunk}")
                end = chunk * (c + 1)
                lines.append(f"PP {end} {6 * chunk + lead} {2000.0 * (c + 1):.1f} 2048.0 0 new_read={end} "
                             f"read_ms={2000.0 * (c + 1):.1f}")
            for ln in lines + ["DONE 1 24876 100 10 stop 0 0 0"]:
                eng.lines.put(ln)
            for _ in eng.generate([1], 1, {}, threading.Event()):
                pass
        live = [r for r in rates if r]
        self.assertTrue(live)
        med = sorted(live)[len(live) // 2]
        self.assertLess(max(live), 3 * med, rates)          # no chunk-end spike
        self.assertEqual(sum(1 for r in rates[4:] if not r), 0, rates)   # no zero run past the first second


if __name__ == "__main__":
    unittest.main()