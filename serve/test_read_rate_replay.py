"""serve/test_read_rate_replay.py - f8 against a real engine log: mangonel's production Qwen4 (compiled QFN engine,
4 x T4 layer split 11,22,33 of 40 layers, --batch 16), 10 minutes of agent traffic on 2026-12-05 02:46-02:56
(serve/fixtures/qwen4-batch-reads-20261205.txt: 83 slot admissions read beside the decoding slots, 100 to 127,435
new tokens each, several at once).

The server log keeps the engine's stderr summaries but not its stdout protocol (the RHB / BRP / BRA lines are
consumed by the driver), so the stream is rebuilt from each admission's logged figures exactly as the engine prints
it: the read's span (BGEN + "first piece fed at" .. "read done at"), its new / reused tokens, its chunk size (the
"prefill: N tokens in C-token chunks" plan line inside the read, else one chunk up to 2048), the four cards'
pipeline over the chunks, a host point after every layer pass (prefill.cpp's on_layer_pass: pass=l-LB of the card's
layers, pos0, chunk), read_progress.hpp's ReadProgress (ported below) for done=, the 230 ms RHB gate per read, a BRP
line per chunk the last card finishes, and BRA at the end.  Fast-lane admissions (read inside decode windows, no
prompt passes) print only BRA.  The lines then go through the REAL driver parse (_rhb) and the REAL server's slot view
and hooks, the clock mocked, and the graph's sampler (telemetry: _prefill_tok_s once a second) records the series.

The asserts: the per-second series follows the tokens the cards actually finished in each second (the model's own
figure, layer by layer) - no second of reading shows 0 and no read's end spikes the graph - and the peak is the
highest sample seen.

    python -m unittest serve.test_read_rate_replay -v
    python serve/test_read_rate_replay.py [--old-engine]   # prints the series (the f8 report's comparison)
"""
from __future__ import annotations

import bisect
import datetime
import queue
import re
import sys
import threading
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "qwen4-batch-reads-20261205.txt"
CARDS = [(0, 11), (11, 11), (22, 11), (33, 7)]   # --layer-split 11,22,33 of Qwen4-35B-A3B's 40 layers: (lb, layers)
LAYERS = 40

ADM = re.compile(r"^(\S+ \S+) saguaro batch: slot (\d+) admitted beside the decoding slots: (\d+) prompt tokens "
                 r"\((\d+) reused\) read in (\d+) ms after (\d+) ms queued.*?first token (\d+) ms after its BGEN"
                 r"(?:.*?first piece fed at (\d+) ms, read done at (\d+) ms)?")
PLAN = re.compile(r"^(\S+ \S+) saguaro prefill: (\d+) tokens in (\d+)-token chunks")


def _ts(s):
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f").timestamp()


def parse(path=FIXTURE):
    """[(start, end, slot, new, reused, chunk, fast)] from the admission lines (times in epoch seconds)."""
    plans, reads = [], []
    for ln in path.read_text().splitlines():
        m = PLAN.match(ln)
        if m:
            plans.append((_ts(m[1]), int(m[3])))
            continue
        m = ADM.match(ln)
        if not m:
            continue
        bgen = _ts(m[1]) - int(m[7]) / 1000.0
        new, reused, read_ms = int(m[3]) - int(m[4]), int(m[4]), int(m[5])
        if m[8] is not None:
            start, end, fast = bgen + int(m[8]) / 1000.0, bgen + int(m[9]) / 1000.0, False
        else:                                          # (fast lane: read in decode windows after its queue wait)
            start = bgen + int(m[6]) / 1000.0
            end, fast = start + read_ms / 1000.0, True
        reads.append([start, end, int(m[2]), new, reused, None, fast])
    for r in reads:
        inside = [c for t, c in plans if r[0] - 0.5 <= t <= r[1]]
        r[5] = inside[0] if inside else min(r[3], 2048)
    return [tuple(r) for r in sorted(reads)]


class ReadProgress:
    """read_progress.hpp, line for line (chunk_end=False: the engine before f8 - report() without chunk=)."""

    def __init__(self, frm, upto, total, chunk_end=True):
        self.frm, self.upto, self.total, self.chunk_end = frm, upto, total, chunk_end
        self.best = self.full = 0
        self.card, self.bounds = {}, []

    def _clamp(self, pos):
        return max(0, min(pos - self.frm, self.upto - self.frm))

    def _bound(self, pos):
        i = bisect.bisect_left(self.bounds, pos)
        if i == len(self.bounds) or self.bounds[i] != pos:
            self.bounds.insert(i, pos)

    def report(self, lb, pos0, p, passes, chunk):
        p0 = self._clamp(pos0)
        self.card[lb] = (p0, max(0, min(p, passes)), passes)
        self._bound(p0)
        if self.chunk_end and chunk > 0:
            self._bound(self._clamp(pos0 + chunk))
        self._refresh()

    def report_full(self, pos):
        self.full = max(self.full, self._clamp(pos))
        self._bound(self.full)
        self._refresh()

    def _refresh(self):
        s = 0.0
        for p0, p, passes in self.card.values():
            i = bisect.bisect_right(self.bounds, p0)
            b = self.bounds[i] if i < len(self.bounds) else p0
            s += p0 * passes + (b - p0) * p
        v = max(float(self.full), s / self.total)
        self.best = max(self.best, max(0, min(int(v + 0.5), self.upto - self.frm)))


def schedule(read):
    """The four cards' pipeline over the read's chunks: [(t_start, t_end, card, pos0_rel, n)], one entry per card per
    chunk, each card's time proportional to its tokens x layers, scaled to the read's logged span."""
    start, end, _slot, new, _reused, chunk, _fast = read
    chunks = [(p, min(chunk, new - p)) for p in range(0, new, chunk)]
    out, card_free = [], [0.0] * len(CARDS)
    for p, n in chunks:
        t = 0.0
        for c, (_lb, nl) in enumerate(CARDS):
            s = max(t, card_free[c])
            t = card_free[c] = s + n * nl
            out.append([s, t, c, p, n])
    k = (end - start) / max(1e-9, max(e[1] for e in out))
    return [(start + s * k, start + e * k, c, p, n) for s, e, c, p, n in out]


def engine_lines(reads, chunk_end=True):
    """[(t, slot, line)] the engine prints for these reads, time-ordered, plus true(t): the tokens the cards have
    actually finished by t over every read (tokens x layers done / all layers, continuous)."""
    ev, spans = [], []
    for r in reads:
        start, end, slot, new, reused, _chunk, fast = r
        if fast or new <= 0:
            ev.append((end, 2, slot, f"BRA {slot} 1 prompt={reused + new} reused={reused} "
                                    f"read_ms={1000 * (end - start):.1f} wait_ms=0.0 stage_ms=0.0"))
            spans.append(("flat", start, end, new))
            continue
        sch = schedule(r)
        spans.append(("pipe", sch))
        pts = []
        for s, e, c, p, n in sch:
            lb, nl = CARDS[c]
            for li in range(nl):                            # a host point after each layer pass of this card
                pts.append((s + (e - s) * (li + 1) / nl, 0, c, p, n, li))
            if c == len(CARDS) - 1:
                pts.append((e, 1, c, p, n, nl))             # the last card's chunk end: report_full + BRP
        pts.sort()
        prog, last = ReadProgress(reused, reused + new, LAYERS, chunk_end), None
        for t, kind, c, p, n, li in pts:
            ms = 1000.0 * (t - start)
            if kind == 1:
                prog.report_full(reused + p + n)
                ev.append((t, 1, slot, f"BRP {slot} {reused + p + n} {reused + new} {ms:.0f} "
                                       f"{1000.0 * (p + n) / max(ms, 1e-9):.1f} new_read={p + n} read_ms={ms:.1f} "
                                       f"stage_ms=0.0"))
                continue
            lb, nl = CARDS[c]
            prog.report(lb, reused + p, li, nl, n)
            if last is None or t - last >= 0.230:           # rhb_slot's 230 ms gate
                last = t
                ev.append((t, 0, slot, f"RHB rid=0 stage=read done={prog.best} new={new} reused={reused} "
                                       f"pass={li}/{nl} ms={ms:.0f} stage_ms=0 pos0={reused + p} chunk={n} "
                                       f"slot={slot}"))
        ev.append((end, 2, slot, f"BRA {slot} 1 prompt={reused + new} reused={reused} read_ms={1000 * (end - start):.1f}"
                                 f" wait_ms=0.0 stage_ms=0.0"))
    ev.sort(key=lambda x: (x[0], x[1]))

    def true(t):
        tot = 0.0
        for sp in spans:
            if sp[0] == "flat":
                _, s, e, n = sp
                tot += n if t >= e else 0.0                 # (fast lane: no passes - its tokens land at its end)
                continue
            for s, e, c, p, n in sp[1]:
                f = 0.0 if t <= s else 1.0 if t >= e else (t - s) / (e - s)
                tot += n * CARDS[c][1] * f / LAYERS
        return tot
    return [(t, slot, line) for t, _k, slot, line in ev], true


def replay(reads=None, chunk_end=True, tick=1.0):
    """Feed the stream through the real driver + Service; sample _prefill_tok_s every `tick` s (the telemetry's
    pace).  Returns (times, series, truth per interval, the Service)."""
    from serve.frontend import ChatTemplate
    from serve.server import ByteTokenizer, MockEngine, RequestStat, Service, _qfn_engine_class
    reads = parse() if reads is None else reads
    lines, true = engine_lines(reads, chunk_end)
    tok = ByteTokenizer()
    root = Path(__file__).resolve().parents[1]
    svc = Service(MockEngine(tok, "x", max_context=4096), tok, ChatTemplate(root / "serve/chat_template.jinja"))
    svc.status.update(busy=True)
    cls = _qfn_engine_class()
    eng = cls.__new__(cls)
    eng._tls = threading.local()
    eng.slot_q = [queue.Queue() for _ in range(32)]
    eng.read_live = {"solo": None, "slots": {}}
    now = [lines[0][0] - 2.0]
    clock = unittest.mock.patch("serve.server.time.time", lambda: now[0])
    clock.start()
    try:
        starts = sorted((r[0], r[2]) for r in reads)
        si, active, gens, views, stats, ends = 0, {}, {}, {}, {}, []
        times, series, truth = [], [], []
        t_next = now[0] + tick

        def hooks(slot, st):                            # what run() installs on the engine thread's local
            tls = eng._tls
            tls.on_read_start = lambda: svc._read_start(st)
            tls.on_read = lambda n, ts=None, ex=False, pv=False, rms=None: svc._note_read(st, n, ts, ex, pv, rms)
            tls.on_hb = lambda d: svc._note_hb_safe(st, d)
            tls.read_leg_base = 0

        def advance(t):
            nonlocal t_next
            while t_next <= t:
                now[0] = t_next
                for e_t, st in list(ends):              # the answer starts, then the chat leaves a while later
                    if st.first_token is None and t_next >= e_t:
                        st.first_token = e_t
                    if t_next >= e_t + 3.0:
                        svc.running.discard(st)
                        ends.remove((e_t, st))
                series.append(svc._prefill_tok_s())
                truth.append(true(t_next) - true(t_next - tick))
                times.append(t_next)
                t_next += tick

        for t, slot, line in lines:
            while si < len(starts) and starts[si][0] <= t:
                advance(starts[si][0])
                now[0] = starts[si][0]
                st = RequestStat()
                st.started, st.at_engine, st.id = now[0], True, f"s{starts[si][1]}@{si}"
                svc.running.add(st)
                stats[starts[si][1]] = st
                si += 1
            advance(t)
            now[0] = t
            st = stats[slot]
            hooks(slot, st)
            if line.startswith("RHB "):
                eng._rhb(line)                          # (the pump parses before it routes)
            if slot not in gens:                        # the read's first line starts its admission wait
                eng.slot_q[slot].put(line)
                live = {"prompt_read": 0}
                gens[slot] = eng._admission_wait(slot, threading.Event(), live)
                try:
                    next(gens[slot])
                    views[slot] = live["q"]             # (the server's counting view over the slot's queue)
                except StopIteration:
                    gens.pop(slot)
            else:
                views[slot]._q.put(line)
                views[slot].get(timeout=0)              # (the view books the line exactly as the driver's get does)
            if line.startswith("BRA "):
                g = gens.pop(slot, None)
                if g is not None:
                    g.close()
                views.pop(slot, None)
                ends.append((t + 0.05, st))
        advance(lines[-1][0] + 5.0)
    finally:
        clock.stop()
    return times, series, truth, svc


class ProductionReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reads = parse()
        cls.t, cls.s, cls.true, cls.svc = replay(cls.reads)

    def test_the_fixture_is_the_real_window(self):
        self.assertEqual(len(self.reads), 83)
        self.assertEqual(max(r[3] for r in self.reads), 127435)
        self.assertGreater(sum(1 for a in self.reads for b in self.reads if a < b and a[1] > b[0]), 10)   # (overlap)

    def test_no_second_of_reading_shows_zero(self):
        """Every second in which the cards finished a real amount of the prompt (100+ tokens) samples > 0 - but the
        one a read STARTS in late: its first beat (~0.23 s in, done=0 at the first layer) lands in the next second."""
        zero = [(round(t - self.t[0]), round(tr)) for i, (t, v, tr) in enumerate(zip(self.t, self.s, self.true))
                if tr >= 100 and v <= 0 and not (i and self.true[i - 1] < 100 and self.s[i + 1] > 0)]
        self.assertEqual(zero, [])

    def test_the_series_follows_the_tokens_finished_each_second(self):
        """The per-second samples track the tokens actually finished: the total over the window is the same (every
        token booked once), and in the seconds of a pipelined read the samples stay within a beat of the truth - no
        end-of-read burst (a burst is a sample far above what the cards did in that second)."""
        self.assertAlmostEqual(sum(self.s), sum(self.true), delta=0.01 * sum(self.true))
        worst = max(v - tr for v, tr in zip(self.s, self.true))
        big = max(self.true)
        self.assertLess(worst, 0.35 * big, f"a sample {worst:.0f} tok/s above the second's own work")
        err = sum(abs(v - tr) for v, tr in zip(self.s, self.true)) / sum(self.true)
        self.assertLess(err, 0.2, f"mean relative error {err:.3f}")   # (the beats' cadence: 4 or 5 land in a second)

    def test_the_peak_is_the_highest_sample(self):
        peak = self.svc.totals["peak_prefill_engine"]["tok_s"]
        self.assertAlmostEqual(peak, round(max(self.s), 1), delta=0.11)


def main():
    old = "--old-engine" in sys.argv
    t, s, tr, svc = replay(chunk_end=not old)
    t0 = t[0]
    for a, v, x in zip(t, s, tr):
        if v or x:
            print(f"{a - t0:7.0f} s  graph {v:9.1f}  cards {x:9.1f}")
    print("sum graph", round(sum(s)), "sum cards", round(sum(tr)), "max graph", round(max(s), 1),
          "max cards", round(max(tr), 1), "peak_prefill_engine", (svc.totals.get("peak_prefill_engine") or {}).get("tok_s"),
          "peak_prefill", (svc.totals.get("peak_prefill") or {}).get("tok_s"))
    rd = [(a, v, x) for a, v, x in zip(t, s, tr) if x >= 100]
    print("reading seconds", len(rd), "of them graph 0:", sum(1 for _a, v, _x in rd if v <= 0),
          "graph > 1.5x cards:", sum(1 for _a, v, x in rd if v > 1.5 * x),
          "mean |err|/cards:", round(sum(abs(v - x) for _a, v, x in zip(t, s, tr)) / sum(tr), 3))


if __name__ == "__main__":
    main()
