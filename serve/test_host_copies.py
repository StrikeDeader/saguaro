"""serve/test_host_copies.py - several copies of one model behind one server (serve/host_copies.py), on CPU: the card
groups' configs, the routing rule over engines that are none, and the whole thing over `saguaro-model-toy`
(MODEL_HOST_TEST_TOY, as serve/test_model_host.py): affinity, a move, a copy that dies, a restart, the server's pages.

    MODEL_HOST_TEST_TOY=<build>/saguaro-model-toy python -m unittest serve.test_host_copies -v
"""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import host_copies as hc, model_host  # noqa: E402
from serve.test_model_host import HAVE_SERVER, TOY, free_port, run, toy_greedy  # noqa: E402


def setUpModule():
    hc.RESTART_PAUSE_S = 0.0


class ConfigsTest(unittest.TestCase):
    def test_each_copy_sees_its_own_cards(self):
        cfg = {"devices": [0, 1, 2, 3], "numa": [0, 0, 1, 1], "p2p": [[0, 1], [2, 3]], "copies": [[0, 1], [2, 3]],
               "session_dir": "/s", "log": "/l/engine.log", "parallel": 4}
        a, b = hc.copy_configs(cfg, [4, 5, 6, 7])
        self.assertEqual((a["gpu"], a["devices"], a["numa"], a["p2p"]), ([4, 5], [0, 1], [0, 0], [[0, 1]]))
        self.assertEqual((b["gpu"], b["devices"], b["numa"], b["p2p"]), ([6, 7], [0, 1], [1, 1], [[0, 1]]))
        self.assertEqual((a["session_dir"], b["session_dir"]), ("/s/copy-0", "/s/copy-1"))
        self.assertEqual((a["log"], b["log"]), ("/l/engine.log", "/l/engine.copy-1.log"))
        self.assertEqual((b["parallel"], b["keep"]), (4, 32))
        args = model_host.host_args({**b, "exe": "x", "pack": "p"})
        self.assertEqual(args[args.index("--copies") + 1], "2")
        # no "gpu" key: the device numbers as they are
        self.assertEqual([c["devices"] for c in hc.copy_configs({"copies": [[1], [0, 2]]}, [])], [[1], [0, 2]])

    def test_refusals(self):
        for bad in ([], [[]], [0, 1], [["a"]], [[-1]], [[True]]):
            with self.assertRaisesRegex(ValueError, "a list of card groups"):
                hc.copy_configs({"copies": bad, "devices": [0, 1]}, [])

        def refused(why, copies, gpus=(), here=None, **kw):
            with self.assertRaisesRegex(ValueError, why):
                hc.HostCopies({"copies": copies, "parallel": 1, **kw}, gpus=gpus, here=here, make=NoEngine)
        refused("card 1 twice", [[0, 1], [1, 2]])
        refused("card 0 twice", [[0, 0]])
        refused("card 7, which is not one of \"devices\"", [[0], [7]], devices=[0, 1])
        refused("card 2, but \"gpu\" lists 2", [[0], [2]], gpus=[4, 5])
        refused("\"gpu\" lists card 4 twice", [[0], [1]], gpus=[4, 4])
        refused("needs GPU 3, which this machine does not have", [[0, 1], [2, 3]], here={0, 1, 2})
        refused("needs GPU 9", [[0], [1]], gpus=[0, 9], here={0, 1})
        hc.HostCopies({"copies": [[0], [1]], "parallel": 1}, gpus=[2, 3], here={0, 1, 2, 3}, make=NoEngine)

    def test_the_cards_of_this_machine(self):
        from unittest import mock
        from serve import models
        with mock.patch.object(models, "machine_gpus", lambda b: [{"index": 0}, {"index": 2}]), \
                mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "5,6,7"}):
            self.assertEqual(hc.cards_here({}, []), {0, 1, 2})        # (the engine numbers what it is shown)
            self.assertEqual(hc.cards_here({}, [0]), {0, 2})          # ("gpu" numbers the machine's)
            self.assertIsNone(hc.cards_here({"backend": "metal"}, []))
        with mock.patch.object(models, "machine_gpus", lambda b: []):
            self.assertIsNone(hc.cards_here({}, [0]))

    def test_without_a_session_dir_it_says_so_and_runs(self):
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            e = hc.HostCopies({"copies": [[0], [1]], "parallel": 1}, make=NoEngine)
        self.assertTrue(e.alive())
        self.assertEqual([ln for ln in out.getvalue().splitlines() if "session_dir" in ln],
                         ['[saguaro] "copies" without "session_dir": the chats are not saved; name a folder there to keep '
                          'them over a restart'])

    def test_one_engine_is_as_before(self):
        self.assertNotIn("--copies", model_host.host_args({"exe": "x", "pack": "p"}))


class NoEngine:
    """An engine that only says what it is."""
    def __init__(self, cfg, *a, **kw):
        self.multi, self.max_context = cfg["parallel"], cfg.get("ctx", 100000)
        self.info = {"conv_identity": "m", "conv_cell_bytes": 4000, **cfg.get("facts", {})}
        self.args, self.proc, self.up = [], self, True

    def alive(self):
        return self.up

    def close(self):
        self.up = False


class Fake(NoEngine):
    """An engine whose answers a test steers: `go` lets them end, `dies` ends the process at the next request (after
    `says` tokens), `load` blocks a start until it is set."""
    def __init__(self, cfg, *a, started=None, died=RuntimeError, tls=None, load=None, **kw):
        super().__init__(cfg)
        self.Died, self.tls, self.started, self.load = died, tls, started, load
        self.fail = None                              # (an Event: set, the running requests' step fails)
        self.fail_msg = "decode: no"                  # (the failed step's kind: `prefill:` ends one row, `decode:` every live one)
        self.go, self.dies, self.says, self.ran, self.closed, self.aborted = threading.Event(), False, 0, [], 0, False
        self._load()

    def _load(self):
        self.up, self.aborted = True, False           # (a new process)
        if self.started:
            self.started(self)
        while self.load is not None and not self.load.wait(0.01):
            if self.aborted:
                break
        if self.aborted:
            self.up = False
            raise RuntimeError("ended during its load")

    def restart(self):
        self._load()

    def abort(self):
        self.aborted = True

    def close(self):
        self.up = False
        self.closed += 1

    def exit_code(self):
        return None if self.up else -9

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.ran.append(ids[0])
        self.tls.last = {}
        if self.dies:
            for k in range(self.says):
                yield k + 1
            self.up = self.dies == "slowly"           # (it was told to stop: it still writes its chats)
            raise self.Died("the model host stopped" if self.up else "the model host is gone")
        yield None
        while not self.go.wait(0.01) and not cancel.is_set():
            if not self.up:
                raise self.Died("the model host is gone")
            if self.fail is not None and self.fail.is_set():
                raise self.Died(f"the model host failed a step: {self.fail_msg}")
            yield None
        yield 5
        yield 6


class Gone(RuntimeError):
    pass


class FiguresTest(unittest.TestCase):
    """copies-figures-141 step 1: the totals (HostCopies.info) sum the copies' ledgers and flags, and
    copies_view keeps each copy's own ledger and flag; step 2's waiting sits beside them in copies_view."""

    class PerCopy(NoEngine):
        def __init__(self, cfg, *a, **kw):
            super().__init__(cfg, *a, **kw)
            if cfg["devices"] == [0]:      # (each copy numbers its own devices from 0)
                self.info.update(mem="weights@0:100,kv@0:50", over_allocated=1, pin_failed=1,
                                 overallocation_short_host_bytes=100)
            else:
                self.info.update(mem="weights@0:200,kv@0:30", overallocation_short_host_bytes=50)

    def copies(self):
        return hc.HostCopies({"copies": [[0], [1]], "parallel": 1}, make=self.PerCopy)

    def test_info_sums_mem_and_shortfalls_and_takes_any_flag(self):
        e = self.copies()
        self.assertEqual(hc.mem_ledger.parse_report(e.info["mem"]),
                         {"0": {"weights": 300, "kv": 80}})
        self.assertEqual((e.info["over_allocated"], e.info["pin_failed"]), (1, 1))
        self.assertEqual(e.info["overallocation_short_host_bytes"], 150)
        self.assertEqual(e.info["copies"], 2)

    def test_copy_infos_and_copies_view_keep_each_copy(self):
        e = self.copies()
        self.assertEqual([i.get("mem") for i in e.copy_infos()],
                         ["weights@0:100,kv@0:50", "weights@0:200,kv@0:30"])
        view = e.copies_view()
        self.assertEqual([v["mem"] for v in view],
                         [{"0": {"weights": 100, "kv": 50}}, {"0": {"weights": 200, "kv": 30}}])
        self.assertEqual([v["over_allocated"] for v in view], [True, False])
        self.assertEqual([v["waiting"] for v in view], [0, 0])
        e.copies[1].queue.append(hc._Chat(10, 10))
        self.assertEqual([v["waiting"] for v in e.copies_view()], [0, 1])

    def test_one_copy_info_is_the_engine_facts_as_reported(self):
        e = hc.HostCopies({"copies": [[0]], "parallel": 1}, make=self.PerCopy)
        self.assertEqual(e.info["mem"], "weights@0:100,kv@0:50")
        self.assertEqual(e.info["overallocation_short_host_bytes"], 100)

    def test_the_copies_card_shows_each_copy_memory_and_over_allocation(self):
        text = (ROOT / "serve" / "web" / "monitor.js").read_text(encoding="utf-8")
        for needle in ("r.mem", "r.over_allocated", ">Memory<", ">Over-allocated<"):
            self.assertIn(needle, text)

    def test_the_copies_card_shows_waiting_per_copy(self):
        # (step 2: waiting was /health and /metrics only)
        text = (ROOT / "serve" / "web" / "monitor.js").read_text(encoding="utf-8")
        self.assertIn(">Waiting<", text)
        self.assertIn("${fmt(r.waiting)}", text)


class LifeTest(unittest.TestCase):
    """Deaths, waiting and unloading over steered engines."""

    def copies(self, load=None, **kw):
        return hc.HostCopies({"copies": [[0], [1]], "parallel": 2, **kw}, died=Gone,
                             make=lambda cfg, *a, **k: Fake(cfg, *a, load=load and load.get(cfg["devices"][0]), **k))

    def ask(self, e, first, n=10, rank=5):
        """A request in a thread; [its tokens or its error] once it has ended."""
        out, cancel = [], threading.Event()

        def go():
            try:
                out.append([t for t in e.generate([first] * n, 100, {"_rank": rank}, cancel) if t is not None])
            except Gone as x:
                out.append(x)
        t = threading.Thread(target=go, daemon=True)
        t.start()
        t.out, t.cancel = out, cancel
        return t

    def until(self, what, s=10):
        end = time.monotonic() + s
        while not what():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.005)

    def test_repeated_deaths_back_off_and_the_requests_run_elsewhere(self):
        e = self.copies()
        a, b = (c.engine for c in e.copies)
        a.dies, tried = True, []
        b.go.set()
        for k in range(6):                            # new chats: the empty copy 0 is the cheapest every time
            e.copies[1].chats.add(x := hc._Chat(10, 10 ** 6))
            before = len(a.ran)
            t = self.ask(e, 100 + k)
            t.join(10)
            e.copies[1].chats.discard(x)
            self.assertEqual(t.out, [[5, 6]])         # (no client sees it)
            tried.append(len(a.ran) - before)
            if k == 0:                                # after the first death it is started again at once
                self.until(lambda: e.copies[0].up())
            self.assertFalse(e.copies[0].reviving and k)
        self.assertEqual(tried, [1, 1, 0, 0, 0, 0])   # and after the second not before RETRY_S
        c = e.copies[0]
        self.assertAlmostEqual(c.retry_at - time.monotonic(), hc.RETRY_S, delta=5)
        self.assertEqual(e.copies_view()[0]["state"], "down")
        self.assertIn("exit code -9", e.copies_view()[0]["error"])
        waits = []
        for _ in range(7):
            waits.append(c.fell())
        self.assertEqual(waits, [60, 120, 240, 480, 600, 600, 600])
        c.falls = [time.monotonic() - hc.FALLS_S - 1] * 5
        self.assertEqual(c.fell(), 0)                 # (an hour later it is a first one again)

    def test_a_copy_told_to_stop_is_one_death(self):
        e = self.copies()
        a, b = (c.engine for c in e.copies)
        a.dies = "slowly"
        b.go.set()
        t = self.ask(e, 1)
        t.join(10)
        self.assertEqual(t.out, [[5, 6]])
        self.until(lambda: e.copies[0].up())          # started again at once, its end awaited first
        self.assertEqual((len(e.copies[0].falls), e.copies[0].starts, a.up), (1, 2, True))

    def test_a_request_with_an_answer_begun_ends_with_the_error(self):
        e = self.copies()
        a, b = (c.engine for c in e.copies)
        a.dies, a.says = True, 2
        b.go.set()
        t = self.ask(e, 1)
        t.join(10)
        self.assertIsInstance(t.out[0], Gone)
        self.assertEqual(b.ran, [])

    def test_a_request_that_ends_two_copies_is_not_tried_a_third_time(self):
        e = hc.HostCopies({"copies": [[0], [1], [2]], "parallel": 2}, died=Gone, make=Fake)
        for c in e.copies:
            c.engine.dies = True
        t = self.ask(e, 1)
        t.join(10)
        self.assertIsInstance(t.out[0], Gone)
        self.assertEqual(sum(len(c.engine.ran) for c in e.copies), 2)

    def test_a_failed_step_keeps_the_copy_but_not_its_place(self):
        e = self.copies()
        c = e.copies[0]
        c.fell()
        self.assertEqual(e.choose(hc._ids([1] * 9), 5)[0].k, 0)
        c.fell()
        self.assertEqual(e.choose(hc._ids([1] * 9), 5)[0].k, 1)
        e.copies[1].engine.up = False
        self.assertEqual(e.choose(hc._ids([1] * 9), 5)[0].k, 0)   # (better than none)

    def test_one_failed_step_of_many_chats_is_one_fault(self):
        e = hc.HostCopies({"copies": [[0], [1]], "parallel": 8}, died=Gone, make=Fake)
        a, b = (c.engine for c in e.copies)
        c = e.copies[0]
        b.go.set()
        ids = hc._ids([1] * 9)
        c.held.append(hc._Held(ids))
        for fault in range(1, 3):
            a.fail = threading.Event()
            for x in e.copies[1].chats:
                e.copies[1].chats.discard(x)
            e.copies[1].chats.add(x := hc._Chat(10, 10 ** 7))
            c.retry_at = 0.0
            ts = [self.ask(e, 1, n=9 + k) for k in range(1, 7)]   # (a decode failure ends every live row: a shared
            self.until(lambda: len(c.chats) == 6)                  #  fault, so each runs once more on the other copy)
            a.fail.set()
            for t in ts:
                t.join(10)
                self.assertEqual(t.out, [[5, 6]])
            e.copies[1].chats.discard(x)
            self.assertEqual(len(c.falls), fault)
        self.assertTrue(c.up())
        self.assertFalse([h for h in c.held if h.serves(hc._ids([1] * 30))])   # the lost chat is not listed any more

    def test_a_prefill_failure_is_refused_not_tried_on_the_next_copy(self):
        e = self.copies()
        a, b = (c.engine for c in e.copies)
        a.fail, a.fail_msg = threading.Event(), "prefill: no"   # (one row only: this prompt ended copy 0's run)
        a.fail.set()
        b.go.set()
        with self.assertRaisesRegex(ValueError, "failed a step.*not tried on another copy"):
            list(e.generate([1] * 9, 9, {}, threading.Event()))
        self.assertEqual(b.ran, [])                       # (the prompt that ended copy 0 is not tried on copy 1)
        self.assertTrue(e.copies[0].up())                 # (the copy goes on: it was the prompt, not the copy)
        a.fail.clear()
        a.go.set()
        self.assertEqual([t for t in e.generate([1] * 9, 9, {}, threading.Event()) if t is not None], [5, 6])

    def test_a_decode_failure_is_tried_once_more_on_the_next_copy(self):
        e = self.copies()
        a, b = (c.engine for c in e.copies)
        a.fail = threading.Event()                        # (the default fail_msg: decode, every live row)
        a.fail.set()
        b.go.set()
        self.assertEqual([t for t in e.generate([1] * 9, 9, {}, threading.Event()) if t is not None], [5, 6])
        self.assertEqual((a.ran, b.ran), ([1], [1]))       # (once on each, not refused)
        self.assertTrue(e.copies[0].up())
        self.assertEqual(len(e.copies[0].falls), 1)        # (one fault, as for many chats in one step)

    def test_a_wait_ends_at_the_clients_deadline(self):
        class Late(RuntimeError):
            pass
        e = hc.HostCopies({"copies": [[0]], "parallel": 1}, died=Gone, expired=Late, make=Fake)
        t = self.ask(e, 1)
        self.until(lambda: e.copies[0].engine.ran == [1])
        cancel = threading.Event()
        cancel._strata_queue_deadline = time.monotonic() + 0.7
        t0 = time.monotonic()
        with self.assertRaises(Late):
            list(e.generate([2] * 9, 9, {}, cancel))
        self.assertLess(time.monotonic() - t0, 3)
        self.assertEqual((e._waiting, e.copies[0].engine.ran), ([], [1]))
        e.copies[0].engine.go.set()
        t.join(10)
        self.assertEqual(list(x for x in e.generate([3] * 9, 9, {}, cancel) if x), [5, 6])   # (a free row: no wait)

    def test_the_second_try_keeps_its_turn_and_may_come_back(self):
        e = self.copies()
        a, b = e.copies
        ids, now = hc._ids([1] * 9), time.monotonic()
        self.assertEqual(e.choose(ids, 9, not_on=(a, a.starts))[0].k, 1)
        b.engine.up = False
        self.assertEqual(e.choose(ids, 9, not_on=(a, a.starts))[0].k, 0)      # (none else)
        b.engine.up = True
        b.chats.update(hc._Chat(9, 0) for _ in range(2))
        gone = a, a.starts
        a.starts += 1
        self.assertEqual(e.choose(ids, 9, not_on=gone)[0].k, 0)               # (started again since)
        old, new = hc._Wait(ids, 9, 5, None, now - 30), hc._Wait(ids, 9, 5)
        self.assertLess(old.turn(time.monotonic()), new.turn(time.monotonic()))

    def test_the_move_key_is_no_text(self):
        for v, on in ((True, True), ("false", False), ("true", False), (1, False), (None, False)):
            self.assertIs(hc.HostCopies({"copies": [[0]], "parallel": 1, "copies_move": v}, make=NoEngine).move, on)

    def test_a_short_stop_timeout_is_said(self):
        e = self.copies()
        for c in e.copies:
            c.engine.info.update(conv_room_tokens=1000000, conv_cell_bytes=4000)
        self.assertIn("120 s) is shorter", e._stop_note(("llama-swap.service", 120.0)))   # 8 GB at 100 MB/s x 1.5 + 5
        self.assertIsNone(e._stop_note(("llama-swap.service", 126.0)))

    def test_a_waiting_request_takes_the_first_free_row(self):
        load = {1: threading.Event()}
        load[1].set()
        e = self.copies(load)
        a, b = (c.engine for c in e.copies)
        load[1].clear()
        b.up = False                                  # copy 1 has died and loads again
        ts = [self.ask(e, k) for k in range(1, 5)]
        self.until(lambda: len(a.ran) == 2 and len(e.copies[0].queue) == 2)
        self.assertEqual([x["waiting"] for x in e.copies_view()], [2, 0])
        time.sleep(0.1)
        self.assertEqual((len(a.ran), len(b.ran)), (2, 0))
        load[1].set()                                 # it is back: the two run there, copy 0's answers still go on
        self.until(lambda: len(b.ran) == 2)
        self.assertEqual((len(a.ran), e.copies[0].queue, e._waiting), (2, [], []))
        a.go.set(), b.go.set()
        for t in ts:
            t.join(10)
            self.assertEqual(t.out, [[5, 6]])
        self.assertEqual([len(c.chats) for c in e.copies], [0, 0])

    def test_waiting_goes_by_rank_then_arrival_and_can_be_stopped(self):
        e = hc.HostCopies({"copies": [[0]], "parallel": 1}, died=Gone, make=Fake)
        a = e.copies[0].engine
        ts = [self.ask(e, 1)]
        self.until(lambda: a.ran == [1])
        seen = 0
        for first, rank in ((2, 5), (3, 5), (4, 8), (6, 5)):
            ts.append(self.ask(e, first, rank=rank))
            # (copies-rank-room: the rank-8 waiter is sent on at once, past the running rank-5 chat)
            seen += rank != 8
            self.until(lambda: a.ran == [1, 4] if rank == 8 else len(e._waiting) == seen)
        ts[2].cancel.set()                            # (the one that starts with 3)
        ts[2].join(10)
        self.assertEqual((ts[2].out, len(e._waiting)), ([[]], 2))   # (the rank-8 one is already on the host)
        a.go.set()
        for t in ts:
            t.join(10)
        self.assertEqual(a.ran, [1, 4, 2, 6])

    def test_a_rank_is_clamped_to_0_to_9(self):
        for rank, want in ((-3, 0), (0, 0), (5, 5), (9, 9), (12, 9)):
            self.assertEqual(hc._Chat(10, 10, rank=rank).rank, want)
            self.assertEqual(hc._Wait(hc._ids([1] * 9), 9, rank).rank, want)
        self.assertEqual((hc._Chat(10, 10, rank="high").rank, hc._Wait(hc._ids([1] * 9), 9, True).rank), (5, 5))

    def test_a_higher_rank_waiter_is_sent_to_a_full_copy(self):
        e = hc.HostCopies({"copies": [[0], [1]], "parallel": 1}, died=Gone, make=Fake)
        for _ in range(2):                                # copy 0 full of lower-rank chats
            e.copies[0].chats.add(hc._Chat(10, 10, rank=2))
        e.copies[1].chats.add(hc._Chat(10, 10 ** 6))      # copy 1 busy reading: the rule names copy 0
        w = hc._Wait(hc._ids([1] * 9), 9, 9)
        e._waiting.append(w)
        e._place()
        self.assertTrue(w.placed.is_set())                # sent on, so the host sees it and pauses lower ranks
        self.assertEqual(len(e.copies[0].chats), 3)
        e.copies[0].chats = {hc._Chat(10, 10, rank=5)}
        w2 = hc._Wait(hc._ids([2] * 9), 9, 5)
        e._waiting.append(w2)
        e._place()
        self.assertFalse(w2.placed.is_set())
        self.assertEqual(len(e.copies[0].chats), 1)
        # (equal rank: queued on the copy `choose()` named - copy 0, not copy 1, which would pass the asserts above)
        self.assertEqual((len(e.copies[0].queue), e.copies[1].queue), (1, []))

    def test_a_chat_waits_for_its_copy_only_so_long(self):
        e = self.copies()
        e.answer_s = 10.0
        for c in e.copies:
            c.read_tok_s = 1000.0
        ids = hc._ids([7] * 21000)
        e.copies[0].held.append(hc._Held(ids[:-4000]))
        for _ in range(2):
            c = hc._Chat(100, 0)
            c.answering = True
            e.copies[0].chats.add(c)
        self.assertEqual(e.choose(ids, 1000, 0.0)[0].k, 0)    # 21 s of reading against one usual answer
        self.assertEqual(e.choose(ids, 1000, 16.0)[0].k, 1)   # (it did not come within 16 s)
        self.assertIsNone(e.choose(ids, 1000, 16.0)[3])       # read there, not moved

    def test_unload_ends_a_copy_that_is_loading(self):
        load = {0: threading.Event(), 1: threading.Event()}
        load[0].set()
        made = []

        def make(cfg, *a, **k):
            made.append(cfg["devices"][0])
            if made.count(1) == 1 and made[-1] == 1:  # (copy 1 fails at the server's start)
                raise RuntimeError("no memory")
            return Fake(cfg, *a, load=load[cfg["devices"][0]], **k)
        e = hc.HostCopies({"copies": [[0], [1]], "parallel": 2}, died=Gone, make=make)
        self.assertIsNone(e.copies[1].engine)
        e.copies[1].retry_at = 0.0
        e._look_after()
        self.until(lambda: e.copies[1].born is not None)
        self.assertEqual(e.copies_view()[1]["state"], "starting")
        self.assertEqual(len(e.procs), 2)
        e.close()
        self.assertTrue(e.copies[1].born.aborted)
        self.assertFalse(e.copies[1].born.up)
        self.assertEqual([x["state"] for x in e.copies_view()], ["unloaded"] * 2)
        load[1].set()
        time.sleep(0.05)
        self.assertFalse(e.alive() or e.copies[1].up())
        e.restart()                                   # and the next start brings both
        self.assertEqual([x["state"] for x in e.copies_view()], ["ready"] * 2)
        self.assertEqual(e.copies[1].falls[1:], [])   # (what close() ended is no failure)

    def test_unload_before_the_process_is_there(self):
        e = self.copies()
        e.copies[0].engine.up = False
        gate, there = threading.Event(), threading.Event()

        def restart():
            there.set()
            gate.wait(10)
            e.copies[0].engine.load = threading.Event()   # (a load that would not end by itself)
            Fake.restart(e.copies[0].engine)
        e.copies[0].engine.restart = restart
        threading.Thread(target=e._again, args=(e.copies[0],), daemon=True).start()
        there.wait(10)
        t = threading.Thread(target=e.close, daemon=True)
        t.start()
        self.until(lambda: e._closed)
        gate.set()
        t.join(10)
        self.assertFalse(t.is_alive() or e.copies[0].engine.up)

    def test_the_log_is_the_failed_copys(self):
        def make(cfg, *a, **k):
            if cfg["devices"] == [1]:
                raise RuntimeError("it ended")
            return Fake(cfg, *a, **k)
        d = tempfile.mkdtemp()
        e = hc.HostCopies({"copies": [[0], [1]], "parallel": 2, "log": d + "/engine.log"}, died=Gone, make=make)
        self.assertEqual(e.copies_view()[1]["error"], f"it ended (its log: {d}/engine.copy-1.log)")
        with self.assertRaisesRegex(RuntimeError, "copy 0 .*engine.log"):
            hc.HostCopies({"copies": [[1]], "parallel": 2, "log": d + "/engine.log"}, make=make)
        e.copies[0].engine.dies = e.copies[0].engine.says = 1
        with self.assertRaises(Gone):
            list(e.generate([1] * 9, 9, {}, threading.Event()))
        self.assertIn(d + "/engine.log", e.death_note())
        self.assertIn("starts the copies again", e.death_note())

    def test_what_is_held_is_bounded_in_bytes(self):
        e = self.copies()
        c, big = e.copies[0], hc._ids([1] * 1000000)
        for k in range(30):
            c.held.append(hc._Held(big[:-4 * (k + 1)], at=float(k)))
            c.trim()
        self.assertLessEqual(sum(len(h.fed) for h in c.held), hc.MAX_HELD_BYTES)
        self.assertEqual((len(c.held), c.held[-1].at), (16, 29.0))

    def test_a_checkpoint_is_a_length(self):
        fed = hc._ids(range(1, 101))
        h = hc._Held.of_file((0, 0, fed, fed[:240]), "f")
        self.assertEqual(h.serves(fed + hc._ids([5])), 100)
        self.assertEqual(h.serves(fed[:240] + hc._ids([999, 998])), 60)
        self.assertEqual(h.serves(fed[:236] + hc._ids([999, 998])), 0)


class RuleTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def copies(self, **kw):
        e = hc.HostCopies({"copies": [[0], [1]], "parallel": 4, "session_dir": self.dir, "copies_move": True, **kw}, make=NoEngine)
        e.answer_s = 10.0
        for c in e.copies:
            c.read_tok_s = 1000.0
        return e

    def pick(self, e, n=1000, new=100, prompt=None):
        c, h, held, src = e.choose(hc._ids(prompt or [7] * n), new)
        return c.k, held, None if src is None else src.k

    def test_a_copy_that_loads_again_gets_no_chat(self):
        e, go = self.copies(), threading.Event()
        eng = e.copies[0].engine
        eng.up = False

        def restart():
            eng.up = True                             # (its process is there, the model is not)
            go.wait(20)
        eng.restart = restart
        t = threading.Thread(target=e._again, args=(e.copies[0],))
        t.start()
        while not eng.up:
            time.sleep(0.005)
        self.assertEqual([self.pick(e)[0] for _ in range(3)], [1, 1, 1])
        self.assertEqual([c["state"] for c in e.copies_view()], ["starting", "ready"])
        go.set()
        t.join(20)
        self.assertEqual([c["state"] for c in e.copies_view()], ["ready", "ready"])
        self.assertEqual(self.pick(e)[0], 0)

    def hold(self, e, k, n, **kw):
        e.copies[k].held.append(hc._Held(hc._ids([7] * n), at=time.monotonic(), **kw))

    def load(self, e, k, n=1, size=1000, unread=0):
        for _ in range(n):
            c = hc._Chat(size, unread)
            c.answering = not unread
            e.copies[k].chats.add(c)

    def test_a_read_with_pictures_does_not_teach_the_read_speed(self):
        class Slow(NoEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                tls.last = {"prompt_tokens": len(ids), "prompt_ms": 100000.0, "reused": 0}
                yield 5
        tls = None
        for pictures, speed in ("pic.img1", 1000.0), (None, 510.0):
            e = hc.HostCopies({"copies": [[0]], "parallel": 4, "session_dir": self.dir}, make=Slow)
            tls = e._tls
            e.copies[0].read_tok_s = 1000.0
            list(e.generate([7] * 2000, 4, {}, threading.Event(), embeddings=pictures))
            self.assertAlmostEqual(e.copies[0].read_tok_s, speed)

    def test_a_new_chat_goes_to_the_least_busy(self):
        e = self.copies()
        self.assertEqual(self.pick(e), (0, 0, None))
        self.load(e, 0)
        self.assertEqual(self.pick(e), (1, 0, None))
        self.load(e, 1, unread=9000)                  # 9 s of reading there against a chat answering here
        self.assertEqual(self.pick(e), (0, 0, None))

    def test_equal_copies_fill_evenly(self):
        e = self.copies()
        self.hold(e, 0, 50000)                        # (a longer one: it serves none of this prompt)
        self.assertEqual(self.pick(e), (1, 0, None))

    def test_a_chat_stays_with_its_copy(self):
        e = self.copies()
        self.hold(e, 1, 900)
        self.load(e, 1)                               # 3.5 s slower there, a move costs less than the margin saves
        self.hold(e, 0, 400)
        self.assertEqual(self.pick(e, n=1000)[0], 0)
        e.copies[1].chats.clear()
        self.assertEqual(self.pick(e, n=1000), (1, 900, None))

    def test_no_chat_moves_unless_the_config_says_so(self):
        e = self.copies(copies_move=False)
        self.hold(e, 0, 20000)
        self.load(e, 0, 3)
        self.assertEqual(self.pick(e, n=21000), (0, 20000, None))   # 11.5 s there against 21 s of reading
        self.load(e, 0, 1)
        self.assertEqual(self.pick(e, n=21000), (1, 0, None))       # 25 s: read on the other, not taken over
        e.copies[0].engine.up = False
        self.assertEqual(self.pick(e, n=21000), (1, 0, None))
        d = hc.HostCopies({"copies": [[0]], "parallel": 1}, make=NoEngine)
        self.assertFalse(d.move)

    def test_a_small_gain_moves_nothing(self):
        e = self.copies()
        self.hold(e, 1, 900)
        self.load(e, 1)
        e.answer_s = 2.0                              # beside one chat: 0.7 s, under MARGIN_S
        self.assertEqual(self.pick(e), (1, 900, None))

    def test_a_loaded_copy_hands_its_chat_over(self):
        e = self.copies()
        self.hold(e, 0, 20000)
        self.load(e, 0, 3)
        self.assertEqual(self.pick(e, n=21000), (1, 20000, 0))

    def test_without_a_folder_the_prompt_is_read_again_only_when_that_is_cheaper(self):
        e = self.copies(session_dir=None)
        self.hold(e, 0, 20000)
        self.load(e, 0, 3)                            # 10.5 s beside them; 20 s to read it again
        self.assertEqual(self.pick(e, n=21000), (0, 20000, None))
        self.load(e, 0, 1)                            # no row free: 10 s more
        self.assertEqual(self.pick(e, n=21000), (1, 0, None))

    def test_another_layouts_state_is_not_moved(self):
        e = self.copies()
        e.copies[1].engine.info["conv_identity"] = "other"
        self.hold(e, 0, 20000)
        self.load(e, 0, 3)
        self.assertEqual(self.pick(e, n=21000), (0, 20000, None))

    def test_room(self):
        e = self.copies(facts={"conv_room_tokens": 50000})
        self.hold(e, 0, 20000)
        self.load(e, 0, 1, size=40000)
        self.assertEqual(self.pick(e, n=21000), (1, 20000, 0))
        # a window: each chat's K/V on the cards is at most that
        e = self.copies(facts={"conv_room_tokens": 50000, "conv_window_tokens": 8000})
        e.answer_s = 1.0
        self.hold(e, 0, 20000)
        self.load(e, 0, 1, size=40000)
        self.assertEqual(self.pick(e, n=21000), (0, 20000, None))

    def test_a_chat_too_long_for_one_copy(self):
        e = self.copies()
        e.copies[0].engine.max_context = 8000
        self.assertEqual(e.max_context, 100000)
        self.assertEqual(self.pick(e, n=9000)[0], 1)
        self.load(e, 1, 4)
        self.assertEqual(self.pick(e, n=9000)[0], 1)

    def test_a_shared_opening_counts_and_does_not_leave(self):
        e = self.copies()
        e.copies[1].held.append(hc._Held(hc._ids([7] * 5000), root=True))
        self.assertEqual(self.pick(e, n=6000), (1, 5000, None))
        self.load(e, 1, 2)                            # 7 s against 5 s of reading it
        self.assertEqual(self.pick(e, n=6000), (0, 0, None))

    def test_a_copy_that_is_down(self):
        e = self.copies()
        self.hold(e, 0, 20000, file="/s/x.sgcv")
        e.copies[0].engine.up = False
        self.assertEqual(self.pick(e, n=21000), (1, 20000, 0))
        e.copies[1].engine.up = False
        self.assertIsNone(e.choose(hc._ids([1, 2]), 5))

    def test_a_copy_that_does_not_start(self):
        tries = []

        def make(cfg, *a, **kw):
            if cfg["devices"] == [1]:
                tries.append(1)
                raise RuntimeError("no memory")
            return NoEngine(cfg)
        e = hc.HostCopies({"copies": [[0], [1]], "parallel": 4}, make=make)
        self.assertTrue(e.alive())
        self.assertEqual([r["state"] for r in e.copies_view()], ["ready", "down"])
        self.assertEqual(e.copies_view()[1]["error"], "no memory")          # (no log to name)
        self.assertEqual(self.pick(e)[0], 0)
        e._look_after()                               # not again at once
        time.sleep(0.05)
        self.assertEqual(len(tries), 1)
        self.assertGreater(e.copies[1].retry_at, time.monotonic() + hc.RETRY_S - 5)
        e.copies[1].retry_at = 0.0
        e._look_after()
        time.sleep(0.2)
        self.assertEqual(len(tries), 2)
        with self.assertRaises(RuntimeError):         # none starts: the load fails
            hc.HostCopies({"copies": [[1]], "parallel": 4}, make=make)

    def test_the_opening_is_found_as_the_host_finds_it(self):
        e = self.copies(prompt_cache_root=4)
        e.root_token = 9
        root = lambda ids: len(e._root(hc._ids(ids))) // 4  # noqa: E731
        self.assertEqual(root([9, 1, 5, 5, 9, 1, 5, 9, 2, 5]), 7)      # (two turns of one role)
        self.assertEqual(root([0, 9, 1, 5, 5, 9, 2, 5]), 5)            # (a BOS)
        self.assertEqual(root([5, 5, 5, 5, 5, 9, 2, 5]), 5)            # (an opening before the first turn)
        self.assertEqual(root([9, 1, 9, 2, 5]), 0)                     # (too short to keep)
        self.assertEqual(root([9, 1, 5, 5, 5, 5]), 0)


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class ToyCopiesTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def engine(self, copies=2, **kw):
        cfg = {"engine": "model-host", "exe": TOY, "pack": "toy", "family": "toy", "parallel": 2, "draft": 3,
               "copies": [[k] for k in range(copies)], "session_dir": str(self.dir / "s"),
               "log": str(self.dir / "engine.log"), **kw}
        if not copies:
            del cfg["copies"]
            e = model_host.ModelHostEngine(cfg, log_path=cfg["log"])
            hc.adopt_strays(cfg["session_dir"], [(None, e)])
        else:
            e = hc.HostCopies(cfg, make=self.on_device_0, died=Gone)
        self.addCleanup(e.close)
        return e

    @staticmethod                                     # (the toy has one device: every copy is given it)
    def on_device_0(cfg, *a, **kw):
        return model_host.ModelHostEngine({**cfg, "devices": [0]}, *a, **kw)

    def files(self, k):
        return sorted(p.name for p in (self.dir / "s" / f"copy-{k}").glob("*.sgcv"))

    def open_chat(self, e, prompt, n=3000):
        """A chat in the middle of its answer (left there until closed)."""
        g = e.generate(prompt, n, {}, threading.Event())
        self.assertEqual(next(t for t in g if t is not None), toy_greedy(prompt, 1)[0])
        self.addCleanup(g.close)
        return g

    def where(self, e):
        return [len(c.chats) for c in e.copies]

    def test_spread_affinity_cancel(self):
        e = self.engine()
        self.assertEqual((e.multi, e.family, len(e.procs)), (4, "toy", 2))
        chats = [list(range(10 * k + 1, 10 * k + 30)) for k in range(4)]
        open_ = [self.open_chat(e, p) for p in chats]
        self.assertEqual(self.where(e), [2, 2])
        for g in open_:
            g.close()
        self.assertEqual(self.where(e), [0, 0])
        # three turns each, at once: every follow-up finds its state
        out = {}

        def talk(k):
            h = [200 + k] * (5 + k)
            for turn in range(3):
                r = run(e, h, 20)
                out[k, turn] = (r == toy_greedy(h, 20), e.last["reused"], len(h))
                h = h + r + [3, 4]
        ts = [threading.Thread(target=talk, args=(k,)) for k in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        for (k, turn), (same, reused, n) in out.items():
            self.assertTrue(same)
            self.assertEqual(reused, n - 3 if turn else 0, (k, turn))
        self.assertEqual(len(out), 12)
        cancel, got = threading.Event(), 0
        for t in e.generate([1, 2, 3], 100000, {}, cancel):
            got += t is not None
            if got == 5:
                cancel.set()
        self.assertLess(got, 100000)
        self.assertEqual(self.where(e), [0, 0])
        v = e.copies_view()
        self.assertEqual([r["state"] for r in v], ["ready", "ready"])
        self.assertEqual(sum(r["requests"] for r in v), 17)

    def test_a_move_changes_the_owner(self):
        e = self.engine(copies_move=True)
        h = list(range(1, 60))
        r = run(e, h, 10)
        self.assertEqual(e.copies[0].requests, 1)
        h = h + r + [5, 5]
        busy = [self.open_chat(e, [100 + k] * 9) for k in range(3)]
        self.assertEqual(self.where(e), [1, 2])
        for g in busy:
            g.close()
        keep = self.open_chat(e, [90] * 200)          # (the emptier copy: 1 holds two short ones ... either)
        k = self.where(e).index(1)
        e.copies[1 - k].held, held = [], [x for c in e.copies for x in c.held if x.serves(hc._ids(h))]
        self.assertEqual(len(held), 1)
        if k == 1:                                    # (make copy 0, the chat's, the busy one)
            keep.close()
            e.copies[0].chats.add(hc._Chat(10, 10 ** 6))
        e.copies[0].held = held
        r = run(e, h, 10)
        self.assertEqual(r, toy_greedy(h, 10))
        self.assertEqual(e.last["reused"], len(h) - 3)
        self.assertEqual((e.moves, e.copies[1].moved_in), (1, 1))
        self.assertEqual(self.files(0), [])
        self.assertEqual(len(self.files(1)), 1)
        # and on from there, on its new copy
        h = h + r + [6]
        self.assertEqual(run(e, h, 4), toy_greedy(h, 4))
        self.assertEqual(e.last["reused"], len(h) - 2)
        self.assertEqual(e.moves, 1)

    def test_one_copy_dies(self):
        e = self.engine(save_delay=0)
        h = list(range(1, 60))
        h += run(e, h, 10) + [5, 5]
        end = time.monotonic() + 10
        while not self.files(0) and time.monotonic() < end:
            time.sleep(0.05)
        self.assertEqual(len(self.files(0)), 1)
        old, out = e.copies[0].engine.proc, {}
        os.kill(old.pid, signal.SIGSTOP)              # (the toy answers faster than a test can kill it)

        def ask(k):
            try:
                out[k] = run(e, [7 + k] * 20, 30)
            except Gone as x:
                out[k] = x
        e.copies[1].chats.add(x := hc._Chat(10, 10 ** 6))
        t = threading.Thread(target=ask, args=(0,))
        t.start()
        while self.where(e) != [1, 1]:
            time.sleep(0.01)
        e.copies[1].chats.discard(x)
        ask(1)                                        # the other copy answers beside the one that hangs
        self.assertEqual(out[1], toy_greedy([8] * 20, 30))
        old.kill()
        t.join(20)
        self.assertEqual(out[0], toy_greedy([7] * 20, 30))   # (it had no answer yet: it ran on the other copy)
        self.assertTrue(e.alive())
        self.assertEqual(run(e, h, 6), toy_greedy(h, 6))     # (read again there, or found by the one started again)
        end = time.monotonic() + 20
        while not e.copies[0].up() and time.monotonic() < end:
            time.sleep(0.05)
        self.assertTrue(e.copies[0].up())
        self.assertIsNot(e.copies[0].engine.proc, old)
        self.assertEqual([x["starts"] for x in e.copies_view()], [2, 1])
        e.copies[1].chats.add(x := hc._Chat(10, 10 ** 6))
        run(e, h + [4], 6)                            # what it had saved is still its own
        self.assertGreaterEqual(e.last["reused"], len(h) - 3)
        e.copies[1].chats.discard(x)

    def test_a_copy_dies_during_its_load(self):
        slow = self.dir / "slow"
        exe = self.dir / "host.sh"
        exe.write_text(f'#!/bin/bash\n[ -e {slow} ] && exec sleep 60\nexec {TOY} "$@"\n')
        exe.chmod(0o755)
        e = self.engine(exe=str(exe))
        slow.touch()
        c = e.copies[0]
        c.engine.proc.kill()
        c.engine.proc.wait()
        self.assertEqual(run(e, [1] * 20, 9), toy_greedy([1] * 20, 9))
        end = time.monotonic() + 10
        while (not c.start_lock.locked() or c.born.proc.poll() is not None) and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual([x["state"] for x in e.copies_view()], ["starting", "ready"])
        time.sleep(0.2)
        c.born.proc.kill()                            # (the wrapper that sleeps: the engine is not there yet)
        while c.reviving and time.monotonic() < end:
            time.sleep(0.01)
        v = e.copies_view()[0]
        self.assertEqual((v["state"], v["starts"]), ("down", 1))
        self.assertIn("engine.log", v["error"])
        self.assertGreater(c.retry_at, time.monotonic() + hc.RETRY_S)
        for k in range(4):                            # the other serves meanwhile, and no start is tried
            self.assertEqual(run(e, [k + 2] * 20, 9), toy_greedy([k + 2] * 20, 9))
        self.assertFalse(c.reviving)
        slow.unlink()
        c.retry_at = 0.0
        run(e, [9] * 20, 2)
        end = time.monotonic() + 10
        while not c.up() and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual([x["state"] for x in e.copies_view()], ["ready"] * 2)

    def test_unload_lets_a_load_end(self):
        slow = self.dir / "slow"
        exe = self.dir / "host.sh"                    # (as the host: a SIGTERM is taken once the load is over)
        exe.write_text(f"#!/bin/bash\nif [ -e {slow} ]; then trap 'touch {self.dir}/told' TERM; for i in {{1..20}}; do sleep 0.1; done; "
                       f"[ -e {self.dir}/told ] && {{ touch {self.dir}/left; exit 0; }}; fi\nexec {TOY} \"$@\"\n")
        exe.chmod(0o755)
        e = self.engine(exe=str(exe))
        c = e.copies[0]
        slow.touch()
        c.engine.proc.kill()
        c.engine.proc.wait()
        e._look_after()
        end = time.monotonic() + 10
        while (not c.start_lock.locked() or c.born.proc.poll() is not None) and time.monotonic() < end:
            time.sleep(0.01)
        time.sleep(0.3)
        e.close()
        self.assertTrue((self.dir / "left").exists())  # (it left by itself: no SIGKILL)
        self.assertEqual([p.poll() is None for p in e.procs], [False, False])
        self.assertEqual([x["state"] for x in e.copies_view()], ["unloaded"] * 2)

    def test_a_pipe_that_is_gone_is_a_death(self):
        """The process ends between the look at it and the write to it: the healthy copy is asked."""
        e = self.engine()
        c = e.copies[0]
        real = c.engine.client.send_message

        def gone(name, fields=None):
            if name == "bgen":
                raise model_host.EngineGone("closed")
            return real(name, fields) if fields is not None else real(name)
        c.engine.client.send_message = gone
        self.assertEqual(run(e, [1] * 20, 9), toy_greedy([1] * 20, 9))
        self.assertEqual([x["requests"] for x in e.copies_view()], [1, 1])
        end = time.monotonic() + 10
        while not c.up() and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual((c.starts, len(c.falls)), (2, 1))

    def test_every_copy_dead_is_the_servers_restart(self):
        e = self.engine()
        for c in e.copies:
            c.engine.proc.kill()
            c.engine.proc.wait()
        self.assertFalse(e.alive())
        with self.assertRaises(Gone):
            run(e, [1, 2, 3], 4)
        e.restart()
        self.assertEqual(run(e, [1, 2, 3], 4), toy_greedy([1, 2, 3], 4))
        self.assertEqual(sum(c.up() for c in e.copies), 2)
        e.close()                                     # (an idle unload, and the start after it)
        self.assertEqual([x["state"] for x in e.copies_view()], ["unloaded"] * 2)
        self.assertFalse(e.alive())
        e.restart()
        self.assertTrue(e.alive())

    def test_no_session_dir(self):
        e = self.engine(session_dir=None)
        h = [3] * 40
        h = h + run(e, h, 5) + [4]
        self.assertEqual(run(e, h, 5), toy_greedy(h, 5))
        self.assertEqual(e.last["reused"], len(h) - 2)
        self.assertEqual(e.moves, 0)

    def test_saved_chats_across_starts(self):
        e = self.engine()
        hs = [[k + 1] * (30 + k) for k in range(4)]
        gs = [e.generate(h, 5, {}, threading.Event()) for h in hs]
        firsts = [next(t for t in g if t is not None) for g in gs]
        for k, g in enumerate(gs):
            hs[k] = hs[k] + [firsts[k]] + [t for t in g if t is not None] + [9]
        e.close()
        self.assertEqual((len(self.files(0)), len(self.files(1))), (2, 2))

        def all_found(e):
            for k, h in enumerate(hs):
                r = run(e, h, 5)
                self.assertEqual(r, toy_greedy(h, 5))
                self.assertEqual(e.last["reused"], len(h) - 2, k)
                hs[k] = h + r + [9]
            e.close()
        all_found(self.engine())
        all_found(self.engine(copies=0))              # one engine again: it takes the copies' files
        self.assertEqual(self.files(0) + self.files(1), [])
        all_found(self.engine(copies=3))              # and three take its
        self.assertEqual(list((self.dir / "s").glob("*.sgcv")), [])
        all_found(self.engine(copies=1))
        self.assertEqual(self.files(1) + self.files(2), [])

    def test_a_strangers_file_is_left_alone(self):
        d = self.dir / "s"
        d.mkdir()
        ident = b"another model"
        body = hc.MAGIC + len(ident).to_bytes(8, "little") + ident + bytes(8) + (1).to_bytes(8, "little") + bytes(4) + bytes(8)
        (d / "x.sgcv").write_bytes(body)
        (d / "y.sgcv").write_bytes(b"torn")
        self.assertEqual(hc.read_header(d / "x.sgcv")[1:], (0, bytes(4), b""))
        e = self.engine()
        self.assertTrue((d / "x.sgcv").exists() and (d / "y.sgcv").exists())
        e.copies[0].engine.take_in(d / "x.sgcv")      # (told to take it: refused, and it stands)
        self.assertEqual(run(e, [1, 2, 3], 4), toy_greedy([1, 2, 3], 4))
        self.assertTrue((d / "x.sgcv").exists())

    def test_same_names_do_not_overwrite(self):
        e = self.engine()
        a = e.copies[0].engine
        r = run(a, [1] * 30, 4)
        e.close()
        name = self.files(0)[0]
        other = self.dir / "s" / "copy-1" / name
        other.parent.mkdir(exist_ok=True)
        other.write_bytes((self.dir / "s" / "copy-0" / name).read_bytes())
        e = self.engine(copies=1)
        self.assertEqual(run(e, [1] * 30 + r + [2], 4), toy_greedy([1] * 30 + r + [2], 4))
        self.assertEqual(self.files(1), [])
        e.close()
        self.assertEqual(len(self.files(0)), 2)

    def test_send_out_refuses_a_running_chat(self):
        e = self.engine().copies[0].engine

        def out(ids):
            it = e.send_out(ids, 10)
            while True:
                try:
                    next(it)
                except StopIteration as s:
                    return s.value
        self.assertIsNone(out([44, 45]))
        refused = 0
        for k in range(1, 60):
            nxt = [k] * 30
            g = e.generate(nxt, 100000, {}, threading.Event())
            next(t for t in g if t is not None)
            path = out(nxt + toy_greedy(nxt, 1) + [5])
            if path is not None:                      # (the toy's 1,000 tokens take 50 ms: this one had ended)
                self.assertGreater(len(hc.read_header(path)[2]) // 4, 900)
            else:
                refused += 1
            g.close()
            if refused == 3:
                break
        self.assertEqual(refused, 3)
        run(e, [70] * 30, 4)
        self.assertTrue(Path(out([70] * 30 + toy_greedy([70] * 30, 4) + [5])).exists())


@unittest.skipUnless(TOY and Path(TOY).exists() and HAVE_SERVER, "no toy host, or no jinja2")
class ServerTest(unittest.TestCase):
    def test_the_server(self):
        d = Path(tempfile.mkdtemp())
        toy = d / "toy.sh"                            # (the toy has one device: both copies are given it)
        slow = d / "slow"
        toy.write_text(f'#!/bin/bash\nwhile [ -e {slow} ]; do sleep 0.1; done\nargs=("$@")\nfor i in "${{!args[@]}}"; do [ "${{args[$i]}}" = --devices ] && args[$((i+1))]=0; done\nexec {TOY} "${{args[@]}}"\n')
        toy.chmod(0o755)
        cfg = {"engine": "model-host", "exe": str(toy), "pack": "toy", "family": "toy", "parallel": 2, "draft": 2,
               "tokenizer": "bytes", "model_name": "toy-64", "log": str(d / "engine.log"), "copies": [[0], [1]],
               "session_dir": str(d / "s"), "idle_unload_s": 4, "max_context": 16384}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        log = open(d / "server.log", "wb")
        p = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"), "--port", str(port)],
                             stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                             env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_HOLD_DIR=str(d / "holds"), CUDA_VISIBLE_DEVICES="0,1"))
        self.addCleanup(log.close)
        bad = {**cfg, "copies": [[0], [0, 1]], "log": str(d / "bad.log")}
        (d / "bad.json").write_text(json.dumps(bad))
        r = subprocess.run([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "bad.json"), "--port", str(free_port()),
                            "--exit-on-fail"], capture_output=True, text=True, timeout=60, cwd=str(ROOT),
                           env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_HOLD_DIR=str(d / "holds"), CUDA_VISIBLE_DEVICES="0,1"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('"copies" names card 0 twice', r.stdout + r.stderr)
        self.assertFalse((d / "bad.log").exists())    # (no engine was started)
        self.addCleanup(p.kill)

        def get(path, body=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            c.request("POST" if body else "GET", path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
            r = c.getresponse()
            b = r.read()
            return r.status, b if path.endswith("prometheus") else json.loads(b)
        end = time.time() + 60
        while time.time() < end:
            try:
                if get("/health")[1].get("status") == "ok":
                    break
            except (OSError, ValueError):
                pass
            self.assertIsNone(p.poll(), (d / "server.log").read_text()[-3000:])
            time.sleep(0.2)
        h = get("/health")[1]
        self.assertEqual(h["capabilities"]["parallel"], 4)
        self.assertEqual([c["state"] for c in h["copies"]], ["ready", "ready"])

        def chat(text, n=24):
            s, r = get("/v1/chat/completions", {"model": "toy-64", "messages": [{"role": "user", "content": text}],
                                                "max_tokens": n, "temperature": 0})
            m = r["choices"][0]["message"] if s == 200 else {"content": json.dumps(r)}
            return s, (m.get("reasoning_content") or "") + (m.get("content") or "")
        out = {}
        ts = [threading.Thread(target=lambda k: out.__setitem__(k, chat(f"chat {k}", 200)), args=(k,)) for k in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual({s for s, _ in out.values()}, {200})
        m = get("/metrics")[1]
        self.assertEqual(sum(c["requests"] for c in m["copies"]), 8)
        self.assertEqual(m["totals"]["requests"], 8)
        prom = get("/metrics/prometheus")[1].decode()
        self.assertIn('saguaro_copy_up{copy="1"} 1', prom)
        self.assertIn("llamacpp:requests_processing 0", prom)
        # tool-calling chats, four at once, four turns each: every turn finds the one before it on its own copy
        tools = [{"type": "function", "function": {"name": "read", "description": "Reads a file.", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
        turns = {}

        def agent(k):
            msgs = [{"role": "system", "content": f"You are agent {k}."}, {"role": "user", "content": f"Read file {k}."}]
            for turn in range(4):
                s, r = get("/v1/chat/completions", {"model": "toy-64", "messages": msgs, "tools": tools, "max_tokens": 16,
                                                    "temperature": 0})
                u = r.get("usage") or {}
                turns[k, turn] = (s, u.get("prompt_tokens"), (u.get("prompt_tokens_details") or {}).get("cached_tokens"))
                msgs += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"c{turn}", "type": "function",
                          "function": {"name": "read", "arguments": json.dumps({"path": f"f{turn}"})}}]},
                         {"role": "tool", "tool_call_id": f"c{turn}", "content": f"line {turn} of file {k}"}]
        ts = [threading.Thread(target=agent, args=(k,)) for k in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual(len(turns), 16)
        for (k, turn), (s, n, cached) in turns.items():
            self.assertEqual(s, 200)
            if turn:                                  # (the toy's reply is not the call: found up to its start)
                self.assertGreaterEqual(cached, turns[k, turn - 1][1] - 40, turns)
        self.assertEqual(sum(c["moved_in"] for c in get("/health")[1]["copies"]), 0)
        end = time.time() + 30                        # the idle unload ends both, the next request starts both
        while not get("/health")[1]["unloaded"] and time.time() < end:
            time.sleep(0.3)
        self.assertEqual([c["state"] for c in get("/health")[1]["copies"]], ["unloaded", "unloaded"])
        self.assertEqual(chat("chat 0", 200), out[0])
        self.assertEqual([c["state"] for c in get("/health")[1]["copies"]], ["ready", "ready"])
        # copy 1 is down and copy 0 full: a request of its own deadline gets the 503 the server's line gives
        def host(k):
            for q in subprocess.run(["pgrep", "-P", str(p.pid), "saguaro-model"], capture_output=True, text=True).stdout.split():
                if f"copy-{k}" in Path(f"/proc/{q}/cmdline").read_text():
                    return int(q)
        slow.touch()
        os.kill(host(1), signal.SIGKILL)
        time.sleep(0.2)
        chat("notices it")
        os.kill(host(0), signal.SIGSTOP)
        two = [threading.Thread(target=chat, args=(f"hangs {k}",)) for k in range(2)]
        for t in two:
            t.start()
        end = time.time() + 10
        while get("/health")[1]["copies"][0]["chats"] < 2 and time.time() < end:
            time.sleep(0.05)
        s, r = get("/v1/chat/completions", {"model": "toy-64", "messages": [{"role": "user", "content": "hi"}],
                                            "max_tokens": 4, "max_wait_s": 1})
        self.assertEqual((s, r["error"]["code"]), (503, "wait_expired"), r)
        os.kill(host(0), signal.SIGCONT)
        for t in two:
            t.join(20)
        slow.unlink()
        end = time.time() + 20
        while [c["state"] for c in get("/health")[1]["copies"]] != ["ready"] * 2 and time.time() < end:
            time.sleep(0.05)
        # a service stop: every process of the group gets the signal at once; every chat is saved, nothing starts again
        for k in range(4):
            chat(f"kept {k} " + "x" * 200, 200)
        hosts = [int(x) for x in subprocess.run(["pgrep", "-P", str(p.pid), "saguaro-model"], capture_output=True, text=True).stdout.split()]
        self.assertEqual(len(hosts), 2)
        going = threading.Thread(target=lambda: [chat(f"on {k}", 900) for k in range(50)], daemon=True)
        going.start()
        time.sleep(0.2)
        was = (d / "server.log").read_text().count("is running again")
        with contextlib.suppress(ProcessLookupError):
            for q in (*hosts, p.pid):
                os.kill(q, signal.SIGTERM)
        self.assertIsNotNone(p.wait(30))
        for q in hosts:
            self.assertFalse(Path(f"/proc/{q}").exists())
        self.assertEqual((d / "server.log").read_text().count("is running again"), was)
        found = b"".join(f.read_bytes() for f in (d / "s").glob("copy-*/*.sgcv"))
        for k in range(4):                            # (the toy's tokens are bytes, saved as int32)
            self.assertIn(hc._ids(list(f"kept {k} ".encode())), found, k)


if __name__ == "__main__":
    unittest.main()
