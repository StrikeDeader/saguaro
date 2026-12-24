"""serve/test_qfn_rank_sched.py - P5 item 4's engine side (PLAN-p5-ranks step 3; SPEC SCHED-5/6/8,
ref/DECISIONS.md D-018/D-032): the QFN driver's rank scheduling on a FAKE CLOCK - the admission order
(highest effective rank first, FIFO within a rank), the aging (+1 per 60 s of waiting, capped at base + 3 and
at 9, rank 0 never ages - admission order only), the decode share weights (w(r) = 2^((r-5)/2) by base rank,
normalised), the rank-0 idle rule (admitted only when no rank >= 1 is active or queued and the grace has
passed), and the feature-neutral path: with every request at rank 5 the ordering gate stays off and the wire
lines are byte-identical to today's.  No process, no GPU (the test_qfn_admit_order harness).

    python -m unittest serve.test_qfn_rank_sched -v
"""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
import unittest.mock as mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.qfn_engine as qe                                             # noqa: E402
import serve.ranks as ranks                                               # noqa: E402
from serve.qfn_engine import ADMIT_SHORT_FIRST, StrataEngine              # noqa: E402


def engine_without_process(n=2):
    """A StrataEngine with the admission state of a started one and no process (test_qfn_admit_order's pattern,
    plus the rank idle rule's clock)."""
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = n
    e.slot_busy = [False] * n
    e.slot_claims, e.slot_releasing, e._orphan_seen = set(), set(), {}
    e.slot_cv = threading.Condition()
    e.waiting, e.admitting, e.wait_lens, e.ctl_epoch = 0, 0, [], 0
    e.room_elders, e.room_blocked = set(), 0
    e.ctl = threading.Lock()
    e.gen = 1
    e.up = True
    e.alive = lambda: e.up
    e._last_rank_end = 0.0
    return e


def waiter(plen, arrival, rank, new=True, cancel=None):
    """A wait_lens entry as _take_control makes it (P5 item 4: its rank rides at e[4])."""
    return [plen, arrival, new, cancel or object(), rank]


def wait_for(cond, what, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() >= end:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.01)


class OrderTest(unittest.TestCase):
    def setUp(self):
        self.e = engine_without_process(4)

    def test_the_highest_rank_goes_first(self):
        low = waiter(10, 100.0, 2)
        high = waiter(10, 200.0, 8)          # later, but higher: it goes first (SCHED-5)
        self.e.wait_lens[:] = [low, high]
        self.assertTrue(self.e._rank_ordering())
        self.assertIs(self.e._admit_next(), high)

    def test_fifo_within_a_rank(self):
        first = waiter(10, 100.0, 2)
        second = waiter(10, 150.0, 2)
        self.e.wait_lens[:] = [second, first]     # listed out of arrival order: the key is the arrival
        self.assertIs(self.e._admit_next(), first)

    def test_a_re_admission_of_a_high_rank_goes_before_a_lower_new_one(self):
        new_low = waiter(10, 300.0, 2, new=True)
        re_high = waiter(10, 100.0, 8, new=False)  # gave way and waits again: still at its rank (D-032)
        self.e.wait_lens[:] = [new_low, re_high]
        self.assertIs(self.e._admit_next(), re_high)

    def test_the_gate_is_off_when_every_request_is_rank_5(self):
        # (the feature-neutral path: no explicit non-default rank -> the ordering gate stays off, the plain
        #  lock order stands exactly as before - today's behaviour)
        self.e.wait_lens[:] = [waiter(10, 100.0, None), waiter(10, 200.0, 5)]
        self.assertFalse(self.e._rank_ordering())
        self.assertFalse(ADMIT_SHORT_FIRST > 0 or self.e._rank_ordering())

    def test_take_control_books_the_rank_and_holds_for_the_lines(self):
        # (the entry _take_control queues carries the request's rank at e[4]; while the lines are taken it
        #  waits, and goes on when they come free - never refused)
        e = self.e
        e.ctl.acquire()                            # the control lines are somebody else's
        cancel = threading.Event()
        got = []

        def go():
            gen = e._take_control(cancel, 10, new=True, rank=2)
            try:
                while True:
                    next(gen)
            except StopIteration as s:
                if s.value:
                    got.append(True)

        t = threading.Thread(target=go)
        t.start()
        wait_for(lambda: e.wait_lens, "the waiter to queue")
        self.assertEqual(e.wait_lens[0][4], 2)
        time.sleep(0.6)                            # the wait loop turns every 0.5 s: it stays held
        self.assertEqual(got, [])
        e.ctl.release()
        t.join(10)
        self.assertFalse(t.is_alive())
        self.assertEqual(got, [True])
        cancel.set()


class AgingTest(unittest.TestCase):
    """SCHED-5 / D-018 on a fake clock: a waiting request's effective rank rises by 1 per 60 s, capped at
    base + 3 and at 9; rank 0 never ages; a request with no rank counts at the default."""

    def test_no_wait_no_age(self):
        self.assertEqual(ranks.effective_rank(2, 0), 2)
        self.assertEqual(ranks.effective_rank(2, 59.9), 2)

    def test_one_step_per_60_seconds(self):
        self.assertEqual(ranks.effective_rank(2, 60), 3)
        self.assertEqual(ranks.effective_rank(2, 120), 4)
        self.assertEqual(ranks.effective_rank(2, 179), 4)

    def test_capped_at_base_plus_3(self):
        self.assertEqual(ranks.effective_rank(2, 180), 5)
        self.assertEqual(ranks.effective_rank(2, 100000), 5)     # never past base + 3

    def test_capped_at_9(self):
        self.assertEqual(ranks.effective_rank(8, 600), 9)
        self.assertEqual(ranks.effective_rank(7, 600), 9)
        self.assertEqual(ranks.effective_rank(9, 600), 9)

    def test_rank_0_never_ages(self):
        self.assertEqual(ranks.effective_rank(0, 100000), 0)

    def test_no_rank_counts_at_the_default(self):
        self.assertEqual(ranks.effective_rank(None, 0), 5)
        self.assertEqual(ranks.effective_rank(None, 60), 6)      # the default ages like rank 5 does

    def test_an_aged_low_rank_overtakes_a_fresh_higher_one(self):
        # (the pinned SCHED-5 story: a rank-2 agent that waited 200 s counts as 5 - it goes before a fresh
        #  rank 4, the aging bounding the admission wait of a lower rank under a higher load)
        e = engine_without_process(4)
        aged = waiter(10, 900.0, 2)           # waited 200 s at the fake clock below -> effective 5
        fresh = waiter(10, 1050.0, 4)         # waited 50 s -> effective 4
        e.wait_lens[:] = [aged, fresh]
        with mock.patch("time.monotonic", return_value=1100.0):
            self.assertIs(e._admit_next(), aged)

    def test_the_order_moves_as_the_clock_moves(self):
        # (a rank-4 that arrives finds the aged rank-2 below it; 80 s on the two meet at 5 and FIFO - the
        #  earlier arrival - sends the rank-2 first: the order moved with the clock)
        e = engine_without_process(4)
        low = waiter(10, 900.0, 2)
        e.wait_lens[:] = [low]
        with mock.patch("time.monotonic", return_value=1000.0):
            fresh = waiter(10, 1000.0, 4)     # it waits 0 s; the rank-2 has waited 100 s -> 3
            e.wait_lens.append(fresh)
            self.assertIs(e._admit_next(), fresh)      # 4 > 3: the higher rank goes first
        with mock.patch("time.monotonic", return_value=1080.0):
            # the rank-2 waited 180 s -> 5; the rank-4 waited 80 s -> 5: a tie, and the earlier arrival goes
            self.assertIs(e._admit_next(), low)


class ShareTest(unittest.TestCase):
    """SCHED-6 / D-018: the decode share weight w(r) = 2^((r-5)/2) by BASE rank, normalised over the rows."""

    def test_the_weights(self):
        self.assertEqual(ranks.share_weight(5), 1.0)
        self.assertEqual(ranks.share_weight(9), 4.0)
        self.assertEqual(ranks.share_weight(1), 0.25)
        self.assertAlmostEqual(ranks.share_weight(0), 2.0 ** -2.5)
        self.assertEqual(ranks.share_weight(None), 1.0)      # no rank weighs at the default's

    def test_the_order_of_the_weights(self):
        self.assertGreater(ranks.share_weight(9), ranks.share_weight(5))
        self.assertGreater(ranks.share_weight(5), ranks.share_weight(1))
        self.assertGreater(ranks.share_weight(1), ranks.share_weight(0))

    def test_the_shares_sum_to_one(self):
        self.assertAlmostEqual(sum(ranks.shares([8, 5, 2])), 1.0)

    def test_a_higher_rank_gets_a_larger_share(self):
        high, low = ranks.shares([8, 2])
        self.assertGreater(high, low)
        self.assertAlmostEqual(high / low, ranks.share_weight(8) / ranks.share_weight(2))

    def test_no_ranks_no_shares(self):
        self.assertEqual(ranks.shares([]), [])

    def test_the_weights_are_pure_no_setting_moves_them(self):
        # (D-018: the weights live in the compiled policy, not a user setting - no environment or config reads)
        before = [ranks.share_weight(r) for r in range(10)]
        old = os.environ.get("SAGUARO_PRIORITY_IDLE_S")
        os.environ["SAGUARO_PRIORITY_IDLE_S"] = "999"
        try:
            self.assertEqual([ranks.share_weight(r) for r in range(10)], before)
        finally:
            if old is None:
                os.environ.pop("SAGUARO_PRIORITY_IDLE_S", None)
            else:
                os.environ["SAGUARO_PRIORITY_IDLE_S"] = old


class Rank0IdleTest(unittest.TestCase):
    """SCHED-8: rank 0 runs in idle time only - no rank >= 1 request active or queued, and the grace
    (SAGUARO_PRIORITY_IDLE_S) passed since the last rank >= 1 request ended."""

    def setUp(self):
        self.env = os.environ.get("SAGUARO_PRIORITY_IDLE_S")

    def tearDown(self):
        if self.env is None:
            os.environ.pop("SAGUARO_PRIORITY_IDLE_S", None)
        else:
            os.environ["SAGUARO_PRIORITY_IDLE_S"] = self.env

    def test_a_busy_slot_holds_it(self):
        self.assertFalse(ranks.rank0_may_run([], busy=True, idle_for_s=100.0))

    def test_a_queued_rank_ge_1_holds_it(self):
        for r in (1, 2, 5, 8, 9, None):        # None is the default 5 = rank >= 1
            self.assertFalse(ranks.rank0_may_run([r], busy=False, idle_for_s=100.0))

    def test_other_rank_0_waiters_do_not_hold_it(self):
        self.assertTrue(ranks.rank0_may_run([0, 0], busy=False, idle_for_s=100.0))

    def test_the_grace_must_pass(self):
        self.assertFalse(ranks.rank0_may_run([], busy=False, idle_for_s=4.9))
        self.assertTrue(ranks.rank0_may_run([], busy=False, idle_for_s=5.0))

    def test_the_grace_reads_the_environment(self):
        os.environ["SAGUARO_PRIORITY_IDLE_S"] = "0"
        self.assertTrue(ranks.rank0_may_run([], busy=False, idle_for_s=0.0))
        os.environ["SAGUARO_PRIORITY_IDLE_S"] = "30"
        self.assertFalse(ranks.rank0_may_run([], busy=False, idle_for_s=29.0))
        self.assertTrue(ranks.rank0_may_run([], busy=False, idle_for_s=30.0))
        os.environ["SAGUARO_PRIORITY_IDLE_S"] = "not a number"
        self.assertEqual(ranks.idle_grace_s(), ranks.IDLE_GRACE_DEFAULT)

    def test_a_rank_0_request_waits_while_a_slot_is_busy_and_runs_on_idle(self):
        # (the gate in _take_control itself, on threads: held while a slot is busy, admitted once the box is
        #  idle past the grace - never refused)
        e = engine_without_process(1)
        e.slot_busy[0] = True
        cancel = threading.Event()
        got = []

        def go():
            gen = e._take_control(cancel, 10, new=True, rank=0)
            try:
                while True:
                    next(gen)
            except StopIteration as s:
                if s.value:
                    got.append(True)

        t = threading.Thread(target=go)
        t.start()
        wait_for(lambda: e.wait_lens, "the rank-0 waiter to queue")
        with mock.patch.object(ranks, "idle_grace_s", return_value=0.0):
            time.sleep(1.2)                       # the wait loop turns every 0.5 s: it stays held
            self.assertEqual(got, [])             # held: a slot is busy
            e.slot_busy[0] = False
            e._last_rank_end = time.monotonic()   # the last rank >= 1 request just ended; grace 0 = no wait
            t.join(10)
        self.assertFalse(t.is_alive())
        self.assertEqual(got, [True])             # admitted on idle - never refused

    def test_a_rank_0_request_waits_behind_a_running_rank_5_and_runs_after_it(self):
        # (the active half of SCHED-8 in _take_control itself: a rank-5 request holds the control lines and
        #  the rank-0 one waits; when the rank-5 one ends and the box is idle, the rank-0 one goes on)
        e = engine_without_process(2)
        cancel5, cancel0 = threading.Event(), threading.Event()
        hold5 = threading.Event()
        order = []

        def go(rank, cancel, name, hold=None):
            gen = e._take_control(cancel, 10, new=True, rank=rank)
            try:
                while True:
                    next(gen)
            except StopIteration as s:
                if s.value:
                    order.append(name)
                    if hold is not None:
                        hold.wait(10)
                        e.ctl.release()           # (the request ends: the control lines go back)

        t5 = threading.Thread(target=go, args=(5, cancel5, "five", hold5))
        t5.start()
        wait_for(lambda: "five" in order, "the rank-5 request to take the lines")
        t0 = threading.Thread(target=go, args=(0, cancel0, "zero"))
        t0.start()
        wait_for(lambda: e.wait_lens, "the rank-0 waiter to queue")
        with mock.patch.object(ranks, "idle_grace_s", return_value=0.0):
            time.sleep(1.2)
            self.assertEqual(order, ["five"])     # the rank-0 one waits while the rank-5 one runs
            hold5.set()                           # the rank-5 one ends: the lines go back, the box is idle
            t5.join(10)
            wait_for(lambda: not t0.is_alive(), "the rank-0 request to run", timeout=10.0)
        self.assertEqual(order, ["five", "zero"])
        cancel0.set()

    def test_a_rank_ge_1_starting_during_the_acquire_window_holds_the_rank_0_back(self):
        # (SCHED-8's recheck after the acquire, the review's B1 narrow race: a rank >= 1 request that starts
        #  between the rank-0 gate and the acquire takes the lines - the rank-0 one gives them back and waits
        #  for idle time again, never refused.  The first admission AND a re-admission (#656's give-way
        #  re-queues here) are both covered: the recheck is not conditioned on `new`.)
        for new in (True, False):
            with self.subTest(new=new):
                e = engine_without_process(1)
                real = e.ctl
                raced = []

                class Racing:
                    def acquire(self, timeout=None):
                        if not raced:                       # a rank >= 1 grabs its slot while this one
                            raced.append(True)              # waits in acquire(): the gate-to-acquire window
                            e.slot_busy[0] = True
                        return real.acquire(timeout=timeout)

                    def release(self):
                        real.release()

                e.ctl = Racing()
                cancel = threading.Event()
                got = []

                def go():
                    gen = e._take_control(cancel, 10, new=new, rank=0)
                    try:
                        while True:
                            next(gen)
                    except StopIteration as s:
                        if s.value:
                            got.append(True)

                t = threading.Thread(target=go)
                t.start()
                wait_for(lambda: e.wait_lens, "the rank-0 waiter to queue")
                with mock.patch.object(ranks, "idle_grace_s", return_value=0.0):
                    time.sleep(1.2)                         # it passed the gate; the race made a slot busy
                    self.assertEqual(got, [])               # in the acquire's window: held after the acquire
                    self.assertTrue(e.wait_lens)            # still waiting - never refused
                    e.slot_busy[0] = False
                    e._last_rank_end = time.monotonic()     # the box is idle again past the grace
                    t.join(10)
                self.assertFalse(t.is_alive())
                self.assertEqual(got, [True])               # admitted on idle - never refused
                cancel.set()


class FeatureNeutralTest(unittest.TestCase):
    """PLAN-p5-ranks: "Feature-neutral when every request is rank 5 (today's behaviour byte-identical: test)"."""

    def test_a_rank_5_request_sends_no_rank_key(self):
        self.assertNotIn("rank=", StrataEngine.sampling_keys({"_rank": 5}))
        self.assertNotIn("rank=", StrataEngine.sampling_keys({}))
        self.assertNotIn("rank=", StrataEngine.sampling_keys({"_rank": None}))
        self.assertNotIn("rank=", StrataEngine.sampling_keys({"_rank": True}))   # a bool is not a rank

    def test_the_lines_are_byte_identical_with_and_without_a_rank_5(self):
        smp = {"temperature": 0.7, "top_k": 40, "_rank": 5}
        same = {"temperature": 0.7, "top_k": 40}
        self.assertEqual(StrataEngine.sampling_keys(smp), StrataEngine.sampling_keys(same))

    def test_a_rank_other_than_5_rides_the_kv_table(self):
        self.assertIn("rank=2", StrataEngine.sampling_keys({"_rank": 2}))
        self.assertIn("rank=0", StrataEngine.sampling_keys({"_rank": 0}))
        self.assertIn("rank=8", StrataEngine.sampling_keys({"_rank": 8}))
        self.assertIn("rank=2", StrataEngine.sampling_keys({"_rank": 2, "temperature": 0.5}))

    def test_a_rank_5_request_is_never_held_by_the_idle_gate(self):
        # (the idle rule reads the REQUEST's rank: with a slot busy and no grace elapsed since the last rank
        #  >= 1 ended, a rank-5 or rankless request still goes on - the gate that holds a rank-0 one (above)
        #  never fires for it.  The review's N5: this test used to assert `rank != ranks.RANK_MIN` for
        #  (None, 5) without exercising any gate; this one runs the real _take_control.)
        e = engine_without_process(1)
        e.slot_busy[0] = True
        e._last_rank_end = time.monotonic()      # no grace has passed since a rank >= 1 ended
        cancel = threading.Event()
        got = []

        def go(rank):
            gen = e._take_control(cancel, 10, new=True, rank=rank)
            try:
                while True:
                    next(gen)
            except StopIteration as s:
                if s.value:
                    got.append(rank)

        for i, rank in enumerate((None, 5), 1):
            with mock.patch.object(ranks, "idle_grace_s", return_value=30.0):
                t = threading.Thread(target=go, args=(rank,))
                t.start()
                wait_for(lambda: len(got) == i, f"the rank-{rank} request to go on")
                e.ctl.release()                  # (it holds the lines now: give them back for the next one)
                t.join(10)
        self.assertEqual(got, [None, 5])         # neither held: a busy slot and no grace hold rank 0 alone
        cancel.set()

    def test_the_ordering_gate_stays_off_with_all_default_waiters(self):
        e = engine_without_process(4)
        e.wait_lens[:] = [waiter(10, 100.0, None), waiter(10, 200.0, 5), waiter(10, 300.0, None)]
        self.assertFalse(e._rank_ordering())
        self.assertFalse(ADMIT_SHORT_FIRST > 0 or e._rank_ordering())   # _admit_next is never consulted


if __name__ == "__main__":
    unittest.main()