"""serve/test_qfn_slot_alloc.py - the driver follows the engine's placement: every BGEN is answered by a
`BPLACE <slot> <mode> <tier> [conv=<id>]` line, and StrataEngine._control's BPLACE branch books that row into the
driver's slot tables (no process, no GPU).

The driver no longer picks a row.  pick_slot and its routing heuristics - the pipelined groups' spread, the LRU
fallback, the held-prefix / edited-chat match, the next-pass keep - are gone with PLAN-p5-conv-identity item 5
(D-003): placement is the engine's (conv_identity's decide(), generate.cpp's conv_place, answered on the wire by
BPLACE), and what is left here is the driver's half of that contract - the slot_busy / slot_claims / slot_live /
slot_conv mirror of the engine's word, booked from that one line.  These tests drive _control (and, for the review's
F1, _drain_control) directly (the lines go on its queue, _send goes nowhere) and pin the booking down, including the
early-exit case: a consumer can leave at its first token, before _control returns, and the placed row is already on
the per-request live record for the finally to give the claim back (the local `slot` is assigned only after _control
returns) - or leave before the BPLACE is read at all, and the finally's drain books it (TheDrainBooksWhatControlReads;
serve/test_slot_solo.py's LateBplace covers the whole window end to end).

    python -m unittest serve.test_qfn_slot_alloc -v
"""
from __future__ import annotations

import queue
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.qfn_engine import StrataEngine  # noqa: E402


def driver(batch=4):
    """A StrataEngine with the slot tables and control state of a started one and no process: a line put on e.lines
    is one of the engine's control lines, and _send goes nowhere (there is no engine to read it)."""
    e = StrataEngine("missing-executable", [], lazy=True)     # lazy: __init__ stops before the process and the tables
    e.batch = batch
    e.lines = queue.Queue()
    e.slot_q = [queue.Queue() for _ in range(batch)]
    e.slot_busy = [False] * batch
    e.slot_claims, e.slot_releasing = set(), set()
    e.slot_live = [None] * batch
    e.slot_conv = [None] * batch
    e.slot_held = [[] for _ in range(batch)]
    e.slot_kept = {}
    e.slot_cv = threading.Condition()
    e.progress = None
    e._send = lambda text: None                               # no engine process: a send has nowhere to go
    return e


def run_control(e, lines, conv=None, live=None):
    """Feed `lines` through _control to its return (the tail BQ <s> 1) and hand back
    (ctl_result, _bplace, tokens).  Every `lines` must end on a line that returns - without one _control keeps
    reading and the bounded drain below gives up rather than spin."""
    for ln in lines:
        e.lines.put(ln)
    e._adm_conv = conv
    e._adm_live = live if live is not None else {"slot": None, "state": "reading"}
    e._bplace = None
    e._ctl_mode, e._ctl_result, e._yielded, e._ctl_erred = "batch", None, None, False
    tokens: list[int] = []
    gen = e._control(threading.Event(), tokens.append)
    for _ in range(16):                                       # a booking is a handful of lines; the tail returns it
        try:
            next(gen)
        except StopIteration:
            break
    else:
        raise AssertionError("_control never returned: `lines` needs a BQ <s> 1 tail")
    return e._ctl_result, e._bplace, tokens


class BplaceBooking(unittest.TestCase):
    """The BPLACE branch books the row the engine placed - the driver's slot tables are the engine's word."""

    def test_the_placed_row_is_booked(self):
        e = driver(4)
        live = {"slot": None, "state": "reading"}
        result, place, _ = run_control(e, ["BPLACE 2 continue slot conv=7", "BQ 2 1"], conv=7, live=live)
        self.assertEqual(place, {"slot": 2, "mode": "continue", "tier": "slot", "conv": 7})
        self.assertTrue(e.slot_busy[2])                       # the engine's word: from this line the request owns it
        self.assertIn(2, e.slot_claims)
        self.assertIs(e.slot_live[2], live)                   # /metrics: the request in that slot
        self.assertEqual(live["slot"], 2)
        self.assertEqual((live["mode"], live["tier"]), ("continue", "slot"))
        #  (REVIEW-RESULT F2: the placement's mode and tier ride this request's own live record - the turn
        #   record's - because the shared _bplace is read after the ctl lock is released and a concurrent
        #   request can reset and answer over it)
        self.assertEqual(e.slot_conv[2], 7)                   # PLAN-context-panel-held: the slot holds this conversation
        self.assertEqual(e.slot_held[2], [])                  # the admission overwrites what the slot held
        self.assertEqual(result, ("queued", True))            # BQ 2 1: read beside the slots, on its own lines

    def test_a_new_admission_clears_the_slots_stale_booking(self):
        e = driver(4)
        e.slot_held[3] = [11, 12, 13]                         # what the previous holder of the slot left behind
        e.slot_kept[3] = (12345, 0.0)                         # a keep for a next pass that never came
        run_control(e, ["BPLACE 3 new none", "BQ 3 1"])
        self.assertEqual(e.slot_held[3], [])                  # the fresh admission holds nothing yet
        self.assertNotIn(3, e.slot_kept)
        self.assertFalse(any(e.slot_busy[b] for b in (0, 1, 2)))   # only the placed row is claimed

    def test_a_bplace_without_a_conv_names_only_the_row_mode_and_tier(self):
        e = driver(4)
        e.slot_conv[1] = 9                                    # a previous conversation the slot held
        _, place, _ = run_control(e, ["BPLACE 1 new slot", "BQ 1 1"], conv=None)
        self.assertEqual(place, {"slot": 1, "mode": "new", "tier": "slot"})
        self.assertNotIn("conv", place)
        self.assertIsNone(e.slot_conv[1])                     # an anonymous admission stamps None over what the
        #  slot held before, as the base stamped: the slot no longer holds conversation 9 - holds_conversation
        #  (slot_conv read together with slot_held) would otherwise claim it still does (REVIEW-RESULT F3)

    def test_a_row_outside_the_batch_books_nothing(self):
        e = driver(2)
        _, place, _ = run_control(e, ["BPLACE 9 new none", "BQ 9 1"])
        self.assertEqual(place["slot"], 9)                    # the line is parsed and kept...
        self.assertFalse(any(e.slot_busy))                    # ...but a row this engine has no slot for is not booked

    def test_a_malformed_bplace_is_ignored(self):
        e = driver(4)
        _, place, _ = run_control(e, ["BPLACE oops", "BQ 0 1"])
        self.assertIsNone(place)                              # not a placement: _bplace stays None, nothing is booked
        self.assertFalse(any(e.slot_busy))


class PlacedSlotRidesTheLiveRecord(unittest.TestCase):
    """A consumer can leave at its first token - _control is suspended on the token's yield, not returned - and the
    local `slot` is assigned only after _control returns.  The BPLACE branch has already stamped the placed row on the
    per-request live record (live["slot"]) and claimed the slot, so generate_batched's finally recovers the row from
    there and gives the claim back (serve/test_slot_solo.py covers the whole early-exit path end to end)."""

    def test_the_placed_row_is_on_the_live_record_before_control_returns(self):
        e = driver(4)
        live = {"slot": None, "state": "reading"}
        e.lines.put("BPLACE 2 continue slot conv=7")
        e.lines.put("T 11")                                   # the first token: _control yields False and suspends
        e._adm_conv, e._adm_live = 7, live
        e._bplace, e._ctl_mode, e._ctl_result, e._yielded, e._ctl_erred = None, "batch", None, None, False
        gen = e._control(threading.Event(), [].append)
        self.assertIs(next(gen), False)                       # a token is pending (not a heartbeat): _control has not returned
        self.assertEqual(live["slot"], 2)                     # BPLACE already stamped the row - the finally can recover it
        self.assertTrue(e.slot_busy[2])                       # ...and the claim the finally must give back
        gen.close()                                           # the consumer left: the claim rides live["slot"] home


class TheDrainBooksWhatControlReads(unittest.TestCase):
    """REVIEW-RESULT p5-conv-identity F1: a consumer that leaves while _control is suspended on a heartbeat before
    its BPLACE is read - the finally's _drain_control consumes the line (phase "admit", the row unknown).  The booking
    rides the line whatever reads it: the drain books the placement exactly as _control's branch does, so the finally's
    recovery hands the row back and _release_slot_when_done collects the orphan's slot lines (serve/test_slot_solo.py's
    LateBplace covers the whole window end to end)."""

    def test_the_drain_control_books_a_bplace_it_reads(self):
        e = driver(4)
        live = {"slot": None, "state": "reading"}
        e._adm_conv, e._adm_live = 7, live
        e._bplace = None
        for ln in ["BPLACE 2 continue slot conv=7", "BQ 2 1"]:
            e.lines.put(ln)
        line = e._drain_control("BQ")
        self.assertTrue(line and line.startswith("BQ "), line)
        self.assertEqual(e._bplace, {"slot": 2, "mode": "continue", "tier": "slot", "conv": 7})
        self.assertEqual(live["slot"], 2)                      # the finally's recovery finds the row here
        self.assertEqual((live["mode"], live["tier"]), ("continue", "slot"))   # ...and the turn record's mode/tier
        self.assertTrue(e.slot_busy[2])                        # ...and the claim it must give back
        self.assertIn(2, e.slot_claims)
        self.assertIs(e.slot_live[2], live)
        self.assertEqual(e.slot_conv[2], 7)
        self.assertEqual(e.slot_held[2], [])

    def test_a_malformed_bplace_rides_the_drain_unbooked(self):
        e = driver(4)
        live = {"slot": None, "state": "reading"}
        e._adm_conv, e._adm_live = 7, live
        e._bplace = None
        for ln in ["BPLACE oops", "BQ 0 1"]:
            e.lines.put(ln)
        line = e._drain_control("BQ")
        self.assertTrue(line and line.startswith("BQ "), line)
        self.assertIsNone(e._bplace)                           # not a placement: nothing is booked
        self.assertIsNone(live["slot"])
        self.assertFalse(any(e.slot_busy))


if __name__ == "__main__":
    unittest.main()