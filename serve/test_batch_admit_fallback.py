"""batch-admit-fallback (1.3.4, Paul's P40 at --parallel 2; rewritten for PLAN-solo-loop-removal step 4 and for
paul-kv-giveway-164k-2's RCA item C): a batch admission the slot's memory refuses - BRA <slot> 0 with 'ram' (no
RAM to pin the slot's context) or 'solo' (no VRAM / no slot budget) - never ends the answer silently, and the main
context's solo leg to fall back to is gone with the decode loop: the driver frees the slot and the request WAITS -
for a running request to end (its memory is coming back) or, with nothing running, for the engine's own give to
complete - then tries a slot again (the prompt reads again into it), and the request is ANSWERED.  It is never
failed for memory while any give-way could still run (RCA item C - Ken 12-15: "a conversation that can't fit isn't
a valid state"; p3-qe-refusals-reland under D-053, Ken 12-18: the memory classes survive ONLY as the last resort -
_leave_slot's bound, the one site that raises them, and only where the engine's own state says no give-way can run;
ContextTooLong, device faults and that last resort are the request-time refusals left, pinned below).  The 1.3.4 bug's shape - a budget refusal ending the request with its one token and finish length,
which the client read as max tokens - must never come back, and neither may the retired solo leg: no GEN/GENI is
ever sent for these requests.

The properties below, CPU-only against a fake engine speaking the compiled engine's lines (BPLACE / BQ, BRA with
the refusal marker, BT / BDONE):
  * a refusal with nothing running is ANSWERED: the request waits the engine's own give out (heartbeats), tries a
    slot again, and the answer completes across both admissions (ram and solo alike);
  * a refusal with another request running waits for its end, retries the slot, and the answer completes across
    both admissions;
  * an unmarked BRA 0 (a device refusal - the engine's own word, not a memory one) ends the request as before;
  * several requests no slot has room for each wait, retry and are answered, and leave the engine clean for the
    next one;
  * ContextTooLong (prompt + answer > --max-context) is still refused at once, and _leave_slot's wait path raises
    no memory class outside the D-053 last resort - the bound, named and gated in the source pins below.
Plus the scope pins: the engine source speaks the marker, and the setup's one-card check (saguaro.py's
qfn_parallel_slot_check) refuses --parallel N where a slot cannot hold the context it allows.

    python -m unittest serve.test_batch_admit_fallback -v
"""
import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve import qfn_engine as QE
from serve.qfn_engine import EngineOutOfRam, EngineOutOfVram

FAKE = r'''import sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
why = None
if "--fail-why" in args:
    why = args[args.index("--fail-why") + 1]      # "" : the unmarked BRA (a device refusal, not a memory one)
once = "--fail-once" in args
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
held = []            # what the slot holds: the prompt it read
REPLY = [11, 12, 257]
CH = 128
tries = 0
busy = set()         # the engine's own view of its occupied slots (PLAN-p5-conv-identity: the engine places)
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line or line == "STOP" or line.startswith(("BSTOP", "BYIELD")):
        continue
    if line == "QUIT":
        break
    f = line.split()
    if f[0] in ("GEN", "GENI"):
        note(f"BROKEN: the driver sent {f[0]} - the solo leg is gone (PLAN-solo-loop-removal step 4)")
        continue
    ids = [int(x) for x in f[-1].split(",")]
    slot, max_new = None, 0
    if f[0] in ("BGEN", "BGENI"):
        # the engine places (PLAN-p5-conv-identity item 5, D-003): the BGEN names no slot.  BPLACE goes out before
        #  the read so the driver knows the row it owns; BQ 1 is the control line's only normal answer - the request
        #  is queued - and the read's word, a start or a memory refusal, is the slot's own BRA.  (PLAN-takeover-
        #  dead-code item 2: the control-line PP/RDONE read and the BADM hand-off are gone; the slot admits or
        #  refuses on its own lines.)
        free = [b for b in range(slots) if b not in busy]
        slot = free[0] if free else 0
        busy.add(slot)
        max_new = int(f[1])
        print(f"BPLACE {slot} new none", flush=True)
        print(f"BQ {slot} 1", flush=True)
    reuse = 0
    while reuse < min(len(held), len(ids)) and held[reuse] == ids[reuse]:
        reuse += 1
    fresh, t0 = len(ids) - reuse, time.time()
    while fresh > 0:                         # the read, in chunks (the retry's re-read reads nothing new)
        time.sleep(0.01)
        fresh -= CH
    ms = (time.time() - t0) * 1000
    if f[0] in ("BGEN", "BGENI"):
        note(f"BGEN {slot} {len(ids)}")
        tries += 1
        if why is not None and (not once or tries == 1):
            marker = why[6:] if why.startswith("read0:") else why   # the memory marker (read0: marks a read that
            held[:] = []                     #  ended for memory; it read nothing into the slot, so it is free)
            print(f"BRA {slot} 0" + (f" {marker}" if marker else ""), flush=True)
            busy.discard(slot)                 # (nothing read into it: the engine's slot is free again)
            continue
        held[:] = ids                          # the slot holds the prompt it read
        n = min(max_new, len(REPLY))
        print(f"BRA {slot} 1 prompt={len(ids)} reused={reuse} read_ms={ms:.1f} wait_ms=0.0", flush=True)
        for i in range(n):
            time.sleep(0.01)
            print(f"BT {slot} {REPLY[i]}", flush=True)
        print(f"BDONE {slot} {n} {'length' if n >= max_new else 'stop'} 1.0", flush=True)
        busy.discard(slot)
        continue
'''

PROMPT = [1000 + i % 90 for i in range(100)]          # the request's own conversation
MAX_NEW = 8
REPLY = [11, 12, 257]


class BatchAdmitFallback(unittest.TestCase):
    """The driver against the fake engine: what the BRA marker makes of a refused admission now that the main
    context's solo leg is gone - wait for room (or the engine's own give), try a slot again, be answered."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "requests.log"
        self.script = Path(self.tmp.name) / "fake_qfn.py"
        self.script.write_text(FAKE, encoding="utf-8")
        # (RCA item C's wait for the engine's own give: shortened here - the shape is what is pinned, not the pace)
        self._wait = mock.patch.object(QE.StrataEngine, "NO_ROOM_WAIT_S", 0.1)
        self._wait.start()

    def tearDown(self):
        self._wait.stop()
        self.tmp.cleanup()

    def run_request(self, why, ids=None, max_new=MAX_NEW, busy_other=False, fail_once=True):
        """One request against the fake engine whose admission refuses as `why` ("" : the unmarked BRA; None would
        mean no refusal at all, which --fail-why is not given for).  With `fail_once` the retry goes on; without it
        every admission refuses.  `busy_other`: another slot is busy for a moment, so the wait has something to wait
        for (the request waits for it to end and says why).  Returns (tokens, the engine's last figures snapshotted
        before unload, printed, exception, the slot_busy map)."""
        real = QE.subprocess.Popen
        said = io.StringIO()
        extra = ["--fail-why", why] + (["--fail-once"] if fail_once else [])

        def popen(cmd, **kw):
            return real([sys.executable, str(self.script), *extra, *cmd[1:]], **kw)

        with mock.patch.object(QE.subprocess, "Popen", popen), \
                contextlib.redirect_stdout(said):
            eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(self.log)])
            out, raised, last, busy = [], None, {}, []
            try:
                # (PLAN-solo-mode-flag: every request goes to a slot from its first token, so the admission - and
                # the wait-and-retry on it - is reached without any solo-vs-slot routing; `other_held`/`main_held`
                # are gone with SAGUARO_SLOT_SOLO.  `busy_other` makes another slot busy for 0.6 s: the request's
                # wait ends when that one does - its memory is coming back.)
                self.freed_at = None
                if busy_other:
                    eng.slot_busy[1] = True
                    def end():
                        with eng.slot_cv:
                            eng.slot_busy[1] = False
                            self.freed_at = time.monotonic()
                            eng.slot_cv.notify_all()
                    threading.Timer(0.6, end).start()
                try:
                    for t in eng.generate_batched(list(ids if ids is not None else PROMPT), max_new,
                                                  {}, threading.Event()):
                        if t is not None:
                            out.append(t)
                    self.freed_at_answer = self.freed_at
                except EngineOutOfVram as e:            # (EngineOutOfRam is an EngineOutOfVram)
                    raised = e
            finally:
                last = dict(eng.last or {})            # (unload() resets it: the figures are taken first)
                busy = list(eng.slot_busy)
                eng.unload()
        return out, last, said.getvalue(), raised, busy

    def test_a_refusal_with_nothing_running_is_answered(self):
        """RCA item C (paul-kv-giveway-164k-2, Ken 12-15): with nothing running the request is NOT failed - the
        engine's own give may still be completing, so it waits (heartbeats out) and tries a slot again; the answer
        completes across both admissions.  EngineOutOfRam / EngineOutOfVram for a conversation within
        --max-context are gone from this path (the old test pinned the honest failure; this one pins the answer),
        and no GEN is ever sent (the retired solo leg)."""
        for why in ("solo", "ram"):
            with self.subTest(why=why):
                out, last, said, raised, busy = self.run_request(why, fail_once=True)
                self.assertIsNone(raised)
                self.assertEqual(out, REPLY)                      # the whole answer, not its first token
                self.assertEqual(last["finish"], "stop")
                self.assertEqual(last["generated"], len(REPLY))
                self.assertIn("could not hold this conversation", said)
                self.assertIn("waits for the engine's own give", said)
                self.assertNotIn("fails: nothing else runs", said)
                self.assertFalse(any(busy))
                log = self.log.read_text().splitlines()
                self.assertEqual(len([ln for ln in log if ln.startswith("BGEN")]), 2)   # the refusal and the retry
                self.assertFalse([ln for ln in log if ln.startswith("GEN")], log)
                self.log.write_text("")

    def bgens(self):
        return len([ln for ln in self.log.read_text().splitlines() if ln.startswith("BGEN")])

    def test_memory_on_its_way_back_does_not_count_towards_the_last_resort(self):
        """`BRA <slot> 0 ram more=1` (12-25: a save still landing): tried again past the three refusals that end a
        request, until ROOM_MORE_WAIT_S is over; then the last resort says it was RAM."""
        with mock.patch.object(QE.StrataEngine, "ROOM_MORE_WAIT_S", 1.5):
            out, _, said, raised, busy = self.run_request("ram more=1", fail_once=False)
        self.assertEqual(out, [])
        self.assertIsInstance(raised, EngineOutOfRam)
        self.assertIn("no RAM to pin its context", str(raised))
        self.assertIn("waits for memory that is on its way back", said)
        self.assertGreater(self.bgens(), 5)
        self.assertFalse(any(busy))

    def test_memory_on_its_way_back_is_not_waited_for_behind_a_running_request(self):
        out, _, _, raised, _ = self.run_request("ram more=1", busy_other=True)
        self.assertIsNone(raised)
        self.assertEqual(out, REPLY)
        self.assertIsNone(self.freed_at_answer)       # answered while the other slot was still running

    def leave(self, eng, room_idle, more, since):
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in eng._leave_slot(0, "ram", threading.Event(), 5, 1, since, 10, room_idle, more=more):
                pass

    def test_a_long_wait_behind_a_running_request_leaves_the_whole_grace(self):
        """The grace for memory on its way counts from the first such refusal with nothing running, not from the
        request's first wait; the last resort's three are in a row; and mixing the two still ends."""
        eng = QE.StrataEngine.__new__(QE.StrataEngine)
        eng.slot_cv, eng.no_room, eng.slot_live = threading.Condition(), 0, [None, None]
        eng.slot_busy, eng.slot_claims, eng.alive = [False, False], set(), lambda: True
        eng.room_elders, eng.max_context, eng.NO_ROOM_WAIT_S = set(), 1000, 0.0
        eng._client = lambda: mock.Mock(heartbeat_due=lambda _b: False)
        long_ago = time.monotonic() - 2 * eng.ROOM_MORE_WAIT_S
        idle = [0, 0.0]
        for _ in range(6):
            self.leave(eng, idle, True, long_ago)
        for more in (False, False, True, False, False):
            self.leave(eng, idle, more, long_ago)
        self.assertEqual(idle[0], 2)
        idle[1] -= eng.ROOM_MORE_WAIT_S                   # ... and it is over: more=1 counts now
        with self.assertRaises(EngineOutOfRam) as e:
            self.leave(eng, idle, True, long_ago)
        self.assertIn("the memory on its way did not come within 300 s", str(e.exception))

    def test_two_that_both_cannot_fit_both_end(self):
        """Neither one's refusal is memory coming back for the other: whatever the engine answers, both end."""
        for why in ("ram", "solo", "ram more=1"):
            with self.subTest(why=why), mock.patch.object(QE.StrataEngine, "ROOM_MORE_WAIT_S", 1.0):
                real, ended = QE.subprocess.Popen, []

                def popen(cmd, **kw):
                    return real([sys.executable, str(self.script), "--fail-why", why, *cmd[1:]], **kw)

                stop = threading.Event()
                with mock.patch.object(QE.subprocess, "Popen", popen), contextlib.redirect_stdout(io.StringIO()):
                    eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(self.log)])

                    def one(k):
                        try:
                            list(eng.generate_batched([k * 100 + i % 90 for i in range(100 * k)], MAX_NEW, {}, stop))
                        except EngineOutOfVram as e:
                            ended.append(type(e))
                    try:
                        ts = [threading.Thread(target=one, args=(k,), daemon=True) for k in (10, 14)]
                        for t in ts:
                            t.start()
                        for t in ts:
                            t.join(20)
                        alive = sum(t.is_alive() for t in ts)
                        stop.set()
                        for t in ts:
                            t.join(10)
                    finally:
                        eng.unload()
                self.assertEqual(alive, 0, "one waits for ever")
                self.assertEqual(ended, [EngineOutOfVram if why == "solo" else EngineOutOfRam] * 2)

    def test_only_a_running_request_that_ends_starts_the_count_over(self):
        """The overlap of the two above, forced: slot 1's request ends while slot 0's waits for it - refused itself
        (nothing came back: the count stands) or answered (it starts over)."""
        for refused in (True, False):
            with self.subTest(refused=refused):
                eng = QE.StrataEngine.__new__(QE.StrataEngine)
                eng.slot_cv, eng.no_room = threading.Condition(), 0
                eng.slot_live, eng.slot_busy = [{"q": None}, {"q": None}], [True, True]
                eng.slot_claims, eng.alive, eng.room_elders = set(), lambda: True, set()
                eng.max_context, eng.NO_ROOM_WAIT_S = 1000, 0.0
                eng._client = lambda: mock.Mock(heartbeat_due=lambda _b: False)
                eng._owns_slot = lambda _s, _q: True
                idle = [2, 5.0]
                t = threading.Thread(target=lambda: list(eng._leave_slot(
                    0, "ram", threading.Event(), 5, 1, time.monotonic(), 10, idle)), daemon=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    t.start()
                    while eng.slot_busy[0]:
                        time.sleep(0.01)
                    time.sleep(0.1)
                    if refused:
                        list(eng._leave_slot(1, "ram", threading.Event(), 5, 1, time.monotonic(), 10, [0, 0.0]))
                    else:
                        with eng.slot_cv:
                            eng.slot_live[1], eng.slot_busy[1] = None, False
                            eng.slot_cv.notify_all()
                    t.join(10)
                self.assertFalse(t.is_alive())
                self.assertEqual(idle, [2, 5.0] if refused else [0, 0.0])

    def test_a_failed_spill_is_not_a_saved_conversation(self):
        """Source pin: park_body answers what the direct write answered; a slot's conversation is zeroed on true."""
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        body = src.split("auto park_body = [&]")[1].split("auto live_from_checks = [&]")[0]
        self.assertNotRegex(body, r"(?m)^\s*spill\(\);")
        self.assertEqual(body.count("return spill();"), 5)

    def test_the_true_last_resort_still_ends_the_request(self):
        out, _, _, raised, _ = self.run_request("ram short_mib=251 available_mib=3910 reserve_mib=4096", fail_once=False)
        self.assertEqual(out, [])
        self.assertIsInstance(raised, EngineOutOfRam)
        self.assertIn("at least 251 MiB more is needed, 3,910 MiB are available and 4,096 MiB", str(raised))
        self.assertNotIn("VRAM", str(raised))
        self.assertEqual(self.bgens(), 3)

    def test_a_conversation_too_long_for_the_context_is_still_refused_at_once(self):
        """RCA item C's keeper: the one request-time refusal for a conversation that can never be answered - its
        prompt plus the answer cannot fit --max-context even alone (PLAN-room-wait-bound): refused at once with
        its sizes, never waited for."""
        cancel = threading.Event()
        eng = QE.StrataEngine.__new__(QE.StrataEngine)
        eng.slot_cv, eng.no_room, eng.slot_live = threading.Condition(), 0, [None, None]
        eng.slot_busy, eng.slot_claims, eng.alive = [False, False], set(), lambda: True
        eng.max_context = 100
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(QE.ContextTooLong):
                for _ in eng._leave_slot(0, "solo", cancel, 60, 0, 0.0, 90):   # 90 + 60 > 100
                    pass

    def test_the_memory_refusal_is_gone_from_the_wait_path(self):
        """Source pin (RCA item C; p3-qe-refusals-reland under D-053, Ken 12-18): the request-time memory refusal
        for a conversation within --max-context is deleted everywhere - _leave_slot's cancel/degenerate guard
        returns (its old raise_bad_finish is gone), raise_bad_finish keeps only #879's non-finite, and the driver
        never raises a memory class outside the ONE site D-053 allows: _leave_slot's bound, the last resort, and
        only where the engine's own state says no give-way can run (the named giveway_exhausted condition).  The
        refusals that remain are ContextTooLong (pinned above), the D-053 last resort (the bound), and device
        faults: the engine's own end marker (a DONE / BDONE saying nonfinite - raise_bad_finish) and EngineDied.
        GpuBusy is gone too (ERR-8 / D-038: the BGEN-refusal path waits and retries)."""
        src = (ROOT / "serve/qfn_engine.py").read_text(encoding="utf-8")
        self.assertNotIn("fails: nothing else runs", src)
        self.assertNotIn("nothing runs and nothing ended: no room is coming back", src)
        body = src.split("def _leave_slot")[1].split("def _admission_wait")[0]
        self.assertEqual(body.count("raise_bad_finish"), 0)   # (the guard's old memory refusal is gone with it)
        self.assertIn("if cancel.is_set() or left <= 0:", body)
        self.assertIn("raise ContextTooLong", body)           # (the one conversation refusal that stays)
        self.assertIn("waits for the engine's own give", src)
        self.assertNotIn('if finish == "vram":', src)         # (raise_bad_finish: #879 only - the memory ends are
        self.assertNotIn('if finish == "ram":', src)          #  gone, the ERR set's Removed list, CTX-1)
        self.assertNotIn("class GpuBusy", src)                # (ERR-8: gpu_busy is gone - such a request waits)
        self.assertNotIn("raise GpuBusy", src)
        self.assertIn("class EngineOutOfVram", src)           # (the classes stay as D-053's last resort - and the
        self.assertIn("class EngineOutOfRam", src)            #  bound below is the one site that raises them)
        self.assertIn("giveway_exhausted", body)              # (D-053's condition, named: the engine's own state
        self.assertIn("D-053", body)                          #  says no give-way can run - the bound's gate)
        self.assertIn("ROOM_IDLE_REFUSALS_MAX", body)

    # @rule CTX-1
    def test_a_refusal_with_another_slot_decoding_waits_and_tries_a_slot_again(self):
        """With a request running the memory is coming back: the driver waits for its end (saying so), then tries a
        slot again - the prompt reads again into it - and the answer completes across both admissions, its end the
        slot's own (stop), every token counted.  The 'read0:' shape (the slot's windows ended the read for memory
        before any token) takes the same route."""
        for why in ("solo", "ram", "read0:solo", "read0:ram"):
            with self.subTest(why=why):
                out, last, said, raised, busy = self.run_request(why, busy_other=True)
                self.assertIsNone(raised)
                self.assertEqual(out, REPLY)                      # the whole answer, not its first token
                self.assertLess(len(out), MAX_NEW)                # (shorter than the budget: not the bug's shape)
                self.assertEqual(last["finish"], "stop")
                self.assertEqual(last["generated"], len(REPLY))   # every token counted, the first leg's included
                self.assertIn("waits for one of 1 running requests", said)
                self.assertIsNotNone(self.freed_at)               # (not before the other one ended)
                self.assertFalse(any(busy))
                log = self.log.read_text().splitlines()
                self.assertEqual(len([ln for ln in log if ln.startswith("BGEN")]), 2)   # the refusal and the retry
                self.assertFalse([ln for ln in log if ln.startswith("GEN")], log)       # (no solo leg re-sent it)
                self.log.write_text("")

    def test_a_cancel_while_it_waits_ends_it_and_leaves_the_other_slots_alone(self):
        cancel = threading.Event()
        eng = QE.StrataEngine.__new__(QE.StrataEngine)
        eng.slot_cv, eng.no_room, eng.slot_live = threading.Condition(), 0, [None, {"slot": 1}]
        eng.slot_busy, eng.slot_claims, eng.alive = [True, True], {0, 1}, lambda: True
        threading.Timer(0.3, cancel.set).start()
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in eng._leave_slot(0, "solo", cancel, 5):
                pass
        self.assertEqual((eng.slot_busy, eng.slot_claims, eng.no_room), ([False, True], {1}, 0))

    def test_an_unmarked_refusal_ends_the_request_as_before(self):
        """The scope pin: a BRA 0 without a memory marker is the engine's own word for a failure that is not a
        memory refusal (a device sync, ...) - the request ends at once.  Only the memory refusals ('ram', 'solo')
        wait for room and try a slot again.  (PLAN-takeover-dead-code item 2: the refusal is the slot's own BRA
        now, not a BADM; the admission read nothing into the slot, so the request ends without a token.)"""
        out, last, said, raised, _ = self.run_request("")
        self.assertIsNone(raised)
        self.assertEqual(out, [])                               # the admission refused before any token
        self.assertNotIn("could not hold this conversation", said)


NO_ROOM = r'''import select, sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 3
log = open(args[args.index("--log") + 1], "a")
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
REPLY = [11, 12, 257]
seen = {}
DELAY = 0.3            # a slot comes back this long after its last line went out.  The driver's consumer reads a
                       #  slot's terminal line (BRA 0 / BDONE) within milliseconds, and the engine places the next
                       #  request on the slot only once that read is done: placing onto a slot whose terminal line
                       #  is still unread puts two conversations' lines on one slot queue, and the driver drops a
                       #  line it does not handle - the request then waits for a line that is gone (the hang this
                       #  test must not have).  The real engine's window is this narrow in production (a placement
                       #  rides a new BGEN's intake, far behind the consumer's wake); the fake waits it out.
free_at = {}           # slot -> the time its last line may be considered read
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line or line == "QUIT" or line.startswith(("STOP", "BSTOP", "BYIELD")):
        continue
    f = line.split()
    if f[0] in ("GEN", "GENI"):
        log.write(f"BROKEN: the driver sent {f[0]} - the solo leg is gone\n"); log.flush()
        continue
    ids = [int(x) for x in f[-1].split(",")]
    # the engine places (PLAN-p5-conv-identity item 5, D-003): the BGEN names no slot.  A BGEN with every slot
    #  still held waits here for one to come back - the request holds the control lines while it waits (its
    #  _control polls, heartbeats out), so no other BGEN can reach the engine meanwhile.
    while True:
        free = [b for b in range(slots) if free_at.get(b, 0) <= time.time()]
        if free:
            break
        r, _, _ = select.select([sys.stdin], [], [], 0.05)
        if r:                                  # (only STOP/QUIT can reach the engine while a BGEN waits here;
            q = sys.stdin.readline().strip()   #  a QUIT ends the fake)
            if not q or q == "QUIT":
                sys.exit(0)
    slot = free[0]
    print(f"BPLACE {slot} new none", flush=True)
    print(f"BQ {slot} 1", flush=True)
    time.sleep(0.02)                        # the engine's prompt read
    log.write(f"BGEN {ids[0]}\n"); log.flush()
    conv = ids[0]
    seen[conv] = seen.get(conv, 0) + 1
    if seen[conv] <= 2:
        # the engine's own give is still completing: the admission refuses with the marker (RCA item C - the
        #  request waits the give out and tries a slot again; it is never failed for memory).  Nothing was read
        #  into the slot: its last line is this BRA, and the slot comes back DELAY after it.
        print(f"BRA {slot} 0 solo", flush=True)
        free_at[slot] = time.time() + DELAY
        continue
    # the give completed: the admission goes on in the slot - its BRA, then its own BT lines and BDONE
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=20.0 wait_ms=0.0", flush=True)
    for i in range(len(REPLY)):
        time.sleep(0.01)
        print(f"BT {slot} {REPLY[i]}", flush=True)
    print(f"BDONE {slot} {len(REPLY)} stop 1.0", flush=True)
    free_at[slot] = time.time() + DELAY
'''


class SeveralWithoutRoom(unittest.TestCase):
    """Requests no slot has room for, all at once: each waits the engine's own give out (paul-kv-giveway-164k-2,
    RCA item C - it is never failed for memory), tries a slot again, and is ANSWERED; the engine stays clean for
    the next one.  The retired shape had the main context answer them one after the other, and 1.3.7-1.3.9's had
    them fail honestly - neither is what a conversation within --max-context gets now."""

    def run_all(self, n, new):
        with tempfile.TemporaryDirectory() as tmp:
            script, log = Path(tmp) / "fake.py", Path(tmp) / "log"
            script.write_text(NO_ROOM, encoding="utf-8")
            real = QE.subprocess.Popen
            with mock.patch.object(QE.StrataEngine, "NO_ROOM_WAIT_S", 0.1), \
                    mock.patch.object(QE.subprocess, "Popen",
                                      lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                    contextlib.redirect_stdout(io.StringIO()):
                eng = QE.StrataEngine("saguaro-qfn", ["--batch", "3", "--log", str(log)])
                out, err, took = {}, {}, {}

                def one(k):
                    t0 = time.monotonic()
                    try:
                        out[k] = [t for t in eng.generate_batched([1000 * k] + PROMPT, new, {}, threading.Event())
                                  if t is not None]
                        err[k] = None
                    except EngineOutOfVram as e:
                        out[k], err[k] = [], e
                    took[k] = time.monotonic() - t0
                try:
                    th = [threading.Thread(target=one, args=(k,), daemon=True) for k in range(2, 2 + n)]
                    for t in th:
                        t.start()
                    for t in th:
                        t.join(60)
                    state = (eng.no_room, any(eng.slot_busy), eng.alive())
                finally:
                    eng.unload()
            return out, err, took, state, log.read_text().split("\n")

    def test_one_alone_is_answered(self):
        out, err, took, state, log = self.run_all(1, 10)
        self.assertIsNone(err[2])                         # (no memory refusal: RCA item C)
        self.assertEqual(out[2], REPLY)                   # the answer completes
        self.assertLess(took[2], 15.0)                    # (two waits and a retry - not a hang)
        self.assertEqual(state, (0, False, True))         # (no_room given back, every slot free, the engine on)
        self.assertTrue([ln for ln in log if ln == f"BGEN {1000 * 2}"], log)
        self.assertFalse([ln for ln in log if ln.startswith(("GEN", "BROKEN"))], log)

    def test_several_do_not_stop_each_other(self):
        out, err, took, state, log = self.run_all(4, 60)
        self.assertEqual(err, {k: None for k in range(2, 6)})
        self.assertEqual({k: out[k] for k in out}, {k: REPLY for k in range(2, 6)})
        self.assertLess(max(took.values()), 30.0)
        self.assertEqual(state, (0, False, True))
        for k in range(2, 6):                                 # every request reached its admissions
            self.assertTrue([ln for ln in log if ln == f"BGEN {1000 * k}"], log)
        self.assertFalse([ln for ln in log if ln.startswith(("GEN", "BROKEN"))], log)


class EngineSpeaksIt(unittest.TestCase):
    """The engine half.  PLAN-takeover-dead-code: the SAGUARO_SLOT_TAKEOVER machinery is gone - its landing
    (takeover_land) carried the engine's only standalone BADM lines, so the engine answers no request with a
    BADM any more.  A BGEN the slots cannot take is refused (ERR BGEN:); a memory shortfall waits or gives way
    in the slot (SCHED-2, D-001), never a BADM."""

    def test_the_engine_speaks_no_badm(self):
        """(PLAN-takeover-dead-code: the takeover - TakeoverJob, its queue/worker, takeover_land and its two
        BADM prints, slot_pregrow - and the SAGUARO_SLOT_TAKEOVER settings are deleted; the engine carries
        none of it and prints no standalone BADM line.)"""
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        self.assertNotIn("adm_ram = err.rfind(", src)
        self.assertNotIn("TakeoverJob", src)
        self.assertNotIn("takeover_queue.push_back", src)
        self.assertNotIn("auto takeover_land", src)
        self.assertNotIn("SAGUARO_SLOT_TAKEOVER", src)
        self.assertEqual(src.count('protocol_printf("BADM '), 0)


class SetupOneCardCheck(unittest.TestCase):
    """The setup half (saguaro.py's qfn_parallel_slot_check): one card does not get --parallel N past its
    slot budget - a slot holds its conversation's whole K/V there (SAGUARO_ELASTIC_SLOTS_MIB a card), and a
    context whose K/V outgrows it is refused with the numbers and the way out."""

    def check(self, **kw):
        import saguaro as maya
        said = []
        with mock.patch.object(maya, "fail", side_effect=lambda msg, hint="": said.append((msg, hint))):
            maya.qfn_parallel_slot_check(**kw)
        return said[0] if said else None

    def base(self, **kw):
        kw.setdefault("shown", "Qwen4-35B-A3B-UD-Q4_K_XL")
        kw.setdefault("par", 2)
        kw.setdefault("ctx", 262144)
        kw.setdefault("kv_bytes", 10560)           # (Qwen4-35B-A3B: 10 QSA layers x 1,056 B, families.qwen4)
        kw.setdefault("n_cards", 1)
        kw.setdefault("env", {})
        return kw

    def test_one_card_past_its_budget_is_refused(self):
        got = self.check(**self.base())
        self.assertIsNotNone(got)
        msg, hint = got
        self.assertIn("--parallel 2", msg)
        self.assertIn("SAGUARO_ELASTIC_SLOTS_MIB", msg)
        self.assertIn("--parallel 1", hint)       # (the way out: the one slot holds any context)

    def test_a_context_within_the_budget_passes(self):
        self.assertIsNone(self.check(**self.base(ctx=65536)))     # (64K x 10.6 KB ~ 0.7 GB < the 1 GiB default)

    def test_a_raised_budget_passes(self):
        env = {"SAGUARO_ELASTIC_SLOTS_MIB": "4096"}
        self.assertIsNone(self.check(**self.base(ctx=262144, env=env)))

    def test_several_cards_and_parallel_one_pass(self):
        self.assertIsNone(self.check(**self.base(n_cards=2)))     # (each card its own budget)
        self.assertIsNone(self.check(**self.base(par=1)))

    def test_lean_or_off_slots_pass(self):
        """A lean slot holds no VRAM arrays backed from a budget (its K/V is the host's): nothing to refuse."""
        self.assertIsNone(self.check(**self.base(env={"SAGUARO_ELASTIC_SLOTS": "lean"})))
        self.assertIsNone(self.check(**self.base(env={"SAGUARO_ELASTIC_SLOTS": "0"})))


if __name__ == "__main__":
    unittest.main()