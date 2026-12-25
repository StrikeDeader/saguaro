"""PLAN-room-wait-bound under the one-mode contract (PLAN-solo-loop-removal): a request that waits for slot memory
must not wait for ever - and the main context is no longer the place it ends up.  serve/qfn_engine.py's batch-admit
refusal (a BRA 0 ram / solo) lets a request no slot has memory for wait until another one ends and tries a slot
again, and with nothing running to give memory back it fails honestly (serve/test_batch_admit_fallback.py pins that
half).  What the room-wait bound adds: after ROOM_ELDER_TRIES refused tries or ROOM_ELDER_WAIT_S seconds (whichever
is first), the waiting request becomes an elder - new requests that have not started wait behind it, so the running
ones end and room comes back - and a prompt that cannot fit the context even alone is refused at once with its
sizes (ContextTooLong).  The fake engines here speak the compiled engine's lines and simulate the engine's own
admission giving room on the retry (PLAN-solo-loop-removal step 1: an admission short of RAM rests the parked
conversations and shrinks the cache before it refuses, and the retry finds room), because that is the production
premise the wait-and-retry rides on.

The properties the plan names, CPU-only against fake engines (the shape of serve/test_batch_admit_fallback.py's):
  * never-idle server: with requests arriving without end keeping the slots busy, the waiting request is answered in
    a slot within its bound - it becomes an elder, the arrivals wait behind it, and no GEN is ever sent;
  * several waiting at once: each is refused, waits, becomes an elder, and is answered in its slot when the retry
    finds room; one that arrives while an elder waits still waits behind it and is answered after it;
  * cancel while waiting: the waiting request ends at once, clean and without tokens; a request waiting behind an
    elder cancels at any time too, and the elder's wait is none the worse;
  * too large: a prompt that cannot fit the context even alone ends in a clear error naming the sizes
    (ContextTooLong, the server's context_length_exceeded code), not a wait - one within the context still waits
    and is answered.

    nice -n 19 /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_room_wait_bound -v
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
from serve.test_batch_admit_fallback import NO_ROOM, PROMPT

REPLY = [11, 12, 257]

# A server that is never idle: no slot ever has room for the elder's conversation (its prompt starts at 700000+)
# until it has waited its bound out and tried again - then the engine's admission gives it room (the retry finds
# room, as it does when the admission rested the parked conversations and shrank the cache).  Every other BGEN
# decodes in its slot (its BRA, then its own BT lines and the BDONE).  A GEN is the driver's retired solo leg: the
# fake says so in the log rather than answer it.  What each request was is noted in the log, in the order the
# engine ran them.
ELDER_LOAD = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
DELAY = 0.3            # a slot comes back this long after its last line went out (the reason is NO_ROOM's in
                       #  serve/test_batch_admit_fallback.py): the driver's consumer reads a slot's terminal line
                       #  (BRA 0 / BDONE) within milliseconds, and the engine places the next request on the slot
                       #  only once that read is done - placing onto a slot whose terminal line is still unread
                       #  would put two conversations' lines on one slot queue, and the driver drops a line it
                       #  does not handle (the request then waits for a line that is gone)
free_at = {}           # slot -> the time its last line may be considered read
q, stop = queue.Queue(), threading.Event()
def read():
    for line in sys.stdin:
        s = line.strip()
        if s == "QUIT":
            q.put(["QUIT"]); return
        if s == "STOP":
            stop.set(); continue
        if s and not s.startswith(("BSTOP", "BYIELD")):
            q.put(s.split())
    q.put(["QUIT"])
threading.Thread(target=read, daemon=True).start()
REPLY = [11, 12, 257]
elder_first = 0.0
while True:
    f = q.get()
    if not f or f[0] == "QUIT":
        break
    if f[0] not in ("GEN", "BGEN"):
        continue
    ids = [int(x) for x in f[-1].split(",")]
    if f[0] == "GEN":
        note("BROKEN: the driver sent GEN - the solo leg is gone (PLAN-solo-loop-removal)")
        continue
    while True:                               # the engine places (PLAN-p5-conv-identity item 5, D-003): the BGEN
        now = time.time()                     #  names no slot, and a BGEN with every slot still held waits here
        free = [b for b in range(slots) if free_at.get(b, 0) <= now]   #  for one to come back (the request holds
        if free:                              #  the control lines while it waits, so no other BGEN can arrive)
            break
        time.sleep(0.02)
    slot = free[0]
    print(f"BPLACE {slot} new none", flush=True)
    print(f"BQ {slot} 1", flush=True)
    time.sleep(0.02)                        # the engine's prompt read: it answers a placed request only after
                                            #  reading it (the slot's last line is read by the driver's consumer
                                            #  before the next placement - DELAY above)
    if ids[0] >= 700000:                       # the elder's conversation: no slot has room for it while it first
        now = time.time()                      #  waits; once it has waited its bound out the admission gives room
        if not elder_first:
            elder_first = now
        if now - elder_first < 1.0:
            note(f"REJECT {ids[0]}")
            print(f"BRA {slot} 0 solo", flush=True)
            free_at[slot] = time.time() + DELAY   # (nothing was read into it: its last line is this BRA)
            continue
        note(f"ADMIT {ids[0]}")
        time.sleep(0.2)                        # (the answer takes a moment: the arrivals wait behind it meanwhile)
        print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=200.0 wait_ms=0.0", flush=True)
        for i in range(3):
            time.sleep(0.03)
            print(f"BT {slot} {REPLY[i]}", flush=True)
        print(f"BDONE {slot} 3 stop 180.0", flush=True)
        free_at[slot] = time.time() + DELAY
        continue
    # it fits: it decodes in its slot - its BRA, then its own BT lines and the BDONE
    n = 6
    note(f"BGEN {ids[0]}")
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=20.0 wait_ms=0.0", flush=True)
    for i in range(n):
        time.sleep(0.03)
        print(f"BT {slot} {REPLY[i % len(REPLY)]}", flush=True)
    print(f"BDONE {slot} {n} stop 180.0", flush=True)
    free_at[slot] = time.time() + DELAY
    continue
'''

# The engine gives room on the retry: a conversation's first admission is refused (nothing read, BRA 0 solo) and
# its second is answered in the slot - the shape the production retry rides on (the engine's own admission rested
# the parked conversations and shrank the cache before it refused, PLAN-solo-loop-removal step 1).  `--always <id>`
# names a conversation the engine answers at once: it arrives when the slots that were busy have ended, so its
# admission finds room the first time.
GIVE_ROOM = r'''import sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
always = int(args[args.index("--always") + 1])
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
REPLY = [11, 12, 257]
tried = {}
DELAY = 0.3            # a slot comes back this long after its last line went out (the reason is NO_ROOM's in
                       #  serve/test_batch_admit_fallback.py)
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
        note(f"BROKEN: the driver sent {f[0]} - the solo leg is gone (PLAN-solo-loop-removal)")
        continue
    ids = f[-1].split(",")
    first = int(ids[0])
    while True:                               # the engine places (PLAN-p5-conv-identity item 5, D-003): the BGEN
        now = time.time()                     #  names no slot, and a BGEN with every slot still held waits here
        free = [b for b in range(slots) if free_at.get(b, 0) <= now]   #  for one to come back (the request holds
        if free:                              #  the control lines while it waits; a QUIT is read next loop round)
            break
        time.sleep(0.02)
    slot = free[0]
    print(f"BPLACE {slot} new none", flush=True)
    print(f"BQ {slot} 1", flush=True)
    time.sleep(0.02)                        # the engine's prompt read (see ELDER_LOAD)
    tried[first] = tried.get(first, 0) + 1
    if tried[first] > 1 or first == always:
        note(f"ADMIT {first}")
        print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=20.0 wait_ms=0.0", flush=True)
        for i in range(3):
            time.sleep(0.01)
            print(f"BT {slot} {REPLY[i]}", flush=True)
        print(f"BDONE {slot} 3 stop 1.0", flush=True)
        free_at[slot] = time.time() + DELAY
    else:
        note(f"REJECT {first}")
        print(f"BRA {slot} 0 solo", flush=True)
        free_at[slot] = time.time() + DELAY   # (nothing was read into it: its last line is this BRA)
'''


def wait_for(predicate, timeout=5.0, step=0.02):
    """Waits until predicate() holds (or the timeout passes); says whether it got there."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def log_lines(log):
    """The fake engines' log lines: they write with a literal \\n (as serve/test_batch_admit_fallback.py's do),
    which is one line to splitlines() - split on both."""
    out = []
    for ln in log.read_text().splitlines():
        out.extend(ln.split("\\n"))
    return [x for x in out if x]


class Request(threading.Thread):
    """One request against the engine, in its own thread: what it yielded, what ended it."""

    def __init__(self, eng, ids, max_new, cancel=None):
        super().__init__(daemon=True)
        self.eng, self.ids, self.max_new = eng, ids, max_new
        self.cancel = cancel if cancel is not None else threading.Event()
        self.out, self.raised = [], None

    def run(self):
        try:
            for t in self.eng.generate_batched(self.ids, self.max_new, {}, self.cancel):
                if t is not None:
                    self.out.append(t)
        except Exception as e:                        # noqa: BLE001 - each test says what it expected
            self.raised = e


def hold_a_slot(eng, slot, for_s):
    """A request runs in `slot` for `for_s` seconds (the driver's own slot state: no engine process behind it)."""
    with eng.slot_cv:
        eng.slot_busy[slot] = True

    def end():
        with eng.slot_cv:
            eng.slot_busy[slot] = False
            eng.slot_cv.notify_all()
    t = threading.Timer(for_s, end)
    t.start()
    return t


class RoomWaitBound(unittest.TestCase):
    """The driver against fake engines: what the room-wait bound makes of a request no slot has memory for."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def start_engine(self, script_text, args):
        """The driver with its engine replaced by `script_text` (its lines as the compiled engine's); every print
        the driver makes is captured, and the engine's own notes go to the log."""
        script = Path(self.tmp.name) / "fake.py"
        script.write_text(script_text, encoding="utf-8")
        log = Path(self.tmp.name) / "log"
        real = QE.subprocess.Popen
        said = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(
            QE.subprocess, "Popen",
            lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)))
        stack.enter_context(contextlib.redirect_stdout(said))
        eng = QE.StrataEngine("saguaro-qfn", [*args, "--log", str(log)])
        self.addCleanup(eng.unload)
        return eng, said, log

    def drain(self, *requests):
        for r in requests:
            r.join(30)
            self.assertFalse(r.is_alive(), "a request did not end - the wait is not bounded")
            self.assertIsNone(r.raised, f"the request ended with {r.raised!r}")


class NeverIdleServer(RoomWaitBound):
    """Requests arrive without end and keep the slots busy: the waiting request is answered in a slot."""

    def test_the_waiting_request_is_answered_in_a_slot_despite_endless_arrivals(self):
        """The plan's own shape: a never-idle server.  Two requests decode over and over (no slot is ever idle for
        long), the elder's conversation is refused while it waits; after its bound (ROOM_ELDER_WAIT_S here) it is
        an elder, the arrivals wait behind it, and the retry finds room - the engine's admission gives it a slot and
        it is answered there, while no GEN is ever sent (the solo leg is gone)."""
        with mock.patch.object(QE.StrataEngine, "ROOM_ELDER_TRIES", 3600), \
                mock.patch.object(QE.StrataEngine, "ROOM_ELDER_WAIT_S", 0.4):
            eng, said, log = self.start_engine(ELDER_LOAD, ["--batch", "3"])
            hold_a_slot(eng, 2, 2.0)                  # (a slot held while the elder waits: its wait always finds
                                                     #  something running, so no retry finds nothing to give room)
            stop = threading.Event()
            done = []

            def stream():
                while not stop.is_set():
                    r = Request(eng, [1000 * (len(done) % 7 + 1)] + PROMPT, 6)
                    r.start()
                    r.join(30)
                    done.append(r)

            streams = [threading.Thread(target=stream, daemon=True) for _ in range(2)]
            for t in streams:
                t.start()
            time.sleep(0.25)                          # (the slots are busy with them: the server is never idle)
            elder = Request(eng, [777777] + PROMPT, 8)
            elder.start()
            self.assertTrue(wait_for(lambda: bool(eng.room_elders), timeout=15.0),
                            "the waiting request never became an elder")
            self.assertTrue(wait_for(lambda: eng.room_blocked >= 1, timeout=15.0),
                            "the arrivals do not wait behind the elder")
            elder.join(30)
            self.assertFalse(elder.is_alive(), "the waiting request waited for ever on a never-idle server")
            self.assertIsNone(elder.raised)
            self.assertEqual(elder.out, REPLY)        # the whole answer, in a slot
            self.assertIn("could not hold this conversation", said.getvalue())   # (the refusals it waited through)
            lines = log_lines(log)
            rejects = [i for i, ln in enumerate(lines) if ln == "REJECT 777777"]
            admits = [i for i, ln in enumerate(lines) if ln == "ADMIT 777777"]
            self.assertTrue(rejects and admits, lines)   # refused while it waited, answered on the retry
            bgens = [i for i, ln in enumerate(lines) if ln.startswith("BGEN ")]
            self.assertTrue([i for i in bgens if i < rejects[0]],
                            "the server was never idle: requests ran before it")
            self.assertFalse([ln for ln in lines if ln.startswith(("GEN", "BROKEN"))],
                             "the retired solo leg went out")
            stop.set()
            for t in streams:
                t.join(30)
                self.assertFalse(t.is_alive())
            self.drain(*done)
            self.assertEqual((eng.no_room, eng.room_blocked, any(eng.slot_busy)), (0, 0, False))
            self.assertEqual(eng.room_elders, set())


class SeveralWaiting(RoomWaitBound):
    """Requests no slot has room for, all at once: each waits, becomes an elder, and is answered in its slot when
    the retry finds room - and one that arrives while an elder waits is answered after it, not starved."""

    def test_several_refused_requests_are_answered_in_their_slots_and_a_late_one_waits_behind_an_elder(self):
        """Three requests no slot has room for wait for a running one to end (its end frees them); each is refused
        once on the way and becomes an elder after its bound, and a request that arrives while they wait waits behind
        them (room_blocked).  When the room comes back (the held slot ends) the engine gives it room on the retry and
        all three are answered in their slots, the late one after them - the bound never starves it."""
        with mock.patch.object(QE.StrataEngine, "ROOM_ELDER_TRIES", 3600), \
                mock.patch.object(QE.StrataEngine, "ROOM_ELDER_WAIT_S", 1.0):
            eng, said, log = self.start_engine(GIVE_ROOM, ["--batch", "3", "--always", "5000"])
            hold_a_slot(eng, 2, 4.0)                  # (one request runs for a moment: the three wait for its end)
            reqs = [Request(eng, [1000 * k] + PROMPT, 40) for k in (2, 3, 4)]
            for r in reqs:                            # (all at once: each is refused, waits for room, none of them
                r.start()                             #  an elder until it has waited its bound out)
            # (PLAN-takeover-dead-code item 2: the refusal is the slot's own BRA now, and the fake places each
            #  request on its own slot - reusing a slot whose BRA is still unread would put two conversations'
            #  lines on one slot queue, and the driver drops a line it does not handle.  Each wait ends when the
            #  next request gives its slot back, so the three waits stagger rather than overlap as they did when
            #  the control-line BADM refused all three onto one shared slot: what is pinned here is that the wait
            #  begins - each request is refused once on the way (below), becomes an elder, and is answered.)
            self.assertTrue(wait_for(lambda: eng.no_room >= 1, timeout=10.0),
                            "the refused requests do not wait for room")
            self.assertTrue(wait_for(lambda: len(eng.room_elders) >= 1, timeout=10.0),
                            "the waiting requests never become elders")
            late = Request(eng, [5000] + PROMPT, 40)  # (it arrives while they wait)
            late.start()
            self.assertTrue(wait_for(lambda: eng.room_blocked >= 1, timeout=10.0),
                            "the new request does not wait behind the elder")
            self.drain(*reqs, late)
            for r in reqs:
                self.assertEqual(r.out, REPLY)        # the whole answer, in a slot
            self.assertEqual(late.out, REPLY)
            lines = log_lines(log)
            rejects = sorted(ln.split()[1] for ln in lines if ln.startswith("REJECT "))
            admits = [ln.split()[1] for ln in lines if ln.startswith("ADMIT ")]
            self.assertEqual(rejects, ["2000", "3000", "4000"])        # each refused once, then given room
            self.assertEqual(sorted(admits), ["2000", "3000", "4000", "5000"])
            self.assertEqual(admits[-1], "5000")                       # the late one is answered after the elders
            self.assertFalse([ln for ln in lines if ln.startswith(("GEN", "BROKEN"))],
                             "the retired solo leg went out")
            self.assertEqual((eng.no_room, eng.room_blocked, any(eng.slot_busy)), (0, 0, False))
            self.assertEqual(eng.room_elders, set())


class CancelWhileWaiting(RoomWaitBound):
    """Cancel and disconnect at any time, as before: the wait ends at once, clean."""

    def test_cancelling_the_waiting_request_ends_it_and_lets_the_others_go_on(self):
        with mock.patch.object(QE.StrataEngine, "ROOM_ELDER_TRIES", 1):
            eng, said, log = self.start_engine(NO_ROOM, ["--batch", "3"])
            hold_a_slot(eng, 1, 2.0)                  # (a request runs: the elder waits for its end)
            cancel = threading.Event()
            elder = Request(eng, [6000] + PROMPT, 10, cancel)
            elder.start()
            self.assertTrue(wait_for(lambda: bool(eng.room_elders)), "the waiting request never became an elder")
            cancel.set()
            elder.join(10)
            self.assertFalse(elder.is_alive())
            self.assertIsNone(elder.raised)
            self.assertEqual(elder.out, [])           # no answer: it was cancelled while it waited
            self.assertEqual((eng.no_room, eng.room_blocked, eng.room_elders), (0, 0, set()))

    def test_a_rank_0_request_never_becomes_the_elder(self):
        """It runs only when no higher rank waits: behind it as an elder, they and it would wait for each other."""
        eng, said, log = self.start_engine(NO_ROOM, ["--batch", "3"])
        for rank, elder in ((0, False), (None, True), (5, True)):
            hold_a_slot(eng, 1, 5.0)
            cancel = threading.Event()

            def wait(rank=rank, cancel=cancel):
                for _ in eng._leave_slot(0, "solo", cancel, 5, tries=eng.ROOM_ELDER_TRIES, rank=rank):
                    pass
            t = threading.Thread(target=wait, daemon=True)
            t.start()
            self.assertTrue(wait_for(lambda: eng.no_room == 1))
            self.assertEqual(wait_for(lambda: bool(eng.room_elders), timeout=0.7), elder, rank)
            cancel.set()
            t.join(5)
            self.assertFalse(t.is_alive())
            eng._room_elder_leave(cancel)

    def test_a_request_waiting_behind_an_elder_cancels_at_any_time(self):
        with mock.patch.object(QE.StrataEngine, "ROOM_ELDER_TRIES", 1):
            eng, said, log = self.start_engine(NO_ROOM, ["--batch", "3"])
            hold_a_slot(eng, 1, 2.0)
            cancel_e = threading.Event()
            elder = Request(eng, [6000] + PROMPT, 10, cancel_e)
            elder.start()
            self.assertTrue(wait_for(lambda: bool(eng.room_elders)))
            cancel_d = threading.Event()
            late = Request(eng, [5000] + PROMPT, 10, cancel_d)
            late.start()
            self.assertTrue(wait_for(lambda: eng.room_blocked >= 1),
                            "the new request does not wait behind the elder")
            self.assertNotIn("BGEN 5000", log.read_text(), "the request behind the elder started anyway")
            cancel_d.set()
            late.join(10)
            self.assertFalse(late.is_alive())
            self.assertIsNone(late.raised)
            self.assertEqual(late.out, [])
            self.assertTrue(eng.room_elders, "cancelling the one behind the elder ended the elder's wait")
            cancel_e.set()
            elder.join(10)
            self.assertFalse(elder.is_alive())
            self.assertIsNone(elder.raised)
            self.assertEqual((eng.no_room, eng.room_blocked, eng.room_elders), (0, 0, set()))


class TooLarge(RoomWaitBound):
    """A prompt that cannot fit even alone gets a clear error that says so and the size, not a wait."""

    # @rule CTX-2
    def test_a_prompt_that_cannot_fit_even_alone_is_refused_with_its_sizes(self):
        eng, said, log = self.start_engine(NO_ROOM, ["--batch", "3"])
        eng.max_context = 100                         # (the engine's context: the conversation outgrows it)
        r = Request(eng, [7] * 150, 8)
        r.start()
        r.join(10)
        self.assertFalse(r.is_alive())
        self.assertIsInstance(r.raised, QE.ContextTooLong)
        self.assertIsInstance(r.raised, ValueError)   # (the server ends it as a 400, with this code)
        self.assertEqual(r.raised.code, "context_length_exceeded")
        self.assertIn("150", str(r.raised))
        self.assertIn("100", str(r.raised))
        self.assertEqual(r.out, [])
        self.assertNotIn("waits for one of", said.getvalue())    # (no wait, and no fallback: the error says it
        self.assertNotIn("goes on in the solo session", said.getvalue())   #  outright)
        self.assertFalse(any(eng.slot_busy), "the slot was not given back")

    # @rule CTX-2
    def test_a_prompt_within_the_context_still_waits_and_is_answered(self):
        eng, said, log = self.start_engine(GIVE_ROOM, ["--batch", "3", "--always", "9"])
        eng.max_context = 100
        hold_a_slot(eng, 0, 1.0)                      # (a request runs: the wait has something to wait for)
        r = Request(eng, [7] * 50, 8)                 # (50 + 8 fit the 100: the wait stands, and the retry is
        r.start()                                     #  answered in a slot - the main context is no longer a home)
        r.join(20)
        self.assertFalse(r.is_alive())
        self.assertIsNone(r.raised)
        self.assertEqual(r.out, REPLY)
        lines = log_lines(log)
        self.assertEqual([ln for ln in lines if ln.startswith("REJECT ")], ["REJECT 7"])
        self.assertEqual([ln for ln in lines if ln.startswith("ADMIT ")], ["ADMIT 7"])
        self.assertFalse([ln for ln in lines if ln.startswith(("GEN", "BROKEN"))],
                         "the retired solo leg went out")
        self.assertFalse(any(eng.slot_busy), "the slot was not given back")


if __name__ == "__main__":
    unittest.main()