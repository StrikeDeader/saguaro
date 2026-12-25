"""serve/test_line_pause.py - P3 item 5 (ARCH 1.2, PLAN-p3-line-protocol): the interim pause/wait lines -
`BPAUSE <slot> <cause> <bytes>`, `BRESUME <slot> <paused_ms>`, `BWAIT <slot> <reason>` - handled by the QFN
driver as heartbeats carrying their reason (causes / reasons: memory, game, vision, card_in_use,
deadlock_break).  The recorded session shape ARCH 1.2 names - tokens, BPAUSE, heartbeats, BRESUME, tokens,
BDONE - is replayed through the real driver against a fake engine process, and what the architecture promises
is pinned:

  * the stream continues across the pause - every token, in order, none sent twice;
  * the slot stays reserved during the pause (P3-BREAKDOWN Q8: BPAUSE does NOT free the server's slot record -
    only BDONE does, as today);
  * the reason reaches the heartbeat - the pause line's cause is what the driver carries when it yields the
    heartbeat (self.last_pause, what the 10 s HTTP heartbeats carry, SCHED-11), and the logs say the cause,
    the bytes and the length;
  * a paused request never times out by itself (SCHED-11: no server default deadline - the solo path's #481
    silence allowance waits for the BRESUME), while a client deadline still ends the wait as QueueWaitExpired
    and the #481 watchdog still ends an engine that goes quiet WITHOUT pausing;
  * cancel during a pause ends cleanly (the driver's BSTOP, the slot freed at its BDONE);
  * the pause facts reach /metrics (saguaro_pause_seconds_total{cause}, saguaro_paused_bytes{cause}; MEM-9's
    cause/bytes/length, OBS-1 keeping the Monitor page clean).

CPU only, against fake engines speaking the compiled engine's lines (BGEN admission, BPLACE/BQ, the read's
BRA, BT/BDONE; the pause lines BPAUSE/BWAIT/BRESUME where the waits are exercised).  No GPU, no engine build.
The engine half of the protocol - when the engine prints these lines - is p3-pause-engine's.

    python -m unittest serve.test_line_pause -v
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

from serve import qfn_engine as QE  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402

PROMPT = [1000 + i for i in range(9)]
MAX_NEW = 8
REPLY = [11, 12, 300, 301]          # the batch fakes' answer: a pause after its second BT token
REPLY_CANCEL = [11, 12]             # the cancel fake's: the pause ends it after these

# A batch admission queued on its slot (BPLACE + BQ, the read silent, then BRA 1 and the slot's own BT
# lines - PLAN-takeover-dead-code item 2: no control-line PP/RDONE/T/DONE/BADM), the conversation paused
# mid-answer: BPAUSE, a BWAIT heartbeat of the still-pending wait, BRESUME.
FAKE_PAUSE = r'''import sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
PAUSE_S = float(args[args.index("--pause-s") + 1]) if "--pause-s" in args else 0.5
RESUME_MS = int(args[args.index("--resume-ms") + 1]) if "--resume-ms" in args else 500
log = open(args[args.index("--log") + 1], "a") if "--log" in args else None
def note(s):
    if log is not None:
        log.write(s + "\n"); log.flush()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
REPLY = [11, 12, 300, 301]
made = 0
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line or line == "QUIT" or line == "STOP" or line.startswith(("BSTOP", "BYIELD")):
        continue
    f = line.split()
    if f[0] not in ("BGEN", "BGENI"):
        continue
    slot, ids = 0, [int(x) for x in f[-1].split(",")]   # (PLAN-p5-conv-identity: the engine places - BGEN names no slot)
    print(f"BPLACE {slot} new none", flush=True)
    print(f"BQ {slot} 1", flush=True)            # (PLAN-takeover-dead-code item 2: the request is queued - its
    note(f"BGEN {slot} {ids[0]}")                #  read runs on the slot's own lines)
    got = 0
    while got < len(ids):                        # the read, in chunks (silent: the read's own answer is the BRA)
        got = min(len(ids), got + 128)
        time.sleep(0.01)
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=40.0 wait_ms=0.0", flush=True)
    want = max(min(int(f[1]), len(REPLY) - made), 0)
    for i in range(want):                        # the slot's own tokens; a pause in the middle of them
        time.sleep(0.02)
        print(f"BT {slot} {REPLY[made]}", flush=True)
        made += 1
        if i == 1:                               # (the engine paused the conversation after two tokens)
            note("BPAUSE")
            print(f"BPAUSE {slot} memory 1048576", flush=True)
            time.sleep(PAUSE_S / 2)
            print(f"BWAIT {slot} memory", flush=True)   # (a heartbeat of the wait while it stays paused)
            time.sleep(PAUSE_S / 2)
            note(f"BRESUME {RESUME_MS}")
            print(f"BRESUME {slot} {RESUME_MS}", flush=True)
    print(f"BDONE {slot} {made} stop 1.0", flush=True)
'''

# SAGUARO_SLOT_ADMIT: the admission reads beside the slots (BQ), waits for the vision tower (BWAIT), then
# starts in the slot (BRA 1) - the admission wait's own reader sees the wait line.
FAKE_BWAIT = r'''import sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
WAIT_S = float(args[args.index("--wait-s") + 1]) if "--wait-s" in args else 0.3
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
REPLY = [11, 12, 300, 301]
made = 0
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line or line == "QUIT" or line == "STOP" or line.startswith(("BSTOP", "BYIELD")):
        continue
    f = line.split()
    if f[0] not in ("BGEN", "BGENI"):
        continue
    slot, ids = 0, [int(x) for x in f[-1].split(",")]   # (PLAN-p5-conv-identity: the engine places - BGEN names no slot)
    print(f"BPLACE {slot} new none", flush=True)
    print(f"BQ {slot} 1", flush=True)            # (the read goes on beside the slots, on the slot's lines)
    print(f"BWAIT {slot} vision", flush=True)    # (the vision tower holds the card: the admission waits)
    time.sleep(WAIT_S)
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=7.0 stage_ms=0 wait_ms=1.0", flush=True)
    want = max(min(int(f[1]), len(REPLY) - made), 0)
    for _ in range(want):
        time.sleep(0.02)
        print(f"BT {slot} {REPLY[made]}", flush=True)
        made += 1
    print(f"BDONE {slot} {made} stop 1.0", flush=True)
'''

# A conversation paused mid-answer that is then cancelled: the fake waits for the driver's BSTOP (its stdin
# reader thread runs while it "pauses") and answers the stopped slot's BDONE; with no BSTOP it resumes and
# finishes, so the fake never wedges.
FAKE_CANCEL = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a") if "--log" in args else None
def note(s):
    if log is not None:
        log.write(s + "\n"); log.flush()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
q = queue.Queue()
def reader():
    for line in sys.stdin:
        s = line.strip()
        if s == "QUIT":
            q.put(["QUIT"]); return
        if s and not s.startswith("BYIELD"):
            q.put(s.split())
    q.put(["QUIT"])
threading.Thread(target=reader, daemon=True).start()
REPLY = [11, 12]
made = 0
while True:
    f = q.get()
    if not f or f[0] == "QUIT":
        break
    if f[0] == "BSTOP":
        note("BSTOP")                            # (the driver stopped the paused slot: its BDONE follows)
        print(f"BDONE {f[1]} {made} stop 1.0", flush=True)
        continue
    if f[0] not in ("BGEN", "BGENI"):
        continue
    slot, ids = 0, [int(x) for x in f[-1].split(",")]   # (PLAN-p5-conv-identity: the engine places - BGEN names no slot)
    print(f"BPLACE {slot} new none", flush=True)
    print(f"BQ {slot} 1", flush=True)            # (PLAN-takeover-dead-code item 2: the read runs on the slot's lines)
    note(f"BGEN {slot} {ids[0]}")
    got = 0
    while got < len(ids):                        # the read, in chunks (silent: the read's own answer is the BRA)
        got = min(len(ids), got + 128)
        time.sleep(0.01)
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=40.0 wait_ms=0.0", flush=True)
    time.sleep(0.02)
    print(f"BT {slot} {REPLY[0]}", flush=True)
    made += 1
    time.sleep(0.02)
    print(f"BT {slot} {REPLY[1]}", flush=True)
    made += 1
    note("BPAUSE")
    print(f"BPAUSE {slot} memory 1048576", flush=True)
    deadline = time.time() + 12.0                # paused: waiting for the driver's BSTOP (a cancel) ...
    stopped = False
    while time.time() < deadline:
        try:
            g = q.get(timeout=0.2)
        except queue.Empty:
            continue
        if g[0] == "BSTOP":
            note("BSTOP")
            print(f"BDONE {slot} {made} stop 1.0", flush=True)
            stopped = True
            break
        if g[0] == "QUIT":
            stopped = True
            break
    if not stopped:                              # ... or, with none coming, on with the answer
        print(f"BRESUME {slot} 12000", flush=True)
        print(f"BDONE {slot} {made} stop 1.0", flush=True)
'''

# (FAKE_SOLO - a solo request, batch_slots=0, on the GEN path - went with that path: PLAN-p3-delete-solo-session)


class LinePause(unittest.TestCase):
    """The real QFN driver against the fake engines above: the pause/wait lines as heartbeats."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "requests.log"
        self._engines = []

    def tearDown(self):
        for eng in self._engines:
            eng.unload()
        self.tmp.cleanup()

    def engine(self, script_text, extra=(), batch="2", silence_s=None):
        """The driver on a fake engine process speaking `script_text` (the QE's Popen, redirected)."""
        script = Path(self.tmp.name) / "fake_qfn.py"
        script.write_text(script_text, encoding="utf-8")
        real = QE.subprocess.Popen

        def popen(cmd, **kw):
            return real([sys.executable, str(script), *cmd[1:]], **kw)

        args = ["--batch", batch, "--log", str(self.log), *extra]
        with mock.patch.object(QE.subprocess, "Popen", popen), \
                contextlib.redirect_stdout(io.StringIO()):
            eng = QE.StrataEngine("saguaro-qfn", args)
        if silence_s is not None:
            eng.silence_s = silence_s            # (#481's allowance, set as the config's would)
        self._engines.append(eng)
        return eng

    def replay(self, eng, cancel=None):
        """One request through the driver: its tokens, and a snapshot of the engine's last pause line on
        every heartbeat (None) the generator yields."""
        out, snaps = [], []
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            for t in eng.generate_batched(list(PROMPT), MAX_NEW, {}, cancel or threading.Event()):
                if t is None:
                    snaps.append(dict(eng.last_pause) if eng.last_pause else None)
                else:
                    out.append(t)
        return out, snaps, said.getvalue()

    def test_the_stream_continues_and_no_token_is_sent_twice(self):
        """The recorded session - tokens, BPAUSE, heartbeats, BRESUME, tokens, BDONE - replayed: the answer
        completes across the pause, every token once, in order (ARCH 1.2: 'the stream continues and no token
        is duplicated'), and the pause's cause/bytes/length are in the driver's log."""
        eng = self.engine(FAKE_PAUSE, extra=("--pause-s", "0.5", "--resume-ms", "500"))
        out, snaps, said = self.replay(eng)
        self.assertEqual(out, REPLY)
        self.assertEqual(len(out), len(set(out)))              # (no token sent twice)
        self.assertTrue(snaps, "the pause produced no heartbeat")
        self.assertEqual(eng.pause_seconds_total, {"memory": 0.5})   # (the BRESUME's paused_ms)
        self.assertEqual(eng.last_pause["kind"], "BRESUME")
        self.assertIn("paused: memory (1,048,576 bytes)", said)
        self.assertIn("resumed after 500 ms (memory)", said)
        self.assertFalse(any(eng.slot_busy))                   # (freed at its BDONE, as today)

    def test_the_slot_stays_reserved_during_the_pause(self):
        """P3-BREAKDOWN Q8: a pause frees the conversation's memory, never its slot index - the slot record
        (busy + claimed) stands through the pause and is given back only at the BDONE."""
        eng = self.engine(FAKE_PAUSE, extra=("--pause-s", "0.8", "--resume-ms", "800"))
        done, result = threading.Event(), {}

        def consume():
            try:
                result["out"] = [t for t in eng.generate_batched(list(PROMPT), MAX_NEW, {},
                                                                 threading.Event()) if t is not None]
            except BaseException as e:                          # noqa: BLE001 - the test reports it
                result["raised"] = e
            finally:
                done.set()

        th = threading.Thread(target=consume, daemon=True)
        th.start()
        samples = []
        while not done.wait(0.03):
            samples.append((eng.slot_busy[0], 0 in eng.slot_claims, 0 in eng.pause_paused,
                            dict(eng.pause_view()["bytes_by_cause"])))
        th.join(30)
        self.assertNotIn("raised", result)
        self.assertEqual(result["out"], REPLY)
        reserved = [s for s in samples if s[0] and s[1] and s[2]]
        self.assertTrue(reserved, samples)                      # (busy + claimed + paused, at once)
        self.assertTrue(any(s[3] == {"memory": 1048576} for s in reserved), samples)
        self.assertFalse(any(eng.slot_busy))                    # (and freed once its BDONE came)
        self.assertEqual(eng.pause_paused, {})

    # @rule SCHED-11
    def test_the_reason_reaches_the_heartbeat(self):
        """Each pause line is a heartbeat carrying its reason: the driver's last_pause - what the 10 s HTTP
        heartbeats carry (SCHED-11) - says the BPAUSE's cause, the BWAIT's reason and the BRESUME's end."""
        eng = self.engine(FAKE_PAUSE, extra=("--pause-s", "0.6", "--resume-ms", "600"))
        out, snaps, _said = self.replay(eng)
        self.assertEqual(out, REPLY)
        kinds = [s["kind"] for s in snaps if s]
        self.assertIn("BPAUSE", kinds)
        self.assertIn("BWAIT", kinds)
        self.assertIn("BRESUME", kinds)
        bp = next(s for s in snaps if s and s["kind"] == "BPAUSE")
        self.assertEqual((bp["slot"], bp["cause"]), (0, "memory"))
        bw = next(s for s in snaps if s and s["kind"] == "BWAIT")
        self.assertEqual(bw["cause"], "memory")

    # @rule SCHED-11
    def test_a_wait_line_during_the_admission_reaches_the_heartbeat(self):
        """SAGUARO_SLOT_ADMIT's admission wait reads the slot's own lines: a BWAIT there is a heartbeat
        carrying the reason (here: the vision tower holds the card), and the wait is over at the BRA."""
        eng = self.engine(FAKE_BWAIT, extra=("--wait-s", "0.3"))
        out, snaps, said = self.replay(eng)
        self.assertEqual(out, REPLY)
        bw = [s for s in snaps if s and s["kind"] == "BWAIT"]
        self.assertTrue(bw, snaps)
        self.assertEqual(bw[0]["cause"], "vision")
        self.assertIn("waits: vision", said)
        self.assertEqual(eng.pause_waiting, {})                 # (the BRA ended the wait)
        self.assertFalse(any(eng.slot_busy))

    # (the solo path's two pause / #481 silence tests went with the GEN request path, PLAN-p3-delete-solo-session:
    #  every request is a slot's, and the slot lines' pauses are the tests above)

    # @rule SCHED-11
    def test_a_client_deadline_still_ends_the_wait(self):
        """SCHED-11's other half: the client's own deadline (X-Saguaro-Max-Wait / max_wait_s, the driver's
        _strata_queue_deadline) still ends a wait as QueueWaitExpired - a pause adds no deadline of its own,
        and none is taken away."""
        eng = self.engine(FAKE_PAUSE, batch="1")
        cancel = threading.Event()
        cancel._strata_queue_deadline = time.monotonic() + 0.3
        with eng.slot_cv:
            eng.slot_busy[0] = True                             # (no slot free: the request waits for one)
        raised = None
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                for _ in eng.generate_batched(list(PROMPT), MAX_NEW, {}, cancel):
                    pass
            except QE.QueueWaitExpired as e:
                raised = e
        self.assertIsNotNone(raised)

    def test_cancel_during_a_pause_ends_cleanly(self):
        """A cancel during a pause: the driver's BSTOP reaches the paused slot, its BDONE follows, the
        request ends with the tokens it had (none duplicated), the slot is freed and the pause state closed -
        no hang, no error."""
        eng = self.engine(FAKE_CANCEL)
        cancel = threading.Event()
        out, raised = [], None

        def cancel_soon():
            time.sleep(0.4)                                     # (into the pause: the slot is paused)
            cancel.set()

        threading.Thread(target=cancel_soon, daemon=True).start()
        t0 = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                for t in eng.generate_batched(list(PROMPT), MAX_NEW, {}, cancel):
                    if t is not None:
                        out.append(t)
            except BaseException as e:                           # noqa: BLE001 - the test reports it
                raised = e
        self.assertIsNone(raised)
        self.assertEqual(out, REPLY_CANCEL)
        self.assertLess(time.monotonic() - t0, 30)               # (the driver's 10 s silence poll saw it)
        self.assertFalse(any(eng.slot_busy))                     # (freed at its BDONE)
        self.assertEqual(eng.pause_paused, {})                   # (the pause ended with the slot)
        self.assertIn("BSTOP", self.log.read_text().splitlines())

    def test_a_memory_end_keeps_the_text_and_says_why(self):
        """D-054: nothing could make room, so the engine ended this one answer (`BWAIT <slot> memory_end ...`, BDONE
        `memory`): no error - the text so far, then the note with the figures, as `length`; the slot is free and the
        next request runs."""
        end = ('    print(f"BWAIT {slot} memory", flush=True)\n'
               '    print(f"BWAIT {slot} memory_end tokens=131072 available_mib=3990 reserve_mib=4096 "\n'
               '          "context_mib=5120 waited_s=120", flush=True)\n'
               '    print(f"BDONE {slot} {made} memory 1.0", flush=True)\n    made = 0\n')
        fake = FAKE_PAUSE.replace('    print(f"BDONE {slot} {made} stop 1.0", flush=True)\n', end)
        fake = fake.replace("REPLY = [11, 12, 300, 301]", "REPLY = [72, 105, 33, 33]")   # (the byte tokenizer's text)
        eng = self.engine(fake, extra=("--pause-s", "0.1"))
        tok = ByteTokenizer()
        eng.tokenizer = tok
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        for _turn in range(2):
            with contextlib.redirect_stdout(io.StringIO()):
                items = list(svc.run(list(PROMPT), False, None, MAX_NEW, {}, threading.Event()))
            text = "".join(v.text for k, v in items if k == "event" and v.kind == "content")
            done = [v for k, v in items if k == "done"]
            self.assertTrue(text.startswith(tok.decode([72, 105, 33, 33])), text)
            self.assertIn("131,072 tokens of context: no memory for it to grow for 120 s", text)
            self.assertIn("3,990 MiB of RAM available, of which 4,096 MiB", text)
            self.assertEqual(done[0]["finish"], "length")
            self.assertFalse(any(eng.slot_busy))

    def test_a_memory_end_line_is_the_ends_not_a_wait(self):
        """(rc2c-nits-141 B8) `BWAIT <slot> memory_end ...` is a growth wait's bounded-stuck END, not a wait: the
        reasons a heartbeat carries are the protocol's own (memory, game, vision, card_in_use, deadlock_break), and
        the end's note rides the answer (D-054). The driver records a real wait reason and leaves the END alone - no
        'waits: memory_end' heartbeat, and no 'memory_end' left in pause_waiting for the BDONE to have to clean."""
        eng = self.engine(FAKE_PAUSE)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            eng._pause_line("BWAIT 0 memory")                       # a real wait: recorded and said once
            eng._pause_line("BWAIT 0 memory_end tokens=131072 available_mib=3990 reserve_mib=4096 "
                            "context_mib=5120 waited_s=120")          # the END: not a wait, left alone
        self.assertEqual(eng.pause_waiting[0]["reason"], "memory")        # the END did not overwrite the wait
        self.assertEqual(eng.last_pause["text"], "slot 0 waits: memory")  # never 'waits: memory_end'
        self.assertNotIn("waits: memory_end", said.getvalue())

    def test_the_pause_facts_reach_the_metrics(self):
        """MEM-9's cause/bytes/length in /metrics (OBS-1: the Monitor page itself stays clean): the seconds
        paused per cause (the BRESUME lines' paused_ms) and the bytes paused right now per cause."""
        eng = self.engine(FAKE_PAUSE, extra=("--pause-s", "0.5", "--resume-ms", "500"))
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in eng.generate_batched(list(PROMPT), MAX_NEW, {}, threading.Event()):
                pass
        tok = ByteTokenizer()
        eng.tokenizer = tok
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        text = svc.prometheus()
        self.assertIn("# TYPE saguaro_pause_seconds_total counter", text)
        self.assertIn('saguaro_pause_seconds_total{cause="memory"} 0.5', text)
        self.assertIn("# TYPE saguaro_paused_bytes gauge", text)
        self.assertIn('saguaro_paused_bytes{cause="memory"} 0', text)   # (nothing paused once resumed)
        # (the pause block is additive: the pre-existing rows are unchanged)
        self.assertIn("# TYPE maya:loop_guard_detected_total counter", text)
        self.assertIn("maya:engine_alive 1", text)


if __name__ == "__main__":
    unittest.main()