"""PLAN-solo-mode-flag: the QFN engine is multi-conversation from the start - every request goes to a batch slot
(BGEN) from its first token, and a slot left alone decodes at solo speed in place, so there is no solo-vs-slot split and no copy between the two homes either way.  The main
context is no longer a home at all (PLAN-solo-loop-removal step 4: an admission a slot could not hold waits for a
running request to end, tries a slot again, or fails honestly - serve/test_batch_admit_fallback.py).

Two long conversations that alternate without overlapping settle in their own slots: each one's next turn is
routed to the slot that holds its start (the held-prefix rule, now the engine's - conv_identity answers BPLACE,
PLAN-p5-conv-identity item 5), read beside the slots or resumed in
place - never through the main context.

The real QFN driver (serve/qfn_engine.py) runs against a fake engine that logs which path each request took.

The module's last class covers the review's F1 window (REVIEW-RESULT p5-conv-identity): the engine's BPLACE
lands after the request's consumer has left - the booking must ride the line whatever reads it."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import engine_client
from serve import qfn_engine as QE

FAKE = r'''import sys, threading, queue, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
print(f"INFO engine=0.1.49 batch_slots={slots} slot_cache=1 batch_groups={slots} slot_admit=1 slot_keep=1", flush=True)
print("READY 1048576 stop", flush=True)
held = {}                                   # slot -> ids it holds
busy = set()                                # slots being served now (PLAN-p5-conv-identity: the engine places)
REPLY = [11, 12, 13, 257]
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if not line or line == "STOP" or line.startswith(("BSTOP", "BYIELD")):
        continue
    f = line.split()
    ids = [int(x) for x in f[-1].split(",")]
    if f[0] == "GEN":
        note(f"GEN {len(ids)}")             # (never: every request goes to a slot - PLAN-solo-mode-flag)
        for t in REPLY:
            print(f"T {t}", flush=True)
        print(f"DONE {len(REPLY)} {len(ids)} 5.0 1.0 stop 0 0 0", flush=True)
        continue
    # the engine places (PLAN-p5-conv-identity item 5, D-003): the BGEN names no slot.  A continuation goes to the
    #  slot holding this prompt's own conversation (the direct rule); a new conversation to the first slot not
    #  holding another, so each chat settles in its own place and stays there for its next turn.
    best, own = None, 0
    for s in range(slots):
        h = held.get(s, [])
        n = 0
        while n < min(len(h), len(ids)) and h[n] == ids[n]:
            n += 1
        if n * 2 >= len(ids) and n > own:
            best, own = s, n
    if best is not None:
        slot = best
    else:
        own = 0
        slot = next((s for s in range(slots) if not held.get(s)), None)
        if slot is None:
            free = [s for s in range(slots) if s not in busy]
            slot = free[0] if free else 0
    busy.add(slot)
    direct = own * 2 >= len(ids)             # the engine's admission rule: the slot's own conversation
    print(f"BPLACE {slot} {'continue' if own else 'new'} {'slot' if held.get(slot) else 'none'}", flush=True)
    note(f"BGEN {slot} {len(ids)} direct={int(direct)}")
    print(f"BQ {slot} 1", flush=True)
    print(f"BRA {slot} 1 prompt={len(ids)} reused={own} read_ms=5.0 wait_ms=1.0", flush=True)
    for t in REPLY:
        print(f"BT {slot} {t}", flush=True)
    print(f"BDONE {slot} {len(REPLY)} stop 1.0", flush=True)
    busy.discard(slot)
    held[slot] = ids + REPLY[:-1]
'''

# The F1 window's engine (REVIEW-RESULT p5-conv-identity): the first BGEN's answer is late - the engine's main
# loop is busy (slot admission off: the BGEN waits behind an in-flight old-way request), so its BPLACE lands
# after the driver's heartbeat has already let the request's consumer leave.  The two requests' replies differ,
# so a request that answers with the orphan's tokens is caught.
FAKE_LATE = r'''import sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
print(f"INFO engine=0.1.49 batch_slots={slots} slot_cache=1 batch_groups={slots} slot_admit=1 slot_keep=1", flush=True)
print("READY 1048576 stop", flush=True)
busy = set()
n = 0
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if not line or line == "STOP" or line.startswith(("BSTOP", "BYIELD")):
        continue
    f = line.split()
    ids = [int(x) for x in f[-1].split(",")]
    if f[0] not in ("BGEN", "BGENI"):
        continue
    n += 1
    slot = next((s for s in range(slots) if s not in busy), 0)
    busy.add(slot)
    reply = [901, 902, 903] if n == 1 else [11, 12, 13]
    if n == 1:
        time.sleep(1.0)          # the window: the BPLACE answer is late (see above)
    note(f"BGEN {slot} {len(ids)} late={int(n == 1)}")
    print(f"BPLACE {slot} new none", flush=True)
    print(f"BQ {slot} 1", flush=True)
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=5.0 wait_ms=1.0", flush=True)
    for t in reply:
        print(f"BT {slot} {t}", flush=True)
    print(f"BDONE {slot} {len(reply)} stop 1.0", flush=True)
    busy.discard(slot)
'''

TURN = 248045                    # <|im_start|>: the engine's default --turn-token (QE.TURN_ID is gone - D-003)


def chat(seed: int, turns: int, n: int = 200) -> list[int]:
    """A prompt of `turns` turns, each opened by the turn token; `seed` tells conversations apart."""
    out: list[int] = []
    for t in range(turns):
        out += [TURN] + [1000 + seed * 100 + (t * 7 + k) % 90 for k in range(n)]
    return out + [TURN, 3]


class SlotSolo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_qfn.py"
        script.write_text(FAKE, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", "3", "--log", str(self.log)])

    def tearDown(self):
        self.eng.unload()
        self.tmp.cleanup()

    def run_one(self, ids):
        out = [t for t in self.eng.generate_batched(list(ids), 16, {}, threading.Event()) if t is not None]
        self.assertEqual(out, [11, 12, 13, 257])
        self.assertFalse(any(self.eng.slot_busy))
        return out

    def paths(self):
        return [ln.split()[0] + (" " + ln.split()[1] if ln.startswith("BGEN") else "")
                for ln in self.log.read_text().splitlines() if ln.startswith(("GEN", "BGEN"))]

    def test_two_alternating_chats_settle_in_their_own_places(self):
        a1, b1 = chat(1, 3), chat(2, 3)
        self.run_one(a1)                                   # A: the first free slot, read the old way (nothing held)
        a2 = a1 + [21, 22] + chat(1, 1)                    # its next turn, the reply rendered again
        self.run_one(a2)                                   # A again: routed to the slot that holds its start
        self.run_one(b1)                                   # B: its own slot (A's slot keeps A for A's next turn)
        self.run_one(a2 + [21] + chat(1, 1))               # A again
        self.run_one(b1 + [21] + chat(2, 1))               # B's next turn: in its slot, read beside
        self.run_one(a2 + [21] + chat(1, 2))               # and A stays in its slot
        # every request went to a slot (BGEN) - none through the main context (GEN)
        self.assertEqual(self.paths(), ["BGEN 0", "BGEN 0", "BGEN 1", "BGEN 0", "BGEN 1", "BGEN 0"])
        lines = [ln for ln in self.log.read_text().splitlines() if ln.startswith("BGEN")]
        # the first read of each conversation is the old way (nothing held yet); every later turn resumes in
        # place, read beside the slots (the slot holds its start)
        self.assertTrue(lines[0].endswith("direct=0") and lines[2].endswith("direct=0"), lines)
        self.assertTrue(lines[1].endswith("direct=1") and lines[3].endswith("direct=1")
                        and lines[4].endswith("direct=1") and lines[5].endswith("direct=1"), lines)

    def test_no_request_ever_takes_the_main_context(self):
        self.run_one(chat(1, 3))
        self.run_one(chat(2, 3))
        self.run_one(chat(1, 4))
        self.assertEqual([p for p in self.paths() if p == "GEN"], [])
        self.assertEqual(len(self.paths()), 3)

    def test_a_request_that_ends_early_leaves_the_engine_in_step(self):
        a = chat(1, 3)
        gen = self.eng.generate_batched(list(a), 16, {}, threading.Event())
        self.assertEqual(next(gen), 11)
        gen.close()                                                           # the consumer left: BSTOP, the slot
        self.assertFalse(self.eng.ctl.locked())                               #  is freed at its BDONE (in the
        for _ in range(100):                                                  #  background)
            if not any(self.eng.slot_busy):
                break
            time.sleep(0.05)
        self.assertFalse(any(self.eng.slot_busy))


class LateBplace(unittest.TestCase):
    """REVIEW-RESULT p5-conv-identity F1, end to end: the engine's BPLACE for a request lands after its
    consumer has left - the driver suspended on a heartbeat yield in _control, phase "admit", the row still
    unknown.  The finally's _drain_control consumes the BPLACE line, so the booking rides the line whatever
    reads it: the drain books the placement (live["slot"], the claim), the recovery hands the row to the
    finally, the queued phase rides _release_slot_when_done, whose wait collects the orphan's slot lines to
    its BDONE - and the next request the engine places on that slot answers with its own tokens, never the
    orphan's (the silent-corruption cascade the base's pre-send drain never allowed)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_qfn.py"
        script.write_text(FAKE_LATE, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", "1", "--log", str(self.log)])
        self.addCleanup(self.eng.unload)
        # the consumer leaves on a heartbeat: shorten the keep-alive's cadence so the first yield comes
        # before the fake's late BPLACE (1.0 s), as the 10 s beat would in production
        self._hb = engine_client.EngineClient.HEARTBEAT_S
        engine_client.EngineClient.HEARTBEAT_S = 0.2
        self.addCleanup(setattr, engine_client.EngineClient, "HEARTBEAT_S", self._hb)

    def test_a_consumer_that_leaves_before_bplace_is_read_leaves_the_slot_clean(self):
        gen = self.eng.generate_batched(chat(1, 1), 16, {}, threading.Event())
        self.assertIsNone(next(gen))            # the heartbeat (~0.5 s): the late BPLACE (1.0 s) is not read yet
        gen.close()                             # the consumer left: the finally's drain reads the BPLACE when it comes
        end = time.monotonic() + 10.0
        while any(self.eng.slot_busy) and time.monotonic() < end:
            time.sleep(0.05)                    # the drain booked the row; _release_slot_when_done frees the slot
        self.assertFalse(any(self.eng.slot_busy))          #  at the orphan's BDONE, its lines collected on the way
        self.assertTrue(self.eng.slot_q[0].empty())        # nothing of the orphan left unread in the slot's queue
        out = [t for t in self.eng.generate_batched(chat(2, 1), 16, {}, threading.Event()) if t is not None]
        self.assertEqual(out, [11, 12, 13])                # its own tokens, never the orphan's [901, 902, 903]
        self.assertTrue(self.eng.slot_q[0].empty())        # every line the engine answered was read
        self.assertFalse(any(self.eng.slot_busy))


if __name__ == "__main__":
    unittest.main()