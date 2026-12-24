"""#879: a Stop that arrives while the engine reads the prompt into its slot (BRP lines, no tokens yet) is sent at
once (BSTOP), not after the first token.  (PLAN-takeover-dead-code item 2: the read rides the slot's own lines now -
the control-line PP stream that carried #879's fix is gone with it, and the read's STOP is the admission's BSTOP.)"""
import os
import queue
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serve import qfn_engine as server  # noqa: E402


class _AlwaysDue:
    def heartbeat_due(self, beat, interval=None):
        return True                                 # (every line is a heartbeat: the test drives the yields)


class AdmissionCancelTest(unittest.TestCase):
    def _engine(self, slot, lines):
        eng = object.__new__(server.StrataEngine)
        eng.slot_q = [queue.Queue() for _ in range(4)]
        for l in lines:
            eng.slot_q[slot].put(l)
        eng.sent = []
        eng._send = eng.sent.append
        eng._client = _AlwaysDue
        return eng

    def test_stop_during_prompt_read(self):
        cancel = threading.Event()
        eng = self._engine(0, ["BRP 0 256 4096 1 100.0", "BRP 0 512 4096 2 100.0", "BRP 0 768 4096 3 100.0"])
        gen = eng._admission_wait(0, cancel, {})
        self.assertIsNone(next(gen))               # first BRP line, nothing cancelled yet
        self.assertEqual(eng.sent, [])
        cancel.set()
        self.assertIsNone(next(gen))               # the next BRP line: BSTOP goes out now
        self.assertEqual(eng.sent, ["BSTOP 0"])
        self.assertIsNone(next(gen))
        self.assertEqual(eng.sent, ["BSTOP 0"])       # once

    def test_no_stop_without_cancel(self):
        # The read ends the way the engine ends it now (PLAN-takeover-dead-code item 2): the BRP lines, then the
        # admission's own BRA - "BRA 0 1" returns the generator with its figures and nothing is sent.  (A read
        # with no BRA is a read still going: the generator waits on the slot's queue.)
        eng = self._engine(0, ["BRP 0 256 4096 1 100.0",
                               "BRA 0 1 prompt=4096 reused=0 read_ms=100.0 wait_ms=0.0"])
        for _ in eng._admission_wait(0, threading.Event(), {}):
            pass
        self.assertEqual(eng.sent, [])


if __name__ == "__main__":
    unittest.main()