"""serve/test_cut_tail.py - G4 pause (mortar 12-19, 1.4.0-beta.10): a cut answer's tail.  Under --batch the QFN
engine has written tokens past the one the server's consumer stopped at when its BSTOP lands; the slot then holds
every written token but the last.  The request closing with collect_tail() gets those tokens from take_spill(), so
its resumed prompt runs one token past the held stream (a plain continue) instead of equalling it (a re-read from
the turn checkpoint, whose answer differed from an uncut one on the card).

CPU only: the real driver against a fake engine process speaking BPLACE/BQ/BRA/BT/BDONE.

    python -m unittest serve.test_cut_tail -v
"""
import contextlib
import io
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve import qfn_engine as QE  # noqa: E402

PROMPT = [1000 + i for i in range(9)]
REPLY = [11 + i for i in range(40)]

# The slot's tokens come every 20 ms; a BSTOP is honoured two tokens later (the window in flight), then BDONE.
FAKE = r'''import sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
print(f"INFO batch_slots={slots} slot_cache=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop", flush=True)
REPLY = [11 + i for i in range(40)]
stop = threading.Event()
lines = []
cv = threading.Condition()
def rd():
    for line in sys.stdin:
        line = line.strip()
        if line.startswith("BSTOP"):
            stop.set()
        elif line:
            with cv:
                lines.append(line)
                cv.notify_all()
threading.Thread(target=rd, daemon=True).start()
while True:
    with cv:
        while not lines:
            cv.wait()
        line = lines.pop(0)
    if line == "QUIT":
        break
    f = line.split()
    if f[0] not in ("BGEN", "BGENI"):
        continue
    stop.clear()
    print("BPLACE 0 new none", flush=True)
    print("BQ 0 1", flush=True)
    print("BRA 0 1 prompt=9 reused=0 read_ms=1.0 wait_ms=0.0", flush=True)
    made, late = 0, None
    for t in REPLY[:int(f[1])]:
        time.sleep(0.02)
        print(f"BT 0 {t}", flush=True)
        made += 1
        if stop.is_set():
            late = 1 if late is None else late - 1
            if late <= 0:
                break
    print(f"BDONE 0 {made} {'cancel' if stop.is_set() else 'stop'} 1.0", flush=True)
'''


class CutTail(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_qfn.py"
        script.write_text(FAKE, encoding="utf-8")
        real = QE.subprocess.Popen

        def popen(cmd, **kw):
            return real([sys.executable, str(script), *cmd[1:]], **kw)

        with mock.patch.object(QE.subprocess, "Popen", popen), contextlib.redirect_stdout(io.StringIO()):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2"])

    def tearDown(self):
        self.eng.unload()
        self.tmp.cleanup()

    def cut(self, collect: bool, at: int = 5):
        got = []
        gen = self.eng.generate_batched(list(PROMPT), 40, {}, threading.Event())
        with contextlib.redirect_stdout(io.StringIO()):
            for t in gen:
                if t is None:
                    continue
                got.append(t)
                if len(got) == at:
                    if collect:
                        self.eng.collect_tail()
                    break
            gen.close()
        return got, self.eng.take_spill()

    def test_the_tail_the_engine_wrote_comes_back(self):
        got, tail = self.cut(True)
        self.assertEqual(got, REPLY[:5])
        self.assertTrue(tail, "no tail collected")
        self.assertEqual(got + tail, REPLY[:len(got) + len(tail)])          # the tokens right after, in order
        held = self.eng.slot_held[0]
        self.assertEqual(held, list(PROMPT) + (got + tail)[:-1])           # the slot: all written but the last
        self.assertEqual(len(list(PROMPT) + got + tail), len(held) + 1)    # the resume continues it

    def test_no_collect_no_tail(self):
        got, tail = self.cut(False)
        self.assertEqual(got, REPLY[:5])
        self.assertIsNone(tail)

    def test_the_collect_is_for_one_pass_only(self):
        self.cut(True)
        got, tail = self.cut(False)
        self.assertIsNone(tail)


if __name__ == "__main__":
    unittest.main()
