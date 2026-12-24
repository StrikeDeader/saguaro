"""Qwen4: a long prompt read gives way to a much shorter request: the engine pauses the read at a chunk boundary
while a shorter admission waits (its shorter-first: a queued prompt at most half the read's left goes first),
answers the short one on its own slot, and the long read goes on from where it stopped - the same admission,
nothing resent (PLAN-takeover-dead-code item 2: the give-way is the engine's own now, generate.cpp's
adm_find_short / AdmEnd::paused; the driver's BYIELD / YIELDED give-way was the main-context word and a BGEN's
read never takes a BYIELD - the engine drops it, generate.cpp's give_way).

The real QFN driver (serve/qfn_engine.py) runs against a fake engine speaking the compiled engine's lines (BPLACE /
BQ, BRP read progress, BRA, BT / BDONE)."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import qfn_engine as QE
from tools import engine_lines

FAKE = r'''import sys, threading, queue, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
adm_q, lines = queue.Queue(), queue.Queue()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l.startswith(("BGEN ", "BGENI ")):
            adm_q.put(l)                       # an admission waits here: a read in progress looks for a shorter one
        elif l not in ("STOP",) and not l.startswith("BSTOP"):
            lines.put(l)
    lines.put("QUIT")
threading.Thread(target=reader, daemon=True).start()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
held = {}                                    # slot -> the prompt prefix it holds
busy = set()                                 # the engine's own view of its occupied slots (BDONE frees them)
REPLY = [11, 12, 257]
CH = 128
def admit(line):
    """One admission on the engine's lines: the engine places the request, the read goes in chunks - pausing at a
    chunk boundary for a shorter queued admission (the engine's shorter-first, adm_find_short), which is answered
    in full first - and the read then goes on from where it stopped, in this same admission."""
    f = line.split()
    ids = [int(x) for x in f[-1].split(",")]
    # the engine places (PLAN-p5-conv-identity item 5, D-003): the slot whose held prefix matches the prompt
    # wins - its table remembers the conversation - else the first free slot
    best, best_len = None, -1
    for b in range(slots):
        h = held.get(b)
        if h and h == ids[:len(h)] and len(h) > best_len:
            best, best_len = b, len(h)
    if best is not None:
        s = best
    else:
        free = [b for b in range(slots) if b not in busy]
        s = free[0] if free else 0
    busy.add(s)
    reuse = max((len(h) for h in held.values() if h == ids[:len(h)]), default=0)
    note(f"{f[0]} {s} {len(ids)} reused={reuse}")
    print(f"BPLACE {s} new none", flush=True)
    print(f"BQ {s} 1", flush=True)
    fresh, got, t0 = len(ids) - reuse, 0, time.time()
    while got < fresh:
        time.sleep(0.03)
        while True:                          # a queued admission at most half the read's left goes first: this
            try:                             #  read pauses at the chunk boundary and goes on from its slot after it
                head = adm_q.queue[0]
            except IndexError:
                break
            hids = [int(x) for x in head.split()[-1].split(",")]
            if len(hids) * 2 > fresh - got:
                break
            adm_q.get_nowait()
            note(f"PAUSED {s} {got}")
            admit(head)
            note(f"RESUMED {s} {got}")       # (nothing re-read: the read goes on from where it stopped)
            continue
        got = min(fresh, got + CH)
        ms = (time.time() - t0) * 1000
        print(f"BRP {s} {got} {fresh} {ms:.0f} {got / max(ms, 1e-3) * 1000:.1f}", flush=True)
    held[s] = ids                            # the slot holds the prompt it read
    ms = (time.time() - t0) * 1000
    print(f"BRA {s} 1 prompt={len(ids)} reused={reuse} read_ms={ms:.1f} wait_ms=0.0", flush=True)
    for t in REPLY:
        time.sleep(0.01)
        print(f"BT {s} {t}", flush=True)
    print(f"BDONE {s} {len(REPLY)} stop 1.0", flush=True)
    busy.discard(s)
while True:
    try:
        line = adm_q.get_nowait()
    except queue.Empty:
        try:
            line = lines.get(timeout=0.05)
        except queue.Empty:
            continue
    if line == "QUIT":
        break
    f = line.split()
    if f[0] in ("BGEN", "BGENI"):
        admit(line)
    # (anything else - a BYIELD above all, which a batched read never takes: the engine drops it - is not
    #  an admission and stands)
'''


class Qwen4GivesWay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_q36.py"
        script.write_text(FAKE, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(self.log)])

    def tearDown(self):
        self.eng.unload()
        self.tmp.cleanup()

    def test_a_short_request_goes_in_during_a_long_read(self):
        long_ids = [1000 + i % 90 for i in range(12800)]      # 100 chunks of 128 at 30 ms: about 3 s of reading
        short_ids = [2000 + i % 90 for i in range(200)]
        done = {}

        def ask(name, ids):
            out = [t for t in self.eng.generate_batched(list(ids), 8, {}, threading.Event()) if t is not None]
            done[name] = (time.monotonic(), out)

        a = threading.Thread(target=ask, args=("long", long_ids))
        a.start()
        deadline = time.monotonic() + 10
        while not (self.log.exists() and "BGEN 0 12800" in self.log.read_text()) and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.3)                                       # the long read is under way
        b = threading.Thread(target=ask, args=("short", short_ids))
        b.start()
        a.join(30)
        b.join(30)
        self.assertEqual(done["long"][1], [11, 12, 257])
        self.assertEqual(done["short"][1], [11, 12, 257])
        self.assertLess(done["short"][0], done["long"][0])    # answered during the long read
        log = self.log.read_text().splitlines()
        y = [ln for ln in log if ln.startswith("PAUSED")]
        self.assertEqual(len(y), 1, log)                      # the long read gave way once, mid-read
        slot, at = int(y[0].split()[1]), int(y[0].split()[2])
        self.assertTrue(0 < at < 12800, log)
        # (PLAN-takeover-dead-code item 2: the give-way is the engine's own now - it pauses the read at the chunk
        #  boundary, answers the shorter one and goes on from its slot after it, so the driver resends nothing:
        #  the log holds this prompt's single BGEN (read from 0, the whole read) and the resume stands at the
        #  pause - it went on where it gave way, nothing re-read)
        self.assertEqual([ln for ln in log if ln.startswith("RESUMED")], [f"RESUMED {slot} {at}"], log)
        self.assertEqual([ln for ln in log if ln.startswith(f"BGEN {slot} 12800")],
                         [f"BGEN {slot} 12800 reused=0"], log)


    def test_the_engine_speaks_it(self):
        """(was a pin over generate.cpp's two statements - the BYIELD classification's want_yield.store line and
        the YIELDED printf; P1 item 7: it runs them.)

        The engine's own control-line classification and its YIELDED line, host-compiled and run (CPU only, no
        engine build): a BYIELD <slot> line while no yield is owed lands on want_yield=<slot> and leaves the
        reader's queue, a second one stays (a yield already owed is not overwritten), an ordinary line stays, and
        BSTOP <slot> still goes to the slot's stop; the request that gave way says YIELDED <slot> <tokens> when
        its yielded_at stands at or above 0 and nothing when it did not - the line the fake above and the
        server's yield path read."""
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = (Path(__file__).resolve().parents[1] / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        i = src.index("a BYIELD ends the read at")     # (the yield loop's own comment: the one BYIELD reader)
        loop = engine_lines.between(src, "for (auto it = in_lines.begin();", "seen = in_lines.size();", i)
        yielded = engine_lines.line_with(src, 'if (yielded_at >= 0) strata::platform::protocol_printf("YIELDED')
        fixture = r'''
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <saguaro_qfn/platform/protocol_out.hpp>   // (the engine's own writer: before protocol_init() it writes fd 1, the captured stdout)
std::atomic<int> want_yield{-1};
static int stopped = -1;
namespace strata { namespace serve {   // bstop's seat moved to include/saguaro_qfn/serve/admission_parse.hpp; the
struct AdmissionParseState {};         // fixture stubs it there, as the base fixture's local stub stubbed it here
inline void adm_bstop(const AdmissionParseState&, int b) { stopped = b; }
} }
int main() {
    std::deque<std::string> in_lines{"BSTOP 3", "BYIELD 1234", "GEN 1", "BYIELD 7"};
    int seen = 0;
    const strata::serve::AdmissionParseState admission_parse_state;
LOOP
    if (stopped != 3 || want_yield.load() != 1234 || seen != 2) return 1;
    if (in_lines[0] != "GEN 1" || in_lines[1] != "BYIELD 7") return 2;
    int yielded_slot = 2;
    long long yielded_at = 4096;
STATEMENT
    yielded_at = -1;
STATEMENT
    return 0;
}
'''.replace("LOOP", loop).replace("STATEMENT", yielded)
        run = engine_lines.run_fixture(fixture, includes=(Path(__file__).resolve().parents[1] / "engines" / "qfn" / "include",))
        self.assertEqual((run.returncode, run.stdout), (0, "YIELDED 2 4096\n"), run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
