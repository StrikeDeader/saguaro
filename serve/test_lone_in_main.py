"""PLAN-solo-loop-removal step 4 retired lone_in_main: the main context is no longer a home.  Every request - on an
engine whose slots draft (CUDA, HIP) or whose slots draft nothing (a Mac, INFO slot_drafts=0) - decodes in its batch
slot from its first token, and a request left alone decodes at solo speed in place; no GEN/GENI ever goes out for a
batch request and no request moves between the two homes.  (The module keeps its name: it used to pin the feature
this branch retired - what is left worth pinning is that the retired shape never comes back.)

The fake engine's token at position p is 5000 + p, so an answer shows a token lost or repeated by a move.

    python -m unittest serve.test_lone_in_main -v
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
from tools import engine_lines

FAKE = r'''import queue, sys, threading, time
args = sys.argv[1:]
opt = lambda k: args[args.index(k) + 1]
log, lag = open(opt("--log"), "a"), float(opt("--lag"))
slots = int(opt("--batch"))
print(f"INFO context=262144 kv=int8 spec=4 mtp_max=8 {opt('--says').replace('+', ' ')} batch_slots={slots} slot_cache=1", flush=True)
print("READY 262144 stop pause keepread", flush=True)
q = queue.Queue()
def read():
    for line in sys.stdin:
        q.put(line.split())
    q.put(["QUIT"])
threading.Thread(target=read, daemon=True).start()
def note(s):
    log.write(s + "\n"); log.flush()
jobs, wait = {}, []             # where ("main" or a slot) -> its answer; admissions not started yet
busy = set()                    # the engine's own view of its occupied slots (PLAN-p5-conv-identity: the engine places)
last_used = {s: 0 for s in range(slots)}   # the LRU's order: the engine's slot_used - 0 until first use, stamped
tick = [0]                                 #  when the request ends (generate.cpp's conv_place reads it for decide())
def say(where, j):
    print((f"T {5000 + j['p']}" if where == "main" else f"BT {where} {5000 + j['p']}"), flush=True)
    j["p"] += 1; j["n"] += 1
while True:
    try:
        f = q.get(timeout=0.004)
    except queue.Empty:
        f = None
    if f == ["QUIT"]:
        break
    if f and f[0] in ("GEN", "GENI", "BGEN", "BGENI"):
        b = f[0][0] == "B"
        ids = f[-1].split(",")
        if b:
            # the engine places (PLAN-p5-conv-identity item 5, D-003): the BGEN names no slot any more.
            #  decide()'s step 5 among the free rows (the held streams are not modelled here - the tests'
            #  prompts hold nothing the fake's slots serve): the least recently used wins, ties the first
            #  in natural order - decide()'s walk replaces only on a strictly smaller `used`, as min() does
            free = [s for s in range(slots) if s not in busy]
            where = min(free, key=lambda s: last_used[s]) if free else 0
            busy.add(where)
            max_new = int(f[1])
            print(f"BPLACE {where} new none", flush=True)
            print(f"BQ {where} 1", flush=True)
            # the request's k=v keys ride the note (PLAN-slot-cvec-honour's pin reads cvec=0|1 from it; a
            #  request without keys notes exactly what it noted before)
            keys = " ".join(x for x in f[2:-1] if "=" in x)
            note(f"{f[0]} {where} {keys + ' ' if keys else ''}{ids[0]} {len(ids)}")
        else:
            where, max_new = "main", int(f[1])
            note(f"{f[0]} {ids[0]} {len(ids)}")
        if "main" in jobs or any(w[1] == where for w in wait) or where in jobs or (not b and jobs):
            note("BROKEN: the engine is busy")
        j = {"p": len(ids), "n": 0, "max": max_new, "len": len(ids), "end": None}
        wait.append((time.time() + lag, where, j))
    elif f and f[0] in ("STOP", "BSTOP"):
        note(" ".join(f))
        where = int(f[1]) if f[0] == "BSTOP" else "main"
        for w in wait:
            if w[1] == where:
                w[2]["end"] = 0
        if where in jobs and jobs[where]["end"] is None:
            jobs[where]["end"] = time.time() + lag
            for _ in range(2):                      # tokens under way when the stop came
                if jobs[where]["n"] < jobs[where]["max"]:
                    say(where, jobs[where])
    for w in [w for w in wait if w[0] <= time.time()]:
        wait.remove(w)
        _, where, j = w
        jobs[where] = j
        if where != "main":
            print(f"BRA {where} 1 prompt={j['len']} reused=0 read_ms=5.0 wait_ms=0.0", flush=True)
    for where, j in list(jobs.items()):
        if j["end"] is None and j["n"] < j["max"]:
            say(where, j)
        if j["n"] >= j["max"] or (j["end"] is not None and j["end"] <= time.time()):
            del jobs[where]
            why = "length" if j["n"] >= j["max"] else "cancel"
            print(f"DONE {j['n']} {j['len']} 5.0 1.0 {why} 0 0 0" if where == "main" else
                  f"BDONE {where} {j['n']} {why} 1.0", flush=True)
            if where != "main":
                busy.discard(where)        # (the slot's answer is out: the engine's slot is free again)
                tick[0] += 1
                last_used[where] = tick[0]   # the engine stamps the slot's last use when its request ends
                                             # (generate.cpp's slot_used - the LRU's order for decide())
'''
MAC = "mtp=1+slot_drafts=0"


class Run:
    """One request on its own thread; `at(n)` waits until it has n tokens."""

    def __init__(self, eng, first, new, embeddings=None):
        self.first, self.new, self.out, self.error, self.cancel = first, new, [], None, threading.Event()
        self.th = threading.Thread(target=self.run, args=(eng, embeddings), daemon=True)
        self.th.start()

    def run(self, eng, embeddings):
        try:
            for t in eng.generate_batched([self.first] + [7] * 9, self.new, {}, self.cancel, embeddings):
                if t is not None:
                    self.out.append(t)
            self.last = dict(eng.last or {})
        except Exception as e:      # noqa: BLE001
            self.error = e

    def at(self, n):
        until(lambda: len(self.out) >= n or not self.th.is_alive())
        return self


def until(what, s=20.0):
    end = time.monotonic() + s
    while not what():
        if time.monotonic() > end:
            raise AssertionError("waited too long")
        time.sleep(0.002)


class Case(unittest.TestCase):
    def start(self, says=MAC, lag=0.02, slots=2):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, self.log = Path(tmp.name) / "fake.py", Path(tmp.name) / "log"
        script.write_text(FAKE, encoding="utf-8")
        self.log.touch()
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), "--says", says, "--lag", str(lag),
                                                       *cmd[1:]], **kw)), contextlib.redirect_stdout(io.StringIO()):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", str(slots), "--log", str(self.log)])
        self.addCleanup(self.eng.unload)
        return self.eng

    def sent(self, first=None):
        """The commands the engine got: 'BGEN 0 1' (the request's first id second-to-last; no lengths), 'BSTOP 0'."""
        out = [" ".join(ln.split()[:-1]) if "GEN" in ln else ln for ln in self.log.read_text().splitlines()]
        return [ln for ln in out if first is None or ("GEN" in ln and ln.split()[-1] == str(first))]

    def no_main_context(self):
        """Nothing of the retired lone_in_main shape went out: no GEN/GENI (the main context's reads), no bare STOP."""
        bad = [ln for ln in self.sent() if ln.split()[0] in ("GEN", "GENI", "STOP")]
        self.assertFalse(bad, self.sent())

    def whole(self, *runs):
        for r in runs:
            r.th.join(20)
            self.assertFalse(r.th.is_alive())
            self.assertIsNone(r.error)
            self.assertEqual(r.out, [5010 + i for i in range(r.new)])
        self.idle()

    def idle(self):
        until(lambda: not any(self.eng.slot_busy))
        e = self.eng
        self.assertEqual((e.waiting, e.no_room, e.admitting, e.ctl.locked()), (0, 0, 0, False))
        self.assertFalse([ln for ln in self.sent() if ln.startswith("BROKEN")], self.sent())


class OneSlotEverywhere(Case):
    """Every request decodes in its slot from its first token - the one-slot truth lone_in_main used to break."""

    def test_a_lone_request_stays_in_its_slot(self):
        """An engine whose slots draft nothing (slot_drafts=0, a Mac): the lone request still answers in its slot,
        undrafted - it does not move to the main context (retired) and is not refused."""
        eng = self.start()
        a = Run(eng, 1, 60)
        self.whole(a)
        self.assertEqual(self.sent(), ["BGEN 0 1"])
        self.assertEqual((a.last["finish"], a.last["generated"]), ("length", 60))
        self.no_main_context()

    def test_a_neighbour_and_alone_again_stay_in_slots(self):
        """Two requests at once each hold their own slot; neither moves to the main context and back."""
        eng = self.start()
        a = Run(eng, 1, 400).at(10)
        b = Run(eng, 2, 20)
        self.whole(a, b)
        self.assertEqual(self.sent(), ["BGEN 0 1", "BGEN 1 2"])
        self.no_main_context()

    def test_a_request_after_neighbours_goes_to_a_slot(self):
        """A request that comes once the others ended takes a slot like any other - never the main context."""
        eng = self.start()
        a = Run(eng, 1, 60)
        b = Run(eng, 2, 5)
        self.whole(a, b)
        seen = len(self.sent())
        self.whole(Run(eng, 3, 40))
        came = self.sent()[seen:]
        self.assertEqual(len([ln for ln in came if "GEN" in ln]), 1)
        self.assertTrue(came[0].startswith("BGEN"), came)
        self.no_main_context()

    def test_pictures_read_into_their_slot_and_stay(self):
        """Step 2: a picture request reads into its slot (BGENI) and stays there - the GENI-then-copy shape is gone."""
        eng = self.start()
        a = Run(eng, 1, 300, "/tmp/pictures").at(5)
        b = Run(eng, 2, 5)
        self.whole(a, b)
        self.assertEqual(self.sent(1), ["BGENI 0 1"])
        self.no_main_context()

    def test_several_at_once(self):
        eng = self.start(slots=3)
        self.whole(*[Run(eng, k, 100 + 40 * k) for k in range(1, 6)])
        self.no_main_context()

    def test_a_cancel_frees_its_slot_and_the_engine_stays_clean(self):
        """A cancelled request BSTOPs its slot, ends at the slot's BDONE, and the next request answers in a slot."""
        eng = self.start(lag=0.3)
        a = Run(eng, 1, 2000).at(5)
        a.cancel.set()
        a.th.join(20)
        self.assertFalse(a.th.is_alive())
        self.assertIsNone(a.error)
        self.assertTrue(a.out)
        self.whole(Run(eng, 2, 40))
        self.assertTrue(any(ln.startswith("BSTOP 0") for ln in self.sent()))
        self.no_main_context()


class SlotsThatDraft(Case):
    def test_every_request_stays_in_its_slot(self):
        """CUDA and HIP (slot_drafts=1), an engine without the word, and one without a drafter at all."""
        for says in ("mtp=1+slot_drafts=1", "mtp=1", "mtp=0+slot_drafts=0"):
            with self.subTest(says=says):
                eng = self.start(says)
                a = Run(eng, 1, 400).at(10)
                b = Run(eng, 2, 20)
                self.whole(a, b)
                self.whole(Run(eng, 1, 60))
                # (the engine places: the two at once hold slots 0 and 1; the request that follows takes
                #  the least recently used of the free rows - slot 1, its neighbour b (20 tokens) having
                #  ended before a's 400: decide()'s LRU step, the slot the base's pick_slot picked too -
                #  PLAN-p5-conv-identity item 5, D-003; REVIEW-RESULT F5: the fake's placement mirrors
                #  decide()'s answer, not its own first-free policy)
                self.assertEqual(self.sent(), ["BGEN 0 1", "BGEN 1 2", "BGEN 1 1"])

    def test_the_engine_says_whether_its_slots_draft(self):
        """(was a pin over generate.cpp's slot_drafts= expression; P1 item 7: it runs it.)

        The engine's own INFO word for whether its batch slots draft, host-compiled and run (CPU only, no engine
        build): batch_mtp on says " slot_drafts=1", off says " slot_drafts=0" - the word the driver-side tests
        above feed the fake engine and serve/server.py reads into engine.info."""
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        expr = engine_lines.between(src, '" slot_drafts="', "std::to_string(batch_mtp ? 1 : 0)")
        fixture = r'''
#include <cstdio>
#include <string>
int main() {
    for (const bool batch_mtp : {true, false}) {
        std::printf("%s\n", (EXPR).c_str());
    }
    return 0;
}
'''.replace("EXPR", expr)
        run = engine_lines.run_fixture(fixture)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(), [" slot_drafts=1", " slot_drafts=0"], run.stdout)


class EveryRequestIsABgen(Case):
    """PLAN-p3-delete-solo-session (LIFE-I2, SCHED-1, SCHED-2): every request runs in a batch slot.  The server asks
    for one slot at least, the driver sends nothing but BGEN/BGENI for a request (its GEN path is gone), and the
    engine refuses a BGEN its slots cannot take now instead of rewriting it to a main-context GEN 1."""

    def test_an_engine_without_a_slot_is_sent_nothing(self):
        """An engine that runs no slot (INFO batch_slots=0) gets no GEN: the request fails before anything is sent."""
        eng = self.start(slots=0)
        self.assertEqual(eng.batch, 0)
        with self.assertRaises(QE.EngineDied):
            list(eng.generate([1] + [7] * 9, 20, {}, threading.Event()))
        self.assertEqual([ln for ln in self.sent() if "GEN" in ln], [])

    def test_a_request_through_generate_is_a_bgen(self):
        eng = self.start(slots=1)
        out = [t for t in eng.generate([1] + [7] * 9, 30, {}, threading.Event()) if t is not None]
        self.assertEqual(out, [5010 + i for i in range(30)])
        self.idle()
        self.assertEqual(self.sent(), ["BGEN 0 1"])
        self.no_main_context()

    def test_the_server_always_asks_for_a_slot(self):
        """parallel absent, false, 0, 1 or unreadable: --batch 1; N: --batch N; an explicit --batch / --slots
        stands; the repeatable mode passes none (the engine pins its one slot)."""
        with contextlib.redirect_stdout(io.StringIO()):
            for cfg in ({}, {"parallel": None}, {"parallel": False}, {"parallel": 0}, {"parallel": 1},
                        {"parallel": "two"}, {"parallel": True}):
                with self.subTest(cfg=cfg):
                    self.assertEqual(QE.parallel_args(cfg, []), ["--batch", "1"])
            self.assertEqual(QE.parallel_args({"parallel": 4}, []), ["--batch", "4"])
            self.assertEqual(QE.parallel_args({"parallel": 4}, ["--batch", "2"]), [])
            self.assertEqual(QE.parallel_args({"parallel": 4}, ["--slots", "2"]), [])
            self.assertEqual(QE.parallel_args({"repeatable": True, "parallel": 4}, []), [])

    def test_the_driver_writes_no_gen_line(self):
        src = (ROOT / "serve/qfn_engine.py").read_text(encoding="utf-8")
        self.assertNotIn('f"GEN ', src)
        self.assertNotIn('f"GENI ', src)
        self.assertNotIn("main_conv", src)

    def test_the_projection_key_rides_the_bgen(self):
        """PLAN-slot-cvec-honour (review F1): the request's experimental_speed_projection rides the BGEN line
        as cvec=0|1 (sampling_keys' projection_key) - the engine's adm_parse reads it, and a slot honours a 0
        by reserving the engine and running the request without the control vector.  Absent: no key (the
        engine reads the request as on, as before)."""
        eng = self.start(slots=1)

        def run_with(sampling, first):
            n0 = len(self.sent())
            out = [t for t in eng.generate([first] + [7] * 9, 30, sampling, threading.Event()) if t is not None]
            self.assertEqual(out, [5010 + i for i in range(30)])
            self.idle()
            return self.sent()[n0:]

        off = run_with({"experimental_speed_projection": False}, 1)
        self.assertTrue(any("cvec=0" in ln for ln in off), off)
        on = run_with({"experimental_speed_projection": True}, 2)
        self.assertTrue(any("cvec=1" in ln for ln in on), on)
        plain = run_with({}, 3)
        self.assertFalse(any("cvec=" in ln for ln in plain), plain)
        self.no_main_context()

    def test_the_engine_refuses_what_its_slots_cannot_take(self):
        """The engine half, host-compiled and run (CPU only): a BGEN/BGENI adm_decide did not take (BQ <slot> 0)
        is answered ERR BGEN: (the driver waits for a slot, #1994), its logit_bias's own refusal (batch-logit-bias: a
        bad id or value, a duplicate, or more entries than the vocabulary - the reason named), or - while a cvec=0
        request runs the engine alone (PLAN-slot-cvec-honour) - the vector-off refusal; never turned into a
        GEN 1; other lines (a GEN 1 measurement line, BSTOP) go on."""
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        block = engine_lines.between(src, 'if (!adm_direct && (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0)) {',
                                     "continue;\n            }")
        self.assertNotIn('"GEN 1"', src)
        fixture = r"""
#include <cstdarg>
#include <cstdio>
#include <string>
namespace strata { namespace platform {
void protocol_printf(const char* fmt, ...) { va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap); }
} }
struct O { int batch = 2; };
namespace strata { namespace serve {   // the parse's seat moved to include/saguaro_qfn/serve/admission_parse.hpp; the
struct AdmReq { std::string bias_err; };   // fixture stubs it there, as the base fixture's local lambda stubbed it here
struct AdmissionParseState {};
bool adm_parse(const AdmissionParseState&, const std::string& l, AdmReq& r) {
    if (l.find("logit_bias=") != std::string::npos) r.bias_err = "248321 entries for a vocabulary of 248320 - at most one per token id";
    return true;
}
} }
int main() {
    const O o;
    const strata::serve::AdmissionParseState admission_parse_state;
    int cvec_off_b = -1;   // (the engine's reservation: the slot running a cvec=0 request, -1 when none)
    const struct { const char* text; int off; } lines[] = {
        {"BGEN 0 5 1,2", -1}, {"BGENI 1 5 /emb/f 1,2", -1}, {"BGEN -1 5 logit_bias=7:1 1,2", -1},
        {"BGEN 0 5 1,2", 0}, {"GEN 1 1,2", -1}, {"BSTOP 0", -1},
    };
    for (const auto& c : lines) {
        std::string line = c.text;
        cvec_off_b = c.off;
        const bool adm_direct = false;
        do {
BLOCK
            std::printf("on: %s\n", line.c_str());
        } while (false);
    }
    return 0;
}
""".replace("BLOCK", block)
        run = engine_lines.run_fixture(fixture)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(), [
            "ERR BGEN: no such free slot (--batch 2) or a bad max_new",
            "ERR BGEN: no such free slot (--batch 2) or a bad max_new",
            "ERR logit_bias: 248321 entries for a vocabulary of 248320 - at most one per token id",
            "ERR BGEN: the engine is running a request without its control vector; a slot frees when it ends",
            "on: GEN 1 1,2",
            "on: BSTOP 0",
        ], run.stdout)


if __name__ == "__main__":
    unittest.main()