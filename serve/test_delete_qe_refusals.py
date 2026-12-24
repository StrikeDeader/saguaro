"""serve/test_delete_qe_refusals.py - p3-qe-refusals-reland (1.4 P3 item 13, server; D-053, Ken 12-18):
the pin that the QE's memory refusals are the LAST RESORT only.

D-053 (ref/DECISIONS.md): a memory refusal (EngineOutOfVram / EngineOutOfRam, with the numbers) is allowed ONLY
when nothing could make the request viable - every give-way exhausted (the expert cache at its working minimum,
the idle conversations parked, nothing running that will finish and give memory back) and the only other outcome
is an OOM kill.  Never while any path could still make room.  1.3.11's bound (d07d9fa2c3, ROOM_IDLE_REFUSALS_MAX)
stays as that last resort: _leave_slot's raise, gated on the engine's own state saying no give-way can run.
Everything else the p3-delete-qe-refusals branch deleted is re-landed here: the ERR / BRE text mapping
(engine_refusal), the finish-word mapping (raise_bad_finish's `vram` / `ram`), the BDONE memory ends, _leave_slot's
cancel/degenerate guard, and GpuBusy - such a request WAITS with heartbeats (ERR-8 / D-038; the driver's
BGEN-refusal path waits and retries).  CTX-1 / D-001: a request whose prompt + answer fits max_context is
answered; never refused or truncated for memory while any path could still make room.

What these pin, per the plan's step 2:
  * no code in serve/ RAISES EngineOutOfVram / EngineOutOfRam outside the last-resort site (_leave_slot's bound,
    the one raise the scan allows); GpuBusy / RAM_SHORT / VRAM_SHORT appear nowhere in serve/'s code; the driver's
    raise_bad_finish and engine_refusal carry no memory branch; server.py keeps the last resort's 503 guard and
    names no busy class;
  * the last resort is named and gated on D-053's condition (the source cites the decision and the named
    giveway_exhausted condition), and its message keeps the numbers and says why nothing can give;
  * the last resort does NOT fire while the cache can still give (refusals in a row at or under
    ROOM_IDLE_REFUSALS_MAX are the engine's own give completing - the request waits and is ANSWERED) and does NOT
    fire while a conversation is running (the count never starts while something runs; the wait ends when it
    ends - the request is ANSWERED);
  * the wait replacements are in place: the engine's BWAIT / BPAUSE lines are heartbeats wherever slot lines are
    read (the interim line protocol, ARCH 1.2), and the driver's BGEN-refusal path waits and retries with
    heartbeats instead of raising (no `raise GpuBusy` anywhere; review nit N3's CPU test).

    python -m unittest serve.test_delete_qe_refusals -v
"""
import ast
import contextlib
import io
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve import qfn_engine as QE
import models.fake as MF

SCRIPT = ROOT / "models" / "fake" / "saguaro_fake.py"
MEMORY_CLASSES = ("EngineOutOfVram", "EngineOutOfRam")     # D-053's last resort: _leave_slot's bound raises them
GONE_NAMES = ("GpuBusy", "RAM_SHORT", "VRAM_SHORT")        # gone everywhere: ERR-8 / D-038 and the old mapping's
                                                           # dead constants (p3-delete-qe-refusals, re-landed)
ALL_NAMES = MEMORY_CLASSES + GONE_NAMES

# The fake for the BGEN-refusal wait (review nit N3): the engine answers ERR BGEN: - "no free slot" - for its
# first REFUSALS BGENs (past the driver's BGEN_REFUSALS_MAX = 6, so the driver's heartbeat wait runs), then
# places and answers.  The compiled engine's shape on the lines (BPLACE, PP per chunk, RDONE, T, DONE, BADM 1,
# BT, BDONE), as serve/test_batch_admit_fallback.py's fake.
FAKE_BGEN_BUSY = r'''import sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a")
REFUSALS = 8          # past BGEN_REFUSALS_MAX: the driver's wait (5 s of heartbeats) must run at least once
REPLY = [11, 12, 257]
tries = 0
busy = set()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line or line == "QUIT" or line.startswith(("STOP", "BSTOP", "BYIELD")):
        continue
    f = line.split()
    if f[0] in ("GEN", "GENI"):
        log.write("BROKEN: the driver sent " + f[0] + "\n"); log.flush()
        continue
    ids = [int(x) for x in f[-1].split(",")]
    max_new = int(f[1])
    tries += 1
    if tries <= REFUSALS:
        # the engine's batch slots are not free: the driver waits (heartbeats) and tries again - ERR-8 / D-038:
        # gpu_busy is gone, such a request is never refused for it
        log.write("BGEN refused %d\n" % tries); log.flush()
        print("ERR BGEN: the engine has no free slot", flush=True)
        continue
    free = [b for b in range(slots) if b not in busy]   # the engine places (PLAN-p5-conv-identity item 5, D-003)
    slot = free[0] if free else 0
    busy.add(slot)
    print(f"BPLACE {slot} new none", flush=True)
    log.write("BGEN %d\n" % len(ids)); log.flush()
    # (int-14l: the engine's batch protocol after takeover-dead-code - every request is read in its slot: the
    #  placement's BQ, the read's BRA, then the slot's own BT lines and its BDONE; no T/DONE/BADM leg)
    print(f"BQ {slot} 1", flush=True)
    time.sleep(0.005)
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=5.0 wait_ms=0.0", flush=True)
    made = 0
    want = min(max_new, len(REPLY))
    for _ in range(want):
        time.sleep(0.005)
        print(f"BT {slot} {REPLY[made]}", flush=True)
        made += 1
    print(f"BDONE {slot} {made} {'length' if want == max_new else 'stop'} 1.0", flush=True)
    busy.discard(slot)
'''


def _serve_sources():
    """Every hand-written serve/*.py (tests included here: the pin is over the whole of serve/, and a test that
    rebuilt a memory refusal would be a code path too) as (rel path, source)."""
    out = []
    for p in sorted((ROOT / "serve").glob("*.py")):
        out.append((p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8", errors="replace")))
    return out


def _refs(text, names):
    """(lineno, name) of every CODE reference to a name: a Name or Attribute node, or a class / function
    definition by that name.  Strings and docstrings are prose (the history stays recordable); the scan reads
    the syntax, so a mapping cannot hide in one."""
    found = []
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in names:
            found.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and node.attr in names:
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.ClassDef) and node.name in names:
            found.append((node.lineno, node.name))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            found.append((node.lineno, node.name))
    return found


def _raise_refs(text):
    """(lineno, name) of every name raised in serve/: the ids of the Name / Attribute nodes inside a raise's
    exception (the bound's `raise (EngineOutOfRam if ... else EngineOutOfVram)(...)` is an IfExp under a Call -
    the walk finds both classes it can raise)."""
    found = []
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            for sub in ast.walk(node.exc):
                name = getattr(sub, "id", None) or getattr(sub, "attr", None)
                if name in ALL_NAMES:
                    found.append((node.lineno, name))
    return found


def _last_resort_lines(text):
    """The line numbers of the raise(s) inside _leave_slot that raise a memory class - D-053's one site."""
    tree = ast.parse(text)
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_leave_slot":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Raise) and sub.exc is not None:
                    for name in {getattr(x, "id", None) or getattr(x, "attr", None) for x in ast.walk(sub.exc)}:
                        if name in MEMORY_CLASSES:
                            lines.add(sub.lineno)
    return lines


def _function_of(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _string_constants(fn):
    return [n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


class NoMemoryRefusalExceptTheLastResort(unittest.TestCase):
    """The source pins: the memory classes are raised at ONE site only (D-053's last resort), the busy class and
    the old mapping's constants are gone, and the server answers the last resort retryable, never as a client
    error (tools/lint/err_lint.py pins the same for the response side)."""

    # @rule CTX-1
    def test_no_serve_code_raises_a_memory_error_outside_the_last_resort(self):
        offenders = []
        for rel, text in _serve_sources():
            try:
                last_resort = _last_resort_lines(text) if rel == "serve/qfn_engine.py" else set()
                for no, name in _raise_refs(text):
                    if name in GONE_NAMES or no not in last_resort:
                        offenders.append((rel, no, name))
            except SyntaxError:
                offenders.append((rel, 0, "<unparseable>"))
        self.assertEqual(offenders, [], "a memory error raised outside D-053's last resort (_leave_slot's bound) "
                                        "- a request that waits for memory is answered, never refused (CTX-1 / "
                                        "D-001); GpuBusy / RAM_SHORT / VRAM_SHORT are gone outright (ERR-8 / D-038)")

    def test_the_gone_names_appear_nowhere_in_serve_code(self):
        offenders = []
        for rel, text in _serve_sources():
            try:
                offenders += [(rel, no, name) for no, name in _refs(text, GONE_NAMES)]
            except SyntaxError:
                offenders.append((rel, 0, "<unparseable>"))
        self.assertEqual(offenders, [], "GpuBusy / RAM_SHORT / VRAM_SHORT in serve/'s code - gpu_busy is gone "
                                        "(ERR-8 / D-038: such a request waits) and the old mapping's constants "
                                        "went with the branches that re-cast an engine line (p3-qe-refusals)")

    def test_the_driver_keeps_the_last_resort_and_drops_the_busy_class(self):
        tree = ast.parse((ROOT / "serve" / "qfn_engine.py").read_text(encoding="utf-8"))
        defined = {n.name for n in ast.walk(tree)
                   if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        assigned = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    for t in n.targets if isinstance(t, ast.Name)}
        self.assertIn("EngineOutOfVram", defined)     # (D-053's last resort stays - _leave_slot's bound raises it)
        self.assertIn("EngineOutOfRam", defined)
        self.assertNotIn("GpuBusy", defined)          # (ERR-8: gpu_busy is gone - such a request waits)
        self.assertNotIn("RAM_SHORT", assigned)       # (the old mapping's dead constants are gone with the branches)
        self.assertNotIn("VRAM_SHORT", assigned)

    def test_the_last_resort_is_named_and_gated_on_d053(self):
        src = (ROOT / "serve" / "qfn_engine.py").read_text(encoding="utf-8")
        body = src.split("def _leave_slot")[1].split("def _admission_wait")[0]
        self.assertIn("D-053", body)                  # (the site's comment cites the decision)
        self.assertIn("giveway_exhausted", body)      # (the condition, named in code: the engine's own state says
        self.assertIn("ROOM_IDLE_REFUSALS_MAX", body)  #  no give-way can run)
        self.assertIn("waiting for a slot cannot answer it", body)   # (the message keeps the numbers' site)
        self.assertIn("give-way exhausted", body)     # (and says why nothing can give)
        self.assertIn("send a shorter conversation", body)           # (the way out)

    def test_raise_bad_finish_keeps_only_the_non_finite(self):
        tree = ast.parse((ROOT / "serve" / "qfn_engine.py").read_text(encoding="utf-8"))
        fn = _function_of(tree, "raise_bad_finish")
        self.assertIsNotNone(fn)
        words = {s for s in _string_constants(fn) if s in ("vram", "ram", "nonfinite")}
        self.assertEqual(words, {"nonfinite"}, "#879 stays; the memory ends are gone (the Removed list)")

    def test_engine_refusal_has_no_memory_branch(self):
        tree = ast.parse((ROOT / "serve" / "qfn_engine.py").read_text(encoding="utf-8"))
        fn = _function_of(tree, "engine_refusal")
        self.assertIsNotNone(fn)
        memory = [s for s in _string_constants(fn)
                  if s.startswith("no RAM") or s.startswith("no VRAM")]
        self.assertEqual(memory, [], "the ERR / BRE text is the request's ValueError like any other engine word")

    def test_the_driver_never_raises_gpubusy_and_waits_instead(self):
        text = (ROOT / "serve" / "qfn_engine.py").read_text(encoding="utf-8")
        self.assertNotIn("raise GpuBusy", text)
        self.assertIn("gpu_busy is gone", text)           # (the BGEN-refusal path's wait says why: ERR-8 / D-038)

    def test_the_server_keeps_the_last_resort_guard_and_names_no_busy_class(self):
        text = (ROOT / "serve" / "server.py").read_text(encoding="utf-8")
        tree = ast.parse(text)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertIn("_memory_refusal", names | attrs)   # (the last resort's answer stays: the retryable ERR-7
        self.assertIn("_MEMORY_REFUSAL", names)           #  503, never a 4xx - D-053 / D-038)
        self.assertNotIn("GpuBusy", attrs)                # (the except lists dropped it: ERR-8)

    def test_the_wait_lines_are_heartbeats_wherever_slot_lines_are_read(self):
        # (the replacements the plan names: the engine WAITS / PAUSES for memory and says so with BWAIT / BPAUSE -
        #  ARCH 1.2's interim line protocol, handled as heartbeats; the driver never turns them into an end)
        text = (ROOT / "serve" / "qfn_engine.py").read_text(encoding="utf-8")
        self.assertIn('PAUSE_LINES = ("BPAUSE ", "BRESUME ", "BWAIT ")', text)
        self.assertGreaterEqual(text.count("line.startswith(PAUSE_LINES)"), 4)


class TheLastResortIsTheLastResort(unittest.TestCase):
    """The behaviour pins on the saguaro-fake stand-in: a request that waits for memory is ANSWERED, and the last
    resort does not fire while the cache can still give or a conversation is running - the plan's step 2."""

    def _run_on_fake(self, admit_fail, busy_other=False):
        """One request on the stand-in: its first `admit_fail` admissions are refused (BADM 0 solo - the marker
        the driver waits on).  `busy_other`: another slot is busy for a moment when the request starts (a
        conversation running: the refusal's wait has something to wait for, and the count never starts).
        Returns (tokens, the exception if any, the driver's stdout, the engine's request log text)."""
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "requests.log"
            said = io.StringIO()
            os.environ["SAGUARO_FAKE_ADMIT_FAIL"] = str(admit_fail)   # the stand-in refuses the first N admissions
            os.environ["SAGUARO_FAKE_ADMIT_WHY"] = "solo"
            real = QE.subprocess.Popen
            try:
                with mock.patch.object(QE.subprocess, "Popen",
                                       lambda cmd, **kw: real([sys.executable, str(SCRIPT), *cmd[1:]], **kw)), \
                        contextlib.redirect_stdout(said):
                    eng = QE.StrataEngine("saguaro-fake", ["--batch", "2", "--log", str(log)])
                    out, raised = [], None
                    if busy_other:
                        eng.slot_busy[1] = True           # a conversation running in slot 1 (the driver's mirror)
                        def end():
                            with eng.slot_cv:
                                eng.slot_busy[1] = False
                                eng.slot_cv.notify_all()
                        threading.Timer(0.6, end).start()  # it ends: its memory comes back
                    try:
                        ids = [7, 8, 9]
                        try:
                            for t in eng.generate_batched(list(ids), 4, {}, threading.Event()):
                                if t is not None:
                                    out.append(t)
                        except QE.EngineOutOfVram as e:
                            raised = e
                    finally:
                        eng.unload()
            finally:
                os.environ.pop("SAGUARO_FAKE_ADMIT_FAIL", None)
                os.environ.pop("SAGUARO_FAKE_ADMIT_WHY", None)
            return out, raised, said.getvalue(), log.read_text(encoding="utf-8") if log.exists() else ""

    # @rule CTX-1
    def test_a_request_that_waits_for_memory_is_answered_on_the_saguaro_fake(self):
        out, raised, said, log = self._run_on_fake(admit_fail=1)
        self.assertIsNone(raised, "the request was refused for memory after one refusal")
        self.assertEqual(out, MF.answer_tokens([7, 8, 9], 4), "answered after the wait, not failed by it")
        self.assertIn("refused=solo", log)                # (the refusal happened; the wait ran)

    def test_the_last_resort_does_not_fire_while_the_give_can_still_run(self):
        """Two admissions refused IN A ROW with nothing running: still the engine's own give completing (its
        synchronous half ran inside each admission - the idle conversations parked, the expert cache shrinking),
        so the count stays at or under ROOM_IDLE_REFUSALS_MAX and the request is ANSWERED on the retry.  The
        last resort (the third idle refusal) is not this: while any path could still make room, the request
        waits (D-053)."""
        out, raised, said, log = self._run_on_fake(admit_fail=2)
        self.assertIsNone(raised, "the last resort fired while the engine's give could still run")
        self.assertEqual(out, MF.answer_tokens([7, 8, 9], 4), "answered after the two waits, not failed by them")
        self.assertEqual(log.count("refused=solo"), 2)    # (both refusals waited out; the retry was admitted)
        self.assertIn("room refusals with nothing running: 1/3", said)   # (the count against the bound, logged)
        self.assertIn("room refusals with nothing running: 2/3", said)   #  (never past it: 3 ends a request)

    def test_the_last_resort_does_not_fire_while_a_conversation_is_running(self):
        """The refusal arrives while a conversation runs in another slot: the memory is coming back (the running
        one ends and gives it), so the count never starts and the wait ends when that conversation does - the
        request is ANSWERED on the retry.  D-053: never while any path could still make room."""
        out, raised, said, log = self._run_on_fake(admit_fail=1, busy_other=True)
        self.assertIsNone(raised, "the last resort fired while a conversation was running")
        self.assertEqual(out, MF.answer_tokens([7, 8, 9], 4), "answered after the running one ended, not failed")
        self.assertIn("refused=solo", log)
        self.assertIn("waits for one of 1 running requests", said)   # (the driver waited for the RUNNING one:
        self.assertNotIn("room refusals with nothing running: 1/3", said)   #  the idle count never started)

    def test_the_bgen_refusal_wait_answers_after_heartbeats(self):
        """Review nit N3, folded: the driver's BGEN-refusal wait (the old GpuBusy's site - ERR-8 / D-038) is
        driven past BGEN_REFUSALS_MAX consecutive ERR BGEN: refusals: heartbeats go out for the 5 s the old
        Retry-After said, the slot hunt goes on, the count starts over, and the request is ANSWERED."""
        with tempfile.TemporaryDirectory() as d:
            log, script = Path(d) / "requests.log", Path(d) / "fake_bgen.py"
            script.write_text(FAKE_BGEN_BUSY, encoding="utf-8")
            said = io.StringIO()
            real = QE.subprocess.Popen
            beats, out, raised = 0, [], None
            with mock.patch.object(QE.subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                    contextlib.redirect_stdout(said):
                eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(log)])
                try:
                    ids = [7, 8, 9]
                    try:
                        for t in eng.generate_batched(list(ids), 4, {}, threading.Event()):
                            if t is None:
                                beats += 1
                            else:
                                out.append(t)
                    except QE.EngineOutOfVram as e:
                        raised = e
                finally:
                    eng.unload()
            self.assertIsNone(raised, "the BGEN-refusal path refused the request instead of waiting")
            self.assertEqual(out, [11, 12, 257], "answered after the wait, not failed by it")
            self.assertGreaterEqual(beats, 1, "the wait went out without a heartbeat")
            self.assertIn("waiting (heartbeats out) and trying again", said.getvalue())
            text = log.read_text(encoding="utf-8")
            self.assertEqual(text.count("BGEN refused"), 8, "the fake's refusals did not all happen")
            self.assertIn("BGEN 3", text)                 # (the retry was placed and answered)


if __name__ == "__main__":
    unittest.main()