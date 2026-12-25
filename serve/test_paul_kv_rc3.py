"""q1-rc3-fixes (Ken's binding: a conversation within --max-context is never refused for memory; one owner per
conversation's K/V): Paul's 1.3.10-rc3 gate (P40 24 GB, --batch 1) still refused ~180K - twice, same pattern:

    06:18:26.736 saguaro batch: slot 0 keeps its 172520 tokens, trimmed to 172524 cells on CUDA0: ...
    06:18:27.537 saguaro serve: session dir: pre-read 164699 tokens on the reader pool in 0.7 s
    06:18:27.771 [saguaro] engine said: ERR no VRAM is left for this request's context (180268 tokens)

ONE conversation (tools/qwen4/long_ctx_check.py grows one conversation in ~8K-token turns, thinking on, 48-token
answers that end with finish=length, only the answer's content appended).  Turn N ended in slot 0, which keeps its
172.5K cells' ring.  Turn N+1 is booked into slot 0 again (BGEN 0: the prompt is read on the solo session, then
handed to slot 0).  The solo session's VRAM fit (generate.cpp, before the request's read) needs ~180K cells while
slot 0 still holds turn N's - the same conversation charged twice - and paul-kv-180k-2's vram_reclaim skipped slot 0
because it is the admission's slot (`b == admit_slot`): no candidate, no park line, the refusal.  Even where a park
ran, vram_reclaim's closing elastic_idle(q, true, -1) handed the freed chunks back to the expert cache (take_back)
before the fit retried.

The fix: the admission's own slot gives way (vram_park_pick.hpp) - first when it is not this prompt's source (the
hand-off overwrites it anyway), after every other idle slot when it may be (saved first); the park settles without
the cache's take-back, and the retry may also ask the cache's deep give again.

CPU-only: a fake engine speaking the compiled engine's lines with the card's budget in cells (the ring's charge
per conversation), the exact sequence at driver level, and the engine source pinned.

    python -m unittest serve.test_paul_kv_rc3 -v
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

from serve import qfn_engine as QE

# The fake engine, scaled: a card budget of BUDGET cells for K/V rings (the solo session's window + the slots').
#   --rc3: 1.3.10-rc3's vram_reclaim - the admission's slot is never a candidate (the refusal).
#   --take-back: the fix's selection but rc3's closing elastic_idle(q, true): the freed chunks go back to the
#                expert cache before the retry (the second defect).
# The fake asserts the one-owner rule: at the solo fit, no conversation may be charged in two places.
FAKE = r'''import sys, time
args = sys.argv[1:]
rc3 = "--rc3" in args
take_back = "--take-back" in args
log = open(args[args.index("--log") + 1], "a")
BUDGET = 3000              # the card's ring budget, in cells
print("INFO batch_slots=1 slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=1048576 kv=int8 kv_resident=32768 kv_bytes_token=10560 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 1048576 stop pause keepread", flush=True)
THINK = [9001, 9002, 9003]  # the turn's answer: thinking tokens the client's next prompt does not carry
slot_ids = None            # what slot 0 keeps (its ring: len + 4 cells)
charged = 0

def starts(ids, pre):
    return pre is not None and 1 <= len(pre) <= len(ids) - 1 and ids[:len(pre)] == pre

def answer(ids, slot):
    global slot_ids
    print(f"BQ {slot} 1", flush=True)
    print(f"BRA {slot} 1 prompt={len(ids)} reused=0 read_ms=5.0 wait_ms=0.0", flush=True)
    for t in THINK:
        time.sleep(0.005)
        print(f"BT {slot} {t}", flush=True)
    print(f"BDONE {slot} {len(THINK)} length 1.0", flush=True)
    slot_ids = list(ids) + THINK              # the read rests in the slot: the slot is the only owner
    log.write("batch: slot %d keeps its %d tokens, trimmed to %d cells on CUDA0: its K/V residency starts over\n"
              % (slot, len(slot_ids), len(slot_ids) + 4))
    log.flush()

while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line or line == "QUIT" or line.startswith(("STOP", "BSTOP", "BYIELD")):
        continue
    f = line.split()
    if f[0] != "BGEN":
        log.write("BROKEN: not a BGEN: " + f[0] + "\n")
        log.flush()
        continue
    slot = 0                          # (the BGEN names no slot any more - PLAN-p5-conv-identity item 5; one slot,
    max_new = int(f[1])               #  row 0: the engine places, and this fake keeps a single conversation)
    ids = [int(x) for x in f[-1].split(",")]
    log.write(f"BGEN {slot} {len(ids)}\n")
    need = min(1048576, len(ids) + max_new + 64)
    held = len(slot_ids) + 4 if slot_ids is not None else 0
    if held and BUDGET - held < need:          # short: the give-way's last customer is an idle conversation
        src = starts(ids, slot_ids)
        if rc3:                                # the admission's slot is skipped: nothing to park
            print(f"ERR no VRAM is left for this request's context ({len(ids) + max_new} tokens)", flush=True)
            continue
        log.write("batch: saving slot %d's conversation (%d tokens) before it gives its VRAM to another "
                  "conversation\n" % (slot, len(slot_ids)))
        log.write("batch: no VRAM left for the solo session's context: idle slot %d parks its %d tokens (%s)\n"
                  % (slot, len(slot_ids), "the prompt's source: last" if src else "not the source: first"))
        log.flush()
        print(f"BIDLE {slot}", flush=True)
        slot_ids, held = None, 0
        if take_back:                          # rc3's closing settle: the cache takes the freed chunks back
            print(f"ERR no VRAM is left for this request's context ({len(ids) + max_new} tokens)", flush=True)
            continue
    if held + need > BUDGET:
        log.write("BROKEN: charged twice\n")
        log.flush()
    log.write(f"FIT solo={need} slot={held} budget={BUDGET}\n")
    log.flush()
    print(f"BPLACE {slot} new none", flush=True)      # the engine places (PLAN-p5-conv-identity item 5): row 0, after
                                                #  any give-way parked the idle conversation (its BIDLE rides first)
    answer(ids, slot)
'''

BASE = [1000 + i % 97 for i in range(1500)]          # turn N's prompt
GROWN = BASE + [7000 + i % 50 for i in range(900)]   # turn N+1: turn N's prompt + the answer's content + a filler
MAX_NEW = 8


class PaulsRc3Sequence(unittest.TestCase):
    """The rc3 log's sequence at driver level: turn N answered in slot 0 (it keeps it), turn N+1 of the SAME
    conversation - longer - booked into slot 0 again."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "engine.log"
        self.script = Path(self.tmp.name) / "fake_qfn.py"
        self.script.write_text(FAKE, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_turns(self, prompts, *flags):
        real = QE.subprocess.Popen

        def popen(cmd, **kw):
            return real([sys.executable, str(self.script), *flags, *cmd[1:]], **kw)

        results = []
        with mock.patch.object(QE.subprocess, "Popen", popen), contextlib.redirect_stdout(io.StringIO()):
            eng = QE.StrataEngine("saguaro-qfn", ["--batch", "1", "--log", str(self.log)])
            try:
                for prompt in prompts:
                    out, raised = [], None
                    try:
                        for t in eng.generate_batched(list(prompt), MAX_NEW, {}, threading.Event()):
                            if t is not None:
                                out.append(t)
                    except ValueError as e:   # (p3-qe-refusals-reland: the driver no longer re-casts the engine's
                        raised = e            #  ERR text into a memory-refusal class - it reaches the caller as
                                              #  the engine's own ValueError; the classes are D-053's last resort
                                              #  only, _leave_slot's bound)
                    results.append((out, (eng.last or {}).get("finish"), raised))
            finally:
                eng.unload()
        return results, self.log.read_text(encoding="utf-8")

    def test_the_next_turn_is_answered_with_one_owner(self):
        """The fix: turn N+1 is answered - the admission's slot (not the prompt's source: its kept tokens end in
        the thinking the next prompt does not carry) parks first, BIDLE, and the solo fit is the conversation's
        only charge; no refusal."""
        results, log = self.run_turns([BASE, GROWN])
        for i, (out, finish, raised) in enumerate(results):
            self.assertIsNone(raised, f"turn {i} was refused: {raised}")
            self.assertEqual(len(out), 3)
        self.assertIn("slot 0 keeps its 1503 tokens", log)
        self.assertIn("BGEN 0 2400", log)                     # (booked into the slot that keeps it)
        self.assertIn("idle slot 0 parks its 1503 tokens (not the source: first)", log)
        self.assertIn("saving slot 0's conversation (1503 tokens)", log)
        self.assertIn("FIT solo=2472 slot=0", log)            # (one owner at the fit)
        self.assertNotIn("BROKEN", log)
        self.assertNotIn("no VRAM is left", log)

    def test_rc3_refuses_the_same_sequence(self):
        """1.3.10-rc3 (the admission's slot never a candidate): turn N+1 refused with the log's message - the test
        reproduces the failure it fixes.  (p3-qe-refusals-reland: the driver no longer re-casts the engine's ERR
        text into a memory-refusal class - it reaches the caller as the engine's own ValueError.)"""
        results, log = self.run_turns([BASE, GROWN], "--rc3")
        self.assertIsNone(results[0][2])
        self.assertIsInstance(results[1][2], ValueError)
        self.assertNotIsInstance(results[1][2], QE.EngineNonFinite)
        self.assertIn("no VRAM is left for this request's context (2408 tokens)", str(results[1][2]))
        self.assertNotIn("parks its", log)                    # (rc3's log: no park line before the refusal)

    def test_a_park_whose_room_the_cache_takes_back_still_refuses(self):
        """The second defect, mirrored: the right slot parks, but the closing settle hands the freed chunks back
        to the expert cache before the fit retries - refused all the same.  The fix settles without the give
        path (elastic_idle(q, false, -1)) and lets the retry ask the cache's deep give."""
        results, log = self.run_turns([BASE, GROWN], "--take-back")
        self.assertIn("parks its 1503 tokens", log)
        self.assertIsInstance(results[1][2], ValueError)   # (the engine's own ERR text, not re-cast - see above)

    def test_the_slot_that_is_the_source_still_gives_way(self):
        """A turn that continues the slot's exact tokens (a prompt that carries the reply): the slot may be the
        source, so it parks LAST (saved first, the prompt resumes from that save) - still answered."""
        grown = BASE + [9001, 9002, 9003] + [7000 + i % 50 for i in range(900)]
        results, log = self.run_turns([BASE, grown])
        self.assertIsNone(results[1][2])
        self.assertIn("parks its 1503 tokens (the prompt's source: last)", log)
        self.assertNotIn("BROKEN", log)

    def test_a_turn_that_fits_parks_nothing(self):
        """Room for both (a short next turn): nothing parks - the give-way runs only before a refusal."""
        short = BASE + [7000 + i % 50 for i in range(200)]
        results, log = self.run_turns([BASE[:800], short[:1300]])
        self.assertTrue(all(r[2] is None for r in results))
        self.assertNotIn("parks its", log)


class EngineSourcePins(unittest.TestCase):
    """The engine half (engines/qfn/src/program/generate.cpp + include/saguaro_qfn/program/vram_park_pick.hpp)."""

    @classmethod
    def setUpClass(cls):
        cls.src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        cls.hpp = (ROOT / "engines/qfn/include/saguaro_qfn/program/vram_park_pick.hpp").read_text(encoding="utf-8")
        cls.cmake = (ROOT / "engines/qfn/CMakeLists.txt").read_text(encoding="utf-8")
        cls.body = cls.src.split("vram_reclaim = [&](size_t k, int keep, bool may_lose) -> int {")[1].split("struct RamReclaimScope")[0]

    def test_vram_reclaim_picks_through_vram_park_pick(self):
        # p3-evict-conversations: the pick's face moved to idle_vram_pick (the conversations' evictables'
        # ConvCand, cc) - vram_park_pick's rules over them.  PLAN-p3-delete-solo-session: no admission reads in the
        # main context, so no admission's own slot is offered (admit_slot / admit_give are gone with it)
        self.assertIn("give = strata::program::idle_vram_give(cc, unsavable, keep, may_lose);",
                      self.body)
        self.assertNotIn("admit_slot", self.src)
        self.assertNotIn("admit_give", self.src)

    def test_the_park_settles_without_the_take_back(self):
        self.assertIn("elastic_idle(q, false, -1);", self.body)
        self.assertNotIn("elastic_idle(q, true, -1);", self.body)
        i_save = self.body.find('persist_slot(give.slot, false, {}, false, "it gives its VRAM to another conversation", true,')
        i_trim = self.body.find("(void) strata::core::session_slot_fit(u, 1, true);")
        self.assertGreater(i_save, 0)
        self.assertLess(i_save, i_trim)                      # (still saved before it parks: no loss)

    def test_the_solo_fit_and_its_refusal_are_gone(self):
        """PLAN-p3-delete-solo-session (D-001, CTX-1): the solo request path's fit (solo_vram_fit) and its memory
        ERR are gone; main_vram_fit backs only a GEN 1 measurement read, ending with the idle conversations' park."""
        self.assertNotIn("solo_vram_fit", self.src)
        self.assertNotIn("ERR no VRAM is left for this request's context", self.src)
        fit = self.src.split("main_vram_fit = [&](int64_t cells, int64_t rope_cells) -> bool {")[1].split("return true;\n            };")[0]
        i_give = fit.find("give(k, std::max<int64_t>(strata::core::session_vram_need(u, cells, rope_cells) - fr, 16), 0);")
        i_loop = fit.find("while (vram_reclaim && !fit && vram_reclaim(k, -1, false) == 0) {")
        self.assertTrue(0 < i_give < i_loop)
        self.assertIn("if (!fit && give_on && gv[k].lo > 0) {", fit)

    def test_the_cpu_test_is_built(self):
        self.assertIn("add_executable(vram_park_pick_test src/program/vram_park_pick_test.cpp)", self.cmake)
        self.assertIn("add_test(NAME vram_park_pick_test COMMAND vram_park_pick_test)", self.cmake)


if __name__ == "__main__":
    unittest.main()
