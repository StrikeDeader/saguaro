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
    print(f"PP {len(ids)} {len(ids)} 5 100.0 new_read={len(ids)} read_ms=5.0 rid=0", flush=True)
    print(f"RDONE rid=0 new={len(ids)} ms=5.0", flush=True)
    print(f"T {THINK[0]}", flush=True)
    print(f"DONE 1 {len(ids)} 5.0 1.0 length 0 0 0 0 0 0 0 0.0 {len(ids)} 0", flush=True)
    print(f"BADM {slot} 1", flush=True)
    for t in THINK[1:]:
        time.sleep(0.005)
        print(f"BT {slot} {t}", flush=True)
    print(f"BDONE {slot} {len(THINK)} length 1.0", flush=True)
    slot_ids = list(ids) + THINK              # the solo window rests at the hand-off: the slot is the only owner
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
    slot = int(f[1])
    max_new = int(f[2])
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
                    except (QE.EngineOutOfVram, QE.EngineOutOfRam) as e:
                        raised = e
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
        reproduces the failure it fixes."""
        results, log = self.run_turns([BASE, GROWN], "--rc3")
        self.assertIsNone(results[0][2])
        self.assertIsInstance(results[1][2], QE.EngineOutOfVram)
        self.assertIn("no VRAM is left for this request's context (2408 tokens)", str(results[1][2]))
        self.assertNotIn("parks its", log)                    # (rc3's log: no park line before the refusal)

    def test_a_park_whose_room_the_cache_takes_back_still_refuses(self):
        """The second defect, mirrored: the right slot parks, but the closing settle hands the freed chunks back
        to the expert cache before the fit retries - refused all the same.  The fix settles without the give
        path (elastic_idle(q, false, -1)) and lets the retry ask the cache's deep give."""
        results, log = self.run_turns([BASE, GROWN], "--take-back")
        self.assertIn("parks its 1503 tokens", log)
        self.assertIsInstance(results[1][2], QE.EngineOutOfVram)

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
    """The engine half (engines/qfn/src/program/generate.cpp + include/strata/program/vram_park_pick.hpp)."""

    @classmethod
    def setUpClass(cls):
        cls.src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        cls.hpp = (ROOT / "engines/qfn/include/strata/program/vram_park_pick.hpp").read_text(encoding="utf-8")
        cls.cmake = (ROOT / "engines/qfn/CMakeLists.txt").read_text(encoding="utf-8")
        cls.body = cls.src.split("vram_reclaim = [&](size_t k, int keep) -> int {")[1].split("struct RamReclaimScope")[0]

    def test_vram_reclaim_picks_through_vram_park_pick(self):
        self.assertIn("const int j = strata::program::vram_park_pick(pc, keep, admit_slot, admit_give);", self.body)
        self.assertNotIn("b == admit_slot", self.body)       # (rc3's exclusion is gone from the selection)
        self.assertIn("if ((ag == AdmitGive::First || ag == AdmitGive::Only) && ok(admit)) return admit;", self.hpp)
        self.assertIn("if (j < 0 && ag == AdmitGive::Last && ok(admit)) return admit;", self.hpp)

    def test_the_park_settles_without_the_take_back(self):
        self.assertIn("elastic_idle(q, false, -1);", self.body)
        self.assertNotIn("elastic_idle(q, true, -1);", self.body)
        i_save = self.body.find('persist_slot(j, false, {}, false, "it gives its VRAM to another conversation", true)')
        i_trim = self.body.find("(void) strata::core::session_slot_fit(u, 1, true);")
        self.assertGreater(i_save, 0)
        self.assertLess(i_save, i_trim)                      # (still saved before it parks: no loss)

    def test_admit_give_is_set_only_around_the_first_fit(self):
        i_set = self.src.find("admit_give = src ? strata::program::AdmitGive::Last : strata::program::AdmitGive::First;")
        i_fit = self.src.find("const bool solo_fits = !solo_vram_fit || solo_vram_fit(std::min<int64_t>(o.max_context, "
                              "n + max_new + 64), solo_pin);")
        i_clear = self.src.find("admit_give = strata::program::AdmitGive::Never;", i_fit)
        i_err = self.src.find('std::printf("ERR no VRAM is left for this request\'s context (%lld tokens)\\n", '
                              '(long long) (n + max_new));')
        self.assertTrue(0 < i_set < i_fit < i_clear < i_err)
        self.assertIn("admit_slot = -1;\n            admit_give = strata::program::AdmitGive::Never;", self.src)

    def test_the_retry_asks_the_cache_again(self):
        loop = self.src.split("while (vram_reclaim && !fit && vram_reclaim(k, -1) == 0) {")[1].split("if (!fit) return false;")[0]
        self.assertIn("if (!fit && give_on && gv[k].lo > 0) {", loop)

    def test_the_dead_copy_goes_before_the_cache_gives(self):
        fit = self.src.split("solo_vram_fit = [&](int64_t cells, int64_t rope_cells) -> bool {")[1].split("return true;\n            };")[0]
        i_only = fit.find("admit_give = strata::program::AdmitGive::Only;")
        i_give = fit.find("give(k, std::max<int64_t>(strata::core::session_vram_need(u, cells, rope_cells) - fr, 16), 0);")
        i_loop = fit.find("while (vram_reclaim && !fit && vram_reclaim(k, -1) == 0) {")
        self.assertTrue(0 < i_only < i_give < i_loop)
        self.assertIn("if (ag == AdmitGive::Only) return -1;", self.hpp)   # (never another conversation early)

    def test_the_cpu_test_is_built(self):
        self.assertIn("add_executable(vram_park_pick_test src/program/vram_park_pick_test.cpp)", self.cmake)
        self.assertIn("add_test(NAME vram_park_pick_test COMMAND vram_park_pick_test)", self.cmake)


if __name__ == "__main__":
    unittest.main()
