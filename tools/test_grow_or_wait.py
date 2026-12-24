"""tools/test_grow_or_wait.py - 1.3.11 (grow-or-wait-1311) + p3-refusals-row6 (1.4.0 exit: no refusal path):
a running answer is never ended for memory - the engine's grow-short wiring in
engines/qfn/src/program/generate.cpp as the source states it: no GPU, no build.

The 1.3.10 behaviour the hotfix replaces: slot_grow_or_end ended a decoding slot whose K/V could not grow with
slot_end(b, "ram" | "vram"), and serve/qfn_engine.py's raise_bad_finish turned that into a 503 AFTER the answer
was already streaming.  The fix (the plan's steps 1-3, ref/P3-BREAKDOWN.md Q13): the decision is the pure
header saguaro_qfn/program/grow_wait.hpp (its logic is pinned by engines/qfn/src/program/grow_wait_test.cpp on the
CPU); generate.cpp's wiring is pinned here - the ram/vram short is a WAIT (the slot stays, the give-way runs,
the window retries, the wait is named in a log line), `length` (the slot budget) keeps its end, and the one case
a wait can never answer (RAM give-way exhausted, nothing else holding memory, nothing produced yet) is the
driver's wait-forever bound (serve/qfn_engine.py ROOM_IDLE_REFUSALS_MAX, D-053's _leave_slot), never the
engine's.

p3-refusals-row6 closes the last memory finish words: the four sites that still ended a request `ram`/`vram`
- slot_yarn's faults (the SAGUARO_TEST_YARN_REFUSE hook and a failed move to YaRN), end_slots_vram (a window
that found no VRAM on its stage), the solo one-shot's reply grow, and the solo prompt read's memory short -
HOLD through the grow path's wait (the kHold branch of p3-pause-engine's mechanism: BWAIT memory once, the
retry at the wait's pace, the give-way at the wait's pace, the log line) and retry when the Broker frees room.
No `ram`/`vram` finish word is emitted anywhere in the engine any more (the grep post-condition), and the
driver's stray-word branches are gone with them.  The pins below follow the code; every one is a memory path -
`length` (CTX-2: max_context alone) and the device's own faults are untouched.

    python -m unittest tools.test_grow_or_wait -v
"""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp"
HDR = ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "program" / "grow_wait.hpp"


def _body(text: str, start: str, end: str) -> str:
    """The source between two anchors (each lambda's body, in generate.cpp's declaration order)."""
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[i:j]


class GrowOrEndWaits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = GEN.read_text(encoding="utf-8")
        cls.grow = _body(cls.gen, "auto slot_grow_or_end = [&]", "auto copy_from_slot = [&]")   # (copy_to_slot: gone, PLAN-p3-delete-solo-session)
        cls.yarn = _body(cls.gen, "auto slot_yarn = [&]", "auto stage_verifier = [&]")
        cls.hold_vram = _body(cls.gen, "auto hold_slots_vram = [&]", "std::mutex bell_mu;")
        cls.slot_end = _body(cls.gen, "auto slot_end = [&]", "// a STOP is for the request on the control lines")

    # The 1.4 line (int-14e's forward port of 1.3.11): slot_grow_or_end's half of this hotfix is p3-grow-path's
    # step 1 there - the same rule (ref/P3-BREAKDOWN.md Q13, CTX-1: a memory shortfall never ends a running answer)
    # on the claim book + Broker, the wait said as `BWAIT <slot> memory|vision` once per wait, and `length` left
    # to max_context alone (CTX-2: the verdict's own end, never the slot budget).  grow_wait.hpp's decide() is not
    # wired there, and its EndMemory case (the one wait nothing can answer) is the driver's wait-forever bound
    # (serve/qfn_engine.py ROOM_IDLE_REFUSALS_MAX) plus the pause engine on this line.
    def test_grow_short_is_a_wait_not_an_end(self):
        self.assertNotIn('slot_end(b, ram ? "ram"', self.grow)
        self.assertNotIn('slot_end(b, vram', self.grow)
        self.assertNotIn('"vram" : "length"', self.grow)
        self.assertIn("return 2;", self.grow)
        self.assertIn('strata::platform::protocol_printf("BWAIT %d %s\\n", b, vision_hold ? "vision" : "memory");',
                      self.grow)

    def test_no_memory_end_in_the_grow_path(self):
        # CTX-2: `length` is max_context's alone - the grow path ends no slot for memory or the slot budget
        self.assertNotIn('"length", true)', self.grow)
        self.assertNotIn('slot_end(b, "ram"', self.grow)

    def test_a_stopped_wait_ends_at_once(self):
        # Ken's rule: running answers finish on stop.  A waiting slot has no window coming to process its stop,
        # so the wait ends it as a window's verdict would - "cancel", and a lane slot keeps nothing of a
        # cancelled read (the fl_verdict precedent) - in both wait paths
        self.assertIn("if (sl.bwait_mem && sl.stop) {", self.grow)
        self.assertIn('slot_end(b, "cancel", !sl.lane);', self.grow)
        self.assertIn("if (sl.stop) {", self.yarn)
        self.assertIn('slot_end(b, "cancel", !sl.lane);', self.yarn)

    # ---- p3-refusals-row6: the last memory finish words become waits -----------------------------------------

    def test_yarn_waits_for_every_memory_shape(self):
        # slot_yarn's wait now covers EVERY shape of `why` - the rows ("no VRAM for its YaRN RoPE rows"), the
        # failed move ("its move to YaRN failed") and the test hook (SAGUARO_TEST_YARN_REFUSE): all want memory
        # of the card, and a conversation within --max-context is never ended for it (CTX-1).  The faults' end
        # is gone: no slot_end "vram" in the body, the hold is the end.
        self.assertNotIn('slot_end(b, "vram"', self.yarn)
        self.assertIn('slot_end(b, "cancel", !sl.lane);', self.yarn)   # the stop's end, as slot_grow_or_end's
        wait = self.yarn[self.yarn.index("if (why == nullptr) return 0;"):]
        self.assertIn("return 2;", wait)                                   # the hold: the caller retries at the next settle
        self.assertIn('protocol_printf("BWAIT %d memory\\n", b);', wait)    # the heartbeat's reason, said once per wait
        self.assertIn("sl.bwait_mem = true;", wait)
        self.assertIn("elastic_idle(k, true, b)", wait)                    # the give-way runs at the wait's pace
        self.assertIn("progress_beat()", wait)                             # the watchdog rides the hold
        self.assertIn("device_fatal_if_sticky(", wait)                     # a dead device still says so before the wait
        self.assertIn("SAGUARO_TEST_YARN_REFUSE", self.yarn)               # the hook's name stays (it holds now)
        self.assertIn("its move to YaRN failed", self.yarn)                # the move's failure is a hold's reason

    def test_hold_slots_vram_holds_instead_of_ending(self):
        # the window that found no VRAM on its stage: the group's requests HOLD (BWAIT memory once each, the
        # slots stay active with their state whole) and the window retries at the hold's pace - the `vram`
        # finish word is gone (1.4.0 exit: no refusal path)
        self.assertNotIn("end_slots_vram", self.gen)
        self.assertNotIn('slot_end(b, "vram"', self.hold_vram)
        self.assertIn('protocol_printf("BWAIT %d memory\\n", b);', self.hold_vram)
        self.assertIn("sl.bwait_mem = true;", self.hold_vram)
        self.assertIn("w.waiting = true;", self.hold_vram)
        self.assertIn("grow_wait::kRetryMs", self.hold_vram)               # the retry is due at the hold's pace
        self.assertIn("sl.active", self.hold_vram)                         # the slots are read, never ended

    def test_the_hold_paces_the_window_and_the_launch_serves_it(self):
        # the pump's staging loop sits a held slot's window out until the retry is due (a card with no room is
        # asked once per pace, not once per pump tick), and the launched window clears the hold (the wait is
        # served; a later shortfall holds anew)
        self.assertIn("if (hw.waiting && !sl.stop && Clock::now() < hw.next) {", self.gen)
        self.assertIn("++held;", self.gen)
        self.assertIn("grow_waits[(size_t) b].waiting = false;", self.gen)
        self.assertIn("bs[(size_t) b].bwait_mem = false;", self.gen)

    def test_the_solo_reply_grow_holds(self):
        # the solo one-shot's reply grow: a memory short holds (BWAIT -1 memory - no batch slot: the main
        # context's request, the control lines carry it), the give-way runs at the wait's pace, the grow
        # retries; a stop ends the hold as a cancel; the `ram`/`vram` finish words are gone
        self.assertNotIn('finish = vram ? "vram" : "ram";', self.gen)
        self.assertIn('protocol_printf("BWAIT -1 memory\\n");', self.gen)
        self.assertIn("while (!solo_host_fit_r(want)) {", self.gen)
        self.assertIn("park_tick();", self.gen)
        self.assertIn('finish = "cancel";', self.gen)

    def test_the_solo_prompt_read_holds(self):
        # the solo prompt read's memory short (the card's OOM, the coverage gate's refusal with the device
        # well): the read holds (BWAIT -1 memory once per request), the segment retries - re-lent - until the
        # room is there; the `vram` finish word and the read_vram flag are gone
        self.assertNotIn("read_vram", self.gen)
        self.assertNotIn('read_vram ? "vram"', self.gen)
        self.assertIn("while (true) {", self.gen)
        self.assertIn("const bool oom = vram_short(err);", self.gen)
        self.assertIn("sp_ok = read_to <= at || (win ? read_windows(at, read_to, err) : read_part(at, to, err));",
                      self.gen)
        self.assertIn("if (!win && !lend(to - at, err, plan_lend, to)) {", self.gen)

    def test_no_memory_finish_word_anywhere_in_the_engine(self):
        # the grep post-condition (1.4.0 exit: no refusal path): no slot_end and no finish word says `ram`
        # or `vram` anywhere in the engine's serve loop.  (The engine's other `ram` words are not finish
        # words: the ple_io option's "ram" mode and the checkpoint source's "ram" label.)
        self.assertNotIn('slot_end(b, "vram"', self.gen)
        self.assertNotIn('slot_end(b, "ram"', self.gen)
        self.assertNotIn('finish = vram ? "vram" : "ram"', self.gen)
        self.assertNotIn('read_vram ? "vram"', self.gen)
        self.assertNotIn('"vram", true)', self.gen)
        self.assertNotIn('"vram", false)', self.gen)

    def test_slot_end_clears_a_waiting_slots_state(self):
        # a slot's memory wait ends with the slot: a new request in it waits and says so anew
        self.assertIn("grow_waits[(size_t) b].waiting = false;", self.slot_end)

    def test_the_serve_loop_paces_a_wait(self):
        # with a slot waiting for room and nothing in flight, the loop polls at a pace instead of spinning
        self.assertIn("grow_wait_active()", self.gen)
        self.assertIn("if (!pipe_inflight() && grow_wait_active())", self.gen)


class TheDecisionHeader(unittest.TestCase):
    def test_the_header_carries_the_rule(self):
        hdr = HDR.read_text(encoding="utf-8")
        # Ken's binding rule, in the header's own words; the wait is the default for a memory short
        self.assertIn("never refused for memory", hdr)
        self.assertIn("if (vram) return Verdict::Wait;", hdr)
        self.assertIn("return produced > 0 ? Verdict::Wait", hdr)
        self.assertIn("Verdict::EndMemory;", hdr)


if __name__ == "__main__":
    unittest.main()