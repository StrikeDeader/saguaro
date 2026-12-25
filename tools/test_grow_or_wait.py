"""tools/test_grow_or_wait.py - 1.3.11 (grow-or-wait-1311) + p3-refusals-row6 (1.4.0 exit: no refusal path):
a running answer is never ended for memory - the engine's grow-short wiring in
engines/qfn/src/program/generate.cpp as the source states it: no GPU, no build.

The 1.3.10 behaviour the hotfix replaces: slot_grow_or_end ended a decoding slot whose K/V could not grow with
slot_end(b, "ram" | "vram"), and serve/qfn_engine.py's raise_bad_finish turned that into a 503 AFTER the answer
was already streaming.  The fix (the plan's steps 1-3, ref/P3-BREAKDOWN.md Q13): the decision is the pure
header saguaro_qfn/program/grow_wait.hpp (its logic is pinned by engines/qfn/src/program/grow_wait_test.cpp on the
CPU); generate.cpp's wiring is pinned here - the ram/vram short is a WAIT (the slot stays, the give-way runs,
the window retries, the wait is named in a log line), and `length` is max_context's alone.  q1-host-grow-fix2 (D-053 /
D-054): the one wait nothing can answer - nothing in the engine left to give, no other answer running, the free RAM not
rising for 120 s (grow_wait::StuckClock) - ends ONE answer as a normal end (`memory`), its text and conversation kept.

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
    # to max_context alone (CTX-2: the verdict's own end, never the slot budget).
    def test_grow_short_is_a_wait_not_an_end(self):
        self.assertNotIn('slot_end(b, ram ? "ram"', self.grow)
        self.assertNotIn('slot_end(b, vram', self.grow)
        self.assertNotIn('"vram" : "length"', self.grow)
        self.assertIn('mem_hold(b, ram, vision_hold ? "vision" : "memory",', self.grow)
        self.assertEqual(self.grow.count("return strata::program::grow_wait::kHeld;"), 2)   # (idle ones give / nothing does)

    def test_every_hold_beats_at_the_retry_pace(self):
        # the 60 s watchdog ended the engine under a silent hold: every memory hold goes through mem_hold, which beats
        # unless something in flight must do it itself
        hold = _body(self.gen, "auto mem_hold = [&]", "// Every ending of a slot")
        self.assertIn("if (holds_beat && holds_beat()) strata::core::progress_beat();", hold)
        self.assertIn("return strata::program::grow_wait::hold_beats(pipe_inflight(), conc_serving || in_prompt_read);",
                      self.gen)
        for body in (self.grow, self.yarn, self.hold_vram):
            self.assertIn("mem_hold(", body)
            self.assertNotIn("BWAIT %d memory\\n", body)

    def test_the_one_bound_ends_one_answer(self):
        stuck = _body(self.gen, "auto end_stuck_slot = [&]", "auto slot_grow_or_end = [&]")
        self.assertIn("stuck_victim(held)", stuck)
        self.assertIn('slot_end(v, sv.lane ? "ram" : "memory", !sv.lane);', stuck)
        self.assertIn("BWAIT %d memory_end tokens=", stuck)
        self.assertIn("mem_stuck.stuck(!spent, other_runs,", self.grow)

    def test_the_need_is_shared_with_the_drafter(self):
        self.assertEqual(self.gen.count("window_plan::slot_need("), 2)   # the pump and the window ahead
        self.assertIn("slot_yarn(b, strata::program::window_plan::rope_need(", self.gen)
        mtp = (ROOT / "engines/qfn/src/core/mtp.cpp").read_text(encoding="utf-8")
        self.assertEqual(mtp.count("host_graphs_current(program::window_plan::drafter_end_cell("), 2)

    def test_a_refused_drafter_grow_is_a_round_without_drafts(self):
        mtp = (ROOT / "engines/qfn/src/core/mtp.cpp").read_text(encoding="utf-8")
        self.assertEqual(mtp.count("if (!round_refused_) return false;"), 2)   # draft_launch and draft
        front = _body((ROOT / "engines/qfn/src/core/mtp_pass.cpp").read_text(encoding="utf-8"), "draft_front(", "return false;")
        self.assertIn("round_refused()", front)
        self.assertIn("return true;", front)

    def test_the_host_grow_pump_wiring(self):
        # q1-host-grow-fix2 / fix-host-grow-need: a refused HOST grow at the launch is the memory short it is,
        # not a fatal ERR - on 1.4.0-rc2's Paul gate that ERR ended the whole engine and lost the answer
        # (ref/paul-0421.log).  Pinned so a refactor cannot quietly drop a piece: the short is recognised as a
        # host short and only a non-short error is fatal, the hold is told which short it is, a slot that ended
        # since it was staged leaves its group, and the slot-fit card's host_refused hook reads the pin's own
        # refusal flag - which each fit attempt clears first so a stale refusal cannot leak.  (mtp.cpp's
        # round_refused_ pins live in test_a_refused_drafter_grow_is_a_round_without_drafts above.)
        self.assertIn("const bool hshort = !vshort && strata::core::host_grow::refused_grow(err);", self.gen)
        self.assertIn("if (!vshort && !hshort) {", self.gen)
        self.assertIn("hold_slots_vram(pick, k, err, hshort);", self.gen)
        self.assertIn("std::remove_if(G.slot, G.slot + count, [&](int b) { return !bs[(size_t) b].active; })", self.gen)
        self.assertIn("h.host_refused = [] { return strata::core::qsa_host_pin_failed(); };", self.gen)
        fits = _body(self.gen, "h.fits = [&](bool tr) {", "h.budget_free")
        self.assertIn("strata::core::qsa_host_pin_clear();", fits)

    def test_the_refusal_marker_is_shared_with_verify(self):
        # (rc2c-nits-141 B5) the host-grow refusal's words live ONCE: host_grow_room.hpp's kRefusalMarker,
        # which refused_grow matches on and verify.cpp's host_grow_solo / host_grow_rows build their messages
        # from.  A rewording in one place is then a rewording in both, so the match the pump's hold relies on
        # cannot be dropped silently (the ERR-that-ended-the-engine of ref/paul-0421.log).  Pinned so the
        # sharing cannot be undone back into two copies of the phrase.
        hdr = (ROOT / "engines/qfn/include/saguaro_qfn/core/host_grow_room.hpp").read_text(encoding="utf-8")
        self.assertIn('kRefusalMarker = "host copy is not backed"', hdr)      # the one definition
        self.assertIn("e.find(kRefusalMarker)", hdr)                        # refused_grow matches on it
        ver = (ROOT / "engines/qfn/src/core/verify.cpp").read_text(encoding="utf-8")
        self.assertIn("saguaro_qfn/core/host_grow_room.hpp", ver)           # verify.cpp includes it for the constant
        self.assertEqual(ver.count("std::string(strata::core::host_grow::kRefusalMarker)"), 2)   # both messages
        self.assertNotIn('"host copy is not backed"', ver)                  # no second copy of the words there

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
        self.assertIn("return strata::program::grow_wait::kHeld;", wait)
        self.assertIn('mem_hold(b, false, "memory",', wait)
        self.assertIn("elastic_idle(k, true, b)", wait)                    # the give-way runs at the wait's pace
        self.assertIn("device_fatal_if_sticky(", wait)                     # a dead device still says so before the wait
        self.assertIn("SAGUARO_TEST_YARN_REFUSE", self.yarn)               # the hook's name stays (it holds now)
        self.assertIn("its move to YaRN failed", self.yarn)                # the move's failure is a hold's reason

    def test_hold_slots_vram_holds_instead_of_ending(self):
        # the window that found no VRAM on its stage: the group's requests HOLD (BWAIT memory once each, the
        # slots stay active with their state whole) and the window retries at the hold's pace - the `vram`
        # finish word is gone (1.4.0 exit: no refusal path)
        self.assertNotIn("end_slots_vram", self.gen)
        self.assertNotIn('slot_end(b, "vram"', self.hold_vram)
        self.assertIn('mem_hold(b, host, "memory",', self.hold_vram)
        self.assertNotIn("slot_end(", self.hold_vram)                      # the slots are read, never ended

    def test_the_hold_paces_the_window_and_the_launch_serves_it(self):
        # the pump's staging loop sits a held slot's window out until the retry is due (a card with no room is
        # asked once per pace, not once per pump tick), and the launched window clears the hold (the wait is
        # served; a later shortfall holds anew)
        self.assertIn("if (hw.sits_out(hold_ms())) continue;", self.gen)
        self.assertIn("if (hw.waiting && sl.stop) {", self.gen)            # a client's stop ends the wait at once
        # a member held for memory never stops the others; only a busy card's does
        self.assertIn("if (a == strata::program::grow_wait::kCardBusy) ++card_busy;", self.gen)
        self.assertIn("group_skips(count, card_busy, can_rest)", self.gen)
        self.assertIn("grow_waits[(size_t) b] = {};", self.gen)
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
        self.assertIn("grow_waits[(size_t) b] = {};", self.slot_end)

    def test_the_serve_loop_paces_a_wait(self):
        # with a slot waiting for room and nothing in flight, the loop polls at a pace instead of spinning
        self.assertIn("grow_wait_active()", self.gen)
        self.assertIn("if (!pipe_inflight() && grow_wait_active())", self.gen)
        # ... but never beside an answer that runs: the sleep is for when every active slot waits
        self.assertIn("if (bs[i].active && !grow_waits[i].waiting) return false;", self.gen)


class TheDecisionHeader(unittest.TestCase):
    def test_the_header_carries_the_rule(self):
        hdr = HDR.read_text(encoding="utf-8")
        # Ken's binding rule, in the header's own words; the wait is the default for a memory short
        self.assertIn("a running answer is never ended while anything could still make room", hdr)
        self.assertIn("kStuckMs = 120000", hdr)
        self.assertIn("if (can_give || other_runs) { reset(); return false; }", hdr)


if __name__ == "__main__":
    unittest.main()