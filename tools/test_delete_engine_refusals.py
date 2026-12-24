#!/usr/bin/env python3
"""tools/test_delete_engine_refusals.py - PLAN-p3-delete-engine-refusals, no card and no engine build: the
engine's grow-or-wait path no longer refuses a memory shortfall.  CTX-1 (ref/SPEC-saguaro.md: a memory shortfall
is a wait or a pause, nothing else).  generate.cpp's slot_grow_or_end holds through mem_hold (BWAIT once per wait, a
retry and a watchdog beat every 500 ms), which HoldFixtureTest extracts, compiles and runs; SlotGrowOrEndTest pins the
refusals' absence.  The plan's
remaining deletions - give_floor (the staging ring's size), the SAGUARO_ELASTIC_SLOTS_MIB reads,
slot_admit_fit's refusal, the finish words' remaining callers - wait on p3-grow-path step 2's Broker and on
p3-delete-solo-session / p3-delete-qe-refusals; see REPORT-p3-delete-engine-refusals.md and FIX-REPORT.md.

    python3 tools/test_delete_engine_refusals.py    (or: python -m unittest tools.test_delete_engine_refusals -v;
    stdlib only)"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from tools import engine_lines  # noqa: E402

GENERATE_CPP = ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp"

GROW_START = "auto slot_grow_or_end = [&]"
# (int-14k: p3-delete-solo-session removed the copy_to_slot lambda this pin ended at; the lambda that
# follows slot_grow_or_end in generate.cpp is copy_from_slot now.)
GROW_END = "auto copy_from_slot = [&]"
HOLD_START = "auto mem_hold = [&]"   # (q1-host-grow-fix2: every memory hold is this one lambda)


class SlotGrowOrEndTest(unittest.TestCase):
    """the grow-or-wait path's shortfall tail: a wait (BWAIT + return 2), never a refusal"""

    @classmethod
    def setUpClass(cls):
        cls.src = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        cls.region = engine_lines.between(cls.src, GROW_START, GROW_END)

    # ---- the anchors: the extraction is only as good as their uniqueness ------------------------------------------------
    def test_the_anchors_are_unique(self):
        self.assertEqual(self.src.count(GROW_START), 1)
        self.assertEqual(self.src.count(GROW_END), 1)

    # ---- the wait is present ---------------------------------------------------------------------------------------------
    def test_every_shortfall_exit_is_the_hold(self):
        self.assertEqual(self.region.count("return strata::program::grow_wait::kHeld;"), 2)
        self.assertEqual(self.region.count("mem_hold("), 2)

    # ---- the refusals are gone -------------------------------------------------------------------------------------------
    def test_no_ram_refusal_word(self):
        self.assertNotIn("no RAM is left", self.region)

    def test_no_vram_refusal_word(self):
        self.assertNotIn("no VRAM is left", self.region)

    def test_no_slot_budget_refusal_word(self):
        self.assertNotIn("the slot budget has no room to grow", self.region)

    def test_the_hold_cites_no_env_budget(self):
        self.assertNotIn("SAGUARO_ELASTIC_SLOTS_MIB", self.region)

    def test_no_ram_or_vram_finish_word(self):
        self.assertNotIn('slot_end(b, "ram"', self.region)
        self.assertNotIn('slot_end(b, "vram"', self.region)


# The hold itself, extracted from generate.cpp, compiled with the host C++ compiler against stubs and RUN.
FIXTURE = r'''
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
#include "saguaro_qfn/program/grow_wait.hpp"
struct BSlot { bool bwait_mem = false; long long p = 1234; };
namespace strata { namespace platform {
void protocol_printf(const char* fmt, ...) { va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap); }
}
namespace core { int beats = 0; void progress_beat() { ++beats; } } }
int main() {
    std::vector<BSlot> bs(4);
    std::vector<strata::program::grow_wait::Hold> grow_waits(4);
    int64_t now = 0;
    auto hold_ms = [&] { return now; };
    bool busy = false;
    std::function<bool()> holds_beat = [&] { return !busy; };
    HOLD
    for (; now <= 60000; now += 500) mem_hold(3, true, "memory", "no RAM for its context to grow");
    busy = true;
    mem_hold(3, true, "memory", "x");
    std::fprintf(stderr, "beats=%d waiting=%d\n", strata::core::beats, (int) grow_waits[3].waiting);
    return 0;
}
'''


class HoldFixtureTest(unittest.TestCase):
    """60 s of a held slot: one BWAIT, a line every 30 s, a beat per retry, and no refusal in what it says"""

    def test_the_run_is_a_wait_not_a_refusal(self):
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        src = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        hold = engine_lines.between(src, HOLD_START, "\n        };")
        run = engine_lines.run_fixture(FIXTURE.replace("HOLD\n", hold + "\n", 1),
                                       includes=("engines/qfn/include",))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, "BWAIT 3 memory\n")
        self.assertEqual(run.stderr.count("slot 3 waits at 1234 tokens"), 1, run.stderr)
        self.assertEqual(run.stderr.count("slot 3 still waits at 1234 tokens"), 2, run.stderr)
        self.assertIn("beats=121 waiting=1", run.stderr)   # (the last retry, beside a window in flight, gives none)
        self.assertNotIn("is left", run.stderr)


# --- p3-delete-engine-refusals-2: the rows this second job deleted (int-14l: beside the first job's pins)
GENERATE = ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp"


def generate_src() -> str:
    return GENERATE.read_text(encoding="utf-8", errors="replace")


class Row1SlotBudgetNoLongerAnEnvRead(unittest.TestCase):
    """Row 1: the slot table's per-card budget is no longer read from SAGUARO_ELASTIC_SLOTS_MIB.  The reads at the
    two load-time sizing sites are gone (the budget is the compiled per-card default the plan's figure replaces);
    a re-added env read of the deleted name fails this."""

    def test_the_engine_no_longer_reads_the_deleted_env(self):
        src = generate_src()
        self.assertNotIn('elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB"', src,
                         "row 1: the slot budget is read from SAGUARO_ELASTIC_SLOTS_MIB again - the deleted env read "
                         "is back (PLAN-p3-delete-engine-refusals-2 row 1; MEM-8: the budget comes from the plan)")

    def test_the_deleted_name_is_gone_from_the_engine(self):
        # Rows 1/3/4 removed every SAGUARO_ELASTIC_SLOTS_MIB reference from the engine: the two budget reads, the
        # slot-budget refusal and its classifier, and the slot_grow_or_end wait detail.  The bare name is gone, so
        # this is the strongest form of the pin - and lint-safe (tools/check_env_ban.py matches read shapes such as
        # a getenv call, not a bare name, so asserting the name's absence here does not itself read as one).
        src = generate_src()
        self.assertNotIn("SAGUARO_ELASTIC_SLOTS_MIB", src,
                         "row 1: the deleted SAGUARO_ELASTIC_SLOTS_MIB name is back in the engine")


class Row2StagingRingStaysSized(unittest.TestCase):
    """Row 2: give_floor IS the staging ring (MEM-8's floor) - the caller's sizing the routine give seat passes to
    ExpertVramEvictable, which evict_experts.hpp requires ("never a compiled constant").  grow-path's Broker added a
    SECOND seat at the working minimum 0 alongside it and kept the routine seat's ring (generate.cpp: "the routine
    seat keeps give_floor exactly as it was").  So row 2 deletes nothing: the ring is already sized.  This pin guards
    the invariant - deleting give_floor would leave the routine seat's ring unsized (ref/REVIEW-RESULT.md F1)."""

    def test_the_routine_seat_still_sizes_its_staging_ring(self):
        src = generate_src()
        self.assertIn("const int64_t give_floor = 128;", src,
                      "row 2: give_floor (the staging ring's floor) is gone - the routine give seat's ring is unsized "
                      "(MEM-8; ref/REVIEW-RESULT.md F1: deleting it leaves the ring unsized)")
        self.assertIn("gvev[k] = make_vram_evictable(k, give_floor);", src,
                      "row 2: the routine seat no longer passes give_floor as its staging ring")
        self.assertIn("grow_gvev[k] = make_vram_evictable(k, 0);", src,
                      "row 2: the Broker's rank-7 seat (working minimum 0) is gone")


class Row3GiveTailGone(unittest.TestCase):
    """Row 3: give_tail - the diagnostic tail appended to slot_admit_fit's budget refusal - is gone.  It had exactly
    one use (inside that refusal); row 4 removed the refusal, so the tail is dead and deleted."""

    def test_the_dead_give_tail_is_gone(self):
        src = generate_src()
        self.assertNotIn("give_tail", src,
                         "row 3: give_tail is back - its only use was slot_admit_fit's budget refusal, which row 4 "
                         "deleted (PLAN-p3-delete-engine-refusals-2 row 3)")


class Row4MemoryRefusalGone(unittest.TestCase):
    """Row 4: slot_admit_fit's memory refusal strings and the admission classifiers that turned them into a BADM
    ram/solo marker are gone.  A memory shortfall is a wait (the Broker's BWAIT) and the slot is marked solo - the
    request is continued in the main context, never failed for memory (CTX-1).  The neutral line names the state;
    the device's own words still carry no marker.  (The solo-session ERR paths and the expert-cache stderr are NOT
    touched here - they are p3-delete-solo-session's and p3-delete-qe-refusals's, ref/REVIEW-RESULT.md F1.)"""

    def test_the_ram_classifier_and_budget_refusal_are_gone(self):
        src = generate_src()
        self.assertNotIn("adm_ram", src,
                         "row 4: the ram classifier is back - a memory shortfall is a wait marked solo, never a "
                         "ram/solo refusal split (PLAN-p3-delete-engine-refusals-2 row 4; CTX-1)")
        self.assertNotIn("the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room", src,
                         "row 4: slot_admit_fit's slot-budget refusal is back")
        self.assertNotIn('adm_ram ? " ram" : adm_solo', src,
                         "row 4: the BADM line classifies on adm_ram again")

    def test_the_neutral_line_and_solo_marker_are_in(self):
        src = generate_src()
        self.assertIn('e = "elastic slots: the slot is not backed for this conversation";', src,
                      "row 4: the neutral admission line is gone")
        # (int-14l: the BADM admission and its solo marker are deleted - PLAN-takeover-dead-code /
        #  p3-delete-solo-session: every request runs in a slot - so the marker's pins became its absence)
        self.assertNotIn('protocol_printf("BADM ', src, "row 4: a BADM admission line is back")



if __name__ == "__main__":
    unittest.main(verbosity=2)
