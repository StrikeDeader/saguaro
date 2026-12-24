#!/usr/bin/env python3
"""tools/test_delete_engine_refusals.py - PLAN-p3-delete-engine-refusals, no card and no engine build: the
engine's grow-or-wait path no longer refuses a memory shortfall.  CTX-1 (ref/SPEC-saguaro.md: a memory shortfall
is a wait or a pause, nothing else); p3-grow-path's step 1 is what landed here - generate.cpp's
slot_grow_or_end says "BWAIT <slot> memory" on the protocol lines once per wait and returns 2 (the caller holds
the slot and retries it at the next settle), so this job's replaced slice is that function's own shortfall tail:
the ram/vram classification and its "no RAM is left" / "no VRAM is left" / "slot budget has no room to grow"
refusal stderr are gone, the slot's memory shortfall never ends the answer here (no `ram`/`vram` finish word),
and the hold cites no env budget (MEM-8: the budget comes from the plan).  The plan's item 2 is kept in both
its forms (N2): the engine-lines host test - GrowTailFixtureTest extracts the tail's own statements (the
BWAIT guard the hold runs under, through the tail's return 2), compiles them with the host C++ compiler
against a stubbed protocol_printf and RUNS them (the pattern of serve/test_batch_admit_fallback.py; the run
says the slot WAITS and says no refusal) - and the source pin, SlotGrowOrEndTest's extraction over the
function's unique anchors, the wait present tail-specific (N1) and the refusals pinned absent.  The plan's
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
CTX1_TAG = "// p3-delete-engine-refusals (CTX-1)"
# (int-14k: the two hold sites say the line in their own form - the early site (ram_reclaim's hold) the
# literal memory form, the tail site grow-path's vision_hold form ("BWAIT %d %s", vision or memory).)
EARLY_BWAIT_LINE = 'strata::platform::protocol_printf("BWAIT %d memory\\n", b)'
TAIL_BWAIT_LINE = 'strata::platform::protocol_printf("BWAIT %d %s\\n", b, vision_hold ? "vision" : "memory");'
HOLD_LINE = '"saguaro batch: elastic slot %d waits at %lld tokens'


class SlotGrowOrEndTest(unittest.TestCase):
    """the grow-or-wait path's shortfall tail: a wait (BWAIT + return 2), never a refusal"""

    @classmethod
    def setUpClass(cls):
        cls.src = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        cls.region = engine_lines.between(cls.src, GROW_START, GROW_END)
        # N1 (REVIEW-RESULT): the tail the deletion wrote - from its own CTX-1 comment to the copy_from_slot
        # anchor - so the wait's checks below can be tail-specific, not region-wide.
        cls.tail = engine_lines.between(cls.src, CTX1_TAG, GROW_END)
        # N3 (REVIEW-RESULT): each of the function's two hold sites on its own slice, so the BWAIT check
        # below counts per site and a failure names the site that moved.  The early-return site's anchors
        # are unique in the file.  The tail site's slice starts at the foreign-pressure wait (the unique
        # line between the two sites) and runs to the tail's own return 2 - NOT backwards from the tag:
        # a backwards rindex would silently fall back to the early guard if the tail's guard were deleted,
        # and the grown slice would still carry one BWAIT line (the review's mutation (c) would pass).
        i = cls.src.index(CTX1_TAG)
        g = cls.src.index('if (fp_active.load(std::memory_order_relaxed) || fp_host_active.load(std::memory_order_relaxed))')
        k = cls.src.index("return 2;", i)
        cls.tail_site = cls.src[g:k + len("return 2;")]
        cls.early_site = engine_lines.between(cls.src, "if (q == 2) {", "if (q == 1) break;")

    # ---- the anchors: the extraction is only as good as their uniqueness ------------------------------------------------
    def test_the_anchors_are_unique(self):
        self.assertEqual(self.src.count(GROW_START), 1)
        self.assertEqual(self.src.count(GROW_END), 1)

    # ---- the wait is present (N1: tail-specific, not region-wide) ---------------------------------------------------------
    def test_the_shortfall_says_bwait_memory_on_the_protocol_lines(self):
        # N3 (REVIEW-RESULT): per-site counts, not one region-wide count - each of the function's two hold
        # sites (the q == 2 early return, step 1's nit 0f8b6d75a0, and the table-exhausted tail) says the
        # line exactly once, deleting either site fails its own named assertion, and a legitimate future
        # edit at one site no longer breaks the other site's check.
        self.assertEqual(self.early_site.count(EARLY_BWAIT_LINE), 1,
                         "the q == 2 early-return hold site lost its BWAIT memory line")
        self.assertEqual(self.tail_site.count(TAIL_BWAIT_LINE), 1,
                         "the table-exhausted tail's hold site lost its BWAIT memory line")

    def test_the_shortfall_holds_the_slot_with_return_2(self):
        # The tail's own slice (CTX-1 comment -> the copy_from_slot anchor) carries exactly one return 2:
        # delete the tail's hold and the count drops to 0, even if the hold line stays.
        self.assertEqual(self.tail.count("return 2;"), 1)

    def test_the_hold_line_says_waits_not_a_refusal(self):
        self.assertIn('"saguaro batch: elastic slot %d waits at %lld tokens', self.region)

    def test_the_deletion_is_tagged(self):
        self.assertEqual(self.src.count(CTX1_TAG), 1)   # (the tail's anchor: the extraction cannot drift)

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


# N2 (REVIEW-RESULT): the plan's item 2, its first form - an engine-lines host test (tools/engine_lines.py).
# The tail's own statements, extracted from generate.cpp (the BWAIT guard the hold runs under, through the
# tail's own return 2), compiled with the host C++ compiler against a stubbed protocol_printf and RUN: the
# fixture's inputs are the stubs, the statements are the engine's own - the pattern of
# serve/test_batch_admit_fallback.py's EngineSpeaksIt.  CPU only: the host compiler, never nvcc/hipcc.
FIXTURE = r'''
#include <cstdarg>
#include <cstdio>
struct BSlot { bool bwait_mem = false; long long p = 1234; };
namespace strata { namespace platform {
void protocol_printf(const char* fmt, ...) {   // (the protocol fd's writer, stood in for by stdout: the format and its args are the engine's own)
    va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap);
} } }
BSlot sl;                    // (the tail's statements name sl and b exactly as the engine's lambda does)
const int b = 3;
bool vision_hold = false;    // (int-14k: the tail's BWAIT names vision vs memory - grow-path's MEM-5 sharper wait; the fixture's hold is the memory one)
int run_tail() {
    STMTS
}
int main() {
    const int rc = run_tail();
    std::fprintf(stderr, "rc=%d bwait_mem=%d\n", rc, (int) sl.bwait_mem);
    return 0;
}
'''


class GrowTailFixtureTest(unittest.TestCase):
    """the tail's statements run on the host: a wait - the BWAIT protocol line, the neutral hold line on
    stderr, rc 2 with the wait marked - and no refusal anywhere in what the run says"""

    @classmethod
    def setUpClass(cls):
        cls.src = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        if CTX1_TAG not in cls.src:
            raise AssertionError("the CTX-1 tag is gone - the replaced slice's tail is not in the source")
        i = cls.src.index(CTX1_TAG)
        j = cls.src.rindex("if (!sl.bwait_mem) {", 0, i)   # the BWAIT guard the tail's hold runs under
        k = cls.src.index("return 2;", i)                  # the tail's own return 2
        cls.stmts = cls.src[j:k + len("return 2;")]
        if HOLD_LINE not in cls.stmts:
            raise AssertionError("the extracted tail lost the hold line - the anchors drifted")

    def fixture_run(self):
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        return engine_lines.run_fixture(FIXTURE.replace("STMTS", self.stmts))

    def test_the_run_is_a_wait_not_a_refusal(self):
        run = self.fixture_run()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("BWAIT 3 memory\n", run.stdout)   # (the protocol line: the engine's own format and args)
        self.assertIn("saguaro batch: elastic slot 3 waits at 1234 tokens\n", run.stderr)   # (the neutral hold line)
        self.assertIn("rc=2 bwait_mem=1", run.stderr)   # (the hold: return 2, the wait marked once)

    def test_the_run_carries_no_refusal_word(self):
        run = self.fixture_run()
        for bad in ("no RAM is left", "no VRAM is left", "the slot budget has no room",
                    "SAGUARO_ELASTIC_SLOTS_MIB"):
            self.assertNotIn(bad, run.stdout + run.stderr)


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
