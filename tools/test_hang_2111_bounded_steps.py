"""tools/test_hang_2111_bounded_steps.py - hang-2111 follow-up 2: the host K/V pin/release is bounded per call.

The production stop (mangonel 12-19 21:10:43-21:11:45, v1.3.12): the 258K conversation's re-pin registered
~2.5 GiB of host K/V in ONE call (host_prefix_reregister_locked) and stopped the card for 42 s - the watchdog
fired 2 s before the grow finished.  The fix bounds how much RAM ONE qsa_host_grow / qsa_host_trim call pins or
gives back (SAGUARO_KV_HOST_PIN_STEP_MIB, default 256 MiB); the remainder is the next refit's, so the scheduler's
own machinery (the read's per-chunk fit, the slot fit's coverage check) interleaves the steps with decode - no new
thread.  The arithmetic lives in engines/qfn/include/saguaro_qfn/core/kv_host_growth.hpp
(kv_host_bounded_grow_pages / kv_host_bounded_trim_pages, unit-tested by kv_host_growth_test) and the wiring in
engines/qfn/src/core/layer.cpp, pinned here from the source:

  * host_pin_step_pages reads SAGUARO_KV_HOST_PIN_STEP_MIB (default 256, 0 = unbounded) in the pool's logical pages;
  * qsa_host_grow bounds the prefix target and caps the pieces ask, and uses the capped ask throughout;
  * qsa_host_trim bounds the prefix keep and caps the pieces give-back;
  * ram-after-long-chat-142: the trim's bounded steps repeat until the ask is covered (grow-524k's rule for
    the grow) - a park's trim used to give back one step and leave the rest to a next trim that never comes
    for a parked slot, so a finished long chat's K/V stayed pinned (docs/research/RAM-AFTER-LONG-CHAT.md);
  * the arena's off-step pre-registration (qsa_host_arena_ensure) stays UNBOUNDED - it registers the full
    watermark ahead of need (over-registering is its job, and it makes the bounded grow fast via is_backed).

    python -m unittest tools.test_hang_2111_bounded_steps -v
"""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
LAYER = ROOT / "engines" / "qfn" / "src" / "core" / "layer.cpp"
HEADER = ROOT / "engines" / "qfn" / "include" / "saguaro_qfn" / "core" / "kv_host_growth.hpp"


def _body(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i + len(start))
    return text[i:j]


class TheHeaderCarriesTheBoundedArithmetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = HEADER.read_text(encoding="utf-8")

    def test_bounded_grow_caps_and_progresses(self):
        body = _body(self.text, "inline int64_t kv_host_bounded_grow_pages(",
                     "/// hang-2111 follow-up 2: a trim that gives back")
        # the decision is kv_host_grow_pages's ...
        self.assertIn("kv_host_grow_pages(backed_pages, need_pages, max_pages, u)", body)
        # ... unbounded (step <= 0) is that answer byte for byte ...
        self.assertIn("step_pages <= 0", body)
        # ... the cap is at most step_pages NEW pages ...
        self.assertIn("backed_pages + step_pages", body)
        # ... and a call always makes a whole step's progress (never pins nothing)
        self.assertIn("backed_pages + u", body)

    def test_bounded_trim_caps_and_progresses(self):
        body = _body(self.text, "inline int64_t kv_host_bounded_trim_pages(",
                     "/// Bytes one array's registered prefix")
        self.assertIn("kv_host_trim_pages(backed_pages, need_pages, min_pages, u)", body)
        self.assertIn("step_pages <= 0", body)
        # a step's worth even when the step is under the growth unit (progress), in whole steps
        self.assertIn("std::max(step_pages, u)", body)
        self.assertIn("give / u * u", body)


class HostPinStepPagesReadsTheEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layer = LAYER.read_text(encoding="utf-8")
        cls.fn = _body(cls.layer, "int64_t host_pin_step_pages(",
                       "// A state's host copy as addresses only")

    def test_reads_the_env_with_a_256_default_and_zero_unbounded(self):
        self.assertIn("SAGUARO_KV_HOST_PIN_STEP_MIB", self.fn)
        self.assertIn("return (int64_t) 256;", self.fn)
        self.assertIn("if (mib <= 0) return 0;", self.fn)

    def test_the_cap_is_in_logical_pages(self):
        # the step's bytes over the arrays' bytes-per-page summed, so it means the same RAM whatever the layout
        self.assertIn("per_page += b", self.fn)
        self.assertIn("((uint64_t) mib << 20) / per_page", self.fn)


class TheGrowIsBounded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layer = LAYER.read_text(encoding="utf-8")
        cls.grow = _body(cls.layer, "bool qsa_host_grow(", "uint64_t qsa_host_trim(")

    def test_prefix_target_is_bounded(self):
        self.assertIn("kv_host_bounded_grow_pages(p.backed, std::min(pages, p.pages), p.pages, p.unit,", self.grow)
        self.assertIn("host_pin_step_pages(p)", self.grow)

    def test_pieces_ask_is_capped_and_used_throughout(self):
        # the capped ask: at most a bounded step of NEW pieces past what is backed now
        self.assertIn("const int64_t pin_pages = step_pages > 0", self.grow)
        self.assertIn("pieces_backed_cells(p) / p.page_size + step_pages", self.grow)
        # the room check, the pin loop, the log line and the give-way's need all use the capped ask
        self.assertIn("host_pieces(p, i, pin_pages)", self.grow)
        self.assertIn("std::min(pin_pages, p.pages) * p.page_size", self.grow)
        # no raw-ask use is left in the grow (the prefix path's std::min(pages, p.pages) is the bounded call's arg)
        self.assertNotIn("host_pieces(p, i, pages)", self.grow)


class TheGrowCovers(unittest.TestCase):
    # grow-524k (v1.4.0-beta.15, mortar's grow-ctx): a true qsa_host_grow means backed for `cells` - the fits
    # lay the read's loan out from it - so the bounded steps repeat until the ask is covered
    def test_grow_repeats_its_bounded_steps_until_covered(self):
        layer = LAYER.read_text(encoding="utf-8")
        wrapper = _body(layer, "bool qsa_host_grow(", "static bool qsa_host_grow_step(const QsaState& st, int64_t cells) {")
        self.assertIn("if (!qsa_host_grow_step(st, cells)) return false;", wrapper)
        self.assertIn("kv_host_grow_covers(now, need_pages, max_pages)", wrapper)
        self.assertIn("qsa_host_backed_cells(st)", wrapper)


class TheTrimIsBounded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layer = LAYER.read_text(encoding="utf-8")
        cls.trim = _body(cls.layer, "uint64_t qsa_host_trim(", "uint64_t qsa_host_backed_bytes(")

    def test_prefix_keep_is_bounded(self):
        self.assertIn("kv_host_bounded_trim_pages(p.backed, std::min(pages, p.pages), p.unit, p.unit,", self.trim)
        self.assertIn("host_pin_step_pages(p)", self.trim)

    def test_pieces_giveback_is_capped_and_used(self):
        # at most a bounded step given back - a whole step's worth even under the growth unit (progress)
        self.assertIn("const int64_t pin_pages = step_pages > 0", self.trim)
        self.assertIn("pieces_backed_cells(p) / p.page_size - std::max(step_pages, p.unit)", self.trim)
        self.assertIn("host_unpin_locked(p, pin_pages)", self.trim)
        self.assertIn("host_pieces(p, i, pin_pages)", self.trim)


class TheTrimCovers(unittest.TestCase):
    # ram-after-long-chat-142 (amd-host-trim-fix): a park's trim used to give back ONE bounded step and leave the
    # rest to "the next trim" that never comes for a parked slot (elastic_idle skips it once the ring is at the
    # keep and skips host-only slots; every park path fits a state once) - a finished long chat's K/V stayed
    # pinned and resident (mortar's RX 9070 XT soak: the ledger's K/V fell 3.18 GiB, RssAnon did not fall;
    # docs/research/RAM-AFTER-LONG-CHAT.md).  The bounded steps now repeat until the ask is covered - the
    # grow-524k rule for the grow - with the pool lock and the card's quiet dropping between the steps
    # (hang-2111's inter-step yield), and each finished step beats the watchdog.
    def test_trim_repeats_its_bounded_steps_until_covered(self):
        layer = LAYER.read_text(encoding="utf-8")
        trim = _body(layer, "uint64_t qsa_host_trim(", "uint64_t qsa_host_backed_bytes(")
        # the full ask's keep (the unbounded answer at entry) is read, and the loop stops at it ...
        self.assertIn("kv_host_trim_pages(p.backed", trim)
        # ... the steps repeat (each round re-enters the card's quiet and the pool lock, so decode runs between) ...
        self.assertIn("for (;;)", trim)
        # ... and the bounded arithmetic is still called exactly once per step, with the env's step size
        self.assertEqual(layer.count("kv_host_bounded_trim_pages(p.backed"), 1)

    def test_the_bytes_given_are_summed_step_by_step(self):
        # (the lock drops between two steps: another pool's growth there must not count against this trim)
        layer = LAYER.read_text(encoding="utf-8")
        trim = _body(layer, "uint64_t qsa_host_trim(", "uint64_t qsa_host_backed_bytes(")
        self.assertIn("gave += before - g_kv_host_bytes.load();", trim)
        self.assertLess(trim.index("lock_guard"), trim.index("const uint64_t before = g_kv_host_bytes.load();"))

    def test_trim_step_says_rssanon_under_the_debug_switch(self):
        # the card check's deciding line: RssAnon before and after each trim step, behind SAGUARO_DEBUG_VA
        layer = LAYER.read_text(encoding="utf-8")
        trim = _body(layer, "uint64_t qsa_host_trim(", "uint64_t qsa_host_backed_bytes(")
        self.assertIn("va_debug_on()", trim)
        self.assertIn("anon_resident_bytes()", trim)
        self.assertIn("RssAnon", trim)


class TheArenaPreRegistrationStaysAhead(unittest.TestCase):
    def test_only_the_grow_and_trim_call_the_bounded_arithmetic(self):
        # qsa_host_arena_ensure pre-registers the FULL next-step watermark (kv_host_grow_pages, unbounded):
        # over-registering ahead of need is its job, and it is what makes the bounded grow fast (is_backed).
        # So the bounded grow is CALLED exactly once in layer.cpp - the grow's prefix path - and the bounded trim
        # exactly once - the trim's prefix path; the arena's ensure stays on the unbounded arithmetic.  (The call
        # pattern carries the `(p.backed` argument, so the host_pin_step_pages comment's mention of the names
        # does not count.)
        layer = LAYER.read_text(encoding="utf-8")
        self.assertEqual(layer.count("kv_host_bounded_grow_pages(p.backed"), 1)
        self.assertEqual(layer.count("kv_host_bounded_trim_pages(p.backed"), 1)


if __name__ == "__main__":
    unittest.main()