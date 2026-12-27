#!/usr/bin/env python3
"""tools/test_pr19_vram_gate.py - pr19-review N1 (ref/NITS-141.md:1381, the G3 load-path list): a host-side
pin of the step-4 VRAM gate - PR #19's packed second copies (hc_p40 / qkv_packed) are given back, and the
expert cache re-sized, when keeping them would leave the cache below every expert.  The gate is generate.cpp's
only code change from the port (the pr19 merge 0fb6233ea1: the main cache's gate and the layer split's
per-card gate), and the review found it exercised by no CPU test - its decision verified only by the card
check - while "the logic reads correct" and asked for "a host-side pin of the gate's condition (as the house
pins other load-time decisions)" to put it under CI.  This is that pin, in the house's two forms
(tools/test_delete_engine_refusals.py's): the source pin (each gate's guard, shrink check, release, re-size
and its one stderr line, extracted by anchor so the checks name the site that moved) and the engine-lines
host test (the gate's own statements, extracted from generate.cpp, compiled with the host C++ compiler
against stubbed inputs and RUN: the release runs and the cache re-sizes when the copies would shrink it
below the cap, the copies stay when the cache still reaches the cap, and the guard keeps them untouched
when nothing packed by default is there).  CPU only: the host compiler, never nvcc/hipcc, no card.

The log lines carry the settings-1311 names (hc_p40 / qkv_packed, the TOML settings that replaced
SAGUARO_HC_P40 / SAGUARO_QKV_PACKED), so the pins read the tree's current text, not the merge's.

N2 (the same row) gets NO pin here, on purpose: the claim it would pin - kernel_exact's products bitwise
the GGUF-layout kernels' - is gated on the card by the tree's own words (q8il.hpp: "whether both fuse
identically is the compiler's choice and the CPU pin cannot see the card question.  The bitwise claim is
gated on the card - mmvq_il_parity's Q8_0 cases and the engine's identity gate - not here"; the review
itself: "the card check is the definitive gate").  kernel_exact contracts with __fmaf_rn explicitly while
the GGUF-layout kernels' fusion is nvcc's -fmad choice, so a CPU emulation would have to pick a fusion
convention the card does not guarantee - a pin that could pass while the card's bits differ, or fail while
they match.  The owed card checks are listed in REPORT-nits-g3-141.md (mmvq_il_parity's Q8_0 cases and a
pack_exact-key parity run on the P40, where the engine's identity gate measures the products at load).

    python3 tools/test_pr19_vram_gate.py    (or: python -m unittest tools.test_pr19_vram_gate -v;
    stdlib only)"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from tools import engine_lines  # noqa: E402

LOAD_CPP = ROOT / "models" / "qfn" / "qfn_engine.cpp"   # the gate went there with main()'s load half

MAIN_GUARD = "if (native_dense.second_copy_default() && native_dense.second_copy_bytes() > 0) {"
SPLIT_GUARD = "if (st.dense.second_copy_default() && st.dense.second_copy_bytes() > 0 &&"
FORCED_HINT = 'hc_p40 = \\"on\\" / qkv_packed = \\"on\\"'


def gate_block(src: str, guard: str) -> str:
    """The gate's own if-block: from `guard` through its matching closing brace.  Strings, char literals and
    comments are skipped, so a brace inside any of them cannot end the block early."""
    i = src.index(guard)
    depth = 0
    j = i
    in_str = in_char = in_line = in_block = False
    while j < len(src):
        c = src[j]
        nxt = src[j + 1] if j + 1 < len(src) else ""
        if in_line:
            if c == "\n":
                in_line = False
        elif in_block:
            if c == "*" and nxt == "/":
                in_block = False
                j += 1
        elif in_str:
            if c == "\\":
                j += 1
            elif c == '"':
                in_str = False
        elif in_char:
            if c == "\\":
                j += 1
            elif c == "'":
                in_char = False
        else:
            if c == "/" and nxt == "/":
                in_line = True
                j += 1
            elif c == "/" and nxt == "*":
                in_block = True
                j += 1
            elif c == '"':
                in_str = True
            elif c == "'":
                in_char = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return src[i:j + 1]
        j += 1
    raise AssertionError("the gate's closing brace was not found")


class MainGateSourceTest(unittest.TestCase):
    """the main cache's gate: the copies given back and the cache re-sized only when they would leave it
    below every expert, the line naming the settings that force them on"""

    @classmethod
    def setUpClass(cls):
        cls.src = LOAD_CPP.read_text(encoding="utf-8", errors="replace")
        assert cls.src.count(MAIN_GUARD) == 1, "the main gate's guard is not unique"
        cls.gate = gate_block(cls.src, MAIN_GUARD)

    def test_the_guard_is_the_default_packing_with_copies(self):
        self.assertIn("second_copy_default() && native_dense.second_copy_bytes() > 0", self.gate)

    def test_the_cap_is_the_unbounded_one(self):
        # (the cap the cache would reach with every expert: the copies' shrinking shows as `slots` below it)
        self.assertIn("cap_auto_cache_slots(std::numeric_limits<int64_t>::max()", self.gate)

    def test_the_shrink_check_is_slots_below_cap(self):
        self.assertEqual(self.gate.count("if (slots < cap) {"), 1)

    def test_the_release_runs_and_the_cache_is_resized(self):
        self.assertEqual(self.gate.count("native_dense.release_second_copies();"), 1)
        self.assertEqual(self.gate.count("slots = ((int64_t) free_b - reserve) / blob;"), 1)
        self.assertEqual(self.gate.count("cudaMemGetInfo(&free_b2, &total_b2)"), 1)

    def test_the_line_names_the_copies_and_the_forcing_settings(self):
        self.assertIn('"saguaro generate: hc_p40 / qkv_packed off by default: their %llu MiB "', self.gate)
        self.assertIn("would leave the expert cache below every expert", self.gate)
        self.assertIn(FORCED_HINT + " forces them on", self.gate)


class SplitGateSourceTest(unittest.TestCase):
    """the layer split's per-card gate: the same decision with the profile's pairs as the cap - `sized` below
    the profile means the copies shrank this card's cache"""

    @classmethod
    def setUpClass(cls):
        cls.src = LOAD_CPP.read_text(encoding="utf-8", errors="replace")
        assert cls.src.count(SPLIT_GUARD) == 1, "the layer split gate's guard is not unique"
        cls.gate = gate_block(cls.src, SPLIT_GUARD)

    def test_the_guard_carries_the_profile_check_inline(self):
        self.assertIn("(int64_t) sized.size() < (int64_t) st.profile.size()", self.gate)

    def test_the_release_runs_and_the_cache_is_refilled(self):
        self.assertEqual(self.gate.count("st.dense.release_second_copies();"), 1)
        self.assertEqual(self.gate.count("fill_sized(room + (int64_t) freed);"), 1)

    def test_the_line_names_the_card_and_the_forcing_settings(self):
        self.assertIn('"saguaro generate: layer split, CUDA%d: hc_p40 / qkv_packed off by "', self.gate)
        self.assertIn("would leave this card's expert cache ", self.gate)
        self.assertIn("below every profiled pair (%zu of %zu slots)", self.gate)
        self.assertIn(FORCED_HINT, self.gate)
        self.assertIn("forces them on", self.gate)


# The main gate's own statements (extracted above) against stubbed inputs - the locals main() reads
# (free_b, slots, native_dense, profile, g, reserve, blob) and the two calls it makes (cap_auto_cache_slots,
# cudaMemGetInfo).  The cap stub caps at 1000 slots: the real cap_auto_cache_slots caps by (layer, expert)
# pairs, and the gate's decision only needs a cap the cases sit on either side of.  The three cases are the
# decision's three answers: below the cap -> give the copies back and re-size; at or above it -> keep them;
# nothing packed by default -> the guard keeps them untouched.
MAIN_FIXTURE = r'''
#include <cstdio>
#include <cstdint>
#include <limits>

enum { cudaSuccess = 0 };
static size_t g_free2 = 0;
static int cudaMemGetInfo(size_t* f, size_t* t) { *f = g_free2; *t = g_free2 + (size_t) 7; return cudaSuccess; }

struct FakeDense {
    bool def = false;
    uint64_t bytes = 0;
    int releases = 0;
    bool second_copy_default() const { return def; }
    uint64_t second_copy_bytes() const { return bytes; }
    void release_second_copies() { ++releases; def = false; bytes = 0; }   // (the real one clears both flags and the bytes)
};
static FakeDense native_dense;
struct FakeG { int64_t n_layers = 48; int64_t n_expert = 512; };
static FakeG g;
struct FakeProfile { size_t size() const { return 8; } };
static FakeProfile profile;
namespace strata { namespace core {
inline int64_t cap_auto_cache_slots(int64_t slots, size_t pairs, int64_t n_layers, int64_t n_expert) {
    (void) pairs; (void) n_layers; (void) n_expert;
    return slots < 1000 ? slots : 1000;
}
} }
static const int64_t reserve = (int64_t) 1 << 20;
static const int64_t blob = (int64_t) 1 << 20;
static size_t free_b = 0;
static int64_t slots = 0;

static void case_release() {
    native_dense = FakeDense();
    native_dense.def = true;
    native_dense.bytes = (uint64_t) 64 << 20;
    g_free2 = (size_t) 512 << 20;
    free_b = (size_t) 500 << 20;
    slots = 500;   // (below the 1000-slot cap: the copies shrank the cache under every expert)
    std::fprintf(stderr, "CASE-A\n");
    STMTS
    std::fprintf(stderr, "AFTER releases=%d slots=%lld free_mb=%lld\n",
                 native_dense.releases, (long long) slots, (long long) (free_b >> 20));
}

static void case_keep() {
    native_dense = FakeDense();
    native_dense.def = true;
    native_dense.bytes = (uint64_t) 64 << 20;
    g_free2 = (size_t) 512 << 20;
    free_b = (size_t) 500 << 20;
    slots = 1200;   // (the cache still reaches the cap with the copies: they stay)
    std::fprintf(stderr, "CASE-B\n");
    STMTS
    std::fprintf(stderr, "AFTER releases=%d slots=%lld\n", native_dense.releases, (long long) slots);
}

static void case_guard() {
    native_dense = FakeDense();   // (nothing packed by default: the guard keeps the loaded copies untouched)
    free_b = (size_t) 10 << 20;
    slots = 5;
    std::fprintf(stderr, "CASE-C\n");
    STMTS
    std::fprintf(stderr, "AFTER releases=%d slots=%lld\n", native_dense.releases, (long long) slots);
}

int main() {
    case_release();
    case_keep();
    case_guard();
    return 0;
}
'''


class MainGateFixtureTest(unittest.TestCase):
    """the gate's statements run on the host: below the cap the copies are released and the cache re-sized
    from the freed bytes; at or above it they stay; the guard leaves an unpacked-by-default load alone"""

    @classmethod
    def setUpClass(cls):
        cls.src = LOAD_CPP.read_text(encoding="utf-8", errors="replace")
        cls.stmts = gate_block(cls.src, MAIN_GUARD)
        if "release_second_copies" not in cls.stmts:
            raise AssertionError("the extracted gate lost the release - the anchors drifted")

    def fixture_run(self):
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        return engine_lines.run_fixture(MAIN_FIXTURE.replace("STMTS", self.stmts))

    def test_below_the_cap_the_copies_go_and_the_cache_resizes(self):
        run = self.fixture_run()
        self.assertEqual(run.returncode, 0, run.stderr)
        a = run.stderr.index("CASE-A")
        b = run.stderr.index("AFTER", a)
        seg = run.stderr[a:b]
        self.assertIn("off by default", seg, "the release ran without its line")
        self.assertIn("releases=1", run.stderr[b:], "the copies were not released")
        # (512 MiB free at the re-read: (512 - 1) / 1 = 511 slots, under the 1000 cap the stub answers)
        self.assertIn("slots=511", run.stderr[b:], "the cache was not re-sized from the freed bytes")
        self.assertIn("free_mb=512", run.stderr[b:], "free_b was not re-read")

    def test_at_or_above_the_cap_the_copies_stay(self):
        run = self.fixture_run()
        self.assertEqual(run.returncode, 0, run.stderr)
        a = run.stderr.index("CASE-B")
        b = run.stderr.index("AFTER", a)
        self.assertNotIn("off by default", run.stderr[a:b], "the gate fired with the cache at its cap")
        after = run.stderr[b:run.stderr.index("CASE-C", b)]
        self.assertIn("releases=0", after)
        self.assertIn("slots=1200", after, "the cache was re-sized although the copies stayed")

    def test_the_guard_leaves_an_unpacked_load_alone(self):
        run = self.fixture_run()
        self.assertEqual(run.returncode, 0, run.stderr)
        a = run.stderr.index("CASE-C")
        self.assertNotIn("off by default", run.stderr[a:], "the gate fired with nothing packed by default")
        self.assertIn("releases=0", run.stderr[a:])
        self.assertIn("slots=5", run.stderr[a:])


# The layer split's gate against stubbed inputs: st.dense, st.profile, st.dev, sized, room and the
# fill_sized call (the engine's lambda, stood in for by a recorder - the pin is that the re-fill runs with
# the freed bytes added back to `room`, the lambda's own filling being pre-existing engine behaviour).
SPLIT_FIXTURE = r'''
#include <cstdio>
#include <cstdint>
#include <vector>

struct FakeDense {
    bool def = false;
    uint64_t bytes = 0;
    int releases = 0;
    bool second_copy_default() const { return def; }
    uint64_t second_copy_bytes() const { return bytes; }
    void release_second_copies() { ++releases; def = false; bytes = 0; }
};
struct FakeProfile { size_t size() const { return 8; } };
struct FakeST {
    FakeDense dense;
    FakeProfile profile;
    int dev = 2;
};
static FakeST st;
static std::vector<int64_t> sized;
static int64_t room = 0;
static std::vector<int64_t> fill_calls;
static void fill_sized(int64_t r) { fill_calls.push_back(r); }

static void case_release() {
    st.dense = FakeDense();
    st.dense.def = true;
    st.dense.bytes = (uint64_t) 64 << 20;
    sized.assign(4, 1);   // (four of the profile's eight pairs: the copies shrank this card's cache)
    room = 100;
    fill_calls.clear();
    std::fprintf(stderr, "CASE-A\n");
    STMTS
    std::fprintf(stderr, "AFTER releases=%d fills=%zu first=%lld\n", st.dense.releases, fill_calls.size(),
                 fill_calls.empty() ? -1LL : (long long) fill_calls[0]);
}

static void case_keep() {
    st.dense = FakeDense();
    st.dense.def = true;
    st.dense.bytes = (uint64_t) 64 << 20;
    sized.assign(8, 1);   // (the cache still reaches every profiled pair with the copies: they stay)
    room = 100;
    fill_calls.clear();
    std::fprintf(stderr, "CASE-B\n");
    STMTS
    std::fprintf(stderr, "AFTER releases=%d fills=%zu\n", st.dense.releases, fill_calls.size());
}

static void case_guard() {
    st.dense = FakeDense();   // (nothing packed by default)
    sized.assign(4, 1);
    room = 100;
    fill_calls.clear();
    std::fprintf(stderr, "CASE-C\n");
    STMTS
    std::fprintf(stderr, "AFTER releases=%d fills=%zu\n", st.dense.releases, fill_calls.size());
}

int main() {
    case_release();
    case_keep();
    case_guard();
    return 0;
}
'''


class SplitGateFixtureTest(unittest.TestCase):
    """the layer split's gate runs on the host: below the profile's pairs the copies are released and the
    cache re-filled with the freed bytes added to `room`; at the profile they stay; the guard leaves an
    unpacked-by-default load alone"""

    @classmethod
    def setUpClass(cls):
        cls.src = LOAD_CPP.read_text(encoding="utf-8", errors="replace")
        cls.stmts = gate_block(cls.src, SPLIT_GUARD)
        if "release_second_copies" not in cls.stmts:
            raise AssertionError("the extracted gate lost the release - the anchors drifted")

    def fixture_run(self):
        if engine_lines.compiler() is None:
            self.skipTest("a host C++ compiler is needed")
        return engine_lines.run_fixture(SPLIT_FIXTURE.replace("STMTS", self.stmts))

    def test_below_the_profile_the_copies_go_and_the_cache_refills(self):
        run = self.fixture_run()
        self.assertEqual(run.returncode, 0, run.stderr)
        a = run.stderr.index("CASE-A")
        b = run.stderr.index("AFTER", a)
        self.assertIn("off by default", run.stderr[a:b], "the release ran without its line")
        after = run.stderr[b:run.stderr.index("CASE-B", b)]
        self.assertIn("releases=1", after, "the copies were not released")
        self.assertIn("fills=1", after, "the cache was not re-filled")
        self.assertIn("first=67108964", after, "the re-fill did not add the freed bytes to room")   # (100 + 64 MiB)

    def test_at_the_profile_the_copies_stay(self):
        run = self.fixture_run()
        self.assertEqual(run.returncode, 0, run.stderr)
        a = run.stderr.index("CASE-B")
        b = run.stderr.index("AFTER", a)
        self.assertNotIn("off by default", run.stderr[a:b], "the gate fired with the cache at the profile")
        after = run.stderr[b:run.stderr.index("CASE-C", b)]
        self.assertIn("releases=0", after)
        self.assertIn("fills=0", after, "the cache was re-filled although the copies stayed")

    def test_the_guard_leaves_an_unpacked_load_alone(self):
        run = self.fixture_run()
        self.assertEqual(run.returncode, 0, run.stderr)
        a = run.stderr.index("CASE-C")
        self.assertNotIn("off by default", run.stderr[a:], "the gate fired with nothing packed by default")
        self.assertIn("releases=0", run.stderr[a:])
        self.assertIn("fills=0", run.stderr[a:])


if __name__ == "__main__":
    unittest.main(verbosity=2)