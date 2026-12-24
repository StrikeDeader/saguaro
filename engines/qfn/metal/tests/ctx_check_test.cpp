// metal/tests/ctx_check_test.cpp - the load-time context check's arithmetic (src/engine/ctx_check.h,
// metal-ctx-check-1311), on the Macs it was written for.  No GPU: plain arithmetic.  Exit 0 = every check passed.
#include "../src/engine/ctx_check.h"

#include <cmath>
#include <cstdio>
#include <string>

using namespace strata::metal_engine;

namespace {
constexpr double kGB1e9 = 1e9;
}  // namespace

static int failures = 0;
static void check(bool ok, const char* what, double got) {
    std::printf("%s %-70s %.2f GB\n", ok ? "ok  " : "FAIL", what, got / kGB1e9);
    failures += !ok;
}
static void check_eq(uint64_t got, uint64_t want, const char* what) {
    std::printf("%s %-70s %llu\n", got == want ? "ok  " : "FAIL", what, (unsigned long long) got);
    failures += got != want;
}
static void check_has(const std::string& s, const char* needle, const char* what) {
    const bool ok = s.find(needle) != std::string::npos;
    std::printf("%s %-70s %s\n", ok ? "ok  " : "FAIL", what, s.c_str());
    failures += !ok;
}

namespace {
// the plan's Mac: M2 Max 32 GB, 2 slots at 1M (the window's max_cells: 1048704), 14494 B a cell - the K/V at
// the configured context is the 30.4 GB the window's own load line prints; 17.8 GB available less the 7.5 GB
// floor (arena_keep's 7 GB + the n-gram reserve) leaves 10.3 GB of room.
CtxFigures mac() {
    CtxFigures f;
    f.max_context = 1048704;
    f.cells = 1048704;
    f.slots = 2;
    f.per_cell = 14494;
    f.held = 2 * 8192 * 14494;   // (the lazily-backed start: two slots at the first capacity)
    f.per_slot = {8192 * 14494, 8192 * 14494};
    f.available = 17.8e9;
    f.keep = 7.5e9;
    f.known = true;
    return f;
}
}  // namespace

int main() {
    // 1. the plan's case: 2 x 1M on the 32 GB Mac does not fit - the warning's numbers
    {
        const CtxFigures f = mac();
        const CtxCheckVerdict v = metal_ctx_check(f);
        check(v.checked, "the Mac's load: the figures say something (a window, a context, slots, cells)", v.need);
        check(!v.fits, "the Mac's 2 x 1M: 30.4 GB of K/V over 10.3 GB of room does not fit", v.need);
        check(std::fabs(v.need - 30399831552.0) < 1.0, "need = slots x cells x per-cell = 30,399,831,552 B", v.need);
        check(std::fabs(v.room - 10.3e9) < 1.0, "room = 17.8 GB available less the 7.5 GB floor = 10.3 GB", v.room);
        check_eq(v.ctx_fits, 355319, "the room holds 355319 cells per slot for the same two slots");
        check_has(v.why, "30.40 GB of K/V for the sessions at that context", "the why line carries the need");
        check_has(v.why, "10.30 GB room", "the why line carries the room");
        check_has(v.why, "what macOS can give less the keep floor", "the why line names the room's source");
    }
    // 2. the same box with a roomy macOS: it fits - the guaranteed line's verdict
    {
        CtxFigures f = mac();
        f.available = 80e9;
        const CtxCheckVerdict v = metal_ctx_check(f);
        check(v.fits, "80 GB available: the 30.4 GB of K/V fits the 72.5 GB of room", v.need);
        check_eq(v.ctx_fits, 1048704, "a roomy box holds the whole configured context");
    }
    // 3. the boundary: the room exactly the need fits (the guarantee is <=, the CUDA/HIP rule)
    {
        CtxFigures f = mac();
        f.available = 30399831552.0 + 7.5e9;
        const CtxCheckVerdict v = metal_ctx_check(f);
        check(v.fits, "the room exactly the need (30.4 GB) fits", v.need);
        f.available -= 1.0;
        check(!metal_ctx_check(f).fits, "a byte under the need does not fit", v.need);
    }
    // 4. ctx_fits rounds DOWN - never a context the room does not hold (the CUDA/HIP guarantee's rule)
    {
        CtxFigures f = mac();
        f.available = 100000 * 28988.0 + 28987.0 + 7.5e9;   // (room = k x per-slot + per-slot - 1)
        const CtxCheckVerdict v = metal_ctx_check(f);
        check_eq(v.ctx_fits, 100000, "room = k x per-slot + (per-slot - 1): the answer is k, not k + 1");
        f.available = 100000 * 28988.0 + 7.5e9;             // (room = k x per-slot exactly)
        check_eq(metal_ctx_check(f).ctx_fits, 100000, "room = k x per-slot exactly: the answer is k");
    }
    // 5. the room at or under the floor: 0, not even one cell
    {
        CtxFigures f = mac();
        f.available = 7.5e9;
        const CtxCheckVerdict v = metal_ctx_check(f);
        check(std::fabs(v.room) < 1.0, "available == the floor: the room is 0", v.room);
        check(!v.fits && v.ctx_fits == 0, "the room under the floor: not even one cell", v.room);
        f.available = 1e9;
        check(std::fabs(ctx_room(f)) < 1.0, "available under the floor: ctx_room is 0, never negative", ctx_room(f));
    }
    // 6. no reading, no window: nothing is checked, nothing is claimed
    {
        CtxFigures f = mac();
        f.known = false;
        const CtxCheckVerdict v = metal_ctx_check(f);
        check(!v.checked, "a failed RAM reading: the check says nothing", v.room);
        check_has(v.why, "not checked", "the unchecked verdict carries its reason");
    }
    {
        CtxFigures f = mac();
        f.slots = 0;
        check(!metal_ctx_check(f).checked, "no slot holds a K/V: nothing is checked", 0);
        f = mac();
        f.cells = 0;
        check(!metal_ctx_check(f).checked, "no cells at the configured context: nothing is checked", 0);
        f = mac();
        f.max_context = 0;
        check(!metal_ctx_check(f).checked, "no configured context: nothing is checked", 0);
        f = mac();
        f.per_cell = 0;
        check(!metal_ctx_check(f).checked, "no per-cell figure: nothing is checked", 0);
    }
    // 7. one session (no --batch): the need is the one slot's
    {
        CtxFigures f = mac();
        f.slots = 1;
        f.per_slot = {8192 * 14494};
        const CtxCheckVerdict v = metal_ctx_check(f);
        check(std::fabs(v.need - 1048704.0 * 14494.0) < 1.0, "one slot at 1M: the need is 15.2 GB", v.need);
        check_eq(v.ctx_fits, 710638, "the same room holds 710638 cells for the one slot");
    }
    // 8. the gauge's whole (the HMEM line's need field) is the check's need - the one figure both carry
    {
        const CtxFigures f = mac();
        const CtxCheckVerdict v = metal_ctx_check(f);
        const uint64_t whole = f.cells * f.slots * f.per_cell;
        check(std::fabs((double) whole - v.need) < 1.0, "HMEM's whole == the check's need (the server reads one figure)",
              (double) whole);
    }
    std::printf("%s\n", failures == 0 ? "all checks passed" : "FAILURES");
    return failures == 0 ? 0 : 1;
}