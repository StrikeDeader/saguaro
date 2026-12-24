// The card's own VRAM floor (include/saguaro_qfn/core/vram_policy.hpp, PLAN-p124x): the #2065 paging line the
// stall report prints, and the reserve the expert cache's auto sizing keeps on a Linux/ROCm discrete card
// (the Linux sibling of #1376's Windows-only kWddmAutoReserveMib).  Header-only rule, no GPU.
#include "saguaro_qfn/core/vram_policy.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core::vram;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr uint64_t G = 1ull << 30;
}  // namespace

int main() {
#ifdef _WIN32
    check(safe_floor_mib() == 1024, "WDDM pages instead of failing: the wider 1024 MiB line");
#else
    check(safe_floor_mib() == 512, "the Linux paging floor the LOW: line prints (#2065): 512 MiB");
#endif
    const uint64_t xt = 159ull * G / 10;   // the RX 9070 XT reports 15.9 GiB (the #1709 near-miss)
    check(hip_auto_reserve_mib(false, false, false, xt, 700) == 700, "a CUDA build: never raised (#1376's A/B arm)");
    check(hip_auto_reserve_mib(true, true, false, xt, 700) == 700, "Windows keeps its own kWddmAutoReserveMib path");
    check(hip_auto_reserve_mib(true, false, true, 64 * G, 700) == 700,
          "an integrated APU is left alone: its total is GTT RAM, not a card (review N3)");
    check(hip_auto_reserve_mib(true, false, false, 12 * G, 200) == 200, "a small card keeps its #496 lowering");
    check(hip_auto_reserve_mib(true, false, false, 0, 700) == 700, "a total that cannot be read: nothing is floored");
    check(hip_auto_reserve_mib(true, false, false, xt, 700) == 1024,
          "the 9070 XT shape: 700 asked, floor + measured slack kept (512 + 512: down to 416-432 was the abort)");
    check(hip_auto_reserve_mib(true, false, false, 15 * G, 700) == 1024, "exactly 15 GiB is on the #1709 threshold");
    check(hip_auto_reserve_mib(true, false, false, xt, 1023) == 1024, "one under the floor is raised to it");
    check(hip_auto_reserve_mib(true, false, false, xt, 1024) == 1024, "at the floor: kept as it is");
    check(hip_auto_reserve_mib(true, false, false, xt, 2600) == 2600, "a bigger reserve is never lowered");
    check(hip_auto_reserve_mib(true, false, false, xt, 0) == 1024,
          "a reserve GIVEN below the floor is floored too: this floor does not step back (#496 lowers, this raises)");
    // reserve-small-card (12-09, the RTX 3070 8 GB with the desktop on it): the #496 fit the auto sizing lowers a
    // reserve to when the cache it leaves is short - and the rescue a GIVEN reserve that starves the tier gets
    // (serve's verify needs the profile-filled VRAM expert tier, verify.cpp's Verifier::init; the lowered cache's
    // size changes no output bit, so the tokens do not move).  The engine's floor is 300 MiB (kSmallReserveMib).
    {
        const int64_t mib = 1ll << 20;
        // (the tester's shape: 3.00 GiB free, --vram-reserve-mib 3072 took it all, a working cache needs 264
        //  slots of ~2 MiB: the fit leaves a 2544 MiB reserve and the cache's 264 slots)
        const ReserveFit fit = reserve_fit(3072 * mib, 0, 0, 264, 2 * mib, 3072, 300);
        check(fit.reserve_mib == 2544 && fit.slots == 264,
              "the starved card: 3072 asked, 2544 MiB leaves the 264-slot working cache");
        // (never raised: the setup's small-card 300 on the same card is kept as it is)
        const ReserveFit kept = reserve_fit(3072 * mib, 0, 0, 264, 2 * mib, 300, 300);
        check(kept.reserve_mib == 300 && kept.slots == (3072 - 300) / 2, "a reserve at the floor is kept, never raised");
        // (a reserve under the fit is kept too: the default 700 on a roomy card)
        const ReserveFit big = reserve_fit(8 * 1024 * mib, 0, 0, 100, 2 * mib, 700, 300);
        check(big.reserve_mib == 700, "a reserve under the fit is kept as it is");
        // (the floor is the floor: exactly 300 fits, one under it the card is too full even for the floor)
        const ReserveFit at = reserve_fit(500 * mib, 0, 0, 100, 2 * mib, 3072, 300);
        check(at.reserve_mib == 300 && at.slots == 100, "the fit lands exactly on the floor: 300, the 100 slots");
        const ReserveFit under = reserve_fit(499 * mib, 0, 0, 100, 2 * mib, 3072, 300);
        check(under.reserve_mib == -1 && under.slots == -1, "one under the floor: no working cache, the start says so");
        // (the draft head's bind and the prompt path's own buffers price in)
        const ReserveFit priced = reserve_fit(3072 * mib, 100, 100 * mib, 264, 2 * mib, 3072, 300);
        check(priced.reserve_mib == 2344 && priced.slots == 264,
              "the draft head's bind and the prompt buffers come out of the fit");
    }
    std::printf("vram_policy_test: %d checks passed\n", checks);
    return 0;
}
