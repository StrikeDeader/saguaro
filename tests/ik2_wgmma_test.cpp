// tests/ik2_wgmma_test.cpp - the Hopper prefill attention's keep-or-off decision (src/ik2/ik2_wgmma.hpp), no GPU:
// the wgmma kernel runs only where SAGUARO_IK2_WGMMA is not 0, the card is Hopper (compute capability major 9),
// and the image the driver loaded was built for sm_90a - the probe kernel's answer (fa_wgmma, src/ik2/ik2_kernels.cu:
// no host API tells an sm_90 image from sm_90a, their version fields reading the same; sm80-paths-audit's REPORT
// §3.4's WG row and §7 item 4).  Everywhere else the mma.sync kernel is the fallback - the same answers without
// the warpgroup.
#include "../src/ik2/ik2_wgmma.hpp"

#include <cstdio>

namespace {

int fails = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++fails;
        std::printf("FAIL %s\n", what);
    }
}

}  // namespace

int main() {
    // the keep: Hopper, the probe ran, the image has the feature - an H100 of an sm_90a build
    expect(ik2wgmma::selected(false, 9, true, 1), "Hopper with sm_90a code: the wgmma kernel runs");

    // the switch: SAGUARO_IK2_WGMMA=0 keeps the mma.sync kernel everywhere, an sm_90a build included
    expect(!ik2wgmma::selected(true, 9, true, 1), "SAGUARO_IK2_WGMMA=0: the mma.sync kernel");

    // the card: not Hopper, no probe - the mma.sync kernel (Turing, Ampere, Ada, Blackwell)
    expect(!ik2wgmma::selected(false, 7, false, 0), "Turing: the mma.sync kernel");
    expect(!ik2wgmma::selected(false, 8, false, 0), "Ampere: the mma.sync kernel");
    expect(!ik2wgmma::selected(false, 8, true, 1), "Ada: the mma.sync kernel");
    expect(!ik2wgmma::selected(false, 10, true, 1), "Blackwell (sm_100): the wgmma kernel is Hopper's");
    expect(!ik2wgmma::selected(false, 12, true, 1), "Blackwell (sm_120): the wgmma kernel is Hopper's");

    // the image: the sm_90 build on Hopper - the probe ran and says no (its version fields read the same as
    // sm_90a's; the probe is what tells them apart), so the trap's build keeps the mma.sync kernel - and the
    // probe's own failures fall the same way
    expect(!ik2wgmma::selected(false, 9, true, 0), "an sm_90 image on Hopper: the mma.sync kernel - the trap's build");
    expect(!ik2wgmma::selected(false, 9, false, 1), "the probe could not run: the mma.sync kernel");
    expect(!ik2wgmma::selected(false, 9, false, 0), "nothing probed: the mma.sync kernel");

    std::printf("ik2_wgmma_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}