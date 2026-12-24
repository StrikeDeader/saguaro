// window_zero_doorbell (include/saguaro_qfn/core/window_graph.hpp): CPU only (#9342, Strata PR 9342).
// The pipelined window's graph variant is decided once at launch and served by the stored decision: a residency
// change between launch and service (a prompt borrowing expert slots, a VRAM shrink, a swap) must not flip the
// in-flight window to the other variant's service.  The stored-decision shape is pl_launch's fl_ar_ /
// batch_launch_rows' b_ar_; the decision itself is this helper (Verifier::ar_on()).
#include "saguaro_qfn/core/window_graph.hpp"

#include <cstdio>
#include <cstdlib>

using strata::core::window_zero_doorbell;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

/// The window's shape in pl_launch / service (and batch_launch_rows / batch_serve): the launch takes the verdict
/// once and stores it; the service side reads the STORED verdict, never a live one.
struct StoredWindow {
    bool zero_doorbell;   // fl_ar_ / b_ar_: taken at launch, kept for the window's life
    explicit StoredWindow(bool all_resident, bool ar_off)
        : zero_doorbell(window_zero_doorbell(all_resident, ar_off)) {}
    /// what the service side serves: the stored verdict, whatever the residency table says now
    bool serves_zero_doorbell() const { return zero_doorbell; }
};
}  // namespace

int main() {
    // the decision's truth table (Verifier::ar_on()): the zero-doorbell graph only while every expert of the
    // stage is in VRAM and no loan / shrink / swap has marked the host table -1
    check(window_zero_doorbell(true, false), "all resident, no loan: the zero-doorbell graph");
    check(!window_zero_doorbell(true, true), "a loan in flight (ar_off): the doorbell graph");
    check(!window_zero_doorbell(false, false), "a stage that never was all-resident: the doorbell graph");
    check(!window_zero_doorbell(false, true), "neither: the doorbell graph");

    // the bug (#9342): a prompt borrows expert slots BETWEEN the launch and the service.  The window launched
    // with the zero-doorbell graph (everything resident at its launch); the table now reads -1.  The service
    // serves the STORED decision - the launched graph's one flag - and never waits for doorbell rings the
    // zero-doorbell graph never raises (the timeout at layer 0 that released the GPU waits, #267).
    {
        StoredWindow w(true, false);   // pl_launch: refresh_ar saw the table whole
        check(w.serves_zero_doorbell(), "launched zero-doorbell: served zero-doorbell");
        const bool ar_off_now = true;   // the loan lands; refresh_ar's next read (another window's) marks the table
        check(window_zero_doorbell(true, ar_off_now) != w.serves_zero_doorbell(),
              "a live read WOULD flip the window - which is the bug the stored decision prevents");
        check(w.serves_zero_doorbell(), "the launched decision is kept across the residency change");
    }
    // the other direction: a loan was in flight at the launch (the doorbell graph), the loan is given back
    // before the service - the window still serves per-layer, because the launched graph rings and waits.
    {
        StoredWindow w(true, true);   // pl_launch: refresh_ar saw experts out of VRAM
        check(!w.serves_zero_doorbell(), "launched with a loan: served doorbell");
        const bool ar_off_now = false;   // the refill lands; a live read would say the zero-doorbell graph
        check(window_zero_doorbell(true, ar_off_now) != w.serves_zero_doorbell(),
              "a live read WOULD flip the window back - the graph would then wait for rings the host withholds");
        check(!w.serves_zero_doorbell(), "the launched decision is kept across the give-back");
    }
    // every launch-time combination: the stored decision is the helper's verdict on the launch's inputs (the
    // service-time table has no say by construction - the struct never reads it again)
    for (int a = 0; a < 2; ++a)
        for (int o = 0; o < 2; ++o) {
            StoredWindow w(a != 0, o != 0);
            check(w.serves_zero_doorbell() == window_zero_doorbell(a != 0, o != 0),
                  "served == the helper's verdict on the launch's inputs");
        }
    std::printf("window_graph_test: %d checks passed\n", checks);
    return 0;
}