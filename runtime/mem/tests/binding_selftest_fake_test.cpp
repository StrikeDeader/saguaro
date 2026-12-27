// runtime/mem/tests/binding_selftest_fake_test.cpp - the p3-binding-probe self-test on gpu::fake (PLAN-p3-binding-
// probe step 3: "the self-test runs on gpu::fake"; ref/ARCH-saguaro.md 5.5 condition 3, 20). The engine's self-test
// source (runtime/mem/src/binding_selftest.cpp) and vmm.cpp are compiled here against the fake's compat shim
// (src/gpu/fake/compat first on the include path), so the very 10-iteration map/checksum/unmap loop the load runs on
// a card runs on CPU against the fake's capacity-accounted VMM - no GPU, no CUDA toolkit. The fake answers
// CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED with 1, so vmm_available() is true and the probe's VMM
// condition holds; the verdict table ships Unknown (the manager fills it from REPORT-vmm-remap.md after CB0), so
// binding_probe() lands on pointer_table without running the self-test - both pinned below. The pin's failure path
// is pinned too (REVIEW-RESULT nit 3): the fake has one device and its set_device refuses device 1, so the
// self-test on device 1 must fail fast, naming the pin, and run no cycle.
#include "saguaro/mem/binding_selftest.hpp"

#include "gpu_fake.hpp"

#include <cstdio>

int main() {
    // The fake card: one device, the default 2 MiB VMM granularity, 24 GiB VRAM, VMM offered.
    maya::gpu::fake::Config cfg;
    maya::gpu::fake::configure(cfg);

    int fails = 0;
    const char* fake_name = "binding_selftest_fake_test";

    // ---- the self-test itself: 10 map/checksum/unmap cycles, every checksum matching, on the fake's VMM.
    const saguaro::mem::BindingSelftestResult st = saguaro::mem::binding_selftest_run(0);
    if (!st.ok) {
        std::fprintf(stderr, "FAIL %s: the self-test failed after %d iteration(s): %s\n", fake_name, st.iterations,
                     st.why.c_str());
        ++fails;
    }
    if (st.iterations != 10) {
        std::fprintf(stderr, "FAIL %s: the self-test ran %d iterations, expected 10\n", fake_name, st.iterations);
        ++fails;
    }
    if (st.ok && st.why.empty()) {
        std::fprintf(stderr, "FAIL %s: a passing self-test carries no reason\n", fake_name);
        ++fails;
    }

    // ---- a second run is clean too (the window is reserved, cycled and released per call - no state leaks).
    const saguaro::mem::BindingSelftestResult st2 = saguaro::mem::binding_selftest_run(0);
    if (!st2.ok || st2.iterations != 10) {
        std::fprintf(stderr, "FAIL %s: the second self-test run failed: %s\n", fake_name, st2.why.c_str());
        ++fails;
    }

    // ---- the pin's failure path (REVIEW-RESULT nit 3): the fake has one device, so device 1 cannot be pinned -
    // the self-test fails fast with a reason naming the pin and the device, runs no cycle, and leaves the fake's
    // current device untouched (the guard that replaced: proceeding unpinned could copy against the wrong current
    // device, which on a real card's peer access could even "pass" the checksum).
    const saguaro::mem::BindingSelftestResult st3 = saguaro::mem::binding_selftest_run(1);
    if (st3.ok) {
        std::fprintf(stderr, "FAIL %s: the self-test on a device that cannot be pinned should fail\n", fake_name);
        ++fails;
    }
    if (st3.iterations != 0) {
        std::fprintf(stderr, "FAIL %s: a failed pin must run no cycle, ran %d\n", fake_name, st3.iterations);
        ++fails;
    }
    if (st3.why.find("pin") == std::string::npos || st3.why.find("device 1") == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: the failed pin's reason should name the pin and the device: %s\n", fake_name,
                     st3.why.c_str());
        ++fails;
    }
    int cur_after = -1;
    if (maya::gpu::fake::get_device(&cur_after) != maya::gpu::fake::kSuccess || cur_after != 0) {
        std::fprintf(stderr, "FAIL %s: the failed pin left the fake's current device at %d\n", fake_name, cur_after);
        ++fails;
    }

    // ---- the probe on the fake: VMM is supported, but the verdict is Unknown (P2.5 pending), so the binding is
    // pointer_table (cuda/linux has the path) and the self-test was not run (selftest_ok stays true).
    const saguaro::mem::BindingProbe probe = saguaro::mem::binding_probe(0);
    if (!probe.facts.vmm_supported) {
        std::fprintf(stderr, "FAIL %s: the fake should report VMM support\n", fake_name);
        ++fails;
    }
    if (probe.facts.backend != saguaro::mem::BindingBackend::cuda || probe.facts.os != saguaro::mem::binding_os()) {
        std::fprintf(stderr, "FAIL %s: the fake build should read as cuda on this system\n", fake_name);
        ++fails;
    }
    if (probe.verdict != saguaro::mem::RemapVerdict::unknown) {
        std::fprintf(stderr, "FAIL %s: the verdict table should ship Unknown until the manager fills it after CB0\n",
                     fake_name);
        ++fails;
    }
    if (probe.binding != saguaro::mem::Binding::pointer_table) {
        std::fprintf(stderr, "FAIL %s: the probe should pick pointer_table (VMM but verdict Unknown), got %s\n",
                     fake_name, saguaro::mem::binding_name(probe.binding));
        ++fails;
    }
    if (!probe.selftest_ok) {
        std::fprintf(stderr, "FAIL %s: the self-test is not needed while the verdict is Unknown\n", fake_name);
        ++fails;
    }
    if (probe.why == nullptr || probe.why[0] == '\0') {
        std::fprintf(stderr, "FAIL %s: the probe should carry a reason for the load line\n", fake_name);
        ++fails;
    }

    if (fails != 0) {
        std::fprintf(stderr, "%s: FAILED (%d)\n", fake_name, fails);
        return 1;
    }
    std::printf("%s: ok (self-test 10/10 on gpu::fake; unpinnable device fails fast; probe -> pointer_table, "
                "verdict Unknown)\n",
                fake_name);
    return 0;
}