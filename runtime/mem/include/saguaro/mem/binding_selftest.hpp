// runtime/mem/include/saguaro/mem/binding_selftest.hpp - the load-time remap self-test's entry and the per-device
// probe (p3-binding-probe step 2; ref/ARCH-saguaro.md 5.5 condition 3 + 20, ref/SPEC-saguaro.md PERF-7). ARCH 5.5's
// probe picks a device's binding from three facts: VMM supported, the backend's measured verdict (ARCH 20), and a
// 10-iteration self-test (map, graph replay checksum, unmap) passing. This header declares the self-test entry the
// load calls and the probe that combines it with binding.hpp's choose(); the shared 10-iteration core lives in
// binding_selftest_core.hpp (tools/bench/vmm_remap_bench.cu - P2.5 - adopts it), and the implementation is
// runtime/mem/src/binding_selftest.cpp. Declaration only here: the load includes this and links the implementation;
// no VMM code is in this header.
#pragma once

#include <string>

#include "saguaro/mem/binding.hpp"

namespace saguaro::mem {

// The self-test's outcome on one device. ok=true only when every iteration's checksum matched; `why` says what
// failed (or that it passed); `iterations` is how many map/checksum/unmap cycles completed.
struct BindingSelftestResult {
    bool ok = false;
    std::string why;
    int iterations = 0;
};

// Runs the 10-iteration self-test on `dev` (< 0: the current device). This is the probe ARCH 5.5's condition 3 names;
// the load runs it only where remap is possible (VMM supported and the verdict says remap), and choose() takes its
// result. Off a VMM device it returns ok=false with the reason rather than faulting.
BindingSelftestResult binding_selftest_run(int dev = -1, int iterations = 10);

// The whole load probe for one device: gather the facts, read the compiled verdict, run the self-test only where
// remap is possible, and run binding.hpp's choose(). `why` (in the result) is the one-line reason the load prints
// after the binding; `selftest_ok` is true when the self-test was not needed (no remap possible) or passed.
struct BindingProbe {
    Binding binding = Binding::copy;
    const char* why = "";
    DeviceFacts facts;
    RemapVerdict verdict = RemapVerdict::unknown;
    bool selftest_ok = true;
};

// The probe for device `dev` (< 0: the current device). Pure selection plus at most one self-test run; nothing about
// the result is consumed yet (PLAN-p3-binding-probe step 3: "nothing uses the result yet").
BindingProbe binding_probe(int dev = -1);

}  // namespace saguaro::mem