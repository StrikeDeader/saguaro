// runtime/mem/src/binding_selftest.cpp - the load-time remap self-test's entry and the per-device probe
// (p3-binding-probe step 2; PLAN-p3-binding-probe). Implements saguaro::mem::binding_selftest_run on the shared core
// (binding_selftest_core.hpp - the same loop tools/bench/vmm_remap_bench.cu, P2.5, adopts) and saguaro::mem::
// binding_probe, which the engine's load calls once per device (engines/qfn/src/program/generate.cpp).
//
// This is the one runtime/mem source that reaches the engine's VMM (saguaro_qfn/core/vmm.hpp, pulled in by the shared
// core): the probe's whole job is to exercise the real map/unmap path, so the dependency is deliberate and confined
// to this translation unit. The engine links it beside vmm.cpp (engines/qfn/CMakeLists.txt adds it to strata_engine);
// the gpu::fake test compiles it against the fake's compat shim (src/gpu/fake/compat first on the include path), so
// the same source runs both on the card and on CPU.
#include "saguaro/mem/binding_selftest.hpp"

#include "saguaro/mem/binding_selftest_core.hpp"

namespace saguaro::mem {

BindingSelftestResult binding_selftest_run(int dev, int iterations) {
    BindingSelftestResult res;
    int done = 0;
    std::string why;
    res.ok = binding_selftest_map_checksum_unmap(dev, iterations, &done, why);
    res.iterations = done;
    if (!why.empty())
        res.why = std::move(why);
    else
        res.why = res.ok ? "every iteration's checksum matched" : "the self-test failed";
    return res;
}

BindingProbe binding_probe(int dev) {
    BindingProbe p;
    p.facts.backend = binding_backend();
    p.facts.os = binding_os();
    p.facts.vmm_supported = strata::core::vmm_available(dev);
    p.facts.dev = dev;
    p.verdict = remap_verdict_for(p.facts.backend, p.facts.os);
    // ARCH 5.5 runs the self-test only where remap is possible - VMM supported and the verdict says remap. Where it
    // is not (today: every backend, the verdict table shipping Unknown until the manager fills it from
    // REPORT-vmm-remap.md after CB0) the self-test is not needed and choose() never reaches its condition, so
    // selftest_ok stays true.
    p.selftest_ok = true;
    if (p.facts.vmm_supported && p.verdict == RemapVerdict::ok) {
        const BindingSelftestResult st = binding_selftest_run(dev);
        p.selftest_ok = st.ok;
    }
    p.binding = choose(p.facts, p.verdict, p.selftest_ok, &p.why);
    return p;
}

}  // namespace saguaro::mem