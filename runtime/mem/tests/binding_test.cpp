// runtime/mem/tests/binding_test.cpp - the p3-binding-probe CPU unit test (PLAN-p3-binding-probe step 3:
// "choose() truth table on CPU"; ref/ARCH-saguaro.md 5.5, ref/SPEC-saguaro.md PERF-7, ref/DECISIONS.md D-025,
// ref/P3-BREAKDOWN.md Q11). Pure: it includes only saguaro/mem/binding.hpp - no GPU, no CUDA, no engine, no VMM -
// and pins the probe's whole truth table plus the verdict table's STRUCTURE (PLAN-UPDATE manager 12-17: one row per
// backend/OS the build knows, no duplicates, Unknown handled as the conservative path - not specific verdicts, so
// the checks keep holding when the manager fills the rows from REPORT-vmm-remap.md after CB0).
#include "saguaro/mem/binding.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

DeviceFacts facts(BindingBackend backend, BindingOs os, bool vmm, int dev = 0) {
    DeviceFacts f;
    f.backend = backend;
    f.os = os;
    f.vmm_supported = vmm;
    f.dev = dev;
    return f;
}

// The backend/OS pairs the build's verdict table is keyed by (binding.hpp: ARCH 20's cards - CUDA + HIP on Linux
// and Windows - and Q11's Metal on macOS). The structure checks pin one row per pair, no duplicates, none outside.
struct KnownPair {
    BindingBackend backend;
    BindingOs os;
};
constexpr KnownPair kKnownPairs[] = {
    {BindingBackend::cuda, BindingOs::linux},   {BindingBackend::hip, BindingOs::linux},
    {BindingBackend::cuda, BindingOs::windows}, {BindingBackend::hip, BindingOs::windows},
    {BindingBackend::metal, BindingOs::macos},
};

// choose() must return `want`, set a non-null `why`, and (when `why_has` is not null) put that substring in it.
void check_choose(DeviceFacts f, RemapVerdict verdict, bool selftest, Binding want, const char* why_has,
                  const char* label) {
    const char* why = nullptr;
    const Binding got = choose(f, verdict, selftest, &why);
    check(got == want, label);
    check(why != nullptr, label);
    if (why_has != nullptr) check(why != nullptr && std::strstr(why, why_has) != nullptr, label);
}

}  // namespace

int main() {
    // ---- binding_name
    check(std::strcmp(binding_name(Binding::remap), "remap") == 0, "binding_name(remap)");
    check(std::strcmp(binding_name(Binding::pointer_table), "pointer_table") == 0, "binding_name(pointer_table)");
    check(std::strcmp(binding_name(Binding::copy), "copy") == 0, "binding_name(copy)");

    // ---- has_pointer_table_path: Q11 - only CUDA/HIP (not Windows, not Metal) have the pointer-table path
    check(has_pointer_table_path(BindingBackend::cuda, BindingOs::linux), "cuda/linux has a pointer-table path");
    check(has_pointer_table_path(BindingBackend::hip, BindingOs::linux), "hip/linux has a pointer-table path");
    check(!has_pointer_table_path(BindingBackend::metal, BindingOs::macos), "Metal has no pointer-table path (Q11)");
    check(!has_pointer_table_path(BindingBackend::cuda, BindingOs::windows), "Windows keeps copy-into-slot (Q11)");
    check(!has_pointer_table_path(BindingBackend::hip, BindingOs::windows), "HIP-Windows keeps copy-into-slot (Q11)");

    // ---- the compiled verdict table's STRUCTURE (PLAN-UPDATE manager 12-17): one row per backend/OS the build
    // knows, no duplicates, no rows outside the known pairs, and Unknown handled as the conservative path - not
    // specific verdicts, so these checks keep holding when the manager fills the rows from REPORT-vmm-remap.md
    // after CB0.
    for (const KnownPair& kp : kKnownPairs) {
        int rows = 0;
        for (const VerdictRow& r : kRemapVerdictTable)
            if (r.backend == kp.backend && r.os == kp.os) ++rows;
        check(rows == 1, "exactly one verdict row per backend/OS the build knows (no duplicates, none missing)");
    }
    for (const VerdictRow& r : kRemapVerdictTable) {
        bool known = false;
        for (const KnownPair& kp : kKnownPairs)
            known = known || (r.backend == kp.backend && r.os == kp.os);
        check(known, "no verdict row outside the backend/OS pairs the build knows");
        check(remap_verdict_for(r.backend, r.os) == r.verdict, "the lookup reads the table's own row");
    }
    // Unknown handled as conservative: a row whose verdict is Unknown never chooses remap even with VMM claimed -
    // it lands on the documented fallback (pointer_table where the backend has that path, else copy), with a reason.
    for (const VerdictRow& r : kRemapVerdictTable) {
        if (r.verdict != RemapVerdict::unknown) continue;
        const bool pt = has_pointer_table_path(r.backend, r.os);
        const char* why_has = pt ? "until measured" : "copy-into-slot";
        check_choose(facts(r.backend, r.os, true), r.verdict, true, pt ? Binding::pointer_table : Binding::copy,
                     why_has, "Unknown verdict -> the conservative fallback, never remap");
    }
    // a (backend, os) pair with no row: read Unknown (the lookup's defensive default)
    check(remap_verdict_for(BindingBackend::metal, BindingOs::linux) == RemapVerdict::unknown,
          "an unlisted (backend, os) reads unknown");

    // ---- choose(): the remap corner - all three conditions hold (VMM + verdict ok + self-test)
    check_choose(facts(BindingBackend::cuda, BindingOs::linux, true), RemapVerdict::ok, true, Binding::remap,
                 "self-test passed", "remap: cuda/linux vmm+verdict-ok+selftest");
    check_choose(facts(BindingBackend::hip, BindingOs::linux, true), RemapVerdict::ok, true, Binding::remap,
                 "self-test passed", "remap: hip/linux vmm+verdict-ok+selftest");

    // ---- choose(): each condition failing alone drops remap, to pointer_table where the backend has that path
    // (cuda/hip on Linux), with the reason naming the condition that failed.
    check_choose(facts(BindingBackend::cuda, BindingOs::linux, true), RemapVerdict::ok, false, Binding::pointer_table,
                 "self-test failed", "self-test fail -> pointer_table");
    check_choose(facts(BindingBackend::cuda, BindingOs::linux, true), RemapVerdict::fail, true, Binding::pointer_table,
                 "D-025", "verdict fail -> pointer_table (D-025)");
    check_choose(facts(BindingBackend::cuda, BindingOs::linux, true), RemapVerdict::unknown, true,
                 Binding::pointer_table, "until measured", "verdict unknown -> pointer_table");
    check_choose(facts(BindingBackend::cuda, BindingOs::linux, false), RemapVerdict::ok, true, Binding::pointer_table,
                 "no VMM", "no VMM -> pointer_table");
    check_choose(facts(BindingBackend::hip, BindingOs::linux, false), RemapVerdict::unknown, true,
                 Binding::pointer_table, "no VMM", "no VMM (hip) -> pointer_table");

    // ---- choose(): the platforms with no pointer-table path (Q11) fall to copy, never pointer_table
    // Metal (no VMM in reality, and no pointer-table kernels):
    check_choose(facts(BindingBackend::metal, BindingOs::macos, false), RemapVerdict::unknown, true, Binding::copy,
                 "copy-into-slot", "Metal (no VMM) -> copy");
    check_choose(facts(BindingBackend::metal, BindingOs::macos, false), RemapVerdict::ok, true, Binding::copy,
                 "copy-into-slot", "Metal (verdict ok, still no VMM/path) -> copy");
    // Metal degenerate (claims VMM): the Unknown verdict + the missing pointer-table path still keep it off
    // remap and off pointer_table.
    check_choose(facts(BindingBackend::metal, BindingOs::macos, true), RemapVerdict::unknown, true, Binding::copy,
                 "copy-into-slot", "Metal degenerate (vmm claimed, verdict unknown) -> copy");
    // Windows (CUDA / HIP): the shipped verdict is Unknown, so even a VMM card lands on copy.
    check_choose(facts(BindingBackend::cuda, BindingOs::windows, true), RemapVerdict::unknown, true, Binding::copy,
                 "copy-into-slot", "Windows (VMM, verdict unknown) -> copy");
    check_choose(facts(BindingBackend::hip, BindingOs::windows, false), RemapVerdict::unknown, true, Binding::copy,
                 "copy-into-slot", "HIP-Windows (no VMM) -> copy");
    // ... and the OS-agnostic corner: were P2.5 ever to measure Windows CUDA remap-ok with VMM + a passing
    // self-test, choose() returns remap (PERF-7: "pointer tables until a measured run passes").
    check_choose(facts(BindingBackend::cuda, BindingOs::windows, true), RemapVerdict::ok, true, Binding::remap,
                 "self-test passed", "Windows CUDA measured remap-ok -> remap");

    // ---- choose() with no `why` out-parameter still works (the pointer is optional)
    check(choose(facts(BindingBackend::cuda, BindingOs::linux, true), RemapVerdict::ok, true) == Binding::remap,
          "choose() works without a why out-parameter");

    std::printf("mem_binding_test: %d checks OK\n", checks);
    return 0;
}