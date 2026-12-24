// runtime/mem/include/saguaro/mem/binding.hpp - which K/V binding a device uses, picked at load (p3-binding-probe,
// PLAN-p3-binding-probe item 6 part 1; ref/ARCH-saguaro.md 5.5 + 20, ref/SPEC-saguaro.md PERF-7, ref/DECISIONS.md
// D-025, ref/P3-BREAKDOWN.md Q11 + ref/DECISIONS-ken-p3.md Q11).
//
// PERF-7 / ARCH 5.5: a conversation's K/V rows reach their fixed VA window (the addresses captured graphs keep
// pointers into) through one of three bindings, chosen per device by a probe at load:
//   remap         - the window's physical chunks are mapped and unmapped under the stable VA range (VMM). Chosen
//                   only where VMM is supported, the backend's measured verdict (ARCH 20's REPORT-vmm-remap.md) says
//                   remap, and the 10-iteration self-test passes (binding_selftest.hpp).
//   pointer_table - the attention kernels read each row's base from a device table (8 B/row/part) updated by a
//                   captured memcpy node (p3-pointer-table, ARCH 5.5). The fallback where remap is not chosen and the
//                   backend has that path; it may cost at most 0.5 % of a decode step (D-025).
//   copy          - today's copy-into-slot (generate.cpp's copy_to_slot / copy_from_slot), kept for the platforms with
//                   no remap or pointer-table path: Metal and Windows (ref/P3-BREAKDOWN.md Q11, Ken 12-16 - PERF-7
//                   extended to a declared third binding).
//
// This header is the pure selection: no GPU, no CUDA, no engine, no VMM. The self-test that gates `remap` lives in
// binding_selftest.hpp / binding_selftest_core.hpp / binding_selftest.cpp; the load line that calls the probe is in
// the engine (engines/qfn/src/program/generate.cpp). The truth table below is pinned by runtime/mem/tests/
// binding_test.cpp.
#pragma once

#include <cstdint>

namespace saguaro::mem {

// The three bindings (ARCH 5.5 names remap + pointer tables; Q11 adds `copy` as the declared third for the
// platforms that keep today's copy-into-slot in 1.4.0).
enum class Binding : uint8_t {
    remap,         // VMM window remapped under a stable VA range (ARCH 5.5, 20)
    pointer_table, // row bases read from a device table (p3-pointer-table; PERF-7's <= 0.5 % bar)
    copy,          // today's copy-into-slot (Q11: Metal, Windows)
};

inline const char* binding_name(Binding b) {
    switch (b) {
        case Binding::remap: return "remap";
        case Binding::pointer_table: return "pointer_table";
        case Binding::copy: return "copy";
    }
    return "copy";
}

// The backends and OSes the verdict table is keyed by (ARCH 20's cards: CUDA on Linux + Windows, HIP on Linux,
// Metal on macOS).
enum class BindingBackend : uint8_t { cuda, hip, metal };
enum class BindingOs : uint8_t { linux, windows, macos };

// What the load probe knows about a device before it chooses.
struct DeviceFacts {
    BindingBackend backend = BindingBackend::cuda;
    BindingOs os = BindingOs::linux;
    bool vmm_supported = false;   // CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED / the HIP equivalent
    int dev = 0;
};

// The build's backend / OS (the macros every build defines). The load uses these; the truth-table test passes
// explicit DeviceFacts and never calls them.
inline constexpr BindingOs binding_os() {
#if defined(_WIN32)
    return BindingOs::windows;
#elif defined(__APPLE__)
    return BindingOs::macos;
#else
    return BindingOs::linux;
#endif
}

inline constexpr BindingBackend binding_backend() {
#if defined(SAGUARO_GPU_METAL)
    return BindingBackend::metal;
#elif defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)
    return BindingBackend::hip;
#else
    return BindingBackend::cuda;
#endif
}

// P2.5's measured remap verdict per backend/OS (ARCH 20's REPORT-vmm-remap.md: "the verdict per backend and OS").
// Per the manager's plan update (12-17, PLAN-UPDATE-manager-remap-verdicts.md): REPORT-vmm-remap.md is the product
// of P2.5's CB0 card runs, which the manager runs later - no coder round can produce it - so the table ships with
// every backend/OS row = Unknown (`unknown`), date "not measured", and the probe treats Unknown as the conservative
// path: the documented fallback (pointer_table where the backend has that path, else copy), never remap-by-
// assumption. The manager fills the verdict + date rows from REPORT-vmm-remap.md after CB0; this table is the
// single place they go.
enum class RemapVerdict : uint8_t {
    unknown,      // Unknown: P2.5 has not measured this backend/OS (the shipped default; never remap on it)
    ok,           // remap meets ARCH 20's pass bar on this backend/OS
    fail,         // remap fails the bar -> pointer table (D-025's fallback)
};

struct VerdictRow {
    BindingBackend backend;
    BindingOs os;
    RemapVerdict verdict;
    const char* date;    // "not measured" until the manager fills REPORT-vmm-remap.md's date after CB0
    const char* source;
};

// The compiled verdict table (one row per backend/OS). Every row ships Unknown ("not measured") until the manager
// fills the rows from REPORT-vmm-remap.md after CB0. A (backend, os) with no row reads Unknown too.
inline constexpr VerdictRow kRemapVerdictTable[] = {
    {BindingBackend::cuda, BindingOs::linux, RemapVerdict::unknown, "not measured",
     "P2.5 REPORT-vmm-remap.md via the manager's CB0 card runs (ref/P3-BREAKDOWN.md Q1)"},
    {BindingBackend::hip, BindingOs::linux, RemapVerdict::unknown, "not measured",
     "P2.5 REPORT-vmm-remap.md via the manager's CB0 card runs (ref/P3-BREAKDOWN.md Q1)"},
    {BindingBackend::cuda, BindingOs::windows, RemapVerdict::unknown, "not measured",
     "P2.5 REPORT-vmm-remap.md via the manager's CB0 card runs (PERF-7: pointer tables until measured)"},
    {BindingBackend::hip, BindingOs::windows, RemapVerdict::unknown, "not measured",
     "P2.5 REPORT-vmm-remap.md via the manager's CB0 card runs (PERF-7: pointer tables until measured)"},
    {BindingBackend::metal, BindingOs::macos, RemapVerdict::unknown, "not measured",
     "no VMM on Metal (ARCH 17.1); Q11 keeps the copy-into-slot"},
};

inline RemapVerdict remap_verdict_for(BindingBackend backend, BindingOs os) {
    for (const VerdictRow& r : kRemapVerdictTable)
        if (r.backend == backend && r.os == os) return r.verdict;
    return RemapVerdict::unknown;
}

// Does this backend have a pointer-table path (ARCH 5.5's device table + p3-pointer-table's kernels)? Q11 (Ken
// 12-16): Metal has no pointer-table kernels (unbudgeted Metal kernel work) and Windows keeps the copy-into-slot, so
// only CUDA/HIP do; everything else falls to `copy`.
inline constexpr bool has_pointer_table_path(BindingBackend backend, BindingOs os) {
    if (os == BindingOs::windows) return false;   // Q11: Windows keeps today's copy-into-slot
    return backend == BindingBackend::cuda || backend == BindingBackend::hip;   // Metal: no pointer-table kernels
}

// The probe (ARCH 5.5): remap only when (a) VMM is supported AND (b) the verdict says remap AND (c) the self-test
// passes; otherwise pointer_table where the backend has that path, else copy. `why` (optional) receives the one-line
// reason the load prints after the binding.
inline Binding choose(DeviceFacts facts, RemapVerdict verdict, bool selftest_ok, const char** why = nullptr) {
    auto set = [&](const char* s) {
        if (why != nullptr) *why = s;
    };
    const bool pt = has_pointer_table_path(facts.backend, facts.os);
    if (!facts.vmm_supported) {
        // (a) fails: no remap is possible on this device.
        if (pt) {
            set("no VMM support on this device; pointer table");
            return Binding::pointer_table;
        }
        set("no VMM support; copy-into-slot (Q11)");
        return Binding::copy;
    }
    // (a) holds. (b): the compiled verdict.
    if (verdict != RemapVerdict::ok) {
        if (pt) {
            set(verdict == RemapVerdict::fail ? "P2.5 verdict: remap fails the bar; pointer table (D-025)"
                                              : "P2.5 verdict unknown; pointer table until measured");
            return Binding::pointer_table;
        }
        set("no pointer-table path on this backend; copy-into-slot (Q11)");
        return Binding::copy;
    }
    // (a) + (b) hold. (c): the self-test.
    if (!selftest_ok) {
        if (pt) {
            set("the load self-test failed; pointer table");
            return Binding::pointer_table;
        }
        set("the load self-test failed; copy-into-slot (Q11)");
        return Binding::copy;
    }
    set("VMM supported, P2.5 verdict remap, self-test passed");
    return Binding::remap;
}

}  // namespace saguaro::mem