// src/program/slot_binding.cpp - the binding verdict's table and its start lines (see slot_binding.hpp).
// Pure host logic: the CPU test drives every row without an environment, an engine or a GPU.
#include "slot_binding.hpp"

namespace strata::program::slot_binding {
namespace {

/// The `binding` override's registration (CFG-3: a name, an expiry, a reason).  CB1's A/B knob: one load,
/// one arm at a time, `binding=copy` against the verdict's remap (PLAN-p3-conv-owned-kv item 2).
constexpr const char* kExpiry = "1.5";   // an experiment row lives until 1.5 (CFG-3), then goes or is retried

}  // namespace

const char* mode_name(Mode m) { return m == Mode::kRemap ? "remap" : "copy"; }

const char* backend_name(Backend b) {
    switch (b) {
        case Backend::kCuda: return "CUDA";
        case Backend::kHip: return "HIP";
        case Backend::kMetal: return "Metal";
    }
    return "?";
}

const char* os_name(Os o) {
    switch (o) {
        case Os::kLinux: return "Linux";
        case Os::kWindows: return "Windows";
        case Os::kOther: return "this OS";
    }
    return "?";
}

Mode verdict(Backend b, Os o) {
    // PERF-7's table: remap where the probe's verdict (ARCH 20, REPORT-vmm-remap.md) says so.  Q11 names the
    // copy platforms - Metal and Windows - and the verdict for HIP off the measured runs is pending, so every
    // row but CUDA-on-Linux is copy until a report says otherwise.
    if (b == Backend::kCuda && o == Os::kLinux) return Mode::kRemap;
    return Mode::kCopy;
}

const char* verdict_why(Backend b, Os o) {
    switch (b) {
        case Backend::kCuda:
            if (o == Os::kLinux)
                return "the probe's verdict for CUDA on Linux (PERF-7); a bind is gated per device on the card's "
                       "VMM support and the 10-iteration load self-test (ARCH 5.5)";
            if (o == Os::kWindows)
                return "Windows (WDDM) uses pointer tables until a measured run passes (PERF-7)";
            return "no measured verdict off Linux yet (PERF-7)";
        case Backend::kHip:
            if (o == Os::kWindows)
                return "HIP on Windows uses pointer tables (PERF-7)";
            return "the measured verdict is pending - REPORT-vmm-remap.md is not in this tree";
        case Backend::kMetal:
            return "Metal starts on pointer tables (PERF-7, Q11)";
    }
    return "";
}

Backend host_backend() {
#if defined(SAGUARO_GPU_METAL)
    return Backend::kMetal;
#elif defined(SAGUARO_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
    return Backend::kHip;
#else
    return Backend::kCuda;
#endif
}

Os host_os() {
#if defined(_WIN32)
    return Os::kWindows;
#elif defined(__linux__)
    return Os::kLinux;
#else
    return Os::kOther;
#endif
}

void register_binding() {
    overrides::Registered r;
    r.name = "binding";
    r.values = {"copy", "remap"};
    r.expiry = kExpiry;
    r.why = "the K/V binding arm: remap binds a conversation's own chunks into the row's window at admission "
            "and resume (ARCH 5.5), copy is today's device copy - CB1 A/B's the two in one load "
            "(PLAN-p3-conv-owned-kv)";
    overrides::registry().add(r);
}

Mode choice(const overrides::Parsed& p, Backend b, Os o) {
    for (const auto& e : p.active)
        if (e.name == "binding") return e.value == "remap" ? Mode::kRemap : Mode::kCopy;
    return verdict(b, o);
}

std::vector<std::string> start_lines(const overrides::Parsed& p, Backend b, Os o) {
    const Mode m = choice(p, b, o);
    std::string line = std::string("K/V binding: ") + mode_name(m);
    bool moved = false;
    std::string forced;
    for (const auto& e : p.active)
        if (e.name == "binding") { moved = true; forced = e.value; }
    if (moved) {
        line += std::string(" - SAGUARO_OVERRIDE binding=") + forced + " (the verdict for " + backend_name(b) +
                " on " + os_name(o) + " is " + mode_name(verdict(b, o)) + "; " + verdict_why(b, o) + ")";
    } else {
        line += std::string(" - ") + backend_name(b);
        if (o != Os::kOther || b != Backend::kMetal) line += std::string(" on ") + os_name(o);
        line += std::string(": ") + verdict_why(b, o);
    }
    // REVIEW N1: while the remap arm's bind sites are unwired (PLAN-p3-conv-owned-kv's amendment, 2-wiring),
    // a remap choice is a verdict, not a mover - say so, so the line promises nothing the build does not keep.
    if (m == Mode::kRemap)
        line += "; the remap arm's bind sites are not wired yet (2-wiring): the device copy moves every byte";
    return {line};
}

}  // namespace strata::program::slot_binding
