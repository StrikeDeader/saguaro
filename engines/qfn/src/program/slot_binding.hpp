// src/program/slot_binding.hpp - which arm moves a conversation's K/V into a row: remap (the conversation's
// own chunks bound into the row's fixed window, ARCH 5.5) or copy (today's device copy).  PLAN-p3-conv-owned-kv
// item 2; ref/SPEC-saguaro.md PERF-7 ("a runtime probe at load picks the binding per device: remap where VMM
// is supported and the load-time self-test passes, device pointer tables otherwise.  Windows (WDDM,
// HIP-Windows) uses pointer tables until a measured run passes"); ref/ARCH-saguaro.md 5.5 and 20.
//
// The verdict is DATA (CFG-2: tuning is data, tables in code), one row per (backend, OS), and the
// SAGUARO_OVERRIDE `binding=copy|remap` moves it for a test load (CFG-4: override wins) - CB1 A/B's the two
// arms in ONE load.  The choice is named at start (ARCH 5.5: "the load line names the choice"; CFG-3: the
// override is printed at start through the overrides module).
//
// Pure host logic: the table, the override application and the start lines take the backend, the OS and the
// parsed overrides as arguments, so the CPU test drives every row without an environment, an engine or a
// GPU.  host_backend()/host_os() read this build's macros and are what generate.cpp passes.
#pragma once

#include "overrides.hpp"

#include <string>
#include <vector>

namespace strata::program::slot_binding {

enum class Backend { kCuda, kHip, kMetal };
enum class Os { kLinux, kWindows, kOther };
/// The two arms: kRemap binds a conversation's own chunks into the row's window at admission and resume
/// (ARCH 5.5, SCHED-3); kCopy is today's device copy (the pointer-table arm's stand-in until the tables land).
enum class Mode { kCopy, kRemap };

const char* mode_name(Mode m);
const char* backend_name(Backend b);
const char* os_name(Os o);

/// The verdict table's row for (backend, OS) - PERF-7, Q11.  remap only where the probe's verdict says so;
/// every other row is copy, with verdict_why() saying which line of the spec it stands on.
Mode verdict(Backend b, Os o);
/// One line saying why the row is what it is, for the load line.
const char* verdict_why(Backend b, Os o);

/// This build's backend and OS (SAGUARO_GPU_METAL; SAGUARO_HIP_GFX906 / __HIP_PLATFORM_AMD__; _WIN32).
Backend host_backend();
Os host_os();

/// Registers the `binding` override (values copy|remap, expiry 1.5, CFG-3) into the overrides registry.
/// Idempotent: the registry replaces a name's registration.
void register_binding();

/// This load's choice: an active `binding` override wins (CFG-4), else the verdict table's row.
Mode choice(const overrides::Parsed& p, Backend b = host_backend(), Os o = host_os());

/// The load lines (ARCH 5.5's "the load line names the choice", at backend granularity until the remap arm
/// lands its per-device VMM check): one line naming the choice, the row it stands on, the override when it
/// moved the choice, and - while the remap arm's bind sites are unwired (the plan's amendment, 2-wiring) -
/// that the device copy still moves every byte, so a remap verdict promises nothing the build does not keep.
std::vector<std::string> start_lines(const overrides::Parsed& p, Backend b = host_backend(), Os o = host_os());

}  // namespace strata::program::slot_binding
