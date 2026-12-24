// runtime/mem/mac_pressure_mac.hpp - the Mac sampler's declaration (MU-3, 1.4 P3 item 19;
// ref/DESIGN-metal-unify.md 4's "macOS pressure", ref/SPEC-saguaro.md MEM-9, MEM-14).
//
// The sampler PressureMonitor::Samplers::mac runs on a Mac: the thin adapter's one entry point.
// The Apple API calls live ONLY in runtime/mem/platform/mac/mac_pressure.cpp; every decision is the
// pure code in saguaro/mem/mac_pressure.hpp (Linux-tested by mac_pressure_test over recorded
// Mac-like samples). Declared only on Apple builds - the Linux tree never sees the symbol.
#pragma once

#if defined(__APPLE__)

#include "saguaro/mem/mac_pressure.hpp"

#include <cstdint>

namespace saguaro::mem {

// One sample of macOS's memory state, read fresh (no caching: the pressure thread beats at 1 Hz,
// and window.cpp's 0.5 s cache was a per-window decode-loop artifact, W:3325-3331). `pool_used` is
// the caller's figure for the engine's unified-pool bytes in use now (the critical give's basis -
// the Metal side's arena/footprint); everything else is read here, through
// runtime/mem/platform/mac/mac_memory.hpp's samplers (MU-5: one reader per fact). See
// mac_pressure.cpp for the six reads and what the Mac build must check.
MacUseFigures mac_sample_pressure(uint64_t pool_used);

}  // namespace saguaro::mem

#endif  // defined(__APPLE__)