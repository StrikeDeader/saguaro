// engines/qfn/metal/src/engine/kv_grow.hpp - PERF-9 on the Mac (metal-unify Q7 (a): the copy growth moved onto the
// mem thread; the P3 exit's g3-metrics).  The pure half of the window's K/V growth: when a decoding slot starts its
// growth, how far ahead, and what a step that needs more cells does - testable on any host (kv_grow_test.cpp).
//
// THE SHAPE.  The Metal K/V grows by copy (window.cpp's kv_resize: new lazy buffers, the held cells copied, the old
// ones freed).  A decoding slot whose free cells fall under the low-water mark posts the growth to the window's mem
// thread (saguaro::mem::MemWorker): the new buffers are mapped and the cells below the slot's `used` copied there
// while the window keeps decoding into the old ones.  It LANDS between windows on the serve thread (the only place a
// buffer the kernels bind may change): the cells written since the copy began are copied again (the delta - the
// newest cells, and any a rewind rewrote), the buffers swap, the old ones are freed.  A step whose cells do not fit
// and whose growth has not landed waits for it - and that wait is a grow stall; so is a step that has to grow
// synchronously (no growth posted).  A step that finds the growth landed, or room, is not.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::metal_engine {

// The copy's cost: the P3 exit's runs (gate-p3exit run-*/engine.log) grew 65536 -> 131072 cells, 1.16 GB of K/V
// copied, in 119-180 ms on the M2 Max: about 160 ms a GB at worst.  The window keeps a running figure from its own
// copies (kv_copy_ms_per_gb); this is the start.
inline constexpr double kKvCopyMsPerGbStart = 160.0;
// The fastest a slot's `used` can climb while decoding: 41 tok/s measured (Qwen4-35B-A3B, the P3 exit's fresh chat)
// with MTP drafting landing up to ~6 cells a window - 256 cells a second leaves headroom over both.
inline constexpr double kKvDecodeCellsPerSMax = 256.0;
// The lead's safety factor: the copy runs beside the decode on a loaded machine (macOS compressing, the expert
// reads), where the P3 exit saw copies of the same size vary by 1.5x; 4x covers that and a slower SSD-bound period.
inline constexpr double kKvLeadSafety = 4.0;
// The mark's floor and ceiling (cells).  The floor keeps a short slot's mark well clear of one window (MAXT) plus the
// MTP's draft rows; the ceiling keeps a pathological cost figure from turning every window into a growth.
inline constexpr int64_t kKvLowWaterMin = 4096;
inline constexpr int64_t kKvLowWaterMax = 32768;

// The low-water mark, in free cells: the cells the decode can consume while the copy of `used_cells` runs, with the
// safety factor, plus one window (`window_cells`: MAXT - the step that triggers it writes up to that many).
// Example (the worst case on the M2 Max): a slot at 196608 cells growing to 262144 copies 196608 x 17.7 KB = 3.48 GB
// -> 557 ms at 160 ms/GB -> 143 cells at 256 cells/s -> x4 = 570 cells + a window: under the 4096 floor, so the mark
// is 4096 - the copy lands about 16 s of fastest decode before the slot would need it.  A copy measured at 2 s/GB
// (heavy compression) raises it to ~7100 cells.
inline int64_t kv_low_water(int64_t used_cells, double cell_bytes, double ms_per_gb, int window_cells) {
    const double gb = (double) std::max<int64_t>(used_cells, 0) * std::max(cell_bytes, 0.0) / 1e9;
    const double copy_s = gb * std::max(ms_per_gb, 0.0) / 1000.0;
    const double lead = std::ceil(kKvDecodeCellsPerSMax * copy_s * kKvLeadSafety) + (double) std::max(window_cells, 0);
    const int64_t m = (int64_t) std::min(lead, (double) kKvLowWaterMax);
    return std::clamp<int64_t>(m, kKvLowWaterMin, kKvLowWaterMax);
}

// Should a decoding slot post its growth now, and to what capacity (0: not now).  `step`: the growth step (kKvStep,
// the capacity rounds up to it); `max_cells`: the context's cap; a slot already at it never grows.
inline int64_t kv_grow_target(int64_t used, int64_t cap, int64_t max_cells, int64_t low_water, int64_t step) {
    if (cap >= max_cells || step <= 0 || cap - used >= low_water) return 0;
    const int64_t want = used + low_water + 1;
    int64_t to = (want + step - 1) / step * step;
    to = std::max(to, cap + step);
    return std::min(to, max_cells);
}

// What a step that needs `need` cells does, given the slot's capacity and its posted growth (`job_cap` 0: none).
enum class KvStepGrow {
    fits,          // the capacity holds it
    landed,        // the posted growth had finished: it lands now (between windows), no wait
    wait_landing,  // the posted growth covers it but is still copying: the step waits for it - a stall
    grow_now,      // no posted growth covers it: the step grows synchronously - a stall
};
inline KvStepGrow kv_step_grow(int64_t need, int64_t cap, int64_t job_cap, bool job_done) {
    if (need <= cap) return KvStepGrow::fits;
    if (job_cap >= need) return job_done ? KvStepGrow::landed : KvStepGrow::wait_landing;
    return KvStepGrow::grow_now;
}
// The /metrics rule (PERF-9, the manager's decision on the P3 exit): a step that waits on its K/V's growth is a
// stall, whichever thread does the growing.
inline bool kv_step_stalls(KvStepGrow g) { return g == KvStepGrow::wait_landing || g == KvStepGrow::grow_now; }

// A noted trim (Slot::shrink_to) at the step that writes up to `cells`: the capacity it leaves - the noted one or what
// the step needs, whole steps above the first capacity.
inline int64_t kv_trim_cap(int64_t noted, int64_t cells, int64_t first, int64_t step, int64_t max_cells) {
    const int64_t to = std::max(noted, cells);
    return std::min(max_cells, to <= first ? first : (to + step - 1) / step * step);
}

// The running copy cost (ms a GB): the newest copy weighs half.
inline double kv_copy_cost_update(double ms_per_gb, double copy_ms, double gb) {
    if (!(gb > 0.01) || !(copy_ms >= 0.0)) return ms_per_gb;
    return 0.5 * ms_per_gb + 0.5 * (copy_ms / gb);
}

// Where a growth's delta starts when a step posts it.  The snapshot's `k0` cells already count the cells that step is
// about to write (`used` moves before the window runs), so the GPU writes [from, k0) while the mem thread copies them:
// they are copied again at the landing, like the cells of the windows after it.
inline int64_t kv_copy_again_from(int64_t from, int64_t k0) { return std::clamp<int64_t>(from, 0, std::max<int64_t>(k0, 0)); }

// The delta a landing copies again, in one buffer's bytes: the cells [from, upto) of a buffer of `unit` bytes per
// `div` cells (the pooled keys: 512 bytes per 4 cells, plus the 2 blocks the buffers carry), clipped to both sizes.
struct KvSpan {
    uint64_t begin = 0, end = 0;
};
inline KvSpan kv_delta_bytes(int64_t from, int64_t upto, uint64_t unit, int div, uint64_t old_bytes, uint64_t new_bytes) {
    KvSpan s;
    if (upto <= from || div <= 0) return s;
    s.begin = (uint64_t) (from / div) * unit;
    s.end = div == 1 ? (uint64_t) upto * unit : (uint64_t) (upto / div + 2) * unit;
    s.end = std::min(s.end, std::min(old_bytes, new_bytes));
    if (s.begin > s.end) s.begin = s.end;
    return s;
}

}  // namespace strata::metal_engine
