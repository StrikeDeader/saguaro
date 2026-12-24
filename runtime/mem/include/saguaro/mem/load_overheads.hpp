// runtime/mem/load_overheads.hpp - the named overheads measured at load (p2-overheads, PLAN-migration P2 item 2,
// ref/DECISIONS.md D-007, ref/ARCH-saguaro.md 14; SPEC MEM-3).
//
// At load the engine wraps each of its load steps - the CUDA/HIP context creation, the cuBLAS/hipBLASLt
// workspaces, the graph pools, NCCL/RCCL, the vision tower, the drafter - in one OverheadMeter::begin/end
// pair. The meter reads the device's free bytes before and after the step (Backend::mem_get_info, the
// same source the MEM-3 reconcile uses) and records the delta into the Ledger under the step's name
// (Ledger::note_overhead), owner-tagged through the fixed Owner set. Observe-only in P2: nothing in the
// engines calls the meter yet (the Ledger's engine wiring is PLAN-migration P2 item 4); the CPU unit test
// runs the whole measurement path against a fake backend (no GPU).
//
// The delta is clamped at zero: free bytes that GROW inside a step are another process releasing memory,
// not our overhead (MEM-3 compares against this process's own use, never the card's free memory), and the
// named row is still kept - measured, nothing observed. A failed mem_get_info records nothing rather than
// a wrong number: the window is spent, the step unmeasured.
#pragma once

#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/types.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace saguaro::mem {

// The named overheads of D-007 / MEM-3, in the engine's load order. Each kind is one load step: the
// meter measures the free-memory delta around it and the Ledger keeps it under the kind's name.
enum class OverheadKind : uint8_t {
    driver_context = 0,   // the CUDA / HIP context creation delta
    blas_ws,              // the cuBLAS / hipBLASLt workspaces
    graph_pool,           // the CUDA / HIP graph memory pools
    comm,                 // the NCCL / RCCL buffers
    vision_tower,         // the vision tower's runtime (MEM-12, D-012)
    drafter,              // the drafter model
    kOverheadKindCount
};

inline bool overhead_kind_valid(OverheadKind kind) {
    return static_cast<size_t>(kind) < static_cast<size_t>(OverheadKind::kOverheadKindCount);
}

// The name the Ledger keeps the overhead under (the reconcile report and the /metrics label read it).
inline const char* overhead_name(OverheadKind kind) {
    static constexpr const char* kNames[] = {
        "driver_context", "blas_ws", "graph_pool", "comm", "vision_tower", "drafter",
    };
    static_assert(sizeof(kNames) / sizeof(kNames[0]) == static_cast<size_t>(OverheadKind::kOverheadKindCount));
    return overhead_kind_valid(kind) ? kNames[static_cast<size_t>(kind)] : "??";
}

// The owner tag of the kind, from the fixed Owner set (MEM-1). The drafter has no owner of its own in
// the fixed set: it is charged to Owner::other and told apart by its name, the way the table keeps it.
inline Owner overhead_owner(OverheadKind kind) {
    switch (kind) {
        case OverheadKind::driver_context: return Owner::driver;
        case OverheadKind::blas_ws: return Owner::blas_ws;
        case OverheadKind::graph_pool: return Owner::graph_pool;
        case OverheadKind::comm: return Owner::comm;
        case OverheadKind::vision_tower: return Owner::vision;
        case OverheadKind::drafter: return Owner::other;
        case OverheadKind::kOverheadKindCount: break;
    }
    return Owner::other;
}

// One measured overhead: the step's kind, the device it was measured on, the clamped delta in bytes.
struct OverheadSample {
    OverheadKind kind = OverheadKind::driver_context;
    int dev = kNoDevice;
    uint64_t bytes = 0;
};

// The load-time meter. One window per device at a time: begin(dev) snapshots the device's free bytes,
// the engine runs its load step, end(dev, kind) reads them again and records the delta. Windows on
// different devices are independent (the engine loads its cards one step at a time, but a window left
// open on dev 0 never disturbs dev 1's).
class OverheadMeter {
public:
    OverheadMeter(Ledger& ledger, Backend& backend) : ledger_(ledger), backend_(backend) {}

    OverheadMeter(const OverheadMeter&) = delete;
    OverheadMeter& operator=(const OverheadMeter&) = delete;

    // Open a window on `dev`: snapshot its free bytes. A second begin() on the same device replaces the
    // snapshot (the engine measures one step per window; a replaced window is a step that never ended).
    // A failed mem_get_info opens nothing: any stale window on the device is spent.
    bool begin(int dev) {
        size_t free_bytes = 0, total_bytes = 0;
        if (backend_.mem_get_info(dev, &free_bytes, &total_bytes) != BackendError::ok) {
            baselines_.erase(dev);
            return false;
        }
        baselines_[dev] = free_bytes;
        return true;
    }

    // Close the window on `dev` and record the step: delta = free-before - free-after, clamped at zero
    // (free bytes that grew are a foreign release, not our overhead), into the Ledger under the kind's
    // name. A failed mem_get_info records nothing - the window is spent either way, so a later end()
    // cannot measure across two steps. An invalid kind is a programming error: refused, window kept.
    bool end(int dev, OverheadKind kind) {
        if (!overhead_kind_valid(kind)) return false;
        auto it = baselines_.find(dev);
        if (it == baselines_.end()) return false;
        size_t free_bytes = 0, total_bytes = 0;
        if (backend_.mem_get_info(dev, &free_bytes, &total_bytes) != BackendError::ok) {
            baselines_.erase(it);
            return false;
        }
        uint64_t before = it->second;
        uint64_t after = free_bytes;
        uint64_t bytes = after < before ? before - after : 0;
        baselines_.erase(it);
        ledger_.note_overhead(Where::device, dev, overhead_name(kind), bytes);
        samples_.push_back(OverheadSample{kind, dev, bytes});
        return true;
    }

    // The measured samples, in the order the windows closed.
    const std::vector<OverheadSample>& samples() const { return samples_; }

    // The log table at load: one line per measured overhead (device, name, owner, MiB) and the total.
    // The engine prints it on its load line's side; the figures are the named overheads D-007 subtracts.
    std::string load_table() const {
        std::string out = "mem overheads at load:\n";
        char line[192];
        uint64_t total = 0;
        for (const OverheadSample& s : samples_) {
            total += s.bytes;
            std::snprintf(line, sizeof(line), "  dev %d  %s  owner=%s  %.1f MiB\n", s.dev,
                          overhead_name(s.kind), owner_name(overhead_owner(s.kind)),
                          static_cast<double>(s.bytes) / (1024.0 * 1024.0));
            out += line;
        }
        std::snprintf(line, sizeof(line), "  total  %.1f MiB\n",
                      static_cast<double>(total) / (1024.0 * 1024.0));
        out += line;
        return out;
    }

private:
    Ledger& ledger_;
    Backend& backend_;
    std::map<int, uint64_t> baselines_;
    std::vector<OverheadSample> samples_;
};

}  // namespace saguaro::mem