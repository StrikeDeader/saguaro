// models/qfn/qfn_kv_room.hpp - the elastic K/V (--kv-grow): the K/V holds VRAM for the cells the chats reach, the expert
// cache gives it room and takes it back.  Moved word for word out of generate.cpp's main(); saguaro-qfn and the model
// host run the same.  One card (the stages of a layer split have their own, in the serve loop).
#pragma once

#include "qfn_engine.hpp"   // LoadState, Drive
#include "saguaro_qfn/core/slot_give_guard.hpp"
#include "saguaro_qfn/core/vmm.hpp"

#include <cuda_runtime.h>

#include <functional>

namespace saguaro::model::qfn {

class KvRoom {
public:
    // The members are main()'s locals under their old names.
    explicit KvRoom(LoadState& ls);

    bool on() const { return kvg.on; }
    int64_t cells() const { return kvg.cells; }
    // Slots [0, top) may give room: `top` is where the prompt path's loan begins (or the cache's end).
    void start(int64_t top);
    // Room for `cells` cells (rounded up to a step).  `quiesce` must leave nothing running on the device and land the
    // adaptive tier's swaps.
    bool ensure(int64_t cells, const std::function<void()>& quiesce);
    // Gives back what `cells` (and `hold`, the longest parked chat's cells) do not need; on a quiet device.
    bool trim(int64_t cells, int64_t hold);

    // P124e (round 10, manager card): SAGUARO_DEBUG_SLOT_GUARD=1 (core/slot_give_guard.hpp).  The two providers
    // are set where their data exists (guard_loans where pf_parts has its lend lines, guard_regions with gv);
    // every give path calls them when the guard is on.  They read LIVE state: kvg.lo/top, gv.lo/top, first_now.
    std::function<std::vector<strata::core::GiveLoan>(const void*)> guard_loans;
    std::function<std::vector<strata::core::GiveRegion>(const void*)> guard_regions;
    struct KvGrow {
        bool on = false;
        int64_t top = 0, lo = 0;          // slots [lo, top) hold no expert; their whole chunks may be with the K/V
        int64_t floor = 128;              // the cache keeps at least these slots
        int64_t step = 8192;              // the K/V grows in whole steps of cells
        int64_t cells = 0;                // what every K/V pool holds now
        std::vector<strata::core::VmmChunk> spare;   // out of the cache, not (yet) in the K/V
        int64_t grows = 0, trims = 0, fresh = 0, evicted = 0, refilled = 0;
    } kvg;

private:
    cudaError_t res_put(int32_t* dst);

    strata::config::Options& o;
    const strata::core::ModelGeometry& g;
    strata::core::ExpertSource* const& srcp;
    strata::core::ExpertCache& xcache;
    std::vector<int32_t>& host_res;
    int32_t* const& d_res;
    Drive& drive;
    std::vector<std::pair<int32_t, int32_t>>& profile;
};

}  // namespace saguaro::model::qfn
