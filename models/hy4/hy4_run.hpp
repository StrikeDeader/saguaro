// models/hy4/hy4_run.hpp - one call of the engine over one conversation's parts.  (A template over the engine: the CPU
// test runs it with a made-up one.)
#pragma once

#include "hy4/hy4_spec.hpp"

#include <span>
#include <string>

namespace saguaro::model::hy4fam {

// Tokens of one conversation at row.pos, the last one's logits into `logits` (null: nobody samples them).
// A failed call leaves the conversation at row.pos: the tail stays the one before row.pos, and the rows written from
// row.pos on are written again by the next call there.  So the tail is written only once the card has finished: a tail
// ahead of the position would give the same call, made again, another n-gram history.  (The host drops a chat whose call
// failed: host_loop.cpp's fail(..., true).)
template <class Engine>
Status run_row(Engine& engine, const ::hy4::StateShape& shape, const SeqView& row, std::span<const int32_t> ids, float* logits) {
    if (row.kv.parts.size() != (size_t) kParts) return Status::fail("hy4: the call names no conversation memory");
    const PartRegion &lat = row.kv.parts[kLatent].vram, &pool = row.kv.parts[kPool].vram;
    const PartRegion &rings = row.kv.parts[kRings].vram, &tail = row.kv.parts[kTail].host;
    const int64_t end = row.pos + (int64_t) ids.size();
    if (lat.cells != pool.cells || end > lat.cells || tail.base == nullptr || tail.bytes < ::hy4::kStateTail * sizeof(int32_t))
        return Status::fail("hy4: positions up to " + std::to_string(end) + " do not fit the conversation's memory (" +
                            std::to_string(lat.cells) + " positions)");
    int32_t* const t = (int32_t*) tail.base;
    ::hy4::StateView v;
    v.latent = (uint8_t*) lat.base;
    v.pool = (uint8_t*) pool.base;
    v.rings = (uint8_t*) rings.base;
    v.latent_bytes = lat.bytes;
    v.pool_bytes = pool.bytes;
    v.rings_bytes = rings.bytes;
    v.tail = t;
    v.cells = lat.cells;
    std::string e;
    if (!::hy4::state_holds(shape, v, row.pos, e) || !engine.bind_state(v, row.pos, e)) return Status::fail("hy4: " + e);
    const bool ran = engine.forward(ids.data(), (int) ids.size(), row.pos, logits ? 1 : 0, logits, e);
    std::string se;   // (also after a failure: the host may free the memory)
    const bool settled = engine.settle(se);
    if (!ran || !settled) return Status::fail("hy4: " + (ran ? se : e));
    ::hy4::tail_put(t, row.pos, ids.data(), ids.size());
    return {};
}

}  // namespace saguaro::model::hy4fam
