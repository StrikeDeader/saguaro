// models/glimmer/kernels/glm_handoff.hpp - the family's stage hand-off (GL1.2's TP2 x 2; PLAN-gl-speed-tp's
// "async pushes for the stage hand-off"): the point-to-point push that carries a stage's residual into the
// next stage's cards - on mangonel the one crossing a token makes (TP inside each socket pair, a stage a
// socket, the collectives staying inside the pairs), and under it the layer split's hand-off.  Family-local
// for nemochonk's reason (models/nemochonk/model/nc_comm.hpp's note): exec's send / recv move a buffer to
// "the same offset" on the peer (a symmetric allocation); the hand-off moves between two different buffers,
// one per stage.  The link shapes are the runtime's two (exec::make_comm's per-pair picks, the stage plan's
// handoff CommKind naming them): PeerComm's - one peer copy within a socket pair; HostBounceComm's -
// chunked through a pinned host ring across sockets or without P2P (bounce_plan's arithmetic, the ring's
// ping-pong slots).  A Peer kind the device layer says has no P2P downgrades to the bounce (GlmTpComm's
// fallback, per pair); a None kind (a plan that names no link) takes the device layer's own pick.
//
// The two phases are GlmTpComm's (its header's note - the plan's "async pushes"): push issues the copy /
// the chunks on `s` and keeps the pending transfer; complete waits for it (the stream sync) and drops it.
// A driver pushes for the whole group before any completes - the concurrency the real per-card streams
// give for free, one host thread driving the hand-off; on the null-stream path the CPU / fake device
// layer's copies are synchronous and a card's are ordered on the stream, so complete's sync is what makes
// the landing visible (the device-side fences and events around it are the engine's / P9's wiring, as
// GlmTpComm's header says).  One transfer is outstanding per hand-off at a time, as the Comm's one
// outstanding reduce.
//
// The payload is the stage's whole hand-off in one transfer per destination (PLAN-gl-speed-tp's "fuse ...
// into one transfer": the residual and the normed input staged contiguous on the source, so a token
// crosses the socket once).  The refusals are the caller's (PLAT-5): an invalid config or a ring that will
// not pin leaves the hand-off invalid and every verb false; a refused copy refuses the push.  There are no
// flags to poll and no stall budget - a hand-off has one peer and the stream's order (the bounded-stall
// refusal is the group Comm's, glm_tp_comm.hpp).
#pragma once

#include "saguaro/exec/comm.hpp"
#include "saguaro/exec/comm_impl.hpp"

#include <cstddef>
#include <vector>

namespace glimmer::kernels {

/// What the hand-off builds from: the pair's link kind (the stage plan's handoff), the two device ids,
/// the device layer and the bounce path's shape (GlmTpCommConfig's ring figures).
struct GlmHandoffConfig {
    saguaro::exec::CommKind kind = saguaro::exec::CommKind::None;
    int src = -1;                                  ///< the pushing card (the stage's first member)
    int dst = -1;                                  ///< the receiving card (the next stage's member)
    saguaro::exec::DeviceApi* devices = nullptr;   ///< the copies + the pins (device_api(); a CPU test's fake)
    size_t bounce_chunk_bytes = 8ull << 20;        ///< the bounce ring's slot size (CommConfig's figure)
    size_t bounce_ring_slots = 2;                  ///< the ring's depth (ping-pong)
};

/// One stage boundary's hand-off: src's payload pushed into dst's buffer, in the pair's link shape, in
/// the Comm's two phases.  The copy bytes move (the fake device layer's copies do), so a test's slots and
/// buffers behave like memory the walk can rely on.
class GlmHandoff final {
public:
    explicit GlmHandoff(const GlmHandoffConfig& cfg) {
        using saguaro::exec::CommKind;
        if (cfg.devices == nullptr || cfg.src < 0 || cfg.dst < 0 || cfg.src == cfg.dst) return;
        if (cfg.bounce_chunk_bytes == 0) return;
        devices_ = cfg.devices;
        src_ = cfg.src;
        dst_ = cfg.dst;
        chunk_ = cfg.bounce_chunk_bytes;
        ring_slots_ = cfg.bounce_ring_slots < 1 ? 1 : cfg.bounce_ring_slots;
        // the plan's kind, or the device layer's pick where it names none (exec::pick_comm's order)
        CommKind k = cfg.kind;
        if (k == CommKind::None || k == CommKind::Nvlink)
            k = devices_->can_access_peer(src_, dst_) ? CommKind::Peer : CommKind::HostBounce;
        if (k != CommKind::Peer && k != CommKind::HostBounce) return;
        // the per-pair fallback: a Peer kind without P2P is the bounce (GlmTpComm's one sentence)
        if (k == CommKind::Peer && !devices_->can_access_peer(src_, dst_)) k = CommKind::HostBounce;
        kind_ = k;
        if (kind_ == CommKind::HostBounce) {
            ring_.assign(ring_slots_, nullptr);
            for (void*& sl : ring_) {
                sl = nullptr;
                valid_ = devices_->host_pin(&sl, chunk_) == 0;
                if (!valid_) break;
            }
            if (!valid_) {
                for (void* sl : ring_)
                    if (sl != nullptr) devices_->host_unpin(sl);
                ring_.clear();
                return;
            }
        }
        valid_ = true;
    }
    ~GlmHandoff() {
        for (void* sl : ring_)
            if (sl != nullptr) devices_->host_unpin(sl);
    }
    GlmHandoff(const GlmHandoff&) = delete;
    GlmHandoff& operator=(const GlmHandoff&) = delete;

    saguaro::exec::CommKind kind() const { return kind_; }
    bool valid() const { return valid_; }
    /// The payload's bytes moved so far (NcHandoff's moved(), the booking's figure).
    size_t moved() const { return moved_; }

    /// Phase 1: `src`'s `bytes` out to `dst`'s buffer - one peer copy (Peer) or the chunked bounce
    /// (HostBounce), issued on `s`.  The pending transfer is kept for complete; a second push before it
    /// refuses (the Comm's one-outstanding rule).
    bool push(saguaro::exec::Stream s, void* dst, const void* src, size_t bytes) {
        if (!valid_) return false;
        if (pending_) return false;
        if (dst == nullptr || src == nullptr) return false;
        if (bytes == 0) {
            pending_ = true;
            return true;
        }
        if (kind_ == saguaro::exec::CommKind::Peer) {
            if (devices_->copy(dst, dst_, src, src_, bytes, saguaro::exec::CopyKind::DeviceToDevice, s) != 0)
                return false;
        } else {
            const saguaro::exec::BouncePlan bp = saguaro::exec::bounce_plan(bytes, chunk_);
            if (bp.chunks == 0) return false;
            for (size_t c = 0; c < bp.chunks; ++c) {
                const size_t off = c * chunk_;
                const size_t len = c + 1 == bp.chunks ? bp.tail_bytes : chunk_;
                void* const sl = ring_[c % ring_.size()];
                if (devices_->copy(sl, -1, static_cast<const char*>(src) + off, src_, len,
                                   saguaro::exec::CopyKind::DeviceToHost, s) != 0)
                    return false;
                if (devices_->copy(static_cast<char*>(dst) + off, dst_, sl, -1, len,
                                   saguaro::exec::CopyKind::HostToDevice, s) != 0)
                    return false;
            }
        }
        moved_ += bytes;
        pending_ = true;
        return true;
    }

    /// Phase 2: the pending transfer landed (the stream's order); `s` synced, the pending dropped.
    bool complete(saguaro::exec::Stream s) {
        if (!valid_) return false;
        if (!pending_) return false;
        devices_->stream_sync(s);
        pending_ = false;
        return true;
    }

private:
    saguaro::exec::CommKind kind_ = saguaro::exec::CommKind::None;
    int src_ = -1;
    int dst_ = -1;
    size_t chunk_ = 0;
    size_t ring_slots_ = 0;
    size_t moved_ = 0;
    bool valid_ = false;
    bool pending_ = false;
    saguaro::exec::DeviceApi* devices_ = nullptr;
    std::vector<void*> ring_;
};

}  // namespace glimmer::kernels