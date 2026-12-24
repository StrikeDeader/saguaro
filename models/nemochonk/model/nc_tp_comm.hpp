// models/nemochonk/model/nc_tp_comm.hpp - the family's TP group Comm (PLAN-nc-speed-ep's "TP2 within each
// pair"): the all-reduce a sub-layer's row-parallel output runs (after the mixer's o_proj, after the dense
// FFN's down), behind the runtime's exec::Comm - a port of gl-speed-tp's GlmTpComm (saguaro/q1-gl-speed-tp:
// models/glimmer/kernels/glm_tp_comm.hpp, the protocol its header notes quote: ik2's tp_push / tp_reduce
// split and DS4's ArGroup flag shape, D-043's "nothing lifted").  The link shapes are the family's two per
// pair (exec::choose's pick_comm names them from the same facts): PeerComm's - a partial is one peer copy
// into the receiver's per-source slot within a socket pair; HostBounceComm's - chunked through pinned host
// slots across sockets or without P2P (comm_impl.hpp's HostBounceComm staging, mangonel's 2+2).  A Peer
// kind the device layer says has no P2P downgrades to the bounce, per pair (glm_tp_comm.hpp:100-106's
// fallback).
//
// The protocol is GlmTpComm's, verb for verb (glm_tp_comm.hpp:1-37's note):
//   * every member pushes its partial into EVERY other member's receive slot for it - recv[slot][from],
//     slot = seq % slots (two slots by parity: ik2's rule, a copy into a peer's slot k % 2 follows that
//     peer's add of sum k - 2, so no slot is rewritten before it has landed);
//   * delivery is a seq flag per (member, slot) in host-visible memory (DS4's ArGroup shape): a member
//     stamps its own row after its pushes have landed (its stream synced), and every reader polls the
//     others' rows >= seq;
//   * the sum runs in MEMBER ORDER (ops::tp_sum_f32, the family's one body both backends run) - the order
//     fixed, so every member lands the same bits and the replicated parts (the residual streams, the norms)
//     stay identical (ik2's invariant).  F32 partials only: the family's activations are f32 end to end
//     (nc_model.cpp's streams), so unlike GlmTpComm this Comm refuses every other dtype before a byte
//     moves - a late refusal would leave the group's flags and slots mid-sum (glm_tp_comm.hpp:170-173).
//
// The collective is two phases, as GlmTpComm runs it (glm_tp_comm.hpp:163,198): push_reduce moves the
// partial and stamps the flag, complete_reduce waits for the peers and sums.  all_reduce (the exec::Comm
// verb) is the two back to back for the one-call case; the phases are public so a driver - and the
// single-threaded CPU test's fake, where every member is one thread - can push for the whole group before
// any completes, which is the concurrency the real per-card streams give for free.  One reduce is
// outstanding per member at a time (glm_tp_comm.hpp:167's rule).
//
// A stalled member never hangs a step (D-054, glm_tp_comm.hpp:33-35): the wait is a bounded poll budget
// (stall_polls); on exhaustion the Comm logs one line per stalled member and refuses (false - the caller's
// refusal, PLAT-5).  The flags buffer is the caller's (zeroed at init, DS4's "all flags to first_seq - 1");
// on a real box across sockets it is host-mapped per DS4's HostReducer and the device-side ordering
// (fences, events) is the engine's / P9's wiring - this header owns the protocol, the slots, the sums and
// the refusal, not the driver's fences.
//
// The split arithmetic beside it (NcTpPlan below) is this family's cut of one layer's weights over the
// group - glm_tp.hpp's plan (saguaro/q1-gl-speed-tp:models/glimmer/kernels/glm_tp.hpp:36-104) read against
// NemoChonk's geometry (tools/nemochonk/geometry.py, kernels/gdp.hpp:11-17): the GDP mixer's q/k/v/beta/
// alpha/gate cut by head (the k/v weights carry r = 3 householder copies, so the member's rows are r whole
// segments of heads_local * dim rows, one per copy - glm_tp.hpp:38's rule "a head is NEVER cut, only
// replicated whole" read per copy), the mixer's o and the dense FFN's down cut by input column (row
// parallel, the partial sums this Comm reduces), the FFN's up cut by intermediate row (column parallel).
// The head's vocab split rides the same group when it lands (glm_tp.hpp:63-71's shape).
#pragma once

#include "nemochonk/model/nc_ops.hpp"

#include "saguaro/exec/comm.hpp"
#include "saguaro/exec/comm_impl.hpp"

#include <atomic>
#include <cstdio>
#include <cstdint>
#include <vector>

namespace nemochonk::model {

/// The largest TP group (ik2's kTpMax's bound, glm_tp.hpp:29's kGlmTpMax; the Comm's by-value parts array
/// is sized to it).
inline constexpr int kNcTpMax = 8;

/// The model's geometry the split reads (NemoChonk Nano: h = 24 GDP heads of d = 128 / v = 64, r = 3;
/// DSA: nh query heads of hd, the MQA K/V head whole and replicated; the dense FFN's ff; the hidden E).
struct NcTpGeom {
    int64_t h = 0;   ///< heads: the GDP mixer's q/k/v head count, the DSA layer's query head count
    int64_t r = 0;   ///< the GDP householder copies (0: none - the DSA layer's k/v carry no copies)
    int64_t d = 0;   ///< the qk head dim (the state's contracted axis, gdp.hpp:30)
    int64_t v = 0;   ///< the v head dim (the state's fast axis)
    int64_t ff = 0;  ///< the dense FFN's / MoE's intermediate width (0: no dense FFN on the layer)
    int64_t E = 0;   ///< the hidden width (the partial sums' width)
};

/// One member's cut of one layer (glm_tp.hpp:41-60's GlmTpPlan, read for this family's weights).
struct NcTpPlan {
    int64_t tp = 0, rank = 0;
    // the attention's head cut: the member's heads [h0, h0 + heads_local) of h, contiguous
    int64_t h0 = 0, heads_local = 0;
    // the GDP k/v weights' rows: r whole segments (one per householder copy), each heads_local * dim rows;
    // segment rr covers rows [(rr * h + h0) * dim, + heads_local * dim) - the stride between segments is
    // h * dim (k) / h * v (v), gdp.hpp:14's column order read
    int64_t kv_segs = 0;        ///< r (0: the DSA layer - its MQA k/v head is whole, never cut)
    int64_t kv_seg_rows = 0;    ///< heads_local * d (k) - the caller pairs it with h * d / h * v per weight
    // the row-parallel outputs' input cut: the member's o_proj input columns are its heads' v rows
    // [h0 * v, (h0 + heads_local) * v); the dense FFN's down input columns are [f0, f0 + f_n)
    int64_t o_col0 = 0, o_cols = 0;   ///< h0 * v, heads_local * v
    int64_t f0 = 0, f_n = 0;          ///< the FFN up's rows / the down's input columns
};

namespace nc_tp_detail {
inline bool plan_ok(const NcTpGeom& g, int64_t tp, int64_t rank) {
    if (tp < 1 || tp > kNcTpMax || rank < 0 || rank >= tp) return false;
    if (g.h <= 0 || g.d <= 0 || g.v <= 0 || g.E <= 0) return false;
    if (g.h % tp != 0) return false;
    if (g.ff < 0 || (g.ff > 0 && g.ff % tp != 0)) return false;
    return true;
}
}  // namespace nc_tp_detail

/// The member's plan, or false when the cut is not whole: rank outside [0, tp), tp outside [1, kNcTpMax],
/// a zero / negative geometry field, h % tp or (ff present and) ff % tp nonzero (glm_tp.hpp:86-91's
/// refusal shape; the caller reports, PLAT-5 - nothing here throws).
inline bool nc_tp_plan(const NcTpGeom& g, int64_t tp, int64_t rank, NcTpPlan* out) {
    if (out == nullptr || !nc_tp_detail::plan_ok(g, tp, rank)) return false;
    NcTpPlan& p = *out;
    p.tp = tp;
    p.rank = rank;
    p.heads_local = g.h / tp;
    p.h0 = rank * p.heads_local;
    p.kv_segs = g.r;
    p.kv_seg_rows = p.heads_local * g.d;
    p.o_col0 = p.h0 * g.v;
    p.o_cols = p.heads_local * g.v;
    p.f_n = g.ff / tp;
    p.f0 = rank * p.f_n;
    return true;
}

/// What the Comm builds from (GlmTpCommConfig's shape, glm_tp_comm.hpp:56-77).
struct NcTpCommConfig {
    int rank = -1;
    int size = 1;
    std::vector<int> devs;                      ///< [size] the group's device ids; devs[rank] is this member's
    std::vector<saguaro::exec::CommKind> links; ///< [size] the per-peer link kind (links[rank] ignored); a Peer
                                                ///< kind the device layer says has no P2P downgrades to the
                                                ///< bounce (the constructor's fallback, per pair)
    saguaro::exec::DeviceApi* devices = nullptr; ///< the copies + the pins (nc_device_api(); a CPU test's fake)
    void* recv = nullptr;                        ///< this member's slots: recv[slot * size + from], each max_bytes
    void** peers_recv = nullptr;                 ///< [size] every member's slot array, same layout - unified
                                                 ///< addressing (peer access enabled, the probe's job)
    uint64_t* flags = nullptr;                   ///< host-visible [size][slots]: flags[from * slots + slot] is
                                                 ///< the seq that member's push of that slot delivered
                                                 ///< (zeroed at init)
    int64_t max_bytes = 0;                       ///< one receive slot's capacity
    int slots = 2;                               ///< the parity depth (ik2's two-slot rule)
    size_t bounce_chunk_bytes = 8ull << 20;      ///< the bounce ring's slot size (CommConfig's figure)
    size_t bounce_ring_slots = 2;                ///< the ring's depth (ping-pong)
    int64_t stall_polls = 1024;                  ///< the bounded wait budget before a stalled member is refused
};

/// One member of a TP group's Comm (glm_tp_comm.hpp:79's GlmTpComm, ported).  size == 1 is the one-card
/// case (NullComm's own); the verbs otherwise answer false while invalid.
class NcTpComm final : public saguaro::exec::Comm {
public:
    explicit NcTpComm(const NcTpCommConfig& cfg) {
        using saguaro::exec::CommKind;
        if (cfg.rank < 0 || cfg.size < 1 || cfg.size > kNcTpMax) return;
        if ((int) cfg.devs.size() != cfg.size || (int) cfg.links.size() != cfg.size) return;
        if (cfg.max_bytes <= 0 || cfg.stall_polls < 1) return;
        if (cfg.size > 1 && cfg.slots < 2) return;   // the parity rule needs two slots (glm_tp_comm.hpp:74)
        slots_ = cfg.slots < 1 ? 1 : cfg.slots;
        rank_ = cfg.rank;
        size_ = cfg.size;
        max_bytes_ = (size_t) cfg.max_bytes;
        stall_polls_ = cfg.stall_polls;
        chunk_ = cfg.bounce_chunk_bytes;
        ring_slots_ = cfg.bounce_ring_slots < 1 ? 1 : cfg.bounce_ring_slots;
        devs_ = cfg.devs;
        links_ = cfg.links;
        devices_ = cfg.devices;
        recv_ = cfg.recv;
        peers_recv_ = cfg.peers_recv;
        flags_ = cfg.flags;
        if (size_ == 1) {
            valid_ = true;
            return;
        }
        if (devices_ == nullptr || recv_ == nullptr || peers_recv_ == nullptr || flags_ == nullptr) return;
        for (int j = 0; j < size_; ++j)
            if (peers_recv_[j] == nullptr) return;
        // the per-pair fallback: a Peer kind without P2P is the bounce (glm_tp_comm.hpp:100-106)
        bool bounce = false;
        for (int j = 0; j < size_; ++j) {
            if (j == rank_) continue;
            if (links_[j] != CommKind::Peer && links_[j] != CommKind::HostBounce) return;
            if (links_[j] == CommKind::Peer && !devices_->can_access_peer(devs_[rank_], devs_[j]))
                links_[j] = CommKind::HostBounce;
            if (links_[j] == CommKind::HostBounce) bounce = true;
        }
        if (bounce) {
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
    ~NcTpComm() override {
        for (void* sl : ring_)
            if (sl != nullptr) devices_->host_unpin(sl);
    }
    NcTpComm(const NcTpComm&) = delete;
    NcTpComm& operator=(const NcTpComm&) = delete;

    saguaro::exec::CommKind kind() const override {
        using saguaro::exec::CommKind;
        if (size_ == 1) return CommKind::None;
        for (int j = 0; j < size_; ++j)
            if (j != rank_ && links_[j] == CommKind::HostBounce) return CommKind::HostBounce;
        return CommKind::Peer;
    }
    bool valid() const { return valid_; }
    int rank() const { return rank_; }
    int size() const { return size_; }
    uint64_t seq() const { return seq_; }
    /// The payload's bytes moved so far (the booking's figure, NcHandoff's moved()'s shape).
    size_t moved() const { return moved_; }

    /// This member's partial -> the group's sum, in place, in member order (the verbs' contract: true
    /// when THIS link carried the op).  false on a refusal: an invalid Comm, a dtype or a size the
    /// slots do not carry, a link that refused, or a stalled member (logged, D-054 - never a hang).
    bool all_reduce(saguaro::exec::Stream s, saguaro::exec::Buffer buf, size_t bytes,
                    saguaro::exec::DType dt) override {
        if (!push_reduce(s, buf, bytes, dt)) return false;
        return complete_reduce(s, buf);
    }

    /// Phase 1: this member's partial out to every peer's receive slot for it, then the flag stamped
    /// (the stream synced first, so the stamp says the pushes have landed; glm_tp_comm.hpp:163-196).
    /// `buf` holds the partial; the pending reduce's seq / slot / width are kept for complete_reduce.
    bool push_reduce(saguaro::exec::Stream s, saguaro::exec::Buffer buf, size_t bytes,
                     saguaro::exec::DType dt) {
        if (!valid_) return false;
        if (size_ == 1) return true;   // a group of one has nothing to move (NullComm's case)
        if (pending_) return false;    // one outstanding reduce per member (the header's note)
        if (buf == nullptr) return false;
        // the sums carry F32 only (this family's activations are f32 - the header's note); anything else
        // is refused before a byte moves
        if (dt != saguaro::exec::DType::Float32) return false;
        const size_t per = saguaro::exec::dtype_bytes(dt);
        if (per == 0 || bytes % per != 0 || bytes > (size_t) max_bytes_) return false;
        if (bytes == 0) {
            pending_ = true;
            pending_bytes_ = 0;
            return true;
        }
        const uint64_t seq = ++seq_;
        const int slot = (int) (seq % (uint64_t) slots_);
        for (int j = 0; j < size_; ++j) {
            if (j == rank_) continue;
            if (!push(s, j, buf, bytes, slot)) return false;
        }
        // our pushes have landed (the stream's order); the stamp is a store into host-visible memory.
        // Release-ordered: the stamp says the pushes above it have landed, and the peer's acquire load of
        // it pairs with this store (the review's nit: a plain word could be reordered / hoisted)
        devices_->stream_sync(s);
        std::atomic_ref<uint64_t> flags_word(flags_[(size_t) rank_ * (size_t) slots_ + (size_t) slot]);
        flags_word.store(seq, std::memory_order_release);
        moved_ += bytes * (size_t) (size_ - 1);
        pending_slot_ = slot;
        pending_bytes_ = bytes;
        pending_ = true;
        return true;
    }

    /// Phase 2: wait for every peer's flag for the pending reduce (bounded - a stalled member is
    /// refused and logged, D-054, never hung on), then sum the members' partials in member order into
    /// `buf` (the in-place form ik2's tp_reduce runs - p[rank] is x itself; glm_tp_comm.hpp:198-241).
    bool complete_reduce(saguaro::exec::Stream s, saguaro::exec::Buffer buf) {
        if (!valid_) return false;
        if (size_ == 1) return true;
        if (!pending_) return false;
        if (pending_bytes_ == 0) {
            pending_ = false;
            return true;
        }
        if (buf == nullptr) return false;
        const int slot = pending_slot_;
        const uint64_t seq = seq_;   // the pending reduce is the last pushed (one outstanding per member)
        for (int j = 0; j < size_; ++j) {
            if (j == rank_) continue;
            if (!wait_peer(j, slot, seq)) {
                std::fprintf(stderr,
                             "nemochonk tp: member %d stalled: the all-reduce's seq %llu slot %d has not been "
                             "delivered within %lld polls - refused; this step ends with these numbers (D-054)\n",
                             j, (unsigned long long) seq, slot, (long long) stall_polls_);
                pending_ = false;
                return false;
            }
        }
        const size_t per = saguaro::exec::dtype_bytes(saguaro::exec::DType::Float32);
        const int64_t n = (int64_t) (pending_bytes_ / per);
        ops::NcTpPartsF32 parts{};
        for (int j = 0; j < size_; ++j)
            parts.p[j] = j == rank_ ? static_cast<const float*>(buf)
                                    : reinterpret_cast<const float*>(slot_at(slot, j));
        ops::tp_sum_f32(parts, size_, static_cast<float*>(buf), n, s);
        pending_ = false;
        return true;
    }

private:
    char* slot_at(int slot, int from) {
        return static_cast<char*>(recv_) + ((size_t) slot * (size_t) size_ + (size_t) from) * max_bytes_;
    }

    /// One member's partial out to peer j's slot for it: the peer copy (ik2's tp_push) or the chunked
    /// bounce through the pinned ring (HostBounceComm's move shape, the dst an explicit slot;
    /// glm_tp_comm.hpp:246-270).
    bool push(saguaro::exec::Stream s, int j, saguaro::exec::Buffer buf, size_t bytes, int slot) {
        using namespace saguaro::exec;
        char* const dst = static_cast<char*>(peers_recv_[j]) +
                          ((size_t) slot * (size_t) size_ + (size_t) rank_) * max_bytes_;
        const int ld = devs_[rank_], rd = devs_[j];
        if (links_[j] == CommKind::Peer) {
            const bool ok = devices_->copy(dst, rd, buf, ld, bytes, CopyKind::DeviceToDevice, s) == 0;
            return ok;
        }
        const BouncePlan bp = bounce_plan(bytes, chunk_);
        if (bp.chunks == 0) return false;
        for (size_t c = 0; c < bp.chunks; ++c) {
            const size_t off = c * chunk_;
            const size_t len = c + 1 == bp.chunks ? bp.tail_bytes : bp.chunk_bytes;
            void* const sl = ring_[c % ring_.size()];
            if (devices_->copy(sl, -1, static_cast<const char*>(buf) + off, ld, len, CopyKind::DeviceToHost, s) != 0)
                return false;
            if (devices_->copy(dst + off, rd, sl, -1, len, CopyKind::HostToDevice, s) != 0) return false;
        }
        return true;
    }

    /// The bounded wait: the peer's flag row has reached our seq, or the budget is spent (the caller's
    /// refusal - D-054's logged end, never a hang; glm_tp_comm.hpp:275-280).  No sleep here: the budget
    /// is polls, and the real box's device-side wait (fences, events) is the engine's / P9's wiring
    /// around this protocol.  The poll reads the flag atomically (acquire), pairing with the sender's
    /// release store - a plain word's load could be hoisted out of the poll loop in principle (the
    /// review's nit); the host-visible flag itself is the delivery record, not the payload's ordering.
    bool wait_peer(int j, int slot, uint64_t seq) {
        const uint64_t* const f = flags_ + (size_t) j * (size_t) slots_ + (size_t) slot;
        for (int64_t t = 0; t < stall_polls_; ++t)
            if (std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(f)).load(std::memory_order_acquire) >= seq)
                return true;
        return false;
    }

    int rank_ = 0;
    int size_ = 1;
    int slots_ = 2;
    int64_t max_bytes_ = 0;
    int64_t stall_polls_ = 0;
    size_t chunk_ = 0;
    size_t ring_slots_ = 0;
    uint64_t seq_ = 0;
    size_t moved_ = 0;
    bool valid_ = false;
    bool pending_ = false;
    int pending_slot_ = 0;
    size_t pending_bytes_ = 0;
    std::vector<int> devs_;
    std::vector<saguaro::exec::CommKind> links_;
    saguaro::exec::DeviceApi* devices_ = nullptr;
    void* recv_ = nullptr;
    void** peers_recv_ = nullptr;
    uint64_t* flags_ = nullptr;
    std::vector<void*> ring_;
};

}  // namespace nemochonk::model