// runtime/exec/include/saguaro/exec/comm.hpp - exec::Comm: one interface, the implementations chosen per
// link (PLAN-migration P9 item 2; ARCH 6's `class Comm`).  The verbs a step's traffic needs: all-reduce and
// all-gather over a group (the TP / EP collectives), and send / recv of a buffer between two cards (the
// stage hand-off, the peer expert tier) - every one on a stream.  The implementations (comm_impl.hpp):
// NcclComm over NCCL (CUDA) / RCCL (HIP) for the collectives, PeerComm over cudaMemcpyPeerAsync /
// hipMemcpyPeerAsync where cudaDeviceCanAccessPeer says the pair has P2P, HostBounceComm through pinned
// host staging across sockets or without P2P, and NullComm for the one-card case (ARCH 6: "Metal: single
// device, no Comm"; mortar's 9070 XT).
//
// exec::choose picks one per card pair: pick_comm() below reads the same LinkFacts the chooser reads -
// NVLink where the matrix shows it, P2P where the pair measures it, the host bounce otherwise - and the
// plan's StagePlan already carries the per-stage within / hand-off kind, so the implementations are picked
// up per step without re-choosing (plan.hpp's header).  No engine switches to a Comm here: P9 item 3 does,
// one engine at a time, each only where its G3 is at least today's speed (ARCH 6).
//
// The handles are ARCH 6's gpu::Stream / Buffer in all but name: the gpu:: runtime (P3/P4) has not landed
// yet, so both are the opaque device handles the device layer (device_api.hpp) carries.  When gpu::Stream
// arrives these aliases become its types and nothing else changes.
#pragma once

#include <cstddef>

#include "saguaro/exec/choose.hpp"
#include "saguaro/exec/facts.hpp"

namespace saguaro::exec {

/// A stream and a device buffer, as opaque handles until the gpu:: runtime (P3/P4) lands (the header's note).
using Stream = void*;
using Buffer = void*;

/// The activation dtype a collective reduces / gathers.  The values are NCCL's own numbering
/// (ncclInt8 = 0 .. ncclBfloat16 = 9), so a backend passes them straight to ncclAllReduce / ncclAllGather
/// and the RCCL build (the same API) needs no translation.
enum class DType : int {
    Int8 = 0,
    Uint8 = 1,
    Int32 = 2,
    Uint32 = 3,
    Int64 = 4,
    Uint64 = 5,
    Float16 = 6,
    Float32 = 7,
    Float64 = 8,
    BFloat16 = 9,
};

/// The dtype's bytes per element (0 for an unknown value - the caller's figures, never a guess here).
inline constexpr size_t dtype_bytes(DType t) {
    switch (t) {
        case DType::Int8:
        case DType::Uint8:
            return 1;
        case DType::Int32:
        case DType::Uint32:
        case DType::Float16:
        case DType::BFloat16:
            return 2;
        case DType::Int64:
        case DType::Uint64:
        case DType::Float32:
            return 4;
        case DType::Float64:
            return 8;
    }
    return 0;
}

/// One link's Comm (ARCH 6: "one interface; implementations chosen per link").  Every verb returns true
/// when THIS link carried the op and false when the op is not this link's - PeerComm and HostBounceComm
/// carry send / recv only (the collectives belong to NCCL/RCCL, ARCH 6), and the caller escalates a false
/// to the plan's next option.  The default answers are the "not mine" ones; each implementation overrides
/// exactly the verbs its link carries.
class Comm {
public:
    virtual ~Comm() = default;

    /// The link kind this Comm is (plan.hpp's CommKind - the plan's StagePlan::within / ::handoff name it).
    virtual CommKind kind() const = 0;

    /// Ring all-reduce of `bytes` at `buf` across the group (the TP collective), on `s`.
    virtual bool all_reduce(Stream s, Buffer buf, size_t bytes, DType dt) {
        (void) s;
        (void) buf;
        (void) bytes;
        (void) dt;
        return false;
    }

    /// All-gather: each card's `send_bytes` at `send` land at every card's `recv` (the EP exchange), on `s`.
    virtual bool all_gather(Stream s, Buffer send, Buffer recv, size_t send_bytes, DType dt) {
        (void) s;
        (void) send;
        (void) recv;
        (void) send_bytes;
        (void) dt;
        return false;
    }

    /// Send `bytes` at `buf` (this card's) to `peer`'s buffer at the same offset, on `s` (the stage
    /// hand-off, the peer tier's expert move).
    virtual bool send(Stream s, int peer, Buffer buf, size_t bytes) {
        (void) s;
        (void) peer;
        (void) buf;
        (void) bytes;
        return false;
    }

    /// Recv `bytes` from `peer`'s buffer at the same offset into `buf` (this card's), on `s`.
    virtual bool recv(Stream s, int peer, Buffer buf, size_t bytes) {
        (void) s;
        (void) peer;
        (void) buf;
        (void) bytes;
        return false;
    }
};

/// The one-card Comm (ARCH 6: "Metal: single device, no Comm"; mortar's 9070 XT): every verb is a no-op
/// that succeeds - a group of one has nothing to move.
class NullComm final : public Comm {
public:
    CommKind kind() const override { return CommKind::None; }
    bool all_reduce(Stream, Buffer, size_t, DType) override { return true; }
    bool all_gather(Stream, Buffer, Buffer, size_t, DType) override { return true; }
    bool send(Stream, int, Buffer, size_t) override { return true; }
    bool recv(Stream, int, Buffer, size_t) override { return true; }
};

/// The per-pair pick (the plan's "exec::choose picks one per card pair"): NVLink where the facts' NVLink
/// matrix shows the pair, P2P where its P2P matrix does, the host bounce otherwise - the same order the
/// chooser's hand-off link takes (choose.hpp's handoff_comm), one step up: the pair's own link, whatever
/// the stage.  a == b is None (a card talks to itself over nothing).
inline CommKind pick_comm(const TopologyFacts& t, int a, int b) {
    if (a == b) return CommKind::None;
    if (detail::pair_bw(t.links.nvlink_gbs, a, b) > 0) return CommKind::Nvlink;
    if (detail::pair_bw(t.links.p2p_gbs, a, b) > 0) return CommKind::Peer;
    return CommKind::HostBounce;
}

}  // namespace saguaro::exec