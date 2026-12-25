// runtime/exec/include/saguaro/exec/comm_impl.hpp - exec::Comm's implementations (PLAN-migration P9 item
// 2; ARCH 6's "NcclComm / RcclComm (TP, EP where present), PeerComm (cudaMemcpyPeerAsync / hipMemcpyPeer
// within a socket pair), HostBounceComm (pinned host ring across sockets or without P2P).  Metal: single
// device, no Comm" - which is NullComm, comm.hpp):
//
//   NcclComm        the collectives over NCCL (CUDA) / RCCL (HIP).  RCCL exposes the identical nccl* API,
//                   so ONE backend serves both builds (SAGUARO_EXEC_NCCL); the group's communicator
//                   (ncclCommInitRank and friends) is the engine's load-time job, as enabling peer access
//                   is - the Comm is handed the handle.  The backend is a vtable (NcclBackend) so the CPU
//                   test's fake records the calls; nccl_backend() below is the real one.
//   PeerComm        send / recv between two cards over cudaMemcpyPeerAsync / hipMemcpyPeerAsync, gated on
//                   the device layer's can_access_peer (cudaDeviceCanAccessPeer) - the plan's "where
//                   cudaDeviceCanAccessPeer says yes".  The collectives are not its verbs (false): TP / EP
//                   all-reduce belongs to NCCL/RCCL (ARCH 6).
//   HostBounceComm  send / recv through a pinned host ring, chunked: each chunk goes device -> its slot ->
//                   the peer card, the slots rotating so no chunk's staging is rewritten before it has
//                   landed.  The chunking is pure arithmetic (bounce_plan), which the CPU test pins; the
//                   ring's slots are pinned through the device layer's host_pin (cudaHostAlloc /
//                   hipHostMalloc - peer_experts.cpp's staging shape).
//
// make_comm() is the factory exec::choose's pick feeds: CommKind + the pair + a CommConfig in, the
// implementation out - and where the device layer says the pair has no P2P, the Peer kind falls back to
// the host bounce (the plan's one sentence: "cudaMemcpyPeerAsync/hipMemcpyPeerAsync where
// cudaDeviceCanAccessPeer says yes, host bounce through pinned staging otherwise").  A kind whose layer
// the build lacks (no NCCL, no device layer) answers nullptr: refusing is the caller's (PLAT-5 lives in
// the caller, as in choose).
//
// Addressing: the two cards' buffers are one unified address space - peer access enabled (the probe's
// job, device_api.hpp's header) gives the same pointer on both cards, the way peer_experts.cpp's copies
// and ik2's cudaMemcpyPeerAsync calls use it.  The host side of a bounce copy passes device id -1 (the
// destination or source is the pinned slot, not a card's memory).
#pragma once

#include <memory>
#include <vector>

#include "saguaro/exec/comm.hpp"
#include "saguaro/exec/device_api.hpp"

#if defined(SAGUARO_EXEC_NCCL)
#include <nccl.h>   // global scope, as device_api.hpp's toolkit headers: RCCL provides the same API
#endif

namespace saguaro::exec {

// ---- the collective backend (NCCL on CUDA, RCCL on HIP - one API, one backend) -----------------------------

/// The comm library behind NcclComm, as a vtable (the CPU test's fake records the calls; nccl_backend()
/// below is the real NCCL/RCCL one).  `comm` is the group's communicator handle (ncclComm_t as void*,
/// the engine's load-time setup); `bytes` is the transfer's byte count - the backend turns it into the
/// element count the nccl* calls take.  0 on success, the library's error code otherwise.
struct NcclBackend {
    virtual ~NcclBackend() = default;
    virtual int all_reduce(void* comm, void* send, void* recv, size_t bytes, DType dt, Stream s) = 0;
    virtual int all_gather(void* comm, void* send, void* recv, size_t send_bytes, DType dt, Stream s) = 0;
    virtual int send(void* comm, int peer, void* buf, size_t bytes, DType dt, Stream s) = 0;
    virtual int recv(void* comm, int peer, void* buf, size_t bytes, DType dt, Stream s) = 0;
};

#if defined(SAGUARO_EXEC_NCCL)

namespace detail {

/// The real backend: ncclAllReduce / ncclAllGather / ncclSend / ncclRecv.  RCCL (the HIP build) provides
/// the same API under the same names, so this compiles unchanged for mortar's 9070 XT; ncclSuccess is 0.
struct NcclApiBackend final : NcclBackend {
    static size_t count_of(size_t bytes, DType dt) {
        const size_t per = dtype_bytes(dt);
        return per == 0 || bytes % per != 0 ? 0 : bytes / per;
    }
    int all_reduce(void* comm, void* send, void* recv, size_t bytes, DType dt, Stream s) override {
        const size_t n = count_of(bytes, dt);
        if (n == 0) return -1;
#if defined(MAYA_USE_HIP)
        return static_cast<int>(ncclAllReduce(send, recv, n, static_cast<ncclDataType_t>(static_cast<int>(dt)),
                                              ncclSum, reinterpret_cast<ncclComm_t>(comm),
                                              static_cast<hipStream_t>(s)));
#else
        return static_cast<int>(ncclAllReduce(send, recv, n, static_cast<ncclDataType_t>(static_cast<int>(dt)),
                                              ncclSum, reinterpret_cast<ncclComm_t>(comm),
                                              static_cast<cudaStream_t>(s)));
#endif
    }
    int all_gather(void* comm, void* send, void* recv, size_t send_bytes, DType dt, Stream s) override {
        const size_t n = count_of(send_bytes, dt);
        if (n == 0) return -1;
#if defined(MAYA_USE_HIP)
        return static_cast<int>(ncclAllGather(send, recv, n, static_cast<ncclDataType_t>(static_cast<int>(dt)),
                                              reinterpret_cast<ncclComm_t>(comm), static_cast<hipStream_t>(s)));
#else
        return static_cast<int>(ncclAllGather(send, recv, n, static_cast<ncclDataType_t>(static_cast<int>(dt)),
                                              reinterpret_cast<ncclComm_t>(comm), static_cast<cudaStream_t>(s)));
#endif
    }
    int send(void* comm, int peer, void* buf, size_t bytes, DType dt, Stream s) override {
        const size_t n = count_of(bytes, dt);
        if (n == 0) return -1;
#if defined(MAYA_USE_HIP)
        return static_cast<int>(ncclSend(buf, n, static_cast<ncclDataType_t>(static_cast<int>(dt)), peer,
                                         reinterpret_cast<ncclComm_t>(comm), static_cast<hipStream_t>(s)));
#else
        return static_cast<int>(ncclSend(buf, n, static_cast<ncclDataType_t>(static_cast<int>(dt)), peer,
                                         reinterpret_cast<ncclComm_t>(comm), static_cast<cudaStream_t>(s)));
#endif
    }
    int recv(void* comm, int peer, void* buf, size_t bytes, DType dt, Stream s) override {
        const size_t n = count_of(bytes, dt);
        if (n == 0) return -1;
#if defined(MAYA_USE_HIP)
        return static_cast<int>(ncclRecv(buf, n, static_cast<ncclDataType_t>(static_cast<int>(dt)), peer,
                                         reinterpret_cast<ncclComm_t>(comm), static_cast<hipStream_t>(s)));
#else
        return static_cast<int>(ncclRecv(buf, n, static_cast<ncclDataType_t>(static_cast<int>(dt)), peer,
                                         reinterpret_cast<ncclComm_t>(comm), static_cast<cudaStream_t>(s)));
#endif
    }
};

}  // namespace detail

/// The real NCCL/RCCL backend (SAGUARO_EXEC_NCCL; compile-only until a card runs it).
inline NcclBackend& nccl_backend() {
    static detail::NcclApiBackend kBackend;
    return kBackend;
}

#endif  // SAGUARO_EXEC_NCCL

// ---- the implementations -----------------------------------------------------------------------------------

/// NcclComm: the collectives (and point-to-point send/recv) over an NCCL/RCCL group.  `comm` is the
/// group's communicator handle (the engine's load-time ncclCommInitRank and friends); `dt` is the group's
/// activation dtype - the verbs the Comm interface carries without a dtype (send / recv) use it.
class NcclComm final : public Comm {
public:
    NcclComm(NcclBackend& backend, void* comm, DType dt) : backend_(&backend), comm_(comm), dt_(dt) {}

    CommKind kind() const override { return CommKind::Nvlink; }

    // (p9-exec-comm N2: 0 bytes is the no-op that succeeds on every link - NullComm's "nothing to move",
    //  PeerComm's and HostBounceComm's bytes==0 - so it answers true before the backend, whose count_of
    //  refuses 0 elements and would answer false; a nonzero size that is not a multiple of the dtype is
    //  still the backend's refusal)
    bool all_reduce(Stream s, Buffer buf, size_t bytes, DType dt) override {
        if (bytes == 0) return true;
        return backend_->all_reduce(comm_, buf, buf, bytes, dt, s) == 0;   // in place: NCCL allows send == recv
    }
    bool all_gather(Stream s, Buffer send, Buffer recv, size_t send_bytes, DType dt) override {
        if (send_bytes == 0) return true;
        return backend_->all_gather(comm_, send, recv, send_bytes, dt, s) == 0;
    }
    bool send(Stream s, int peer, Buffer buf, size_t bytes) override {
        if (bytes == 0) return true;
        return backend_->send(comm_, peer, buf, bytes, dt_, s) == 0;
    }
    bool recv(Stream s, int peer, Buffer buf, size_t bytes) override {
        if (bytes == 0) return true;
        return backend_->recv(comm_, peer, buf, bytes, dt_, s) == 0;
    }

private:
    NcclBackend* backend_;
    void* comm_;
    DType dt_;
};

/// PeerComm: send / recv between two cards over the peer copy (cudaMemcpyPeerAsync / hipMemcpyPeerAsync),
/// gated on the device layer's can_access_peer.  Built for the pair (local, remote); send pushes local's
/// buffer to remote's at the same offset, recv pulls the other way.  The collectives answer false (not
/// this link's verbs - ARCH 6 gives them to NCCL/RCCL).
class PeerComm final : public Comm {
public:
    PeerComm(DeviceApi& devices, int local, int remote)
        : dev_(&devices), local_(local), remote_(remote), p2p_(devices.can_access_peer(local, remote)) {}

    CommKind kind() const override { return CommKind::Peer; }

    bool send(Stream s, int peer, Buffer buf, size_t bytes) override {
        if (peer != remote_ || !p2p_) return false;
        if (bytes == 0) return true;
        return dev_->copy(buf, remote_, buf, local_, bytes, CopyKind::DeviceToDevice, s) == 0;
    }
    bool recv(Stream s, int peer, Buffer buf, size_t bytes) override {
        if (peer != remote_ || !p2p_) return false;
        if (bytes == 0) return true;
        return dev_->copy(buf, local_, buf, remote_, bytes, CopyKind::DeviceToDevice, s) == 0;
    }

private:
    DeviceApi* dev_;
    int local_;
    int remote_;
    bool p2p_;
};

/// The bounce path's chunking, as pure arithmetic (the CPU test pins it): `bytes` over `chunk_bytes`-sized
/// chunks, the last one the remainder.  0 bytes -> 0 chunks; a 0 chunk size is invalid (0 chunks - the
/// caller refuses rather than loops).
struct BouncePlan {
    size_t chunk_bytes = 0;   // every chunk but the last
    size_t chunks = 0;        // the chunk count
    size_t tail_bytes = 0;    // the last chunk's size (0 when chunks == 0)
};

inline BouncePlan bounce_plan(size_t bytes, size_t chunk_bytes) {
    BouncePlan p;
    if (bytes == 0 || chunk_bytes == 0) return p;
    p.chunk_bytes = chunk_bytes;
    p.chunks = (bytes + chunk_bytes - 1) / chunk_bytes;
    p.tail_bytes = bytes - (p.chunks - 1) * chunk_bytes;
    return p;
}

/// HostBounceComm: send / recv through a pinned host ring, chunked (the header's note).  Each chunk goes
/// device -> its ring slot -> the peer card (send) or the other way (recv); the slots rotate
/// (bounce_ring_slots deep) so a chunk's staging is never rewritten before it has landed.  A ring that
/// will not pin leaves the Comm invalid - every verb answers false (the caller escalates or reports).
class HostBounceComm final : public Comm {
public:
    HostBounceComm(DeviceApi& devices, int local, int remote, size_t chunk_bytes, size_t ring_slots)
        : dev_(&devices), local_(local), remote_(remote), slot_bytes_(chunk_bytes) {
        if (ring_slots == 0) ring_slots = 1;
        slots_.resize(ring_slots);
        for (void*& slot : slots_) {
            slot = nullptr;
            valid_ = dev_->host_pin(&slot, slot_bytes_) == 0;
            if (!valid_) break;
        }
        if (!valid_) {
            for (void* slot : slots_)
                if (slot != nullptr) dev_->host_unpin(slot);
            slots_.clear();
        }
    }
    ~HostBounceComm() override {
        for (void* slot : slots_)
            if (slot != nullptr) dev_->host_unpin(slot);
    }
    HostBounceComm(const HostBounceComm&) = delete;
    HostBounceComm& operator=(const HostBounceComm&) = delete;

    CommKind kind() const override { return CommKind::HostBounce; }
    bool valid() const { return valid_; }

    bool send(Stream s, int peer, Buffer buf, size_t bytes) override {
        if (peer != remote_ || !valid_) return false;
        return move(s, buf, local_, buf, remote_, bytes);
    }
    bool recv(Stream s, int peer, Buffer buf, size_t bytes) override {
        if (peer != remote_ || !valid_) return false;
        return move(s, buf, remote_, buf, local_, bytes);
    }

private:
    /// One direction of the bounce: `from_dev`'s buffer at `from` chunked through the ring to `to_dev`'s
    /// buffer at the same offset.  Both directions are device -> slot -> device: send reads the local
    /// card and writes the peer's, recv the other way - the ring's shape does not care which card starts.
    bool move(Stream s, Buffer from, int from_dev, Buffer to, int to_dev, size_t bytes) {
        if (bytes == 0) return true;
        const BouncePlan bp = bounce_plan(bytes, slot_bytes_);
        if (bp.chunks == 0) return false;
        for (size_t i = 0; i < bp.chunks; ++i) {
            const size_t off = i * slot_bytes_;
            const size_t len = i + 1 == bp.chunks ? bp.tail_bytes : slot_bytes_;
            void* const slot = slots_[i % slots_.size()];
            char* const src = static_cast<char*>(from) + off;
            char* const dst = static_cast<char*>(to) + off;
            int e = dev_->copy(slot, -1, src, from_dev, len, CopyKind::DeviceToHost, s);
            if (e == 0) e = dev_->copy(dst, to_dev, slot, -1, len, CopyKind::HostToDevice, s);
            if (e != 0) return false;
        }
        return true;
    }

    DeviceApi* dev_;
    int local_;
    int remote_;
    size_t slot_bytes_;
    std::vector<void*> slots_;
    bool valid_ = false;
};

// ---- the factory -------------------------------------------------------------------------------------------

/// What make_comm builds from: the device layer (device_api()), the collective backend (nccl_backend()
/// where the build has one), the group's NCCL communicator handle (the engine's load-time setup) and the
/// bounce path's shape.
struct CommConfig {
    DeviceApi* devices = nullptr;
    NcclBackend* nccl = nullptr;
    void* nccl_group = nullptr;                 // the group's communicator handle (ncclComm_t as void*)
    DType act_dtype = DType::BFloat16;          // the group's activation dtype (send / recv's element size)
    size_t bounce_chunk_bytes = 8ull << 20;     // the ring slot's size - MM3's staging slot (mm3_model.cu's
                                                // MM3_HOST_STAGE defaults to 8 MiB)
    size_t bounce_ring_slots = 2;               // the ring's depth (ping-pong)
};

/// The factory exec::choose's pick feeds: the implementation for `k` over the pair (local, remote), or
/// nullptr when the build lacks the kind's layer (no NCCL backend for Nvlink, no device layer for the
/// other two - the caller reports; PLAT-5 lives in the caller).  The Peer kind falls back to the host
/// bounce where the device layer says the pair has no P2P (the plan's one sentence).
inline std::unique_ptr<Comm> make_comm(CommKind k, int local, int remote, const CommConfig& cfg) {
    switch (k) {
        case CommKind::None:
            return std::make_unique<NullComm>();
        case CommKind::Nvlink:
            if (cfg.nccl == nullptr) return nullptr;
            return std::make_unique<NcclComm>(*cfg.nccl, cfg.nccl_group, cfg.act_dtype);
        case CommKind::Peer:
            if (cfg.devices != nullptr && cfg.devices->can_access_peer(local, remote))
                return std::make_unique<PeerComm>(*cfg.devices, local, remote);
            [[fallthrough]];
        case CommKind::HostBounce:
            if (cfg.devices == nullptr) return nullptr;
            return std::make_unique<HostBounceComm>(*cfg.devices, local, remote, cfg.bounce_chunk_bytes,
                                                    cfg.bounce_ring_slots);
    }
    return nullptr;
}

}  // namespace saguaro::exec