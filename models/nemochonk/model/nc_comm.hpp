// models/nemochonk/model/nc_comm.hpp - the family-local Comm of the layer split (N1.2; ARCH 6's Comm, the
// stage hand-off): the three residual streams of a pass, stage i's card -> stage i + 1's, over the link
// exec::choose named for the pair (NcStage::handoff): a peer copy (CommKind::Peer / None - the driver takes
// P2P where the pair has it), or the pinned host bounce across sockets (CommKind::HostBounce: device -> a
// pinned slot -> the next card, chunked by exec::bounce_plan, the ring's ping-pong slots - comm_impl.hpp's
// HostBounceComm shape).  Family-local because exec's send / recv move a buffer to "the same offset" on the
// peer (a symmetric allocation); the hand-off here moves between two different buffers, one per stage.
// The device layer is the runtime's exec::DeviceApi (nc_dev's calls behind it), so a card build, the CPU build
// and gpu::fake run one code path.
#pragma once

#include "nemochonk/model/nc_dev.hpp"
#include "saguaro/exec/comm_impl.hpp"
#include "saguaro/exec/device_api.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace nemochonk::model {

// exec::DeviceApi over nc_dev (D2D through UVA, the pinned legs through cudaHostAlloc; memcpy on the CPU build)
struct NcDeviceApi final : saguaro::exec::DeviceApi {
    bool can_access_peer(int, int) override { return true; }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, saguaro::exec::CopyKind kind,
             saguaro::exec::Stream) override {
        try {
            if (kind == saguaro::exec::CopyKind::HostToDevice) dev::h2d(dst, src, bytes);
            else if (kind == saguaro::exec::CopyKind::DeviceToHost) dev::d2h(dst, src, bytes);
            else dev::d2d_peer(dst, dst_dev, src, src_dev, bytes);
        } catch (const std::exception&) {
            return 1;
        }
        return 0;
    }
    int host_pin(void** p, size_t bytes) override {
        try {
            *p = dev::host_pinned(bytes);
        } catch (const std::exception&) {
            return 2;
        }
        return 0;
    }
    void host_unpin(void* p) override { dev::free_pinned(p); }
    void stream_sync(saguaro::exec::Stream) override { dev::sync(); }
};

inline NcDeviceApi& nc_device_api() {
    static NcDeviceApi api;
    return api;
}

class NcHandoff {
public:
    NcHandoff() = default;
    NcHandoff(saguaro::exec::CommKind kind, int src_dev, int dst_dev, size_t chunk_bytes = 8u << 20, size_t slots = 2)
        : kind_(kind), src_(src_dev), dst_(dst_dev), chunk_(chunk_bytes) {
        link_ = dev::link_new(src_dev, dst_dev, kind_ == saguaro::exec::CommKind::HostBounce, chunk_);
        if (kind_ == saguaro::exec::CommKind::HostBounce && !link_)
            for (size_t i = 0; i < slots; ++i) {
                void* p = nullptr;
                if (nc_device_api().host_pin(&p, chunk_)) throw std::runtime_error("nemochonk hand-off: no pinned slot");
                slots_.push_back(p);
            }
    }
    NcHandoff(const NcHandoff&) = delete;
    NcHandoff& operator=(const NcHandoff&) = delete;
    ~NcHandoff() {
        dev::link_free(link_);
        for (void* p : slots_) nc_device_api().host_unpin(p);
    }

    saguaro::exec::CommKind kind() const { return kind_; }
    size_t moved() const { return moved_; }

    // dst (on dst_dev) = src (on src_dev), bytes
    void move(void* dst, const void* src, size_t bytes) {
        namespace ex = saguaro::exec;
        moved_ += bytes;
        if (link_) return dev::link_move(link_, dst, src, bytes);
        NcDeviceApi& api = nc_device_api();
        if (kind_ != ex::CommKind::HostBounce) {
            if (api.copy(dst, dst_, src, src_, bytes, ex::CopyKind::DeviceToDevice, nullptr))
                throw std::runtime_error("nemochonk hand-off: the peer copy failed");
            return;
        }
        const ex::BouncePlan bp = ex::bounce_plan(bytes, chunk_);
        for (size_t i = 0; i < bp.chunks; ++i) {
            const size_t off = i * chunk_, len = i + 1 == bp.chunks ? bp.tail_bytes : chunk_;
            void* slot = slots_[i % slots_.size()];
            if (api.copy(slot, -1, static_cast<const char*>(src) + off, src_, len, ex::CopyKind::DeviceToHost, nullptr) ||
                api.copy(static_cast<char*>(dst) + off, dst_, slot, -1, len, ex::CopyKind::HostToDevice, nullptr))
                throw std::runtime_error("nemochonk hand-off: the host bounce failed");
        }
    }

private:
    saguaro::exec::CommKind kind_ = saguaro::exec::CommKind::None;
    int src_ = 0, dst_ = 0;
    size_t chunk_ = 8u << 20;
    std::vector<void*> slots_;
    size_t moved_ = 0;
    dev::Link* link_ = nullptr;
};

}  // namespace nemochonk::model
