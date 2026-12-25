// @rule PLAT-3
// runtime/exec/tests/comm_test.cpp - the exec::Comm implementations' tests (PLAN-migration P9 item 2;
// PLAT-3: multi-GPU designs are N-way and topology-aware).  The plan's five topologies as fake facts (the
// same shapes choose_test.cpp pins - mangonel's 4xT4 two-socket box, mortar's one card, Paul's P40 + GTX
// 1080 without P2P, a fake 4xV100 NVLink box, a fake 8-card box) over a FAKE device layer: the per-pair
// pick (choice per topology, and its agreement with what choose() already answers), the bounce path's
// chunking (bounce_plan's arithmetic, the ring's slot rotation, the copy sequence device -> slot -> peer),
// the peer copy's gate (cudaDeviceCanAccessPeer's yes and no - the no falling back to the bounce), the
// NCCL/RCCL verbs over a fake backend, and the factory's refusals.  No GPU, no CUDA, no NCCL: the device
// layer and the collective backend are vtables, and the fakes below record every call.
#include "saguaro/exec/comm_impl.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ex = saguaro::exec;

static int fails = 0;
static long checks = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        ++checks;                                                                            \
        if (!(x)) std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x), ++fails;  \
    } while (0)

namespace {

using namespace ex;

const uint64_t GiB = 1024ull * 1024ull * 1024ull;

/// The fake device layer: every call recorded, peer access a settable pair set, pins answered with
/// distinct fake addresses (the recording shape gpu::fake gives the memory code, here for the copies).
struct FakeDevice final : DeviceApi {
    struct Copy {
        void* dst;
        int dst_dev;
        const void* src;
        int src_dev;
        size_t bytes;
        CopyKind kind;
        Stream s;
    };
    std::vector<Copy> copies;
    std::vector<void*> pinned;      // the slots pinned so far, in order
    int unpins = 0;
    int syncs = 0;
    std::map<std::pair<int, int>, bool> p2p;
    bool fail_pin = false;          // every host_pin refuses (the ring will not pin)
    int fail_copy_at = -1;          // the Nth copy (0-based) refuses; -1: none

    bool can_access_peer(int a, int b) override {
        const auto it = p2p.find({a, b});
        return it != p2p.end() && it->second;
    }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, CopyKind kind, Stream s) override {
        if (static_cast<int>(copies.size()) == fail_copy_at) return 7;
        copies.push_back(Copy{dst, dst_dev, src, src_dev, bytes, kind, s});
        return 0;
    }
    int host_pin(void** p, size_t bytes) override {
        if (fail_pin) return 2;
        *p = reinterpret_cast<void*>(static_cast<uintptr_t>(0xdead0000u) + pinned.size() * 0x1000u + bytes);
        pinned.push_back(*p);
        return 0;
    }
    void host_unpin(void* p) override {
        (void) p;
        ++unpins;
    }
    void stream_sync(Stream s) override {
        (void) s;
        ++syncs;
    }
};

/// The fake collective backend: every nccl* call recorded (the shape nccl_backend() takes on a card).
struct FakeNccl final : NcclBackend {
    struct Call {
        std::string op;      // "all_reduce" / "all_gather" / "send" / "recv"
        void* comm;
        void* a;
        void* b;
        size_t bytes;
        DType dt;
        int peer;
        Stream s;
    };
    std::vector<Call> calls;
    int fail = 0;            // the error code every call returns (0: success)

    int all_reduce(void* comm, void* send, void* recv, size_t bytes, DType dt, Stream s) override {
        if (fail) return fail;
        calls.push_back(Call{"all_reduce", comm, send, recv, bytes, dt, -1, s});
        return 0;
    }
    int all_gather(void* comm, void* send, void* recv, size_t send_bytes, DType dt, Stream s) override {
        if (fail) return fail;
        calls.push_back(Call{"all_gather", comm, send, recv, send_bytes, dt, -1, s});
        return 0;
    }
    int send(void* comm, int peer, void* buf, size_t bytes, DType dt, Stream s) override {
        if (fail) return fail;
        calls.push_back(Call{"send", comm, buf, nullptr, bytes, dt, peer, s});
        return 0;
    }
    int recv(void* comm, int peer, void* buf, size_t bytes, DType dt, Stream s) override {
        if (fail) return fail;
        calls.push_back(Call{"recv", comm, buf, nullptr, bytes, dt, peer, s});
        return 0;
    }
};

DeviceFact card(int id, const char* name, uint64_t vram, int node, int cmaj, int cmin) {
    DeviceFact d;
    d.id = id;
    d.name = name;
    d.vram_bytes = vram;
    d.numa_node = node;
    d.cc_major = cmaj;
    d.cc_minor = cmin;
    return d;
}

/// mangonel's box (the plan's measured 2+2): P2P only within a pair.
TopologyFacts mangonel() {
    TopologyFacts t;
    t.devices = {card(0, "Tesla T4", 15ull * GiB, 0, 7, 5), card(1, "Tesla T4", 15ull * GiB, 0, 7, 5),
                 card(2, "Tesla T4", 15ull * GiB, 1, 7, 5), card(3, "Tesla T4", 15ull * GiB, 1, 7, 5)};
    t.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
    t.links.host_gbs = 5.0;
    return t;
}

/// mortar's box: one card (the 9070 XT; Comm is a no-op there).
TopologyFacts mortar() {
    TopologyFacts t;
    t.devices = {card(0, "AMD Radeon RX 9070 XT", 16ull * GiB, -1, 0, 0)};
    return t;
}

/// Paul's box: P40 + GTX 1080, no P2P.
TopologyFacts paul() {
    TopologyFacts t;
    t.devices = {card(0, "Tesla P40", 24ull * GiB, -1, 6, 1), card(1, "GeForce GTX 1080", 8ull * GiB, -1, 6, 1)};
    return t;
}

/// The fake NVLink box: every pair NVLink.
TopologyFacts v100_nvlink() {
    TopologyFacts t;
    t.devices = {card(0, "Tesla V100", 16ull * GiB, 0, 7, 0), card(1, "Tesla V100", 16ull * GiB, 0, 7, 0),
                 card(2, "Tesla V100", 16ull * GiB, 1, 7, 0), card(3, "Tesla V100", 16ull * GiB, 1, 7, 0)};
    t.links.nvlink_gbs = {{0, 25.0, 25.0, 25.0}, {25.0, 0, 25.0, 25.0},
                          {25.0, 25.0, 0, 25.0}, {25.0, 25.0, 25.0, 0}};
    t.links.host_gbs = 5.0;
    return t;
}

/// The fake 8-card box: four sockets 2+2+2+2, P2P only within each pair.
TopologyFacts eight_card() {
    TopologyFacts t;
    for (int i = 0; i < 8; ++i) t.devices.push_back(card(i, "Tesla T4", 15ull * GiB, i / 2, 7, 5));
    t.links.p2p_gbs.assign(8, std::vector<double>(8, 0.0));
    for (int p = 0; p < 8; p += 2) {
        t.links.p2p_gbs[p][p + 1] = 10.0;
        t.links.p2p_gbs[p + 1][p] = 10.0;
    }
    t.links.host_gbs = 5.0;
    return t;
}

Stream kStream = reinterpret_cast<Stream>(0x5);

}  // namespace

int main() {
    // ---- the dtype's bytes (the backends' element counts divide by it) ----
    {
        CHECK(dtype_bytes(DType::Int8) == 1 && dtype_bytes(DType::Uint8) == 1);
        CHECK(dtype_bytes(DType::Int32) == 2 && dtype_bytes(DType::Uint32) == 2);
        CHECK(dtype_bytes(DType::Float16) == 2 && dtype_bytes(DType::BFloat16) == 2);
        CHECK(dtype_bytes(DType::Int64) == 4 && dtype_bytes(DType::Uint64) == 4 && dtype_bytes(DType::Float32) == 4);
        CHECK(dtype_bytes(DType::Float64) == 8);
    }

    // ---- the per-pair pick, per topology (the plan's "exec::choose picks one per card pair") ----
    {
        const TopologyFacts m = mangonel();
        CHECK(pick_comm(m, 0, 0) == CommKind::None);          // a card talks to itself over nothing
        CHECK(pick_comm(m, 0, 1) == CommKind::Peer);          // within the socket pair: the local bridge
        CHECK(pick_comm(m, 1, 0) == CommKind::Peer);          // either direction measures the pair
        CHECK(pick_comm(m, 2, 3) == CommKind::Peer);
        CHECK(pick_comm(m, 0, 2) == CommKind::HostBounce);    // across sockets: the pinned ring
        CHECK(pick_comm(m, 1, 3) == CommKind::HostBounce);
        CHECK(pick_comm(m, 0, 3) == CommKind::HostBounce);

        const TopologyFacts mo = mortar();
        CHECK(pick_comm(mo, 0, 0) == CommKind::None);         // one card: no Comm (ARCH 6)

        const TopologyFacts p = paul();
        CHECK(pick_comm(p, 0, 1) == CommKind::HostBounce);    // no P2P: the host bounce (peer_experts' route)
        CHECK(pick_comm(p, 1, 0) == CommKind::HostBounce);

        const TopologyFacts v = v100_nvlink();
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                CHECK(pick_comm(v, a, b) == (a == b ? CommKind::None : CommKind::Nvlink));

        const TopologyFacts e = eight_card();
        CHECK(pick_comm(e, 0, 1) == CommKind::Peer);
        CHECK(pick_comm(e, 6, 7) == CommKind::Peer);
        CHECK(pick_comm(e, 1, 2) == CommKind::HostBounce);    // across sockets
        CHECK(pick_comm(e, 0, 7) == CommKind::HostBounce);
    }

    // ---- the pick agrees with what choose() already answers (one set of facts, one order) ----
    {
        const TopologyFacts m = mangonel();
        const Plan mp = choose(ModelShape{}, m, ChooseConfig{});   // the shape choose's stages carry
        CHECK(mp.stages.size() == 2);
        CHECK(mp.stages[0].within == CommKind::Peer && pick_comm(m, 0, 1) == mp.stages[0].within);
        CHECK(mp.stages[0].handoff == CommKind::HostBounce);
        CHECK(pick_comm(m, mp.stages[0].devs.back(), mp.stages[1].devs.front()) == mp.stages[0].handoff);

        const TopologyFacts v = v100_nvlink();
        const Plan vp = choose(ModelShape{}, v, ChooseConfig{});
        CHECK(vp.stages.size() == 1);
        CHECK(vp.stages[0].within == CommKind::Nvlink);
        CHECK(pick_comm(v, vp.stages[0].devs[0], vp.stages[0].devs[1]) == CommKind::Nvlink);

        const TopologyFacts mo = mortar();
        const Plan mop = choose(ModelShape{}, mo, ChooseConfig{});
        CHECK(mop.stages.size() == 1 && mop.stages[0].within == CommKind::None);
        CHECK(pick_comm(mo, 0, 0) == mop.stages[0].within);

        // Paul's peer tier: the expert moves ride the host bounce, and the pick says so
        ModelShape moe;
        moe.n_layers = 2;
        moe.n_experts = 8;
        moe.hidden = 2048;
        const TopologyFacts p = paul();
        const Plan pp = choose(moe, p, ChooseConfig{});
        CHECK(std::string(pp.rule) == "peer-tier");
        for (const ExpertHome& h : pp.experts)
            if (h.move != CommKind::None) CHECK(pick_comm(p, 0, h.dev) == h.move);
    }

    // ---- the bounce path's chunking (pure arithmetic) ----
    {
        BouncePlan bp = bounce_plan(0, 8);
        CHECK(bp.chunks == 0 && bp.tail_bytes == 0);
        bp = bounce_plan(16, 0);                       // a 0 chunk size is invalid, never a loop
        CHECK(bp.chunks == 0);
        bp = bounce_plan(16, 8);                       // exact multiples: no tail past the end
        CHECK(bp.chunks == 2 && bp.tail_bytes == 8 && bp.chunk_bytes == 8);
        bp = bounce_plan(20, 8);
        CHECK(bp.chunks == 3 && bp.tail_bytes == 4);   // 8 + 8 + 4
        bp = bounce_plan(3, 8);
        CHECK(bp.chunks == 1 && bp.tail_bytes == 3);   // smaller than a chunk: one short chunk
        bp = bounce_plan(17, 8);
        CHECK(bp.chunks == 3 && bp.tail_bytes == 1);
    }

    // ---- PeerComm: the peer copy where cudaDeviceCanAccessPeer says yes ----
    {
        FakeDevice dev;
        dev.p2p[{0, 1}] = true;
        CommConfig cfg;
        cfg.devices = &dev;
        const std::unique_ptr<Comm> c = make_comm(CommKind::Peer, 0, 1, cfg);
        CHECK(c != nullptr && c->kind() == CommKind::Peer);
        char buf[64];
        CHECK(c->send(kStream, 1, buf, 32));
        CHECK(dev.copies.size() == 1);
        CHECK(dev.copies[0].kind == CopyKind::DeviceToDevice);
        CHECK(dev.copies[0].dst == buf && dev.copies[0].dst_dev == 1);
        CHECK(dev.copies[0].src == buf && dev.copies[0].src_dev == 0);
        CHECK(dev.copies[0].bytes == 32 && dev.copies[0].s == kStream);
        CHECK(c->recv(kStream, 1, buf, 16));
        CHECK(dev.copies.size() == 2);
        CHECK(dev.copies[1].dst_dev == 0 && dev.copies[1].src_dev == 1);   // the other way
        CHECK(!c->send(kStream, 0, buf, 8));                                // not this pair's peer
        CHECK(dev.copies.size() == 2);                                      // and nothing was queued
        CHECK(!c->all_reduce(kStream, buf, 8, DType::BFloat16));            // the collectives are not its verbs
        CHECK(!c->all_gather(kStream, buf, buf, 8, DType::BFloat16));
        CHECK(c->send(kStream, 1, buf, 0));                                 // 0 bytes: nothing to move, true
        CHECK(dev.copies.size() == 2);
    }

    // ---- the Peer kind falls back to the host bounce where the device layer says no P2P (Paul) ----
    {
        FakeDevice dev;   // no pair marked: can_access_peer answers false
        CommConfig cfg;
        cfg.devices = &dev;
        const std::unique_ptr<Comm> c = make_comm(CommKind::Peer, 0, 1, cfg);
        CHECK(c != nullptr && c->kind() == CommKind::HostBounce);
    }

    // ---- HostBounceComm: the pinned ring, chunked, device -> slot -> peer ----
    {
        FakeDevice dev;
        dev.p2p[{0, 1}] = false;
        CommConfig cfg;
        cfg.devices = &dev;
        cfg.bounce_chunk_bytes = 8;   // tiny chunks, so the chunking is visible in the records
        cfg.bounce_ring_slots = 2;
        const std::unique_ptr<Comm> c = make_comm(CommKind::HostBounce, 0, 1, cfg);
        CHECK(c != nullptr && c->kind() == CommKind::HostBounce);
        CHECK(dev.pinned.size() == 2);                       // the ring pinned its slots
        char buf[20];
        CHECK(c->send(kStream, 1, buf, 20));                 // 8 + 8 + 4
        CHECK(dev.copies.size() == 6);                       // two copies per chunk
        size_t moved = 0;
        for (size_t i = 0; i < 6; i += 2) {
            CHECK(dev.copies[i].kind == CopyKind::DeviceToHost);
            CHECK(dev.copies[i].src == buf + i / 2 * 8);     // the chunk's slice of the source
            CHECK(dev.copies[i].src_dev == 0);
            CHECK(dev.copies[i].dst == dev.pinned[(i / 2) % 2]);   // the ring rotates: slot 0, 1, 0
            CHECK(dev.copies[i].dst_dev == -1);              // the host side is not a card
            CHECK(dev.copies[i + 1].kind == CopyKind::HostToDevice);
            CHECK(dev.copies[i + 1].src == dev.pinned[(i / 2) % 2]);
            CHECK(dev.copies[i + 1].src_dev == -1);
            CHECK(dev.copies[i + 1].dst == buf + i / 2 * 8); // the same offset on the peer card
            CHECK(dev.copies[i + 1].dst_dev == 1);
            CHECK(dev.copies[i].bytes == dev.copies[i + 1].bytes);
            moved += dev.copies[i].bytes;
            CHECK(dev.copies[i].s == kStream && dev.copies[i + 1].s == kStream);
        }
        CHECK(moved == 20);
        CHECK(dev.copies[4].bytes == 4);                     // the tail chunk is the remainder
        dev.copies.clear();
        CHECK(c->recv(kStream, 1, buf, 8));                  // one chunk, the other way
        CHECK(dev.copies.size() == 2);
        CHECK(dev.copies[0].src_dev == 1 && dev.copies[0].dst_dev == -1);
        CHECK(dev.copies[1].dst_dev == 0 && dev.copies[1].src_dev == -1);
        CHECK(!c->send(kStream, 0, buf, 8));                 // not this pair's peer
        CHECK(dev.copies.size() == 2);
        CHECK(c->send(kStream, 1, buf, 0));                  // 0 bytes: nothing to move, true
        CHECK(dev.copies.size() == 2);
    }

    // ---- the bounce's failure paths: a copy that refuses, a ring that will not pin ----
    {
        FakeDevice dev;
        dev.fail_copy_at = 3;                // the second chunk's H2D refuses
        CommConfig cfg;
        cfg.devices = &dev;
        cfg.bounce_chunk_bytes = 8;
        char buf[20];
        const std::unique_ptr<Comm> c = make_comm(CommKind::HostBounce, 0, 1, cfg);
        CHECK(c != nullptr);
        CHECK(!c->send(kStream, 1, buf, 20));
        CHECK(dev.copies.size() == 3);       // it stopped at the refusal, chunk 2's D2H included
        FakeDevice nopin;
        nopin.fail_pin = true;
        CommConfig cfg2;
        cfg2.devices = &nopin;
        const std::unique_ptr<Comm> c2 = make_comm(CommKind::HostBounce, 0, 1, cfg2);
        CHECK(c2 != nullptr && !c2->send(kStream, 1, buf, 8));   // invalid: every verb answers false
        CHECK(nopin.copies.empty());
    }

    // ---- the ring unpins its slots on the way out ----
    {
        FakeDevice dev;
        {
            HostBounceComm c(dev, 0, 1, 64, 3);
            CHECK(c.valid());
            CHECK(dev.pinned.size() == 3);
        }
        CHECK(dev.unpins == 3);
    }

    // ---- NcclComm over the fake backend: the collectives and the point-to-point verbs ----
    {
        FakeNccl nb;
        CommConfig cfg;
        cfg.nccl = &nb;
        cfg.nccl_group = reinterpret_cast<void*>(0xc0ffee);
        cfg.act_dtype = DType::BFloat16;
        const std::unique_ptr<Comm> c = make_comm(CommKind::Nvlink, 0, 1, cfg);
        CHECK(c != nullptr && c->kind() == CommKind::Nvlink);
        char buf[64];
        CHECK(c->all_reduce(kStream, buf, 32, DType::BFloat16));
        CHECK(nb.calls.size() == 1);
        CHECK(nb.calls[0].op == "all_reduce");
        CHECK(nb.calls[0].comm == cfg.nccl_group);
        CHECK(nb.calls[0].a == buf && nb.calls[0].b == buf);   // in place: NCCL allows send == recv
        CHECK(nb.calls[0].bytes == 32 && nb.calls[0].dt == DType::BFloat16 && nb.calls[0].s == kStream);
        CHECK(c->all_gather(kStream, buf, buf, 16, DType::Float32));
        CHECK(nb.calls[1].op == "all_gather" && nb.calls[1].bytes == 16 && nb.calls[1].dt == DType::Float32);
        CHECK(c->send(kStream, 2, buf, 8));                     // the group's activation dtype stands in
        CHECK(nb.calls[2].op == "send" && nb.calls[2].peer == 2 && nb.calls[2].dt == DType::BFloat16);
        CHECK(c->recv(kStream, 2, buf, 8));
        CHECK(nb.calls[3].op == "recv" && nb.calls[3].peer == 2);
        nb.fail = 5;                                            // the library's error code: false, not a crash
        CHECK(!c->all_reduce(kStream, buf, 8, DType::BFloat16));
        CHECK(!c->send(kStream, 2, buf, 8));
        // (p9-exec-comm N2: 0 bytes is the no-op that succeeds on every link - NullComm, PeerComm,
        //  HostBounceComm - so NcclComm answers true even with the backend in an error state, and never
        //  reaches the backend: the real one's count_of refuses 0 elements and would answer false)
        CHECK(c->all_reduce(kStream, buf, 0, DType::BFloat16));
        CHECK(c->all_gather(kStream, buf, buf, 0, DType::BFloat16));
        CHECK(c->send(kStream, 2, buf, 0));
        CHECK(c->recv(kStream, 2, buf, 0));
        CHECK(nb.calls.size() == 4);                            // the four above: 0-byte verbs never reach it
    }

    // ---- the factory's refusals (PLAT-5: refusing lives in the caller) ----
    {
        CommConfig empty;
        CHECK(make_comm(CommKind::Nvlink, 0, 1, empty) == nullptr);       // no NCCL backend in this build
        CHECK(make_comm(CommKind::HostBounce, 0, 1, empty) == nullptr);   // no device layer either
        const std::unique_ptr<Comm> n = make_comm(CommKind::None, 0, 0, empty);
        CHECK(n != nullptr && n->kind() == CommKind::None);               // one card: NullComm
        CHECK(n->all_reduce(kStream, nullptr, 8, DType::BFloat16));       // every verb a no-op that succeeds
        CHECK(n->all_gather(kStream, nullptr, nullptr, 8, DType::BFloat16));
        CHECK(n->send(kStream, 0, nullptr, 8));
        CHECK(n->recv(kStream, 0, nullptr, 8));
        FakeDevice dev;
        CommConfig cfg;
        cfg.devices = &dev;
        CHECK(make_comm(CommKind::HostBounce, 0, 1, cfg) != nullptr);     // the bounce needs no P2P
    }

    if (fails == 0) {
        std::printf("comm_test: %ld checks OK\n", checks);
        return 0;
    }
    std::fprintf(stderr, "comm_test: %ld checks, %d FAILURES\n", checks, fails);
    return 1;
}