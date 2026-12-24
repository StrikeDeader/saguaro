// models/nemochonk/tests/nc_tp_comm_test.cpp - PLAN-nc-speed-ep's Comm row: the family's TP group Comm
// (nc_tp_comm.hpp, the port of gl-speed-tp's GlmTpComm) over a FAKE device layer - the plan's "the Comm's
// fake ranks".  The fake's copies MOVE the bytes (glm_tp_comm_test's shape: a recording fake proves the
// call shape; this one proves the protocol: the push lands in the receiver's slot, the flag stamps, the
// member-order sum lands the same bits on every member).  The group is driven in the Comm's two phases -
// every member pushes, then every member completes - the concurrency the real per-card streams give for
// free.  Held: the member-order sum bitwise against the test's own transcription, the seq / slot parity
// across consecutive sums, the two link forms (Peer within a pair, HostBounce across sockets), the P2P
// fallback to the bounce, the refusals (an odd dtype, an over-wide sum, a dead ring, one outstanding),
// the one-card group, the stall (a member that never pushes is refused with a logged line and no hang,
// and a fresh group with the member in it then sums fine), and the split plan's arithmetic (the head cut,
// the GDP k/v's r whole segments, the FFN cut, the refusals) on Nano's and the tiny fixture's geometry.
#include "nemochonk/model/nc_tp_comm.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ex = saguaro::exec;
using namespace nemochonk::model;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s", __FILE__, __LINE__, #c); \
            std::fputc('\n', stderr);                                  \
        }                                                              \
    } while (0)

namespace {

/// The fake device layer (glm_tp_comm_test's FakeDevice): every call recorded, peer access a settable
/// pair set, pins answered with malloc'd memory - and the copies MOVE the bytes, so a group's slots and
/// flags behave like memory the protocol can rely on.
struct FakeDevice final : ex::DeviceApi {
    struct Copy {
        void* dst;
        int dst_dev;
        const void* src;
        int src_dev;
        size_t bytes;
        ex::CopyKind kind;
    };
    std::vector<Copy> copies;
    int unpins = 0;
    int syncs = 0;
    std::map<std::pair<int, int>, bool> p2p;
    bool fail_pin = false;

    bool can_access_peer(int a, int b) override {
        const auto it = p2p.find({a, b});
        return it != p2p.end() && it->second;
    }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, ex::CopyKind kind,
             ex::Stream s) override {
        (void) s;
        copies.push_back(Copy{dst, dst_dev, src, src_dev, bytes, kind});
        if (dst != nullptr && src != nullptr && bytes != 0) std::memcpy(dst, src, bytes);
        return 0;
    }
    int host_pin(void** p, size_t bytes) override {
        if (fail_pin) return 2;
        *p = std::malloc(bytes);
        return *p == nullptr ? 2 : 0;
    }
    void host_unpin(void* p) override {
        ++unpins;
        std::free(p);
    }
    void stream_sync(ex::Stream) override { ++syncs; }
};

/// One member's side of the group: its slots and its partial.  The flags are the group's one array
/// (glm_tp_comm.hpp:35-37: "a seq flag per (member, slot) in host-visible memory" - a member stamps its
/// own row, readers poll the others'), held by the Group.
struct Member {
    std::vector<char> slots;   // [slots][size] each max_bytes
    std::vector<float> partial;
    std::unique_ptr<NcTpComm> comm;
    std::vector<void*> peers_recv;   // every member's slot array (the fake's unified addressing)
};

struct Group {
    FakeDevice dev;
    int size;
    size_t max_bytes;
    int slots;
    std::vector<uint64_t> flags;   // [size][slots], zeroed at init, shared by the whole group
    std::vector<Member> m;

    Group(int size_, int slots_ = 2, size_t max_bytes_ = 4096, int64_t stall_polls = 64,
          const std::vector<std::pair<int, int>>& p2p_pairs = {}, bool fail_pin_ = false,
          bool expect_valid = true)
        : size(size_), max_bytes(max_bytes_), slots(slots_) {
        dev.fail_pin = fail_pin_;
        for (auto& q : p2p_pairs) {
            dev.p2p[q] = true;
            dev.p2p[{q.second, q.first}] = true;   // P2P is symmetric (cudaDeviceCanAccessPeer's own shape)
        }
        flags.assign((size_t) size_ * slots_, 0);
        m.resize((size_t) size_);
        for (int i = 0; i < size_; ++i) {
            Member& M = m[(size_t) i];
            M.slots.assign((size_t) slots_ * size_ * max_bytes_, 0);
        }
        for (int i = 0; i < size_; ++i) {
            Member& M = m[(size_t) i];
            for (int j = 0; j < size_; ++j) M.peers_recv.push_back(m[(size_t) j].slots.data());
            NcTpCommConfig c;
            c.rank = i;
            c.size = size_;
            c.devs.assign((size_t) size_, 0);
            for (int j = 0; j < size_; ++j) c.devs[(size_t) j] = j;
            c.links.assign((size_t) size_, ex::CommKind::Peer);
            for (int j = 0; j < size_; ++j)
                if (j != i && !dev.can_access_peer(i, j)) c.links[(size_t) j] = ex::CommKind::HostBounce;
            c.devices = &dev;
            c.recv = M.slots.data();
            c.peers_recv = M.peers_recv.data();
            c.flags = flags.data();
            c.max_bytes = (int64_t) max_bytes_;
            c.slots = slots_;
            c.stall_polls = stall_polls;
            M.comm = std::make_unique<NcTpComm>(c);
            CHECK((M.comm->valid() == expect_valid), "member %d of %d: the Comm is %s", i, size_,
                  expect_valid ? "valid" : "invalid");
        }
    }

    /// The two phases over the whole group: every member pushes, then every member completes (the
    /// concurrency the real per-card streams give for free).  skip[i]: member i does not push (the stall).
    bool run_phase(size_t bytes, const std::vector<bool>& skip = {}) {
        bool ok = true;
        for (int i = 0; i < size; ++i)
            if (!skip.empty() && skip[(size_t) i]) continue;
            else
                ok &= m[(size_t) i].comm->push_reduce(nullptr, m[(size_t) i].partial.data(), bytes,
                                                      ex::DType::Float32);
        for (int i = 0; i < size; ++i)
            if (skip.empty() || !skip[(size_t) i])
                ok &= m[(size_t) i].comm->complete_reduce(nullptr, m[(size_t) i].partial.data());
        return ok;
    }
};

/// The member-order sum the Comm must land (glm_tp_sum.inc:24-29's body, transcribed here on purpose).
std::vector<float> member_order_sum(const std::vector<std::vector<float>>& parts) {
    std::vector<float> out = parts[0];
    for (size_t j = 1; j < parts.size(); ++j)
        for (size_t i = 0; i < out.size(); ++i) out[i] += parts[j][i];
    return out;
}

}  // namespace

int main() {
    // ---- the split plan's arithmetic: Nano's geometry (h = 24, r = 3, d = 128, v = 64, ff = 768, E = 3072)
    // and the tiny fixture's (h = 2, r = 3, d = 16, v = 8, ff = 32, E = 64) - gdp.hpp:11-17's shapes
    {
        const NcTpGeom nano{24, 3, 128, 64, 768, 3072};
        NcTpPlan p0, p1;
        CHECK(nc_tp_plan(nano, 2, 0, &p0) && nc_tp_plan(nano, 2, 1, &p1), "Nano's plan at TP2");
        CHECK(p0.heads_local == 12 && p0.h0 == 0 && p1.h0 == 12, "the heads cut in two whole halves");
        CHECK(p0.kv_segs == 3 && p0.kv_seg_rows == 12 * 128, "the k/v's r = 3 whole segments of 12 * 128 rows");
        CHECK(p1.kv_segs == 3 && p1.kv_seg_rows == 12 * 128, "the partner's the same shape");
        // segment rr of member 1 covers rows [(rr * 24 + 12) * 128, + 12 * 128) - whole heads, never cut
        CHECK(p1.o_col0 == 12 * 64 && p1.o_cols == 12 * 64, "the o's input columns are the member's heads' v rows");
        CHECK(p0.f0 == 0 && p0.f_n == 384 && p1.f0 == 384 && p1.f_n == 384, "the FFN's rows cut in two");
        // the segments tile the weight's rows with no overlap and no gap: for every rr and member, the
        // rows [ (rr*h + h0)*d, + heads_local*d ) stay inside [0, r*h*d)
        for (int rank = 0; rank < 2; ++rank) {
            const NcTpPlan& q = rank == 0 ? p0 : p1;
            for (int rr = 0; rr < (int) q.kv_segs; ++rr) {
                const int64_t r0 = ((int64_t) rr * nano.h + q.h0) * nano.d;
                CHECK(r0 >= 0 && r0 + q.kv_seg_rows <= nano.r * nano.h * nano.d, "segment %d of member %d fits",
                      rr, rank);
            }
        }
        // TP4 on Nano: 6 heads a member
        NcTpPlan p3;
        CHECK(nc_tp_plan(nano, 4, 3, &p3) && p3.heads_local == 6 && p3.h0 == 18 && p3.f_n == 192, "TP4 on Nano");
        // the tiny fixture at TP2: h = 2 -> one head a member
        const NcTpGeom tiny{2, 3, 16, 8, 32, 64};
        NcTpPlan t0, t1;
        CHECK(nc_tp_plan(tiny, 2, 0, &t0) && nc_tp_plan(tiny, 2, 1, &t1), "the tiny plan at TP2");
        CHECK(t0.heads_local == 1 && t0.h0 == 0 && t1.h0 == 1 && t1.kv_seg_rows == 16, "the tiny cut: one head a member");
        // the refusals (glm_tp.hpp:86-91's shape): rank outside, h % tp, ff % tp, a zero field
        NcTpPlan bad;
        CHECK(!nc_tp_plan(nano, 2, 2, &bad), "a rank outside [0, tp) refuses");
        CHECK(!nc_tp_plan(nano, 5, 0, &bad), "h % tp != 0 refuses");
        const NcTpGeom odd_ff{24, 3, 128, 64, 771, 3072};
        CHECK(!nc_tp_plan(odd_ff, 2, 0, &bad), "ff % tp != 0 refuses");
        const NcTpGeom zero{0, 3, 128, 64, 768, 3072};
        CHECK(!nc_tp_plan(zero, 2, 0, &bad), "a zero geometry field refuses");
        CHECK(!nc_tp_plan(nano, 2, 0, nullptr), "a null out refuses");
        // no FFN on the layer (ff = 0): the plan lands, f_n = 0
        const NcTpGeom no_ff{24, 3, 128, 64, 0, 3072};
        CHECK(nc_tp_plan(no_ff, 2, 1, &bad) && bad.f_n == 0 && bad.f0 == 0, "ff = 0: no FFN cut");
        // no r copies (the DSA layer's MQA k/v): kv_segs = 0
        const NcTpGeom dsa{8, 0, 128, 128, 0, 3072};
        CHECK(nc_tp_plan(dsa, 2, 1, &bad) && bad.kv_segs == 0 && bad.heads_local == 4, "the DSA layer: no segments");
    }

    // ---- the one-card group: every verb a no-op that succeeds (NullComm's case)
    {
        Group g(1);
        Member& M = g.m[0];
        M.partial.assign(4, 1.0f);
        CHECK(g.m[0].comm->valid() && g.m[0].comm->size() == 1, "the one-card Comm is valid");
        CHECK(g.m[0].comm->all_reduce(nullptr, M.partial.data(), 16, ex::DType::Float32), "the one-card reduce");
        CHECK(M.partial[0] == 1.0f, "the one-card sum is the partial itself");
        CHECK(g.m[0].comm->kind() == ex::CommKind::None, "the one-card kind is None");
    }

    // ---- TP2 within a pair (mangonel's 0<->1): the sum lands the member-order bits on BOTH members
    {
        Group g(2, 2, 4096, 64, {{0, 1}});
        const int n = 64;
        for (int i = 0; i < 2; ++i) {
            g.m[i].partial.assign((size_t) n, 0.0f);
            for (int j = 0; j < n; ++j) g.m[i].partial[(size_t) j] = (float) ((i + 1) * 100 + j);
        }
        std::vector<std::vector<float>> parts = {g.m[0].partial, g.m[1].partial};
        CHECK(g.run_phase((size_t) n * 4), "the TP2 reduce carries");
        const std::vector<float> want = member_order_sum(parts);
        for (int i = 0; i < 2; ++i) {
            CHECK(g.m[i].partial == want, "member %d lands the member-order sum", i);
            for (int j = 0; j < n; ++j)
                CHECK(g.m[i].partial[(size_t) j] == want[(size_t) j], "element %d bit for bit", j);
        }
        CHECK(g.m[0].comm->moved() == (size_t) n * 4 && g.m[1].comm->moved() == (size_t) n * 4,
              "the moved figure counts the pushes");
        // the seq / slot parity across consecutive sums: seq 1 slot 1, seq 2 slot 0, seq 3 slot 1 ...
        CHECK(g.m[0].comm->seq() == 1, "one reduce: seq 1");
        for (int i = 0; i < 2; ++i) g.m[i].partial.assign((size_t) n, 1.0f);
        CHECK(g.run_phase((size_t) n * 4), "the second reduce carries");
        CHECK(g.m[0].comm->seq() == 2 && g.m[1].comm->seq() == 2, "seq 2 after two reduces");
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < n; ++j) CHECK(g.m[i].partial[(size_t) j] == 2.0f, "the second sum: 1 + 1");
        // the flags: the group's one array - each member stamped its own row to the seqs it pushed
        for (int i = 0; i < 2; ++i)
            for (int s = 0; s < 2; ++s)
                CHECK(g.flags[(size_t) i * 2 + s] <= 2, "the flags stay behind the seq");
        CHECK(g.flags[0 * 2 + 1] >= 1 && g.flags[1 * 2 + 1] >= 1, "both stamped slot 1 (seq 1)");
        CHECK(g.flags[0 * 2 + 0] >= 2 && g.flags[1 * 2 + 0] >= 2, "both stamped slot 0 (seq 2)");
        CHECK(g.dev.syncs > 0, "the stamp synced the stream first");
    }

    // ---- TP4 (the future NVLink V100s' all-peer group): four members, the sum in member order
    {
        Group g(4, 2, 4096, 64, {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}});
        const int n = 32;
        for (int i = 0; i < 4; ++i) {
            g.m[i].partial.assign((size_t) n, 0.0f);
            for (int j = 0; j < n; ++j) g.m[i].partial[(size_t) j] = (float) ((i + 1) * (j + 1));
        }
        std::vector<std::vector<float>> parts;
        for (int i = 0; i < 4; ++i) parts.push_back(g.m[i].partial);
        CHECK(g.run_phase((size_t) n * 4), "the TP4 reduce carries");
        const std::vector<float> want = member_order_sum(parts);
        for (int i = 0; i < 4; ++i)
            CHECK(g.m[i].partial == want, "member %d of 4 lands the member-order sum", i);
        for (int i = 0; i < 4; ++i)
            CHECK(g.m[i].comm->kind() == ex::CommKind::Peer, "the all-peer group is Peer");
    }

    // ---- the bounce across sockets (no P2P in the facts): the chunked ring carries the sum
    {
        Group g(2, 2, 4096, 64, {});   // no p2p pairs: the Peer kinds fall back to the bounce
        const int n = 100;
        for (int i = 0; i < 2; ++i) {
            g.m[i].partial.assign((size_t) n, 0.0f);
            for (int j = 0; j < n; ++j) g.m[i].partial[(size_t) j] = (float) (i * 1000 + j);
        }
        CHECK(g.m[0].comm->kind() == ex::CommKind::HostBounce, "the pair without P2P is the bounce");
        std::vector<std::vector<float>> parts = {g.m[0].partial, g.m[1].partial};
        CHECK(g.run_phase((size_t) n * 4), "the bounce reduce carries");
        const std::vector<float> want = member_order_sum(parts);
        for (int i = 0; i < 2; ++i) CHECK(g.m[i].partial == want, "member %d lands the sum over the bounce", i);
        bool saw_d2h = false, saw_h2d = false;
        for (const auto& c : g.dev.copies) {
            if (c.kind == ex::CopyKind::DeviceToHost) saw_d2h = true;
            if (c.kind == ex::CopyKind::HostToDevice) saw_h2d = true;
        }
        CHECK(saw_d2h && saw_h2d, "the bounce staged through the pinned ring");
        CHECK(g.dev.unpins == 0, "the ring is freed with the Comm (not yet)");
    }

    // ---- the P2P fallback: a Peer kind the device layer says has no P2P is the bounce, per pair - the
    // Comm's own downgrade (glm_tp_comm.hpp:100-106), so the config hands it a Peer link it cannot carry
    {
        FakeDevice dev;   // no p2p at all
        std::vector<char> slots0(2 * 2 * 64, 0), slots1(2 * 2 * 64, 0);
        std::vector<uint64_t> flags0(4, 0), flags1(4, 0);
        std::vector<void*> pr0 = {slots0.data(), slots1.data()}, pr1 = {slots0.data(), slots1.data()};
        NcTpCommConfig c;
        c.rank = 0;
        c.size = 2;
        c.devs = {0, 1};
        c.links = {ex::CommKind::Peer, ex::CommKind::Peer};   // the config names Peer for both peers
        c.devices = &dev;
        c.recv = slots0.data();
        c.peers_recv = pr0.data();
        c.flags = flags0.data();
        c.max_bytes = 64;
        c.slots = 2;
        NcTpComm m0(c);
        CHECK(m0.valid(), "the fallback Comm is valid");
        CHECK(m0.kind() == ex::CommKind::HostBounce, "the Peer kind without P2P downgraded to the bounce");
        c.rank = 1;
        c.recv = slots1.data();
        c.peers_recv = pr1.data();
        c.flags = flags1.data();
        NcTpComm m1(c);
        CHECK(m1.valid() && m1.kind() == ex::CommKind::HostBounce, "the other member too");
    }

    // ---- the refusals: an odd dtype, an over-wide sum, one outstanding, a dead ring
    {
        Group g(2, 2, 64, 64, {{0, 1}});
        Member& M = g.m[0];
        M.partial.assign(8, 1.0f);
        g.m[1].partial.assign(8, 2.0f);
        // the dtype refusals land before a byte moves (no pending, no flags touched)
        CHECK(!M.comm->all_reduce(nullptr, M.partial.data(), 32, ex::DType::Float16), "F16 refuses (F32 only)");
        CHECK(!M.comm->all_reduce(nullptr, M.partial.data(), 32, ex::DType::Int8), "Int8 refuses");
        CHECK(!M.comm->push_reduce(nullptr, nullptr, 16, ex::DType::Float32), "a null buffer refuses");
        CHECK(!M.comm->push_reduce(nullptr, M.partial.data(), 18, ex::DType::Float32), "a partial dtype refuses");
        CHECK(!M.comm->push_reduce(nullptr, M.partial.data(), 65, ex::DType::Float32), "an over-wide sum refuses");
        // one outstanding: both members push, member 0's second push refuses, then both complete
        CHECK(M.comm->push_reduce(nullptr, M.partial.data(), 32, ex::DType::Float32), "member 0 pushes");
        CHECK(!M.comm->push_reduce(nullptr, M.partial.data(), 32, ex::DType::Float32),
              "one outstanding reduce per member");
        CHECK(g.m[1].comm->push_reduce(nullptr, g.m[1].partial.data(), 32, ex::DType::Float32), "member 1 pushes");
        CHECK(M.comm->complete_reduce(nullptr, M.partial.data()), "and it completes");
        CHECK(!M.comm->complete_reduce(nullptr, M.partial.data()), "a second complete refuses");
        CHECK(M.partial[0] == 3.0f, "the sum landed: 1 + 2");
    }
    {
        Group g(2, 2, 4096, 64, {}, true, false);   // no P2P: both members bounce, and the ring will not pin
        for (auto& M : g.m) CHECK(!M.comm->valid(), "a dead ring leaves the Comm invalid");
    }

    // ---- the stall (D-054): a member that never pushes is refused with a logged line and no hang, and
    // a fresh group with the member in it then sums fine
    {
        Group g(2, 2, 4096, 8, {{0, 1}});   // a small poll budget: the wait is bounded
        for (int i = 0; i < 2; ++i) g.m[i].partial.assign(4, 1.0f);
        CHECK(g.m[0].comm->push_reduce(nullptr, g.m[0].partial.data(), 16, ex::DType::Float32), "member 0 pushes");
        // member 1 never pushes: member 0's complete must refuse, bounded
        const bool refused = !g.m[0].comm->complete_reduce(nullptr, g.m[0].partial.data());
        CHECK(refused, "the stalled member is refused, never hung on");
        // a fresh group with the same two members sums fine
        Group g2(2, 2, 4096, 64, {{0, 1}});
        for (int i = 0; i < 2; ++i) g2.m[i].partial.assign(4, (float) (i + 1));
        CHECK(g2.run_phase(16), "the fresh group carries");
        CHECK(g2.m[0].partial[0] == 3.0f && g2.m[1].partial[0] == 3.0f, "and sums in member order");
    }

    std::printf("nemochonk_nc_tp_comm_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}