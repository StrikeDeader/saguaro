// GL0.6's group-Comm test: the family's TP Comm (glm_tp_comm.hpp) over a FAKE device layer - the
// plan's "the fake backend runs PeerComm and HostBounce with 2 and 4 members, including a member
// stalling (no hang, logged per D-054)".  The fake's copies MOVE the bytes (a recording fake proves
// the call shape; this one proves the protocol: the push lands in the receiver's slot, the flag
// stamps, the member-order sum lands the same bits on every member).  The group is driven in the
// Comm's two phases - every member pushes, then every member completes - the concurrency the real
// per-card streams give for free (ik2's tp_push / tp_reduce split).  Held: the two link forms (Peer
// within a pair, HostBounce across sockets - mangonel's 2+2 mixed group included), the P2P fallback
// to the bounce, F32 and F16 sums bitwise against the test's own member-order transcription (F16 with
// DS4 ar_host_sum's clamp / rtne, exercised with a clamping partial and a NaN), the seq / slot parity
// across consecutive sums, the refusals (an over-wide sum, an odd dtype, a dead ring), the one-card
// group, and the stall: a member that never pushes is refused with a logged line and no hang, and a
// fresh group with the member in it then sums fine.
//
// PLAN-gl-speed-tp's two rows ride here too: the family's stage hand-off (glm_handoff.hpp - the
// async push's point-to-point half: the two phases, the peer copy / chunked bounce shapes, the fused
// payload in one transfer per destination, the refusals) and the booking of the two 4-card layouts'
// per-step transfer shapes on mangonel's 2+2 facts (TP4's collectives cross the sockets over the
// bounce; TP2 x 2's never leave their pairs - the only bounce is the hand-off).
#include "glimmer/kernels/glm_handoff.hpp"
#include "glimmer/kernels/glm_tp.hpp"
#include "glimmer/kernels/glm_tp_comm.hpp"

#include "saguaro/kernels/f16_bits.hpp"

#if defined(_WIN32)
#include <fcntl.h>   // _O_BINARY: the captured stderr stays byte for byte
#include <io.h>      // _pipe / _dup / _dup2 / _close / _read: the CRT's own capture calls
#else
#include <unistd.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ex = saguaro::exec;
using namespace glimmer::kernels;

static int g_fail = 0, g_checks = 0;
// (the message part is optional: a bare CHECK(x) prints the condition, CHECK(x, fmt, ...) the
// message - glm_tp_check_msg's no-argument overload takes the empty __VA_ARGS__)
static void glm_tp_check_msg() {}
template <typename... A>
static void glm_tp_check_msg(const char* fmt, A... a) { std::fprintf(stderr, fmt, a...); }

#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s", __FILE__, __LINE__, #c); \
            glm_tp_check_msg(__VA_ARGS__);                             \
            std::fputc('\n', stderr);                                  \
        }                                                              \
    } while (0)

namespace {

/// The fake device layer (comm_test.cpp's shape, with one addition): every call recorded, peer
/// access a settable pair set, pins answered with malloc'd memory - and the copies MOVE the bytes,
/// so a group's slots and flags behave like memory the protocol can rely on.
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
        return 0;
    }
    void host_unpin(void* p) override {
        std::free(p);
        ++unpins;
    }
    void stream_sync(ex::Stream s) override {
        (void) s;
        ++syncs;
    }
};

/// One TP group: `size` members over one fake device layer, each member's recv slots and partial
/// buffer plain memory (the unified addressing the Comm's header names), one shared flags buffer
/// (host-visible memory, zeroed at init - DS4's ArGroup shape).  links[m][j] is member m's link to
/// member j (links[m][m] unused).
struct Group {
    int size = 0;
    int slots = 2;
    int64_t max_bytes = 0;
    FakeDevice dev;
    std::vector<std::vector<char>> recvs;   // [member]: slots * size * max_bytes
    std::vector<std::vector<float>> bufs;   // [member]: the partial (max_bytes / 4 floats)
    std::vector<uint64_t> flags;            // [size][slots], shared
    std::vector<void*> peer_ptrs;           // [size] the recvs' addresses (the config's peers_recv)
    std::vector<std::unique_ptr<GlmTpComm>> comms;
    // the fused path's chunk-sum exchange (PLAN-gl-speed-collectives): per member a chunk-sum buffer
    // ([size] regions of glm_tp_chunk_stride elements), the peers' pointers, the sums flags.  Allocated +
    // wired only when build's `fused` is set; the unfused tests never touch them.
    std::vector<std::vector<char>> sums;
    std::vector<void*> peer_sums_ptrs;
    std::vector<uint64_t> sums_flags;
    bool fused = false;

    void build(int size_, std::vector<std::vector<ex::CommKind>> links, int64_t max_bytes_, int slots_ = 2,
               size_t chunk = 16, bool fail_pin = false, bool fused_ = false) {
        size = size_;
        max_bytes = max_bytes_;
        slots = slots_;
        fused = fused_;
        dev.fail_pin = fail_pin;
        for (int a = 0; a < size; ++a)
            for (int b = 0; b < size; ++b)
                if (a != b) dev.p2p[{a, b}] = links[a][b] == ex::CommKind::Peer;
        recvs.assign(size, std::vector<char>((size_t) slots * size * (size_t) max_bytes, 0));
        bufs.assign(size, std::vector<float>((size_t) max_bytes / 4, 0.0f));
        flags.assign((size_t) size * slots, 0);
        peer_ptrs.assign(size, nullptr);
        for (int j = 0; j < size; ++j) peer_ptrs[j] = recvs[j].data();
        // the fused path's sums: [size] chunk regions a member, sized for the widest sum the slots carry
        // (F32's stride; F16's is twice the elements at half the bytes - the same buffer)
        sums.assign(size, {});
        peer_sums_ptrs.assign(size, nullptr);
        sums_flags.assign((size_t) size * slots, 0);
        if (fused) {
            const int64_t stride = glm_tp_chunk_stride(max_bytes, ex::DType::Float32, size);
            const size_t sums_bytes = (size_t) size * (size_t) stride * sizeof(float);
            for (int m = 0; m < size; ++m) sums[m].assign(sums_bytes, 0);
            for (int j = 0; j < size; ++j) peer_sums_ptrs[j] = sums[j].data();
        }
        comms.clear();
        for (int m = 0; m < size; ++m) {
            GlmTpCommConfig cfg;
            cfg.rank = m;
            cfg.size = size;
            cfg.devs.resize(size);
            for (int j = 0; j < size; ++j) cfg.devs[j] = j;
            cfg.links = links[m];
            cfg.devices = &dev;
            cfg.recv = recvs[m].data();
            cfg.peers_recv = peer_ptrs.data();
            cfg.flags = flags.data();
            cfg.max_bytes = max_bytes;
            cfg.slots = slots;
            cfg.bounce_chunk_bytes = chunk;
            cfg.bounce_ring_slots = 2;
            cfg.stall_polls = 64;
            cfg.fused = fused;
            if (fused) {
                cfg.sums = sums[m].data();
                cfg.peers_sums = peer_sums_ptrs.data();
                cfg.sums_flags = sums_flags.data();
            }
            comms.push_back(std::make_unique<GlmTpComm>(cfg));
        }
    }

    /// The group's all-reduce, in the two phases: every member pushes, then every member completes.
    /// `skip` (>= 0) is the stalled member - it never pushes, so its flag row never stamps.
    bool run_all(ex::DType dt, size_t bytes, int skip = -1) {
        bool ok = true;
        for (int m = 0; m < size; ++m)
            if (m != skip) ok = comms[m]->push_reduce(nullptr, bufs[m].data(), bytes, dt) && ok;
        for (int m = 0; m < size; ++m)
            if (m != skip) ok = comms[m]->complete_reduce(nullptr, bufs[m].data()) && ok;
        return ok;
    }

    /// The fused all-reduce, in its three phases (PLAN-gl-speed-collectives): every member pushes its
    /// partial, then every member reduce-chunks (sums its own chunk + pushes that chunk-sum), then every
    /// member completes (gathers the peers' chunk-sums).  `skip` stalls a member at the push, as run_all's.
    bool run_all_fused(ex::DType dt, size_t bytes, int skip = -1) {
        bool ok = true;
        for (int m = 0; m < size; ++m)
            if (m != skip) ok = comms[m]->push_reduce(nullptr, bufs[m].data(), bytes, dt) && ok;
        for (int m = 0; m < size; ++m)
            if (m != skip) ok = comms[m]->reduce_chunk(nullptr, bufs[m].data()) && ok;
        for (int m = 0; m < size; ++m)
            if (m != skip) ok = comms[m]->complete_chunk(nullptr, bufs[m].data()) && ok;
        return ok;
    }
};

/// The test's own member-order F32 sum (the order fixed; the Comm must land these bits).
void sum_f32_ref(const std::vector<std::vector<float>>& parts, std::vector<float>& out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float a = parts[0][i];
        for (size_t j = 1; j < parts.size(); ++j) a += parts[j][i];
        out[i] = a;
    }
}

/// DS4 ar_host_sum's arithmetic, transcribed here from src/ds4/ds4_host_ar.cpp's contract (each
/// partial to F32 exactly, the adds in member order, the clamp with a NaN to -65504, rtne to FP16 -
/// the tree's numpy-oracle-verified converters do the two ends).
uint16_t sum_f16_ref(const std::vector<std::vector<uint16_t>>& parts, size_t i) {
    float v = maya::kernels::f32_from_f16(parts[0][i]);
    for (size_t j = 1; j < parts.size(); ++j) v += maya::kernels::f32_from_f16(parts[j][i]);
    v = v != v ? -65504.0f : v < -65504.0f ? -65504.0f : v > 65504.0f ? 65504.0f : v;
    return maya::kernels::f16_from_f32(v);
}

std::vector<ex::CommKind> all_links(int size, ex::CommKind k) {
    std::vector<ex::CommKind> row(size, k);
    return row;
}

/// stderr captured across `fn` (the stall case's D-054 log line is part of the contract).
template <typename F>
std::string capture_stderr(F fn) {
    std::fflush(stderr);
#if defined(_WIN32)
    int fds[2];
    if (_pipe(fds, 4096, _O_BINARY) != 0) return "<pipe failed>";
    const int backup = _dup(2);
    _dup2(fds[1], 2);
    fn();
    std::fflush(stderr);
    _dup2(backup, 2);
    _close(backup);
    _close(fds[1]);
    std::string out;
    char buf[4096];
    int n = 0;
    while ((n = _read(fds[0], buf, sizeof buf)) > 0) out.append(buf, (size_t) n);
    _close(fds[0]);
    return out;
#else
    int fds[2];
    if (pipe(fds) != 0) return "<pipe failed>";
    const int backup = dup(2);
    dup2(fds[1], 2);
    fn();
    std::fflush(stderr);
    dup2(backup, 2);
    close(backup);
    close(fds[1]);
    std::string out;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) out.append(buf, (size_t) n);
    close(fds[0]);
    return out;
#endif
}

struct Rng {
    uint64_t s = 0x243F6A8885A308D3ull;
    float next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = (z ^ (z >> 31)) * 0xD1342543EA966F93ull;
        const double u = (double) (z >> 11) * (1.0 / 9007199254740992.0);
        return (float) (2.0 * u - 1.0);
    }
};

}  // namespace

int main() {
    // ---- the one-card group: every verb a no-op that succeeds (NullComm's case) ----
    {
        Group g;
        g.build(1, {all_links(1, ex::CommKind::None)}, 64);
        CHECK(g.comms[0]->valid());
        CHECK(g.comms[0]->kind() == ex::CommKind::None);
        g.bufs[0][0] = 3.0f;
        CHECK(g.comms[0]->all_reduce(nullptr, g.bufs[0].data(), 16, ex::DType::Float32));
        CHECK(g.bufs[0][0] == 3.0f);
        CHECK(g.dev.copies.empty());
    }

    // ---- TP2, all-Peer, F32: the partials land in each other's slots, the sums are the member-
    // order sums bitwise, identical on both members ----
    {
        Group g;
        g.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256);
        Rng rng;
        for (int m = 0; m < 2; ++m)
            for (size_t i = 0; i < 16; ++i) g.bufs[m][i] = rng.next() * (m == 0 ? 1.0f : 0.5f);
        std::vector<float> want(16);
        sum_f32_ref(g.bufs, want, 16);
        CHECK(g.run_all(ex::DType::Float32, 64));
        for (int m = 0; m < 2; ++m)
            for (size_t i = 0; i < 16; ++i) CHECK(g.bufs[m][i] == want[i], "member %d element %zu", m, i);
        // the pushes were peer copies of the whole partial (no chunking on the Peer link)
        CHECK(g.dev.copies.size() == 2);
        for (const auto& c : g.dev.copies) {
            CHECK(c.kind == ex::CopyKind::DeviceToDevice);
            CHECK(c.bytes == 64);
        }
        CHECK(g.dev.syncs >= 2);
    }

    // ---- TP2, all-Peer, F16: DS4's arithmetic bitwise, a clamping partial and a NaN included ----
    {
        Group g;
        g.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256);
        // member 0: ordinary values; member 1: one huge (+70000 -> the clamp) and one NaN partial
        std::vector<uint16_t> p0(16), p1(16);
        Rng rng;
        for (int i = 0; i < 16; ++i) {
            p0[i] = maya::kernels::f16_from_f32(rng.next() * 4.0f);
            p1[i] = maya::kernels::f16_from_f32(rng.next() * 0.25f);
        }
        p1[3] = maya::kernels::f16_from_f32(70000.0f);   // over FP16's range: the clamp
        p1[7] = 0x7FC0u;                                 // a quiet NaN's FP16 bits, on the wire
        std::memcpy(g.bufs[0].data(), p0.data(), 32);
        std::memcpy(g.bufs[1].data(), p1.data(), 32);
        std::vector<std::vector<uint16_t>> parts = {p0, p1};
        CHECK(g.run_all(ex::DType::Float16, 32));
        for (int m = 0; m < 2; ++m) {
            const uint16_t* out = reinterpret_cast<const uint16_t*>(g.bufs[m].data());
            for (int i = 0; i < 16; ++i) CHECK(out[i] == sum_f16_ref(parts, (size_t) i), "member %d element %d", m, i);
        }
        // the NaN partial's sum went where DS4's says: -65504's bits, not a NaN's
        const uint16_t* out0 = reinterpret_cast<const uint16_t*>(g.bufs[0].data());
        CHECK(out0[7] == maya::kernels::f16_from_f32(-65504.0f));
    }

    // ---- TP4, mangonel's 2+2 mixed links: pairs Peer, across sockets HostBounce ----
    {
        Group g;
        // P2P within each socket pair only (mangonel's measured 2+2)
        std::vector<std::vector<ex::CommKind>> links(4);
        for (int m = 0; m < 4; ++m) {
            links[m].assign(4, ex::CommKind::HostBounce);
            for (int j = 0; j < 4; ++j)
                if (j != m) links[m][j] = (m / 2) == (j / 2) ? ex::CommKind::Peer : ex::CommKind::HostBounce;
        }
        g.build(4, links, 512, 2, 32);   // tiny chunks: the chunking is visible in the records
        Rng rng;
        for (int m = 0; m < 4; ++m)
            for (size_t i = 0; i < 32; ++i) g.bufs[m][i] = rng.next();
        std::vector<float> want(32);
        sum_f32_ref(g.bufs, want, 32);
        CHECK(g.run_all(ex::DType::Float32, 128));
        for (int m = 0; m < 4; ++m)
            for (size_t i = 0; i < 32; ++i) CHECK(g.bufs[m][i] == want[i], "member %d element %zu", m, i);
        // the link mix: one peer copy per member (its pair), the other two peers' pushes chunked
        size_t d2d = 0, d2h = 0, h2d = 0;
        for (const auto& c : g.dev.copies) {
            if (c.kind == ex::CopyKind::DeviceToDevice) ++d2d;
            else if (c.kind == ex::CopyKind::DeviceToHost) ++d2h;
            else ++h2d;
        }
        CHECK(d2d == 4);                  // 4 members x 1 in-pair peer each
        CHECK(d2h == 32 && h2d == 32);    // 4 members x 2 cross-socket peers x 4 chunks (128 B / 32 B)
        for (const auto& c : g.dev.copies)
            if (c.kind != ex::CopyKind::DeviceToDevice) CHECK(c.bytes <= 32);
        CHECK(g.comms[0]->kind() == ex::CommKind::HostBounce);   // the group spans a bounce
    }

    // ---- the P2P fallback: a Peer kind the device layer says no P2P to rides the bounce ----
    {
        Group g;
        g.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256, 2, 16);
        g.dev.p2p.clear();   // rebuild with the facts as they are: no pair has P2P
        g.comms.clear();
        for (int m = 0; m < 2; ++m) {
            GlmTpCommConfig cfg;
            cfg.rank = m;
            cfg.size = 2;
            cfg.devs = {0, 1};
            cfg.links = all_links(2, ex::CommKind::Peer);
            cfg.devices = &g.dev;
            cfg.recv = g.recvs[m].data();
            cfg.peers_recv = g.peer_ptrs.data();
            cfg.flags = g.flags.data();
            cfg.max_bytes = 256;
            cfg.slots = 2;
            cfg.bounce_chunk_bytes = 16;
            cfg.stall_polls = 64;
            g.comms.push_back(std::make_unique<GlmTpComm>(cfg));
        }
        CHECK(g.comms[0]->kind() == ex::CommKind::HostBounce);   // the downgrade shows in the kind
        g.bufs[0][0] = 1.0f;
        g.bufs[1][0] = 2.0f;
        CHECK(g.run_all(ex::DType::Float32, 4));
        CHECK(g.bufs[0][0] == 3.0f && g.bufs[1][0] == 3.0f);
        bool all_bounced = true;
        for (const auto& c : g.dev.copies)
            if (c.kind == ex::CopyKind::DeviceToDevice) all_bounced = false;
        CHECK(all_bounced);
    }

    // ---- the seq / slot parity: five consecutive sums, every one correct (no stale slot) ----
    {
        Group g;
        g.build(4, {all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer),
                    all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer)},
                256);
        Rng rng;
        for (int k = 1; k <= 5; ++k) {
            std::vector<std::vector<float>> parts(4, std::vector<float>(8));
            for (int m = 0; m < 4; ++m)
                for (int i = 0; i < 8; ++i) {
                    g.bufs[m][i] = rng.next() * (float) k;
                    parts[m][i] = g.bufs[m][i];
                }
            std::vector<float> want(8);
            sum_f32_ref(parts, want, 8);
            CHECK(g.run_all(ex::DType::Float32, 32));
            for (int m = 0; m < 4; ++m)
                for (int i = 0; i < 8; ++i) CHECK(g.bufs[m][i] == want[i], "sum %d member %d element %d", k, m, i);
            CHECK(g.comms[0]->seq() == (uint64_t) k);
        }
    }

    // ---- the stall: a member that never pushes is refused, logged (D-054), and never hangs ----
    {
        Group g;
        g.build(4, {all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer),
                    all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer)},
                256);
        for (int m = 0; m < 4; ++m)
            for (size_t i = 0; i < 8; ++i) g.bufs[m][i] = 1.0f + (float) m;
        std::string log;
        bool ok[4] = {true, true, true, true};
        log = capture_stderr([&] {
            for (int m = 0; m < 4; ++m)
                if (m != 2) ok[m] = g.comms[m]->push_reduce(nullptr, g.bufs[m].data(), 32, ex::DType::Float32);
            for (int m = 0; m < 4; ++m)
                if (m != 2) ok[m] = g.comms[m]->complete_reduce(nullptr, g.bufs[m].data()) && ok[m];
        });
        for (int m = 0; m < 4; ++m)
            if (m != 2) CHECK(!ok[m], "member %d did not refuse the stalled group", m);
        CHECK(log.find("member 2 stalled") != std::string::npos);   // logged per D-054
        CHECK(log.find("D-054") != std::string::npos);
        // the stalled member's slots did receive the others' pushes (the copies moved bytes)
        size_t into2 = 0;
        for (const auto& c : g.dev.copies)
            if (c.dst_dev == 2) ++into2;
        CHECK(into2 == 3);
        // and a fresh group with all four members in it then sums fine (the protocol recovers)
        Group g2;
        g2.build(4, {all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer),
                     all_links(4, ex::CommKind::Peer), all_links(4, ex::CommKind::Peer)},
                 256);
        for (int m = 0; m < 4; ++m) g2.bufs[m][0] = (float) (m + 1);
        CHECK(g2.run_all(ex::DType::Float32, 32));
        for (int m = 0; m < 4; ++m) CHECK(g2.bufs[m][0] == 10.0f);   // 1 + 2 + 3 + 4, every member
    }

    // ---- the refusals: an over-wide sum, an odd dtype, a dead ring, a bad config ----
    {
        Group g;
        g.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 64);
        CHECK(!g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 65, ex::DType::Float32));   // over the slot
        CHECK(!g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 7, ex::DType::Float16));    // odd bytes
        CHECK(!g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 8, ex::DType::Float64));    // not a wire dtype
        CHECK(!g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 8, ex::DType::Int32));
        CHECK(!g.comms[0]->push_reduce(nullptr, nullptr, 8, ex::DType::Float32));
        CHECK(g.comms[0]->push_reduce(nullptr, g.bufs[0].data(), 0, ex::DType::Float32));     // 0 bytes: true
        CHECK(g.comms[0]->complete_reduce(nullptr, g.bufs[0].data()));
        CHECK(g.dev.copies.empty());                                                           // ...and nothing queued
        CHECK(!g.comms[0]->complete_reduce(nullptr, g.bufs[0].data()));                        // nothing pending now
        // the collectives the group does not carry answer false (the caller escalates)
        char buf[16];
        CHECK(!g.comms[0]->all_gather(nullptr, buf, buf, 8, ex::DType::Float32));
        CHECK(!g.comms[0]->send(nullptr, 1, buf, 8));
        CHECK(!g.comms[0]->recv(nullptr, 1, buf, 8));
        // a ring that will not pin leaves the Comm invalid (HostBounceComm's contract)
        Group dead;
        dead.build(2, {all_links(2, ex::CommKind::HostBounce), all_links(2, ex::CommKind::HostBounce)}, 64, 2, 16,
                   true);
        CHECK(!dead.comms[0]->valid());
        CHECK(!dead.comms[0]->all_reduce(nullptr, dead.bufs[0].data(), 16, ex::DType::Float32));
        CHECK(dead.dev.copies.empty());
        // the parity rule: a group of more than one member refuses fewer than two slots
        Group tight;
        tight.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 64, 1);
        CHECK(!tight.comms[0]->valid());
        // a bad rank / size is refused at construction
        GlmTpCommConfig bad;
        bad.rank = 5;
        bad.size = 2;
        CHECK(!GlmTpComm(bad).valid());
        // one outstanding reduce per member: a second push before the complete refuses
        Group g3;
        g3.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 64);
        CHECK(g3.comms[0]->push_reduce(nullptr, g3.bufs[0].data(), 16, ex::DType::Float32));
        CHECK(!g3.comms[0]->push_reduce(nullptr, g3.bufs[0].data(), 16, ex::DType::Float32));
    }

    // ---- PLAN-gl-speed-collectives: the fused reduce-scatter + all-gather (DS4's ar_rs shape,
    // src/ds4/ds4_kernels.cu:3746).  The group's sum runs as three phases - push the partials, then every
    // member reduce-chunks (sums ITS OWN chunk in member order and pushes that chunk-sum), then every
    // member gathers the peers' chunk-sums.  Held: the bits are the unfused path's bitwise (sum_f32_ref /
    // sum_f16_ref, identical on every member - the switch's two arms agree), the per-member add work is
    // the chunk's not the whole's, a stalled member is refused at the chunk phase (D-054, no hang), and a
    // fused group without its sums buffers is invalid. ----
    {
        // TP2, all-Peer, F32: the fused sum is the member-order sum bitwise, on both members
        Group gf;
        gf.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256, 2, 16, false, true);
        CHECK(gf.comms[0]->valid() && gf.comms[0]->fused());
        Rng rng;
        for (int m = 0; m < 2; ++m)
            for (size_t i = 0; i < 16; ++i) gf.bufs[m][i] = rng.next() * (m == 0 ? 1.0f : 0.5f);
        std::vector<float> want(16);
        sum_f32_ref(gf.bufs, want, 16);
        const std::vector<std::vector<float>> gf_parts = gf.bufs;   // the partials, before the sum overwrites them
        CHECK(gf.run_all_fused(ex::DType::Float32, 64));
        for (int m = 0; m < 2; ++m)
            for (size_t i = 0; i < 16; ++i) CHECK(gf.bufs[m][i] == want[i], "fused member %d element %zu", m, i);
        // the fused path moved the partials AND the chunk-sums (the second exchange): more copies than the
        // unfused path's two, and a chunk-sum push per member (n/2 = 8 floats = 32 B each here)
        CHECK(gf.dev.copies.size() > 2);
        size_t chunk_pushes = 0;
        for (const auto& c : gf.dev.copies)
            if (c.bytes == 32) ++chunk_pushes;   // the 8-float chunk-sums (pushed + gathered)
        CHECK(chunk_pushes >= 2);
        // the SAME partials through the UNFUSED path land the same bits (the switch's two arms agree)
        Group gu;
        gu.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256);
        for (int m = 0; m < 2; ++m)
            for (size_t i = 0; i < 16; ++i) gu.bufs[m][i] = gf_parts[m][i];
        CHECK(gu.run_all(ex::DType::Float32, 64));
        for (int m = 0; m < 2; ++m)
            for (size_t i = 0; i < 16; ++i) CHECK(gu.bufs[m][i] == want[i], "unfused member %d element %zu", m, i);

        // TP4, mangonel's 2+2 mixed links (pairs Peer, across sockets HostBounce): the fused sum is still
        // the member-order sum bitwise, and the chunk-sums ride the same per-pair links as the partials
        Group g4;
        std::vector<std::vector<ex::CommKind>> links(4);
        for (int m = 0; m < 4; ++m) {
            links[m].assign(4, ex::CommKind::HostBounce);
            for (int j = 0; j < 4; ++j)
                if (j != m) links[m][j] = (m / 2) == (j / 2) ? ex::CommKind::Peer : ex::CommKind::HostBounce;
        }
        g4.build(4, links, 512, 2, 32, false, true);
        CHECK(g4.comms[0]->valid() && g4.comms[0]->fused());
        Rng rng4;
        for (int m = 0; m < 4; ++m)
            for (size_t i = 0; i < 32; ++i) g4.bufs[m][i] = rng4.next() * (1.0f + (float) m);
        std::vector<float> want4(32);
        sum_f32_ref(g4.bufs, want4, 32);
        CHECK(g4.run_all_fused(ex::DType::Float32, 128));
        for (int m = 0; m < 4; ++m)
            for (size_t i = 0; i < 32; ++i) CHECK(g4.bufs[m][i] == want4[i], "fused TP4 member %d element %zu", m, i);
        // no peer copy crosses a socket (the within-pair rule holds for the chunk-sums too)
        bool cross_peer = false;
        for (const auto& c : g4.dev.copies)
            if (c.kind == ex::CopyKind::DeviceToDevice && ((int) c.dst_dev / 2) != ((int) c.src_dev / 2))
                cross_peer = true;
        CHECK(!cross_peer);

        // TP2, F16: DS4's arithmetic bitwise through the fused path too (a clamping partial + a NaN)
        Group g16;
        g16.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256, 2, 16, false, true);
        std::vector<uint16_t> p0(16), p1(16);
        Rng rng16;
        for (int i = 0; i < 16; ++i) {
            p0[i] = maya::kernels::f16_from_f32(rng16.next() * 4.0f);
            p1[i] = maya::kernels::f16_from_f32(rng16.next() * 0.25f);
        }
        p1[3] = maya::kernels::f16_from_f32(70000.0f);
        p1[7] = 0x7FC0u;
        std::memcpy(g16.bufs[0].data(), p0.data(), 32);
        std::memcpy(g16.bufs[1].data(), p1.data(), 32);
        std::vector<std::vector<uint16_t>> parts16 = {p0, p1};
        CHECK(g16.run_all_fused(ex::DType::Float16, 32));
        for (int m = 0; m < 2; ++m) {
            const uint16_t* out = reinterpret_cast<const uint16_t*>(g16.bufs[m].data());
            for (int i = 0; i < 16; ++i)
                CHECK(out[i] == sum_f16_ref(parts16, (size_t) i), "fused F16 member %d element %d", m, i);
        }

        // the stall at the chunk phase: a member that pushes but never reduce-chunks is refused at the
        // all-gather (D-054, logged, no hang) - the partial landed, the chunk-sum did not
        {
            Group gs;
            gs.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256, 2, 16, false,
                     true);
            for (int m = 0; m < 2; ++m)
                for (size_t i = 0; i < 16; ++i) gs.bufs[m][i] = 1.0f + (float) i;
            CHECK(gs.comms[0]->push_reduce(nullptr, gs.bufs[0].data(), 64, ex::DType::Float32));
            CHECK(gs.comms[1]->push_reduce(nullptr, gs.bufs[1].data(), 64, ex::DType::Float32));
            CHECK(gs.comms[0]->reduce_chunk(nullptr, gs.bufs[0].data()));   // member 0 chunks + pushes
            // member 1 never reduce-chunks: member 0's complete_chunk waits for member 1's chunk-sum and
            // is refused (the bounded poll, stall_polls = 64), logged
            std::string err = capture_stderr([&] { CHECK(!gs.comms[0]->complete_chunk(nullptr, gs.bufs[0].data())); });
            CHECK(err.find("stalled") != std::string::npos);
            CHECK(err.find("all-gather") != std::string::npos);
        }

        // the config refuses a fused group without its sums buffers, and the chunk verbs answer false on
        // an unfused Comm (the caller drives the right phases for the path it built)
        {
            GlmTpCommConfig cfg;
            cfg.rank = 0;
            cfg.size = 2;
            cfg.devs = {0, 1};
            cfg.links = {ex::CommKind::Peer, ex::CommKind::Peer};
            FakeDevice dv;
            dv.p2p[{0, 1}] = true;
            cfg.devices = &dv;
            std::vector<char> recv0((size_t) 2 * 2 * 64, 0), recv1 = recv0;
            std::vector<void*> pr = {recv0.data(), recv1.data()};
            std::vector<uint64_t> fl(4, 0);
            cfg.recv = recv0.data();
            cfg.peers_recv = pr.data();
            cfg.flags = fl.data();
            cfg.max_bytes = 64;
            cfg.slots = 2;
            cfg.fused = true;   // but no sums / peers_sums / sums_flags
            CHECK(!GlmTpComm(cfg).valid());
            Group gu;
            gu.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 256);
            CHECK(!gu.comms[0]->fused());
            CHECK(!gu.comms[0]->reduce_chunk(nullptr, gu.bufs[0].data()));
            CHECK(!gu.comms[0]->complete_chunk(nullptr, gu.bufs[0].data()));
        }
    }

    // ---- glm_handoff.hpp: the family's stage hand-off (PLAN-gl-speed-tp's async pushes): the Comm's
    // two phases over a point-to-point pair - one peer copy within a socket pair, the chunked bounce
    // across it, the fused payload in ONE transfer per destination, the refusals (PLAT-5) ----
    {
        FakeDevice dev;
        dev.p2p[{0, 1}] = true;
        std::vector<float> src(16), dst(16, 0.0f);
        for (int i = 0; i < 16; ++i) src[i] = (float) i;
        GlmHandoffConfig c;
        c.kind = ex::CommKind::Peer;
        c.src = 0;
        c.dst = 1;
        c.devices = &dev;
        GlmHandoff h(c);
        CHECK(h.valid() && h.kind() == ex::CommKind::Peer);
        CHECK(h.push(nullptr, dst.data(), src.data(), 64));
        CHECK(!h.push(nullptr, dst.data(), src.data(), 64));   // one outstanding per hand-off
        CHECK(h.complete(nullptr));
        CHECK(!h.complete(nullptr));                           // nothing pending now
        CHECK(h.moved() == 64);
        CHECK(dev.copies.size() == 1);
        CHECK(dev.copies[0].kind == ex::CopyKind::DeviceToDevice);
        CHECK(dev.copies[0].bytes == 64 && dev.copies[0].dst_dev == 1 && dev.copies[0].src_dev == 0);
        CHECK(dev.syncs >= 1);
        CHECK(dst == src);   // the fake's copies MOVE the bytes
        // 0 bytes: the push queues nothing, the complete succeeds (the Comm's zero-byte case)
        CHECK(h.push(nullptr, dst.data(), src.data(), 0));
        CHECK(h.complete(nullptr));
        CHECK(dev.copies.size() == 1);
        // the bounce shape: the payload chunked through the pinned ring, both legs per chunk
        FakeDevice dev2;
        GlmHandoffConfig c2;
        c2.kind = ex::CommKind::HostBounce;
        c2.src = 0;
        c2.dst = 1;
        c2.devices = &dev2;
        c2.bounce_chunk_bytes = 16;
        GlmHandoff h2(c2);
        CHECK(h2.valid() && h2.kind() == ex::CommKind::HostBounce);
        std::vector<float> s2(10, 3.0f), d2(10, 0.0f);   // 40 bytes over 16-byte chunks
        CHECK(h2.push(nullptr, d2.data(), s2.data(), 40));
        CHECK(h2.complete(nullptr));
        CHECK(h2.moved() == 40);
        CHECK(dev2.copies.size() == 6);   // 3 chunks (16 + 16 + 8) x 2 legs
        size_t i = 0;
        const size_t lens[3] = {16, 16, 8};
        for (int ch = 0; ch < 3; ++ch) {
            CHECK(dev2.copies[i].kind == ex::CopyKind::DeviceToHost && dev2.copies[i].bytes == lens[ch]);
            CHECK(dev2.copies[i + 1].kind == ex::CopyKind::HostToDevice && dev2.copies[i + 1].bytes == lens[ch]);
            i += 2;
        }
        CHECK(d2 == s2);
        // the per-pair fallback: a Peer kind without P2P rides the bounce (GlmTpComm's one sentence)
        FakeDevice dev3;   // no p2p recorded
        GlmHandoffConfig c3 = c;
        c3.devices = &dev3;
        GlmHandoff h3(c3);
        CHECK(h3.valid() && h3.kind() == ex::CommKind::HostBounce);
        // the refusals: no device layer, a card to itself, a ring that will not pin
        GlmHandoffConfig bad;
        CHECK(!GlmHandoff(bad).valid());
        GlmHandoffConfig same = c;
        same.dst = 0;
        CHECK(!GlmHandoff(same).valid());
        FakeDevice dev4;
        dev4.fail_pin = true;
        GlmHandoffConfig c4;
        c4.kind = ex::CommKind::HostBounce;
        c4.src = 0;
        c4.dst = 1;
        c4.devices = &dev4;
        GlmHandoff h4(c4);
        CHECK(!h4.valid());
        CHECK(!h4.push(nullptr, dst.data(), src.data(), 16));
        CHECK(!h4.complete(nullptr));
        CHECK(dev4.unpins == 0);   // the dead ring left nothing pinned
    }

    // ---- PLAN-gl-speed-tp's booking: the two 4-card layouts' per-step transfer shapes on mangonel's
    // 2+2 facts (P2P within 0-1 / 2-3 only).  TP4: one group of four over the mixed links - every
    // within-pair leg a peer copy, every cross-socket push the chunked bounce (GR11: the collectives
    // cross the sockets); TP2 x 2: two TP2 groups inside the pairs - no collective ever leaves its
    // pair, and the only bounce in a step is the stage hand-off: one fused transfer per destination
    // (a token crosses the socket once). ----
    {
        const size_t SUM = 128;   // the sum's bytes (the test's slot figures)
        // TP4, mangonel's measured 2+2 links (the mixed-group section's shape), one all-reduce
        Group g4;
        std::vector<std::vector<ex::CommKind>> links(4);
        for (int m = 0; m < 4; ++m) {
            links[m].assign(4, ex::CommKind::HostBounce);
            for (int j = 0; j < 4; ++j)
                if (j != m) links[m][j] = (m / 2) == (j / 2) ? ex::CommKind::Peer : ex::CommKind::HostBounce;
        }
        g4.build(4, links, 512, 2, 32);
        for (int m = 0; m < 4; ++m)
            for (size_t k = 0; k < 32; ++k) g4.bufs[m][k] = 1.0f + (float) k;
        CHECK(g4.run_all(ex::DType::Float32, SUM));
        size_t d2d = 0, legs = 0;
        bool cross_peer = false;
        for (const auto& cp : g4.dev.copies) {
            if (cp.kind == ex::CopyKind::DeviceToDevice) {
                ++d2d;
                if (((int) cp.dst_dev / 2) != ((int) cp.src_dev / 2)) cross_peer = true;
            } else {
                ++legs;
            }
        }
        CHECK(d2d == 4);     // the four within-pair peer copies (one a member)
        CHECK(!cross_peer);  // no peer copy crosses a socket
        CHECK(legs == 64);   // 4 members x 2 cross-socket peers x 4 chunks (128 / 32) x 2 legs
        // TP2 x 2: two TP2 groups inside the pairs - the collectives never leave the pair
        for (int grp = 0; grp < 2; ++grp) {
            Group g2;
            g2.build(2, {all_links(2, ex::CommKind::Peer), all_links(2, ex::CommKind::Peer)}, 512, 2, 32);
            for (int m = 0; m < 2; ++m)
                for (size_t k = 0; k < 32; ++k) g2.bufs[m][k] = 2.0f + (float) k;
            CHECK(g2.run_all(ex::DType::Float32, SUM));
            CHECK(g2.dev.copies.size() == 2);   // one peer copy a member, no bounce
            for (const auto& cp : g2.dev.copies) {
                CHECK(cp.kind == ex::CopyKind::DeviceToDevice);
                CHECK(((int) cp.dst_dev / 2) == ((int) cp.src_dev / 2));
            }
        }
        // the hand-off across the sockets (mangonel's boundary): the fused payload - x then cur, one
        // transfer per destination - chunked through the pinned ring
        const size_t PAY = 128;
        FakeDevice hdev;
        std::vector<char> hand(PAY), rx(PAY, 0);
        for (size_t k = 0; k < PAY; ++k) hand[k] = (char) (k + 1);
        GlmHandoffConfig hc;
        hc.kind = ex::CommKind::HostBounce;
        hc.src = 1;
        hc.dst = 2;
        hc.devices = &hdev;
        hc.bounce_chunk_bytes = 32;
        GlmHandoff hbc(hc);
        CHECK(hbc.valid() && hbc.kind() == ex::CommKind::HostBounce);
        CHECK(hbc.push(nullptr, rx.data(), hand.data(), PAY));   // ONE push: the whole payload
        CHECK(hbc.complete(nullptr));
        CHECK(hbc.moved() == PAY);
        CHECK(hdev.copies.size() == 8);   // 4 chunks x 2 legs - one transfer per destination
        CHECK(std::memcmp(rx.data(), hand.data(), PAY) == 0);
        // within a pair (the layer split inside a pair, or a single-pair box's boundary): one copy
        FakeDevice hdev2;
        hdev2.p2p[{1, 2}] = true;
        GlmHandoffConfig hc2;
        hc2.kind = ex::CommKind::Peer;
        hc2.src = 1;
        hc2.dst = 2;
        hc2.devices = &hdev2;
        GlmHandoff hpeer(hc2);
        std::vector<char> rx2(PAY, 0);
        CHECK(hpeer.push(nullptr, rx2.data(), hand.data(), PAY));
        CHECK(hpeer.complete(nullptr));
        CHECK(hdev2.copies.size() == 1 && hdev2.copies[0].bytes == PAY);   // one copy, the whole payload
        CHECK(std::memcmp(rx2.data(), hand.data(), PAY) == 0);
        // the plan's figures, booked from the shapes above (52 layers, 2 sums a layer, the step's width
        // 1..16 at n_embd 6,656): TP4 pushes 104 x 4 x 2 cross-socket pairs of slots a step, every one
        // the bounce; TP2 x 2 keeps all 104 collectives inside the pairs (2 peer copies a collective)
        // and the hand-off takes 2 destinations x one fused transfer - a token crosses the socket once.
        std::printf("booking: TP4 - 104 collectives/step, 832 cross-socket push pairs a step, every one "
                    "the bounce; TP2 x 2 - 104 within-pair collectives + 2 fused hand-off transfers\n");
    }

    if (g_fail == 0) {
        std::printf("glm_tp_comm_test: %d checks OK\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "glm_tp_comm_test: %d checks, %d FAILURES\n", g_checks, g_fail);
    return 1;
}