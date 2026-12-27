// tools/bench/comm_bench/bench_core.hpp - the comm bench's core (PLAN-p9-comm-bench: "the bench that decides
// where each engine switches to exec::Comm").  For each card pair the box has, time all-reduce / all-gather /
// send / recv at the engines' real message sizes (sizes.hpp) through each exec::Comm implementation (NCCL /
// RCCL where the build has one, the peer copy, the host bounce) AND through the engine's current path where
// it can be called standalone (the raw peer copy with each side its own allocation - ik2_main.cu:3793's shape
// - and DS4's host all-reduce, whose CPU half is the engine's own ar_host_sum, src/ds4/ds4_host_ar.cpp),
// median of 200 with 20 warm-up, and print a table + JSON.  --fake runs the whole flow on the CPU fake device
// (the plan's "CPU tests for --fake"); the card runs are the manager's.
//
// The bench is a load-time probe's stand-in where the probe does not exist yet: it enables peer access itself
// (the probe's job per device_api.hpp's header - peer_experts.cpp enables it at load today) and fills
// pick_comm's LinkFacts from what it can read (the P2P matrix; no NVLink figure - the pick column is then
// informational, the implementations are measured whatever the pick says).
//
// One note on the Comm implementations' addressing: PeerComm / HostBounceComm take ONE buffer pointer and
// copy between the same offset on the two cards (comm_impl.hpp's "one unified address space" note), while
// the engines' own P2P copies (ik2_main.cu:3793, peer_experts.cpp's p2p_copies_data) use one allocation per
// card.  The bench measures the implementations as they are and the engines' shape as its own row
// (engine/peer-copy, verified to land), so a card run shows both.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "saguaro/exec/comm_impl.hpp"
#include "sizes.hpp"

// The toolkit headers at global scope, exactly as device_api.hpp places them (a namespace-scoped include
// drags every cuda name into saguaro::exec and breaks the toolkit's own forwarders).
#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)
#include <cuda_runtime.h>
#elif (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)
#include <hip/hip_runtime.h>
#endif

// DS4's host all-reduce CPU half (src/ds4/ds4_host_ar.cpp, declared at src/ds4/ds4_kernels.cuh:649 - a CUDA
// header the bench cannot include, so the prototype is restated here; the bench target links the .cpp).
namespace maya::ds4 {
void ar_host_sum(const uint16_t* const* rows, int nm, uint16_t* out, size_t i0, size_t i1);
}

namespace bench {

using namespace saguaro::exec;   // Comm, make_comm, CommConfig, DeviceApi, DType, pick_comm, ...

// ---- the run's shapes ---------------------------------------------------------------------------------------

struct BenchDeviceFact {
    int id = -1;
    std::string name;
    uint64_t vram_bytes = 0;
};

/// One measured row: the pair, what pick_comm says about it, the size, the implementation, the op, and the
/// timing.  ok = the verbs answered true / the copies ran / (where verified) the bytes landed.
struct Row {
    int a = -1, b = -1;
    std::string pick;
    std::string size;
    size_t bytes = 0;
    std::string impl;
    std::string op;
    double median_ms = 0, min_ms = 0, max_ms = 0;
    long iters = 0;
    bool ok = true;
    std::string note;
};

struct Options {
    bool fake = false;              // the CPU fake device (the whole flow, for tests)
    int fake_cards = 4;             // --fake's card count (the pair rule below; 1 = the one-card no-op)
    int iters = 200;                // the timed iterations (the plan: median of 200)
    int warmup = 20;                // the warm-up iterations dropped from the median
    size_t ds4_dim = kDs4DimDefault;
    std::vector<SizeEntry> extra;   // --size ID=BYTES rows
    bool replace_sizes = false;     // the tests' flow: extra alone, no default table (a 4 KB row keeps a fake
                                    // run's memcpy wall time small)
    std::string json_out;           // where the JSON goes (empty: not written)
};

struct BenchResult {
    std::string mode = "none";      // fake / cuda / hip / none
    std::vector<BenchDeviceFact> devices;
    std::vector<SizeEntry> sizes;
    std::vector<Row> rows;
    bool noop = false;              // one card: nothing to measure (ARCH 6: "Metal: single device, no Comm")
};

// ---- the backend: what the bench needs beyond the Comm layer --------------------------------------------------

/// Enumeration, allocation, streams, events and peer access - the pieces the device layer (device_api.hpp)
/// deliberately does not carry.  The Comm implementations still get a DeviceApi (the real one under their
/// build flags, the fake's below under --fake).
struct Backend {
    virtual ~Backend() = default;
    virtual int device_count() = 0;
    virtual void device_info(int dev, std::string& name, uint64_t& vram_bytes) = 0;
    virtual int set_device(int dev) = 0;
    virtual int alloc(void** p, size_t bytes) = 0;
    virtual void dealloc(void* p) = 0;
    virtual int stream_create(void** s) = 0;
    virtual void stream_destroy(void* s) = 0;
    virtual int event_create(void** e) = 0;
    virtual void event_destroy(void* e) = 0;
    virtual void event_record(void* e, void* s) = 0;
    /// Wait for e1 and return the milliseconds between e0 and e1 (0 on success, non-zero on failure).
    virtual int event_ms(void* e0, void* e1, double* ms) = 0;
    virtual bool can_access_peer(int a, int b) = 0;
    /// Enable a -> b's peer access (the bench's stand-in for the probe's load-time enable).
    virtual int enable_peer(int a, int b) = 0;
};

inline double wall_ms() {
    static const auto t0 = std::chrono::steady_clock::now();
    const auto t = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t - t0).count();
}

/// The fake box's P2P rule: pairs of cards (2k, 2k+1) - mangonel's 2+2 shape generalised (comm_test.cpp's
/// eight-card box), so a --fake run exercises a peer pair, a host-bounce pair and the one-card no-op.
inline bool fake_p2p(int a, int b) {
    return a != b && (a >> 1) == (b >> 1);
}

// ---- the fake device layer (--fake): real memcpy between host buffers, wall-clock timing --------------------

struct FakeDevice final : DeviceApi {
    bool can_access_peer(int a, int b) override { return fake_p2p(a, b); }
    int copy(void* dst, int, const void* src, int, size_t bytes, CopyKind, Stream) override {
        if (bytes > 0 && dst != nullptr && src != nullptr) std::memcpy(dst, src, bytes);
        return 0;
    }
    int host_pin(void** p, size_t bytes) override {
        *p = std::malloc(bytes == 0 ? 1 : bytes);
        return *p == nullptr ? 2 : 0;
    }
    void host_unpin(void* p) override { std::free(p); }
    void stream_sync(Stream) override {}
};

struct FakeBackend final : Backend {
    explicit FakeBackend(int cards) : cards_(cards < 1 ? 1 : cards) {}
    int device_count() override { return cards_; }
    void device_info(int dev, std::string& name, uint64_t& vram_bytes) override {
        name = "Fake Card " + std::to_string(dev);
        vram_bytes = 15ull << 30;
    }
    int set_device(int) override { return 0; }
    int alloc(void** p, size_t bytes) override {
        *p = std::malloc(bytes == 0 ? 1 : bytes);
        return *p == nullptr ? 2 : 0;
    }
    void dealloc(void* p) override { std::free(p); }
    int stream_create(void** s) override {
        *s = new int(0);
        return 0;
    }
    void stream_destroy(void* s) override { delete static_cast<int*>(s); }
    int event_create(void** e) override {
        *e = new double(0);
        return 0;
    }
    void event_destroy(void* e) override { delete static_cast<double*>(e); }
    void event_record(void* e, void*) override { *static_cast<double*>(e) = wall_ms(); }
    int event_ms(void* e0, void* e1, double* ms) override {
        // (a no-op copy can fall within one tick of the clock - 41 ns on Apple - and 0 ms reads as a failure)
        *ms = std::max(*static_cast<double*>(e1) - *static_cast<double*>(e0), 1e-6);
        return 0;
    }
    bool can_access_peer(int a, int b) override { return fake_p2p(a, b); }
    int enable_peer(int, int) override { return 0; }

private:
    int cards_;
};

// ---- the real backends (the build flags' device layers' toolkit siblings) --------------------------------------

#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)

struct CudaBackend final : Backend {
    int device_count() override {
        int n = 0;
        return cudaGetDeviceCount(&n) == cudaSuccess ? n : -1;
    }
    void device_info(int dev, std::string& name, uint64_t& vram_bytes) override {
        cudaDeviceProp p;
        name.clear();
        vram_bytes = 0;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            name = p.name;
            vram_bytes = static_cast<uint64_t>(p.totalGlobalMem);
        }
    }
    int set_device(int dev) override { return static_cast<int>(cudaSetDevice(dev)); }
    int alloc(void** p, size_t bytes) override { return static_cast<int>(cudaMalloc(p, bytes)); }
    void dealloc(void* p) override { cudaFree(p); }
    int stream_create(void** s) override { return static_cast<int>(cudaStreamCreate(reinterpret_cast<cudaStream_t*>(s))); }
    void stream_destroy(void* s) override { cudaStreamDestroy(static_cast<cudaStream_t>(s)); }
    int event_create(void** e) override { return static_cast<int>(cudaEventCreate(reinterpret_cast<cudaEvent_t*>(e))); }
    void event_destroy(void* e) override { cudaEventDestroy(static_cast<cudaEvent_t>(e)); }
    void event_record(void* e, void* s) override {
        cudaEventRecord(static_cast<cudaEvent_t>(e), static_cast<cudaStream_t>(s));
    }
    int event_ms(void* e0, void* e1, double* ms) override {
        if (cudaEventSynchronize(static_cast<cudaEvent_t>(e1)) != cudaSuccess) return 1;
        float f = 0;
        if (cudaEventElapsedTime(&f, static_cast<cudaEvent_t>(e0), static_cast<cudaEvent_t>(e1)) != cudaSuccess)
            return 1;
        *ms = static_cast<double>(f);
        return 0;
    }
    bool can_access_peer(int a, int b) override {
        int can = 0;
        return cudaDeviceCanAccessPeer(&can, a, b) == cudaSuccess && can != 0;
    }
    int enable_peer(int a, int b) override {
        cudaSetDevice(a);
        const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) return 0;
        return static_cast<int>(e);
    }
};

#elif (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)

struct HipBackend final : Backend {
    int device_count() override {
        int n = 0;
        return hipGetDeviceCount(&n) == hipSuccess ? n : -1;
    }
    void device_info(int dev, std::string& name, uint64_t& vram_bytes) override {
        hipDeviceProp_t p;
        name.clear();
        vram_bytes = 0;
        if (hipGetDeviceProperties(&p, dev) == hipSuccess) {
            name = p.name;
            vram_bytes = static_cast<uint64_t>(p.totalGlobalMem);
        }
    }
    int set_device(int dev) override { return static_cast<int>(hipSetDevice(dev)); }
    int alloc(void** p, size_t bytes) override { return static_cast<int>(hipMalloc(p, bytes)); }
    void dealloc(void* p) override { hipFree(p); }
    int stream_create(void** s) override { return static_cast<int>(hipStreamCreate(reinterpret_cast<hipStream_t*>(s))); }
    void stream_destroy(void* s) override { hipStreamDestroy(static_cast<hipStream_t>(s)); }
    int event_create(void** e) override { return static_cast<int>(hipEventCreate(reinterpret_cast<hipEvent_t*>(e))); }
    void event_destroy(void* e) override { hipEventDestroy(static_cast<hipEvent_t>(e)); }
    void event_record(void* e, void* s) override {
        hipEventRecord(static_cast<hipEvent_t>(e), static_cast<hipStream_t>(s));
    }
    int event_ms(void* e0, void* e1, double* ms) override {
        if (hipEventSynchronize(static_cast<hipEvent_t>(e1)) != hipSuccess) return 1;
        float f = 0;
        if (hipEventElapsedTime(&f, static_cast<hipEvent_t>(e0), static_cast<hipEvent_t>(e1)) != hipSuccess) return 1;
        *ms = static_cast<double>(f);
        return 0;
    }
    bool can_access_peer(int a, int b) override {
        int can = 0;
        return hipDeviceCanAccessPeer(&can, a, b) == hipSuccess && can != 0;
    }
    int enable_peer(int a, int b) override {
        hipSetDevice(a);
        const hipError_t e = hipDeviceEnablePeerAccess(b, 0);
        if (e == hipErrorPeerAccessAlreadyEnabled) return 0;
        return static_cast<int>(e);
    }
};

#endif  // the build flags' device layers

// ---- the NCCL/RCCL group (SAGUARO_EXEC_NCCL builds only) --------------------------------------------------------

#if defined(SAGUARO_EXEC_NCCL)

/// A two-rank NCCL/RCCL group over one card pair, both ranks driven from this process - the bench doing the
/// engine's load-time job (ncclCommInitRank and friends; comm_impl.hpp's header).  Each rank's worker thread
/// owns that rank's communicator, stream and events and waits for the generation the driver bumps; the
/// driver publishes one op, both ranks enqueue it, and the run returns the slower rank's milliseconds (the
/// per-rank figures stay in elapsed[]: the send row times the sender, the recv row the receiver).
struct NcclGroup {
    enum OpId { kAllReduce, kAllGather, kSend };
    struct Op {
        int id = kAllReduce;
        size_t bytes = 0;   // all_reduce / send: the buffer's bytes; all_gather: one rank's send_bytes
        void* buf[2] = {nullptr, nullptr};
        void* gather[2] = {nullptr, nullptr};   // all_gather's receive buffers (2 x bytes)
    };

    Backend* backend = nullptr;
    int devs[2] = {-1, -1};
    ncclUniqueId id;
    ncclComm_t raw[2] = {nullptr, nullptr};
    std::unique_ptr<Comm> comms[2];
    void* streams[2] = {nullptr, nullptr};
    void* ev0[2] = {nullptr, nullptr};
    void* ev1[2] = {nullptr, nullptr};
    std::thread workers[2];
    std::atomic<int> gen{0};
    std::atomic<bool> stop{false};
    std::atomic<bool> ready[2];
    std::atomic<int> enqueued[2];
    Op op;
    double elapsed[2] = {0, 0};
    std::atomic<int> fail{0};   // 0 none, 1 set_device, 2 ncclCommInitRank, 3 the init timeout (the worker
                                // threads' one channel back - a std::string here would race start()'s poll)
    /// True when a worker was detached on a failure path: it may still be inside ncclCommInitRank (the very
    /// case the detach exists for) and will touch this group - id, raw[], op, the atomics - and the backend
    /// when it returns.  The caller must then leak the group AND the backend for the process's lifetime
    /// instead of freeing them (REVIEW-RESULT F1: destroying them was the use-after-free).
    bool workers_detached = false;

    NcclGroup() {
        ready[0].store(false);
        ready[1].store(false);
        enqueued[0].store(0);
        enqueued[1].store(0);
    }

    ~NcclGroup() { shutdown(); }

    bool start(Backend& b, int dev0, int dev1, std::string& e) {
        backend = &b;
        devs[0] = dev0;
        devs[1] = dev1;
        if (ncclGetUniqueId(&id) != ncclSuccess) {
            e = "ncclGetUniqueId failed";
            return false;
        }
        for (int r = 0; r < 2; ++r) workers[r] = std::thread([this, r] { worker(r); });
        // Both ranks must reach ncclCommInitRank; a rank that never gets there (a bad device, a toolkit error
        // on one side) would leave the other blocked inside the call, so a bounded wait releases the run.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!ready[0].load() || !ready[1].load()) {
            if (fail.load() != 0) break;
            if (stop.load() || std::chrono::steady_clock::now() > deadline) {
                if (fail.load() == 0) fail.store(3);
                stop.store(true);
                gen.fetch_add(1);
                // Detach, and mark the group: a detached worker may still be inside ncclCommInitRank and
                // will touch the group and the backend when it returns, so the caller leaks both instead
                // of freeing them under it (REVIEW-RESULT F1).
                for (int r = 0; r < 2; ++r)
                    if (workers[r].joinable()) workers[r].detach();
                workers_detached = true;
                e = fail_message();
                return false;
            }
            std::this_thread::yield();
        }
        if (fail.load() != 0) {
            stop.store(true);
            gen.fetch_add(1);
            // Bounded join: the surviving rank can be blocked inside ncclCommInitRank waiting for a peer
            // that failed before init, and that call has no deadline we control (REVIEW-RESULT F2 - the
            // unbounded join hung the bench instead of reporting the failure).  A worker that does not
            // finish in time is detached and the group leaked, exactly as on the timeout path.
            const auto jdeadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            for (int r = 0; r < 2; ++r) {
                if (!workers[r].joinable()) continue;
                if (!join_bounded(workers[r], jdeadline)) workers_detached = true;
            }
            e = fail_message();
            return false;
        }
        return true;
    }

    void shutdown() {
        if (!stop.exchange(true)) gen.fetch_add(1);
        for (int r = 0; r < 2; ++r)
            if (workers[r].joinable()) workers[r].join();
    }

    std::string fail_message() const {
        switch (fail.load()) {
            case 1: return "set_device failed for a rank";
            case 2: return "ncclCommInitRank failed for a rank";
            case 3: return "ncclCommInitRank did not complete in 60 s";
            default: return "nccl group failed";
        }
    }

    /// One op on both ranks; returns the slower rank's milliseconds (0 on failure; elapsed[] keeps the sides).
    double run(int op_id, size_t bytes, void* const* bufs, void* const* gathers) {
        op.id = op_id;
        op.bytes = bytes;
        op.buf[0] = bufs[0];
        op.buf[1] = bufs[1];
        op.gather[0] = gathers != nullptr ? gathers[0] : nullptr;
        op.gather[1] = gathers != nullptr ? gathers[1] : nullptr;
        const int g = gen.fetch_add(1) + 1;
        for (int r = 0; r < 2; ++r) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (enqueued[r].load(std::memory_order_acquire) != g) {
                if (stop.load() || std::chrono::steady_clock::now() > deadline) return 0;
                std::this_thread::yield();
            }
        }
        for (int r = 0; r < 2; ++r) {
            double ms = 0;
            if (backend->event_ms(ev0[r], ev1[r], &ms) != 0) return 0;
            elapsed[r] = ms;
        }
        return std::max(elapsed[0], elapsed[1]);
    }

private:
    /// Join `t` with a deadline.  join() itself cannot be interrupted, so the join runs on a joiner thread;
    /// past the deadline the joiner is left detached (it completes the join when the worker eventually
    /// returns) and false is returned - the caller must then leak the group, because the worker may still
    /// be running and touching it (REVIEW-RESULT F2).  `t` is moved into the joiner either way.
    bool join_bounded(std::thread& t, std::chrono::steady_clock::time_point deadline) {
        const auto done = std::make_shared<std::atomic<bool>>(false);
        std::thread joiner([th = std::move(t), done]() mutable {
            th.join();
            done->store(true, std::memory_order_release);
        });
        while (!done->load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() > deadline) {
                joiner.detach();
                return false;
            }
            std::this_thread::yield();
        }
        joiner.join();
        return true;
    }

    void worker(int r) {
        if (backend->set_device(devs[r]) != 0) {
            fail.store(1);
            stop.store(true);
            gen.fetch_add(1);
            ready[r].store(true);
            return;
        }
        if (ncclCommInitRank(&raw[r], 2, id, r) != ncclSuccess) {
            fail.store(2);
            stop.store(true);
            gen.fetch_add(1);
            ready[r].store(true);
            return;
        }
        comms[r] = std::make_unique<NcclComm>(nccl_backend(), static_cast<void*>(raw[r]), DType::Float32);
        backend->stream_create(&streams[r]);
        backend->event_create(&ev0[r]);
        backend->event_create(&ev1[r]);
        ready[r].store(true);
        int last = 0;
        while (!stop.load(std::memory_order_acquire)) {
            const int g = gen.load(std::memory_order_acquire);
            if (g == last) {
                std::this_thread::yield();
                continue;
            }
            last = g;
            backend->event_record(ev0[r], streams[r]);
            one(r);
            backend->event_record(ev1[r], streams[r]);
            enqueued[r].store(g, std::memory_order_release);
        }
        backend->set_device(devs[r]);
        if (raw[r] != nullptr) ncclCommDestroy(raw[r]);
        if (ev0[r] != nullptr) backend->event_destroy(ev0[r]);
        if (ev1[r] != nullptr) backend->event_destroy(ev1[r]);
        ev0[r] = nullptr;
        ev1[r] = nullptr;
        if (streams[r] != nullptr) backend->stream_destroy(streams[r]);
        streams[r] = nullptr;
        comms[r].reset();
    }

    /// This rank's side of the published op.  Send is rank 0 pushing into rank 1's buffer (the recv row
    /// times the same transfer from the receiving rank's side).
    void one(int r) {
        switch (op.id) {
            case kAllReduce:
                comms[r]->all_reduce(streams[r], op.buf[r], op.bytes, DType::Float32);
                break;
            case kAllGather:
                comms[r]->all_gather(streams[r], op.buf[r], op.gather[r], op.bytes, DType::Float32);
                break;
            case kSend:
                if (r == 0)
                    comms[0]->send(streams[0], 1, op.buf[0], op.bytes);
                else
                    comms[1]->recv(streams[1], 0, op.buf[1], op.bytes);
                break;
        }
    }
};

#endif  // SAGUARO_EXEC_NCCL

// ---- the timing, the table, the JSON ----------------------------------------------------------------------------

inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0;
    const size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + n, v.end());
    return v[n];
}

/// Collect warmup + iters samples from `produce` (one iteration's milliseconds, <= 0 on failure), drop the
/// warm-up, and fill the row's median / min / max over the tail.  Returns false when an iteration failed.
inline bool time_samples(const Options& o, const std::function<double()>& produce, Row& row) {
    std::vector<double> times;
    times.reserve(static_cast<size_t>(o.warmup) + static_cast<size_t>(o.iters));
    for (int i = 0; i < o.warmup + o.iters; ++i) {
        const double ms = produce();
        if (ms <= 0) return false;
        times.push_back(ms);
    }
    const int drop = std::min(o.warmup, static_cast<int>(times.size()));
    std::vector<double> tail(times.begin() + drop, times.end());
    if (tail.empty()) return false;
    row.iters = static_cast<long>(tail.size());
    row.median_ms = median_of(tail);
    row.min_ms = *std::min_element(tail.begin(), tail.end());
    row.max_ms = *std::max_element(tail.begin(), tail.end());
    return true;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (u < 0x20) {
            // every JSON control character, not just \n: a --size ID can carry any byte, and a raw
            // control character writes JSON python's json.load rejects while the bench exits 0 (O12).
            switch (c) {
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default: {
                    static const char* hex = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(u >> 4) & 0xF]);
                    out.push_back(hex[u & 0xF]);
                    break;
                }
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

inline const char* backend_mode() {
#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)
    return "cuda";
#elif (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)
    return "hip";
#else
    return "none";
#endif
}

/// A millisecond figure as JSON's %.6f, in its own buffer - a row is built from strings, never through one
/// fixed snprintf buffer (a long --size ID used to truncate the row mid-string).
inline std::string fmt_ms(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

inline std::string to_json(const BenchResult& r, const Options& o) {
    std::string j = "{\n  \"tool\": \"comm_bench\",\n";
    j += "  \"mode\": \"" + json_escape(r.mode) + "\",\n";
    j += "  \"iters\": " + std::to_string(o.iters) + ",\n";
    j += "  \"warmup\": " + std::to_string(o.warmup) + ",\n";
    j += "  \"ds4_dim\": " + std::to_string(o.ds4_dim) + ",\n";
    j += std::string(r.noop ? "  \"noop\": true" : "  \"noop\": false");
    j += ",\n  \"devices\": [";
    for (size_t i = 0; i < r.devices.size(); ++i) {
        const BenchDeviceFact& d = r.devices[i];
        if (i) j += ", ";
        j += "{\"id\": " + std::to_string(d.id) + ", \"name\": \"" + json_escape(d.name) + "\", \"vram_bytes\": " +
             std::to_string(d.vram_bytes) + "}";
    }
    j += "],\n  \"sizes\": [";
    for (size_t i = 0; i < r.sizes.size(); ++i) {
        const SizeEntry& s = r.sizes[i];
        if (i) j += ", ";
        j += "{\"id\": \"" + json_escape(s.id) + "\", \"bytes\": " + std::to_string(s.bytes) +
             ", \"source\": \"" + json_escape(s.source) + "\"}";
    }
    j += "],\n  \"results\": [";
    for (size_t i = 0; i < r.rows.size(); ++i) {
        const Row& w = r.rows[i];
        if (i) j += ", ";
        // Every string field escaped (a --size ID carries the manager's pack text: a quote or backslash in it
        // used to write invalid JSON) and no fixed buffer (a long ID used to truncate the row).
        j += "{\"pair\": [" + std::to_string(w.a) + ", " + std::to_string(w.b) + "], \"pick\": \"" +
             json_escape(w.pick) + "\", \"size\": \"" + json_escape(w.size) + "\", \"bytes\": " +
             std::to_string(w.bytes) + ", \"impl\": \"" + json_escape(w.impl) + "\", \"op\": \"" +
             json_escape(w.op) + "\", \"median_ms\": " + fmt_ms(w.median_ms) + ", \"min_ms\": " + fmt_ms(w.min_ms) +
             ", \"max_ms\": " + fmt_ms(w.max_ms) + ", \"iters\": " + std::to_string(w.iters) + ", \"ok\": " +
             (w.ok ? "true" : "false") + ", \"note\": \"" + json_escape(w.note) + "\"}";
    }
    j += "]\n}\n";
    return j;
}

inline void print_table(const BenchResult& r, const Options& o) {
    std::printf("comm_bench: mode=%s iters=%d warmup=%d ds4_dim=%zu\n", r.mode.c_str(), o.iters, o.warmup,
                o.ds4_dim);
    std::printf("devices:");
    for (const BenchDeviceFact& d : r.devices)
        std::printf(" %d:%s (%.1f GiB)", d.id, d.name.c_str(), d.vram_bytes / 1073741824.0);
    std::printf("\n");
    if (r.noop) {
        std::printf("one card: no Comm (ARCH 6); nothing to measure\n");
        return;
    }
    std::printf("%-5s %-12s %-18s %-20s %-11s %10s %11s %9s %9s %8s  %s\n", "pair", "pick", "size", "impl", "op",
                "bytes", "median_ms", "min_ms", "max_ms", "gbs", "note");
    for (const Row& w : r.rows) {
        const double gbs = w.median_ms > 0 ? static_cast<double>(w.bytes) / (w.median_ms / 1000.0) / 1e9 : 0;
        char pair[16];
        std::snprintf(pair, sizeof pair, "%d-%d", w.a, w.b);
        std::printf("%-5s %-12s %-18s %-20s %-11s %10zu %11.4f %9.4f %9.4f %8.2f  %s\n", pair, w.pick.c_str(),
                    w.size.c_str(), w.impl.c_str(), w.op.c_str(), w.bytes, w.median_ms, w.min_ms, w.max_ms, gbs,
                    w.note.c_str());
    }
}

// ---- the run ---------------------------------------------------------------------------------------------

inline BenchResult run_bench(const Options& opts, std::string& err) {
    BenchResult r;
    if (opts.replace_sizes) {
        r.sizes = opts.extra;
    } else {
        r.sizes = default_sizes(opts.ds4_dim);
        for (const SizeEntry& s : opts.extra) r.sizes.push_back(s);
    }

    // The backend: --fake first (the plan's CPU flow), else the build's toolkit layer.  A shared_ptr so an
    // NCCL group whose workers were detached can outlive the run with it (below, REVIEW-RESULT F1).
    std::shared_ptr<Backend> backend;
    FakeDevice fake_dev;
    if (opts.fake) {
        r.mode = "fake";
        backend = std::make_shared<FakeBackend>(opts.fake_cards);
#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)
    } else {
        r.mode = "cuda";
        backend = std::make_shared<CudaBackend>();
    }
#elif (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)
    } else {
        r.mode = "hip";
        backend = std::make_shared<HipBackend>();
    }
#else
    } else {
        err = "this build has no device layer: build with -DMAYA_COMM_BENCH_CUDA=ON (CUDA) or "
              "-DMAYA_COMM_BENCH_HIP=ON (HIP), or run --fake";
        return r;
    }
#endif

    const int n = backend->device_count();
    if (n < 0) {
        err = "no devices (" + r.mode + " backend)";
        return r;
    }
    for (int i = 0; i < n; ++i) {
        BenchDeviceFact d;
        d.id = i;
        backend->device_info(i, d.name, d.vram_bytes);
        r.devices.push_back(d);
    }
    if (n < 2) {
        r.noop = true;   // ARCH 6: "Metal: single device, no Comm" - mortar's shape
        return r;
    }

    // pick_comm's facts: the P2P matrix as measured (the value is a stand-in - pick_comm reads > 0 only),
    // no NVLink figure (the bench does not probe NVLink; the pick column is then informational).
    TopologyFacts facts;
    for (int i = 0; i < n; ++i) {
        DeviceFact d;
        d.id = i;
        d.name = r.devices[static_cast<size_t>(i)].name;
        d.vram_bytes = r.devices[static_cast<size_t>(i)].vram_bytes;
        d.numa_node = -1;
        facts.devices.push_back(d);
    }
    facts.links.p2p_gbs.assign(static_cast<size_t>(n), std::vector<double>(static_cast<size_t>(n), 0.0));
    facts.links.nvlink_gbs = facts.links.p2p_gbs;
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b)
            if (a != b && backend->can_access_peer(a, b)) facts.links.p2p_gbs[a][b] = 10.0;

    // The device layer the Comms are built over: the build's own where there is one, the fake's under --fake.
    DeviceApi* dev_api = opts.fake ? static_cast<DeviceApi*>(&fake_dev) : device_api();
    if (dev_api == nullptr) {
        err = "the build has no device layer for the Comms (SAGUARO_EXEC_CUDA / SAGUARO_EXEC_HIP)";
        return r;
    }

    size_t max_bytes = 0;
    for (const SizeEntry& s : r.sizes) max_bytes = std::max(max_bytes, s.bytes);
    if (max_bytes == 0) {
        err = "no sizes to measure";
        return r;
    }

    // Peer access enabled up front (the bench standing in for the probe's load-time enable, as
    // peer_experts.cpp does): the Peer rows then find the pair ready.
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b)
            if (backend->can_access_peer(a, b)) {
                backend->enable_peer(a, b);
                backend->enable_peer(b, a);
            }

#if defined(SAGUARO_EXEC_NCCL)
    // The groups whose workers start() detached on a failure path (a rank stuck inside ncclCommInitRank
    // touches the group - id, raw[], op - and the backend when it returns).  The keep-alive vectors are
    // heap-allocated and NEVER deleted: it must outlive this function's return, because a detached worker
    // may still be running when run_bench returns (it is stuck past the 60 s deadline; the later pairs'
    // measurement does not synchronise with it) - and ~NcclGroup's shutdown() cannot wait for a detached
    // worker (it joins only joinable threads).  A function-local static would not do either: its destructor
    // runs at exit, while detached workers may still be running then too.  The raw pointers are locals with
    // trivial destructors; the pointees are freed by nothing.  The leak is bounded and intentional (at most
    // n*(n-1)/2 pairs).  REVIEW-RESULT N1: as run_bench locals these vectors were destroyed at its return,
    // freeing the group and the backend under a detached worker - F1's use-after-free with a larger window.
    auto* leaked_groups = new std::vector<std::unique_ptr<NcclGroup>>();
    auto* leaked_backends = new std::vector<std::shared_ptr<Backend>>();
#endif

    const size_t chunk = 8ull << 20;   // the bounce ring's default slot (CommConfig's; MM3's staging shape)
    for (int a = 0; a < n; ++a) {
        for (int b = a + 1; b < n; ++b) {
            const std::string pick = comm_name(pick_comm(facts, a, b));
            const bool p2p = backend->can_access_peer(a, b);

            // One buffer per card (the engines' own shape) plus the pinned rows the engine paths need.
            void* buf[2] = {nullptr, nullptr};
            if (backend->set_device(a) != 0 || backend->alloc(&buf[0], max_bytes) != 0 ||
                backend->set_device(b) != 0 || backend->alloc(&buf[1], max_bytes) != 0) {
                err = "buffer allocation failed for the pair";
                return r;
            }
            void* row[3] = {nullptr, nullptr, nullptr};   // the two members' partials + the sums
            for (int k = 0; k < 3; ++k)
                if (dev_api->host_pin(&row[k], max_bytes) != 0) {
                    err = "host pin failed";
                    return r;
                }
            void* stream = nullptr;
            void* ev0 = nullptr;
            void* ev1 = nullptr;
            if (backend->set_device(a) != 0 || backend->stream_create(&stream) != 0 ||
                backend->event_create(&ev0) != 0 || backend->event_create(&ev1) != 0) {
                err = "stream / event creation failed";
                return r;
            }

            // The NCCL/RCCL group for the pair (the bench's load-time job for the collectives).  A pair NCCL
            // will not form is measured without it (the row set simply lacks its nccl rows).
#if defined(SAGUARO_EXEC_NCCL)
            std::unique_ptr<NcclGroup> group = std::make_unique<NcclGroup>();
            std::string gerr;
            if (!group->start(*backend, a, b, gerr)) {
                if (group->workers_detached) {
                    // The old group.reset() here freed the group under the detached workers (REVIEW-RESULT
                    // F1); the pair is measured without its nccl rows either way, but the group and the
                    // backend stay alive for the workers that may still be inside ncclCommInitRank - in the
                    // never-freed keep-alive vectors above, so they outlive run_bench's return too (N1).
                    leaked_groups->push_back(std::move(group));
                    leaked_backends->push_back(backend);
                } else {
                    group.reset();
                }
            }
#endif

            // The pair's Comms (the factory as exec::choose's pick would feed it).
            CommConfig cfg;
            cfg.devices = dev_api;
            cfg.act_dtype = DType::Float32;   // every default size is a multiple of 4 (a custom odd size's
                                              // element count would refuse - the row says so)
            cfg.bounce_chunk_bytes = chunk;
            std::unique_ptr<Comm> peer_comm, bounce_comm;
            if (p2p) peer_comm = make_comm(CommKind::Peer, a, b, cfg);
            bounce_comm = make_comm(CommKind::HostBounce, a, b, cfg);

            // The verification scratch (the pattern fill + the read-back the engine rows verify with).
            std::vector<uint8_t> pat(max_bytes, 0);
            for (size_t i = 0; i < max_bytes; ++i) pat[i] = static_cast<uint8_t>((i * 2654435761u) % 251u);

            // Time one Comm verb (send or recv) event-bracketed on the pair's stream.
            auto time_verb = [&](Comm* c, const char* impl, const char* op_name, const Row& proto, Row& w) {
                w = proto;
                w.impl = impl;
                w.op = op_name;
                w.ok = time_samples(opts, [&] {
                    backend->event_record(ev0, stream);
                    const bool ok2 = std::strcmp(op_name, "send") == 0 ? c->send(stream, b, buf[0], w.bytes)
                                                                       : c->recv(stream, b, buf[0], w.bytes);
                    backend->event_record(ev1, stream);
                    double ms = 0;
                    if (!ok2 || backend->event_ms(ev0, ev1, &ms) != 0) return -1.0;
                    return ms;
                }, w);
                if (!w.ok) w.note = "verb refused";
            };

            // Time one iteration event-bracketed on the pair's stream: `body` enqueues (or runs) the work,
            // the two events around it carry the milliseconds (the fake's events are wall-clock stamps).
            auto timed_iter = [&](const std::function<int()>& body) -> double {
                backend->event_record(ev0, stream);
                const int e = body();
                backend->event_record(ev1, stream);
                double ms = 0;
                if (e != 0 || backend->event_ms(ev0, ev1, &ms) != 0) return -1.0;
                return ms;
            };

            for (const SizeEntry& s : r.sizes) {
                const size_t bytes = s.bytes;
                Row proto;
                proto.a = a;
                proto.b = b;
                proto.pick = pick;
                proto.size = s.id;
                proto.bytes = bytes;

                // ---- the collectives and the point-to-point verbs through the Comm implementations ----
                const char* ops[4] = {"all_reduce", "all_gather", "send", "recv"};
                for (const char* op : ops) {
#if defined(SAGUARO_EXEC_NCCL)
                    if (group) {
                        Row w = proto;
                        w.impl = "nccl";
                        w.op = op;
                        void* bufs[2] = {buf[0], buf[1]};
                        void* gathers[2] = {nullptr, nullptr};
                        void* ga = nullptr;
                        void* gb = nullptr;
                        int gid = NcclGroup::kAllReduce;
                        if (std::strcmp(op, "all_gather") == 0) {
                            gid = NcclGroup::kAllGather;
                            const size_t gather_bytes = bytes * 2;
                            if (backend->set_device(a) == 0 && backend->alloc(&ga, gather_bytes) == 0 &&
                                backend->set_device(b) == 0 && backend->alloc(&gb, gather_bytes) == 0) {
                                gathers[0] = ga;
                                gathers[1] = gb;
                            } else {
                                w.ok = false;
                                w.note = "gather buffers";
                            }
                        } else if (std::strcmp(op, "send") == 0 || std::strcmp(op, "recv") == 0) {
                            gid = NcclGroup::kSend;
                        }
                        if (w.ok) {
                            // The send and the recv rows time the same transfer from the two sides.
                            const int side = std::strcmp(op, "recv") == 0 ? 1 : 0;
                            w.ok = time_samples(opts, [&] {
                                if (group->run(gid, bytes, bufs, gathers) <= 0) return -1.0;
                                return group->elapsed[side] > 0 ? group->elapsed[side] : -1.0;
                            }, w);
                            if (!w.ok) w.note = "nccl run failed";
                        }
                        r.rows.push_back(w);
                        if (ga != nullptr) {
                            backend->set_device(a);
                            backend->dealloc(ga);
                        }
                        if (gb != nullptr) {
                            backend->set_device(b);
                            backend->dealloc(gb);
                        }
                    }
#endif
                    if (std::strcmp(op, "send") == 0 || std::strcmp(op, "recv") == 0) {
                        // PeerComm: the peer copy where cudaDeviceCanAccessPeer says yes.
                        if (p2p && peer_comm) time_verb(peer_comm.get(), "peer", op, proto, r.rows.emplace_back());
                        // HostBounceComm: the pinned ring, chunked - the QFN hand-off's own shape at chunk >=
                        // the message (two pinned buffers, D2H then H2D).
                        if (bounce_comm) time_verb(bounce_comm.get(), "host-bounce", op, proto, r.rows.emplace_back());
                    }
                }

                // ---- the engine's current path, where it can be called standalone ----
                // engine/peer-copy: the engines' P2P copy with each side its own allocation (ik2_main.cu:3793,
                // peer_experts.cpp's p2p_copies_data's shape) - verified to land, once per size.
                if (p2p) {
                    Row w = proto;
                    w.impl = "engine/peer-copy";
                    w.op = "send";
                    bool verified = false;
                    if (dev_api->copy(row[0], -1, pat.data(), -1, bytes, CopyKind::HostToDevice, stream) == 0 &&
                        dev_api->copy(buf[0], a, row[0], -1, bytes, CopyKind::HostToDevice, stream) == 0 &&
                        dev_api->copy(buf[1], b, buf[0], a, bytes, CopyKind::DeviceToDevice, stream) == 0 &&
                        dev_api->copy(row[1], -1, buf[1], b, bytes, CopyKind::DeviceToHost, stream) == 0) {
                        dev_api->stream_sync(stream);
                        verified = std::memcmp(row[1], pat.data(), bytes) == 0;
                    }
                    w.note = verified ? "verify: pattern landed" : "VERIFY FAILED";
                    const bool timed = time_samples(opts, [&] {
                        return timed_iter([&] {
                            return dev_api->copy(buf[1], b, buf[0], a, bytes, CopyKind::DeviceToDevice, stream);
                        });
                    }, w);
                    w.ok = verified && timed;
                    r.rows.push_back(w);
                }
                // engine/ds4-host-ar: DS4's TP host all-reduce loop - the members' FP16 partials out (D2H),
                // ar_host_sum on the CPU (the engine's own function), the sums back (H2D).
                {
                    Row w = proto;
                    w.impl = "engine/ds4-host-ar";
                    w.op = "all_reduce";
                    if (bytes % 2 != 0) {
                        w.ok = false;
                        w.note = "odd bytes: the FP16 wire needs an even count";
                        r.rows.push_back(w);
                    } else {
                        const size_t elems = bytes / 2;
                        const uint16_t* rows[2] = {static_cast<const uint16_t*>(row[0]),
                                                   static_cast<const uint16_t*>(row[1])};
                        uint16_t* out = static_cast<uint16_t*>(row[2]);
                        // verify once: both partials at fp16 1.0 (0x3C00) sum to 2.0 (0x4000).
                        bool verified = false;
                        std::vector<uint16_t> one(elems, 0x3C00);
                        std::vector<uint16_t> want(elems, 0x4000);
                        if (dev_api->copy(buf[0], a, one.data(), -1, bytes, CopyKind::HostToDevice, stream) == 0 &&
                            dev_api->copy(buf[1], b, one.data(), -1, bytes, CopyKind::HostToDevice, stream) == 0 &&
                            dev_api->copy(row[0], -1, buf[0], a, bytes, CopyKind::DeviceToHost, stream) == 0 &&
                            dev_api->copy(row[1], -1, buf[1], b, bytes, CopyKind::DeviceToHost, stream) == 0) {
                            dev_api->stream_sync(stream);
                            maya::ds4::ar_host_sum(rows, 2, out, 0, elems);
                            verified = std::memcmp(out, want.data(), bytes) == 0;
                        }
                        w.note = verified ? "verify: 1.0 + 1.0 = 2.0" : "VERIFY FAILED";
                        const bool timed = time_samples(opts, [&] {
                            return timed_iter([&] {
                                int e = dev_api->copy(row[0], -1, buf[0], a, bytes, CopyKind::DeviceToHost, stream);
                                if (e == 0)
                                    e = dev_api->copy(row[1], -1, buf[1], b, bytes, CopyKind::DeviceToHost, stream);
                                if (e != 0) return e;
                                // The engine's own CPU sum between the two copies (its ar_host_sum call,
                                // src/ds4/ds4_host_ar.cpp:66) - between the events, so its time counts.
                                maya::ds4::ar_host_sum(rows, 2, out, 0, elems);
                                return dev_api->copy(buf[0], a, out, -1, bytes, CopyKind::HostToDevice, stream);
                            });
                        }, w);
                        w.ok = verified && timed;
                        r.rows.push_back(w);
                    }
                }
            }

#if defined(SAGUARO_EXEC_NCCL)
            group.reset();   // the pair's group down before the next pair's starts
#endif
            for (int k = 0; k < 3; ++k) dev_api->host_unpin(row[k]);
            backend->event_destroy(ev0);
            backend->event_destroy(ev1);
            backend->stream_destroy(stream);
            backend->set_device(a);
            backend->dealloc(buf[0]);
            backend->set_device(b);
            backend->dealloc(buf[1]);
        }
    }
    return r;
}

}  // namespace bench