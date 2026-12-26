// models/nemochonk/model/nc_dev.cpp - the Model's memory seat (nc_dev.hpp): host memory in the CPU build,
// the CUDA runtime's calls under a GPU backend (the real runtime, HIP's compat header, or gpu::fake's shim).
#include "nemochonk/model/nc_dev.hpp"
#include "nemochonk/moe/moe_pick.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if NEMOCHONK_MODEL_GPU
#include <cuda_runtime.h>
#endif

namespace nemochonk::model::dev {

#if NEMOCHONK_MODEL_GPU
namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk model ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace
bool on_device() { return true; }
void* alloc(size_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "cudaMalloc");
    ck(cudaMemset(p, 0, bytes), "cudaMemset");
    return p;
}
void release(void* p) { cudaFree(p); }
void zero(void* p, size_t bytes) {
    if (bytes) ck(cudaMemsetAsync(p, 0, bytes, nullptr), "cudaMemsetAsync");
}
void h2d(void* dst, const void* src, size_t bytes) {
    if (bytes) ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "h2d");
}
void d2h(void* dst, const void* src, size_t bytes) {
    if (bytes) ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "d2h");
}
void d2d(void* dst, const void* src, size_t bytes) {
    if (bytes) ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, nullptr), "d2d");
}
void copy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
    if (!width || !height) return;
    if (height == 1 || (dpitch == width && spitch == width)) return d2d(dst, src, width * height);
#if NEMOCHONK_MODEL_FAKE   // gpu::fake has no 2-D copy: its rows one by one (the same bytes)
    for (size_t r = 0; r < height; ++r)
        d2d(static_cast<char*>(dst) + r * dpitch, static_cast<const char*>(src) + r * spitch, width);
    return;
#endif
    ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, nullptr), "copy2d");
}
void sync() { ck(cudaDeviceSynchronize(), "sync"); }
void copy2d_any(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
    if (!width || !height) return;
#if NEMOCHONK_MODEL_FAKE
    for (size_t r = 0; r < height; ++r)
        d2d_peer(static_cast<char*>(dst) + r * dpitch, -1, static_cast<const char*>(src) + r * spitch, -1, width);
#else
    ck(cudaMemcpy2D(dst, dpitch, src, spitch, width, height, cudaMemcpyDefault), "copy2d_any");
#endif
}
int device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}
void set_device(int dev) { ck(cudaSetDevice(dev), "cudaSetDevice"); }
int current_device() {
    int d = 0;
    ck(cudaGetDevice(&d), "cudaGetDevice");
    return d;
}
int ptr_device(const void* p) {
    cudaPointerAttributes a{};
    if (!p || cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return a.type == cudaMemoryTypeDevice ? a.device : -1;
}
void d2d_peer(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) {
    (void) dst_dev;
    (void) src_dev;
    // UVA: the pointers name their cards; the driver copies peer to peer where the pair has P2P
    if (bytes) ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault), "d2d_peer");
}
void* host_pinned(size_t bytes) {
    void* p = nullptr;
    ck(cudaHostAlloc(&p, bytes ? bytes : 1, cudaHostAllocPortable), "cudaHostAlloc");
    return p;
}
void free_pinned(void* p) {
    if (p) cudaFreeHost(p);
}
void* stream_new() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    return s;
}
void stream_free(void* s) {
    if (s) cudaStreamDestroy((cudaStream_t) s);
}
void h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes) ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream), "h2d_async");
}
void stream_sync(void* stream) { ck(cudaStreamSynchronize((cudaStream_t) stream), "cudaStreamSynchronize"); }
void mem_info(int dev, size_t* free_b, size_t* total_b) {
    OnDevice on(dev);
    *free_b = *total_b = 0;
    ck(cudaMemGetInfo(free_b, total_b), "cudaMemGetInfo");
}
Buf upload(const void* host, size_t bytes) {
    Buf b(bytes);
    h2d(b.get(), host, bytes);
    return b;
}
#if !NEMOCHONK_MODEL_FAKE && defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
void* stream() { return (void*) cudaStreamPerThread; }
struct Prepared {
    std::vector<int> devs;
    std::vector<cudaEvent_t> in, out, rec;   // the cards' streams into and out of the first card's; the recording's own
    cudaGraphExec_t exec = nullptr;
    int launches = 0;   // kernels recorded
};
int launches(const Prepared* p) { return p ? p->launches : 0; }
void forget(Prepared* p) {
    if (!p) return;
    if (p->exec) cudaGraphExecDestroy(p->exec);
    for (auto* v : {&p->in, &p->out, &p->rec})
        for (cudaEvent_t e : *v) cudaEventDestroy(e);
    delete p;
}
namespace {
void after(int to, int from, cudaEvent_t e) {   // card `to`'s stream goes on after what card `from`'s holds
    set_device(from);
    ck(cudaEventRecord(e, cudaStreamPerThread), "cudaEventRecord");
    set_device(to);
    ck(cudaStreamWaitEvent(cudaStreamPerThread, e, 0), "cudaStreamWaitEvent");
}
}  // namespace
Prepared* record(const std::vector<int>& devs, const std::function<void()>& body) {
    const int prev = current_device();
    auto* p = new Prepared;
    p->devs = devs;
    auto ev = [&](std::vector<cudaEvent_t>& v, int d) {
        OnDevice on(d);
        cudaEvent_t e = nullptr;
        ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
        v.push_back(e);
        return e;
    };
    for (size_t i = 1; i < devs.size(); ++i) ev(p->in, devs[i]);
    ev(p->out, devs[0]);
    ev(p->rec, devs[0]);
    for (size_t i = 1; i < devs.size(); ++i) ev(p->rec, devs[i]);
    set_device(devs[0]);
    if (cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        cudaGetLastError();
        forget(p);
        set_device(prev);
        return nullptr;
    }
    std::string why;
    try {
        for (size_t i = 1; i < devs.size(); ++i) after(devs[i], devs[0], p->rec[0]);
        body();
        for (size_t i = 1; i < devs.size(); ++i) after(devs[0], devs[i], p->rec[i]);
    } catch (const std::exception& e) {
        why = e.what();
    }
    set_device(devs[0]);
    cudaGraph_t g = nullptr;
    const cudaError_t end = cudaStreamEndCapture(cudaStreamPerThread, &g);
    size_t nodes = 0;
    if (end == cudaSuccess && g) cudaGraphGetNodes(g, nullptr, &nodes);
    if (why.empty() && end != cudaSuccess) why = cudaGetErrorString(end);
    if (why.empty() && !nodes) why = "nothing recorded";
    if (why.empty() && cudaGraphInstantiate(&p->exec, g, 0) != cudaSuccess) why = "cudaGraphInstantiate";
    if (why.empty()) {
        std::vector<cudaGraphNode_t> all(nodes);
        cudaGraphGetNodes(g, all.data(), &nodes);
        for (cudaGraphNode_t n : all) {
            cudaGraphNodeType t{};
            if (cudaGraphNodeGetType(n, &t) == cudaSuccess) p->launches += t == cudaGraphNodeTypeKernel;
        }
    }
    if (g) cudaGraphDestroy(g);
    cudaGetLastError();
    set_device(prev);
    if (!why.empty()) {
        std::fprintf(stderr, "[nemochonk] a step's launches are not recorded (card %d): %s\n", devs[0], why.c_str());
        forget(p);
        return nullptr;
    }
    return p;
}
void replay(Prepared* p) {
    const std::vector<int>& d = p->devs;
    for (size_t i = 1; i < d.size(); ++i) after(d[0], d[i], p->in[i - 1]);
    set_device(d[0]);
    ck(cudaGraphLaunch(p->exec, cudaStreamPerThread), "cudaGraphLaunch");
    ck(cudaEventRecord(p->out[0], cudaStreamPerThread), "cudaEventRecord");
    for (size_t i = 1; i < d.size(); ++i) {
        set_device(d[i]);
        ck(cudaStreamWaitEvent(cudaStreamPerThread, p->out[0], 0), "cudaStreamWaitEvent");
    }
}
#else
void* stream() { return nullptr; }
Prepared* record(const std::vector<int>&, const std::function<void()>&) { return nullptr; }
void replay(Prepared*) {}
void forget(Prepared*) {}
int launches(const Prepared*) { return 0; }
#endif
#if !NEMOCHONK_MODEL_FAKE
bool event_done(void* ev) { return !ev || cudaEventQuery((cudaEvent_t) ev) != cudaErrorNotReady; }
void* event_new(int dev) {
    OnDevice on(dev);
    cudaEvent_t e = nullptr;
    ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
    return e;
}
void event_free(void* e) {
    if (e) cudaEventDestroy((cudaEvent_t) e);
}
void event_record(void* e) { ck(cudaEventRecord((cudaEvent_t) e, nullptr), "cudaEventRecord"); }
void event_host_wait(void* e) { ck(cudaEventSynchronize((cudaEvent_t) e), "cudaEventSynchronize"); }
void stream_wait_event(void* e) { ck(cudaStreamWaitEvent(nullptr, (cudaEvent_t) e, 0), "cudaStreamWaitEvent"); }
namespace {
// a card's copy stream (non-blocking): a peer copy on the legacy null stream is a barrier on both cards' null
// streams (measured: never two cards busy at once); on this stream, ordered by events, the two cards run beside it
struct CopyRing {
    cudaStream_t s = nullptr;
    cudaEvent_t a[16] = {}, b[16] = {};
    int next = 0;
};
CopyRing& copy_ring() {
    static CopyRing r[16];
    const int d = current_device();
    if (d < 0 || d >= 16) throw std::runtime_error("nemochonk dev: card index past 16");
    CopyRing& R = r[d];
    if (!R.s) {
        ck(cudaStreamCreateWithFlags(&R.s, cudaStreamNonBlocking), "cudaStreamCreate");
        for (int i = 0; i < 16; ++i) {
            ck(cudaEventCreateWithFlags(&R.a[i], cudaEventDisableTiming), "cudaEventCreate");
            ck(cudaEventCreateWithFlags(&R.b[i], cudaEventDisableTiming), "cudaEventCreate");
        }
    }
    return R;
}
}  // namespace
void peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) {
    if (!bytes) return;
    CopyRing& R = copy_ring();
    const int i = R.next;
    R.next = (R.next + 1) % 16;
    ck(cudaEventRecord(R.a[i], nullptr), "cudaEventRecord");
    ck(cudaStreamWaitEvent(R.s, R.a[i], 0), "cudaStreamWaitEvent");
    (void) dst_dev, (void) src_dev;   // (the pointers name the cards; the peer call itself cannot be recorded)
    ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, R.s), "cudaMemcpyAsync between cards");
    ck(cudaEventRecord(R.b[i], R.s), "cudaEventRecord");
    ck(cudaStreamWaitEvent(nullptr, R.b[i], 0), "cudaStreamWaitEvent");
}
void peer_after(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) {
    static cudaEvent_t ev[16][2] = {};   // a card's: its rows are ready; they are read
    if (src_dev < 0 || src_dev >= 16 || dst_dev < 0 || dst_dev >= 16) throw std::runtime_error("nemochonk dev: card index past 16");
    OnDevice back(current_device());
    set_device(src_dev);
    cudaEvent_t& a = ev[src_dev][0];
    if (!a) ck(cudaEventCreateWithFlags(&a, cudaEventDisableTiming), "cudaEventCreate");
    ck(cudaEventRecord(a, nullptr), "cudaEventRecord");
    set_device(dst_dev);
    cudaEvent_t& b = ev[dst_dev][1];
    if (!b) ck(cudaEventCreateWithFlags(&b, cudaEventDisableTiming), "cudaEventCreate");
    ck(cudaStreamWaitEvent(nullptr, a, 0), "cudaStreamWaitEvent");
    peer_async(dst, dst_dev, src, src_dev, bytes);
    ck(cudaEventRecord(b, nullptr), "cudaEventRecord");
    set_device(src_dev);   // the sender's next writes come after the copy
    ck(cudaStreamWaitEvent(nullptr, b, 0), "cudaStreamWaitEvent");
}
void peer_access(int dev, int peer) {
    int ok = 0;
    if (cudaDeviceCanAccessPeer(&ok, dev, peer) != cudaSuccess || !ok) {
        cudaGetLastError();
        return;
    }
    OnDevice on(dev);
    const cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
    if (e != cudaSuccess) cudaGetLastError();   // already enabled is fine
}
#else
bool event_done(void*) { return true; }
void* event_new(int) { return nullptr; }
void event_free(void*) {}
void event_record(void*) {}
void event_host_wait(void*) {}
void stream_wait_event(void*) {}
void peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) {
    d2d_peer(dst, dst_dev, src, src_dev, bytes);
}
void peer_after(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) { d2d_peer(dst, dst_dev, src, src_dev, bytes); }
void peer_access(int, int) {}
#endif
#if !NEMOCHONK_MODEL_FAKE
struct Link {
    int src = 0, dst = 0;
    bool bounce = false;
    size_t chunk = 0;
    cudaEvent_t on_src[2] = {}, on_dst[2] = {};   // per slot: the sender's copy out, the receiver's copy in
    bool used[2] = {false, false};
    void* pin[2] = {};
    int next = 0;
};
Link* link_new(int src_dev, int dst_dev, bool bounce, size_t chunk_bytes) {
    Link* l = new Link;
    l->src = src_dev, l->dst = dst_dev, l->bounce = bounce, l->chunk = chunk_bytes;
    for (int i = 0; i < 2; ++i) {
        {
            OnDevice on(src_dev);
            ck(cudaEventCreateWithFlags(&l->on_src[i], cudaEventDisableTiming), "cudaEventCreate");
        }
        {
            OnDevice on(dst_dev);
            ck(cudaEventCreateWithFlags(&l->on_dst[i], cudaEventDisableTiming), "cudaEventCreate");
        }
        if (bounce) l->pin[i] = host_pinned(chunk_bytes);
    }
    return l;
}
void link_free(Link* l) {
    if (!l) return;
    for (int i = 0; i < 2; ++i) {
        if (l->on_src[i]) cudaEventDestroy(l->on_src[i]);
        if (l->on_dst[i]) cudaEventDestroy(l->on_dst[i]);
        free_pinned(l->pin[i]);
    }
    delete l;
}
void link_move(Link* l, void* dst, const void* src, size_t bytes) {
    const int prev = current_device();
    if (!l->bounce) {
        const int i = l->next;
        l->next ^= 1;
        set_device(l->src);
        ck(cudaEventRecord(l->on_src[i], nullptr), "cudaEventRecord");
        set_device(l->dst);
        ck(cudaStreamWaitEvent(nullptr, l->on_src[i], 0), "cudaStreamWaitEvent");
        peer_async(dst, l->dst, src, l->src, bytes);
        ck(cudaEventRecord(l->on_dst[i], nullptr), "cudaEventRecord");
        set_device(l->src);   // the sender's next writes to `src` after the copy read it
        ck(cudaStreamWaitEvent(nullptr, l->on_dst[i], 0), "cudaStreamWaitEvent");
        set_device(prev);
        return;
    }
    for (size_t off = 0; off < bytes; off += l->chunk) {
        const size_t len = bytes - off < l->chunk ? bytes - off : l->chunk;
        const int i = l->next;
        l->next ^= 1;
        set_device(l->src);
        if (l->used[i]) ck(cudaStreamWaitEvent(nullptr, l->on_dst[i], 0), "cudaStreamWaitEvent");   // slot drained
        ck(cudaMemcpyAsync(l->pin[i], static_cast<const char*>(src) + off, len, cudaMemcpyDeviceToHost, nullptr),
           "d2h (bounce)");
        ck(cudaEventRecord(l->on_src[i], nullptr), "cudaEventRecord");
        set_device(l->dst);
        ck(cudaStreamWaitEvent(nullptr, l->on_src[i], 0), "cudaStreamWaitEvent");
        ck(cudaMemcpyAsync(static_cast<char*>(dst) + off, l->pin[i], len, cudaMemcpyHostToDevice, nullptr),
           "h2d (bounce)");
        ck(cudaEventRecord(l->on_dst[i], nullptr), "cudaEventRecord");
        l->used[i] = true;
    }
    set_device(prev);
}
#else
Link* link_new(int, int, bool, size_t) { return nullptr; }
void link_free(Link*) {}
void link_move(Link*, void*, const void*, size_t) {}
#endif
#else
bool on_device() { return false; }
void* alloc(size_t bytes) {
    void* p = std::calloc(1, bytes ? bytes : 1);
    if (!p) throw std::runtime_error("nemochonk model: out of host memory (" + std::to_string(bytes) + " B)");
    return p;
}
void release(void* p) { std::free(p); }
void zero(void* p, size_t bytes) {
    if (bytes) std::memset(p, 0, bytes);
}
void h2d(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void d2h(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void d2d(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void copy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
    for (size_t r = 0; r < height; ++r)
        std::memmove(static_cast<char*>(dst) + r * dpitch, static_cast<const char*>(src) + r * spitch, width);
}
void sync() {}
void copy2d_any(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
    copy2d(dst, dpitch, src, spitch, width, height);
}
int device_count() { return 1; }
void set_device(int) {}
int current_device() { return 0; }
int ptr_device(const void*) { return -1; }
void d2d_peer(void* dst, int, const void* src, int, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void* host_pinned(size_t bytes) { return alloc(bytes); }
void free_pinned(void* p) { std::free(p); }
void* stream_new() { return nullptr; }
void stream_free(void*) {}
void h2d_async(void* dst, const void* src, size_t bytes, void*) {
    if (bytes) std::memmove(dst, src, bytes);
}
void stream_sync(void*) {}
void mem_info(int, size_t* free_b, size_t* total_b) { *free_b = *total_b = 0; }
Buf upload(const void* host, size_t bytes) { return Buf::borrow(host, bytes); }
void* stream() { return nullptr; }
Prepared* record(const std::vector<int>&, const std::function<void()>&) { return nullptr; }
void replay(Prepared*) {}
void forget(Prepared*) {}
int launches(const Prepared*) { return 0; }
bool event_done(void*) { return true; }
void* event_new(int) { return nullptr; }
void event_free(void*) {}
void event_record(void*) {}
void event_host_wait(void*) {}
void stream_wait_event(void*) {}
void peer_async(void* dst, int, const void* src, int, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void peer_after(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) { d2d_peer(dst, dst_dev, src, src_dev, bytes); }
void peer_access(int, int) {}
Link* link_new(int, int, bool, size_t) { return nullptr; }
void link_free(Link*) {}
void link_move(Link*, void*, const void*, size_t) {}
#endif

void (*mark_hook)(const char*) = nullptr;
Switches& switches() {
    static Switches s = [] {
        Switches v;
        auto on = [](const char* n) {
            const char* e = std::getenv(n);
            return e && *e ? e[0] != '0' : -1;
        };
        v.picks = on("NEMOCHONK_PICKS"), v.mmvq = on("NEMOCHONK_MMVQ");
        v.moe_read = on("NEMOCHONK_MOE_READ"), v.gdp_scan = on("NEMOCHONK_GDP_SCAN"), v.read_tc = on("NEMOCHONK_READ_TC");
        const char* cu = std::getenv("NEMOCHONK_COUNT_USE");
        v.count_use = cu && cu[0] == '1';
        const char* e = std::getenv("NEMOCHONK_STEP");
        v.step = !e || !*e ? -1 : e[0] == '0' ? 0 : e[0] == 'e' || e[0] == '1' ? 1 : 2;
        return v;
    }();
    return s;
}

bool mem_log() {
    static const bool on = [] {
        const char* e = std::getenv("NEMOCHONK_MEM");
        return e && e[0] == '1';
    }();
    return on;
}
static CardCaps card_caps(int d) {
#if NEMOCHONK_MODEL_GPU && !NEMOCHONK_MODEL_FAKE
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess) {
        cudaGetLastError();
        return CardCaps{};   // a card that will not answer: nothing but the plain way is safe
    }
    CardCaps c;
#if defined(__HIPCC__)
    c.hip = true;
    if (std::strncmp(p.gcnArchName, "gfx1201", 7) == 0) c.arch = 1201;
#else
    c.cuda = true;
    c.arch = p.major * 10 + p.minor;
#endif
#if defined(NEMOCHONK_MOE_READ) && NEMOCHONK_MOE_READ
    c.moe_read_lib = true;
#endif
    return c;
#elif NEMOCHONK_MODEL_GPU && NEMOCHONK_MODEL_FAKE
    CardCaps c;
    c.fake = true;
    return c;
#else
    (void) d;
    return CardCaps{};
#endif
}
void settle(const std::vector<int>& devs) {
    Switches& s = switches();
    if (devs.empty()) {   // no card named yet (describe() before bind): decide nothing, bind will
        moe::pick_wide() = s.picks != 0;
        return;
    }
    std::vector<CardCaps> cards;
    for (int d : devs) cards.push_back(card_caps(d));
    const bool measured = measured_cards(cards);   // the unset default: on only where measured
    // A path a build / card cannot run is impossible to switch on, by name or by hand: an explicit
    // request is forced off with one log line, never left to fall back silently or to trap.
    auto gate = [&](const char* env, int* v, SpeedPath p, const char* need) {
        if (*v < 0) {
            *v = measured ? 1 : 0;
        } else if (*v > 0 && !speed_path_runnable_on_all(p, cards)) {
            std::fprintf(stderr, "[nemochonk] %s requested but this build/card cannot run it (%s) - off\n", env, need);
            *v = 0;
        }
    };
    gate("NEMOCHONK_MOE_READ", &s.moe_read, SpeedPath::kMoeRead, "CUDA build with the MMQ library");
    gate("NEMOCHONK_GDP_SCAN", &s.gdp_scan, SpeedPath::kGdpScan, "a CUDA or HIP build");
    gate("NEMOCHONK_READ_TC", &s.read_tc, SpeedPath::kReadTc, "CUDA sm_75+ tensor cores");
    gate("NEMOCHONK_PICKS", &s.picks, SpeedPath::kPicks, "CUDA build with the MMQ library");
    gate("NEMOCHONK_MMVQ", &s.mmvq, SpeedPath::kMmvq, "a CUDA or HIP build");
    if (s.step < 0) {
        s.step = measured ? 2 : 0;
    } else if (s.step > 0 && !step_runnable_on_all(s.step, cards)) {
        std::fprintf(stderr, "[nemochonk] NEMOCHONK_STEP=%s requested but this build/card cannot run it "
                            "(CUDA sm_75+ tensor cores) - off\n",
                     s.step == 1 ? "eager" : "recorded");
        s.step = 0;
    }
    moe::pick_wide() = s.picks != 0;
}

void Buf::grow(size_t bytes) {
    if (bytes <= n_ && own_) return;
    Buf nb(bytes);
    if (p_ && n_) d2d(nb.get(), p_, n_ < bytes ? n_ : bytes);
    *this = std::move(nb);
}

}  // namespace nemochonk::model::dev
