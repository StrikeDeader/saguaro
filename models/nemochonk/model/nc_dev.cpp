// models/nemochonk/model/nc_dev.cpp - the Model's memory seat (nc_dev.hpp): host memory in the CPU build,
// the CUDA runtime's calls under a GPU backend (the real runtime, HIP's compat header, or gpu::fake's shim).
#include "nemochonk/model/nc_dev.hpp"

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
    if (bytes) ck(cudaMemset(p, 0, bytes), "cudaMemset");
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
#if !NEMOCHONK_MODEL_FAKE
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
    ck(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, R.s), "cudaMemcpyPeerAsync");
    ck(cudaEventRecord(R.b[i], R.s), "cudaEventRecord");
    ck(cudaStreamWaitEvent(nullptr, R.b[i], 0), "cudaStreamWaitEvent");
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
void* event_new(int) { return nullptr; }
void event_free(void*) {}
void event_record(void*) {}
void stream_wait_event(void*) {}
void peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) {
    d2d_peer(dst, dst_dev, src, src_dev, bytes);
}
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
void* event_new(int) { return nullptr; }
void event_free(void*) {}
void event_record(void*) {}
void stream_wait_event(void*) {}
void peer_async(void* dst, int, const void* src, int, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void peer_access(int, int) {}
Link* link_new(int, int, bool, size_t) { return nullptr; }
void link_free(Link*) {}
void link_move(Link*, void*, const void*, size_t) {}
#endif

void Buf::grow(size_t bytes) {
    if (bytes <= n_ && own_) return;
    Buf nb(bytes);
    if (p_ && n_) d2d(nb.get(), p_, n_ < bytes ? n_ : bytes);
    *this = std::move(nb);
}

}  // namespace nemochonk::model::dev
