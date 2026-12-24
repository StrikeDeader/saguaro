// models/nemochonk/model/nc_dev.hpp - the NemoChonk Model's memory seat (N1.1): allocation and copies in the
// pointer space the family's kernel libraries take - host memory in the CPU build (the parity tests' backend),
// device memory under CUDA / HIP (and under gpu::fake's compat shim for the state tests).  One switch,
// NEMOCHONK_MODEL_GPU, set by the family CMake seat; nothing else in the Model branches on the backend.
//
// The Model allocates here today; ARCH 3's "no allocation inside bind" arrives when the planner sizes the
// family's buffers (N1.2 / N1.3) - every allocation goes through this one seat so that move is mechanical.
#pragma once

#include <cstddef>
#include <cstdint>

namespace nemochonk::model::dev {

bool on_device();   // true under CUDA / HIP / gpu::fake: pointers below are device pointers

void* alloc(size_t bytes);   // zero-filled; throws std::runtime_error on failure
void release(void* p);
void zero(void* p, size_t bytes);
void h2d(void* dst, const void* src, size_t bytes);
void d2h(void* dst, const void* src, size_t bytes);
void d2d(void* dst, const void* src, size_t bytes);
// height rows of width bytes, rows dpitch / spitch apart (device to device)
void copy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height);
void sync();
// a 2-D copy between any two places (cards or host; cudaMemcpyDefault), synchronous
void copy2d_any(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height);

// ---- several cards (N1.2's placement): the card the next allocations and launches go to (cudaSetDevice /
// hipSetDevice; a no-op on the CPU build, gpu::fake's set_device under the fake), the visible count, and the
// copies between cards: peer (cudaMemcpy over UVA - the driver takes P2P where the pair has it) and the host
// bounce's legs through pinned host memory.  exec_api() is the runtime's device layer (exec::DeviceApi) over
// the same calls - the family-local Comm (nc_comm.hpp) runs on it.
int device_count();
void set_device(int dev);
int current_device();
// The card a device pointer lives on; -1 for host memory, managed memory or a pointer the runtime does not know.
int ptr_device(const void* p);
void d2d_peer(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes);
void* host_pinned(size_t bytes);   // throws on failure
void free_pinned(void* p);
// A copy stream that does not wait on the null stream (cudaStreamNonBlocking), host -> device copies on it, and
// waiting for it (the CPU build: null, memmove, nothing).
void* stream_new();
void stream_free(void* s);
void h2d_async(void* dst, const void* src, size_t bytes, void* stream);
void stream_sync(void* stream);
// The device's free / total bytes (cudaMemGetInfo on `dev`; the CPU build answers 0 / 0).
void mem_info(int dev, size_t* free_b, size_t* total_b);

// The stage hand-off without a host wait (QFN's prompt pipeline / decode step: the copy ordered between the two
// cards' streams by events): peer copies on the receiving card's stream, the host bounce through pinned slots
// (device -> slot on the sender's stream, slot -> device on the receiver's).  The sender waits for the copy
// before it reuses its buffer, the receiver's later work is ordered after it.  null on the CPU build and under
// gpu::fake (the caller keeps its synchronous copies).
struct Link;
Link* link_new(int src_dev, int dst_dev, bool bounce, size_t chunk_bytes);
void link_free(Link* l);
void link_move(Link* l, void* dst, const void* src, size_t bytes);

// Events and peer copies on the current card's null stream (the pair split's ordering, nc_split.hpp); the CPU
// build and gpu::fake: null events, synchronous copies
void* event_new(int dev);
void event_free(void* e);
void event_record(void* e);        // on the current card's null stream
void stream_wait_event(void* e);   // the current card's null stream waits for e
void peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes);
void peer_access(int dev, int peer);   // dev may read / write peer's memory (a no-op where it cannot)

// Switch the current card for a scope (a no-op when dev < 0).
class OnDevice {
public:
    explicit OnDevice(int dev) : prev_(dev >= 0 ? current_device() : -1) {
        if (dev >= 0) set_device(dev);
    }
    ~OnDevice() {
        if (prev_ >= 0) set_device(prev_);
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;

private:
    int prev_;
};

// An owned buffer (or a borrowed host pointer: the CPU build reads the GGUF's mapped weights in place).
class Buf {
public:
    Buf() = default;
    explicit Buf(size_t bytes) : p_(bytes ? alloc(bytes) : nullptr), n_(bytes), own_(true) {}
    static Buf borrow(const void* p, size_t bytes) {
        Buf b;
        b.p_ = const_cast<void*>(p);
        b.n_ = bytes;
        b.own_ = false;
        return b;
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : p_(o.p_), n_(o.n_), own_(o.own_) { o.p_ = nullptr, o.n_ = 0, o.own_ = false; }
    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) {
            reset();
            p_ = o.p_, n_ = o.n_, own_ = o.own_;
            o.p_ = nullptr, o.n_ = 0, o.own_ = false;
        }
        return *this;
    }
    ~Buf() { reset(); }
    void reset() {
        if (own_ && p_) release(p_);
        p_ = nullptr, n_ = 0, own_ = false;
    }
    // at least `bytes`, contents kept up to the old size (the elastic stores grow by this)
    void grow(size_t bytes);
    void* get() const { return p_; }
    template <class T> T* as() const { return static_cast<T*>(p_); }
    size_t size() const { return n_; }

private:
    void* p_ = nullptr;
    size_t n_ = 0;
    bool own_ = false;
};

// A host weight onto the backend: borrowed in place on the CPU build, uploaded under a GPU backend.
Buf upload(const void* host, size_t bytes);

}  // namespace nemochonk::model::dev
