// models/glimmer/glm_mem_cpu.cpp - glm_mem.hpp on the CPU backend: host memory, plain copies.
#include "glimmer/glm_mem.hpp"

#include "saguaro/exec/device_api.hpp"

#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace glimmer::model {

bool device_backend() { return false; }

void* dev_alloc(size_t bytes) {
    void* p = std::malloc(bytes > 0 ? bytes : 1);
    if (!p) throw std::runtime_error("glimmer model: host allocation of " + std::to_string(bytes) + " B refused");
    return p;
}
void dev_free(void* p) { std::free(p); }
void dev_zero(void* p, size_t bytes) {
    if (bytes) std::memset(p, 0, bytes);
}
void h2d(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memcpy(dst, src, bytes);
}
void d2h(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memcpy(dst, src, bytes);
}
void d2d(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void d2d_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows) {
    for (size_t r = 0; r < rows; ++r)
        std::memmove((char*) dst + r * dpitch, (const char*) src + r * spitch, width);
}
void* pinned_alloc(size_t bytes) { return dev_alloc(bytes); }
void pinned_free(void* p) { std::free(p); }
void sync() {}

void set_device(int) {}
void sync_dev(int) {}

namespace {

// One address space: every "card" is host memory, so a peer copy is a memcpy and every pair has "P2P".
struct HostDeviceApi final : saguaro::exec::DeviceApi {
    bool can_access_peer(int, int) override { return true; }
    int copy(void* dst, int, const void* src, int, size_t bytes, saguaro::exec::CopyKind, saguaro::exec::Stream) override {
        if (bytes) std::memmove(dst, src, bytes);
        return 0;
    }
    int host_pin(void** p, size_t bytes) override {
        *p = std::malloc(bytes > 0 ? bytes : 1);
        return *p ? 0 : 2;
    }
    void host_unpin(void* p) override { std::free(p); }
    void stream_sync(saguaro::exec::Stream) override {}
};

}  // namespace

saguaro::exec::DeviceApi* device_api() {
    static HostDeviceApi api;
    return &api;
}

// ---- the route's backend half (glm_graphs.hpp): the CPU backend has no graphs - the model's graph path
// reads device_backend() / graph_backend() before any of these (glm_model.cpp's do_decode), so the refusals
// below are the second line, never the first (the family's one-API-one-implementation-per-build rule).

bool graph_backend() { return false; }

size_t kernel_room() { return 0; }
int device_cc(int) { return 0; }

bool graphs_native() { return false; }

void* stream_create(bool) { return nullptr; }
void stream_destroy(void*) {}
void stream_sync(void*) {}

bool capture_begin(void*) { return false; }
bool capture_end(void*, void**) { return false; }
bool graph_instantiate(void*, void**) { return false; }
bool graph_upload(void*, void*) { return false; }
void graph_launch(void*, void*) { throw std::runtime_error("glimmer model: graph launch on the CPU backend"); }
void graph_destroy(void*) {}
void graph_exec_destroy(void*) {}

void h2d_async(void* dst, const void* src, size_t bytes, void*) { h2d(dst, src, bytes); }
void d2d_async(void* dst, const void* src, size_t bytes, void*) { d2d(dst, src, bytes); }
void d2d_peer_async(void* dst, int, const void* src, int, size_t bytes, void*) { d2d(dst, src, bytes); }
bool capture_begin_all(const std::vector<int>&, const std::vector<void*>&, std::vector<void*>&) { return false; }
bool capture_end_all(const std::vector<int>&, const std::vector<void*>&, std::vector<void*>&, void**) { return false; }
void stream_after(int, void*, int, void*, std::vector<void*>&) {}
void events_destroy(std::vector<void*>& ev) { ev.clear(); }
void* event_create(int) { return nullptr; }
void event_destroy(void*) {}
void event_record(int, void*, void*) {}
void event_wait(int, void*, void*) {}
void event_sync(void*) {}
void copy_cards_async(void* dst, const void* src, size_t bytes, void*) { d2d(dst, src, bytes); }
void d2d_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows, void*) {
    d2d_2d(dst, dpitch, src, spitch, width, rows);
}

void d2h_async(void* dst, const void* src, size_t bytes, void*) { d2h(dst, src, bytes); }
void h2d_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows, void*) {
    d2d_2d(dst, dpitch, src, spitch, width, rows);
}

bool event_done(void*) { return true; }
PreparedStage* stage_prepare(const std::vector<int>&, const std::vector<void*>&, const StageBody&) { return nullptr; }
void stage_launch(PreparedStage*, int, void*) {}
void stage_destroy(PreparedStage*) {}

}  // namespace glimmer::model
