// models/glimmer/glm_mem.hpp - the Model's backend memory: the few calls the Model makes to move
// weights and workspace into the kernels' pointer space (GL1.1).  One API, one implementation per build
// (the family's kernel pattern): glm_mem_cpu.cpp (host memory, plain copies) or glm_mem.cu
// (the CUDA runtime; hipcc through the compat header).  The conversations' state parts are NOT allocated
// here - the runtime owns them (ARCH 3 / 5.5); this is the Model's own weights and step workspace only.
#pragma once

#include <functional>
#include <vector>
#include <cstddef>

namespace saguaro::exec {
struct DeviceApi;
}

namespace glimmer::model {

/// True when the kernels read device memory (a CUDA / HIP build); false on the CPU backend.
bool device_backend();

/// Device memory (host memory on the CPU backend).  Throws std::runtime_error on a refusal.
void* dev_alloc(size_t bytes);
void dev_free(void* p);
void dev_zero(void* p, size_t bytes);
/// Host -> device, device -> host, device -> device; synchronous.
void h2d(void* dst, const void* src, size_t bytes);
void d2h(void* dst, const void* src, size_t bytes);
void d2d(void* dst, const void* src, size_t bytes);
/// `rows` rows of `width` bytes, device -> device, at the two pitches (the taps' gather).
void d2d_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows);
/// Pinned host memory the device kernels may also read (the positions the attention kernels take on
/// both sides; UVA on CUDA / HIP).  Plain host memory on the CPU backend.
void* pinned_alloc(size_t bytes);
void pinned_free(void* p);
/// Waits for the device's queued work (a no-op on the CPU backend).
void sync();

// ---- GL1.2: several cards (the placement's members; the CPU backend and gpu::fake have one address space)
/// The card the next calls allocate on and launch on (cudaSetDevice / hipSetDevice; a no-op on the CPU
/// backend).  d2d and d2d_2d copy between any two cards (UVA: the runtime's default copy kind).
void set_device(int dev);
/// Waits for `dev`'s queued work (sync() is the current card's).
void sync_dev(int dev);
/// The device layer the family's TP Comm runs over (GlmTpComm's DeviceApi: peer copies, the bounce's
/// pinned slots, stream syncs) - the runtime's CUDA / HIP calls on a card build, memcpy on the CPU backend.
saguaro::exec::DeviceApi* device_api();

// ---- PLAN-gl-speed-graphs's technique 1: the per-card streams and the step-graph capture / replay
// (glm_graphs.hpp names the decisions; this is the backend's half).  One API, one implementation per
// build - the glm_mem pattern above: the CUDA runtime (glm_mem.cu; a HIP build reaches the same names
// through the compat header's maps, include/saguaro/hip_compat/cuda_runtime.h:137-270) or the CPU backend
// (glm_mem_cpu.cpp, which refuses: the model's graph path reads device_backend() / graph_backend()
// before any of these, so the CPU tests never reach them).

/// True when the backend can capture and replay step graphs (a CUDA / HIP build).
bool graph_backend();

/// The card's compute capability (major * 10 + minor), per device ordinal; 0 where the backend has no
/// such notion.  The Volta guard reads it: upstream refuses graphs below Volta (ggml-cuda.cu:4404-4417)
/// and this lane takes the reference's split - the async-stream half on a pre-Volta card, graphs where
/// the card allows (glm_graphs.hpp's graph_mode).
int device_cc(int dev);
/// The card memory the kernels' code, the runtime's queues and small scratch take beside the family's buffers.
size_t kernel_room();

/// True when the backend's graphs are native: Metal only.  CUDA and HIP answer false and their caller applies the
/// Volta guard to device_cc's answer, which is 0 on HIP: streams measured faster than captured graphs there.
bool graphs_native();

/// One card's launch stream (the member's stream under the route: the kernel entries take it and their
/// null-stream device sync becomes a no-op - glimmer_linear.cu:66-72, glm_attn.cu:52-57 - and the TP
/// protocol's legacy-stream copies order on it: a created stream is blocking, so the legacy stream's
/// implicit sync with it is the protocol's ordering, glm_tp_comm.hpp's stream_sync included).  Throws.
/// first: its launches go before other streams' that wait for the card (CUDA; elsewhere no difference).
void* stream_create(bool first = false);
void stream_destroy(void* s);
void stream_sync(void* s);

/// The capture, in QFN's shape (engines/qfn/src/core/mtp.cpp:1586-1604's finish_capture): begin on `s`
/// (ThreadLocal), the body launches into `s`, end hands back the graph, instantiate the exec.  A refusal
/// is false, never a throw - a capture that cannot record is company, not an engine end (generate.cpp's
/// graphs_stale's rule, :9500-9505), and the caller falls back to the direct walk for the step.
bool capture_begin(void* s);
bool capture_end(void* s, void** graph);
bool graph_instantiate(void* graph, void** exec);
/// The explicit upload (mtp.cpp:1600-1602's note: the first launch's implicit one blocked behind a
/// device-side spin).  False on a refusal - the upload is a head start, the launch still works without.
bool graph_upload(void* exec, void* s);
/// One replay.  Throws on a failure: by here the graph is instantiated and the stream the step's work
/// was ordered on - a failed launch is the step's error, the caller's refusal like any other.
void graph_launch(void* exec, void* s);
/// Destroys in QFN's order (graph.cpp:37-46's note: an exec's destroy BLOCKS until its launches
/// completed - destroy the exec before the graph, after the step's sync).
void graph_destroy(void* graph);
void graph_exec_destroy(void* exec);

/// The async copies the route's walk issues on a member's stream (the synchronous copies above stay the
/// direct path's): pinned H2D (the staging the captured memcpy nodes read), D2D, a cross-card D2D (the
/// taps' gather - the runtime's peer copy, the same shape CardDeviceApi::copy runs) and the 2D D2D (the
/// head's window gather).  All throw on a failure, as the family's copies do.
void h2d_async(void* dst, const void* src, size_t bytes, void* s);
void d2d_async(void* dst, const void* src, size_t bytes, void* s);
void d2d_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, void* s);
/// One capture over several cards' streams: begin joins every stream to the first one's capture by events, end
/// joins them back and hands out one graph; a launch on streams[0] replays all cards, with no host in between.
/// The events live in `ev` until the graph is destroyed.  CUDA only (false elsewhere).
bool capture_begin_all(const std::vector<int>& devs, const std::vector<void*>& streams, std::vector<void*>& ev);
bool capture_end_all(const std::vector<int>& devs, const std::vector<void*>& streams, std::vector<void*>& ev,
                     void** graph);
/// `to` waits, on its card, for everything `from` holds now.
void stream_after(int to_dev, void* to, int from_dev, void* from, std::vector<void*>& ev);
void events_destroy(std::vector<void*>& ev);
/// Reusable events (the prompt read's pipeline): record marks what `s` holds now, wait holds `s` on its card until
/// the last mark is reached, sync holds the host.
void* event_create(int dev);
void event_destroy(void* e);
void event_record(int dev, void* e, void* s);
void event_wait(int dev, void* s, void* e);
void event_sync(void* e);
/// Would event_sync return without waiting?
bool event_done(void* e);
/// A copy between any two cards that a capture accepts (cudaMemcpyPeerAsync is refused while capturing).
void copy_cards_async(void* dst, const void* src, size_t bytes, void* s);
void d2d_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows, void* s);
/// The two halves of a card-to-card copy through our own pinned memory: neither blocks the host, which the driver's
/// staged copy between cards without peer access does (~3 ms a call).
void d2h_async(void* dst, const void* src, size_t bytes, void* s);
void h2d_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows, void* s);

/// A prepared stage: a stage's launches over its cards, made ready once and launched as often as its buffers are filled
/// anew.  `body` enqueues them on `streams` ([card], the front first) and keeps the events it makes in the vector it is
/// given.  Null: this backend prepares nothing over these cards (a HIP build over several, the CPU), and the caller runs
/// the body itself at every launch.  Throws what the body throws.
using StageBody = std::function<void(std::vector<void*>& ev)>;
struct PreparedStage;
PreparedStage* stage_prepare(const std::vector<int>& devs, const std::vector<void*>& streams, const StageBody& body);
/// On the front card's stream, which then holds the work of all the stage's cards.
void stage_launch(PreparedStage* p, int front_dev, void* front_stream);
void stage_destroy(PreparedStage* p);

}  // namespace glimmer::model
