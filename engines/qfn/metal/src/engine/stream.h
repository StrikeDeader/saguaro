// metal/src/engine/stream.h - the SSD-streaming expert arena for Macs whose memory cannot hold the model (MAC-PLAN
// Phase 3, the small-Mac path; measured on the M4 Mac mini 32 GB, phaseA-tests/notes-mac-ssd.md).
//
//   * The dense weights (everything but the routed experts) are read once into one resident shared buffer; the
//     GGUF is never wrapped as a whole (a 37.6 GB NoCopy buffer cannot be made resident in 32 GB).
//   * The routed experts live in a resident arena of slots (one shared MTLBuffer), filled straight from the GGUF
//     with F_NOCACHE preads: one SSD read per expert slice, no staging copy, no page cache.  smap (NL x NE uint32:
//     the slot's 16 KiB page in the arena, or ~0) is what the expert kernels read (moe.metal, function constant 20).
//   * The decode window is one command buffer in NL segments; after each layer's router the GPU signals a shared
//     event and waits for the host (mtl_rt run_graph_seg).  The host's turn (at_layer): the window's routed experts
//     of that layer are looked up, the missing ones read into LRU victims (several reads in flight), smap updated;
//     then the experts the NEXT layer's router predicts from this layer's FFN input are read ahead on the I/O
//     threads while the GPU computes.
//   * The arena starts with the expert profile's top-ranked pairs (data/expert-profile.bin).
// The numbers are exact: a slot holds the expert's GGUF bytes unchanged, so the answers are those of the resident
// engine (the kernels read the same bytes at another address).
#pragma once

#include "model_file.hpp"
#include "mtl_rt.h"

#include <functional>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::metal_engine {

class ExpertStream {
public:
    ~ExpertStream();
    // On when SAGUARO_METAL_STREAM=1, or (unset / auto) when the GGUF's experts do not fit in the GPU working set
    // with room to spare.  =0: never (the whole GGUF wrapped, as on the M5 Max).
    static bool wanted(const ModelFile& f, const mtl::Context& cx);
    bool open(const ModelFile& f, std::string& err);
    // pread `len` bytes at file offset `off` (F_NOCACHE)
    bool read(void* dst, uint64_t len, uint64_t off) const;
    // The dense tensors into one buffer; every tensor's offset in `f` is rewritten to its offset in `out`.
    // Tensors named in `skip` are left out (their offset is set to 0: they must not be read any more).
    bool load_dense(ModelFile& f, mtl::Context& cx, const std::vector<std::string>& skip, mtl::Buffer& out,
                    std::string& err);
    // The arena: `budget` bytes of slots, filled from the profile's ranking (or layer-interleaved if none).
    // min_slots: each size class at least this many slots (NE + 64 with prompt chunks: 576 Flash-Next, 320 Qwen4; else 64)
    // recheck (optional): just before the arena is committed, the bytes it may have now (arena_shrink); when that is
    // less than the arena laid out, nothing is allocated, shrink_to() says how much, and the caller tries again
    bool make_arena(mtl::Context& cx, uint64_t budget, const std::string& profile, int min_slots, std::string& err,
                    const std::function<uint64_t()>& recheck = {},
                    const std::function<bool(uint64_t)>& grow = {});
    uint64_t shrink_to() const { return shrink_to_; }
    uint64_t arena_used_bytes() const { return arena_live_; }   // the arena's bytes in use (its retired slots left out)
    uint64_t prompt_bytes() const { return standalone_bytes_; }   // the prompt's own buffers (standalone_region), 0 in the arena
    bool ready() const { return !chunks_.empty(); }
    // the arena's buffers (at most 4, each within the device's maxBufferLength): chunk(i) for i >= count is chunk 0
    const mtl::Buffer& chunk(int i) const { return chunks_[(size_t) i < chunks_.size() ? (size_t) i : 0]; }
    const mtl::Buffer& smap() const { return smap_; }
    uint64_t up_in_slot(int l) const { return lay_[(size_t) l].gs; }
    uint64_t down_in_slot(int l) const { return lay_[(size_t) l].gs + lay_[(size_t) l].us; }
    // The host's turn at layer l: ids = the window's T x topk routed ids; pred = T x NE router logits of layer l + 1
    // computed from this layer's FFN input (nullptr: no read-ahead).
    // pred2: layer l + 2's, from the same input (SAGUARO_METAL_PREFETCH2 = its top-k, 0 = off)
    void at_layer(int l, int T, int topk, const int32_t* ids, const float* pred, const float* pred2 = nullptr);
    int ahead2() const { return pre_k2_; }
    // a prompt's scratch buffers inside the arena: region() places them (once), hold_region() empties and holds its
    // slots while a prompt runs and gives them back after
    uint8_t* region(uint64_t bytes);
    // MU-1: is the placed region inside an arena chunk (the prompt's buffers are then a view over memory the
    // Ledger already counts as experts, recorded nowhere) or its own standalone allocation (recorded as scratch)?
    bool region_in_arena() const;
    void hold_region(bool hold);
    // A growing K/V on a Mac short of RAM (Ken 12-05, F1 option c): give_way retires up to `bytes` of slots from the
    // chunks' ends (each class keeps min_slots beside the prompt's region) until `bytes` of them were in RAM, and unmaps
    // them (returns those RAM bytes); grow_back revives them while room(bytes) allows (bytes: all it revives in this
    // call, the next slot included).  Only between windows.
    // by_size: `bytes` of slots whatever of them is in RAM (macOS's memory pressure: an idle arena macOS compressed is
    // mostly not resident, and counting only resident bytes gave all of it back - the M2 Max, 1653 slots for 0.00 GB)
    uint64_t give_way(uint64_t bytes, int* experts, bool by_size = false);
    uint64_t grow_back(const std::function<bool(uint64_t)>& room, int* experts);
    uint64_t given_bytes() const { return given_; }
    void report(FILE* f) const;
    void reset_stats();
    // the decode windows' routing ranked into a profile at SAGUARO_METAL_EXPERT_PROFILE_SAVE (every
    // SAGUARO_METAL_PROFILE_SAVE_WINDOWS windows and at exit): the next start's arena fills from it
    void save_profile(const char* why);

private:
    uint64_t shrink_to_ = 0;
    mtl::Context* cx_ = nullptr;
    int min_slots_ = 0;
    bool wired_ = false;
    std::vector<uint64_t> full_;     // each chunk's size before any give-way
    std::vector<uint8_t> gave_;      // the slots give_way retired (grow_back revives only these)
    std::vector<uint8_t> tail_held_;  // MU-2: each chunk's given tail is still the arena's reservation (PROT_NONE)
    uint64_t refilled_ = 0;           // MU-2: the revived slots grow_back refilled
    void refill_locked(const std::vector<int>& revived);
    uint64_t given_ = 0;
    int chunk_of(int s) const { return (int) (code_[(size_t) s] >> 28); }
    uint64_t slot_bytes(int s) const;
    void drain_locked(std::unique_lock<std::mutex>& g);
    struct Lay { uint64_t g, gs, u, us, d, ds; int cls; };
    struct Slot { int16_t layer = -1; int16_t e = -1; int prev = -1, next = -1; bool pre = false; int left = 0; uint64_t pin = 0; std::atomic<int> state{0}; };  // 0 idle, 1 queued, 2 reading
    struct Cls { uint64_t pages = 0; int n = 0; int base = 0; int head = -1, tail = -1; };  // slot range [base, base+n)
    struct Job { int slot; int layer, e, part; };   // part: slice * split_ + piece
    void lru_unlink(int s);
    void lru_front(int s);
    void lru_back(int s);
    int cls_of(int s) const;
    int victim(int cls);
    void read_part(int slot, int l, int e, int part);
    void cancel_slot(int s);
    void promote_slot(int s);
    void io_main();
    void ahead(int ln, int T, const float* pred, int K);
    void submit(int slot, int l, int e, bool urgent);
    void wait_slot(int s);
    uint8_t* standalone_region(uint64_t bytes);   // the prompt's buffers as their own allocation, when no region of the arena's slots takes them

    int fd_ = -1;
    // <gguf>.experts (metal/tools/stream_experts.py): each expert's gate, up and down rows together, read with one
    // request (cfd_ >= 0); else the GGUF's three slices.  SAGUARO_METAL_CONTIG=0: the GGUF always.
    int cfd_ = -1;
    std::vector<uint64_t> coff_;
    std::vector<Lay> lay_;
    std::vector<Cls> cls_;
    std::vector<Slot> slots_;
    std::vector<uint8_t> retired_;   // slots left unused when the stepped fill stopped at macOS's floor (never in an LRU)
    std::vector<int32_t> where_;      // (l * NE + e) -> slot, -1
    std::vector<mtl::Buffer> chunks_;
    std::vector<int> region_slots_;
    uint8_t* region_ = nullptr;
    uint64_t region_bytes_ = 0;
    std::vector<uint32_t> code_;      // slot -> its smap value (chunk << 28 | page)
    std::vector<uint8_t*> host_;      // slot -> its CPU address
    mtl::Buffer smap_;
    uint64_t arena_bytes_ = 0;
    uint64_t standalone_bytes_ = 0;
    // atomic: the Mac sampler reads it from the pressure thread (generate.cpp's fps.mac -> window_unified_used ->
    // arena_used_bytes) while the serve thread mutates it (the fill, the give and the take-back) - mu-2-mac-drain
    // N1: a benign sampler race until now, but a threads nit; the load/store keep it a defined one.
    std::atomic<uint64_t> arena_live_ = 0;
    // the I/O threads
    std::vector<std::thread> io_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Job> urgent_q_, pre_q_;
    bool stop_ = false;
    int outstanding_ = 0;
    int nio_ = 6, pre_k_ = 10, pre_k2_ = 0, split_ = 2;
    bool prefetch_ = true, fake_ = false, pre_mru_ = false;
    // stats
    uint64_t stamp_ = 1;   // the handshake count: slots pinned with the current one are in use on the GPU
    uint64_t p_lookups_ = 0, p_hits_ = 0, p_pre_ = 0, p_misses_ = 0, p_streamed_ = 0, p_chunks_ = 0;
    double p_wait_ms_ = 0, p_host_ms_ = 0;
    uint64_t lookups_ = 0, hits_ = 0, pre_hits_ = 0, late_ = 0, misses_ = 0, pre_issued_ = 0, pre_cancel_ = 0, windows_ = 0;
    std::atomic<uint64_t> bytes_read_{0}, reads_{0};
    double wait_ms_ = 0, host_ms_ = 0, fill_s_ = 0;
    uint64_t fill_bytes_ = 0;
    // the learned profile: decode lookups per (layer, expert), the profile the arena was filled from
    std::vector<uint32_t> use_;
    std::vector<std::pair<int, int>> prior_;
    std::string save_path_;
    uint64_t save_every_ = 4096, saved_at_ = 0;
};

}  // namespace strata::metal_engine
