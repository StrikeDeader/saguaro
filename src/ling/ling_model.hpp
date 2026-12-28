// src/ling/ling_model.hpp - Ling-3.2-air (llama.cpp bailingmoe3) inference engine.
// Supports 1..N GPUs (layer split with verified peer copies), adaptive per-expert VRAM/RAM/NVMe-SSD tiers,
// GPU PCIe fetch (CUDA-graphable), AVX2 / AVX1 CPU lane (the hy4 ds4 lane: iq_avx1_kern.inc where AVX2 is absent) with
// GPU-parity mode, double-buffered batched prefill,
// FP16 / INT8 MLA latent KV cache up to 262K context, persistent restore points, vision, and blk.42 MTP + lookup.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "hy4_kernels.cuh"
#include "hy4_lane.hpp"
#include "hy4_tp.hpp"
#include "ling_gguf.hpp"
#include "ling_kernels.cuh"
#include "ling_restore.hpp"
#include "ling_sys.hpp"
#include "ling_vision.hpp"

namespace ling {

// Recoverable request-scoped routing/input error (fails the request, engine stays alive).
struct RouteError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Fatal sticky GPU error (names the first faulting kernel; engine exits cleanly for server restart).
struct GpuFaultError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class OffloadMode {
    kAuto = 0,   // measured per-PC split between GPU PCIe fetch, mix, and CPU lane
    kGpu  = 1,   // GPU adaptive VRAM cache + GPU fetch_copy (CUDA graph)
    kMix  = 2,   // GPU adaptive VRAM cache + up to mix_k_gpu misses on GPU + CPU lane for rest
    kCpu  = 3,   // GPU VRAM hits + CPU lane for all misses (no pinning required)
};

struct Options {
    int ctx = 8192;
    int prefill_chunk = 2048;        // 1: token-by-token prefill; >1: attention/tile chunk size
    int prefill_block = 0;           // <= 0: derive from GPU VRAM pool & expert count; > 0: explicit macro-block cap
    bool ep_prefill = false;         // opt-in multi-GPU EP prefill relay
    double expert_vram_gib = -1.0;   // < 0: free VRAM minus headroom per GPU
    double reserve_gb = 0.0;         // extra VRAM held free per GPU (also used for 8/12/16 GB emulation)
    double pin_ram_gib = -1.0;       // < 0: derive from host available RAM; 0: off; > 0: explicit cap in GiB
    double ram_cap_gib = -1.0;       // < 0: auto (avail - 8 GiB); >= 0: cap RAM expert tier (remainder goes to NVMe SSD)
    std::vector<int> gpus = {0};     // CUDA device ordinals (layer split when size > 1)
    std::vector<int> layer_split;    // optional per-GPU layer counts summing to n_layers (empty = even MoE split)
    bool tp = false;                 // --tp: tensor-parallel attention/shared + disjoint VRAM experts across GPUs
    std::vector<int> tp_heads;       // optional per-GPU head counts for asymmetric TP (empty = even split)
    bool auto_sort_gpus = true;      // sort GPUs non-display & larger VRAM first by default (--no-auto-sort-gpus opts out)
    OffloadMode offload = OffloadMode::kAuto;
    int mix_k_gpu = 1;               // in kMix mode, max misses fetched on GPU per layer
    int cpu_threads = -1;            // hy4::Lane threads (-1: physical cores in affinity mask - 2)
    bool kv_q8 = false;              // INT8 MLA latent cache (672 B/layer/tok vs 1152 B FP16)
    bool use_graph = true;           // CUDA graph for single-token / windowed decode
    bool cache_warm = true;          // warm VRAM expert cache from prompt routing frequencies
    bool no_promo = false;           // disable per-token async VRAM promotions (for isolated placement checks)
    bool load_mtp = false;           // also load blk.<n_layers> MTP block
    bool repeatable = false;         // --repeatable only: same answers for 1 or N GPUs and any VRAM/CPU expert split (Q8_K lane parity, no fused cross-layer norm); a normal run can differ in the last digit between 1 and N GPUs
    bool lane_parity = false;        // CPU = GPU Q8_K per-256 rounding & exact warp-lane reduction
    int lookahead = -1;              // -1: auto (measure & keep if faster), 0: off, 1: on
    int parallel = 1;                // --parallel N (serve): N conversations at once on the elastic K/V reservation
                                     // (READY multi=<n>); 1 keeps every path exactly as a solo run; N>1 wants elastic
                                     // KV, one GPU and no --tp (the load says where it refuses)
    bool direct_io = false;          // buffered SSD reads by default (wins on NVMe under cgroup caps); --direct opts in
    bool recalibrate = false;        // ignore cached per-PC calibration and re-measure
    bool no_profile = false;         // disable default expert placement profile
    std::string profile_path;        // binary LNGP expert profile path
    std::string profile_out;         // optional output path to save accumulated routing profile
    std::string cal_file;            // keyed per-PC calibration file (default data/ling-calibration.txt)
    std::string restore_dir;         // directory for persistent disk restore points; a serve run defaults it to
                                     // ling::sys::default_restore_dir (beside the model), an explicit empty one is OFF
    // restore_dir's cap in MiB on its real use, the least recently written .lingrp first, held under the disk's 16 GB
    // floor (session_cap.hpp): -1 (default) four snapshots at --ctx; -2 auto (the disk decides); 0 none written
    int64_t restore_dir_max_mb = -1;
    std::string seam_dir;
    std::string mmproj_path;
    // The model host's seat (models/ling): the conversations' state is the host's memory, bound per call by host_bind();
    // the engine allocates and reserves none.  prefill_chunk is then taken as given (the host's plan priced it).
    bool host_state = false;
    int host_rows = 1;                       // recorded steps kept, one set a bound state
    std::vector<double> host_pool_bytes;     // the expert pool per GPU, in bytes (< 0: every expert of its layers)
};

struct TierStats {
    unsigned long long picks = 0;
    unsigned long long vram_hits = 0;
    unsigned long long copied = 0;
    unsigned long long zero_copy = 0;
    unsigned long long cpu_lane = 0;
    unsigned long long admitted = 0;
    unsigned long long ram_fetch = 0;
    unsigned long long ssd_fetch = 0;
    unsigned long long graph_captures = 0;
    unsigned long long launches_per_tok = 0;
};

class Model {
public:
    Model(const std::string& path, const Options& opt);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Config& cfg() const { return c_; }
    const std::string& info() const { return info_; }
    const std::string& start_plan_line() const { return start_plan_line_; }
    const std::string& cal_key_str() const { return cal_key_; }
    const std::string& cal_file_path() const { return cal_file_; }
    const std::string& gguf_path() const { return gguf_path_; }
    const Options& opts() const { return o_; }
    int output_dev() const { return o_.tp ? gpus_[0].dev : gpus_.back().dev; }
    cudaStream_t output_stream() const { return o_.tp ? gpus_[0].s : gpus_.back().s; }
    bool has_mtp() const { return mtp_loaded_; }
    bool kv_q8() const { return o_.kv_q8; }
    bool elastic_kv() const { return elastic_kv_; }   // growable ctx-wide K/V reservations (ling_vmm.hpp)
    bool yarn_elastic() const { return yarn_elastic_; }   // elastic YaRN past the trained context
    int rope_level() const { return rope_level_; }    // 0: plain (bit-exact), 1: YaRN level since crossing it
    const float* last_h_nextn() const { return gpus_.back().hn; }
    double last_warm_s() const { return last_warm_s_; }
    int cpu_threads_used() const { return lane_ ? lane_->threads() + 1 : 0; }
    double pcie_share() const { return pcie_share_; }
    const std::string& cal_file() const { return cal_file_; }
    const std::string& cal_key() const { return cal_key_; }
    int cpu_threads() const { return o_.cpu_threads; }
    bool direct_io_active() const {   // every shard's reader (a shard can fall back to buffered reads on its own)
        return !ssd_readers_.empty() && std::all_of(ssd_readers_.begin(), ssd_readers_.end(),
                                                    [](const auto& r) { return r->direct_active(); });
    }
    bool lookahead_active() const { return lookahead_on_; }
    double kv_gb() const { return total_kv_gb_; }
    double vram_gb() const { return total_vram_gb_; }
    double ram_gb() const { return total_ram_gb_; }
    double ssd_gb() const { return total_ssd_gb_; }
    size_t experts_all() const { return total_experts_; }
    size_t experts_vram() const { return total_vram_experts_; }
    size_t experts_ram() const { return total_ram_experts_; }
    size_t experts_ssd() const { return total_ssd_experts_; }
    int active_offload_mode() const { return (int) active_offload_; }

    // Wait for background library/kernel warmup to complete (idempotent, called automatically before compute).
    void wait_warmup();

    struct Image {
        int64_t start = 0;
        int width = 0;
        int height = 0;
        std::vector<float> rows;
    };
    const VisionGeo* vision() const { return (vision_ && vision_->loaded()) ? &vision_->geo() : nullptr; }
    const char* vision_room() const;
    size_t vision_room_bytes() const { return (vision_ && vision_->loaded()) ? vision_->max_room_bytes() : 0; }
    bool encode_image(const uint8_t* rgb, int width, int height, std::vector<float>& out_rows, std::string& err);
    bool vlend(size_t& lent_mib, std::string& err);
    bool vreclaim(std::string& err);
    bool is_vlent() const { return vlent_; }
    void set_images(std::vector<Image> imgs);
    int rope_delta() const { return rope_delta_; }
    void set_rope_delta(int d) { rope_delta_ = d; }
    int max_ctx() const { return o_.ctx; }
    int prefill_block() const { return prefill_block_; }
    size_t kda_snapshot_bytes() const;
    int prefill_chunk_size() const { return gpus_.empty() ? o_.prefill_chunk : gpus_[0].pf_cap; }

    using KdaSnapshot = sys::RestoreSnapshotData;
    const sys::RestoreExpect& restore_expect() const { return restore_expect_; }
    void save_kda_snapshot(KdaSnapshot& snap, const std::vector<int>& tokens,
                           const std::vector<std::pair<int64_t, uint64_t>>& pics, bool include_mla = true) const;
    void restore_kda_snapshot(const KdaSnapshot& snap);
    bool save_restore_disk(const KdaSnapshot& snap, const std::string& dir, std::string& err) const;
    /// restore_dir_max_mb resolved: bytes, 0 auto, sys::kRestoreCapNone none
    uint64_t restore_dir_cap_bytes() const;
    bool load_restore_disk(const std::string& dir, std::vector<KdaSnapshot>& out,
                           std::vector<std::string>* skipped_logs = nullptr) const;
    bool save_profile_now(const std::string& path, std::string& err) const;

    void reset();

    // ---- conversations (--parallel N, L9) ----
    // One serve request runs in one conversation; the bound conversation's state is the live state every call
    // below acts on (its KDA states, its MLA rows inside its own span of the elastic reservation, its drafter
    // cache and hidden ring, its rope level and drafter history).  conv_bind(s) parks the bound conversation's
    // host-side parts in its slot and picks up s's, repointing the per-conversation device buffers - pointer
    // swaps and one rope-level write, no row copies - so a conversation stands exactly where its last piece
    // or token left it.  Solo (parallel 1) is conversation 0 bound at load and every path sees today's pointers.
    int conv_count() const { return o_.parallel > 1 ? o_.parallel : 1; }
    int conv_bound() const { return bound_conv_; }
    void conv_bind(int s);   // (s in [0, conv_count()); s == bound: does nothing)
    // kv-priority (Ken 12-07 RULE): the relief walk (kv_drop_conv) unmaps a parked conversation's trunk rows and
    // records the eviction.  The serve loop's reuse path trusts the host-side token state as standing in the
    // device rows, so it must be refused for any conversation whose backing was dropped - kv_conv_evicted says
    // whether it was (on any GPU; a span can sit on several), and kv_conv_clear_evicted clears it once the
    // restore / reset fallback has re-backed and re-written the rows.
    bool kv_conv_evicted(int conv) const;
    void kv_conv_clear_evicted(int conv);

    // ---- the model host's seat (Options::host_state) ----
    // One conversation's state as the host holds it, per trunk layer: an MLA layer's rows or a KDA layer's states.
    struct HostState {
        std::vector<void*> lat;
        std::vector<uint16_t*> k_pe;
        std::vector<float*> state, conv;
        bool operator==(const HostState&) const = default;
    };
    // The next call reads and writes this state: positions [pos, end), the stored rows [0, pos) at rope `level` (0 plain,
    // 1 YaRN).  Rows at the YaRN level go back to the plain one when the call ends within the trained context.
    void host_bind(const HostState& h, int64_t pos, int64_t end, int level);
    // Whether the call bound by host_bind turns stored rows to the other level (a call that fails half way leaves them mixed).
    bool host_turns_rows(int64_t pos, int64_t end, int level) const;
    void host_sync();                               // the state's writes are done on every card (the host may move it)
    size_t host_give_way(int dev, size_t bytes);    // the expert pool gives room back; the bytes freed
    size_t host_take_back(int dev, size_t bytes);   // the pool grows again, at most to its size at the load; the bytes taken
    // The host's stop flag: a read of several blocks ends at a block's end on every card, host_read() tokens in.
    void host_stop(const std::atomic<bool>* flag) { host_stop_ = flag; }
    int host_read() const { return host_read_; }    // the tokens the last prefill() read
    uint64_t host_pinned_bytes(int gi) const { return gpus_[(size_t) gi].host_total; }   // its pinned buffers beside the experts
    uint64_t host_ram_bytes() const {               // the experts' copies in RAM
        uint64_t n = 0;
        for (const Layer& l : layers_) n += l.host_bytes;
        return n;
    }
    uint64_t host_dev_bytes(int gi) const {         // what the engine allocated on a card, its expert pool with it
        const Gpu& g = gpus_[(size_t) gi];
        return g.dev_total + (elastic_kv_ ? g.vram_pool_bytes : 0);
    }

    const float* step(int token, int pos);

    const float* prefill(const int* tokens, int n, int pos0, std::vector<float>* all_logits_host = nullptr,
                         const std::function<bool(int, int)>& on_progress = nullptr,
                         const std::atomic<bool>* stop_flag = nullptr);

    const float* mtp_step(const float* h_nextn_dev, int next_token, int pos);

    static constexpr int kMaxWin = 4;
    const float* step_window(const int* tokens, int W, int pos0);
    void commit_window(int n_accept, int W, int pos0, const int* tokens);

    // Propose up to max_k draft tokens using blk.42 MTP with per-token floor + cumulative confidence cut.
    // Optionally outputs full draft distributions (for exact Leviathan rejection sampling when temp > 0).
    void mtp_draft(int base_tok, int base_pos, int max_k, float floor, std::vector<int>& drafts,
                   std::vector<float>& confs, float floor0 = 0.0f, float cum_min = 0.0f,
                   std::vector<std::vector<float>>* draft_logits_out = nullptr);

    int argmax_logits(const float* logits_dev);
    void argmax_rows(const float* logits_dev, int W, int* out_ids);

    double vram_res_frac() const { return vram_res_frac_; }
    TierStats stats() const;
    std::string detokenize_one(int id) const;
    std::string detokenize(const std::vector<int>& ids) const;

private:
    static constexpr int kPfBatch = 32;
    static constexpr int kPfPmapRing = 8;

    struct Mat {
        const uint8_t* p = nullptr;
        int type = 0;
        int k = 0, n = 0;
        size_t ld = 0;
    };

    struct Layer {
        int dev_idx = 0;
        bool kda = false;
        int kvr_slot = -1;      // this layer's place in its GPU's kept K/V tiles (prompt only; -1 = none)
        int kvr_filled = 0;     // kept tiles written so far in this prompt
        const float* attn_norm = nullptr;
        const float* ffn_norm = nullptr;
        // KDA
        Mat wq, wk, wv, wo, wf, wbeta, wg;
        const float *conv_q = nullptr, *conv_k = nullptr, *conv_v = nullptr;
        const float *dt_bias = nullptr, *ssm_a = nullptr, *ssm_a_neg = nullptr, *ssm_norm = nullptr;
        float* conv_state = nullptr;
        float* state = nullptr;
        float* conv_bak = nullptr;
        float* state_tmp = nullptr;
        float* w_kda_buf = nullptr;
        // --parallel (L9): one state / conv-history set a conversation (conv_init allocates and zeroes them;
        // [0] is the two above, so a solo run reads and writes exactly the buffers it always had).  conv_bind
        // repoints state / conv_state at the bound conversation's set; conv_bak / state_tmp stay shared scratch
        // (a window's contents only ever matter inside the step that wrote them).
        std::vector<float*> state_c;
        std::vector<float*> conv_state_c;
        // MLA
        Mat wqm, wkva, wkb, wvb, wgate, wom;
        const float* kv_a_norm = nullptr;
        void* lat = nullptr;
        uint16_t* k_pe = nullptr;
        // elastic KV (ling_vmm.hpp): this layer's lat region in its GPU's kv_reg (k_pe is the next one), -1: static
        int el_kv = -1;
        // elastic expert pool: this layer's slot region in its GPU's pool_reg, -1: static pool
        int el_pool = -1;
        // Dense or Shared FFN
        Mat fg, fu, fd;
        // MoE
        const void* router_w = nullptr;
        int router_type = 0;
        const float* rb_dev = nullptr;
        int etg = 0, etu = 0, etd = 0;
        // gate and up experts of different types: the kernels' two passes (Args / SetArgs::tu), never the CPU lane
        bool mixed_gu() const { return etu != etg; }
        int tu_arg() const { return mixed_gu() ? etu : 0; }
        size_t eg_ld = 0, eu_ld = 0, ed_ld = 0;
        size_t tr[3] = {0, 0, 0};
        size_t blob = 0;
        // GGUF file offsets for SSD-backed / file-order reads
        uint64_t gate_file_off = 0, up_file_off = 0, down_file_off = 0;
        int gate_file = 0, up_file = 0, down_file = 0;   // the shard of each (split GGUF)
        size_t eg_stride = 0, eu_stride = 0, ed_stride = 0;
        bool ssd_backed = false;
        // Expert memory tiers
        uint8_t* host_blobs = nullptr;
        size_t host_bytes = 0;
        bool host_pinned = false;
        bool host_registered = false;
        bool host_nohuge = false;
        int n_res = 0;
        int n_res_load = 0;     // n_res when the load ended: what a pool that gave way may grow back to
        size_t vram_pool_off = 0;
        hy4::k::FetchLayer fl;
        hy4::CpuExperts cex;
        std::vector<int> h_slot;
        std::vector<int> h_owner;
        std::vector<float> h_score;
        std::vector<uint32_t> pf_counts;
        std::vector<uint32_t> profile_counts;  // cumulative routing counts across session
        bool cpu_cache_ready = false;
        int promo_pending_e = -1;
        int promo_pending_v = -1;
        int promo_pending_sl = -1;
        cudaEvent_t ev_promo = nullptr;
        // Lookahead prefetch transition table: next_top[prev_e] -> predicted expert in next layer
        std::vector<int16_t> la_next;
        int last_top_e = -1;
    };

    struct Gpu {
        int dev = 0;
        int numa_node = -1;
        int l0 = 0, l1 = 0;
        int tp_h0 = 0, tp_h = 0, tp_di0 = 0, tp_di = 0;
        int tp_ff0 = 0, tp_ff = 0, tp_sh0 = 0, tp_sh = 0;
        std::vector<Layer> tp_layers;
        cudaStream_t s = nullptr;
        cudaStream_t s_copy = nullptr;
        cudaStream_t s_d2h = nullptr;
        cudaStream_t s_xfer = nullptr;   // the pipelined prefill's cross-GPU host-bounce copies' own stream (never the
                                         // neighbour's s_copy, which stages its experts)
        cublasHandle_t blas = nullptr;
        cudaEvent_t ev_xfer = nullptr;
        cudaEvent_t ev_route = nullptr;
        cudaEvent_t ev_d2h = nullptr;
        cudaEvent_t ev_norm = nullptr;
        cudaEvent_t ev_sh = nullptr;
        cudaEvent_t ev_copy[2] = {nullptr, nullptr};
        cudaEvent_t ev_comp[2] = {nullptr, nullptr};
        uint8_t* vram_pool = nullptr;
        size_t vram_pool_bytes = 0;
        // elastic state (src/ling/ling_vmm.hpp, CUDA only): one VA reservation for this GPU's MLA lat/k_pe caches
        // (backed token-by-token as conversations grow) and one for the expert pool (granules given back as the
        // context grows).  Region handles index by granule: 0 = not backed.  All zero with elastic off.
        // --parallel (L9): the reservation holds one span a conversation (ling_elastic.hpp's reserve_span_multi):
        // every KV region names its conversation and the backing follows it; the expert pool's regions are shared
        // and carry conv 0 (never filtered).
        struct ElasticRegion {
            uint64_t off = 0;          // byte offset of the region inside the reservation (granule-aligned)
            uint64_t cap = 0;          // bytes the region may take
            uint64_t mapped = 0;       // bytes backed so far (a granule multiple; the pool shrinks from its top)
            uint64_t row = 0;          // bytes a position (KV regions; 0 for expert-pool regions)
            int conv = 0;              // the conversation this KV region belongs to (pool regions: 0)
            std::vector<uint64_t> h;   // granule i -> physical handle (0: not backed)
        };
        uint64_t kv_base = 0, pool_base = 0;
        size_t kv_va = 0, pool_va = 0, gran = 0;
        size_t kv_lat_row = 0, kv_kpe_row = 0;    // bytes a position of lat / of k_pe
        int kv_drafter_reg = -1;                  // kv_reg index of conversation 0's drafter lat region
                                                  //  (kv_reserve_gpu registers it inside this GPU's reservation;
                                                  //  -1: no drafter here; conversation s's: + s * kv_rpc)
        size_t kv_rpc = 0;                        // kv_reg regions one conversation spans (2 a MLA layer + the
                                                  //  drafter's pair); the conversation-c regions sit at
                                                  //  reg + s * kv_rpc (the spans concatenate in conversation order)
        int el_tmp = -1;                          // (scratch: kv_reserve_gpu registers conversation s > 0's pairs
                                                  //  through it - only conversation 0's indices live in the layers)
        std::vector<int64_t> kv_backed;           // tokens backed across the conversation's kv_reg regions,
                                                  //  a conversation (solo: one entry, exactly today's single count)
        std::vector<char> kv_evicted;             // kv-priority: 1 once kv_drop_conv has unmapped this conversation's
                                                  //  rows on this GPU - the serve loop must not trust the host-side
                                                  //  token state as standing in the (now gone) device rows until the
                                                  //  span is re-backed and re-written (a conversation's span can sit
                                                  //  on several GPUs, so the admission path asks the Model, not one Gpu)
        std::vector<ElasticRegion> kv_reg;        // 2 regions per MLA layer on this GPU (lat, k_pe), in layer order,
                                                  //  then the drafter's pair when this GPU hosts it - once per
                                                  //  conversation, conversation order (reserve_span_multi)
        std::vector<ElasticRegion> pool_reg;      // 1 region per trunk moe layer on this GPU (its VRAM slots)
        k::RopeLevel* d_rope = nullptr;           // device rope level the KV/q rope kernels read (elastic YaRN)
        std::vector<void*> dev_allocs;
        uint64_t dev_total = 0;   // dev_alloc's bytes
        std::vector<void*> host_allocs;
        size_t host_total = 0;
        float* tp_dev_part = nullptr;
        float* tp_dev_sum = nullptr;
        uint32_t* tp_dev_flags = nullptr;
        // decode scratch
        float *x = nullptr, *cur = nullptr, *out = nullptr, *hn = nullptr;
        int8_t *xq = nullptr, *xq2 = nullptr;
        float *xd = nullptr, *xd2 = nullptr;
        float *q = nullptr, *k = nullptr, *v = nullptr, *qc = nullptr, *kc = nullptr, *vc = nullptr;
        float *f = nullptr, *g2 = nullptr, *g1 = nullptr, *beta = nullptr, *raw_o = nullptr;
        float *qm = nullptr, *kvall = nullptr, *q_abs = nullptr, *ctxo = nullptr, *o128 = nullptr, *gate = nullptr;
        int8_t *q8n = nullptr, *q8c = nullptr;
        float *d8n = nullptr, *d8c = nullptr;
        float* mla_part = nullptr;
        float *gu = nullptr, *eh = nullptr, *shact = nullptr, *part = nullptr, *shout = nullptr, *moe = nullptr;
        float *rlog = nullptr, *d_w = nullptr, *d_cpu_out = nullptr, *logits = nullptr;
        int *d_ids = nullptr, *d_step = nullptr, *d_iota = nullptr;
        int* d_route_err = nullptr;
        int* h_route_err = nullptr;
        unsigned long long* h_stats = nullptr;
        int* d_mrope_pos = nullptr;
        int mrope_cap = 0;
        unsigned long long* d_plan = nullptr;
        int8_t *ehq = nullptr, *shq = nullptr;
        float *ehd = nullptr, *shd = nullptr;
        float* d_top = nullptr;
        float* d_arg_val = nullptr;
        int* d_arg_idx = nullptr;
        int* d_arg_out = nullptr;
        int* h_arg_out = nullptr;
        k::RoutePack* d_route_pack = nullptr;
        k::RoutePack* h_route_pack = nullptr;
        k::RoutePackWin* d_route_win = nullptr;
        k::RoutePackWin* h_route_win = nullptr;
        int* h_neg1 = nullptr;
        int* d_pos_win = nullptr;
        int* h_pos_win = nullptr;
        int* d_tok_win = nullptr;
        int* h_tok_win = nullptr;
        int8_t* x2q = nullptr;
        float* x2d = nullptr;
        unsigned long long* grp_ptr = nullptr;
        int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
        int* d_arg_rows = nullptr;
        int* h_arg_rows = nullptr;
        float* d_top_pair = nullptr;
        float* h_top_pair = nullptr;
        hy4::k::FetchScratch fxs;
        size_t stage_bytes = 0;   // fxs.stage's size: fxs.n_stage blobs of the largest trunk expert (see stage_for)
        int* h_step = nullptr;
        int* h_ids = nullptr;
        float* h_w = nullptr;
        int* h_who = nullptr;
        float* h_cur = nullptr;
        float* h_cpu_out = nullptr;
        float* h_top = nullptr;
        float* h_xfer = nullptr;
        // prefill scratch
        int pf_cap = 0;
        int* pf_tok_ids = nullptr;
        float *pf_x = nullptr, *pf_pipe_x = nullptr, *pf_cur = nullptr, *pf_out = nullptr, *pf_moe = nullptr;
        uint16_t *pf_x16 = nullptr, *pf_w16 = nullptr;
        float *pf_tmp = nullptr;
        size_t pf_tmp_bytes = 0;
        uint8_t* kvr_buf = nullptr;   // a long prompt's kept expanded MLA K/V tiles (ling_kv_reuse.hpp)
        size_t kvr_bytes = 0;
        int kvr_tiles = 0;            // tiles kept a layer
        int *pf_ids = nullptr, *pf_bounds = nullptr, *pf_tok = nullptr, *pf_row_of = nullptr;
        int *pf_pmap[2] = {nullptr, nullptr};
        float *pf_w = nullptr;
        uint8_t* pf_stage[2] = {nullptr, nullptr};
        int* h_pf_ids = nullptr;
        float* h_pf_w = nullptr;
        int h_pf_cap = 0;
        int* h_pf_pmap[kPfPmapRing] = {};
        cudaEvent_t ev_pmap[kPfPmapRing] = {};
        uint64_t pf_pmap_seq = 0;
        int* d_max_rows = nullptr;
        int* h_max_rows = nullptr;
        uint8_t* h_pf_stage[2] = {nullptr, nullptr};
        // CUDA graphs.  --parallel (L9): the graphs bake the bound conversation's state pointers, so they live
        // a set a conversation - each one captured on its conversation's own steps and replayed only while that
        // conversation is bound (the shared decode scratch is the same every set launches through; only one
        // conversation is ever in flight on a card).  A pool give-way kills every set (n_res is baked too).
        // Solo is set 0 and the whole thing behaves exactly as the single graph pair before.
        struct GraphSet {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;
            bool graph_ready = false;
            cudaGraph_t wgraph[kMaxWin] = {};
            cudaGraphExec_t wgraph_exec[kMaxWin] = {};
            bool wgraph_ready[kMaxWin] = {};
        };
        std::vector<GraphSet> gsets;   // one a conversation, always >= 1 (gsets[0]: today's graphs)
    };

    struct MtpWeights {
        const float* enorm = nullptr;
        const float* hnorm = nullptr;
        const float* out_norm = nullptr;
        Mat eh_proj;
        Layer layer;
        float* emb_buf = nullptr;
        int8_t* eh_q = nullptr;
        float* eh_d = nullptr;
        float* hring = nullptr;
        std::vector<float*> hring_c;   // --parallel (L9): one hidden ring a conversation ([0] = hring; conv_init
                                       //  allocates the rest; conv_bind repoints hring at the bound one's)
        float* h_tmp = nullptr;
        static constexpr int kRing = 256;
    };

    struct VlendSaved {
        Layer* l = nullptr;
        std::vector<int> owners;
        int sl_first = 0;
        int il = -1;
    };

    // --parallel (L9): the host-side part of a parked conversation's state (the device parts are its own KDA
    // state / conv-history buffers, its span of the elastic reservation and its drafter cache + hidden ring;
    // its CUDA graphs live in every GPU's gsets[s]).  While a conversation is bound its values are the live
    // fields below, and this slot waits; conv_bind swaps the two directions (moves, no copies of the pictures).
    struct ConvState {
        int rope_level = 0;
        int rope_delta = 0;
        int conv_hi = 0;
        bool conv_mrope = false;
        int mtp_done = 0;
        std::vector<int> mtp_tokens;
        std::vector<float> mtp_pf_h;
        int mtp_pf_pos0 = 0;
        std::vector<Image> images;
    };

    Config c_;
    Options o_;
    std::string gguf_path_;
    OffloadMode active_offload_ = OffloadMode::kGpu;
    std::string info_;
    std::string start_plan_line_;
    std::string cal_key_;
    std::string cal_file_;
    sys::CpuTopology cpu_topo_;
    sys::RestoreExpect restore_expect_;
    std::unique_ptr<hy4::Lane> lane_;
    std::vector<std::unique_ptr<sys::DirectGgufReader>> ssd_readers_;   // one a shard
    std::vector<Gpu> gpus_;
    std::vector<std::vector<bool>> p2p_mat_;
    std::vector<Layer> layers_;
    std::vector<int> tp_own_;        // [n_layers * n_expert] when o_.tp: owning GPU index, or -1 for CPU lane
    std::unique_ptr<hy4::Crew> tp_crew_;
    std::unique_ptr<hy4::Summer> tp_summer_;
    float* tp_part_host_ = nullptr;  // pinned [ngpu * tp_buf_rows_ * E]
    float* tp_sum_host_ = nullptr;   // pinned [tp_buf_rows_ * E]
    int tp_buf_rows_ = 0;
    bool tp_direct_ = false;
    float* tp_mapped_part_ = nullptr;
    float* tp_mapped_sum_ = nullptr;
    uint32_t* tp_mapped_flags_ = nullptr;
    uint32_t tp_seq_ = 0;
    Layer& layer_at(int gi, int il) { return o_.tp ? gpus_[(size_t) gi].tp_layers[(size_t) il] : layers_[(size_t) il]; }
    const Layer& layer_at(int gi, int il) const { return o_.tp ? gpus_[(size_t) gi].tp_layers[(size_t) il] : layers_[(size_t) il]; }
    Mat emb_, out_w_;
    const float* out_norm_ = nullptr;
    size_t max_blob_ = 0;
    int prefill_block_ = 0;
    bool mtp_loaded_ = false;
    MtpWeights mtp_;
    bool any_host_unpinned_ = false;
    std::vector<std::string> vocab_tokens_;
    // (the fetch/admit counters: the 2-GPU pipelined prefill's stage_worker threads - one a GPU - all fetch and
    //  admit, so these are the shared ones; atomics, relaxed - they only ever feed stats())
    std::atomic<unsigned long long> cpu_lane_picks_{0};
    std::atomic<unsigned long long> cpu_admitted_{0};
    mutable std::atomic<unsigned long long> ram_fetch_picks_{0};
    mutable std::atomic<unsigned long long> ssd_fetch_picks_{0};
    unsigned long long graph_captures_ = 0;
    bool graphs_broken_ = false;   // a first capture failed once: direct launches for this engine's life (mm3 / glm)
    unsigned long long launches_per_tok_ = 0;
    int tok_promo_budget_ = 0;
    int promo_rr_ = 0;
    double last_warm_s_ = 0.0;
    double vram_res_frac_ = 1.0;
    double pcie_share_ = 0.0;
    double total_vram_gb_ = 0.0;
    double total_ram_gb_ = 0.0;
    double total_ssd_gb_ = 0.0;
    double total_kv_gb_ = 0.0;
    size_t total_experts_ = 0;
    size_t total_vram_experts_ = 0;
    size_t total_ram_experts_ = 0;
    size_t total_ssd_experts_ = 0;
    bool lookahead_on_ = false;
    double base_cpu_ms_per_exp_ = 0.0;
    double cpu_ema_ms_per_exp_ = 0.0;
    int busy_pc_shift_ = 0;
    int mtp_done_ = 0;
    std::vector<int> mtp_tokens_;
    std::vector<float> mtp_pf_h_host_;  // prompt final hidden states for full-prompt MTP catch-up
    int mtp_pf_pos0_ = 0;
    std::unique_ptr<VisionTower> vision_;
    std::vector<Image> images_;
    int rope_delta_ = 0;
    bool vlent_ = false;
    bool elastic_kv_ = false;    // elastic K/V reservations and pool on every GPU (env/availability gate at load)
    bool yarn_elastic_ = false;  // elastic YaRN is armed (only with ctx past ctx_train; SAGUARO_LING_YARN_ELASTIC=0 off)
    double yarn_factor_ = 1.0;   // the factor ctx / ctx_train the YaRN level rotates by
    int rope_level_ = 0;         // the conversation's rope level: 0 plain, 1 YaRN (raised at ctx_train, once)
    int conv_hi_ = 0;            // rows written by the current conversation (the re-rotation range on crossing)
    bool conv_mrope_ = false;    // the conversation used M-RoPE rows (their rope positions are not their index)
    std::vector<VlendSaved> vlend_saved_;
    std::thread warmup_thread_;
    // SAGUARO_LING_GIVE_BACK=1 (shared-mode-134 S3, opt-in): an unpinned RAM-tier layer given back to the SSD at a time
    // under memory pressure (give_back.hpp), read back in the background once RAM is free; unset: none of it
    bool gb_on_ = false;
    std::vector<std::string> gb_paths_;
    std::thread gb_th_, gb_fill_th_;
    std::atomic<bool> gb_quit_{false}, gb_grow_{false};
    std::atomic<int64_t> gb_held_{0}, gb_give_{0};
    std::atomic<double> gb_free_{-1.0}, gb_psi_{-1.0};
    int64_t gb_chunk_ = 0;
    std::vector<int> gb_out_;                  // the layers given back, newest last
    std::atomic<int> gb_fill_state_{0};        // 0 idle, 1 reading, 2 read, 3 failed
    int gb_fill_il_ = -1;
    uint8_t* gb_fill_buf_ = nullptr;
    size_t gb_fill_bytes_ = 0;
    bool gb_can(const Layer& l) const;
    void gb_init();
    void gb_tick();
    void gb_stop();
    std::atomic<bool> warmup_done_{true};
    std::atomic<const char*> last_kernel_{""};   // (the stage_worker threads share it: a fault names the last kernel)
    // --parallel (L9): the conversations.  bound_conv_'s host-side state lives in the live fields above (the
    // parked ones in convs_[s]); solo is conversation 0, convs_ one entry, and nothing ever swaps.
    std::vector<ConvState> convs_;
    int bound_conv_ = 0;
    std::vector<HostState> host_sets_;   // host_state: whose pointers each recorded step set holds, and when last bound
    std::vector<uint64_t> host_used_;
    uint64_t host_clock_ = 0;
    const std::atomic<bool>* host_stop_ = nullptr;
    int host_read_ = 0;
    void conv_init();   // load: the extra conversations' KDA buffers / drafter rings (the reservation itself
                        //  was laid out for them by kv_reserve_gpu)

    void* dev_alloc(Gpu& g, size_t bytes);
    void kv_reuse_begin(int pos0, int n);   // a prompt's kept K/V tiles: sized from free VRAM (or none)
    void kv_reuse_release();
    void* host_alloc(Gpu& g, size_t bytes);
    // ---- elastic state (growable K/V, give-way expert pool, elastic YaRN) ----
    void kv_reserve_gpu(Gpu& gp, size_t lat_row_b, size_t kpe_row_b,
                        bool with_drafter);  // VA for the whole ctx (+ the drafter's pair when this GPU hosts it), backed from 0
    bool kv_back_gpu(Gpu& gp, int64_t tok_end);  // back tokens [0, tok_end); the expert pool gives way if asked
    void kv_unback_gpu(Gpu& gp, int64_t tok_end);  // hand the backing above tok_end back (a refused grow's roll-back)
    size_t kv_drop_conv(Gpu& gp, int conv);       // kv-priority: a parked conversation's trunk span gives way (the
                                                  //  drafter pair is kept - it has no restore point); records the eviction
    void kv_conv_advance(int64_t tok_end);       // every entry that writes cache rows: back, raise rope, track hi
    size_t pool_give_gpu(Gpu& gp, size_t need_b);   // unback expert-slot granules (host/SSD copies exist); graphs off
    bool pool_back_gpu(Gpu& gp);                 // back what pool_reserve_gpu laid out; shrinks n_res if VRAM is short
    static void graph_set_drop(Gpu::GraphSet& gs);
    size_t pool_take_gpu(Gpu& gp, size_t room);   // pool_give_gpu's way back
    void graphs_off(Gpu& gp);                    // n_res is baked into captured launches - recapture next step
    void rope_apply_level(Gpu& gp, cudaStream_t s);  // write the current RopeLevel to gp.d_rope on s
    void rope_raise();                           // crossing: re-rotate the live rows, then level 1 everywhere
    void set_dev(int dev);
    void check_token_id(int tok, const char* where) const;
    void check_route_and_fault(const char* stage);
    bool read_expert_blob(const Layer& l, int e, uint8_t* dst) const;
    void run_cpu_entries(Layer& l, const std::vector<hy4::CpuEntry>& entries, const float* x, int T, float* out);
    void peer_setup_verified();
    void start_warmup_async();
    void calibrate_split_and_threads();
    void load_layer_weights(Layer& l, int il, Gpu& g, const GgufSet& gf,
                            const std::map<std::string, const maya::TensorInfo*>& want);
    void transfer_x(int g_from, int g_to, int T, bool prefill_buf);
    void transfer_buf(int g_from, int g_to, const float* p_src, float* p_dst, size_t floats);
    void transfer_bytes(int g_from, int g_to, const void* p_src, void* p_dst, size_t bytes);

    void decode_segment(int gi, bool capture_safe);
    void kda_decode_win(Gpu& gp, Layer& l, int il, int W, bool add_to_x);
    void mla_decode_win(Gpu& gp, Layer& l, int il, int W, bool add_to_x);
    void ffn_dense_decode_win(Gpu& gp, Layer& l, int il, int W, const float* next_norm, bool tp_partial = false);
    void ffn_moe_decode_win(Gpu& gp, Layer& l, int il, int W, const float* next_norm, bool tp_partial = false);
    void decode_segment_win(int gi, int W, bool capture_safe);
    void kda_decode(Gpu& gp, Layer& l, int il, bool seam, bool add_to_x = true);
    void mla_decode(Gpu& gp, Layer& l, int il, bool seam, bool add_to_x = true);
    void ffn_dense_decode(Gpu& gp, Layer& l, int il, bool seam, const float* next_norm = nullptr, bool tp_partial = false);
    void ffn_moe_decode(Gpu& gp, Layer& l, int il, bool seam, const float* next_norm = nullptr, bool tp_partial = false);
    hy4::k::FetchScratch stage_for(const Gpu& gp, const Layer& l) const;
    void mtp_prefill_prompt(const int* tokens, int n, int pos0);

    void gemm_mat(Gpu& gp, const Mat& m, const uint16_t* a16, int T, float* out_f32);
    struct MacroBufs {
        float *x = nullptr, *cur = nullptr, *moe = nullptr, *w = nullptr;
        float *pipe_x = nullptr;
        int *ids = nullptr, *tok = nullptr, *row_of = nullptr;
    };
    void kda_prefill(Gpu& gp, Layer& l, int T, float* x_io, bool add_to_x = true);
    void mla_prefill(Gpu& gp, Layer& l, int T, int pos0, float* x_io, const int* mrope_pos = nullptr, int mrope_stride = 0, bool add_to_x = true);
    void ffn_dense_prefill(Gpu& gp, Layer& l, int il, int T, float* x_io, bool add_to_x = true);
    void ffn_moe_prefill_macro(int gi, Layer& l, int il, int B, bool is_last_block, bool layer_borrowed,
                               const std::vector<MacroBufs>& mbufs, bool tp_partial = false);
    void warm_vram_cache();

    void dump_seam_f32(Gpu& gp, const std::string& name, const float* dev, size_t n);
    void dump_seam_i32(Gpu& gp, const std::string& name, const int* dev, size_t n);
};

}  // namespace ling
