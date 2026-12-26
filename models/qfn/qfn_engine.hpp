// models/qfn/qfn_engine.hpp - the QFN engine's library load entry (qfn-host-u1a-143, unit 1a; the seat
// models/qfn/qfn_model.hpp's bind() waits for): generate.cpp's main() argv -> settings -> env resolution
// (the old :1868-:3721) moved verbatim into QfnEngine::load() (models/qfn/qfn_engine.cpp), and main()
// keeps the seat - it calls load() and rebinds the locals the rest of it reads to the LoadState.
//
// THE STATE (the plan's rule: the later sub-units' needs go into ONE struct with named members, not
// globals): QfnEngine owns the LoadState - one struct, named members, no globals; 1b-1e add their needs
// (geometry, weights, sessions, expert tiers) here as named members.  1a fills the argv/settings/env
// half; bind()/decode() keep refusing (qfn_model.cpp is untouched until 1e).
#pragma once

#include "saguaro_qfn/config/options.hpp"
#include "saguaro_qfn/core/expert_cache.hpp"
#include "saguaro_qfn/core/expert_source.hpp"
#include "saguaro_qfn/core/layer.hpp"
#include "saguaro_qfn/core/model_spec.hpp"
#include "saguaro_qfn/core/mtp.hpp"
#include "saguaro_qfn/core/mtp_pass.hpp"
#include "saguaro_qfn/core/native_dense.hpp"
#include "saguaro_qfn/core/native_head.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/core/verify.hpp"
#include "saguaro_qfn/core/weights.hpp"
#include "saguaro_qfn/exec/split_search.hpp"
#include "saguaro_qfn/kernels/ngram.hpp"
#include "saguaro_qfn/kernels/rope_scaling.hpp"
#include "saguaro_qfn/prefill/prefill.hpp"
#include "saguaro_qfn/program/window_plan.hpp"
#if defined(SAGUARO_HAVE_DFLASH2)
#include "saguaro_qfn/core/dflash2.hpp"
#include "saguaro_qfn/core/dmtp.hpp"
#endif

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

// the build stamp's fallback (load()'s first line and the serve hello both print it): the moved span's guard, here
// because both files need it
#ifndef SAGUARO_BUILD_STAMP
#define SAGUARO_BUILD_STAMP "unknown"
#endif

namespace saguaro::model::qfn {

// The solo reply's pinned-ahead cells (SAGUARO_KV_HOST_ELASTIC): the moved span declared it as a main()
// constexpr; the serve loop reads it far past the span, so the constant rides here and main()'s seat
// re-exports it.
inline constexpr int64_t kSoloPinAhead = 32768;

/// Layer split across GPUs: a later stage on its own device, with its own copy of the dense weights, a session, an
/// expert cache for its layers, a verify window and a prompt path; the last one also holds the head (the drafter
/// lives on its device too).
struct GpuStage {
    int dev = 0;
    int64_t lb = 0, le = 0;
    double pcie_frac = 0.0;
    double link_gbps = 0.0;   ///< this card's probed host->device bandwidth (PcieAuto's per-stage share)
    strata::core::WeightTable wt;
    strata::core::NativeDense dense;
    strata::core::NativeHead head;
    strata::core::SessionState ss;
    cudaStream_t stream = nullptr;
    strata::core::ExpertCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile;   ///< its layers' share of the profile, hottest first
    int32_t* d_res = nullptr;                            ///< the residency table on its device
    int32_t* d_ram = nullptr;                            ///< the RAM tier's mirror on its device (PLAN-turbo-live skip=ssd; null: no RAM-tier fact)
    float* d_skip_usage = nullptr;                       ///< this card's skipped-pick usage, folded into the tier's counts (PLAN-turbo-live)
    unsigned long long* d_turbo_stats = nullptr;         ///< [16][3]: per counter bucket, the picks routed / dropped / skipped (PLAN-turbo-live's per-request line)
    strata::core::Verifier ver;
    strata::core::Verifier ver_b;                        ///< --pipeline-windows: the odd windows' verifier
    strata::prefill::Prefill sp;
    cudaStream_t adapt_stream = nullptr;
    cudaEvent_t adapt_ev = nullptr;
    bool adapt_live = false;                             ///< swaps of this request are in flight on it
    int32_t* mrope = nullptr;                            ///< --vision: the image-position table on its device
};

// The host-relief hook reads the PLE table and the expert source: cleared before they go.
struct HostReliefScope {
    ~HostReliefScope() { strata::core::set_host_relief(nullptr); }
};

// The load's state: every main()-local the argv/settings/env resolution produces that the rest of main()
// (and 1b-1e's spans) still reads.  Named members, not globals - QfnEngine owns it (the owner, per the
// plan; one line, as the plan asks).
struct LoadState {
    bool args_done = false;                // load_args() ran to its end
    bool loaded = false;                   // load() ran to its end; false with rc 0 = a CLI mode that already answered: exit
    std::optional<strata::config::Options> options;   // the parse loop's Options (main()'s `o`)
    int primary_device = 0;                // SAGUARO_PRIMARY_DEVICE (resolved in the moved span)
    bool pcie_given = false;               // --pcie-frac was given on the command line
    std::vector<int64_t> split_at;         // the layer split's stage starts (--layer-split)
    std::vector<int> split_devs;           // the split's devices (--split-device)
    bool split_auto = false;               // --layer-split auto
    bool split_same = false;               // one GPU, both stages (--split-device 0 with one K)
    bool multi_gpu = false;                // a real second card (cleared by --split-skip-if-fits)
    bool split_own_auto = false;           // #340: the split keeps own prompt buffers by its rule
    bool remote_caches = false;            // the helper-GPU expert caches (--expert-cache-remote)
    int remote_dev[3] = {1, 2, 3};         // the helper devices
    strata::kernels::RopeScaling rope_cfg; // the rope config (the early validation; 1b finishes it)
    bool yarn_rows = false;                // SAGUARO_YARN_ELASTIC: a conversation runs plain RoPE past yarn_thr
    int64_t yarn_thr = 0;                  // the YaRN elastic threshold
    std::string err;                       // the load's error string (1b+ keep using it)
    bool native_pack = false;              // the pack's experts are native (IQ): --native required
    int64_t slot_guard = 0;                // SAGUARO_MMQ_DIRECT: the room each sized expert slot keeps
    bool early_remote = false;             // SAGUARO_EARLY_REMOTE_CONTEXTS=1
    // ---- unit 1b, load_weights(), in declaration order (destroyed in reverse, as main()'s locals were)
    std::optional<strata::core::ModelGeometry> g;
    int64_t K = 0;
    std::optional<strata::core::NativeEmbed> native_embed;
    std::set<std::string> skip;
    std::set<std::string> skip_base;
    bool late_weights = false;
    uint64_t pool_bytes = 0;
    std::optional<strata::core::ModelSpec> spec;
    void* arena = nullptr;
    cudaError_t ce = cudaSuccess;
    std::optional<strata::core::WeightTable> wt;
    std::optional<strata::core::NativeDense> native_dense;
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> mrope_host;
    bool picture_serial = false;
    std::string cvec_summary;
    uint64_t cvec_digest = 0;
    std::optional<strata::core::SessionState> ss;
    void* sbuf = nullptr;
    cudaStream_t main_stream = nullptr;
    void* main_cs = nullptr;
    uint64_t half_stride = 0;
    std::FILE* half_dump = nullptr;
    float* half_stage = nullptr;
    std::optional<strata::core::Doorbell> db;
    std::optional<strata::kernels::PleTable> ple_table;
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    float* d_parts = nullptr;
    std::vector<std::unique_ptr<GpuStage>> stages;
    GpuStage* last_st = nullptr;
    bool mtp_first = false;
    std::vector<std::pair<int32_t, int32_t>> profile;
    std::vector<std::pair<int32_t, int32_t>> profile_loaded;
    bool pf_borrow = false;
    bool pipe_auto_stateful = false;
    int64_t split_pf_mib = 0;
    int64_t kWindowMib = 0;
    int64_t kDrafterMib = 0;
    int64_t kPipeWindowMib = 0;
    int64_t kPipeSnapMib = 0;
    int64_t kPostCacheMib = 0;
    std::optional<strata::exec::SplitSearchState> split_search_state;
    std::vector<std::pair<int32_t, int32_t>> profile_all;
    std::string numa_why;
    std::vector<int> numa_layer_nodes;
    std::vector<float> ple_emb_host;
    std::string pipe_auto_path;
    std::string pipe_auto_layout;
    // ---- unit 1c, load_sessions(), in declaration order (destroyed in reverse, as main()'s locals were)
    uint64_t kv_host_solo = 0;
    uint64_t kv_host_one_conv = 0;
    bool batch_mtp = false;
    std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>> bslot_ss;
    std::function<int(size_t)> eslot_dev;
    int batch_wanted0 = 0;
    bool window_clamped = false;
    bool grouped = false;
    int n_groups = 0;
    int64_t fast_lane_max = 0;
    int pm_group_rows = 0;
    bool spec_pipe = false;
    int spec_rows = 0;
    int spec_chain = 0;
    float spec_gate = 0.0f;
    int spec_copy_rows = 0;
    int spec_copy = 0;
    float spec_adapt = 0.0f;
    int spec_rows_lo = 0;
    float spec_gate_lo = 0.0f;
    std::optional<strata::program::window_plan::Limits> plan_limits;
    double fl_lane_row_ms = 0.0;
    std::map<int64_t, std::pair<double, int64_t>> fl_fixed_ms;
    std::optional<strata::core::MtpDrafter> mtp;
#if defined(SAGUARO_HAVE_DFLASH2)
    std::optional<strata::core::Dflash2Drafter> df2;
#endif
#if defined(SAGUARO_HAVE_DFLASH2)
    bool use_df2 = false;
#endif
#if defined(SAGUARO_HAVE_DFLASH2)
    std::optional<strata::core::DmtpDrafter> dm;
#endif
#if defined(SAGUARO_HAVE_DFLASH2)
    bool use_dm = false;
#endif
    std::vector<std::unique_ptr<strata::core::MtpDrafter>> slot_mtp;
    std::optional<strata::core::MtpPassRunner> mtp_pass_runner;
    bool mtp_pass_ok = false;
    bool mtp_pass_why_logged = false;
    bool mtp_pass_refused_logged = false;
    std::function<bool(std::string&)> mtp_pass_idle;
    std::function<bool(int64_t)> solo_host_fit;
    bool dedicated_run = false;
#if defined(SAGUARO_GPU_METAL)
    std::string metal_give_why;
#endif
    std::function<bool(int64_t)> solo_host_fit_r;
    std::function<int64_t()> solo_backed_cells;
    std::function<void(int64_t)> solo_host_trim;
    const strata::core::WeightRef* wo = nullptr;
    int64_t n_vocab = 0;
    std::optional<strata::core::NativeHead> native_head;
    float* d_logits = nullptr;
    bool prefill_head_alias_bound = false;
    const void* prefill_head_alias_at = nullptr;
    std::function<bool(int64_t, int64_t)> main_vram_fit;
    std::function<int(int, bool)> ram_reclaim;
    std::function<int(size_t, int, bool)> vram_reclaim;
    std::vector<float> logits;
    bool fl_adaptive = false;
    int64_t fl_adaptive_max = 0;
    bool mtp_passes_on = false;
    strata::core::ModelGeometry* draft_geometry = nullptr;
    // ---- unit 1d, load_tiers(), in declaration order (destroyed in reverse, as main()'s locals were)
    std::optional<strata::core::FileExpertSource> src;
    std::optional<strata::core::ArenaExpertSource> arena_src;
    strata::core::ExpertSource* srcp = nullptr;
    std::optional<strata::core::ExpertCache> xcache;
    bool auto_cache = false;
    bool reserve_adapted = false;
    std::optional<strata::kernels::cpu::ExpertPool> pool;
    std::optional<HostReliefScope> host_relief_scope;
    // <next state>
};

class QfnEngine final {
public:
    // The load: main()'s load half in its old order, one private step per sub-unit of
    // docs/design/qfn-host-units/unit-1-one-card-greedy.md.  Returns the process exit code; rc 0 with
    // state().loaded false = a CLI mode (--help, --plan, --version ...) that already answered: the caller exits.
    int load(int argc, char** argv);

    LoadState& state() { return state_; }

private:
    int load_args(int argc, char** argv);   // 1a: arguments, settings, environment
    int load_weights();   // 1b: the geometry, the pack, the stages' weights, the layer split (the old :3722-:5178)
    int load_sessions();   // 1c: the sessions, the batch slots, the drafters, the head (the old :5179-:6477)
    int load_tiers();   // 1d: the expert sources, the CPU pool, the expert cache (the old :6478-:7911)
    // <next fn>

    LoadState state_;
};

}  // namespace saguaro::model::qfn