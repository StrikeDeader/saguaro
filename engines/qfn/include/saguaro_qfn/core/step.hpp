// engines/qfn/include/saguaro_qfn/core/step.hpp - MU-6a: the Step interface, the one model step behind which QFN's
// two backends sit (ref/DESIGN-metal-unify.md section 2 rule 1, the MU-6 row; ref/DECISIONS-ken-metal-unify.md
// Q1: "One shared engine above the model step; QFN has two step implementations, CudaStep (CUDA/HIP layer graphs)
// and MetalStep (the Metal decode window)").
//
// TODAY the two backends meet at a 28-function C seam in strata::metal_engine (the Metal decode window's hooks,
// engines/qfn/metal/src/engine/window.cpp), called from the shared host under #if defined(SAGUARO_GPU_METAL):
// verify.cpp, prefill.cpp, mtp.cpp, session.cpp, conversation_state.cpp, conversation_snapshot.cpp and
// generate.cpp.  On CUDA/HIP those #if arms are compiled out and the shared code runs its own layer-graph path.
//
// MU-6a gives that seam a name and a contract: the Step interface below declares the 28 functions as the design
// names them (grouped: the decode window's lifecycle, the prompt read, the MTP drafter, the conversation
// checkpoints, the K/V pools, the session reset, and the host facts the driver reads).  Two implementations sit
// behind it:
//   - CudaStep (saguaro_qfn/core/step_cuda.hpp): the CUDA/HIP layer-graph path.  CUDA and HIP are one step here -
//     the same layer graphs, the same kernels - so they share CudaStep.
//   - MetalStep (saguaro_qfn/core/step_metal.hpp): the Metal decode window (window.cpp), wired to the existing
//     strata::metal_engine functions.  Built and tested on the Mac (mu-6b); declared here, not built on Linux.
//
// The shared host reaches the active step through model_step() (saguaro_qfn/core/step.cpp): the one Step the process
// runs.  The seam call sites call step.window_* / step.prompt_* / ... instead of strata::metal_engine::* directly,
// so the seam is one interface with two implementations rather than a per-file #if.
//
// PURE (ARCH 3): this header declares; it allocates nothing, touches no device, reads no environment.  The state
// parts a step carries are DECLARED here (section 2 rule 2) - the store saves and restores them through mem
// copies, the model never writes sessions - they are not owned by the window.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// The session-state types the seam signatures speak (defined in saguaro_qfn/core/session.hpp, layer.hpp,
// geometry.hpp, conversation_cache.hpp).  Forward-declared here so the interface stays pure and light; a
// translation unit that calls a step method includes the defining header.
namespace strata::core {
struct ModelGeometry;
struct SessionState;
struct QsaState;
struct ConversationCheckpoint;
}  // namespace strata::core

namespace strata::core {

/// Which backend a Step runs.  CUDA and HIP are one step (CudaStep); Metal is the other (MetalStep).
enum class StepKind {
    kCuda,   ///< CUDA or HIP: the layer-graph path (CudaStep)
    kMetal,  ///< Metal: the decode window (MetalStep)
};

// ---- the state parts a step declares (section 2 rule 2) ------------------------------------------------------
//
// The figures are the Metal decode window's own (window.cpp kv_cell_bytes: the int8 K and V are 512 + 512 bytes
// per cell per QSA layer, their scales 16 + 16, the pooled index rows 128 a cell).  A part is DECLARED
// here, not owned by the window: the store saves and restores the parts through mem copies (ARCH 3: "the model
// never writes sessions"), and a saved conversation stays backend-specific (the layouts differ; D-013 accepts
// drops).  CudaStep's parts are the session's own QSA/GDN buffers (the host carves them); MetalStep's are the
// window's (kv_q8 / kv_scale / pooled / ... below), one mtp_kv set per drafting conversation.
enum class StatePart {
    kKvQ8,         ///< K and V int8: 512 + 512 bytes per cell, per QSA layer
    kKvScale,      ///< the K and V int8 scales: 16 + 16 bytes per cell, per QSA layer
    kPooled,       ///< the pooled index rows: 128 bytes a cell, per QSA layer
    kGdn,          ///< the GDN recurrence state (fixed size)
    kConvHist,     ///< the GDN conv history (fixed size)
    kPleHist,      ///< the PLE history (fixed size)
    kIndexerTail,  ///< each QSA layer's indexer tail (fixed size)
    kMtpKv,        ///< the MTP drafter's K/V: the same as kv_q8/kv_scale/kPooled, one set per drafting conversation
};

/// The bytes one cell of one QSA layer holds, for the per-cell parts (window.cpp kv_cell_bytes's figures).
/// kKvQ8 = 512 + 512, kKvScale = 16 + 16, kPooled = 128 (the pooled row is idx_dim fp32 keys - 512 bytes - per
/// idx_block = 4 cells: qsa.metal's qsa_prep strides pooled[b * ID + tid] at ID = 128 floats, qsa.hpp's contract
/// "(max_cells/idx_block + 1, idx_dim) f32"; MU-6a's first figure here, 128 per four cells, misread the block-row
/// stride as a per-cell one - settled by the MSL stride + kv_cell_bytes + slot_alloc, all three 128 a cell).
/// 0 for the fixed parts.
inline uint64_t state_part_bytes_per_cell(StatePart part) {
    switch (part) {
        case StatePart::kKvQ8: return 512 + 512;
        case StatePart::kKvScale: return 16 + 16;
        case StatePart::kPooled: return 128;
        default: return 0;   // the fixed parts (gdn, conv_hist, ple_hist, indexer_tail) and mtp_kv (per set)
    }
}

/// The eight parts a step declares, in the design's order (section 2 rule 2).
inline const std::array<StatePart, 8>& state_parts() {
    static const std::array<StatePart, 8> parts = {
        StatePart::kKvQ8, StatePart::kKvScale, StatePart::kPooled, StatePart::kGdn,
        StatePart::kConvHist, StatePart::kPleHist, StatePart::kIndexerTail, StatePart::kMtpKv,
    };
    return parts;
}

// ---- the Step interface: the 28 functions as the design names them --------------------------------------------
//
// Grouped as the design's shared-call-site table groups them.  The signatures are the seam's (the
// strata::metal_engine functions'), so a call site reads the same whether it goes through the interface or (on
// the Metal build's own code) to the window.  `w` is the step's own handle (the Metal decode window; CudaStep's
// is its layer-graph context) - the interface hands it back from create and takes it in the rest, as the seam did.
class Step {
public:
    virtual ~Step() = default;

    /// Which backend this step runs (CudaStep: kCuda; MetalStep: kMetal).
    virtual StepKind kind() const = 0;

    // -- the decode window's lifecycle (verify.cpp: window_create/init/run/copy_logits/commit/init_slots/
    //    run_rows/commit_rows, and the window's destroy/logits-row pair) --
    virtual void* window_create() = 0;
    virtual void window_destroy(void* w) = 0;
    virtual bool window_init(void* w, const ModelGeometry& g, SessionState& ss, int max_t, int64_t max_cells,
                             int64_t* n_vocab, std::string& err) = 0;
    virtual bool window_init_slots(void* w, const std::vector<SessionState*>& ss, std::string& err) = 0;
    virtual bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out,
                            std::string& err) = 0;
    virtual bool window_commit(void* w, int n_keep, std::string& err) = 0;
    virtual bool window_copy_logits(void* w, int t, float* host) = 0;
    virtual const float* window_logits_row(void* w, int t) = 0;
    virtual bool window_run_rows(void* w, const int* slot, int S, const int32_t* tokens, const int64_t* pos,
                                 int32_t* out, std::string& err) = 0;
    virtual bool window_commit_rows(void* w, const int* keep, std::string& err) = 0;

    // -- the prompt read (prefill.cpp: window_ensure, prompt_chunk_planned, prompt_run) --
    virtual bool window_ensure(const ModelGeometry& g, SessionState& ss, int64_t max_cells, std::string& err) = 0;
    virtual int prompt_chunk_planned() = 0;
    virtual bool prompt_run(const SessionState* ss, const int64_t* tokens, int64_t n, int64_t pos0,
                            const float* const* embd_rows,
                            const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk,
                            std::string& err) = 0;

    // -- the MTP drafter (mtp.cpp: mtp_kv_register/load/prefill/draft) --
    virtual void mtp_kv_register(const QsaState* st, const SessionState* owner) = 0;
    virtual bool mtp_load(const std::string& rt_dir, int max_t, std::string& err) = 0;
    virtual bool mtp_prefill(const QsaState* kv, const int32_t* next_tokens, int64_t n, int64_t cell0,
                             std::string& err) = 0;
    virtual bool mtp_draft(const QsaState* kv, int T, const int32_t* tokens, int64_t p, int a, int max_steps,
                           int32_t* drafts, float* probs, float min_p, int* n_drafts, std::string& err) = 0;

    // -- the conversation checkpoints (conversation_state.cpp: window_checkpoint_check/save/restore/sizes) --
    virtual bool window_checkpoint_check(const ConversationCheckpoint& c, std::string& error) = 0;
    virtual bool window_checkpoint_save(ConversationCheckpoint& c, const SessionState* ss, std::string& error) = 0;
    virtual bool window_checkpoint_restore(const ConversationCheckpoint& c, const SessionState* ss,
                                           std::string& error) = 0;
    virtual bool window_checkpoint_sizes(std::array<uint64_t, 5>& sizes) = 0;

    // -- the K/V pools a snapshot reads (conversation_snapshot.cpp: window_kv_pools/reserve) --
    virtual bool window_kv_pools(const QsaState* st, std::array<void*, 5>& pools) = 0;
    virtual void window_kv_reserve(const QsaState* st, int64_t cells) = 0;

    // -- the session reset (session.cpp: window_reset) --
    virtual void window_reset(const SessionState* ss) = 0;

    // -- the host facts the driver reads (generate.cpp: set_model_shard, ple_auto_window_bytes, window_kv_room,
    //    stream_exit; the design's vram_parts/arena_keep are the arena/unified figures below) --
    virtual void set_model_shard(const char* shard1) = 0;
    virtual uint64_t ple_auto_window_bytes() = 0;
    virtual bool window_kv_room(int64_t want, int64_t* room, std::string& why) = 0;
    virtual void stream_exit() = 0;

    // -- the seam's memory hooks (generate.cpp's K/V give-way, the arena and the unified pool; the design's
    //    vram_parts/arena_keep evolved into these).  Same signatures as the seam's. --
    virtual bool window_kv_short(const SessionState* ss, int64_t want, std::string& why) = 0;
    virtual bool window_kv_holds(const SessionState* ss) = 0;
    virtual uint64_t window_kv_give(const SessionState* ss) = 0;
    virtual void window_kv_take(const SessionState* ss, int64_t cells) = 0;
    virtual uint64_t window_arena_give(uint64_t want) = 0;
    virtual uint64_t window_arena_grow(uint64_t room) = 0;
    virtual uint64_t window_unified_used() = 0;
    virtual uint64_t window_unified_free() = 0;
};

/// The process's one model step (saguaro_qfn/core/step.cpp): CudaStep on CUDA/HIP, MetalStep on Metal.  The seam call
/// sites reach it here; on CUDA/HIP the seam's #if arms are compiled out, so it is the Metal build that calls it.
Step& model_step();

/// Make a step of `kind` (a seeded factory for MU-6's routing unit; model_step() constructs its own static
/// directly today, so make_step has no caller yet; the caller owns it).
Step* make_step(StepKind kind);

}  // namespace strata::core