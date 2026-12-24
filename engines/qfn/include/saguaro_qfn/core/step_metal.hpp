// engines/qfn/include/saguaro_qfn/core/step_metal.hpp - MU-6a: MetalStep, the Metal seat of the Step interface
// (saguaro_qfn/core/step.hpp).  MetalStep wires the Step interface to the Metal decode window's existing hooks - the
// strata::metal_engine functions in engines/qfn/metal/src/engine/window.cpp - so the shared host reaches the Metal
// backend through the one interface (ref/DESIGN-metal-unify.md section 2 rule 1; DECISIONS Q8: one Metal runtime).
//
// NOT BUILT HERE (Linux): the whole declaration is under #if defined(SAGUARO_GPU_METAL), so on a CUDA/HIP build
// this header is empty and step_metal.cpp compiles to nothing.  The Mac agent builds and tests MetalStep as
// mu-6b; every edit here is listed unbuilt in REPORT-mu-6a-step-seam.md.
//
// Each method forwards to the metal_engine function the seam called before MU-6a (the signatures are the seam's,
// so a call site reads the same through the interface as it did through strata::metal_engine::* directly).  The
// decode window's handle `w` is the window the seam passed: window_create makes it, the rest take it back.
#pragma once

#if defined(SAGUARO_GPU_METAL)

#include "saguaro_qfn/core/step.hpp"

namespace strata::core {

class MetalStep : public Step {
public:
    MetalStep() = default;
    ~MetalStep() override = default;
    MetalStep(const MetalStep&) = delete;
    MetalStep& operator=(const MetalStep&) = delete;

    StepKind kind() const override { return StepKind::kMetal; }

    // -- the decode window's lifecycle (metal/src/engine/window.cpp) --
    void* window_create() override;
    void window_destroy(void* w) override;
    bool window_init(void* w, const ModelGeometry& g, SessionState& ss, int max_t, int64_t max_cells,
                     int64_t* n_vocab, std::string& err) override;
    bool window_init_slots(void* w, const std::vector<SessionState*>& ss, std::string& err) override;
    bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out,
                    std::string& err) override;
    bool window_commit(void* w, int n_keep, std::string& err) override;
    bool window_copy_logits(void* w, int t, float* host) override;
    const float* window_logits_row(void* w, int t) override;
    bool window_run_rows(void* w, const int* slot, int S, const int32_t* tokens, const int64_t* pos, int32_t* out,
                         std::string& err) override;
    bool window_commit_rows(void* w, const int* keep, std::string& err) override;

    // -- the prompt read --
    bool window_ensure(const ModelGeometry& g, SessionState& ss, int64_t max_cells, std::string& err) override;
    int prompt_chunk_planned() override;
    bool prompt_run(const SessionState* ss, const int64_t* tokens, int64_t n, int64_t pos0,
                    const float* const* embd_rows,
                    const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk,
                    std::string& err) override;

    // -- the MTP drafter --
    void mtp_kv_register(const QsaState* st, const SessionState* owner) override;
    bool mtp_load(const std::string& rt_dir, int max_t, std::string& err) override;
    bool mtp_prefill(const QsaState* kv, const int32_t* next_tokens, int64_t n, int64_t cell0,
                     std::string& err) override;
    bool mtp_draft(const QsaState* kv, int T, const int32_t* tokens, int64_t p, int a, int max_steps,
                   int32_t* drafts, float* probs, float min_p, int* n_drafts, std::string& err) override;

    // -- the conversation checkpoints --
    bool window_checkpoint_check(const ConversationCheckpoint& c, std::string& error) override;
    bool window_checkpoint_save(ConversationCheckpoint& c, const SessionState* ss, std::string& error) override;
    bool window_checkpoint_restore(const ConversationCheckpoint& c, const SessionState* ss,
                                   std::string& error) override;
    bool window_checkpoint_sizes(std::array<uint64_t, 5>& sizes) override;

    // -- the K/V pools / session reset / host facts --
    bool window_kv_pools(const QsaState* st, std::array<void*, 5>& pools) override;
    void window_kv_reserve(const QsaState* st, int64_t cells) override;
    void window_reset(const SessionState* ss) override;
    void set_model_shard(const char* shard1) override;
    uint64_t ple_auto_window_bytes() override;
    bool window_kv_room(int64_t want, int64_t* room, std::string& why) override;
    void stream_exit() override;
    bool window_kv_short(const SessionState* ss, int64_t want, std::string& why) override;
    bool window_kv_holds(const SessionState* ss) override;
    uint64_t window_kv_give(const SessionState* ss) override;
    void window_kv_take(const SessionState* ss, int64_t cells) override;
    uint64_t window_arena_give(uint64_t want) override;
    uint64_t window_arena_grow(uint64_t room) override;
    uint64_t window_unified_used() override;
    uint64_t window_unified_free() override;
};

}  // namespace strata::core

#endif  // SAGUARO_GPU_METAL