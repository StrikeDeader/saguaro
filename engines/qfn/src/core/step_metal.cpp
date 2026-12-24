// engines/qfn/src/core/step_metal.cpp - MU-6a: MetalStep's method bodies (saguaro_qfn/core/step_metal.hpp).
//
// NOT BUILT HERE (Linux): the whole file is under #if defined(SAGUARO_GPU_METAL), so on a CUDA/HIP build it
// compiles to nothing.  The Mac agent builds and tests it as mu-6b; this file is listed unbuilt in
// REPORT-mu-6a-step-seam.md.
//
// Each method forwards to the strata::metal_engine function the seam called before MU-6a (window.cpp).  The
// declarations below repeat the seam's (the ones verify.cpp / prefill.cpp / mtp.cpp / session.cpp /
// conversation_state.cpp / conversation_snapshot.cpp / generate.cpp already declare under the same guard); they
// match window.cpp's definitions, so the Metal build links them exactly as it linked the direct calls.
#include "saguaro_qfn/core/step_metal.hpp"

#if defined(SAGUARO_GPU_METAL)

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// The session-state types the seam signatures speak (defined in saguaro_qfn/core/session.hpp, layer.hpp, geometry.hpp,
// conversation_cache.hpp on the Metal build; forward-declared by saguaro_qfn/core/step.hpp).
namespace strata::core {
struct ModelGeometry;
struct SessionState;
struct QsaState;
struct ConversationCheckpoint;
}  // namespace strata::core

// The Metal decode window's hooks (metal/src/engine/window.cpp): the seam's 28 functions, as they were declared
// at each call site before MU-6a.  MetalStep forwards to these.
namespace strata::metal_engine {
// the decode window's lifecycle (verify.cpp's block)
void window_destroy(void* w);
void* window_create();
bool window_init(void* w, const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int max_t,
                 int64_t max_cells, int64_t* n_vocab, std::string& err);
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
bool window_commit(void* w, int n_keep, std::string& err);
bool window_copy_logits(void* w, int t, float* host);
bool window_init_slots(void* w, const std::vector<strata::core::SessionState*>& ss, std::string& err);
bool window_run_rows(void* w, const int* slot, int S, const int32_t* tokens, const int64_t* pos, int32_t* out,
                     std::string& err);
bool window_commit_rows(void* w, const int* keep, std::string& err);
const float* window_logits_row(void* w, int t);
// the prompt read (prefill.cpp's block)
bool window_ensure(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int64_t max_cells,
                   std::string& err);
int prompt_chunk_planned();
bool prompt_run(const strata::core::SessionState* ss, const int64_t* tokens, int64_t n, int64_t pos0,
                const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk,
                std::string& err);
// the MTP drafter (mtp.cpp's block)
bool mtp_load(const std::string& rt_dir, int max_t, std::string& err);
void mtp_kv_register(const strata::core::QsaState* st, const strata::core::SessionState* owner);
bool mtp_prefill(const strata::core::QsaState* kv, const int32_t* next_tokens, int64_t n, int64_t cell0,
                 std::string& err);
bool mtp_draft(const strata::core::QsaState* kv, int T, const int32_t* tokens, int64_t p, int a, int max_steps,
               int32_t* drafts, float* probs, float min_p, int* n_drafts, std::string& err);
// the conversation checkpoints (conversation_state.cpp's blocks)
bool window_checkpoint_check(const strata::core::ConversationCheckpoint& c, std::string& error);
bool window_checkpoint_sizes(std::array<uint64_t, 5>& sizes);
bool window_checkpoint_save(strata::core::ConversationCheckpoint& c, const strata::core::SessionState* ss,
                            std::string& error);
bool window_checkpoint_restore(const strata::core::ConversationCheckpoint& c,
                               const strata::core::SessionState* ss, std::string& error);
// the K/V pools a snapshot reads (conversation_snapshot.cpp's block)
bool window_kv_pools(const strata::core::QsaState* st, std::array<void*, 5>& pools);
void window_kv_reserve(const strata::core::QsaState* st, int64_t cells);
// the session reset (session.cpp's block)
void window_reset(const strata::core::SessionState* ss);
// the host facts and the memory hooks (generate.cpp's blocks)
bool window_kv_room(int64_t want, int64_t* room, std::string& why);
uint64_t window_arena_give(uint64_t want);
uint64_t window_arena_grow(uint64_t room);
uint64_t window_unified_used();
uint64_t window_unified_free();
bool window_kv_short(const strata::core::SessionState* ss, int64_t want, std::string& why);
bool window_kv_holds(const strata::core::SessionState* ss);
uint64_t window_kv_give(const strata::core::SessionState* ss);
void window_kv_take(const strata::core::SessionState* ss, int64_t cells);
void set_model_shard(const char* shard1);
void stream_exit();
uint64_t ple_auto_window_bytes();
}  // namespace strata::metal_engine

namespace strata::core {

// -- the decode window's lifecycle --
void* MetalStep::window_create() { return strata::metal_engine::window_create(); }
void MetalStep::window_destroy(void* w) { strata::metal_engine::window_destroy(w); }
bool MetalStep::window_init(void* w, const ModelGeometry& g, SessionState& ss, int max_t, int64_t max_cells,
                            int64_t* n_vocab, std::string& err) {
    return strata::metal_engine::window_init(w, g, ss, max_t, max_cells, n_vocab, err);
}
bool MetalStep::window_init_slots(void* w, const std::vector<SessionState*>& ss, std::string& err) {
    return strata::metal_engine::window_init_slots(w, ss, err);
}
bool MetalStep::window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out,
                           std::string& err) {
    return strata::metal_engine::window_run(w, T, tokens, pos0, head, out, err);
}
bool MetalStep::window_commit(void* w, int n_keep, std::string& err) {
    return strata::metal_engine::window_commit(w, n_keep, err);
}
bool MetalStep::window_copy_logits(void* w, int t, float* host) {
    return strata::metal_engine::window_copy_logits(w, t, host);
}
const float* MetalStep::window_logits_row(void* w, int t) { return strata::metal_engine::window_logits_row(w, t); }
bool MetalStep::window_run_rows(void* w, const int* slot, int S, const int32_t* tokens, const int64_t* pos,
                                int32_t* out, std::string& err) {
    return strata::metal_engine::window_run_rows(w, slot, S, tokens, pos, out, err);
}
bool MetalStep::window_commit_rows(void* w, const int* keep, std::string& err) {
    return strata::metal_engine::window_commit_rows(w, keep, err);
}

// -- the prompt read --
bool MetalStep::window_ensure(const ModelGeometry& g, SessionState& ss, int64_t max_cells, std::string& err) {
    return strata::metal_engine::window_ensure(g, ss, max_cells, err);
}
int MetalStep::prompt_chunk_planned() { return strata::metal_engine::prompt_chunk_planned(); }
bool MetalStep::prompt_run(const SessionState* ss, const int64_t* tokens, int64_t n, int64_t pos0,
                           const float* const* embd_rows,
                           const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk,
                           std::string& err) {
    return strata::metal_engine::prompt_run(ss, tokens, n, pos0, embd_rows, on_chunk, err);
}

// -- the MTP drafter --
void MetalStep::mtp_kv_register(const QsaState* st, const SessionState* owner) {
    strata::metal_engine::mtp_kv_register(st, owner);
}
bool MetalStep::mtp_load(const std::string& rt_dir, int max_t, std::string& err) {
    return strata::metal_engine::mtp_load(rt_dir, max_t, err);
}
bool MetalStep::mtp_prefill(const QsaState* kv, const int32_t* next_tokens, int64_t n, int64_t cell0,
                            std::string& err) {
    return strata::metal_engine::mtp_prefill(kv, next_tokens, n, cell0, err);
}
bool MetalStep::mtp_draft(const QsaState* kv, int T, const int32_t* tokens, int64_t p, int a, int max_steps,
                          int32_t* drafts, float* probs, float min_p, int* n_drafts, std::string& err) {
    return strata::metal_engine::mtp_draft(kv, T, tokens, p, a, max_steps, drafts, probs, min_p, n_drafts, err);
}

// -- the conversation checkpoints --
bool MetalStep::window_checkpoint_check(const ConversationCheckpoint& c, std::string& error) {
    return strata::metal_engine::window_checkpoint_check(c, error);
}
bool MetalStep::window_checkpoint_save(ConversationCheckpoint& c, const SessionState* ss, std::string& error) {
    return strata::metal_engine::window_checkpoint_save(c, ss, error);
}
bool MetalStep::window_checkpoint_restore(const ConversationCheckpoint& c, const SessionState* ss,
                                          std::string& error) {
    return strata::metal_engine::window_checkpoint_restore(c, ss, error);
}
bool MetalStep::window_checkpoint_sizes(std::array<uint64_t, 5>& sizes) {
    return strata::metal_engine::window_checkpoint_sizes(sizes);
}

// -- the K/V pools / session reset / host facts --
bool MetalStep::window_kv_pools(const QsaState* st, std::array<void*, 5>& pools) {
    return strata::metal_engine::window_kv_pools(st, pools);
}
void MetalStep::window_kv_reserve(const QsaState* st, int64_t cells) { strata::metal_engine::window_kv_reserve(st, cells); }
void MetalStep::window_reset(const SessionState* ss) { strata::metal_engine::window_reset(ss); }
void MetalStep::set_model_shard(const char* shard1) { strata::metal_engine::set_model_shard(shard1); }
uint64_t MetalStep::ple_auto_window_bytes() { return strata::metal_engine::ple_auto_window_bytes(); }
bool MetalStep::window_kv_room(int64_t want, int64_t* room, std::string& why) {
    return strata::metal_engine::window_kv_room(want, room, why);
}
void MetalStep::stream_exit() { strata::metal_engine::stream_exit(); }
bool MetalStep::window_kv_short(const SessionState* ss, int64_t want, std::string& why) {
    return strata::metal_engine::window_kv_short(ss, want, why);
}
bool MetalStep::window_kv_holds(const SessionState* ss) { return strata::metal_engine::window_kv_holds(ss); }
uint64_t MetalStep::window_kv_give(const SessionState* ss) { return strata::metal_engine::window_kv_give(ss); }
void MetalStep::window_kv_take(const SessionState* ss, int64_t cells) { strata::metal_engine::window_kv_take(ss, cells); }
uint64_t MetalStep::window_arena_give(uint64_t want) { return strata::metal_engine::window_arena_give(want); }
uint64_t MetalStep::window_arena_grow(uint64_t room) { return strata::metal_engine::window_arena_grow(room); }
uint64_t MetalStep::window_unified_used() { return strata::metal_engine::window_unified_used(); }
uint64_t MetalStep::window_unified_free() { return strata::metal_engine::window_unified_free(); }

}  // namespace strata::core

#endif  // SAGUARO_GPU_METAL