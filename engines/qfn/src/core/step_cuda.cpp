// engines/qfn/src/core/step_cuda.cpp - MU-6a: CudaStep's method bodies (saguaro_qfn/core/step_cuda.hpp).
//
// Every method here is a SEAT: the CUDA/HIP path it stands for is the shared host's own layer-graph code (the
// Verifier, the Prefill, the MTP drafter, the conversation_snapshot / session free functions), reached inline
// where the seam's #if defined(SAGUARO_GPU_METAL) arms are compiled out.  On a CUDA/HIP build those arms are not
// compiled, so no seam call site reaches CudaStep today; routing the host code through the interface - binding a
// Verifier and a ModelGeometry to CudaStep and forwarding each method to the host entry point - is the rest of
// MU-6 (see REPORT-mu-6a-step-seam.md).
//
// The seats are safe to call: none touches a device, and the ones that can report a failure set `err` and return
// false rather than fake a success.  This translation unit deliberately includes nothing but its own header and
// step.hpp, so it adds no build dependency to the CUDA/HIP targets.
#include "saguaro_qfn/core/step_cuda.hpp"

namespace strata::core {
namespace {
// The seat's report: a method that stands in for host code names itself so a mis-routed call is diagnosable.
constexpr const char* kSeat = "CudaStep: seat - the CUDA/HIP path is the host's layer-graph code (MU-6 routes it through here)";
}  // namespace

// -- the decode window's lifecycle --
void* CudaStep::window_create() { return window_; }
void CudaStep::window_destroy(void* /*w*/) {}
bool CudaStep::window_init(void* /*w*/, const ModelGeometry& /*g*/, SessionState& /*ss*/, int /*max_t*/,
                           int64_t /*max_cells*/, int64_t* /*n_vocab*/, std::string& err) {
    err = kSeat;
    return false;
}
bool CudaStep::window_init_slots(void* /*w*/, const std::vector<SessionState*>& /*ss*/, std::string& err) {
    err = kSeat;
    return false;
}
bool CudaStep::window_run(void* /*w*/, int /*T*/, const int32_t* /*tokens*/, int64_t /*pos0*/, bool /*head*/,
                          int32_t* /*out*/, std::string& err) {
    err = kSeat;
    return false;
}
bool CudaStep::window_commit(void* /*w*/, int /*n_keep*/, std::string& err) {
    err = kSeat;
    return false;
}
bool CudaStep::window_copy_logits(void* /*w*/, int /*t*/, float* /*host*/) { return false; }
const float* CudaStep::window_logits_row(void* /*w*/, int /*t*/) { return nullptr; }
bool CudaStep::window_run_rows(void* /*w*/, const int* /*slot*/, int /*S*/, const int32_t* /*tokens*/,
                               const int64_t* /*pos*/, int32_t* /*out*/, std::string& err) {
    err = kSeat;
    return false;
}
bool CudaStep::window_commit_rows(void* /*w*/, const int* /*keep*/, std::string& err) {
    err = kSeat;
    return false;
}

// -- the prompt read --
bool CudaStep::window_ensure(const ModelGeometry& /*g*/, SessionState& /*ss*/, int64_t /*max_cells*/,
                             std::string& err) {
    err = kSeat;
    return false;
}
int CudaStep::prompt_chunk_planned() { return 0; }
bool CudaStep::prompt_run(const SessionState* /*ss*/, const int64_t* /*tokens*/, int64_t /*n*/, int64_t /*pos0*/,
                          const float* const* /*embd_rows*/,
                          const std::function<bool(const float*, int64_t, int64_t, std::string&)>& /*on_chunk*/,
                          std::string& err) {
    err = kSeat;
    return false;
}

// -- the MTP drafter --
void CudaStep::mtp_kv_register(const QsaState* /*st*/, const SessionState* /*owner*/) {}
bool CudaStep::mtp_load(const std::string& /*rt_dir*/, int /*max_t*/, std::string& err) {
    err = kSeat;
    return false;
}
bool CudaStep::mtp_prefill(const QsaState* /*kv*/, const int32_t* /*next_tokens*/, int64_t /*n*/, int64_t /*cell0*/,
                           std::string& err) {
    err = kSeat;
    return false;
}
bool CudaStep::mtp_draft(const QsaState* /*kv*/, int /*T*/, const int32_t* /*tokens*/, int64_t /*p*/, int /*a*/,
                         int /*max_steps*/, int32_t* /*drafts*/, float* /*probs*/, float /*min_p*/,
                         int* /*n_drafts*/, std::string& err) {
    err = kSeat;
    return false;
}

// -- the conversation checkpoints --
bool CudaStep::window_checkpoint_check(const ConversationCheckpoint& /*c*/, std::string& error) {
    error = kSeat;
    return false;
}
bool CudaStep::window_checkpoint_save(ConversationCheckpoint& /*c*/, const SessionState* /*ss*/, std::string& error) {
    error = kSeat;
    return false;
}
bool CudaStep::window_checkpoint_restore(const ConversationCheckpoint& /*c*/, const SessionState* /*ss*/,
                                         std::string& error) {
    error = kSeat;
    return false;
}
bool CudaStep::window_checkpoint_sizes(std::array<uint64_t, 5>& /*sizes*/) { return false; }

// -- the K/V pools / session reset / host facts --
bool CudaStep::window_kv_pools(const QsaState* /*st*/, std::array<void*, 5>& /*pools*/) { return false; }
void CudaStep::window_kv_reserve(const QsaState* /*st*/, int64_t /*cells*/) {}
void CudaStep::window_reset(const SessionState* /*ss*/) {}
void CudaStep::set_model_shard(const char* /*shard1*/) {}
uint64_t CudaStep::ple_auto_window_bytes() { return 0; }
bool CudaStep::window_kv_room(int64_t /*want*/, int64_t* /*room*/, std::string& why) {
    why = kSeat;
    return false;
}
void CudaStep::stream_exit() {}
bool CudaStep::window_kv_short(const SessionState* /*ss*/, int64_t /*want*/, std::string& why) {
    why = kSeat;
    return false;
}
bool CudaStep::window_kv_holds(const SessionState* /*ss*/) { return false; }
uint64_t CudaStep::window_kv_give(const SessionState* /*ss*/) { return 0; }
void CudaStep::window_kv_take(const SessionState* /*ss*/, int64_t /*cells*/) {}
uint64_t CudaStep::window_arena_give(uint64_t /*want*/) { return 0; }
uint64_t CudaStep::window_arena_grow(uint64_t /*room*/) { return 0; }
uint64_t CudaStep::window_unified_used() { return 0; }
uint64_t CudaStep::window_unified_free() { return 0; }

}  // namespace strata::core