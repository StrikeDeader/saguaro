// engines/qfn/src/core/step_cuda.cpp - MU-6a: CudaStep's method bodies (saguaro_qfn/core/step_cuda.hpp);
// MU-6 part 1 (PLAN-p4-qfn-model-1): the BIND's forwarding.
//
// Every method here is a SEAT unless the bind maps it: the CUDA/HIP path it stands for is the shared host's own
// layer-graph code (the Verifier, the Prefill, the MTP drafter, the conversation_snapshot / session free
// functions), reached inline where the seam's #if defined(SAGUARO_GPU_METAL) arms are compiled out.  On a
// CUDA/HIP build those arms are not compiled, so no seam call site reaches CudaStep today; the methods the bind
// maps forward to the bound host entry point (the decode window's lifecycle -> Verifier, the conversation
// checkpoints -> conversation_snapshot.hpp's free functions), and the rest keep MU-6a's seat report, each naming
// at its body why the seam's signature cannot carry the host entry point's arguments yet - routing those is
// MU-6's routing unit (part 2), which deletes the seam's #if sites and has the shared code call the Model.
//
// The seats stay safe to call: none touches a device, and the ones that can report a failure set `err` and
// return false rather than fake a success.  The forwarded methods refuse with the same kSeat report while
// unbound, so the bind changes nothing until a caller binds one - and on a CUDA/HIP build today no call site
// reaches CudaStep at all (the seam's #if arms are compiled out), which is exactly why the bind lands ahead of
// its routing.
//
// This translation unit includes the defining headers of what it forwards to (verify.hpp's Verifier /
// VerifyHits / PoolMultiFn, weights.hpp's WeightTable, conversation_snapshot.hpp's checkpoint free functions);
// they are strata_engine's own (the file is listed beside them there), so the adds are same-library - the
// CUDA/HIP targets' link line is unchanged.
#include "saguaro_qfn/core/step_cuda.hpp"

#include "saguaro_qfn/core/conversation_snapshot.hpp"
#include "saguaro_qfn/core/verify.hpp"
#include "saguaro_qfn/core/weights.hpp"

namespace strata::core {
namespace {
// The seat's report: a method that stands in for host code names itself so a mis-routed call is diagnosable.
constexpr const char* kSeat = "CudaStep: seat - the CUDA/HIP path is the host's layer-graph code (MU-6 routes it through here)";
}  // namespace

// -- the decode window's lifecycle --
void* CudaStep::window_create() { return window_; }
void CudaStep::window_destroy(void* /*w*/) {}
bool CudaStep::window_init(void* /*w*/, const ModelGeometry& g, SessionState& ss, int max_t, int64_t /*max_cells*/,
                           int64_t* n_vocab, std::string& err) {
    // (max_cells: the Verifier reads the cells off the session's own primary state - verify.cpp's own init call
    // passes ss.qsa_states[ss.qsa_primary()].max_cells the same way)
    if (bind_.ver == nullptr || bind_.wt == nullptr) {
        err = kSeat;
        return false;
    }
    const VerifyHits hits = bind_.hits != nullptr ? *bind_.hits : VerifyHits{};
    if (!bind_.ver->init(*bind_.wt, g, ss, hits, bind_.head, max_t, err)) return false;
    if (n_vocab != nullptr) *n_vocab = bind_.ver->vocab();
    return true;
}
bool CudaStep::window_init_slots(void* /*w*/, const std::vector<SessionState*>& /*ss*/, std::string& err) {
    // SEAT: the batch windows' slot init is the host's own (generate.cpp's slot binding, session_slot_*), not a
    // Verifier method - the seam's signature (the window's + the sessions') carries no slot-binding verdict.
    // MU-6's routing unit (part 2) routes it.
    err = kSeat;
    return false;
}
bool CudaStep::window_run(void* /*w*/, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out,
                          std::string& err) {
    if (bind_.ver == nullptr) {
        err = kSeat;
        return false;
    }
    // the seam's `head` is the window's head sampling on/off (verify.cpp passes its own head_sampling_); the
    // Verifier holds it as a settable flag, so the call sets it (idempotent when already so) and runs.
    bind_.ver->set_head_sampling(head);
    return bind_.ver->run(T, tokens, pos0, bind_.pool, bind_.pool_user, out, err);
}
bool CudaStep::window_commit(void* /*w*/, int /*n_keep*/, std::string& err) {
    // SEAT: the window's commit (the Metal window's n_keep fold) has no Verifier counterpart - the CUDA path's
    // windows commit through their own graph tails (verify.cpp's commit paths, compiled inline on CUDA).
    err = kSeat;
    return false;
}
bool CudaStep::window_copy_logits(void* /*w*/, int t, float* host) {
    return bind_.ver != nullptr && bind_.ver->copy_logits(t, host);
}
const float* CudaStep::window_logits_row(void* /*w*/, int /*t*/) {
    // SEAT (null): the CUDA path's logits live on the device until copied (window_copy_logits above); there is
    // no device-resident row view the seam's callers could read in place.  The routing unit (part 2) gives the
    // shared code the copy, as verify.cpp's CUDA arms do.
    return nullptr;
}
bool CudaStep::window_run_rows(void* /*w*/, const int* /*slot*/, int /*S*/, const int32_t* /*tokens*/,
                               const int64_t* /*pos*/, int32_t* /*out*/, std::string& err) {
    // SEAT: the batch windows (one row per slot) are the host's own graph set (verify.cpp's batch paths), not a
    // Verifier method - the seam's signature carries the slots and positions the host's batch binding owns.
    err = kSeat;
    return false;
}
bool CudaStep::window_commit_rows(void* /*w*/, const int* /*keep*/, std::string& err) {
    err = kSeat;   // as window_commit: the batch windows' commit is the host's own
    return false;
}

// -- the prompt read --
bool CudaStep::window_ensure(const ModelGeometry& /*g*/, SessionState& /*ss*/, int64_t /*max_cells*/,
                             std::string& err) {
    // SEAT: the prompt path's ensure is the host's Prefill (src/prefill/prefill.cpp), whose init takes the pool
    // and the staged rows the seam's signature does not carry.  MU-6's routing unit (part 2) binds it.
    err = kSeat;
    return false;
}
int CudaStep::prompt_chunk_planned() { return 0; }
bool CudaStep::prompt_run(const SessionState* /*ss*/, const int64_t* /*tokens*/, int64_t /*n*/, int64_t /*pos0*/,
                          const float* const* /*embd_rows*/,
                          const std::function<bool(const float*, int64_t, int64_t, std::string&)>& /*on_chunk*/,
                          std::string& err) {
    err = kSeat;   // as window_ensure: the host's Prefill::run, not a Verifier method
    return false;
}

// -- the MTP drafter --
void CudaStep::mtp_kv_register(const QsaState* /*st*/, const SessionState* /*owner*/) {
    // SEAT: the drafter's K/V register is the host's MtpDrafter (mtp.cpp), which the seam's (state, owner) pair
    // does not identify (the drafter instance, its ring window).  MU-6's routing unit (part 2) binds it.
}
bool CudaStep::mtp_load(const std::string& /*rt_dir*/, int /*max_t*/, std::string& err) {
    // SEAT: MtpDrafter::load takes the geometry and the session beside the drafter's dir and window (mtp.hpp),
    // which the seam's (dir, max_t) pair does not carry.
    err = kSeat;
    return false;
}
bool CudaStep::mtp_prefill(const QsaState* /*kv*/, const int32_t* /*next_tokens*/, int64_t /*n*/, int64_t /*cell0*/,
                           std::string& err) {
    // SEAT: MtpDrafter::prefill takes the residual rows (R_rows) beside the tokens (mtp.hpp); the seam's
    // (QsaState*, tokens) pair is the window's shape, not the drafter's.
    err = kSeat;
    return false;
}
bool CudaStep::mtp_draft(const QsaState* /*kv*/, int /*T*/, const int32_t* /*tokens*/, int64_t /*p*/, int /*a*/,
                         int /*max_steps*/, int32_t* /*drafts*/, float* /*probs*/, float /*min_p*/,
                         int* /*n_drafts*/, std::string& err) {
    err = kSeat;   // as mtp_prefill: MtpDrafter::draft/draft_launch's shape differs from the seam's
    return false;
}

// -- the conversation checkpoints --
bool CudaStep::window_checkpoint_check(const ConversationCheckpoint& /*c*/, std::string& error) {
    // SEAT: conversation_checkpoint_validate takes the session beside the checkpoint (conversation_snapshot.hpp);
    // the seam's check has no session - the routing unit (part 2) carries it.
    error = kSeat;
    return false;
}
bool CudaStep::window_checkpoint_save(ConversationCheckpoint& c, const SessionState* ss, std::string& error) {
    if (bind_.g == nullptr || ss == nullptr) {
        error = kSeat;
        return false;
    }
    return conversation_checkpoint_save(c, *ss, *bind_.g, error);
}
bool CudaStep::window_checkpoint_restore(const ConversationCheckpoint& c, const SessionState* ss,
                                         std::string& error) {
    if (bind_.g == nullptr || ss == nullptr) {
        error = kSeat;
        return false;
    }
    // The seam's signature hands a const SessionState* (the Metal window's restore reads none of it); the free
    // function restores INTO the session, which the callers (conversation_state.cpp) always pass mutable - the
    // const is the seam's, not the pointee's.  The routing unit (part 2) widens the seam's signature.
    return conversation_checkpoint_restore(c, const_cast<SessionState&>(*ss), *bind_.g, error);
}
bool CudaStep::window_checkpoint_sizes(std::array<uint64_t, 5>& /*sizes*/) {
    // SEAT: the five sizes are one state's K/V part sizes at an extent (conversation_kv_part_sizes per
    // QsaState); the seam's single array is the window's whole-checkpoint shape.  The routing unit (part 2).
    return false;
}

// -- the K/V pools / session reset / host facts --
bool CudaStep::window_kv_pools(const QsaState* /*st*/, std::array<void*, 5>& /*pools*/) { return false; }
void CudaStep::window_kv_reserve(const QsaState* /*st*/, int64_t /*cells*/) {}
void CudaStep::window_reset(const SessionState* /*ss*/) {
    // SEAT (a no-op, as MU-6a's): on CUDA/HIP the session's reset IS session_zero (session.cpp), which on this
    // build runs inline and does not reach the step - the seam's window_reset call site is a Metal arm.  The
    // routing unit (part 2) has the shared code call session_zero directly.
}
void CudaStep::set_model_shard(const char* /*shard1*/) {}
uint64_t CudaStep::ple_auto_window_bytes() { return 0; }
bool CudaStep::window_kv_room(int64_t /*want*/, int64_t* /*room*/, std::string& why) {
    // SEAT: the host facts (the shard, the PLE window, the K/V room, the arena and the unified pool, the give-
    // way) are generate.cpp's main()-level state (its globals and the budget code), not reachable from a
    // library seat - the routing unit (part 2) moves the host path's facts onto the Model (ARCH 3's
    // give_way/take_back are the Model's shape for the budget).
    why = kSeat;
    return false;
}
void CudaStep::stream_exit() {}
bool CudaStep::window_kv_short(const SessionState* /*ss*/, int64_t /*want*/, std::string& why) {
    why = kSeat;   // as window_kv_room: the host's give-way state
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