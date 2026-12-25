// engines/qfn/include/saguaro_qfn/core/step_cuda.hpp - MU-6a: CudaStep, the CUDA/HIP seat of the Step interface
// (saguaro_qfn/core/step.hpp).  CUDA and HIP are one step here - the same layer graphs, the same kernels - so they
// share CudaStep (ref/DECISIONS-ken-metal-unify.md Q1; the MU-6 row of ref/DESIGN-metal-unify.md).
//
// WHAT THE CUDA/HIP PATH IS TODAY: the shared host's own layer-graph code - the Verifier (src/core/verify.cpp),
// the Prefill (src/prefill/prefill.cpp), the MTP drafter (src/core/mtp.cpp) and the conversation_snapshot /
// session free functions - reached inline where the seam's #if defined(SAGUARO_GPU_METAL) arms are compiled out.
// That code does not take the seam's `void* w` window handle (there is no Metal window on CUDA/HIP), and several
// of its entry points need arguments the seam's signatures do not carry (a WeightTable / VerifyHits for the
// decode window's init, a PoolMultiFn for run, a ModelGeometry for the checkpoint free functions, a non-const
// SessionState for the restore).  So CudaStep cannot be a one-line forwarder to them; routing the host code
// through the interface - binding a Verifier and a ModelGeometry here and forwarding each method - is the rest
// of MU-6.
//
// WHAT CudaStep IS HERE: the CUDA/HIP implementation of the Step interface - the seat model_step() returns on a
// CUDA/HIP build.  It carries the decode window's handle the way the seam did (window_create hands one back, the
// rest take it) and is safe to construct and to call: nothing it does touches a device.  On a CUDA/HIP build the
// seam's call sites are compiled out, so today no call site reaches CudaStep - it is the interface the CUDA/HIP
// path is routed through as MU-6 lands, and its methods are the contract each host entry point will satisfy.
//
// MU-6 part 1 (PLAN-p4-qfn-model-1): the BIND.  bind() hands the seat the host's handles - the Verifier, the
// WeightTable and VerifyHits its init takes, the ModelGeometry, the head, the CPU expert pool the window's layers
// are served from - and the methods that map onto a host entry point then forward to it: the decode window's
// lifecycle (window_init/window_run/window_copy_logits -> Verifier::init/run/copy_logits) and the conversation
// checkpoints (window_checkpoint_save/restore -> conversation_snapshot.hpp's conversation_checkpoint_save/
// restore).  The rest stay seats, each naming at its body why the seam's signature cannot carry the host entry
// point's arguments yet (the batch windows' commit/rows, the prompt read's Prefill, the MTP drafter's register/
// load/prefill/draft, the K/V pools, the host facts) - routing those is MU-6's routing unit (part 2), which
// deletes the seam's #if sites and has the shared code call the Model.  Unbound, every method keeps MU-6a's seat
// behaviour (the kSeat report, false/null), so the bind changes nothing until a caller binds one - and on a
// CUDA/HIP build today no call site reaches CudaStep at all (the seam's #if arms are compiled out), which is
// exactly why the bind lands ahead of its routing.
#pragma once

#include "saguaro_qfn/core/step.hpp"

namespace strata::core {

// The host's handles the seat forwards to (all owned by the host, never by the step; all may be null - an
// unbound method keeps the seat's report).  Forward-declared so this header stays dependency-free (the .cpp
// includes the defining headers): Verifier / VerifyHits / PoolMultiFn from saguaro_qfn/core/verify.hpp, WeightTable
// from saguaro_qfn/core/weights.hpp, NativeHead from verify.hpp's own forward declaration.
class Verifier;
class WeightTable;
class NativeHead;
struct VerifyHits;
// verify.hpp's PoolMultiFn, spelled out so the header needs no include (the .cpp's call binds it to the real
// alias - the same type or a compile error, never a silent mismatch).
using CudaStepPoolFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out, int64_t layer);

class CudaStep : public Step {
public:
    CudaStep() = default;
    ~CudaStep() override = default;
    CudaStep(const CudaStep&) = delete;
    CudaStep& operator=(const CudaStep&) = delete;

    StepKind kind() const override { return StepKind::kCuda; }

    // MU-6 part 1: the bind (see the header's note).  The step borrows the handles; the caller keeps them alive
    // across every call the step serves.  bind() may be called again (a re-bind replaces; nothing caches across
    // the swap - each method reads bind_ at its top).
    struct Bind {
        Verifier* ver = nullptr;            ///< the decode window (verify.cpp's Verifier)
        const WeightTable* wt = nullptr;    ///< the weights Verifier::init takes
        const ModelGeometry* g = nullptr;   ///< the geometry the checkpoint free functions take
        const VerifyHits* hits = nullptr;   ///< the expert hits Verifier::init takes (null: the default's)
        const NativeHead* head = nullptr;   ///< the head (null: the canonical head runs per token)
        CudaStepPoolFn pool = nullptr;      ///< the CPU expert pool the window's layers are served from
        void* pool_user = nullptr;          ///< the pool's user word
    };
    void bind(const Bind& b) { bind_ = b; }
    bool bound() const { return bind_.ver != nullptr; }

    // -- the decode window's lifecycle.  On CUDA/HIP there is no Metal window: the handle window_create hands
    //    back is the bound Verifier's slot (null until MU-6 binds one), and the seat methods stand in for the
    //    host's inline layer-graph calls until MU-6 routes them through here. --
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

    // -- the prompt read (the host's Prefill) --
    bool window_ensure(const ModelGeometry& g, SessionState& ss, int64_t max_cells, std::string& err) override;
    int prompt_chunk_planned() override;
    bool prompt_run(const SessionState* ss, const int64_t* tokens, int64_t n, int64_t pos0,
                    const float* const* embd_rows,
                    const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk,
                    std::string& err) override;

    // -- the MTP drafter (the host's MtpDrafter) --
    void mtp_kv_register(const QsaState* st, const SessionState* owner) override;
    bool mtp_load(const std::string& rt_dir, int max_t, std::string& err) override;
    bool mtp_prefill(const QsaState* kv, const int32_t* next_tokens, int64_t n, int64_t cell0,
                     std::string& err) override;
    bool mtp_draft(const QsaState* kv, int T, const int32_t* tokens, int64_t p, int a, int max_steps,
                   int32_t* drafts, float* probs, float min_p, int* n_drafts, std::string& err) override;

    // -- the conversation checkpoints (the conversation_checkpoint_* free functions in conversation_snapshot.hpp,
    //    which MU-6 binds a ModelGeometry to and forwards to) --
    bool window_checkpoint_check(const ConversationCheckpoint& c, std::string& error) override;
    bool window_checkpoint_save(ConversationCheckpoint& c, const SessionState* ss, std::string& error) override;
    bool window_checkpoint_restore(const ConversationCheckpoint& c, const SessionState* ss,
                                   std::string& error) override;
    bool window_checkpoint_sizes(std::array<uint64_t, 5>& sizes) override;

    // -- the K/V pools / session reset / host facts (the host's own code on CUDA/HIP) --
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

private:
    // The decode window's handle slot (the seam's `void* w`).  On CUDA/HIP it is the bound Verifier's handle, or
    // null when none is bound (the seat).  MU-6's routing binds it.
    void* window_ = nullptr;
    // MU-6 part 1: the host's handles the mapped methods forward to (bind(); unbound: the seat's report).
    Bind bind_;
};

}  // namespace strata::core
