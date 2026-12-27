// models/qfn/qfn_prompt.hpp - QFN's prompt path over the engine's loaded state: the chunk's size, the expert-cache slots
// it borrows for its buffers, a Prefill per stage, and the loans of those slots.  Moved from generate.cpp's main(), which
// uses it too; the names are the ones the code had there.
#pragma once

#include "qfn_engine.hpp"

#include "saguaro_qfn/core/remote_experts.hpp"
#include "saguaro_qfn/core/slot_give_guard.hpp"
#include "saguaro_qfn/mem/chunk_plan.hpp"
#include "saguaro_qfn/prefill/prefill.hpp"
#include "saguaro_qfn/sched/group_policy.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::model::qfn {

bool refill_blocking();   // SAGUARO_REFILL_BLOCKING
bool refill_parts();      // SAGUARO_REFILL_PARTS

struct PromptPath {
    // After QfnEngine::load(); `st` outlives it.  Sets the pinned share and the chunk's ceiling.
    explicit PromptPath(LoadState& st);
    PromptPath(const PromptPath&) = delete;
    PromptPath& operator=(const PromptPath&) = delete;

    void decide_split_ring();
    bool share_default_ok();
    void load_pipe();
    // The chunk, the loans' place and every stage's Prefill.  0, or the code the program ends with (its line is printed).
    int setup();
    int init_prompt_paths();   // every stage's Prefill::init. 0: ready; 1: failed (err set); 2: failed with "do not fit"

    LoadState& ls;
    strata::config::Options& o;
    strata::core::ModelGeometry& g;
    const int64_t K;
    strata::core::WeightTable& wt;
    strata::core::SessionState& ss;
    std::vector<std::unique_ptr<GpuStage>>& stages;
    std::vector<int64_t>& split_at;
    const bool multi_gpu;
    const bool pf_borrow;
    void* const main_cs;
    std::string& err;
    strata::core::FileExpertSource& src;
    strata::core::ExpertSource* const srcp;
    strata::core::ExpertCache& xcache;
    strata::kernels::cpu::ExpertPool& pool;
    strata::core::PeerExperts& peer;
    Drive& drive;
    std::vector<int32_t>& host_res;
    int32_t* const d_res;

    // The prompt path's chunk and the slots it borrows for its buffers: the requested chunk halved until it fits,
    // or with --prefill auto the largest chunk whose buffers take at most kAutoLendPct % of the slots (a
    // lent slot's expert is streamed during the prompt and refilled after it; measured on a 12 GB card, 32K Q2_0
    // prompt: 4096 791 tok/s, 6144 878, 8192 973 with 69% of the slots lent).  A request lends only what its own
    // prompt needs (Prefill::relayout), so a big chunk costs short prompts nothing.  0 = none fits.
    // at 8192-token chunks nearly every expert streams anyway, so a lent slot costs little: 90% when the
    // copies are DMA from pinned RAM (Q2_0 8192 + a 384-slot ring: 1283 tok/s), 85% when host copies are the
    // limit (lending more only streams more through them).  SAGUARO_PREFILL_LEND_PCT overrides (tuning).
    // Hoisted out of plan_lend: the serve path's per-stage loans obey the same cap, one participant at a time.
    const int64_t kAutoLendPct;
    // The largest chunk --prefill auto may pick: the operator's ceiling (--prefill auto:N) and never past the
    // context, but a bare `auto` always reaches 8192.  32768 and 16384 stay opt-in (#282): a 32K prompt with
    // IQ2_XS (RTX 5090, 64K context) read at 5,624 tok/s in 8192-token chunks and 6,465 in one 32768 chunk (40K
    // -> 18K experts streamed; an NVFP4 pack at 262K: 3,535 -> 5,201).
    int64_t auto_ceiling;
    strata::mem::ChunkPlanState chunk_plan;
    bool split_ring_decided = false;

    std::vector<strata::core::RemoteExperts*> prefill_helpers;
    std::unique_ptr<strata::core::RemotePrefillSource> prefill_helper_src;
    strata::core::ExpertSource* prefill_src = nullptr;
    uint64_t helper_blobs_before = 0, helper_bytes_before = 0;
    strata::prefill::Prefill sp;   // the first stage's; a later stage's is GpuStage::sp
    bool share_pool = false;
    bool short_reads_on = false;
    bool split_share = false;
    bool rt_share = false;
    void* borrow = nullptr;
    uint64_t borrow_bytes = 0;
    int32_t lend_first = -1;          // the first slot the prompt path may borrow (its largest chunk)
    bool any_loan = false;

    struct PfPart {
        strata::core::ExpertCache* cache = nullptr;
        const strata::core::SessionState* ses = nullptr;
        strata::prefill::Prefill* sp = nullptr;
        int dev = -1;                  // -1: leave the device alone (CUDA0)
        int64_t lb = 0, le = 0;        // the layers whose rows this cache holds - the only rows it may lend
        int32_t first = -1;            // the first slot it may lend, for the chunk that was chosen
        int32_t first_now = -1;        // where its buffers are laid out now
        int64_t lent_chunk = 0;
        std::vector<std::pair<int32_t, int32_t>> lent;
        std::string gname;             // (SAGUARO_DEBUG_SLOT_GUARD) the loan's name in the crossing line
        // PLAN-relief-fence-fix-142: the reader-fence holds of this part's QUEUED refill copies - taken
        // before blob_stable in refill_issue and dropped once this part's sync_queued has landed them in
        // refill_wait.  A loan is issued and waited per part (the #340 path issues every part's copies first),
        // so the holds live with the loan, not in a side vector that a later part's wait would drop early.
        std::vector<strata::core::reader_fence::AsyncHold> refill_holds;
    };
    std::vector<PfPart> pf_parts;
    int64_t pf_plan_chunk = 0;
    std::vector<strata::kernels::cpu::ExpertPool*> prompt_pool;
    const strata::sched::PromptPoolState prompt_pool_state;
    int64_t split_small = 0, split_small_max = 0;

    int64_t cache_slots_for(const strata::core::ExpertCache& xc, uint64_t need) const;
    int64_t part_slots(const PfPart& p, int64_t c, int64_t stage_cells = 0, int keep = -1) const;
    uint64_t part_bytes(const PfPart& p, int32_t first) const;

    // ---- the loans.  What the caller has beside them; an empty one is nothing to do.
    std::function<void()> res_upload;                                        // the residency tables to every card
    std::function<bool(std::string&)> land_refills;                          // refills queued without a wait: landed
    std::function<std::vector<std::pair<int32_t, int32_t>>()> land_swaps;    // the adaptive tier's pending swaps, landed
    std::function<int64_t(const strata::core::ExpertCache*)> loan_floor;     // the lowest slot a loan may reach into
    std::function<std::vector<strata::core::GiveRegion>(const void*)> guard_regions;
    bool lands_swaps = true;                                                 // (for lend's line about them)
    bool trace = false;
    int64_t seg_lend = 0;   // the loan the last lend left (the largest participant's chunk; 0: none)

    bool refill_issue(PfPart& p, std::string& e);
    bool refill_wait(PfPart& p, std::string& e);
    bool refill_one(PfPart& p, std::string& e);
    bool refill(std::string& e);
    int64_t lend_want(int64_t tokens) const;
    bool stage_covers(const PfPart& p, int64_t reach, const strata::core::SessionState* rses = nullptr) const;
    bool lend(int64_t tokens, std::string& e, int64_t exact, int64_t reach = 0,
              const std::vector<const strata::core::SessionState*>* rses = nullptr);
    void tr(const char* what, long long a = -1, long long b = -1) const;
};

}  // namespace saguaro::model::qfn
