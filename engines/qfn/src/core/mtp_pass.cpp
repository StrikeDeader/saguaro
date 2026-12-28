// src/core/mtp_pass.cpp - SAGUARO_MTP_DRAFT_PASSES (default off): the MtpPassRunner - the GPU half of a batch
// round's MTP drafts running in passes over the drafting slots.  The host rules are mtp_pass.hpp (their unit
// test tests/core/mtp_pass_rows_test.cpp); the MtpDrafter pass methods are mtp.cpp.  This file owns a round:
// it launches every participant's window catch-up on the slot's own drafter (draft_front), then runs the layer's
// rest for all the participants' rows in one graph per draft step - the first draft from one pass over the
// seeded rows (pass_seed), each further draft from one pass over the rows the previous pass picked - landing
// each pass's drafts and probabilities out of the mapped words and reading the landed drafts' PLE rows ahead.
//
// The pass graphs are cached by the participants' order (the way the verifier's batch windows are keyed by
// their rows) and bounded - past the bound the least recently used composition's graphs are freed and captured
// again when needed, as the verifier's batch cache evicts (#997) - and replayed under every participant's host
// gate (the appends bake their elastic host copies' bases): a graph found stale there is never launched - the
// gates are left, it re-captures outside them and the launch is tried again (host_gated_launch, as the per-slot
// drafter's own replay).  A round whose participants' chain bounds differ, or any of them in a mode the passes
// do not carry, is sent slot by slot instead (round_drafts), so its drafts stay the per-slot path's exactly.

#include "saguaro_qfn/core/mtp.hpp"
#include "saguaro_qfn/core/mtp_pass.hpp"
#include "saguaro_qfn/core/host_gate.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/kernels/ngram.hpp"
#include "saguaro_qfn/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <optional>
#include <string>
#include <vector>

#include <saguaro_qfn/core/guarded_waits.hpp>   // last: from here on a whole-device wait is checked

namespace strata::core {

namespace {
// MtpDrafter::kHostRecaptureTries (its own is private): a bump per try needs a fresh give-back landing in the
// gap between a capture and the gate entry, so this bounds a race, not a routine bump.
constexpr int kRecaptureTries = 3;
}   // namespace

MtpPassRunner::~MtpPassRunner() {
    drop_graphs();
    for (cudaEvent_t e : front_ev_)
        if (e != nullptr) cudaEventDestroy(e);
    if (pass_ev_ != nullptr) cudaEventDestroy(pass_ev_);
}

bool MtpPassRunner::setup(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_rows,
                          int max_drafts, int64_t window, const MtpDrafter& rope_from, std::string& err) {
    // round_drafts' bounds array is kAttnRowsMax wide and the passes' rows never exceed it (the setup
    // contract: at most kVerifyMaxT): refuse a wider max_rows here rather than overflow it at a round
    if (max_rows > strata::kernels::kAttnRowsMax) {
        err = "mtp pass: max_rows above kAttnRowsMax";
        return false;
    }
    max_rows_ = max_rows;
    n_head_ = g.n_head;
    // The pass drafter: rope_from's weights shared (as every slot drafter's are), no K/V state of its
    // own, max_rows rows so the arena covers every pass (S <= max_rows <= kVerifyMaxT).
    drafter_.set_no_kv(true);
    if (!drafter_.load(rt_dir, g, ss, max_rows, err, window, &rope_from)) return false;
    // The head side bind() gives (wt_, head_, n_vocab_, the head_logits_ carve, the shared subset head and the
    // 2-bit copy): load's shared path shares the draft layer's weights only.  rope_from is bound by the time the
    // runner is set up (the slot drafters bind against it), and bind(shared) shares its head exactly as the slot
    // drafters' do.  window_R null: the pass drafter's own round/front graphs never capture (the fronts run on
    // the participants), so the bound window_R is never read.
    const WeightTable* wt = rope_from.bound_wt();
    const NativeHead* head = rope_from.bound_head();
    if (wt == nullptr || head == nullptr) {
        err = "mtp pass: the shared drafter is not bound (no weight table / native head)";
        return false;
    }
    if (!drafter_.bind(*wt, head, nullptr, err, &rope_from)) return false;
    drafter_.set_max_drafts(max_drafts);
    drafter_.pass_borrow_rope(rope_from);
    if (!drafter_.pass_setup(err)) return false;
    if (pass_ev_ == nullptr && cudaEventCreateWithFlags(&pass_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp pass: event creation failed";
        return false;
    }
    return true;
}

bool MtpPassRunner::prepare(const std::vector<MtpDrafter*>& dr, int max_t, std::string& err) {
    const OnDevice on_device(drafter_.device());
    for (MtpDrafter* d : dr)
        if (!d->prepare_fronts(max_t, err)) return false;
    return true;
}

int MtpPassRunner::round_drafts(const Round& r, int cap, std::string& why) {
    const int n = (int) r.dr.size();
    // the count rule - mtp_pass.hpp's mtp_pass_no, the one the unit test pins (its drafts check rides in
    // mtp_pass_drafts below, so the count call passes a nominal one)
    if (mtp_pass_no(n, max_rows_, 1) != kMtpPassYes) {
        why = n < 2 ? "fewer than two participants" : "more participants than the passes carry";
        return -1;
    }
    // every participant against the first: the same card, K/V format and attention window, and none in a mode
    // the passes do not carry (pass_compatible_with checks the callee's own modes and the pair's format/window)
    for (int z = 0; z < n; ++z)
        if (!r.dr[z]->pass_compatible_with(*r.dr[0], why)) return -1;
    // the pass drafter's own attention window and cap against the participants': record_pass_rest runs
    // window_ids and qsa_decode_attn_batch_rows with the runner's drafter's window_/cap_ and its cap_-sized
    // scratch - a setup session whose window argument or max_cells differed from a participant's would compute
    // the attention over the wrong cell range
    for (int z = 0; z < n; ++z)
        if (drafter_.attention_window() != r.dr[z]->attention_window() ||
            drafter_.attention_cap() != r.dr[z]->attention_cap()) {
            why = "the pass drafter's attention window differs from a participant's";
            return -1;
        }
    // the participants' own chain bounds under the launch's cap (mtp_pass.hpp's rules): a slot near its
    // context's end would draft fewer than the others, and the per-slot path gives each its own
    int bounds[strata::kernels::kAttnRowsMax];
    for (int z = 0; z < n; ++z)
        bounds[z] = mtp_pass_slot_steps(r.dr[z]->max_t(), r.dr[z]->max_drafts(), r.dr[z]->kv_max_cells(),
                                        r.p[z] + r.a[z]);
    const int d = mtp_pass_drafts(bounds, n, cap);
    if (d < 1) { why = "the chain bounds differ under the cap, or there is nothing to draft"; return -1; }
    return d;
}

bool MtpPassRunner::round_begin(Round& r, std::string& err) {
    if (live_) { err = "mtp pass: a round is still in flight"; return false; }
    const int S = (int) r.dr.size();
    if (mtp_pass_no(S, max_rows_, r.drafts) != kMtpPassYes) { err = "mtp pass: round arguments out of range"; return false; }
    const OnDevice on_device(drafter_.device());
    round_ = r;
    live_ = true;
    refused_ = false;
    landed_n_ = 0;
    pass_j = 0;
    landed_.assign((size_t) S, std::vector<int32_t>((size_t) r.drafts, 0));
    landed_p_.assign((size_t) S, std::vector<float>((size_t) r.drafts, 0.0f));
    prev_ple_.assign((size_t) S, std::array<int32_t, 2>{-1, -1});
    front_ev_.resize((size_t) S);
    for (cudaEvent_t& e : front_ev_)
        if (e == nullptr && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mtp pass: event creation failed";
            live_ = false;
            return false;
        }
    // every participant's window catch-up on its own drafter (the round's front, the appends in it), then the
    // PLE read-ahead of the window's last accepted token - as draft_launch does for the per-slot chain
    for (int z = 0; z < S; ++z) {
        if (!r.dr[z]->draft_front(r.t[z], r.tok[z], r.p[z], (int) r.a[z], err, &front_ev_[z])) {
            live_ = false;
            if (r.dr[z]->round_refused()) {   // no RAM for its host copy: a round without drafts, for all of them
                err.clear();
                refused_ = true;
                for (int y = 0; y < S; ++y) r.dr[y]->set_sure(0);
                return true;
            }
            return false;
        }
        SessionState* pss = r.dr[z]->ple_session();
        if (pss != nullptr) {
            prev_ple_[z][0] = pss->ple_prev[0];
            prev_ple_[z][1] = pss->ple_prev[1];
        }
        prefetch_ple(z, r.tok[z][r.a[z]]);
    }
    // on the pass stream, behind the fronts' events: the seed copies, the first draft's records, its pass
    cudaStream_t cs = drafter_.stream();
    for (int z = 0; z < S; ++z)
        if (cudaStreamWaitEvent(cs, front_ev_[z], 0) != cudaSuccess) {
            err = "mtp pass: waiting for the fronts failed";
            live_ = false;
            return false;
        }
    for (int z = 0; z < S; ++z) drafter_.pass_seed(z, *r.dr[z], r.a[z], cs);
    if (!stage_records(0)) {
        err = "mtp pass: staging the first draft's records failed";
        live_ = false;
        return false;
    }
    if (!launch_pass_at(0, err)) {
        if (refused_) {   // no draft could launch: the round ends with none, as draft_launch's refusal ends the per-slot round
            for (int z = 0; z < S; ++z) round_.dr[z]->set_sure(0);
            live_ = false;
            return true;
        }
        live_ = false;
        return false;
    }
    return true;
}

int MtpPassRunner::round_poll(std::string& err) {
    if (!live_) return 1;
    const OnDevice on_device(drafter_.device());
    const int S = (int) round_.dr.size();
    const cudaError_t q = cudaEventQuery(pass_ev_);
    if (q == cudaErrorNotReady) return 0;
    if (q != cudaSuccess) {
        err = std::string("mtp pass: ") + cudaGetErrorString(q);
        live_ = false;
        return -1;
    }
    // the pass in flight landed: read its drafts and probabilities out of the mapped words (before the next
    // pass overwrites them), then read the landed drafts' PLE rows ahead
    const int32_t* mo = drafter_.mapped_out();
    const float* mp = drafter_.mapped_prob();
    for (int z = 0; z < S; ++z) {
        landed_[z][(size_t) pass_j] = ((volatile int32_t*) mo)[z];
        landed_p_[z][(size_t) pass_j] = ((volatile float*) mp)[z];
        prefetch_ple(z, landed_[z][(size_t) pass_j]);
    }
    landed_n_ = pass_j + 1;
    if (pass_j >= round_.drafts - 1) {   // the last draft has landed: the round is done
        for (int z = 0; z < S; ++z) round_.dr[z]->set_sure(landed_n_);
        live_ = false;
        return 1;
    }
    // stage the next pass's records (the rules' cells) and launch it
    if (!stage_records(pass_j + 1)) {
        err = "mtp pass: staging failed";
        live_ = false;
        return -1;
    }
    if (!launch_pass_at(pass_j + 1, err)) {
        if (refused_) {   // the round ends with the passes landed so far, as a refused per-slot chain ends early
            for (int z = 0; z < S; ++z) round_.dr[z]->set_sure(landed_n_);
            live_ = false;
            return 1;
        }
        live_ = false;
        return -1;
    }
    ++pass_j;
    return 0;
}

bool MtpPassRunner::idle(std::string& err) {
    const OnDevice on_device(drafter_.device());
    if (drafter_.stream() != nullptr && cudaStreamSynchronize(drafter_.stream()) != cudaSuccess) {
        err = "mtp pass: its stream failed";
        return false;
    }
    return true;
}

bool MtpPassRunner::stage_records(int j) {
    const int S = (int) round_.dr.size();
    int32_t* hs = drafter_.mapped_step();
    int32_t* hp = drafter_.mapped_pos();
    if (hs == nullptr || hp == nullptr) return false;
    for (int z = 0; z < S; ++z) {
        const int64_t cell = mtp_pass_cell(round_.p[z], round_.a[z], j);
        mtp_pass_step_record(cell, hs + (size_t) z * 4);
        int32_t c[3];
        round_.dr[z]->pass_resolve(cell, c);   // the participant's own slot rope resolves the cell
        mtp_pass_pos_row(c[0], round_.dr[z]->graph_rope_off(), hp + (size_t) z * n_head_, n_head_);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

bool MtpPassRunner::launch_pass_at(int j, std::string& err) {
    const bool seed = (j == 0);
    Entry* e = graph_for(round_, seed, err);
    if (e == nullptr) return false;
    cudaGraphExec_t& exec = seed ? e->seed_exec : e->chain_exec;
    const std::vector<MtpDrafter*> parts = round_.dr;
    const int S = (int) parts.size();
    const strata::core::HostLaunch hl = strata::core::host_gated_launch(
        kRecaptureTries,
        [&](auto&& f) {   // the appends enqueue under every participant's pool gate
            std::array<std::optional<strata::core::HostGateGuard>, strata::kernels::kAttnRowsMax> guards{};
            for (int z = 0; z < S; ++z) guards[z].emplace(parts[z]->kv_state_rw().host_gate);
            f();
        },
        [&] {   // stale when any participant's host copy moved since the capture baked its base
            for (int z = 0; z < S; ++z)
                if (strata::core::host_graph_stale(e->epochs[(size_t) z], parts[z]->graph_epoch())) return true;
            return false;
        },
        [&] {   // re-capture outside the gates (both synchronise, which a reader must never span)
            if (exec != nullptr) cudaGraphExecDestroy(exec);
            exec = nullptr;
            return graph_for(round_, seed, err) != nullptr;
        },
        [&] {
            if (cudaGraphLaunch(exec, drafter_.stream()) != cudaSuccess) {
                err = std::string("mtp pass: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            return true;
        });
    if (hl == strata::core::HostLaunch::kFailed) return false;
    if (hl == strata::core::HostLaunch::kRefused) {
        // not an error: the caller ends the round with the passes landed so far (refused()), as the per-slot
        // path's refused draft_launch ends its round with no drafts
        refused_ = true;
        return false;
    }
    if (cudaEventRecord(pass_ev_, drafter_.stream()) != cudaSuccess) {
        err = "mtp pass: the pass event failed";
        return false;
    }
    return true;
}

MtpPassRunner::Entry* MtpPassRunner::graph_for(const Round& r, bool seed, std::string& err) {
    const int S = (int) r.dr.size();
    Entry* e = nullptr;
    for (Entry& c : cache_)
        if (c.parts == r.dr) { e = &c; break; }
    if (e == nullptr) {
        // the bound: past it the least recently used composition's graphs go - destroyed and captured again on
        // its next round (the one-time cost a first capture pays anyway) - so the cache, and the drafter card's
        // VRAM it holds, stays flat under dynamic membership and regrouping (the verifier's batch cache frees
        // its least recently used layouts the same way, #997)
        while (cache_.size() >= kMaxCached) {
            size_t oldest = 0;
            for (size_t i = 1; i < cache_.size(); ++i)
                if (cache_[i].used < cache_[oldest].used) oldest = i;
            // an evicted graph may be in flight (a previous round's last launch): synchronise first, as the
            // verifier's eviction does (verify.cpp evict_batch_graph).  No reader gate is held here: graph_for
            // runs before the gated launch and inside the recapture, which host_gated_launch runs outside them
            if (drafter_.stream() != nullptr && cudaStreamSynchronize(drafter_.stream()) != cudaSuccess) {
                err = "mtp pass: synchronizing before a pass graph eviction failed";
                return nullptr;
            }
            Entry& victim = cache_[oldest];
            if (victim.seed_exec != nullptr) cudaGraphExecDestroy(victim.seed_exec);
            if (victim.chain_exec != nullptr) cudaGraphExecDestroy(victim.chain_exec);
            cache_.erase(cache_.begin() + (long) oldest);
        }
        cache_.push_back(Entry{});
        e = &cache_.back();
        e->parts = r.dr;
        e->epochs.assign((size_t) S, 0);
    }
    e->used = ++use_clock_;
    cudaGraphExec_t& exec = seed ? e->seed_exec : e->chain_exec;
    if (exec == nullptr) {
        // stamp the participants' epochs BEFORE the capture bakes their host bases: a bump in the gap then reads
        // as stale at the launch and re-captures, never a replay onto a dead mapping
        for (int z = 0; z < S; ++z) e->epochs[(size_t) z] = r.dr[z]->graph_epoch();
        if (!drafter_.capture_pass(S, r.dr, seed, exec, err)) return nullptr;
    }
    return e;
}

void MtpPassRunner::drop_graphs() {
    for (Entry& c : cache_) {
        if (c.seed_exec != nullptr) cudaGraphExecDestroy(c.seed_exec);
        if (c.chain_exec != nullptr) cudaGraphExecDestroy(c.chain_exec);
        c.seed_exec = nullptr;
        c.chain_exec = nullptr;
    }
    cache_.clear();
}

void MtpPassRunner::prefetch_ple(int z, int32_t tok) {
    if (round_.dr.empty() || z < 0 || z >= (int) round_.dr.size()) return;
    SessionState* pss = round_.dr[z]->ple_session();
    if (pss == nullptr || !pss->ple.ready() || pss->ple.table == nullptr || tok < 0) return;
    uint32_t rows16[strata::kernels::PLE_N_HEADS];
    strata::kernels::ngram_rows(&tok, prev_ple_[(size_t) z].data(), 1, pss->ple.consts, rows16);
    prev_ple_[(size_t) z][0] = prev_ple_[(size_t) z][1];
    prev_ple_[(size_t) z][1] = tok;
    pss->ple.table->prefetch_rows(rows16);
}

}   // namespace strata::core