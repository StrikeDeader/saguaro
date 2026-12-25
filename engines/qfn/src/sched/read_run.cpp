// src/sched/read_run.cpp - the ReadPipeline's read/run (P4 item 1's nineteenth unit, PLAN-p4-unit-19; the map's
// M10 core, R71): generate.cpp's main() moved here (src/sched/read_run.hpp).  Not CPU-only: the bodies carry the
// region's CUDA-typed surface (ConvSyncScope / device_sync / cudaStreamSynchronize / the OnDevice wraps) and call
// strata::prefill::Prefill, whose header reaches <cuda_runtime.h> (prefill.hpp -> session.hpp - the coupling
// REPORT-p4-unit-1.md section 2 names), so this TU joins the GPU gate beside strata_prefill and the Metal build
// compiles it under metal_compat.  The bodies are the moved ones with the capture reads going through the
// explicit state struct (REPORT-p4-unit-19.md lists every rewritten line); the region's three env reads
// (SAGUARO_SLOT_ADMIT_MULTI, SAGUARO_BATCH_READS_CHUNK, SAGUARO_BATCH_READS_DECODE_WINDOWS) land here under
// src/ (the map's C5 rule), inside the five read-beat accessors whose first-call statics read what the
// main()-level statics read (the unit-13 stage_room pattern).

#include "read_run.hpp"

#include "saguaro_qfn/core/mtp.hpp"            // strata::core::MtpDrafter (the drafter's device / idle / kv_restore / set_prompt_len / kv_state)
#include "saguaro_qfn/core/on_device.hpp"      // strata::core::OnDevice (the per-stage device wraps)
#include "saguaro_qfn/core/session.hpp"        // strata::core::session_zero / SessionState
#include "saguaro_qfn/platform/protocol_out.hpp" // strata::platform::protocol_printf (the replanned read's one INFO line)
#include "saguaro_qfn/prefill/prefill.hpp"     // strata::prefill::Prefill (run's methods, log_plan, the batch-reads statics)
#include "saguaro_qfn/program/kept_plan.hpp"   // strata::program::kept_plan (the verdict on the plan the slot kept at a stop)
#include "saguaro_qfn/program/read_stop.hpp"   // strata::program::read_stop (before_run / run_end)
#include "saguaro_qfn/program/repeatable.hpp"  // strata::program::repeatable (br_max's bl33 gate)

#include <algorithm>   // std::min / std::max (run's chunked test, br_chunk / br_dec_windows's clamps)
#include <atomic>      // std::memory_order (adm_stop's loads)
#include <cstdio>      // std::fprintf / stderr (the checkpoint sayings, br_max's two lines)
#include <cstdlib>     // std::getenv / std::atoi (the region's three env reads)
#include <cstdint>     // int32_t / int64_t (the job's fields, deeper's length)
#include <cstddef>     // size_t (the loops)
#include <string>      // std::string (err, who)
#include <utility>     // std::move (the checkpoint stage parts)
#include <vector>      // std::vector (sx, the checkpoints)

namespace strata::sched {

// (the moved bodies' unqualified names, exactly as generate.cpp's using-declarations made them there)
using strata::conv::checkpoint_failure_is_survivable;
using strata::conv::checkpoint_restore;
using strata::conv::checkpoint_save;
using strata::conv::ConvCheckpoint;
using strata::conv::ConvSyncScope;

bool sync_stages(ReadRunState& st) {   // (on the read's thread, and on this one once it has ended)
    const ConvSyncScope own(true, &st.writers);
    for (size_t k = 0; k < st.n_st; ++k) {
        const strata::core::OnDevice on(k == 0 ? st.adm_main_dev : st.stage_dev(k - 1));
        if (strata::core::device_sync() != cudaSuccess) return false;
    }
    return true;
}

// the read's thread: (first time) the slot's state to `resume` (its checkpoint, kept as it is, or zero);
// then the prompt from where it stands to the turn boundary, the slot's turn checkpoint, the rest but the
// last token - or up to the chunk where a shorter admission takes over
bool read(ReadRunState& st, std::string& err) {
    if (!st.started) {
        const ConvSyncScope own(true, &st.writers);
        for (size_t k = 0; k < st.n_st; ++k) {
            const strata::core::OnDevice on(k == 0 ? st.adm_main_dev : st.stage_dev(k - 1));
            strata::core::SessionState& x = *st.bslot_ss[k][(size_t) st.b];
            if (st.ck != nullptr) {
                if (!checkpoint_restore(k == 0 ? *st.ck : st.ck->stage_parts[k - 1], x, st.g)) {
                    err = "restoring the slot's turn checkpoint failed";
                    return false;
                }
            } else if (st.resume == 0) {
                strata::core::session_zero(x, st.g, nullptr, (void*) st.stage_stream(k));
                if (cudaStreamSynchronize(st.stage_stream(k)) != cudaSuccess) { err = "zeroing the slot failed"; return false; }
            }
        }
        if (st.dr != nullptr) {   // the drafter's K/V below `resume` is what it held (stale is allowed)
            const strata::core::OnDevice on(st.dr->device());
            if (!st.dr->idle(err)) return false;
            if (st.resume > 0) st.dr->kv_restore(st.resume);
            st.dr->set_prompt_len(st.n);
        }
        if (st.yarn_rows) {   // SAGUARO_YARN_ELASTIC: its level (decided at adm_prepare)
            std::vector<strata::core::SessionState*> sx;
            for (size_t k = 0; k < st.n_st; ++k) sx.push_back(st.bslot_ss[k][(size_t) st.b].get());
            if (st.yarn_mv) {
                const std::string who = "slot " + std::to_string(st.b);
                if (!st.yarn_move(sx, st.dr != nullptr ? &st.dr->kv_state() : nullptr, st.resume, &st.slot_checks,
                                  who.c_str(), err))
                    return false;
            } else {
                for (auto* u : sx) u->rope_level = st.yarn_to;
                if (st.yarn_to == 0) st.yarn_trim();
            }
        }
        st.ck = nullptr;
        st.started = true;
    }
    for (size_t k = 0; k < st.n_st; ++k) {
        strata::core::SessionState& x = *st.bslot_ss[k][(size_t) st.b];
        x.ple_prev[0] = st.at >= 2 ? (int32_t) st.ids[(size_t) st.at - 2] : -1;
        x.ple_prev[1] = st.at >= 1 ? (int32_t) st.ids[(size_t) st.at - 1] : -1;
    }
    const int64_t leg_at = st.at;
    // [j.at, z): false on an error; `paused` when it stopped early (j.at is where)
    auto run = [&](int64_t z) -> bool {
        if (z <= st.at) return true;
        if (strata::program::read_stop::before_run(st.adm_stop.load(std::memory_order_acquire))) {
            st.paused = true;   // (a BSTOP taken: no next run - the read stands at j.at)
            return true;
        }
        if (st.turn_chunk > 0 && st.at > leg_at && st.sp.stop_at_chunk && st.sp.stop_at_chunk()) {
            st.paused = true;   // (the answers' turn is due: not one more chunk of the next segment first)
            return true;
        }
        if (z > st.read_end) {   // past the loan this read was given: its buffers would lie over live experts
            err = "a prompt pass past the end of its read (token " + std::to_string(z) + " of " +
                  std::to_string(st.read_end) + ")";
            return false;
        }
        // kept-read-plan-141: a read this slot kept at a stop goes on with the SAME chunk plan the uninterrupted
        // read of its prompt would have used - the plan the keep left in the job (adm_prepare's pickup from the
        // slot) - not a plan of the rest, which lands on other chunk boundaries (mangonel: 11,775 tokens went on
        // in ~2048-token chunks where the uninterrupted read uses 1024).  The carried plan's validation is the
        // request path's read_part rule as a pure rule (kept_plan.hpp): the same segment on the same grid, the
        // plan's chunk within the buffers' cap, the pipe setting unchanged.  A plan that no longer fits is
        // planned again, as today - and says so on one INFO line (the plan is spent below, so at most one per
        // admission).  Use::no - no plan kept, a changed prompt, a resume on a later segment - also plans
        // again, but silently: the INFO is for the plan that no longer fits (the PLAN's item 2), and item 1's
        // forget cases say nothing, so a segment mismatch logs no line (the card check should know: the
        // absence of the INFO line is not proof the kept plan was used).
        const int64_t a = st.at;
        const bool fits = st.keep_plan.chunk <= st.sp.chunk();
        const bool same_pipe = strata::prefill::Prefill::pipe_key(st.keep_plan.pipe) ==
                               strata::prefill::Prefill::pipe_key(strata::prefill::Prefill::pipe_setting());
        const strata::program::kept_plan::Use use =
            strata::program::kept_plan::verdict(st.keep_plan, a, z, fits, same_pipe);
        if (use == strata::program::kept_plan::Use::again)
            strata::platform::protocol_printf(
                "INFO read_plan_replanned=1 slot=%d at=%lld to=%lld kept_chunk=%lld cap=%lld fits=%d same_pipe=%d\n",
                st.b, (long long) a, (long long) z, (long long) st.keep_plan.chunk, (long long) st.sp.chunk(),
                fits ? 1 : 0, same_pipe ? 1 : 0);
        int64_t c;
        if (use == strata::program::kept_plan::Use::yes) c = st.keep_plan.chunk;
        else c = st.sp.plan_chunk(z - a, a);
        if (st.turn_chunk > 0 && st.turn_chunk < std::min(c > 0 ? c : st.sp.chunk(), z - a)) {
            // no plan is kept of it: read on with no answer beside it, the segment takes its own chunks again
            st.sp.force_chunk(st.turn_chunk, false, c > 0);
            st.seg_plan = {};
        } else if (c > 0) {
            const bool chunked = c < std::min(z - a, st.sp.chunk());
            if (chunked && use != strata::program::kept_plan::Use::yes)
                strata::prefill::Prefill::log_plan(z - a, c, st.sp.stage_count());
            st.sp.force_chunk(c, z - a <= c, chunked);
            st.seg_plan.chunk = c;
            st.seg_plan.from = a;
            st.seg_plan.to = z;
            st.seg_plan.lend = 0;   // (this read lends nothing - the loan is the admission's, not the segment's; the
                                    //  request path's writer records its read's last lend's loan there (generate.cpp:
                                    //  plan.lend = seg_lend), and nothing on the keep path reads the field)
            st.seg_plan.pipe = strata::prefill::Prefill::pipe_setting();
            st.seg_plan.single = z - a <= c;
            st.seg_plan.chunked = chunked;
        }
        const bool ok = st.sp.run(st.ids.data() + a, z - a, a, err);
        st.grid_collect();
        if (!ok) return false;
        const int64_t stopped = st.sp.stopped_at();
        st.at = strata::program::read_stop::run_end(a, z, stopped);
        st.paused = stopped >= 0;
        // The kept plan is spent once its segment is read (or it was never this read's); a run a stop ended
        // inside the segment keeps it - the read goes on from its chunk boundary in the same chunks.
        if (!(use == strata::program::kept_plan::Use::yes && st.paused)) st.keep_plan = {};
        return true;
    };
    if (st.read_end <= st.at) return true;   // (the slot's windows read it all: nothing was lent)
    // 1.3.11 fix (#26): the root checkpoint first - the end of the run of leading same-role turns,
    // as the solo read saves it (its cuts list root_at before message_at: a message boundary the
    // root's cut has passed is skipped there, and so is it here).  Below the message boundary's
    // 8,192-token floor this is the batch path's only system-prompt checkpoint (the fix for #26).
    if (st.root_at > st.at) {
        if (!run(st.root_at)) return false;
        if (st.paused) return true;
        if (!sync_stages(st)) { err = "a device sync before the slot's root checkpoint failed"; return false; }
        const ConvSyncScope own(true, &st.writers);
        st.root_ck = ConvCheckpoint{};
        st.root_ck.ids.assign(st.ids.begin(), st.ids.begin() + st.root_at);
        st.root_ck.imgs = st.imgs_below(st.imgs, st.root_at);   // (a picture's key and grid: empty for a text read)
        bool rk_ok = true;
        for (size_t k = 0; k < st.n_st && rk_ok; ++k) {
            const strata::core::OnDevice on(k == 0 ? st.adm_main_dev : st.stage_dev(k - 1));
            ConvCheckpoint part;
            part.ids = st.root_ck.ids;
            if (!checkpoint_save(k == 0 ? st.root_ck : part, *st.bslot_ss[k][(size_t) st.b], st.g)) {
                // #3350: as the message / turn checkpoints below - a copy out of memory only costs
                // the checkpoint; an unwell GPU still fails the read
                if (!checkpoint_failure_is_survivable()) { err = "saving the slot's root checkpoint failed"; return false; }
                std::fprintf(stderr, "saguaro serve: slot %d: root checkpoint at %lld skipped: its state could "
                                     "not be copied out (see above)\n", st.b, (long long) st.root_at);
                rk_ok = false;
                break;
            }
            if (k > 0) st.root_ck.stage_parts.push_back(std::move(part));
        }
        if (rk_ok) st.have_root = true;
        else st.root_ck = ConvCheckpoint{};
    }
    if (st.msg_at > st.at) {
        if (!run(st.msg_at)) return false;
        if (st.paused) return true;
        if (!sync_stages(st)) { err = "a device sync before the slot's message checkpoint failed"; return false; }
        const ConvSyncScope own(true, &st.writers);
        st.msg_ck = ConvCheckpoint{};
        st.msg_ck.ids.assign(st.ids.begin(), st.ids.begin() + st.msg_at);
        st.msg_ck.imgs = st.imgs_below(st.imgs, st.msg_at);   // (a picture's key and grid: empty for a text read)
        st.msg_ck.msg_tail = true;
        bool mk_ok = true;
        for (size_t k = 0; k < st.n_st && mk_ok; ++k) {
            const strata::core::OnDevice on(k == 0 ? st.adm_main_dev : st.stage_dev(k - 1));
            ConvCheckpoint part;
            part.ids = st.msg_ck.ids;
            if (!checkpoint_save(k == 0 ? st.msg_ck : part, *st.bslot_ss[k][(size_t) st.b], st.g)) {
                if (!checkpoint_failure_is_survivable()) { err = "saving the slot's message checkpoint failed"; return false; }
                std::fprintf(stderr, "saguaro serve: slot %d: message checkpoint at %lld skipped: its state could "
                                     "not be copied out (see above)\n", st.b, (long long) st.msg_at);
                mk_ok = false;
                break;
            }
            if (k > 0) st.msg_ck.stage_parts.push_back(std::move(part));
        }
        if (mk_ok) st.have_msg = true;
        else st.msg_ck = ConvCheckpoint{};
    }
    if (st.turn_at > st.at) {
        if (!run(st.turn_at)) return false;
        if (st.paused) return true;
        if (!sync_stages(st)) { err = "a device sync before the slot's turn checkpoint failed"; return false; }
        const ConvSyncScope own(true, &st.writers);
        st.turn_ck = ConvCheckpoint{};
        st.turn_ck.ids.assign(st.ids.begin(), st.ids.begin() + st.turn_at);
        st.turn_ck.imgs = st.imgs_below(st.imgs, st.turn_at);   // (a picture's key and grid: empty for a text read)
        bool ck_ok = true;
        for (size_t k = 0; k < st.n_st && ck_ok; ++k) {
            const strata::core::OnDevice on(k == 0 ? st.adm_main_dev : st.stage_dev(k - 1));
            ConvCheckpoint part;
            part.ids = st.turn_ck.ids;
            if (!checkpoint_save(k == 0 ? st.turn_ck : part, *st.bslot_ss[k][(size_t) st.b], st.g)) {
                // #3350: a copy out of memory only costs the checkpoint; an unwell GPU still fails the read
                if (!checkpoint_failure_is_survivable()) { err = "saving the slot's turn checkpoint failed"; return false; }
                std::fprintf(stderr, "saguaro serve: slot %d: turn checkpoint at %lld skipped: its state could "
                                     "not be copied out (see above)\n", st.b, (long long) st.turn_at);
                ck_ok = false;
                break;
            }
            if (k > 0) st.turn_ck.stage_parts.push_back(std::move(part));
        }
        if (ck_ok) st.have_ck = true;
        else st.turn_ck = ConvCheckpoint{};
    }
    return run(st.read_end);
}

void deeper(const ReadRunState& st, const ConvCheckpoint*& land, const ConvCheckpoint& c) {
    const int64_t L = (int64_t) c.ids.size();
    if (c.imgs.empty() && L > 0 && L <= st.at && c.stage_parts.size() == st.stage_count &&
        (land == nullptr || L > (int64_t) land->ids.size())) {
        bool same = true;   // (the slot's old checkpoints can hold another conversation)
        for (int64_t i = 0; same && i < L; ++i) same = c.ids[(size_t) i] == (int32_t) st.ids[(size_t) i];
        if (same) land = &c;
    }
}

// a run of admissions read beside the slots: the first is `first`, then every one that is next in line; the
// doorbells are served on a thread of their own throughout, the loan is refilled once at the end
// SAGUARO_SLOT_ADMIT_MULTI=1: the admissions' reads go through the prompt path's queue (Prefill::enqueue), one
// job a piece of one chunk into the slot's sessions, so stage 0 reads the next piece (of this admission or the
// next) while the later stages finish this one.  A shorter admission's pieces go to the front of the pieces not
// started yet (at most half of what the one being read has left: as SAGUARO_SLOT_ADMIT's pause, between pieces).
bool adm_multi() {
    static const bool value = [] {
        const char* v = std::getenv("SAGUARO_SLOT_ADMIT_MULTI");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return value;
}

// SAGUARO_BATCH_READS=1 (with SAGUARO_SLOT_ADMIT_MULTI): pending reads share prompt chunks, up to
// SAGUARO_BATCH_READS_MAX (4) of them, each an even share of a chunk (Prefill::take_batch); 0: off.
// SAGUARO_BATCH_READS_CHUNK=N: the reads' loan sized for N-token shared chunks (default: the piece's)
int br_max() {
    static const int value = [] {
        if (strata::program::repeatable()) return 0;   // bl33 --repeatable: no reads beside the slots (DESIGN.md 4.3)
        const int m = strata::prefill::Prefill::batch_reads_max();
        if (m > 0 && !adm_multi()) {
            std::fprintf(stderr, "saguaro batch: SAGUARO_BATCH_READS needs SAGUARO_SLOT_ADMIT_MULTI=1: off\n");
            return 0;
        }
        if (m > 0) {
            const strata::prefill::Prefill::BatchFast f = strata::prefill::Prefill::batch_fast();
            std::fprintf(stderr, "saguaro batch: SAGUARO_BATCH_READS: up to %d reads beside the slots share a prompt "
                                 "chunk; a read of at most %lld tokens goes in the next chunk (FAST; others %lld each)\n",
                         m, (long long) f.tokens, (long long) f.share);
        }
        return m;
    }();
    return value;
}

int64_t br_fast() {
    static const int64_t value = br_max() > 0 ? strata::prefill::Prefill::batch_fast().tokens : 0;
    return value;
}

int64_t br_chunk() {
    static const int64_t value = [] {
        const char* v = std::getenv("SAGUARO_BATCH_READS_CHUNK");
        return v != nullptr ? (int64_t) std::max(0, std::atoi(v)) : (int64_t) 0;
    }();
    return value;
}

// SAGUARO_BATCH_READS_DECODE_WINDOWS=N (2; 0 off): while slots decode beside the reads, decode TURNS. A turn
// is due when a slot starts decoding, else once the reads ran (1 - SHARE) / SHARE times the last turn
// (SAGUARO_BATCH_READS_DECODE_SHARE, 0.3). Then every stage stops taking queued chunks at its next boundary;
// once no stage reads (a slow stage only delays the start, at most SAGUARO_BATCH_READS_DECODE_DRAIN_MS, 10000),
// the slots decode alone until every decoding group COMPLETED N windows through the last stage (N tokens) and
// the turn lasted SHARE / (1 - SHARE) of the reads before it, at most SAGUARO_BATCH_READS_DECODE_MAX_MS (4000);
// then all stages read again. The pumping thread runs the turns (it never waits); a stage waits between its
// chunks with nothing of the prompt path held, bounded; a chunk with an urgent (FAST) read never waits.
int br_dec_windows() {
    static const int value = [] {
        const char* v = std::getenv("SAGUARO_BATCH_READS_DECODE_WINDOWS");
        return br_max() > 0 ? (v != nullptr ? std::max(0, std::atoi(v)) : 2) : 0;
    }();
    return value;
}

}  // namespace strata::sched
