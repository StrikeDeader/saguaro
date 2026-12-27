// include/saguaro_qfn/serve/read_beat.hpp - the fast-lane read + the decode-turn gate's figures that lived in
// generate.cpp's main() (P4 item 1's sixteenth unit: the map's R72 - serve/'s read-beat, M6's seam: br_env_ms +
// the three SAGUARO_BATCH_READS_DECODE_* statics + br_gate (strata::program::BrGate), fl_take - the fast lane,
// its mark taken off, SAGUARO_FAST_LANE - and its nested pre).
//
// Moved from engines/qfn/src/program/generate.cpp (PLAN-p4-unit-16; ref/REPORT-p4-split-map-3.md section 7's
// Unit 16).  generate.cpp includes this and calls through.  Device: light (the map's dev=4: fl_take's
// no-device-sync comment + the two OnDevice guards it carries; the gate's stream-wait comment stays with
// adm_multi_run) - nothing numerical or kernel-side moved.  Env: the three SAGUARO_BATCH_READS_DECODE_* names
// move with the statics (the map's C5): the reads land in the unit's .cpp under src/ (src/serve/read_beat.cpp),
// never in this header - a read that leaves src/ for include/ orphans its NEUTRAL entry in
// tools/test_repeatable_switches.py (unit 9's int-14i lesson, 664148e76).
//
// The moved lambdas captured main()'s locals by [&]; the explicit state struct below is what the move carries
// (the unit-5/6/7/12/15 pattern): every reference binds the same main() local the capture had, seeing every
// later write, as the capture did.  Three seams the move's own shape names:
//   - unit 15's parse seam (the map's C6): fl_take parses its line with strata::serve::adm_parse, so the state
//     carries unit 15's AdmissionParseState<Slot, Part> by reference (admission_parse.hpp, already in the TU);
//   - generate.cpp's own callables the moved body calls (adm_deepest_slot - R69; slot_fit - R55; persist_slot -
//     R64; stage_verifier - R16's seat; mtp_pass_idle - R32; slot_turbo - R50): they ride in the struct as
//     std::function members, one indirection later (the unit-7 pattern); the persist_slot call passes the
//     lambda's three default arguments explicitly (a std::function call has none);
//   - the Options fields (o.max_context / o.prompt_cache - Options is generate.cpp's file-local type, so the
//     fields ride, as unit 15's did), and the drive's expert-cache figures (drive.d - the Drive struct is
//     generate.cpp's own; the state carries its strata::core::ExpertDispatch member by reference).
//
// BSlot (R51 - the map's 4.1 split, a later unit), PfPart (R37's construction) and TurnHold (the turn holds) are
// main()-local types, so the state is templated on the element types and fl_take is a header-inline template:
// the body instantiates in generate.cpp's TU - the one that can name those types (a separate TU cannot, and an
// explicit instantiation there could not name them either; REPORT-p4-unit-15.md section 2).  The body's
// statements, order and arguments are the moved ones; only the capture reads go through the struct.  The
// content below keeps the region's own order (br_env_ms ... fl_take), so the verbatim check is a pure
// subsequence (REPORT-p4-unit-16.md).
//
// The map's R72 range (247 lines at its base) runs to the `auto ms` line inside adm_multi_run's br_tick - the
// region map's cut, mid-lambda.  adm_multi_run's body is the map's R73 (a later unit's - "after R67/R71's
// seams", ref/REPORT-p4-split-map-3.md section 8), so it stays in generate.cpp's main(), and its references to
// the moved gate + figures are qualified there (the unit-15 call-site pattern).
//
// NOT a CPU-only unit, like the library it seats: this header reaches <cuda_runtime.h> through
// admission_parse.hpp's prefill.hpp -> session.hpp chain (the coupling REPORT-p4-unit-1.md section 2 names) -
// so strata_serve joins the GPU gate beside strata_mem (engines/qfn/CMakeLists.txt) and the Metal build
// compiles the seat file under metal_compat (engines/qfn/metal/CMakeLists.txt's host list).  The map's
// "GPU owed: none" is about correctness (nothing numerical or device-side moved); the platform-build
// confirmations this host cannot run are listed in REPORT-p4-unit-16.md.
#pragma once

#include "../../../src/conv/checkpoint.hpp"   // strata::conv::CheckpointPool / ConvCheckpoint (unit 10 seated them in src/conv/; the escape is the same file generate.cpp's ../conv/ include takes - the header needs both types, and generate.cpp seats this include beside that one so the Windows order there is unchanged)
#include "saguaro_qfn/core/expert_source.hpp"   // strata::core::ExpertDispatch (the state's dispatch: the request's expert-cache figures)
#include "saguaro_qfn/core/mtp.hpp"             // strata::core::MtpDrafter (the state's slot_mtp)
#include "saguaro_qfn/core/on_device.hpp"       // strata::core::OnDevice (the slot's zero + the drafter's idle)
#include "saguaro_qfn/core/session.hpp"         // strata::core::SessionState / session_zero (the slot's state from the held prefix)
#include "saguaro_qfn/core/step.hpp"            // strata::core::model_step (the slot's K/V trimmed to its new conversation)
#include "saguaro_qfn/core/verify.hpp"          // strata::core::Verifier (the state's ver + stage_verifier)
#include "saguaro_qfn/kernels/cvec.hpp"         // strata::kernels::cvec (the lane's vector-off gate - PLAN-slot-cvec-honour)
#include "saguaro_qfn/kernels/mrope.hpp"        // strata::kernels::slot_rope_set (text: the identity)
#include "saguaro_qfn/kernels/verify_kernels.hpp"   // strata::kernels::kVerifyMaxT (slot_fit's need)
#include "saguaro_qfn/obs/batch_stall.hpp"      // strata::obs::BatchStallWatch (the state's stall_watch: PLAN gate-read-stall (a))
#include "saguaro_qfn/platform/protocol_out.hpp"   // strata::platform::protocol_printf (the ERR batch MTP line)
#include "saguaro_qfn/program/admit_reuse.hpp"  // strata::program::admit_reuse::Source (adm_deepest_slot's return)
#include "saguaro_qfn/program/br_gate.hpp"      // strata::program::BrGate (br_gate's type)
#include "saguaro_qfn/program/fast_lane.hpp"    // strata::program::fast_lane::eligible_len (the lane's length test)
#include "saguaro_qfn/program/slot_persist.hpp" // strata::program::slot_ids_continue (the held-prefix test)
#include "saguaro_qfn/serve/admission_parse.hpp"   // strata::serve::AdmReq / adm_parse / AdmissionParseState (unit 15's seam - the map's C6)

#include <algorithm>    // std::max/std::min (the fast-lane figures, the cap in read_beat.cpp)
#include <atomic>       // std::atomic (the state's adm_stop_of elements)
#include <chrono>       // std::chrono::steady_clock (fl_take's stamps; the state's adm_queued_at)
#include <cstddef>      // size_t
#include <cstdint>      // int64_t (the state's figures)
#include <cstdio>       // std::fprintf/stderr (the fast-lane decision + SAGUARO_FAST_LANE lines)
#include <functional>   // std::function (the state's injected readers)
#include <map>          // std::map (the state's fl_fixed_ms)
#include <memory>       // std::unique_ptr (the state's bslot_ss / slot_mtp)
#include <string>       // std::string (the line)
#include <utility>      // std::move (the lane's checkpoints)
#include <vector>       // std::vector (the state's tables)

namespace strata::serve {

/// The three SAGUARO_BATCH_READS_DECODE_* figures (the map's C5: the reads land in the unit's .cpp under src/ -
/// src/serve/read_beat.cpp - never in this header): br_env_ms there reads them, bounded exactly as the base's
/// lambda bounded them (SHARE capped at 0.9, the defaults 4000/10000 ms).  Extern here (the unit-9 split): the
/// turn machine that reads them - adm_multi_run's br_tick, the map's R73 - stays in generate.cpp's main().
extern const double br_dec_share;
extern const double br_dec_max_ms;
extern const double br_dec_drain_ms;

/// The decode-turn gate (the map's "br_gate (strata::program::BrGate)"): moved with the unit, defined in
/// read_beat.cpp; its only driver - adm_multi_run's turn machine - stays in generate.cpp and calls through
/// qualified.  live/turn/holds, parked-stage count; signalled, not polled (B1).
extern strata::program::BrGate br_gate;

/// The explicit state for the moved read-beat: the map's sketch (bs, adm_stop_of/adm_paused/adm_reading,
/// fast_lane_max (R32), grouped/stage_serving/stage_split_only (R28/R86)) plus every other local the region's
/// [&] captured - unit 15's parse state (the C6 seam), the Options fields, the injected generate.cpp-local
/// callables, the drive's expert-cache figures.  Built in main() where the region's lambdas were; the
/// references bind the same locals the captures had, seeing every later mutation, as the captures did.  Slot,
/// Part and Turn are generate.cpp's main()-local element types (BSlot - R51; PfPart - R37's construction;
/// TurnHold - the turn holds), so the struct and fl_take below are templates over them and instantiate in
/// generate.cpp's TU.
template <class Slot, class Part, class Turn>
struct ReadBeatState {
    // ---- the map's sketch: the lane's guards (R32's cap; R28/R86's stage-serving mode)
    const int64_t& fast_lane_max;                          ///< SAGUARO_FAST_LANE_MAX's resolved cap (R32)
    const bool& grouped;                                   ///< o.batch > 0 && o.batch_groups > 1 && !stages.empty() (R28)
    bool& stage_serving;                                   ///< the stages' threads capture windows themselves (R28/R86)
    const bool& stage_split_only;                          ///< SAGUARO_STAGE_SERVE=split (R28/R86)

    // ---- unit 15's seam (the map's C6): the parse fl_take runs its line through
    const AdmissionParseState<Slot, Part>& adm_state;      ///< admission_parse_state: the parse's state (unit 15)

    // ---- the slots and their admission state (the map's sketch)
    std::vector<Slot>& bs;                                 ///< the batch slots (Slot is main()-local - R51)
    const std::vector<std::atomic<bool>*>& adm_stop_of;    ///< SAGUARO_SLOT_ADMIT_MULTI: a slot's queued read's stop flag
    const std::vector<char>& adm_paused;                   ///< its queued read is paused at a chunk boundary
    const int& adm_reading;                                ///< the slot whose prompt is being read (-1: none)
    const std::vector<char>& adm_cancel;                   ///< its BSTOP cancelled the queued read
    const std::vector<char>& adm_mtp_ready;                ///< --batch-mtp: the slot drafter's prompt pass reserved
    std::vector<char>& adm_queued;                         ///< a slot's admission is queued (the lane clears it)

    // ---- the Options fields (Options is generate.cpp's file-local type - the fields ride, as unit 15's did)
    const int64_t& max_context;                            ///< o.max_context (the lane's length bound)
    const int& prompt_cache;                               ///< o.prompt_cache (the same-conversation test)

    // ---- the vocabulary + the live session's state
    const int64_t& n_vocab;                                ///< the vocabulary's size (the ids' bound)
    const bool& nan_flush;                                 ///< the live session flushed on NaN (the same-conversation test)

    // ---- the injected generate.cpp-local callables (the unit-7 pattern)
    std::function<strata::program::admit_reuse::Source(const std::vector<int64_t>&, const std::vector<strata::core::ConversationImageKey>&, bool, int, bool)> adm_deepest_slot;   ///< R69's: the deepest state this prompt may continue from (the P125v test; the pictures' keys - empty: a text request, which takes nothing from a picture slot; the last argument is the request's own cvec - PLAN-slot-cvec-honour)
    const bool& yarn_rows;                                 ///< SAGUARO_YARN_ELASTIC: the conversation's rows move to plain (adm_deepest_slot's yarn_plain)
    const int64_t& yarn_thr;                               ///< the original context's length (the same test's bound)
    std::function<int(int, int64_t, bool, const std::function<bool(size_t)>&, int64_t)> slot_fit;   ///< R55's: back the slot for the whole read now (efit_on)
    std::function<bool(int, bool, const std::vector<int32_t>&, bool, const char*, bool, bool, bool, bool, int*)> persist_slot;   ///< R64's: save the slot's conversation (the lane's `light`; the call passes the lambda's defaults explicitly)
    std::function<strata::core::Verifier&(int)> stage_verifier;   ///< the seat's: stage k's verifier (k == 0: CUDA0's)
    std::function<bool(std::string&)> mtp_pass_idle;       ///< R32's: the drafter's prompt pass is idle (batch_mtp)
    std::function<void(int, int, int)> slot_turbo;         ///< R50's: the slot's turbo state (its prompt is read through the windows)
    std::function<void(int, const std::vector<float>&)> slot_bias_set;   ///< the seat's: the slot's batch-logit-bias row, set beside its sampling (the request's own bias rides into the slot)

    // ---- the fast-lane's measured figures (the read-stall fallback)
    const std::map<int64_t, std::pair<double, int64_t>>& fl_fixed_ms;   ///< 64K context -> (EWMA prompt-path fixed ms, samples)
    const bool& fl_adaptive;                               ///< SAGUARO_FAST_LANE_ADAPTIVE (static in main)
    const int64_t& fl_adaptive_max;                        ///< the adaptive extension's bound (static in main)
    const double& fl_lane_row_ms;                          ///< EWMA of a lane read's ms per row

    const bool& efit_on;                                   ///< elastic VRAM ring OR elastic host copies (the slot_fit arm)

    // ---- the slot's sessions, its drafter, its turn holds, its checkpoints, the stall detector
    const std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss;   ///< each stage's per-slot session (the slot's state from the held prefix)
    const strata::core::ModelGeometry& g;                  ///< the model's geometry (session_zero)
    const bool& batch_mtp;                                 ///< one MTP proposal per batch slot
    const std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp;   ///< the slots' MTP drafters
    std::vector<Turn>& turn_slot;                          ///< the slots' turn holds (the lane read rewrites the slot)
    strata::conv::CheckpointPool& ckpt_pool;               ///< the checkpoint pool (the lane's kept checkpoints)
    strata::obs::BatchStallWatch& stall_watch;             ///< PLAN gate-read-stall (a): an answer admitted while idle restarts the gap

    // ---- the drive's figures, the pipelined rows, CUDA0's verifier, the queue stamps
    const strata::core::ExpertDispatch& dispatch;          ///< drive.d: the request's own expert-cache figures
    const int64_t& pipe_rows;                              ///< the pipelined groups' rows, never reset
    strata::core::Verifier& ver;                           ///< CUDA0's verifier (the slot's sampling)
    const std::vector<std::chrono::steady_clock::time_point>& adm_queued_at;   ///< when each slot's read queued (the lane's adm stamp)
};

/// The fast lane (the map's R72: fl_take - a BGEN read beside the slots, its mark taken off).  The moved
/// lambda's [&] captures are the state's references; the body is the region's own, statements and order and
/// arguments included (REPORT-p4-unit-16.md lists every rewritten line).
// SAGUARO_FAST_LANE: a BGEN read beside the slots (its mark taken off) with at most SAGUARO_FAST_LANE_MAX tokens to
// read goes through its group's windows (fast_lane.hpp).  Set up here, on this thread, with nothing waited for but
// what writes this idle slot: no drain, no queued read (slot_fit's room-making falls back instead), no device sync
// (its old conversation saved beside the groups in flight, persist_slot's `light`).  false: not a lane read, the
// line goes the queued way untouched (nothing of the slot changed).
// `ctl`: the server waits for this read on the control lines
template <class Slot, class Part, class Turn>
bool fl_take(const ReadBeatState<Slot, Part, Turn>& st, const std::string& l, bool ctl) {
    // (SAGUARO_STAGE_SERVE=split: the stages' threads capture windows themselves; the narrowed syncs of the save
    // are only safe when this thread is the only one that captures on the windows' streams)
    if (st.fast_lane_max <= 0 || (st.grouped && !st.stage_serving) || st.stage_split_only) return false;
    strata::serve::AdmReq r;
    if (!adm_parse(st.adm_state, l, r) || r.slot < 0 || r.slot >= (int) st.bs.size() || !r.bias_err.empty() || r.ids.empty()) return false;
    // PLAN-slot-cvec-honour: a vector-off request (or any request while one runs) never takes the lane -
    // its read must go through the admission's own toggle, alone on the engine.
    if (strata::kernels::cvec().loaded() && (st.adm_state.cvec_off_b >= 0 || !r.cvec)) return false;
    const int b = r.slot;
    Slot& sl = st.bs[(size_t) b];
    const int64_t n = (int64_t) r.ids.size();
    if (sl.active || sl.reading || st.adm_stop_of[(size_t) b] != nullptr || st.adm_paused[(size_t) b] || st.adm_reading == b ||
        st.adm_cancel[(size_t) b] || (st.grouped && !st.adm_mtp_ready[(size_t) b]))
        return false;
    if (n + r.max_new + 8 > st.max_context) return false;   // (refused the queued way)
    for (int64_t t : r.ids)
        if (t < 0 || t >= st.n_vocab) return false;
    const auto t0 = std::chrono::steady_clock::now();
    auto pre = [&](const std::vector<int32_t>& p) {
        const int64_t L = (int64_t) p.size();
        if (L < 1 || L > n - 1) return false;
        for (int64_t i = 0; i < L; ++i)
            if (p[(size_t) i] != (int32_t) r.ids[(size_t) i]) return false;
        return true;
    };
    // A picture chat: when its slot holds everything up to the new tokens and those are text.  The slot's positions are
    // then the ones this read needs (its cells, then text at cell + delta), and no picture row is read.  With the
    // server's keys only: a mark is then the picture's whole key.
    std::vector<strata::core::ConversationImageKey> pics;
    if (r.img) {
        const int64_t held = (int64_t) sl.ids.size();
        if (r.img_keys.empty() || !sl.img || !sl.cached || !strata::kernels::slot_rope_enabled() || !pre(sl.ids) ||
            !strata::program::fast_lane::eligible_len(n, held, st.fast_lane_max) ||
            std::find(r.ids.begin() + held, r.ids.end(), (int64_t) strata::serve::kImagePad) != r.ids.end())
            return false;
        const auto rope = strata::kernels::slot_rope_get(b);
        std::vector<strata::core::ConversationImageKey> marks;
        int64_t delta = 0;
        if (rope == nullptr || (int64_t) rope->thw.size() > held * 3 ||
            !strata::program::read_picture_marks(r.emb, std::vector<int32_t>(r.ids.begin(), r.ids.end()),
                                                 strata::serve::kImagePad, r.img_keys, marks, &delta) ||
            marks.size() != r.img_keys.size() || marks != sl.pic_marks || rope->delta != delta)
            return false;
        pics = sl.imgs;
    }
    const auto own_pics = [&](const strata::conv::ConvCheckpoint& c) {
        return strata::program::admit_pics::state_matches(c.imgs, pics, (int64_t) c.ids.size());
    };
    int64_t resume = 0;
    const bool same_conv = st.prompt_cache > 0 && !st.nan_flush && !sl.tainted && sl.img == r.img && sl.cvec == r.cvec;   // (PLAN-slot-cvec-honour: the request's own state)
    if (same_conv) {
        if (sl.cached && pre(sl.ids)) resume = (int64_t) sl.ids.size();
        for (const strata::conv::ConvCheckpoint& c : sl.checks) {
            if (!own_pics(c) || !pre(c.ids)) continue;
            if ((int64_t) c.ids.size() > resume) return false;   // (a turn checkpoint to restore: the queued way)
        }
    }
    if (r.img && resume == 0) return false;
    // P125v: another idle slot holds more of this prompt than the slot itself does: the queued way, which
    // copies it over into this slot before its read (the lane reads straight through the windows from what
    // this slot holds and would read those tokens again).
    if (st.adm_deepest_slot(r.ids, pics, st.yarn_rows && n <= st.yarn_thr, b, r.cvec).tokens > resume) return false;
    if (!strata::program::fast_lane::eligible_len(n, resume, st.fast_lane_max)) {
        // context-aware fast-lane limit (read-stall fallback): past SAGUARO_FAST_LANE_MAX, this read still
        // goes by lane while its rows on the lane's measured row cost stay under the prompt path's measured
        // fixed cost at this context; every such decision is logged.  SAGUARO_FAST_LANE_ADAPTIVE=0: off.
        const int64_t fl_rows = n - 1 - resume;
        const auto fit = st.fl_fixed_ms.find(n >> 16);
        const double fl_fixed = fit != st.fl_fixed_ms.end() && fit->second.first > 0.0 && fit->second.second > 0
                                    ? fit->second.first : 0.0;
        const bool fl_extend = st.fl_adaptive && fl_rows > st.fast_lane_max && fl_rows <= st.fl_adaptive_max &&
                               st.fl_lane_row_ms > 0.0 && fl_fixed > 0.0 && fl_rows * st.fl_lane_row_ms < fl_fixed;
        if (st.fl_adaptive && fl_rows > st.fast_lane_max && st.fl_adaptive_max > st.fast_lane_max)
            std::fprintf(stderr, "saguaro batch: slot %d: fast-lane decision: %lld rows x %.1f ms/row vs %.0f ms "
                                 "prompt-path fixed cost measured at %lldK context: %s\n", b, (long long) fl_rows,
                         st.fl_lane_row_ms, fl_fixed, (long long) (n >> 16), fl_extend ? "the lane" : "the queued way");
        if (!fl_extend) return false;
    }
    if (st.efit_on) {   // backed for the whole read now, or the queued way (which may make room)
        const std::function<bool(size_t)> busy = [](size_t) { return false; };
        if (st.slot_fit(b, n + 1 + strata::kernels::kVerifyMaxT, false, busy, 0) != 0) return false;
    }
    std::vector<int32_t> ids(r.ids.begin(), r.ids.end());
    // A checkpoint prefix is not a continuation: `ids` may diverge just past it (a shared opening), and
    // the read then overwrites the held tail.  Persist whenever `ids` does not continue what the slot holds;
    // a failed light save falls back to the queued way, which persists again.
    if (sl.cached && !strata::program::slot_ids_continue(ids, sl.ids) &&
        !st.persist_slot(b, false, ids, false, "a fast-lane read takes it", true, true, false, false, nullptr))
        return false;
    st.adm_queued[(size_t) b] = 0;
    // its state from the held prefix (or zero), queued on its stages' window streams: before its first window there
    for (size_t k = 0; k < st.bslot_ss.size(); ++k) {
        strata::core::Verifier& vk = st.stage_verifier((int) k);
        strata::core::SessionState& x = *st.bslot_ss[k][(size_t) b];
        if (resume == 0) {
            const strata::core::OnDevice on(vk.device());
            strata::core::session_zero(x, st.g, nullptr, (void*) vk.stream());
        }
        strata::core::model_step().window_kv_take(&x, n + 1);   // (Metal: its K/V trimmed to this conversation at its first window)
        if (k == 0) {
            x.ple_prev[0] = resume >= 2 ? ids[(size_t) resume - 2] : -1;
            x.ple_prev[1] = resume >= 1 ? ids[(size_t) resume - 1] : -1;
        }
    }
    if (st.batch_mtp) {   // the drafter's K/V below `resume` is what it held (stale is allowed), as the set-up thread's
        strata::core::MtpDrafter& dr = *st.slot_mtp[(size_t) b];
        const strata::core::OnDevice on(dr.device());
        std::string e;
        if (!dr.idle(e) || !st.mtp_pass_idle(e)) {
            strata::platform::protocol_printf("ERR batch MTP slot %d: %s\n", b, e.c_str());
            return false;
        }
        if (resume > 0) dr.kv_restore(resume);
        dr.set_prompt_len(n);
    }
    if (resume <= 0) { st.turn_slot[(size_t) b].reset(); st.turn_slot[(size_t) b].adopt_clear(); }   // (the lane read; PLAN-p124a2: a restart rewrites the slot)
    else st.turn_slot[(size_t) b].begin(resume);
    // the checkpoints this prompt continues stay the slot's: the resume point of its turn saves and parks (a
    // thinking continuation's lane read used to leave the slot none, so its file could not resume the next turn)
    std::vector<strata::conv::ConvCheckpoint> lane_kept;
    for (strata::conv::ConvCheckpoint& c : sl.checks)
        if (same_conv && own_pics(c) && pre(c.ids)) lane_kept.push_back(std::move(c));
        else if (st.ckpt_pool.on()) st.ckpt_pool.give(std::move(c));
    std::vector<strata::core::ConversationImageKey> marks = r.img ? std::move(sl.pic_marks) : std::vector<strata::core::ConversationImageKey>{};
    sl = Slot{};
    sl.checks = std::move(lane_kept);
    sl.img = r.img;
    sl.imgs = std::move(pics);
    sl.pic_marks = std::move(marks);
    if (!r.img) strata::kernels::slot_rope_set(b, nullptr);   // text: the identity
    // PLAN gate-read-stall (a): an answer admitted while the engine was idle restarts the detector's gap (CORRECTION 12-08 13:10).
    st.stall_watch.answer_admitted(std::chrono::steady_clock::now(), !(st.stall_watch.decoding && st.stall_watch.decoding()));
    sl.active = true;
    sl.cache0 = st.dispatch.cache_hits;   // the request's own expert-cache figures (the tail of its BDONE)
    sl.look0 = st.dispatch.cache_hits + st.dispatch.cache_admitted + st.dispatch.cache_refused;
    sl.lane = true;
    sl.lane_ctl = ctl;
    sl.lane_ids = std::move(ids);
    sl.p = resume;
    sl.x = sl.lane_ids[(size_t) resume];
    sl.ids.assign(sl.lane_ids.begin(), sl.lane_ids.begin() + resume);
    sl.max_new = r.max_new;
    sl.turbo = r.turbo;
    sl.rank = r.rank;   // P5 item 4 (SCHED-4): the request's rank rides into its decode windows
    st.slot_turbo(b, 0, 0);   // (its prompt is read through the windows: exact; the drop starts with its reply)
    sl.t0 = std::chrono::steady_clock::now();
    sl.cvec = r.cvec;   // (PLAN-slot-cvec-honour: the lane reads through the windows with the flag as it stands - the request's own state)
    sl.adm_log = true;
    sl.adm_t0 = ctl ? t0 : st.adm_queued_at[(size_t) b];
    sl.adm_wait_ms = std::chrono::duration<double, std::milli>(t0 - sl.adm_t0).count();
    sl.adm_tokens = n;
    sl.adm_reused = resume;
    sl.lane_t0 = sl.t0;
    sl.lane_rows0 = st.pipe_rows;
    sl.lane_resume = resume;
    sl.lane_wait_ms = std::chrono::duration<double, std::milli>(sl.t0 - t0).count();
    st.ver.set_slot_sampling(b, r.sp);
    st.slot_bias_set(b, r.bias);   // batch-logit-bias: its bias (empty clears the last request's)
    std::fprintf(stderr, "saguaro batch: slot %d: SAGUARO_FAST_LANE: %lld prompt tokens (%lld held) read through its "
                         "group's windows; set up in %.0f ms\n", b, (long long) n, (long long) resume, sl.lane_wait_ms);
    return true;
}

}  // namespace strata::serve