// include/saguaro_qfn/serve/admission_parse.hpp - the admission line parse that lived in generate.cpp's main()
// (P4 item 1's fifteenth unit: the map's R67 - serve/'s line parse, M6's seam: cy_yield_line through
// lent_reaches, the AdmReq struct and adm_parse the whole admission path parses through).
//
// Moved from engines/qfn/src/program/generate.cpp (PLAN-p4-unit-15; ref/REPORT-p4-split-map-3.md section 7's
// Unit 15).  generate.cpp includes this and calls through.  Device: none (the map's dev=0) - the moved code is
// line parsing, the placement's bookkeeping and the pool share's arming; Env: none (the map's env=0 - no
// ledger movement).
//
// The moved lambdas captured main()'s locals by [&]; the explicit state struct below is what the move carries
// (the unit-5/6/7/12 pattern): every reference binds the same main() local the capture had, seeing every later
// write, as the capture did.  Three seams the map's own notes name:
//   - the stdin queue (R47's StdinShared stays in main - the map's "stdin-queue seam"): the state carries the
//     queue (in_lines) and the two StdinShared members the moved bodies touch (vlen_cmd - cy_yield_line reads
//     it; live_mu/live - conv_place's paul-oom-140b6 snapshot), all standard types, so the unit never names
//     R47's type;
//   - the GpuStage barrier (the map's section 10 Q1 - the type stays in generate.cpp until the
//     model/+experts/+exec split moves it; unit 13's SplitSearchState carried the same one field the same way):
//     read_share_set writes each stage's prompt path, so the state carries a stages[i]->sp accessor and the
//     stage count as a value (GroupPolicy's later_stages pattern);
//   - generate.cpp's readers the moved bodies call (parse_i64_list - R13, strata::config's since the map's M1;
//     slot_waits, lend_want, stage_covers, batch_on, pipe_inflight - main()'s own closures): they ride in the struct as
//     std::function members + a reference, one indirection later (the unit-7 pattern).
//
// BSlot (R51 - the map's 4.1 split, a later unit) and PfPart (R37's construction) are main()-local types, so
// the state is templated on the element types and the unit's twelve functions are header-inline templates:
// the bodies instantiate in generate.cpp's TU - the one that can name BSlot and PfPart (a separate TU cannot,
// and an explicit instantiation there could not name them either; REPORT-p4-unit-15.md section 2).  The
// bodies' statements, order and arguments are the moved ones; only the capture reads go through the struct.
// The content below keeps the region's own order (cy_yield_line, AdmReq, adm_parse, ... lent_reaches), so the
// verbatim check is a pure subsequence (REPORT-p4-unit-15.md section 2).
//
// NOT a CPU-only unit: read_share_set calls Prefill::set_cpu_pool, whose header reaches <cuda_runtime.h>
// (prefill.hpp -> session.hpp - the coupling REPORT-p4-unit-1.md section 2 names, the strata_mem note in
// engines/qfn/CMakeLists.txt) - so the library joins the GPU gate beside strata_mem and the Metal build
// compiles the seat file under metal_compat (engines/qfn/metal/CMakeLists.txt's host list).  The map's
// "GPU owed: none" is about correctness (nothing numerical or device-side moved); the platform-build
// confirmations this host cannot run are listed in REPORT-p4-unit-15.md.
#pragma once

#include "saguaro_qfn/core/logit_bias.hpp"   // batch-logit-bias: strata::core::parse_slot_logit_bias (adm_parse's logit_bias key)
#include "saguaro_qfn/kernels/cvec.hpp"       // PLAN-slot-cvec-honour: strata::kernels::cvec() (adm_parse's cvec key, adm_decide's reservation)
#include "saguaro_qfn/kernels/sampler.hpp"     // strata::kernels::SamplerParams (AdmReq's sp), kSampleTempFloor
#include "saguaro_qfn/platform/protocol_out.hpp"   // strata::platform::protocol_printf (the BQ / BPLACE lines)
#include "saguaro_qfn/prefill/prefill.hpp"     // strata::prefill::Prefill (read_share_set's set_cpu_pool)
#include "saguaro_qfn/program/admit_pics.hpp"      // which slots a picture request may be drawn to (conv_place)
#include "saguaro_qfn/program/conv_identity.hpp"   // PLAN-p5-conv-identity item 5: the placement (conv_place)
#include "saguaro_qfn/program/picture_keys.hpp"    // a picture request's keys (conv_place)
#include "saguaro_qfn/program/vlen_preempt.hpp"   // the pending lend / reclaim's interrupt (cy_yield_line)
#include "saguaro_qfn/sched/group_policy.hpp"  // strata::sched::prompt_pool_of (read_share_set)
#include "saguaro_qfn/spec/controller.hpp"     // strata::spec::kRankMin/kRankMax/kRankDefault (AdmReq's rank)
#include "saguaro_qfn/turbo/registry.hpp"      // strata::turbo::Turbo, turbo_key (AdmReq's turbo; the two parsers)

#include <algorithm>    // std::clamp/std::max/std::min (adm_parse's sampling keys, conv_place's hist_len)
#include <atomic>       // std::atomic (the state's vlen_cmd / adm_stop / adm_stop_of elements)
#include <chrono>       // std::chrono::steady_clock (the state's adm_queued_at; adm_decide's queue stamp)
#include <cstddef>      // size_t
#include <cstdint>      // int32_t/int64_t/uint64_t (the state's figures)
#include <cstdio>       // std::fprintf/stderr (the conv_place sayings, adm_decide's trace line)
#include <cstdlib>      // std::strtol/strtoll/strtoull/strtof/atoi (the two parsers)
#include <deque>        // std::deque (the state's in_lines)
#include <functional>   // std::function (the state's injected readers; ShareScope's set)
#include <mutex>        // std::mutex (the state's live_mu)
#include <string>       // std::string (the lines, AdmReq's emb)
#include <utility>      // std::move (ShareScope's constructor)
#include <vector>       // std::vector (the state's tables)

namespace strata::serve {

/// The explicit state for the moved admission parse: the map's sketch (in_shared/in_lines, vlen_pending /
/// vlen_reclaim_pending, bs, the adm_* slot state) plus every other local the region's [&] captured - the
/// Options fields (Options was generate.cpp's file-local type when this state landed - strata::config's since the
/// map's M1 - so the fields ride, as GroupPolicy does), the
/// conversation table and its clock, the read-share state, the loan-coverage readers and the injected
/// generate.cpp-local callables.  Built in main() where the region's lambdas were; the references bind the
/// same locals the captures had, seeing every later mutation, as the captures did.  Slot and Part are
/// generate.cpp's main()-local element types (BSlot - R51; PfPart - R37's construction), so the struct and
/// the twelve functions below are templates over them and instantiate in generate.cpp's TU.
template <class Slot, class Part>
struct AdmissionParseState {
    // ---- the stdin queue's seam (R47's StdinShared stays in main - the map's "stdin-queue seam")
    std::deque<std::string>& in_lines;                    ///< in_shared->lines: the queued stdin lines (adm_lines erases from it)
    std::atomic<int>& vlen_cmd;                           ///< in_shared->vlen_cmd: the stdin reader's VLEND/VRECLAIM command (cy_yield_line)
    std::mutex& live_mu;                                  ///< in_shared->live_mu: conv_place's live-snapshot lock
    std::vector<std::vector<int32_t>>& live;              ///< in_shared->live: what each slot held at the last placement (paul-oom-140b6)

    // ---- the map's sketch: the pending lend / reclaim (cy_yield_line's interrupt)
    const bool& vlen_pending;                             ///< a VLEND still awaits its VLENT / ERR VLEND
    const bool& vlen_reclaim_pending;                     ///< a VRECLAIM answered; its take-back goes on in the loop

    // ---- the slots (BSlot is main()-local - R51, the map's 4.1 split - so the state is templated on it)
    std::vector<Slot>& bs;                                ///< the batch slots (adm_bstop stops one; conv_place views them)
    const std::vector<uint64_t>& slot_used;               ///< each slot's last use (conv_place's LRU view)
    const std::function<bool(int)>& slot_waits;           ///< a read is queued, held or prepared for the slot (conv_place's busy)

    // ---- the Options fields (Options was generate.cpp's file-local type when this state landed - strata::config's
    // since the map's M1 - the fields ride, as GroupPolicy does)
    const int& batch_groups;                              ///< o.batch_groups: conv_place's groups (validated there)
    const bool& prefill_head_alias;                       ///< o.prefill_head_alias: adm_lend_covers/lent_reaches' alias arm

    // ---- the conversation table and its clock (conv_place)
    strata::program::conv_identity::Table& conv_table;    ///< the conversation table (note()s the placement)
    uint64_t& conv_stamp;                                 ///< the table's and the slots' LRU clock (++conv_stamp)

    const bool& trace;                                    ///< SAGUARO_TRACE: adm_decide's BGEN trace line

    // ---- the adm_* slot state (the map's sketch)
    std::vector<char>& adm_queued;                        ///< a slot's admission is queued (adm_decide sets it)
    std::vector<char>& adm_cancel;                        ///< its BSTOP cancelled the queued read (adm_bstop sets it)
    const std::vector<char>& adm_paused;                  ///< its queued read is paused at a chunk boundary (the pump writes it)
    std::vector<int64_t>& adm_queued_len;                 ///< its prompt's length (the shorter-first test)
    std::vector<std::chrono::steady_clock::time_point>& adm_queued_at;   ///< when it queued (adm_decide stamps it)
    const int& adm_reading;                               ///< the slot whose prompt is being read (-1: none)
    const std::vector<std::atomic<bool>*>& adm_stop_of;   ///< SAGUARO_SLOT_ADMIT_MULTI: a slot's queued read's stop flag
    std::atomic<bool>& adm_stop;                          ///< the read beside the slots' stop flag

    // ---- the read share (read_share_set / read_share_now)
    const bool& rt_share;                                 ///< SAGUARO_SHORT_READS beside --batch (armed once, read here)
    bool& share_live;                                     ///< a read holds the pools (read_share_set writes it)
    const bool& share_block;                              ///< a run of queued reads (SAGUARO_SLOT_ADMIT_MULTI) is under way - the declaration stays in main (adm_multi_run writes it)
    const strata::sched::PromptPoolState& prompt_pool_state;   ///< the prompt pools (prompt_pool_of)
    strata::prefill::Prefill& sp;                         ///< CUDA0's prompt path (read_share_set arms its pool)
    std::function<strata::prefill::Prefill&(size_t)> stage_sp;   ///< stages[i]->sp: the GpuStage barrier's one field read_share_set writes (the type stays in generate.cpp until the map's model/+experts/+exec split moves it)
    int stage_count;                                      ///< (int) stages.size(): the stages after CUDA0 (GroupPolicy's later_stages pattern)
    std::function<bool()> batch_on;                       ///< a slot decodes (never reassigned - the copy calls the same code the capture called)
    std::function<bool()> pipe_inflight;                  ///< a window or read in flight (never reassigned)

    // ---- the loan coverage (adm_lend_covers / lent_reaches): PfPart is main()-local (R37's construction)
    const std::vector<Part>& pf_parts;                    ///< the prompt path's loan parts
    std::function<bool(const Part&, int64_t, const strata::core::SessionState*)> stage_covers;   ///< a participant's K/V staging covers reads reaching `reach`
    std::function<int64_t(int64_t)> lend_want;            ///< the slots `tokens` batched prompt tokens need

    // ---- generate.cpp's reader the moved parse calls (R13 - injected per the unit-7 pattern; strata::config's
    // since the map's M1, external linkage - generate.cpp injects it exactly as it injected the anon-namespace one)
    std::function<bool(const char*, std::vector<int64_t>&, std::string&)> parse_i64_list;   ///< the id list's parse (generate.cpp injects it)

    // ---- batch-logit-bias + PLAN-slot-cvec-honour (int-14l: their parse/decide changes onto the moved region)
    const int64_t& n_vocab;                               ///< the verifier's vocabulary (output.weight's rows): logit_bias's bound
    int& cvec_off_b;                                      ///< the slot running a cvec=0 request alone (-1: none) - adm_decide reserves it
    std::function<bool()> cvec_quiet;                     ///< the engine is quiet enough for a cvec=0 reservation (main()'s own closure)

    // ---- P4 (SAGUARO_PRIORITY_READS): the queued admission's prio= level (adm_decide sets it; -1: none sent)
    std::vector<int>& adm_queued_prio;
};

/// Whether the line waiting first yields the step: a pending lend / reclaim pre-empts, else a waiting BGEN/GEN
/// text request does (the moved cy_yield_line, verbatim modulo the state reads; the region's own comment -
/// "(in_mu held) the line waiting first ..." - stays in main() at the region's seat, past the map's R66/R67
/// cut, REPORT-p4-unit-15.md section 2).
template <class Slot, class Part>
bool cy_yield_line(const AdmissionParseState<Slot, Part>& st) {
    // (a reclaim interrupts once, as a command: its take-back waits for the loan these reads hold, so they go on first)
    if (strata::program::vlen_preempt::yields_line(st.vlen_pending,
                                                   st.vlen_cmd.load(std::memory_order_acquire) != 0))
        return true;
    if (st.in_lines.empty()) return false;
    const std::string& l = st.in_lines.front();
    return l.rfind("\x02" "BGEN ", 0) == 0 || l.rfind("GEN ", 0) == 0;
}

/// The admission request: one BGEN/BGENI line parsed (adm_parse), the slot it names, its keys and its ids -
/// the intake seam the whole admission path parses through (the map: consumed by R69/R70/R72/R73/R74/R76).
/// The moved struct, verbatim.
struct AdmReq {
    int slot = -1;
    long long max_new = 0;
    bool img = false, ckpt = true;
    // batch-logit-bias: the request's logit_bias= key, dense over the vocabulary (-inf a ban; empty: none) -
    // set on the slot's verifier beside its sampling (set_slot_logit_bias).  bias_err: the key was refused
    // (a bad id or value, a duplicate, or more entries than the vocabulary): the BGEN is refused with it, never admitted
    std::vector<float> bias;
    std::string bias_err;
    // PLAN-slot-cvec-honour (review F1): the request's control vector state (the cvec=0|1 key),
    // normalized at the parse: an engine without a loaded vector reads every request as on (the
    // state its conversations were all read with), as the main path's want_cvec does; a loaded
    // one keeps the request's 0, which adm_decide reserves the engine for.
    bool cvec = true;
    // BGENI: the embeddings file's path (the first token without an '=' after the keys, as GENI takes it)
    // and #2228's per-picture keys from the server, in prompt order (a picture is its key and its grid)
    std::string emb;
    std::vector<uint64_t> img_keys;
    strata::kernels::SamplerParams sp;
    std::vector<int64_t> ids;
    strata::turbo::Turbo turbo;
    int rank = strata::spec::kRankDefault;   // P5 item 4 (SCHED-4): the request's rank 0-9 (rank=N key;
                                             // absent = the default 5, outside 0-9 reads as the default)
    // P4 (SAGUARO_PRIORITY_READS): the request's queue level, prio=0|1|2 (low, normal, high); -1 = none sent
    // (the switch off: the read schedules exactly as before)
    int prio = -1;
};

inline constexpr int32_t kImagePad = 248056;   // qwen4exp.ple.image_token_id

/// The img_keys= key (#2228): hex, comma separated; empty when it is malformed.
inline void parse_img_keys(const char* q, std::vector<uint64_t>& out) {
    out.clear();
    while (*q != '\0') {
        char* qe = nullptr;
        const unsigned long long v = std::strtoull(q, &qe, 16);
        if (qe == q || (*qe != ',' && *qe != '\0')) { out.clear(); return; }
        out.push_back((uint64_t) v);
        q = *qe == ',' ? qe + 1 : qe;
    }
}

/// One BGEN/BGENI line parsed into its AdmReq (the moved adm_parse, verbatim modulo the state reads): the
/// slot + max_new, the request path's keys (the sampling ones; the rest are its own), the BGENI embeddings
/// path and the id list.  false: not our line, or one this cannot parse.
// want_bias false: the logit_bias key is skipped, not parsed (r.bias empty, r.bias_err empty) - for a scan over
// lines adm_decide already took (marked \x01: their key parsed then), so a 100K-entry ban (~5 ms a parse,
// slot_logit_bias_test) is not parsed again at every scan
template <class Slot, class Part>
bool adm_parse(const AdmissionParseState<Slot, Part>& st, const std::string& l, AdmReq& r, bool want_bias = true) {
    r.img = l.rfind("BGENI ", 0) == 0;
    if (!r.img && l.rfind("BGEN ", 0) != 0) return false;
    char* e1 = nullptr;
    r.slot = (int) std::strtol(l.c_str() + (r.img ? 6 : 5), &e1, 10);
    char* e = nullptr;
    r.max_new = std::strtoll(e1, &e, 10);
    if (e == e1) return false;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f, rep = 1.0f, freq = 0.0f, pres = 0.0f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    for (;;) {   // the request path's keys (the sampling ones; the rest are its own)
        while (*e == ' ') ++e;
        const char* start = e;
        while (*e != '\0' && *e != ' ') ++e;
        if (e == start) break;
        const std::string tok(start, (size_t) (e - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) { e = const_cast<char*>(start); break; }
        const std::string key = tok.substr(0, eq);
        const char* val = tok.c_str() + eq + 1;
        const float fv = std::strtof(val, nullptr);
        // (pin= and loop_*= are the main context's - its pinned checkpoint, the Looped adapter, which --serve
        // never loads: a slot reads past them)
        if (key == "logit_bias") {
            if (want_bias && !strata::core::parse_slot_logit_bias(val, (int) st.n_vocab, r.bias, r.bias_err) && r.bias_err.empty())
                r.bias_err = "invalid logit_bias";
        }
        // PLAN-slot-cvec-honour (review F1): cvec=0|1 - the request's control vector state, normalized
        // here (an engine without a loaded vector reads every request as on, as the main path's
        // want_cvec does); a 0 on a loaded one reserves the engine at adm_decide.
        else if (key == "cvec") r.cvec = !strata::kernels::cvec().loaded() || std::atoi(val) != 0;
        else if (key == "ckpt") r.ckpt = std::atoi(val) != 0;
        else if (key == "cont") { if (std::atoi(val) != 0) r.ckpt = false; }   // (no checkpoint: see req_cont)
        else if (key == "rank") {   // P5 item 4 (SCHED-4): the request's rank 0-9, for the slot's decode
            const int v = std::atoi(val);   // windows' plan (window_plan: the SCHED-6 share, the SCHED-8 pause)
            r.rank = (v >= strata::spec::kRankMin && v <= strata::spec::kRankMax) ? v
                                                                                  : strata::spec::kRankDefault;
        }
        else if (key == "prio") {   // P4: the queue level for the read scheduling (adm_find_short / the cut)
            const int v = std::atoi(val);
            r.prio = (v >= 0 && v <= 2) ? v : -1;
        }
        else if (key == "turbo_drop" || key == "turbo_skip") strata::turbo::turbo_key(r.turbo, key, val);
        else if (key == "temperature") temperature = fv;
        else if (key == "top_p") top_p = fv;
        else if (key == "top_k") top_k = std::atoi(val);
        else if (key == "min_p") min_p = fv;
        else if (key == "penalty_last_n") last_n = std::atoi(val);
        else if (key == "penalty_repeat") rep = fv;
        else if (key == "penalty_freq") freq = fv;
        else if (key == "penalty_present") pres = fv;
        else if (key == "seed") seed = std::strtoull(val, nullptr, 10);
        else if (key == "img_keys") parse_img_keys(val, r.img_keys);
    }
    if (r.img) {   // the embeddings file: the first token without an '=' (as GENI takes it)
        while (*e == ' ') ++e;
        const char* start = e;
        while (*e != '\0' && *e != ' ') ++e;
        if (e == start || std::string(start, (size_t) (e - start)).find('=') != std::string::npos) return false;
        r.emb.assign(start, (size_t) (e - start));
    }
    std::string pe;
    if (!st.parse_i64_list(e, r.ids, pe)) return false;
    r.sp.greedy = !(temperature > strata::kernels::kSampleTempFloor);   // #9485: NaN or subnormal is greedy
    r.sp.temperature = temperature;
    r.sp.top_p = top_p;
    r.sp.top_k = top_k;
    r.sp.seed = seed ? seed : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
    r.sp.min_p = std::clamp(min_p, 0.0f, 1.0f);
    r.sp.penalty_last_n = std::max(last_n, 0);
    r.sp.penalty_repeat = rep;
    r.sp.penalty_freq = freq;
    r.sp.penalty_present = pres;
    r.sp.counter = 0;
    return true;
}

// a BGEN as it comes: read into its slot or refused, answered with BQ; the line is marked with the answer
// (\x01 read, \x02 refused) for when its turn comes
// a slot decoding a conversation with pictures reads its positions from the vision table (mrope)
/// Whether a slot is decoding a conversation with pictures (the moved img_decoding, verbatim).
template <class Slot, class Part>
bool img_decoding(const AdmissionParseState<Slot, Part>& st) {
    for (const Slot& x : st.bs)
        if (x.active && x.img) return true;
    return false;
}

// PLAN-p5-conv-identity item 5 (LIFE-I5, LIFE-I6, SCHED-3; D-003): a BGEN/BGENI that names no slot - the
// engine places it.  The server sends the tokens, the rank and the conversation hint and never picks a row:
// the placement is conv_identity.hpp's decide() - pick_slot's order over the engine's own state, the driver
// half deleted with this - run here, at intake, and the line is rewritten into the old slot-named form so
// every consumer downstream (adm_decide's BQ answer, the fast lane, adm_run, the old way's GEN rewrite) is
// unchanged.  The placement is reported on BPLACE and said here (LIFE-I6), and the conversation's key is
// noted so the turn that continues it matches (the server's _conv_idle records the same key at the turn's
// end: the prompt minus the open reply's generation tail, the gt= the wire carries).  A line that names the
// slot is the old form's (tools/qwen4/restore_check.py and tools/test_bench.py send it): it is honoured as
// it is.  The disambiguation is the token after max_new's place: a plain integer is the old form's slot
// (BGEN <slot> <max_new> ...); a key (with '=') or the ids (commas within one token) is the engine-placed
// form's.  When every slot is busy the line goes on as BGEN -1, answered as today's busy slot is - BQ -1 0
// and the old way's ERR BGEN: - so the request waits, never a refusal (SCHED-3), and qfn_engine.py's #1994
// retry takes it.  A line this cannot parse is left as it is: the old way's own checks answer it, as they
// answer any malformed line today.
namespace ci = strata::program::conv_identity;
/// The conv-identity placement over strata::program::conv_identity (the moved conv_place, verbatim modulo
/// the state reads): a BGEN/BGENI that names no slot is placed here and rewritten into the old slot-named
/// form; BPLACE carries the placement, the table notes the conversation's key.
template <class Slot, class Part>
void conv_place(const AdmissionParseState<Slot, Part>& st, std::string& l) {
    const bool bimg = l.rfind("BGENI ", 0) == 0;
    if (!bimg && l.rfind("BGEN ", 0) != 0) return;
    const size_t pre = bimg ? 6 : 5;
    char* e1 = nullptr;
    const long long max_new = std::strtoll(l.c_str() + pre, &e1, 10);
    if (e1 == l.c_str() + pre || max_new < 1) return;   // no usable max_new: not ours (the old way's checks answer)
    const char* p = e1;
    while (*p == ' ') ++p;
    const char* q = p;
    while (*q != '\0' && *q != ' ') ++q;
    if (q > p) {   // the old form: a plain integer here is the slot the line names
        char* e2 = nullptr;
        std::strtoll(p, &e2, 10);
        if (e2 == q) return;
    }
    // the engine-placed form: BGEN[B I] <max_new> [keys] [embeddings] <ids>
    std::vector<int64_t> ids;
    std::string pe, emb;
    std::vector<uint64_t> img_keys;
    int64_t hint = 0, gt = 0;
    strata::turbo::Turbo tb;
    const char* e = e1;
    for (;;) {   // the keys (the request path's sampling keys; conv= and gt= are this plan's, the turbo
                 // ones the mode's - its caches never cross, D-034; the rest ride the line unchanged)
        while (*e == ' ') ++e;
        const char* start = e;
        while (*e != '\0' && *e != ' ') ++e;
        if (e == start) break;
        const std::string tok(start, (size_t) (e - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) { e = const_cast<char*>(start); break; }
        const std::string key = tok.substr(0, eq);
        const char* val = tok.c_str() + eq + 1;
        if (key == "conv") hint = std::strtoll(val, nullptr, 10);
        else if (key == "gt") gt = std::strtoll(val, nullptr, 10);
        else if (key == "img_keys") parse_img_keys(val, img_keys);
        else if (key == "turbo_drop" || key == "turbo_skip") strata::turbo::turbo_key(tb, key, val);
    }
    if (bimg) {   // the embeddings file: the first token without an '=' (as adm_parse takes it)
        while (*e == ' ') ++e;
        const char* start = e;
        while (*e != '\0' && *e != ' ') ++e;
        if (e == start || std::string(start, (size_t) (e - start)).find('=') != std::string::npos) return;
        emb.assign(start, (size_t) (e - start));
    }
    if (!st.parse_i64_list(e, ids, pe)) return;
    std::vector<int32_t> prompt(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) prompt[i] = (int32_t) ids[i];
    // the placement: the slots as they are (busy: a request is in it or reserved for it; held: the tokens
    // its sessions hold), the groups as the driver computes them from INFO's batch_groups (validated the
    // same way), keep as INFO says (slot_keep=1 is emitted unconditionally), admit as this engine runs
    int groups = st.batch_groups;
    if (groups < 1 || st.bs.empty() || (int) st.bs.size() % groups != 0) groups = 1;
    const int gsv = groups > 1 ? (int) st.bs.size() / groups : 0;
    std::vector<ci::SlotView> sv(st.bs.size());
    static const std::vector<int32_t> other_pictures{-1};   // (no prompt starts with it)
    std::vector<strata::core::ConversationImageKey> pics;   // the request's, read once and only when a slot's tokens match
    bool pics_read = false, pics_ok = false;
    for (size_t i = 0; i < st.bs.size(); ++i) {
        sv[i].slot = (int) i;
        sv[i].busy = st.bs[i].active || st.bs[i].reading || (st.slot_waits && st.slot_waits((int) i));
        // what the slot's state can serve: the tokens its sessions hold (cached).  A picture conversation's serve a
        // picture request with the same pictures in the shared part; with others the slot still counts as held
        if (st.bs[i].cached && !st.bs[i].img) sv[i].held = &st.bs[i].ids;
        else if (st.bs[i].cached && bimg) {
            const int64_t shared = sv[i].busy ? 0 : std::max(ci::held_prefix(st.bs[i].ids, prompt), ci::edited_prefix(st.bs[i].ids, prompt));
            if (shared > 0 && !pics_read) {
                pics_read = true;
                pics_ok = strata::program::read_picture_keys(emb, prompt, kImagePad, img_keys, pics);
            }
            const bool same = shared == 0 || (pics_ok && strata::program::admit_pics::slot_attracts(st.bs[i].imgs, pics, shared));
            sv[i].held = same ? &st.bs[i].ids : &other_pictures;
        }
        {   // (paul-oom-140b6: the stdin reader's pre-read skip reads this)
            std::lock_guard<std::mutex> lk(st.live_mu);
            if (st.live.size() < st.bs.size()) st.live.resize(st.bs.size());
            if (st.bs[i].cached && !st.bs[i].img) {   // (the pre-read is a text request's)
                if (st.live[i] != st.bs[i].ids) st.live[i] = st.bs[i].ids;
            } else {
                st.live[i].clear();
            }
        }
        sv[i].group = gsv > 0 ? (int) (i / (size_t) gsv) : 0;
        sv[i].used = st.slot_used[i];
    }
    const bool turbo = !tb.off();
    const ci::Decision d = ci::decide(prompt, hint, turbo, st.conv_table, sv, groups, gsv, true, true);
    if (d.slot < 0) {   // every slot busy: the request waits (SCHED-3) - the line goes on as BGEN -1
        std::fprintf(stderr, "saguaro conv: every slot busy - the request waits for one (SCHED-3; hint %lld, %zu prompt tokens)\n",
                     (long long) hint, ids.size());
        l.insert(pre, "-1 ");
        return;
    }
    l.insert(pre, std::to_string(d.slot) + " ");   // the line goes on as the old form's: BGEN[B I] <slot> <max_new> ...
    const int64_t hist_len = std::max<int64_t>(0, std::min<int64_t>((int64_t) prompt.size(), (int64_t) prompt.size() - gt));
    st.conv_table.note(hint, hist_len, ci::hist_hash(prompt.data(), hist_len), d.slot, turbo, ++st.conv_stamp);
    const char* const tier = d.reused > 0 ? "slot" : "none";
    std::string conv_part;
    if (hint != 0) conv_part = " conv=" + std::to_string(hint);
    strata::platform::protocol_printf("BPLACE %d %s %s%s\n", d.slot, ci::mode_name(d.mode), tier, conv_part.c_str());
    std::string branch_part;
    if (d.mode == ci::kBranch)
        branch_part = ", diverges within the held stream at token " + std::to_string(d.branch_at);
    std::fprintf(stderr, "saguaro conv: slot %d takes the request: %s (hint %lld), %lld of %lld prompt tokens "
                         "served by the slot's state, tier %s%s\n", d.slot, ci::mode_name(d.mode),
                 (long long) hint, (long long) d.reused, (long long) prompt.size(), tier, branch_part.c_str());
}

/// A BGEN decided now or when it came: read into its slot or refused, answered with BQ; the line is marked
/// with the answer (\x01 read, \x02 refused) for when its turn comes (the moved adm_decide, verbatim modulo
/// the state reads).
template <class Slot, class Part>
bool adm_decide(const AdmissionParseState<Slot, Part>& st, std::string& l) {
    conv_place(st, l);   // PLAN-p5-conv-identity item 5: a BGEN that names no slot is placed here; the line goes on as the old form's
    AdmReq r;
    // PLAN-p3-delete-solo-session (LIFE-I2): every admission reads into its slot - the main context's read
    // and copy-in (the old way) are gone.  A line the slots cannot take now (a busy or unknown slot, a bad
    // line, a logit_bias its parse refused - batch-logit-bias) is answered BQ <slot> 0 and refused on the control
    // lines (ERR BGEN: - the driver waits for a slot and tries again, #1994; ERR logit_bias: <reason> - a 400).  A picture conversation decoding
    // under SAGUARO_PICTURE_SERIAL holds a text read in adm_run (it waits there), not here.
    const bool direct0 = adm_parse(st, l, r) && r.bias_err.empty() && r.slot >= 0 && r.slot < (int) st.bs.size() &&
                        !st.bs[(size_t) r.slot].active && !st.adm_queued[(size_t) r.slot] && !st.adm_paused[(size_t) r.slot] && st.adm_reading != r.slot && st.adm_stop_of[(size_t) r.slot] == nullptr &&
                        r.max_new >= 1 && !r.ids.empty();
    // PLAN-slot-cvec-honour (review F1): a request that asked for the exact answer (cvec=0) on a
    // vector-loaded engine runs alone - the control vector is one device flag every forward reads,
    // so its read and its decode need the flag off and no other request's forward beside it.  The
    // reservation takes the engine only while it is quiet; otherwise the BGEN is refused (BQ 0 -
    // the driver waits for a slot and tries again, #1994), and while one runs every BGEN is refused.
    bool direct = direct0;
    if (direct0 && strata::kernels::cvec().loaded() && (st.cvec_off_b >= 0 || !r.cvec)) {
        direct = st.cvec_off_b < 0 && st.cvec_quiet();
        if (direct) {
            st.cvec_off_b = r.slot;
            std::fprintf(stderr, "saguaro batch: slot %d: the request asked for the exact answer (cvec=0): the "
                                 "control vector goes off for it alone - no other request runs beside it\n", r.slot);
        }
    }
    if (st.trace)
        std::fprintf(stderr, "saguaro trace: BGEN %d: %s\n", r.slot, direct ? "read into its slot" : "refused (no such free slot)");
    if (direct) {
        st.adm_queued[(size_t) r.slot] = 1;
        st.adm_cancel[(size_t) r.slot] = 0;
        st.adm_queued_len[(size_t) r.slot] = (int64_t) r.ids.size();
        st.adm_queued_prio[(size_t) r.slot] = r.prio;
        st.adm_queued_at[(size_t) r.slot] = std::chrono::steady_clock::now();
    }
    strata::platform::protocol_printf("BQ %d %d\n", r.slot, direct ? 1 : 0);
    l.insert(l.begin(), direct ? '\x01' : '\x02');
    return direct;
}

// the line in hand: a BGEN decided now or when it came (its mark taken off); true = read into its slot
/// The line in hand taken for its slot: the mark (if any) taken off, else the line decided now (the moved
/// adm_take, verbatim).  true = read into its slot.
template <class Slot, class Part>
bool adm_take(const AdmissionParseState<Slot, Part>& st, std::string& l) {
    if (!l.empty() && (l[0] == '\x01' || l[0] == '\x02')) {
        const bool d = l[0] == '\x01';
        l.erase(0, 1);
        return d;
    }
    if (l.rfind("BGEN", 0) != 0) return false;
    const bool d = adm_decide(st, l);
    l.erase(0, 1);
    return d;
}

// BSTOP <slot>: ends a decoding slot at its next window, a read beside the slots at its next chunk, a queued
// admission before it starts.  G10: a read beside the slots that had read something keeps its part in its slot
// (keep_stopped_read, like the solo read's #1620) and its BRA 0 cancel line carries kept=<tokens kept>; a read
// that stopped before reading anything, and the fast lane, keep nothing
/// BSTOP <slot> (the moved adm_bstop, verbatim modulo the state reads).
template <class Slot, class Part>
void adm_bstop(const AdmissionParseState<Slot, Part>& st, int b) {
    if (b < 0 || b >= (int) st.bs.size()) return;
    if (st.adm_stop_of[(size_t) b] != nullptr) st.adm_stop_of[(size_t) b]->store(true);
    else if (st.adm_reading == b) st.adm_stop.store(true);
    else if (st.adm_queued[(size_t) b] || st.adm_paused[(size_t) b]) st.adm_cancel[(size_t) b] = 1;
    else st.bs[(size_t) b].stop = true;
}

// the lines that came during a read (in_mu held): BSTOPs taken, a BYIELD dropped (no read gives way here), a
// BGEN answered at once; the rest wait their turn
/// The lines that came during a read (the moved adm_lines, verbatim modulo the state reads).
template <class Slot, class Part>
void adm_lines(const AdmissionParseState<Slot, Part>& st) {
    for (auto it = st.in_lines.begin(); it != st.in_lines.end();) {
        if (it->rfind("BSTOP ", 0) == 0) {
            adm_bstop(st, std::atoi(it->c_str() + 6));
            it = st.in_lines.erase(it);
        } else if (it->rfind("BYIELD", 0) == 0) {
            it = st.in_lines.erase(it);
        } else {
            if (it->rfind("BGEN", 0) == 0) adm_decide(st, *it);
            ++it;
        }
    }
}

// SAGUARO_SHORT_READS beside --batch: the CPU share is a read's only while no slot decodes and no window is in
// flight (the pools serve the slots' windows otherwise; none can start before such a read ends or pauses).
// Each stage's own pool with SAGUARO_STAGE_SERVE (prompt_pool_of).  Called on the main thread before a read.
// The pools go back when the read ends (ShareScope), and while a read holds them no slot window starts
// (share_live: the pump's group start waits), so a slot that begins decoding meanwhile never runs
// its windows on a pool a prompt chunk is using.  Queued reads (SAGUARO_SLOT_ADMIT_MULTI) run beside the windows
// by design: never with the share.
/// Arm (on) or give back (off) the read's CPU share (the moved read_share_set, verbatim modulo the state
/// reads; the stages' loop goes through the stage_sp accessor + stage_count - the GpuStage barrier seam).
template <class Slot, class Part>
void read_share_set(const AdmissionParseState<Slot, Part>& st, bool on) {
    if (!st.rt_share) return;
    st.sp.set_cpu_pool(on ? strata::sched::prompt_pool_of(st.prompt_pool_state, 0) : nullptr);
    for (int i = 0; i < st.stage_count; ++i) st.stage_sp((size_t) i).set_cpu_pool(on ? strata::sched::prompt_pool_of(st.prompt_pool_state, i + 1) : nullptr);
    st.share_live = on;
}

/// The read's hold on the CPU share: the pools go back when the read ends (the moved struct, verbatim).
struct ShareScope {
    std::function<void(bool)> set;
    ShareScope(std::function<void(bool)> f, bool on) : set(std::move(f)) { set(on); }
    ~ShareScope() { set(false); }
};

/// Whether a read may take the CPU share now (the moved read_share_now, verbatim modulo the state reads).
template <class Slot, class Part>
bool read_share_now(const AdmissionParseState<Slot, Part>& st) {
    return st.rt_share && !st.share_block && !st.batch_on() && !st.pipe_inflight();
}

// `rses` (P124q): the read's session per participant - beside the slots, the slot's own states; the coverage
// of a growing conversation's next turn is asked of the conversation it reads, not of the main context
/// Whether the loan covers a growing conversation's next turn (the moved adm_lend_covers, verbatim modulo
/// the state reads; PfPart rides in as the state's Part).
template <class Slot, class Part>
bool adm_lend_covers(const AdmissionParseState<Slot, Part>& st, int64_t tokens, int64_t reach = 0,
                     const std::vector<const strata::core::SessionState*>* rses = nullptr) {
    const int64_t want = st.lend_want(tokens);
    for (size_t ki = 0; ki < st.pf_parts.size(); ++ki) {
        const Part& p = st.pf_parts[ki];
        const strata::core::SessionState* s = rses != nullptr && ki < rses->size() ? (*rses)[ki] : nullptr;
        if (p.first >= 0 && (p.lent.empty() || want > p.lent_chunk ||
                             (!st.prefill_head_alias && !st.stage_covers(p, reach, s))))
            return false;
    }
    return true;
}

/// Whether the loan's staging reaches `reach` cells for every participant (the moved lent_reaches, verbatim
/// modulo the state reads).
template <class Slot, class Part>
bool lent_reaches(const AdmissionParseState<Slot, Part>& st, int64_t reach,
                  const std::vector<const strata::core::SessionState*>* rses = nullptr) {
    for (size_t ki = 0; ki < st.pf_parts.size(); ++ki) {
        const Part& p = st.pf_parts[ki];
        const strata::core::SessionState* s = rses != nullptr && ki < rses->size() ? (*rses)[ki] : nullptr;
        if (p.first >= 0 && !st.prefill_head_alias && !st.stage_covers(p, reach, s)) return false;
    }
    return true;
}

}  // namespace strata::serve