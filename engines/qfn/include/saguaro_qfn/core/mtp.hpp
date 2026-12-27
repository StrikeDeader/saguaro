// include/saguaro_qfn/core/mtp.hpp - plan v0.3 P6: the MTP draft layer on the GPU.
//
// The model ships one multi-token-prediction layer (vLLM 0.30.0 `qwen4_exp` MTP; transcribed and validated in
// `tools/mtp_probe.py`, where it accepts 0.89 / 0.86 / 0.85 of greedy drafts at steps 1-3).  Cell i of its
// sequence pairs the main model's final multi-stream residual at position i with the token at position i+1, at
// rope position i (vLLM's convention); its output predicts the token at position i+2, and its own residual feeds
// the next draft step.
//
//   e = fc_embedding(rms(embed(tok)) * (1+w))           h = fc_hidden per stream(rms_10240(R) * (1+w))
//   R = h + e  ->  attention hyper-connection  ->  QSA attention (own K/V)  ->  MLP hyper-connection  ->
//   MoE (512 experts, top-10, shared expert)  ->  R += y * 2 sigmoid(inject / hc)  ->  final mixer  ->  head
//
// Runtime choices, each a trade of exactness for simplicity that only affects DRAFT quality, never the output
// (the verify window decides every emitted token):
//   * the large projections run as Q8_0 through the multi-column MMVQ (`tools/mtp_rt.py` quantizes them);
//   * the attention is DENSE over every cell the layer has seen - identical to the model's sparse selection
//     below 2,051 cells - so speculative cells (draft steps, rejected window rows) never touch indexer state and
//     are simply overwritten when their positions are processed again;
//   * all 512 routed experts live in VRAM (708 MB) and run through the grouped hit kernels.
#pragma once

#include "saguaro_qfn/core/layer.hpp"
#include "saguaro_qfn/core/mtp_prefill_elision.hpp"
#include "saguaro_qfn/core/mtp_prefill_pass.hpp"
#include "saguaro_qfn/core/pinned_ring.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/kernels/mrope.hpp"
#include "saguaro_qfn/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <array>

namespace strata::core {

class NativeHead;

class MtpDrafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter();
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    /// Loads `rt_dir` (from tools/mtp_rt.py) and allocates the layer's K/V and buffers for up to `max_t` rows.
    /// Call before the VRAM expert tier is sized: this takes ~0.9 GB.
    bool load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
              int64_t window = 32768, const MtpDrafter* shared = nullptr);
    /// The model host (before load): the draft layer's K/V lies in the conversation's memory, not here - its ring stays
    /// this drafter's.  bind_kv() points at it: K then V, `cells` cells each, and their scales the same way.  `host`:
    /// pinned RAM (a ring's copy: kv_restore() fills the ring from it).  A moved address drops the captured graphs.
    void set_external_kv(bool on) { ext_kv_ = on; }
    bool bind_kv(void* kv, void* scale, int64_t cells, int64_t kv_run, int64_t scale_run, bool host, std::string& err);   // (V starts `run` cells after K)
    bool kv_streamed() const { return st_.kv_mode == 2; }
    /// The prompt's length: prefill() skips the cells the attention window can never reach again.
    void set_prompt_len(int64_t n) { prompt_len_ = n; }
    /// SAGUARO_ROUTE_RESIDENT_MTP=1 (EXPERIMENTAL, opt-in, changes the output): the draft layer's router is biased like
    /// the verifier's SAGUARO_ROUTE_RESIDENT, with `res_row` (a device residency row of 512 experts: slot or -1) as the
    /// table.  nullptr switches it off.
    void set_route_resident(const int32_t* res_row, float margin, int lo, int hi) {
        rr_res_ = res_row; rr_margin_ = margin; rr_lo_ = lo; rr_hi_ = hi;
    }
    /// At most this many drafts per round (below max_t - 1): a window longer than the MTP's comes from elsewhere.
    void set_max_drafts(int k) { max_drafts_ = k; }
    /// a --batch slot's drafter (before prepare_rounds): with per-slot positions on, its rounds read that slot's own
    /// (saguaro_qfn/kernels/mrope.hpp SlotRope), not the shared position table
    void set_rope_slot(int slot) { rope_slot_ = slot; }
    /// --mtp-hnorm stream (opt-in; before the first draft or prefill): pre_fc_norm_hidden normalizes each
    /// hyper-connection stream on its own, as llama.cpp's qwen4exp MTP graph does, instead of one RMS over all four.
    void set_hnorm_per_stream(bool on) { hnorm_stream_ = on; }
    bool hnorm_per_stream() const { return hnorm_stream_; }
    /// --mtp-q4 (opt-in; before load): the draft layer's Q8_0 projections and its draft head run from 4-bit (Q4_0)
    /// copies made at load/bind - fewer bytes per draft step; drafts only, the verify window decides every token.
    /// (The prompt path's batched K/V pass keeps the Q8_0 originals.)
    void set_q4(bool proj, bool head) { q4_ = proj; q4_head_ = head; }
    /// --mtp-draft-vocab FILE (opt-in; before bind): the draft head's token subset from FILE instead of
    /// rt/draft_vocab.bin (e.g. data/draft_vocab_en.bin, 40K tokens)
    void set_draft_vocab(const std::string& path) { dvocab_path_ = path; }
    /// SAGUARO_MTP_TOP2=1 (diagnostic): draft j's runner-up token in the last draft() (-1 = unknown)
    static bool top2_env();
    int32_t top2(int j) const { return j >= 0 && j < (int) top2_.size() ? top2_[(size_t) j] : -1; }
    int max_t() const { return max_t_; }
    uint64_t vram_bytes() const { return vram_; }
    /// The draft layer's K/V state (read-only: --serve's SAGUARO_STATE_HASH check hashes it)
    const QsaState& kv_state() const { return st_; }
    /// KV streaming: refill the ring of the drafter's window from its host copy for a sequence that continues at
    /// `upto` (a conversation-cache resume). No-op unless the drafter's K/V is a ring.
    void kv_restore(int64_t upto);
    /// The VRAM bind() will allocate for a native head of `head_row_bytes` per vocabulary row: the draft logits and
    /// the draft head over rt/draft_vocab.bin's subset.  The expert cache is sized before bind(), so it reserves this.
    /// With SAGUARO_MTP_HEAD2=1 the 2-bit copy, its scratch and the guess array reserve on top (whether bind()'s
    /// guards refuse is not known here - over-reserving is the safe direction).
    uint64_t bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const;
    /// The main model's embedding and head, and the verify window's final residuals (T rows, hc*n_embd each).
    bool bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
              const MtpDrafter* shared = nullptr);
    void set_window_R(const float* window_R) { window_R_ = window_R; }
    /// The head inputs bind() was given (null before it): the main model's weight table and the native head.  A
    /// sharing drafter re-binds against them (a --batch slot's, a pass runner's: load shares the draft layer's
    /// weights only - bind is the head side), as the slot drafters bind against the solo drafter's.
    const WeightTable* bound_wt() const { return wt_; }
    const NativeHead* bound_head() const { return head_; }

    /// Prompt cells [cell0, cell0 + n): residual rows `R_rows` (device, hc*n_embd each) and `next_tokens` (host,
    /// the token at position cell+1).  Runs in batches of up to max_t rows.  `sync` false: returns without waiting
    /// for the drafter's stream (the caller orders on it: `stream()`).
    bool prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                 bool sync = true);
    /// --pipeline-windows: capture the prefill graphs and size its input records for windows of up to max_t rows now,
    /// so a later prefill(sync = false) of a window neither captures nor allocates (both wait for the device).
    bool prepare_prefill(std::string& err);
    /// A prompt read beside running batch windows (SAGUARO_PIPED_CONCURRENT): the prompt pass's graphs captured and its
    /// input records sized for chunks of up to n rows now, with nothing in flight.  On the read's thread a capture or
    /// a free waits for the device, whose windows wait for the main thread's doorbell service (#31).
    bool reserve_prefill(int64_t n, std::string& err);
    cudaStream_t stream() const { return cs_; }

    /// One round: catch-up over T cells from `p` (rows = the window's final residuals, `tokens` = the window's
    /// argmaxes: row t pairs R_{p+t} with the token at p+t+1), then the draft chain from row `a` (the last
    /// accepted row) for T-1 drafts at cells p+a+1 ...  `drafts` gets T-1 tokens.
    bool draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
               float* probs = nullptr, float min_p = 0.0f, int* n_drafts = nullptr);

    /// draft() in two parts, for a caller with other work: the launch, then draft_poll until it returns 1 (0: still
    /// running, -1: an error).  At most `n_drafts`; with min_p a draft is made only while the one before it clears it.
    bool draft_launch(int T, const int32_t* tokens, int64_t p, int a, int n_drafts, float min_p, std::string& err);
    int draft_poll(int32_t* drafts, int* n_drafts, std::string& err);
    /// How many of the last round's drafts clear `min_p`: a gated chain ends ON the draft that missed it, which the
    /// solo loop does not verify.  An ungated round: all of them.
    int sure_drafts() const { return sure_; }
    /// For the next rounds: a round ends `after` drafts past the first one below `sure`, or past `most` when they all
    /// clear it (window_plan::round_ends).  after 0: it ends at `min_p` alone.
    void draft_need(float sure, int most, int after) { need_sure_ = sure; need_most_ = most; need_after_ = after; }
    /// SAGUARO_SPEC_PIPE: the drafts landed so far of a round still running (each cleared the gate), and its end now
    /// (idle() still waits for its last writes).
    bool draft_live() const { return live_; }
    int draft_have() const { return live_n_; }
    float draft_prob(int j) const { return ((volatile float*) h_prob_)[j]; }
    void draft_cancel() { live_ = false; }
    /// Capture the round graphs for T = 1..max_T and the step graphs now, with nothing in flight.
    bool prepare_rounds(int max_T, std::string& err);

    /// The first round: one cell (`cell`) from `R_row` (device) and `token` -> T-1 drafts.
    /// SAGUARO_SPEC_COST: called after each draft step with (index, probability) instead of the `min_p` test; false ends the chain.
    /// Also called once for the last step of a chain that reached its length (so the rule sees every draft). Empty: min_p decides.
    void set_chain_rule(std::function<bool(int, float)> f) { chain_rule_ = std::move(f); }

    bool draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                     float* probs = nullptr, float min_p = 0.0f, int* n_drafts = nullptr);

    /// COUPLED DRAFT SAMPLING (core/coupled_draft.hpp; SAGUARO_SPEC_COUPLED=1, set up by bind()): the request's
    /// sampling.  A sampled request (temperature > 0, not greedy) then drafts by SAMPLING with the target's chain and
    /// the target's Philox draw for the verifying row, and `probs` is the draft's probability under that chain; a
    /// greedy one keeps the argmax drafts and their graphs.  A no-op when the switch is off.
    void set_draft_sampling(const strata::kernels::SamplerParams& sp);
    /// Coupled mode with penalties: the history the next draft() chain starts from - what the session holds after the
    /// window's commit (`tail`) and the window's pick at its last accepted row (`next`, the next window's row 0).
    void set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next);
    void set_ple_session(SessionState* s) { ple_ss_ = s; }
    std::function<bool(int, float)> chain_rule_;
    bool coupled() const { return coupled_active_; }
    /// PROBABILISTIC DRAFT ACCEPTANCE (core/spec_prob.hpp; the method comes from the temperature table,
    /// core/verify_method.hpp - no per-engine switch): this request's drafts are SAMPLED from
    /// q and each draft j's distribution is in spec_q() + j * kSpecQStride (ids, -1 terminated; then float bits),
    /// valid on the host once draft() has returned.  False for greedy requests (the table's greedy band) and where
    /// the machinery is not set up.
    bool prob() const { return coupled_active_ && h_q_ != nullptr; }
    const int32_t* spec_q() const { return h_q_; }

    // ---- --pipeline-windows 2: the chain as one asynchronous launch (the round and its steps back to back, no host
    // wait), its first `n_force` steps fed the given tokens instead of their own picks (teacher forcing: the drafts of
    // a window already in flight), each output read once the event after its step has completed.
    /// Before `load`: the round/step graphs get the forcing kernel (a no-op while its token is -1), and the drafter's
    /// stream the highest priority (SAGUARO_MTP_PRIORITY=0: the default priority).
    void set_force_capture(bool on) { force_on_ = on; }
    /// The rows the next round reads (null: the bound `window_R`), copied into the bound buffer before the round.
    void set_source_R(const float* rows) { src_R_ = rows; }
    /// Capture the round graphs for T = 1..max_t and every step graph now (a capture syncs the drafter's stream).
    bool prepare_chain(std::string& err);
    /// The catch-up over T cells from `p` (as draft()), then `n_out` outputs from row `a`: output j is the chain's
    /// own pick, and step j (1 <= j <= n_force) takes force[j - 1] as its input token instead of output j - 1.
    /// `n_early`: an event after each of the first `n_early` outputs (chain_outputs_ready).
    bool chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force, int n_out,
                      int n_early, std::string& err);
    /// 1: every output is in chain_tok()/chain_prob(); 0: still running; -1: an error.
    int chain_poll(std::string& err);
    /// How many of the chain's first outputs (up to `n_early`; all of them once the chain is done) have landed in
    /// chain_tok()/chain_prob(); -1: an error.  A window's size is often decided by its first outputs (a draft below
    /// spec_min_p ends it), so the next launch need not wait for all of them.
    int chain_outputs_ready(std::string& err);
    bool chain_live() const { return chain_live_; }
    /// Review #12 F1: the last chain_launch returned false WITHOUT an error - the drafter's host copy could not
    /// be grown under the chain's rows, or kept being re-registered under every recapture. Nothing was launched;
    /// the caller serves on without this chain (no drafts from it) instead of ending the engine.
    bool chain_refused() const { return chain_refused_; }
    /// The last round's staging (draft_launch, draft, draft_front) found no RAM for the drafter's host copy: nothing
    /// was launched, and the round has no drafts instead of ending the engine.
    bool round_refused() const { return round_refused_; }
    const int32_t* chain_tok() const { return chain_tok_; }
    /// DMTP: the head's input of the last draft step's row 0 (the final mixer's output that picked the draft; n_embd floats on the
    /// drafter's device, valid until the next round), and the head the drafts come from: the draft head's subset (weights, ggml type,
    /// rows, the subset -> token id map on the device) or, without a subset, the main head (map null).
    const float* head_input() const { return sample_; }
    const void* draft_head_weights() const;
    int draft_head_type() const;
    int64_t draft_head_rows() const;
    const int32_t* draft_head_vocab() const { return dhead_ != nullptr ? dvocab_ : nullptr; }
    const float* chain_prob() const { return chain_prob_; }

    double ms_draft = 0, ms_prefill = 0;
    double ms_src = 0;      ///< the host time spent staging the source rows (a cross-card copy when the drafter is on another card)
    int64_t n_src = 0;
    int64_t rounds = 0;

    /// E-9: the prompt path computes this layer's prompt K/V in batches (Prefill::draft_kv): its tensors, its K/V
    /// state, the first cell a round can still read, its device, and a wait for its own stream.
    const float* tensor_f32(const char* name) const { return f32(name); }
    const uint16_t* tensor_bf16(const char* name) const { return bf16(name); }
    const void* tensor_q8(const char* name) const { return q8(name); }
    QsaState& kv_state_rw() { return st_; }
    int64_t first_needed() const { return mtp_elision::first_needed(window_, prompt_len_); }
    int device() const { return device_; }
    bool idle(std::string& err) {
        if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
        return true;
    }

    // ---- SAGUARO_MTP_DRAFT_PASSES (default off): the passes a batch round's MTP drafts run in over the
    // drafting slots (mtp_pass.cpp; the host rules in mtp_pass.hpp, their unit test mtp_pass_rows_test).
    // The runner (MtpPassRunner) owns a round: every drafting slot's window catch-up stays on the slot's own
    // drafter (draft_front - the round's front, the appends in it), and the layer's REST runs for all slots'
    // rows in one graph per draft step: the first draft from one pass over the seeded rows (each accepted
    // row's intermediates), each further draft from one pass over the rows the previous pass picked.  The
    // kernels are the multi-row forms the window's T rows already run through (the mmvq / router-multi /
    // grouped-expert / combine-multi / gr-read-multi / head forms, the attention's qsa_decode_attn_batch_rows
    // over the participants' own pools - bit-identical per query), each row bitwise what the one-row call
    // gives it, so the drafts, the probabilities and the K/V cells written are MtpDrafter::draft_launch's.
    /// Before load: the drafter allocates no K/V state of its own (the runner's drafter never appends or
    /// attends through its own - the participants' rings carry the drafts' K/V; its front's non-native rope
    /// reads the tables pass_borrow_rope takes from a slot drafter).
    void set_no_kv(bool on) { no_kv_ = on; }
    /// After load (a no-KV drafter): the rotary tables the front's non-native rope reads, from a slot
    /// drafter's state (read-only device tables, the same for every slot of the geometry).
    void pass_borrow_rope(const MtpDrafter& from);
    /// The pass drafter's extra scratch: the attention's, for S rows (load sizes attn_scratch_ for one - the
    /// full layer runs one row at a time).  Before the first pass.
    bool pass_setup(std::string& err);
    /// The window catch-up alone (the round's front: the K/V appends over the window's rows, staged as
    /// draft_launch stages them, the slot's own graphs and host gates), launched on this drafter's stream -
    /// the per-slot half of a pass round.  The slot's chain is NOT started.  `ev` (optional): an event
    /// recorded after the launch (the runner orders the pass stream behind the fronts' events).
    bool draft_front(int T, const int32_t* tokens, int64_t p, int a, std::string& err, cudaEvent_t* ev = nullptr);
    /// Capture the front graphs for T = 1..max_T now (the runner's setup, beside the slots' prepare_rounds).
    bool prepare_fronts(int max_T, std::string& err);
    /// The accepted row's intermediates (row `a`) into this drafter's arena row `row` - the three buffers the
    /// rest reads that the front wrote (R_, xq_, inj_; mixed_ is overwritten by the rest's gr read before any
    /// reads it, and lo_/rs_ are the gr kernels' workspace the rest's own gr read writes) - on `cs` (the runner
    /// orders it behind the slot's front, so the row it reads is the one the front left).
    void pass_seed(int row, const MtpDrafter& from, int64_t a, cudaStream_t cs);
    /// Capture a pass graph for S rows over `parts` (the participants, row order) into `exec`.  `seed` true:
    /// the first draft's graph - the rest for the S rows over the seeded rows (the accepted row's intermediates,
    /// copied in by pass_seed) and each row's select.  `seed` false: a chain draft's graph - the front for the
    /// arena's rows (no appends), each participant's K/V append, the rest, and each row's select.  The caller
    /// caches it by the participants' order and stamps their host epochs (graph_epoch()) beside it - the appends
    /// bake their elastic host copies' bases.
    bool capture_pass(int S, const std::vector<MtpDrafter*>& parts, bool seed, cudaGraphExec_t& exec, std::string& err);
    /// The pass runner's reads of the drafter's staging: the mapped draft/probability words the pass's
    /// selects land in, the mapped step/pos records it stages between passes, the PLE session its read-ahead
    /// follows, and the round's end state.
    int32_t* mapped_out() { return h_out_; }
    float* mapped_prob() { return h_prob_; }
    int32_t* mapped_step() { return h_step_; }
    int32_t* mapped_pos() { return h_pos_; }
    SessionState* ple_session() { return ple_ss_; }
    void set_sure(int n) { sure_ = n; }
    /// The pass rules' per-slot reads: the chain bound's inputs (max_drafts(), kv_max_cells()), the slot
    /// rope's resolution of a cell (pass_resolve - stage_round's put()) and the session's rope offset
    /// (graph_rope_off()), and the graph's host-epoch stamp (graph_epoch()).  The mode refusals the passes do
    /// not carry read the drafter's own state through pass_compatible_with (coupled sampling, a chain rule,
    /// the forcing graphs, the route-resident bias).
    int max_drafts() const { return max_drafts_; }
    int64_t kv_max_cells() const { return st_.max_cells; }
    void pass_resolve(int64_t cell, int32_t* c) const;
    int64_t graph_rope_off() const { return rope_off(); }
    uint64_t graph_epoch() const { return host_epoch_now(); }
    /// The attention's window and cap (window_ 0 = every cell; cap_ rounded up to 64 from the window or the
    /// session's max_cells).  The pass drafter's own must match the participants': record_pass_rest runs
    /// window_ids and qsa_decode_attn_batch_rows with the runner's drafter's window_/cap_ and its cap_-sized
    /// scratch, so round_drafts checks them (the cap feeds the grid size and the page-table indexing).
    int64_t attention_window() const { return window_; }
    int64_t attention_cap() const { return cap_; }
    /// The pass round's attention compatibility with another drafter: the same attention window and cap (the
    /// pool indexing qsa_decode_attn_batch_rows reads), the same K/V format and card, and no mode the passes
    /// do not carry (coupled sampling, a chain rule, the forcing graphs, the route-resident bias).  `why` names
    /// the first difference (the runner's round_drafts sends the window slot by slot on any of them).
    bool pass_compatible_with(const MtpDrafter& o, std::string& why) const;

private:
    bool record_forward(int T, int step_row0, cudaStream_t cs, std::string& err);
    /// The layer's front for T rows at step rows [row0, +T): the embedding, the fc projections, the attention
    /// hyper-connection read (R_, inj_, mixed_) and the K/V appended.  `append` false (the pass front): the
    /// K/V append is left out - the pass's appends go into the participants' own rings, one per participant.
    bool record_front(int T, int row0, cudaStream_t cs, std::string& err, bool append = true);
    /// The pass graph's rest for S rows over `parts`: record_rest's own kernels at S rows (the multi-row
    /// forms), the attention over the participants' pools (qsa_decode_attn_batch_rows), and each row's
    /// select into the mapped words.  A deliberate copy of record_rest's body at S rows - the per-slot path
    /// stays untouched (its T = 1 is the exactness the passes reproduce, not a limit to lift here).
    bool record_pass_rest(int S, const std::vector<MtpDrafter*>& parts, cudaStream_t cs, std::string& err);
    /// One participant's K/V append (its ring, the arena's step record of the row): the front's append block
    /// at this drafter's kcur_/vcur_ row and the participant's state.
    void pass_append(const MtpDrafter& part, int row, cudaStream_t cs);
    bool capture_round_front(int T, std::string& err);
    // SAGUARO_MTP_DRAFT_PASSES: the no-KV pass drafter (set_no_kv before load), its front graphs (one per
    // width, beside the round graphs) and the attention's S-row scratch (pass_setup).
    bool no_kv_ = false;
    cudaGraphExec_t roundf_exec_[9] = {};
    float* pass_attn_scratch_ = nullptr;
    /// The rest for row 0 at step row `step_row`: the attention from the q projection, the MLP, the final mixer,
    /// the head, the draft and its probability.  Needs row 0's R_, inj_ and mixed_ (its q8_1 rows in xq_).
    bool record_rest(int step_row, cudaStream_t cs, std::string& err);
    void norm_rope(float* data, const float* gamma, int rows, int cols, const int32_t* p, cudaStream_t cs);
    // ---- P125z2 (the host K/V race): the drafter graphs bake the elastic host-copy bases of st_ ----
    // qsa_host_trim moves one and bumps its epoch: the graphs then re-capture (drop_host_graphs) rather
    // than replay onto a dead mapping, and a round grows the registration under its window first
    // (host_backed_grow). Launches cross the pool's reader gate for the enqueue (host_gate.hpp).
    uint64_t host_epoch_ = 0;
    bool pass_skip_said_ = false;   // #31 review S1: a skipped prompt pass is logged once
    // Review #12 nit 8: a one-state FOLD, not the raw pool epoch - the raw epoch starts at 0, the never-stamped
    // sentinel, so graphs captured before the pool's first bump were never found stale after it. The fold is
    // the seed with no pool (a pool appearing later is a change too) and never kHostEpochNone.
    uint64_t host_epoch_now() const { return qsa_host_epoch_fold_step(&st_, kHostEpochFoldSeed); }
    // #31: a capture joining a stale set keeps its stamp (the next check drops the set whole); a drop re-stamps
    void host_epoch_stamp() { host_epoch_ = mtp_prefill_pass::stamp_on_capture(host_epoch_, host_epoch_now()); }
    bool host_graphs_stale() const { return host_graph_stale(host_epoch_, host_epoch_now()); }
    bool host_backed_grow(int64_t end_cell, std::string& err);
    void drop_host_graphs();
    /// Review #12 F1: grow FIRST (the grow can move an alias and bump), THEN drop what is stale, so the capture
    /// that follows stamps an epoch no bump of this call's own can leave behind.
    bool host_graphs_current(int64_t end_cell, std::string& err);
    /// The round graph for T and step graphs 1..n_steps-1 (each a no-op when already captured).
    bool capture_set(int T, bool coupled, int n_steps, std::string& err);
    /// How often a gated launch re-captures when a give-back lands between its capture and its gate entry.
    static constexpr int kHostRecaptureTries = 3;
    template <class Launch>   // (a template, not std::function: no allocation per launch; defined in mtp.cpp)
    strata::core::HostLaunch host_launch(int T, bool coupled, int n_steps, Launch&& launch, std::string& err);
    bool launch_round_steps(int T, bool coupled, int n_steps, std::string& err);   ///< the round, then steps 1..n_steps-1
    bool chain_refused_ = false;
    bool round_refused_ = false;
    bool capture_prefill(int T, std::string& err);
    bool capture_prefill_dev(int T, std::string& err);   ///< E-4: without the mapped staging (inputs copied on device)
    bool capture_round(int T, bool coupled, std::string& err);
    /// draft()'s staging: the graphs captured, the window's tokens and cells, the source rows
    bool stage_round(int& T, const int32_t* tokens, int64_t p, int a, bool cp, int& max_steps, std::string& err);
    int sure_ = 0;                ///< sure_drafts()
    // the round draft_launch began
    bool live_ = false;
    bool live_ended_ = false;     ///< every draft it will make is in; its last writes may not be
    int live_n_ = 0;              ///< drafts taken so far
    uint32_t live_polls_ = 0;
    int live_launched_ = 0;       ///< ... launched
    float need_sure_ = 0.0f;      ///< draft_need()'s
    int need_most_ = 0, need_after_ = 0;
    int live_max_ = 0;            ///< ... at most
    float live_min_p_ = 0.0f, live_p_ = 1.0f;   ///< the gate, the last draft's probability
    std::chrono::steady_clock::time_point live_t0_{};
    SessionState* live_pss_ = nullptr;
    int32_t live_ple_prev_[2] = {0, 0};
    bool live_ple_ = false;
    // the Mac's round (draft_launch does the work in one synchronous draft(), draft_poll reports it): the drafts and
    // their probabilities, held between the two
    std::vector<int32_t> live_tok_;
    std::vector<float> live_prob_;
    void live_prefetch_ple(int32_t tok);
    bool capture_step(int j, bool coupled, std::string& err);
    cudaGraphExec_t step_exec_[9] = {};
    // coupled draft sampling: its own round/step graphs (the argmax ones stay as they were), the request's
    // parameters and the penalty ring (mapped staging + device copies), the split scratch, token id -> subset index
    bool setup_coupled(std::string& err);
    cudaGraphExec_t round_exec_c_[9] = {};
    cudaGraphExec_t step_exec_c_[9] = {};
    bool coupled_ok_ = false, coupled_active_ = false;
    bool coupled_rec_ = false;   ///< record_forward: the full layer ends in the coupled sampler (draft coupled_j_)
    int coupled_j_ = 0;
    strata::kernels::SamplerParams *h_cparams_ = nullptr, *m_cparams_ = nullptr, *cparams_ = nullptr;
    int32_t *h_chist_ = nullptr, *m_chist_ = nullptr, *cring_ = nullptr, *dinv_ = nullptr;
    int32_t *h_q_ = nullptr, *m_q_ = nullptr;   ///< the drafts' q lists (mapped, max_t_ rows); the table's rejection band reads them
    void* cscratch_ = nullptr;
    const float* f32(const char* name) const;
    const uint16_t* bf16(const char* name) const;
    const void* q8(const char* name) const;

    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    bool ext_kv_ = false;
    int64_t ext_run_[2] = {};            ///< ... and the cells from K to V, of the K/V and of the scales
    int64_t ext_cells_ = 0;              ///< the cells bind_kv()'s memory holds
    const void* ext_at_[2] = {};         ///< ... and where it is
    /// SAGUARO_YARN_ELASTIC: the rotary position offset of the conversation drafted for (its session's level)
    int32_t rope_off() const { return ss_ != nullptr && ss_->rope_level ? strata::kernels::kRopeYarnOff : 0; }
    SessionState* ple_ss_ = nullptr;
    const WeightTable* wt_ = nullptr;
    const NativeHead* head_ = nullptr;
    const float* window_R_ = nullptr;
    int max_t_ = 0;
    int rope_slot_ = -1;
    int device_ = -1;   ///< the device `load` ran on: the public calls switch to it (layer split)
    int max_drafts_ = 1 << 30;
    bool hnorm_stream_ = false;
    bool q4_ = false, q4_head_ = false;
    uint8_t* dense4_ = nullptr;              ///< --mtp-q4: Q4_0 copies of the Q8_0 tensors
    std::vector<std::pair<std::string, uint64_t>> q4_off_;
    int dhead_type_ = -1;                    ///< the draft head subset's ggml type (the main head's, or Q4_0)
    std::string dvocab_path_;
    std::string vocab_file() const { return dvocab_path_.empty() ? rt_dir_ + "/draft_vocab.bin" : dvocab_path_; }
    /// --mtp <GGUF> (core/mtp_gguf.hpp: the drafter built at load from the file's NextN block): no folder, so the draft
    /// head is the first kGgufDraftVocab token ids unless --mtp-draft-vocab names a subset
    bool gguf_src_ = false;
    static constexpr int64_t kGgufDraftVocab = 65536;
    bool draft_vocab_raw(std::vector<uint8_t>& raw, int64_t n_vocab) const;
    /// a projection's weights for the draft layer's own pass: the Q4_0 copy under --mtp-q4, else the Q8_0 original
    const void* wq(const char* name, int& type) const;
    bool make_q4_dense(const std::vector<uint8_t>& blob, std::string& err);
    bool make_q4_head(std::string& err);
    void record_top2(int j);
    std::vector<int32_t> top2_, dvocab_host_;
    std::vector<float> lg_host_;
    // --pipeline-windows 2 (chain_launch)
    bool stage_source_R(int T, std::string& err);   ///< set_source_R's rows into the bound buffer
    bool force_on_ = false, chain_live_ = false;
    const float* src_R_ = nullptr;
    int32_t *h_force_ = nullptr, *m_force_ = nullptr;   ///< the forced tokens (mapped), -1 = the step's own pick
    cudaEvent_t ev_chain_ = nullptr;
    cudaEvent_t ev_step_[8] = {};                       ///< after each of the first n_early outputs
    int steps_seen_ = 0, chain_n_ = 0, chain_early_ = 0;
    int32_t chain_tok_[8] = {};
    float chain_prob_[8] = {};
    int64_t n_vocab_ = 0;
    uint64_t vram_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaGraphExec_t prefill_exec_[9] = {};
    cudaGraphExec_t prefill_dev_exec_[9] = {};
    PinnedRing pf_ring_;          ///< #1996: the records above go up from a pinned slot, not from the pageable vector they are built in
    int32_t* pf_dev_ = nullptr;   ///< E-4: a prompt's rows' token / step / position records, uploaded at once
    int64_t pf_cap_ = 0;          ///< its capacity in ints
    cudaStream_t side_ = nullptr;                    // the shared expert's branch of the draft graphs (CUDA)
    cudaEvent_t sh_fork_ = nullptr, sh_join_ = nullptr;
    cudaGraphExec_t round_exec_[9] = {};

    struct Tensor { std::string name, kind; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    std::vector<Tensor> tensors_;
    uint8_t* dense_ = nullptr;
    uint8_t* experts_ = nullptr;
    // Slot drafters borrow immutable weights and head; each still owns its state and scratch.
    bool owns_weights_ = true;
    bool owns_draft_head_ = true;
    void* state_arena_ = nullptr;
    QsaState st_;
    void* arena_ = nullptr;

    // mapped staging: tokens, step records (2*max_t rows), positions per head (2*max_t rows), the selected row,
    // the drafts out
    int32_t *h_tok_ = nullptr, *m_tok_ = nullptr, *h_step_ = nullptr, *m_step_ = nullptr;
    int32_t *h_pos_ = nullptr, *m_pos_ = nullptr, *h_row_ = nullptr, *m_row_ = nullptr;
    int32_t *h_out_ = nullptr, *m_out_ = nullptr;
    float *h_prob_ = nullptr, *m_prob_ = nullptr;   // each draft's probability under the draft layer
    // the draft head: the main head's rows for a token subset (rt/draft_vocab.bin), or the whole head
    uint8_t* dhead_ = nullptr;
    int32_t* dvocab_ = nullptr;
    int64_t n_dvocab_ = 0;
    // SAGUARO_MTP_HEAD2 (opt-in; PolyStrata's STRATA_QWEN4_DRAFT_HEAD2): the output matrix's 2-bit copy the
    // guesses are picked from (kernels/mtp_head2.hpp).  record_rest's head2 branch replaces the head product and
    // the logits' samplers; the copy's rows are the whole vocabulary's, so the ids need no subset remap.
    // CUDA and HIP only (the Metal engine keeps its own drafter).
    void* head2_ = nullptr;
    void* head2_scratch_ = nullptr;
    void* head2_guess_ = nullptr;   ///< max_t_ MtpHead2Guess rows: the step's picks, for mtp_head2_write
    int64_t head2_rows_ = 0;
    bool owns_head2_ = false;   ///< false for a --batch-mtp slot: the copy is the shared drafter's
    std::string rt_dir_;
    int64_t window_ = 0;        // attention over the last window_ cells (0 = every cell)
    int64_t prompt_len_ = 0;
    const int32_t* rr_res_ = nullptr;
    float rr_margin_ = 0.0f;
    int rr_lo_ = 6, rr_hi_ = 9;
    float* probs_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;   ///< argmax_rows' and row_top_prob_split's partials and counters
    uint8_t* top_scratch_ = nullptr;
    // device
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *row_ = nullptr, *ident_ = nullptr;
    float *Rin_ = nullptr, *R_ = nullptr, *emb_ = nullptr, *en_ = nullptr, *e2_ = nullptr, *hn_ = nullptr, *h2_ = nullptr;
    float *mixed_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *bo_ = nullptr;
    float* xn_ = nullptr;
    /// gr_read's scratch of the drafter's own (not the session's ss.block.gr: the last stage's verifier uses that one,
    /// and with --pipeline-windows a chain and that stage's window can run on the card at once)
    strata::kernels::GrWorkspace own_gr_;
    uint8_t* xq_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr;
    float* attn_scratch_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *y_ = nullptr, *sample_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr, *out_ids_ = nullptr;
    uint8_t* hit_xq_ = nullptr;
    unsigned long long* grp_ptr_ = nullptr;
    int32_t *grp_start_ = nullptr, *grp_counts_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float* sh_scratch_ = nullptr;
    uint16_t* x_bf16_ = nullptr;
    float* head_logits_ = nullptr;
    float* dummy_inj_ = nullptr;
    int64_t cap_ = 0, attn_scratch_floats_ = 0;
};

/// SAGUARO_MTP_DRAFT_PASSES (default off): one pass round of a batch round's MTP drafts (mtp_pass.cpp; the
/// host rules in mtp_pass.hpp, their unit test mtp_pass_rows_test).  One runner per engine: the pass drafter
/// (the solo drafter's weights and head shared, its own arena and staging, no K/V of its own - the
/// participants' rings carry the drafts' K/V) and the pass graphs' cache, keyed by the participants' order
/// the way the verifier's batch windows are keyed by their rows (verify.cpp capture_batch) and bounded the way
/// that cache evicts: past the bound the least recently used composition's graphs are freed and captured again
/// when needed (#997).
///
/// A round: pm_verdict builds it (the window's drafting members, row order, their uniform draft count from
/// mtp_pass.hpp's rules); round_begin launches every participant's window catch-up on its own drafter
/// (draft_front - the appends in it) and queues, behind the fronts' events on the pass stream, the seed
/// copies and the first draft's pass; round_poll (the pump's) lands each pass, reads its drafts and
/// probabilities out of the mapped words, reads the landed drafts' PLE rows ahead, stages the next pass's
/// records and launches it, and ends the round with the last pass's landings (every participant's sure_
/// set; a host-copy refusal ends it with the passes landed so far instead of an error, refused()).  The
/// slots' own chains are not started (draft_launch is not called for them): the runner owns the
/// round, and the caller reads the drafts with drafts(row)/probs(row) once round_poll returned 1.
///
/// Exactness: the pass graph's kernels are the multi-row forms the window's rows already run through, each
/// row bitwise what the one-row call gives it (qsa_decode_attn_batch_rows' contract, the mmvq / router /
/// grouped-expert / combine / gr-read / head multi-row forms' contracts), the records the pass stages are
/// stage_round's put()'s, and the K/V cells written are the per-slot steps' cells - so the drafts, the
/// probabilities and the accepted tokens are the per-slot path's.  A round whose participants' chain bounds
/// differ, or any of them in a mode the passes do not carry (coupled sampling, a chain rule, the forcing
/// graphs, the route-resident bias, mixed K/V formats or cards), goes slot by slot instead.
class MtpPassRunner {
public:
    MtpPassRunner() = default;
    ~MtpPassRunner();
    MtpPassRunner(const MtpPassRunner&) = delete;
    MtpPassRunner& operator=(const MtpPassRunner&) = delete;

    /// A round as pm_verdict builds it: the participants in row order (the window's drafting members), each
    /// window's argmax tokens and its first cell and accepted row, each front's rows, and the uniform draft
    /// count (round_drafts' answer, >= 1).
    struct Round {
        std::vector<MtpDrafter*> dr;      ///< the participants (the slot drafters), row order
        std::vector<int> slot;            ///< their slot numbers (the caller's bookkeeping)
        std::vector<const int32_t*> tok;  ///< each window's argmax tokens (the front's rows)
        std::vector<int64_t> p;           ///< each window's first cell
        std::vector<int64_t> a;           ///< each accepted row (the front catches up to p + a)
        std::vector<int> t;               ///< each front's rows (the window's kept count)
        int drafts = 0;                   ///< the uniform count (mtp_pass.hpp's mtp_pass_drafts)
    };

    /// The pass drafter: loads it with `rope_from`'s draft-layer weights shared (as every slot drafter's are) and
    /// binds it against `rope_from`'s head - load shares the weights only; bind is the head side (wt_, head_,
    /// n_vocab_, the logits carve, the subset head and the 2-bit copy, shared exactly as the slot drafters' are) -
    /// with no K/V of its own; sizes the attention's max_rows scratch, borrows `rope_from`'s rotary tables and
    /// creates the events.  `rope_from` must be bound by then (the wiring sets the runner up after the slot
    /// drafters bind against the solo drafter).
    /// `max_rows`: the most chain rows a pass takes (a window's rows - at most kVerifyMaxT).  Before the
    /// participants' prepare_fronts.
    bool setup(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_rows, int max_drafts,
               int64_t window, const MtpDrafter& rope_from, std::string& err);
    /// The participants' front graphs, captured now (the runner's setup: prepare_fronts per participant, so
    /// a round's first launch never captures a front).
    bool prepare(const std::vector<MtpDrafter*>& dr, int max_t, std::string& err);
    /// The round's uniform draft count if the participants carry passes - mtp_pass.hpp's rules (at least two
    /// participants, at most max_rows, their chain bounds the same under the launch's cap `n_drafts`) and the
    /// mode refusals (a coupled drafter, a chain rule, the forcing graphs, the route-resident bias, mixed K/V
    /// formats, cards or attention windows), the runner's own drafter's window/cap matching the participants' -
    /// and -1 when the window goes slot by slot, `why` naming the first reason (logged once by the caller;
    /// slot by slot is the default, not an error).
    int round_drafts(const Round& r, int cap, std::string& why);
    /// The round: every participant's window catch-up on its own drafter (draft_front, the appends in it)
    /// and the PLE read-ahead of the window's last token, then - queued behind the fronts' events on the
    /// pass stream - the seed copies and the first draft's pass.  The further passes launch from round_poll
    /// as each lands.  One round at a time: a second round_begin while one runs is an error (the caller's
    /// feasibility check keeps the groups' rounds apart; a busy runner sends the window slot by slot).
    /// A launch the host gate refuses (a give-back landing under every recapture) ends the round with no
    /// drafts - true returned, refused() true, as draft_launch's refusal ends the per-slot round - not an error.
    bool round_begin(Round& r, std::string& err);
    /// The pump's poll: 1 when the round is over - its last draft landed, or a host-copy refusal ended it
    /// short (refused() true then, drafts_n() the landed count) - 0 while it runs, -1 on an error (the engine
    /// ends, as a failed draft_poll does).
    int round_poll(std::string& err);
    /// The round's drafts and probabilities, row by row (valid once round_poll returned 1; the runner's own
    /// buffers until the next round).
    const int32_t* drafts(int row) const { return landed_[(size_t) row].data(); }
    const float* probs(int row) const { return landed_p_[(size_t) row].data(); }
    /// The landed draft count: all of them when the round ran its full chain, fewer when a refusal ended it
    /// short (refused()) - the caller copies this many.
    int drafts_n() const { return landed_n_; }
    bool idle(std::string& err);
    bool live() const { return live_; }
    /// Review #12 F1's shape on the passes: the round ended on a refused launch - a participant's host copy
    /// could not be kept under every recapture (a give-back landing in each capture-gate gap).  The round
    /// ended with the passes landed so far (refused at the first pass: none), every participant's sure_ set
    /// to that count; the caller serves on without the rest instead of ending the engine, as a refused
    /// per-slot chain does (MtpDrafter::chain_refused).
    bool refused() const { return refused_; }
    cudaStream_t stream() const { return drafter_.stream(); }
    uint64_t vram_bytes() const { return drafter_.vram_bytes(); }
    MtpDrafter& drafter() { return drafter_; }

private:
    struct Entry {
        std::vector<MtpDrafter*> parts;   ///< the participants' order (the cache key)
        cudaGraphExec_t seed_exec = nullptr;   ///< pass 0's graph (the rest over the seeded rows + the selects)
        cudaGraphExec_t chain_exec = nullptr;  ///< passes 1..drafts-1's graph (the front + appends + rest + selects)
        std::vector<uint64_t> epochs;     ///< the participants' host-epoch stamps at the capture
        uint64_t used = 0;                ///< the last graph_for that used it (the eviction order: least recent first)
    };
    bool stage_records(int j);                       ///< the mapped step/pos records of pass j (the rules' cells)
    bool launch_pass_at(int j, std::string& err);    ///< the gated launch of pass j's graph + its event
    Entry* graph_for(const Round& r, bool seed, std::string& err);   ///< the cache, keyed by the participants' order and bounded (kMaxCached, least recently used evicted)
    void drop_graphs();
    void prefetch_ple(int z, int32_t tok);
    bool live_ = false;
    bool refused_ = false;             ///< the round ended on a refused launch: the passes landed so far are its drafts
    int landed_n_ = 0;                 ///< the drafts landed so far (drafts_n())
    Round round_;
    int pass_j = 0;                    ///< the pass in flight (0: the seed pass; 1..drafts-1: a chain pass)
    std::vector<std::vector<int32_t>> landed_;    ///< the landed drafts, row by row
    std::vector<std::vector<float>> landed_p_;    ///< the landed probabilities
    std::vector<std::array<int32_t, 2>> prev_ple_; ///< the PLE read-ahead's history, row by row
    MtpDrafter drafter_;
    std::vector<cudaEvent_t> front_ev_;   ///< one per participant: after the front launch
    cudaEvent_t pass_ev_ = nullptr;       ///< after the queued pass work
    std::vector<Entry> cache_;
    uint64_t use_clock_ = 0;              ///< the graph_for use counter (the Entry::used stamps)
    /// The compositions cached at once: a pass carries at most kAttnRowsMax rows and a group's rounds reuse one
    /// composition, so eight is comfortably more than the groups' live working set; past the bound the least
    /// recently used composition's graphs are destroyed and captured again on its next round (the one-time cost a
    /// first capture pays anyway), so the drafter card's VRAM stays flat under dynamic membership and regrouping
    /// instead of growing with every composition a long --batch-mtp run sees (the verifier's batch cache frees
    /// its least recently used layouts the same way, #997).
    static constexpr size_t kMaxCached = 8;
    int max_rows_ = 0;
    int n_head_ = 0;
};

}  // namespace strata::core
