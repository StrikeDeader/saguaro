// include/saguaro_qfn/core/verify.hpp - plan v0.3 P6: the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in ONE captured graph, and the head's argmax is produced for every one of them.  Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU (measured on decode traces: 1.75x one token's misses for T=2, 2.4x for 3, 3.05x for 4).
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer) and a profile-filled VRAM expert tier with its residency table on the device.
#pragma once

#include <saguaro_qfn/core/window_graph.hpp>
#include <saguaro_qfn/core/window_guard.hpp>
#include <cstdio>

#include "saguaro_qfn/core/expert_source.hpp"
#include "saguaro_qfn/core/layer.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/kernels/loop_adapter.hpp"
#include "saguaro_qfn/kernels/sampler.hpp"
#include "saguaro_qfn/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <memory>
#include "saguaro_qfn/core/logit_bias.hpp"   // slot_bias_stage (batch-logit-bias)
#include <chrono>
#include <functional>
#include <map>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// 0.1.43 (SAGUARO_ADAPT_OVERLAP): the adaptive tier's copies still landing while a decode window runs.  The window's
/// residency tables are the baseline's (the swapped-in experts are resident from the window's first layer), but their
/// bytes arrive layer by layer: `run` holds a layer's plan (the first thing that lets the GPU read the layer's expert
/// slots) back until `landed >= layer` for a layer with a swap (`has[layer]`).  Set `active` only around one window.
struct AdaptGate {
    struct Tick { AdaptGate* gate; int32_t layer; };
    std::atomic<int32_t> landed{-1};      ///< the highest layer whose swap copies have landed (n_layers: all of them)
    std::atomic<bool> active{false};
    std::vector<uint8_t> has;             ///< per layer: a swap copies into this layer's slots
    std::vector<Tick> ticks;              ///< host-function contexts, one per layer and the final one (stable storage)
    const int32_t* dvals = nullptr;       ///< device [0..n_layers]: the source of those copies
    volatile int32_t* hland = nullptr;   ///< pinned host int the copy stream writes (a D2H copy of the layer number), instead of a host function; null: host functions
    int32_t reached() const {
        const int32_t a = landed.load(std::memory_order_acquire);
        if (hland == nullptr) return a;
        const int32_t b = *hland;
        return a > b ? a : b;
    }
};

class NativeHead;
class RemoteExpertOpt;

/// The CPU pool for a window: x_f (n_tok, n_embd), ids (n_tok, k) -> out (n_tok * k, n_embd), hit rows zeroed.
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert] slot or -1
    const int32_t* d_ram = nullptr;      ///< device [n_layers * n_expert]: the RAM tier's mirror, >= 0 = held (PLAN-turbo-live skip=ssd; null: no RAM-tier fact)
    float* d_skip_usage = nullptr;       ///< device [n_layers * n_expert]: the router counts the picks skip left out here (PLAN-turbo-live: the tier must still learn what was asked for)
    unsigned long long* turbo_stats = nullptr;   ///< device [16][3]: per counter bucket, the picks routed / dropped / skipped in the decode windows (PLAN-turbo-live's per-request line)
    const int32_t* h_res = nullptr;      ///< host [n_layers * n_expert] slot or -1 (when all >= 0 in stage: zero-doorbell)
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;   ///< E-6: host per-slot offsets when slots differ in size (null: slot * blob)
    int64_t n_slots = 0;                  ///< E-6: how many (for the device copy)
    int64_t blob = 0;
};

/// P124s: true when a verify error carries the #267 note's not-drained words ("did not finish within 5 s",
/// review F1: the gate is the note itself, so a gather-failure give-up or "the window never finished" counts too) -
/// a spin kernel is still on the card, and any teardown that syncs a stream (every ~Verifier, every cudaFree) would
/// wait on a kernel that may never end.  The serve loop's ERR paths check this and end the process there
/// (std::_Exit, as the CUDA-fault branch at the request loop does), so the server's pump never has to preempt it
/// with a SIGKILL (the 1.2.4 mortar box: "ERR verify batch: timed out at layer 20 ... did not finish within 5 s"
/// then exit -9).
bool verify_err_stuck_gpu(const std::string& err);

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    void set_remote_expert_opt(RemoteExpertOpt* opt) { remote_opt_ = opt; } // before init/capture

    /// The watchdog's view of the window in flight (issue #31): the layer, the GPU's sequence, the flags.
    void diag(std::FILE* f) const;
    /// #649 (SAGUARO_VERIFY_TRACE=1, opt-in): the last windows' host-side handshake events and the GPU's breadcrumbs
    /// (in mapped memory, so they read while the GPU hangs).  Nothing when the trace is off.
    void trace_dump(std::FILE* f) const;

    /// #267: raise every flag the window's spin kernels wait on past any ring (UINT32_MAX), so a window the GPU
    /// cannot finish drains instead of staying resident, then wait up to `timeout_ms` for its streams.  With
    /// `poison` (the serve watchdog, which ends the process right after): the window ran on whatever the flags
    /// guarded, so this verifier refuses every later window either way.  Without it (a window that timed out on
    /// its own 20 s host wait, PLAN-p124x): a stream that DRAINED holds no spin kernel any more - the failed
    /// window's request still ends with the timeout error, but the handshake words go back to their no-window
    /// values and the verifier takes the next window; a stream that did not drain poisons it, as before, and a
    /// split's verifier (a next stage, an incoming hand-off word) stays poisoned on a drained re-arm too.
    /// True when the streams finished; `re_armed`, when given, says so only when the verifier will take another
    /// window (drained, not poisoned, not a split) - P124x review F3: the engine's note must not let the server
    /// read a still-closed verifier as recovered.
    bool release_gpu_waits(int timeout_ms, bool poison = true, bool* re_armed = nullptr);

    /// The #267 note after a window's OWN host wait timed out (P124x F3): release with the re-arm rule and word
    /// it three ways - did not drain (fatal), drained and re-armed (the request ends, the engine goes on),
    /// drained but still closed (a split: fatal, one failed request earlier than the stale-verifier shape).
    std::string timed_out_note();

    /// `max_t` <= kVerifyMaxT (<= kVerifyWideMaxT with SAGUARO_BURST_WIDE on; the engine passes at most
    /// kVerifyMaxT while it is off).  `head` may be null (the canonical head is then run per token).
    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows are gathered here from `ss.ple_prev` and the tokens.  Captures the T-token graph on first use.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// Diagnostics: row `t` of the last window's head logits (n_vocab floats) to the host. Valid after run().
    bool copy_logits(int t, float* host) const;
    /// The same row where it lies on the head's card (null before a window; the model host copies it into its own).
    const float* device_logits(int t) const {
        if (next_ != nullptr) return next_->device_logits(t);
        return head_logits_ == nullptr || t < 0 ? nullptr : head_logits_ + (size_t) t * (size_t) n_vocab_;
    }
    int64_t vocab() const { return next_ ? next_->vocab() : n_vocab_; }
    /// #879 GUARD: the first row of the last finished window (run, batch_poll, pl_finish) whose head
    /// logits held a NaN or an infinity, else -1; nonfinite_pos() is that row's position.  Every window graph
    /// checks its T rows on the device beside the greedy pick (logits_nonfinite_rows into mapped flags, read after
    /// the sync the window already does: no extra sync).  On the stage with the head (a layer split asks the last
    /// stage).  SAGUARO_NAN_GUARD=0: off (always -1).  SAGUARO_NAN_INJECT=<n>[,<n>...] (debug): the n-th window the
    /// guard checks in this process (counted from 1 over every stage-with-head verifier: prompt-tail windows, decode
    /// windows and batch windows alike) reports row 0 as non-finite, so the whole response can be tested.
    int nonfinite_row() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_row() : nf_row_; }
    int64_t nonfinite_pos() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_pos() : nf_pos_; }
    /// Row t of the last window (a batch window: each slot's own rows) held a non-finite logit.
    bool nonfinite_in(int t) const {
        if (next_ != nullptr && !last_stage()) return next_->nonfinite_in(t);
        return t >= 0 && t < 32 && ((nf_mask_ >> t) & 1u) != 0;
    }
    static bool nan_guard_on();
    /// The most tokens one window holds (`init`'s `max_t`; 0 before it).
    int max_t() const { return max_t_; }
    /// The sampling the verify window's head applies (temperature / top_p / top_k / seed).  Set per
    /// request; greedy by default.  The sampling itself runs OUTSIDE the captured graph - its
    /// parameters would otherwise be baked forever - so this can change between requests freely.
    void set_sampling(const strata::kernels::SamplerParams& sp) {
        sampling_ = sp;   // row t of a window at pos0 draws Philox(seed, pos0 + t): see run()
        sampling_.logit_bias = logit_bias_host_.empty() ? nullptr : logit_bias_device_;
        if (next_) next_->set_sampling(sp);
    }
    // One request's fixed vocabulary bias. Empty clears it; copied only when changed, on the final stage's device.
    bool set_logit_bias(const std::vector<float>& bias, std::string& err);

    /// The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len`
    /// int32 slots at that stride (`strata::kernels::penalty_rows` builds them), most recent token LAST, unused
    /// front slots -1 (the kernel reads only the tail window).  Row t follows the window's drafts 1..t - staging
    /// row 0 alone (before 0.1.19) left the drafted rows with unwritten histories.  Null disables the penalties
    /// entirely - the neutral run's sampling call is byte-for-byte what it was.  The engine re-uploads the rows
    /// before every window; the buffer must hold kVerifyMaxT rows and stay alive across the request.
    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }
    /// PROBABILISTIC DRAFT ACCEPTANCE (core/spec_prob.hpp; the method comes from the temperature table,
    /// core/verify_method.hpp - the sampled band judges by rejection, no per-engine switch): for the NEXT run() only,
    /// judge the window's first `n_q` drafts against the drafter's distributions `q` (host memory, n_q rows of
    /// kSpecQStride int32: ids, -1 terminated, then probabilities as float bits) with rejection sampling instead of
    /// exact match; the drafts past `n_q` (a lookup chain's tail) are point masses.  Has no effect on a greedy
    /// request (the table's greedy band), a window of one token, or where the split sampler cannot run - those take
    /// the exact-match path.  Cleared by run().
    void set_spec_q(const int32_t* q, int n_q) {
        spec_q_ = q;
        spec_nq_ = n_q;
        if (next_) next_->set_spec_q(q, n_q);
    }
    /// Counters of the rejection path (windows judged, drafts kept / offered over its rows with a q list).
    int64_t spec_windows = 0;

    /// Off: `run` skips the request's head sampling and `out` is the recorded greedy pick.  For windows whose
    /// picks are discarded - a prompt read through windows commits every token - so they cost no sampler launch
    /// or sync and never read a history staged for another position.
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }

    /// LAYER SPLIT (multi-GPU): this verifier runs layers [layer_begin, layer_end) of every window.  A stage that
    /// does not start at layer 0 takes its residual from `handoff_in` instead of embedding the tokens; a stage that
    /// does not end at the last layer writes its residual to `handoff_out` and has no head.  The hand-off holds,
    /// per token, the residual R (hc x n_embd), the last layer's pending write bo (n_embd) and inject (hc): the next
    /// stage folds that write into its first read exactly as the unsplit window does, so the split is bit-exact.
    /// Both pointers must be device-visible (mapped pinned memory, portable when the stages are on two devices).
    /// Set before `init`.  Default: the whole model, no hand-off.
    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }
    /// The rows the hand-off buffers of `set_stage` hold (0: kVerifyMaxT, the default).  More than --batch's 8 slots on a
    /// layer split: the pipelined slot groups write their rows at hbase = group * rows-per-group, one row per slot.
    void set_handoff_rows(int rows) { handoff_rows_ = rows; }
    /// Is the zero-doorbell graph the one a batch window would run now (every expert of the stage in VRAM by the host
    /// table)?  Looks at the table, as each window does.  (SAGUARO_ADMIT_MERGE_FIRST's gate.)
    bool ar_live() { refresh_ar(); return ar_on(); }
    /// SAGUARO_SPLIT_OVERLAP=1 (opt-in; stages on DIFFERENT devices only): the hand-off carries a ready flag (one
    /// mapped word per hand-off buffer: host and device addresses).  The writing stage raises it from the GPU when
    /// its hand-off is out (handoff_publish); the reading stage's window graph waits on it (wait_flag_ge) - so the
    /// next stage's graph is launched while this stage is still running, and the host no longer syncs between the
    /// stages.  Null (the default): the old order - sync, then launch the next stage.  Set before `init`.
    void set_handoff_flags(uint32_t* in_host, uint32_t* in_dev, uint32_t* out_host, uint32_t* out_dev) {
        hflag_in_h_ = in_host; hflag_in_d_ = in_dev; hflag_out_h_ = out_host; hflag_out_d_ = out_dev;
    }
    /// The next stage: `run` and `commit` continue into it (its pool calls get `next_user`); sampling settings
    /// and `final_R` are the last stage's.
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    /// floats per token in a hand-off buffer
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }

    /// Per-request Looped adapter configuration (propagates down `next_` to every stage in a layer split):
    /// `passes == 1` switches to a lazily-captured stock single-pass CUDA graph bank (bypassing extra passes,
    /// LoRAs, workspace/mixer, and LoopCD); `passes >= 2` runs the loaded looped graphs with live per-token
    /// LoopCD-Hidden (`cd_omega`, optional `<think>`-span gating starting from `in_thinking`).
    bool set_loop_request(int passes, float cd_omega, bool cd_thinking, bool in_thinking, std::string& err);

    /// Update the committed `<think>`-span tracking state on this stage and any successors without changing `passes`.
    void set_loop_cd_in_thinking(bool in_thinking);

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.
    bool commit(int n_keep, std::string& err);

    // ================================ SEVERAL SEQUENCES IN ONE WINDOW ================================
    //
    // A batch window holds S INDEPENDENT sequences, one token each: row s is slot s, at slot s's own position,
    // reading and writing slot s's own state (GDN recurrence and conv history, QSA K/V and indexer, PLE history),
    // which lives in `slots[s]` - a session carved like this verifier's own (same layer range, same max_cells).
    // Everything that is per row already (hyper-connections, dense projections, router, shared expert, the
    // routed experts on the GPU and the CPU, the head) runs once over the S rows, so the weights are read once
    // per window for all the sequences.  Row s's arithmetic is the single-token window's, so a slot's greedy
    // tokens are its solo greedy tokens (modulo the multi-token CPU kernel choice: SAGUARO_IQ_MT_MIN=1).
    //
    // `init_slots` once after `init` (S <= max_t); a layer split's stages each get their own sessions.
    bool init_slots(const std::vector<SessionState*>& slots, std::string& err);
    int n_slots() const { return (int) slots_.size(); }
    /// The device addresses of `slot`'s session changed (its arrays grew elsewhere, or it holds another conversation):
    /// the batch graphs with a row of it are captured again.  No window or deferred commit of the slot may be pending.
    void slot_moved(int slot);
    /// --batch-mtp: slot rotation makes many row layouts, so bound the captured batch graph pairs (LRU). 0 = unbounded.
    void set_batch_graph_limit(size_t n) { batch_graph_limit_ = n; }
    size_t batch_graph_limit() const { return batch_graph_limit_; }
    /// The VRAM a batch layout's graph pair took when captured (measured, the mean; 0 before the first), and the layouts
    /// held now: what the server keeps free for the layouts still to come.
    uint64_t batch_graph_bytes() const { return bgraph_n_ ? bgraph_bytes_ / bgraph_n_ : 0; }
    size_t batch_layouts() const { return exec_bm_.size(); }
    uint64_t batch_captures() const { return batch_captures_; }   ///< batch window graphs captured so far

    // ---- The batch windows, one stage at a time (one GPU is a pipeline of one stage).  A window of one slot group is
    // launched on ONE stage and the host serves the rings of every stage that has a window in flight from one thread
    // (batch_poll does not block), so stage k can run group g while stage k+1 runs group g-1.
    /// Launches the window of `rows` (a slot's rows contiguous: its token, then its drafts; a slot not listed is not
    /// touched, so an idle one keeps its conversation) at hand-off rows [hbase, hbase + S): groups never share one.
    /// `defer` false: every row is kept, the commit queued right behind the window.  True: commit_deferred(hbase, ...)
    /// queues it once the host knows each slot's accepted prefix; another window launched here first saves the pending
    /// window's commit inputs.
    bool batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos, bool defer,
                           std::string& err);
    /// 1 = this stage's window (and a commit queued with it) is done, the last stage's picks in batch_out; 0 = still
    /// running; -1 = an error (err).  Serves every layer that has rung so far.  `wait`: nothing else needs this thread,
    /// so it stays until the window is done.
    int batch_poll(PoolMultiFn pool, void* user, std::string& err, bool wait = false);
    /// Queues the deferred commit of the window launched at `hbase` (keep[slot] rows of each of its slots) on this
    /// stage's stream, without waiting.  No-op when none is pending there.
    bool commit_deferred(int hbase, const int* keep, std::string& err);
    /// SAGUARO_SPEC_PIPE: the window at `hbase` is committed whole before its verdict, so the next one (made of guesses)
    /// can start here; what the verdict may take back is kept aside.  Then spec_accept, or spec_rollback (which also
    /// drops the window at `dependent`) followed by commit_deferred with the real prefix.
    bool spec_commit(int hbase, std::string& err);
    /// ... possible: its commit inputs are still the arena's (no other conversation's window ran here after it).
    bool spec_live(int hbase) const {
        const auto it = dwin_.find(hbase);
        return it != dwin_.end() && arena_holds_ == hbase && it->second.save < 0;
    }
    bool spec_mark(int slot, std::string& err);   ///< ... a window of one row, which keeps it itself
    void spec_accept(int hbase);
    bool spec_rollback(int hbase, int dependent, int lone_slot, std::string& err);
    bool spec_settled(std::string& err);   ///< waits until what spec_rollback queued has run
    void set_spec_pipe(bool on) { spec_pipe_ = on; }
    /// Room to save the commit inputs of `n` deferred windows (one per pipelined group), allocated now.
    bool reserve_deferred(int n, std::string& err);
    bool deferred_pending() const { return !dwin_.empty(); }
    /// The group at `hbase` can be launched here without waiting: its last deferred commit has run.
    bool batch_launch_ready(int hbase);
    void batch_ended() { b_running_ = false; b_mark_.end(); }
    /// The events after this stage's queued commits, for a thread that must wait for one slot's last write and not for
    /// the windows behind it.  Taken on the serving thread; the events live as long as the verifier.
    void commit_events(std::vector<std::pair<int, cudaEvent_t>>& out) const {
        for (const auto& kv : dcommit_ev_) if (kv.second != nullptr) out.emplace_back(device_, kv.second);
    }
    bool batch_busy() const { return b_running_.load(std::memory_order_acquire); }
    /// Serves the layers of this stage's window that have rung (the CPU pool and the flags), with no CUDA call: 1 once
    /// every layer is served (or the window raises no host doorbells), 0 while one is still to ring.  batch_poll
    /// calls it, unless set_external_serve(true) moved it to a thread of its own (SAGUARO_PIPED_CONCURRENT: a CUDA
    /// call can wait for the driver's lock while another thread holds it waiting for the GPU, whose window waits
    /// for its doorbell, #31); batch_poll then makes no CUDA call before every layer is served.
    int batch_serve(PoolMultiFn pool, void* user);
    void set_external_serve(bool on) { ext_serve_.store(on, std::memory_order_release); }
    /// SAGUARO_STAGE_SERVE: another thread serves the doorbells of this verifier's run() and pipelined windows
    /// (serve_external); `wake` is called at each such launch, `served` on the launching thread once every layer of a
    /// window is served (the server's dispatch is idle then).  The launching thread only waits and checks.  Unset:
    /// the windows serve themselves.  Not for windows with --remote-expert-opt, the PCIe balance or an adaptive gate.
    /// `runs` false: run() windows serve themselves (on the calling thread), only the pipelined ones go to the server.
    void set_external_server(std::function<void()> wake, std::function<void()> served, bool runs = true) {
        xwake_ = std::move(wake);
        xserved_ = std::move(served);
        x_runs_ = runs;
    }
    bool external_busy() const { return x_running_.load(std::memory_order_acquire); }
    /// Serves the layers of the external window in flight that have rung, with no CUDA call: 1 when none is in flight
    /// or every layer is served, 0 while one is still to ring, -1 on a failure (the launching thread reports it).
    int serve_external(PoolMultiFn pool, void* user);
    /// A slot's sampling (temperature / top_p / top_k / min_p / seed; the penalties count over set_slot_history's
    /// window on every backend):
    /// its row is drawn again on the last stage with Philox(seed, position), as a solo window draws it.  Greedy by
    /// default.  Set on the first stage, it reaches the last.
    void set_slot_sampling(int slot, const strata::kernels::SamplerParams& sp) {
        if (slot >= 0 && slot < (int) slot_sp_.size()) slot_sp_[(size_t) slot] = sp;
        if (next_) next_->set_slot_sampling(slot, sp);
    }
    /// batch-logit-bias: a slot's request's logit_bias - `bias` dense over the vocabulary (n_vocab floats, -inf a ban:
    /// saguaro_qfn/core/logit_bias.hpp's parse_logit_bias), empty for none.  Set at every admission beside
    /// set_slot_sampling (an empty one clears the slot's last request's bias).  Kept on the last stage only (its head
    /// samples): the host copy, and on CUDA a device copy uploaded by sample_rows on the window's own thread, after
    /// the window (never under a capture).  A slot with no bias samples exactly as before (byte-identical picks).
    /// False: the size is not the vocabulary's (`err`).  Set on the first stage, it reaches the last.
    bool set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err);
    /// The slot's bias as the sampling stage holds it (empty: none) - for the tests and the trace.
    const std::vector<float>& slot_logit_bias(int slot) const;
    /// The rows of the slot's current request picked WITH its bias so far (reset by set_slot_logit_bias): a biased
    /// request that ends with none was answered by a path that cannot apply it - said at the slot's end (generate.cpp).
    uint64_t slot_bias_rows(int slot) const;
    /// The stage whose head samples: the last of a layer split, or the only one (le_ -1 = "to the last layer" - the
    /// Metal window and a single-GPU stage before init fills it in; live test 1: last_stage() read -1 as "not last" on
    /// Metal, so set_slot_logit_bias kept nothing there and every slot answered unbiased).
    bool sampling_stage() const { return g_ != nullptr && strata::core::slot_bias_stage(le_, g_->n_layers); }
    /// A slot's history for its next batch window's penalties (`ids`: the tokens its sessions hold - the prompt,
    /// then every token a window fed - most recent last; the window's own rows follow it).  Metal reads it in
    /// batch_launch_rows' host sampling (the pointer must stay valid through that call; it is dropped there);
    /// CUDA/HIP reads it in sample_rows once the window's last stage is served (the pointer must stay valid until
    /// then - the slot's ids change only once its window's verdict is processed).
    void set_slot_history(int slot, const int32_t* ids, int64_t n) {
        if (slot < 0) return;
        if ((size_t) slot >= slot_hist_.size()) slot_hist_.resize((size_t) slot + 1, {nullptr, 0});
        slot_hist_[(size_t) slot] = {ids, n};
    }
    const int32_t* batch_out() const { return b_out_; }
    bool last_stage() const { return g_ != nullptr && le_ == g_->n_layers; }
    /// commit() returns without waiting for its graph (a single-GPU session sets it): the next window follows it on
    /// the same stream and the drafter reads nothing it writes, so it overlaps the draft. Whoever reads or writes
    /// the session from another stream or the host afterwards (a new request, a checkpoint, a snapshot, the prompt
    /// path, the end of a run) calls wait_commit() first.  SAGUARO_COMMIT_SYNC=1 keeps the wait.
    static void set_commit_async(bool on);
    /// Waits for the last commit graph when commit() did not (an event recorded after it, not the whole device);
    /// false with `err` when it failed.  Free when nothing is pending.
    bool wait_commit(std::string& err);

    // ---- PIPELINED WINDOWS (--pipeline-windows, a layer split on two GPUs).  One conversation's windows with the
    // stages overlapped: stage 0 runs window K+1 while stage 1 still runs window K.  The same window as `run`, driven
    // without blocking the host, so one host thread keeps a window in flight on each stage (the batch pipeline's
    // pattern, batch_launch / batch_poll, for one sequence with drafts).  Two verifiers per stage (one per window
    // parity) share the stage's stream and each has its own hand-off.  `pl_launch` stages and launches (it never
    // captures: `capture_all` first, with nothing in flight), `service` serves the layers whose doorbells have rung
    // and returns at once, `done` polls the window's completion, `pl_finish` reads the picks, `pl_commit_async`
    // queues the commit.  Nothing chains to `next_`: the caller drives every stage.
    /// The compute stream to use instead of a private one (the two verifiers of one stage share it).  Before `init`.
    void set_stream(cudaStream_t s) { ext_stream_ = s; }
    /// Free VRAM that batch window graphs leave to other launches: older layouts are freed first (the last 4 stay; 0: off).
    void set_graph_room(uint64_t bytes) { graph_room_ = bytes; }
    /// Frees batch window graphs, oldest first, until `room` bytes are free on the card or `keep` layouts are left.
    bool free_graphs(uint64_t room, size_t keep, const std::vector<int>& but, int& freed, std::string& err);
    /// Every layer copies the token rows to the host (doorbell_publish), not only the layers with a routed expert
    /// outside the VRAM tier by the device's residency table: with windows in flight the adaptive tier marks an
    /// expert evicted on the host (the pool then computes it on the CPU) before the device table follows.  Also turns
    /// the device-planned layers (E-6) off, which read the device table this mode lets lag.  Before the first window
    /// (its graphs are captured there).
    void set_always_publish(bool on) {
        always_publish_ = on;
        if (on) device_plan_ = false;
    }
    /// 0.1.43: the adaptive tier's overlap gate (see AdaptGate).  Refused (false) with the device-planned layers (E-6),
    /// which never ask the host.  The pointer must outlive the verifier's windows.
    bool set_adapt_gate(AdaptGate* g) {
        if (g != nullptr && device_plan_) return false;
        adapt_gate_ = g;
        return true;
    }
    double ms_gate = 0;   ///< host time spent holding a layer's plan for the adaptive copies (decode timing prints it)
    cudaStream_t stream() const { return cs_; }
    int device() const { return device_; }
    /// Capture every window size and the commit graph now (a capture syncs the stream: never with a window in flight).
    bool capture_all(std::string& err);
    bool pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    /// Stage a window ahead of its launch (positions, and the PLE rows from `ple_prev` = the two tokens before the
    /// window as they WILL be, their pages prefetched).  A later `pl_launch` of the same window (T, pos0, tokens, and
    /// `ss.ple_prev` equal to `ple_prev` by then) skips the staging; anything else stages again.
    bool prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err);
    /// 1: every layer served; 0: the GPU has not reached the next layer yet; -1: an error (`err`).
    int service(PoolMultiFn pool, void* user, std::string& err);
    bool in_flight() const { return fl_active_; }
    /// The window's graph (and its profile copy) completed; false while it runs.  An error sets `err`.
    bool done(std::string& err);
    /// After `done`: the profile, the last stage's host sampling and picks (`out` may be null on an earlier stage).
    bool pl_finish(int32_t* out, std::string& err);
    /// The commit without a host sync; `ss.ple_prev` advances now (host side).  A second call for the same window
    /// (after its state was restored) replays it with another count.
    bool pl_commit_async(int n_keep, std::string& err);
    /// Fold another verifier's counters and GPU profile into this one's (the two verifiers of one stage report once).
    void absorb_stats(Verifier& o);
    /// The watchdog's line for a pipelined verifier: in flight, layers served, the GPU's ring and flags, its events.
    void diag_pipelined(std::FILE* f, const char* name) const;

    /// Measurement hook (SAGUARO_LOGPOS): after run(), write one line per row t of the last window's head -
    /// "pos target logprob top top_logprob hit extra_logprob target_logprob_without_extra" - where row t is the
    /// distribution at pos0 + t, targets[t] is the token at pos0 + t + 1, extra_logprob is the log-probability of
    /// `extra_id` in the same row, and the last column is the target's log-probability in that row renormalized
    /// over every token but `extra_id` (both nan when they do not apply).  A layer split's earlier stage forwards
    /// to the stage that holds the head.
    bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                         std::string& err);

    /// Token t's residual after the last layer, (hc, n_embd) on the device, valid until the next `run`.
    const float* final_R(int t) const;
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }
    /// DFlash2 (before init): keep the completed outputs of these layers (zero-based; the mean of the hc streams) for every row of
    /// each window in a device buffer, tap_dev() = [max_t][n_taps][n_embd] floats, valid until the next window.  Single-stage
    /// verifiers only; SAGUARO_TAP_FILE (research dump) turns the same buffer on without this call.
    void set_taps(const std::vector<int>& layers) { tap_req_ = layers; }
    /// DMTP (before init): the taps are SGLang's "post_next_hc_mix" instead: for a layer L below the last, the attention mix
    /// (the hyper-connection read's output) of layer L + 1; for the last layer, the final mixer's output (the head's input).
    void set_taps_mix(const std::vector<int>& layers) { tap_req_ = layers; tap_mix_ = true; }
    /// LAYER SPLIT (PLAN-bl36): on a split every stage's verifier captures the taps its layers produce into its own
    /// tap_dev() ([max_t][owned][n_embd], tap_split.hpp's mapping) and copies them peer to peer into the gatherer's
    /// staging (`gather_dev`, on `gather_dev_id` - the last stage's card, the drafter's) with every window, the
    /// hand-off's rule; without peer access the engine refuses DMTP on the split at setup.  `chain_idx` is this
    /// stage's place in the chain (0 first); a stage whose `gather_dev` is itself (the gatherer) reads the staging
    /// through tap_dev() (set_taps_gather_self).  The drafter reads tap_dev() before dm.draft, after the chain's
    /// own hand-offs have ordered the copies.  Set before init, on every stage.
    void set_taps_gather(const float* gather_dev, int gather_dev_id, int chain_idx) {
        tap_gather_ = gather_dev; tap_gather_dev_ = gather_dev_id; tap_chain_idx_ = chain_idx;
    }
    /// The gatherer's own stage: it reads the staging through tap_dev() (no copy of its own rows).
    void set_taps_gather_self() { tap_gather_self_ = true; }
    const float* tap_dev() const { return tap_dev_; }
    bool tapping() const { return tap_on_; }

    /// The GPU plan the pool writes each layer (VRAM hits + the PCIe share of the misses); give it to the
    /// dispatch (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }
    /// Plan v0.3 P6: split the window into two token groups and pipeline the CPU experts of one with the GPU work
    /// of the other (default on).  Set before the first `run`.
    void set_split(bool on) { split_ = on; }
    /// Plan v0.3 P6: how the PCIe share of the misses reaches the GPU: 0 = DMA into staging (the copy engine works
    /// beside the CPU; best when the CPU is compute-bound, the i-quants), 1 = the grouped kernel reads the mapped
    /// arena directly, 2 = a copy kernel stages it inside the graph (no API calls on the pool's thread; best when
    /// the CPU is RAM-bound, Q2_0).  Set before the first `run`.
    void set_pcie_mode(int mode) { sink_.pcie_mode = mode; }
    /// Called before every window this verifier launches (run, the batch and pipelined launches): the device's
    /// residency table catches up with the host's (the adaptive tier's evictions while its copies are in flight).
    /// It gets this verifier's stream; false (with the message in `err`) fails the launch.
    void set_pre_launch(std::function<bool(cudaStream_t cs, std::string& err)> f) { pre_launch_ = std::move(f); }
    /// the pool never plans a PCIe share (--pcie-frac 0): the window skips that path.  Before the first run.

    /// The PCIe count of each layer from measured costs (PcieModel) instead of a fixed share: the spin kernels stamp
    /// each step's GPU work (the plan's arrival, the PCIe part's start, the wait for the CPU's rows; GPU clock), the host
    /// times its pool, and after each window *model (the dispatch's) takes the costs. One GPU, no batch slots. Set
    /// before `init` (the stamps are captured). `paused`: a request's own --pcie-frac holds meanwhile.
    void set_pcie_balance(PcieModel* model) { bal_ = model; }
    void pause_pcie_balance(bool paused) {
        bal_paused_ = paused;
        if (bal_ != nullptr && m_bal_ != nullptr) bal_->on = !paused;
    }
    bool pcie_balance_on() const { return bal_ != nullptr && m_bal_ != nullptr; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    int64_t windows = 0;
    /// SAGUARO_VERIFY_PROFILE=1 - GPU stage times of the windows since the last call (ms per
    /// window), as one line; empty when off.
    std::string profile_report();
    /// SAGUARO_VERIFY_PROFILE: the same stage split, one line per window size T (bench: with SAGUARO_SPEC_T_CYCLE). Resets.
    std::string profile_by_t_report();
    /// SAGUARO_ROUTE_STATS=1: per window size, the routed experts per layer: distinct, and new per row (not in the rows before it). Resets.
    std::string route_stats_report();

private:
    RemoteExpertOpt* remote_opt_ = nullptr;
    bool capture(int T, std::string& err);
    // batch windows (see init_slots)
    std::vector<SessionState*> slots_;
    bool batch_rec_ = false;               ///< record_window is capturing a batch window
    int row_base_ = 0;                     ///< ... its hand-off rows start here (a pipeline group's own rows)
    int brow_[8] = {};                     ///< ... and row t is slot brow_[t]
    bool last_batch_ = false;              ///< the last run was a batch window (set_plan_slot: one group)
    std::map<std::vector<int>, cudaGraphExec_t> exec_bm_, commit_bm_;   ///< full row layout avoids slot-ID collisions
    std::map<std::vector<int>, uint64_t> bm_used_;   ///< last use of each captured layout (LRU)
    std::vector<cudaGraphExec_t> bm_gone_;   ///< slot_moved's graphs: freed at a launch, once the stream has run them
    void free_gone_graphs(bool wait);
    uint64_t bm_tick_ = 0;
    size_t batch_graph_limit_ = 0;         ///< 0: keep every captured batch graph (0.1.39); N: LRU-evict beyond N layouts
    uint64_t bgraph_bytes_ = 0, bgraph_n_ = 0, bgraph_evictions_ = 0;   ///< batch_graph_bytes; evictions (and reliefs) so far
    uint64_t batch_captures_ = 0;
    int last_rows_[8] = {};                ///< the slots of the last batch window's rows
    int row_level(int slot) const;
    std::vector<int> bkey(const int* rows, int S, int hbase) const {   // #871: the doorbell variant has its own graphs
        std::vector<int> k = batch_key(rows, S, hbase);
        k.push_back(ar_off_ ? 1 : 0);
        for (int t = 0; t < S; ++t) k.push_back(row_level(rows[t]));   // (the slots' RoPE levels are baked in too)
        return k;
    }
    static std::vector<int> batch_key(const int* rows, int S, int hbase) {
        std::vector<int> k;
        k.reserve((size_t) S + 1);
        k.push_back(hbase);
        for (int t = 0; t < S; ++t) k.push_back(rows[t]);
        return k;
    }
    // batch_launch / batch_poll (with external serving, batch_serve runs on another thread: running and the served
    // layer count are atomics, set by batch_launch before running)
    std::atomic<bool> b_running_{false};
    WindowMark b_mark_, fl_mark_, run_mark_;   // this verifier's windows in the device's count (window_guard.hpp)
    std::atomic<int64_t> b_k_{0};
    // #9342 (Strata PR 9342): the zero-doorbell verdict (ar_on()) the in-flight batch window was captured and
    // launched with - batch_launch_rows stores it with the rows, and batch_serve / batch_poll serve the STORED
    // verdict for the window's whole life.  A loan, a shrink or a swap landing between launch and service must
    // not flip the window to the other variant's service: the launched graph then waits for doorbell rings the
    // host now withholds (or finishes without ringing any) and the window times out at its first layer (#267).
    std::atomic<bool> b_ar_{false};
    int64_t b_steps_ = 0;
    bool b_ple_ = false;            ///< batch_serve reads the window's PLE rows beside layer 0 ...
    uint32_t b_ple_rows_[strata::kernels::kVerifyMaxT * strata::kernels::PLE_N_HEADS] = {};
    std::string b_ple_err_;         ///< ... and why it could not
    std::atomic<bool> ext_serve_{false};
    // when a layer was last served (steady clock ticks): the serving thread writes it, batch_poll's checks read it
    std::atomic<int64_t> b_last_{0};
    void ring_now() {
        b_last_.store((int64_t) std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
    std::chrono::steady_clock::time_point last_ring() const {
        return std::chrono::steady_clock::time_point(
            std::chrono::steady_clock::duration(b_last_.load(std::memory_order_acquire)));
    }
    std::chrono::steady_clock::time_point ext_checked_{};   ///< batch_poll's last check with external serving
    // set_external_server: the window the server thread serves (run() or pl_launch).  The launching thread writes the
    // shape, then x_running_; the server writes x_k_ (and clears x_running_ before it publishes the last layer)
    std::function<void()> xwake_, xserved_;
    std::atomic<bool> x_running_{false}, x_failed_{false}, x_nopool_{false};
    std::atomic<int64_t> x_k_{0};
    int64_t x_total_ = 0;
    int x_T_ = 0, x_G_ = 1;
    bool x_ple_ = false;
    std::vector<uint32_t> x_ple_rows_;
    std::string x_err_;
    std::chrono::steady_clock::time_point x_since_{};   ///< (the server's) the last layer served, for ms_wait
    bool x_runs_ = true;    ///< set_external_server's `runs`
    bool fl_ext_ = false;   ///< the pipelined window in flight is served externally
    // #9342 (Strata PR 9342): the zero-doorbell verdict (ar_on()) the pipelined window in flight was captured
    // and launched with - pl_launch takes it once, after refresh_ar, and service serves the STORED verdict for
    // the window's whole life.  A loan landing between launch and service must not flip the window to the other
    // variant's service: the launched graph then waits for doorbell rings the host now withholds (or finishes
    // without ringing any) and the window times out at its first layer (#267).
    bool fl_ar_ = false;
    bool external_window() const;
    void start_external(int T, int G, int64_t total, bool ple, const uint32_t* ple_rows);
    /// The launching thread's checks while the server serves: a graph that ended (or failed) with a layer still to
    /// ring (`query`: the graph's state, asked at most every millisecond), no ring for 20 s, the server's failure.
    /// 0: keep waiting; -1: `err`, and the window is no longer served.
    int check_external(const std::function<cudaError_t()>& query, std::string& err);
    int32_t b_out_[8] = {};
    std::vector<strata::kernels::SamplerParams> slot_sp_;
    /// batch-logit-bias (set_slot_logit_bias): per slot, the dense host bias (empty: none), its generation (bumped at
    /// every set) and, on CUDA, the device copy and the generation it holds (sample_rows uploads when they differ)
    std::vector<std::vector<float>> slot_bias_;
    std::vector<uint32_t> slot_bias_gen_, slot_bias_dev_gen_;
    std::vector<float*> slot_bias_dev_;
    std::unique_ptr<std::atomic<uint64_t>[]> slot_bias_rows_;   ///< slot_bias_rows (one per slot, init_slots)
    size_t slot_bias_rows_n_ = 0;
    bool sample_rows(int S, std::string& err);   ///< the sampled slots' rows of the last batch window
    int32_t* h_commitb_ = nullptr; int32_t* m_commitb_ = nullptr;   // per slot [1, 0, pos, -1 ..], stride 2 + max_t
    int32_t* commitb_ = nullptr;
    float* tail_snap_b_ = nullptr;         ///< per (slot, QSA layer) indexer tail snapshot
    void* arena_b_ = nullptr;
    int64_t last_pos_b_[8] = {};
    bool capture_batch(const int* rows, int S, int hbase, std::string& err);
    /// Free the graph pair of the least recently used batch layout other than `keep` (`evicted`: there was one).
    bool evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err);
    /// cudaGraphInstantiate; out of VRAM, batch layouts other than `key` are evicted (LRU) until it fits, and then (a
    /// single-request window, `keep_t` > 0) the graphs of the other window sizes, largest first (#3702): a window size
    /// whose graph does not fit used to end the engine ("verify: instantiate: out of memory"); a freed size is captured
    /// again when it is next used.
    bool instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key, const char* what,
                              std::string& err, int keep_t = -1);
    /// Free the graph of the largest window size other than `keep_t` (and the prelaunched one); `evicted`: there was one.
    bool evict_window_graph(int keep_t, bool& evicted, std::string& err);
    uint64_t graph_room_ = 0;
    bool no_window_eviction_ = false;   ///< capture_all wants every size at once: it must not free one to capture another
    void collect_profile();   ///< SAGUARO_VERIFY_PROFILE: add the last window's stamps to prof_sum_
    void accumulate_profile(const unsigned long long* stamps);
    void accumulate_profile_inner(const unsigned long long* stamps);   ///< one window's stamps (host copy) into prof_sum_
    // pipelined windows (pl_launch ...)
    cudaStream_t ext_stream_ = nullptr;   ///< set_stream: the stage's shared stream (not destroyed here)
    bool always_publish_ = false;
    bool adapt_gate_wait(int32_t layer, std::string& err);
    AdaptGate* adapt_gate_ = nullptr;     ///< 0.1.43: SAGUARO_ADAPT_OVERLAP's gate (null: off)
    void pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]);
    cudaEvent_t ev_done_ = nullptr, ev_commit_ = nullptr;
    unsigned long long* prof_pin_ = nullptr;   ///< pinned host copy of the stamps (pipelined windows)
    bool fl_active_ = false, fl_prof_ = false, fl_ple_ = false, commit_live_ = false, pl_prestaged_ = false;
    int fl_T_ = 0;
    int64_t fl_k_ = 0, fl_total_ = 0;
    double fl_since_ms_ = 0, fl_flush_ms_ = 0, fl_launch_ms_ = 0;
    int32_t pl_prev_[2] = {-1, -1};
    std::vector<uint32_t> pl_ple_rows_;   ///< the window's PLE rows (T x PLE_N_HEADS), gathered when layer 0 is served
    // SAGUARO_PIPED_MTP: windows launched with their commit deferred, by hbase; the arena rows of at most one of them
    // are live (arena_holds_), the others are copied to dsave_ before another window overwrites them
    struct DeferredWin {
        std::vector<int> key;
        int rows[8] = {};
        int S = 0;
        int32_t tok[8] = {};
        int64_t pos[8] = {};
        int save = -1;   ///< its dsave_ buffer once saved
    };
    std::map<int, DeferredWin> dwin_;
    bool spec_pipe_ = false;
    float* spec_gdn_ = nullptr;
    float* spec_tail_ = nullptr;
    float* spec_hist_ = nullptr;
    int32_t spec_ple_[2] = {-1, -1};
    std::vector<int32_t> spec_thw_;   ///< the rows' block positions in h_commitb_: the window ahead stages its own there
    bool spec_spans(int slot, float*& gdn, size_t& gdn_bytes, float*& tail, size_t& tail_bytes);
    bool spec_wait_commits(std::string& err);
    int arena_holds_ = -1;
    std::vector<float*> dsave_;
    std::vector<bool> dsave_used_;
    std::map<int, cudaEvent_t> dcommit_ev_;   ///< by hbase: after its last deferred commit (live while in the map's set)
    std::map<int, bool> dcommit_live_;
    // ckpt-commit-event: the deferred commit's completion rides a stream no capture ever claims.  commit_deferred
    // records watch_ev_ on cs_ behind the commit graph (outside any capture - every capture of cs_ is a begin/end
    // pair on the serving thread, closed before it runs), watch_ waits it stream-ordered, and the dcommit event is
    // recorded on watch_: an admission thread's cudaEventSynchronize of it (ConvStreams::run) then never meets a
    // window capture open on cs_ (the 1.3.7 RX 9070 XT crash).  Lazily created; a watch path that cannot be made
    // waits the commit out on the host instead (no record on cs_, the event not live).
    cudaStream_t watch_ = nullptr;
    cudaEvent_t watch_ev_ = nullptr;
    size_t deferred_floats() const;
    bool deferred_copy(float* save, int S, bool to_save, std::string& err);
    bool deferred_save_live(std::string& err);
    bool pinned_layout(const std::vector<int>& key) const {
        for (const auto& kv : dwin_) if (kv.second.key == key) return true;
        return false;
    }
    bool capture_commit_batch(const int* rows, int S, int hbase, std::string& err);
    bool stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos, std::string& err);
    /// P124w: one line naming a batch window: the stage's device and layer range, each slot's rows' cell range and the
    /// cells its session has backed (`slot_cells`; SAGUARO_ELASTIC_SLOTS gives chunks back). Failure paths only.
    std::string bwindow_note(int S, const int* rows, const int64_t* pos) const;
    /// ... printed when a batch window's launch failed or a layer of it stopped ringing (the illegal-access lines).
    void note_never_rang(int64_t layer, cudaError_t q) const;
    strata::kernels::SamplerParams sampling_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();   ///< greedy by default; per-request via set_sampling
    const int32_t* hist_d_ = nullptr;   ///< penalty-history row (set_history); null = no penalties apply
    const int32_t* spec_q_ = nullptr;   ///< set_spec_q: the drafter's q rows for the next window (host)
    int spec_nq_ = 0;
    int32_t* d_spec_ = nullptr;          ///< device: kVerifyWideMaxT draft ids, then kVerifyWideMaxT q rows
    int hist_len_ = 0;
    bool head_sampling_ = true;          ///< set_head_sampling
#if defined(SAGUARO_GPU_METAL)
    void* metal_ = nullptr;              ///< the Metal decode window (metal/src/engine/window.cpp): init/run/commit go there
    /// The Metal window picks greedily on the GPU; a sampled, penalised or biased request's rows are picked again
    /// here on the host from the window's head logits (include/saguaro_qfn/kernels/host_sampler.hpp: sample_tokens'
    /// semantics) - solo: run(), batch: batch_launch_rows()
    bool metal_sample(int T, int64_t pos0, int32_t* out, std::string& err);
    bool metal_sample_rows(int S, const int* rows, const int32_t* tokens, const int64_t* pos, std::string& err);
#endif
    std::vector<std::pair<const int32_t*, int64_t>> slot_hist_;   ///< set_slot_history (batch windows' penalties)
    int32_t* b_hist_d_ = nullptr;        ///< device: one batch slot's penalty window row (sample_rows)
    std::vector<float> logit_bias_host_;
    float* logit_bias_device_ = nullptr;
    int device_ = -1;                    ///< the device `init` ran on: run/commit switch to it (layer split)
    unsigned long long* rr_stats_ = nullptr;   ///< SAGUARO_ROUTE_RESIDENT's counters on device_ (#1578); null: none
    std::atomic<bool> released_{false};  ///< #267: a release poisoned this verifier (watchdog, or a release whose
                                         /// stream never drained): no more windows.  A self-timeout that DRAINED
                                         /// re-arms instead (P124x) - the request ends, the engine keeps serving.
    bool all_resident_ = false;           ///< 100% of experts in [lb_, le_) resident in VRAM: zero-doorbell graph
    /// #871: the zero-doorbell graph plans from the device residency table alone, so it is only right while every
    /// expert of the stage is in VRAM.  A prompt loan, a VRAM shrink or an adaptive swap marks some -1 for a while:
    /// every window then runs the doorbell graph (exec_nr_ / the batch key's top bit), the same as a stage that never
    /// was all-resident.  refresh_ar() looks at the host table before each window.
    bool ar_off_ = false;
    bool ar_on() const { return window_zero_doorbell(all_resident_, ar_off_); }   // #9342: the verdict window_graph.hpp describes
    void refresh_ar();
    uint32_t* h_plan_err_ = nullptr; uint32_t* m_plan_err_ = nullptr;   // set by resident_plan on a -1 (all-resident graph)
    const int32_t* h_res_ = nullptr;      ///< the host residency table (VerifyHits::h_res)
    bool device_plan_ = false;            ///< E-6: resident-only layers planned on the device (SAGUARO_VERIFY_DEVICE_PLAN)
    uint32_t* skip_ = nullptr;            ///< E-6: per group, the ring whose plan the device built (0: the host's)
    unsigned* rp40_ = nullptr;             ///< SAGUARO_ROUTER_P40: the fused MoE entry's block counters (one per row group)
    unsigned* qcnt_ = nullptr;             ///< S26 SAGUARO_QFUSE: the HC read's q8_1 group counters (n_embd / 32)
    unsigned long long* slot_off_d_ = nullptr;   ///< E-6: the slot offsets on the device
    int64_t lb_ = 0, le_ = -1;           ///< set_stage: the layers this verifier runs (-1: to the last)
    int handoff_rows_ = 0;               ///< set_handoff_rows (0: kVerifyMaxT)
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    uint32_t* hflag_in_h_ = nullptr;     ///< set_handoff_flags: the incoming hand-off's ready word (host / device)
    uint32_t* hflag_in_d_ = nullptr;
    uint32_t* hflag_out_h_ = nullptr;    ///< ... and the outgoing one's
    uint32_t* hflag_out_d_ = nullptr;
    uint32_t* hcount_d_ = nullptr;       ///< handoff_publish's block counter (device memory)
    uint32_t* herr_h_ = nullptr;         ///< the bounded hand-off wait gave up (mapped; the reading stage's)
    uint32_t* herr_d_ = nullptr;
    uint32_t* hdrop_h_ = nullptr;        ///< SAGUARO_TEST_HANDOFF_DROP: the writing stage withholds its flag (mapped)
    uint32_t* hdrop_d_ = nullptr;
    bool handoff_failed(std::string& err) const;   ///< the bounded hand-off wait timed out in the last window
    int prelaunched_ = 0;                ///< prelaunch ran for a window of this size: run skips staging + launch
    /// The overlapped split: stage this window's inputs and launch its graph now (the graph waits on the hand-off
    /// flag); `run` then only serves the host side.  Called on a helper thread while the previous stage runs.
    bool prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    bool chain_overlap() const;          ///< this stage hands off through a flag to a next stage that waits on it
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }   ///< holds layer 1, where the PLE block runs
    void stage_inputs(int T, const int32_t* tokens, int64_t pos0);
    bool staged_ = false;
    bool copy_used_ = false;
    bool capture_commit(std::string& err);
    bool record_window(int T, cudaStream_t cs, std::string& err);
    // #649: SAGUARO_VERIFY_TRACE=1 - a host event ring (trace_ev) and GPU breadcrumbs: the profiler's stamp points,
    // per layer and token group, written to mapped memory (null when the trace is off)
    void trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const;
    unsigned long long* trace_h_ = nullptr;
    unsigned long long* trace_m_ = nullptr;
    size_t trace_n_ = 0;
    static constexpr int kProfPer = 33;              // stamps per layer (32 left the hc-read second
                                      // half's up-stamp at slot 32 = the next layer's slot 0: D8)
    bool prof_on_ = false;
    unsigned long long* prof_ = nullptr;              // device: n_layers * kProfPer + 4 stamps
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};   // [GDN / QSA layers][stage]
    int64_t prof_windows_ = 0;
    double prof_t_sum_[9][2][kProfPer] = {};   // the same per window size T (1..8), for profile_by_t_report
    int64_t prof_t_win_[9] = {};
    bool rs_on_ = false;                      // SAGUARO_ROUTE_STATS
    unsigned long long* rs_dev_ = nullptr;    // [9 T][n_layers][8 rows]: experts of row r that no earlier row of the window routed to
    int64_t rs_win_[9] = {};

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0;
    int64_t cb_ = 0;                       ///< a slot's batch commit record (init_slots)
    float* ple_key_ = nullptr;   ///< SAGUARO_PLE_BATCH: the window rows' PLE key / value projections
    float* ple_val_ = nullptr;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[8] = {};
    int64_t n_vocab_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaStream_t sh_cs_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    // SAGUARO_DF_BRANCH: a layer's mixer work that reads only the layer's input, captured as parallel graph branches
    // on these side streams (record_window); the same kernels on the same inputs, only their order is freer
    bool df_branch_ = false;
    cudaStream_t df_side_[2] = {};
    cudaEvent_t df_fork_ = nullptr;
    cudaEvent_t df_join_[2] = {};
    // [level]: the graphs bake the session's RoPE level (the indexer's position base, SAGUARO_YARN_ELASTIC): a set per level
    // burst-b1: the second index is the window size 0..kVerifyGraphSlots-1 (kVerifyMaxT with the switch off,
    // kVerifyWideMaxT with SAGUARO_BURST_WIDE on)
    cudaGraphExec_t exec_[2][strata::kernels::kVerifyGraphSlots] = {};
    cudaGraphExec_t exec_nr_[2][strata::kernels::kVerifyGraphSlots] = {};   // #871: the doorbell variant of a stage that is all-resident otherwise
    bool launched_[2][strata::kernels::kVerifyGraphSlots] = {}, launched_nr_[2][strata::kernels::kVerifyGraphSlots] = {};   ///< this graph has been launched once (early_ple_flag: a cold first launch raises the PLE flag first)
    int lv() const;   ///< the level of the session the solo graphs run on (0 plain, 1 YaRN)
    // fork 34a35db (SAGUARO_SIDE_MIXER=1): the GDN gates and the QSA indexer on a branch of the window's graph beside the
    // mixer's projections, joined before the recurrence / the attention
    cudaStream_t side_ = nullptr;
    cudaEvent_t mfork_ = nullptr, mjoin_ = nullptr;
    // fork b063c13 (SAGUARO_SIDE_MIXER=2): a second branch for the GDN gate projection and the QSA queries' chain
    cudaStream_t side2_ = nullptr;
    cudaEvent_t pfork_ = nullptr, pjoin_ = nullptr;
    cudaGraphExec_t commit_exec_[2] = {};   // [level]
    // Per-request loop_passes == 1 stock single-pass bypass: a second graph bank (lazily captured on the first
    // bypassed request) that select_loop_bypass swaps with the looped bank in exec_ / exec_nr_ / commit_exec_
    struct LoopGraphs {
        cudaGraphExec_t exec[2][strata::kernels::kVerifyGraphSlots] = {};
        cudaGraphExec_t exec_nr[2][strata::kernels::kVerifyGraphSlots] = {};
        bool launched[2][strata::kernels::kVerifyGraphSlots] = {};
        bool launched_nr[2][strata::kernels::kVerifyGraphSlots] = {};
    };
    LoopGraphs bypass_graphs_;
    cudaGraphExec_t bypass_commit_exec_[2] = {};
    bool bypass_loaded_ = false;
    void select_loop_bypass(bool bypass);
    // Per-request LoopCD-Hidden state (the omega read inside the captured graphs comes from the mapped
    // h_cd_omega_ / m_cd_omega_ staging, refilled by stage_inputs from these)
    bool loop_req_set_ = false;
    float loop_cd_omega_ = 0.0f;
    bool loop_cd_thinking_ = false;
    bool loop_cd_in_thinking_ = false;
    float* h_cd_omega_ = nullptr;
    float* m_cd_omega_ = nullptr;

    // ---- P125z2 (the host K/V race): the elastic pools' epoch the captured graphs are stamped at ----
    // Every window/commit/batch graph bakes the streamed states' host-copy bases; when qsa_host_grow /
    // qsa_host_trim moves one, the pool bumps its epoch and these entries fail host_epoch_stale(): the
    // graphs are freed and captured again at the current bases rather than replayed onto a dead mapping
    // (host_gate.hpp). Launches that can write host rows cross the pools' reader gates for the enqueue.
    uint64_t host_epoch_ = 0;
    /// Review #11 nit 9: host_epoch_now's fold target - a reused buffer (clear per call, capacity survives),
    /// so the stale checks repeated across a window cost no malloc; OFF (no elastic state) it never grows.
    /// Review #12 nit 5: ONE thread at a time per Verifier. The chained helper (run() -> next_->prelaunch) uses
    /// next_'s buffer while the owner thread uses its own and touches next_'s epoch path only before the spawn
    /// and after the join; a new caller of next_ between those two points needs its own buffer.
    mutable std::vector<const QsaState*> host_sts_;
    uint64_t host_epoch_now() const;      ///< the fold over this Verifier's solo and slot states' pool epochs
    void host_epoch_stamp() { host_epoch_ = host_epoch_now(); }   ///< a capture takes its host bases now
    // The comparison IS the header's host_graph_stale (review #11 nit 8: production used to hand-roll the
    // `!=` here, so the mechanism host_gate.hpp described was not the one that ran).
    bool host_epoch_stale() const { return host_graph_stale(host_epoch_, host_epoch_now()); }   // (0: dropped, never stale)
    void drop_host_graphs();              ///< sync the stream, free every captured graph, re-stamp
    /// Review #12 F1: how often a gated launch re-captures (outside the gates) when a give-back lands between
    /// its capture and its gate entry - a race that needs a fresh give-back per try, never a routine bump.
    static constexpr int kHostRecaptureTries = 3;
    // P125z2 nit: the set sizes itself from the states the launch actually touches (a fixed array that silently
    // dropped states past its cap left a rows x states window epoch-checked but NOT gated on the dropped states -
    // the very silent mistake host_gate.hpp warns about). The vector never drops; enter()/leave() gate every
    // state. Guard is RAII so an emplace/string throw between the pair cannot leak a reader count.
    struct HostGateSet {
        std::vector<const QsaState*> sts;
        void add(const QsaState* st) { if (st != nullptr && st->host_gate != nullptr) sts.push_back(st); }
        void enter() const { for (const QsaState* s : sts) strata::core::host_gate_enter(*s->host_gate); }
        void leave() const { for (const QsaState* s : sts) strata::core::host_gate_leave(*s->host_gate); }
        // P125z2 FIX-FIRST 3: enter() runs first, so the caller reads the epoch and launches INSIDE the hold -
        // no give-back can slip between the stale check and the launch. RAII so a throw between enter and leave
        // cannot leak a reader count.
        struct Guard {
            const HostGateSet* set;
            explicit Guard(const HostGateSet& s) : set(&s) { set->enter(); }
            ~Guard() { set->leave(); }
            Guard(const Guard&) = delete;
            Guard& operator=(const Guard&) = delete;
        };
    };
    HostGateSet host_gates_solo() const;
    template <class Launch>   // (defined in verify.cpp, its only user; a template: no allocation per launch)
    bool solo_gated_launch(int T, Launch&& launch, const char* what, std::string& err);
    HostGateSet host_gates_rows(const int* rows, int S) const;

    /// Part 2: the backed extent of every state one window writes must cover the window's rows; grow first
    /// (qsa_host_grow re-checks its own target cheaply), and false means a copy still is not covered - the
    /// event is in the ring and the window is refused rather than faulting the context past the registration.
    bool host_grow_solo(int64_t end_cell, std::string& err);
    bool host_grow_rows(const int* rows, int S, const int64_t* pos, std::string& err);

    // mapped staging (host pointer, device alias)
    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;     // T
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;    // T * kStepCount
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;     // T * n_head
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr; // [n_keep, n_keep-1, pos_0 .. pos_{T-1}]
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;       // T * n_embd
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;     // T argmax ids
    // SAGUARO_TAP_FILE (off by default; nothing is allocated or captured without it): the DFlash2 experiment's hook.
    // After each layer in SAGUARO_TAP_LAYERS (default 5,15,25,35,45) the window copies the layer's completed output
    // (the residual with its pending FFN write applied, the mean of the hc streams) per row; run() appends
    // (pos, token, taps) records to the file.
    bool tap_on_ = false;
    std::vector<int> tap_req_;                    ///< set_taps
    std::vector<int> tap_layers_;                 ///< the tapped layer ids (zero-based, completed outputs)
    std::vector<int> tap_slot_;                   ///< layer -> slot in tap_layers_, or -1
    bool tap_mix_ = false;                        ///< set_taps_mix: tap_mslot_[l] = the slot of layer l's attention mix (l = L + 1)
    std::vector<int> tap_mslot_;
    int tap_final_ = -1;                          ///< set_taps_mix: the final mixer's slot
    float* tap_dev_ = nullptr;                    ///< [max_t][n_taps][n_embd]
    int64_t tap_stride_ = 0;                      ///< tap_dev_'s row stride: n_taps x n_embd (whole) or owned x n_embd (a split stage)
    float* tap_scratch_ = nullptr;                ///< one row's streams, [hc][n_embd]
    float* h_tap_ = nullptr;     float* m_tap_ = nullptr;       ///< the mapped copy of tap_dev_
    // PLAN-bl36 (the layer split's taps): a split stage's verifier captures the taps its layers produce into its
    // own tap_dev_ ([max_t][owned][n_embd], tap_slot_ / tap_mslot_ / tap_final_ at the owned slots) and copies
    // them into the gatherer's staging (tap_gather_, on tap_gather_dev_) with every window, peer to peer where
    // this GPU can reach that card (the hand-off's rule; without it the engine refuses DMTP on the split at
    // setup).  The gatherer (the drafter's stage) keeps the full set; the drafter reads tap_dev() before dm.draft,
    // after the chain's own hand-offs have ordered the copies.  Set before init (set_taps_gather).
    const float* tap_gather_ = nullptr;
    int tap_gather_dev_ = -1;
    int tap_chain_idx_ = -1;                      ///< this stage's place in the chain (0 = the first stage)
    bool tap_gather_self_ = false;                ///< set_taps_gather_self: the gatherer's own rows go into the gather staging too
    int64_t tap_gather_stride_ = 0;               ///< tap_gather_'s row stride: n_taps x n_embd (the gatherer's layout)
    bool tap_p2p_ = true;
    std::vector<int> tap_owned_;                  ///< the taps this stage captures (global slots, owned order)
    std::FILE* tap_file_ = nullptr;
    void tap_write(int T, const int32_t* tokens, int64_t pos0);
    uint32_t* h_nf_ = nullptr;   uint32_t* m_nf_ = nullptr;     // #879: kVerifyWideMaxT * kNonfiniteBlocks flags (burst-b1: the wide window's rows)
    int nf_row_ = -1;                     ///< nonfinite_row()
    int64_t nf_pos_ = -1;                 ///< nonfinite_pos()
    uint32_t nf_mask_ = 0;                ///< nonfinite_in(): bit t = row t
    void note_nonfinite(int T, const int64_t* pos_b);   ///< the window's flags (+ SAGUARO_NAN_INJECT) -> nf_row_
    float* h_x_ = nullptr;       float* m_x_ = nullptr;         // doorbell payload: T * n_embd
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;     // T * k
    float* h_w_ = nullptr;       float* m_w_ = nullptr;         // T * k
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;  // the GPU plan is in place
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;  // the PCIe share's DMA copies have landed
    // set_pcie_balance: per step (layer x group, stride 2 groups) the GPU's clock as the plan arrives, as the PCIe
    // part starts and as it waits for the CPU rows (4 words a step); the pool's ms, its experts, the PCIe ones, and
    // whether the step had a plan
    unsigned long long* h_bal_ = nullptr; unsigned long long* m_bal_ = nullptr;
    std::vector<double> bal_p_;
    std::vector<int32_t> bal_nc_, bal_np_;
    std::vector<char> bal_ok_;
    PcieModel* bal_ = nullptr;
    bool bal_paused_ = false;
    void pcie_balance_window(int64_t steps, int G);
    cudaEvent_t commit_done_ = nullptr;   // recorded after an async commit (set_commit_async); see wait_commit
    bool commit_pending_ = false;
    cudaStream_t copy_ = nullptr;                                 // the copy engine's stream (DMA of missed experts)
    struct FlagSet { uint32_t* flag; uint32_t value; };
    FlagSet flag_sets_[2 * 160 * 2] = {};                         // host-function arguments, one per (step, group)
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;     // counts | start | dst | tok | ptr (as int32 pairs)
    int64_t plan_i32_ = 0;                                        // int32 words in the plan block
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;   // opt-in (--spec-split): exact but slower, see the overlap study
    std::function<bool(cudaStream_t, std::string&)> pre_launch_;   // set_pre_launch
    int groups_[9] = {};
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;     // T * k * n_embd

    // device
    void* arena_ = nullptr;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *R_anchor_ = nullptr, *R_mprev_ = nullptr, *R_m0_ = nullptr;   // Looped adapter residual checkpoints
    float *ab_alpha_ = nullptr, *ab_beta_ = nullptr;                     // Looped adapter GDN a/b LoRA scratch
    float *cd_omega_ = nullptr;                                          // Looped adapter per-token LoopCD omega [T]
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;                                   // T columns of q8_1
    uint8_t* xil_ = nullptr;                                  // fork F4: the interleaved copy of xq_'s 2-4 columns
    uint8_t* sh_xq_ = nullptr;                                // T columns of q8_1 for shared expert branch
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;                              // per QSA layer
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;                                     // device copy of the plan block
    uint8_t* staging_ = nullptr;                                  // VRAM slots for the PCIe share of the misses
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kPcieGroupRows = 4;                  // the PCIe call's groups side by side (of <= 16)
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;   // plan v0.3 P6: q8_1 activations for a native pack's grouped experts
    float* nat_xr_ = nullptr;     // APR: the Hadamard-rotated expert input (the shared expert and the CPU keep xm); nullptr
                                  // unless some layer's gate/up is folded
    const float* had_sx_ = nullptr;   // APR: device sign vectors for x (n_embd) and h (n_ff); nullptr = identity
    const float* had_sh_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    uint16_t* sh_bf16_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;   ///< argmax_rows' partials and counters
    int32_t* one_ = nullptr;           ///< device {1}: the n_keep of a one-token window, which commits itself
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* splitk_ = nullptr;   ///< qe7: SAGUARO_ROUTER_SPLITK / SAGUARO_GDNAB_SPLITK's partial sums (kernels/splitk.hpp); nullptr while both are off
    float* hist_snap_ = nullptr;                              // T * NG_HIST * NG_HC_DIM
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
};

}  // namespace strata::core
