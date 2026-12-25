// include/saguaro_qfn/prefill/prefill.hpp - plan v0.3 P5: batched prompt processing.
//
// The prompt's positions [pos0, pos0 + n) are processed in chunks of `chunk` tokens through all 48 layers, leaving
// the session state (GDN recurrence and conv state, QSA KV pools and indexer, PLE history) where the token path
// would have left it; the decode loop then continues with the next token.  Per layer: the projections are
// tensor-core GEMMs (quantized weights dequantized to FP16 on the fly, BF16 weights as they are), the recurrences
// walk the chunk inside one kernel, and the routed experts are grouped by expert: resident ones are read from the
// VRAM tier, the others streamed from the host arena through a pinned ring on a copy stream.
//
// Requires the native weights (`--native`): every quantized projection must carry its GGUF blocks.
#pragma once

#include "saguaro_qfn/core/expert_cache.hpp"
#include "saguaro_qfn/core/expert_source.hpp"
#include "saguaro_qfn/core/layer.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/core/weights.hpp"
#include "saguaro_qfn/prefill/loan_room.hpp"

#include <deque>
#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace strata::core { class PeerExperts; }
namespace strata::kernels::cpu { class ExpertPool; }

namespace strata::prefill {

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;     ///< host time staging non-resident experts
    int64_t experts_streamed = 0;   ///< expert blobs copied host -> device
    int64_t experts_dma = 0;        ///< ...of which straight from the pinned arena (no CPU copy)
    int64_t experts_resident = 0;   ///< expert-layer groups served from the VRAM tier
    int64_t experts_direct = 0;     ///< ...of which MMQ read in their cache slots, not gathered (SAGUARO_MMQ_DIRECT=1)
    int64_t swiglu_fused = 0;       ///< SAGUARO_MMQ_SWIGLU_Q8=1: expert groups whose down input was quantized in the fused pass
    int64_t swiglu_h = 0;           ///< ...and groups that fell back to writing H (switch on, fused pass not applicable)
    int64_t experts_cpu = 0;        ///< ...computed on the CPU pool instead of streamed (SAGUARO_PREFILL_CPU_SHARE)
    double cpu_share = 0;           ///< ...the share of the streamed ones it took last (measured by default)
    int64_t help_chunks = 0;        ///< SAGUARO_PREFILL_HELP_MULTI: read chunks - a pipelined read's or a batched /
                                    ///< queued one's - the idle stage's GPU streamed + computed a share of (0 when the
                                    ///< feature is off: byte-identical read)
    int64_t help_tokens = 0;        ///< ...their tokens (the help's evidence line: it ran, and on how much of the read)
    double ms_ple = 0;
};

}  // namespace strata::prefill
namespace strata::core { class MtpDrafter; }
namespace strata::prefill {

/// SAGUARO_PREFILL_MULTI: one prompt read into its own sessions, queued on a layer split's first stage (Prefill::enqueue).
/// Its chunks follow the ones queued before it through every stage, so stage 0 reads this prompt while the later
/// stages finish the one before. The callbacks are this prompt's (the Prefill's own members are not called).
struct PromptJob {
    std::vector<int64_t> tokens;
    int64_t pos0 = 0;
    /// The session each stage reads into, first stage first; null or missing: that stage's `init` session.
    /// ple_prev of the first stage's session must be the two tokens before pos0 (advanced like run's).
    std::vector<core::SessionState*> sessions;
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;   ///< the last stage
    std::vector<std::function<bool(int64_t done, std::string& err)>> on_stage_chunk;            ///< per stage (optional)
    /// U5 read heartbeat (output only): host point between the layer passes of a chunk: `pass`/`passes` the
    /// pass's index and this stage's layer count, `staged` whether the pass copied this read's K/V prefix from
    /// RAM into VRAM, `lb` the stage's first layer (a queued job's callback runs on every stage's thread: it tells
    /// the cards apart), `pos0` the chunk's (this segment's) first token position, `chunk` the tokens of that
    /// chunk (this segment's piece of it: the server shares the chunk in flight with it, P124v2).
    /// Changes nothing that is read.
    std::function<void(int64_t pass, int64_t passes, bool staged, int64_t lb, int64_t pos0, int64_t chunk)> on_layer_pass;
    std::function<bool()> should_stop;
    const float* const* embd_rows = nullptr;
    /// Once: from the last stage's thread when it has read the last chunk, or from the stage that failed.
    std::function<void(bool ok, const std::string& err)> on_done;

    /// SAGUARO_BATCH_READS: a batched chunk carries pieces of several queued prompts (each of its own sessions); this
    /// job's tokens are theirs in order, and `segs` says whose.  Only the queue's worker builds one.
    struct Seg {
        std::shared_ptr<PromptJob> job;
        int64_t off = 0, n = 0;   ///< tokens [off, off + n) of job->tokens
        bool last = false;        ///< the job's last tokens: it finishes with this chunk
    };
    std::vector<Seg> segs;
    int64_t taken = 0;   ///< tokens the worker gave stage 0 so far (a prompt a batch sliced stays queued for the rest)
    bool whole = false;  ///< read in one chunk (at most the buffers' tokens), as a batch reads its segments
    bool urgent = false; ///< SAGUARO_BATCH_READS_FAST: a short read's piece (the whole read fits FAST): the next chunk takes it

    /// where the KV staging's host->device copies went (the read's breakdown line): time on the stream's staging
    /// regions, bytes staged, layer passes.  Output only: the copies themselves are unchanged.
    double kv_ms = 0.0;
    uint64_t kv_bytes = 0;
    int64_t kv_passes = 0;

    bool failed() const { return failed_.load(); }
    bool done() const { return done_.load(); }
    void finish(bool ok, const std::string& err) {
        if (!ok) failed_.store(true);
        if (done_.exchange(true)) return;
        if (on_done) on_done(ok, err);
    }
private:
    std::atomic<bool> failed_{false}, done_{false};
};

/// HIP: one tiny BF16 and one tiny FP16 product on a private handle, so the first prompt does not pay hipBLAS's one-time
/// library loads (about 2.5 s on an R9700); once per device, later calls wait for the first and return.  Safe to call from a
/// thread before the expert arena loads.  SAGUARO_PREFILL_WARM=0 makes it a no-op.  Nothing on CUDA / SYCL.
void warm_gemm_libraries(int device);


class Prefill {
public:
    /// E-9: the draft layer's K/V for prompt cells [cell0, cell0 + n) from their final residual rows `R_rows`
    /// (device) and `next_tokens` (host: the token at cell+1), in batches through this path's GEMMs and its idle
    /// scratch - call it from on_chunk.  false with `err` empty: not applicable here (a ring or hybrid K/V, another
    /// device, too little scratch; SAGUARO_MTP_BATCH=0), the caller runs the drafter's own pass.  Not bit-identical to
    /// that pass (FP16 GEMMs instead of Q8_1 activations): the drafts may differ, never the target's tokens' logits.
    /// `why` (optional): on a decline (false, `err` empty) the reason, a static string.
    bool draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                  std::string& err, const char** why = nullptr);
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    /// Frees every buffer, stream and event `init` made (as the destructor does) and starts over empty, so `init` can
    /// run again - with a smaller chunk when the first one did not fit.  The stage range (`set_stage`) and the
    /// callbacks stay.  The device `init` ran on must be current.
    void reset();

    /// `host_res`: the static residency table (n_layers x n_expert, slot or -1) or null; `cache` its slots.
    /// `borrow`/`borrow_bytes`: device memory to carve every buffer from (the top slots of the expert cache,
    /// lent for the prompt and refilled after it); null = allocate normally.
    bool init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
              void* stream, std::string& err, void* borrow = nullptr, uint64_t borrow_bytes = 0,
              bool borrow_spill = false);

    /// With borrowed buffers: lay them out again for chunks of `chunk` tokens (at most `init`'s) in `borrow` - a
    /// request lends only the slots its prompt needs.  The stream must be idle (between prompts).
    /// `stage_cells` (KV streaming): the K/V staging covers this many cells (stage_cells_for), 0 = the whole context.
    /// `keep` (read-prefix keep, kv_prefix_keep.hpp): -1 = SAGUARO_KV_PREFIX_KEEP, 0 = one shared staging pool
    /// (stage the whole prefix per layer and chunk), 1 = lay out a staging region per QSA layer of this stage -
    /// when the region fits `borrow` (it never inflates the loan: 1 says the loan was priced for it).
    bool relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err, int64_t stage_cells = 0,
                  int keep = -1);
    int64_t chunk() const;
    /// The cells the K/V staging holds as laid out now (0: no staging - the K/V is resident). With the keep on
    /// this is one QSA layer's region (every region covers the same cells).
    int64_t stage_cells() const;
    /// The keep's watermark records are stale once the loan they live in was refilled with experts (or its
    /// memory handed to anyone): the next read stages every layer again.
    void kv_keep_invalidate();
    /// SAGUARO_KV_PREFIX_KEEP (default on): the reads keep each QSA layer's staged prefix on the card while the
    /// staging loan holds, and copy only what is new. The layout only pays when the loan holds a region per
    /// QSA layer (`bytes_needed` says so for `stage_cells` > 0); where it does not fit, the keep turns itself off.
    static bool kv_keep_wanted();
    /// The staging cells a loan for reads reaching `reach` cells lays out: 262144 (or the whole context, if less) up
    /// to there, past it the reach rounded up to 131072; 0 (the whole context) for reach <= 0 or SAGUARO_KV_STAGE_REACH=0.
    static int64_t stage_cells_for(const core::SessionState& ss, int64_t reach);
    /// P124e (round 8, manager card): the same on an ELASTIC conversation - a loan never lays staging out past the
    /// cells the session is BACKED for (host copy, device state, RoPE rows) plus the one step the read backs ahead
    /// with (core::stage_cells_elastic).  `backed` < 0: nothing elastic - the plain sizing.
    static int64_t stage_cells_elastic(const core::SessionState& ss, int64_t reach, int64_t backed);
    /// P124e (round 8): on, a segment of a run reaching past the cells the segment's own session is backed for is
    /// REFUSED like one reaching past the staging (a read must never index an unmapped page of the host copy, the
    /// follow state or the RoPE table - that is not a refusal, it is a fault).  Off by default.
    void set_backed_limit(bool on);

    /// The share of the streamed experts' bytes DMA-able straight from pinned RAM (1 = all).  Sizes the streamed
    /// ring (a big one only pays when the copy engine, not the host copies, is the limit); set before bytes_needed.
    static void set_pinned_share(double share);
    static double pinned_share();
    /// The chunk size from which a chunk streams every expert the GPU does not hold, routed or not; a smaller one
    /// stages only the experts it routes to.  1024, or SAGUARO_PREFILL_STREAM_MIN, or the CPU share's limit once that
    /// is armed (3072 when SAGUARO_PREFILL_CPU_SHARE is set).
    static int64_t stream_all_min_tokens();
    /// --prefill-pipe (opt-in): the chunk a layer split's first stage reads an `n`-token prompt in, for `stages`
    /// stages, chunks of at most `cap` (the buffers' size) and a stage-chunk cost of b + a C with b/a = `ratio` tokens
    /// (0: unknown - SAGUARO_PREFILL_EQUAL's rule: the same chunk count as `cap` gives, evened out when its last chunk
    /// has stream_all_min tokens or more): the chunk count with the pipeline's least time, see the definition. `cap`
    /// when that is today's split or not 3% better than it. A function of its arguments only.
    static int64_t pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio);
    /// --prefill-pipe for this run: 0 off (the buffers' chunks), 1 today's chunk count evened out (SAGUARO_PREFILL_EQUAL's
    /// rule), a number > 1 the rig's b/a in tokens (setup's --calibrate measures it). Default: SAGUARO_PREFILL_PIPE, else 0.
    static void set_pipe(double value);
    /// `--prefill-pipe auto[:SEED]` (pipe_auto.hpp): b/a measured from this run's own prompt reads on a layer split;
    /// SEED (default 1) plans until then, or the value load_pipe_auto finds saved.  Supersedes set_pipe.
    static void set_pipe_auto(double seed);
    /// Under auto: the saved value for this `layout` (pack, split, cards) and `state` (what else moves b/a) in `path`
    /// (beside the expert profile; empty: nothing saved or loaded), and where this run's fits are saved.
    static void load_pipe_auto(const std::string& path, const std::string& layout, const std::string& state,
                               const std::string& build);
    /// "auto" / "auto:SEED" -> true and the seed (1 when none); anything else false.
    static bool pipe_auto_parse(const char* value, double& seed);
    /// auto is in force (the flag, or SAGUARO_PREFILL_PIPE=auto without a numeric flag).
    static bool pipe_auto();
    /// The same for the next prompts only (the `pipe=` request key, setup's calibration); < 0 = the run's own value.
    static void set_pipe_request(double value);
    /// The --prefill-pipe value in force (the request's, else the run's).
    static double pipe_setting();
    /// What a --prefill-pipe value plans by: -1 off, 0 today's chunk count evened out, else b/a in whole tokens (two
    /// spellings of one value, e.g. a request key and the flag, compare equal).
    static int64_t pipe_key(double value);
    /// The stages of the prompt path from this one on (1 without a layer split).
    int stage_count() const;
    /// The streams this stage's reads write a session on (what a copy of that session must wait for).
    void session_streams(std::vector<std::pair<int, cudaStream_t>>& out) const;
    /// --prefill-pipe on a layer split's first stage: the chunk an `n`-token segment is read in when it is read whole
    /// (pipeline_chunk over chunk(), the stage count and pipe_setting()), or 0 when the pipe is off here (one stage,
    /// value 0, or a later stage) and the buffers' chunk applies.  The engine plans a segment once, on its whole
    /// length, and reads every part of it with force_chunk, so its chunks do not depend on how it is cut into runs.
    /// `pos0`: the segment's first position (auto takes b/a at the segment's depth; a fixed value ignores it).
    int64_t plan_chunk(int64_t n, int64_t pos0 = 0) const;
    /// The next run on this (first) stage only: chunks of `chunk` tokens (at most chunk()) instead of a plan, from
    /// its first token; `single`: the segment is one chunk (the stage helper may bind); `planned`: the chunks came
    /// from a --prefill-pipe plan (such a read takes no CPU share: its chunks overlap on the stages by design).
    void force_chunk(int64_t chunk, bool single, bool planned);
    /// One log line for a planned segment (the same as a whole read logs when its plan differs from chunk()).
    static void log_plan(int64_t n, int64_t chunk, int stages);
    /// The expert blobs this stage and the later ones copied host -> device so far (PrefillStats::experts_streamed).
    int64_t chain_experts_streamed() const;
    int64_t chain_experts_cpu() const;   ///< the same chain's experts the CPU share took
    /// #340: the streamed ring's slot count for chunks that stream every expert, instead of the pinned-share rule
    /// (0 = that rule). Set before any `bytes_needed`/`init` (both count the ring); SAGUARO_PREFILL_RING still wins.
    static void set_ring_override(int slots);
    /// #583: the auto chunk scan's byte-budget ring, for chunks above `small_max` (0.1.39's auto chunk: a prompt that
    /// fits it keeps 0.1.39's ring).  0 slots = none.  A layer split's set_ring_override and SAGUARO_PREFILL_RING win.
    static void set_ring_budget(int slots, int64_t small_max);

    /// Device bytes `init` needs for a chunk of `chunk` tokens (what a borrowed region must hold).  `src`: init gets an
    /// ExpertSource (carve picks the fused MoE layout only then).  `keep`: -1 = SAGUARO_KV_PREFIX_KEEP, 0/1 force it;
    /// with it on and `stage_cells` > 0 the K/V staging is counted once per QSA layer of the model (what the keep's
    /// regions take; a stage's carve lays out only its own layers' regions, so this can over-count a layer split -
    /// the safe direction).
    static uint64_t bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                 bool src = true, int64_t stage_cells = 0, int keep = -1);

    /// The same without the streamed ring: what the chunk's own buffers cost.  The auto chunk scan sizes the chunk
    /// first and hands the ring what the chunk leaves over, so it needs the chunk priced on its own.
    /// What `init` allocates when the prompt path OWNS its buffers: each cudaMalloc rounded up to a 2 MiB page and the
    /// ring as one allocation (the startup sizing of a cache without a loan).
    static uint64_t bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                       bool src = true);
    static uint64_t bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                         bool src = true);

    /// The streamed ring's byte budget as a slot count for this pack (the measured slot count x Q2_0's blob, over
    /// max_blob, never past ring_cap()):
    /// what the auto chunk scan treats as a full ring.  A slot is one whole blob, so a pack with bigger blobs than
    /// Q2_0's gets fewer of them for the same bytes - 384 on Q2_0, 199 on a 2.54 MiB-blob IQ3_S pack.
    static int64_t ring_max_slots();
    /// 0.1.39's ring for this PC (1024 fused / 384 pinned / 96), within ring_cap().
    static int64_t ring_default_slots();
    /// #583: the ring the auto scan keeps full, given the chunk 0.1.39's rule picked: its byte budget where that rule's
    /// chunk was small (< 6144), else 0.1.39's ring (measured: shrinking it for a bigger chunk lost there).
    static int64_t ring_cap_for(int64_t old_chunk);

    /// What the ring actually resolves to for a chunk of `chunk` tokens, after the override, SAGUARO_PREFILL_RING
    /// and the pinned-share rule - the slot count `init` lays out.  The engine reports it on its INFO line so the
    /// Monitor tab shows the pair the run really got, not what it asked for.
    static int64_t ring_slots_for(int64_t chunk);

    /// 0.1.39b (#583, the default): the ring as a byte budget, the loan's corrected count and the auto chunk scan that
    /// keeps the ring full.  SAGUARO_RING_BYTES=0: 0.1.39's ring, loan and chunk list.
    static bool ring_bytes_enabled();

    /// SAGUARO_MMQ_DIRECT: the guard each sized expert-cache slot keeps after its blob (ExpertCache::set_slot_guard),
    /// so the prompt MMQ can read a resident expert in its slot.  0 unless SAGUARO_MMQ_DIRECT is 1 or 2 on a CUDA
    /// build with the pointer-table MMQ (SAGUARO_MMQ_TAB).
    static size_t slot_guard_bytes();

    /// Positions [pos0, pos0 + n) holding `tokens`; `ss.ple_prev` must be the two tokens before pos0 (oldest
    /// first, -1 for none) and is advanced to the last two of these.
    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);

    const PrefillStats& stats() const { return stats_; }

    /// SAGUARO_PREFILL_MULTI, first stage only: queue a prompt (see PromptJob). Returns at once; a worker thread reads
    /// the queued prompts in order, each without waiting for the later stages to finish the one before. Every stage's
    /// buffers (and a loan they are carved from) serve all queued prompts: keep the loan until drain_jobs.
    /// Not beside `run` (drain_jobs first).
    /// `front`: before the prompts not started yet (a shorter one first; the one being read goes on).
    void enqueue(std::shared_ptr<PromptJob> job, bool front = false);
    /// Several at once, in order (the worker sees them together: SAGUARO_BATCH_READS can read them in one chunk).
    void enqueue(std::vector<std::shared_ptr<PromptJob>> jobs, bool front = false);
    /// The queued prompts stage 0 has not started that `pred` picks, taken out of the queue (their on_done never runs).
    /// One a batched chunk read part of (SAGUARO_BATCH_READS) has started: it stays.
    std::vector<std::shared_ptr<PromptJob>> withdraw(const std::function<bool(const PromptJob&)>& pred);
    /// Waits until every queued prompt has gone through every stage (each one's on_done has run).
    void drain_jobs();
    /// Prompts queued or being read on the first stage.
    size_t jobs_pending() const;
    /// Prompts queued (not being read) whose first stage's session is `s0`.
    size_t jobs_queued_for(const core::SessionState* s0) const;
    /// SAGUARO_BATCH_READS=1: the worker reads up to SAGUARO_BATCH_READS_MAX (4) queued prompts of different sessions
    /// in one chunk; 0 when off.  Each gets an even share of the chunk (what one leaves goes to the others).
    static int batch_reads_max();
    /// The batch of a chunk: tokens per prompt for budget `budget` and what each has left (water-filling, in order).
    static std::vector<int64_t> batch_shares(const std::vector<int64_t>& left, int64_t budget);
    /// The tokens a batched chunk holds: the smallest chunk any stage's buffers hold.
    int64_t batch_budget() const;
    /// Which queued prompts a batched chunk takes (their indices in `q`, in order) and how many tokens each (`got`);
    /// empty when fewer than two can go.  The first queued prompt of each session (a later piece waits for it).
    struct BatchPlan {
        std::vector<size_t> at;
        std::vector<int64_t> got;
        bool fast = false;   ///< a latency chunk: urgent reads whole, the others at most `share` each (may be one prompt)
    };
    /// SAGUARO_BATCH_READS_FAST=<tokens> (512; 0 off): an urgent piece of at most that many tokens goes in the next chunk
    /// whole, ahead of everything not started; each other reader gets SAGUARO_BATCH_READS_FAST_SHARE (128) at most, the
    /// chunk at most SAGUARO_BATCH_READS_FAST_CHUNK tokens (default: just below the stream-all size, 1023).
    /// SAGUARO_BATCH_READS_FAST_SHRINK (512; 0 off): while a short read is admitted but not queued yet
    /// (set_urgent_wait), the chunks are at most that many tokens, a lone reader's piece sliced too.
    struct BatchFast {
        int64_t tokens = 0, share = 128, chunk = 0, shrink = 0;
    };
    void set_urgent_wait(bool on) { urgent_wait_.store(on, std::memory_order_release); }
    /// Each stage before each queued chunk but one with an urgent read (stage 0: the queue's worker; a later stage: its
    /// hand-off thread), with nothing of the prompt path held: may wait (the decode share,
    /// SAGUARO_BATCH_READS_DECODE_WINDOWS), never compute. `chunk_ms`: that stage's last chunk time. Set while idle.
    std::function<void(double chunk_ms)> between_chunks;
    double last_chunk_ms_ = -1.0;   ///< (a later stage: its last queued chunk's time, set on its hand-off thread)
    /// A queued prompt's chunk is on this stage's card now (any thread may read).
    bool reading_job() const { return job_busy_.load(std::memory_order_acquire); }
    std::atomic<bool> job_busy_{false};
    static BatchFast batch_fast();
    static BatchPlan plan_batch(const std::deque<std::shared_ptr<PromptJob>>& q, int max_segs, int64_t budget,
                                const BatchFast& fast, int64_t fast_cap, bool single_ok = false);
    static BatchPlan plan_batch(const std::deque<std::shared_ptr<PromptJob>>& q, int max_segs, int64_t budget);   ///< FAST off
    /// A queued prompt that can share a chunk: its own sessions, no picture rows, not failed or stopped, tokens left.
    static bool batchable(const PromptJob& j);

    /// multi-GPU: the experts the peer GPU holds are computed THERE for every prompt chunk (up to `cap_rows` routed
    /// rows per layer; the rest of the peer's experts are read by this GPU over P2P).  Allocates the peer's buffers for
    /// chunks of up to init's `chunk` tokens.  Needs P2P between the two cards.
    bool set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err);

    /// Plan v0.3 P6: called after every chunk with the chunk's final multi-stream residual rows (device,
    /// T x hc*n_embd, valid until the next chunk) and the chunk's first position; the MTP draft layer builds its
    /// K/V from them.  The prefill stream is synchronized before the call.
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;
    /// DFlash2 prompt taps (CUDA / HIP, single stage): before `run`, ask for the completed output of each layer in `layers` (zero-based; the
    /// mean of the hc streams) for the prompt rows at positions >= `first_pos`, at most `cap_rows` rows per chunk (a staging buffer of
    /// cap_rows x layers x n_embd floats is allocated at the first chunk).  After each chunk that has such rows, on_taps(taps
    /// [rows][layers][n_embd] device, rows, first position, err) runs with the stream synchronized.  clear_taps frees the staging.
    void set_taps(const std::vector<int>& layers, int64_t first_pos, int64_t cap_rows) { tap_layers_ = layers; tap_first_ = first_pos; tap_cap_ = cap_rows; }
    /// DMTP: the same staging with SGLang's "post_next_hc_mix" taps - for a layer L below the last the attention mix of layer L + 1, for
    /// the last layer the final mixer's output (the head's input).
    void set_taps_mix(const std::vector<int>& layers, int64_t first_pos, int64_t cap_rows) { set_taps(layers, first_pos, cap_rows); tap_mix_ = true; }
    /// LAYER SPLIT (PLAN-bl36): this stage's taps are captured into the full staging (tap_dev_) and copied into
    /// the gatherer's staging (the last stage's `tap_dev()`, on the drafter's card) after every chunk that has
    /// tapped rows - peer to peer where this GPU can reach that card (`gather_dev` on `gather_dev_dev`), the
    /// hand-off's rule.  Without peer access there is no tap copy (the engine refuses DMTP on such a split at
    /// setup); `on_taps` belongs on the gatherer's stage, which fires it once every earlier stage of the chunk
    /// has handed on (the hand-off's own events order the copies).  The staging of a stage that asked for taps
    /// (set_taps_mix / set_taps) is allocated by its `init`, so the gather target is a valid pointer from the
    /// first chunk on.  Set before `init`, on every stage.
    void set_taps_gather(const float* gather_dev, int gather_dev_id) {
        tap_gather_ = gather_dev; tap_gather_dev_ = gather_dev_id;
    }
    /// The stage's tap staging (null until allocated: by `init` when taps were asked for).  A layer split's
    /// gatherer hands this to the other stages' set_taps_gather.
    const float* tap_dev() const { return tap_dev_; }
    /// PLAN-bl36: allocate the tap staging now (init allocates it when set_taps asked for taps before init; a
    /// layer split's gather target must exist before the other stages' first chunk hands taps to it).  A no-op
    /// when no taps were asked for or the staging stands.  Run with this stage's device current.
    bool alloc_tap_staging(int64_t n_layers, int64_t n_embd, std::string& err);
    void clear_taps();
    std::function<bool(const float* taps, int64_t rows, int64_t pos0, std::string& err)> on_taps;

    /// Layer split: called by every stage when it has read a chunk, with the position reached, while its own state
    /// is still at that chunk's end (its stream synchronized; the last stage calls it just before `on_chunk`).  An
    /// earlier stage is a chunk or more ahead of the last one by the time `on_chunk` runs, so this is where a
    /// mid-prompt checkpoint takes each stage's part.  Runs on that stage's thread, with its device current.
    std::function<bool(int64_t done, std::string& err)> on_stage_chunk;
    LoanRoom room;   ///< whether borrowed buffers are this path's now: serve says so at each lend and refill

    /// U5 read heartbeat (output only): called between the layer passes of every chunk (on every stage's thread,
    /// while it reads): `pass`/`passes` the pass's index and this stage's layer count, `staged` whether the pass
    /// copied this read's K/V prefix from RAM into VRAM, `lb` the stage's first layer (it tells a split's cards
    /// apart), `pos0` the chunk's first token position, `chunk` its token count (P124v2: the chunk in flight's
    /// share, the RHB chunk= field). Not called for queued jobs (`PromptJob::on_layer_pass`
    /// is); it changes nothing that is read.
    std::function<void(int64_t pass, int64_t passes, bool staged, int64_t lb, int64_t pos0, int64_t chunk)> on_layer_pass;

    /// Checked before every chunk: true stops the prompt early (`run` returns false with err "cancelled").
    std::function<bool()> should_stop;
    /// P125j: a STOP taken BETWEEN the layers of a chunk, not only before one. Checked at the end of every
    /// layer pass of a SOLO run (no queued job, no batched chunk, no layer split, no picture rows) while
    /// SAGUARO_LAYER_PAUSE is on: true finishes the current layer, saves the chunk's residual rows
    /// (tokens x hc*n_embd FP32) on the host and ends the run with err "layer paused" - the conversation
    /// keeps the read (generate.cpp's pause keep) and the next run of the same tokens goes on at the saved
    /// layer (the K/V of the layers below it for this chunk is already written). Unset, or the variable
    /// 0: the plain between-chunk stop, byte-identical to before. Arm it only for a run whose caller reads
    /// `paused_chunk()` / `take_pause_rows()` right after (generate.cpp's read_part does): armed anywhere
    /// else the pause ends the run on err "layer paused" with nobody to keep its rows.
    std::function<bool()> stop_between_layers;
    /// SAGUARO_LAYER_PAUSE (default on): whether `run` honours a layer pause at all - OFF, the check, the
    /// row copies and the resume all stay untouched and the read behaves exactly as before P125j.
    static bool layer_pause_wanted();
    /// Where the last `run` (or one a park handed back) paused between two layers: the paused chunk's
    /// first token as an ABSOLUTE position, the first layer it did not read, and the chunk's token count;
    /// -1 / -1 / 0 when it did not pause.
    int64_t paused_chunk() const;
    int64_t paused_layer() const;
    int64_t paused_tokens() const;
    /// The paused chunk's index IN THE RUN that paused (its c0 / that run's chunk size - the figure the
    /// server's "layer l of chunk c" line shows; -1 with no pause, and -1 for a pause a restore handed
    /// back too: the run-relative label of the run that paused does not survive the park - the engine's
    /// own DONE/keep line carries the label it captured while the pause was taken in a run).
    int64_t paused_chunk_index() const;
    /// The paused chunk's saved rows, moved out to park them with the conversation (P125j: a parked read
    /// keeps its in-flight chunk), given back on restore (`pos0`: the paused chunk's absolute first
    /// token), or dropped. Dropping is always safe: the chunk is then read again whole (the same result,
    /// the layer skip lost). Moving the rows out clears the record too: with no rows there is nothing to
    /// go on, and `paused_*()` must stop reporting a pause (a later park would pair an old record with
    /// a newer run's rows).
    void take_pause_rows(std::vector<float>& rows);
    /// The saved rows' size in bytes (0 with no pause): the park's budget adds it to its estimate.
    size_t pause_rows_bytes() const;
    /// Arm a pause handed back by a restore: false (and nothing armed) unless the rows came with it, so
    /// the caller only mirrors the record into its own bookkeeping when this returned true.
    bool give_pause(int64_t pos0, int64_t layer, int64_t tokens, std::vector<float>&& rows);
    void clear_pause();
    /// The first stage only, checked before every chunk but the first: true ends the run there as if the prompt
    /// ended there.  `run` returns true once every stage has read the tokens before that chunk, and `stopped_at()`
    /// says how many of the run's tokens that is (-1 when the run read them all).  A read beside the batch slots
    /// (SAGUARO_PIPED_CONCURRENT) gives way to a waiting shorter request there.
    std::function<bool()> stop_at_chunk;
    /// Metal only: run between two chunks of a read, on the thread that reads, with nothing in flight on the GPU - macOS's
    /// memory asks are answered there (a long read has no other quiet point).
    std::function<void()> metal_chunk_gap;
    /// 149-prefetch (SAGUARO_RAM_ADAPT2): a layer's routed expert ids (T x k, -1 = none) after the prompt path downloaded them
    /// for its grouping on the host; a policy may count them. Not called on the paths that keep the ids on the GPU.
    std::function<void(int64_t layer, const int32_t* ids, int64_t n)> on_routes;
    int64_t stopped_at() const { return stopped_at_; }
    /// The session this stage's runs read into and advance (`init`'s until changed): another session carved alike on
    /// the same device and range (a batch slot's).  Set between runs, never during one.
    void set_session(core::SessionState& ss);
    core::SessionState& session() const;
    /// Grows this stage's (and the later stages') pinned upload slots to what a text chunk of `T` tokens uploads, so
    /// a run of such chunks allocates no pinned memory (SAGUARO_PIPED_CONCURRENT: an allocation or free on the read's
    /// thread takes the driver's lock).  Before the run, with nothing of this path in flight.  False: a slot could
    /// not be had (it then grows at first use, as before).
    bool reserve_uploads(int64_t T);

    /// The vision path: HOST rows (n_embd floats) indexed by absolute position, read in place of the token
    /// embedding where non-null (an image's <|image_pad|> cells).  Null (default): every position embeds its token.
    const float* const* embd_rows = nullptr;

    /// LAYER SPLIT (multi-GPU): this prompt path runs layers [layer_begin, layer_end) (-1: to the last) on the
    /// device `init` runs on.  A stage that does not start at layer 0 reads each chunk's residual rows from the
    /// previous stage instead of embedding the tokens; a stage that does not end at the last layer copies its rows
    /// to pinned host buffers (two, allocated by `init`) and runs `next` on them - on a thread, so the next stage
    /// reads chunk c while this one reads chunk c + 1.  `on_chunk` belongs on the last stage.  Set before `init`.
    void set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
        stage_lb_ = layer_begin; stage_le_ = layer_end; next_ = next;
    }
    /// SAGUARO_NUMA_PLACE: the NUMA node of the hand-off buffers (the next stage's card, which reads them); set before `init`.
    void set_hand_node(int node) { hand_node_ = node; }

    /// Per-request Looped adapter configuration (propagated to every stage in a layer split): `passes == 1` bypasses
    /// the recurrent core & LoRAs for exact stock 48-layer prefill; `passes >= 2` runs the loaded looped depth with
    /// per-token LoopCD-Hidden (`cd_omega`, optional `<think>`-span gating starting from `in_thinking` at `pos0`).
    /// No-op when `--loop-adapter` is not loaded.
    void set_loop_request(int passes, float cd_omega, bool cd_thinking, bool in_thinking);

    /// LAYER SPLIT: `helper` is another stage's prompt path (another GPU).  A prompt of one chunk runs the stages one
    /// after the other, so while this stage reads it the helper's GPU idles: it then streams a share of this stage's
    /// non-resident experts over its own PCIe link into its own (lent) prompt buffers, computes their rows, and sends
    /// them back - the --peer-device peer's streaming, without P2P (activations and rows through mapped host memory,
    /// read by copy kernels).  Only on the MMQ prompt path, only for chunks of stream_all_min() tokens and more, up to
    /// the size where the measured share stops paying.  Opt-in: SAGUARO_PREFILL_HELP=1 (not bit-identical to the default).  Both stages must have
    /// run `init`.
    bool set_stage_helper(Prefill* helper, std::string& err);

    /// The CPU expert pool (decode's, idle while a prompt is read). With SAGUARO_PREFILL_CPU_SHARE set, a chunk below
    /// stream_all_min() tokens - an agent's tool output - hands it the non-resident experts routed by at most MAXT of
    /// its tokens, fewest first, up to a share of the experts it would stream (`auto`: measured, where both sides end
    /// together). The CPU reads them from RAM (the arena, the page-locked copy, or the mapped experts.bin's pages)
    /// while the rest come over PCIe; their rows go to Dm's tail, as a peer's do. Not bit-identical to the GPU's rows
    /// (the CPU's own activation format). Unset (default) or null: every expert on the GPU. Only for a pool no other
    /// thread runs meanwhile (no batch slots); on a layer split every stage may have it - one stage at a time takes it
    /// for a chunk. Set before `init`.
    void set_cpu_pool(kernels::cpu::ExpertPool* pool);
    /// SAGUARO_P2P_HANDOFF=2: hand each chunk to the next stage in that stage's VRAM (two buffers of the host hand-off's
    /// size there, written peer to peer) where this GPU can reach it; otherwise the pinned host buffers stay.  After
    /// every stage's `init`; once.  Returns the line for the log ("" when there is no next stage on another GPU).
    std::string enable_peer_handoff();
    /// With SAGUARO_PREFILL_CPU_SHARE set and `applies` (a pool will be set): the chunks staged after their routing - the
    /// only ones the share applies to - go up to SAGUARO_PREFILL_CPU_SHARE_MAX tokens (default 3072) instead of 1024.
    /// Before any `bytes_needed` (the ring and the small-chunk buffers follow the limit); `init` also sets it.
    /// `by_default`: this path is one the share was measured on (CUDA, one GPU, no batch slots), so with the variable unset
    /// the share is on for chunks below 1024 tokens (SAGUARO_PREFILL_CPU_SHARE=0 turns it off).
    static void arm_cpu_share(bool applies, bool by_default = false);
    /// The staged-chunk limit of a default-armed share (1024; SAGUARO_SHORT_READS raises it).  Call before arm_cpu_share.
    static void set_share_default_max(int64_t tokens);

private:
    static uint64_t bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool owned_pages, bool src, int64_t stage_cells = 0, int keep = -1);
    kernels::cpu::ExpertPool* cpu_pool_ = nullptr;   ///< set_cpu_pool
    // Stage-1 pipeline: intermediate stages return after handing their chunk to
    // the direct successor. The public run() drains the chain once at prompt end.
    bool run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err,
                  const std::shared_ptr<PromptJob>& job = nullptr, size_t depth = 0, bool job_last = false);
    struct JobQueue;
    std::unique_ptr<JobQueue> jobs_;
    std::shared_ptr<PromptJob> take_batch(std::deque<std::shared_ptr<PromptJob>>& q);
    std::atomic<bool> urgent_wait_{false};
    bool drain_pipeline(std::string& err);

    int64_t stage_lb_ = 0, stage_le_ = -1;
    /// P125j: the chunk a run stopped between two layers of (or the one a park handed back): its absolute
    /// first token, the first layer not read for it, its token count, and its residual rows on the host.
    struct SavedPause {
        int64_t pos0 = -1, layer = -1, tokens = 0, chunk = -1;   // chunk: the index within the run that paused
        std::vector<float> rows;
    };
    SavedPause pause_;
    std::vector<int> tap_layers_;
    int64_t tap_first_ = 0, tap_cap_ = 0;
    float* tap_dev_ = nullptr;
    bool tap_mix_ = false;
    float* tap_fin_ = nullptr;     ///< set_taps_mix: the final mixer's scratch (8 rows: lo, rs, xn)
    // PLAN-bl36 (the layer split's taps): a stage that owns every tap (one card, or the gatherer - the last
    // stage, on_taps' stage) carries the full staging tap_dev_ ([cap_rows][n_taps][n_embd]) and captures its taps
    // at their global slots; a stage that owns some but not all captures them into its own slice tap_local_
    // ([cap_rows][owned][n_embd]) at local slots and copies them into the gatherer's staging (tap_gather_, on
    // tap_gather_dev_) peer to peer after every chunk - without peer access there is no tap copy (the engine
    // refuses DMTP on such a split at setup).  tap_cap_base_ / tap_cap_stride_ are the capture's write target and
    // row stride (the full staging or the own slice); tap_owned_ the taps it captures (global slots, owned order).
    const float* tap_gather_ = nullptr;  ///< set_taps_gather: the gatherer's staging
    int tap_gather_dev_ = -1;
    bool tap_p2p_ = true;
    float* tap_local_ = nullptr;         ///< a capturing-but-not-gathering stage's own slice
    float* tap_cap_base_ = nullptr;
    int64_t tap_cap_stride_ = 0;
    std::vector<int> tap_owned_;         ///< the taps this stage captures (global slots, owned order)
    Prefill* next_ = nullptr;
    int hand_node_ = -1;
    Prefill* helper_ = nullptr;         ///< set_stage_helper
    /// SAGUARO_PREFILL_HELP_MULTI (the idle card past a one-chunk prompt): this stage's chunk watermark - the last
    /// chunk its own thread PUT (queued every layer of, published where the chunk's rows go to the stage below).
    /// Every stage publishes it on every chunk, counted in the chunks IT read (a later stage that cuts a handed-off
    /// chunk into smaller ones of its own counts faster, which the guard below only ever over-satisfies).  The
    /// ordering guard (DS4 help-guard 8d73f40, saguaro_qfn/prefill/prefill_help.hpp) reads the owner's so a helper never
    /// starts a chunk before its owner put it; the lend window (neighbour_idle_to_lend) reads the HELPER's, so a
    /// stage lending to its neighbour never lends a chunk the neighbour is past.  -1 before its first chunk.
    std::atomic<int64_t> chunk_put_{-1};
    /// The chunks this stage has started (its thread's own counting, the `k` its watermark is published in).  Only the
    /// stage's own run_impl thread touches it.
    int64_t chunk_seq_ = 0;
    /// SAGUARO_PREFILL_HELP_MULTI: the last prompt-help INFO line this stage printed (the status is one line per read,
    /// and a batched read asks per chunk: the line is printed when the answer CHANGES, not every 1024 tokens).
    std::string mh_logged_;
    bool single_chunk_ = false;         ///< a later stage: the prompt is one chunk (set by the stage before)
    int64_t stopped_at_ = -1;           ///< stop_at_chunk ended the last run after this many tokens (-1: it read all)
    bool pipe_chunked_ = false;         ///< a later stage: the chunks came from a --prefill-pipe plan (set likewise)
    int64_t force_chunk_ = 0;           ///< force_chunk, for the next run (0: none)
    bool force_single_ = false, force_planned_ = false;
    bool bind_stage_helper(int64_t T, double frac = -1.0);  // binds the helper's buffers for a one-chunk prompt of T tokens
                                                            // (frac < 0: the size-based split_help_frac(T); the multi-chunk
                                                            // help passes its own share, SAGUARO_PREFILL_HELP_MULTI_FRAC)
    const float* hand_in_ = nullptr;    ///< the previous stage's rows of the chunk being read (host, pinned)
    bool hand_in_peer_ = false;         ///< ... in this stage's VRAM instead (enable_peer_handoff)
    /// SAGUARO_HANDOFF_PIPE: the previous stage's per-piece "landed in hand_in_" events (cudaEvent_t[hand_pieces_],
    /// on its device) when it copies the chunk in pieces without a host wait; null with the one-copy hand-off
    const void* hand_ev_ = nullptr;
    int hand_pieces_ = 0;

    bool loop_req_set_ = false;                       ///< true after set_loop_request()
    bool loop_bypass_ = false;                        ///< per-request loop_passes == 1 stock 48-layer bypass
    float loop_cd_omega_ = 0.0f;                      ///< per-request LoopCD-Hidden weight
    bool loop_cd_thinking_ = false;                   ///< per-request <think>-only LoopCD-Hidden gating
    bool loop_cd_in_thinking_ = false;                ///< thinking-span state at pos0 of this run/chunk

    std::string next_err_;
    std::future<bool> next_run_;
    int hand_buf_ = 0;

    bool carve(std::size_t T, void* alloc);   // the device buffers of a chunk (prefill.cpp's Alloc)
    void release();                          // the destructor's cleanup (also `reset`'s)
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
};

}  // namespace strata::prefill
