// include/saguaro_qfn/program/batch_read.hpp - how --batch reads a prompt in pieces (header-only: it is arithmetic).
//
// A prompt read with --batch stops between two pieces to (a) let the slots decode and (b) look for a BYIELD (a
// shorter request is waiting).  The pieces always end on a multiple of the prompt chunk, so they read exactly the
// chunks a single run would.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::program {

/// Tokens of the next piece of a --batch prompt read, or 0 for "the whole rest in one run".
///   beside_slots: some slot is decoding (its windows run between the pieces)
///   layer_split / piped: the read goes through a layer split's stages / the pipelined groups
///   chunks_per_piece: for a layer split with no slot decoding, the pieces' length in chunks (0: one run)
/// A layer split reads its stages as a pipeline over one run's chunks, so a piece costs a pipeline fill; with slots
/// decoding the pieces are single chunks anyway.  With no slot decoding a piece is `chunks_per_piece` chunks: long
/// enough to keep the pipeline full, short enough that a BYIELD is taken within a few chunks (it used to wait for the
/// whole prompt, and the long prompt then held its slot: "ERR BGEN: no such free slot" for the request that should
/// have taken over).
inline int64_t batch_read_piece(bool batch, bool piped, bool layer_split, bool beside_slots, int64_t chunk,
                                int64_t chunks_per_piece) {
    if (!batch || piped) return 0;
    chunk = std::max<int64_t>(chunk, 1);
    if (!layer_split || beside_slots) return chunk;
    return chunks_per_piece > 0 ? chunk * chunks_per_piece : 0;
}

/// The chunk a read beside live slots takes (PLAN gate-read-stall (b), MANAGER FINDING 12-08 13:20): the real
/// 3.2 s gap of the 1.3.5 gate was one 16K prompt chunk read beside live slots - the slots get a window only
/// between chunks, so one chunk must stay under ~1 s at the host's measured read rate (the GLM precedent:
/// SAGUARO_GLM_PREFILL_BESIDE's 1024-token chunks beside running conversations).  `tokens_per_s` the host's
/// measured prompt-read rate (<= 0: unmeasured - the conservative default stands in, under the slowest rate the
/// gate's hosts measured); `budget_ms` what one chunk may take (~1 s); `floor` the smallest chunk (a chunk under
/// it trades its fixed cost for decode gaps - SAGUARO_GLM_PREFILL_MIN_CHUNKS' 512).  Returns the chunk the read
/// takes: never above `chunk` (a solo read's big chunk stands), never under `floor`.
inline constexpr double kBesideChunkBudgetMs = 1000.0;
inline constexpr int64_t kBesideChunkFloor = 512;
inline constexpr double kBesideUnmeasuredTokensPerS = 512.0;
inline int64_t beside_chunk(int64_t chunk, double tokens_per_s, double budget_ms = kBesideChunkBudgetMs,
                            int64_t floor = kBesideChunkFloor) {
    chunk = std::max<int64_t>(chunk, 1);
    const double rate = tokens_per_s > 0.0 ? tokens_per_s : kBesideUnmeasuredTokensPerS;
    const int64_t by_time = static_cast<int64_t>(rate * budget_ms / 1000.0);
    return std::min(chunk, std::max(floor, by_time));
}

/// What a configuration has that keeps the concurrent read (SAGUARO_PIPED_CONCURRENT=1) off.
struct ConcurrentReadSetup {
    bool prefill_help = false;      ///< SAGUARO_PREFILL_HELP: the idle stage's help allocates on the read's thread
    bool split_mtp_batch = false;   ///< SAGUARO_SPLIT_MTP_BATCH: the batched draft K/V frees there (a free waits)
    bool fs_slots = false;          ///< SAGUARO_FS_SLOTS (Foresight swap space): serving a doorbell makes a CUDA call
    bool pcie_dma = false;          ///< --pcie-mode dma: the same (its copies)
    bool helper_caches = false;     ///< --expert-cache-device1..3 (and --remote-expert-opt on them), a prompt source of
                                    ///< its own; --remote-expert-opt alone is inert on a plain layer split
    bool staged_source = false;     ///< the GGUF source stages its blobs (in place, unbuffered, SAGUARO_IO_PREFETCH):
                                    ///< it recycles the buffers it hands out, one thread at a time
    bool other_source = false;      ///< an expert source that is neither the GGUF source nor the arena
};

/// Why the concurrent read stays off with `s` (the first reason, for the log line), or nullptr when it can run.
inline const char* concurrent_read_off(const ConcurrentReadSetup& s) {
    if (s.prefill_help) return "SAGUARO_PREFILL_HELP";
    if (s.split_mtp_batch) return "SAGUARO_SPLIT_MTP_BATCH";
    if (s.fs_slots) return "SAGUARO_FS_SLOTS";
    if (s.pcie_dma) return "--pcie-mode dma";
    if (s.helper_caches) return "the helper caches (--expert-cache-device1..3)";
    if (s.staged_source)
        return "an expert source that stages its blobs (the GGUF in place, unbuffered, SAGUARO_IO_PREFETCH)";
    if (s.other_source) return "this expert source";
    return nullptr;
}

/// Tokens of the next piece of a prompt read on the pipelined slot groups (--batch-groups > 1 on a layer split, #1906),
/// or 0 for "the whole rest in one run" (the opt-in is off).
///   piece_tokens: SAGUARO_PIPED_READ_PIECE, rounded down to whole chunks (at least one, at most kPipedMaxChunks)
/// A piece is one pipelined run over its chunks, so the stages stay overlapped inside it and only its end drains the
/// pipeline.  At a piece's end the decoding slots decode, and a waiting shorter request can take over (BYIELD), as
/// between the pieces of a read off the pipeline.
inline constexpr int64_t kPipedMaxChunks = 32;
inline int64_t piped_read_piece(int64_t piece_tokens, int64_t chunk) {
    if (piece_tokens <= 0) return 0;
    chunk = std::max<int64_t>(chunk, 1);
    return std::clamp<int64_t>(piece_tokens / chunk, 1, kPipedMaxChunks) * chunk;
}

/// The slots' decode time between two pieces: share x the piece's time (SAGUARO_BATCH_DECODE_SHARE, the rule the
/// one-GPU path uses between chunks), at most cap_ms (SAGUARO_PIPED_DECODE_MAX_MS; <= 0: no cap), at least floor_ms
/// (SAGUARO_PIPED_DECODE_MIN_MS).
inline double piped_decode_budget_ms(double piece_ms, double share, double cap_ms, double floor_ms) {
    double b = std::max(0.0, share) * std::max(0.0, piece_ms);
    if (cap_ms > 0.0) b = std::min(b, cap_ms);
    return std::max(b, std::max(0.0, floor_ms));
}

/// Prompts arriving back to back: a piecewise read that starts within kPipedLeadInWindowMs + budget_ms of the
/// previous piecewise read's end first gives the slots one decode budget (otherwise they stop for both reads).
///   ms_since_prev_end: < 0 when there was no piecewise read yet
inline constexpr double kPipedLeadInWindowMs = 1000.0;
inline bool piped_read_lead_in(bool enabled, bool beside_slots, double ms_since_prev_end, double budget_ms) {
    return enabled && beside_slots && ms_since_prev_end >= 0.0 &&
           ms_since_prev_end <= kPipedLeadInWindowMs + std::max(0.0, budget_ms);
}

/// PLAN-p3-delete-solo-session (LIFE-I2, SCHED-1): every batch admission reads its prompt straight into its slot's
/// sessions - the main context's read and copy into the slot are gone.  The read runs beside the decoding slots, on a
/// thread of its own, unless the setup cannot read there (concurrent_read_off's reasons, or no VRAM for the reads'
/// own PLE scratch): then the slots wait for each read, as they waited for the main context's.  The first reason
/// (for the log line), or nullptr when the reads go beside the slots.
struct SlotReadSetup {
    const char* conc_off = nullptr; ///< concurrent_read_off's reason (the read runs on a thread of its own)
    bool ple_scratch = true;        ///< the reads' own PLE scratch is there (or the model has no PLE)
};
inline const char* slot_read_serial(const SlotReadSetup& s) {
    if (s.conc_off != nullptr) return s.conc_off;
    if (!s.ple_scratch) return "no VRAM for the reads' own PLE scratch";
    return nullptr;
}

/// Whether the staged file source is the only reason the slots wait: the one setup SAGUARO_READ_TURNS was measured on.
inline bool serial_by_file_only(ConcurrentReadSetup c, const SlotReadSetup& s) {
    if (!c.staged_source || !s.ple_scratch) return false;
    c.staged_source = false;
    return concurrent_read_off(c) == nullptr;
}

/// Where an admission's read stops for the slot's turn checkpoint (as the main path's turn_at): the prompt's last
/// `turn` token after `resume`, moved back over a short trailing turn of `tail_role` (#458); -1: none.
template<class Tok>
inline int64_t admit_turn_cut(const std::vector<Tok>& ids, int64_t resume, int64_t turn, int64_t tail_role) {
    const int64_t n = (int64_t) ids.size();
    if (turn < 0) return -1;
    int64_t at = -1;
    for (int64_t i = n - 1; i > resume; --i)
        if ((int64_t) ids[(size_t) i] == turn) { at = i; break; }
    if (at > 0 && tail_role >= 0)
        for (int64_t i = at - 1; i > resume; --i)
            if ((int64_t) ids[(size_t) i] == turn) {
                if (i + 1 < n && (int64_t) ids[(size_t) i + 1] == tail_role) at = i;
                break;
            }
    return at;
}

/// Where the prompt path stops and the slot's windows take the last tokens of a prompt: `n - 1` (the prompt path
/// reads all but the last token, which the first window carries), or `at` for a text read whose tail from the resume
/// fits the fast lane, or `turn_at` when the tail past the turn checkpoint fits one verify window.  A picture chat
/// takes the `turn_at` form only when its tail holds no picture: the window resolves positions per slot (SlotRope),
/// so text after a picture is safe there, but a picture cell itself must go through the prompt path (its embeddings
/// and three-part positions).  `slot_rope` off, a picture chat keeps the prompt path.  The picture scan starts at
/// max(at, turn_at): a picture between the resume and the turn checkpoint is read by the prompt path either way.
template <class Tok>
inline int64_t prompt_tail_read_end(const std::vector<Tok>& ids, int64_t at, int64_t turn_at, bool img, bool slot_rope,
                                    bool lane_reads, int64_t fast_lane_max, int64_t verify_max, Tok image_pad) {
    const int64_t n = (int64_t) ids.size();
    if (!lane_reads || n <= 0 || at >= n) return n - 1;
    const int64_t scan_from = std::clamp(std::max(at, turn_at), int64_t{0}, n);
    const bool tail_text = !img || (slot_rope &&
        std::find(ids.begin() + (std::ptrdiff_t) scan_from, ids.end(), image_pad) == ids.end());
    if (!tail_text) return n - 1;
    if (!img && n - 1 - at <= fast_lane_max) return at;
    if (turn_at > at && n - turn_at <= verify_max) return turn_at;
    return n - 1;
}

/// A group of `gs` slots must not start a window while a slot reads below one of its active slots: that window's pad
/// row would write the reading slot's state.
inline bool group_pads_reading(const bool* active, const bool* reading, int gs) {
    bool above = false;
    for (int t = gs - 1; t >= 0; --t) {
        if (reading[t] && above) return true;
        above = above || active[t];
    }
    return false;
}

}  // namespace strata::program
