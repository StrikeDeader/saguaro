// include/saguaro_qfn/mem/chunk_plan.hpp - the prompt path's chunk plan that lived in generate.cpp's main() (P4 item 1's
// twelfth unit: the map's R35 - mem/'s now-eligible core, the first map's M14 chunk plan: slots_from_bytes through
// host_plan_chunk).  Moved from engines/qfn/src/program/generate.cpp (PLAN-p4-unit-12; ref/REPORT-p4-split-map-2.md
// section 7's Unit 12: "the bytes->slots comment ... add" - the whole R35 region).
//
// NOT a CPU-only unit: the moved bodies call strata::prefill::Prefill, whose header reaches <cuda_runtime.h>
// (prefill.hpp -> session.hpp - the coupling REPORT-p4-unit-1.md section 2 names for prompt_draft_kv), so the
// library joins the GPU gate beside strata_prefill (engines/qfn/CMakeLists.txt) and the Metal build compiles the
// file under metal_compat (engines/qfn/metal/CMakeLists.txt's host list).  The unit test seats of units 3-7 have
// no CPU seat here for the same reason; the verification is the CUDA sm_75 engine build, the generate.cpp
// syntax check and the HIP name scan (REPORT-p4-unit-12.md section 4).
//
// The moved lambdas captured main()'s locals by [&]; the explicit state struct below is what the move carries
// (the unit-5/6/7 pattern): Options and the stages are generate.cpp's file-local types, so the struct carries
// the Options fields the moved bodies read or write by reference; the references see every later mutation, as
// the capture did.  Two statements stayed in main() where they were - kAutoLendPct (the map: R37/R49/R82 read
// it, and the state carries it by reference) and the auto_ceiling declaration (the serve loop reads it past the
// region) - and the three generate.cpp-local readers the region calls (mem_sample's available-MiB fallback,
// drive_read_gbps, g_last_h2d_gbps - R18/R19/R25's territory, units 8's and a later wave's) ride in the struct
// as callables and a reference, one indirection later (the unit-7 pattern).  REPORT-p4-unit-12.md lists every
// rewritten line.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace strata::core {
class ExpertCache;
struct ModelGeometry;
struct SessionState;
class ExpertSource;
class FileExpertSource;
}   // (the state carries references to the cache, the geometry, the session and the expert sources; the plan
    // never constructs or destroys one - the forward declarations keep this header light, as group_policy.hpp's
    // ExpertPool one does)

namespace strata::mem {

/// The explicit state for the moved chunk plan: the cache the loans price against, the lend cap, the geometry /
/// session / source reads, the Options fields, and the three generate.cpp-local readers.  Built in main() where
/// the region's lambdas were (after kAutoLendPct and auto_ceiling, the two main()-kept declarations the state
/// references); the references bind the same locals the [&] captures had, seeing every later write, as the
/// capture did.
struct ChunkPlanState {
    strata::core::ExpertCache& xcache;                 ///< R33's cache (stays in main until M13): slots(), bytes(), slot_offsets()
    const int64_t& kAutoLendPct;                       ///< the lend cap (SAGUARO_PREFILL_LEND_PCT; the definition stays in main - R37/R49/R82 read it)
    const strata::core::ModelGeometry& g;              ///< the loaded shape (bytes_needed's terms)
    strata::core::SessionState& ss;                    ///< the session state bytes_needed prices
    strata::core::ExpertSource* const& srcp;           ///< the prompt path's source (null: none); host_plan_chunk's `srcp != &src` test
    strata::core::FileExpertSource& src;               ///< the file tier: host_plan_chunk's RAM-copy reads, srcp's & test
    const bool& multi_gpu;                             ///< a layer split is on (the 0.1.44 gfx12 arm)
    int64_t& auto_ceiling;                             ///< the --prefill auto ceiling (main's local: the serve loop reads it past the region)
    const bool& prefill_auto;                          ///< o.prefill_auto: --prefill auto
    int64_t& prefill_auto_max;                         ///< o.prefill_auto_max: the gfx12 arms cap it at 8192
    const int64_t& prefill_auto_cap;                   ///< o.prefill_auto_cap: --prefill auto:N's ceiling (#1630)
    const int64_t& max_context;                        ///< o.max_context
    int64_t& prefill_chunk;                            ///< o.prefill_chunk: the gfx12 arms cap it at 8192
    const bool& prefill_gfx12_16k;                     ///< o.prefill_gfx12_16k: the gfx12 default raised the ceiling to 16384
    const bool& resident_cpu_experts;                  ///< o.resident_cpu_experts: the #2090 arm's resident RAM copy
    const std::string& native_preset;                  ///< o.native_preset (the drive probe's path when set)
    const std::string& pack;                           ///< o.pack (the drive probe's path otherwise)
    const std::string& ple_gguf;                       ///< o.ple_gguf: the PLE rows' file tier (#2824)
    std::function<uint64_t()> host_avail_mib;          ///< mem_sample().avail_mib (#2090's fallback - generate.cpp's R18 reader, unit 8's platform/)
    std::function<double(const std::string&, std::string&)> drive_read_gbps;   ///< the drive-speed probe (#2824 - generate.cpp's R19 reader, unit 8's platform/)
    const double& g_last_h2d_gbps;                     ///< the last probe's PCIe reading (#2824 - generate.cpp's R25 global)
};

// bytes -> slots for CUDA0's cache: exact when it knows its per-slot offsets (a native pack's blobs differ
// per layer), otherwise max_blob each.
int64_t slots_from_bytes(const ChunkPlanState& st, uint64_t need);

// ...and its inverse, for the ring's room: the bytes the cache's last `k` slots hold.  k can arrive <= 0: the
// caller's lend budget is `min(slots - 128, pct * slots / 100)` and goes negative on a cache smaller than 128
// slots, where `slots - k` would index slot_offsets() past its end.  Such a cache lends nothing, so say so.
uint64_t bytes_from_slots(const ChunkPlanState& st, int64_t k);

// The slots a chunk of `c` tokens borrows (the loan the prompt path's buffers take from the cache's end).
int64_t lend_slots(const ChunkPlanState& st, int64_t c);

// `lend_bytes` went with the single-cache serve loan: a participant's loan is priced by `part_bytes` from its
// OWN cache, and the only other user of the old helper was the serve path's own relayout.  The chunk a request
// of `tokens` reads in at most `max_chunk`, rounded up to the 256-token tile; pure.
int64_t request_chunk(int64_t tokens, int64_t max_chunk);

// PF1 (1.2.6): ON BY DEFAULT - a segment of `tokens` reads in n = ceil(tokens / max_chunk) chunks of EQUAL size
// (ceil(tokens / n) rounded up to the 256-token tile, never above max_chunk) instead of full chunks and a short
// last one.  A chunk of stream_all_min_tokens() or more streams every expert the GPU does not hold, whatever its
// length, so the same number of chunks does the same total work and equal chunks borrow no more slots than that
// count needs; only such a last chunk is evened out, a shorter one stays as it is (it moves only the experts its
// own tokens route to, and evening it out would add a full pass).  The RX 9070 XT probe (11-30) caught the cost of
// the old geometry: a 60,006-token read in 4 x 14,336 + 2,662 ran its last chunk ~3 s at half power.
// SAGUARO_QFN_EVEN_CHUNKS=0 is the A/B off (today's fixed chunks); SAGUARO_PREFILL_EQUAL (#693's name) keeps its
// old meaning only while the new name is unset (its =1 turned this on, anything else off).  Used ONLY where a
// segment's chunk is chosen (the serve lend, generate's prompt); `request_chunk` is unchanged because
// SAGUARO_SPLIT_SMALL_OWN uses it too.  The moved function-scope static, read once as before (the accessor
// keeps the lazy first-use init).
bool equal_chunks();

// The chunk a segment of `tokens` reads in with the equal-chunk rule: `request_chunk` when the rule is off, the
// prefill_plan's evened size when it is on.
int64_t equal_chunk(int64_t tokens, int64_t max_chunk);

// #2824: the chunk a request of `tokens` reads in when the host-aware plan chose `plan` (< cap, the buffers' chunk = what the VRAM
// scan picked).  A prompt that fits one chunk of `cap` keeps ONE chunk, as before (a single pass reads each expert once, so the
// page cache cannot thrash, and splitting it would only add a pass); a longer one reads in n = ceil(tokens / plan) chunks of
// EQUAL size (no tiny tail), at most `cap`.
int64_t planned_chunk(int64_t tokens, int64_t cap, int64_t plan);

// The auto scan used to walk a fixed list of sizes - 32768, 16384, 8192, 6144, ... - and take the first that
// fit.  That list is coarse exactly where a rig needs it: this one affords ~8,700 tokens and was handed 8192,
// and 8704 is not on it.  `bytes_needed` is a sum of (T x positive constant) terms plus a max of such sums,
// so it rises monotonically with T, and so does every test the scan applies - which makes the largest size
// that fits a bisection on the 256-token grid the prompt path already works on (`request_chunk` rounds up to
// it).  log2(32768/256) = 7 probes, against the list's 10, at one `bytes_needed` per probe.  The moved lambda's
// `auto&&` parameter, so the body rides in the header as a template (REPORT-p4-unit-12.md section 2).
template <class F>
int64_t biggest_chunk(int64_t ceiling, F&& ok) {
    if (ceiling < 256) return 0;
    int64_t lo = 1, hi = ceiling / 256, best = 0;   // n = T / 256, and ok() is monotone in n
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (ok(mid * 256)) { best = mid * 256; lo = mid + 1; } else hi = mid - 1;
    }
    return best;
}

// The largest chunk --prefill auto may pick's adjustments, the region's three statements: the 0.1.44 layer-split
// arm (SAGUARO_SPLIT_CHUNK16K), the #2090 gfx12 RAM arm (SAGUARO_GFX12_CHUNK) and the #1630 auto cap - over
// st.auto_ceiling (main's declaration stays, the serve loop reads it past the region) and the two Options fields
// the arms cap.  The moved statements, with the state's references in the capture reads' place.
void chunk_ceiling(const ChunkPlanState& st);

// The prompt path's chunk and the slots it borrows for its buffers: the requested chunk halved until it fits,
// or with --prefill auto the largest chunk whose buffers take at most kAutoLendPct % of the slots.  0 = none
// fits.  (The full comment moved with kAutoLendPct, which stays in main() and documents the cap.)
int64_t plan_lend(const ChunkPlanState& st, int64_t& chunk);

// ---- #2824: THE PROMPT PLAN PRICES THE HOST.  The scans above ask whether a loan fits the GPU cache.  But a lent
// slot's expert is not in VRAM for the length of the prompt: it comes from the RAM copy if the copy kept it, else from
// the model file, and a chunk streams every expert the GPU does not hold once per chunk.  When that file set is bigger
// than the RAM the OS keeps file pages in, it cycles through the page cache and each chunk reads most of it again
// (2x RTX 3060, 32 GB, IQ2_XS, 29K prompt: 8192-token chunks read 28-45 GB, 4096 read ~1 GB).  So the auto pick is
// refined by prefill_plan (include/saguaro_qfn/program/prefill_plan.hpp): the chunk x ring grid at or below the VRAM pick,
// each priced with the expert bytes its loan displaces without a RAM backup, the RAM left for the page cache, the
// measured PCIe rate and a drive-speed class, and the least predicted prompt time wins.  A set that fits the page cache
// keeps today's pick untouched.  Advisory: --prefill N and SAGUARO_PREFILL_RING are the operator's, and
// SAGUARO_PREFILL_HOST_PLAN=0 turns this off.  No weights or experts change; only the chunk shape (rounding).
//   fits_vram(c)       whether every participant can lend chunk c at the ring currently set
//   lend_of(c, bytes, slots)   the cache bytes and slots the loan of chunk c takes at the ring currently set
//   ring_full(c)       the largest ring slot count on offer for chunk c
//   restore()          puts the ring state back as the VRAM pick left it
// Returns the chunk to use (== `chunk` when nothing changes); the ring state is set for it.  The chunk parameters
// stay by value, as the map's Unit 12 notes; the four callbacks ride as the moved lambda's std::function parameters.
int64_t host_plan_chunk(const ChunkPlanState& st, int64_t chunk, uint64_t gpu_cache_bytes, int64_t cache_slots,
                        const std::function<bool(int64_t)>& fits_vram,
                        const std::function<void(int64_t, uint64_t&, int64_t&)>& lend_of,
                        const std::function<int64_t(int64_t)>& ring_full,
                        const std::function<void()>& restore, int64_t tokens_hint = 0);

}  // namespace strata::mem