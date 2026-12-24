#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
#include "saguaro/platform/env_switch.hpp"


namespace maya::core::glmfast {

// The all-resident launch skip (SAGUARO_GLM_RESIDENT_SKIP; the complete pool was here too until v1.1.35): on by
// default on AMD, where the Strix / Gorgon Halo APUs hold every expert (measured there); an NVIDIA build launches
// every route's kernels unless the setting is 1.  The setting, when given, wins either way.
inline bool on_by_default_on_amd(const char* env) {
    if (const char* v = std::getenv(env)) return std::atoi(v) != 0;
#if defined(MAYA_USE_HIP)
    return true;
#else
    return false;
#endif
}
// The complete pool (SAGUARO_GLM_COMPLETE_POOL): on by default on every GPU since v1.1.35 - it is taken only where
// the budget holds every expert, the spares and the prompt path's tail (complete_pool_slots), so the capped pool
// stays wherever it is needed.  NVIDIA kept the capped pool before, even where the budget held a complete one: a long
// prompt's borrow then evicted ~270 residents a layer for good and the CPU lane ran the decode's misses (#474: 4x A100,
// 33 tok/s instead of 83).  The setting, when given, wins either way (0: the capped pool, for A/B).
inline bool complete_pool_on() {
    if (const char* v = std::getenv("SAGUARO_GLM_COMPLETE_POOL")) return std::atoi(v) != 0;
    return true;
}
// ... and the other way round: on by default on NVIDIA, off on AMD unless the setting is 1
inline bool off_by_default_on_amd(const char* env) {
    if (const char* v = std::getenv(env)) return std::atoi(v) != 0;
#if defined(MAYA_USE_HIP)
    return false;
#else
    return true;
#endif
}
// SAGUARO_GLM_GROUP_EXPERTS=1: the batched rows' routed experts each run once for all the rows of a group (glm_rows.cu)
inline bool group_experts_on() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_GLM_GROUP_EXPERTS");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
// SAGUARO_GLM_SKIP_EMPTY=1: the batched rows leave out the launches their routes have no work for (glm_rows.cu)
inline bool skip_empty_on() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_GLM_SKIP_EMPTY");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// All inputs are bytes. On an APU the GPU pool and pinned host allocations spend
// the same physical memory; the runtime's GTT/carve-out size is not free RAM.
inline size_t expert_pool_budget(bool unified, size_t device_free, size_t ram_available,
                                size_t reserve, size_t ram_headroom, size_t expert_bytes) {
    if (!unified) return device_free > reserve ? device_free - reserve : 0;
    const size_t room = ram_available > ram_headroom ? ram_available - ram_headroom : 0;
    return std::min(expert_bytes, room > reserve ? room - reserve : 0);
}

// The VRAM kept free beside a discrete card's expert pool: the reserve, except on a small card where the default
// one would leave the pool short of its floor (a route's experts and the spares in every layer) - there an automatic
// budget lowers it to what leaves exactly the floor, down to `min_reserve`.  A reserve set by hand, a fixed budget
// (--expert-cache N) and a card short even at `min_reserve` keep it.  {reserve, lowered}
inline std::pair<size_t, bool> pool_reserve(size_t device_free, size_t reserve, bool given, bool fixed, size_t floor,
                                            size_t min_reserve) {
    if (given || fixed || device_free >= reserve + floor || device_free < floor + min_reserve) return {reserve, false};
    return {device_free - floor, true};
}

// What the "no room for the expert pool" error says about a reserve set by hand (#899): a smaller one is named only
// where it can make the room - the pool's budget measured more than 0 and what is short fits in the reserve.  A budget
// of 0 means the free VRAM read was no more than the reserve: something else holds the VRAM, and a smaller reserve
// only moves that figure.  A default reserve is not named (the start already lowers it where that helps).
enum class ReserveHint { none, smaller, budget_zero, short_beyond };
inline ReserveHint reserve_hint(bool given, size_t budget, size_t short_bytes, size_t reserve) {
    if (!given) return ReserveHint::none;
    if (budget == 0) return ReserveHint::budget_zero;
    return short_bytes <= reserve ? ReserveHint::smaller : ReserveHint::short_beyond;
}

// The check of a written budget: the bytes it gives back once `have` of the `asked` bytes were allocated and touched
// and `free_after` was read - what the driver refused, plus what the reserve is short by and 64 MiB.  A read of
// nearly nothing free (under 16 MiB) only says "at least": the first two give back 1 GiB each, later ones a quarter.
inline size_t pool_give_back(size_t asked, size_t have, size_t free_after, size_t reserve, int& zero_reads) {
    constexpr size_t kSlack = size_t{64} << 20, kGiB = size_t{1} << 30;
    size_t give = asked > have ? asked - have : 0;
    if (free_after + kSlack < reserve) {
        size_t g = reserve - free_after + kSlack;
        if (free_after < (size_t{16} << 20)) g = std::max(g, ++zero_reads <= 2 ? kGiB : asked / 4);
        give += g;
    }
    return std::min(give, asked);
}

// The written budget's frees, back as free VRAM (#899).  On Linux HIP (two RX 9070s) the free figure read right after
// the check freed its pieces still counted them as in use - the card's free VRAM less the reserve, all of it - so the
// pool sized next found 0 slots a layer while the split had planned 74.  `read` gives the free VRAM now, `pause` waits
// a little between reads: the figure is read until it is back within `slack` of `free_before` (the free VRAM read
// before the budget was written), at most `max_polls` pauses.  Returns the last read; `polls` the pauses it took.
template <class Read, class Pause>
inline size_t await_check_frees(size_t free_before, size_t slack, int max_polls, Read&& read, Pause&& pause,
                                int& polls) {
    polls = 0;
    size_t fr = read();
    while (fr + slack < free_before && polls < max_polls) {
        pause();
        ++polls;
        fr = read();
    }
    return fr;
}

inline bool minimal_ram_tier(bool unified, bool all_experts_fit, bool explicit_budget) {
    return unified && all_experts_fit && !explicit_budget;
}

inline bool full_unified_pool(bool unified, int slots, int experts) {
    return unified && slots >= experts;
}

// A COMPLETE pool: a layer's main slots (the lendable tail aside) hold every expert AND the spares - the Windows APU's
// carve-out, a big card, a split over many GPUs.  Nothing is ever evicted there (a spare always finds a free slot), the
// prompt path borrows only the tail beyond them, and the decode never misses.
inline bool complete_pool(int main_slots, int experts, int spares) {
    return main_slots >= experts + spares;
}

// A unified-memory host's complete pool: its budget is RAM's (MemAvailable less the headroom and the reserve), so where
// that holds every expert, the spares and the prompt path's tail the pool is the complete one too - short of it, the
// experts' bytes exactly, as before.  An AMD APU under Linux; CUDA's unified hosts keep the exact pool.
inline bool unified_complete_pool() {
#if defined(MAYA_USE_HIP) && !defined(_WIN32)
    return true;
#else
    return false;
#endif
}

// The slots a layer gets where the budget (avail bytes; stride_sum: one slot in every MoE layer) holds a complete pool
// plus the lendable tail - every expert, the spares and `tail` slots - else 0 (the pool is sized from the budget)
inline int complete_pool_slots(size_t avail, size_t stride_sum, int experts, int spares, int tail) {
    const size_t per = (size_t) std::max(0, experts + spares + std::max(0, tail));
    return stride_sum > 0 && experts > 0 && avail / stride_sum >= per ? (int) per : 0;
}

// Windows' commit on an APU: Windows charges every allocation of an integrated GPU to its commit (RAM + page file),
// though it does not count the carve-out as RAM (DeepSeek's engine measured it on a Radeon 8065S: src/ds4/ds4_model.cu,
// commit_room).  The other programs keep max(8 GiB, 10% of the RAM) of it, as there.
inline size_t commit_margin(size_t ram_total) {
    return std::max(size_t{8} << 30, ram_total / 10);
}
// The expert pool's budget within what Windows can still commit (commit_avail) beside that margin - never below its
// floor (a route's experts and the spares in every layer: the least a decode runs with), nor above `budget`.  `all`:
// the most the pool can ever take (0: no such bound).  {the budget, the bytes of experts that keeps off the GPU}
inline std::pair<size_t, size_t> commit_pool_cap(size_t budget, size_t floor, size_t all, size_t commit_avail,
                                                 size_t ram_total) {
    const size_t margin = commit_margin(ram_total);
    const size_t room = commit_avail > margin ? commit_avail - margin : 0;
    const size_t cap = std::min(budget, std::max(room, floor));
    const size_t top = all > 0 ? all : budget;
    return {cap, std::min(budget, top) - std::min(cap, top)};
}
// The page file (GiB, rounded up) that holds `kept` bytes more: today's - the commit limit less the RAM - and those
inline size_t pagefile_hint_gib(size_t commit_limit, size_t ram_total, size_t kept) {
    const size_t pf = commit_limit > ram_total ? commit_limit - ram_total : 0;
    return (pf + kept + (size_t{1} << 30) - 1) >> 30;
}

// The slots the warm-up fills: every expert where a unified pool holds them all, else all but the spares - and never
// more than there are experts (a complete pool has more slots than experts: the warm-up's order lists each once)
inline int warm_pool_slots(bool unified, int slots, int experts, int spares) {
    return full_unified_pool(unified, slots, experts) ? experts : std::min(experts, std::max(0, slots - spares));
}

// Ordinary tiers and staging-only APU tiers retain their existing sizing policy.
inline bool balanced_resident_ram(bool requested, bool resident, bool staging_only) {
    return requested && resident && !staging_only;
}

// Reserve each class's mandatory slots before spending anything on optional slack.
// Failure leaves slots untouched. Counts must fit RamClass::n (int), and every
// multiplication is bounded by the remaining byte budget before it is performed.
inline bool ram_class_plan(uint64_t budget, const std::vector<size_t>& stride,
                           const std::vector<int64_t>& required, const std::vector<int64_t>& preferred,
                           std::vector<int64_t>& slots) {
    if (stride.size() != required.size() || stride.size() != preferred.size()) return false;
    std::vector<int64_t> plan(required);
    uint64_t left = budget;
    long double optional_bytes = 0;
    for (size_t c = 0; c < stride.size(); ++c) {
        if (!stride[c] || required[c] < 0 || preferred[c] < required[c] ||
            preferred[c] > std::numeric_limits<int>::max()) return false;
        if ((uint64_t) required[c] > left / stride[c]) return false;
        left -= (uint64_t) required[c] * stride[c];
        optional_bytes += (long double) (preferred[c] - required[c]) * stride[c];
    }
    const uint64_t extra_budget = left;
    if (optional_bytes > 0) {
        for (size_t c = 0; c < stride.size(); ++c) {
            const int64_t room = preferred[c] - required[c];
            const long double share = (long double) extra_budget * room / optional_bytes;
            const uint64_t extra = std::min<uint64_t>((uint64_t) std::min<long double>(room, share),
                                                       left / stride[c]);
            plan[c] += (int64_t) extra;
            left -= extra * stride[c];
        }
    }
    // Spend rounding residue without violating any cap or the byte budget.
    for (size_t c = 0; c < stride.size(); ++c) {
        const uint64_t extra = std::min<uint64_t>((uint64_t) (preferred[c] - plan[c]), left / stride[c]);
        plan[c] += (int64_t) extra;
        left -= extra * stride[c];
    }
    slots.swap(plan);
    return true;
}

// The room a RAM tier keeps pinnable above it under a pinning cap (Windows).  `cap`: the bytes pinned under the cap
// plus what more pinned when it was measured (before that: what the tier holds so far).  512 MB by default - the
// driver's own buffers for a pageable copy (#105); on NVIDIA more held experts back that the disk then served (#129).
// A discrete AMD card under Windows (HIP) failed its start with the tier 512 MB under the cap ("the warmed expert
// tables did not upload (unspecified launch failure)") and started with it a few GB under, lower for a model with
// larger experts (#924): there the room is a tenth of the cap, so it follows the cap measured with this model's own
// buffers in place.  `room_mb` >= 0 (SAGUARO_GLM_PIN_ROOM_MB) sets it.  Rounded up to whole 256 MB (pin_room's probes).
inline int64_t pin_cap_room(bool discrete_amd_windows, int64_t cap, int64_t room_mb) {
    static constexpr int64_t kStep = int64_t{256} << 20, kRoom = int64_t{512} << 20;
    const auto up = [](int64_t b) { return (b + kStep - 1) & ~(kStep - 1); };
    if (room_mb >= 0) return up(std::min<int64_t>(room_mb, int64_t{1} << 30) << 20);
    if (!discrete_amd_windows) return kRoom;
    return std::max(kRoom, up(std::max<int64_t>(0, cap) / 10));
}

// Whether the pinning cap is measured before the expert pool (#924, #1035).  On Windows with a discrete Radeon (HIP),
// pinning host memory up to Windows' refusal while the card's VRAM is nearly full leaves the device unusable for the
// rest of the process - the next upload fails ("unspecified launch failure") even once everything is freed - while
// the same search with VRAM to spare is harmless (measured on an RX 7900 XT 20 GB with 64 GB of RAM).  So there the
// cap is measured before the pool fills the card, the RAM tier is sized under it, and nothing pinned after the pool
// goes up to a refusal.  Not on an APU (HIP does not refuse there: apu_shared_room sizes its tier), nor in a split
// (its parts load at once: a later part's search would run with another card's pool in place).  `force`
// (SAGUARO_GLM_PIN_MEASURE_FIRST): "0" off, "1" on for every one-GPU host (tests, with SAGUARO_GLM_PIN_CAP_MB).
inline bool pin_cap_before_pool(bool windows_hip, bool integrated, int n_parts, const char* force) {
    if (n_parts != 1) return false;
    if (force != nullptr && force[0] != '\0') return std::atoi(force) != 0;
    return windows_hip && !integrated;
}

// What more pins now under a cap measured earlier: what more pinned then, less what was pinned since (never below 0)
inline int64_t pin_left_since(int64_t measured_more, int64_t pinned_since) {
    return std::max<int64_t>(0, measured_more - std::max<int64_t>(0, pinned_since));
}

// Windows with an NVIDIA card: what a pinning probe may ask for, `limit` bounded by the process's WDDM system-memory
// budget left (DXGI NON_LOCAL: Budget less CurrentUsage, which counts every pinned byte - an RTX 3050 under Windows 11
// pinned 46.75 GB in 1 GB / 256 MB pieces and was refused the next 256 MB with 0.15 GB of it left).  So a probe stops
// under the cap instead of at a refusal: on an RTX 3090 under Windows 10 the first refusal left the device unusable for
// the rest of the process - the VRAM then read 0 of 0 GB and every later pin was refused (#1366).  No budget read
// (`have` false, or a budget of 0): `limit` as before.
inline int64_t pin_probe_limit(int64_t limit, bool have, uint64_t budget, uint64_t usage) {
    if (!have || budget == 0) return limit;
    const uint64_t left = budget > usage ? budget - usage : 0;
    return left < (uint64_t) std::max<int64_t>(0, limit) ? (int64_t) left : limit;
}

// ... and whether a RAM tier's plan (`need`: its bytes and the room kept above it) passes that budget: the cap is then
// measured under the budget before the tier's first pin, not by a refused pin (#1366).  No budget read: false.
inline bool pin_plan_over_budget(int64_t need, bool have, uint64_t budget, uint64_t usage) {
    return pin_probe_limit(need, have, budget, usage) < need;
}

// A RAM tier class's slots under a pinning cap: `left` more pins, `keep` stays pinnable above the tier, `planned` the
// bytes this class and the classes after it planned, `n` this class's planned slots.  Taken class by class (each one's
// bytes off `left` before the next), the classes together never pass left - keep.
inline int64_t pin_cap_share(int64_t left, int64_t keep, int64_t planned, int64_t n) {
    const double f = (double) std::max<int64_t>(0, left - keep) / (double) std::max<int64_t>(1, planned);
    return (int64_t) (f * (double) n);
}

// Whether the RAM tier's pin goes through the registered path (mmap, fault-in, cudaHostRegister - glm_fast_path's
// numa_pinned) rather than the driver's pinned allocator (cudaHostAlloc, hipHostMalloc under HIP).  Two or more NUMA
// nodes register as they always have - the placement across them is the point.  One node: AMD's Linux registers too,
// because the allocator's pages count against TTM's page limit (half the RAM by default), past which the kernel swaps
// them out - a 69 GB pool on a 91 GB RX 9070 XT box swapped in and out at 100-400 MB/s (src/mm3/mm3_model.cu's note;
// registered memory stays out of that accounting, which is why mm3 defaults to it on AMD Linux) - while NVIDIA's
// allocator is sound on one node and stays, its builds byte-identical.  `hip`: the build's MAYA_USE_HIP.  `nodes`:
// the machine's NUMA node count, 0 when sysfs does not say.  `numa_off`: the operator's refusal (SAGUARO_GLM_NUMA=0).
inline bool tier_registers(bool hip, int nodes, bool numa_off) {
    if (numa_off) return false;
    return nodes >= 2 || (hip && nodes == 1);
}

// The shared GPU memory a Windows APU's RAM tier leaves free above it and what is pinned after it (glm_fast_path's
// apu_shared_room): an eighth of Windows' shared GPU memory limit, 1 to 4 GB, in whole 256 MB.  With the prompt
// path's buffers in place (a GLM-5.3 quant the batched prompt path now covers) a Radeon 8065S (15.84 GB limit) failed
// its start with the tier 0.96 GB under the limit - the same "warmed expert tables did not upload (unspecified launch
// failure)" as #924's discrete card - and started with it 1.71 GB under; 1 GB was enough while those buffers were not
// there.  That limit keeps 2 GB; the buffers do not grow with the limit, hence the 4 GB ceiling.
inline int64_t apu_shared_margin(int64_t limit) {
    static constexpr int64_t kStep = int64_t{256} << 20, kMin = int64_t{1} << 30, kMax = int64_t{4} << 30;
    return std::min(kMax, std::max(kMin, (std::max<int64_t>(0, limit) / 8 + kStep - 1) & ~(kStep - 1)));
}

// An expert demoted at the last boundary (fast_boundary step 3) has no table entry until its copy to the RAM tier
// lands, so a route that uses it reaches the host as a disk miss (glm_fast_path's fast_service).  drain_of: the demotion
// of RAM slot (rclass, rslot) for that expert's key - its index in the drains, -1 none.
template <class Drain>
inline int drain_of(const std::vector<Drain>& drains, int rclass, int rslot, int key) {
    for (size_t i = 0; i < drains.size(); ++i)
        if (drains[i].rclass == rclass && drains[i].rslot == rslot && drains[i].key == key) return (int) i;
    return -1;
}
// drain_reads_vram: such a miss reads the bytes from the VRAM slot the copy reads them from while that slot is still
// draining (nothing writes it before the boundary that lands the copy frees it) - the same bytes, with no wait on the
// copy stream.  A route's service that waited for that copy instead stalled a two-GPU drafting decode on Windows (#860:
// RTX PRO 5000 + RTX 4090): the copy did not run while the device spun on that very route's answer, the device gave
// the wait up after ~30 s and went on with the previous answer's sources ("invalid expert ID or non-finite score").
// False (the slot is no longer the expert's, or another layer's): the RAM slot once the copy landed, as before.
inline bool drain_reads_vram(int drain_layer, int route_layer, char vslot_state, char draining_state) {
    return drain_layer == route_layer && vslot_state == draining_state;
}

// The deepest main-slot keep the prompt path may lend the pool's tail down to (P125w, PLAN-p125w-glm-hip-lazy).  The
// lend keeps `keep` slots a layer (pool_keep: a route's experts, the spares and the 2 for the token that lands as the
// loan is handed back) - but a pool that lands exactly ON that keep has no slot to lend at all, and the card that
// meets it loses the whole batched prompt path: mortar's RX 9070 XT at ctx 262144, 14 slots a layer against
// pool_keep's 14, read a 20K prompt 12.43x the ctx 32768 one (89.2 ms a token token by token where its 768-token
// chunks ran 11.2).  A prompt runs alone, so what it needs beside one route's experts and the spares is nothing: at
// per == keep those 2 slots are lent too, down to `floor_slots`.  A pool with a slot to spare keeps `keep` - this
// never deepens a lend that was already possible, it only answers "the pool can lend zero slots".
inline int lend_keep_floor(int per, int keep, int floor_slots) {
    return per - keep <= 0 && keep > floor_slots ? floor_slots : keep;
}

// A chunk shorter than this re-stages nearly the whole routing set for too few tokens (P125w, the card test batch 3:
// the SAME card at ctx 262144 ran 768-token chunks at 8.29 ms a token and at ctx 32768 1536-token chunks at 5.86 -
// every chunk stages about the same number of experts (~7000: 768 tokens x 11 routes a layer already covers the
// layer's routing), so halving the chunk near-doubles its PCIe bytes a token: 101 against 55 MB).  1536 is the grid
// size where the staging amortizes on that card; a bigger chunk amortizes it better still.
inline constexpr int kPromptAmortChunk = 1536;

// prompt_lend_keep: lend_keep_floor's rule, widened by one case (P125w review, card test batch 3).  A pool ONE slot
// over its keep can lend a single slot column a layer and runs tiny chunks - and tiny chunks cost: at per = keep + 1
// the keep alone leaves a card the 256-token chunks that stage the same experts per token twice over, which is the
// same cliff as lend_keep_floor's, only one notch up.  So: the prompt's keep drops to the floor whenever the chunk
// the keep affords is under kPromptAmortChunk tokens (`chunk_tokens`: the batched path's current chunk, -1 unknown)
// or the pool is at/under the keep (lend_keep_floor's case).  A prompt runs alone (fast_setup's comment): its main
// slots need one route's experts and the spares, and the pool's own sizing holds the floor regardless - fast_setup's
// `need`/`fl` give every layer n_exp_used + kSpares + the tail, whatever the keep says.  A pool whose keep affords a
// kPromptAmortChunk-or-bigger chunk keeps `keep`: untouched, as before.
inline int prompt_lend_keep(int per, int keep, int floor_slots, int chunk_tokens) {
    const bool starved = per - keep <= 0 || (chunk_tokens >= 0 && chunk_tokens < kPromptAmortChunk);
    return starved && keep > floor_slots ? floor_slots : keep;
}

// The decode's indexer score rows - sc_score in the scratch arena (src/core/glm_model.cu) and the rows' ascore
// (src/core/glm_rows.cu) - hold one score per COMPLETED pool: a sequence at position p wants (p + 1) / kpool floats,
// so the need grows with the context actually decoded, not with --max-context (the GLM memory report, rows H and J).
// The carve at load is one sub-batch grid of pools - the prompt path's largest sub-batch + slack, the same 8192 + 64
// positions the ik/ig rings keep (row C) - capped by the context's max_pools; a step whose pools pass the capacity
// doubles it toward max_pools (the sub-batch grid doubling of row I), so a 1M-token context pays its 1 MB only once
// it has really been decoded.
constexpr int64_t kScoreGridPositions = 8192 + 64;
inline int64_t glm_score_rows_start(int64_t max_pools, int kpool) {
    return std::min(max_pools, kScoreGridPositions / std::max(1, kpool));
}
inline int64_t glm_score_rows_grow(int64_t cap, int64_t pools, int64_t max_pools) {
    if (pools <= cap) return cap;
    return std::max(pools, std::min(max_pools, std::max<int64_t>(1, cap) * 2));
}

// The prompt path prices its chunk the same way (src/core/glm_prefill.cu): one DSA layer's staged latent rows
// (--kv-streaming) and one sub-batch's indexer score rows are laid out for kPrefillPricePositions positions at the
// load, not for --max-context's whole.  The ceiling is not memory the conversation wrote: at 1048576 a whole layer's
// staging is about 1 GB and a sub-batch's scores about 268 MB, so a card whose expert pool can lend a bit over that
// priced no chunk at all and read every prompt - even a 20K one - token by token at 12x the cost (the mortar card,
// 2026-11-29).  A read whose end passes the price grows the layout with its own end (prefill_carve), the way the
// score rows above double with the positions decoded; past what the pool's tail can hold, the read takes the token
// path (prefill_begin's "no prompt path for this read") instead of a failed request.  32768 keeps every context up
// to the common default priced as it always was.
constexpr int64_t kPrefillPricePositions = 32768;

// The static state's DSA pool cache - one pooled indexer key per COMPLETED pool a layer (src/core/glm_model.cu,
// dsa_pool_) - follows what the conversation writes on the static path too: the load carves its side arena
// kPoolCachePositions' pools (the state arena holds no pool rows at all, so the ceiling never costs the expert pool
// its slots), and a conversation past them doubles the arena toward max_pools, as the score rows above do.  The
// elastic layout (src/core/glm_multi.cu) needs neither: it reserves the pool rows and backs them as written.  The
// ceiling's whole was the rest of the 1M card's cost after the chunk pricing: at 1048576 the cache is about 130 MB a
// DSA layer, ~1.4 GB on a Maya-L - taken off the expert pool at the load, which lent a smaller prompt tail and cut
// the chunk 1536 -> 1024 tokens: 16 expert-streaming passes a 20K read instead of 11, 1.46x (the mortar card batch
// 8, 2026-11-29).  32768 keeps every context up to the common default the same size it always was.
constexpr int64_t kPoolCachePositions = 32768;
inline int64_t glm_pool_rows_start(int64_t max_pools, int kpool) {
    return std::min(max_pools, kPoolCachePositions / std::max(1, kpool));
}
inline int64_t glm_pool_rows_grow(int64_t cap, int64_t pools, int64_t max_pools) {
    if (pools <= cap) return cap;
    return std::max(pools, std::min(max_pools, std::max<int64_t>(1, cap) * 2));
}

// The SAGUARO_GLM_ELASTIC reading (src/core/glm_model.cu's two gates): an explicit off - "", "0...", "false", "off"
// or "no" (any case) - turns the elastic state off; anything else, "on"/"yes"/"true" included, asks for it, and on
// the flipped default an unset environment asks for it too.  atoi's reading turned `=on` into OFF (the review, Low
// 2): a user enabling the feature got the static state silently.  Header-only and side-effect-free, so
// tests/glm_memory_test.cpp checks the words without a card.
inline bool glm_env_explicit_on(const char* v) {
    return v != nullptr && v[0] != '0' && maya::platform::env_switch_value(v);
}
inline bool glm_env_default_on(const char* v) {
    return v == nullptr || glm_env_explicit_on(v);
}

// (G20, the elastic contexts' HIP port) the allocation step a HIP grow asks the driver for, from the MINIMUM
// granularity the driver reports: at least 2 MiB, rounded up to a whole number of the minimum.  Hy4's proven AMD
// shape, 1.2.6's G15 card fix (src/hy4/hy4_elastic.hpp's el::hip_alloc_step): gfx1201 reports a 4 KiB minimum,
// while the RDNA 4 driver's backing pages are coarser than what it reports - the only AMD code that ever runs
// this API (QFN's chunks, ik2's units, hy4's grows since G15) asks in 2 MiB steps or coarser, and the card refused
// the sub-megabyte grows that minimum produced.  A step of at least 1 MiB also keeps a grow's error honest: it
// maps whole granules, so a grow that maps anything maps at least 1 MiB - never "0 MiB".  Pure arithmetic, so
// tests/glm_memory_test.cpp can check it without a card (the same reason as the env words above).
inline uint64_t glm_hip_alloc_step(uint64_t min_gran) {
    constexpr uint64_t kStep = 2ull << 20;   // (2 MiB: the coarsest thing the sibling engines never go under)
    if (min_gran == 0) return kStep;         // (no reported minimum: the step itself; the support test is elsewhere)
    return min_gran >= kStep ? min_gran : ((kStep + min_gran - 1) / min_gran) * min_gran;
}

// (k4b, PLAN-k4b-glm-hip-58-granules) how a HIP grow's access grant is cut into hipMemSetAccess calls, and the
// granule cap on one call.  The 12-05 mortar card batch (RX 9070 XT / gfx1201) hung every GLM Maya-L start in the
// expert pool's first grow: the zeroing hipMemset of the ~58th 2 MiB granule never finished (GPU 100%, no fault,
// no hip 700, dmesg quiet), deterministic to the granule.  The reading the plan records: ONE whole-prefix
// hipMemSetAccess over many mappings is not applied past some count on this ROCm - the grant answered hipSuccess
// but never gave the high granules their access, and the fill that named one spun.  The fix grants each grow's
// OWN newly mapped span - the shape ik2's card-batch-6 (src/ik2/ik2_vmm.hpp's map_units) and QFN's commit_run
// proved on this card, and the CUDA branch of src/core/glm_multi.cu has always used - split so no single grant
// covers more than this many granules, which also keeps a large grow (the elastic state's fixed part, ~1500
// granules in one vmm_back) off the same wall.  Pure arithmetic, so tests/glm_memory_test.cpp checks it without
// a card (the same reason as the env words and the alloc step above).
inline constexpr size_t kGlmVmmGrantChunkGranules = 32;

// One hipMemSetAccess range: where in the reservation it starts and how long it is (a whole number of granules).
struct GlmVmmGrantRange {
    size_t off = 0;
    size_t bytes = 0;
};

// The ranges a grow of [off, off + bytes) of a reservation grants, in order: the grow's OWN newly mapped span,
// cut into chunks of at most chunk_granules granules (0 asks the default).  Together they cover [off, off +
// bytes) exactly and in order, each is a whole number of granules, and no chunk is longer than chunk_granules
// granules.  A grow that does not extend the reservation's backed prefix is granted exactly its own span - the
// prefix forms are gone (the 12-05 wall) - so this answers the same for every grow, abutting the base or behind
// a gap alike.  bytes 0 (or no granule) grants nothing.
inline std::vector<GlmVmmGrantRange> glm_vmm_grant_plan(size_t off, size_t bytes, size_t gran,
                                                         size_t chunk_granules = kGlmVmmGrantChunkGranules) {
    std::vector<GlmVmmGrantRange> out;
    if (bytes == 0 || gran == 0) return out;
    const size_t per = (chunk_granules == 0 ? kGlmVmmGrantChunkGranules : chunk_granules) * gran;
    for (size_t done = 0; done < bytes; done += per)
        out.push_back(GlmVmmGrantRange{off + done, std::min(per, bytes - done)});
    return out;
}

// G21 (PLAN-g21-glm-elastic-streaming): the streamed VRAM ring on the ELASTIC state.  With --kv-streaming the
// latent cache lives in the host copy (whose granules pin as written since P125g) and VRAM keeps a ring of
// `ring_slots` pages a layer - the elastic layout reserves those ring regions as address space in its
// reservation and backs them as the conversation's slots fill (src/core/glm_multi.cu).  The CLOCK resolve may
// only claim a backed slot (past the backed prefix the VA has no memory behind it and a claim would fault, not
// OOM), so the backed count is also the resolve's sweep cap (ctl[kKvCtlBacked], saguaro/kernels/kv_stream.hpp).
// It starts at the resolve block's own slot floor and steps toward the ring's capacity in whole SAGUARO_GLM_
// ELASTIC_STEP pages, exactly like seq_grow steps the other growing regions.  Pure arithmetic, checked without
// a card in tests/glm_memory_test.cpp.
inline constexpr int64_t kGlmKvRingStartSlots = 1024;        // (mirrors glmf::kKvResolveBlock, glm_kv_stream.hpp:
                                                             //  one clock sweep step must never see a slot twice;
                                                             //  the GPU builds pin the equality with a static_assert
                                                             //  in glm_fast_state.hpp, where both headers are in)
inline constexpr int64_t kGlmKvRingStepPositions = 4096;     // (SAGUARO_GLM_ELASTIC_STEP's default, glm_multi.cu)
inline int64_t glm_kv_ring_backed(int64_t pos, int kpool, int64_t ring_slots, int64_t step_positions) {
    if (ring_slots <= 0) return 0;
    const int64_t page = std::max(1, kpool);
    const int64_t blocks = (std::max<int64_t>(0, pos) + page - 1) / page;               // pages the positions fill
    const int64_t step = std::max<int64_t>(1, std::max<int64_t>(0, step_positions) / page);   // slots a step covers
    const int64_t stepped = (blocks + step - 1) / step * step;                          // whole steps ahead of them
    return std::min(ring_slots, std::max(kGlmKvRingStartSlots, stepped));               // the floor, then the ring
}

// #8 (ksanislo/saguaro): the elastic contexts' budget rule, the one both grow paths ask by (glm_multi.cu's
// el_grow_room, called by seq_reserve_all and by seq_grow): a context that grows `more` bytes over the `backed`
// its part already holds is short by exactly backed + more - budget when that passes the budget, and owes the
// expert pool nothing under it (0 - the pool is not asked, and a size_t subtraction can never underflow here).
// The pool gives exactly this (pool_give), so a grow the budget stopped borrows the same amount an up-front
// reservation would have asked for.  Pure arithmetic, checked without a card in tests/glm_memory_test.cpp.
inline size_t el_pool_short(size_t backed, size_t more, size_t budget) {
    return backed + more > budget ? backed + more - budget : 0;
}

}  // namespace maya::core::glmfast
