// src/mem/chunk_plan.cpp - the prompt path's chunk plan (P4 item 1's twelfth unit, PLAN-p4-unit-12; the map's R35 -
// mem/'s now-eligible core, the first map's M14 chunk plan): generate.cpp's main() moved here
// (include/saguaro_qfn/mem/chunk_plan.hpp).  Not CPU-only: the bodies call strata::prefill::Prefill, whose header
// reaches <cuda_runtime.h> (prefill.hpp -> session.hpp - the coupling REPORT-p4-unit-1.md section 2 names), so
// this TU joins the GPU gate beside strata_prefill and the Metal build compiles it under metal_compat.  The
// bodies are the moved ones with the capture reads going through the explicit state struct (REPORT-p4-unit-12.md
// lists every rewritten line); the two main()-kept declarations the state references (kAutoLendPct,
// auto_ceiling) and the three generate.cpp-local readers (mem_sample's available-MiB fallback, drive_read_gbps,
// g_last_h2d_gbps) are what the struct carries.

#include "saguaro_qfn/mem/chunk_plan.hpp"

#include "saguaro_qfn/core/conversation_memory.hpp"   // strata::core::sample_host_memory (#2824's host pricing)
#include "saguaro_qfn/core/expert_cache.hpp"          // ExpertCache's slots()/bytes()/slot_offsets() (the inline ones the bodies call)
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"  // strata::kernels::cpu::expert_layout()
#include "saguaro_qfn/prefill/prefill.hpp"            // strata::prefill::Prefill (the loan prices, the ring's budget)
#include "saguaro_qfn/program/prefill_plan.hpp"       // strata::program::prefill_plan (the host-aware plan)

#include <algorithm>    // std::min/std::max
#include <cstdio>       // std::fprintf/stderr (the two sayings that moved: the gfx12 arm's and the plan's input line)
#include <cstdlib>      // std::getenv/std::atoi/std::atof (the six env reads that moved with the plan)
#include <functional>   // std::function (the state's injected readers, host_plan_chunk's callbacks)
#include <limits>       // std::numeric_limits (request_chunk's rounding guard)
#include <string>       // std::string (the state's Options strings, host_plan_chunk's why)
#include <vector>       // std::vector (host_plan_chunk's options list)

namespace strata::mem {

// bytes -> slots for CUDA0's cache: exact when it knows its per-slot offsets (a native pack's blobs differ
// per layer), otherwise max_blob each.
int64_t slots_from_bytes(const ChunkPlanState& st, uint64_t need) {
    const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
    int64_t k = (int64_t) ((need + (uint64_t) blob - 1) / (uint64_t) blob);
    if (st.xcache.slot_offsets() != nullptr) {   // sized slots: take slots from the end until they hold `need`
        k = 0;
        while (k < st.xcache.slots() &&
               (uint64_t) (st.xcache.bytes() - (int64_t) st.xcache.slot_offsets()[st.xcache.slots() - k]) < need) ++k;
    }
    return k;
}

// ...and its inverse, for the ring's room: the bytes the cache's last `k` slots hold.  k can arrive <= 0: the
// caller's lend budget is `min(slots - 128, pct * slots / 100)` and goes negative on a cache smaller than 128
// slots, where `slots - k` would index slot_offsets() past its end.  Such a cache lends nothing, so say so.
uint64_t bytes_from_slots(const ChunkPlanState& st, int64_t k) {
    if (k <= 0) return 0;
    if (st.xcache.slot_offsets() != nullptr)
        return (uint64_t) (st.xcache.bytes() - (int64_t) st.xcache.slot_offsets()[st.xcache.slots() - k]);
    return (uint64_t) k * (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
}

int64_t lend_slots(const ChunkPlanState& st, int64_t c) {
    return slots_from_bytes(st, strata::prefill::Prefill::bytes_needed(st.g, st.ss, c, st.srcp != nullptr));
}

// `lend_bytes` went with the single-cache serve loan: a participant's loan is priced by `part_bytes` from its
// OWN cache, and the only other user of the old helper was the serve path's own relayout.
int64_t request_chunk(int64_t tokens, int64_t max_chunk) {
    if (tokens <= 0 || max_chunk <= 0) return 0;
    const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255
                                ? tokens
                                : ((tokens + 255) / 256) * 256;
    return std::min(max_chunk, rounded);
}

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
// SAGUARO_SPLIT_SMALL_OWN uses it too.
bool equal_chunks() {
    static const bool equal_chunks = [] {
        if (const char* e = std::getenv("SAGUARO_QFN_EVEN_CHUNKS")) return e[0] != '0';
        if (const char* e = std::getenv("SAGUARO_PREFILL_EQUAL")) return e[0] == '1';
        return true;
    }();
    return equal_chunks;
}

int64_t equal_chunk(int64_t tokens, int64_t max_chunk) {
    if (!equal_chunks()) return request_chunk(tokens, max_chunk);
    return strata::program::prefill_plan::even_chunk(tokens, max_chunk,
                                                     strata::prefill::Prefill::stream_all_min_tokens());
}

// #2824: the chunk a request of `tokens` reads in when the host-aware plan chose `plan` (< cap, the buffers' chunk = what the VRAM
// scan picked).  A prompt that fits one chunk of `cap` keeps ONE chunk, as before (a single pass reads each expert once, so the
// page cache cannot thrash, and splitting it would only add a pass); a longer one reads in n = ceil(tokens / plan) chunks of
// EQUAL size (no tiny tail), at most `cap`.
int64_t planned_chunk(int64_t tokens, int64_t cap, int64_t plan) {
    if (plan <= 0 || plan >= cap || tokens <= 0) return equal_chunk(tokens, cap);
    return strata::program::prefill_plan::balanced_chunk(tokens, cap, plan);
}

void chunk_ceiling(const ChunkPlanState& st) {
    // 0.1.44: a layer split reads a prompt as a pipeline of chunks (the later card reads chunk c while the first reads c+1), so a
    // 32K prompt in two 16384 chunks fills and drains the pipe for most of its time.  8192 chunks, same tokens: 2x R9700
    // pp32k +14%, 4x +19%, pp64k +4% / +16%.  SAGUARO_SPLIT_CHUNK16K=1 keeps the gfx12 16384 ceiling on a split.
    if (st.multi_gpu && st.prefill_gfx12_16k) {
        static const char* keep16 = std::getenv("SAGUARO_SPLIT_CHUNK16K");
        if (!(keep16 != nullptr && std::atoi(keep16) != 0)) {
            st.auto_ceiling = std::min<int64_t>(st.auto_ceiling, 8192);
            st.prefill_auto_max = std::min<int64_t>(st.prefill_auto_max, 8192);   // the 0.1.39 chunk list reads this one
            st.prefill_chunk = std::min<int64_t>(st.prefill_chunk, 8192);
        }
    }
    // #2090 (bdwilton): the gfx12 16384 ceiling lends the prompt path about twice the slots of 8192 (R9700, Swift 1.5
    // IQ3_XXS: 3,907 slots / 6.38 GiB against 2,068 / 3.37 GiB), and every lent slot's expert is read from the RAM side
    // during the read.  On a 30 GB PC with --resident-experts that was 3.4 GB available, 20 GB in swap, 1.5M major faults
    // and a killed engine on 38-47K prompts; 8192 ran them at 95 tok/s.  The ceiling is the engine's default, not the
    // user's pick, so when the RAM available now does not cover the extra loan plus 6 GiB (that PC thrashed with 3.4 GB left and
    // ran with ~6.4) the default stays at 8192.
    // SAGUARO_GFX12_CHUNK=1 keeps 16384 anyway.
    if (st.prefill_gfx12_16k && st.auto_ceiling > 8192) {
        static const char* force16 = std::getenv("SAGUARO_GFX12_CHUNK");
        const int64_t extra_slots = std::max<int64_t>(0, lend_slots(st, 16384) - lend_slots(st, 8192));
        const uint64_t extra_mib = ((uint64_t) extra_slots * strata::kernels::cpu::expert_layout().max_blob) >> 20;
        const auto hm = strata::core::sample_host_memory();   // the cgroup / --memory-limit-mib cap counts too
        const uint64_t avail_mib = hm ? hm->available >> 20 : st.host_avail_mib();
        // --resident-experts pins its RAM copy after this point, and that copy also holds the lent slots' experts: what
        // has to fit is every expert the cache does not hold plus the 16384 loan (R9700 IQ3_XXS: 23.35 GiB at 16384)
        uint64_t pin_mib = 0;
        if (st.resident_cpu_experts) {
            const uint64_t total = strata::kernels::cpu::expert_layout().total;
            const uint64_t cached = (uint64_t) std::max<int64_t>(0, (int64_t) st.xcache.bytes());
            pin_mib = ((total > cached ? total - cached : 0) +
                       (uint64_t) std::max<int64_t>(0, lend_slots(st, 8192)) * strata::kernels::cpu::expert_layout().max_blob) >> 20;
        }
        if (avail_mib > 0 && avail_mib < pin_mib + extra_mib + 6144 && !(force16 != nullptr && force16[0] == '1')) {
            st.auto_ceiling = std::min<int64_t>(st.auto_ceiling, 8192);
            st.prefill_auto_max = std::min<int64_t>(st.prefill_auto_max, 8192);
            st.prefill_chunk = std::min<int64_t>(st.prefill_chunk, 8192);
            std::fprintf(stderr, "saguaro generate: gfx12: prompt chunks stay at 8192: 16384 would lend %lld more cache slots "
                                 "(%llu MiB more held in RAM during a prompt), and %llu MiB of RAM is available for %llu MiB "
                                 "of resident experts plus that (#2090; SAGUARO_GFX12_CHUNK=1 takes 16384 anyway)\n",
                         (long long) extra_slots, (unsigned long long) extra_mib, (unsigned long long) avail_mib,
                         (unsigned long long) pin_mib);
        }
    }
    if (st.prefill_auto_cap > 0) st.auto_ceiling = std::min<int64_t>(st.auto_ceiling, st.prefill_auto_cap);   // #1630
}

int64_t plan_lend(const ChunkPlanState& st, int64_t& chunk) {
    auto slots_for = [&st](int64_t c) -> int64_t { return lend_slots(st, c); };
    // 0.1.39's list with its ring (also the size up to which a prompt keeps that ring under #583)
    auto old_rule = [&]() -> int64_t {
        strata::prefill::Prefill::set_ring_budget(0, 0);
        static constexpr int64_t kAutoChunks[] = {32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256};
        for (const int64_t c : kAutoChunks) {
            // above 8192: only when asked for, and only when a prompt of the context can use it
            if (c > 8192 && (c > st.prefill_auto_max || c > st.max_context)) continue;
            if (st.prefill_auto_cap > 0 && c > st.prefill_auto_cap) continue;   // #1630
            const int64_t k = slots_for(c);
            if (k + 128 <= st.xcache.slots() && k * 100 <= st.kAutoLendPct * st.xcache.slots()) return c;
        }
        return 0;
    };
    if (st.prefill_auto && !strata::prefill::Prefill::ring_bytes_enabled()) {   // SAGUARO_RING_BYTES=0: 0.1.39's list
        const int64_t c = old_rule();
        if (c > 0) { chunk = c; return slots_for(c); }
        return 0;
    }
    if (st.prefill_auto) {   // the default since 0.1.39b (#583)
        // The chunk and the ring are one budget, and the ring is the better buy.  Measured on this 4-way
        // IQ3_S rig (2x RTX 3060 + 2x RTX 5060, CUDA3 lending at its 90% cap) on a 120K prompt: 8960 tokens
        // with the 17-slot ring that leaves reads at 963 tok/s, 8192/130 at 1,008, 7168 with the ring full at
        // its 199-slot byte budget at 1,000, and 5632/199 at 915.  A ring slot is worth ~0.53 tok/s there and
        // a chunk token ~0.05, so the 69 slots between a full ring and 8192's 130 are worth more than the
        // 512 chunk tokens they cost - and once the ring IS full, shrinking the chunk further buys nothing.
        // So: the largest chunk that still leaves the ring full.  Only a rig where no chunk at all can afford
        // one falls back to the old rule, which takes the largest chunk whose ring clears kRingMin (the
        // value at or below which ring_slots() returns STAGE and streaming is off).
        constexpr int64_t kRingMin = 16;
        const int64_t old_chunk = old_rule();   // 0.1.39's chunk (and its ring for the prompts that fit it)
        const int64_t ring_max = strata::prefill::Prefill::ring_cap_for(old_chunk);
        const int64_t budget = std::min(st.xcache.slots() - 128, st.kAutoLendPct * st.xcache.slots() / 100);
        // The room is a BYTE budget.  A ring slot is max_blob bytes (`carve` lays out one whole blob each),
        // while these cache slots hold their own layer's blob, which is smaller than max_blob unless the cache
        // happens to hold the pack's biggest layer - on the 4-way IQ3_S rig that is 2.15 MiB a slot against a
        // 2.54 MiB max_blob.  Counting the room in slots priced the ring at 0.85x what it costs, `fits` then
        // rejected the whole chunk instead of shrinking the ring, and the scan stopped a step short: measured
        // against chunk 6144/ring 199, 8192 was refused where the same bytes afford a ~87-slot ring.
        const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        const uint64_t avail = bytes_from_slots(st, budget);
        auto room_of = [&](int64_t t) -> int64_t {
            const uint64_t nonring = strata::prefill::Prefill::bytes_needed_no_ring(st.g, st.ss, t, st.srcp != nullptr);
            return std::min((int64_t) ((avail - std::min(avail, nonring)) / (uint64_t) blob), ring_max);
        };
        // `room_of` is capped at ring_max, so "the ring is full" is exactly room == ring_max, and both that
        // test and the ones below it only get harder as t grows - the bisection stays valid.
        auto scan = [&](int64_t floor) -> int64_t {
            return biggest_chunk(st.auto_ceiling, [&](int64_t t) -> bool {
                const int64_t room = room_of(t);
                if (room < floor) return false;
                strata::prefill::Prefill::set_ring_budget((int) room, 0);
                // ring_slots() now returns `room` - unless SAGUARO_PREFILL_RING overrides it, in which case the
                // chunk has to fit THAT ring, which is the pre-fix rule and the A/B arm
                const int64_t k = slots_for(t);
                return k + 128 <= st.xcache.slots() && k * 100 <= st.kAutoLendPct * st.xcache.slots();
            });
        };
        int64_t c = scan(ring_max);
        if (c == 0 && ring_max < strata::prefill::Prefill::ring_default_slots()) c = scan(kRingMin);
        // a prompt that fits 0.1.39's chunk keeps 0.1.39's ring (one chunk: the smaller ring only slowed it)
        if (old_chunk >= c) {   // the scan bought nothing: 0.1.39's choice
            strata::prefill::Prefill::set_ring_budget(0, 0);
            if (old_chunk > 0) { chunk = old_chunk; return slots_for(old_chunk); }
            return 0;
        }
        strata::prefill::Prefill::set_ring_budget((int) room_of(c), old_chunk);
        chunk = c;
        return slots_for(c);
    }
    for (int64_t c = chunk; c >= 256; c /= 2) {
        const int64_t k = slots_for(c);
        if (k + 128 <= st.xcache.slots()) { chunk = c; return k; }
    }
    return 0;
}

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
// Returns the chunk to use (== `chunk` when nothing changes); the ring state is set for it.
int64_t host_plan_chunk(const ChunkPlanState& st, int64_t chunk, uint64_t gpu_cache_bytes, int64_t cache_slots,
                        const std::function<bool(int64_t)>& fits_vram,
                        const std::function<void(int64_t, uint64_t&, int64_t&)>& lend_of,
                        const std::function<int64_t(int64_t)>& ring_full,
                        const std::function<void()>& restore, int64_t tokens_hint) {
    namespace pp = strata::program::prefill_plan;
    const char* off = std::getenv("SAGUARO_PREFILL_HOST_PLAN");
    if (!st.prefill_auto || chunk <= 0 || st.srcp != &st.src || (off != nullptr && off[0] == '0') ||
        !strata::prefill::Prefill::ring_bytes_enabled())
        return chunk;
    const auto& lay = strata::kernels::cpu::expert_layout();
    uint64_t total = 0;
    for (int64_t l = 0; l < st.g.n_layers; ++l) total += (uint64_t) lay.blob_bytes(l) * (uint64_t) st.g.n_expert;
    if (total == 0 || gpu_cache_bytes >= total) return chunk;   // the GPU holds every expert: no file tier
    const auto hm = strata::core::sample_host_memory();
    if (!hm) return chunk;
    const uint64_t slack = 1200ull << 20;   // MemAvailable overstates what the cache can hold (~1 GiB on the #2824 box)
    pp::Host host;
    host.page_cache = st.src.unbuffered() ? 0 : (hm->available > slack ? hm->available - slack : 0);
    host.h2d_gbps = st.g_last_h2d_gbps > 0.0 ? st.g_last_h2d_gbps : 12.0;
    std::string why;
    host.ssd_gbps = st.drive_read_gbps(st.native_preset.empty() ? st.pack : st.native_preset, why);   // where the experts live
    if (const char* e = std::getenv("SAGUARO_PREFILL_PLAN_TOKS"); e != nullptr && std::atof(e) > 0.0)
        host.compute_tok_s = std::atof(e);
    const uint64_t ram_copy = st.src.complement_ready() ? st.src.resident_bytes() : 0;
    const int64_t kept_slots = st.src.complement_ready() ? st.src.resident_lent_slots() : 0;
    const uint64_t slot_avg = cache_slots > 0 ? gpu_cache_bytes / (uint64_t) cache_slots : 0;
    const uint64_t kept_bytes = (uint64_t) std::max<int64_t>(0, kept_slots) * slot_avg;   // the copy's lend region
    pp::Tier tier;
    tier.experts_total = total;
    tier.gpu_cache = gpu_cache_bytes;
    const uint64_t ram_outside_gpu = ram_copy > kept_bytes ? ram_copy - kept_bytes : 0;
    tier.file_tier = total > gpu_cache_bytes + ram_outside_gpu ? total - gpu_cache_bytes - ram_outside_gpu : 0;
    tier.extra_file = st.ple_gguf.empty() ? 0 : (350ull << 20);   // PLE rows the prompt touches (#2824: ~0.35 GiB)
    const int64_t tokens = tokens_hint > 0 ? tokens_hint
                                           : std::max<int64_t>(chunk, std::min<int64_t>(std::max<int64_t>(st.max_context, 4096), 32768));
    std::vector<pp::Option> opts;
    auto add = [&](int64_t c, int64_t ring_req) {
        strata::prefill::Prefill::set_ring_budget((int) ring_req, 0);
        if (!fits_vram(c)) return;
        pp::Option op;
        op.chunk = c;
        op.ring = strata::prefill::Prefill::ring_slots_for(c);
        op.ring_full = ring_full(c);
        uint64_t lb = 0;
        int64_t ls = 0;
        lend_of(c, lb, ls);
        op.lend_bytes = lb;
        op.lend_kept = std::min<uint64_t>(lb, kept_bytes);
        for (const pp::Option& e : opts) if (e.chunk == op.chunk && e.ring == op.ring) return;
        opts.push_back(op);
    };
    // today's pick first, priced under the ring state it left
    restore();
    pp::Option base;
    base.chunk = chunk;
    base.ring = strata::prefill::Prefill::ring_slots_for(chunk);
    base.ring_full = ring_full(chunk);
    {
        uint64_t lb = 0;
        int64_t ls = 0;
        lend_of(chunk, lb, ls);
        base.lend_bytes = lb;
        base.lend_kept = std::min<uint64_t>(lb, kept_bytes);
    }
    opts.push_back(base);
    for (int64_t c = chunk; c >= 512; c -= 256) {
        const int64_t full = ring_full(c);
        add(c, (int) full);
        if (full > 32) add(c, (int) (full / 2));
        if (full > 16) add(c, 16);
    }
    pp::Pick pick = pp::choose(host, tier, tokens, opts, 0);
    std::fprintf(stderr, "%s\n", pp::describe(pick, host, tokens).c_str());
    std::fprintf(stderr, "saguaro: prefill plan inputs: %.1f GiB experts, %.1f GiB in the GPU caches, %.1f GiB RAM copy "
                         "(%lld lend slots kept), file tier %.1f GiB; %.1f GiB available for the page cache%s; PCIe %.1f GB/s; "
                         "drive %.2f GB/s (%s); a %lld-token prompt\n",
                 (double) total / pp::kGiB, (double) gpu_cache_bytes / pp::kGiB, (double) ram_copy / pp::kGiB,
                 (long long) kept_slots, (double) tier.file_tier / pp::kGiB, (double) host.page_cache / pp::kGiB,
                 st.src.unbuffered() ? " (the file tier reads unbuffered: none)" : "", host.h2d_gbps, host.ssd_gbps, why.c_str(),
                 (long long) tokens);
    if (!pick.changed) {
        restore();
        return chunk;
    }
    strata::prefill::Prefill::set_ring_budget((int) pick.best.opt.ring, 0);
    return pick.best.opt.chunk;
}

}  // namespace strata::mem