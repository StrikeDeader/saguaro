// saguaro-hy4's elastic K/V arithmetic (src/hy4/hy4_elastic.hpp; no GPU): the pin step the streamed host rows grow
// in, the byte spans a forward's rows and a spill read's slots name in the arena, the backing regions the
// whole-context VRAM rows take as a conversation writes, and the latent cache's bytes of one position the INFO
// line reports (kv_bytes_token, S4).  Checked against hand-computed spans over small numbers of
// positions and rows, and against the rules the header states (a step at a time on the host, doubling on the VRAM,
// nothing past the reservation, nothing to do when what is backed already covers the ask).
#include "../src/hy4/hy4_elastic.hpp"

#include <cstdint>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

int run() {
    using namespace hy4::el;

    // the step: 32768 cells unset or silly, HY4_KV_HOST_STEP's value taken, at most a 1M of them
    CHECK(host_step_cells(0) == 32768);
    CHECK(host_step_cells(-5) == 32768);
    CHECK(host_step_cells(8192) == 8192);
    CHECK(host_step_cells(40000) == 40000);          // (40000: taken as it is, below the cap)
    CHECK(host_step_cells(1048576) == 1048576);
    CHECK(host_step_cells(1 << 24) == 1048576);

    // the granule: one step of rows, page rounded, at least a page
    CHECK(host_granule(32768, 672) == 32768 * 672);          // (22020096: a step of 8-bit rows)
    CHECK(host_granule(32768, 1152) == 32768 * 1152);        // (37748736: a step of F16 rows)
    CHECK(host_granule(4, 1) == kPage);                      // (4 bytes: a page at least)
    CHECK(host_granule(1, 100) % kPage == 0);

    // the streamed host rows without spill: a prefix of the arena, [0, end x row_bytes), capped at the arena
    const uint64_t total = 8 * 1024;   // (8 KiB: 16 rows of 512 bytes)
    CHECK(host_store_bytes(0, 512, total) == 0);
    CHECK(host_store_bytes(-3, 512, total) == 0);
    CHECK(host_store_bytes(1, 512, total) == 512);
    CHECK(host_store_bytes(16, 512, total) == total);
    CHECK(host_store_bytes(17, 512, total) == total);        // (never past the arena)
    CHECK(host_store_bytes(1000000, 512, total) == total);

    // with spill: the newest tier's ring slots p % tier - writes of positions below end touch slots
    // [0, min(end, tier)) and nothing further
    CHECK(host_store_bytes_ring(0, 4, 512, total) == 0);
    CHECK(host_store_bytes_ring(3, 4, 512, total) == 3 * 512);
    CHECK(host_store_bytes_ring(4, 4, 512, total) == 4 * 512);
    CHECK(host_store_bytes_ring(9, 4, 512, total) == 4 * 512);    // (the ring has wrapped: still only 4 slots)
    CHECK(host_store_bytes_ring(1000000, 4, 512, total) == 4 * 512);
    // a tier as large as the arena is the no-spill prefix again
    CHECK(host_store_bytes_ring(5, 16, 512, total) == 5 * 512);

    // a spill read's slots [lo, hi): the byte span to pin before the drive's rows are copied into them
    uint64_t off = 0, len = 0;
    CHECK(host_slot_span(4, 7, 512, total, off, len));
    CHECK(off == 4 * 512 && len == 3 * 512);
    CHECK(host_slot_span(0, 16, 512, total, off, len));
    CHECK(off == 0 && len == total);
    CHECK(!host_slot_span(7, 7, 512, total, off, len));      // (empty)
    CHECK(!host_slot_span(7, 6, 512, total, off, len));      // (backwards)
    CHECK(!host_slot_span(-1, 3, 512, total, off, len));
    CHECK(!host_slot_span(4, 17, 512, total, off, len));     // (past the arena)
    CHECK(off == 0 && len == 0);                             // (refused spans name nothing)

    // the VRAM reservation: the rows' bytes rounded up to whole granules (2 MiB), so every grow maps granules
    CHECK(vram_reserve_bytes(10 * 1024 * 1024, 2 * 1024 * 1024) == 10 * 1024 * 1024);
    CHECK(vram_reserve_bytes(9 * 1024 * 1024 + 1, 2 * 1024 * 1024) == 10 * 1024 * 1024);
    CHECK(vram_reserve_bytes(1, 0) == kPage);                // (no granule: a page at least)

    // the VRAM backing: nothing asked backs nothing; the first grow rounds the ask to a granule and takes at least
    // one; a grow with something backed doubles; nothing past the cap; covering needs no work
    const uint64_t g = 2 * 1024 * 1024, cap = 128 * 1024 * 1024;   // (a 64-granule reservation)
    CHECK(vram_backed(0, 0, cap, g) == 0);
    CHECK(vram_backed(0, g + 1, cap, g) == 2 * g);           // (the ask, rounded up)
    CHECK(vram_backed(0, 1, cap, g) == g);                   // (one granule at least)
    CHECK(vram_backed(2 * g, 2 * g, cap, g) == 2 * g);       // (already backed)
    CHECK(vram_backed(2 * g, 3 * g, cap, g) == 4 * g);       // (doubled, past the ask)
    CHECK(vram_backed(4 * g, 5 * g, cap, g) == 8 * g);
    CHECK(vram_backed(3 * g, 7 * g, cap, g) == 7 * g);       // (the ask past the double: the ask is taken)
    CHECK(vram_backed(32 * g, 40 * g, cap, g) == 64 * g);    // (the cap taken whole)
    CHECK(vram_backed(33 * g, 40 * g, cap, g) == cap);       // (the double past it)
    // O(log): a conversation walking a 64-granule context crosses at most log2 doublings
    int maps = 0;
    for (uint64_t b = 0, p = 0; p < cap; p += g, ++maps) b = vram_backed(b, p + 1, cap, g);
    CHECK(maps == 64);                                       // (positions ask one by one)
    int grows = 0;
    for (uint64_t b = 0, p = 0; p < cap; p += g) {
        const uint64_t n = vram_backed(b, p + 1, cap, g);
        if (n != b) ++grows;
        b = n;
    }
    CHECK(grows == 7);                                       // (1, 2, 4, 8, 16, 32, 64 granules)

    // the map call's bytes: the not-yet-backed tail of the region
    CHECK(vram_map_bytes(0, 3 * g) == 3 * g);
    CHECK(vram_map_bytes(3 * g, 3 * g) == 0);
    CHECK(vram_map_bytes(5 * g, 3 * g) == 0);
    CHECK(vram_map_bytes(3 * g, 6 * g) == 3 * g);

    // the house rule at the sizes that matter: a conversation of `cells` positions pins ceil(cells / step) steps of
    // host rows and backs the doubling regions of VRAM - a start with no conversation pins and backs nothing
    CHECK(host_store_bytes(0, 1152, 1048576ull * 1152) == 0);
    CHECK(vram_backed(0, 0, 1048576ull * 1152, g) == 0);
    CHECK(host_store_bytes(32768, 1152, 1048576ull * 1152) == host_granule(32768, 1152));   // (one step)
    CHECK(host_store_bytes(1048576, 1152, 1048576ull * 1152) == 1048576ull * 1152);         // (the whole context)

    // (G4) what a start charges: one elastic step of rows, not the context - 131072 and 1048576 charge the same,
    // so a large ceiling moves no expert placement; the eager path (elastic off) charges the whole context
    CHECK(charged_rows(1048576, true, 0) == 32768);
    CHECK(charged_rows(131072, true, 0) == 32768);           // (the same as 1M: the ceiling changes nothing)
    CHECK(charged_rows(16384, true, 0) == 16384);            // (a short context: all of it, it is below a step)
    CHECK(charged_rows(1048576, true, 65536) == 65536);      // (HY4_KV_HOST_STEP's own value)
    CHECK(charged_rows(1048576, true, 1 << 24) == 1048576);  // (a step at the 1M cap: the whole context, as before)
    CHECK(charged_rows(1048576, false, 0) == 1048576);       // (HY4_KV_VRAM_ELASTIC=0 / HIP: the eager alloc's cost)
    CHECK(charged_rows(131072, false, 0) == 131072);
    // the same step both sides: the rows a start charges equals the rows its first host granule pins
    CHECK((uint64_t) charged_rows(1048576, true, 0) == host_step_cells(0));

    // (G4) the indexer's pooled keys on their group scale: the reservation spans a row a group of kpool
    // positions plus one; a forward below end_pos names the groups it completes plus the reading margin; the
    // charge follows the same step as the rows - and a start that writes nothing grows nothing
    CHECK(pool_rows(0, 4) == 1);
    CHECK(pool_rows(4, 4) == 2);
    CHECK(pool_rows(1048576, 4) == 1048576 / 4 + 1);
    CHECK(pool_grown_rows(0, 4) == 0);             // (a start with no conversation: nothing to back)
    CHECK(pool_grown_rows(-7, 4) == 0);
    CHECK(pool_grown_rows(1, 4) == 1);             // (the group its position completes... plus the margin)
    CHECK(pool_grown_rows(4, 4) == 2);             // (group 0 complete, group 1 opened: two rows named)
    CHECK(pool_grown_rows(9, 4) == 3);
    CHECK(pool_grown_rows(1048576, 4) == pool_rows(1048576, 4));   // (never past the reservation)
    CHECK(pool_charge_rows(32768, 4) == 32768 / 4 + 1);
    CHECK(pool_charge_rows(16384, 4) == 16384 / 4 + 1);
    CHECK(pool_charge_rows(charged_rows(131072, true, 0), 4) ==
          pool_charge_rows(charged_rows(1048576, true, 0), 4));    // (131K and 1M charge the same pools)
    // the pools a 200K-token conversation writes, on the pack's 672-byte-row shape of a group of 4
    CHECK(pool_grown_rows(200000, 4) * (128ull * 2) == (200000 / 4 + 1) * 256);

    // (S4) the latent cache's bytes of ONE position, the whole model's (the INFO line's kv_bytes_token, what serve
    // sizes a conversation's cache with): the layout's own row a growing layer, every tensor-parallel member's
    // copy, the drafter's block once.  Maya-S's rows (512 + 64 values): 672 bytes 8-bit, 1152 F16 (the granule
    // checks above); its 42-layer trunk taken all indexed here - the engine passes its own count, a sliding
    // ring's rows not among the growing ones.
    CHECK(kv_bytes_token(672, 42, 1, false) == 42ull * 672);              // (28224: one copy, no drafter)
    CHECK(kv_bytes_token(1152, 42, 1, false) == 42ull * 1152);            // (48384: the F16 rows)
    CHECK(kv_bytes_token(672, 42, 4, true) == (42ull * 4 + 1) * 672);     // (--tp 4 beside the MTP block: 113568)
    CHECK(kv_bytes_token(1152, 42, 4, true) == (42ull * 4 + 1) * 1152);   // (194688)
    CHECK(kv_bytes_token(672, 42, 0, false) == 42ull * 672);              // (no --tp: one copy, the layer split)
    CHECK(kv_bytes_token(672, 0, 4, false) == 0);                         // (nothing growing: nothing to size)
    CHECK(kv_bytes_token(672, 42, 4, false) == 4 * kv_bytes_token(672, 42, 1, false));   // (every member's copy)
    CHECK(kv_bytes_token(672, 42, 4, true) == kv_bytes_token(672, 42, 4, false) + 672);  // (the drafter: one row,
                                                                                        //  whatever --tp does)

    // (G15) the AMD allocation step: the reported MINIMUM floored up to the 2 MiB chunk QFN's AMD runs proved
    // (engines/qfn/src/core/vmm.cpp: "gfx1201 reports a 4 KiB minimum granularity; the elastic range works in
    // 2 MiB chunks").  A card whose minimum is already coarser keeps it; the step is always a whole number of
    // the minimum it came from, so a grow's create and its map sit on whole minimum granules alike.
    CHECK(hip_alloc_step(0) == (2ull << 20));                 // (no reported minimum: the step itself)
    CHECK(hip_alloc_step(kPage) == (2ull << 20));             // (4 KiB: the sweep card's minimum)
    CHECK(hip_alloc_step(65536) == (2ull << 20));             // (64 KiB: 32 of them)
    CHECK(hip_alloc_step(1ull << 20) == (2ull << 20));        // (1 MiB: two of them)
    CHECK(hip_alloc_step(1572864) == 3145728);                // (1.5 MiB: the first whole number of it at or past 2)
    CHECK(hip_alloc_step(2ull << 20) == (2ull << 20));        // (the CUDA-shaped minimum: unchanged)
    CHECK(hip_alloc_step(8ull << 20) == (8ull << 20));        // (a coarser card keeps its own minimum)
    for (uint64_t m = 1; m <= 262144; ++m) {                  // (and for every minimum below the step...)
        CHECK(hip_alloc_step(m) % m == 0);                    // (... the step is a whole number of it)
        CHECK(hip_alloc_step(m) >= (2ull << 20));             // (... and never under 2 MiB)
    }

    // the sweep's shape (G15): Maya-S's indexer pool - a 128 x 2-byte row per completed group of 64 positions of a
    // 131072 context, F16-rows off-streaming is irrelevant here - on the card's OLD 4 KiB step: the 2K read's
    // first grow, its answer inside the doubling, then the 8K prompt's chunks.  The grow at position 6144 asks
    // for 24 KiB: the "cannot back 0 MiB more of layer 0's cache at position 6144" the 12-01 sweep logged
    // (`len >> 20` == 0 for any grow under 1 MiB).  This pins the symptom's arithmetic.
    const uint64_t pool_rb = 128 * 2, kp = 64;
    const uint64_t pool_bytes = (131072ull / kp + 1) * pool_rb;                  // (524544: the whole pool)
    const uint64_t cap_old = vram_reserve_bytes(pool_bytes, kPage);              // (524288 + a page)
    CHECK(vram_backed(0, pool_grown_rows(2048, kp) * pool_rb, cap_old, kPage) == 12288);   // (the 2K read: 8448 -> 12 KiB)
    CHECK(vram_backed(12288, pool_grown_rows(4096, kp) * pool_rb, cap_old, kPage) == 24576);  // (doubled: covers the answer)
    const uint64_t len_6144 = vram_map_bytes(24576, vram_backed(24576, pool_grown_rows(6144, kp) * pool_rb, cap_old, kPage));
    CHECK(len_6144 == 24576);                                                   // (24 KiB at a 24 KiB line: refused)
    CHECK(len_6144 >> 20 == 0);                                                 // (the literal "0 MiB" of the line)

    // on the FIXED step the pool reservation is one 2 MiB granule, the first grow backs it whole, and every
    // later position of the sweep is covered by that one grow
    const uint64_t step = hip_alloc_step(kPage), cap_new = vram_reserve_bytes(pool_bytes, step);
    CHECK(cap_new == step);
    uint64_t pb = 0;
    int pool_grows = 0;
    for (const int64_t pos : {2048, 2112, 4096, 6144, 8192}) {   // (the sweep's reads, chunk lines and answer)
        const uint64_t need = pool_grown_rows(pos, kp) * pool_rb;
        const uint64_t to = vram_backed(pb, std::min(need, cap_new), cap_new, step);
        const uint64_t len = vram_map_bytes(pb, to);
        CHECK(len == 0 || len >= step);
        CHECK(to <= cap_new && to % step == 0);
        pool_grows += len != 0;
        pb = to;
    }
    CHECK(pool_grows == 1 && pb == cap_new);                    // (one grow of the whole pool, then nothing)

    // the message's honesty, generally: with a floored step every grow that maps anything maps whole granules
    // of at least a megabyte - a "cannot back" line cannot say "0 MiB" any more.  The rows on Maya-S's F16
    // shape (1152 bytes a position) over a 131072 context, one grow per chunk line, two granules.
    for (const uint64_t gran : {2ull << 20, 8ull << 20}) {
        const uint64_t cap_row = vram_reserve_bytes(131072ull * 1152, gran);
        uint64_t bb = 0;
        for (int64_t pos = 256; pos <= 131072; pos += 256) {
            const uint64_t to = vram_backed(bb, (uint64_t) pos * 1152, cap_row, gran);
            const uint64_t len = vram_map_bytes(bb, to);
            CHECK(len == 0 || (len % gran == 0 && len >> 20 >= 1));
            CHECK(to <= cap_row);
            bb = to;
        }
        CHECK(bb == cap_row);                                   // (a conversation reaching the ceiling backs it whole)
    }

    // the plan's room question (G15): the HIP plan charges the same one elastic step as CUDA (vram_lazy true
    // with hip_vmm_here - one step of rows, not the context), so the experts left the room the 8K prompt of
    // the sweep needed: 8192 rows of position against the 32768 rows the start already charged.
    CHECK(charged_rows(131072, true, 0) == 32768);
    CHECK(8192ull * 1152ull <= (uint64_t) charged_rows(131072, true, 0) * 1152ull);
    CHECK((uint64_t) charged_rows(131072, true, 0) < 131072ull);   // (and never more than the context itself)

    // (G16) the access-grant range of a HIP grow: the reservation's WHOLE BACKED PREFIX, [base, base + off +
    // bytes), not the grow's own span.  The 12-02 card check refused the span form at the second grow of
    // layer 0's rows ("hipMemSetAccess refused: hip 1 (invalid argument), 4096 KiB at 4.000 MiB" - create and
    // map of that 4 MiB had passed): a range starting mid-reservation, flush against the reservation's first
    // allocation.  The first grow (off 0) grants the same bytes either way - the form every AMD card in the
    // fleet has always taken.
    CHECK(vram_grant_bytes(0, g) == g);
    CHECK(vram_grant_bytes(0, 1) == 1);
    CHECK(vram_grant_bytes(g, g) == 2 * g);             // (the 12-02 refused grow's neighbour: a 2 MiB span at 2 MiB)
    CHECK(vram_grant_bytes(2 * g, 2 * g) == 4 * g);     // (and the refused 4 MiB span at 4 MiB -> a 8 MiB prefix)
    CHECK(vram_grant_bytes(3 * g, 5 * g) == 8 * g);     // (off + bytes, whatever the split)

    // the card run's own grow sequence, replayed: Maya-S's 8-bit rows (672 bytes a position) of a 131072
    // context on the FIXED 2 MiB step, the --bench reads' chunk lines 2048 / 4096 / 6144 / 8191.  The run is
    // exactly three grows - 2 MiB at 0, 2 MiB at 2 MiB (both accepted on the card), and the 4 MiB at 4 MiB
    // whose span-form grant the card refused; the fix grants [0, 8 MiB) for it.  Every grant: a whole number
    // of granules, never past the reservation, and covering every mapping made so far whole.
    const uint64_t sgran = 2ull << 20, srb = 672, scap = vram_reserve_bytes(131072ull * srb, sgran);
    CHECK(scap == 84ull << 20);                         // (131072 x 672 = exactly 42 granules)
    uint64_t sb = 0, cum = 0;
    int sgrows = 0;
    for (const int64_t pos : {2048, 4096, 6144, 8191}) {
        const uint64_t to = vram_backed(sb, (uint64_t) pos * srb, scap, sgran);
        const uint64_t len = vram_map_bytes(sb, to);
        if (len != 0) {
            const uint64_t grant = vram_grant_bytes(sb, len);
            ++sgrows;
            cum += len;
            CHECK(grant == to);                         // (the prefix ends at the grow's region line ...)
            CHECK(grant == cum);                        // (... and covers every mapping made so far, whole)
            CHECK(grant % sgran == 0 && grant <= scap && grant >= len);
            if (sgrows == 3) {                          // (the refused grow's geometry, pinned: the card's line)
                CHECK(sb == 4ull << 20 && len == 4ull << 20 && grant == 8ull << 20);
                CHECK(pos == 8191);
            }
        }
        sb = to;
    }
    CHECK(sgrows == 3 && sb == 8ull << 20);             // (2, 4, 8 MiB backed after the three - as on the card)

    // and generally: on the F16 rows' honesty walk (1152 bytes a position, one grow per 256-position chunk,
    // granules 2 and 8 MiB) every grow's prefix grant is a whole number of granules reaching exactly the
    // region line, never past the reservation - the retry's span stays inside it, and every earlier mapping
    // is re-granted whole rather than half-covered (a grant starting or ending mid-mapping is what the plan
    // cites ROCm as refusing on some versions; the prefix form starts at the reservation's base and ends on
    // the grow's granule line, so both ends are mapping starts/ends by construction).
    for (const uint64_t gran : {2ull << 20, 8ull << 20}) {
        const uint64_t cap_row = vram_reserve_bytes(131072ull * 1152, gran);
        uint64_t bb = 0, cc = 0;
        for (int64_t pos = 256; pos <= 131072; pos += 256) {
            const uint64_t to = vram_backed(bb, (uint64_t) pos * 1152, cap_row, gran);
            const uint64_t len = vram_map_bytes(bb, to);
            if (len != 0) {
                const uint64_t grant = vram_grant_bytes(bb, len);
                cc += len;
                CHECK(grant == to && grant == cc);      // (base-started, granule whole, cumulative exact)
                CHECK(grant % gran == 0 && grant <= cap_row && grant >= len);
            }
            bb = to;
        }
        CHECK(bb == cap_row);
    }
    return 0;
}

}  // namespace

int main() {
    const int rc = run();
    std::printf("hy4_elastic_test: %s\n", rc ? "FAILED" : "ok");
    return rc;
}
