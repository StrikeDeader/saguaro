// @rule MEM-7
// @rule MEM-8
// engines/qfn/tests/core/evict_experts_test.cpp - p3-evict-experts: the expert VRAM cache as an Evictable
// (MEM-7 rank 7, `expert_vram_cache`) on gpu::fake - the p1-gpu-fake expert-cache pattern: the fake IS the
// card (cudaGetDeviceCount answers 1, cudaMalloc / cuMem* land on its capacity-accounted memory), so this
// runs with no GPU and no CUDA toolkit.  The properties PLAN-p3-evict-experts step 3 names, plus the
// take-back refill the moved mechanism must keep:
//
//   1. releasable never cuts the staging ring (MEM-8: the floor is the ring the expert stream needs, not
//      the old fixed `give_floor = 128`; a full ring releases nothing and giving stops at it).
//   2. coldest-first order (MEM-7 rank 7): the coldest expert gives way and a hotter one is moved to keep.
//   3. release / offer round trip keeps the bytes (D-008's regrow maps the given chunks back), and the
//      take-back refills the completed slots from the profile, copying the blobs up and only then saying
//      the slot holds an expert.
//   4. the RAM tier evictable (MEM-7 rank 5) gives back above its floor through the policy's arithmetic.
//
// Build: the evict_experts_test CMake target (engines/qfn/src/program/evict_experts.cpp + the fake's
// expert_cache.cpp + vmm.cpp beside it), or by hand with -Isrc/gpu/fake/compat -Isrc/gpu/fake
// -Iengines/qfn/include -Iruntime/mem/include -Iinclude -Iengines/qfn/src/program over this file,
// evict_experts.cpp, expert_cache.cpp, vmm.cpp, gpu_fake.cpp, cuda_compat.cpp and -pthread.
#include "evict_experts.hpp"

#include "gpu_fake.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

constexpr int64_t kSlots = 32, kLayers = 2, kExpert = 16, kBlob = 2ll << 20;   // 1 slot == 1 VMM chunk

void open_vmm(strata::core::ExpertCache& c, std::string& err) {
    strata::core::ExpertCache::set_vmm(true);   // the give path's caches are opened in VMM (generate.cpp)
    err.clear();
    if (!c.open(kSlots, kLayers, kExpert, kBlob, err)) {
        std::fprintf(stderr, "FAIL: open: %s\n", err.c_str());
        std::exit(1);
    }
}

std::vector<int32_t> residency() { return std::vector<int32_t>((size_t) (kLayers * kExpert), -1); }
std::vector<float> heat() { return std::vector<float>((size_t) (kLayers * kExpert), 0.0f); }

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no device: skipped");
        return 77;
    }

    // ---- 1. releasable never cuts the staging ring (MEM-8) ------------------------------------------
    {
        strata::core::ExpertCache c;
        std::string err;
        open_vmm(c, err);
        check(c.vmm_range() != nullptr, "the cache is in VMM");
        strata::core::VmmRange* r = c.vmm_range();

        std::vector<int32_t> res = residency();
        std::vector<float> h = heat();
        std::vector<std::pair<int32_t, int32_t>> prof;
        strata::program::VramPlumbing plumb;   // every hook null: a no-op give
        // The engine's own give-band cells: an empty band at open ([lo, top) = nothing given yet).
        int64_t lo = kSlots, top = kSlots;

        strata::program::ExpertVramEvictable ev(c, 0, /*staging_slots*/ 8, kExpert, 0, kLayers, &res, &h, &prof,
                                                plumb, &lo, &top, "gv CUDA0");
        check(ev.owner() == saguaro::mem::Owner::experts, "the ledger tag is Owner::experts");
        check(ev.rank() == 7, "the rank is expert_vram_cache's (7), read from the table");
        // The kept experts above the ring: slots [8, 32) = 24 * 2 MiB.
        check(ev.releasable(saguaro::mem::Where::device, 0) == (size_t) ((kSlots - 8) * kBlob),
              "releasable is the bytes above the staging ring");

        // A ring the whole size of the cache: nothing is releasable.
        int64_t flo = kSlots, fto = kSlots;
        strata::program::ExpertVramEvictable full(c, 0, kSlots, kExpert, 0, kLayers, &res, &h, &prof,
                                                  plumb, &flo, &fto, "gv CUDA0");
        check(full.releasable(saguaro::mem::Where::device, 0) == 0, "a full staging ring releases nothing");

        // Give all the way down: the band stops AT the ring, releasable reaches 0 and never underflows,
        // and the ring's chunks are never unmapped.  The class moves the CALLER's cells (the engine's
        // Give::lo/top, which its gauges and the crossing guard read live).
        const size_t given = ev.release(saguaro::mem::Where::device, 0, (size_t) 1 << 40,
                                        saguaro::mem::QuietPoint::decode_step_end);
        check(given == (size_t) ((kSlots - 8) * kBlob), "the give freed everything above the ring");
        check(ev.give_lo() == 8 && lo == 8, "the give band stopped at the staging ring, in the caller's cell");
        check(ev.releasable(saguaro::mem::Where::device, 0) == 0, "releasable is 0 at the ring, never below");
        bool ring_intact = true, band_gone = true;
        for (int64_t s = 0; s < kSlots; ++s) {
            const bool mapped = r->mapped(s);   // 1 slot == 1 chunk: chunk s is slot s
            if (s < 8) ring_intact = ring_intact && mapped;
            else band_gone = band_gone && !mapped;
        }
        check(ring_intact, "the staging ring's chunks were never cut");
        check(band_gone, "the band above the ring was given");
        c.close();
    }

    // ---- 2. coldest-first order (MEM-7 rank 7) ------------------------------------------------------
    {
        strata::core::ExpertCache c;
        std::string err;
        open_vmm(c, err);
        std::vector<int32_t> res = residency();
        std::vector<float> h = heat();
        std::vector<std::pair<int32_t, int32_t>> prof;

        // A HOT expert at the boundary slot (15, just below the give band's top) and a COLD expert in the
        // loan region [top, lend_lo): the give must give way the coldest and move the hotter to keep it.
        const int32_t hot = 0, cold = 1;   // expert indices (layer 0)
        res[(size_t) hot] = 15;            // hot at slot 15
        res[(size_t) cold] = 20;           // cold at slot 20, inside [16, 32)
        h[(size_t) hot] = 100.0f;          // hot
        h[(size_t) cold] = 1.0f;           // cold

        std::vector<std::pair<int64_t, int64_t>> evicted;
        strata::program::VramPlumbing plumb;
        plumb.evicted = [&](int64_t l, int64_t e) { evicted.emplace_back(l, e); };
        plumb.synced = [] { return true; };
        plumb.residency_uploaded = [] { return true; };
        plumb.blob_bytes = [](int64_t) { return kBlob; };
        int64_t loan_lo = kSlots;
        plumb.loan_lo = [&loan_lo] { return loan_lo; };
        plumb.log = [](std::string) {};

        // The loan reaches down to slot 16: the give band's top, with an empty band above the ring.
        int64_t lo = 16, top = 16;
        strata::program::ExpertVramEvictable ev(c, 0, /*staging_slots*/ 0, kExpert, 0, kLayers, &res, &h, &prof,
                                                plumb, &lo, &top, "gv CUDA0");

        const size_t given = ev.release(saguaro::mem::Where::device, 0, (size_t) kBlob,
                                        saguaro::mem::QuietPoint::decode_step_end);
        check(given == (size_t) kBlob, "one chunk given");
        check(evicted.size() == 1, "exactly one expert gave way");
        check(!evicted.empty() && evicted[0].first == 0 && evicted[0].second == cold,
              "the COLDEST expert gave way (coldest first)");
        check(res[(size_t) cold] == strata::core::kNotResident, "the cold expert is gone from the cache");
        check(res[(size_t) hot] == 20, "the hotter expert was moved into the cold one's slot to stay");
        c.close();
    }

    // ---- 2b. a give whose wait fails after the cut: the next one frees the chunks, after the card's table ----
    {
        strata::core::ExpertCache c;
        std::string err;
        open_vmm(c, err);
        strata::core::VmmRange* r = c.vmm_range();
        std::vector<int32_t> res = residency();
        std::vector<float> h = heat();
        std::vector<std::pair<int32_t, int32_t>> prof;
        res[3] = 15;   // the slot given up holds an expert
        int syncs = 0, uploads = 0;
        bool mapped_at_upload = false;
        strata::program::VramPlumbing plumb;
        plumb.synced = [&] { return ++syncs != 2; };   // (the wait after the cut fails once)
        plumb.residency_uploaded = [&] { ++uploads; mapped_at_upload = r->mapped(15); return true; };
        plumb.blob_bytes = [](int64_t) { return kBlob; };
        plumb.log = [](std::string) {};
        int64_t lo = 16, top = 16;
        strata::program::ExpertVramEvictable ev(c, 0, 0, kExpert, 0, kLayers, &res, &h, &prof, plumb, &lo, &top, "gv CUDA0");
        const auto quiet = saguaro::mem::QuietPoint::decode_step_end;
        check(ev.release(saguaro::mem::Where::device, 0, (size_t) kBlob, quiet) == 0, "the failed wait gives nothing");
        check(lo == 15 && r->mapped(15), "the slot is cut and its chunk still mapped");
        check(ev.release(saguaro::mem::Where::device, 0, (size_t) kBlob, quiet) == (size_t) kBlob, "the next give frees it");
        check(lo == 15 && !r->mapped(15), "without cutting another slot");
        check(uploads == 1 && mapped_at_upload, "the card's table was uploaded before the chunk left");
        c.close();
    }

    // ---- 3. release / offer round trip keeps the bytes, and the take-back refills (D-008) -----------
    {
        strata::core::ExpertCache c;
        std::string err;
        open_vmm(c, err);
        strata::core::VmmRange* r = c.vmm_range();
        const int64_t mapped0 = r->mapped_count();
        check(mapped0 == kSlots, "every chunk is mapped at open");

        std::vector<int32_t> res = residency();
        std::vector<float> h = heat();
        // The profile's two hottest experts (hottest first): the take-back refills with them.
        std::vector<std::pair<int32_t, int32_t>> prof = {{0, 5}, {1, 7}};
        const size_t e0 = (size_t) (0 * kExpert + 5), e1 = (size_t) (1 * kExpert + 7);

        // A chunk queue: what the give frees, the offer maps back (the engine's slot budget is this queue).
        std::vector<strata::core::VmmChunk> q;
        std::vector<std::string> lines;
        int uploads = 0;
        strata::program::VramPlumbing plumb;
        plumb.chunk_give = [&](int, strata::core::VmmChunk hh) { q.push_back(hh); };
        plumb.chunk_take = [&](int, int64_t want) {
            std::vector<strata::core::VmmChunk> out;
            for (int64_t i = 0; i < want && !q.empty(); ++i) { out.push_back(q.back()); q.pop_back(); }
            return out;
        };
        plumb.synced = [] { return true; };
        plumb.residency_uploaded = [&uploads] { ++uploads; return true; };
        plumb.blob_bytes = [](int64_t) { return kBlob; };
        // The take-back's source: one host blob every (layer, expert) reads from (the engine's srcp->blob_stable).
        std::vector<uint8_t> blob((size_t) kBlob, 0xAB);
        plumb.blob_stable = [&](int64_t, int64_t) -> const uint8_t* { return blob.data(); };
        plumb.log = [&](std::string s) { lines.push_back(std::move(s)); };

        int64_t lo = kSlots, top = kSlots;
        strata::program::ExpertVramEvictable ev(c, 0, /*staging_slots*/ 0, kExpert, 0, kLayers, &res, &h, &prof,
                                                plumb, &lo, &top, "gv CUDA0");

        const size_t give_b = (size_t) (8 * kBlob);
        check(ev.release(saguaro::mem::Where::device, 0, give_b, saguaro::mem::QuietPoint::decode_step_end) == give_b,
              "8 chunks given");
        check(r->mapped_count() == mapped0 - 8, "8 chunks came back to the driver");
        check((int64_t) q.size() == 8, "the 8 chunks are the budget's to hand back");

        ev.offer(saguaro::mem::Where::device, 0, give_b);
        check(r->mapped_count() == mapped0, "the round trip kept the bytes");
        check(q.empty(), "the budget handed every chunk back");
        // The take-back refilled the completed slots with the profile's hottest experts it did not hold:
        // slot 24 <- (0, 5), slot 25 <- (1, 7), and the residency mirror says so AFTER the copies landed.
        check(res[e0] == 24, "the take-back refilled the first profile expert into the first completed slot");
        check(res[e1] == 25, "the take-back refilled the second profile expert into the next slot");
        check(uploads == 2, "the residency mirror was uploaded once for the give's move and once after the "
                            "refills landed");
        check(!lines.empty() && lines.back().find("slots refilled from the profile") != std::string::npos,
              "the take-back logged the refill, as the engine's take_back did");
        c.close();
    }

    // ---- 3b. the take-back's reader-fence hold (PLAN-relief-fence-fix-142) ---------------------------
    // The take-back latches a source blob and issues a cudaMemcpyAsync that lands later, on the give-way's
    // thread - which is not the only thread a K/V grow's relief can run on.  The class takes one AsyncHold per
    // refill through VramPlumbing::mark_reads, BEFORE blob_stable, and drops them only once plumbing_.synced
    // has landed the copies, so a relief flipping the source's offsets in that window waits for the DMA instead
    // of discarding under it.  Pinned here through the fence itself: the hold must still be up when the sync
    // runs, and gone once it has returned.
    {
        strata::core::ExpertCache c;
        std::string err;
        open_vmm(c, err);
        strata::core::VmmRange* r = c.vmm_range();
        const int64_t mapped0 = r->mapped_count();

        std::vector<int32_t> res = residency();
        std::vector<float> h = heat();
        std::vector<std::pair<int32_t, int32_t>> profile = {{0, 5}, {1, 7}};

        std::vector<strata::core::VmmChunk> q;
        strata::program::VramPlumbing plumb;
        plumb.chunk_give = [&](int, strata::core::VmmChunk hh) { q.push_back(hh); };
        plumb.chunk_take = [&](int, int64_t want) {
            std::vector<strata::core::VmmChunk> out;
            for (int64_t i = 0; i < want && !q.empty(); ++i) { out.push_back(q.back()); q.pop_back(); }
            return out;
        };
        plumb.residency_uploaded = [] { return true; };
        plumb.blob_bytes = [](int64_t) { return kBlob; };
        std::vector<uint8_t> blob((size_t) kBlob, 0xAB);
        plumb.blob_stable = [&](int64_t, int64_t) -> const uint8_t* { return blob.data(); };
        // The engine wires this to srcp->mark_reads_async(); here it is the process-wide fence's own hold, so
        // the test can ask the fence whether one is still up.
        std::vector<uint64_t> held_epochs;
        plumb.mark_reads = [&] {
            strata::core::reader_fence::AsyncHold h = strata::core::reader_fence::global().hold_async();
            held_epochs.push_back(h.epoch());
            return h;
        };
        // The sync runs AFTER the copies were queued and BEFORE the holds drop: the fence must still report a
        // hold from before the epoch the next relief would open.
        bool busy_at_sync = false;
        plumb.synced = [&] {
            busy_at_sync = !held_epochs.empty() &&
                           !strata::core::reader_fence::global().wait_quiet(held_epochs.front() + 1, 0);
            return true;
        };
        plumb.log = [](std::string) {};

        int64_t lo = kSlots, top = kSlots;
        strata::program::ExpertVramEvictable ev(c, 0, /*staging_slots*/ 0, kExpert, 0, kLayers, &res, &h, &profile,
                                                plumb, &lo, &top, "gv CUDA0");
        const size_t give_b = (size_t) (8 * kBlob);
        check(ev.release(saguaro::mem::Where::device, 0, give_b,
                         saguaro::mem::QuietPoint::decode_step_end) == give_b, "3b: 8 chunks given");
        ev.offer(saguaro::mem::Where::device, 0, give_b);
        check(r->mapped_count() == mapped0, "3b: the round trip kept the bytes");
        check(held_epochs.size() == 2, "3b: one hold per refilled slot, taken through the plumbing hook");
        check(busy_at_sync, "3b: the hold was still up when the sync ran (the copies had not landed yet)");
        check(strata::core::reader_fence::global().wait_quiet(held_epochs.front() + 1, 0),
              "3b: the holds dropped once the sync had landed the copies");
        c.close();
    }

    // ---- 4. the RAM tier evictable gives back above its floor (MEM-7 rank 5) ------------------------
    {
        // The tier: 10 GiB held, pinned at 12 GiB, floor 4 GiB.  relieve / restore stand in for the source's
        // relieve_ram_floor / restore_resident (the policy's arithmetic is strata/core's, pinned by take_back_test).
        uint64_t live = 10ull << 30, target = 12ull << 30;
        const uint64_t floor_b = 4ull << 30;
        std::vector<std::string> lines;
        strata::program::RamPlumbing plumb;
        plumb.live_bytes = [&live] { return live; };
        plumb.target_bytes = [&target] { return target; };
        plumb.relieve = [&](uint64_t ask) {
            const uint64_t got = ask < live - floor_b ? ask : live - floor_b;
            live -= got;
            return got;
        };
        plumb.restore = [&](uint64_t ask) {
            const uint64_t got = ask < target - live ? ask : target - live;
            live += got;
            return got;
        };
        plumb.log = [&](std::string s) { lines.push_back(std::move(s)); };

        strata::program::ExpertRamEvictable ev(0, floor_b, plumb);
        check(ev.owner() == saguaro::mem::Owner::experts, "the RAM tier's ledger tag is Owner::experts");
        check(ev.rank() == 5, "the rank is expert_ram_tier's (5), read from the table");
        check(ev.releasable(saguaro::mem::Where::device, 0) == 0, "the VRAM where is not the RAM tier's");
        check(ev.releasable(saguaro::mem::Where::host_pinned, saguaro::mem::kNoDevice) == (size_t) (live - floor_b),
              "releasable is the bytes above the tier's floor");

        // An ask bigger than what is above the floor gives down TO the floor, never past it.
        const uint64_t live0 = live;
        const size_t given = ev.release(saguaro::mem::Where::host_pinned, 0, (size_t) (8ull << 30),
                                        saguaro::mem::QuietPoint::decode_step_end);
        check(given == (size_t) (live0 - floor_b), "the tier gave everything above its floor (6 GiB)");
        check(live == floor_b, "the tier stopped AT its floor");
        check(ev.releasable(saguaro::mem::Where::host_pinned, 0) == 0, "nothing more to give at the floor");
        check(!lines.empty() && lines.back().find("gave") != std::string::npos,
              "the give logged, as the tier's give-way did");

        // Room is back: the take-back grows the tier toward its target, rate-limited by the ask.
        ev.offer(saguaro::mem::Where::host_pinned, 0, (size_t) (8ull << 30));
        check(live == target, "the offer grew the tier back to its target");
    }

    std::printf("evict_experts_test: PASS (%d checks)\n", checks);
    return 0;
}