// engines/qfn/src/program/evict_ple_cache_test.cpp - p3-evict-ple-pagecache's CPU test (plan item 3):
// the two evictables' releasable arithmetic on a fake table/file, and DONTNEED called on the right
// ranges through a fake platform hook (the broker_test pattern).  No GPU, no model, no engine, no
// temp file: every OS contact goes through PageHooks, so the test drives the real arithmetic
// (evict_ple_cache.hpp/.cpp) with fakes only - the ranks read from the compiled table (D-002), the
// PleRows' rows-beyond-the-keep arithmetic and its tail-row drops, the WeightPageCache's mincore
// sums and per-range DONTNEEDs, and the registry's add_to over the Broker (the table's order
// across the two ranks, the mem.give lines).  Run: ./evict_ple_cache_test
#include "evict_ple_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

namespace mem = saguaro::mem;
namespace ev = strata::program;
using mem::Owner;
using mem::QuietPoint;
using mem::Where;
using mem::Broker;

// One drop call the fake platform hook recorded.
struct DropCall {
    int fd;
    uint64_t offset;
    uint64_t length;
};

// The fake platform: a resident figure per mapping (by base), every drop call recorded, and the
// fds the drop hook refuses.  The hooks capture `this`, so a FakePlatform outlives the evictable
// that uses it.
struct FakePlatform {
    std::map<const void*, size_t> resident;
    std::vector<DropCall> drops;
    std::vector<int> refuse;

    ev::PageHooks hooks() {
        ev::PageHooks h;
        h.resident = [this](const void* base, size_t) -> size_t {
            auto it = resident.find(base);
            return it == resident.end() ? 0 : it->second;
        };
        h.drop = [this](int fd, uint64_t offset, uint64_t length) -> bool {
            drops.push_back(DropCall{fd, offset, length});
            for (int r : refuse)
                if (r == fd) return false;
            return true;
        };
        return h;
    }

    bool dropped(int fd, uint64_t offset, uint64_t length) const {
        for (const DropCall& d : drops)
            if (d.fd == fd && d.offset == offset && d.length == length) return true;
        return false;
    }
};

constexpr uint64_t MB = 1ull << 20;

}  // namespace

int main() {
    {   // the ranks are the compiled table's (D-002), read never retyped: ple_rows is 4, page_cache
        // is 2 - the plan's two - and an unknown id matches no step
        check(ev::give_rank("ple_rows") == 4, "ple_rows reads rank 4 from the table");
        check(ev::give_rank("page_cache") == 2, "page_cache reads rank 2 from the table");
        check(ev::give_rank("no_such_step") == -1, "an unknown id matches no step");
        ev::PleRows ple;
        ev::WeightPageCache cache;
        check(ple.rank() == 4 && ple.owner() == Owner::ple, "PleRows: rank 4, Owner::ple (MEM-7, Q17)");
        check(cache.rank() == 2 && cache.owner() == Owner::weights,
              "WeightPageCache: rank 2, Owner::weights");
        check(ple.cost_per_byte() == 1.0 && cache.cost_per_byte() == 1.0,
              "the cost is the file re-read's 1.0 (ties inside a rank only, MEM-7)");
    }

    {   // PleRows' releasable arithmetic on a fake table: the resident rows beyond what
        // --ple-io auto needs, in the format's row bytes
        ev::PleRows ple;
        ple.set_table(1000, 90);   // 1000 rows of 90 bytes (the IQ4_NL row's size)
        check(ple.resident_rows() == 1000, "ram locks the whole table: every row starts resident");
        check(ple.releasable(Where::host_pinned, 0) == 1000 * 90, "nothing kept: all the rows are droppable");
        ple.set_keep_rows(400);
        check(ple.releasable(Where::host_pinned, 0) == 600 * 90,
              "releasable = the rows beyond the keep x the row bytes");
        check(ple.releasable(Where::host_pageable, 0) == 600 * 90, "the host's slots answer (the table is host RAM)");
        check(ple.releasable(Where::unified, 0) == 600 * 90, "Metal counts the table once (unified)");
        check(ple.releasable(Where::device, 0) == 0, "a device slot has no table: 0");
        ple.set_keep_rows(1000);
        check(ple.releasable(Where::host_pinned, 0) == 0, "nothing beyond the keep: 0");
        ple.set_keep_rows(2000);
        check(ple.releasable(Where::host_pinned, 0) == 0, "a keep past the table gives nothing (never wraps)");
        // the Metal wiring's shape: the keep is ple_auto_window_bytes()'s bytes over the row bytes
        const uint64_t window = 54000;   // the decode window's bytes (G:207)
        ev::PleRows mple;
        mple.set_table(1000, 90);
        mple.set_keep_rows(window / 90);
        check(mple.releasable(Where::unified, 0) == (1000 - window / 90) * 90,
              "the Metal keep: the window's rows stay resident");
    }

    {   // PleRows' release: the tail rows drop, whole rows rounded up, and DONTNEED is called on
        // the table file's right byte range
        FakePlatform fp;
        ev::PleRows ple;
        ple.set_table(1000, 90);
        ple.set_keep_rows(400);
        ple.set_table_file(7, "/models/qwen4/ple.iq4nl");
        ple.set_hooks(fp.hooks());
        check(ple.release(Where::host_pinned, 0, 0, QuietPoint::decode_step_end) == 0, "want 0: nothing");
        check(fp.drops.empty(), "want 0: no drop call");
        size_t got = ple.release(Where::host_pinned, 0, 900, QuietPoint::decode_step_end);
        check(got == 900, "the asked bytes are given");
        check(ple.resident_rows() == 990, "ten whole rows dropped");
        check(fp.drops.size() == 1 && fp.drops[0].fd == 7, "one drop call on the table file's fd");
        check(fp.dropped(7, 990 * 90, 10 * 90), "the range is the dropped rows' bytes, from the tail down");
        got = ple.release(Where::host_pinned, 0, 91, QuietPoint::layer_boundary);
        check(got == 180, "a partial row rounds up: a row is the unit the file path reads back");
        check(ple.resident_rows() == 988 && fp.dropped(7, 988 * 90, 2 * 90), "two more rows, the new tail");
        got = ple.release(Where::host_pinned, 0, static_cast<size_t>(-1), QuietPoint::encode_end);
        check(got == 588 * 90, "want past the droppable: capped at the droppable");
        check(ple.resident_rows() == 400 && fp.dropped(7, 400 * 90, 588 * 90), "the rows stop at the keep");
        check(ple.release(Where::host_pinned, 0, 90, QuietPoint::decode_step_end) == 0,
              "nothing beyond the keep any more: 0");
        check(fp.drops.size() == 3, "no drop call when there is nothing to give");
        check(ple.release(Where::device, 0, 90, QuietPoint::decode_step_end) == 0, "a device slot: 0");
        // the platform refuses: nothing is given, the rows stay counted
        fp.refuse.push_back(7);
        fp.drops.clear();
        ev::PleRows ple2;
        ple2.set_table(100, 90);
        ple2.set_table_file(7, "ple");
        ple2.set_hooks(fp.hooks());
        check(ple2.releasable(Where::host_pinned, 0) == 100 * 90, "the table is there");
        check(ple2.release(Where::host_pinned, 0, 90, QuietPoint::decode_step_end) == 0,
              "a refused drop gives nothing");
        check(ple2.resident_rows() == 100, "the rows stay counted when the platform refuses");
        check(fp.drops.size() == 1, "the refused call is still recorded");
        // unwired (no hooks): an inert evictable gives nothing
        ev::PleRows ple3;
        ple3.set_table(100, 90);
        check(ple3.release(Where::host_pinned, 0, 90, QuietPoint::decode_step_end) == 0, "unwired: nothing given");
    }

    {   // WeightPageCache: releasable is mincore over the mapped ranges, DONTNEED on the right
        // ranges, a refused range gives nothing and the walk moves on
        FakePlatform fp;
        char base_a, base_b;   // the fake mappings' bases (map keys; no real mincore here)
        ev::WeightPageCache cache;
        cache.add_range(ev::FileRange{3, "/models/qwen4/shard1.gguf", 0, MB, &base_a});
        cache.add_range(ev::FileRange{4, "/models/qwen4/shard2.gguf", MB, MB, &base_b});
        cache.add_range(ev::FileRange{5, "/models/qwen4/ple.iq4nl", 0, 4 * MB, nullptr});   // unmapped
        fp.resident[&base_a] = 300;
        fp.resident[&base_b] = 200;
        cache.set_hooks(fp.hooks());
        check(cache.range_count() == 3, "the ranges are registered");
        check(cache.releasable(Where::host_pageable, 0) == 500,
              "releasable = the resident bytes over the mapped ranges (the unmapped one contributes nothing)");
        check(cache.releasable(Where::unified, 0) == 500, "Metal: once (unified)");
        check(cache.releasable(Where::device, 0) == 0, "a device slot has no page cache: 0");
        size_t got = cache.release(Where::host_pageable, 0, 400, QuietPoint::decode_step_end);
        check(got == 400, "the ask is answered, capped at it");
        check(fp.drops.size() == 2, "the two contributing ranges DONTNEEDed, in order");
        check(fp.dropped(3, 0, MB) && fp.dropped(4, MB, MB), "each whole file range (the unit DONTNEED takes)");
        check(!fp.dropped(5, 0, 4 * MB), "the unmapped range is never asked");
        // a refused range gives nothing; the walk moves on
        FakePlatform fp2;
        char base_c;
        ev::WeightPageCache cache2;
        cache2.add_range(ev::FileRange{3, "shard1", 0, MB, &base_c});
        cache2.add_range(ev::FileRange{4, "shard2", 0, MB, &base_a});
        fp2.resident[&base_c] = 300;
        fp2.resident[&base_a] = 200;
        fp2.refuse.push_back(3);
        cache2.set_hooks(fp2.hooks());
        got = cache2.release(Where::host_pageable, 0, 1000, QuietPoint::decode_step_end);
        check(got == 200, "the refused range gives nothing; the next one's 200 are given");
        check(fp2.drops.size() == 2, "both ranges were asked");
        // nothing resident: no drop call, nothing given
        FakePlatform fp3;
        ev::WeightPageCache cache3;
        cache3.add_range(ev::FileRange{3, "shard1", 0, MB, &base_a});
        cache3.set_hooks(fp3.hooks());
        check(cache3.releasable(Where::host_pageable, 0) == 0, "no resident bytes: 0");
        check(cache3.release(Where::host_pageable, 0, 100, QuietPoint::encode_end) == 0, "nothing given");
        check(fp3.drops.empty(), "no drop call when nothing is resident");
        // unwired (no hooks) and empty: inert
        ev::WeightPageCache cache4;
        cache4.add_range(ev::FileRange{3, "shard1", 0, MB, &base_a});
        check(cache4.releasable(Where::host_pageable, 0) == 0, "unwired: 0");
        check(cache4.release(Where::host_pageable, 0, 100, QuietPoint::encode_end) == 0, "unwired: nothing given");
        ev::WeightPageCache cache5;
        check(cache5.releasable(Where::host_pageable, 0) == 0 && cache5.release(Where::host_pageable, 0, 100,
                                                                                QuietPoint::encode_end) == 0,
              "no ranges: nothing given");
        check(cache5.release(Where::device, 0, 100, QuietPoint::encode_end) == 0, "a device slot: 0");
    }

    {   // the registry (plan item 2): p3-grow-path finds both here; add_to hands them to the Broker,
        // and the table's order stands across the two ranks - rank 2 gives before rank 4
        check(&ev::evict_registry() == &ev::evict_registry(), "one process-wide registry");
        ev::EvictRegistry reg;
        FakePlatform fp;
        char base;
        reg.page_cache().add_range(ev::FileRange{3, "/models/qwen4/shard1.gguf", 0, MB, &base});
        fp.resident[&base] = 1000;
        reg.page_cache().set_hooks(fp.hooks());
        reg.ple_rows().set_table(100, 90);
        reg.ple_rows().set_table_file(7, "/models/qwen4/ple.iq4nl");
        reg.ple_rows().set_hooks(fp.hooks());
        uint64_t free_now = 0;
        Broker broker([&](Where, int) { return free_now; });
        reg.add_to(broker);
        check(broker.evictable_count() == 2, "both registered with the Broker");
        std::vector<std::string> lines;
        broker.set_log_sink([&](std::string_view s) { lines.push_back(std::string(s)); });
        mem::GrowResult g = broker.grow(9, Where::host_pinned, 0, 10000);
        check(g.outcome == mem::GrowOutcome::granted, "the table serves the grow (no refusal, MEM-5)");
        check(g.granted == 10000 && g.short_by == 0, "the whole ask is given");
        check(lines.size() == 2, "one line per give (MEM-7)");
        check(lines.size() == 2 && lines[0] == "mem.give{from_owner=weights,bytes=1000,for_conv=9,rank=2}",
              "rank 2 (page_cache) gives first");
        check(lines.size() == 2 && lines[1] == "mem.give{from_owner=ple,bytes=9000,for_conv=9,rank=4}",
              "rank 4 (ple_rows) after");
        check(fp.drops.size() == 2 && fp.drops[0].fd == 3 && fp.drops[1].fd == 7,
              "DONTNEED on the page-cache range, then the drop over the table file's rows");
        check(fp.dropped(7, 0, 9000), "the PLE drop is the whole table's byte range");
        // the free-bytes arm comes first: with room, nothing is given (ARCH 5.3)
        free_now = 100000;
        mem::GrowResult g2 = broker.grow(9, Where::host_pinned, 0, 1000);
        check(g2.outcome == mem::GrowOutcome::granted && g2.granted == 0 && fp.drops.size() == 2,
              "free bytes first: no give through the table");
    }

    std::printf("evict_ple_cache_test: %d checks OK\n", checks);
    return 0;
}