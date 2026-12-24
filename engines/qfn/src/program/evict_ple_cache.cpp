// engines/qfn/src/program/evict_ple_cache.cpp - p3-evict-ple-pagecache: the two evictables'
// arithmetic, the platform layer and the registry (the declarations and the why are in
// evict_ple_cache.hpp).
//
// The platform layer (system_page_hooks): Linux - mincore over the mapped ranges (the page cache's
// resident bytes) and posix_fadvise(POSIX_FADV_DONTNEED) (the drop).  macOS/Windows - the no-op
// that says so: the page cache is the OS's there, there is no engine-side drop and the OS reclaims
// the cache itself, so MEM-7 rank 2 gives nothing; one note on the first drop, then silent (the
// Broker's walk asks every grow, and a line per grow would bury the log).
//
// CPU only: no model, no card, no engine.
#include "evict_ple_cache.hpp"

#include <cstdio>
#include <mutex>

#if defined(__linux__)
#include <fcntl.h>     // posix_fadvise, POSIX_FADV_DONTNEED
#include <sys/mman.h>  // mincore
#include <unistd.h>    // sysconf(_SC_PAGESIZE)
#include <vector>
#endif

namespace strata::program {

// ---- PleRows (MEM-7 rank 4, Owner::ple) ----------------------------------------------------------

size_t PleRows::releasable(saguaro::mem::Where where, int dev) const {
    (void) dev;
    // The locked table is host RAM (host_pinned); Metal counts it once (unified).  A device slot
    // has no table: 0.
    if (where == saguaro::mem::Where::device) return 0;
    if (row_bytes_ == 0) return 0;
    const uint64_t beyond = resident_rows_ > keep_rows_ ? resident_rows_ - keep_rows_ : 0;
    return static_cast<size_t>(beyond * row_bytes_);
}

size_t PleRows::release(saguaro::mem::Where where, int dev, size_t want,
                        saguaro::mem::QuietPoint) {
    if (want == 0 || row_bytes_ == 0) return 0;
    const size_t avail = releasable(where, dev);
    if (avail == 0) return 0;
    const size_t take = want < avail ? want : avail;
    // Whole rows, rounded up: a row is the unit the file path reads back, and the Broker caps what
    // it takes (broker.hpp's give_through_table), so rounding up never over-gives into the log.
    uint64_t drop_rows = (static_cast<uint64_t>(take) + row_bytes_ - 1) / row_bytes_;
    const uint64_t beyond = resident_rows_ - keep_rows_;   // == avail / row_bytes_, exact
    if (drop_rows > beyond) drop_rows = beyond;
    // The tail rows drop: [resident - drop_rows, resident) - the munmap end.  One hook call over
    // the table file's byte range; the read-back is the engine's file path (the mode moves where
    // the bytes are read from, never what they are).
    const uint64_t lo = resident_rows_ - drop_rows;
    if (!hooks_.drop || !hooks_.drop(fd_, lo * row_bytes_, drop_rows * row_bytes_)) return 0;
    resident_rows_ = lo;
    return static_cast<size_t>(drop_rows * row_bytes_);
}

// ---- WeightPageCache (MEM-7 rank 2, Owner::weights) ----------------------------------------------

size_t WeightPageCache::releasable(saguaro::mem::Where where, int dev) const {
    (void) dev;
    // The page cache is host memory (host_pageable); Metal counts it once (unified).  A device slot
    // has no page cache: 0.
    if (where == saguaro::mem::Where::device) return 0;
    if (!hooks_.resident) return 0;
    size_t n = 0;
    for (const FileRange& r : ranges_) {
        if (r.base == nullptr) continue;   // read without a mapping: no resident read
        n += hooks_.resident(r.base, r.length);
    }
    return n;
}

size_t WeightPageCache::release(saguaro::mem::Where where, int dev, size_t want,
                                saguaro::mem::QuietPoint) {
    (void) dev;
    if (want == 0) return 0;
    // A device slot has no page cache: the same filter releasable answers (the walk only gets here
    // through the table, but the figure must not leak across slots).
    if (where == saguaro::mem::Where::device) return 0;
    size_t given = 0;
    for (const FileRange& r : ranges_) {
        if (given >= want) break;
        if (r.base == nullptr || !hooks_.resident) continue;
        const size_t resident = hooks_.resident(r.base, r.length);
        if (resident == 0) continue;
        // The whole range is DONTNEEDed - the file range is the unit the engine registered and the
        // unit DONTNEED takes.  A refused drop (macOS/Windows' no-op, a failed fadvise) gives
        // nothing and the walk moves on.  The count is capped at the ask: the Broker's bookkeeping
        // and the log line's bytes name the ask's share (MEM-7's one line per give).
        if (!hooks_.drop || !hooks_.drop(r.fd, r.offset, r.length)) continue;
        const size_t take = resident < want - given ? resident : want - given;
        given += take;
    }
    return given;
}

// ---- the platform layer ---------------------------------------------------------------------------

PageHooks system_page_hooks() {
    PageHooks hooks;
#if defined(__linux__)
    // mincore over the page-aligned span of the mapping: the resident pages' count x the page size.
    // A mapping is page-aligned by construction (mmap); the span is aligned out to whole pages.
    hooks.resident = [](const void* base, size_t length) -> size_t {
        if (base == nullptr || length == 0) return 0;
        const long ps = sysconf(_SC_PAGESIZE);
        if (ps <= 0) return 0;
        const size_t page = static_cast<size_t>(ps);
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base) & ~static_cast<uintptr_t>(page - 1);
        const uintptr_t hi =
            (reinterpret_cast<uintptr_t>(base) + length + page - 1) & ~static_cast<uintptr_t>(page - 1);
        const size_t pages = (hi - lo) / page;
        std::vector<unsigned char> vec(pages);
        if (mincore(reinterpret_cast<void*>(lo), hi - lo, vec.data()) != 0) return 0;
        size_t resident = 0;
        for (const unsigned char flag : vec)
            if (flag & 1) resident += page;
        return resident;
    };
    hooks.drop = [](int fd, uint64_t offset, uint64_t length) -> bool {
        if (fd < 0 || length == 0) return false;
        return posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(length),
                             POSIX_FADV_DONTNEED) == 0;
    };
#else
    // macOS/Windows: the no-op that says so - one note on the first drop, then silent.
    hooks.resident = [](const void*, size_t) -> size_t { return 0; };
    hooks.drop = [](int, uint64_t, uint64_t) -> bool {
        static std::once_flag said;
        std::call_once(said, [] {
            std::fprintf(stderr,
                         "saguaro evict: the page cache's give is a no-op on this platform - the OS keeps "
                         "the weight files' cache and reclaims it itself; MEM-7 rank 2 gives nothing here\n");
        });
        return false;
    };
#endif
    return hooks;
}

// ---- the registry (plan item 2: where p3-grow-path finds both) -------------------------------------

EvictRegistry& evict_registry() {
    // Process-wide: the Broker holds the evictables by pointer, so the registry must outlive it.
    static EvictRegistry registry;
    return registry;
}

}  // namespace strata::program