// engines/qfn/src/program/evict_ple_cache.hpp - p3-evict-ple-pagecache: the PLE rows (MEM-7 rank 4)
// and the weight files' page cache (rank 2) as Evictables (ref/ARCH-saguaro.md 5.3; SPEC MEM-7;
// D-002; P3-BREAKDOWN's p3-evict-ple-pagecache line).
//
// Two of the give-way table's holders, adapters over the engine's own bytes:
//   * PleRows (rank ple_rows, Owner::ple): the --ple-io ram table (saguaro_qfn/core/ple_auto.hpp's ram
//     arm; generate.cpp's load region ~G:7982-8083) is closed and reopened mapped and locked at
//     start, every row resident - but a row can also be read from the table file's path on demand
//     (the mode moves where the bytes are read from, never what they are), so the resident rows
//     beyond what --ple-io auto needs to stay correct can be dropped to the file path and read
//     back.  What auto needs is the engine's figure at load: on Metal it is the decode window's
//     bytes (strata::metal_engine::ple_auto_window_bytes, declared at G:207, counted with the tier
//     at G:8122 - the window the locked table must never sit over); elsewhere the auto rule's room
//     arithmetic (ple_auto.hpp's decide).  The adapter holds the arithmetic; the engine sets the
//     figures when it wires the table (nothing calls release in this job).
//   * WeightPageCache (rank page_cache, Owner::weights): the weight/expert files the engine mmaps
//     or reads.  The page cache is the OS's, not the engine's - but it can be asked: releasable is
//     the resident bytes over the registered ranges (mincore), release is
//     posix_fadvise(POSIX_FADV_DONTNEED) over the file ranges (Linux); on macOS/Windows the
//     platform layer is a no-op that says so (the OS reclaims the cache itself - the rank gives
//     nothing there).
//
// The ranks are read from the compiled table (saguaro::config::kGiveWayOrder), never retyped
// (D-002: "a test pins the order"; MEM-7: "changing it needs Ken").  Every OS contact goes through
// PageHooks, so the CPU test (evict_ple_cache_test.cpp) drives the arithmetic with fakes and the
// real layer (system_page_hooks, evict_ple_cache.cpp) is the only OS-facing code.  The registry at
// the bottom is where p3-grow-path finds both (add_to hands them to the Broker); nothing calls
// release in this job - the engine's load region sets the figures when the files are mapped, and
// the Broker's walk (broker.hpp's give_through_table) is release's only caller once they are.
//
// CPU only: no model, no card, no engine (the broker_test pattern).
#pragma once

#include "saguaro/mem/broker.hpp"   // Evictable, Owner, Where, QuietPoint, Broker (runtime/mem)

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::program {

// The give-way rank of a table id, read from the compiled table (D-002), never retyped.  An unknown
// id answers -1: no table step carries it, so the evictable is never given through - the safe
// direction (a wrong rank would give at the wrong moment).
inline saguaro::mem::GiveRank give_rank(std::string_view id) {
    for (const saguaro::config::GiveWayStep& step : saguaro::config::kGiveWayOrder)
        if (id == step.id) return step.rank;
    return -1;
}

// One file range the engine has mapped or read: a weight/expert shard, the PLE table file.  `base`
// is the mapping the resident read (mincore) takes - null when the range is read without a mapping
// (then it contributes no resident bytes).  offset/length are the file's byte range the DONTNEED
// takes.
struct FileRange {
    int fd = -1;
    std::string path;
    uint64_t offset = 0;
    uint64_t length = 0;
    const void* base = nullptr;
};

// The platform hooks: every OS contact of the two evictables goes through one, so the CPU test
// drives the arithmetic with fakes and the real layer (system_page_hooks, evict_ple_cache.cpp) is
// the only OS-facing code.  An unset hook answers 0/false: an unwired evictable gives nothing.
struct PageHooks {
    // The resident bytes of the mapping [base, base + length): mincore over its pages (Linux).
    // 0 where the platform has no such read (macOS/Windows: the rank gives nothing, said once).
    std::function<size_t(const void* base, size_t length)> resident;
    // Drop the file cache of [offset, offset + length) of fd: posix_fadvise(POSIX_FADV_DONTNEED)
    // (Linux).  False where the platform cannot drop (macOS/Windows: the no-op that says so) or the
    // call failed - the bytes are then NOT given and the evictable keeps them counted.
    std::function<bool(int fd, uint64_t offset, uint64_t length)> drop;
};

// The real platform layer (evict_ple_cache.cpp): Linux mincore + posix_fadvise(DONTNEED);
// macOS/Windows the no-op that says so - one note on the first drop, then silent.
PageHooks system_page_hooks();

// MEM-7 rank 4 (ple_rows), Owner::ple (Q17): the --ple-io ram table's rows.
//
// releasable is the arithmetic: the resident rows beyond `keep_rows`, in the format's row bytes.
// release drops the TAIL rows (the highest indices - the munmap end; which end drops changes
// nothing, the read-back path re-reads whatever row it needs from the file path) down to `want`
// bytes - whole rows, rounded up (a row is the unit the file path reads back; the Broker caps what
// it takes, broker.hpp's give_through_table) - with one hook call over the table file's byte
// range, and counts the rows given only when the platform says the drop ran.  cost_per_byte is the
// file re-read's 1.0: cost only breaks ties inside a rank (MEM-7) and this rank has the one
// holder.
//
// The figures the engine sets at load (nothing sets them in this job): the table's rows and row
// bytes (set_table - ram locks the whole table, so every row starts resident), what --ple-io auto
// needs to stay correct (set_keep_rows; on Metal the decode window's bytes over the row bytes -
// ple_auto_window_bytes(), G:207 - elsewhere the auto rule's room arithmetic), and the table file
// (set_table_file: the fd + path the drop and the read-back take).
class PleRows : public saguaro::mem::Evictable {
public:
    saguaro::mem::Owner owner() const override { return saguaro::mem::Owner::ple; }
    saguaro::mem::GiveRank rank() const override { return give_rank("ple_rows"); }

    // The droppable bytes: (resident - keep) x row_bytes, 0 when nothing is beyond the keep.  The
    // figure answers on the host's slots - the locked table is host RAM, Metal counts it once
    // (unified); a device slot is answered 0 (the table is not there).
    size_t releasable(saguaro::mem::Where where, int dev) const override;

    double cost_per_byte() const override { return 1.0; }

    size_t release(saguaro::mem::Where where, int dev, size_t want,
                   saguaro::mem::QuietPoint) override;

    // ---- the engine's wiring (the load region; nothing calls these in this job) -------------------

    // The table's shape: rows x row_bytes.  ram locks the whole table, so every row starts resident.
    void set_table(uint64_t rows, uint64_t row_bytes) {
        rows_ = rows;
        row_bytes_ = row_bytes;
        resident_rows_ = rows;
    }
    void set_resident_rows(uint64_t n) { resident_rows_ = n; }
    // What --ple-io auto needs to stay correct, in rows: on Metal the decode window's bytes over the
    // row bytes (ple_auto_window_bytes(), G:207), elsewhere the auto rule's figure.
    void set_keep_rows(uint64_t n) { keep_rows_ = n; }
    // The table file: the fd + path the drop (and the read-back) take.
    void set_table_file(int fd, std::string path) { fd_ = fd; path_ = std::move(path); }
    void set_hooks(PageHooks hooks) { hooks_ = std::move(hooks); }

    // The figures back (the test's and the log's).
    uint64_t resident_rows() const { return resident_rows_; }
    uint64_t keep_rows() const { return keep_rows_; }
    uint64_t row_bytes() const { return row_bytes_; }

private:
    uint64_t rows_ = 0;
    uint64_t row_bytes_ = 0;
    uint64_t resident_rows_ = 0;
    uint64_t keep_rows_ = 0;
    int fd_ = -1;
    std::string path_;
    PageHooks hooks_;
};

// MEM-7 rank 2 (page_cache), Owner::weights: the page cache of the weight/expert files.
//
// The engine mmaps or reads the model's weight and expert files and the OS keeps their pages in the
// page cache.  The cache is the OS's, not the engine's - but it can be asked: releasable is the
// resident bytes over the registered ranges (the mincore hook), release walks the ranges in order
// and DONTNEEDs each one that contributes (the whole range - the file range is the unit the engine
// registered and the unit DONTNEED takes), until `want` is answered; the count is capped at the
// ask.  A range whose drop the platform refuses (macOS/Windows' no-op that says so, a failed
// fadvise) gives nothing and the walk moves on.  On macOS/Windows the rank gives nothing at all,
// said once (the OS reclaims the cache itself).
//
// Owner::weights covers both file kinds: the rank decides the give order, the owner tags the bytes
// for the Ledger's counters (MEM-1); the expert files' cache is tagged weights here too - the
// engine's expert bytes own their own ranks (5, 7), the file cache is rank 2's.
class WeightPageCache : public saguaro::mem::Evictable {
public:
    saguaro::mem::Owner owner() const override { return saguaro::mem::Owner::weights; }
    saguaro::mem::GiveRank rank() const override { return give_rank("page_cache"); }

    // The resident bytes over the mapped ranges.  The figure answers on the host's slots (the page
    // cache is host memory; Metal counts it once, unified); a device slot is answered 0.
    size_t releasable(saguaro::mem::Where where, int dev) const override;

    double cost_per_byte() const override { return 1.0; }

    size_t release(saguaro::mem::Where where, int dev, size_t want,
                   saguaro::mem::QuietPoint) override;

    // The engine's wiring: one range per mmapped/read file (nothing calls these in this job).
    void add_range(FileRange range) { ranges_.push_back(std::move(range)); }
    void set_hooks(PageHooks hooks) { hooks_ = std::move(hooks); }

    size_t range_count() const { return ranges_.size(); }

private:
    std::vector<FileRange> ranges_;
    PageHooks hooks_;
};

// The registry p3-grow-path finds (plan item 2): one process-wide holder of the two evictables.
// grow-path adds them to the Broker when it wires the grow path (add_to); nothing calls release in
// this job - the engine's load region sets the figures (PleRows' table and keep, the page cache's
// ranges, the platform hooks - system_page_hooks on Linux) when the files are mapped, and the
// Broker's walk is release's only caller once they are.  The Broker holds the evictables by
// pointer, so the registry must outlive it: the process-wide instance is a function-local static
// (evict_registry), the test's and any other caller's a plain member.
class EvictRegistry {
public:
    PleRows& ple_rows() { return ple_; }
    WeightPageCache& page_cache() { return page_; }

    // Hands both to the Broker (the pointers it holds are this registry's members').
    void add_to(saguaro::mem::Broker& broker) {
        broker.add(&ple_);
        broker.add(&page_);
    }

private:
    PleRows ple_;
    WeightPageCache page_;
};

// The one registry (process-wide; thread-safe init, C++11's function-local static).
EvictRegistry& evict_registry();

}  // namespace strata::program