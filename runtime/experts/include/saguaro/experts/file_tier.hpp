// runtime/experts/include/saguaro/experts/file_tier.hpp - the experts on the drive: direct reads into a cache whose size
// is fixed at the start.
//
// QFN's file tier (engines/qfn/src/core/expert_source.cpp: claim_stage, claim_todo, prefetch_begin, wait_landed,
// open_direct, set_ssd_expert_cache).  QFN's stage buffers grow on demand and its page cache is bounded by dropping
// pages; here both are one block of slots, so the memory plan's number is the number.
#pragma once

#include "saguaro/experts/host_mem.hpp"
#include "saguaro/experts/source.hpp"

#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace saguaro::experts {

struct FileOptions {
    uint64_t cache_bytes = 0;   ///< the cache; whole slots of the largest expert's size
    int threads = 4;            ///< readers; each keeps many requests in flight (QFN's prefetch_begin: 4)
    bool direct = true;         ///< read past the page cache where the file system can
    bool keep_pages = false;    ///< read through the page cache and leave the pages there (RAM the system takes back at need)
    bool pin = false;           ///< the cache's slots are read by a card's copies
    int node = -1;
    long wait_ms = 10000;       ///< a request finds every slot in use: how long it waits for one
};

/// A cache slot, and the slots `cache_bytes` gives: what the plan books is what open() takes.
inline uint64_t file_slot_bytes(const ExpertLayout& x) { return (x.max_blob() + kPage - 1) / kPage * kPage; }
inline uint64_t file_slots(const ExpertLayout& x, uint64_t cache_bytes) {
    const uint64_t one = file_slot_bytes(x), all = (uint64_t) (x.n_layers() * x.n_expert);
    return one == 0 ? 0 : cache_bytes / one < all ? cache_bytes / one : all;
}

class FileTier {
public:
    FileTier(const ExpertLayout& layout, HostMem& mem) : layout_(layout), mem_(mem) {}
    ~FileTier() { close(); }
    FileTier(const FileTier&) = delete;
    FileTier& operator=(const FileTier&) = delete;

    /// Opens the files, checks the layout against their sizes and takes the cache's memory.
    bool open(const FileOptions& o, std::string& err);
    void close();
    void stop();

    /// Whole experts straight into the caller's memory, past the cache.
    bool read(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n, std::string& err);

    /// Takes a slot for the expert and queues its read unless it is there already; the slot stays until unuse().
    /// -1 with `err`: no slot came free, or stopped.
    int32_t use(int64_t layer, int64_t expert, std::string& err);
    void unuse(int32_t slot);
    /// Queues a read ahead if a slot is free right now.
    void ahead(int64_t layer, int64_t expert);
    enum class State : uint8_t { reading, ready, failed };
    State state(int32_t slot) const;
    /// Waits until one of `slots` (-1: passed over) is no longer being read.  False: stopped.
    bool wait_any(const std::vector<int32_t>& slots) const;
    const uint8_t* data(int32_t slot) const { return base_ + (uint64_t) slot * slot_bytes_; }
    std::string why(int32_t slot) const;   ///< a failed slot's reason

    int32_t slots() const { return (int32_t) slot_.size(); }
    uint64_t bytes() const { return (uint64_t) slot_.size() * slot_bytes_; }
    bool direct() const { return !direct_.empty(); }
    bool pinned() const { return pinned_; }
    bool stopped() const;
    const std::string& note() const { return note_; }
    void add_stats(SourceStats& s) const;

private:
    struct Slot {
        int64_t key = -1;
        State state = State::ready;
        bool started = false;      // a reader has taken it from a queue
        int32_t users = 0;
        bool ahead = false;        // read ahead and not asked for yet
        uint64_t used = 0;
        std::string err;
    };
    int32_t claim(int64_t key, bool ahead, bool& fill);   // mu_ held
    void work();
    size_t threads_n() const { return (size_t) (o_.threads > 1 ? o_.threads : 1); }
    bool read_plain(int64_t layer, int64_t expert, uint8_t* dst, std::string& err) const;

    const ExpertLayout& layout_;
    HostMem& mem_;
    FileOptions o_;
    std::vector<intptr_t> fd_, direct_;
    uint8_t* base_ = nullptr;
    uint64_t slot_bytes_ = 0;
    bool pinned_ = false, stop_ = false;
    std::string note_;

    mutable std::mutex mu_;
    mutable std::condition_variable landed_, free_, queued_;
    std::vector<Slot> slot_;
    std::unordered_map<int64_t, int32_t> of_;
    std::deque<int32_t> demand_, ahead_;
    std::vector<std::thread> threads_;
    uint64_t tick_ = 0;
    SourceStats st_;
};

}  // namespace saguaro::experts
