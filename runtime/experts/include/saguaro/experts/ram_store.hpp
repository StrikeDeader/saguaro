// runtime/experts/include/saguaro/experts/ram_store.hpp - the experts kept in RAM, one arena a NUMA node.
//
// QFN's resident complement (engines/qfn/src/core/expert_source.cpp pin_cache_complement, relieve_ram_floor,
// take_back_worker, install_resident): the hottest experts first in the arena, a registered prefix the cards read
// directly, the coldest end given back first, and no byte given back or overwritten while a reader may be in it.
#pragma once

#include "saguaro/experts/host_mem.hpp"
#include "saguaro/experts/source.hpp"

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::experts {

struct RamOptions {
    uint64_t budget = 0;            ///< bytes at most
    uint64_t pin_bytes = 0;         ///< of them, how many a card may read directly (the hottest)
    std::vector<int> layer_node;    ///< each layer's NUMA node (its card's); empty: any
    int threads = 4;                ///< load() reads with this many
    long quiet_ms = 250;            ///< how long a give-way or a swap waits for readers (QFN's kFenceWaitMs)
};

class RamStore {
public:
    using Pair = std::pair<int32_t, int32_t>;
    /// Reads expert (layers[i], experts[i]) into dst[i]: the file tier's read.  Called from several threads.
    using ReadFn = std::function<bool(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                                      std::string& err)>;

    RamStore(const ExpertLayout& layout, HostMem& mem) : layout_(layout), mem_(mem) {}
    ~RamStore() { close(); }
    RamStore(const RamStore&) = delete;
    RamStore& operator=(const RamStore&) = delete;

    /// Takes `ranked` (hottest first) while the budget lasts and reads them in.  Less memory than asked for: the
    /// coldest are left out and note() says so.  False with `err` when a read failed or `stop` was set; the store is
    /// then empty and holds nothing.
    bool load(const std::vector<Pair>& ranked, const RamOptions& o, const ReadFn& read, const std::atomic<bool>& stop,
              std::string& err);
    void close();

    /// The expert's bytes, or null when it is not here.  Hold the fence() before asking and until the last read.
    const uint8_t* find(int64_t layer, int64_t expert, bool* pinned = nullptr) const;
    reader_fence::ReaderFence& fence() const { return fence_; }

    /// `in` takes `out`'s place (a card took `in`, or `in` got hotter); `src`: in's bytes, or null to read them.  Both
    /// layers' experts must be of one size.  False: nothing changed, or (a failed read) the place is empty.
    bool replace(Pair out, Pair in, const uint8_t* src, std::string& err);

    /// Gives back at least `want` bytes, coldest first, never the pinned part and never below `floor` bytes held.
    /// Returns the bytes that went back.  Experts a reader kept busy for quiet_ms are read from the file from then on;
    /// the next call gives their bytes back first, a take_back() before that serves them again without a read.
    uint64_t give_way(uint64_t want, uint64_t floor = 0);
    uint64_t can_give() const;
    /// Reads what was given back in again, hottest first, up to `room` bytes.
    uint64_t take_back(uint64_t room, std::string& err);

    uint64_t bytes() const { return held_.load(std::memory_order_relaxed); }   ///< of experts that can be served
    uint64_t pinned_bytes() const;
    int64_t count() const { return count_.load(std::memory_order_relaxed); }
    const std::string& note() const { return note_; }

private:
    struct Place {                 // one expert-sized piece of an arena, hottest first
        int arena = 0;
        uint64_t off = 0, span = 0;   // whole pages, so that a place can be given back alone
        int64_t key = -1;             // the expert in it, or the one that comes back to it
        // leaving: no longer found, readers may still be in it; gone: its pages went back; empty: its pages are held but
        // hold nothing (a failed read); moving: a swap or a take-back is writing it
        enum State : uint8_t { live, leaving, gone, empty, moving } state = live;
        uint64_t hidden = 0;          // leaving: the fence epoch its readers are older than
        bool other = false;           // leaving: a swap gave the place to another expert, the bytes are not that one's
    };
    struct Arena {
        int node = -1;
        uint8_t* p = nullptr;
        uint64_t bytes = 0, pinned = 0;
    };
    int64_t key_of(int64_t l, int64_t e) const { return l * layout_.n_expert + e; }
    uint64_t span_of(int64_t l) const { return (layout_.blob_bytes(l) + kPage - 1) / kPage * kPage; }
    uint8_t* at(const Place& p) const { return arenas_[(size_t) p.arena].p + p.off; }
    bool in_pinned(const Place& p) const { return p.off < arenas_[(size_t) p.arena].pinned; }
    uint64_t plan(const std::vector<Pair>& ranked, const RamOptions& o, uint64_t budget);
    bool fill(const std::atomic<bool>& stop, std::string& err);
    bool read_one(int64_t key, uint8_t* dst, std::string& err) const;
    void hide(int32_t i, Place::State to);   // mu_ held: no reader finds the place's expert from here on
    void show(int32_t i);                    // mu_ held
    bool coming(int64_t key) const;          // mu_ held: a replace() is bringing the expert in
    void came(int64_t key);                  // mu_ held
    uint64_t free_left();

    const ExpertLayout& layout_;
    HostMem& mem_;
    RamOptions o_;
    ReadFn read_;
    std::vector<Arena> arenas_;
    std::vector<Place> places_;
    std::vector<int64_t> coming_;               // the experts swaps under way bring in
    std::vector<std::atomic<int32_t>> where_;   // expert -> place, -1: not here
    std::atomic<uint64_t> held_{0};
    std::atomic<int64_t> count_{0};
    std::string note_;
    mutable std::mutex mu_;                     // every change of a place; readers never take it
    mutable reader_fence::ReaderFence fence_;
};

}  // namespace saguaro::experts
