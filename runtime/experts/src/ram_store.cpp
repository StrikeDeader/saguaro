// runtime/experts/src/ram_store.cpp - see saguaro/experts/ram_store.hpp.
#include "saguaro/experts/ram_store.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>

namespace saguaro::experts {

namespace {
std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.2f GiB", (double) b / 1073741824.0);
    return t;
}
}  // namespace

// The places for `budget` bytes of `ranked`, hottest first, each layer's in its node's arena.  Returns their bytes.
uint64_t RamStore::plan(const std::vector<Pair>& ranked, const RamOptions& o, uint64_t budget) {
    arenas_.clear();
    places_.clear();
    std::vector<char> seen((size_t) (layout_.n_layers() * layout_.n_expert), 0);
    uint64_t total = 0;
    for (const Pair& pr : ranked) {
        const int64_t k = key_of(pr.first, pr.second);
        const uint64_t span = span_of(pr.first);
        if (seen[(size_t) k] || total + span > budget) continue;   // a smaller layer's expert may still fit
        seen[(size_t) k] = 1;
        const int node = o.layer_node.empty() ? -1 : o.layer_node[(size_t) pr.first];
        size_t a = 0;
        while (a < arenas_.size() && arenas_[a].node != node) ++a;
        if (a == arenas_.size()) {
            arenas_.emplace_back();
            arenas_.back().node = node;
        }
        Place p;
        p.arena = (int) a;
        p.off = arenas_[a].bytes;
        p.span = span;
        p.key = k;
        arenas_[a].bytes += span;
        places_.push_back(p);
        total += span;
    }
    return total;
}

bool RamStore::load(const std::vector<Pair>& ranked, const RamOptions& o, const ReadFn& read, const std::atomic<bool>& stop,
                    std::string& err) {
    close();
    for (const Pair& p : ranked)
        if (!layout_.holds(p.first, p.second)) { err = "the expert ranking names an expert the model does not have"; return false; }
    if (!o.layer_node.empty() && (int64_t) o.layer_node.size() != layout_.n_layers()) {
        err = "the expert RAM store needs one NUMA node for each layer";
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    o_ = o;
    read_ = read;
    note_.clear();
    where_ = std::vector<std::atomic<int32_t>>((size_t) (layout_.n_layers() * layout_.n_expert));
    for (std::atomic<int32_t>& w : where_) w.store(-1, std::memory_order_relaxed);
    const uint64_t wanted = plan(ranked, o, o.budget);
    // not enough memory: the coldest quarter stays on the drive, again and again until the rest fits
    for (uint64_t total = wanted; total > 0; total = plan(ranked, o, total / 4 * 3)) {
        bool ok = true;
        for (Arena& a : arenas_) {
            a.p = mem_.map(a.bytes, a.node, mem::Owner::experts);
            if (a.p == nullptr) { ok = false; break; }
        }
        if (ok) {
            if (total < wanted) note_ = "not enough free RAM for " + gib(wanted) + " of experts: " + gib(total) + " kept, the rest on the drive";
            break;
        }
        for (Arena& a : arenas_)
            if (a.p != nullptr) mem_.unmap(a.p);
    }
    if (places_.empty()) {
        if (wanted > 0) note_ = "not enough free RAM for any expert, all stay on the drive";
        arenas_.clear();
        return true;
    }
    if (!fill(stop, err)) {
        for (Arena& a : arenas_) mem_.unmap(a.p);
        arenas_.clear();
        places_.clear();
        return false;
    }
    // the hottest pin_bytes, cut between two experts: a copy that starts in the pinned part must end in it (#1250)
    std::vector<uint64_t> pin(arenas_.size(), 0);
    uint64_t sum = 0;
    for (const Place& p : places_) {
        if (sum + p.span > o.pin_bytes) break;
        sum += p.span;
        pin[(size_t) p.arena] = p.off + p.span;
    }
    for (size_t a = 0; a < arenas_.size(); ++a) {
        if (pin[a] == 0) continue;
        if (mem_.pin(arenas_[a].p, pin[a])) arenas_[a].pinned = pin[a];
        else note_ += (note_.empty() ? "" : "; ") + ("the driver refused to pin " + gib(pin[a]) + " of experts, they are copied first");
    }
    for (size_t i = 0; i < places_.size(); ++i) show((int32_t) i);
    return true;
}

// Every place read in, neighbours in the file together, on o_.threads threads.
bool RamStore::fill(const std::atomic<bool>& stop, std::string& err) {
    constexpr size_t kBatch = 16;   // QFN's (prefetch_begin)
    std::vector<int32_t> order(places_.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int32_t) i;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return places_[(size_t) a].key < places_[(size_t) b].key; });
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    std::mutex emu;
    auto work = [&] {
        while (!bad.load(std::memory_order_relaxed)) {
            const size_t from = next.fetch_add(kBatch);
            if (from >= order.size()) return;
            int32_t l[kBatch], e[kBatch];
            uint8_t* dst[kBatch];
            size_t n = 0;
            for (size_t i = from; i < std::min(from + kBatch, order.size()); ++i, ++n) {
                const Place& p = places_[(size_t) order[i]];
                l[n] = (int32_t) (p.key / layout_.n_expert);
                e[n] = (int32_t) (p.key % layout_.n_expert);
                dst[n] = at(p);
            }
            std::string why;
            const bool stopped = stop.load(std::memory_order_acquire);
            if (stopped || !read_(l, e, dst, n, why)) {
                std::lock_guard<std::mutex> g(emu);
                if (!bad.exchange(true)) err = stopped ? "stopped" : why;
                return;
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < std::max(1, o_.threads); ++t) th.emplace_back(work);
    work();
    for (std::thread& t : th) t.join();
    return !bad.load();
}

void RamStore::close() {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < places_.size(); ++i)
        if (places_[i].state == Place::live) hide((int32_t) i, Place::leaving);
    // a reader that is still in an arena keeps it: the memory then goes back with the HostMem
    if (!arenas_.empty() && fence_.wait_quiet(fence_.open_epoch(), 10000))
        for (Arena& a : arenas_) mem_.unmap(a.p);
    arenas_.clear();
    places_.clear();
}

const uint8_t* RamStore::find(int64_t layer, int64_t expert, bool* pinned) const {
    if (pinned != nullptr) *pinned = false;
    if (where_.empty() || !layout_.holds(layer, expert)) return nullptr;
    const int32_t i = where_[(size_t) key_of(layer, expert)].load(std::memory_order_acquire);
    if (i < 0) return nullptr;
    const Place& p = places_[(size_t) i];   // its arena, offset and size never change while the store is loaded
    if (pinned != nullptr) *pinned = in_pinned(p);
    return at(p);
}

void RamStore::hide(int32_t i, Place::State to) {
    Place& p = places_[(size_t) i];
    where_[(size_t) p.key].store(-1, std::memory_order_release);
    p.state = to;
    held_.fetch_sub(p.span, std::memory_order_relaxed);
    count_.fetch_sub(1, std::memory_order_relaxed);
}

void RamStore::show(int32_t i) {
    Place& p = places_[(size_t) i];
    p.state = Place::live;
    held_.fetch_add(p.span, std::memory_order_relaxed);
    count_.fetch_add(1, std::memory_order_relaxed);
    where_[(size_t) p.key].store(i, std::memory_order_release);
}

bool RamStore::read_one(int64_t key, uint8_t* dst, std::string& err) const {
    const int32_t l = (int32_t) (key / layout_.n_expert), e = (int32_t) (key % layout_.n_expert);
    return read_(&l, &e, &dst, 1, err);
}

bool RamStore::replace(Pair out, Pair in, const uint8_t* src, std::string& err) {
    if (!layout_.holds(out.first, out.second) || !layout_.holds(in.first, in.second)) { err = "not an expert of the model"; return false; }
    const int64_t kin = key_of(in.first, in.second), kout = key_of(out.first, out.second);
    int32_t i = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (places_.empty()) { err = "the RAM store is empty"; return false; }
        i = where_[(size_t) kout].load(std::memory_order_relaxed);
        if (i < 0) { err = "the expert to replace is not in RAM"; return false; }
        if (span_of(in.first) != places_[(size_t) i].span) { err = "the two experts differ in size"; return false; }
        for (const Place& p : places_)
            if (p.key == kin && (p.state == Place::live || p.state == Place::moving)) { err = "the expert is in RAM already"; return false; }
        if (coming(kin)) { err = "the expert is on its way into RAM already"; return false; }
        hide(i, Place::moving);
        coming_.push_back(kin);   // until the end no take_back() reads it in at its old place, and no other swap brings it
    }
    if (!fence_.wait_quiet(fence_.open_epoch(), o_.quiet_ms)) {
        std::lock_guard<std::mutex> lk(mu_);
        came(kin);
        show(i);   // nothing was written: the old expert is found again
        err = "a reader is still in the expert to replace";
        return false;
    }
    uint8_t* dst = at(places_[(size_t) i]);   // moving: this call's alone
    bool ok = true;
    if (src != nullptr) std::memcpy(dst, src, (size_t) layout_.blob_bytes(in.first));
    else ok = read_one(kin, dst, err);
    std::lock_guard<std::mutex> lk(mu_);
    came(kin);
    if (!ok) { places_[(size_t) i].state = Place::empty; return false; }   // take_back() reads the old one in again
    for (Place& p : places_)
        if (p.key == kin) p.key = kout, p.other = p.state == Place::leaving;   // `out` returns to the place `in` had
    places_[(size_t) i].key = kin;
    show(i);
    return true;
}

bool RamStore::coming(int64_t key) const { return std::find(coming_.begin(), coming_.end(), key) != coming_.end(); }

void RamStore::came(int64_t key) { coming_.erase(std::find(coming_.begin(), coming_.end(), key)); }

// The pages of places whose readers are done, whichever give-way hid them (QFN's discard_held).
uint64_t RamStore::free_left() {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t gave = 0, quiet = 0, busy = ~uint64_t{0};
    for (Place& p : places_) {
        const bool empty = p.state == Place::empty && !in_pinned(p);   // (nobody finds an empty place)
        if (!empty && (p.state != Place::leaving || p.hidden >= busy)) continue;
        if (!empty && p.hidden > quiet) {
            if (!fence_.wait_quiet(p.hidden, 0)) { busy = p.hidden; continue; }
            quiet = p.hidden;
        }
        if (!mem_.discard(at(p), p.span)) continue;
        p.state = Place::gone;
        p.hidden = 0;
        p.other = false;
        gave += p.span;
    }
    return gave;
}

uint64_t RamStore::give_way(uint64_t want, uint64_t floor) {
    if (want == 0) return 0;
    // what an earlier call hid under a reader goes first; only what is short after it is hidden anew
    const uint64_t left = free_left();
    if (left >= want) return left;
    want -= left;
    uint64_t epoch = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t sum = 0;
        for (const Place& p : places_)
            if (p.state == Place::leaving) sum += p.span;   // a reader is still in the way
        for (size_t i = places_.size(); i-- > 0 && sum < want;) {
            const Place& p = places_[i];
            if (p.state != Place::live || in_pinned(p) || bytes() < floor + p.span) continue;
            hide((int32_t) i, Place::leaving);
            sum += p.span;
        }
        if (sum == 0) return left;
        epoch = fence_.open_epoch();
        for (Place& p : places_)
            if (p.state == Place::leaving && p.hidden == 0) p.hidden = epoch;
    }
    // without the lock: a swap beside this must not wait for our readers (QFN P124e)
    (void) fence_.wait_quiet(epoch, o_.quiet_ms);
    return left + free_left();
}

uint64_t RamStore::can_give() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t can = 0;
    for (const Place& p : places_)
        if (p.state == Place::leaving || ((p.state == Place::live || p.state == Place::empty) && !in_pinned(p))) can += p.span;
    return can;
}

uint64_t RamStore::take_back(uint64_t room, std::string& err) {
    uint64_t took = 0;
    {   // hidden and never given back: its bytes are still there, no read and no room needed
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < places_.size(); ++i)
            if (Place& p = places_[i]; p.state == Place::leaving && !coming(p.key)) {
                if (!p.other) show((int32_t) i);
                else if (!fence_.wait_quiet(p.hidden, 0)) continue;   // still read: it stays hidden
                else p.state = Place::empty;
                p.hidden = 0;
                p.other = false;
            }
    }
    for (size_t i = 0;; ++i) {
        bool gone = false;
        int64_t key = -1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (i < places_.size() && (coming(places_[i].key) ||
                                          !((places_[i].state == Place::gone && places_[i].span <= room - took) ||
                                            places_[i].state == Place::empty))) ++i;
            if (i >= places_.size()) return took;
            gone = places_[i].state == Place::gone;
            places_[i].state = Place::moving;
            key = places_[i].key;   // (a place that moves keeps its expert: replace() refuses to bring that one in)
        }
        Place& p = places_[i];
        const bool have = !gone || mem_.commit(at(p), p.span);
        const bool ok = have && read_one(key, at(p), err);
        if (!have) err = "the RAM for the experts given back is not there";
        if (gone && have) took += p.span;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ok) { p.state = have ? Place::empty : Place::gone; return took; }
        show((int32_t) i);
    }
}

uint64_t RamStore::pinned_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t n = 0;
    for (const Arena& a : arenas_) n += a.pinned;
    return n;
}

}  // namespace saguaro::experts
