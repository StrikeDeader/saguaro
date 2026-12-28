// runtime/mem/include/saguaro/mem/quiet_memory.hpp - part memory that is never given back beside a step or a read.
// cudaFree / hipFree, an unmap and an unregister wait for the whole card.  A step's graph can wait on the card for this
// very thread (QFN's expert doorbells), so beside one the wait may never end.  A region let go meanwhile is kept: the
// next allocation of its size takes it, the rest goes back at a quiet moment, or once `land` made one for a need.
#pragma once

#include <algorithm>
#include <functional>
#include <map>
#include <utility>
#include <vector>

#include "saguaro/mem/part_memory.hpp"

namespace saguaro::mem {

class QuietMemory final : public PartMemory {
public:
    explicit QuietMemory(PartMemory& m) : m_(m) {}
    ~QuietMemory() override { let_go(); }

    std::function<bool()> under_way;   // a step or a read is under way (unset: never)
    std::function<bool()> land;        // waits until nothing on the cards waits for this thread; false: it cannot be had

    void* alloc(int dev, size_t bytes) override {
        return dev < 0 ? m_.alloc(dev, bytes) : take(dev, bytes, [&] { return m_.alloc(dev, bytes); });
    }
    void release(void* p, int dev) override { dev < 0 ? m_.release(p, dev) : keep(p, dev); }
    void* alloc_pinned(size_t bytes) override { return take(-1, bytes, [&] { return m_.alloc_pinned(bytes); }); }
    void release_pinned(void* p) override { keep(p, -1); }

    void* range_open(int dev, int64_t runs, size_t stride) override {
        void* p = m_.range_open(dev, runs, stride);
        if (p != nullptr) ranges_[p] = Range{dev, runs, stride};
        return p;
    }
    bool range_fit(void* p, size_t want) override {
        const auto it = ranges_.find(p);
        if (it == ranges_.end()) return m_.range_fit(p, want);
        Range& r = it->second;
        if (want == 0) {
            if (r.had > 0 && busy()) return r.gone = true;
            r.gone = false, r.had = 0;
            return m_.range_fit(p, 0);
        }
        if (std::exchange(r.gone, false))   // (new to its next owner: zeroed)
            for (int64_t k = 0; k < r.runs; ++k)
                if (!m_.zero(static_cast<char*>(p) + (size_t) k * r.stride, r.dev, r.had)) return r.gone = true, false;
        r.had = std::max(r.had, std::min(want, r.stride));   // (also a refused try leaves what landed)
        return m_.range_fit(p, want) || (reclaim(r.dev) && m_.range_fit(p, want));
    }
    size_t range_more(void* p, size_t want) override { return m_.range_more(p, want); }
    size_t range_held(void* p) override { return m_.range_held(p); }
    void range_close(void* p) override {
        ranges_.erase(p);
        m_.range_close(p);
    }

    // An allocation of this size takes a kept region: no new memory.
    bool holds(int dev, size_t bytes) const {
        return std::any_of(kept_.begin(), kept_.end(), [&](const Kept& k) { return k.dev == dev && k.bytes == bytes; });
    }
    // The kept regions of `dev` really given back, after landing what is under way.  False: there were none, or it cannot land.
    bool reclaim(int dev) {
        const bool any = std::any_of(kept_.begin(), kept_.end(), [&](const Kept& k) { return k.dev == dev; }) ||
                         std::any_of(ranges_.begin(), ranges_.end(), [&](const auto& r) { return r.second.gone && r.second.dev == dev; });
        if (!any || (busy() && !(land && land()))) return false;
        give(dev, false);
        return true;
    }
    // What `dev`'s kept regions hold.
    size_t freed(int dev) const {
        size_t n = 0;
        for (const Kept& k : kept_) n += k.dev == dev ? k.bytes : 0;
        for (const auto& [p, r] : ranges_)
            if (r.gone && r.dev == dev) {
                const size_t held = m_.range_held(p);
                n += held ? held : r.had * (size_t) r.runs;
            }
        return n;
    }
    // At a quiet moment: all of them.
    void let_go() { give(0, true); }
    // Under steady work no quiet moment comes: more than `most` bytes kept land it.
    void bound(size_t most) {
        size_t n = 0;
        for (const Kept& k : kept_) n += k.bytes;
        for (const auto& [p, r] : ranges_) n += r.gone ? r.had * (size_t) r.runs : 0;
        if (n > most && (!busy() || (land && land()))) let_go();
    }

    bool copy(void* dst, int dd, const void* src, int sd, size_t n) override { return m_.copy(dst, dd, src, sd, n); }
    bool zero(void* p, int dev, size_t n) override { return m_.zero(p, dev, n); }
    bool device_backed() const override { return m_.device_backed(); }
    void mem_info(int dev, size_t* f, size_t* t) override { m_.mem_info(dev, f, t); }
    bool unified() override { return m_.unified(); }
    const char* name() const override { return m_.name(); }
    int numa_node(int dev) override { return m_.numa_node(dev); }
    bool can_access_peer(int a, int b) override { return m_.can_access_peer(a, b); }
    bool compute_capability(int dev, int* major, int* minor) override { return m_.compute_capability(dev, major, minor); }

private:
    struct Kept {
        void* p = nullptr;
        int dev = -1;   // -1: pinned
        size_t bytes = 0;
    };
    struct Range {
        int dev = -1;
        int64_t runs = 1;
        size_t stride = 0, had = 0;   // had: the bytes a run that may hold memory
        bool gone = false;            // let go, still backed
    };

    bool busy() const { return under_way && under_way(); }
    template <class New>
    void* take(int dev, size_t bytes, const New& fresh) {
        for (size_t i = 0; i < kept_.size(); ++i) {
            if (kept_[i].dev != dev || kept_[i].bytes != bytes) continue;
            void* p = kept_[i].p;
            if (!m_.zero(p, dev, bytes)) break;
            kept_.erase(kept_.begin() + (std::ptrdiff_t) i);
            size_[p] = bytes;
            return p;
        }
        void* p = fresh();
        if (p == nullptr && reclaim(dev)) p = fresh();
        if (p != nullptr) size_[p] = bytes;
        return p;
    }
    void keep(void* p, int dev) {
        if (p == nullptr) return;
        const auto it = size_.find(p);
        const size_t bytes = it == size_.end() ? 0 : it->second;
        if (it != size_.end()) size_.erase(it);
        if (busy()) kept_.push_back({p, dev, bytes});
        else back(p, dev);
    }
    void back(void* p, int dev) { dev < 0 ? m_.release_pinned(p) : m_.release(p, dev); }
    void give(int dev, bool all) {
        std::erase_if(kept_, [&](const Kept& k) {
            if (!all && k.dev != dev) return false;
            back(k.p, k.dev);
            return true;
        });
        for (auto& [p, r] : ranges_)
            if (r.gone && (all || r.dev == dev)) (void) m_.range_fit(p, 0), r.gone = false, r.had = 0;
    }

    PartMemory& m_;
    std::vector<Kept> kept_;
    std::map<void*, size_t> size_;
    std::map<void*, Range> ranges_;
};

}  // namespace saguaro::mem
