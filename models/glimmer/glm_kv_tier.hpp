// models/glimmer/glm_kv_tier.hpp - one conversation's state under the family's placement, elastic to 1M
// (PLAN-glimmer GL1.3; ARCH 5.5 / 5.6 / 5.8; QFN kv_stream / window_plan for the design).
//
// What a conversation holds, per member (glm_place.hpp's member-major parts):
//   kv_global  the member's global layers x its K/V heads, per position: a HOST region for positions
//              [0, split) and a VRAM window for [split, split + vram cells) - the layout GL0.3a's kernels
//              read (glm_store.hpp: host slot = pos, VRAM slot = pos - split), block-major: block j (one
//              (layer, side)) at j x cells x record-row bytes in each region.
//   kv_local   the local layers' rings (fixed: window + 16 positions) - always VRAM.
//   drafter_kv the drafter's ring on its card (fixed) - always VRAM.
//
// ELASTIC (ARCH 5.5; "context not in use costs nothing"): the VRAM window starts at min(start, window max,
// max context) cells (32K by default, at any max context), doubles while it is below the window max the
// fit gave this conversation (glm_place.hpp's fit: the largest window every card holds at G conversations),
// and past it the OLDEST cells move to the host region in whole chunks - split grows, the window slides.
// The host region grows geometrically.  Growth happens in reserve(upto), called before a step, never
// inside one (no allocation on the decode path between reserves; a step reads stable pointers).  A growth
// holds the old and the new window at once (the fit does not budget that transient): every part's new
// region is allocated before any moves, and a card that refuses one keeps the window it has and slides it -
// the conversation degrades to a smaller window, it never stops or ends half grown; the growth is tried
// again every kRegrowSpills slides and after a park, so a refusal that passes does not shrink it for life.
//
// PARK / RESTORE (ARCH 5.8): park() copies every VRAM region (the rings, the window cells in use, the
// drafter's ring) to host memory and frees the VRAM; restore() allocates it again and copies back - the
// same bytes, so a parked conversation decodes on exactly as before.  The host region is not moved.
//
// QFN's kv_stream keeps the authoritative copy on the host and treats VRAM as a CLOCK-resolved page cache;
// this family's kernels read two spans (host below split, VRAM above) instead, so the window is a sliding
// suffix, not a cache - the recent positions (every token's attention reads all of them) stay in VRAM and
// the host tier is read in place (pinned, mapped), the kv_stream host-read design without its page table.
#pragma once

#include "glimmer/glm_place.hpp"

#include "saguaro/model/model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace saguaro::model::glimmer {

// The memory the tier runs on: the runtime's device / pinned allocators and copies (the tests: gpu::fake).
struct GlmTierMem {
    std::function<void*(size_t bytes, int dev)> dev_alloc;
    std::function<void(void* p, int dev)> dev_free;
    std::function<void*(size_t bytes)> host_alloc;   // pinned + mapped on a card (the kernels read it)
    std::function<void(void* p)> host_free;
    // kind: 1 host -> device, 2 device -> host, 3 device -> device (same card), 0 host -> host
    std::function<void(void* dst, const void* src, size_t bytes, int kind)> copy;
};

struct GlmTierConfig {
    int64_t max_context = 0;      // the conversation's positions at most
    int64_t start_cells = 32768;  // the VRAM window's first size (at any max context)
    int64_t window_cells = 0;     // the VRAM window's most (the fit's window); 0: max_context (all VRAM)
    int64_t chunk_cells = 0;      // the spill's granularity (0: window / 4, at least 256)
};

// One part's shape for the tier (from the declaration + the placement).
struct GlmTierPart {
    int dev = 0;
    uint64_t bytes_per_cell = 0;   // kv_global: > 0
    uint64_t fixed_bytes = 0;      // kv_local / drafter_kv
    int64_t blocks = 0;            // kv_global: its (layer, side) blocks (2 x the member's global layers)
};

// The parts of a placed declaration (describe_placed's order) with their cards and block counts.
inline std::vector<GlmTierPart> tier_parts(const ModelSpec& s, const gl::Geometry& g, const GlmPlacement& p) {
    std::vector<GlmTierPart> v;
    for (size_t i = 0; i < s.state.size(); ++i) {
        GlmTierPart t;
        const bool member_part = (int) i < 2 * p.n();
        const GlmMember& m = member_part ? p.members[i / 2] : p.members[(size_t) std::max(0, p.drafter_member)];
        t.dev = m.dev;
        t.bytes_per_cell = s.state[i].bytes_per_cell;
        t.fixed_bytes = s.state[i].fixed_bytes;
        if (t.bytes_per_cell > 0) {
            int64_t ng = 0;
            for (int64_t il = m.layer_begin; il < m.layer_end; ++il) ng += g.is_swa[(size_t) il] ? 0 : 1;
            if (p.n() == 1 && member_part) ng = g.n_global();
            t.blocks = 2 * ng;
        }
        v.push_back(t);
    }
    return v;
}

class GlmKvTier {
public:
    GlmKvTier(std::vector<GlmTierPart> parts, const GlmTierConfig& cfg, GlmTierMem mem)
        : parts_(std::move(parts)), cfg_(cfg), mem_(std::move(mem)) {
        if (cfg_.window_cells <= 0 || cfg_.window_cells > cfg_.max_context) cfg_.window_cells = cfg_.max_context;
        if (cfg_.chunk_cells <= 0) cfg_.chunk_cells = std::max<int64_t>(256, cfg_.window_cells / 4);
        cfg_.chunk_cells = std::min(cfg_.chunk_cells, cfg_.window_cells);
        views_.resize(parts_.size());
        for (size_t i = 0; i < parts_.size(); ++i) {
            const GlmTierPart& t = parts_[i];
            PartView& v = views_[i];
            if (t.bytes_per_cell == 0) {
                v.vram = PartRegion{alloc(t.fixed_bytes, t.dev), t.fixed_bytes, 0, t.dev};
                continue;
            }
            const int64_t c0 = std::min({cfg_.start_cells, cfg_.window_cells, cfg_.max_context});
            v.vram = PartRegion{alloc(c0 * t.bytes_per_cell, t.dev), (uint64_t) c0 * t.bytes_per_cell, c0, t.dev};
        }
    }
    ~GlmKvTier() {
        for (size_t i = 0; i < views_.size(); ++i) {
            if (views_[i].vram.base) mem_.dev_free(views_[i].vram.base, parts_[i].dev);
            if (views_[i].host.base) mem_.host_free(views_[i].host.base);
        }
        for (Parked& pk : parked_)
            if (pk.blob) mem_.host_free(pk.blob);
    }
    GlmKvTier(const GlmKvTier&) = delete;
    GlmKvTier& operator=(const GlmKvTier&) = delete;

    std::span<const PartView> parts() const { return views_; }
    SeqView view(uint64_t conv, int64_t pos) const {
        SeqView v;
        v.conv = conv;
        v.pos = pos;
        v.kv.parts = parts();
        return v;
    }
    int64_t split() const { return first_global() ? first_global()->split : 0; }
    int64_t vram_cells() const { return first_global() ? first_global()->vram.cells : 0; }
    int64_t addressable() const { return first_global() ? split() + vram_cells() : cfg_.max_context; }
    const GlmTierConfig& config() const { return cfg_; }
    bool parked() const { return !parked_.empty(); }

    // The bytes held now, per card (VRAM) and on the host (the host tier + a parked conversation's blobs).
    uint64_t vram_bytes(int dev) const {
        uint64_t b = 0;
        for (size_t i = 0; i < views_.size(); ++i)
            if (parts_[i].dev == dev && views_[i].vram.base) b += views_[i].vram.bytes;
        return b;
    }
    uint64_t host_bytes() const {
        uint64_t b = 0;
        for (const PartView& v : views_) b += v.host.bytes;
        for (const Parked& p : parked_) b += p.bytes;
        return b;
    }

    // Positions [0, upto) addressable for the next step (the caller's pos + width).  Empty on success.
    std::string reserve(int64_t upto) {
        if (parked()) return "the conversation is parked";
        if (upto > cfg_.max_context)
            return "position " + std::to_string(upto) + " is past the context " + std::to_string(cfg_.max_context);
        // a window with no cells retries its first growth once per reserve (a refusal returns, never spins)
        if (first_global() && vram_cells() == 0) window_cap_ = INT64_MAX;
        while (first_global() && addressable() < upto) {
            const int64_t vc = vram_cells();
            // a refused growth is retried every kRegrowSpills slides (the card may have room again)
            if (window_cap_ < cfg_.window_cells && spills_ - cap_spills_ >= kRegrowSpills) window_cap_ = INT64_MAX;
            if (window_limit() <= 0) return "the VRAM window has no cells";
            if (vc < window_limit()) {
                // the window grows: double (to the window's most; at the context's end exactly what it needs)
                int64_t want = std::min({cfg_.window_cells, window_cap_, std::max<int64_t>(2 * vc, 1)});
                want = std::min(want, cfg_.max_context - split());
                if (want <= vc) return "the VRAM window cannot grow";
                // (review S3) a growth holds the old and the new window at once; a card without room for that
                // keeps the window it has and slides it instead - every part or none, never half grown
                if (!grow_all(want)) {
                    window_cap_ = vc;
                    cap_spills_ = spills_;
                    if (vc <= 0) return "the VRAM window's first cells were refused";
                }
            } else {
                // the window is full: the oldest chunk moves to the host, the window slides
                const int64_t c = std::min(cfg_.chunk_cells, vc);
                if (c <= 0) return "the VRAM window has no cells";
                if (!host_room(c)) return "the host tier's next cells were refused";
                for (size_t i = 0; i < parts_.size(); ++i)
                    if (parts_[i].bytes_per_cell) spill(i, c);
                ++spills_;
            }
        }
        return {};
    }

    // The window's most after a growth a card refused (the config's otherwise).
    int64_t window_limit() const { return std::min(cfg_.window_cells, window_cap_); }

    // Every VRAM region to the host; the VRAM freed.  The host tier stays where it is.
    void park() {
        if (parked()) return;
        for (size_t i = 0; i < views_.size(); ++i) {
            PartRegion& r = views_[i].vram;
            Parked pk;
            pk.bytes = r.bytes;
            if (r.base) {
                pk.blob = mem_.host_alloc(std::max<size_t>(r.bytes, 1));
                if (r.bytes) mem_.copy(pk.blob, r.base, r.bytes, 2);
                mem_.dev_free(r.base, parts_[i].dev);
                r.base = nullptr;
            }
            parked_.push_back(pk);
        }
        window_cap_ = INT64_MAX;   // a refusal while it ran says nothing about the cards at its restore
    }
    // The VRAM again, the same bytes (the parts' pointers change: the caller takes parts() anew).
    // Transactional: every region is allocated before any copy; a card that refuses one throws with the
    // conversation still parked, intact, so a later restore() can retry.
    void restore() {
        if (!parked()) return;
        std::vector<void*> fresh(views_.size(), nullptr);
        for (size_t i = 0; i < views_.size(); ++i) {
            fresh[i] = try_dev((size_t) parked_[i].bytes, parts_[i].dev);
            if (!fresh[i]) {
                for (size_t j = 0; j < i; ++j)
                    if (fresh[j]) mem_.dev_free(fresh[j], parts_[j].dev);
                throw std::runtime_error("glimmer kv tier: " + std::to_string(parked_[i].bytes) + " B on card " +
                                         std::to_string(parts_[i].dev) + " refused at the restore");
            }
        }
        for (size_t i = 0; i < views_.size(); ++i) {
            Parked& pk = parked_[i];
            views_[i].vram.base = fresh[i];
            if (pk.bytes && pk.blob) mem_.copy(fresh[i], pk.blob, pk.bytes, 1);
            if (pk.blob) mem_.host_free(pk.blob);
        }
        parked_.clear();
        window_cap_ = INT64_MAX;
    }

    int64_t spills() const { return spills_; }

private:
    struct Parked {
        void* blob = nullptr;
        uint64_t bytes = 0;
    };

    void* alloc(uint64_t bytes, int dev) {
        void* p = mem_.dev_alloc(std::max<size_t>((size_t) bytes, 1), dev);
        if (!p) throw std::runtime_error("glimmer kv tier: " + std::to_string(bytes) + " B on card " + std::to_string(dev) + " refused");
        return p;
    }
    const PartView* first_global() const {
        for (size_t i = 0; i < parts_.size(); ++i)
            if (parts_[i].bytes_per_cell) return &views_[i];
        return nullptr;
    }
    uint64_t row_bytes(size_t i) const { return parts_[i].bytes_per_cell / (uint64_t) parts_[i].blocks; }

    // An allocation that may be refused: null (a refusal, or the allocator's throw) instead of an exception.
    void* try_dev(size_t bytes, int dev) {
        try {
            return mem_.dev_alloc(std::max<size_t>(bytes, 1), dev);
        } catch (const std::exception&) {
            return nullptr;
        }
    }
    void* try_host(size_t bytes) {
        try {
            return mem_.host_alloc(std::max<size_t>(bytes, 1));
        } catch (const std::exception&) {
            return nullptr;
        }
    }

    // Every part's VRAM window to `cells`, transactionally: all the new regions first, then the moves.
    // False (nothing changed) when a card refuses one.
    bool grow_all(int64_t cells) {
        std::vector<void*> fresh(parts_.size(), nullptr);
        for (size_t i = 0; i < parts_.size(); ++i) {
            if (!parts_[i].bytes_per_cell) continue;
            fresh[i] = try_dev((size_t) cells * parts_[i].bytes_per_cell, parts_[i].dev);
            if (!fresh[i]) {
                for (size_t j = 0; j < i; ++j)
                    if (fresh[j]) mem_.dev_free(fresh[j], parts_[j].dev);
                return false;
            }
        }
        for (size_t i = 0; i < parts_.size(); ++i)
            if (fresh[i]) grow_vram(i, cells, fresh[i]);
        return true;
    }

    // Every part's host region holds `c` more cells past split, transactionally (the regions that must grow
    // all allocated before any moves).  False (nothing changed) when the host refuses one.
    bool host_room(int64_t c) {
        std::vector<void*> fresh(parts_.size(), nullptr);
        std::vector<int64_t> caps(parts_.size(), 0);
        for (size_t i = 0; i < parts_.size(); ++i) {
            if (!parts_[i].bytes_per_cell) continue;
            const PartView& v = views_[i];
            const int64_t need = v.split + c;
            if (need <= v.host.cells) continue;
            caps[i] = std::min(cfg_.max_context, std::max<int64_t>(need, 2 * v.host.cells));
            fresh[i] = try_host((size_t) caps[i] * parts_[i].bytes_per_cell);
            if (!fresh[i]) {
                for (size_t j = 0; j < i; ++j)
                    if (fresh[j]) mem_.host_free(fresh[j]);
                return false;
            }
        }
        for (size_t i = 0; i < parts_.size(); ++i) {
            if (!fresh[i]) continue;
            PartView& v = views_[i];
            const uint64_t rb = row_bytes(i);
            for (int64_t b = 0; v.split > 0 && b < parts_[i].blocks; ++b)
                mem_.copy((char*) fresh[i] + (size_t) b * (size_t) caps[i] * rb,
                          (const char*) v.host.base + (size_t) b * (size_t) v.host.cells * rb, (size_t) v.split * rb, 0);
            if (v.host.base) mem_.host_free(v.host.base);
            v.host = PartRegion{fresh[i], (uint64_t) caps[i] * parts_[i].bytes_per_cell, caps[i], -1};
        }
        return true;
    }

    // The VRAM window to `cells` in the region `n` (block-major: every block's cells in use move to its new place).
    void grow_vram(size_t i, int64_t cells, void* n) {
        PartView& v = views_[i];
        const uint64_t rb = row_bytes(i);
        for (int64_t b = 0; b < parts_[i].blocks; ++b)
            mem_.copy((char*) n + (size_t) b * (size_t) cells * rb, (const char*) v.vram.base + (size_t) b * (size_t) v.vram.cells * rb,
                      (size_t) v.vram.cells * rb, 3);
        mem_.dev_free(v.vram.base, parts_[i].dev);
        v.vram = PartRegion{n, (uint64_t) cells * parts_[i].bytes_per_cell, cells, parts_[i].dev};
    }

    // The oldest `c` window cells to the host region at [split, split + c) (host_room made the room); the
    // window's rest moves down.  The host region grows geometrically: its block stride is its cells.
    void spill(size_t i, int64_t c) {
        PartView& v = views_[i];
        const uint64_t rb = row_bytes(i);
        const int64_t vc = v.vram.cells;
        for (int64_t b = 0; b < parts_[i].blocks; ++b) {
            char* vb = (char*) v.vram.base + (size_t) b * (size_t) vc * rb;
            char* hb = (char*) v.host.base + (size_t) b * (size_t) v.host.cells * rb;
            mem_.copy(hb + (size_t) v.split * rb, vb, (size_t) c * rb, 2);
            // [c, vc) down to [0, vc - c) in chunks of c: each chunk's target ends before its source begins
            for (int64_t at = c; at < vc; at += c) {
                const int64_t n = std::min(c, vc - at);
                mem_.copy(vb + (size_t) (at - c) * rb, vb + (size_t) at * rb, (size_t) n * rb, 3);
            }
        }
        v.split += c;
    }

    std::vector<GlmTierPart> parts_;
    GlmTierConfig cfg_;
    GlmTierMem mem_;
    std::vector<PartView> views_;
    std::vector<Parked> parked_;
    int64_t spills_ = 0;
    int64_t window_cap_ = INT64_MAX;   // the window a card refused to grow past (review S3)
    int64_t cap_spills_ = 0;           // spills_ at that refusal
    static constexpr int64_t kRegrowSpills = 8;
};

}  // namespace saguaro::model::glimmer
