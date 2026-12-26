// src/ling/ling_elastic.hpp - the elastic K/V reservation's size arithmetic (the LF1 fix): one granule-aligned
// pair of ctx-row regions per MLA layer inside Model::kv_reserve_gpu's address-space reservation, and the
// drafter (MTP) block's own pair appended after the trunk's span.  Pure arithmetic - no CUDA - so
// tests/ling_unit_test.cpp pins it on CPU: granules of a region that stands outside the reservation can never
// be mapped (the 12-02 T4 smoke died exactly there, ling_model.cu's "could not map a context-cache granule").
// L9 (--parallel): reserve_span_multi lays out one whole span a conversation - its two ctx-row regions a MLA
// layer AND its own drafter pair - concatenated into the same reservation; address space is free, backing is
// per conversation and per granule, so several conversations share one card without reserving several times
// over in physical memory.  n_conv 1 is exactly the single-span layout below.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ling::elastic {

inline size_t align_up(size_t n, size_t a) { return (n + a - 1) / a * a; }

// (L11, the elastic K/V's HIP port) the allocation step a HIP grow asks the driver for, from the MINIMUM
// granularity the driver reports: at least 2 MiB, rounded up to a whole number of the minimum.  The proven AMD
// shape, hy4's G15 card fix (src/hy4/hy4_elastic.hpp's el::hip_alloc_step, GLM's glm_hip_alloc_step the same):
// gfx1201 (the RX 9070 XT) reports a 4 KiB minimum, while the RDNA 4 driver's backing pages are coarser than
// what it reports - the only AMD code that ever runs this API (QFN's chunks, ik2's units, hy4's and GLM's grows)
// asks in 2 MiB steps or coarser, and the card refused the sub-megabyte grows that minimum produced.  A step of
// at least 1 MiB also keeps a grow's message honest: grows map whole granules, so a grow that maps anything
// maps at least 1 MiB - never "0 MiB".  Pure arithmetic, no card, so tests/ling_unit_test.cpp pins it beside
// the span layout rows.
inline uint64_t hip_alloc_step(uint64_t min_gran) {
    constexpr uint64_t kStep = 2ull << 20;   // (2 MiB: the coarsest thing the sibling engines never go under)
    if (min_gran == 0) return kStep;         // (no reported minimum: the step itself; the support test is elsewhere)
    return min_gran >= kStep ? min_gran : align_up((size_t) kStep, (size_t) min_gran);
}

// The way back from the YaRN level: k::kv_rerotate_yarn turns a row by theta * (scale - 1), so called with this scale it
// undoes a turn by `scale` (the model host rolls a chat back below the trained context; its rows go plain again).
inline double yarn_undo_scale(double scale) { return 2.0 - scale; }

// One granule-aligned run inside a kv_reserve_gpu reservation.
struct Region {
    uint64_t off = 0;  // bytes from the reservation's base, on a granule bound
    uint64_t cap = 0;  // bytes, granule-rounded
    size_t row = 0;    // cache bytes of one token row
    friend bool operator==(const Region& a, const Region& b) {
        return a.off == b.off && a.cap == b.cap && a.row == b.row;
    }
};

// Place an MLA layer's two ctx-row regions (lat, then k_pe) after the reservation's span has reached `va`,
// and report the span's new end through `va_end`.  The drafter's cache is exactly one such pair appended
// after the trunk's span - so the reservation must be sized through it when the GPU hosts the drafter:
// the drafter's granules land at off .. va_end, and one mapped beyond the reserved bytes fails.
inline void mla_pair(uint64_t va, size_t ctx, size_t lat_row, size_t kpe_row, size_t gran,
                     Region out[2], uint64_t* va_end) {
    out[0].off = align_up(va, gran);
    out[0].cap = align_up(ctx * lat_row, gran);
    out[0].row = lat_row;
    out[1].off = align_up(out[0].off + out[0].cap, gran);
    out[1].cap = align_up(ctx * kpe_row, gran);
    out[1].row = kpe_row;
    *va_end = out[1].off + out[1].cap;
}

// One GPU's whole kv reservation, laid out once: `n_mla` trunk pairs in layer order and - when this GPU hosts
// the drafter - its pair appended as regions [drafter, drafter+1].  Every region's [off, off+cap) stands inside
// [0, va), the size to hand vmm::reserve.  Card rerun 12-02 03:35 (the first LF1 fix's own failure): calling
// mla_pair a second time, after the reservation had grown, took the GROWN va as the pair's base and parked the
// drafter one pair past the reserved bytes - its first backing died at +452984832, the reservation's end.  One
// layout, run once, is what makes that unrepeatable: kv_reserve_gpu registers these regions, and the MTP block
// only picks them up through `drafter`.
struct Span {
    std::vector<Region> regions;  // 2 per MLA layer, then the drafter's 2 when it is here
    uint64_t va = 0;              // bytes to reserve: every region's end at most this
    int drafter = -1;             // regions index of the drafter's lat region; -1: no drafter on this GPU
};

inline Span reserve_span(size_t ctx, size_t lat_row, size_t kpe_row, size_t gran,
                         int n_mla, bool with_drafter) {
    Span s;
    uint64_t va = 0;
    for (int i = 0; i < n_mla; ++i) {
        Region r[2];
        mla_pair(va, ctx, lat_row, kpe_row, gran, r, &va);
        s.regions.push_back(r[0]);
        s.regions.push_back(r[1]);
    }
    if (with_drafter) {
        Region r[2];
        mla_pair(va, ctx, lat_row, kpe_row, gran, r, &va);
        s.drafter = (int) s.regions.size();
        s.regions.push_back(r[0]);
        s.regions.push_back(r[1]);
    }
    s.va = va;
    return s;
}

// One GPU's whole reservation with `n_conv` conversations living in it (--parallel, L9): conversation c owns
// regions [c * regions_per_conv, (c + 1) * regions_per_conv) - each conversation its own span of two ctx-row
// regions a MLA layer and, where this GPU hosts the drafter, its own drafter pair at the span's end (the
// drafter's recurrent state and hring are per conversation too, so two drafting conversations never write one
// another's rows).  A single conversation's span is EXACTLY reserve_span's layout, only slid to the span's
// place; the whole run's `va` is what vmm::reserve gets, and every granule of every region stands inside it.
struct MultiSpan {
    std::vector<Region> regions;   // n_conv * regions_per_conv: conversation c's first at c * regions_per_conv
    uint64_t va = 0;               // bytes to reserve: every region's end at most this
    size_t regions_per_conv = 0;   // 2 * n_mla + (with_drafter ? 2 : 0)
    bool with_drafter = false;

    size_t base(int conv) const { return (size_t) conv * regions_per_conv; }
    // conversation `conv`'s lat region index for its MLA layer `i` (0-based, layer order)
    size_t lat_of(int conv, int i) const { return base(conv) + (size_t) 2 * (size_t) i; }
    // conversation `conv`'s drafter lat region index; only where this GPU hosts the drafter
    int drafter_of(int conv) const {
        return with_drafter ? (int) (base(conv) + regions_per_conv - 2) : -1;
    }
};

inline MultiSpan reserve_span_multi(size_t ctx, size_t lat_row, size_t kpe_row, size_t gran,
                                    int n_mla, bool with_drafter, int n_conv) {
    MultiSpan m;
    m.with_drafter = with_drafter;
    m.regions_per_conv = (size_t) 2 * (size_t) n_mla + (with_drafter ? 2u : 0u);
    for (int c = 0; c < n_conv; ++c) {
        for (int i = 0; i < n_mla; ++i) {
            Region r[2];
            mla_pair(m.va, ctx, lat_row, kpe_row, gran, r, &m.va);
            m.regions.push_back(r[0]);
            m.regions.push_back(r[1]);
        }
        if (with_drafter) {
            Region r[2];
            mla_pair(m.va, ctx, lat_row, kpe_row, gran, r, &m.va);
            m.regions.push_back(r[0]);
            m.regions.push_back(r[1]);
        }
    }
    return m;
}

}  // namespace ling::elastic
