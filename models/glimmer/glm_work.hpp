// models/glimmer/glm_work.hpp - one member's step workspace (glm_model.cpp's Work): the owned buffers,
// carved from a ScratchView, or staged for the stage route.  Growth is failure-safe: DevBufT allocates
// before it frees, p[] is re-pointed as each buffer grows, and cap advances only once every buffer (and
// step_in) holds the new size - so a throw mid-growth leaves the old cap with every p[] on a live buffer,
// and the next owned(m) retries the buffers that did not grow.  The allocators are traits (glm_devbuf.hpp)
// so a CPU test can inject a failing one (glm_grow_fail_test).
#pragma once

#include "glimmer/glm_devbuf.hpp"
#include "glimmer/kernels/glm_store.hpp"

#include "saguaro/kernels/glimmer_attn.hpp"
#include "saguaro/kernels/glimmer_linear.hpp"

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace saguaro::model::glimmer {

namespace {
namespace mk = ::maya::kernels;
namespace gk = ::glimmer::kernels;
}  // namespace

enum Buf : int {
    B_X, B_X2, B_CUR, B_Y, B_RES, B_PRE, B_DOWN,       // E
    B_Q, B_GATE, B_AOUT, B_GATED, B_QN,                 // qdim (the member's Q heads)
    B_KN, B_KK, B_VV,                                   // kdim (the member's K/V heads)
    B_UP, B_GT, B_ACT,                                  // f_n (the card's FFN rows)
    B_PART, B_TAPS,
    B_XQ, B_PREQ, B_GATEDQ, B_ACTQ, B_HQ,               // q8_1 forms (quantised path)
    B_VIEWS, B_PLAN,
    B_CPUP,                                             // the CPU slice's partial down, on the card
    B_HWIN,                                             // the head's vocab shard before its window copy
    B_HAND,                                             // the stage hand-off's fused payload (x then cur)
    kNBuf
};

struct Dims {
    int64_t E = 0, hd = 0, heads = 0, kv_n = 0, qdim = 0, kdim = 0, f_n = 0, n_taps = 0, v_n = 0, ff = 0;
    bool quant = false, cpu = false, hwin = false, handoff = false;
};

inline size_t buf_bytes(int b, const Dims& d, int64_t m) {
    const size_t M = (size_t) m;
    auto f = [&](int64_t per) { return M * (size_t) per * sizeof(float); };
    switch (b) {
        case B_X: case B_X2: case B_CUR: case B_Y: case B_RES: case B_PRE: case B_DOWN: return f(d.E);
        case B_Q: case B_GATE: case B_AOUT: case B_GATED: case B_QN: return f(d.qdim);
        case B_KN: case B_KK: case B_VV: return f(d.kdim);
        case B_UP: case B_GT: case B_ACT: return f(std::max<int64_t>(d.f_n, 1));
        case B_PART:
            return (size_t) mk::glimmer_attn_partials_elems(m, d.kv_n, mk::kGlmMaxSplits, d.heads / d.kv_n, d.hd) *
                   sizeof(float);
        case B_TAPS: return d.n_taps ? f(d.n_taps * d.E) : 0;
        case B_XQ: case B_PREQ: case B_HQ: return d.quant ? mk::q8_1_bytes(d.E, m) : 0;
        case B_GATEDQ: return d.quant ? mk::q8_1_bytes(d.qdim, m) : 0;
        case B_ACTQ: return d.quant && d.f_n > 0 ? mk::q8_1_bytes(d.f_n, m) : 0;
        case B_VIEWS: return M * (size_t) d.kv_n * sizeof(mk::GlmKvView);
        case B_PLAN: return M * sizeof(gk::GlmAppendPlan);
        case B_CPUP: return d.cpu ? f(d.E) : 0;
        case B_HWIN: return d.hwin ? f(d.v_n) : 0;
        case B_HAND: return d.handoff ? 2 * f(d.E) : 0;   // the hand-off's fused payload: x then cur
    }
    return 0;
}

constexpr size_t kAlign = 256;
inline size_t align_up(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

inline size_t carve_bytes(const Dims& d, int64_t m) {
    size_t t = 0;
    for (int b = 0; b < kNBuf; ++b) t += align_up(buf_bytes(b, d, m));
    return t;
}

// A step's host-made inputs of one member at m slots, in one block: [pos] then, a layer, [plan][views].
struct StagedAt {
    size_t plan0, layer, views;
    StagedAt(const Dims& d, int64_t m)
        : plan0(align_up((size_t) m * sizeof(int64_t))),
          layer(align_up((size_t) m * sizeof(gk::GlmAppendPlan)) + align_up((size_t) (m * d.kv_n) * sizeof(mk::GlmKvView))),
          views(align_up((size_t) m * sizeof(gk::GlmAppendPlan))) {}
    int64_t* pos(void* b) const { return (int64_t*) b; }
    gk::GlmAppendPlan* plan(void* b, int64_t k) const { return (gk::GlmAppendPlan*) ((char*) b + plan0 + (size_t) k * layer); }
    mk::GlmKvView* view(void* b, int64_t k) const { return (mk::GlmKvView*) ((char*) plan(b, k) + views); }
};
inline size_t staged_bytes(const Dims& d, int64_t layers, int64_t m) {
    const StagedAt at(d, m);
    return at.plan0 + (size_t) layers * at.layer;
}

template <typename Dev, typename Pin>
struct WorkT {
    Dims d;
    int dev = 0;
    int64_t cap = 0;           // the owned buffers' slots
    DevBufT<Dev> own[kNBuf];
    void* p[kNBuf] = {};
    int xin = B_X;             // the residual's current buffer (B_X or B_X2)
    int64_t* pos = nullptr;    // pinned: the attention kernels read it on both sides
    int64_t pos_cap = 0;
    std::vector<mk::GlmKvView> views_host;
    std::vector<gk::GlmAppendPlan> plan_host;
    std::vector<gk::GlmRingStore> rings;
    std::vector<gk::GlmGlobalStore> globals;
    // the CPU slice's host staging
    std::vector<float> h_pre, h_part, h_act;
    std::vector<uint8_t> h_preq, h_actq;
    // the stage route: the step's positions, append plans and views on the card (StagedAt), filled before a stage's launch
    bool staged = false;
    int64_t layers = 1;        // the member's layers, set before the first grow
    DevBufT<Dev> step_in;

    ~WorkT() {
        Pin::free(pos);
    }
    float* f(int b) const { return (float*) p[b]; }

    void host(int64_t m) {
        if (m > pos_cap) {
            int64_t* np = (int64_t*) Pin::alloc((size_t) m * sizeof(int64_t));
            Pin::free(pos);
            pos = np;
            pos_cap = m;
        }
        views_host.resize((size_t) m * (size_t) d.kv_n);
        plan_host.resize((size_t) m);
        rings.resize((size_t) m);
        globals.resize((size_t) m);
        if (d.cpu) {
            h_pre.resize((size_t) m * (size_t) d.E);
            h_part.resize((size_t) m * (size_t) d.E);
            h_act.resize((size_t) m * (size_t) d.ff);
            if (d.quant) {
                h_preq.resize(mk::q8_1_bytes(d.E, m));
                h_actq.resize(mk::q8_1_bytes(d.ff, m));   // the share's act (rows x share), share < n_ff
            }
        }
    }
    // The owned buffers at m slots (the current card set by the caller).  cap advances only once every
    // ensure has held: a throw leaves cap at the old size, p[] already synced for each buffer that grew,
    // and the buffers that did not grow still at their old (live) bases, so the next call retries.
    void owned(int64_t m) {
        if (m > cap) {
            for (int b = 0; b < kNBuf; ++b) {
                own[b].ensure(std::max<size_t>(buf_bytes(b, d, m), 1));
                p[b] = own[b].p;
            }
            if (staged) step_in.ensure(staged_bytes(d, layers, m));
            cap = m;
        }
        for (int b = 0; b < kNBuf; ++b) p[b] = own[b].p;
        host(m);
    }
    // The buffers carved from a ScratchView (the runtime's step scratch) - no allocation.
    void carve(void* base, int64_t m) {
        char* at = (char*) base;
        for (int b = 0; b < kNBuf; ++b) {
            p[b] = at;
            at += align_up(buf_bytes(b, d, m));
        }
        host(m);
    }
    size_t owned_bytes() const {
        size_t t = 0;
        for (const DevBufT<Dev>& b : own) t += b.bytes;
        return t;
    }
};

using Work = WorkT<GlmDevAlloc, GlmPinnedAlloc>;

}  // namespace saguaro::model::glimmer
