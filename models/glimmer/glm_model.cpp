// models/glimmer/glm_model.cpp - the Muse Glimmer family's Model (glm_model.hpp has the contract).
//
// The walk, per ref.py's forward() (tools/glimmer, transcribed from llama.cpp 3cf03257's muse-glimmer.cpp),
// over M slots at once (a decode step's rows x cells, or a read's sub-batch):
//
//   x   = embd_norm(token)                         the embedding row (host) + the weightless RMS-norm
//   cur = rms_norm(x, attn_norm[0])
//   per layer il:
//         [x is the tap of target layer il]        copied into the step's taps for the drafter
//         q, gate, k, v = projections(cur)         qkv_gate (q8_1 path) or four gemv (f32 path)
//         gated = glm_attn_decode_step(...)        QK-norm -> RoPE (local) -> append -> split-K -> gate
//         y   = o_proj(gated)
//         res, pre = sandwich(y, x, post_attn_norm, ffn_norm)
//         act = swiglu(ffn_gate(pre), ffn_up(pre));  down = ffn_down(act)
//         x, cur = sandwich(down, res, post_ffw_norm, attn_norm[il + 1] | output_norm)
//   logits = head(cur)                             the scale + tanh softcap in the head's epilogue
//
// GL1.2's placement (glm_place.hpp) runs that walk over members: a stage's layers on its card set, every
// member of a TP group computing its cut (its Q / K/V heads, its FFN rows) and the group summing y and down
// through the family's Comm (GlmTpComm behind exec::Comm, Q7) in member order, so every member holds the
// same residual bits; a stage hands x and cur to the next (the layer split); the CPU slice computes its
// FFN rows beside the card and joins at the down sum (card, cpu); the head's vocab rows are cut over the
// last stage.  One member is the GL1.1 walk exactly (the same calls, the same buffers' arithmetic).
//
// Every slot carries its own position and its own conversation's stores (built from the SeqView's parts
// per layer, the global store's depth = the slot's position), so the cells of one row are causal among
// themselves and rows never meet (SCHED-1).
#include "glm_model.hpp"

#include "glm_graphs.hpp"
#include "glm_mem.hpp"
#include "glm_spec.hpp"

#include "glimmer/kernels/cpu_slice.hpp"
#include "glimmer/kernels/dflash2.hpp"
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_handoff.hpp"
#include "glimmer/kernels/glm_store.hpp"
#include "glimmer/kernels/glm_tp_comm.hpp"
#include "glimmer/kernels/head.hpp"
#include "glimmer/loader/gguf_loader.hpp"
#include "saguaro/kernels/glimmer_linear.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace saguaro::model::glimmer {

namespace gk = ::glimmer::kernels;
namespace gl = ::glimmer::loader;
namespace gm = ::glimmer::model;
namespace mk = maya::kernels;
namespace sm = saguaro::model;
namespace gg = saguaro::model::glimmer::graphs;

namespace {

constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
// A read's sub-batch: the ring's slack (capacity - window = 16), so one layer call's appends never
// overwrite a position its own rows still read.
constexpr int64_t kReadSub = 16;

struct LayerW {
    const float *attn_norm = nullptr, *post_attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr,
                *ffn_norm = nullptr, *post_ffw_norm = nullptr;
    const void *w_q = nullptr, *w_k = nullptr, *w_v = nullptr, *w_gate = nullptr, *w_o = nullptr,
               *w_up = nullptr, *w_gg = nullptr, *w_down = nullptr;
    int type_qkvg = 0, type_o = 0, type_up = 0, type_gg = 0, type_down = 0;
    // the CPU slice's view of the layer: the whole host tensors (the slice reads its rows [j0, j1))
    const void *h_up = nullptr, *h_gg = nullptr, *h_down = nullptr;
};

sm::Status fail(const std::string& m) { return sm::Status::fail("glimmer: " + m); }

size_t tensor_bytes(const maya::TensorInfo& t) {
    int elems = 0, bytes = 0;
    if (!maya::block_geometry(t.type, elems, bytes) || elems <= 0)
        throw std::runtime_error(t.name + ": ggml type " + std::to_string(t.type) + " has no block geometry");
    return (size_t) (t.elements() / (uint64_t) elems) * (size_t) bytes;
}

// A growable device buffer (host memory on the CPU backend) on the CURRENT card (the caller sets it).
struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    void ensure(size_t want) {
        if (want <= bytes) return;
        gm::dev_free(p);
        p = nullptr;
        bytes = 0;
        p = gm::dev_alloc(want);
        bytes = want;
    }
    ~DevBuf() { gm::dev_free(p); }
    float* f() const { return (float*) p; }
};

// ---- the step workspace: one member's device buffers, owned or carved from a ScratchView ---------------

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

size_t buf_bytes(int b, const Dims& d, int64_t m) {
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
size_t align_up(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

size_t carve_bytes(const Dims& d, int64_t m) {
    size_t t = 0;
    for (int b = 0; b < kNBuf; ++b) t += align_up(buf_bytes(b, d, m));
    return t;
}

struct Work {
    Dims d;
    int dev = 0;
    int64_t cap = 0;           // the owned buffers' slots
    DevBuf own[kNBuf];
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
    // the graph route's pinned staging (glm_graphs.hpp): the append plan and the views, re-resolved every
    // step into these - the captured memcpy nodes read them at replay, so they must be pinned and at a
    // stable address (the reference's graph-stability note, UPSTREAM-glimmer.md:118-122: the views memcpy
    // at glm_attn.cu:512-514).  Only the route uses them (graph_stage is set at bind when it is on); the
    // direct path keeps the vectors above, untouched.
    bool graph_stage = false;
    void* views_pin = nullptr;   // [pin_cap * kv_n] GlmKvView
    void* plan_pin = nullptr;    // [pin_cap] GlmAppendPlan
    int64_t pin_cap = 0;

    ~Work() {
        gm::pinned_free(pos);
        gm::pinned_free(views_pin);
        gm::pinned_free(plan_pin);
    }
    float* f(int b) const { return (float*) p[b]; }

    void host(int64_t m) {
        if (m > pos_cap) {
            gm::pinned_free(pos);
            pos = nullptr;
            pos = (int64_t*) gm::pinned_alloc((size_t) m * sizeof(int64_t));
            pos_cap = m;
        }
        if (graph_stage && m > pin_cap) {
            gm::pinned_free(views_pin);
            gm::pinned_free(plan_pin);
            views_pin = gm::pinned_alloc((size_t) m * (size_t) d.kv_n * sizeof(mk::GlmKvView));
            plan_pin = gm::pinned_alloc((size_t) m * sizeof(gk::GlmAppendPlan));
            pin_cap = m;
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
    // The owned buffers at m slots (the current card set by the caller).
    void owned(int64_t m) {
        if (m > cap) {
            for (int b = 0; b < kNBuf; ++b) own[b].ensure(std::max<size_t>(buf_bytes(b, d, m), 1));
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
        for (const DevBuf& b : own) t += b.bytes;
        return t;
    }
};

// GLM_TP_FUSE: the fused TP collective's one switch - the family's own prefix, the way the model families
// name theirs (NEMOCHONK_* in nemochonk): the SAGUARO_* registration (check_env_ban's allowlist,
// serve/env_switches.py's scan) covers src/ and engines/ only, so a models/ read carries none of it - and
// must not wear the prefix (rc2-windows-nc-gl step 4, F5: this switch wore it, registered nowhere).  =1 runs
// every TP group's sum as the fused reduce-scatter + all-gather (glm_tp_comm.hpp's reduce_chunk /
// complete_chunk - DS4's ar_rs shape, PLAN-gl-speed-collectives); unset or any other value keeps today's
// all-reduce (push_reduce / complete_reduce), byte for byte.  The two paths land the same bits (the sum is
// glm_tp_sum's one body in member order either way), so greedy output is identical - the switch is the card
// A/B's compare arm.
bool fused_tp_switch() {
    static const bool on = [] {
        const char* v = std::getenv("GLM_TP_FUSE");
        const bool set = v != nullptr && v[0] == '1';
        if (set) std::fprintf(stderr, "glimmer: GLM_TP_FUSE on: a card group's sums run as reduce-scatter + all-gather\n");
        return set;
    }();
    return on;
}

}  // namespace

// ---- the drafter (ARCH 8's model-provided drafter over GL0.7's Dflash2) --------------------------------
//
// The draft/verify loop is driven through the existing sm::DraftKind spec machinery - the model host's
// HostLoop (runtime/sched), which proposes through this seat, verifies every drafted row in ONE target
// step (the sampler's point-mass verify, greedy exact) and appends only the accepted positions - and NOT
// through a Glimmer-local loop.  Why the shared seat and not a family loop (PLAN-gl-dflash2-e2e):
//   * the loop already exists, is family-agnostic and is tested: HostLoop's decode_all is the one step
//     over every decoding row (SCHED-1), the verify + append-only-accepted + per-position accounting are
//     the runtime's (host_loop.cpp), and host_loop_test holds "drafting changes no token and accepts
//     some drafts" on the toy family - a Glimmer-local loop would fork that logic and drift from it;
//   * NemoChonk's MTP head takes the same seat (models/nemochonk/model/nc_model.cpp's NcDrafter), so
//     the two families' drafters stay one contract for the runtime, the sampler and the host;
//   * the family-specific half is exactly what the seat puts with the model: the trunk's calls hand
//     every position's taps to the drafter's ring inside the call that computed them (glm_spec.hpp's
//     note; the walk's tap copy + feed_drafter below), so propose() reads only the conversation's
//     drafter_kv part - no loop state lives in the family;
//   * a rejected draft needs no rollback on this dense SWA model (mistral.rs's dflash note, and the
//     ring's rule: the block's own keys stay out of the ring, and a block reads ring positions strictly
//     below its start - df2_attention's j < s - so a rejected cell's taps are never read before the
//     next feed overwrites them); and the verify step is layout-agnostic: HostLoop's one step is
//     rows x width, and the walk runs the placement's members over the step's slots, so the drafted
//     rows verify on any layout (the TP2 x 2 rows are glm_layout_test's: its proposals equal the one
//     card's, two rows x width 2 included).
// The block and the taps are upstream's, ported (PLAN-gl-dflash2-e2e's citation list):
//   * block 16 = anchor + 15 masks: llama.cpp's draft-dflash / draft-dflash2 spec types
//     (common/speculative.cpp:78,80 - MIT) lay the block as [dp.id_last, mask x n_draft] at positions
//     n..n + n_draft (:1352-1356) with dp.id_last the target's freshest sample - the corrected token
//     after verify, or the first after prefill (:809-812) - matching EAGLE3's (token[P+1], g_embd[P]);
//     propose() here places r.anchor at pos 0 through d->block(nullptr, 0, r.row.pos, r.anchor, fn),
//     max_drafts() = block - 1 = 15.
//   * target-feature taps: llama.cpp's muse-glimmer.cpp:81 registers t_layer_inp[il] = inpL - the
//     residual stream ENTERING the tap layer, before its norm (src/models/muse-glimmer.cpp - MIT), and
//     speculative.cpp:605 marks the target's tap layers with llama_set_embeddings_layer_inp; :1011,1153
//     are the device-buffer variant (inject the target's features from the target's device buffer
//     instead of host copies, LLAMA_DFLASH_DEV). The walk's tap copy below is that injection onto our
//     own scratch (the d2d of the entering residual into the drafter member's B_TAPS), fed to the
//     drafter's ring by feed_drafter's df2->context(); the library's kernels are dflash2.cpp's
//     (src/models/dflash2.cpp - MIT). The same features ride the spec elsewhere: vLLM's dflash2
//     speculator hands the target's hidden_states to the candidate generator and the selector
//     (vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py:266-281 - Apache-2.0), SGLang's dflash op
//     strides them per tap (sglang/python/sglang/kernels/ops/speculative/dflash.py:640-677 -
//     Apache-2.0), ExLlamaV3 taps the layer output on its export basis - hidden_states[id + 1] =
//     output of layer id, tap_shift 0, "raw taps accept 3.00 tok/round"
//     (exllamav3/architecture/dflash2.py:25-26,42-43 + muse_glimmer_assistant.py:14-17 - MIT) - and
//     mistral.rs's dflash module states the no-rollback rule this comment relies on
//     (mistralrs-core/src/speculative/dflash/mod.rs:5-7 - MIT). Our basis is llama.cpp's: the family's
//     golden is generated through the same API (tools/glimmer/llama_ref.cpp:227-228,262 registers the
//     target's t_layer_inp taps), so the two agree by construction.
// The acceptance per position is the loop's to log (llama.cpp's n_acc_tokens_per_pos's shape,
// speculative.cpp:195): HostLoop keeps it per row and on the engine's done line.

class GlimmerDrafter final : public sm::spec::ModelDrafter {
public:
    gk::Dflash2* d = nullptr;
    gk::DFlash2Head head;   // the target's head; win set per call
    int64_t E = 0;
    int dev = 0;
    int part = kPartDrafter;
    DevBuf fn, win, drafts, probs;
    std::vector<int32_t> h_drafts;
    std::vector<float> h_probs;

    sm::DraftKind kind() const override { return sm::DraftKind::dflash; }
    int max_drafts() const override { return d ? d->geom().block - 1 : 0; }

    sm::Status propose(std::span<const sm::spec::DraftReq> reqs, sm::spec::DraftOut& out) override {
        if (!d) return fail("the drafter is not bound");
        const int64_t B = d->geom().block, V = head.vocab;
        if (out.n.size() < reqs.size()) return fail("the draft output's counts are fewer than the requests");
        try {
            gm::set_device(dev);
            fn.ensure((size_t) B * (size_t) E * sizeof(float));
            win.ensure((size_t) (B - 1) * (size_t) V * sizeof(float));
            drafts.ensure((size_t) (B - 1) * sizeof(int32_t));
            probs.ensure((size_t) (B - 1) * sizeof(float));
            h_drafts.resize((size_t) (B - 1));
            h_probs.resize((size_t) (B - 1));
            for (size_t i = 0; i < reqs.size(); ++i) {
                const sm::spec::DraftReq& r = reqs[i];
                const int want = std::min<int>(r.max_drafts, (int) (B - 1));
                out.n[i] = 0;
                if (want <= 0) continue;
                if ((size_t) want > (size_t) out.stride ||
                    (i + 1) * (size_t) out.stride > out.tokens.size() ||
                    (!out.q.empty() && (i + 1) * (size_t) out.stride > out.q.size()))
                    return fail("the draft output's buffers are smaller than the requests");
                if ((int) r.row.kv.parts.size() <= part)
                    return fail("conversation " + std::to_string(r.row.conv) + " carries no drafter_kv part");
                const sm::PartView& pv = r.row.kv.parts[(size_t) part];
                if (!pv.vram.base || pv.vram.bytes < d->ring_bytes())
                    return fail("conversation " + std::to_string(r.row.conv) + "'s drafter_kv part is below " +
                                std::to_string(d->ring_bytes()) + " B");
                if (r.row.pos < 1) return fail("a draft needs at least one position of context");
                d->use_ring((float*) pv.vram.base);
                d->block(nullptr, 0, r.row.pos, r.anchor, fn.f());
                gk::DFlash2Head hd = head;
                hd.width = 1;
                hd.win = win.f();
                d->select(fn.f(), r.anchor, hd, (int32_t*) drafts.p, probs.f());
                d->use_ring(nullptr);
                gm::d2h(h_drafts.data(), drafts.p, (size_t) (B - 1) * sizeof(int32_t));
                gm::d2h(h_probs.data(), probs.p, (size_t) (B - 1) * sizeof(float));
                for (int k = 0; k < want; ++k) {
                    out.tokens[i * (size_t) out.stride + (size_t) k] = h_drafts[(size_t) k];
                    if (!out.q.empty()) out.q[i * (size_t) out.stride + (size_t) k] = h_probs[(size_t) k];
                }
                out.n[i] = want;
            }
        } catch (const std::exception& e) {
            if (d) d->use_ring(nullptr);
            return fail(e.what());
        }
        return {};
    }
};

// ---- the model --------------------------------------------------------------------------------------------

struct GlimmerModel::Impl {
    Impl(const sm::ModelConfig& c, const KvOverride& o, const GlmPlacement* pl) : cfg(c), kv_override(o) {
        if (pl) {
            placement = *pl;
            have_placement = true;
        }
    }
    ~Impl() {
        // the route's handles first, in QFN's order (graph.cpp:37-46: an exec's destroy BLOCKS until its
        // launches completed - drain the cards, then destroy the execs, then the streams the members own).
        // Guarded on the route being on: with it off there is nothing to drain or destroy (the walk
        // device-syncs every entry, the cache is never filled, the members' streams are null), and the
        // unconditional drain made the OFF path no longer the literal old code (REVIEW-RESULT's N4).
        if (graph_route != gg::kGraphsOff) {
            for (auto& mp : members) gm::sync_dev(mp->g.dev);
            for (auto& cs : graph_cache) gm::graph_exec_destroy(cs.exec);
            graph_cache.clear();
        }
        drafter.reset();
        df2.reset();
        members.clear();
        for (auto& [dev, p] : uploads) {
            gm::set_device(dev);
            gm::dev_free(p);
        }
    }

    // One card's share (glm_place.hpp's GlmMember) with its weights and workspace.
    struct Member {
        GlmMember g;
        int index = 0;
        std::vector<LayerW> layers;                 // [layer_end - layer_begin]
        std::vector<int64_t> lidx, gidx;            // per layer in range: its index within the member's parts
        const float* next_norm = nullptr;           // the norm after the stage's last layer (next attn_norm | output)
        const void* w_head = nullptr;               // the member's vocab rows (last stage)
        int type_head = 0;
        int64_t ring_block = 0;                     // one (local layer, side) ring at kv_n heads
        int64_t local_fixed = 0, global_bpc = 0;
        Work w;
        std::unique_ptr<gk::GlmTpComm> comm;
        DevBuf recv;                                // the comm's receive slots
        DevBuf sums;                                // the fused path's chunk-sum buffer (PLAN-gl-speed-collectives)
        void* stream = nullptr;                     // the member's launch stream (the graph route; null direct)
        ~Member() {
            gm::set_device(g.dev);   // the buffers below free on their own card
            comm.reset();
            gm::stream_destroy(stream);
            stream = nullptr;
        }
    };

    const sm::ModelConfig cfg;
    const KvOverride kv_override;
    bool bound = false;
    bool have_placement = false;
    GlmPlacement placement;
    gl::Pack pack;
    sm::ModelSpec spec = empty_spec();

    // the geometry
    int64_t E = 0, V = 0, FF = 0, n_layer = 0, n_head = 0, n_kv = 0, hd = 0;
    int64_t window = 0, capacity = 0, ctx = 0;
    std::vector<char> is_local;
    float eps = 0, post_eps = 1e-8f, rope_base = 0, logit_scale = 1, softcap = 0;
    KvFormats fmt;
    bool quant_path = false;

    // the weights (the backend's pointer space; the embedding host)
    std::vector<std::pair<int, void*>> uploads;   // (card, allocation)
    std::vector<uint64_t> weight_bytes_of;         // per member
    const void* w_embd = nullptr;
    int type_embd = 0;
    std::vector<std::unique_ptr<Member>> members;

    // the TP groups' flags (host-visible; one array per stage)
    std::vector<std::vector<uint64_t>> flags;
    std::vector<std::vector<void*>> peers_recv;
    // the fused path's chunk-sum exchange (PLAN-gl-speed-collectives): one sums-flag array + one peers'
    // sums-pointer array per stage, parallel to flags / peers_recv; empty when the fused path is off
    std::vector<std::vector<uint64_t>> sums_flags;
    std::vector<std::vector<void*>> peers_sums;
    int64_t comm_cap = 0;

    // the stage hand-offs (glm_handoff.hpp): per stage, one hand-off per next-stage member, built from
    // that stage's first member (the pusher); the last stage's entry empty (PLAN-gl-speed-tp's async
    // pushes - the walk pushes every one, then completes every one)
    std::vector<std::vector<std::unique_ptr<gk::GlmHandoff>>> handoffs;

    // the CPU slice
    int cpu_type = -1;
    int64_t cpu_threads = 1;
    double cpu_ms = 0;

    // ---- the graph route (glm_graphs.hpp; PLAN-gl-speed-graphs's technique 1) ------------------------
    // The decode step's device work, captured per (member, segment, shape key) and replayed: the switch,
    // the mode, the segment plan and the pure decisions are glm_graphs.hpp's (pinned by
    // tests/glm_graphs_test.cpp); this is the model's half - the streams, the pinned staging, the capture
    // / replay passes and the fallbacks.  The direct walk (walk()) above is untouched: the route OFF is
    // today's path byte for byte (the A/B's old arm).
    gg::GraphMode graph_route = gg::kGraphsOff;
    std::vector<gg::SegSpec> segs;                  // the step's segment plan (bind; the placement is fixed)
    std::vector<std::vector<int>> seg_xin;          // [member][segment] the residual state at its entry
    std::vector<std::vector<int64_t>> splits_stage; // [member][member-local layer] this step's split counts
    struct CapturedSeg {
        void* exec = nullptr;
        gg::GraphKey key;
    };
    std::vector<CapturedSeg> graph_cache;           // [segment * members + member]
    uint64_t ws_gen = 0;                            // bumped when a workspace buffer re-bases (QFN's epoch)
    int graph_fails = 0;                            // consecutive capture refusals (3 disables the route)
    bool graphs_dead = false;                       // the route refused for this model; the walk serves
    std::vector<int> tap_sources;                   // members whose taps copy feeds the drafter
    int64_t staged_m = 0;                           // the m the staging / the bodies hold
    float* logits_win = nullptr;                    // the step's logits window the head writes

    // the drafter
    std::unique_ptr<gk::Dflash2> df2;
    std::unique_ptr<GlimmerDrafter> drafter;
    std::vector<int64_t> tap_of_layer;   // per trunk layer: its tap index, or -1
    int64_t n_taps = 0;

    // the step's host staging
    std::vector<float> x_host;
    std::vector<const sm::PartView*> slot_parts;

    Member& M(int i) { return *members[(size_t) i]; }
    bool one() const { return members.size() == 1; }

    // ---- bind: the uploads (on the member's card; the CPU backend reads the mapping where it can)

    const maya::TensorInfo* tensor(const gl::LoadedFile& f, const std::string& name) { return f.tensors.at(name); }

    const void* keep(int dev, const void* src, size_t nb) {
        void* d = gm::dev_alloc(nb);
        uploads.emplace_back(dev, d);
        gm::h2d(d, src, nb);
        return d;
    }
    const void* upload(int dev, const gl::LoadedFile& f, const std::string& name, int* type, uint64_t* acct) {
        const maya::TensorInfo* t = tensor(f, name);
        if (type) *type = (int) t->type;
        const void* src = f.file->tensor_data(*t);
        const size_t nb = tensor_bytes(*t);
        if (acct) *acct += nb;
        if (!gm::device_backend()) return src;
        return keep(dev, src, nb);
    }
    // Rows [r0, r0 + n) of an (n_out, n_in) row-major tensor: contiguous whole rows.
    const void* upload_rows(int dev, const gl::LoadedFile& f, const std::string& name, int64_t r0, int64_t n,
                            int* type, uint64_t* acct) {
        const maya::TensorInfo* t = tensor(f, name);
        if (t->shape.size() < 2) throw std::runtime_error(name + ": not a matrix");
        if (r0 == 0 && n == (int64_t) t->shape[1]) return upload(dev, f, name, type, acct);
        if (type) *type = (int) t->type;
        const size_t rb = tensor_bytes(*t) / (size_t) t->shape[1];
        const char* src = (const char*) f.file->tensor_data(*t) + (size_t) r0 * rb;
        if (acct) *acct += (size_t) n * rb;
        if (!gm::device_backend()) return src;
        return keep(dev, src, (size_t) n * rb);
    }
    // Columns [c0, c0 + n) of every row (the row split's input cut): whole blocks of the row's type.
    const void* upload_cols(int dev, const gl::LoadedFile& f, const std::string& name, int64_t c0, int64_t n,
                            int* type, uint64_t* acct) {
        const maya::TensorInfo* t = tensor(f, name);
        if (t->shape.size() < 2) throw std::runtime_error(name + ": not a matrix");
        const int64_t n_in = (int64_t) t->shape[0], n_out = (int64_t) t->shape[1];
        if (c0 == 0 && n == n_in) return upload(dev, f, name, type, acct);
        if (type) *type = (int) t->type;
        int be = 0, bb = 0;
        maya::block_geometry(t->type, be, bb);
        if (be <= 0 || c0 % be != 0 || n % be != 0)
            throw std::runtime_error(name + ": the cut [" + std::to_string(c0) + ", " + std::to_string(c0 + n) +
                                     ") is not whole " + std::to_string(be) + "-element blocks");
        const size_t rb = (size_t) (n_in / be) * (size_t) bb, cb = (size_t) (n / be) * (size_t) bb;
        const size_t off = (size_t) (c0 / be) * (size_t) bb;
        std::vector<char> h((size_t) n_out * cb);
        const char* src = (const char*) f.file->tensor_data(*t);
        for (int64_t r = 0; r < n_out; ++r) std::memcpy(h.data() + (size_t) r * cb, src + (size_t) r * rb + off, cb);
        if (acct) *acct += h.size();
        return keep(dev, h.data(), h.size());
    }
    const float* upload_f32(int dev, const gl::LoadedFile& f, const std::string& name, uint64_t* acct) {
        const maya::TensorInfo* t = tensor(f, name);
        if ((int) t->type == kTypeBF16) {
            // the drafter's BF16 pieces, widened to F32 at load (GL0.7's load rule; exact)
            const size_t n = (size_t) t->elements();
            std::vector<float> w(n);
            gk::df2_widen_bf16((const uint16_t*) f.file->tensor_data(*t), w.data(), (int64_t) n);
            if (acct) *acct += n * sizeof(float);
            return (const float*) keep(dev, w.data(), n * sizeof(float));
        }
        int type = 0;
        const void* p = upload(dev, f, name, &type, acct);
        if (type != kTypeF32)
            throw std::runtime_error(name + ": type " + std::to_string(type) + " where F32 (or BF16) is read");
        return (const float*) p;
    }

    void bind_drafter(Member& dm, uint64_t* acct) {
        const int dev = dm.g.dev;
        const gl::DFlashGeometry& d = pack.dgeo;
        const gl::LoadedFile& f = pack.drafter;
        gk::DFlash2Geometry g;
        g.n_embd = d.embd;
        g.n_ff = d.ffn;
        g.n_layer = (int) d.n_layer;
        g.q_heads = (int) d.n_head;
        g.kv_heads = (int) d.n_kv;
        g.head_dim = (int) d.head_dim;
        g.block = (int) d.block_size;
        g.window = (int) d.window;
        g.conv_kernel = (int) d.conv_kernel;
        g.conv_group = (int) d.conv_group;
        g.rank = (int) d.selector_rank;
        g.top_k = (int) d.selector_top_k;
        for (int64_t t : d.target_layers) g.taps.push_back((int) t);
        g.rope_theta = (float) d.freq_base;
        g.eps = (float) d.norm_eps;
        g.vocab = V;
        g.causal = d.causal;
        // the block's mask token: the tokenizer key when a file carries it - the drafter's GGUF first (the
        // real pack's: mask_token_id 201818 is in dflash-*.gguf, not the trunk's), then the trunk's - else
        // the last id (the tiny fixture's choice - the goldens record 255)
        g.mask_token = V - 1;
        if (const auto* mv = f.file->get("tokenizer.ggml.mask_token_id")) g.mask_token = (int64_t) mv->u;
        else if (const auto* tv = pack.model.file->get("tokenizer.ggml.mask_token_id")) g.mask_token = (int64_t) tv->u;
        if (d.embd != E) throw std::runtime_error("the drafter's hidden differs from the trunk's");

        gk::DFlash2Weights w;
        w.fc = upload(dev, f, "fc.weight", &w.matrix_type, acct);
        w.enc_norm = upload_f32(dev, f, "enc.output_norm.weight", acct);
        w.out_norm = upload_f32(dev, f, "output_norm.weight", acct);
        for (int64_t l = 0; l < d.n_layer; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            auto mat = [&](const char* n) {
                int t = 0;
                const void* p = upload(dev, f, b + n, &t, acct);
                if (t != w.matrix_type)
                    throw std::runtime_error(b + n + ": the drafter's matrices do not share one type");
                return p;
            };
            w.q.push_back(mat("attn_q.weight"));
            w.k.push_back(mat("attn_k.weight"));
            w.v.push_back(mat("attn_v.weight"));
            w.o.push_back(mat("attn_output.weight"));
            w.gate.push_back(mat("ffn_gate.weight"));
            w.up.push_back(mat("ffn_up.weight"));
            w.down.push_back(mat("ffn_down.weight"));
            w.attn_norm.push_back(upload_f32(dev, f, b + "attn_norm.weight", acct));
            w.ffn_norm.push_back(upload_f32(dev, f, b + "ffn_norm.weight", acct));
            w.q_norm.push_back(upload_f32(dev, f, b + "attn_q_norm.weight", acct));
            w.k_norm.push_back(upload_f32(dev, f, b + "attn_k_norm.weight", acct));
            w.attn_conv_proj.push_back(upload_f32(dev, f, b + "attn_conv_proj.weight", acct));
            w.ffn_conv_proj.push_back(upload_f32(dev, f, b + "ffn_conv_proj.weight", acct));
            w.attn_conv_base.push_back(upload_f32(dev, f, b + "attn_conv_base", acct));
            w.ffn_conv_base.push_back(upload_f32(dev, f, b + "ffn_conv_base", acct));
        }
        w.sel_hidden = upload_f32(dev, f, "selector_hidden.weight", acct);
        w.pred_cb = upload_f32(dev, f, "selector_predecessor.weight", acct);
        w.succ_cb = upload_f32(dev, f, "selector_successor.weight", acct);

        df2 = std::make_unique<gk::Dflash2>(g);
        df2->bind_weights(w);
        df2->bind_target(type_embd, w_embd);
        if ((int64_t) df2->ring_bytes() != drafter_ring_bytes(d))
            throw std::runtime_error("the drafter's ring disagrees with the declaration");

        drafter = std::make_unique<GlimmerDrafter>();
        drafter->d = df2.get();
        drafter->E = E;
        drafter->dev = dev;
        drafter->part = part_drafter(placement);
        // the head: the target's whole output weight (a vocab-split head puts a whole copy beside the
        // drafter - the drafter's select reads every row) with the drafter's own output transforms
        // (llama.cpp's dflash.cpp applies the scale only when nonzero and the cap only above zero)
        const void* full_head = dm.w_head;
        int type_h = dm.type_head;
        if (dm.g.v_n != V) full_head = upload(dev, pack.model, "output.weight", &type_h, acct);
        const auto* vls = f.file->get("dflash.logit_scale");
        const auto* vcap = f.file->get("dflash.final_logit_softcapping");
        const float dscale = vls ? (float) vls->num() : 0.0f;
        drafter->head.type = type_h;
        drafter->head.w = full_head;
        drafter->head.vocab = V;
        drafter->head.width = 1;
        drafter->head.logit_scale = dscale != 0.0f ? dscale : 1.0f;
        drafter->head.softcap = vcap ? (float) vcap->num() : 0.0f;

        tap_of_layer.assign((size_t) n_layer, -1);
        for (size_t k = 0; k < g.taps.size(); ++k) tap_of_layer[(size_t) g.taps[k]] = (int64_t) k;
        n_taps = (int64_t) g.taps.size();
    }

    void bind_member(Member& mb, uint64_t* acct) {
        const GlmMember& g = mb.g;
        gm::set_device(g.dev);
        const gl::LoadedFile& mf = pack.model;
        const int64_t nl = g.layer_end - g.layer_begin;
        mb.layers.resize((size_t) nl);
        mb.lidx.assign((size_t) nl, -1);
        mb.gidx.assign((size_t) nl, -1);
        int64_t nloc = 0, nglob = 0;
        for (int64_t k = 0; k < nl; ++k) {
            const int64_t il = g.layer_begin + k;
            (is_local[(size_t) il] ? mb.lidx[(size_t) k] = nloc++ : mb.gidx[(size_t) k] = nglob++);
            LayerW& W = mb.layers[(size_t) k];
            const std::string b = "blk." + std::to_string(il) + ".";
            W.attn_norm = upload_f32(g.dev, mf, b + "attn_norm.weight", acct);
            W.post_attn_norm = upload_f32(g.dev, mf, b + "post_attention_norm.weight", acct);
            W.q_norm = upload_f32(g.dev, mf, b + "attn_q_norm.weight", acct);
            W.k_norm = upload_f32(g.dev, mf, b + "attn_k_norm.weight", acct);
            W.ffn_norm = upload_f32(g.dev, mf, b + "ffn_norm.weight", acct);
            W.post_ffw_norm = upload_f32(g.dev, mf, b + "post_ffw_norm.weight", acct);
            int tq = 0, tk = 0, tv = 0, tg = 0;
            W.w_q = upload_rows(g.dev, mf, b + "attn_q.weight", g.q0, g.q_n, &tq, acct);
            W.w_gate = upload_rows(g.dev, mf, b + "attn_gate.weight", g.q0, g.q_n, &tg, acct);
            W.w_k = upload_rows(g.dev, mf, b + "attn_k.weight", g.kv0 * hd, g.kv_n * hd, &tk, acct);
            W.w_v = upload_rows(g.dev, mf, b + "attn_v.weight", g.kv0 * hd, g.kv_n * hd, &tv, acct);
            W.w_o = upload_cols(g.dev, mf, b + "attn_output.weight", g.q0, g.q_n, &W.type_o, acct);
            W.w_up = upload_rows(g.dev, mf, b + "ffn_up.weight", g.f0, g.f_n, &W.type_up, acct);
            W.w_gg = upload_rows(g.dev, mf, b + "ffn_gate.weight", g.f0, g.f_n, &W.type_gg, acct);
            W.w_down = upload_cols(g.dev, mf, b + "ffn_down.weight", g.f0, g.f_n, &W.type_down, acct);
            // qkv_gate's contract: the four projections share one type (the published packs do)
            if (tk != tq || tv != tq || tg != tq)
                throw std::runtime_error("layer " + std::to_string(il) +
                                         ": the attention projections do not share one weight type");
            W.type_qkvg = tq;
            for (int t : {tq, W.type_o, W.type_up, W.type_gg, W.type_down})
                if ((t == kTypeF32) != !quant_path)
                    throw std::runtime_error("layer " + std::to_string(il) +
                                             ": an F32 pack must be F32 throughout (the f32 path), a quantised "
                                             "pack quantised throughout (the q8_1 path)");
            if (placement.cpu_slice()) {
                W.h_up = mf.file->tensor_data(*tensor(mf, b + "ffn_up.weight"));
                W.h_gg = mf.file->tensor_data(*tensor(mf, b + "ffn_gate.weight"));
                W.h_down = mf.file->tensor_data(*tensor(mf, b + "ffn_down.weight"));
                if (W.type_up != W.type_down || W.type_gg != W.type_down)
                    throw std::runtime_error("layer " + std::to_string(il) +
                                             ": the CPU slice needs one FFN weight type (gate / up / down)");
                cpu_type = W.type_down;
            }
        }
        mb.next_norm = g.layer_end < n_layer
                           ? upload_f32(g.dev, mf, "blk." + std::to_string(g.layer_end) + ".attn_norm.weight", acct)
                           : upload_f32(g.dev, mf, "output_norm.weight", acct);
        if (g.v_n > 0) mb.w_head = upload_rows(g.dev, mf, "output.weight", g.v0, g.v_n, &mb.type_head, acct);
        mb.ring_block = capacity * g.kv_n * kv_record_bytes(fmt.ring, hd);
        mb.local_fixed = member_local_fixed(pack.geo, g, fmt.ring);
        mb.global_bpc = member_global_bpc(pack.geo, g, fmt.global);

        Dims& d = mb.w.d;
        d.E = E;
        d.hd = hd;
        d.heads = g.heads;
        d.kv_n = g.kv_n;
        d.qdim = g.q_n;
        d.kdim = g.kv_n * hd;
        d.f_n = g.f_n;
        d.ff = FF;
        d.quant = quant_path;
        d.cpu = placement.cpu_slice();
        d.v_n = g.v_n;
        d.hwin = g.v_n > 0 && !(one() && g.v_n == V);
        d.handoff = placement.stages.size() > 1;   // a multi-stage placement hands its residual over
        mb.w.dev = g.dev;
    }

    // The TP groups' Comms at `slots` slots (one per member of a stage with tp > 1).
    void build_comms(int64_t slots) {
        if (slots <= comm_cap) return;
        flags.assign(placement.stages.size(), {});
        peers_recv.assign(placement.stages.size(), {});
        sums_flags.assign(placement.stages.size(), {});
        peers_sums.assign(placement.stages.size(), {});
        const bool fused = fused_tp_switch();
        for (size_t si = 0; si < placement.stages.size(); ++si) {
            const GlmStage& st = placement.stages[si];
            if (st.tp < 2) continue;
            const int64_t max_bytes = slots * E * (int64_t) sizeof(float);
            const int size = (int) st.members.size(), nslots = 2;
            flags[si].assign((size_t) size * nslots, 0);
            peers_recv[si].assign((size_t) size, nullptr);
            // the fused path's chunk-sum exchange (PLAN-gl-speed-collectives): one sums-flag array + one
            // peers' sums-pointer array per stage, and each member a chunk-sum buffer of [size] regions
            // (glm_tp_chunk_stride elements a region).  Nothing is allocated when the switch is off - the
            // unfused path is byte for byte today's.
            size_t sums_bytes = 0;
            if (fused) {
                const int64_t stride = gk::glm_tp_chunk_stride(max_bytes, saguaro::exec::DType::Float32, size);
                sums_bytes = (size_t) size * (size_t) stride * sizeof(float);
                sums_flags[si].assign((size_t) size * nslots, 0);
                peers_sums[si].assign((size_t) size, nullptr);
            }
            std::vector<int> devs;
            for (int mi : st.members) {
                Member& mb = M(mi);
                devs.push_back(mb.g.dev);
                mb.comm.reset();
                gm::set_device(mb.g.dev);
                mb.recv.ensure((size_t) nslots * (size_t) size * (size_t) max_bytes);
                peers_recv[si][(size_t) mb.g.rank] = mb.recv.p;
                if (fused) {
                    mb.sums.ensure(sums_bytes);
                    peers_sums[si][(size_t) mb.g.rank] = mb.sums.p;
                }
            }
            for (int mi : st.members) {
                Member& mb = M(mi);
                gk::GlmTpCommConfig c;
                c.rank = mb.g.rank;
                c.size = size;
                c.devs = devs;
                c.links.assign((size_t) size, st.within);
                c.devices = gm::device_api();
                c.recv = mb.recv.p;
                c.peers_recv = peers_recv[si].data();
                c.flags = flags[si].data();
                c.max_bytes = max_bytes;
                c.slots = nslots;
                c.fused = fused;
                if (fused) {
                    c.sums = mb.sums.p;
                    c.peers_sums = peers_sums[si].data();
                    c.sums_flags = sums_flags[si].data();
                }
                mb.comm = std::make_unique<gk::GlmTpComm>(c);
                if (!mb.comm->valid())
                    throw std::runtime_error("the TP group's Comm on card " + std::to_string(mb.g.dev) + " is invalid");
            }
        }
        comm_cap = slots;
    }

    // The stage hand-offs (glm_handoff.hpp), one per next-stage member, from each stage's first member
    // (the pusher - every member of a TP group holds the same residual after the group's last sum).  The
    // link kind is the stage plan's handoff (row_plan / choose pick it per pair); a None takes the device
    // layer's own pick inside the hand-off.  Built once at bind (the placement is fixed; the hand-off is
    // stateless in slots, unlike the TP groups' Comms).
    void build_handoffs() {
        handoffs.clear();
        handoffs.resize(placement.stages.size());
        for (size_t si = 0; si + 1 < placement.stages.size(); ++si) {
            const GlmStage& st = placement.stages[si];
            Member& src = M(st.members.front());
            for (int mi : placement.stages[si + 1].members) {
                Member& dst = M(mi);
                gk::GlmHandoffConfig c;
                c.kind = st.handoff;
                c.src = src.g.dev;
                c.dst = dst.g.dev;
                c.devices = gm::device_api();
                handoffs[si].push_back(std::make_unique<gk::GlmHandoff>(c));
                if (!handoffs[si].back()->valid())
                    throw std::runtime_error("the stage hand-off from card " + std::to_string(src.g.dev) + " to card " +
                                             std::to_string(dst.g.dev) + " is invalid");
            }
        }
    }

    void grow(int64_t m) {
        // the graph route's staleness (QFN's host_epoch's shape, generate.cpp:9498-9509): the captured
        // graphs bake the buffers' bases, so a grow that re-bases them bumps the generation every key
        // carries - a stale graph is re-captured, never replayed.  (The route's steps run on the owned
        // buffers - run_graph_step never carves the step's ScratchView - so this is the only re-base.)
        bool rebased = false;
        for (auto& mp : members) {
            gm::set_device(mp->g.dev);
            const int64_t old = mp->w.cap;
            mp->w.owned(m);
            if (mp->w.cap != old) rebased = true;
        }
        if (rebased) ++ws_gen;
        build_comms(m);
        x_host.resize((size_t) m * (size_t) E);
        slot_parts.resize((size_t) m);
    }

    sm::Status do_bind(const sm::Model::BindInput& in) {
        pack = gl::load_pack(cfg.pack, cfg.mtp_pack, "");   // (the drafter: the config's second file, else dflash-* beside the pack)
        const gl::Geometry& g = pack.geo;
        E = g.embd;
        V = g.vocab;
        FF = g.ffn;
        n_layer = g.n_layer;
        n_head = g.n_head;
        n_kv = g.n_kv;
        hd = g.head_dim;
        window = g.window;
        capacity = gk::glm_ring_capacity(g.window);
        eps = (float) g.norm_eps;
        post_eps = (float) g.post_eps;
        rope_base = (float) g.freq_base_swa;
        logit_scale = (float) g.logit_scale;
        softcap = (float) g.softcap;
        is_local.assign(g.is_swa.begin(), g.is_swa.end());
        ctx = cfg.max_context > 0 ? std::min(cfg.max_context, g.context) : g.context;
        fmt = kv_formats(pack, kv_override);
        quant_path = !f32_path(pack);
        const bool with_drafter = pack.has_drafter && cfg.drafter;

        // the placement: the caller's, or exec's plan, or the config's device set as describe() placed it
        // (place_config: one card for one device)
        if (!have_placement) {
            if (in.exec) {
                GlmPlaceOpts o;
                o.ffn_align = pack_ffn_align(pack);
                o.drafter = with_drafter;
                if (const std::string e = place(g, *in.exec, o, &placement); !e.empty()) throw std::runtime_error(e);
            } else if (const std::string e = place_config(cfg, pack, with_drafter, &placement); !e.empty()) {
                throw std::runtime_error(e);
            }
            have_placement = true;
        }
        if (placement.drafter_member >= 0 && !with_drafter) placement.drafter_member = -1;
        if (placement.drafter_member < 0 && with_drafter) placement.drafter_member = placement.stages.back().members.front();
        if ((int64_t) placement.members.size() < 1) throw std::runtime_error("the placement has no member");

        {
            const maya::TensorInfo* t = pack.model.tensors.at("token_embd.weight");
            w_embd = pack.model.file->tensor_data(*t);   // host: embd_norm dequantises rows on the host
            type_embd = (int) t->type;
        }
        members.clear();
        weight_bytes_of.assign(placement.members.size(), 0);
        for (int i = 0; i < placement.n(); ++i) {
            members.push_back(std::make_unique<Member>());
            members.back()->g = placement.members[(size_t) i];
            members.back()->index = i;
        }
        for (int i = 0; i < placement.n(); ++i) bind_member(M(i), &weight_bytes_of[(size_t) i]);
        if (placement.cpu_slice() && cpu_type < 0) throw std::runtime_error("the CPU slice found no FFN weights");
        cpu_threads = std::max<int64_t>(1, (int64_t) std::thread::hardware_concurrency() / 2);
        if (with_drafter) {
            Member& dm = M(placement.drafter_member);
            gm::set_device(dm.g.dev);
            bind_drafter(dm, &weight_bytes_of[(size_t) placement.drafter_member]);
            dm.w.d.n_taps = n_taps;
        }
        build_handoffs();

        spec = describe_placed(pack, placement, kv_override, with_drafter);
        if (spec.info.layers != n_layer) throw std::runtime_error("the declaration failed on a loaded pack");
        // the scratch the model carves from a step's ScratchView (per card: the largest member's carve)
        {
            std::vector<Dims> dims;
            for (auto& mp : members) dims.push_back(mp->w.d);
            spec.scratch = [dims](const sm::StepShape& shape) {
                const int64_t slots = std::max<int64_t>(
                    16, (int64_t) std::max(1, shape.rows) * (int64_t) std::max(1, shape.width));
                uint64_t b = 0;
                for (const Dims& d : dims) b = std::max<uint64_t>(b, carve_bytes(d, slots));
                return b;
            };
        }
        // the graph route (PLAN-gl-speed-graphs's technique 1; glm_graphs.hpp names the decisions, its
        // test pins them): the switch, the backend's facts, the placement - one answer for the binding.
        // The streams are created here (blocking: the TP protocol's legacy-stream copies order on them -
        // glm_mem.hpp's note) and the pinned staging rides the grow below.
        {
            const int sw = gg::graph_switch_value(std::getenv("SAGUARO_GLM_GRAPHS"));
            int min_cc = 0;
            for (size_t i = 0; i < placement.members.size(); ++i) {
                const int cc = gm::device_cc(placement.members[i].dev);
                if (i == 0 || cc < min_cc) min_cc = cc;
            }
            graph_route = gg::graph_mode(sw, gm::device_backend(), placement.cpu_slice(), gm::graphs_native(),
                                         min_cc);
            if (graph_route != gg::kGraphsOff) {
                std::vector<int> stage_tp;
                std::vector<int64_t> stage_layers;
                for (const GlmStage& st : placement.stages) {
                    stage_tp.push_back(st.tp);
                    stage_layers.push_back(st.layer_end - st.layer_begin);
                }
                segs = gg::segment_plan((int) placement.stages.size(), stage_tp.data(), stage_layers.data(),
                                        placement.cpu_slice());
                if (segs.empty()) graph_route = gg::kGraphsOff;   // defensive: the plan refuses only what is off already
                else std::fprintf(stderr, "glimmer: SAGUARO_GLM_GRAPHS on: the decode step replays captured graphs\n");
                std::vector<int> member_stage;
                for (const GlmMember& g : placement.members) member_stage.push_back(g.stage);
                seg_xin = gg::segment_entry_xin(segs, member_stage);
                graph_cache.assign(segs.size() * std::max<size_t>(1, placement.members.size()), CapturedSeg{});
                splits_stage.assign(placement.members.size(), {});
                for (size_t i = 0; i < placement.members.size(); ++i)
                    splits_stage[i].assign((size_t) std::max<int64_t>(0, placement.members[i].layer_end -
                                                                           placement.members[i].layer_begin), 0);
                for (auto& mp : members) {
                    gm::set_device(mp->g.dev);
                    mp->w.graph_stage = true;
                    mp->stream = gm::stream_create();
                }
                // the taps' sources: the stages whose range holds a tap layer (their front member's copy
                // feeds the drafter's ring; the runner drains them before feed_drafter reads it)
                for (const GlmStage& st : placement.stages) {
                    bool has = false;
                    for (int64_t il = st.layer_begin; il < st.layer_end; ++il)
                        if (n_taps && tap_of_layer[(size_t) il] >= 0) has = true;
                    if (has) tap_sources.push_back(st.members.front());
                }
            }
        }

        // the planner-sized bind: the rows the plan guarantees x the widest step, allocated now (nothing
        // grows on the decode path for a step inside the plan)
        int64_t cap = kReadSub;
        if (in.plan && in.plan->parallel > 0) cap = std::max<int64_t>(cap, (int64_t) in.plan->parallel * kReadSub);
        grow(cap);
        bound = true;
        return {};
    }

    // ---- the state parts: one row's view against the declaration, for positions [p0, p0 + n)

    sm::Status check_row(const sm::SeqView& r, int64_t n) const {
        const std::string who = "conversation " + std::to_string(r.conv);
        if (r.pos < 0) return fail(who + ": a negative position");
        if (r.pos + n > ctx)
            return fail(who + ": positions up to " + std::to_string(r.pos + n) + " are past the context " +
                        std::to_string(ctx));
        if (r.kv.parts.size() < (size_t) 2 * members.size())
            return fail(who + ": the call carries " + std::to_string(r.kv.parts.size()) + " parts, the placement " +
                        std::to_string(2 * members.size()) + " (kv_global / kv_local per card)");
        for (const auto& mp : members) {
            const Member& mb = *mp;
            const sm::PartView& lp = r.kv.parts[(size_t) part_local(mb.index)];
            if (mb.local_fixed > 0 && (!lp.vram.base || lp.vram.bytes < (uint64_t) mb.local_fixed))
                return fail(who + ": kv_local of card " + std::to_string(mb.g.dev) + " is below its " +
                            std::to_string(mb.local_fixed) + " B");
            const sm::PartView& gp = r.kv.parts[(size_t) part_global(mb.index)];
            if (mb.global_bpc == 0) continue;   // a stage without global layers
            const uint64_t bpc = (uint64_t) mb.global_bpc;
            if (gp.split < 0 || gp.host.cells < gp.split || gp.vram.cells < 0)
                return fail(who + ": kv_global's split / cells are inconsistent");
            if ((gp.split > 0 && (!gp.host.base || gp.host.bytes < (uint64_t) gp.host.cells * bpc)) ||
                (gp.vram.cells > 0 && (!gp.vram.base || gp.vram.bytes < (uint64_t) gp.vram.cells * bpc)))
                return fail(who + ": a kv_global region is smaller than its cells");
            if (r.pos + n > gp.split + gp.vram.cells)
                return fail(who + ": kv_global holds " + std::to_string(gp.split + gp.vram.cells) +
                            " positions, the call writes up to " + std::to_string(r.pos + n));
        }
        return {};
    }

    // The slot's stores for layer il (in member mb's range), from its row's parts (glm_spec.hpp's
    // layouts at the member's K/V heads).
    void stage_stores(Member& mb, int64_t il, int64_t m) {
        const int64_t k = il - mb.g.layer_begin;
        const bool local = is_local[(size_t) il] != 0;
        const int64_t rec = kv_record_bytes(fmt.global, hd);
        for (int64_t s = 0; s < m; ++s) {
            const sm::PartView* parts = slot_parts[(size_t) s];
            if (local) {
                const int64_t li = mb.lidx[(size_t) k];
                char* base = (char*) parts[part_local(mb.index)].vram.base;
                gk::GlmRingStore& st = mb.w.rings[(size_t) s];
                st.k = base + (size_t) (li * 2 + 0) * (size_t) mb.ring_block;
                st.v = base + (size_t) (li * 2 + 1) * (size_t) mb.ring_block;
                st.capacity = capacity;
                st.window = window;
                st.fmt = fmt.ring;
            } else {
                const int64_t gi = mb.gidx[(size_t) k];
                const sm::PartView& gp = parts[part_global(mb.index)];
                const int64_t hb = gp.host.cells * mb.g.kv_n * rec;
                const int64_t vb = gp.vram.cells * mb.g.kv_n * rec;
                // the kernels want four region bases; an empty region (no host tier, or no vram window)
                // takes the other's base - it is never read (its cells are 0)
                char* hbase = (char*) (gp.host.base ? gp.host.base : gp.vram.base);
                char* vbase = (char*) (gp.vram.base ? gp.vram.base : gp.host.base);
                gk::GlmGlobalStore& st = mb.w.globals[(size_t) s];
                st.host_k = hbase + (size_t) (gi * 2 + 0) * (size_t) hb;
                st.host_v = hbase + (size_t) (gi * 2 + 1) * (size_t) hb;
                st.vram_k = vbase + (size_t) (gi * 2 + 0) * (size_t) vb;
                st.vram_v = vbase + (size_t) (gi * 2 + 1) * (size_t) vb;
                st.host_cap = gp.host.cells;
                st.vram_cap = gp.vram.cells;
                st.split = gp.split;
                st.n = mb.w.pos[s];   // the slot's own depth: it sees positions below it, then its own append
                st.fmt = fmt.global;
            }
        }
    }

    // The stage's all-reduce of buffer b (m slots x E) in member order: every member pushes, then every
    // member completes (the concurrency the per-card streams give; one host thread drives the group).
    // Under GLM_TP_FUSE the sum runs as the fused reduce-scatter + all-gather (PLAN-gl-speed-
    // collectives, DS4's ar_rs shape): the same push phase, then a reduce_chunk phase (every member sums
    // its own chunk in member order and pushes that chunk-sum to every peer) and a complete_chunk phase
    // (every member gathers the peers' chunk-sums) - three push-then-complete rounds, so no member ever
    // waits on a chunk-sum that has not been pushed yet.  The bits are the unfused path's either way
    // (glm_tp_sum's one body in member order), so greedy output is identical - the switch is the A/B's arm.
    void all_reduce(const GlmStage& st, int b, int64_t m) {
        const size_t bytes = (size_t) m * (size_t) E * sizeof(float);
        const bool fused = M(st.members.front()).comm->fused();
        for (int mi : st.members) {
            Member& mb = M(mi);
            gm::set_device(mb.g.dev);
            if (!mb.comm->push_reduce(nullptr, mb.w.p[b], bytes, saguaro::exec::DType::Float32))
                throw std::runtime_error("the TP all-reduce's push refused on card " + std::to_string(mb.g.dev));
        }
        if (fused) {
            for (int mi : st.members) {
                Member& mb = M(mi);
                gm::set_device(mb.g.dev);
                if (!mb.comm->reduce_chunk(nullptr, mb.w.p[b]))
                    throw std::runtime_error("the TP all-reduce's reduce-scatter refused on card " +
                                             std::to_string(mb.g.dev));
            }
            for (int mi : st.members) {
                Member& mb = M(mi);
                gm::set_device(mb.g.dev);
                if (!mb.comm->complete_chunk(nullptr, mb.w.p[b]))
                    throw std::runtime_error("the TP all-reduce's all-gather refused on card " +
                                             std::to_string(mb.g.dev));
            }
            return;
        }
        for (int mi : st.members) {
            Member& mb = M(mi);
            gm::set_device(mb.g.dev);
            if (!mb.comm->complete_reduce(nullptr, mb.w.p[b]))
                throw std::runtime_error("the TP all-reduce refused on card " + std::to_string(mb.g.dev));
        }
    }

    // One member's layer attention run, in the walk's order.  `stream` null is the direct path (the
    // entries device-sync every launch); the graph route passes the member's stream, the pinned staging
    // (graph_stage) and the split count the staging resolved (splits - the entry's policy reads the same
    // staging, so the two agree; the graph bakes the value the key carries).
    void attention(Member& mb, int64_t il, int64_t m, void* stream, bool graph_stage, int64_t splits) {
        Work& w = mb.w;
        const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
        const bool local = is_local[(size_t) il] != 0;
        const int64_t qd = w.d.qdim, kd = w.d.kdim;
        if (quant_path) {
            mk::qkv_gate(W.type_qkvg, W.w_q, W.w_gate, W.w_k, W.w_v, w.f(B_CUR), w.p[B_XQ], w.f(B_Q), w.f(B_GATE),
                         w.f(B_KK), w.f(B_VV), E, qd, qd, kd, kd, m, stream);
        } else {
            mk::gemv(W.type_qkvg, W.w_q, w.f(B_CUR), w.f(B_Q), E, qd, m, stream);
            mk::gemv(W.type_qkvg, W.w_gate, w.f(B_CUR), w.f(B_GATE), E, qd, m, stream);
            mk::gemv(W.type_qkvg, W.w_k, w.f(B_CUR), w.f(B_KK), E, kd, m, stream);
            mk::gemv(W.type_qkvg, W.w_v, w.f(B_CUR), w.f(B_VV), E, kd, m, stream);
        }
        stage_stores(mb, il, m);
        gk::GlmStepBufs bufs;
        bufs.q_normed = w.f(B_QN);
        bufs.k_normed = w.f(B_KN);
        bufs.views = (mk::GlmKvView*) w.p[B_VIEWS];
        bufs.views_host = graph_stage ? (mk::GlmKvView*) w.views_pin : w.views_host.data();
        bufs.plan = (gk::GlmAppendPlan*) w.p[B_PLAN];
        bufs.plan_host = graph_stage ? (gk::GlmAppendPlan*) w.plan_pin : w.plan_host.data();
        bufs.partials = w.f(B_PART);
        const mk::GlmAttnShapes shapes{m, w.d.heads, w.d.kv_n, hd};
        gk::glm_attn_decode_step(w.f(B_Q), w.f(B_KK), w.f(B_VV), w.f(B_GATE), W.q_norm, W.k_norm, w.pos, local,
                                 rope_base, eps, local ? w.rings.data() : nullptr, local ? nullptr : w.globals.data(),
                                 shapes, local ? fmt.ring : fmt.global, splits, bufs, w.f(B_AOUT), w.f(B_GATED),
                                 nullptr, stream);
        if (quant_path) {
            mk::quantize_q8_1(w.f(B_GATED), w.p[B_GATEDQ], qd, m, stream);
            mk::gemv_q(W.type_o, W.w_o, w.p[B_GATEDQ], w.f(B_Y), qd, E, m, stream);
        } else {
            mk::gemv(W.type_o, W.w_o, w.f(B_GATED), w.f(B_Y), qd, E, m, stream);
        }
    }

    // The card's FFN rows (after the first sandwich has written res / pre / preq).
    void ffn_card(Member& mb, int64_t il, int64_t m, void* stream) {
        Work& w = mb.w;
        const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
        const int64_t fn = w.d.f_n;
        if (quant_path) {
            mk::gemv_q(W.type_up, W.w_up, w.p[B_PREQ], w.f(B_UP), E, fn, m, stream);
            mk::gemv_q(W.type_gg, W.w_gg, w.p[B_PREQ], w.f(B_GT), E, fn, m, stream);
            mk::swiglu(w.f(B_GT), w.f(B_UP), w.f(B_ACT), w.p[B_ACTQ], fn, m, stream);
            mk::gemv_q(W.type_down, W.w_down, w.p[B_ACTQ], w.f(B_DOWN), fn, E, m, stream);
        } else {
            mk::gemv(W.type_up, W.w_up, w.f(B_PRE), w.f(B_UP), E, fn, m, stream);
            mk::gemv(W.type_gg, W.w_gg, w.f(B_PRE), w.f(B_GT), E, fn, m, stream);
            mk::swiglu(w.f(B_GT), w.f(B_UP), w.f(B_ACT), nullptr, fn, m, stream);
            mk::gemv(W.type_down, W.w_down, w.f(B_ACT), w.f(B_DOWN), fn, E, m, stream);
        }
    }

    // The FFN with the CPU slice beside the card (Q8): the activations to the host, the card's rows
    // launched, the CPU's rows computed meanwhile, the CPU's partial joined at the down sum (card, cpu).
    void ffn_with_cpu(Member& mb, int64_t il, int64_t m) {
        Work& w = mb.w;
        const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
        if (quant_path) gm::d2h(w.h_preq.data(), w.p[B_PREQ], mk::q8_1_bytes(E, m));
        else gm::d2h(w.h_pre.data(), w.p[B_PRE], (size_t) m * (size_t) E * sizeof(float));
        ffn_card(mb, il, m, nullptr);   // asynchronous on a card: the CPU's share below runs beside it
        gk::CpuSliceStats stats;
        if (quant_path)
            gk::ffn_share_q(cpu_type, W.h_gg, W.h_up, W.h_down, w.h_preq.data(), w.h_actq.data(), w.h_part.data(), E,
                            FF, placement.cpu_j0, placement.cpu_j1, m, cpu_threads, &stats);
        else
            gk::ffn_share(cpu_type, W.h_gg, W.h_up, W.h_down, w.h_pre.data(), w.h_act.data(), w.h_part.data(), E, FF,
                          placement.cpu_j0, placement.cpu_j1, m, cpu_threads, &stats);
        cpu_ms = stats.ms;
        gm::h2d(w.p[B_CPUP], w.h_part.data(), (size_t) m * (size_t) E * sizeof(float));
        gk::GlmTpPartsF32 parts{};
        parts.p[0] = w.f(B_DOWN);
        parts.p[1] = w.f(B_CPUP);
        gk::glm_tp_sum_f32(parts, 2, w.f(B_DOWN), m * E, nullptr);
    }

    // ---- the walk over m slots: tokens (host) at pos with slot_parts set; the final norm in the last
    // stage's members' cur

    void walk(const int32_t* tokens, int64_t m) {
        mk::embd_norm(type_embd, w_embd, tokens, eps, E, m, x_host.data(), nullptr);
        const size_t act = (size_t) m * (size_t) E * sizeof(float);
        for (int mi : placement.stages.front().members) {
            Member& mb = M(mi);
            gm::set_device(mb.g.dev);
            gm::h2d(mb.w.p[B_X], x_host.data(), act);
            mk::rms_norm(mb.w.f(B_X), mb.layers[0].attn_norm, eps, E, m, mb.w.f(B_CUR), nullptr);
            mb.w.xin = B_X;
        }
        for (size_t si = 0; si < placement.stages.size(); ++si) {
            const GlmStage& st = placement.stages[si];
            const bool tp = st.tp > 1;
            for (int64_t il = st.layer_begin; il < st.layer_end; ++il) {
                if (n_taps && tap_of_layer[(size_t) il] >= 0) {
                    Member& src = M(st.members.front());
                    Member& dm = M(placement.drafter_member);
                    gm::set_device(dm.g.dev);
                    gm::d2d_2d(dm.w.f(B_TAPS) + (size_t) tap_of_layer[(size_t) il] * (size_t) E,
                               (size_t) (n_taps * E) * sizeof(float), src.w.p[src.w.xin], (size_t) E * sizeof(float),
                               (size_t) E * sizeof(float), (size_t) m);
                }
                for (int mi : st.members) {
                    gm::set_device(M(mi).g.dev);
                    attention(M(mi), il, m, nullptr, false, 0);
                }
                if (tp) all_reduce(st, B_Y, m);
                for (int mi : st.members) {
                    Member& mb = M(mi);
                    gm::set_device(mb.g.dev);
                    const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
                    mk::sandwich(mb.w.f(B_Y), mb.w.f(mb.w.xin), W.post_attn_norm, W.ffn_norm, post_eps, eps,
                                 mb.w.f(B_RES), mb.w.f(B_PRE), quant_path ? mb.w.p[B_PREQ] : nullptr, E, m, nullptr);
                    if (placement.cpu_slice() && !tp) ffn_with_cpu(mb, il, m);
                    else ffn_card(mb, il, m, nullptr);
                }
                if (tp) all_reduce(st, B_DOWN, m);
                for (int mi : st.members) {
                    Member& mb = M(mi);
                    gm::set_device(mb.g.dev);
                    const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
                    // l_out + the next block's pre-norm (the next layer's attn_norm, or the output norm)
                    const float* next_w = il + 1 < mb.g.layer_end ? mb.layers[(size_t) (il + 1 - mb.g.layer_begin)].attn_norm
                                                                  : mb.next_norm;
                    const int xout = mb.w.xin == B_X ? B_X2 : B_X;
                    mk::sandwich(mb.w.f(B_DOWN), mb.w.f(B_RES), W.post_ffw_norm, next_w, post_eps, eps,
                                 mb.w.f(xout), mb.w.f(B_CUR), nullptr, E, m, nullptr);
                    mb.w.xin = xout;
                }
            }
            if (si + 1 < placement.stages.size()) {
                // The stage hand-off (PLAN-gl-speed-tp): the source member pushes the stage's whole
                // hand-off - the residual and the normed input, staged contiguous on the source - to
                // every member of the next stage, in the plan's two phases: every push issued, then
                // every one completed (the concurrency the per-card streams give; one host thread
                // drives the hand-off).  One transfer per destination: a token crosses the socket once.
                // The source's kernels have landed (the null-stream path's every entry device-syncs;
                // on a card with streams the push orders on them - the engine's / P9's wiring).
                Member& src = M(st.members.front());
                const std::vector<std::unique_ptr<gk::GlmHandoff>>& hs = handoffs[si];
                gm::set_device(src.g.dev);
                char* const hand = (char*) src.w.p[B_HAND];
                gm::d2d(hand, src.w.p[src.w.xin], act);
                gm::d2d(hand + act, src.w.p[B_CUR], act);
                for (size_t di = 0; di < hs.size(); ++di) {
                    Member& dst = M(placement.stages[si + 1].members[di]);
                    if (!hs[di]->push(nullptr, dst.w.p[B_HAND], hand, 2 * act))
                        throw std::runtime_error("the stage hand-off's push refused on card " +
                                                 std::to_string(dst.g.dev));
                }
                for (size_t di = 0; di < hs.size(); ++di) {
                    Member& dst = M(placement.stages[si + 1].members[di]);
                    if (!hs[di]->complete(nullptr))
                        throw std::runtime_error("the stage hand-off refused on card " + std::to_string(dst.g.dev));
                    gm::set_device(dst.g.dev);
                    gm::d2d(dst.w.p[B_X], dst.w.p[B_HAND], act);
                    gm::d2d(dst.w.p[B_CUR], (char*) dst.w.p[B_HAND] + act, act);
                    dst.w.xin = B_X;
                }
            }
        }
    }

    // The head over slots [first, first + n) into win (n cells x vocab): every last-stage member's vocab
    // rows, straight into the window on one card holding the whole head, else through its shard buffer.
    // `stream` null is the direct path (the window gather synchronous); the graph route passes the
    // member's stream (the gather an async 2D copy on it - captured with the segment).
    void head_into_member(Member& mb, int64_t first, int64_t n, float* win, void* stream) {
        gm::set_device(mb.g.dev);
        const float* h = mb.w.f(B_CUR) + (size_t) first * (size_t) E;
        const bool direct = !mb.w.d.hwin;
        float* out = direct ? win : mb.w.f(B_HWIN);
        const int64_t vocab = direct ? V : mb.g.v_n;
        if (quant_path) {
            mk::quantize_q8_1(h, mb.w.p[B_HQ], E, n, stream);
            gk::head_q(mb.type_head, mb.w_head, mb.w.p[B_HQ], out, E, vocab, n, 1, 0, vocab, logit_scale, softcap,
                       stream);
        } else {
            gk::head(mb.type_head, mb.w_head, h, out, E, vocab, n, 1, 0, vocab, logit_scale, softcap, stream);
        }
        if (!direct) {
            if (stream)
                gm::d2d_2d_async(win + mb.g.v0, (size_t) V * sizeof(float), out,
                                 (size_t) mb.g.v_n * sizeof(float), (size_t) mb.g.v_n * sizeof(float), (size_t) n,
                                 stream);
            else
                gm::d2d_2d(win + mb.g.v0, (size_t) V * sizeof(float), out, (size_t) mb.g.v_n * sizeof(float),
                           (size_t) mb.g.v_n * sizeof(float), (size_t) n);
        }
    }
    void head_into(int64_t first, int64_t n, float* win) {
        for (int mi : placement.stages.back().members) head_into_member(M(mi), first, n, win, nullptr);
    }

    // Every position's taps into its row's drafter ring (rows' slots contiguous: [first, first + n)).
    void feed_drafter(const sm::SeqView& r, int64_t first, int64_t n) {
        const int part = part_drafter(placement);
        if (!df2 || (int) r.kv.parts.size() <= part) return;
        Member& dm = M(placement.drafter_member);
        gm::set_device(dm.g.dev);
        const sm::PartView& dp = r.kv.parts[(size_t) part];
        if (!dp.vram.base || dp.vram.bytes < df2->ring_bytes())
            throw std::runtime_error("conversation " + std::to_string(r.conv) + "'s drafter_kv part is below " +
                                     std::to_string(df2->ring_bytes()) + " B");
        df2->use_ring((float*) dp.vram.base);
        try {
            df2->context(dm.w.f(B_TAPS) + (size_t) first * (size_t) (n_taps * E), n, dm.w.pos[first]);
        } catch (...) {
            df2->use_ring(nullptr);
            throw;
        }
        df2->use_ring(nullptr);
    }

    void set_slots(int64_t s, int64_t p, const sm::PartView* parts) {
        for (auto& mp : members) mp->w.pos[s] = p;
        slot_parts[(size_t) s] = parts;
    }

    void sync_all() {
        for (auto& mp : members) gm::sync_dev(mp->g.dev);
    }

    // A ScratchView large enough for the step is the one-card workspace (ARCH 3: the runtime plans the
    // step's scratch); several cards, or a smaller view, run on the owned buffers.
    void workspace(const sm::ScratchView& sv, int64_t m) {
        if (one() && sv.ptr && sv.bytes >= carve_bytes(M(0).w.d, m) && (sv.dev < 0 || sv.dev == M(0).g.dev)) {
            M(0).w.carve(sv.ptr, m);
            build_comms(m);
            x_host.resize(std::max(x_host.size(), (size_t) m * (size_t) E));
            slot_parts.resize(std::max(slot_parts.size(), (size_t) m));
            return;
        }
        grow(m);
    }

    // ---- the graph route's runner (PLAN-gl-speed-graphs's technique 1; glm_graphs.hpp names the
    // decisions) ----------------------------------------------------------------------------------------
    //
    // The step's device work in SEGMENTS: the host-driven points stay on the host - the TP groups'
    // all-reduces (GlmTpComm's push / complete), a stage boundary's hand-off (GlmHandoff's push /
    // complete), embd_norm's host embedding read, the input copy, the drafter's own work - and every
    // run between two of those is one graph per (member, segment, shape key), captured in QFN's shape
    // (engines/qfn/src/core/mtp.cpp:1586-1604's finish_capture: begin / end / instantiate / upload) and
    // re-captured when the baked facts move (engines/qfn/src/program/generate.cpp:9498-9509's
    // graphs_stale: "the captured graphs bake the host bases; ... they are stale - refuse to replay
    // them").  The bodies below are the walk's own calls in the walk's order, on the member's stream:
    // the entries' null-stream device sync becomes a no-op (glimmer_linear.cu:66-72, glm_attn.cu:52-57),
    // which is the technique's whole win - the ~1,190 sync'd launches a step (UPSTREAM-glimmer.md:63-71)
    // become segment-graph launches plus the protocols' own data dependencies.  The walk above is
    // untouched: the route OFF is today's path byte for byte (the A/B's old arm).

    // The members a segment runs over: its stage's (the head: the last stage's - the plan's seg.stage).
    std::vector<int> seg_members(const gg::SegSpec& seg) const {
        return placement.stages[(size_t) seg.stage].members;
    }

    // The step's host staging (the plan's "the step's host reads move off the critical path"): per
    // member, per layer, the append plan and the views resolved into the pinned staging - the same
    // inline resolution the entries run (glm_store.hpp) - the global store's depth bookkeeping (the
    // entry's, glm_attn.cu:500-503) and the split-count policy's answer per layer (the entry's step 5,
    // glm_attn.cu:517-522).  Pure host work over host descriptors: no device sync anywhere in it.
    void stage_step(int64_t m) {
        for (auto& mp : members) {
            Member& mb = *mp;
            Work& w = mb.w;
            const mk::GlmAttnShapes shapes{m, w.d.heads, w.d.kv_n, hd};
            gk::GlmAppendPlan* const plan = (gk::GlmAppendPlan*) w.plan_pin;
            mk::GlmKvView* const views = (mk::GlmKvView*) w.views_pin;
            for (int64_t k = 0; k < (int64_t) mb.layers.size(); ++k) {
                const int64_t il = mb.g.layer_begin + k;
                stage_stores(mb, il, m);
                const bool local = is_local[(size_t) il] != 0;
                for (int64_t r = 0; r < m; ++r) {
                    const bool ok = local ? gk::glm_ring_plan(w.rings[(size_t) r], shapes, w.pos[r], &plan[r])
                                          : gk::glm_global_plan(w.globals[(size_t) r], shapes, w.pos[r], &plan[r]);
                    if (!ok) throw std::runtime_error("glimmer: a step's position has no room in a K/V store");
                }
                if (!local) {
                    for (int64_t r = 0; r < m; ++r) {   // the entry's depth bookkeeping, in its place
                        const int64_t n = w.pos[r] + 1;
                        if (w.globals[(size_t) r].n < n) w.globals[(size_t) r].n = n;
                    }
                }
                if (local) gk::glm_ring_views(w.rings.data(), w.pos, shapes, m, views);
                else gk::glm_global_views(w.globals.data(), shapes, m, views);
                int64_t nsplits = 1;
                for (int64_t u = 0; u < m * w.d.kv_n; ++u)
                    nsplits = std::max(nsplits, mk::glimmer_attn_splits_for(views[u].len));
                splits_stage[(size_t) mb.index][(size_t) k] = nsplits;
            }
        }
    }

    // One segment's body - the walk's calls, in the walk's order, on the member's stream.  The caller
    // sets mb.w.xin to the segment's entry state first (seg_xin: a segment captured alone still reads
    // the residual buffer the walk would have it read).
    void seg_attention(Member& mb, const GlmStage& st, int64_t il, void* stream, bool taps) {
        if (taps && n_taps && tap_of_layer[(size_t) il] >= 0) {
            // the walk's taps gather (its :970-977), as one async 2D copy on the member's stream
            Member& src = M(st.members.front());
            Member& dm = M(placement.drafter_member);
            const size_t row = (size_t) E * sizeof(float);
            gm::set_device(src.g.dev);
            gm::d2d_2d_async(dm.w.f(B_TAPS) + (size_t) tap_of_layer[(size_t) il] * (size_t) E,
                             (size_t) (n_taps * E) * sizeof(float), src.w.p[src.w.xin], row, row, staged_m, stream);
        }
        const int64_t k = il - mb.g.layer_begin;
        attention(mb, il, staged_m, stream, true, splits_stage[(size_t) mb.index][(size_t) k]);
    }
    void seg_sandwich1(Member& mb, int64_t il, void* stream) {
        Work& w = mb.w;
        const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
        mk::sandwich(w.f(B_Y), w.f(w.xin), W.post_attn_norm, W.ffn_norm, post_eps, eps, w.f(B_RES), w.f(B_PRE),
                     quant_path ? w.p[B_PREQ] : nullptr, E, staged_m, stream);
        ffn_card(mb, il, staged_m, stream);
    }
    void seg_sandwich2(Member& mb, int64_t il, void* stream) {
        Work& w = mb.w;
        const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
        const float* next_w = il + 1 < mb.g.layer_end ? mb.layers[(size_t) (il + 1 - mb.g.layer_begin)].attn_norm
                                                      : mb.next_norm;
        const int xout = w.xin == B_X ? B_X2 : B_X;
        mk::sandwich(w.f(B_DOWN), w.f(B_RES), W.post_ffw_norm, next_w, post_eps, eps, w.f(xout), w.f(B_CUR),
                     nullptr, E, staged_m, stream);
        w.xin = xout;
    }
    // The hand-off's staging (the walk's boundary block, :1014-1034): the source stages its whole
    // hand-off contiguous as the segment's last copies; the destination splits it into B_X / B_CUR as
    // its first.  The push / complete stays on the host between the two segments (the protocol is the
    // step's data dependency - glm_handoff.hpp's two phases).
    void seg_handoff_out(Member& src, void* stream) {
        const size_t act = (size_t) staged_m * (size_t) E * sizeof(float);
        char* const hand = (char*) src.w.p[B_HAND];
        gm::d2d_async(hand, src.w.p[src.w.xin], act, stream);
        gm::d2d_async(hand + act, src.w.p[B_CUR], act, stream);
    }
    void seg_handoff_in(Member& dst, void* stream) {
        const size_t act = (size_t) staged_m * (size_t) E * sizeof(float);
        gm::d2d_async(dst.w.p[B_X], dst.w.p[B_HAND], act, stream);
        gm::d2d_async(dst.w.p[B_CUR], (char*) dst.w.p[B_HAND] + act, act, stream);
        dst.w.xin = B_X;
    }

    void run_segment(const gg::SegSpec& seg, int mi, void* stream) {
        Member& mb = M(mi);
        Work& w = mb.w;
        const GlmStage& st = placement.stages[(size_t) seg.stage];
        const int n_stages = (int) placement.stages.size();
        switch (seg.kind) {
            case gg::kSegWhole: {
                // the whole step as one graph (the plan's phrase): the input norm, every layer, the head
                mk::rms_norm(w.f(B_X), mb.layers[0].attn_norm, eps, E, staged_m, w.f(B_CUR), stream);
                for (int64_t il = 0; il < n_layer; ++il) {
                    seg_attention(mb, st, il, stream, true);
                    seg_sandwich1(mb, il, stream);
                    seg_sandwich2(mb, il, stream);
                }
                head_into_member(mb, 0, staged_m, logits_win, stream);
                break;
            }
            case gg::kSegStage: {
                if (seg.stage == 0)
                    mk::rms_norm(w.f(B_X), mb.layers[0].attn_norm, eps, E, staged_m, w.f(B_CUR), stream);
                else
                    seg_handoff_in(mb, stream);
                for (int64_t il = st.layer_begin; il < st.layer_end; ++il) {
                    seg_attention(mb, st, il, stream, true);
                    seg_sandwich1(mb, il, stream);
                    seg_sandwich2(mb, il, stream);
                }
                if (seg.stage + 1 < n_stages) seg_handoff_out(mb, stream);
                break;
            }
            case gg::kSegTpAttn: {
                if (seg.stage == 0 && seg.layer == 0)
                    mk::rms_norm(w.f(B_X), mb.layers[0].attn_norm, eps, E, staged_m, w.f(B_CUR), stream);
                else if (seg.layer == 0 && seg.stage > 0)
                    seg_handoff_in(mb, stream);
                seg_attention(mb, st, st.layer_begin + seg.layer, stream, mi == (int) st.members.front());
                break;
            }
            case gg::kSegTpFfn:
                seg_sandwich1(mb, st.layer_begin + seg.layer, stream);
                break;
            case gg::kSegTpSandwich: {
                seg_sandwich2(mb, st.layer_begin + seg.layer, stream);
                // stage on the front member only: handoff_phase pushes from the front member's B_HAND
                // (every member's residual is identical after the stage's all-reduces), so the other
                // members' staging copies are redundant device work at every boundary - the walk stages
                // from the front alone (:1127), so this keeps the two alike (REVIEW-RESULT's N3)
                if (mi == (int) st.members.front() && seg.layer + 1 == st.layer_end - st.layer_begin &&
                    seg.stage + 1 < n_stages)
                    seg_handoff_out(mb, stream);
                break;
            }
            case gg::kSegHead:
                head_into_member(mb, 0, staged_m, logits_win, stream);
                break;
        }
    }

    // The hand-off's two phases (glm_handoff.hpp), minus the staging the segments carry: every push
    // issued, then every one completed (the walk's block's protocol half, :1020-1029).
    void handoff_phase(int si) {
        Member& src = M(placement.stages[(size_t) si].members.front());
        const std::vector<std::unique_ptr<gk::GlmHandoff>>& hs = handoffs[(size_t) si];
        const size_t act = (size_t) staged_m * (size_t) E * sizeof(float);
        char* const hand = (char*) src.w.p[B_HAND];
        gm::set_device(src.g.dev);
        for (size_t di = 0; di < hs.size(); ++di) {
            Member& dst = M(placement.stages[(size_t) si + 1].members[di]);
            if (!hs[di]->push(nullptr, dst.w.p[B_HAND], hand, 2 * act))
                throw std::runtime_error("the stage hand-off's push refused on card " +
                                         std::to_string(dst.g.dev));
        }
        for (size_t di = 0; di < hs.size(); ++di) {
            Member& dst = M(placement.stages[(size_t) si + 1].members[di]);
            if (!hs[di]->complete(nullptr))
                throw std::runtime_error("the stage hand-off refused on card " + std::to_string(dst.g.dev));
        }
    }

    // One segment's baked facts (QFN's host_epoch's shape): the step's cells, the segment's layers'
    // split counts, the workspace generation, the logits window (the head-carrying segments).  The
    // split counts ride exactly (graph_key_match memcmp's - a collision would replay a graph at the
    // wrong split count, and the split count is the bits: glimmer_splitk.hpp's "the order is the
    // contract"); the per-segment scope keeps a layer's split change to that layer's segments.
    gg::GraphKey seg_key(const gg::SegSpec& seg, int mi, int64_t m, const void* logits) {
        gg::GraphKey k;
        k.m = m;
        k.gen = ws_gen;
        k.logits = (seg.kind == gg::kSegWhole || seg.kind == gg::kSegHead) ? logits : nullptr;
        const GlmStage& st = placement.stages[(size_t) seg.stage];
        const Member& mb = M(mi);
        const int64_t base = mb.g.layer_begin;
        switch (seg.kind) {
            case gg::kSegWhole:
                k.splits = splits_stage[(size_t) mi].data();
                k.n_splits = (int) splits_stage[(size_t) mi].size();
                break;
            case gg::kSegStage:
                k.splits = splits_stage[(size_t) mi].data() + (st.layer_begin - base);
                k.n_splits = (int) (st.layer_end - st.layer_begin);
                break;
            case gg::kSegTpAttn: {
                const int64_t il = st.layer_begin + seg.layer;
                k.splits = splits_stage[(size_t) mi].data() + (il - base);
                k.n_splits = 1;
                break;
            }
            default:
                break;   // the FFN / sandwich / head segments bake no split count
        }
        return k;
    }

    // The capture pass (QFN's session_capture's shape, session.cpp:598-702: capture once per shape, the
    // replay launches): every segment whose key moved is re-captured, the matched ones kept.  A
    // refusal - the card will not capture, or the body threw - is false: the caller falls back to the
    // direct walk for the step (generate.cpp:9500-9505's company rule).
    bool capture_segments(int64_t m, const void* logits) {
        for (size_t i = 0; i < segs.size(); ++i) {
            const gg::SegSpec& seg = segs[i];
            for (int mi : seg_members(seg)) {
                Member& mb = M(mi);
                gm::set_device(mb.g.dev);
                CapturedSeg& cs = graph_cache[i * (size_t) placement.n() + (size_t) mi];
                const gg::GraphKey key = seg_key(seg, mi, m, logits);
                if (cs.exec && gg::graph_key_match(cs.key, key)) continue;
                gm::graph_exec_destroy(cs.exec);
                cs.exec = nullptr;
                mb.w.xin = seg_xin[(size_t) mi][i];   // the segment's entry state (the simulation's)
                void* graph = nullptr;
                void* exec = nullptr;
                bool ok = gm::capture_begin(mb.stream);
                if (ok) {
                    bool body_ok = true;
                    try {
                        run_segment(seg, mi, mb.stream);
                    } catch (...) {
                        body_ok = false;
                    }
                    const bool ended = gm::capture_end(mb.stream, &graph);
                    ok = body_ok && ended;
                    if (ok) ok = gm::graph_instantiate(graph, &exec);
                }
                if (graph) gm::graph_destroy(graph);
                if (!ok) return false;
                // the explicit upload + the sync after it (mtp.cpp:1600-1602: the first launch's
                // implicit one blocked behind a device-side spin)
                gm::graph_upload(exec, mb.stream);
                gm::stream_sync(mb.stream);
                cs.exec = exec;
                cs.key = key;
            }
        }
        return true;
    }

    // The step on the route: staging, capture (once per shape), replay, the protocols between the
    // segments, the drafter, the head.  A failure answer is the capture refusal the caller falls back
    // on; a staging refusal throws (the direct walk refuses the same step the same way).
    sm::Status run_graph_step(const sm::Step& step, sm::StepOut& out) {
        const int64_t rows = (int64_t) step.rows.size(), w = step.shape.width;
        const int64_t m = rows * w;
        staged_m = m;
        logits_win = const_cast<float*>(out.logits.rows);
        // the workspace: the owned buffers (the route never carves the step's ScratchView - a carve
        // re-bases per step and the captured graphs bake their bases; the owned buffers are grow-stable
        // and the generation catches the grow)
        grow(m);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < w; ++c)
                set_slots(r * w + c, step.rows[(size_t) r].pos + c, step.rows[(size_t) r].kv.parts.data());
        stage_step(m);
        // the input: the host's embedding read + the copy (the walk's front loop, unchanged)
        mk::embd_norm(type_embd, w_embd, step.tokens.data(), eps, E, m, x_host.data(), nullptr);
        const size_t act = (size_t) m * (size_t) E * sizeof(float);
        for (int mi : placement.stages.front().members) {
            Member& mb = M(mi);
            gm::set_device(mb.g.dev);
            gm::h2d(mb.w.p[B_X], x_host.data(), act);
            mb.w.xin = B_X;
        }
        if (graph_route == gg::kGraphsCapture) {
            if (!capture_segments(m, out.logits.rows)) {
                if (++graph_fails >= 3 && !graphs_dead) {
                    graphs_dead = true;
                    std::fprintf(stderr,
                                 "glimmer: the decode step's graphs are off for this model (the capture "
                                 "refused %d times running); the direct walk serves the steps\n",
                                 graph_fails);
                }
                return sm::Status::fail("glimmer: the step's graph capture refused");
            }
            graph_fails = 0;
        }
        // the replay: the segments in plan order, the protocols between them (the walk's order).  The
        // head segment is skipped here: the tail below launches it once, after the drafter's taps have
        // landed - the walk's order (walk, feed_drafter, head); launching it in the loop as well paid
        // the head GEMV twice per step in every multi-segment plan (REVIEW-RESULT's N2).
        for (size_t i = 0; i < segs.size(); ++i) {
            const gg::SegSpec& seg = segs[i];
            if (seg.kind == gg::kSegHead) continue;
            const GlmStage& st = placement.stages[(size_t) seg.stage];
            for (int mi : seg_members(seg)) {
                Member& mb = M(mi);
                gm::set_device(mb.g.dev);
                mb.w.xin = seg_xin[(size_t) mi][i];
                if (graph_route == gg::kGraphsCapture) {
                    gm::graph_launch(graph_cache[i * (size_t) placement.n() + (size_t) mi].exec, mb.stream);
                } else {
                    run_segment(seg, mi, mb.stream);   // streams-only: the body, direct on the stream
                }
            }
            // the host protocol the segment is followed by (glm_graphs.hpp's seg_protocol - the same
            // function the test pins): the TP all-reduces, and the stage boundary's hand-off - carried
            // by kSegStage AND by a TP stage's last kSegTpSandwich (REVIEW-RESULT's F1: without the TP
            // trigger the payload is staged and consumed but never pushed)
            switch (gg::seg_protocol(seg, (int) placement.stages.size(), st.layer_end - st.layer_begin)) {
                case gg::kProtoAllReduceY: all_reduce(st, B_Y, m); break;
                case gg::kProtoAllReduceDown: all_reduce(st, B_DOWN, m); break;
                case gg::kProtoHandoff: handoff_phase(seg.stage); break;
                default: break;
            }
        }
        // the tail: the whole-step plan's head is inside the graph - drain, then the drafter; the
        // multi-segment plan's head comes last, after the drafter's taps have landed (the sources'
        // streams drained - the copies crossed cards)
        if (segs.back().kind == gg::kSegHead) {
            if (df2 && !tap_sources.empty())
                for (int mi : tap_sources) gm::sync_dev(M(mi).g.dev);
            for (int64_t r = 0; r < rows; ++r) feed_drafter(step.rows[(size_t) r], r * w, w);
            const size_t last = segs.size() - 1;
            for (int mi : seg_members(segs[last])) {
                Member& mb = M(mi);
                gm::set_device(mb.g.dev);
                mb.w.xin = seg_xin[(size_t) mi][last];
                if (graph_route == gg::kGraphsCapture)
                    gm::graph_launch(graph_cache[last * (size_t) placement.n() + (size_t) mi].exec, mb.stream);
                else
                    run_segment(segs[last], mi, mb.stream);
            }
        } else {
            sync_all();   // the whole-step graph (the taps' copies included) has landed
            for (int64_t r = 0; r < rows; ++r) feed_drafter(step.rows[(size_t) r], r * w, w);
        }
        sync_all();
        return {};
    }

    sm::Status do_prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& rc) {
        if (!bound) return fail("not bound");
        if (chunk.empty()) return fail("an empty prefill chunk");
        if (sm::Status st = check_row(row, (int64_t) chunk.size()); !st.ok) return st;
        if (rc.logits) {
            if (!rc.logits->rows || rc.logits->vocab != V || rc.logits->n_rows < 1)
                return fail("the read's logits window is null, holds no row or carries vocab " +
                            std::to_string(rc.logits->vocab) + " (the model's is " + std::to_string(V) + ")");
        }
        for (int32_t t : chunk)
            if (t < 0 || t >= V) return fail("token " + std::to_string(t) + " is outside the vocabulary");
        workspace(rc.scratch, kReadSub);
        const int64_t n = (int64_t) chunk.size();
        for (int64_t t0 = 0; t0 < n; t0 += kReadSub) {
            const int64_t m = std::min<int64_t>(kReadSub, n - t0);
            for (int64_t s = 0; s < m; ++s) set_slots(s, row.pos + t0 + s, row.kv.parts.data());
            walk(chunk.data() + t0, m);
            feed_drafter(row, 0, m);
            if (t0 + m == n && rc.logits) head_into(m - 1, 1, const_cast<float*>(rc.logits->rows));
        }
        sync_all();
        return {};
    }

    sm::Status do_decode(const sm::Step& step, sm::StepOut& out) {
        if (!bound) return fail("not bound");
        const int64_t rows = (int64_t) step.rows.size(), w = step.shape.width;
        if (rows == 0 || step.shape.rows != rows) return fail("a step takes at least one row, shape.rows its rows");
        if (w < 1 || w > kReadSub)
            return fail("a step's width is 1 .. " + std::to_string(kReadSub) + " (the ring's slack), not " +
                        std::to_string(w));
        const int64_t m = rows * w;
        if ((int64_t) step.tokens.size() != m) return fail("the step's tokens are not rows x width");
        if (!out.logits.rows) return fail("the step's logits window is null");
        if (out.logits.vocab != V || out.logits.width != w || out.logits.n_rows < rows)
            return fail("the step's logits window is " + std::to_string(out.logits.n_rows) + " x " +
                        std::to_string(out.logits.width) + " x " + std::to_string(out.logits.vocab) +
                        ", the step needs " + std::to_string(rows) + " x " + std::to_string(w) + " x " +
                        std::to_string(V));
        for (int32_t t : step.tokens)
            if (t < 0 || t >= V) return fail("token " + std::to_string(t) + " is outside the vocabulary");
        for (int64_t r = 0; r < rows; ++r)
            if (sm::Status st = check_row(step.rows[(size_t) r], w); !st.ok) return st;
        // the graph route (PLAN-gl-speed-graphs's technique 1; glm_graphs.hpp names the decisions): the
        // step's device work captured per shape and replayed.  A capture refusal falls back to the
        // direct walk for this step (generate.cpp:9500-9505's company rule - a detour, not a restart);
        // the route OFF is the walk below, untouched (the A/B's byte-identical arm).
        if (graph_route != gg::kGraphsOff && !graphs_dead) {
            try {
                const sm::Status st = run_graph_step(step, out);
                if (st.ok) return st;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "glimmer: the graph step fell back to the direct walk (%s)\n", e.what());
            }
        }
        workspace(step.scratch, m);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < w; ++c)
                set_slots(r * w + c, step.rows[(size_t) r].pos + c, step.rows[(size_t) r].kv.parts.data());
        walk(step.tokens.data(), m);
        for (int64_t r = 0; r < rows; ++r) feed_drafter(step.rows[(size_t) r], r * w, w);
        head_into(0, m, const_cast<float*>(out.logits.rows));
        sync_all();
        return {};
    }
};

GlimmerModel::GlimmerModel(const sm::ModelConfig& cfg, const KvOverride& kv, const GlmPlacement* placement)
    : p_(std::make_unique<Impl>(cfg, kv, placement)) {}

GlimmerModel::~GlimmerModel() = default;

sm::Status GlimmerModel::bind(const sm::Model::BindInput& in) {
    if (p_->bound) return fail("already bound");
    try {
        return p_->do_bind(in);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

sm::Status GlimmerModel::prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) {
    try {
        return p_->do_prefill(row, chunk, ctx);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

sm::Status GlimmerModel::decode(const sm::Step& step, sm::StepOut& out) {
    try {
        return p_->do_decode(step, out);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

sm::spec::ModelDrafter* GlimmerModel::drafter() { return p_->drafter.get(); }

const sm::ModelSpec& GlimmerModel::spec() const { return p_->spec; }

const GlmPlacement& GlimmerModel::placement() const { return p_->placement; }

std::vector<uint64_t> GlimmerModel::member_bytes() const {
    std::vector<uint64_t> v;
    for (size_t i = 0; i < p_->members.size(); ++i) {
        const auto& mb = *p_->members[i];
        v.push_back(p_->weight_bytes_of[i] + (uint64_t) mb.recv.bytes + (uint64_t) mb.w.owned_bytes());
    }
    return v;
}

double GlimmerModel::cpu_slice_ms() const { return p_->cpu_ms; }

}  // namespace saguaro::model::glimmer
