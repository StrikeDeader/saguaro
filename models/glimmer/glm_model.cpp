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
#include "glm_work.hpp"
#include "glm_spec.hpp"
#include "glm_stage_gate.hpp"

#include "glimmer/kernels/cpu_slice.hpp"
#include "glimmer/kernels/dflash2.hpp"
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_handoff.hpp"
#include "glimmer/kernels/glm_read.hpp"
#include "glimmer/kernels/glm_store.hpp"
#include "glimmer/kernels/glm_tp_comm.hpp"
#include "glimmer/kernels/head.hpp"
#include "glimmer/loader/gguf_loader.hpp"
#include "glimmer/vision/glm_tower.hpp"
#include "saguaro/kernels/glimmer_linear.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <numeric>
#include <utility>
#include <vector>

namespace saguaro::model::glimmer {

namespace gk = ::glimmer::kernels;
namespace gl = ::glimmer::loader;
namespace gm = ::glimmer::model;
namespace gv = ::glimmer::vision;
namespace mk = maya::kernels;
namespace sm = saguaro::model;
namespace gg = saguaro::model::glimmer::graphs;

namespace {

constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
// A read's sub-batch: the ring's slack (capacity - window = 16), so one layer call's appends never
// overwrite a position its own rows still read.
constexpr int64_t kReadSub = 16;
// The wide read (read_wide): the rows a pass, and the passes under way at once (the stages work on different ones).
constexpr int64_t kReadRows = 256;
constexpr int kReadSlots = 6;   // (read_slots / read_lanes: a card with matrices in host memory uses fewer)
// The plan's figures for a card's allocations (bind_bytes): the driver's page; the drafter's kernels' code and small
// scratch (measured on a T4; the other kernels': gm::kernel_room).
constexpr size_t kPage = 2u << 20;
constexpr size_t kDrafterRoom = 16u << 20;
constexpr size_t kPreparedLayer = 288u << 10;   // a prepared stage, a layer (273 measured on a T4)
constexpr int kShortReadLanes = 1, kShortReadSlots = 3;   // with matrices in host memory: HostRing serves one pass after the other
constexpr int kReadLanes = 2;   // passes a stage has under way: one computes while the other's sums cross the cards

struct LayerW {
    const float *attn_norm = nullptr, *post_attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr,
                *ffn_norm = nullptr, *post_ffw_norm = nullptr;
    const void *w_q = nullptr, *w_k = nullptr, *w_v = nullptr, *w_gate = nullptr, *w_o = nullptr,
               *w_up = nullptr, *w_gg = nullptr, *w_down = nullptr;
    int type_qkvg = 0, type_o = 0, type_up = 0, type_gg = 0, type_down = 0;
    int host[3] = {-1, -1, -1};   // up, gate, down: the matrix's place in HostRing's order (-1: on the card)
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


// The FFN matrices a short card keeps in pinned host memory, brought over ahead of their use: a pass meets them in one
// fixed order, so a stream of its own always copies the next ones round into kHostSlots places on the card while the
// layers between them compute - and, past the last, the next pass's first while the step's end and the drafter run.
struct HostRing {
    struct Mat {
        const void* host;
        size_t bytes;
    };
    std::vector<Mat> mats;
    DevBuf slots;
    size_t stride = 0;
    int dev = 0;
    void* stream = nullptr;
    void *ready[kHostSlots] = {}, *done[kHostSlots] = {};
    int64_t used = 0, copied = 0;   // matrices released / copies enqueued, over all passes

    void build(int d, size_t largest) {
        dev = d;
        stride = largest;
        slots.ensure(stride * kHostSlots);
        stream = gm::stream_create();
        for (int i = 0; i < kHostSlots; ++i) ready[i] = gm::event_create(dev), done[i] = gm::event_create(dev);
        restart();
    }
    // After the matrices changed; the card holds no launch that reads a place.
    void restart() {
        if (mats.empty()) return;
        gm::set_device(dev);
        gm::stream_sync(stream);
        for (used = copied = 0; copied < kHostSlots;) copy();
    }
    char* slot(int64_t u) const { return (char*) slots.p + (size_t) (u % kHostSlots) * stride; }
    void copy() {
        const int s = (int) (copied % kHostSlots);
        const Mat& m = mats[(size_t) (copied % (int64_t) mats.size())];
        if (copied >= kHostSlots) gm::event_wait(dev, stream, done[s]);
        gm::h2d_async(slot(copied), m.host, m.bytes, stream);
        gm::event_record(dev, ready[s], stream);
        ++copied;
    }
    // Matrix i for the launches that follow on `s`, until release().
    const void* acquire(int i, void* s) {
        const int64_t n = (int64_t) mats.size();
        if (used % n != i) {   // a pass broke off: every slot is stale
            gm::set_device(dev);
            gm::sync();
            gm::stream_sync(stream);
            used += (i - used % n + n) % n;
            for (copied = used; copied < used + kHostSlots;) {
                const int k = (int) (copied % kHostSlots);
                gm::event_record(dev, done[k], stream);
                copy();
            }
        }
        gm::event_wait(dev, s, ready[used % kHostSlots]);
        return slot(used);
    }
    void release(void* s) {
        gm::event_record(dev, done[used % kHostSlots], s);
        ++used;
        copy();
    }
    ~HostRing() {
        gm::stream_destroy(stream);
        for (int i = 0; i < kHostSlots; ++i) gm::event_destroy(ready[i]), gm::event_destroy(done[i]);
    }
};

// One lane of the wide read on one member: a stream, its buffers and events (read_wide).
struct ReadLane {
    enum { X, X2, CUR, RES, PRE, Y, DOWN, RECV, Q, GATE, QN, AOUT, GATED, KK, VV, KN, SIDEK, SIDEV, UP, GT, XQ, XT, PART, N };
    DevBuf b[N];
    void* stream = nullptr;
    float* out[2] = {};        // pinned: this member's partial of a layer's two sums, for its peers.  A peer has read
                               // it before the member writes it again: the other sum's wait lies between
    void* sent[2] = {};        // ... is there
    std::vector<void*> kv;     // [layer]: this lane's pass has written the layer's K/V
    gk::GlmRingStore ring;     // the conversation's K/V of the layer at hand
    gk::GlmGlobalStore global;
    float* f(int i) const { return b[i].f(); }
    ~ReadLane() {
        for (float* p : out)
            if (p) gm::pinned_free(p);
        for (void* e : sent) gm::event_destroy(e);
        for (void* e : kv) gm::event_destroy(e);
        gm::stream_destroy(stream);
    }
};
// Each of its buffers' bytes for passes of m rows (0: not used here).
std::array<size_t, ReadLane::N> read_lane_bytes(const Dims& d, int tp, int64_t m, bool split) {
    using R = ReadLane;
    const size_t row = (size_t) m * sizeof(float);
    const int64_t wide = std::max({d.E, d.qdim, d.f_n});
    std::array<size_t, R::N> b{};
    for (int i : {R::X, R::X2, R::CUR, R::RES, R::PRE, R::Y, R::DOWN}) b[i] = row * (size_t) d.E;
    if (tp > 1) b[R::RECV] = row * (size_t) (tp * d.E);
    for (int i : {R::Q, R::GATE, R::QN, R::AOUT, R::GATED}) b[i] = row * (size_t) d.qdim;
    for (int i : {R::KK, R::VV, R::KN, R::SIDEK, R::SIDEV}) b[i] = row * (size_t) d.kdim;
    for (int i : {R::UP, R::GT}) b[i] = row * (size_t) d.f_n;
    b[R::XQ] = mk::q8_1_bytes(wide, m);
    b[R::XT] = gk::glm_read_mm_bytes(wide, m);
    if (split) b[R::PART] = gk::glm_split_bytes(m, d.kv_n, d.heads / std::max<int64_t>(1, d.kv_n), d.qdim / d.heads);
    return b;
}
// ... and what a pass keeps past its lane, a slot a pass.
struct ReadSlot {
    DevBuf taps;
    float* hand[kReadSlots] = {};     // pinned: the stage before's residual for this member
    void* arrived[kReadSlots] = {};   // ... is there (an event of the sender's card)
    void* done[kReadSlots] = {};      // the pass is through this member
    ~ReadSlot() {
        for (int i = 0; i < kReadSlots; ++i) {
            if (hand[i]) gm::pinned_free(hand[i]);
            for (void* e : {arrived[i], done[i]}) gm::event_destroy(e);
        }
    }
};

// GLM_READ_RING_COPY=1: a local layer's chunk records move from the side buffer into the ring by
// copying the quantised records (glm_ring_copy_segments), not by quantising the f32 K/V a second time
// (read_attention).  The bytes are the append's either way - the quantiser is deterministic - so the
// answers do not change; unset or any other value keeps the second append.
bool ring_copy_switch() {
    static const bool on = [] {
        const char* v = std::getenv("GLM_READ_RING_COPY");
        const bool set = v != nullptr && v[0] == '1';
        if (set)
            std::fprintf(stderr, "glimmer: GLM_READ_RING_COPY on: the wide read copies a local layer's quantised "
                                 "side records into the ring instead of quantising them twice\n");
        return set;
    }();
    return on;
}

// GLM_READ_SPLIT=1: the wide read's global layers cut their keys into ranges that fill the card and share a staged tile among
// 16 positions (glm_read_split.cuh; cards of compute capability 7.5 on).  The answer is the same up to rounding; its
// partials take 5 x 16 x 130 floats a row and K/V head in each lane.
bool read_split_switch() {
    static const bool on = [] {
        const char* v = std::getenv("GLM_READ_SPLIT");
        const bool set = v != nullptr && v[0] == '1';
        if (set) std::fprintf(stderr, "glimmer: GLM_READ_SPLIT on: the wide read's global layers read their keys in ranges, where the card has it\n");
        return set;
    }();
    return on;
}

// GLM_READ_TIMING=1: one timing line per read chunk (glm_read_chunk_timing_line), from read_end.
// There was no timing switch for the read before this; unset or any other value prints nothing.
bool read_timing_switch() {
    static const bool on = [] {
        const char* v = std::getenv("GLM_READ_TIMING");
        const bool set = gk::glm_read_timing_on(v);
        if (set)
            std::fprintf(stderr, "glimmer: GLM_READ_TIMING on: one timing line per read chunk\n");
        return set;
    }();
    return on;
}

// GLM_READ_WIDE=0 reads prompts on the walk, the wide read's reference; a number >= 16 sets its rows a pass (tests).
std::atomic<int64_t> g_fallen_steps{0};   // GlimmerModel::fallen_steps

int64_t read_rows_switch() {
    static const int64_t n = [] {
        const char* v = std::getenv("GLM_READ_WIDE");
        return v == nullptr ? kReadRows : (int64_t) std::atoll(v);
    }();
    return n >= 16 ? std::min<int64_t>(n, 2048) / 4 * 4 : 0;
}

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
    StageGate* gate = nullptr;   // ... and its stage: a read there stands back while it drafts
    int stage = 0;
    gk::Dflash2* d = nullptr;
    gk::DFlash2Head head;   // the target's head; win set per call
    int64_t E = 0;
    int dev = 0;
    int part = kPartDrafter;
    DevBuf fn, win, drafts, probs;
    int max_chats = 1;   // the conversations a step may bring (cfg.parallel)
    std::vector<int32_t> h_drafts;
    std::vector<float> h_probs;
    // Sized once for the most conversations and drafts a step brings.
    static std::array<size_t, 4> room_bytes(size_t chats_n, int64_t drafts_n, int64_t B, int64_t E, int64_t V) {
        const size_t cells = chats_n * (size_t) drafts_n;
        return {chats_n * (size_t) (B * E) * sizeof(float), cells * (size_t) V * sizeof(float), cells * sizeof(int32_t),
                cells * sizeof(float)};
    }
    void room(size_t chats_n, int64_t drafts_n) {
        const auto b = room_bytes(chats_n, drafts_n, d->geom().block, E, head.vocab);
        fn.ensure(b[0]), win.ensure(b[1]), drafts.ensure(b[2]), probs.ensure(b[3]);
    }
    std::vector<gk::DFlash2Chat> chats;   // this call's drafting rows, and their request each
    std::vector<size_t> of;

    sm::DraftKind kind() const override { return sm::DraftKind::dflash; }
    bool width_by_cost() const override { return true; }
    int max_drafts() const override { return d ? d->geom().block - 1 : 0; }

    sm::Status propose(std::span<const sm::spec::DraftReq> reqs, sm::spec::DraftOut& out) override {
        if (!d) return fail("the drafter is not bound");
        const int64_t B = d->geom().block;
        if (out.n.size() < reqs.size()) return fail("the draft output's counts are fewer than the requests");
        try {
            // the rows that draft go through shared passes, all to the widest request's length
            chats.clear();
            of.clear();
            int want = 0;
            for (size_t i = 0; i < reqs.size(); ++i) {
                const sm::spec::DraftReq& r = reqs[i];
                const int w = std::min<int>(r.max_drafts, (int) (B - 1));
                out.n[i] = 0;
                if (w <= 0) continue;
                if ((size_t) w > (size_t) out.stride ||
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
                chats.push_back({(float*) pv.vram.base, r.row.pos, r.anchor});
                of.push_back(i);
                want = std::max(want, w);
            }
            if (chats.empty()) return {};
            gm::set_device(dev);
            const size_t m = chats.size();
            room(std::max(m, (size_t) std::max(1, max_chats)), std::min<int64_t>(out.stride, B - 1));
            h_drafts.resize(m * (size_t) want);
            h_probs.resize(m * (size_t) want);
            gk::DFlash2Head hd = head;
            hd.width = 1;
            hd.win = win.f();
            struct Here {
                StageGate* g;
                Here(StageGate* gate, int stage) : g(gate) { if (g) g->enter(-1, stage, nullptr, nullptr); }
                ~Here() { if (g) g->leave(-1); }
            } const here(gate, stage);
            d->draft_chats(chats.data(), (int64_t) m, want, hd, fn.f(), (int32_t*) drafts.p, probs.f());
            gm::d2h(h_drafts.data(), drafts.p, h_drafts.size() * sizeof(int32_t));
            gm::d2h(h_probs.data(), probs.p, h_probs.size() * sizeof(float));
            for (size_t c = 0; c < m; ++c) {
                const size_t i = of[c];
                const int w = std::min({reqs[i].max_drafts, want, (int) (B - 1)});
                for (int k = 0; k < w; ++k) {
                    out.tokens[i * (size_t) out.stride + (size_t) k] = h_drafts[c * (size_t) want + (size_t) k];
                    if (!out.q.empty()) out.q[i * (size_t) out.stride + (size_t) k] = h_probs[c * (size_t) want + (size_t) k];
                }
                out.n[i] = w;
            }
        } catch (const std::exception& e) {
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
        reading.reset();
        if (beside.reads) {
            std::fprintf(stderr, "glimmer: %lld read calls beside answers, %.1f s; stood back for them", (long long) beside.reads,
                         beside.ms / 1000);
            for (const double h : beside.held) std::fprintf(stderr, " %.1f", h / 1000);
            std::fprintf(stderr, " s (by stage)\n");
        }
        // the route's handles first, in QFN's order (graph.cpp:37-46: an exec's destroy BLOCKS until its
        // launches completed - drain the cards, then destroy the execs, then the streams the members own).
        // Guarded on the route being on: with it off there is nothing to drain or destroy (the walk
        // device-syncs every entry, the cache is never filled, the members' streams are null), and the
        // unconditional drain made the OFF path no longer the literal old code (REVIEW-RESULT's N4).
        if (graph_route != gg::kGraphsOff) {
            for (auto& mp : members) {
                try {
                    gm::sync_dev(mp->g.dev);
                } catch (...) {   // (a failed card: the engine ends for it already)
                }
            }
            for (auto& ps : prepared) gm::stage_destroy(ps.ready);
            prepared.clear();
            step_lanes.clear();
        }
        drafter.reset();
        df2.reset();
        members.clear();
        for (auto& [dev, p] : uploads) {
            gm::set_device(dev);
            gm::dev_free(p);
        }
        try {
            if (host_ring.stream) gm::stream_sync(host_ring.stream);   // (its copies read them)
        } catch (...) {
        }
        for (HeldFfn& h : held) {
            gm::dev_free(h.card);
            if (h.host) gm::pinned_free(h.host);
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
        DevBuf tp_recv;                             // the peers' partials of the step graph: [2 sums][tp][cap][E]
        DevBuf sums;                                // the fused path's chunk-sum buffer (PLAN-gl-speed-collectives)
        void* stream = nullptr;                     // the member's launch stream (the stage route; null direct)
        void* mark = nullptr;                       // what the stream held at the last join() with a card of its stage
        ReadLane rl[kReadLanes];
        ReadSlot rs;
        ~Member() {
            try {
                gm::set_device(g.dev);   // the buffers below free on their own card
            } catch (...) {              // (a card this process cannot see: described only, nothing is on it)
            }
            comm.reset();
            gm::stream_destroy(stream);
            stream = nullptr;
            gm::event_destroy(mark);
        }
    };

    const sm::ModelConfig cfg;
    const KvOverride kv_override;
    bool bound = false;
    const std::atomic<bool>* stop_flag = nullptr;   // the host's (quit): checked between the plain read's walks
    bool have_placement = false;
    GlmPlacement placement;
    gl::Pack pack;
    sm::ModelSpec spec = empty_spec();
    // (gl-pictures-141 step 1) the family's vision tower: GlimmerTower over the external vision program,
    // loaded at bind when the config names an mmproj (null otherwise - the vision fact off)
    std::unique_ptr<gv::GlimmerTower> vision_tower;

    // the geometry
    int64_t E = 0, V = 0, FF = 0, n_layer = 0, n_head = 0, n_kv = 0, hd = 0;
    int64_t window = 0, capacity = 0, ctx = 0;
    std::vector<char> is_local;
    float eps = 0, post_eps = 1e-8f, rope_base = 0, logit_scale = 1, softcap = 0;
    KvFormats fmt;
    bool quant_path = false;

    // the weights (the backend's pointer space; the embedding host)
    std::vector<std::pair<int, void*>> uploads;   // (card, allocation)
    char* slab = nullptr;                         // the lone card's one weight allocation: the next free byte
    size_t slab_left = 0, slab_expect = 0;
    // The placement's host_ffn matrices.  The host lets the last ModelConfig::host_units_loaded of them stand on the
    // card until the conversations need the room (give_way); the others are read through the ring.
    struct HeldFfn {
        int64_t il = 0;
        int kind = 0;
        const void* src = nullptr;
        size_t bytes = 0;
        void* host = nullptr;   // pinned, made when it is first needed
        void* card = nullptr;
    };
    std::vector<HeldFfn> held;
    HostRing host_ring;
    static size_t held_stride(const std::vector<HeldFfn>& v) {
        size_t s = 0;
        for (const HeldFfn& h : v) s = std::max(s, (h.bytes + 255) / 256 * 256);
        return s;
    }
    // The layers read each matrix where it is now.
    void settle_held() {
        host_ring.mats.clear();
        for (HeldFfn& h : held) {
            LayerW& W = M(0).layers[(size_t) h.il];
            (h.kind == 0 ? W.w_up : h.kind == 1 ? W.w_gg : W.w_down) = h.card ? h.card : h.host;
            W.host[h.kind] = h.card ? -1 : (int) host_ring.mats.size();
            if (!h.card) host_ring.mats.push_back({h.host, h.bytes});
        }
    }
    void pin(HeldFfn& h) {
        if (h.host) return;
        h.host = gm::pinned_alloc(h.bytes);
        std::memcpy(h.host, h.src, h.bytes);
    }
    void place_held() {
        if (held.empty()) return;
        gm::set_device(M(0).g.dev);
        const int64_t n = (int64_t) held.size(), up = std::clamp<int64_t>(cfg.host_units_loaded, 0, n);
        for (int64_t i = 0; i < n; ++i) {
            if (host_ffn_at(up, n, i)) load_held(held[(size_t) i]);
            else pin(held[(size_t) i]);
        }
        settle_held();
        host_ring.build(M(0).g.dev, held_stride(held));
    }
    void load_held(HeldFfn& h) {
        void* to = gm::dev_alloc(h.bytes);
        try {
            gm::h2d(to, h.host ? h.host : h.src, h.bytes);
        } catch (...) {
            gm::dev_free(to);
            throw;
        }
        h.card = to;   // (only whole: settle_held lets the layer read it)
    }
    uint64_t give_way(int dev, uint64_t bytes) {
        uint64_t got = 0;
        if (held.empty() || dev != M(0).g.dev) return 0;
        for (size_t i = held.size(); i-- > 0 && got < bytes;) {
            HeldFfn& h = held[i];
            if (!h.card) continue;
            try {
                pin(h);
            } catch (const std::exception&) {   // (no host memory for it: what has left so far is the room given)
                break;
            }
            if (!got) sync_all();
            gm::dev_free(std::exchange(h.card, nullptr));
            got += held_slot_bytes(h.bytes);
        }
        if (got) settle_held(), host_ring.restart();
        return got;
    }
    uint64_t take_back(int dev, uint64_t bytes) {
        uint64_t got = 0;
        if (held.empty() || dev != M(0).g.dev) return 0;
        gm::set_device(dev);
        for (HeldFfn& h : held) {
            if (h.card) continue;
            if (got + held_slot_bytes(h.bytes) > bytes) break;
            if (!got) sync_all();
            try {
                load_held(h);
            } catch (const std::exception&) {   // (another process took the room)
                break;
            }
            got += held_slot_bytes(h.bytes);
        }
        if (got) settle_held(), host_ring.restart();
        return got;
    }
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

    // ---- the stage route: a step as its stages' prepared launches, several steps under way (glm_model.hpp) -----------
    gg::GraphMode graph_route = gg::kGraphsOff;
    std::vector<gg::SegSpec> segs;                  // the step's segments in order (bind; the placement is fixed)
    std::vector<std::vector<int>> seg_xin;          // [member][segment] the residual state at its entry
    std::vector<std::vector<int64_t>> splits_stage; // [member][member-local layer] this step's split counts
    // A stage made ready for m slots and its layers' split counts.  It reads and writes the members' fixed buffers only,
    // so one serves every lane, and making it needs no conversation.  The one unused longest goes.
    struct Prepared {
        int stage = 0;
        int64_t m = 0;
        std::vector<int64_t> splits;
        uint64_t gen = 0, used = 0;
        gm::PreparedStage* ready = nullptr;
    };
    static constexpr size_t kPrepared = 64, kPreparedMore = 8;   // a stage: the most, and those beside the usual shapes'
    size_t prepared_cap = kPrepared;
    // A prepared stage holds for one split count a layer, so a step takes one of two: a chat outgrows the first once.
    static constexpr int64_t kFewSplits = 16;
    static int64_t step_splits(int64_t len) {
        return mk::glimmer_attn_splits_for(len) <= kFewSplits ? kFewSplits : mk::kGlmMaxSplits;
    }
    bool warmed = false;                            // warm() is through: a stage made now is made while a chat waits
    std::vector<Prepared> prepared;
    uint64_t step_clock = 0;
    bool prepare_off = false;                       // the backend prepares nothing here: the bodies are launched directly
    uint64_t ws_gen = 0;                            // bumped when a workspace buffer re-bases (QFN's epoch)
    int64_t staged_m = 0;                           // the slots the bodies run at
    DevBuf step_logits;                             // the head's cells, on the head's card
    // What a step under way owns: what the host writes before a stage reads it, and what crosses a stage border.
    struct StepLane {
        int index = 0;
        bool busy = false;
        std::vector<void*> in;       // [member] pinned: StagedAt
        float* x = nullptr;          // pinned: the embedding rows
        std::vector<float*> hand;    // [stage] pinned: its residual and normed input for the next one
        float* taps_host = nullptr;  // pinned [tap][slot][E]: those of cards other than the drafter's
        std::vector<void*> sent;     // [stage] an event of its front card: the stage and what it hands over are done
        DevBuf taps;                 // [slot][tap][E] on the drafter's card
        int feed_dev = -1;
        void* feed = nullptr;        // a stream there, for the taps from other cards
        void* fed = nullptr;         // ... have arrived
        std::vector<void*> ev;       // the events of stages launched unprepared
        std::vector<sm::SeqView> rows;
        std::vector<int64_t> pos0;
        int64_t m = 0, width = 0;
        ~StepLane() {
            for (void* p : in) gm::pinned_free(p);
            for (float* p : hand) gm::pinned_free(p);
            gm::pinned_free(x);
            gm::pinned_free(taps_host);
            for (void* e : sent) gm::event_destroy(e);
            gm::event_destroy(fed);
            gm::events_destroy(ev);
            if (feed) gm::set_device(feed_dev), gm::stream_destroy(feed);
            if (taps.p) gm::set_device(feed_dev);
        }
    };
    std::vector<std::unique_ptr<StepLane>> step_lanes;
    StageGate gate{gm::event_done};
    int64_t lane_cap = 0;                           // the slots their buffers hold

    // the drafter
    std::unique_ptr<gk::Dflash2> df2;
    gk::DFlash2Geometry df2_geo;
    std::unique_ptr<GlimmerDrafter> drafter;
    std::vector<int64_t> tap_of_layer;   // per trunk layer: its tap index, or -1
    int64_t n_taps = 0;

    // the wide read: rows a pass (0: the walk reads), and the passes' host staging (pinned)
    struct ReadHost {
        float* x[kReadSlots] = {};
        int64_t* pos[kReadSlots] = {};
        float* taps[kReadSlots] = {};
        ~ReadHost() {
            for (float* p : x) gm::pinned_free(p);
            for (float* p : taps) gm::pinned_free(p);
            for (int64_t* p : pos) gm::pinned_free(p);
        }
    } read_host;
    int64_t read_rows = 0;
    int read_lanes = kReadLanes, read_slots = kReadSlots;
    bool ring_copy_ = false;   // GLM_READ_RING_COPY: side records copied into the ring, not re-quantised

    // the step's host staging
    std::vector<float> x_host;
    std::vector<const sm::PartView*> slot_parts;

    Member& M(int i) { return *members[(size_t) i]; }
    bool one() const { return members.size() == 1; }

    // ---- bind: the uploads (on the member's card; the CPU backend reads the mapping where it can)

    const maya::TensorInfo* tensor(const gl::LoadedFile& f, const std::string& name) { return f.tensors.at(name); }

    bool slabbed() const { return gm::device_backend() && one() && !placement.cpu_slice(); }
    static size_t slab_bytes(size_t nb) { return (nb + 255) / 256 * 256; }
    // A lone card's weights stand one behind the other: an allocation of its own a tensor loses up to 2 MiB to the
    // driver's pages, ~0.4 GiB over this model on a card that has none to spare.
    // bind_bytes(): the uploads are only listed here, nothing is copied or allocated
    std::vector<size_t>* listing = nullptr;

    const void* keep(int dev, const void* src, size_t nb) {
        if (listing) {
            listing->push_back(nb);
            return (const void*) kAlign;   // (never read; as aligned as an allocation)
        }
        const size_t want = slab_bytes(nb);
        if (slab_expect > 0) {
            slab = (char*) gm::dev_alloc(slab_expect);
            slab_left = std::exchange(slab_expect, 0);
            uploads.emplace_back(dev, slab);
        }
        char* d = slab;
        if (want <= slab_left) {
            slab += want;
            slab_left -= want;
        } else {
            d = (char*) gm::dev_alloc(nb);
            uploads.emplace_back(dev, d);
        }
        gm::h2d(d, src, nb);
        return d;
    }
    const void* upload(int dev, const gl::LoadedFile& f, const std::string& name, int* type, uint64_t* acct) {
        const maya::TensorInfo* t = tensor(f, name);
        if (type) *type = (int) t->type;
        const void* src = f.file->tensor_data(*t);
        const size_t nb = tensor_bytes(*t);
        if (acct) *acct += nb;
        if (!gm::device_backend() && !listing) return src;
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
        if (!gm::device_backend() && !listing) return src;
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
        if (listing) return keep(dev, nullptr, (size_t) n_out * cb);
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
            if (listing) return (const float*) keep(dev, nullptr, n * sizeof(float));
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
        // a card reads the float projections as the file's BF16 when all of them are (half the memory to
        // walk); the CPU backend keeps the widened F32
        bool bf = gm::device_backend() && (int) tensor(f, "selector_hidden.weight")->type == kTypeBF16;
        for (int64_t l = 0; l < d.n_layer; ++l)
            for (const char* n : {".attn_conv_proj.weight", ".ffn_conv_proj.weight"})
                bf = bf && (int) tensor(f, "blk." + std::to_string(l) + n)->type == kTypeBF16;
        w.conv_type = bf ? kTypeBF16 : kTypeF32;
        auto conv = [&](const std::string& n) -> const void* {
            return bf ? upload(dev, f, n, nullptr, acct) : (const void*) upload_f32(dev, f, n, acct);
        };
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
            w.attn_conv_proj.push_back(conv(b + "attn_conv_proj.weight"));
            w.ffn_conv_proj.push_back(conv(b + "ffn_conv_proj.weight"));
            w.attn_conv_base.push_back(upload_f32(dev, f, b + "attn_conv_base", acct));
            w.ffn_conv_base.push_back(upload_f32(dev, f, b + "ffn_conv_base", acct));
        }
        w.sel_hidden = conv("selector_hidden.weight");
        // (the selector's codebooks as the file's BF16 where the kernel reads it: CUDA and HIP)
        const bool cb16 = gm::device_backend() && !gm::graphs_native() &&
                          (int) tensor(f, "selector_predecessor.weight")->type == kTypeBF16 &&
                          (int) tensor(f, "selector_successor.weight")->type == kTypeBF16;
        const auto book = [&](const char* n) {
            return cb16 ? (const float*) upload(dev, f, n, nullptr, acct) : upload_f32(dev, f, n, acct);
        };
        w.cb_type = cb16 ? kTypeBF16 : kTypeF32;
        w.pred_cb = book("selector_predecessor.weight");
        w.succ_cb = book("selector_successor.weight");

        df2_geo = g;
        if (!listing) {
            df2 = std::make_unique<gk::Dflash2>(g);
            df2->reserve(cfg.parallel);
            df2->bind_weights(w);
            df2->bind_target(type_embd, w_embd);
            if ((int64_t) df2->ring_bytes() != drafter_ring_bytes(d))
                throw std::runtime_error("the drafter's ring disagrees with the declaration");
        }

        drafter = std::make_unique<GlimmerDrafter>();
        drafter->d = df2.get();
        drafter->E = E;
        drafter->dev = dev;
        drafter->part = part_drafter(placement);
        drafter->max_chats = std::max(1, cfg.parallel);
        drafter->gate = &gate;
        drafter->stage = M(placement.drafter_member).g.stage;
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
        if (!listing) gm::set_device(g.dev);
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
            const auto ffn = [&](int kind, const char* name, int* type) -> const void* {
                if ((gm::device_backend() || listing) && host_ffn_at(placement.host_ffn, n_layer, il, kind)) {
                    const maya::TensorInfo* t = tensor(mf, b + name);   // (place_held() puts it somewhere)
                    *type = (int) t->type;
                    held.push_back({il, kind, mf.file->tensor_data(*t), tensor_bytes(*t)});
                    return (const void*) kAlign;
                }
                return kind == 2 ? upload_cols(g.dev, mf, b + name, g.f0, g.f_n, type, acct)
                                 : upload_rows(g.dev, mf, b + name, g.f0, g.f_n, type, acct);
            };
            W.w_up = ffn(0, "ffn_up.weight", &W.type_up);
            W.w_gg = ffn(1, "ffn_gate.weight", &W.type_gg);
            W.w_down = ffn(2, "ffn_down.weight", &W.type_down);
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
        // buffers - a step never carves its ScratchView - so this and ensure_lanes are the only re-bases.)
        // (some buffers go; before the first does: an allocation below may throw, and leaves the cards unlike)
        if (std::any_of(members.begin(), members.end(), [m](const auto& mp) { return m > mp->w.cap; })) {
            wait_steps();
            ++ws_gen;
        }
        for (auto& mp : members) {
            gm::set_device(mp->g.dev);
            mp->w.owned(m);
            const int64_t tp = placement.stages[(size_t) mp->g.stage].tp;
            if (mp->w.staged && tp > 1) mp->tp_recv.ensure((size_t) (2 * tp * mp->w.cap * E) * sizeof(float));
        }
        build_comms(m);
        x_host.resize((size_t) m * (size_t) E);
        slot_parts.resize((size_t) m);
    }

    void set_geometry() {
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
        const maya::TensorInfo* t = pack.model.tensors.at("token_embd.weight");
        w_embd = pack.model.file->tensor_data(*t);   // host: embd_norm dequantises rows on the host
        type_embd = (int) t->type;
    }

    void pick_route() {
        const int sw = gg::graph_switch_value(std::getenv("SAGUARO_GLM_GRAPHS"));
        int min_cc = 0;
        for (size_t i = 0; i < placement.members.size(); ++i) {
            const int cc = gm::device_cc(placement.members[i].dev);
            if (i == 0 || cc < min_cc) min_cc = cc;
        }
        graph_route = gg::graph_mode(sw, gm::device_backend(), placement.cpu_slice(), gm::graphs_native(),
                                     min_cc);
        // (a replayed graph would read the ring's slots without its events)
        if (placement.host_ffn > 0 && graph_route == gg::kGraphsCapture) graph_route = gg::kGraphsStreams;
    }

    void make_members() {
        members.clear();
        weight_bytes_of.assign(placement.members.size(), 0);
        for (int i = 0; i < placement.n(); ++i) {
            members.push_back(std::make_unique<Member>());
            members.back()->g = placement.members[(size_t) i];
            members.back()->index = i;
        }
        read_lanes = placement.host_ffn > 0 ? kShortReadLanes : kReadLanes;
        read_slots = placement.host_ffn > 0 ? kShortReadSlots : kReadSlots;
    }

    // The stages held ready, a stage of the placement: the usual shapes', for a short chat and a long one, and a few more.
    size_t prepared_most() const {
        std::set<int64_t> cells;
        if (cfg.step_shapes)
            for (const sm::StepShape& s : cfg.step_shapes(lanes(), (int) (1 + most_drafts()))) cells.insert((int64_t) s.rows * s.width);
        std::set<std::pair<int64_t, int64_t>> kinds;   // the split counts of a local layer and of a global one
        for (const int64_t len : {int64_t(1), window, ctx}) kinds.insert({step_splits(std::min(len, window)), step_splits(len)});
        return cells.empty() ? kPrepared : std::min(kPrepared, cells.size() * kinds.size() + kPreparedMore);
    }

    // The largest step: every conversation with all its drafts.
    int64_t most_drafts() const {
        const int64_t top = placement.drafter_member >= 0 ? df2_geo.block - 1 : 0;
        return cfg.draft < 0 ? top : std::min<int64_t>(cfg.draft, top);
    }
    int64_t most_chats() const { return std::max(1, cfg.parallel); }
    int64_t step_slots() const { return most_chats() * kReadSub; }

    // What the first steps would else allocate, after the conversations have taken the room.
    void reserve_steps() {
        for (auto& mp : members) {
            Member& mb = *mp;
            const GlmStage& st = placement.stages[(size_t) mb.g.stage];
            gm::set_device(mb.g.dev);
            if (graph_route == gg::kGraphsCapture && st.tp > 1)
                mb.tp_recv.ensure((size_t) (2 * st.tp * mb.w.cap * E) * sizeof(float));
            if (drafter && mb.index == placement.drafter_member && most_drafts() > 0)
                drafter->room((size_t) most_chats(), most_drafts());
        }
    }

    // bind_bytes(): bind's own steps, listing what they allocate.
    std::vector<GlmMemberBytes> list_bytes(gl::Pack p, int& window_rows) {
        pack = std::move(p);
        set_geometry();
        pick_route();
        make_members();
        std::vector<GlmMemberBytes> out(members.size());
        std::vector<std::vector<size_t>> weights(members.size());
        for (int i = 0; i < placement.n(); ++i) {
            listing = &weights[(size_t) i];
            bind_member(M(i), &weight_bytes_of[(size_t) i]);
        }
        const bool drafts = placement.drafter_member >= 0;
        if (drafts) {
            Member& dm = M(placement.drafter_member);
            listing = &weights[(size_t) placement.drafter_member];
            bind_drafter(dm, &weight_bytes_of[(size_t) placement.drafter_member]);
            dm.w.d.n_taps = n_taps;
        }
        const int64_t m = read_rows_switch();
        const size_t pass = (size_t) (m * E) * sizeof(float);
        const bool wide = gm::device_backend() && reads_wide();
        // the steps: their largest, and how many stages the load and the first steps make ready
        std::vector<sm::StepShape> shapes;
        if (cfg.step_shapes) shapes = cfg.step_shapes(lanes(), (int) (1 + most_drafts()));
        if (shapes.empty()) shapes = {sm::StepShape{(int) most_chats(), (int) (1 + most_drafts())}};
        const int64_t rows = (int64_t) shapes.back().rows * shapes.back().width;
        window_rows = shapes.back().rows * lanes();
        const auto prepared_of = [&](const GlmStage& st) {
            return graph_route == gg::kGraphsCapture ? prepared_most() * (size_t) (st.layer_end - st.layer_begin) * kPreparedLayer : 0;
        };
        for (auto& mp : members) {
            Member& mb = *mp;
            const GlmStage& st = placement.stages[(size_t) mb.g.stage];
            GlmMemberBytes& o = out[(size_t) mb.index];
            const bool drafter_here = mb.index == placement.drafter_member;
            const auto sum = [&](const std::vector<size_t>& v, uint64_t& to) {
                uint64_t rounded = 0, under_page = 0, asked = 0;
                for (const size_t b : v) {
                    asked += b;
                    if (b >= (1u << 20)) rounded += (b + kPage - 1) / kPage * kPage;
                    else under_page += (b + 511) / 512 * 512;   // (these share pages)
                }
                to += asked;
                const uint64_t slack = rounded + (under_page + kPage - 1) / kPage * kPage - asked;
                o.slack += slack;
                return asked + slack;
            };
            std::vector<size_t>& own = weights[(size_t) mb.index];
            if (slabbed()) own = {std::accumulate(own.begin(), own.end(), size_t(0), [](size_t a, size_t b) { return a + slab_bytes(b); })};
            sum(own, o.weights);
            std::vector<size_t> work;
            const bool staged = graph_route != gg::kGraphsOff;
            const auto [t0, t1] = taps_of(st);
            if (staged && drafts && t1 > t0 && mb.index == st.members.front()) mb.w.d.n_taps = n_taps;
            for (int b = 0; b < kNBuf; ++b) work.push_back(std::max<size_t>(buf_bytes(b, mb.w.d, step_slots()), 1));
            if (staged) {
                work.push_back(staged_bytes(mb.w.d, std::max<int64_t>(1, st.layer_end - st.layer_begin), step_slots()));
                if (mb.index == placement.stages.back().members.front()) work.push_back((size_t) (rows * V) * sizeof(float));
                if (drafter_here)
                    for (int l = 0; l < lanes(); ++l) work.push_back((size_t) (n_taps * rows * E) * sizeof(float));
            }
            if (st.tp > 1) {
                const size_t recv = (size_t) (2 * st.tp * step_slots() * E) * sizeof(float);
                work.insert(work.end(), {recv, recv});   // the walk's and the step graph's
                if (fused_tp_switch())
                    work.push_back((size_t) st.tp * sizeof(float) *
                                   (size_t) gk::glm_tp_chunk_stride(step_slots() * E * (int64_t) sizeof(float),
                                                                    saguaro::exec::DType::Float32, st.tp));
            }
            if (drafter_here) {
                work.push_back(gk::dflash2_state_bytes(df2_geo, cfg.parallel));
                if (most_drafts() > 0) {
                    for (const size_t b : GlimmerDrafter::room_bytes((size_t) most_chats(), most_drafts(), df2_geo.block, E, V))
                        work.push_back(b);
                }
            }
            if (!held.empty()) work.push_back(kHostSlots * held_stride(held));
            for (const HeldFfn& h : held) o.host += h.bytes;
            sum(work, o.work);
            if (gm::device_backend()) o.late = gm::kernel_room() + (drafter_here ? kDrafterRoom : 0) + prepared_of(st);
            if (!wide) continue;
            std::vector<size_t> read;
            for (int l = 0; l < read_lanes; ++l)
                for (const size_t b : read_lane_bytes(mb.w.d, st.tp, m, reads_split(mb)))
                    if (b) read.push_back(b);
            if (drafter_here) read.push_back((size_t) read_slots * pass * (size_t) n_taps);
            o.read = sum(read, o.work);
            if (st.tp > 1) o.host += (uint64_t) read_lanes * 2 * pass;
            if (mb.g.stage > 0) o.host += (uint64_t) read_slots * pass;
            if (mb.index == 0) o.host += (uint64_t) read_slots * pass;
            if (drafter_here && mb.g.stage > 0) o.host += (uint64_t) read_slots * pass * (uint64_t) n_taps;
        }
        listing = nullptr;
        return out;
    }

    sm::Status do_bind(const sm::Model::BindInput& in) {
        pack = gl::load_pack(cfg.pack, cfg.mtp_pack, "");   // (the drafter: the config's second file, else dflash-* beside the pack)
        const gl::Geometry& g = pack.geo;
        set_geometry();
        const bool with_drafter = pack.has_drafter && cfg.drafter;

        // (gl-pictures-141 step 1) the family's vision tower, by name (cfg.mmproj - the catalog's pin, and
        // cfg.vision_exe - the vision program's path; NemoChonk's pattern, nc_model.cpp:309).  Absent: the
        // family serves no pictures and the spec's vision fact is off.  A file that is there but not a
        // readable program or mmproj refuses the bind by name (the tower's constructor throws; bind() turns
        // it into the Status).  Nothing is started here (Q9: nothing resident at load - the program starts
        // at the first encode, glm_tower.hpp).
        if (!cfg.mmproj.empty()) {
            gv::GlimmerTower::Config vc;
            vc.mmproj = cfg.mmproj;
            vc.exe = cfg.vision_exe;
            vc.n_embd = (uint64_t) E;
            vision_tower = std::make_unique<gv::GlimmerTower>(vc);
        }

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

        make_members();
        if (slabbed()) {
            std::vector<size_t> all;
            listing = &all;
            bind_member(M(0), nullptr);
            if (with_drafter) bind_drafter(M(0), nullptr);
            listing = nullptr;
            for (const size_t b : all) slab_expect += slab_bytes(b);
            held.clear();
            make_members();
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
            pick_route();
            if (graph_route == gg::kGraphsOff && gm::device_backend())
                std::fprintf(stderr, "glimmer: the decode step runs without prepared steps (SAGUARO_GLM_GRAPHS=0, or part of it on the CPU): it waits after every operation\n");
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
                else if (graph_route == gg::kGraphsCapture) std::fprintf(stderr, "glimmer: the decode step replays captured graphs\n");
                else std::fprintf(stderr, "glimmer: the decode step runs on a stream a card, without captured graphs\n");
                std::vector<int> member_stage;
                for (const GlmMember& g : placement.members) member_stage.push_back(g.stage);
                seg_xin = gg::segment_entry_xin(segs, member_stage);
                splits_stage.assign(placement.members.size(), {});
                for (size_t i = 0; i < placement.members.size(); ++i)
                    splits_stage[i].assign((size_t) std::max<int64_t>(0, placement.members[i].layer_end -
                                                                           placement.members[i].layer_begin), 0);
                for (auto& mp : members) {
                    gm::set_device(mp->g.dev);
                    mp->w.staged = true;
                    mp->w.layers = std::max<int64_t>(1, mp->g.layer_end - mp->g.layer_begin);
                    mp->stream = gm::stream_create(true);   // (a read beside the steps lets them go first, as in QFN)
                    mk::gemv_q_reserve(mp->stream);   // before a stage is captured
                    mp->mark = gm::event_create(mp->g.dev);
                }
                // a stage gathers its taps on its front card
                for (const GlmStage& st : placement.stages)
                    if (df2 && taps_of(st).second > taps_of(st).first) M(st.members.front()).w.d.n_taps = n_taps;
                prepare_off = graph_route != gg::kGraphsCapture;
            }
        }

        // the planner-sized bind: the rows the plan guarantees x the widest step, allocated now (nothing
        // grows on the decode path for a step inside the plan)
        int64_t cap = kReadSub;
        if (in.plan && in.plan->parallel > 0) cap = std::max<int64_t>(cap, (int64_t) in.plan->parallel * kReadSub);
        grow(cap);
        reserve_steps();
        prepared_cap = prepared_most();
        place_held();
        build_read();
        bound = true;
        return {};
    }

    // Every card and weight runs the wide read's kernels, and the plan has room for its buffers.
    bool reads_wide() const {
        if (read_rows_switch() == 0 || !cfg.wide_read || !quant_path || placement.cpu_slice()) return false;
        for (auto& mp : members) {
            gm::set_device(mp->g.dev);
            const Dims& d = mp->w.d;
            bool ok = gk::glm_read_supported(d.heads / std::max<int64_t>(1, d.kv_n), hd, fmt.ring, fmt.global);
            for (const LayerW& W : mp->layers) {
                for (const void* p : {W.w_q, W.w_gate, W.w_k, W.w_v}) ok = ok && gk::glm_read_mm_supported(W.type_qkvg, p, E);
                ok = ok && gk::glm_read_mm_supported(W.type_o, W.w_o, d.qdim) &&
                     gk::glm_read_mm_supported(W.type_up, W.w_up, E) && gk::glm_read_mm_supported(W.type_gg, W.w_gg, E) &&
                     gk::glm_read_mm_supported(W.type_down, W.w_down, d.f_n);
            }
            if (!ok) return false;
        }
        return true;
    }

    // The card's global layers read in ranges (GLM_READ_SPLIT).
    bool reads_split(const Member& mb) const {
        if (!read_split_switch()) return false;
        gm::set_device(mb.g.dev);
        return gk::glm_read_split_supported(fmt.ring, fmt.global);
    }

    // The wide read's buffers.  Allocated here, never on a read; a card or a host short of them reads on the walk.
    void build_read() {
        if (!reads_wide()) return;
        try {
            build_read_buffers();
        } catch (const std::exception& e) {
            const auto anew = [](auto& x) {
                std::destroy_at(&x);
                std::construct_at(&x);
            };
            for (auto& mp : members) {
                gm::set_device(mp->g.dev);
                for (ReadLane& r : mp->rl) anew(r);
                anew(mp->rs);
            }
            anew(read_host);
            std::fprintf(stderr, "glimmer: no room for the wide read's buffers (%s): prompts read in short passes\n", e.what());
        }
    }

    void build_read_buffers() {
        using R = ReadLane;
        ring_copy_ = ring_copy_switch();
        const int64_t m = read_rows_switch();
        for (auto& mp : members) {
            gm::set_device(mp->g.dev);
            const Dims& d = mp->w.d;
            const GlmStage& st = placement.stages[(size_t) mp->g.stage];
            const size_t row = (size_t) m * sizeof(float);
            for (int l = 0; l < read_lanes; ++l) {
                R& r = mp->rl[l];
                const auto bytes = read_lane_bytes(d, st.tp, m, reads_split(*mp));
                for (int i = 0; i < R::N; ++i) r.b[i].ensure(bytes[(size_t) i]);
                r.stream = gm::stream_create();
                for (void*& e : r.sent) e = gm::event_create(mp->g.dev);
                if (st.tp > 1)
                    for (float*& o : r.out) o = (float*) gm::pinned_alloc(row * (size_t) E);
                r.kv.resize(mp->layers.size());
                for (void*& e : r.kv) e = gm::event_create(mp->g.dev);
            }
            ReadSlot& rs = mp->rs;
            if (mp->g.stage > 0)
                for (float*& h : rs.hand) h = (float*) gm::pinned_alloc(row * (size_t) E);
            if (df2 && mp->index == placement.drafter_member) rs.taps.ensure((size_t) read_slots * row * (size_t) (n_taps * E));
            for (int i = 0; i < read_slots; ++i) rs.done[i] = gm::event_create(mp->g.dev);
            if (mp->g.stage > 0) {
                const std::vector<int>&from = placement.stages[(size_t) mp->g.stage - 1].members, &to = st.members;
                const size_t d0 = (size_t) (std::find(to.begin(), to.end(), mp->index) - to.begin());
                for (void*& e : rs.arrived) e = gm::event_create(M(from[d0 % from.size()]).g.dev);
            }
        }
        for (int i = 0; i < read_slots; ++i) {
            read_host.x[i] = (float*) gm::pinned_alloc((size_t) (m * E) * sizeof(float));
            read_host.pos[i] = (int64_t*) gm::pinned_alloc((size_t) m * sizeof(int64_t));
            if (df2 && n_taps && M(placement.drafter_member).g.stage > 0)
                read_host.taps[i] = (float*) gm::pinned_alloc((size_t) (n_taps * m * E) * sizeof(float));
        }
        read_rows = m;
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
        const bool local = is_local[(size_t) il] != 0;
        for (int64_t s = 0; s < m; ++s) {
            if (local) ring_store(mb, il, slot_parts[(size_t) s], mb.w.rings[(size_t) s]);
            else global_store(mb, il, slot_parts[(size_t) s], mb.w.pos[s], mb.w.globals[(size_t) s]);
        }
    }
    void ring_store(const Member& mb, int64_t il, const sm::PartView* parts, gk::GlmRingStore& st) const {
        const int64_t li = mb.lidx[(size_t) (il - mb.g.layer_begin)];
        char* base = (char*) parts[part_local(mb.index)].vram.base;
        st.k = base + (size_t) (li * 2 + 0) * (size_t) mb.ring_block;
        st.v = base + (size_t) (li * 2 + 1) * (size_t) mb.ring_block;
        st.capacity = capacity;
        st.window = window;
        st.fmt = fmt.ring;
    }
    // n: the slot's own depth - it sees positions below it, then its own append.
    void global_store(const Member& mb, int64_t il, const sm::PartView* parts, int64_t n, gk::GlmGlobalStore& st) const {
        const int64_t gi = mb.gidx[(size_t) (il - mb.g.layer_begin)];
        const int64_t rec = kv_record_bytes(fmt.global, hd);
        const sm::PartView& gp = parts[part_global(mb.index)];
        const int64_t hb = gp.host.cells * mb.g.kv_n * rec;
        const int64_t vb = gp.vram.cells * mb.g.kv_n * rec;
        // the kernels want four region bases; an empty region (no host tier, or no vram window)
        // takes the other's base - it is never read (its cells are 0)
        char* hbase = (char*) (gp.host.base ? gp.host.base : gp.vram.base);
        char* vbase = (char*) (gp.vram.base ? gp.vram.base : gp.host.base);
        st.host_k = hbase + (size_t) (gi * 2 + 0) * (size_t) hb;
        st.host_v = hbase + (size_t) (gi * 2 + 1) * (size_t) hb;
        st.vram_k = vbase + (size_t) (gi * 2 + 0) * (size_t) vb;
        st.vram_v = vbase + (size_t) (gi * 2 + 1) * (size_t) vb;
        st.host_cap = gp.host.cells;
        st.vram_cap = gp.vram.cells;
        st.split = gp.split;
        st.n = n;
        st.fmt = fmt.global;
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
    // (staged) and the split count the staging resolved (splits - the entry's policy reads the same
    // staging, so the two agree; the graph bakes the value the key carries).
    void attention(Member& mb, int64_t il, int64_t m, void* stream, bool staged, int64_t splits) {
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
        if (!staged) stage_stores(mb, il, m);
        const int64_t k = il - mb.g.layer_begin;
        const StagedAt at(w.d, m);
        gk::GlmStepBufs bufs;
        bufs.q_normed = w.f(B_QN);
        bufs.k_normed = w.f(B_KN);
        bufs.views = staged ? at.view(w.step_in.p, k) : (mk::GlmKvView*) w.p[B_VIEWS];
        bufs.plan = staged ? at.plan(w.step_in.p, k) : (gk::GlmAppendPlan*) w.p[B_PLAN];
        bufs.views_host = staged ? nullptr : w.views_host.data();
        bufs.plan_host = staged ? nullptr : w.plan_host.data();
        bufs.pos_card = staged ? at.pos(w.step_in.p) : nullptr;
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

    // An FFN multiply `fn(weights)` on `s`, its matrix from the card or through the host ring.
    template <class Fn>
    void with_ffn(const LayerW& W, int kind, const void* w, void* s, const Fn& fn) {
        if (W.host[kind] < 0) return fn(w);
        fn(host_ring.acquire(W.host[kind], s));
        host_ring.release(s);
    }

    // The card's FFN rows (after the first sandwich has written res / pre / preq).
    void ffn_card(Member& mb, int64_t il, int64_t m, void* stream) {
        Work& w = mb.w;
        const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
        const int64_t fn = w.d.f_n;
        if (quant_path) {
            with_ffn(W, 0, W.w_up, stream, [&](const void* p) { mk::gemv_q(W.type_up, p, w.p[B_PREQ], w.f(B_UP), E, fn, m, stream); });
            with_ffn(W, 1, W.w_gg, stream, [&](const void* p) { mk::gemv_q(W.type_gg, p, w.p[B_PREQ], w.f(B_GT), E, fn, m, stream); });
            mk::swiglu(w.f(B_GT), w.f(B_UP), w.f(B_ACT), w.p[B_ACTQ], fn, m, stream);
            with_ffn(W, 2, W.w_down, stream, [&](const void* p) { mk::gemv_q(W.type_down, p, w.p[B_ACTQ], w.f(B_DOWN), fn, E, m, stream); });
        } else {
            with_ffn(W, 0, W.w_up, stream, [&](const void* p) { mk::gemv(W.type_up, p, w.f(B_PRE), w.f(B_UP), E, fn, m, stream); });
            with_ffn(W, 1, W.w_gg, stream, [&](const void* p) { mk::gemv(W.type_gg, p, w.f(B_PRE), w.f(B_GT), E, fn, m, stream); });
            mk::swiglu(w.f(B_GT), w.f(B_UP), w.f(B_ACT), nullptr, fn, m, stream);
            with_ffn(W, 2, W.w_down, stream, [&](const void* p) { mk::gemv(W.type_down, p, w.f(B_ACT), w.f(B_DOWN), fn, E, m, stream); });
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

    // A read's picture rows in place of the pad tokens' embeddings, for the m rows of x from absolute position pos0 (a pass
    // may hold part of a picture).  Normed like a token's (embd_norm: the graph norms its input rows whatever they are).
    void put_pictures(std::span<const sm::PictureRows> pics, int64_t pos0, int64_t m, float* x) const {
        for (const sm::PictureRows& p : pics) {
            if (p.n_embd != E)
                throw std::runtime_error("glimmer: the picture rows are " + std::to_string(p.n_embd) +
                                         "-wide, the model's embedding is " + std::to_string(E) + "-wide");
            for (int64_t at = std::max<int64_t>(p.pos, pos0); at < std::min<int64_t>(p.pos + p.n, pos0 + m); ++at) {
                const float* in = p.rows + (size_t) (at - p.pos) * (size_t) E;
                float* out = x + (size_t) (at - pos0) * (size_t) E;
                double sum = 0;
                for (int64_t k = 0; k < E; ++k) sum += (double) in[k] * (double) in[k];
                const float scale = (float) (1.0 / std::sqrt(sum / (double) E + (double) eps));
                for (int64_t k = 0; k < E; ++k) out[k] = in[k] * scale;
            }
        }
    }

    // ---- the walk over m slots: tokens (host) at pos with slot_parts set; the final norm in the last
    // stage's members' cur

    void walk(const int32_t* tokens, int64_t m, std::span<const sm::PictureRows> pics = {}, int64_t pos0 = 0) {
        mk::embd_norm(type_embd, w_embd, tokens, eps, E, m, x_host.data(), nullptr);
        put_pictures(pics, pos0, m, x_host.data());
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

    // Every position's taps into its row's drafter ring (row r's slots: [r * n, (r + 1) * n)), all rows at once.
    void feed_drafter(std::span<const sm::SeqView> rows, int64_t n) {
        if (!df2 || rows.empty()) return;
        const Work& w = M(placement.drafter_member).w;
        std::vector<int64_t> pos0(rows.size());
        for (size_t r = 0; r < rows.size(); ++r) pos0[r] = w.pos[r * (size_t) n];
        feed_taps(rows, w.f(B_TAPS), n, pos0);
    }
    void feed_taps(std::span<const sm::SeqView> rows, const float* taps, int64_t n, std::span<const int64_t> pos0) {
        const int part = part_drafter(placement);
        if (!df2 || rows.empty()) return;
        std::vector<gk::DFlash2Chat> chats;
        for (size_t r = 0; r < rows.size(); ++r) {
            if ((int) rows[r].kv.parts.size() <= part) return;
            const sm::PartView& dp = rows[r].kv.parts[(size_t) part];
            if (!dp.vram.base || dp.vram.bytes < df2->ring_bytes())
                throw std::runtime_error("conversation " + std::to_string(rows[r].conv) + "'s drafter_kv part is below " +
                                         std::to_string(df2->ring_bytes()) + " B");
            chats.push_back({(float*) dp.vram.base, pos0[r], 0});
        }
        gm::set_device(M(placement.drafter_member).g.dev);
        df2->context_chats(taps, chats.data(), (int64_t) chats.size(), n);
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

    // ---- the stage route -----------------------------------------------------------------------------------------
    //
    // A stage's launches (stage_body: its segments, the pairs' sums between them) read and write the members' own
    // buffers and are prepared once a shape (glm_mem.hpp).  Each card has one launch stream, so a stage works on one
    // step at a time, in the order the steps began.  Around the prepared part, short copies on the same streams bring a
    // step's data in from its lane and take it out: nothing in a lane is shared, and the host waits for none of it.

    // The members a segment runs over: its stage's (the head: the last stage's - the plan's seg.stage).
    std::vector<int> seg_members(const gg::SegSpec& seg) const {
        return placement.stages[(size_t) seg.stage].members;
    }

    // The step's host staging into the lane's pinned blocks (the plan's "the step's host reads move off the critical path"): per
    // member, per layer, the append plan and the views resolved into the pinned staging - the same
    // inline resolution the entries run (glm_store.hpp) - the global store's depth bookkeeping (the
    // entry's, glm_attn.cu:500-503) and the split-count policy's answer per layer (the entry's step 5,
    // glm_attn.cu:517-522).  Pure host work over host descriptors: no device sync anywhere in it.
    void stage_step(StepLane& L, int64_t m) {
        for (auto& mp : members) {
            Member& mb = *mp;
            Work& w = mb.w;
            const mk::GlmAttnShapes shapes{m, w.d.heads, w.d.kv_n, hd};
            const StagedAt at(w.d, m);
            void* const block = L.in[(size_t) mb.index];
            std::copy_n(w.pos, m, at.pos(block));
            for (int64_t k = 0; k < (int64_t) mb.layers.size(); ++k) {
                const int64_t il = mb.g.layer_begin + k;
                gk::GlmAppendPlan* const plan = at.plan(block, k);
                mk::GlmKvView* const views = at.view(block, k);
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
                int64_t nsplits = kFewSplits;
                for (int64_t u = 0; u < m * w.d.kv_n; ++u)
                    nsplits = std::max(nsplits, step_splits(views[u].len));
                splits_stage[(size_t) mb.index][(size_t) k] = nsplits;
            }
        }
    }

    // One segment's body - the walk's calls, in the walk's order, on the member's stream.  The caller
    // sets mb.w.xin to the segment's entry state first (seg_xin: a segment captured alone still reads
    // the residual buffer the walk would have it read).
    void seg_attention(Member& mb, const GlmStage& st, int64_t il, void* stream, bool taps) {
        if (taps && n_taps && tap_of_layer[(size_t) il] >= 0) {
            // gathered on the stage's front card; launch_stage brings them to the drafter's
            Member& src = M(st.members.front());
            gm::set_device(src.g.dev);
            gm::d2d_async(src.w.f(B_TAPS) + (size_t) (tap_of_layer[(size_t) il] * staged_m * E), src.w.p[src.w.xin],
                          (size_t) (staged_m * E) * sizeof(float), stream);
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
    // its first.  launch_stage carries it between the cards.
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
                head_into_member(mb, 0, staged_m, step_logits.f(), stream);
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
                // stage on the front member only: launch_stage sends the front member's B_HAND
                // (every member's residual is identical after the stage's all-reduces), so the other
                // members' staging copies are redundant device work at every boundary - the walk stages
                // from the front alone (:1127), so this keeps the two alike (REVIEW-RESULT's N3)
                if (mi == (int) st.members.front() && seg.layer + 1 == st.layer_end - st.layer_begin &&
                    seg.stage + 1 < n_stages)
                    seg_handoff_out(mb, stream);
                break;
            }
            case gg::kSegHead:
                head_into_member(mb, 0, staged_m, step_logits.f(), stream);
                break;
        }
    }

    // The pair's sum on the streams: every member copies its partial to its peers, waits for theirs on its own
    // card, sums in member order.  `slot` alternates over a layer's two sums: a peer can only send the next one
    // into a slot after this member's sum over it has run.
    void all_reduce_streams(const GlmStage& st, int b, int slot, int64_t m, std::vector<void*>& ev) {
        const size_t n = (size_t) m * (size_t) E;
        auto at = [&](Member& mb, int from) {
            return (float*) mb.tp_recv.p + ((size_t) slot * (size_t) st.tp + (size_t) from) * (size_t) mb.w.cap * (size_t) E;
        };
        for (int j = 0; j < st.tp; ++j) {
            Member& src = M(st.members[(size_t) j]);
            gm::set_device(src.g.dev);
            for (int k = 0; k < st.tp; ++k)
                if (k != j) gm::copy_cards_async(at(M(st.members[(size_t) k]), j), src.w.p[b], n * sizeof(float), src.stream);
        }
        // every wait before any sum: a sum overwrites the partial its peers' copies read
        for (int k = 0; k < st.tp; ++k)
            for (int j = 0; j < st.tp; ++j)
                if (k != j) {
                    Member &dst = M(st.members[(size_t) k]), &src = M(st.members[(size_t) j]);
                    gm::stream_after(dst.g.dev, dst.stream, src.g.dev, src.stream, ev);
                }
        for (int k = 0; k < st.tp; ++k) {
            Member& mb = M(st.members[(size_t) k]);
            gm::set_device(mb.g.dev);
            gk::GlmTpPartsF32 parts{};
            for (int j = 0; j < st.tp; ++j) parts.p[j] = j == k ? mb.w.f(b) : at(mb, j);
            gk::glm_tp_sum_f32(parts, st.tp, mb.w.f(b), (int64_t) n, mb.stream);
        }
    }

    // One stage's launches at staged_m slots, its cards' sums included, on the members' streams.
    void stage_body(int si, std::vector<void*>& ev) {
        const GlmStage& st = placement.stages[(size_t) si];
        for (size_t i = 0; i < segs.size(); ++i) {
            const gg::SegSpec& seg = segs[i];
            if (seg.stage != si) continue;
            for (int mi : seg_members(seg)) {
                gm::set_device(M(mi).g.dev);
                M(mi).w.xin = seg_xin[(size_t) mi][i];
                run_segment(seg, mi, M(mi).stream);
            }
            const gg::HostProto after = gg::seg_protocol(seg, (int) placement.stages.size(), st.layer_end - st.layer_begin);
            if (after == gg::kProtoAllReduceY) all_reduce_streams(st, B_Y, 0, staged_m, ev);
            else if (after == gg::kProtoAllReduceDown) all_reduce_streams(st, B_DOWN, 1, staged_m, ev);
        }
    }

    // Stage si ready for m slots at `splits` (one a layer of the stage), made when it is new; null: launch the body.
    gm::PreparedStage* prepare(int si, int64_t m, const std::vector<int64_t>& splits) {
        if (prepare_off) return nullptr;
        size_t held = 0;
        Prepared* oldest = nullptr;
        for (Prepared& p : prepared) {
            if (p.stage != si) continue;
            if (p.m == m && p.gen == ws_gen && p.splits == splits) return p.used = ++step_clock, p.ready;
            ++held;
            if (!oldest || p.used < oldest->used) oldest = &p;
        }
        if (held >= prepared_cap) {
            gm::stage_destroy(oldest->ready);
            prepared.erase(prepared.begin() + (oldest - prepared.data()));
        }
        const GlmStage& st = placement.stages[(size_t) si];
        std::vector<int> devs;
        std::vector<void*> streams;
        for (int mi : st.members) {
            devs.push_back(M(mi).g.dev);
            streams.push_back(M(mi).stream);
            splits_stage[(size_t) mi] = splits;
        }
        staged_m = m;
        const auto t0 = std::chrono::steady_clock::now();
        Prepared p{si, m, splits, ws_gen, ++step_clock, nullptr};
        p.ready = gm::stage_prepare(devs, streams, [&](std::vector<void*>& ev) { stage_body(si, ev); });
        if (!p.ready) {
            prepare_off = true;
            std::fprintf(stderr, "glimmer: a stage over these cards cannot be prepared; its launches are made at every step\n");
            return nullptr;
        }
        prepared.push_back(p);
        if (warmed)
            std::fprintf(stderr, "glimmer: stage %d made ready for %lld cells while a chat waits (%.0f ms)\n", si, (long long) m,
                         ms_since(t0));
        return p.ready;
    }
    static double ms_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // The stages of these steps made ready, for a short chat and for a long one (a local layer's views end at the window).
    void warm(std::span<const sm::StepShape> shapes) {
        constexpr double kBudgetMs = 3000;
        const auto t0 = std::chrono::steady_clock::now();
        size_t made = 0;
        for (const sm::StepShape& s : shapes)
            for (const int64_t len : {int64_t(1), ctx})
                for (int si = 0; si < (int) placement.stages.size(); ++si) {
                    const int64_t m = (int64_t) s.rows * s.width;
                    if (prepare_off || m > lane_cap || prepared.size() >= prepared_cap * placement.stages.size() ||
                        ms_since(t0) > kBudgetMs)
                        break;
                    const GlmStage& st = placement.stages[(size_t) si];
                    std::vector<int64_t> splits;
                    for (int64_t il = st.layer_begin; il < st.layer_end; ++il)
                        splits.push_back(step_splits(is_local[(size_t) il] ? std::min(len, window) : len));
                    prepare(si, m, splits);
                    ++made;
                }
        warmed = true;
        if (made) std::fprintf(stderr, "glimmer: %zu prepared stages in %.0f ms\n", prepared.size(), ms_since(t0));
    }

    // `to` goes on after what `from` holds now.
    void join(Member& to, Member& from) {
        gm::event_record(from.g.dev, from.mark, from.stream);
        gm::event_wait(to.g.dev, to.stream, from.mark);
    }

    // Stage si of the lane's step, enqueued: its inputs in, the stage, what it hands over out.
    void launch_stage(StepLane& L, int si) {
        const GlmStage& st = placement.stages[(size_t) si];
        Member& front = M(st.members.front());
        const int64_t m = L.m;
        const size_t line = (size_t) E * sizeof(float), act = (size_t) m * line;
        for (int mi : st.members) {
            Member& mb = M(mi);
            gm::set_device(mb.g.dev);
            gm::h2d_async(mb.w.step_in.p, L.in[(size_t) mi], staged_bytes(mb.w.d, mb.w.layers, m), mb.stream);
            if (si == 0) {
                gm::h2d_async(mb.w.p[B_X], L.x, act, mb.stream);
            } else {
                gm::event_wait(mb.g.dev, mb.stream, L.sent[(size_t) si - 1]);
                gm::h2d_async(mb.w.p[B_HAND], L.hand[(size_t) si - 1], 2 * act, mb.stream);
            }
        }
        gm::PreparedStage* const ready = prepare(si, m, splits_stage[(size_t) front.index]);
        staged_m = m;
        if (ready) {
            for (size_t j = 1; j < st.members.size(); ++j) join(front, M(st.members[j]));
            gm::stage_launch(ready, front.g.dev, front.stream);
            for (size_t j = 1; j < st.members.size(); ++j) join(M(st.members[j]), front);
        } else {
            stage_body(si, L.ev);
            for (size_t j = 1; j < st.members.size(); ++j) join(front, M(st.members[j]));
        }
        gm::set_device(front.g.dev);
        if (si + 1 < (int) placement.stages.size()) gm::d2h_async(L.hand[(size_t) si], front.w.p[B_HAND], 2 * act, front.stream);
        const auto [t0, t1] = taps_of(st);
        if (df2 && t1 > t0) {   // one run of tap indices a stage
            const float* const from = front.w.f(B_TAPS) + (size_t) (t0 * m * E);
            if (front.g.dev != L.feed_dev)
                gm::d2h_async(L.taps_host + (size_t) (t0 * m * E), from, (size_t) (t1 - t0) * act, front.stream);
            else
                for (int64_t t = t0; t < t1; ++t)
                    gm::d2d_2d_async(L.taps.f() + (size_t) (t * E), (size_t) n_taps * line, from + (size_t) ((t - t0) * m * E),
                                     line, line, (size_t) m, front.stream);
        }
    }

    // The tap indices [first, last) of a stage's layers (the target layers ascend, so they are one run).
    std::pair<int64_t, int64_t> taps_of(const GlmStage& st) const {
        int64_t a = 0, b = 0;
        for (int64_t il = st.layer_begin; il < st.layer_end; ++il)
            if (n_taps && tap_of_layer[(size_t) il] >= 0) {
                if (b == 0) a = tap_of_layer[(size_t) il];
                b = tap_of_layer[(size_t) il] + 1;
            }
        return {a, b};
    }

    int lanes() const { return graph_route != gg::kGraphsOff ? (int) placement.stages.size() : 1; }

    // The lanes' buffers and the head's cells for steps of up to m slots.
    void ensure_lanes(int64_t m) {
        if (m <= lane_cap) return;
        wait_steps();
        // Before any allocation below: grow() and step_logits.ensure() may throw after a buffer has
        // re-based, and a prepared stage captures step_logits's base (run_segment's head) - a throw
        // must leave every prepared stage stale, never replayed over a freed base.
        ++ws_gen;
        grow(m);
        Member& head = M(placement.stages.back().members.front());
        gm::set_device(head.g.dev);
        step_logits.ensure((size_t) (m * V) * sizeof(float));
        const size_t act = (size_t) (m * E) * sizeof(float), ns = placement.stages.size();
        std::vector<std::unique_ptr<StepLane>> made;
        for (int l = 0; l < lanes(); ++l) {
            made.push_back(std::make_unique<StepLane>());
            StepLane& L = *made.back();
            L.index = l;
            for (auto& mp : members) L.in.push_back(gm::pinned_alloc(staged_bytes(mp->w.d, mp->w.layers, m)));
            L.x = (float*) gm::pinned_alloc(act);
            for (size_t si = 0; si < ns; ++si) {
                if (si + 1 < ns) L.hand.push_back((float*) gm::pinned_alloc(2 * act));
                L.sent.push_back(gm::event_create(M(placement.stages[si].members.front()).g.dev));
            }
            if (!df2) continue;
            L.feed_dev = M(placement.drafter_member).g.dev;
            L.taps_host = (float*) gm::pinned_alloc((size_t) n_taps * act);
            gm::set_device(L.feed_dev);
            L.taps.ensure((size_t) n_taps * act);
            L.feed = gm::stream_create();
            L.fed = gm::event_create(L.feed_dev);
        }
        step_lanes = std::move(made);
        lane_cap = m;
    }

    void* landed_event(const StepLane& L) const { return L.fed ? L.fed : L.sent.back(); }
    // The cards are through every step under way (they stay under way: their taps are fed at finish).
    void wait_steps() {
        for (auto& L : step_lanes)
            if (L->busy) gm::event_sync(landed_event(*L));
    }

    void launch_step(StepLane& L, const sm::Step& step, sm::StepOut& out) {
        const int64_t rows = (int64_t) step.rows.size(), w = step.shape.width, m = rows * w;
        grow(m);   // (a read may have carved the workspace)
        L.rows.assign(step.rows.begin(), step.rows.end());
        L.pos0.clear();
        L.m = m;
        L.width = w;
        for (int64_t r = 0; r < rows; ++r) {
            L.pos0.push_back(step.rows[(size_t) r].pos);
            for (int64_t c = 0; c < w; ++c)
                set_slots(r * w + c, step.rows[(size_t) r].pos + c, step.rows[(size_t) r].kv.parts.data());
        }
        stage_step(L, m);
        mk::embd_norm(type_embd, w_embd, step.tokens.data(), eps, E, m, L.x, nullptr);
        const int ns = (int) placement.stages.size();
        for (int si = 0; si < ns; ++si) {
            launch_stage(L, si);
            Member& front = M(placement.stages[(size_t) si].members.front());
            if (si + 1 == ns)
                gm::copy_cards_async(const_cast<float*>(out.logits.rows), step_logits.p, (size_t) (m * V) * sizeof(float),
                                     front.stream);
            gm::event_record(front.g.dev, L.sent[(size_t) si], front.stream);
        }
        for (int si = 0; si < ns; ++si) gate.enter(L.index, si, si ? L.sent[(size_t) si - 1] : nullptr, L.sent[(size_t) si]);
        if (!df2) return;
        const size_t line = (size_t) E * sizeof(float);
        for (int si = 0; si < ns; ++si) {
            const GlmStage& st = placement.stages[(size_t) si];
            const auto [t0, t1] = taps_of(st);
            if (si + 1 < ns && (t1 == t0 || M(st.members.front()).g.dev == L.feed_dev)) continue;
            gm::event_wait(L.feed_dev, L.feed, L.sent[(size_t) si]);
            if (M(st.members.front()).g.dev == L.feed_dev) continue;
            for (int64_t t = t0; t < t1; ++t)
                gm::h2d_2d_async(L.taps.f() + (size_t) (t * E), (size_t) n_taps * line, L.taps_host + (size_t) (t * m * E), line,
                                 line, (size_t) m, L.feed);
        }
        gm::event_record(L.feed_dev, L.fed, L.feed);
    }

    sm::Status begin_step(int lane, const sm::Step& step, sm::StepOut& out) {
        if (lane < 0 || lane >= lanes()) return fail("a step in lane " + std::to_string(lane) + " of " + std::to_string(lanes()));
        if (sm::Status st = check_step(step, out); !st.ok) return st;
        if (graph_route == gg::kGraphsOff) return decode_walk(step, out);
        ensure_lanes((int64_t) step.tokens.size());
        StepLane& L = *step_lanes[(size_t) lane];
        if (L.busy) return fail("lane " + std::to_string(lane) + " still has a step under way");
        try {
            launch_step(L, step, out);
            L.busy = true;
            return {};
        } catch (const std::exception& e) {
            ++g_fallen_steps;
            std::fprintf(stderr, "glimmer: the step fell back to the direct walk (%s)\n", e.what());
        }
        gate.leave(L.index);
        sync_all();   // (what was enqueued of it, and the steps under way: the walk takes their buffers)
        gm::events_destroy(L.ev);
        return decode_walk(step, out);
    }

    bool landed(int lane) const {
        const StepLane* L = lane >= 0 && lane < (int) step_lanes.size() ? step_lanes[(size_t) lane].get() : nullptr;
        return !L || !L->busy || gm::event_done(landed_event(*L));
    }

    sm::Status finish_step(int lane) {
        if (lane < 0 || lane >= (int) step_lanes.size() || !step_lanes[(size_t) lane]->busy) return {};   // (the walk served it)
        StepLane& L = *step_lanes[(size_t) lane];
        L.busy = false;
        gm::event_sync(landed_event(L));
        gate.leave(L.index);
        gm::events_destroy(L.ev);
        feed_taps(L.rows, L.taps.f(), L.width, L.pos0);
        return {};
    }

    // ---- the wide read: read_rows positions of one conversation a pass, everything enqueued on the members' read
    // streams.  The cards order among themselves by events, so the host runs ahead and the stages work on
    // successive passes at once.  The operations are the walk's, layer for layer.

    // One layer's sum over a pair: each member's partial goes to its peers, then every member adds in member order.
    void read_sum(const GlmStage& st, int lane, int b, int which, int64_t m) {
        using R = ReadLane;
        if (st.tp < 2) return;
        const size_t n = (size_t) (m * E);
        auto at = [&](Member& mb, int from) {
            return mb.rl[lane].f(R::RECV) + (size_t) from * (size_t) (read_rows * E);
        };
        for (int j = 0; j < st.tp; ++j) {
            Member& src = M(st.members[(size_t) j]);
            gm::set_device(src.g.dev);
            gm::d2h_async(src.rl[lane].out[which], src.rl[lane].f(b), n * sizeof(float), src.rl[lane].stream);
            gm::event_record(src.g.dev, src.rl[lane].sent[which], src.rl[lane].stream);
        }
        for (int k = 0; k < st.tp; ++k) {
            Member& mb = M(st.members[(size_t) k]);
            gk::GlmTpPartsF32 parts{};
            gm::set_device(mb.g.dev);
            for (int j = 0; j < st.tp; ++j) {
                parts.p[j] = j == k ? mb.rl[lane].f(b) : at(mb, j);
                if (j == k) continue;
                const ReadLane& from = M(st.members[(size_t) j]).rl[lane];
                gm::event_wait(mb.g.dev, mb.rl[lane].stream, from.sent[which]);
                gm::h2d_async(at(mb, j), from.out[which], n * sizeof(float), mb.rl[lane].stream);
            }
            gk::glm_tp_sum_f32(parts, st.tp, mb.rl[lane].f(b), (int64_t) n, mb.rl[lane].stream);
        }
    }

    // `follows`: the pass before this one is on the other lane, and its K/V comes first.
    void read_attention(Member& mb, int lane, int64_t il, int64_t m, int64_t pos0, const int64_t* pos, bool follows) {
        using R = ReadLane;
        R& r = mb.rl[lane];
        void* const s = r.stream;
        const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
        const int64_t qd = mb.w.d.qdim, kd = mb.w.d.kdim, heads = mb.w.d.heads, kvn = mb.w.d.kv_n;
        void *const xq = r.b[R::XQ].p, *const xt = r.b[R::XT].p;
        mk::quantize_q8_1(r.f(R::CUR), xq, E, m, s);
        gk::glm_read_mm_prepare(xq, xt, E, m, s);
        gk::glm_read_mm(W.type_qkvg, W.w_q, xt, r.f(R::Q), E, qd, m, s);
        gk::glm_read_mm(W.type_qkvg, W.w_gate, xt, r.f(R::GATE), E, qd, m, s);
        gk::glm_read_mm(W.type_qkvg, W.w_k, xt, r.f(R::KK), E, kd, m, s);
        gk::glm_read_mm(W.type_qkvg, W.w_v, xt, r.f(R::VV), E, kd, m, s);
        mk::glimmer_qk_rms_norm(r.f(R::Q), W.q_norm, r.f(R::QN), m * heads, hd, eps, s);
        mk::glimmer_qk_rms_norm(r.f(R::KK), W.k_norm, r.f(R::KN), m * kvn, hd, eps, s);
        const bool local = is_local[(size_t) il] != 0;
        if (local) ring_store(mb, il, reading->row.kv.parts.data(), r.ring);
        else global_store(mb, il, reading->row.kv.parts.data(), reading->row.pos, r.global);
        const int64_t stride = gk::glm_span_stride(mk::GlmAttnShapes{m, heads, kvn, hd}, local ? fmt.ring : fmt.global);
        const size_t k = (size_t) (il - mb.g.layer_begin);
        gk::GlmReadKv kv;
        void *const sk = r.b[R::SIDEK].p, *const sv = r.b[R::SIDEV].p;
        if (follows) gm::event_wait(mb.g.dev, s, mb.rl[1 - lane].kv[k]);
        if (local) {
            gk::glm_rope_step(r.f(R::QN), pos, m, heads, hd, rope_base, s);
            gk::glm_rope_step(r.f(R::KN), pos, m, kvn, hd, rope_base, s);
            gk::glm_read_append(r.f(R::KN), r.f(R::VV), gk::glm_read_side_dst(sk, sv, pos0, stride, fmt.ring), pos0, m,
                                kvn, hd, s);
            kv = gk::glm_read_ring_kv(r.ring, sk, sv, pos0, m, stride);
        } else {
            gk::glm_read_append(r.f(R::KN), r.f(R::VV), gk::glm_read_global_dst(r.global, stride), pos0, m, kvn,
                                hd, s);
            kv = gk::glm_read_global_kv(r.global, pos0 + m, stride);
        }
        if (!local && r.b[R::PART].p)
            gk::glm_read_attn_split(kv, r.f(R::QN), r.f(R::AOUT), r.f(R::PART), gk::glm_split_room(read_rows, kvn), pos0, m, heads, kvn, hd, s);
        else
            gk::glm_read_attn(kv, r.f(R::QN), r.f(R::AOUT), pos0, m, heads, kvn, hd, local ? window : 0, s);
        if (local) {   // the ring last: the attention above read the positions these records overwrite
            if (ring_copy_) {
                // the side records are already in the ring's format: copy them, run by run, instead of
                // quantising the f32 K/V a second time (same bytes either way)
                gk::GlmRingCopySeg segs[2];
                const int64_t nseg = gk::glm_ring_copy_segments(pos0, m, r.ring.capacity, segs);
                if (nseg > 0) {
                    int64_t src = 0;
                    for (int64_t i = 0; i < nseg; ++i) {
                        const size_t bytes = (size_t) (segs[i].count * stride);
                        gm::d2d_async((char*) r.ring.k + (size_t) (segs[i].dst_slot * stride), (char*) sk + (size_t) (src * stride), bytes, s);
                        gm::d2d_async((char*) r.ring.v + (size_t) (segs[i].dst_slot * stride), (char*) sv + (size_t) (src * stride), bytes, s);
                        src += segs[i].count;
                    }
                } else {
                    gk::glm_read_append(r.f(R::KN), r.f(R::VV), gk::glm_read_ring_dst(r.ring, stride), pos0, m, kvn, hd, s);
                }
            } else {
                gk::glm_read_append(r.f(R::KN), r.f(R::VV), gk::glm_read_ring_dst(r.ring, stride), pos0, m, kvn, hd, s);
            }
        }
        gm::event_record(mb.g.dev, r.kv[k], s);
        mk::glimmer_out_gate(r.f(R::AOUT), r.f(R::GATE), nullptr, r.f(R::GATED), m * qd, s);
        mk::quantize_q8_1(r.f(R::GATED), xq, qd, m, s);
        gk::glm_read_mm_prepare(xq, xt, qd, m, s);
        gk::glm_read_mm(W.type_o, W.w_o, xt, r.f(R::Y), qd, E, m, s);
    }

    void read_ffn(Member& mb, int lane, int64_t il, const float* x, int64_t m) {
        using R = ReadLane;
        R& r = mb.rl[lane];
        void* const s = r.stream;
        const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
        const int64_t fn = mb.w.d.f_n;
        void *const xq = r.b[R::XQ].p, *const xt = r.b[R::XT].p;
        mk::sandwich(r.f(R::Y), x, W.post_attn_norm, W.ffn_norm, post_eps, eps, r.f(R::RES), r.f(R::PRE), xq, E, m, s);
        gk::glm_read_mm_prepare(xq, xt, E, m, s);
        with_ffn(W, 0, W.w_up, s, [&](const void* p) { gk::glm_read_mm(W.type_up, p, xt, r.f(R::UP), E, fn, m, s); });
        with_ffn(W, 1, W.w_gg, s, [&](const void* p) { gk::glm_read_mm(W.type_gg, p, xt, r.f(R::GT), E, fn, m, s); });
        gk::glm_read_swiglu(r.f(R::GT), r.f(R::UP), xq, fn, m, s);
        gk::glm_read_mm_prepare(xq, xt, fn, m, s);
        with_ffn(W, 2, W.w_down, s, [&](const void* p) { gk::glm_read_mm(W.type_down, p, xt, r.f(R::DOWN), fn, E, m, s); });
    }

    // A pass's taps: [row][tap][E] on the drafter's card, [tap][row][E] pinned for those of the stages before it.
    float* tap_at(Member& dm, int slot, size_t t) const {
        return dm.rs.taps.f() + ((size_t) (slot * read_rows * n_taps) + t) * (size_t) E;
    }
    float* host_tap(int slot, size_t t) const { return read_host.taps[slot] + t * (size_t) (read_rows * E); }
    int tap_stage(size_t t) const {
        for (size_t si = 0; si < placement.stages.size(); ++si)
            for (int64_t il = placement.stages[si].layer_begin; il < placement.stages[si].layer_end; ++il)
                if (tap_of_layer[(size_t) il] == (int64_t) t) return (int) si;
        return (int) placement.stages.size();
    }

    // Beside steps, before a layer: the lane's layer before is through its attention (what stands on a card's queue is what
    // a step waits for), and no step is in the stage.  fresh: the lane has recorded nothing yet in this read.
    void stand_back(const GlmStage& st, size_t si, int lane, int64_t il, char& fresh) {
        if (!fresh) {
            const int64_t n = st.layer_end - st.layer_begin, k = (il - st.layer_begin + n - 1) % n;
            for (int mi : st.members)
                while (!gm::event_done(M(mi).rl[lane].kv[(size_t) k])) std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        fresh = 0;
        gate.stand_back(si);
    }

    // One stage of a pass, enqueued.  slot: its host staging, hand-off and taps (free: read_wide has waited for them).
    // turn(layer) returns once the pass before has enqueued the layer's K/V; turn.passed(layer) says so of this one.
    template <class Turn>
    void read_stage(size_t si, int lane, int64_t m, int64_t pos0, int slot, bool follows, const Turn& turn) {
        using R = ReadLane;
        const float* const xh = read_host.x[slot];
        const int64_t* const pos = read_host.pos[slot];
        const size_t act = (size_t) (m * E) * sizeof(float), line = (size_t) E * sizeof(float), tap_row = (size_t) n_taps * line;
        const GlmStage& st = placement.stages[si];
        std::vector<const float*> x(st.members.size());
        for (size_t j = 0; j < st.members.size(); ++j) {
            Member& mb = M(st.members[j]);
            R& r = mb.rl[lane];
            gm::set_device(mb.g.dev);
            if (si == 0) {
                gm::h2d_async(r.b[R::X].p, xh, act, r.stream);
                x[j] = r.f(R::X);
            } else {
                gm::event_wait(mb.g.dev, r.stream, mb.rs.arrived[slot]);
                gm::h2d_async(r.b[R::X].p, mb.rs.hand[slot], act, r.stream);
                x[j] = r.f(R::X);
            }
            if (n_taps && si > 0 && st.members[j] == placement.drafter_member)
                for (size_t t = 0; t < (size_t) n_taps; ++t)   // the taps of the stages before
                    if (tap_stage(t) < (int) si)
                        gm::h2d_2d_async(tap_at(mb, slot, t), tap_row, host_tap(slot, t), line, line, (size_t) m, r.stream);
            mk::rms_norm(x[j], mb.layers[0].attn_norm, eps, E, m, r.f(R::CUR), r.stream);
        }
        for (int64_t il = st.layer_begin; il < st.layer_end; ++il) {
            if (reading->share >= 0) stand_back(st, si, lane, il, reading->first[si][(size_t) lane]);
            if (n_taps && tap_of_layer[(size_t) il] >= 0) {
                const size_t t = (size_t) tap_of_layer[(size_t) il];
                Member &src = M(st.members.front()), &dm = M(placement.drafter_member);
                gm::set_device(src.g.dev);
                if (src.g.stage < dm.g.stage)
                    gm::d2h_async(host_tap(slot, t), x[0], act, src.rl[lane].stream);
                else
                    gm::d2d_2d_async(tap_at(dm, slot, t), tap_row, x[0], line, line, (size_t) m, src.rl[lane].stream);
            }
            turn(il);
            for (int mi : st.members) {
                gm::set_device(M(mi).g.dev);
                read_attention(M(mi), lane, il, m, pos0, pos, follows);
            }
            turn.passed(il);
            read_sum(st, lane, R::Y, 0, m);
            for (size_t j = 0; j < st.members.size(); ++j) {
                Member& mb = M(st.members[j]);
                gm::set_device(mb.g.dev);
                read_ffn(mb, lane, il, x[j], m);
            }
            read_sum(st, lane, R::DOWN, 1, m);
            for (size_t j = 0; j < st.members.size(); ++j) {
                Member& mb = M(st.members[j]);
                R& r = mb.rl[lane];
                gm::set_device(mb.g.dev);
                const LayerW& W = mb.layers[(size_t) (il - mb.g.layer_begin)];
                const float* next_w = il + 1 < mb.g.layer_end ? mb.layers[(size_t) (il + 1 - mb.g.layer_begin)].attn_norm
                                                              : mb.next_norm;
                float* const xout = r.f(x[j] == r.f(R::X) ? R::X2 : R::X);
                mk::sandwich(r.f(R::DOWN), r.f(R::RES), W.post_ffw_norm, next_w, post_eps, eps, xout, r.f(R::CUR),
                             nullptr, E, m, r.stream);
                x[j] = xout;
            }
        }
        if (si + 1 < placement.stages.size()) {
            // the residual alone: the next stage makes its normed input again.  Equal pairs send in parallel.
            const std::vector<int>& next = placement.stages[si + 1].members;
            for (size_t d = 0; d < next.size(); ++d) {
                const size_t j = d % st.members.size();
                Member &src = M(st.members[j]), &dst = M(next[d]);
                gm::d2h_async(dst.rs.hand[slot], x[j], act, src.rl[lane].stream);
                gm::event_record(src.g.dev, dst.rs.arrived[slot], src.rl[lane].stream);
            }
        }
        if (si + 1 == placement.stages.size())
            for (int mi : st.members) gm::event_record(M(mi).g.dev, M(mi).rs.done[slot], M(mi).rl[lane].stream);
    }

    // A read under way: its threads, how far each has come, and the caller's part of it.
    struct Reading {
        sm::SeqView row;
        std::vector<int32_t> chunk;
        sm::ReadCtx* rc = nullptr;
        double share = -1;
        int64_t n = 0, passes = 0, over = 0;   // over: passes finished, their slots are free
        std::vector<std::vector<char>> first;  // [stage][lane]
        // An event is waited for only once its recording is enqueued: through[si][l] is the last pass whose layer l (the
        // stage's end: l = its layer count) stage si has enqueued.
        std::vector<std::vector<int64_t>> through;
        std::mutex mu;
        std::condition_variable cv;
        std::exception_ptr err;
        std::vector<std::thread> workers;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        struct Stopped {};

        int64_t rows_of(int64_t i, int64_t a_pass) const { return std::min(a_pass, n - i * a_pass); }
        template <class F>
        void until(F ready) {
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return err || ready(); });
            if (err) throw Stopped{};
        }
        std::atomic<int64_t>* said = nullptr;   // Model::progress()'s count
        void say(int64_t& what, int64_t v) {
            said->fetch_add(1, std::memory_order_relaxed);
            {
                std::lock_guard lk(mu);
                what = v;
            }
            cv.notify_all();
        }
        template <class F>
        void guarded(F body) {
            try {
                body();
            } catch (const Stopped&) {
            } catch (...) {
                std::lock_guard lk(mu);
                if (!err) err = std::current_exception();
            }
            cv.notify_all();
        }
        ~Reading() {
            {
                std::lock_guard lk(mu);
                if (!err) err = std::make_exception_ptr(Stopped{});
            }
            cv.notify_all();
            for (std::thread& t : workers)
                if (t.joinable()) t.join();
        }
    };
    std::unique_ptr<Reading> reading;
    std::atomic<int64_t> read_said{0};
    struct {
        int64_t reads = 0;
        double ms = 0;
        std::vector<double> held;   // [stage] the read stood back for steps
    } beside;

    // (HostRing takes one user after the other: with matrices in host memory a read and the steps take turns)
    bool reads_beside() const { return bound && read_rows > 0 && graph_route != gg::kGraphsOff && held.empty(); }

    // share < 0: nothing decodes beside it, the read never stands back.
    void read_start(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& rc, double share) {
        workspace({}, kReadSub);   // the head stands on the owned buffers
        reading = std::make_unique<Reading>();
        reading->said = &read_said;
        Reading& R = *reading;
        R.row = row, R.rc = &rc, R.share = share;
        R.chunk.assign(chunk.begin(), chunk.end());
        R.n = (int64_t) chunk.size(), R.passes = (R.n + read_rows - 1) / read_rows;
        for (const GlmStage& st : placement.stages) {
            R.through.emplace_back((size_t) (st.layer_end - st.layer_begin + 1), -1);
            R.first.emplace_back((size_t) read_lanes, 1);
        }
        gate.open(placement.stages.size(), share);
        // A thread a stage and lane: a card's launch queue holds about one pass, so one thread for all of them would wait
        // on one full queue while other cards stand idle.
        R.guarded([&] {   // (a thread that cannot start stops the read)
            for (size_t si = 0; si < placement.stages.size(); ++si)
                for (int l = 0; l < read_lanes; ++l)
                    R.workers.emplace_back([this, &R, si, l] { R.guarded([&] { read_run(R, si, l); }); });
        });
    }

    void read_run(Reading& R, size_t si, int lane) {
        const GlmStage& st = placement.stages[si];
        std::vector<int64_t>& mine = R.through[si];
        struct Turn {
            std::function<void(int64_t)> wait, passed;
            void operator()(int64_t il) const { wait(il); }
        };
        for (int64_t i = lane; i < R.passes; i += read_lanes) {
            R.until([&] { return si == 0 ? i < R.over + read_slots : i <= R.through[si - 1].back(); });
            const int slot = (int) (i % read_slots);
            const int64_t m = R.rows_of(i, read_rows), pos0 = R.row.pos + i * read_rows;
            if (si == 0) {
                mk::embd_norm(type_embd, w_embd, R.chunk.data() + i * read_rows, eps, E, m, read_host.x[slot], nullptr);
                put_pictures(R.rc->pictures, pos0, m, read_host.x[slot]);
                for (int64_t c = 0; c < m; ++c) read_host.pos[slot][c] = pos0 + c;
            }
            const Turn turn{[&](int64_t il) { R.until([&] { return mine[(size_t) (il - st.layer_begin)] >= i - 1; }); },
                            [&](int64_t il) { R.say(mine[(size_t) (il - st.layer_begin)], i); }};
            read_stage(si, lane, m, pos0, slot, i > 0 && read_lanes > 1, turn);
            R.until([&] { return mine.back() >= i - 1; });
            R.say(mine.back(), i);
        }
    }

    // The caller's part, on its thread (the drafter is its own): a pass is over when the last stage is through it; then its
    // taps go to the drafter's ring, which keeps the last ring_slots positions only.  wait: to the read's end, else what
    // has landed.  True: the read is over, or it failed.
    bool read_pump(bool wait) {
        Reading& R = *reading;
        bool over = false;
        R.guarded([&] {
            for (; R.over < R.passes; R.say(R.over, R.over + 1)) {
                const int64_t i = R.over;
                const int slot = (int) (i % read_slots);
                if (wait) {
                    R.until([&] { return i <= R.through.back().back(); });
                } else {
                    std::lock_guard lk(R.mu);
                    if (R.err) throw Reading::Stopped{};
                    if (i > R.through.back().back()) return;
                }
                for (int mi : placement.stages.back().members) {
                    if (!wait && !gm::event_done(M(mi).rs.done[slot])) return;
                    gm::event_sync(M(mi).rs.done[slot]);
                }
                const int64_t at = R.row.pos + i * read_rows, m = R.rows_of(i, read_rows);
                if (df2 && R.n - (i * read_rows + m) < df2->ring_slots())
                    feed_taps({&R.row, 1}, M(placement.drafter_member).rs.taps.f() + (size_t) slot * (size_t) (read_rows * n_taps * E),
                              m, {&at, 1});
            }
            over = true;
        });
        std::lock_guard lk(R.mu);
        return over || R.err;
    }

    sm::Status read_end() {
        if (!reading) return {};
        read_pump(true);
        for (std::thread& t : reading->workers) t.join();
        const std::unique_ptr<Reading> R = std::move(reading);
        if (read_timing_switch())
            std::fprintf(stderr, "%s\n", gk::glm_read_chunk_timing_line(R->row.pos, R->n, R->passes, ms_since(R->t0)).c_str());
        if (R->share >= 0) {
            beside.ms += ms_since(R->t0), ++beside.reads;
            beside.held.resize(placement.stages.size());
            for (size_t si = 0; si < beside.held.size(); ++si) beside.held[si] += gate.held_ms(si);
        }
        if (R->err) {
            try {
                sync_all();   // nothing of this read may still write the conversation's K/V
            } catch (...) {
            }
            std::rethrow_exception(R->err);
        }
        if (sm::ReadCtx& rc = *R->rc; rc.logits) {
            wait_steps();   // the head works in the last stage's buffers
            for (int mi : placement.stages.back().members) {
                Member& mb = M(mi);
                gm::set_device(mb.g.dev);
                gm::d2d(mb.w.p[B_CUR], mb.rl[(R->passes - 1) % read_lanes].f(ReadLane::CUR) +
                                           (size_t) (R->rows_of(R->passes - 1, read_rows) - 1) * (size_t) E,
                        (size_t) E * sizeof(float));
            }
            head_into(0, 1, const_cast<float*>(rc.logits->rows));
        }
        if (R->share < 0) {
            sync_all();
            return {};
        }
        for (auto& mp : members)   // (the steps under way go on)
            for (ReadLane& r : mp->rl) gm::set_device(mp->g.dev), gm::stream_sync(r.stream);
        if (R->rc->logits)
            for (int mi : placement.stages.back().members) gm::sync_dev(M(mi).g.dev);
        return {};
    }

    sm::Status read_begin(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& rc) {
        if (reading) return fail("a read is under way");
        if (sm::Status st = check_read(row, chunk, rc); !st.ok) return st;
        if (!reads_beside()) return fail("this load reads and steps in turn");
        read_start(row, chunk, rc, std::max(0.0, rc.decode_share));
        return {};
    }

    sm::Status check_read(const sm::SeqView& row, std::span<const int32_t> chunk, const sm::ReadCtx& rc) const {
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
        return {};
    }

    sm::Status do_prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& rc) {
        if (sm::Status st = check_read(row, chunk, rc); !st.ok) return st;
        if (reading) return fail("a read is under way");
        if (read_rows > 0) {
            read_start(row, chunk, rc, -1);
            return read_end();
        }
        wait_steps();   // the walk works in the stages' buffers
        workspace(rc.scratch, kReadSub);
        const int64_t n = (int64_t) chunk.size();
        for (int64_t t0 = 0; t0 < n; t0 += kReadSub) {
            const int64_t m = std::min<int64_t>(kReadSub, n - t0);
            for (int64_t s = 0; s < m; ++s) set_slots(s, row.pos + t0 + s, row.kv.parts.data());
            // gl-pictures-141 step 2: the read's picture rows (absolute positions) for this walk's splice
            walk(chunk.data() + t0, m, rc.pictures, row.pos + t0);
            feed_drafter({&row, 1}, m);
            if (t0 + m == n && rc.logits) head_into(m - 1, 1, const_cast<float*>(rc.logits->rows));
            // (the walks done stand, their taps are with the drafter.  The wide read ends at its call's end: its passes
            //  overlap across stages, and it has fed the drafter for the length it was asked for)
            if (stop_flag && stop_flag->load() && t0 + m < n) {
                sync_all();
                return sm::Status{true, "", true, t0 + m};
            }
        }
        sync_all();
        return {};
    }

    sm::Status check_step(const sm::Step& step, const sm::StepOut& out) const {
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
        return {};
    }

    // The step as the direct walk: every launch waited for, the reference of the stage route and the CPU slice's path.
    sm::Status decode_walk(const sm::Step& step, sm::StepOut& out) {
        const int64_t rows = (int64_t) step.rows.size(), w = step.shape.width, m = rows * w;
        workspace(step.scratch, m);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < w; ++c)
                set_slots(r * w + c, step.rows[(size_t) r].pos + c, step.rows[(size_t) r].kv.parts.data());
        walk(step.tokens.data(), m);
        feed_drafter(step.rows, w);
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

bool GlimmerModel::reads_beside() const { return p_->reads_beside(); }

sm::Status GlimmerModel::read_begin(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) {
    try {
        return p_->read_begin(row, chunk, ctx);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

// (matrices in host memory: the narrow walk, which says nothing)
int64_t GlimmerModel::progress() const { return p_->read_rows > 0 ? p_->read_said.load() : -1; }   // (every wide read says so, beside steps or not)
bool GlimmerModel::read_landed() { return !p_->reading || p_->read_pump(false); }

sm::Status GlimmerModel::read_finish() {
    try {
        return p_->read_end();
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

sm::Status GlimmerModel::decode(const sm::Step& step, sm::StepOut& out) {
    try {
        if (sm::Status st = p_->begin_step(0, step, out); !st.ok) return st;
        return p_->finish_step(0);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

int GlimmerModel::lanes() const { return p_->bound ? p_->lanes() : 1; }

sm::Status GlimmerModel::reserve(const sm::StepShape& largest) {
    try {
        if (p_->graph_route != gg::kGraphsOff) p_->ensure_lanes((int64_t) largest.rows * largest.width);
        return {};
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

void GlimmerModel::warm(std::span<const sm::StepShape> shapes) {
    try {
        if (p_->graph_route != gg::kGraphsOff) p_->warm(shapes);
    } catch (const std::exception& e) {   // the first step of a shape makes its own
        std::fprintf(stderr, "glimmer: preparing steps stopped (%s)\n", e.what());
    }
}

sm::Status GlimmerModel::begin(int lane, const sm::Step& step, sm::StepOut& out) {
    try {
        return p_->begin_step(lane, step, out);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

bool GlimmerModel::landed(int lane) { return p_->landed(lane); }

sm::Status GlimmerModel::finish(int lane) {
    try {
        return p_->finish_step(lane);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

sm::spec::ModelDrafter* GlimmerModel::drafter() { return p_->drafter.get(); }

int64_t GlimmerModel::fallen_steps() { return g_fallen_steps; }
int GlimmerModel::read_chunk() const { return p_->read_rows > 0 ? 4096 : 0; }
void GlimmerModel::set_stop_flag(const std::atomic<bool>* flag) { p_->stop_flag = flag; }
vision::Tower* GlimmerModel::tower() { return p_->vision_tower.get(); }

const sm::ModelSpec& GlimmerModel::spec() const { return p_->spec; }

const GlmPlacement& GlimmerModel::placement() const { return p_->placement; }

uint64_t GlimmerModel::give_way(int dev, uint64_t bytes) { return p_->give_way(dev, bytes); }
uint64_t GlimmerModel::take_back(int dev, uint64_t bytes) { return p_->take_back(dev, bytes); }

std::vector<GlmMemberBytes> bind_bytes(const sm::ModelConfig& cfg, gl::Pack pack, const GlmPlacement& pl, int* window_rows) {
    GlimmerModel plan(cfg, {}, &pl);
    int rows = 0;
    return plan.p_->list_bytes(std::move(pack), window_rows ? *window_rows : rows);
}

std::vector<uint64_t> GlimmerModel::member_bytes() const {
    std::vector<uint64_t> v;
    for (size_t i = 0; i < p_->members.size(); ++i) {
        const auto& mb = *p_->members[i];
        uint64_t b = p_->weight_bytes_of[i] + (i == 0 ? p_->host_ring.slots.bytes : 0) + mb.recv.bytes + mb.tp_recv.bytes + mb.sums.bytes + mb.w.owned_bytes() + mb.rs.taps.bytes;
        for (const ReadLane& r : mb.rl)
            for (const DevBuf& x : r.b) b += x.bytes;
        if ((int) i == p_->placement.drafter_member && p_->drafter) {
            if (p_->df2) b += p_->df2->state_bytes();
            for (const DevBuf* x : {&p_->drafter->fn, &p_->drafter->win, &p_->drafter->drafts, &p_->drafter->probs}) b += x->bytes;
        }
        v.push_back(b);
    }
    return v;
}

double GlimmerModel::cpu_slice_ms() const { return p_->cpu_ms; }

}  // namespace saguaro::model::glimmer
