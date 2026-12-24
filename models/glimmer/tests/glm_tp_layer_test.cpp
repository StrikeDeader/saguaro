// GL0.6's CPU reference of the split: the plan's test - "TP2 and TP4 sums equal the unsplit layer
// within the E1 bound (bitwise where the reduction order is fixed)".  One layer (ref.py's order, the
// test's own transcription: the double-accumulation mm, ggml-cpu's rms_norm, the f64 softmax and the
// silu / sigmoid at linear_body.inc's expressions) run unsplit and over TP2 and TP4 groups, the TP
// side cut by glm_tp.hpp's plan and summed by glm_tp_comm.hpp's Comm over a fake device layer (the
// group driven in the Comm's two phases).  Held:
//   * the E1 bound (the manifest's 1e-5 bar, max|tp - unsplit| / max|unsplit|) on both all-reduce
//     points' outputs (y after o_proj, y2 after ffn_down) and on l_out - the row splits (o, down)
//     cut the dot, so their sums land within a few ulps, never bitwise;
//   * bitwise where the reduction order is fixed: the column splits (q / gate / k / v / FFN gate /
//     up) keep every dot whole, so each member's share IS the unsplit layer's rows, bitwise; the
//     all-reduce's output IS the member-order sum of the same partials, bitwise, and identical on
//     every member (the replicated parts stay identical);
//   * the K/V replication: TP4's members 0, 1 hold head 0 bitwise-equal, 2, 3 head 1 - a head is
//     never cut (#28777's caution) - and each member's local Q heads' GQA map onto the head it holds;
//   * the family's real GEMV / SwiGLU backends (GL0.4) on a member's sliced weights: bitwise against
//     the transcription (the CPU backend's dot is the double sum in element order, the same).
#include "glimmer/kernels/glm_tp.hpp"
#include "glimmer/kernels/glm_tp_comm.hpp"
#include "saguaro/kernels/glimmer_linear.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace ex = saguaro::exec;
using namespace glimmer::kernels;
// gl0-4-shared moved the linear entries to maya::kernels; the three names this test calls stay as the
// job wrote them.
using maya::kernels::gemv;
using maya::kernels::kF32;
using maya::kernels::swiglu;

static int g_fail = 0, g_checks = 0;
// (the message part is optional: a bare CHECK(x) prints the condition, CHECK(x, fmt, ...) the
// message - glm_tp_check_msg's no-argument overload takes the empty __VA_ARGS__)
static void glm_tp_check_msg() {}
template <typename... A>
static void glm_tp_check_msg(const char* fmt, A... a) { std::fprintf(stderr, fmt, a...); }

#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s", __FILE__, __LINE__, #c); \
            glm_tp_check_msg(__VA_ARGS__);                             \
            std::fputc('\n', stderr);                                  \
        }                                                              \
    } while (0)

namespace {

// the test geometry: 8 Q / 2 KV heads of 128, n_embd 1024, n_ff 2048 - whole cuts at TP2 and TP4
const GlmTpGeom kGeom = {8, 2, 128, 1024, 2048};
const int64_t kRows = 3;
const float kEps = 1e-5f, kPostEps = 1e-8f;
const float kBar = 1e-5f;   // the manifest's f32 bar (tools/glimmer/goldens.py's BARS)

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    float next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = (z ^ (z >> 31)) * 0xD1342543EA966F93ull;
        const double u = (double) (z >> 11) * (1.0 / 9007199254740992.0);
        return (float) (2.0 * u - 1.0) * 0.5f;
    }
};

// ---- the layer's weights, row-major (n_out, n_in), F32 ----
struct Weights {
    std::vector<float> wq, wgate, wk, wv, wo, wfg, wfu, wfd;
    std::vector<float> attn_norm, q_norm, k_norm, post_attn, ffn_norm, post_ffn;
    std::vector<float> x;   // (kRows, n_embd) the layer's input (the residual)

    void fill() {
        Rng r;
        const int64_t E = kGeom.n_embd, F = kGeom.n_ff, Q = kGeom.n_heads * kGeom.head_dim,
                      KV = kGeom.n_kv_heads * kGeom.head_dim;
        auto mk = [&](int64_t n_out, int64_t n_in) {
            std::vector<float> w((size_t) (n_out * n_in));
            for (float& v : w) v = r.next();
            return w;
        };
        wq = mk(Q, E);
        wgate = mk(Q, E);
        wk = mk(KV, E);
        wv = mk(KV, E);
        wo = mk(E, Q);
        wfg = mk(F, E);
        wfu = mk(F, E);
        wfd = mk(E, F);
        attn_norm.resize(E);
        post_attn.resize(E);
        ffn_norm.resize(E);
        post_ffn.resize(E);
        for (int64_t i = 0; i < E; ++i) {
            attn_norm[i] = 0.5f + r.next() * 0.1f;
            post_attn[i] = 0.5f + r.next() * 0.1f;
            ffn_norm[i] = 0.5f + r.next() * 0.1f;
            post_ffn[i] = 0.5f + r.next() * 0.1f;
        }
        q_norm.resize(kGeom.head_dim);
        k_norm.resize(kGeom.head_dim);
        for (int64_t i = 0; i < kGeom.head_dim; ++i) {
            q_norm[i] = 0.5f + r.next() * 0.1f;
            k_norm[i] = 0.5f + r.next() * 0.1f;
        }
        x.resize((size_t) kRows * E);
        for (float& v : x) v = r.next();
    }
};

// ---- ref.py's order, the test's transcription ----

// ggml-cpu's rms_norm (+ the ggml_mul): the double sum of f32 squares, an f32 mean and scale, then
// f32 (x * scale) * w.  w null is the weightless norm.
void rms_row(const float* x, const float* w, float eps, int64_t n, float* y) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += (double) x[i] * (double) x[i];
    const float mean = (float) (s / (double) n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = w != nullptr ? (x[i] * scale) * w[i] : x[i] * scale;
}

// ref.py's mm: the f64 dot of the row and the weight row, rounded once to f32 - linear_cpu.cpp's
// gemv element order, so the two agree bitwise
void mm(const float* w, int64_t n_out, int64_t n_in, const float* x, int64_t rows, float* y) {
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t o = 0; o < n_out; ++o) {
            double s = 0.0;
            const float* wr = w + (size_t) o * n_in;
            const float* xr = x + (size_t) r * n_in;
            for (int64_t k = 0; k < n_in; ++k) s += (double) wr[k] * (double) xr[k];
            y[(size_t) r * n_out + o] = (float) s;
        }
}

float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-(double) x)); }
float silu_f(float x) { return (float) ((double) x / (1.0 + std::exp(-(double) x))); }

// one head's causal attention over the rows: the f64 scores times 1/sqrt(hd), the f64 softmax
// (max-subtracted), the f64 weighted sum of V rounded once to f32 (ref.py's order).  q / k / v are
// (rows, hd); o is (rows, hd).
void attn_one_head(const float* q, const float* k, const float* v, int64_t hd, int64_t rows, float* o) {
    const double scale = 1.0 / std::sqrt((double) hd);
    for (int64_t t = 0; t < rows; ++t) {
        double att[64];
        double mx = -1e300;
        for (int64_t s = 0; s <= t; ++s) {
            double d = 0.0;
            for (int64_t i = 0; i < hd; ++i) d += (double) q[(size_t) t * hd + i] * (double) k[(size_t) s * hd + i];
            att[s] = d * scale;
            if (att[s] > mx) mx = att[s];
        }
        double sum = 0.0;
        for (int64_t s = 0; s <= t; ++s) {
            att[s] = std::exp(att[s] - mx);
            sum += att[s];
        }
        for (int64_t i = 0; i < hd; ++i) {
            double acc = 0.0;
            for (int64_t s = 0; s <= t; ++s) acc += att[s] * (double) v[(size_t) s * hd + i];
            o[(size_t) t * hd + i] = (float) (acc / sum);
        }
    }
}

// ---- the unsplit layer (ref.py's forward, the seams the goldens hold) ----
struct UnsplitOut {
    std::vector<float> cur, q, k, v, gate, attn_out, gated, y, pa, ffn_inp, cur2, act, y2, pf, l_out;
};

UnsplitOut forward_unsplit(const Weights& W) {
    const int64_t E = kGeom.n_embd, F = kGeom.n_ff, H = kGeom.n_heads, KVH = kGeom.n_kv_heads,
                  HD = kGeom.head_dim, Q = H * HD;
    UnsplitOut o;
    o.cur.resize((size_t) kRows * E);
    for (int64_t r = 0; r < kRows; ++r)
        rms_row(&W.x[(size_t) r * E], W.attn_norm.data(), kEps, E, &o.cur[(size_t) r * E]);
    o.q.resize((size_t) kRows * Q);
    o.k.resize((size_t) kRows * KVH * HD);
    o.v.resize((size_t) kRows * KVH * HD);
    o.gate.resize((size_t) kRows * Q);
    mm(W.wq.data(), Q, E, o.cur.data(), kRows, o.q.data());
    mm(W.wk.data(), KVH * HD, E, o.cur.data(), kRows, o.k.data());
    mm(W.wv.data(), KVH * HD, E, o.cur.data(), kRows, o.v.data());
    mm(W.wgate.data(), Q, E, o.cur.data(), kRows, o.gate.data());
    // the QK-norms, per head
    {
        std::vector<float> t((size_t) HD);
        for (int64_t r = 0; r < kRows; ++r)
            for (int64_t h = 0; h < H; ++h) {
                float* qr = &o.q[(size_t) r * Q + h * HD];
                rms_row(qr, W.q_norm.data(), kEps, HD, t.data());
                for (int64_t i = 0; i < HD; ++i) qr[i] = t[i];
            }
        for (int64_t r = 0; r < kRows; ++r)
            for (int64_t h = 0; h < KVH; ++h) {
                float* kr = &o.k[(size_t) r * KVH * HD + h * HD];
                rms_row(kr, W.k_norm.data(), kEps, HD, t.data());
                for (int64_t i = 0; i < HD; ++i) kr[i] = t[i];
            }
    }
    // the attention: head h reads K/V head h / (H / KVH), one head at a time into its slice
    o.attn_out.resize((size_t) kRows * Q);
    {
        const int64_t g = H / KVH;
        std::vector<float> qq((size_t) kRows * HD), kk((size_t) kRows * HD), vv((size_t) kRows * HD),
            oo((size_t) kRows * HD);
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t s = 0; s < kRows; ++s) {
                std::memcpy(&qq[(size_t) s * HD], &o.q[(size_t) s * Q + h * HD], (size_t) HD * sizeof(float));
                std::memcpy(&kk[(size_t) s * HD], &o.k[(size_t) s * KVH * HD + (h / g) * HD], (size_t) HD * sizeof(float));
                std::memcpy(&vv[(size_t) s * HD], &o.v[(size_t) s * KVH * HD + (h / g) * HD], (size_t) HD * sizeof(float));
            }
            attn_one_head(qq.data(), kk.data(), vv.data(), HD, kRows, oo.data());
            for (int64_t s = 0; s < kRows; ++s)
                for (int64_t i = 0; i < HD; ++i)
                    o.attn_out[(size_t) s * Q + h * HD + i] = oo[(size_t) s * HD + i];
        }
    }
    o.gated.resize((size_t) kRows * Q);
    for (size_t i = 0; i < o.gated.size(); ++i) o.gated[i] = o.attn_out[i] * sigmoid_f(o.gate[i]);
    o.y.resize((size_t) kRows * E);
    mm(W.wo.data(), E, Q, o.gated.data(), kRows, o.y.data());
    o.pa.resize((size_t) kRows * E);
    for (int64_t r = 0; r < kRows; ++r)
        rms_row(&o.y[(size_t) r * E], nullptr, kPostEps, E, &o.pa[(size_t) r * E]);
    for (int64_t r = 0; r < kRows; ++r)
        for (int64_t i = 0; i < E; ++i) o.pa[(size_t) r * E + i] *= W.post_attn[i];
    o.ffn_inp.resize((size_t) kRows * E);
    for (size_t i = 0; i < o.ffn_inp.size(); ++i) o.ffn_inp[i] = o.pa[i] + W.x[i];
    o.cur2.resize((size_t) kRows * E);
    for (int64_t r = 0; r < kRows; ++r)
        rms_row(&o.ffn_inp[(size_t) r * E], W.ffn_norm.data(), kEps, E, &o.cur2[(size_t) r * E]);
    std::vector<float> gt((size_t) kRows * F), up((size_t) kRows * F);
    mm(W.wfg.data(), F, E, o.cur2.data(), kRows, gt.data());
    mm(W.wfu.data(), F, E, o.cur2.data(), kRows, up.data());
    o.act.resize((size_t) kRows * F);
    for (size_t i = 0; i < o.act.size(); ++i) o.act[i] = silu_f(gt[i]) * up[i];
    o.y2.resize((size_t) kRows * E);
    mm(W.wfd.data(), E, F, o.act.data(), kRows, o.y2.data());
    o.pf.resize((size_t) kRows * E);
    for (int64_t r = 0; r < kRows; ++r)
        rms_row(&o.y2[(size_t) r * E], nullptr, kPostEps, E, &o.pf[(size_t) r * E]);
    for (int64_t r = 0; r < kRows; ++r)
        for (int64_t i = 0; i < E; ++i) o.pf[(size_t) r * E + i] *= W.post_ffn[i];
    o.l_out.resize((size_t) kRows * E);
    for (size_t i = 0; i < o.l_out.size(); ++i) o.l_out[i] = o.pf[i] + o.ffn_inp[i];
    return o;
}

// ---- the fake device layer + the group (glm_tp_comm_test's shape, all-Peer links) ----
struct FakeDevice final : ex::DeviceApi {
    std::map<std::pair<int, int>, bool> p2p;
    bool can_access_peer(int a, int b) override {
        const auto it = p2p.find({a, b});
        return it != p2p.end() && it->second;
    }
    int copy(void* dst, int, const void* src, int, size_t bytes, ex::CopyKind, ex::Stream) override {
        if (dst != nullptr && src != nullptr && bytes != 0) std::memcpy(dst, src, bytes);
        return 0;
    }
    int host_pin(void** p, size_t bytes) override {
        *p = std::malloc(bytes);
        return 0;
    }
    void host_unpin(void* p) override { std::free(p); }
    void stream_sync(ex::Stream) override {}
};

struct Group {
    int size = 0;
    int64_t max_bytes = 0;
    FakeDevice dev;
    std::vector<std::vector<char>> recvs;
    std::vector<std::vector<float>> bufs;   // the partials: the Comm sums in place here
    std::vector<uint64_t> flags;
    std::vector<void*> peer_ptrs;
    std::vector<std::unique_ptr<GlmTpComm>> comms;

    void build(int size_, int64_t max_bytes_) {
        size = size_;
        max_bytes = max_bytes_;
        for (int a = 0; a < size; ++a)
            for (int b = 0; b < size; ++b)
                if (a != b) dev.p2p[{a, b}] = true;
        recvs.assign(size, std::vector<char>((size_t) 2 * size * (size_t) max_bytes, 0));
        bufs.assign(size, std::vector<float>((size_t) max_bytes / 4, 0.0f));
        flags.assign((size_t) size * 2, 0);
        peer_ptrs.assign(size, nullptr);
        for (int j = 0; j < size; ++j) peer_ptrs[j] = recvs[j].data();
        comms.clear();
        for (int m = 0; m < size; ++m) {
            GlmTpCommConfig cfg;
            cfg.rank = m;
            cfg.size = size;
            cfg.devs.resize(size);
            for (int j = 0; j < size; ++j) cfg.devs[j] = j;
            cfg.links.assign(size, ex::CommKind::Peer);
            cfg.devices = &dev;
            cfg.recv = recvs[m].data();
            cfg.peers_recv = peer_ptrs.data();
            cfg.flags = flags.data();
            cfg.max_bytes = max_bytes;
            cfg.slots = 2;
            cfg.stall_polls = 64;
            comms.push_back(std::make_unique<GlmTpComm>(cfg));
        }
    }

    bool run_all(size_t bytes) {
        bool ok = true;
        for (int m = 0; m < size; ++m) ok = comms[m]->push_reduce(nullptr, bufs[m].data(), bytes, ex::DType::Float32) && ok;
        for (int m = 0; m < size; ++m) ok = comms[m]->complete_reduce(nullptr, bufs[m].data()) && ok;
        return ok;
    }
};

// the E1 bound's figure: max|a - b| over max|b| (the goldens' rel, against the unsplit side)
float worst_rel(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f, d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::fmax(mx, std::fabs(b[i]));
        d = std::fmax(d, std::fabs(a[i] - b[i]));
    }
    return mx == 0.0f ? d : d / mx;
}

// ---- the TP layer: the member's cut, its partials, the Comm's two sums ----
struct TpOut {
    std::vector<std::vector<float>> q, gate, k, v, act;   // the column splits (per member)
    std::vector<std::vector<float>> y_part;               // the o_proj partials (pre-all-reduce snapshots)
    std::vector<std::vector<float>> y2_part;              // the ffn_down partials (pre-all-reduce snapshots)
    std::vector<float> y, y2, l_out;                      // member 0's post-sum copies (identical on all)
    std::vector<std::vector<float>> l_out_all;
};

TpOut forward_tp(const Weights& W, int tp, Group& g) {
    const int64_t E = kGeom.n_embd, F = kGeom.n_ff, H = kGeom.n_heads, HD = kGeom.head_dim;
    TpOut o;
    o.q.assign(tp, {});
    o.gate.assign(tp, {});
    o.k.assign(tp, {});
    o.v.assign(tp, {});
    o.act.assign(tp, {});
    o.y_part.assign(tp, {});
    o.y2_part.assign(tp, {});
    o.l_out_all.assign(tp, {});

    std::vector<GlmTpPlan> plans(tp);
    for (int m = 0; m < tp; ++m) {
        CHECK(glm_tp_plan(kGeom, tp, m, &plans[m]));
        o.q[m].resize((size_t) kRows * plans[m].q_n);
        o.gate[m].resize((size_t) kRows * plans[m].q_n);
        o.k[m].resize((size_t) kRows * HD);
        o.v[m].resize((size_t) kRows * HD);
        o.act[m].resize((size_t) kRows * plans[m].f_n);
    }

    // the attention block, per member: the cut projections, the member's heads over its K/V head,
    // the gate, the o_proj partial - into the Comm's buffers (the sum is in place there)
    std::vector<float> cur((size_t) kRows * E);
    for (int64_t r = 0; r < kRows; ++r)
        rms_row(&W.x[(size_t) r * E], W.attn_norm.data(), kEps, E, &cur[(size_t) r * E]);
    std::vector<std::vector<float>> wo_m(tp), wfd_m(tp), gated(tp);
    std::vector<float> t((size_t) HD);
    for (int m = 0; m < tp; ++m) {
        const GlmTpPlan& p = plans[m];
        std::vector<float> wq_m((size_t) p.q_n * E), wgate_m((size_t) p.q_n * E), wk_m((size_t) HD * E),
            wv_m((size_t) HD * E);
        glm_tp_split_rows_f32(W.wq.data(), E, p.q0, p.q_n, wq_m.data());
        glm_tp_split_rows_f32(W.wgate.data(), E, p.q0, p.q_n, wgate_m.data());
        glm_tp_split_rows_f32(W.wk.data(), E, p.kv0, p.kv_n, wk_m.data());
        glm_tp_split_rows_f32(W.wv.data(), E, p.kv0, p.kv_n, wv_m.data());
        wo_m[m].resize((size_t) E * p.q_n);
        glm_tp_split_cols_f32(W.wo.data(), H * HD, E, p.q0, p.q_n, wo_m[m].data());
        mm(wq_m.data(), p.q_n, E, cur.data(), kRows, o.q[m].data());
        mm(wgate_m.data(), p.q_n, E, cur.data(), kRows, o.gate[m].data());
        mm(wk_m.data(), HD, E, cur.data(), kRows, o.k[m].data());
        mm(wv_m.data(), HD, E, cur.data(), kRows, o.v[m].data());
        // the QK-norms: the member's q heads and its one K/V head
        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t h = 0; h < p.heads_local; ++h) {
                float* qr = &o.q[m][(size_t) r * p.q_n + h * HD];
                rms_row(qr, W.q_norm.data(), kEps, HD, t.data());
                for (int64_t i = 0; i < HD; ++i) qr[i] = t[i];
            }
            float* kr = &o.k[m][(size_t) r * HD];
            rms_row(kr, W.k_norm.data(), kEps, HD, t.data());
            for (int64_t i = 0; i < HD; ++i) kr[i] = t[i];
        }
        // the member's heads over its K/V head (the GQA map is checked in main), one head at a time
        gated[m].resize((size_t) kRows * p.q_n);
        {
            std::vector<float> qq((size_t) kRows * HD), oo((size_t) kRows * HD), kk((size_t) kRows * HD),
                vv((size_t) kRows * HD);
            std::memcpy(kk.data(), o.k[m].data(), (size_t) kRows * HD * sizeof(float));
            std::memcpy(vv.data(), o.v[m].data(), (size_t) kRows * HD * sizeof(float));
            for (int64_t hl = 0; hl < p.heads_local; ++hl) {
                for (int64_t s = 0; s < kRows; ++s)
                    std::memcpy(&qq[(size_t) s * HD], &o.q[m][(size_t) s * p.q_n + hl * HD],
                                (size_t) HD * sizeof(float));
                // the scores read the member's K / V head for every local head
                attn_one_head(qq.data(), kk.data(), vv.data(), HD, kRows, oo.data());
                for (int64_t s = 0; s < kRows; ++s)
                    for (int64_t i = 0; i < HD; ++i)
                        gated[m][(size_t) s * p.q_n + hl * HD + i] =
                            oo[(size_t) s * HD + i] * sigmoid_f(o.gate[m][(size_t) s * p.q_n + hl * HD + i]);
            }
        }
        // the o_proj partial into the Comm's buffer (rows, E)
        mm(wo_m[m].data(), E, p.q_n, gated[m].data(), kRows, g.bufs[m].data());
        o.y_part[m] = g.bufs[m];
    }

    // all-reduce #1 (after o_proj): the two phases over the whole group
    CHECK(g.run_all((size_t) kRows * E * sizeof(float)));
    o.y = g.bufs[0];
    for (int m = 1; m < tp; ++m) CHECK(g.bufs[m] == o.y);   // identical bits on every member

    // the sandwich + the FFN's cut projections, per member (the replicated parts off the summed y)
    std::vector<float> pa((size_t) kRows * E), ffn_inp((size_t) kRows * E), cur2((size_t) kRows * E);
    for (int64_t r = 0; r < kRows; ++r)
        rms_row(&o.y[(size_t) r * E], nullptr, kPostEps, E, &pa[(size_t) r * E]);
    for (int64_t r = 0; r < kRows; ++r)
        for (int64_t i = 0; i < E; ++i) {
            pa[(size_t) r * E + i] *= W.post_attn[i];
            ffn_inp[(size_t) r * E + i] = pa[(size_t) r * E + i] + W.x[(size_t) r * E + i];
        }
    for (int64_t r = 0; r < kRows; ++r)
        rms_row(&ffn_inp[(size_t) r * E], W.ffn_norm.data(), kEps, E, &cur2[(size_t) r * E]);

    for (int m = 0; m < tp; ++m) {
        const GlmTpPlan& p = plans[m];
        std::vector<float> wfg_m((size_t) p.f_n * E), wfu_m((size_t) p.f_n * E);
        glm_tp_split_rows_f32(W.wfg.data(), E, p.f0, p.f_n, wfg_m.data());
        glm_tp_split_rows_f32(W.wfu.data(), E, p.f0, p.f_n, wfu_m.data());
        wfd_m[m].resize((size_t) E * p.f_n);
        glm_tp_split_cols_f32(W.wfd.data(), F, E, p.f0, p.f_n, wfd_m[m].data());
        std::vector<float> gt((size_t) kRows * p.f_n), up((size_t) kRows * p.f_n);
        mm(wfg_m.data(), p.f_n, E, cur2.data(), kRows, gt.data());
        mm(wfu_m.data(), p.f_n, E, cur2.data(), kRows, up.data());
        for (size_t i = 0; i < o.act[m].size(); ++i) o.act[m][i] = silu_f(gt[i]) * up[i];
        mm(wfd_m[m].data(), E, p.f_n, o.act[m].data(), kRows, g.bufs[m].data());
        o.y2_part[m] = g.bufs[m];
    }

    // all-reduce #2 (after ffn_down)
    CHECK(g.run_all((size_t) kRows * E * sizeof(float)));
    o.y2 = g.bufs[0];
    for (int m = 1; m < tp; ++m) CHECK(g.bufs[m] == o.y2);

    // the closing sandwich + residual, per member (replicated: the same bits everywhere)
    for (int m = 0; m < tp; ++m) {
        std::vector<float> pf((size_t) kRows * E), lo((size_t) kRows * E);
        for (int64_t r = 0; r < kRows; ++r)
            rms_row(&o.y2[(size_t) r * E], nullptr, kPostEps, E, &pf[(size_t) r * E]);
        for (size_t i = 0; i < pf.size(); ++i) {
            pf[i] *= W.post_ffn[i % E];
            lo[i] = pf[i] + ffn_inp[i];
        }
        o.l_out_all[m] = lo;
        if (m == 0) o.l_out = lo;
        else CHECK(lo == o.l_out);
    }
    return o;
}

}  // namespace

int main() {
    Weights W;
    W.fill();
    const UnsplitOut ref = forward_unsplit(W);
    const int64_t E = kGeom.n_embd, H = kGeom.n_heads, KVH = kGeom.n_kv_heads, HD = kGeom.head_dim,
                  Q = H * HD, KV = KVH * HD;

    for (int tp = 2; tp <= 4; tp *= 2) {
        Group g;
        g.build(tp, (int64_t) kRows * E * sizeof(float));
        const TpOut o = forward_tp(W, tp, g);

        for (int m = 0; m < tp; ++m) {
            GlmTpPlan p;
            CHECK(glm_tp_plan(kGeom, tp, m, &p));
            const int64_t gqa = H / KVH;

            // the column splits ARE the unsplit layer's rows, bitwise (the dots stay whole)
            for (int64_t r = 0; r < kRows; ++r) {
                for (int64_t i = 0; i < p.q_n; ++i) {
                    CHECK(o.q[m][(size_t) r * p.q_n + i] == ref.q[(size_t) r * Q + p.q0 + i],
                          "tp%d m%d q row %lld col %lld", tp, m, (long long) r, (long long) i);
                    CHECK(o.gate[m][(size_t) r * p.q_n + i] == ref.gate[(size_t) r * Q + p.q0 + i]);
                }
                for (int64_t i = 0; i < p.kv_n; ++i) {
                    CHECK(o.k[m][(size_t) r * HD + i] == ref.k[(size_t) r * KV + p.kv0 + i], "tp%d m%d k", tp, m);
                    CHECK(o.v[m][(size_t) r * HD + i] == ref.v[(size_t) r * KV + p.kv0 + i], "tp%d m%d v", tp, m);
                }
                // the FFN share is NOT bitwise: its input cur2 sits behind all-reduce #1 (the o_proj
                // row split), so it differs from the unsplit cur2 by the sum's rounding - the E1
                // bound is its bar (checked below, on the summed y2)
            }
            // the GQA map: every local Q head's K/V head is the one the member holds
            for (int64_t hl = 0; hl < p.heads_local; ++hl)
                CHECK(p.kv_head == (p.q0 / HD + hl) / gqa, "tp%d m%d head %lld maps to %lld, holds %lld", tp, m,
                      (long long) hl, (long long) ((p.q0 / HD + hl) / gqa), (long long) p.kv_head);
            // the all-reduce's output IS the member-order sum of the same partials, bitwise
            std::vector<float> sum1((size_t) kRows * E, 0.0f), sum2((size_t) kRows * E, 0.0f);
            for (int j = 0; j < tp; ++j)
                for (size_t i = 0; i < sum1.size(); ++i) {
                    sum1[i] += o.y_part[j][i];
                    sum2[i] += o.y2_part[j][i];
                }
            CHECK(sum1 == o.y, "tp%d m%d: all-reduce #1 is not the member-order sum", tp, m);
            CHECK(sum2 == o.y2, "tp%d m%d: all-reduce #2 is not the member-order sum", tp, m);
            // and the E1 bound on the row-split sums and the layer's output
            CHECK(worst_rel(o.y, ref.y) <= kBar, "tp%d m%d: y rel %.3g", tp, m, worst_rel(o.y, ref.y));
            CHECK(worst_rel(o.y2, ref.y2) <= kBar, "tp%d m%d: y2 rel %.3g", tp, m, worst_rel(o.y2, ref.y2));
            CHECK(worst_rel(o.l_out_all[m], ref.l_out) <= kBar, "tp%d m%d: l_out rel %.3g", tp, m,
                  worst_rel(o.l_out_all[m], ref.l_out));
        }

        // the K/V replication: the members sharing a K/V head hold it bitwise-equal (a head is never
        // cut - #28777's caution), and the heads that differ do differ
        for (int a = 0; a < tp; ++a)
            for (int b = a + 1; b < tp; ++b) {
                GlmTpPlan pa, pb;
                glm_tp_plan(kGeom, tp, a, &pa);
                glm_tp_plan(kGeom, tp, b, &pb);
                const bool same = pa.kv_head == pb.kv_head;
                const bool eq = o.k[a] == o.k[b] && o.v[a] == o.v[b];
                CHECK(same == eq, "tp%d: members %d, %d hold head %lld / %lld, K/V equal: %d", tp, a, b,
                      (long long) pa.kv_head, (long long) pb.kv_head, (int) eq);
            }
    }

    // ---- the family's real backends (GL0.4) on a member's sliced weights: bitwise against the
    // transcription on the same inputs (the CPU gemv's dot is the double sum in element order;
    // silu_f is the same exp) ----
    {
        GlmTpPlan p;
        CHECK(glm_tp_plan(kGeom, 4, 0, &p));
        // the member's q share through the library's gemv: the raw projection, the transcription's mm
        std::vector<float> wq_m((size_t) p.q_n * E);
        glm_tp_split_rows_f32(W.wq.data(), E, p.q0, p.q_n, wq_m.data());
        std::vector<float> cur((size_t) kRows * E);
        for (int64_t r = 0; r < kRows; ++r)
            rms_row(&W.x[(size_t) r * E], W.attn_norm.data(), kEps, E, &cur[(size_t) r * E]);
        std::vector<float> y_gemv((size_t) kRows * p.q_n), q_ref((size_t) kRows * p.q_n);
        gemv(kF32, wq_m.data(), cur.data(), y_gemv.data(), E, p.q_n, kRows, nullptr);
        mm(wq_m.data(), p.q_n, E, cur.data(), kRows, q_ref.data());
        CHECK(y_gemv == q_ref, "the family's gemv on the sliced q weight is not the transcription's");
        // the member's FFN share through the library's swiglu: the act against silu * up on the
        // same gate / up (any inputs - the seam is the library's op order against the transcription's)
        std::vector<float> wfg_m((size_t) p.f_n * E), wfu_m((size_t) p.f_n * E);
        glm_tp_split_rows_f32(W.wfg.data(), E, p.f0, p.f_n, wfg_m.data());
        glm_tp_split_rows_f32(W.wfu.data(), E, p.f0, p.f_n, wfu_m.data());
        std::vector<float> gt((size_t) kRows * p.f_n), up((size_t) kRows * p.f_n);
        gemv(kF32, wfg_m.data(), ref.cur2.data(), gt.data(), E, p.f_n, kRows, nullptr);
        gemv(kF32, wfu_m.data(), ref.cur2.data(), up.data(), E, p.f_n, kRows, nullptr);
        std::vector<float> act_lib((size_t) kRows * p.f_n), act_ref((size_t) kRows * p.f_n);
        swiglu(gt.data(), up.data(), act_lib.data(), nullptr, p.f_n, kRows, nullptr);
        for (size_t i = 0; i < act_ref.size(); ++i) act_ref[i] = silu_f(gt[i]) * up[i];
        CHECK(act_lib == act_ref, "the family's swiglu is not the transcription's on the same inputs");
    }

    if (g_fail == 0) {
        std::printf("glm_tp_layer_test: %d checks OK\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "glm_tp_layer_test: %d checks, %d FAILURES\n", g_checks, g_fail);
    return 1;
}