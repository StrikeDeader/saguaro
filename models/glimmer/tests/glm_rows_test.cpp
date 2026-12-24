// GL0.3a's rows test: the rows dimension - PLAN-glimmer section 4's contract that every kernel takes the
// conversations dimension from day one.  Rows 1 / 4 / 16 with per-row K/V views (each row at its own
// position, so the rows' views have different lengths, and the global rows' host / VRAM spans differ
// too) give the SAME per-row results: the batched fused step's row r is bit-for-bit the row-run alone's,
// over the four K/V formats, both layer kinds and both split counts (the policy and an explicit 3, whose
// short views leave empty tail ranges that must be inert in the merge).  The CPU twin's per-row loops
// make this an equality of bits, not of tolerance - a row's result may not depend on its neighbours.
#include "glimmer/kernels/glm_attn.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace glimmer::kernels;
using maya::kernels::GlmAttnShapes;
using maya::kernels::GlmKvView;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

struct Rng {
    uint64_t s;
    float next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        const double u = (double) (z >> 11) * (1.0 / 9007199254740992.0);
        return (float) (2.0 * u - 1.0);
    }
};

struct Case {
    const char* name;
    int64_t n_heads, n_kv, head_dim;
    int fmt;
    int64_t splits;
    bool is_local;
};

struct Inputs {
    std::vector<float> q, k, v, gate;   // [T][rows][qdim / kdim / kdim / qdim]
    std::vector<float> qnw, knw;        // [head_dim]
};

static const int64_t kT = 12, kWindow = 64;

static Inputs make_inputs(const Case& c, int64_t rows) {
    const int64_t qdim = c.n_heads * c.head_dim, kdim = c.n_kv * c.head_dim;
    Rng rng{0x9E3779B97F4A7C15ull ^ (uint64_t) (c.fmt * 4 + (c.is_local ? 2 : 0) + (c.splits > 0 ? 1 : 0)) ^
            (uint64_t) (c.head_dim * 31 + c.n_heads)};
    Inputs in;
    in.q.assign((size_t) (kT * rows * qdim), 0.0f);
    in.k.assign((size_t) (kT * rows * kdim), 0.0f);
    in.v.assign(in.k.size(), 0.0f);
    in.gate.assign(in.q.size(), 0.0f);
    for (size_t i = 0; i < in.q.size(); ++i) in.q[i] = rng.next();
    for (size_t i = 0; i < in.k.size(); ++i) in.k[i] = rng.next();
    for (size_t i = 0; i < in.v.size(); ++i) in.v[i] = rng.next();
    for (size_t i = 0; i < in.gate.size(); ++i) in.gate[i] = rng.next() * 2.0f;
    in.qnw.resize((size_t) c.head_dim);
    in.knw.resize((size_t) c.head_dim);
    for (int64_t d = 0; d < c.head_dim; ++d) {
        in.qnw[d] = 0.5f + rng.next() * 0.5f;
        in.knw[d] = 0.5f + rng.next() * 0.5f;
    }
    return in;
}

// One run of the fused step: `rows` conversations (or, `only` >= 0, the batch's row `only` alone with
// fresh stores), positions t + r, the step per step.  Fills the [T][rows][qdim] outputs and the last
// step's resolved views (for the per-row-view sanity checks).
static void run_case(const Case& c, int64_t rows_batch, const Inputs& in, int only, std::vector<float>& attn,
                     std::vector<float>& gated, std::vector<float>& sig, std::vector<GlmKvView>& last_views) {
    const int64_t rows = only < 0 ? rows_batch : 1;
    const int64_t qdim = c.n_heads * c.head_dim, kdim = c.n_kv * c.head_dim;
    const GlmAttnShapes s{rows, c.n_heads, c.n_kv, c.head_dim};

    // the stores: fresh per call (both runs advance their own), local = the ring, global = the view
    const int64_t cap = glm_ring_capacity(kWindow);
    std::vector<GlmRingStore> rings((size_t) rows);
    std::vector<GlmGlobalStore> globals((size_t) rows);
    std::vector<std::vector<float>> bufs;
    auto fresh = [&](size_t n) {
        bufs.emplace_back(n, 0.0f);
        return bufs.back().data();
    };
    for (int64_t r = 0; r < rows; ++r) {
        rings[r].fmt = (int) c.fmt;
        globals[r].fmt = (int) c.fmt;
        if (c.is_local) {
            rings[r].k = fresh((size_t) cap * c.n_kv * c.head_dim);
            rings[r].v = fresh((size_t) cap * c.n_kv * c.head_dim);
            rings[r].capacity = cap;
            rings[r].window = kWindow;
        } else {
            globals[r].host_k = fresh((size_t) 64 * c.n_kv * c.head_dim);
            globals[r].host_v = fresh((size_t) 64 * c.n_kv * c.head_dim);
            globals[r].vram_k = fresh((size_t) 64 * c.n_kv * c.head_dim);
            globals[r].vram_v = fresh((size_t) 64 * c.n_kv * c.head_dim);
            globals[r].host_cap = 64;
            globals[r].vram_cap = 64;
            globals[r].split = 4;
        }
    }

    attn.assign((size_t) kT * rows * qdim, std::numeric_limits<float>::quiet_NaN());
    gated.assign(attn.size(), std::numeric_limits<float>::quiet_NaN());
    sig.assign(attn.size(), std::numeric_limits<float>::quiet_NaN());
    std::vector<int64_t> pos((size_t) rows);
    std::vector<float> q_normed((size_t) rows * qdim), k_normed((size_t) rows * kdim);
    std::vector<GlmKvView> views((size_t) rows * c.n_kv), views_host(views.size());
    std::vector<GlmAppendPlan> plan((size_t) rows), plan_host(plan.size());
    std::vector<float> partials((size_t) maya::kernels::glimmer_attn_partials_elems(
                                    rows, c.n_kv, c.splits > 0 ? c.splits : 8, s.gqa(), c.head_dim));
    GlmStepBufs b;
    b.q_normed = q_normed.data();
    b.k_normed = k_normed.data();
    b.views = views.data();
    b.views_host = views_host.data();
    b.plan = plan.data();
    b.plan_host = plan_host.data();
    b.partials = partials.data();
    std::vector<float> a1((size_t) rows * qdim), g1((size_t) rows * qdim), sg1((size_t) rows * qdim);

    for (int64_t t = 0; t < kT; ++t) {
        for (int64_t r = 0; r < rows; ++r) pos[r] = only < 0 ? t + r : t + only;
        const size_t base = only < 0 ? (size_t) (t * rows_batch) : (size_t) (t * rows_batch + only);
        glm_attn_decode_step(
            in.q.data() + base * qdim, in.k.data() + base * kdim, in.v.data() + base * kdim,
            in.gate.data() + base * qdim, in.qnw.data(), in.knw.data(), pos.data(), c.is_local, 500000.0f,
            1e-5f, rings.data(), globals.data(), s, (int) c.fmt, c.splits, b, a1.data(), g1.data(),
            sg1.data(), nullptr);
        for (int64_t d = 0; d < rows * qdim; ++d) {
            attn[(size_t) (t * rows) * qdim + d] = a1[d];
            gated[(size_t) (t * rows) * qdim + d] = g1[d];
            sig[(size_t) (t * rows) * qdim + d] = sg1[d];
        }
    }
    last_views = views;   // the CPU backend resolves straight into views (views_host is the device staging)
}

int main() {
    const Case cases[] = {
        {"rows 1, local, F32", 2, 1, 64, maya::kernels::kGlmKvF32, 0, true},
        {"rows 4, local, F32", 2, 1, 64, maya::kernels::kGlmKvF32, 0, true},
        {"rows 16, local, F32", 2, 1, 64, maya::kernels::kGlmKvF32, 0, true},
        {"rows 4, local, FP16", 2, 1, 64, maya::kernels::kGlmKvF16, 0, true},
        {"rows 4, local, INT8", 2, 1, 64, maya::kernels::kGlmKvInt8G32, 0, true},
        {"rows 4, local, INT4", 2, 1, 64, kGlmKvInt4G32, 0, true},
        {"rows 4, global, F32", 2, 1, 64, maya::kernels::kGlmKvF32, 0, false},
        {"rows 4, global, INT4", 2, 1, 64, kGlmKvInt4G32, 0, false},
        {"rows 4, gqa 2, hd 32, local, F32", 4, 2, 32, maya::kernels::kGlmKvF32, 0, true},
        {"rows 4, gqa 2, hd 32, global, INT4", 4, 2, 32, kGlmKvInt4G32, 0, false},
        {"rows 4, local, F32, splits 3", 2, 1, 64, maya::kernels::kGlmKvF32, 3, true},
        {"rows 4, global, INT4, splits 3", 2, 1, 64, kGlmKvInt4G32, 3, false},
    };
    const int64_t rows_list[] = {1, 4, 16, 4, 4, 4, 4, 4, 4, 4, 4, 4};
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ++ci) {
        const Case& c = cases[ci];
        const int64_t rows = rows_list[ci];
        const int64_t qdim = c.n_heads * c.head_dim;
        const Inputs in = make_inputs(c, rows);
        std::vector<float> a_b, g_b, s_b;
        std::vector<GlmKvView> vb;
        run_case(c, rows, in, -1, a_b, g_b, s_b, vb);

        // the per-row views really differ: row r's view at the last step spans min(window, kT + r) positions
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t j = 0; j < c.n_kv; ++j) {
                const GlmKvView& v = vb[(size_t) (r * c.n_kv + j)];
                const int64_t want = std::min(kWindow, kT + r);
                CHECK(v.len == want && v.k[0].count + v.k[1].count == want,
                      "%s row %lld: view len %lld, the position says %lld", c.name, (long long) r,
                      (long long) v.len, (long long) want);
                if (!c.is_local) {
                    const int64_t host = std::min((int64_t) 4, want);
                    CHECK(v.k[0].count == host && v.k[1].count == want - host,
                          "%s row %lld: the host / VRAM spans %lld + %lld", c.name, (long long) r,
                          (long long) v.k[0].count, (long long) v.k[1].count);
                }
            }

        // the batched rows against the alone runs, bit for bit
        for (int64_t r = 0; r < rows; ++r) {
            std::vector<float> a_1, g_1, s_1;
            std::vector<GlmKvView> v_1;
            run_case(c, rows, in, (int) r, a_1, g_1, s_1, v_1);
            for (int64_t t = 0; t < kT; ++t) {
                const size_t ib = (size_t) (t * rows + r) * qdim, i1 = (size_t) t * qdim;
                CHECK(std::memcmp(a_b.data() + ib, a_1.data() + i1, (size_t) qdim * sizeof(float)) == 0,
                      "%s row %lld step %lld: attn_out differs from the alone run", c.name, (long long) r,
                      (long long) t);
                CHECK(std::memcmp(g_b.data() + ib, g_1.data() + i1, (size_t) qdim * sizeof(float)) == 0,
                      "%s row %lld step %lld: gated differs", c.name, (long long) r, (long long) t);
                CHECK(std::memcmp(s_b.data() + ib, s_1.data() + i1, (size_t) qdim * sizeof(float)) == 0,
                      "%s row %lld step %lld: sig differs", c.name, (long long) r, (long long) t);
            }
        }
    }
    std::printf("glm_rows_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}