// GL0.3a's ring test: the local layers' K/V ring - the plan's capacity (window + 16 = 2,064 at the real
// model's 2,048), the slot wrap, the view's unwrap into at most two spans, and the whole path through the
// CPU backend's append: known records appended past the wrap read back through the resolved view at the
// positions the window says, the overwritten slot holds the newest position, and the buffer never grows.
// The store logic is glm_store.hpp's inline host code (the fake-host test runs the same resolution over
// fake device memory); the appends are models/glimmer/kernels/glm_attn_cpu.cpp's.
#include "glimmer/kernels/glm_attn.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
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

static const int64_t kWindow = 2048, kCap = 2064;

// the record pattern position p's kv head j's dimension d holds (exact in f32, distinct everywhere)
static float pat(int64_t p, int64_t j, int64_t d) {
    return (float) ((p % 97) * 0.25 + j * 8.0 + d * 0.0625);
}

template <class F>
static bool throws(const char* what, F fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    ++g_checks;
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s did not throw\n", what);
    return false;
}

int main() {
    // the plan's capacity
    CHECK(glm_ring_capacity(kWindow) == 2064, "the ring capacity is %lld, the plan says 2,064",
          (long long) glm_ring_capacity(kWindow));
    CHECK(glm_ring_capacity(0) == 16, "capacity of a zero window");

    // the slot wrap
    {
        int64_t slot = -1;
        CHECK(glm_ring_slot(0, kCap, &slot) && slot == 0, "slot(0)");
        CHECK(glm_ring_slot(2063, kCap, &slot) && slot == 2063, "slot(2063)");
        CHECK(glm_ring_slot(2064, kCap, &slot) && slot == 0, "slot(2064) wraps");
        CHECK(glm_ring_slot(2065, kCap, &slot) && slot == 1, "slot(2065)");
        CHECK(glm_ring_slot(100000, kCap, &slot) && slot == 100000 % kCap, "slot(100000)");
        CHECK(!glm_ring_slot(-1, kCap, &slot), "a negative position has no slot");
        CHECK(!glm_ring_slot(5, 0, &slot), "a zero capacity has no slot");
    }

    // the view's unwrap: one span below the wrap, two across it, the boundary positions exact
    {
        const GlmAttnShapes s{1, 2, 2, 64};
        GlmRingStore st;
        st.capacity = kCap;
        st.window = kWindow;
        st.fmt = maya::kernels::kGlmKvF32;
        std::vector<float> kb((size_t) kCap * 2 * 64), vb(kb.size());
        st.k = kb.data();
        st.v = vb.data();
        const int64_t rec = 4 * 64, stride = 2 * rec;

        GlmKvView v = glm_ring_view(st, s, 40, 0);
        CHECK(v.len == 41 && v.k[0].count == 41 && v.k[1].count == 0, "view at 40: len %lld spans %lld/%lld",
              (long long) v.len, (long long) v.k[0].count, (long long) v.k[1].count);
        CHECK(v.k[0].stride == stride && v.k[0].base == (const char*) st.k, "view at 40: stride/base");

        v = glm_ring_view(st, s, 2063, 1);
        CHECK(v.len == 2048 && v.k[0].count == 2048 && v.k[1].count == 0, "view at 2063 fits in one span");
        CHECK(v.k[0].base == (const char*) st.k + 16 * stride + rec, "view at 2063: slot 16, kv head 1");

        v = glm_ring_view(st, s, 2064, 0);
        CHECK(v.len == 2048 && v.k[0].count == 2047 && v.k[1].count == 1, "view at 2064 wraps by one");
        CHECK(v.k[0].base == (const char*) st.k + 17 * stride, "wrapped span 0 starts at slot 17");
        CHECK(v.k[1].base == (const char*) st.k && v.k[1].count == 1, "wrapped span 1 is slot 0");

        v = glm_ring_view(st, s, 3000, 0);
        CHECK(v.len == 2048, "view at 3000: len");
        const int64_t start = 3000 + 1 - 2048, slot0 = start % kCap, n0 = kCap - slot0;
        CHECK(v.k[0].count == n0 && v.k[1].count == 2048 - n0 && v.k[0].count + v.k[1].count == v.len,
              "view at 3000: spans %lld + %lld tile %lld", (long long) v.k[0].count, (long long) v.k[1].count,
              (long long) v.len);
        CHECK(slot0 == 953 && n0 == 1111, "the unwrap's arithmetic (slot0 %lld, n0 %lld)", (long long) slot0,
              (long long) n0);
        CHECK(v.v[0].base == (const char*) st.v + slot0 * stride, "the V side resolves the same way");
    }

    // the whole path through the CPU backend: append past the wrap, read the view back
    {
        const int64_t rows = 2, n_kv = 2, hd = 64;
        const GlmAttnShapes s{rows, 2, n_kv, hd};
        std::vector<GlmRingStore> stores((size_t) rows);
        std::vector<std::vector<float>> bufs((size_t) (2 * rows));
        for (int64_t r = 0; r < rows; ++r) {
            bufs[(size_t) (2 * r)].assign((size_t) kCap * n_kv * hd, 0.0f);
            bufs[(size_t) (2 * r + 1)].assign((size_t) kCap * n_kv * hd, 0.0f);
            stores[r].k = bufs[(size_t) (2 * r)].data();
            stores[r].v = bufs[(size_t) (2 * r + 1)].data();
            stores[r].capacity = kCap;
            stores[r].window = kWindow;
            stores[r].fmt = maya::kernels::kGlmKvF32;
        }
        const int64_t last = 2200;   // past the wrap (2064) and past the window's start (153)
        std::vector<float> k((size_t) rows * n_kv * hd), v(k.size());
        std::vector<int64_t> pos((size_t) rows);
        std::vector<GlmAppendPlan> plan((size_t) rows), plan_host((size_t) rows);
        for (int64_t p = 0; p <= last; ++p) {
            for (int64_t r = 0; r < rows; ++r) {
                pos[r] = p + r;   // the rows sit at different positions: different slots, different views
                for (int64_t j = 0; j < n_kv; ++j)
                    for (int64_t d = 0; d < hd; ++d) {
                        k[(size_t) (r * n_kv + j) * hd + d] = pat(p + r, j, d) + 0.5f * r;
                        v[(size_t) (r * n_kv + j) * hd + d] = pat(p + r, j, d) * -0.75f;
                    }
            }
            glm_ring_append(k.data(), v.data(), stores.data(), pos.data(), s, plan.data(), plan_host.data(),
                            nullptr);
        }
        // the slot holds the newest position's record (position 2200 overwrote slot 136's old one)
        const int64_t rec = 4 * hd, stride = n_kv * rec;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t p = last + r, slot = p % kCap;
            for (int64_t j = 0; j < n_kv; ++j) {
                const float* kr = (const float*) ((const char*) stores[r].k + slot * stride + j * rec);
                const float* vr = (const float*) ((const char*) stores[r].v + slot * stride + j * rec);
                for (int64_t d = 0; d < hd; ++d) {
                    CHECK(kr[d] == pat(p, j, d) + 0.5f * r, "row %lld slot: K[p=%lld][%lld][%lld] = %.9g",
                          (long long) r, (long long) p, (long long) j, (long long) d, kr[d]);
                    CHECK(vr[d] == pat(p, j, d) * -0.75f, "row %lld slot: V[p=%lld][%lld][%lld]", (long long) r,
                          (long long) p, (long long) j, (long long) d);
                }
            }
        }
        // and the resolved view reads the window back, in order, across the wrap
        std::vector<GlmKvView> views((size_t) (rows * n_kv));
        glm_ring_views(stores.data(), pos.data(), s, rows, views.data());
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t j = 0; j < n_kv; ++j) {
                const GlmKvView& view = views[(size_t) (r * n_kv + j)];
                const int64_t p_end = last + r;
                CHECK(view.len == std::min(kWindow, p_end + 1), "row %lld kv %lld: view len %lld", (long long) r,
                      (long long) j, (long long) view.len);
                const int64_t p_start = p_end + 1 - view.len;
                for (int64_t p = p_start; p <= p_end; ++p) {
                    const float* kr = (const float*) maya::kernels::glm_view_kptr(view, p - p_start);
                    const float* vr = (const float*) maya::kernels::glm_view_vptr(view, p - p_start);
                    for (int64_t d = 0; d < hd; ++d) {
                        CHECK(kr[d] == pat(p, j, d) + 0.5f * r, "view K[p=%lld] row %lld kv %lld d %lld",
                              (long long) p, (long long) r, (long long) j, (long long) d);
                        CHECK(vr[d] == pat(p, j, d) * -0.75f, "view V[p=%lld] row %lld kv %lld d %lld",
                              (long long) p, (long long) r, (long long) j, (long long) d);
                    }
                }
            }
        // the buffer never grows: the appends past the capacity wrote into the same allocation
        CHECK(bufs[0].size() == (size_t) kCap * n_kv * hd, "the ring's allocation is the capacity's");
    }

    // the refusals
    {
        const GlmAttnShapes s{1, 2, 1, 64};
        std::vector<float> kb(64), vb(64), k(64), v(64);
        std::vector<int64_t> pos{0};
        GlmRingStore st;
        st.k = kb.data();
        st.v = vb.data();
        st.capacity = 8;
        st.window = 8;
        st.fmt = maya::kernels::kGlmKvF32;
        auto neg_pos = [&] {
            std::vector<int64_t> p{-1};
            glm_ring_append(k.data(), v.data(), &st, p.data(), s, nullptr, nullptr, nullptr);
        };
        auto bad_window = [&] {
            GlmRingStore st2 = st;
            st2.window = 9;   // over the capacity
            glm_ring_append(k.data(), v.data(), &st2, pos.data(), s, nullptr, nullptr, nullptr);
        };
        auto null_buf = [&] {
            GlmRingStore st2 = st;
            st2.k = nullptr;
            glm_ring_append(k.data(), v.data(), &st2, pos.data(), s, nullptr, nullptr, nullptr);
        };
        auto no_room = [&] {
            // a global store with no room in either region
            std::vector<float> hk(64), hv(64), vk(64), vv(64);
            GlmGlobalStore gs;
            gs.host_k = hk.data();
            gs.host_v = hv.data();
            gs.vram_k = vk.data();
            gs.vram_v = vv.data();
            gs.host_cap = 4;
            gs.vram_cap = 4;
            gs.split = 4;
            gs.n = 8;
            gs.fmt = kGlmKvInt4G32;
            std::vector<int64_t> p{9};
            glm_global_append(k.data(), v.data(), &gs, p.data(), s, nullptr, nullptr, nullptr);
        };
        const bool t1 = throws("a negative position", neg_pos), t2 = throws("window over capacity", bad_window),
                   t3 = throws("a null ring buffer", null_buf), t4 = throws("a global position with no room", no_room);
        CHECK(t1 && t2 && t3 && t4, "every refusal throws");
    }

    std::printf("glm_ring_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}