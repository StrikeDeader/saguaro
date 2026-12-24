// GL0.6's split-geometry test: the plan's cut (ref/PLAN-glimmer.md §4's GL0.6 row) over the 30B's
// geometry and the tiny fixture's, at TP2 and TP4 - the column ranges (q / gate / k / v / FFN gate /
// up), the row ranges (o / down = the q and FFN ranges' columns), the K/V head mapping (TP2: one head
// a card; TP4: each head whole on 2 cards - never cut, the #28777 caution), the head's vocab ranges
// (GL0.5 / GL0.7's same group), the slice helpers, and the refusals.  Pure arithmetic, no device.
#include "glimmer/kernels/glm_tp.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace glimmer::kernels;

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

// the 30B's geometry (ref/PLAN-glimmer.md §3: 32 Q / 2 KV heads of 128, n_embd 6,656, n_ff 19,968)
const GlmTpGeom k30B = {32, 2, 128, 6656, 19968};
// the tiny fixture's (tools/glimmer/geometry.py: 2 Q / 1 KV of 64, 128, 256)
const GlmTpGeom kTiny = {2, 1, 64, 128, 256};

}  // namespace

int main() {
    // ---- TP2 over the 30B: one K/V head a card, 16 Q heads a card, 9,984 FFN rows a card ----
    for (int r = 0; r < 2; ++r) {
        GlmTpPlan p;
        CHECK(glm_tp_plan(k30B, 2, r, &p), "TP2 rank %d refused", r);
        CHECK(p.tp == 2 && p.rank == r);
        CHECK(p.heads_local == 16 && p.q_n == 16 * 128 && p.q0 == r * 16 * 128);
        CHECK(p.cards_per_kv == 1 && p.kv_head == r && p.kv0 == r * 128 && p.kv_n == 128);
        CHECK(p.f_n == 9984 && p.f0 == r * 9984);
        // the ranges tile the layer exactly: q / gate 4,096 rows, FFN 19,968
        CHECK(p.q0 + p.q_n == (r + 1) * 2048 && p.f0 + p.f_n == (r + 1) * 9984);
    }

    // ---- TP4 over the 30B: 8 Q heads a card, each K/V head whole on 2 cards ----
    for (int r = 0; r < 4; ++r) {
        GlmTpPlan p;
        CHECK(glm_tp_plan(k30B, 4, r, &p), "TP4 rank %d refused", r);
        CHECK(p.heads_local == 8 && p.q_n == 8 * 128 && p.q0 == r * 1024);
        CHECK(p.cards_per_kv == 2 && p.kv_head == r / 2 && p.kv0 == (r / 2) * 128 && p.kv_n == 128);
        CHECK(p.f_n == 4992 && p.f0 == r * 4992);
        // the K/V head is never cut: a head's rows stay whole on both cards that hold it
        CHECK(p.kv_n == k30B.head_dim);
    }
    {   // the replication: heads 0 and 1 each on 2 cards, the two cards' K/V rows identical
        GlmTpPlan a, b;
        glm_tp_plan(k30B, 4, 0, &a);
        glm_tp_plan(k30B, 4, 1, &b);
        CHECK(a.kv_head == b.kv_head && a.kv0 == b.kv0);   // cards 0, 1 share head 0
        GlmTpPlan c, d;
        glm_tp_plan(k30B, 4, 2, &c);
        glm_tp_plan(k30B, 4, 3, &d);
        CHECK(c.kv_head == d.kv_head && c.kv_head == 1);   // cards 2, 3 share head 1
        CHECK(a.kv_head != c.kv_head);
    }

    // ---- the tiny fixture: TP2 replicates its one K/V head on both cards; TP4 is refused ----
    {
        GlmTpPlan p0, p1;
        CHECK(glm_tp_plan(kTiny, 2, 0, &p0) && glm_tp_plan(kTiny, 2, 1, &p1));
        CHECK(p0.heads_local == 1 && p0.q_n == 64 && p0.q0 == 0);
        CHECK(p1.q0 == 64 && p1.q_n == 64);
        CHECK(p0.cards_per_kv == 2 && p0.kv_head == 0 && p1.kv_head == 0);   // the one head, whole, on both
        CHECK(p0.f_n == 128 && p1.f_n == 128);
        GlmTpPlan p;
        CHECK(!glm_tp_plan(kTiny, 4, 0, &p));   // 2 Q heads do not cut over 4 cards
    }

    // ---- the refusals ----
    {
        GlmTpPlan p;
        CHECK(!glm_tp_plan(k30B, 2, 2, &p));            // rank outside [0, tp)
        CHECK(!glm_tp_plan(k30B, 2, -1, &p));
        CHECK(!glm_tp_plan(k30B, 0, 0, &p));            // tp outside [1, kGlmTpMax]
        CHECK(!glm_tp_plan(k30B, 9, 0, &p));
        CHECK(!glm_tp_plan(k30B, 3, 0, &p));            // 32 Q heads do not cut over 3
        CHECK(!glm_tp_plan(GlmTpGeom{32, 3, 128, 6656, 19968}, 2, 0, &p));   // tp % n_kv_heads
        CHECK(!glm_tp_plan(GlmTpGeom{2, 4, 128, 6656, 19968}, 2, 0, &p));    // n_kv_heads > n_heads
        CHECK(!glm_tp_plan(GlmTpGeom{32, 2, 128, 6656, 6}, 4, 0, &p));     // n_ff % tp (6 % 4)
        CHECK(!glm_tp_plan(GlmTpGeom{}, 2, 0, &p));     // a zero geometry
        CHECK(!glm_tp_plan(k30B, 2, 0, nullptr));
        // TP8 passes the arithmetic (the group bound is ik2's kTpMax, not the plan's TP2 / TP4)
        CHECK(glm_tp_plan(k30B, 8, 7, &p) && p.heads_local == 4 && p.cards_per_kv == 4);
    }

    // ---- the head's vocab split (GL0.5 / GL0.7's same group): the 30B's 202,048 rows ----
    {
        int64_t v0 = -1, vn = -1;
        CHECK(glm_tp_vocab_rows(202048, 2, 0, &v0, &vn) && v0 == 0 && vn == 101024);
        CHECK(glm_tp_vocab_rows(202048, 2, 1, &v0, &vn) && v0 == 101024 && vn == 101024);
        CHECK(glm_tp_vocab_rows(202048, 4, 3, &v0, &vn) && v0 == 3 * 50512 && vn == 50512);
        CHECK(!glm_tp_vocab_rows(202048, 3, 0, &v0, &vn));   // not whole over 3
        CHECK(!glm_tp_vocab_rows(100, 3, 0, &v0, &vn));
        CHECK(!glm_tp_vocab_rows(100, 2, 2, &v0, &vn));      // rank outside
        CHECK(!glm_tp_vocab_rows(0, 2, 0, &v0, &vn));
        CHECK(!glm_tp_vocab_rows(100, 2, 0, nullptr, &vn));
        CHECK(!glm_tp_vocab_rows(100, 2, 0, &v0, nullptr));
        // the ranges tile the vocab exactly at TP2 and TP4
        int64_t tot = 0;
        for (int r = 0; r < 4; ++r) {
            CHECK(glm_tp_vocab_rows(202048, 4, r, &v0, &vn));
            tot += vn;
        }
        CHECK(tot == 202048);
    }

    // ---- the slice helpers: a column split is contiguous rows, a row split is a strided gather ----
    {   // (3, 5) row-major: rows [1, 3) -> (2, 5); cols [2, 4) of every row -> (3, 2)
        const float w[15] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
        float rows_out[10];
        glm_tp_split_rows_f32(w, 5, 1, 2, rows_out);
        for (int i = 0; i < 10; ++i) CHECK(rows_out[i] == w[5 + i], "rows[%d]", i);
        float cols_out[6];
        glm_tp_split_cols_f32(w, 5, 3, 2, 2, cols_out);
        const float want[6] = {2, 3, 7, 8, 12, 13};
        for (int i = 0; i < 6; ++i) CHECK(cols_out[i] == want[i], "cols[%d]", i);
        // the F16 helpers move the same elements (bits, not values)
        uint16_t w16[15];
        for (int i = 0; i < 15; ++i) w16[i] = (uint16_t) (i + 100);
        uint16_t r16[10], c16[6];
        glm_tp_split_rows_f16(w16, 5, 1, 2, r16);
        glm_tp_split_cols_f16(w16, 5, 3, 2, 2, c16);
        for (int i = 0; i < 10; ++i) CHECK(r16[i] == w16[5 + i]);
        for (int i = 0; i < 6; ++i) CHECK(c16[i] == w16[i / 2 * 5 + 2 + i % 2]);
        // the split of a split reassembles: TP2's two q shares tile the whole
        std::vector<float> q(8 * 3), out0(4 * 3), out1(4 * 3);
        for (int i = 0; i < 8 * 3; ++i) q[i] = (float) (i % 7) - 3.0f;
        glm_tp_split_rows_f32(q.data(), 3, 0, 4, out0.data());
        glm_tp_split_rows_f32(q.data(), 3, 4, 4, out1.data());
        for (int i = 0; i < 4 * 3; ++i) {
            CHECK(out0[i] == q[i] && out1[i] == q[4 * 3 + i]);
        }
    }

    // ---- the plan's note: TP4's FFN cut (4,992) crosses a Q4_K 256-super-block - the loader's
    // re-block (GL0.2, ik2's re-blocked-rows precedent), not this header's arithmetic ----
    {
        GlmTpPlan p;
        glm_tp_plan(k30B, 4, 0, &p);
        CHECK(p.f_n == 4992 && p.f_n % 256 != 0);   // 19 x 256 + 128: documented, refused nowhere
        glm_tp_plan(k30B, 2, 0, &p);
        CHECK(p.f_n == 9984 && p.f_n % 256 == 0);   // TP2's cut is block-whole
    }

    if (g_fail == 0) {
        std::printf("glm_tp_split_test: %d checks OK\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "glm_tp_split_test: %d checks, %d FAILURES\n", g_checks, g_fail);
    return 1;
}