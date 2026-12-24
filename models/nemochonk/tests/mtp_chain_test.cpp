// models/nemochonk/tests/mtp_chain_test.cpp - the NemoChonk MTP head's draft chain, its K/V + indexer state
// and its draft head (PLAN-nemochonk N0.10's "depth-3 chain", "its K/V and indexer state", "draft head over a
// likely-vocabulary subset").  Synthetic on the tiny model's real blk.7 weights - no card, no goldens beyond
// the inputs the parity test already pins.
//
// Three things are proved.  (1) The state grows and rolls back: append a row at a time, roll back by a count,
// re-append, and the buffers come back byte for byte.  (2) The chain reproduces the batch: running mtp_step one
// row at a time over a carried state, fed the batch's own embedding / trunk rows, gives each step's seams equal
// to the batch's matching row - the state's causal end (n0 + t + 1) is the batch's, so the indexer's scores and
// picks and the attention over the picked rows agree row for row.  (3) The draft head scores a validated
// subset of the vocabulary to the full head's own logits on those ids, and refuses a bad subset the way the
// QFN MtpDrafter's loader does.
#include "nemochonk/mtp/mtp.hpp"
#include "nemochonk/tests/mtp_fixture.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace nemochonk::mtp;
using namespace nemochonk::ref;
using nemochonk::mtp::test::AllWeights;
using nemochonk::mtp::test::bundle_all;
using nemochonk::mtp::test::tiny_moe_params;
using nemochonk::mtp::test::tiny_shapes;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::fprintf(stderr, __VA_ARGS__);                         \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

static void row_seam(const std::vector<float>& got, size_t got_row, size_t got_stride, const float* want,
                     size_t width, const char* what) {
    for (size_t i = 0; i < width; ++i)
        CHECK(got[got_row * got_stride + i] == want[i], "%s: element %zu %g != %g", what, i,
              got[got_row * got_stride + i], want[i]);
}

int main() {
    try {
        const Golden g(fixture("tiny-f32.ncg"));
        const Model m(fixture("tiny-f32.blk.gguf"));
        const auto toks = g.tokens();
        const size_t T = toks.size(), Tm = T - 1;
        const Shapes s = tiny_shapes(m);
        const nemochonk::moe::LayerParams mp = tiny_moe_params(m);
        AllWeights a;
        bundle_all(m, mp, a);

        const std::vector<float> embd = g.at("ref.embd").f;
        const std::vector<float> rn = g.at("ref.result_norm").f;
        std::vector<float> emb(Tm * s.dim), h(Tm * s.dim);
        for (size_t t = 0; t < Tm; ++t) {
            std::memcpy(emb.data() + t * s.dim, embd.data() + (t + 1) * s.dim, s.dim * sizeof(float));
            std::memcpy(h.data() + t * s.dim, rn.data() + t * s.dim, s.dim * sizeof(float));
        }

        // ---- (1) the batch, and the state it grows
        State batch;
        Result Rb;
        mtp_step(s, a.w, emb.data(), h.data(), (int64_t) Tm, batch, Rb);
        CHECK(batch.n == (int64_t) Tm, "batch state n %lld != %zu", (long long) batch.n, Tm);

        // ---- (2) the chain: one row at a time over a carried state, the batch's own inputs
        State chain;
        std::vector<Result> Rc(Tm);
        for (size_t k = 0; k < Tm; ++k) {
            mtp_step(s, a.w, emb.data() + k * s.dim, h.data() + k * s.dim, 1, chain, Rc[k]);
            CHECK(chain.n == (int64_t) k + 1, "chain step %zu: state n %lld", k, (long long) chain.n);
        }
        CHECK(chain.n == (int64_t) Tm, "chain state n %lld != %zu", (long long) chain.n, Tm);
        // the state's rows are the batch's rows, byte for byte
        CHECK(chain.k == batch.k && chain.v == batch.v && chain.ik == batch.ik,
              "the chain's K/V/indexer rows differ from the batch's");

        // each step's seams equal the batch's matching row: x, kqv, mh, logits, the picks, the MoE ids, the margin
        for (size_t k = 0; k < Tm; ++k) {
            row_seam(Rb.x, k, (size_t) s.dim, Rc[k].x.data(), (size_t) s.dim, "x");
            row_seam(Rb.kqv, k, (size_t) s.heads * s.head_dim, Rc[k].kqv.data(),
                     (size_t) s.heads * s.head_dim, "kqv");
            row_seam(Rb.mh, k, (size_t) s.dim, Rc[k].mh.data(), (size_t) s.dim, "mh");
            row_seam(Rb.logits, k, (size_t) a.w.vocab, Rc[k].logits.data(), (size_t) a.w.vocab, "logits");
            for (int64_t i = 0; i < s.indexer.topk; ++i)
                CHECK(Rb.picks[k * s.indexer.topk + i] == Rc[k].picks[i], "picks row %zu slot %lld", k,
                      (long long) i);
            for (uint32_t i = 0; i < mp.top_k; ++i)
                CHECK(Rb.moe.ids[k * mp.top_k + i] == Rc[k].moe.ids[i], "moe ids row %zu slot %u", k, i);
            CHECK(Rb.margin[k] == Rc[k].margin[0], "margin row %zu %g != %g", k, Rb.margin[k],
                  Rc[k].margin[0]);
        }

        // ---- (1) rollback: drop the last r rows, the prefix is untouched, re-append restores the rest
        const size_t r = Tm / 2;
        const std::vector<float> k_snap = chain.k, v_snap = chain.v, ik_snap = chain.ik;
        chain.rollback((int64_t) r);
        CHECK(chain.n == (int64_t) (Tm - r), "after rollback n %lld != %zu", (long long) chain.n, Tm - r);
        bool prefix_ok = true;
        for (size_t i = 0; i < (Tm - r) * (size_t) s.head_dim; ++i)
            prefix_ok = prefix_ok && chain.k[i] == k_snap[i] && chain.v[i] == v_snap[i];
        for (size_t i = 0; i < (Tm - r) * (size_t) s.indexer.dim; ++i) prefix_ok = prefix_ok && chain.ik[i] == ik_snap[i];
        CHECK(prefix_ok, "rollback changed the kept prefix");
        for (size_t k = Tm - r; k < Tm; ++k)
            mtp_step(s, a.w, emb.data() + k * s.dim, h.data() + k * s.dim, 1, chain, Rc[k]);
        CHECK(chain.n == (int64_t) Tm, "after re-append n %lld != %zu", (long long) chain.n, Tm);
        CHECK(chain.k == k_snap && chain.v == v_snap && chain.ik == ik_snap,
              "re-append did not restore the rolled-back rows");
        // rollback clamps at zero
        chain.rollback((int64_t) Tm + 5);
        CHECK(chain.n == 0, "rollback past the start left n %lld", (long long) chain.n);

        // ---- (3) the draft head over a likely-vocabulary subset
        const std::vector<int32_t> ids = {5, 100, 200, 3, 42, 7, 255, 13};
        std::string err;
        CHECK(validate_draft_vocab(ids.data(), (int64_t) ids.size(), a.w.vocab, err),
              "a valid subset was refused: %s", err.c_str());
        const std::vector<int32_t> bad_range = {5, (int32_t) a.w.vocab, 3};
        CHECK(!validate_draft_vocab(bad_range.data(), (int32_t) bad_range.size(), a.w.vocab, err),
              "an out-of-range id was accepted");
        CHECK(!err.empty(), "an out-of-range id left no message");
        const std::vector<int32_t> bad_dup = {5, 100, 5, 3};
        CHECK(!validate_draft_vocab(bad_dup.data(), (int32_t) bad_dup.size(), a.w.vocab, err),
              "a repeated id was accepted");
        CHECK(!validate_draft_vocab(nullptr, 4, a.w.vocab, err), "a null subset was accepted");
        CHECK(!validate_draft_vocab(ids.data(), -1, a.w.vocab, err), "a negative count was accepted");

        // the subset's logits are the full head's on those ids, bit for bit (the same dense_mm rows)
        std::vector<float> sub;
        draft_head_logits(s, a.w, Rb.mh.data(), ids.data(), (int64_t) Tm, (int64_t) ids.size(), sub);
        CHECK(sub.size() == Tm * ids.size(), "draft head output %zu != %zu", sub.size(), Tm * ids.size());
        bool head_ok = true;
        for (size_t t = 0; t < Tm; ++t)
            for (size_t i = 0; i < ids.size(); ++i)
                head_ok = head_ok && sub[t * ids.size() + i] == Rb.logits[t * (size_t) a.w.vocab + ids[i]];
        CHECK(head_ok, "the draft head's subset logits differ from the full head's on those ids");

        // a single row's draft head equals the batch's row (the chain feeds one row at a time)
        std::vector<float> sub1;
        draft_head_logits(s, a.w, Rc[Tm - 1].mh.data(), ids.data(), 1, (int64_t) ids.size(), sub1);
        bool one_ok = true;
        for (size_t i = 0; i < ids.size(); ++i)
            one_ok = one_ok && sub1[i] == Rb.logits[(Tm - 1) * (size_t) a.w.vocab + ids[i]];
        CHECK(one_ok, "the chain's last row's draft head differs from the batch's");

        std::printf("nemochonk_mtp_chain_test: %d checks, %d failed - state grow/rollback, chain == batch over "
                    "%zu rows, draft head over %zu ids\n",
                    g_checks, g_fail, Tm, ids.size());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_mtp_chain_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}