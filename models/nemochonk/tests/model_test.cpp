// models/nemochonk/tests/model_test.cpp - N1.1: the NemoChonk Model end to end on N0.1's tiny goldens, through the
// ARCH 3 interface (bind / prefill / decode / drafter) with the state parts in a stand-in runtime's arena.
//
//   for each layout (f32 at the f32 bar 1e-5, mx at 1e-2) and store (the f32 reference store at the layout's bar;
//   int8 K/V with f32 indexer keys at the NC bar 1.5e-2 on every row; the serving int8 store - Ken Q5 - with
//   the near-tie pick flips its keys cause pooled: >= 75 % of the rows at the NC bar, top-1 >= 95 %):
//     - a read with every position's logits (G2's entry) vs ref.logits / llama.logits, and the MTP head's entries
//       behind it vs ref.mtp.logits / llama.mtp.logits
//     - the same read in passes of 7 tokens vs llama.logits_ub7
//     - token-by-token decode vs llama.logits_ub1
//     - a verify step with rollback: 2- and 3-token steps whose last tokens are "rejected" (the next call starts
//       inside the window), two conversations in one step at different depths, the logits vs the goldens
//     - the MTP draft path: a 1-draft chain's logits vs the golden entry, then the 1-draft verify step
//     - the parts' save / restore: the bytes out after a read, into a fresh arena, the rest decoded there equal
//       bit for bit to the uninterrupted conversation
//   plus both GGUF name schemes (the orig file's logits equal the blk file's bit for bit), the registry entry and
//   the refusals (a call off the conversation's depth, a short part list).
#include "nemochonk/kernels/gdp_chunk.hpp"
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/model/nc_spec.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace nemochonk::ref;
using namespace nemochonk::model;
namespace sm = saguaro::model;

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

static double rel_rows(const float* got, const float* want, size_t n) { return diff(got, want, n).rel(); }

static int argmax(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i)
        if (x[i] > x[b]) b = i;
    return b;
}

struct Conv {
    PartArena arena;
    uint64_t id = 0;
    sm::SeqView at(int64_t pos) const {
        sm::SeqView v;
        v.conv = id;
        v.pos = pos;
        v.kv = arena.kv();
        return v;
    }
};

struct Harness {
    NcModel* m;
    int V;
    // one decode step over rows; logits (rows x width x V) out
    sm::Status step(const std::vector<sm::SeqView>& rows, const std::vector<int32_t>& toks, int width,
                    std::vector<float>& logits) {
        logits.assign(rows.size() * (size_t) width * V, 0.0f);
        sm::HandleSet hs;
        sm::Step s{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks),
                   sm::StepShape{(int) rows.size(), width}, sm::ScratchView{}, hs};
        sm::StepOut out;
        out.logits.rows = logits.data();
        out.logits.n_rows = (int) rows.size();
        out.logits.width = width;
        out.logits.vocab = V;
        return m->decode(s, out);
    }
};

enum class Store { f32, i8_kv, i8 };

#if defined(NEMOCHONK_MODEL_GPU)
constexpr bool kOnCard = true;
#else
constexpr bool kOnCard = false;
#endif
#if defined(__aarch64__)
constexpr bool kArm = true;
#else
constexpr bool kArm = false;
#endif

static void run(const std::string& lay, Store store) {
    const bool f32_ref = store == Store::f32;
    // on a card the quantised arm's rows are pooled as the int8 store's are: the card's op order moves its
    // activations ~1e-6 from the CPU's, the BF16 / Q8 activation rounding of the next matmul turns that into a
    // flipped rounding (~2^-9 an element), and the tiny model's near-tie picks (index margins to 0.0046, the
    // manifest's) turn a moved score into another pick set - the per-row bar is the CPU core's bit-match, the
    // card's is the pool (G1, 12-20: 0.79-0.96 of the rows at the NC bar, top-1 0.975)
    // (an ARM CPU's float order differs from the x86 goldens' the same way: one BF16 activation 2 ulps from its rounding
    // edge, row 36 of block 0's attn_output, is all that moves the read there)
    const bool pooled = store == Store::i8 || ((kOnCard || kArm) && lay != "f32");
    const double t1_bar = f32_ref && !pooled ? 1.0 : 0.95;
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const std::vector<int32_t> tok = g.tokens();
    const int T = (int) tok.size();
    const double bar = f32_ref ? (lay == "f32" ? 1e-5 : 1e-2) : 1.5e-2;
    const std::string tag = lay + (store == Store::f32 ? "/f32-store" : store == Store::i8_kv ? "/int8-kv" : "/int8");

    sm::ModelConfig cfg;
    cfg.pack = fixture("tiny-" + lay + ".blk.gguf");
    NcOptions opt;
    opt.kv_f32_ref = f32_ref;
    opt.keys_f32_ref = store == Store::i8_kv;
    NcModel m(cfg, opt);
    sm::Status st = m.bind({});
    CHECK(st.ok, "%s: bind: %s", tag.c_str(), st.message.c_str());
    if (!st.ok) return;
    const int V = (int) m.geo().V;
    Harness H{&m, V};
    const auto& want = g.at("llama.logits").f;
    const auto& want_ref = g.at("ref.logits").f;
    const auto& want_mtp = g.has("llama.mtp.logits") ? g.at("llama.mtp.logits").f : g.at("ref.mtp.logits").f;
    // the f32 stores and the int8 K/V (f32 keys) hold every row to the bar; the serving int8 store's indexer
    // keys move near-tie picks (the tiny model's index margins reach 0.0046 - manifest min_index_margin), and a
    // flipped pick moves its row past any per-row bar: there the rows are pooled and >= 75 % must sit at the
    // NC bar (measured 0.82 / 0.89), the top-1 >= 95 %; the int8-K/V arm, f32 keys, is the control: every row at
    // the NC bar, so the pooled rows are the keys' pick flips (N0.5's pick-seam rule judges those per kernel)
    double worst = 0;
    size_t pool_rows = 0, pool_in = 0;
    auto seam = [&](const float* got, const float* w, size_t rows, const char* what) {
        double r = 0;
        for (size_t t = 0; t < rows; ++t) {
            const double rr = rel_rows(got + t * V, w + t * V, (size_t) V);
            r = std::max(r, rr);
            ++pool_rows;
            pool_in += rr <= bar;
        }
        worst = std::max(worst, r);
        if (!pooled) CHECK(r <= bar, "%s: %s rel %.3g > %.3g", tag.c_str(), what, r, bar);
        return r;
    };
    auto top1 = [&](const float* got, const float* w, size_t rows) {
        size_t same = 0;
        for (size_t t = 0; t < rows; ++t) same += argmax(got + t * V, V) == argmax(w + t * V, V);
        return (double) same / (double) rows;
    };

    // ---- the read with every position's logits + the MTP head's entries
    double r_read = 0, r_mtp = 0, t1 = 0;
    {
        Conv c;
        c.id = 1;
        c.arena.alloc(m.layout(), 64);
        std::vector<float> lg, ml;
        st = m.prefill_logits(c.at(0), tok, lg, &ml);
        CHECK(st.ok, "%s: prefill_logits: %s", tag.c_str(), st.message.c_str());
        CHECK(lg.size() == (size_t) T * V, "%s: %zu logits", tag.c_str(), lg.size());
        CHECK(ml.size() == (size_t) (T - 1) * V, "%s: %zu MTP logits", tag.c_str(), ml.size());
        if (lg.size() == (size_t) T * V) {
            r_read = seam(lg.data(), want.data(), T, "read vs llama.logits");
            seam(lg.data(), want_ref.data(), T, "read vs ref.logits");
            t1 = top1(lg.data(), want.data(), T);
            CHECK(t1 >= t1_bar, "%s: read top-1 %.3f", tag.c_str(), t1);
        }
        if (ml.size() == (size_t) (T - 1) * V) {
            r_mtp = seam(ml.data(), want_mtp.data(), T - 1, "MTP entries vs mtp.logits");
            seam(ml.data(), g.at("ref.mtp.logits").f.data(), T - 1, "MTP entries vs ref.mtp.logits");
        }
    }

    // ---- the same read in passes of 7 (the pending h row and the stores carried across passes)
    {
        NcOptions o7 = opt;
        o7.max_chunk = 7;
        NcModel m7(cfg, o7);
        CHECK(m7.bind({}).ok, "%s: bind (chunk 7)", tag.c_str());
        Conv c;
        c.id = 2;
        c.arena.alloc(m7.layout(), 64);
        std::vector<float> lg, ml;
        st = m7.prefill_logits(c.at(0), tok, lg, &ml);
        CHECK(st.ok && lg.size() == (size_t) T * V, "%s: chunk-7 read: %s", tag.c_str(), st.message.c_str());
        if (lg.size() == (size_t) T * V) {
            const auto& w7 = g.has("llama.logits_ub7") ? g.at("llama.logits_ub7").f : want;
            seam(lg.data(), w7.data(), T, "chunk-7 read vs llama.logits_ub7");
        }
        if (ml.size() == (size_t) (T - 1) * V) seam(ml.data(), want_mtp.data(), T - 1, "chunk-7 MTP entries");
        else CHECK(false, "%s: chunk-7 MTP logits %zu", tag.c_str(), ml.size());
    }

    // ---- a chunked scan that declines (a tier the build or card lacks; the same return a failed workspace
    // allocation gives) takes the step loop: the read equals the gdp_chunk-off read exactly
    if (lay == "f32" || store == Store::i8) {
        auto read_with = [&](bool chunk, int tier, std::vector<float>& lg) {
            NcOptions o = opt;
            o.gdp_chunk = chunk;
            o.gdp_tier = tier;
            NcModel mm(cfg, o);
            CHECK(mm.bind({}).ok, "%s: bind (gdp tier %d)", tag.c_str(), tier);
            Conv c;
            c.id = 5;
            c.arena.alloc(mm.layout(), 64);
            return mm.prefill_logits(c.at(0), tok, lg, nullptr).ok;
        };
        const int declined = kOnCard ? 99 : (int) nemochonk::kernels::GdpChunkTier::Wmma;
        std::vector<float> a, b;
        const bool ok = read_with(true, declined, a) && read_with(false, 0, b);
        CHECK(ok && a.size() == b.size() && a == b, "%s: a declined chunked scan's read != the step loop's",
              tag.c_str());
    }

    // ---- token-by-token decode
    double r_dec = 0;
    std::vector<float> dec_all((size_t) T * V);
    {
        Conv c;
        c.id = 3;
        c.arena.alloc(m.layout(), 64);
        std::vector<float> lg;
        for (int t = 0; t < T; ++t) {
            st = H.step({c.at(t)}, {tok[(size_t) t]}, 1, lg);
            CHECK(st.ok, "%s: decode %d: %s", tag.c_str(), t, st.message.c_str());
            if (!st.ok) break;
            std::copy(lg.begin(), lg.end(), dec_all.begin() + (ptrdiff_t) t * V);
        }
        const auto& w1 = g.has("llama.logits_ub1") ? g.at("llama.logits_ub1").f : want;
        r_dec = seam(dec_all.data(), w1.data(), T, "decode vs llama.logits_ub1");
        CHECK(top1(dec_all.data(), w1.data(), T) >= t1_bar, "%s: decode top-1", tag.c_str());
    }

    // ---- verify steps with rollback, then two conversations in one step
    {
        Conv c;
        c.id = 4;
        c.arena.alloc(m.layout(), 64);
        sm::ReadCtx ctx;
        std::vector<float> last((size_t) V);
        saguaro::sample::LogitsWindow lw;
        lw.rows = last.data();
        lw.n_rows = 1;
        lw.vocab = V;
        ctx.logits = &lw;
        st = m.prefill(c.at(0), std::span<const int32_t>(tok.data(), 20), ctx);
        CHECK(st.ok, "%s: prefill 20: %s", tag.c_str(), st.message.c_str());
        seam(last.data(), want.data() + 19 * (size_t) V, 1, "prefill's last logits (ReadCtx)");
        std::vector<float> lg;
        // pos 20, [t20 t21]; then the draft t21 "rejected": pos 21 again, [t21 t22]
        st = H.step({c.at(20)}, {tok[20], tok[21]}, 2, lg);
        CHECK(st.ok, "%s: verify 20: %s", tag.c_str(), st.message.c_str());
        if (st.ok) seam(lg.data(), want.data() + 20 * (size_t) V, 2, "verify [20,21]");
        st = H.step({c.at(21)}, {tok[21], tok[22]}, 2, lg);
        CHECK(st.ok, "%s: rollback to 21: %s", tag.c_str(), st.message.c_str());
        if (st.ok) seam(lg.data(), want.data() + 21 * (size_t) V, 2, "after rollback [21,22]");
        // 3 wide, back to the window's start (every draft rejected), then on
        st = H.step({c.at(23)}, {tok[23], tok[24], tok[25]}, 3, lg);
        CHECK(st.ok, "%s: verify 23: %s", tag.c_str(), st.message.c_str());
        st = H.step({c.at(23)}, {tok[23]}, 1, lg);
        CHECK(st.ok, "%s: rollback to 23: %s", tag.c_str(), st.message.c_str());
        if (st.ok) seam(lg.data(), want.data() + 23 * (size_t) V, 1, "after full rejection [23]");
        // a call outside the window is refused by name
        st = H.step({c.at(10)}, {tok[10]}, 1, lg);
        CHECK(!st.ok, "%s: a call at 10 after 24 was accepted", tag.c_str());
        st = H.step({c.at(30)}, {tok[30]}, 1, lg);
        CHECK(!st.ok, "%s: a call past the depth was accepted", tag.c_str());

        // two conversations, different depths, one 2-wide step (the position-major permutation)
        Conv a, b;
        a.id = 5;
        b.id = 6;
        a.arena.alloc(m.layout(), 64);
        b.arena.alloc(m.layout(), 64);
        sm::ReadCtx none;
        CHECK(m.prefill(a.at(0), std::span<const int32_t>(tok.data(), 10), none).ok, "%s: prefill a", tag.c_str());
        CHECK(m.prefill(b.at(0), std::span<const int32_t>(tok.data(), 15), none).ok, "%s: prefill b", tag.c_str());
        st = H.step({a.at(10), b.at(15)}, {tok[10], tok[11], tok[15], tok[16]}, 2, lg);
        CHECK(st.ok, "%s: 2-row step: %s", tag.c_str(), st.message.c_str());
        if (st.ok) {
            seam(lg.data(), want.data() + 10 * (size_t) V, 2, "2-row step row a");
            seam(lg.data() + 2 * (size_t) V, want.data() + 15 * (size_t) V, 2, "2-row step row b");
        }
        // a rejects its draft, b accepts it: [11] at 11 (rollback), [17] at 17
        st = H.step({a.at(11), b.at(17)}, {tok[11], tok[17]}, 1, lg);
        CHECK(st.ok, "%s: 2-row step 2: %s", tag.c_str(), st.message.c_str());
        if (st.ok) {
            seam(lg.data(), want.data() + 11 * (size_t) V, 1, "2-row rollback a");
            seam(lg.data() + (size_t) V, want.data() + 17 * (size_t) V, 1, "2-row b");
        }
        st = H.step({a.at(12), a.at(12)}, {tok[12], tok[12]}, 1, lg);
        CHECK(!st.ok, "%s: one conversation twice in a step was accepted", tag.c_str());
    }

    // ---- the MTP draft path: a 1-draft chain, then the 1-draft verify step
    double r_draft = 0;
    {
        Conv c;
        c.id = 7;
        c.arena.alloc(m.layout(), 64);
        sm::ReadCtx none;
        const int P = 24;
        CHECK(m.prefill(c.at(0), std::span<const int32_t>(tok.data(), P), none).ok, "%s: prefill P", tag.c_str());
        sm::spec::ModelDrafter* d = m.drafter();
        CHECK(d && d->kind() == sm::DraftKind::mtp && d->max_drafts() == 3, "%s: the drafter", tag.c_str());
        std::vector<int32_t> dt;
        std::vector<float> q, dl;
        st = m.draft(c.at(P), tok[P], 1, dt, &q, &dl);
        CHECK(st.ok && dt.size() == 1 && dl.size() == (size_t) V, "%s: draft: %s", tag.c_str(), st.message.c_str());
        if (dl.size() == (size_t) V) {
            // entry P - 1 = (token P, h[P - 1]) - the golden's row P - 1
            r_draft = seam(dl.data(), want_mtp.data() + (size_t) (P - 1) * V, 1, "draft-1 vs mtp.logits");
            CHECK(dt[0] == argmax(dl.data(), V) && q[0] > 0 && q[0] <= 1, "%s: draft token / q", tag.c_str());
        }
        // through the ModelDrafter seat
        if (d) {
            std::vector<int32_t> pt(3);
            std::vector<float> pq(3);
            std::vector<int> pn(1);
            sm::spec::DraftReq rq{c.at(P), tok[P], 3};
            sm::spec::DraftOut out{pt, pq, pn, 3, nullptr};
            st = d->propose(std::span<const sm::spec::DraftReq>(&rq, 1), out);
            CHECK(st.ok && pn[0] == 3 && pt[0] == dt[0], "%s: propose: %s n %d", tag.c_str(), st.message.c_str(),
                  pn[0]);
        }
        // the 1-draft verify step: [t_P, draft]; the trunk's row 0 is the golden's P
        std::vector<float> lg;
        const int32_t dtok = dt.empty() ? tok[P + 1] : dt[0];
        st = H.step({c.at(P)}, {tok[P], dtok}, 2, lg);
        CHECK(st.ok, "%s: 1-draft verify: %s", tag.c_str(), st.message.c_str());
        if (st.ok) seam(lg.data(), want.data() + (size_t) P * V, 1, "1-draft verify row 0");
        if (st.ok && dtok == tok[P + 1]) seam(lg.data() + V, want.data() + (size_t) (P + 1) * V, 1, "1-draft verify row 1");
        // the drafter inside the verify's window (before the decode that rolls it back): entry P = (t_P+1, h[P])
        st = m.draft(c.at(P + 1), tok[P + 1], 1, dt, &q, &dl);
        CHECK(st.ok && dl.size() == (size_t) V, "%s: draft inside the window", tag.c_str());
        if (dl.size() == (size_t) V) seam(dl.data(), want_mtp.data() + (size_t) P * V, 1, "draft inside the window");
        // accept or reject as the golden's next token says; the next step and the next draft vs the goldens
        const int64_t next = dtok == tok[P + 1] ? P + 2 : P + 1;
        st = H.step({c.at(next)}, {tok[(size_t) next]}, 1, lg);
        CHECK(st.ok, "%s: after the verify: %s", tag.c_str(), st.message.c_str());
        if (st.ok) seam(lg.data(), want.data() + (size_t) next * V, 1, "after the verify");
        st = m.draft(c.at(next + 1), tok[(size_t) next + 1], 1, dt, &q, &dl);
        CHECK(st.ok && dl.size() == (size_t) V, "%s: draft after the verify", tag.c_str());
        if (dl.size() == (size_t) V) seam(dl.data(), want_mtp.data() + (size_t) next * V, 1, "draft after the verify");
    }

    // ---- the parts' save / restore round trip
    {
        Conv a, b;
        a.id = 8;
        b.id = 8;
        a.arena.alloc(m.layout(), 64);
        sm::ReadCtx none;
        const int P = 17;
        CHECK(m.prefill(a.at(0), std::span<const int32_t>(tok.data(), P), none).ok, "%s: prefill rt", tag.c_str());
        std::vector<float> lg;
        st = H.step({a.at(P)}, {tok[P], tok[P + 1]}, 2, lg);   // a window in flight at the save
        CHECK(st.ok, "%s: rt step", tag.c_str());
        const auto bytes = a.arena.save();
        b.arena.alloc(m.layout(), 64);
        b.arena.load(bytes);
        std::vector<float> la, lb;
        for (int64_t t = P + 1; t < T; ++t) {   // P + 1: a rollback into the saved window first
            st = H.step({a.at(t)}, {tok[(size_t) t]}, 1, la);
            CHECK(st.ok, "%s: rt a %lld: %s", tag.c_str(), (long long) t, st.message.c_str());
            st = H.step({b.at(t)}, {tok[(size_t) t]}, 1, lb);
            CHECK(st.ok, "%s: rt b %lld: %s", tag.c_str(), (long long) t, st.message.c_str());
            CHECK(la == lb, "%s: restored conversation differs at %lld", tag.c_str(), (long long) t);
            if (la != lb) break;
        }
        CHECK(a.arena.save() == b.arena.save(), "%s: the parts differ after the same steps", tag.c_str());
        seam(la.data(), dec_all.data() + (size_t) (T - 1) * V, 1, "restored last vs decode");

        // a short part list is refused
        sm::SeqView sv = a.at(0);
        sv.kv.parts = sv.kv.parts.subspan(1);
        st = H.step({sv}, {tok[0]}, 1, lg);
        CHECK(!st.ok, "%s: a short part list was accepted", tag.c_str());
    }

    const double frac = pool_rows ? (double) pool_in / (double) pool_rows : 0;
    if (pooled) CHECK(frac >= 0.75, "%s: %.3f of the rows at the NC bar", tag.c_str(), frac);
    std::printf("%s: read %.3g (top-1 %.3f) mtp %.3g decode %.3g draft %.3g worst row %.3g, %zu/%zu rows <= %.3g\n",
                tag.c_str(), r_read, t1, r_mtp, r_dec, r_draft, worst, pool_in, pool_rows, bar);
}

// The orig name scheme (the release's names, N0.2's map) gives the blk file's logits bit for bit.
static void name_schemes() {
    const Golden g(fixture("tiny-mx.ncg"));
    const std::vector<int32_t> tok = g.tokens();
    std::vector<float> a, b;
    for (const char* f : {"tiny-mx.blk.gguf", "tiny-mx.orig.gguf"}) {
        sm::ModelConfig cfg;
        cfg.pack = fixture(f);
        NcModel m(cfg);
        const sm::Status st = m.bind({});
        CHECK(st.ok, "%s: bind: %s", f, st.message.c_str());
        if (!st.ok) return;
        PartArena ar;
        ar.alloc(m.layout(), 64);
        sm::SeqView sv;
        sv.conv = 9;
        sv.kv = ar.kv();
        std::vector<float>& out = a.empty() ? a : b;
        CHECK(m.prefill_logits(sv, tok, out).ok, "%s: read", f);
    }
    CHECK(!a.empty() && a == b, "the orig and blk name schemes' logits differ");
}

// The registry entry and the declaration's parts against the Model's layout.
static void registry() {
    register_nemochonk();
    const sm::Family* fam = sm::find_family("nemochonk");
    CHECK(fam && fam->describe && fam->factory, "no nemochonk family registered");
    if (!fam) return;
    sm::ModelConfig cfg;
    cfg.pack = fixture("tiny-mx.blk.gguf");
    const sm::ModelSpec s = fam->describe(cfg);
    CHECK(s.info.family == "nemochonk" && s.info.vocab == 256 && s.info.layers == 7, "spec info");
    CHECK(s.caps.drafts.size() == 1 && s.caps.drafts[0] == sm::DraftKind::mtp, "spec drafts");
    CHECK(s.experts.size() == 4 && s.experts[0].n == 16, "spec experts %zu", s.experts.size());
    auto model = fam->factory(cfg);
    CHECK(model && model->bind({}).ok, "factory model binds");
    auto* nc = dynamic_cast<NcModel*>(model.get());
    CHECK(nc && nc->layout().parts.size() == s.state.size(), "spec parts %zu vs layout", s.state.size());
    if (nc && nc->layout().parts.size() == s.state.size())
        for (size_t i = 0; i < s.state.size(); ++i) {
            const PartDesc& d = nc->layout().parts[i];
            CHECK(d.name == s.state[i].name && d.per_cell == s.state[i].bytes_per_cell &&
                      d.fixed == s.state[i].fixed_bytes,
                  "part %zu %s", i, d.name.c_str());
            CHECK(!(d.per_cell && d.fixed), "part %s both per cell and fixed", d.name.c_str());
        }
    // the int8 store's cells against section 3's arithmetic at the tiny geometry (K/V 64: 2 x 64 + 2 x 1 x 4)
    if (nc) {
        CHECK(nc->layout().kv_row() == 136 && nc->layout().key_row() == 32, "tiny kv %zu key %zu",
              nc->layout().kv_row(), nc->layout().key_row());
    }
    cfg.drafter = false;
    const sm::ModelSpec s2 = fam->describe(cfg);
    bool any_mtp = false;
    for (const auto& p : s2.state) any_mtp |= p.name == "mtp_h" || p.name == "kv.7";
    CHECK(s2.caps.drafts.empty() && !any_mtp, "drafter off: its parts left the declaration");
    cfg.pack = "/nonexistent.gguf";
    const sm::ModelSpec s3 = fam->describe(cfg);
    CHECK(s3.info.family == "nemochonk" && s3.state.empty(), "the empty spec");
    auto bad = fam->factory(cfg);
    const sm::Status st = bad->bind({});
    CHECK(!st.ok && !st.message.empty(), "bind on a missing pack names the error");
}

int main() {
    try {
        for (const char* lay : {"f32", "mx"})
            for (Store st : {Store::f32, Store::i8_kv, Store::i8}) run(lay, st);
        name_schemes();
        registry();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_model_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
