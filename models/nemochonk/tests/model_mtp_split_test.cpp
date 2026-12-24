// models/nemochonk/tests/model_mtp_split_test.cpp - nc-mtp-second-file: the release's two-file layout on the
// tiny goldens. The main pack without the MTP block plus the MTP block's own GGUF (either name map) binds to
// the one-file pack's weights: the same every-position logits, the same MTP entries, the same greedy stream and
// the same drafts, bit for bit. Plus the drafter-off arm, the pack-carries-the-MTP arm (mtp_pack ignored), the
// declaration against the one-file pack's, and the refusals (a missing second file, a file that is not the MTP
// block's alone).
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/ref/fixture.hpp"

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

static int argmax(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i)
        if (x[i] > x[b]) b = i;
    return b;
}

// one conversation on one pack pair: the read with every position's logits (+ the MTP entries when the
// drafter is on), a greedy stream of 8 tokens past the prompt, then a depth-3 draft chain
struct Run {
    bool bound = false;
    bool drafter = false, has_mtp = false;
    std::vector<float> logits, mtp_logits;
    std::vector<int32_t> stream;
    std::vector<int32_t> draft_tokens;
    std::vector<float> draft_q, draft_logits;
};

static Run run_pack(const std::vector<int32_t>& tok, const std::string& pack, const std::string& mtp,
                    bool with_drafter, const char* tag) {
    Run r;
    const int T = (int) tok.size();
    sm::ModelConfig cfg;
    cfg.pack = pack;
    cfg.mtp_pack = mtp;
    cfg.drafter = with_drafter;
    NcModel m(cfg);
    sm::Status st = m.bind({});
    CHECK(st.ok, "%s: bind: %s", tag, st.message.c_str());
    if (!st.ok) return r;
    r.bound = true;
    r.drafter = m.drafter() != nullptr;
    r.has_mtp = m.geo().has_mtp;
    CHECK(r.has_mtp, "%s: the geometry carries no MTP block", tag);
    CHECK(r.drafter == with_drafter, "%s: drafter %d (asked %d)", tag, (int) r.drafter, (int) with_drafter);
    const int V = (int) m.geo().V;
    PartArena arena;
    arena.alloc(m.layout(), 64);
    sm::SeqView sv;
    sv.conv = 1;
    sv.kv = arena.kv();
    std::vector<float> lg, ml;
    st = m.prefill_logits(sv, tok, lg, with_drafter ? &ml : nullptr);
    CHECK(st.ok, "%s: prefill_logits: %s", tag, st.message.c_str());
    if (!st.ok) return r;
    CHECK(lg.size() == (size_t) T * V, "%s: %zu logits", tag, lg.size());
    CHECK(ml.size() == (size_t) (with_drafter ? T - 1 : 0) * V, "%s: %zu MTP logits", tag, ml.size());
    r.logits = std::move(lg);
    r.mtp_logits = std::move(ml);

    const int N = 8;
    int64_t pos = T;
    int32_t next = argmax(r.logits.data() + (size_t) (T - 1) * V, V);
    dev::Buf wb((size_t) V * 4);
    std::vector<float> wh((size_t) V);
    sm::HandleSet hs;
    for (int i = 0; i < N; ++i) {
        r.stream.push_back(next);
        sv.pos = pos;
        std::vector<sm::SeqView> rows{sv};
        std::vector<int32_t> toks{next};
        sm::Step s{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks), sm::StepShape{1, 1},
                   sm::ScratchView{}, hs};
        sm::StepOut out;
        out.logits.rows = wb.as<float>();
        out.logits.n_rows = 1;
        out.logits.width = 1;
        out.logits.vocab = V;
        out.logits.where = dev::on_device() ? saguaro::sample::Where::kDevice : saguaro::sample::Where::kHost;
        st = m.decode(s, out);
        CHECK(st.ok, "%s: decode %d: %s", tag, i, st.message.c_str());
        if (!st.ok) return r;
        dev::sync();
        dev::d2h(wh.data(), wb.get(), (size_t) V * 4);
        next = argmax(wh.data(), V);
        ++pos;
    }
    if (with_drafter) {
        sv.pos = pos;   // the draft reads the conversation at its depth, from the last sampled token
        std::vector<int32_t> dt;
        std::vector<float> q, dl;
        st = m.draft(sv, next, 3, dt, &q, &dl);
        CHECK(st.ok && dt.size() == 3 && q.size() == 3 && dl.size() == (size_t) 3 * V,
              "%s: draft: %s (%zu / %zu / %zu)", tag, st.message.c_str(), dt.size(), q.size(), dl.size());
        r.draft_tokens = std::move(dt);
        r.draft_q = std::move(q);
        r.draft_logits = std::move(dl);
    }
    return r;
}

static void same(const Run& a, const Run& b, const char* what) {
    CHECK(a.logits == b.logits, "two-file %s: the logits differ", what);
    CHECK(a.mtp_logits == b.mtp_logits, "two-file %s: the MTP entries differ", what);
    CHECK(a.stream == b.stream, "two-file %s: the greedy stream differs", what);
    CHECK(a.draft_tokens == b.draft_tokens, "two-file %s: the draft tokens differ", what);
    CHECK(a.draft_q == b.draft_q, "two-file %s: the draft q differ", what);
    CHECK(a.draft_logits == b.draft_logits, "two-file %s: the draft logits differ", what);
}

int main() {
    try {
        const Golden g(fixture("tiny-mx.ncg"));
        const std::vector<int32_t> tok = g.tokens();

        const Run one = run_pack(tok, fixture("tiny-mx.blk.gguf"), "", true, "one-file");
        if (!one.bound) {
            std::fprintf(stderr, "nemochonk_model_mtp_split_test: %d checks, %d failed\n", g_checks, g_fail);
            return 1;
        }
        // the two-file layout, both name schemes: the one-file pack's stream and drafts, bit for bit
        same(run_pack(tok, fixture("tiny-mx.trunk.gguf"), fixture("tiny-mx.mtp.blk.gguf"), true, "two-file/blk"),
             one, "blk");
        same(run_pack(tok, fixture("tiny-mx.trunk.gguf"), fixture("tiny-mx.mtp.orig.gguf"), true, "two-file/orig"),
             one, "orig");
        // the release's self-contained nextn file (blk names + copies of token_embd / output): the same
        same(run_pack(tok, fixture("tiny-mx.trunk.gguf"), fixture("tiny-mx.mtp.nextn.gguf"), true, "two-file/nextn"),
             one, "nextn");
        // a pack that carries the MTP block keeps it: mtp_pack is ignored
        same(run_pack(tok, fixture("tiny-mx.blk.gguf"), fixture("tiny-mx.mtp.blk.gguf"), true, "pack-wins"), one,
             "pack-wins");

        // the drafter off: no MTP anywhere, the trunk's stream unchanged from the one-file pack's
        const Run one_off = run_pack(tok, fixture("tiny-mx.blk.gguf"), "", false, "one-file/off");
        const Run two_off = run_pack(tok, fixture("tiny-mx.trunk.gguf"), fixture("tiny-mx.mtp.blk.gguf"), false,
                                     "two-file/off");
        CHECK(one_off.bound && two_off.bound, "drafter off: bind");
        CHECK(!one_off.drafter && !two_off.drafter, "drafter off: no drafter");
        CHECK(one_off.logits == two_off.logits, "drafter off: the logits differ");
        CHECK(one_off.stream == two_off.stream, "drafter off: the stream differs");
        CHECK(two_off.mtp_logits.empty(), "drafter off: MTP entries");

        // the declaration: the two files declare like the one file
        sm::ModelConfig c1, c2;
        c1.pack = fixture("tiny-mx.blk.gguf");
        c2.pack = fixture("tiny-mx.trunk.gguf");
        c2.mtp_pack = fixture("tiny-mx.mtp.blk.gguf");
        const sm::ModelSpec s1 = describe_config(c1);
        const sm::ModelSpec s2 = describe_config(c2);
        CHECK(s1.info.family == "nemochonk" && s2.info.family == "nemochonk", "spec family");
        CHECK(s1.info.vocab == s2.info.vocab && s1.info.layers == s2.info.layers, "spec info");
        CHECK(s1.caps.drafts.size() == 1 && s1.caps.drafts[0] == sm::DraftKind::mtp && s2.caps.drafts == s1.caps.drafts,
              "spec drafts");
        CHECK(s1.must.size() == s2.must.size(), "spec must %zu vs %zu", s1.must.size(), s2.must.size());
        for (size_t i = 0; i < std::min(s1.must.size(), s2.must.size()); ++i)
            CHECK(s1.must[i].name == s2.must[i].name && s1.must[i].bytes == s2.must[i].bytes &&
                      s1.must[i].quant == s2.must[i].quant,
                  "spec must %zu", i);
        CHECK(s1.experts.size() == s2.experts.size(), "spec experts");
        CHECK(s1.state.size() == s2.state.size(), "spec state %zu vs %zu", s1.state.size(), s2.state.size());
        for (size_t i = 0; i < std::min(s1.state.size(), s2.state.size()); ++i)
            CHECK(s1.state[i].name == s2.state[i].name && s1.state[i].bytes_per_cell == s2.state[i].bytes_per_cell &&
                      s1.state[i].fixed_bytes == s2.state[i].fixed_bytes,
                  "spec state %zu", i);
        bool any_mtp = false;
        for (const auto& p : s2.state) any_mtp |= p.name == "mtp_h";
        CHECK(any_mtp, "spec state: no mtp_h");

        // the refusals
        sm::ModelConfig bad;
        bad.pack = fixture("tiny-mx.trunk.gguf");
        NcModel m1(bad);   // no mtp_pack: the trunk alone binds with the drafter off
        CHECK(m1.bind({}).ok, "the trunk alone binds");
        bad.mtp_pack = fixture("no-such-mtp.gguf");
        NcModel m2(bad);
        sm::Status st = m2.bind({});
        CHECK(!st.ok && st.message.find("no-such-mtp") != std::string::npos, "a missing MTP file: %s",
              st.message.c_str());
        bad.mtp_pack = fixture("tiny-mx.blk.gguf");   // the full pack is not the MTP block's alone
        NcModel m3(bad);
        st = m3.bind({});
        CHECK(!st.ok && st.message.find("tiny-mx.blk.gguf") != std::string::npos, "the full pack as MTP file: %s",
              st.message.c_str());   // (its shared tensors pass as the nextn file's copies; its trunk blocks do not)
        bad.mtp_pack = fixture("tiny-mx.trunk.gguf");   // the trunk is not the MTP block's alone (its globals first)
        NcModel m4(bad);
        st = m4.bind({});
        CHECK(!st.ok && !st.message.empty(), "the trunk as MTP file: %s", st.message.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_model_mtp_split_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
