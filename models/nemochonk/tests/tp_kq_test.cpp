// models/nemochonk/tests/tp_kq_test.cpp - PLAN-nc-tp-col-cut: NemoChonk card pairs (tensor parallel) with
// K-quant dense weights.  The fault: nc_model.cpp's cut_cols cuts attn_output.weight (GDP and DSA blocks)
// and ffn_down.weight by COLUMN for a pair member and knew only F32 / F16 / BF16 / Q8_0 / MXFP4 - any
// other type threw at bind - while the planner (nc_place.hpp) picked pairs without looking at the types,
// so unsloth's UD-Q2_K_XL / UD-Q3_K_XL (Q5_K / Q6_K dense weights, on the setup's menu) refused to load
// on any PC where the planner picked a pair.
//
// Arm 1: the stock tiny's geometry with Q6_K on the column-cut tensors whose rows are whole 256-blocks
// (the DSA attn_output, the ffn_down - the GDP attn_output's 128 columns are not whole, and stay BF16).
// A TP2 plan's member ranges (64 / 128 columns) are not whole blocks either, so the planner refuses the
// pair - one line naming the tensor - and bind refuses with the planner's line.  The pack itself loads and
// runs on one card (the Q6_K tensors go through mat()).
//
// Arms 2 and 3: the TP-aligned tiny's Q4_K / Q5_K / Q6_K / IQ4_XS cut tensors (attn_q's and ffn_up's
// rows, attn_output's and ffn_down's columns) - the planner chooses the pair, the cut gathers whole
// blocks, the pair's greedy output is the single card's; the split head's Q6_K rows under the layer split -
// bit-identical to the single card's.
//
// Arm 4 (the booking): every block's tp_split divides by tp, and the column-cut tensors' member gather
// (cut_cols, row_bytes at the member's width) times tp is the tensor's whole bytes exactly - the booking
// counts the cut bytes exactly as cut_* uploads them.
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/ref/fixture.hpp"

#include "gpu_fake.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;
namespace ex = saguaro::exec;
namespace fake = maya::gpu::fake;
namespace loader = nemochonk::loader;
namespace moe = nemochonk::moe;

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

static ex::TopologyFacts mangonel() {
    ex::TopologyFacts t;
    for (int i = 0; i < 4; ++i) {
        ex::DeviceFact d;
        d.id = i;
        d.name = "Tesla T4";
        d.vram_bytes = 15ull << 30;
        d.numa_node = i / 2;
        d.cc_major = 7;
        d.cc_minor = 5;
        t.devices.push_back(d);
    }
    t.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
    return t;
}

static uint64_t used(int dev) {
    size_t f = 0, t = 0;
    fake::mem_get_info(&f, &t, dev);
    return (uint64_t) (t - f);
}

struct Out {
    std::vector<float> read, dec, verify, two, draft;
    std::vector<int32_t> drafted;
};

static sm::Status step(NcModel& m, const std::vector<sm::SeqView>& rows, const std::vector<int32_t>& toks, int width,
                       std::vector<float>& lg) {
    const int V = (int) m.geo().V;
    lg.assign(rows.size() * (size_t) width * V, 0.0f);
    sm::HandleSet hs;
    sm::Step s{std::span<const sm::SeqView>(rows), std::span<const int32_t>(toks), sm::StepShape{(int) rows.size(), width},
               {}, hs};
    sm::StepOut out;
    out.logits.rows = lg.data();
    out.logits.n_rows = (int) rows.size();
    out.logits.width = width;
    out.logits.vocab = V;
    return m.decode(s, out);
}

static sm::SeqView at(const PartArena& a, uint64_t id, int64_t pos) {
    sm::SeqView v;
    v.conv = id;
    v.pos = pos;
    v.kv = a.kv();
    return v;
}

// the plan's headline: "Greedy output of a pair = the single card's".  The TP reduce's member-order sum
// moves the bits at rounding level and the tiny fixtures' MoE / DSA picks are discrete - a near-tie pick
// flips on that noise and the walk amplifies it - so the logits are pinned greedy-identical (every row's
// argmax is the reference's, the drafted tokens equal) and the worst logit drift is reported
// (model_place_fake_test's tp-stages arm's)
static bool greedy_same(const std::vector<float>& a, const std::vector<float>& b, int V, double* worst_abs) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i + (size_t) V <= a.size(); i += (size_t) V) {
        int ia = 0, ib = 0;
        for (int j = 1; j < V; ++j) {
            if (a[i + (size_t) j] > a[i + (size_t) ia]) ia = j;
            if (b[i + (size_t) j] > b[i + (size_t) ib]) ib = j;
        }
        if (ia != ib) return false;
    }
    for (size_t i = 0; i < a.size(); ++i)
        *worst_abs = std::max(*worst_abs, std::fabs((double) a[i] - (double) b[i]));
    return true;
}
static bool greedy(const Out& a, const Out& b, int V, double* worst_abs) {
    return greedy_same(a.read, b.read, V, worst_abs) && greedy_same(a.dec, b.dec, V, worst_abs) &&
           greedy_same(a.verify, b.verify, V, worst_abs) && greedy_same(a.two, b.two, V, worst_abs) &&
           greedy_same(a.draft, b.draft, V, worst_abs) && a.drafted == b.drafted;
}
static bool same(const Out& a, const Out& b) {
    return a.read == b.read && a.dec == b.dec && a.verify == b.verify && a.two == b.two && a.draft == b.draft &&
           a.drafted == b.drafted;
}

// the conversation script every placement runs (model_place_fake_test's)
static Out script(NcModel& m, const std::vector<int32_t>& tok, const char* tag) {
    Out o;
    const int T = (int) tok.size(), P = T / 2, V = (int) m.geo().V;
    PartArena a, b;
    a.alloc(m.layout(), 64, m.part_devs());
    b.alloc(m.layout(), 64, m.part_devs());
    sm::Status st = m.prefill_logits(at(a, 1, 0), std::span<const int32_t>(tok.data(), (size_t) P), o.read);
    CHECK(st.ok, "%s: read: %s", tag, st.message.c_str());
    std::vector<float> lg;
    for (int t = P; t < T - 4 && st.ok; ++t) {
        st = step(m, {at(a, 1, t)}, {tok[(size_t) t]}, 1, lg);
        CHECK(st.ok, "%s: decode %d: %s", tag, t, st.message.c_str());
        o.dec.insert(o.dec.end(), lg.begin(), lg.end());
    }
    const int64_t p = T - 4;
    st = step(m, {at(a, 1, p)}, {tok[(size_t) p], 7}, 2, lg);
    CHECK(st.ok, "%s: verify: %s", tag, st.message.c_str());
    o.verify = lg;
    st = step(m, {at(a, 1, p + 1)}, {tok[(size_t) p + 1]}, 1, lg);
    CHECK(st.ok, "%s: after the rollback: %s", tag, st.message.c_str());
    o.verify.insert(o.verify.end(), lg.begin(), lg.end());
    std::vector<float> rb;
    st = m.prefill_logits(at(b, 2, 0), std::span<const int32_t>(tok.data(), 5), rb);
    CHECK(st.ok, "%s: second read", tag);
    st = step(m, {at(a, 1, p + 2), at(b, 2, 5)}, {tok[(size_t) p + 2], tok[5]}, 1, lg);
    CHECK(st.ok, "%s: two rows: %s", tag, st.message.c_str());
    o.two = lg;
    if (m.drafter()) {
        std::vector<float> q;
        st = m.draft(at(a, 1, p + 3), tok[(size_t) p + 3], 2, o.drafted, &q, &o.draft);
        CHECK(st.ok && o.draft.size() == 2 * (size_t) V, "%s: draft: %s", tag, st.message.c_str());
    }
    return o;
}

int main() {
    try {
        fake::Config fc;
        fc.device_count = 4;
        fc.vram_bytes = 1ull << 30;
        fc.numa_nodes = 2;
        fake::configure(fc);
        const nemochonk::ref::Golden g(nemochonk::ref::fixture("tiny-mx.ncg"));
        const std::vector<int32_t> tok = g.tokens();

        // ---- the stock tiny's geometry with Q6_K on the column-cut tensors whose rows are whole
        // 256-blocks (the DSA attn_output, the ffn_down - the GDP attn_output's 128 columns are not whole,
        // and stay BF16).  A TP2 plan's member ranges (64 / 128 columns) are not whole blocks, so the
        // planner refuses the pair - one line naming the tensor - and bind refuses with the planner's
        // line (never a load that refuses because of our own plan: the cut's own guard stays as the last
        // one).  The pack itself loads and runs on one card.
        {
            sm::ModelConfig cfg;
            cfg.pack = nemochonk::ref::fixture("tiny-mx-kq.blk.gguf");
            const loader::Loaded L = loader::load(cfg.pack, "", "", "");
            const NcCosts costs = price(L);
            int n_q6 = 0;
            for (const auto& [name, ti] : L.tensors)
                if (ti->type == moe::kTypeQ6_K) ++n_q6;
            CHECK(n_q6 == 5, "the fixture's Q6_K tensors: %d of %zu (the DSA attn_output, the ffn_down)", n_q6,
                  L.tensors.size());
            // the planner: a TP2 row over the P2P pair is refused, naming the tensor it cannot cut
            NcPlacement p;
            const std::string why = place(costs, row_plan(NcLayout::tp, {0, 1}), mangonel(), NcPlaceOpts{}, &p);
            CHECK(!why.empty() && why.find("ffn_down") != std::string::npos && why.find("TP2") != std::string::npos,
                  "the planner refuses the pair, naming the tensor: %s", why.c_str());
            // tp-stages over the two pairs refuses the same way
            const std::string why2 =
                place(costs, row_plan(NcLayout::tp_stages, {0, 1, 2, 3}), mangonel(), NcPlaceOpts{}, &p);
            CHECK(!why2.empty() && why2.find("ffn_down") != std::string::npos,
                  "tp-stages refuses the same way: %s", why2.c_str());
            // bind with the layout in the config refuses with the planner's line
            sm::ModelConfig cfg2 = cfg;
            cfg2.devices = {0, 1};
            cfg2.topology = mangonel();
            cfg2.layout = "tp";
            NcModel m(cfg2);
            const sm::Status st = m.bind({});
            CHECK(!st.ok && st.message.find("ffn_down") != std::string::npos &&
                      st.message.find("does not cut whole over TP2") != std::string::npos,
                  "bind refuses with the planner's line: %s", st.message.c_str());
            // the pack itself loads on one card and runs (the Q6_K tensors go through mat())
            NcModel m1(cfg);
            CHECK(m1.bind({}).ok, "the K-quant pack loads on one card");
            const Out o = script(m1, tok, "kq single");
            CHECK(!o.read.empty() && !o.dec.empty() && !o.draft.empty(), "the K-quant pack runs on one card");
        }

        // ---- the TP-aligned tiny (geometry.tiny_tp) with the cut tensors across the K-quant types: every
        // member column range a whole 256, so the planner chooses the pair, the cut gathers whole blocks,
        // and the pair's greedy output is the single card's
        {
            sm::ModelConfig cfg;
            cfg.pack = nemochonk::ref::fixture("tiny-tp-kq.blk.gguf");
            const loader::Loaded L = loader::load(cfg.pack, "", "", "");
            const NcCosts costs = price(L);
            int n_kq = 0;
            for (const auto& [name, ti] : L.tensors)
                if (ti->type == moe::kTypeQ4_K || ti->type == moe::kTypeQ5_K || ti->type == moe::kTypeQ6_K ||
                    ti->type == moe::kTypeIQ4_XS)
                    ++n_kq;
            CHECK(n_kq == 26, "the aligned fixture's K-quant tensors: %d (attn_q Q4_K, attn_output / "
                              "ffn_down / output.weight Q6_K, attn_gate IQ4_XS, ffn_up Q5_K)", n_kq);
            // the single-card reference
            NcModel m1(cfg);
            CHECK(m1.bind({}).ok, "aligned kq: single bind");
            const Out ref = script(m1, tok, "aligned single");
            CHECK(!ref.read.empty() && !ref.dec.empty() && !ref.draft.empty(), "the aligned pack runs on one card");
            // the pair: the planner chooses it (every member range whole), bind cuts, the run is greedy-identical
            NcPlacement p;
            const std::string why = place(costs, row_plan(NcLayout::tp, {0, 1}), mangonel(), NcPlaceOpts{}, &p);
            CHECK(why.empty() && p.n() == 1 && p.stages[0].n_members() == 2,
                  "the planner chooses the pair on the aligned pack: %s", why.c_str());
            NcModel m2(cfg, NcOptions{}, &p);
            const sm::Status st = m2.bind({});
            CHECK(st.ok, "aligned kq: the pair binds: %s", st.message.c_str());
            const std::vector<uint64_t> sw = m2.stage_weight_bytes();
            uint64_t sum = 0;
            for (size_t rt = 0; rt < sw.size(); ++rt) {
                CHECK(sw[rt] > 0, "the pair: member %zu holds weights", rt);
                sum += sw[rt];
            }
            CHECK(sum == m2.weight_device_bytes(), "the pair: the members' weights add up");
            const Out o2 = script(m2, tok, "aligned tp2");
            double worst = 0;
            const bool g = greedy(o2, ref, (int) m2.geo().V, &worst);
            std::fprintf(stderr, "  aligned tp2: greedy-identical %s, worst logit drift %.3g\n", g ? "yes" : "NO",
                         worst);
            CHECK(g, "aligned tp2: greedy-identical to the single card's (drafted tokens included)");
        }

        // ---- the split head's rows in Q6_K (the aligned pack's output.weight, its 256 columns a whole
        // 256-block): under the layer split the head parts' rows gather whole by row_bytes (head_split_on's
        // rows_cut_ok answer) and the run is bit-identical to the single card's - the layer split moves
        // bytes, it computes nothing differently
        {
            sm::ModelConfig cfg;
            cfg.pack = nemochonk::ref::fixture("tiny-tp-kq.blk.gguf");
            const loader::Loaded L = loader::load(cfg.pack, "", "", "");
            const NcCosts costs = price(L);
            NcPlacement p;
            CHECK(place(costs, row_plan(NcLayout::layer_split, {0, 1}), mangonel(), NcPlaceOpts{}, &p).empty() &&
                      p.n() == 2,
                  "the layer split over the pair");
            NcModel m(cfg, NcOptions{}, &p);
            const sm::Status st = m.bind({});
            CHECK(st.ok, "the split Q6_K head binds: %s", st.message.c_str());
            CHECK(m.costs().head_split, "the Q6_K head splits (the CPU build's mat_supported says yes)");
            const std::vector<uint64_t> sw = m.stage_weight_bytes();
            CHECK(sw[0] > 0 && sw[1] > 0 && used(0) >= sw[0] + m.stage_scratch_bytes(0) &&
                      used(1) >= sw[1] + m.stage_scratch_bytes(1),
                  "both cards hold their stage's weights + scratch");
            NcModel m1(cfg);
            CHECK(m1.bind({}).ok, "the split head's reference: single bind");
            const Out ref = script(m1, tok, "aligned single (head)");
            const Out o = script(m, tok, "layer split, Q6_K head");
            CHECK(same(o, ref), "the layer split: the single-card logits bit for bit");
        }

        // ---- PLAN-nc-tp-col-cut item 5: the booking counts the cut bytes exactly as cut_* uploads them,
        // for these types.  Every block's tp_split divides by tp (stage_need's member share - its ceil -
        // is exact), and the column-cut tensors' member gather (cut_cols: row_bytes at the member's
        // width, whole rows) times tp is the tensor's whole bytes exactly - the share price()'s tp_split
        // counts and the cut uploads.  The split head's rows: head_w is row_bytes * rows, so head_on's
        // per-stage part is exact for the Q6_K head too.
        {
            sm::ModelConfig cfg;
            cfg.pack = nemochonk::ref::fixture("tiny-tp-kq.blk.gguf");
            const loader::Loaded L = loader::load(cfg.pack, "", "", "");
            const NcCosts costs = price(L);
            const int64_t tp = 2;
            int n_col = 0, n_split = 0;
            for (const auto& [name, ti] : L.tensors) {
                if (name.rfind("blk.", 0) != 0) continue;
                const size_t dot = name.find('.', 4);
                const int bi = std::stoi(name.substr(4, dot - 4));
                if (bi >= (int) L.geo.blocks.size() || L.geo.blocks[(size_t) bi].mtp) continue;
                const loader::Block& b = L.geo.blocks[(size_t) bi];
                if (!tp_split_tensor(b.mixer, name, *ti, L.geo.gdp_qk_heads)) continue;
                ++n_split;
                const uint64_t whole = tensor_bytes(*ti);
                CHECK(whole % (uint64_t) tp == 0, "%s: the whole %llu B divides by tp", name.c_str(),
                      (unsigned long long) whole);
                if (!name.ends_with("attn_output.weight") && !name.ends_with("ffn_down.weight")) continue;
                ++n_col;
                const int64_t in = (int64_t) ti->shape.at(0);
                const int64_t out = (int64_t) (ti->elements() / (uint64_t) in);
                CHECK(moe::col_cut_ok(ti->type, in, 0, in / tp), "%s: the member's range is cuttable", name.c_str());
                const uint64_t member = (uint64_t) moe::row_bytes(ti->type, (size_t) (in / tp)) * (uint64_t) out;
                CHECK(member * (uint64_t) tp == whole,
                      "%s: the member's gather %llu B x tp == the whole %llu B", name.c_str(),
                      (unsigned long long) member, (unsigned long long) whole);
            }
            CHECK(n_split > 0 && n_col > 0, "the pack's split tensors: %d, the column-cut ones %d", n_split, n_col);
            for (const NcBlockCost& b : costs.blocks)
                if (!b.mtp)
                    CHECK(b.tp_split % (uint64_t) tp == 0, "block %d: tp_split %llu divides by tp", b.block,
                          (unsigned long long) b.tp_split);
            CHECK(costs.head_type == moe::kTypeQ6_K && costs.head_rows > 0 &&
                      costs.head_w % (uint64_t) costs.head_rows == 0,
                  "the Q6_K head's rows are whole at row_bytes (head_on's part is exact)");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        ++g_fail;
    }
    std::printf("nemochonk_tp_kq_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}