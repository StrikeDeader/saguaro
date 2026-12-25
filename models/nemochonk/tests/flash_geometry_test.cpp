// models/nemochonk/tests/flash_geometry_test.cpp - nc-flash-geometry step 2: the family's Model-side code over
// the tiny Flash fixture (the 52-block block map at the tiny dimensions, tools/nemochonk/geometry.py's
// FLASH_PARAMS) - every place that used to be written against Nano's shape now reads the config: the block
// count and the roles, the head counts and the GDP / indexer shapes, the per-block expert types, the state
// layout's part counts, the placement's cut over 52 trunk blocks, and the dense FFN's clamp.
//
//   - the geometry off the file: 53 blocks / 52 trunk, the MTP block last, 3F's role map (40 GDP + 12 DSA
//     mixers, 36 MoE + 4 dense + 12 FFN-less), Flash's two config values Nano's files do not carry
//     (ssm.decay_min -20, the logit-space router bias)
//   - the loader's bridge over the file (layer_shapes.hpp): the GDP shapes, the decay floor, the DSA and MQA
//     configs - the reads the kernels take their shapes from
//   - describe_loaded(): the state parts' counts at Flash's block map (13 attention slots incl. the MTP head,
//     40 GDP), and the routed experts one group per MoE block sized with that block's own types (the mixed
//     file's 5280 B an expert against the uniform file's 6528; the tiny fixture's unchanged)
//   - the placement: price() over the file's own tensors, the cut over 52 trunk blocks on four cards, the
//     booking's sums (every trunk block placed once, stage_need's dense + experts covering the trunk's bytes)
//   - bind() over the 53 blocks: the walk, the state layout and the scratch all follow the file
//
// No llama.cpp goldens for this geometry exist (the pin carries none); the checks are the file's own geometry,
// the describe() figures and the model binding - not a seam. CPU only.
#include "nemochonk/loader/layer_shapes.hpp"
#include "nemochonk/model/nc_model.hpp"
#include "nemochonk/model/nc_spec.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace nemochonk::model;
namespace ref = nemochonk::ref;
namespace loader = nemochonk::loader;
namespace kernels = nemochonk::kernels;
namespace sm = saguaro::model;
namespace ex = saguaro::exec;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

// 3F's map (ref/PLAN-nemochonk.md, test_fixtures.py's Flash class): the DSA blocks (every one also MoE),
// the dense FFN blocks, the 12 FFN-less GDP blocks; the other 24 GDP blocks carry MoE, blk.52 is the MTP
static const int kDsa[] = {3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48};
static const int kDense[] = {0, 1, 50, 51};
static const int kNone[] = {2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47};

static bool in_list(const int* l, size_t n, int v) {
    for (size_t i = 0; i < n; ++i)
        if (l[i] == v) return true;
    return false;
}

// ---- the geometry off the file ---------------------------------------------------------------------------
static void geometry_off_the_file() {
    const loader::Loaded L = loader::load(ref::fixture("flash-mx.blk.gguf"), "", "", "");
    const loader::Geometry& g = L.geo;
    CHECK(g.blocks.size() == 53, "flash: %zu blocks, expected 53", g.blocks.size());
    CHECK(g.n_trunk() == 52, "flash: %d trunk blocks, expected 52", g.n_trunk());
    CHECK(g.has_mtp && g.blocks.back().mtp && g.blocks.back().index == 52, "flash: blk.52 is the MTP block");
    CHECK(g.blocks.back().mixer == 'd' && g.blocks.back().ffn == 'm', "flash: the MTP block is DSA + MoE");
    // the trunk's own counts (Geometry::count_mixer / count_ffn skip the MTP block): 12 DSA + 40 GDP
    // mixers, 36 MoE + 4 dense FFNs; the MTP block adds one DSA and one MoE to the layout's slots
    CHECK(g.n_dsa() == 12, "flash: %d trunk DSA blocks, expected 12", g.n_dsa());
    CHECK(g.n_moe() == 36, "flash: %d trunk MoE blocks, expected 36", g.n_moe());
    CHECK(g.n_dense() == 4, "flash: %d dense FFN blocks, expected 4", g.n_dense());
    CHECK(g.n_gdp() == 40, "flash: %d GDP blocks, expected 40", g.n_gdp());
    int gdp_ffnless = 0;
    for (const loader::Block& b : g.blocks) {
        if (b.mtp) continue;
        const char want_mixer = in_list(kDsa, sizeof(kDsa) / sizeof(kDsa[0]), b.index) ? 'd' : 'g';
        CHECK(b.mixer == want_mixer, "flash blk.%d: mixer %c, expected %c", b.index, b.mixer, want_mixer);
        if (b.mixer != 'g') continue;
        const char want_ffn = in_list(kDense, sizeof(kDense) / sizeof(kDense[0]), b.index)
                                  ? 'd'
                                  : (in_list(kNone, sizeof(kNone) / sizeof(kNone[0]), b.index) ? 'n' : 'm');
        CHECK(b.ffn == want_ffn, "flash blk.%d: ffn %c, expected %c", b.index, b.ffn, want_ffn);
        if (b.ffn == 'n') ++gdp_ffnless;
    }
    CHECK(gdp_ffnless == 12, "flash: %d FFN-less GDP blocks, expected 12", gdp_ffnless);
    // the block map is the file's, not a constant: this fixture's 40 / 12 split is not the tiny model's
    const loader::Geometry nt = loader::load(ref::fixture("tiny-mx.blk.gguf"), "", "", "").geo;
    CHECK(nt.n_gdp() == 5 && nt.n_dsa() == 2, "tiny: %d GDP / %d trunk DSA blocks", nt.n_gdp(), nt.n_dsa());

    // Flash's two config values Nano's files do not carry
    CHECK(g.has_decay_min && g.decay_min == -20.0, "flash: ssm.decay_min %g (present %d)", g.decay_min,
          (int) g.has_decay_min);
    CHECK(g.router_bias_space == "logit", "flash: the router bias space is '%s'", g.router_bias_space.c_str());
    CHECK(!nt.has_decay_min && nt.router_bias_space == "score", "tiny: no decay floor, the score-space bias");

    // the head counts and the shapes read off the config, not Nano's
    CHECK(g.n_heads == 4 && g.head_dim == 64 && g.dim == 128, "flash fixture: %ld heads x %ld dim, E %ld",
          (long) g.n_heads, (long) g.head_dim, (long) g.dim);
    CHECK(g.idx_heads == 4 && g.idx_dim == 32 && g.idx_topk == 8, "flash fixture: indexer %ld x %ld top %ld",
          (long) g.idx_heads, (long) g.idx_dim, (long) g.idx_topk);
    CHECK(g.gdp_qk_heads == 2 && g.gdp_qk_dim == 128 && g.gdp_v_dim == 64 && g.conv_kernel == 4,
          "flash fixture: GDP %ld x %ld / v %ld conv %ld", (long) g.gdp_qk_heads, (long) g.gdp_qk_dim,
          (long) g.gdp_v_dim, (long) g.conv_kernel);
    CHECK(g.gdp_channels() == 1408, "flash fixture: %ld conv channels", (long) g.gdp_channels());
    CHECK(g.n_experts == 16 && g.topk == 4 && g.latent == 64 && g.expert_hidden == 96,
          "flash fixture: %ld experts top %ld latent %ld hidden %ld", (long) g.n_experts, (long) g.topk,
          (long) g.latent, (long) g.expert_hidden);
    std::printf("  geometry: 53 blocks (52 trunk), 40 GDP / 13 DSA, 37 MoE / 4 dense / 12 FFN-less, "
                "decay floor %g, bias %s\n",
                g.decay_min, g.router_bias_space.c_str());
}

// ---- the loader's bridge over the file (the reads the kernels take their shapes from) ---------------------
static void bridge_over_the_file() {
    const loader::Loaded L = loader::load(ref::fixture("flash-mx.blk.gguf"), "", "", "");
    const loader::Geometry& g = L.geo;
    const kernels::GdpShapes sh = loader::gdp_shapes(g);
    CHECK(sh.d == 128 && sh.h == 2 && sh.v == 64 && sh.r == 3 && sh.conv == 4,
          "flash bridge: GDP %ld %ld %ld %ld %ld", (long) sh.d, (long) sh.h, (long) sh.v, (long) sh.r,
          (long) sh.conv);
    CHECK(kernels::gdp_channels(sh) == g.gdp_channels(), "flash bridge: the channels mirror the loader's");
    const std::pair<double, bool> df = loader::decay_floor(g);
    CHECK(df.second && df.first == -20.0, "flash bridge: the decay floor %g (present %d)", df.first, (int) df.second);
    const nemochonk::dsa::Config dc = loader::dsa_config(g);
    CHECK(dc.heads == 4 && dc.dim == 32 && dc.topk == 8, "flash bridge: indexer %d x %d top %d", dc.heads, dc.dim,
          dc.topk);
    CHECK(std::fabs(dc.scale() - 1.0f / std::sqrt((float) (4 * 32))) < 1e-9f,
          "flash bridge: the indexer scale %.9g", (double) dc.scale());
    const nemochonk::mqa::Config mc = loader::mqa_config(g);
    CHECK(mc.heads == 4 && mc.dim == 64 && mc.topk == 8, "flash bridge: MQA %d x %d top %d", mc.heads, mc.dim,
          mc.topk);
    CHECK(std::fabs(mc.scale - nemochonk::mqa::mqa_scale(64)) < 1e-9f, "flash bridge: the MQA scale %.9g",
          (double) mc.scale);
    // the same bridge at the other geometry reads that file's own numbers
    const loader::Geometry nt = loader::load(ref::fixture("tiny-mx.blk.gguf"), "", "", "").geo;
    const std::pair<double, bool> dft = loader::decay_floor(nt);
    CHECK(!dft.second, "tiny bridge: no decay floor");
    CHECK(kernels::gdp_channels(loader::gdp_shapes(nt)) == nt.gdp_channels(), "tiny bridge: the channels mirror");
    std::printf("  bridge: GDP %ld heads / %ld channels, decay floor %g, indexer %d x %d, MQA %d x %d\n",
                (long) sh.h, (long) kernels::gdp_channels(sh), df.first, dc.heads, dc.dim, mc.heads, mc.dim);
}

// ---- describe_loaded(): the parts and the per-block expert booking -------------------------------------------------------------
static void describe_flash() {
    sm::ModelConfig cfg;
    cfg.pack = ref::fixture("flash-mx.blk.gguf");
    const sm::ModelSpec s = describe(cfg);
    CHECK(s.info.layers == 52, "flash describe: %d trunk layers", s.info.layers);
    int attn_parts = 0, gdp_parts = 0;
    for (const sm::StatePart& p : s.state) {
        if (p.name.rfind("kv.", 0) == 0) ++attn_parts;
        if (p.name.rfind("gdp.", 0) == 0) ++gdp_parts;
    }
    // 13 attention blocks (the 12 trunk DSA + the MTP head) and 40 GDP blocks, one part each at tp 1
    CHECK(attn_parts == 13, "flash describe: %d kv parts, expected 13 (12 DSA + the MTP head)", attn_parts);
    CHECK(gdp_parts == 40, "flash describe: %d gdp parts, expected 40", gdp_parts);
    CHECK(s.experts.size() == 37, "flash describe: %zu expert groups, expected 37", s.experts.size());
    uint64_t sum = 0;
    for (const sm::ExpertGroup& e : s.experts) {
        CHECK(e.bytes_per_expert == 6528, "flash describe: blk %d's expert is %llu B, expected 6528 (MXFP4)",
              e.layers.begin, (unsigned long long) e.bytes_per_expert);
        CHECK(e.quant == "MXFP4", "flash describe: blk %d's expert quant is '%s'", e.layers.begin,
              e.quant.c_str());
        CHECK(e.staging_bytes == 6528ull * 4ull, "flash describe: blk %d's staging is %llu B", e.layers.begin,
              (unsigned long long) e.staging_bytes);
        sum += e.bytes_per_expert * (uint64_t) e.n;
    }
    CHECK(sum == 37ull * 16ull * 6528ull, "flash describe: the experts total %llu B", (unsigned long long) sum);

    // the mixed file: each MoE block's own up / down types size its expert (F2's map) - the booking reads the
    // file's per-block types, not one file-level quant for all of them
    sm::ModelConfig mixed;
    mixed.pack = ref::fixture("flash-q2k.blk.gguf");
    const sm::ModelSpec ms = describe(mixed);
    CHECK(ms.experts.size() == 37, "flash q2k describe: %zu expert groups", ms.experts.size());
    for (const sm::ExpertGroup& e : ms.experts) {
        // MXFP4 up (64 x 96: 3264 B) + Q2_K down (2016 B) = 5280 B an expert
        CHECK(e.bytes_per_expert == 5280, "flash q2k: blk %d's expert is %llu B, expected 5280 (MXFP4 + Q2_K)",
              e.layers.begin, (unsigned long long) e.bytes_per_expert);
        CHECK(e.quant == "MXFP4/Q2_K", "flash q2k: blk %d's expert quant is '%s'", e.layers.begin,
              e.quant.c_str());
        CHECK(e.staging_bytes == 5280ull * 4ull, "flash q2k: blk %d's staging is %llu B", e.layers.begin,
              (unsigned long long) e.staging_bytes);
    }
    // and the file the booking must NOT move: the tiny fixture, one quant for every block
    sm::ModelConfig tiny;
    tiny.pack = ref::fixture("tiny-mx.blk.gguf");
    const sm::ModelSpec ns = describe(tiny);
    for (const sm::ExpertGroup& e : ns.experts) {
        CHECK(e.bytes_per_expert == 6528 && e.quant == "MXFP4", "tiny: blk %d's expert moved (%llu B, '%s')",
              e.layers.begin, (unsigned long long) e.bytes_per_expert, e.quant.c_str());
    }
    std::printf("  describe: 13 attention / 40 GDP parts, 37 expert groups; the mixed file's expert is "
                "5280 B (MXFP4 + Q2_K) against the uniform file's 6528 B\n");
}

// ---- the placement over 52 trunk blocks ------------------------------------------------------------------------------------------
static void place_flash() {
    const loader::Loaded L = loader::load(ref::fixture("flash-mx.blk.gguf"), "", "", "");
    const NcCosts c = price(L);
    CHECK(c.n_trunk == 52, "flash price: %d trunk blocks", c.n_trunk);
    CHECK(c.blocks.size() == 53, "flash price: %zu block costs", c.blocks.size());
    uint64_t trunk = 0;
    int moe = 0;
    for (const NcBlockCost& b : c.blocks) {
        if (b.mtp) continue;
        trunk += b.dense + b.experts;
        if (b.n_experts > 0) ++moe;
    }
    CHECK(moe == 36, "flash price: %d trunk MoE blocks, expected 36", moe);
    CHECK(trunk > 0 && c.trunk_bytes() == trunk, "flash price: the trunk's bytes %llu",
          (unsigned long long) trunk);
    // the cut over the four cards: every trunk block placed once, monotone, the booking covering the trunk
    ex::TopologyFacts topo;
    for (int i = 0; i < 4; ++i) {
        ex::DeviceFact d;
        d.id = i;
        d.name = "Tesla T4";
        d.vram_bytes = 15ull << 30;
        d.numa_node = i / 2;
        d.cc_major = 7;
        d.cc_minor = 5;
        topo.devices.push_back(d);
    }
    topo.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
    ex::Plan plan;
    plan.rule = "layer-split";
    for (int i = 0; i < 4; ++i) plan.stages.push_back(ex::StagePlan{std::vector<int>{i}});
    NcPlaceOpts o;
    o.balance = state_balance(L.geo, 4096, 2, 0, 4);
    NcPlacement pl;
    const std::string why = place(c, plan, topo, o, &pl);
    CHECK(why.empty(), "flash place: %s", why.c_str());
    if (!why.empty()) return;
    CHECK(pl.n() == 4, "flash place: %d stages", pl.n());
    CHECK(pl.stages.front().b0 == 0 && pl.stages.back().b1 == 52, "flash place: the cut covers 0..52");
    int prev = 0;
    uint64_t booked = 0;
    for (size_t i = 0; i < pl.stages.size(); ++i) {
        CHECK(pl.stages[i].b0 == prev && pl.stages[i].b1 > pl.stages[i].b0, "flash place: stage %zu's range", i);
        prev = pl.stages[i].b1;
        const NcStageNeed n = stage_need(pl, c, (int) i);
        booked += n.dense + n.experts;
        CHECK(n.dense > 0, "flash place: stage %zu holds weights", i);
    }
    CHECK(prev == 52, "flash place: the cut ends at 52, got %d", prev);
    CHECK(booked >= trunk, "flash place: the booking's %llu B cover the trunk's %llu",
          (unsigned long long) booked, (unsigned long long) trunk);
    // the state balance is one figure per trunk block + the MTP block's
    CHECK(o.balance.size() == 53, "flash state_balance: %zu entries, expected 53", o.balance.size());
    std::printf("  place: 4 stages over 52 trunk blocks, the booking covers the trunk's %llu B\n",
                (unsigned long long) trunk);
}

// ---- bind() over the 53 blocks ---------------------------------------------------------------------------------------------------
static void bind_flash() {
    sm::ModelConfig cfg;
    cfg.pack = ref::fixture("flash-mx.blk.gguf");
    NcOptions opt;
    NcModel m(cfg, opt);
    const sm::Status st = m.bind({});
    CHECK(st.ok, "flash bind: %s", st.message.c_str());
    if (!st.ok) return;
    const Geo& geo = m.geo();
    CHECK(geo.blocks.size() == 53 && geo.n_trunk == 52, "flash bind: %zu blocks / %d trunk", geo.blocks.size(),
          geo.n_trunk);
    CHECK(geo.clamp == 16.0f, "flash bind: the clamp is %g, the file's squared_relu_tanh_clamp_scale",
          (double) geo.clamp);
    CHECK(geo.C == 1408 && geo.C == geo.gs.h * (geo.gs.d * (1 + geo.gs.r) + geo.gs.r * geo.gs.v),
          "flash bind: the channels %ld mirror the shapes", (long) geo.C);
    CHECK(geo.decay_floor && geo.decay_lo == -20.0, "flash bind: the decay floor %g", geo.decay_lo);
    CHECK(m.layout().n_attn == 13 && m.layout().n_gdp == 40, "flash bind: %d attention / %d GDP slots",
          m.layout().n_attn, m.layout().n_gdp);
    // the model walks every block: a bind that placed 53 blocks and laid out 13 + 40 slots read the file
    std::printf("  bind: 53 blocks walked, %d attention / %d GDP slots, the clamp %g off the file\n",
                m.layout().n_attn, m.layout().n_gdp, (double) geo.clamp);
}

int main() {
    geometry_off_the_file();
    bridge_over_the_file();
    describe_flash();
    place_flash();
    bind_flash();
    std::printf("nemochonk_flash_geometry_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}