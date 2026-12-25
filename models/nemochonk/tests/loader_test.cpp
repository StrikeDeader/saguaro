// N0.2's loader test: the tiny fixtures through both name maps, the nano geometry from metadata at the
// plan's section 3/6 numbers (the binding test), the refusals, and the sidecar expert index. F1 adds the
// flash geometry's block-role map from metadata (the 52 trunk blocks + MTP blk.52, the plan's 3F map,
// the decay floor and the logit-space bias). F2 adds the real Flash file's geometry through describe()
// against the plan's 3F numbers (the Flash test vs 3F) and the per-block expert type maps (the Q2_K
// pair, the Xylolabs step-ups, Q3_K_XL's bumped blocks) at those geometry's sizes, plus the F2 formats'
// block geometries (IQ1_S included - the loader's extension table). F3 / F4 add the layer's shapes off
// the file's hparams (loader/layer_shapes.hpp): the GDP layer's conv channels and head count and its
// decay floor, the indexer's heads x dim and scale, the MQA layer's query heads - at Nano's and at
// Flash's real geometry, and against the kernels' own named Configs. CPU only.
#include "nemochonk/loader/gguf_loader.hpp"
#include "nemochonk/loader/layer_shapes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace nemochonk::loader;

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

#ifndef NEMOCHONK_FIXTURE_DIR
#define NEMOCHONK_FIXTURE_DIR ""
#endif
static std::string fixture(const std::string& f) {
    return std::string(NEMOCHONK_FIXTURE_DIR) + "/" + f;
}
#define CHECK_THROWS(expr, substr, msg)                                               \
    do {                                                                              \
        ++g_checks;                                                                   \
        bool threw = false;                                                           \
        try {                                                                         \
            expr;                                                                     \
        } catch (const std::exception& e) {                                           \
            threw = true;                                                             \
            if (std::string(e.what()).find(substr) == std::string::npos) {            \
                ++g_fail;                                                             \
                std::fprintf(stderr, "FAIL %s:%d: %s: threw \"%s\", wanted \"%s\"\n", \
                             __FILE__, __LINE__, msg, e.what(), substr);              \
            }                                                                         \
        }                                                                             \
        if (!threw) {                                                                 \
            ++g_fail;                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s did not throw\n", __FILE__, __LINE__, msg); \
        }                                                                             \
    } while (0)

// ---- the tiny model (tools/nemochonk/geometry.py's TINY_PARAMS): 7 trunk blocks + MTP
static void check_tiny_geometry(const Geometry& g) {
    CHECK(g.blocks.size() == 8, "blocks %zu", g.blocks.size());
    CHECK(g.n_trunk() == 7, "trunk %d", g.n_trunk());
    CHECK(g.has_mtp, "mtp");
    CHECK(g.n_gdp() == 5 && g.n_dsa() == 2 && g.n_moe() == 3 && g.n_dense() == 2,
          "gdp %d dsa %d moe %d dense %d", g.n_gdp(), g.n_dsa(), g.n_moe(), g.n_dense());
    CHECK(g.dim == 128 && g.vocab_size == 256 && g.context == 4096, "dim %ld vocab %ld ctx %ld", (long)g.dim,
          (long)g.vocab_size, (long)g.context);
    CHECK(g.n_experts == 16 && g.topk == 4 && g.latent == 64 && g.expert_hidden == 96, "moe shapes");
    CHECK(g.idx_topk == 8 && g.idx_heads == 4 && g.idx_dim == 32, "indexer");
    CHECK(g.gdp_qk_heads == 2 && g.gdp_v_heads == 2 && g.gdp_qk_dim == 128 && g.gdp_v_dim == 64 &&
          g.conv_kernel == 4, "gdp");
    CHECK(g.n_stream == 3, "streams %d", g.n_stream);
    CHECK(g.gdp_channels() == 1408, "conv channels %ld", (long)g.gdp_channels());
    static const char* kinds[8] = {"gd", "gn", "dm", "gm", "gn", "dm", "gd", "dm"};
    for (int i = 0; i < 8; ++i) {
        const char want[2] = {kinds[i][0], kinds[i][1]};
        CHECK(g.blocks[i].mixer == want[0] && g.blocks[i].ffn == want[1] && g.blocks[i].mtp == (i == 7),
              "block %d: %c%c mtp %d", i, g.blocks[i].mixer, g.blocks[i].ffn, (int)g.blocks[i].mtp);
    }
    static const int sub0[8][2] = {{0, 1}, {2, -1}, {3, 4}, {5, 6}, {7, -1}, {8, 9}, {10, 11}, {-1, -1}};
    for (int i = 0; i < 8; ++i) {
        const auto& s = g.blocks[i].sublayers;
        if (i == 7) {
            CHECK(s.empty(), "mtp block has sublayers");
            continue;
        }
        CHECK(s.size() == (sub0[i][1] >= 0 ? 2 : 1), "block %d sublayer count %zu", i, s.size());
        if (!s.empty()) CHECK(s[0] == sub0[i][0], "block %d first sublayer %d", i, s[0]);
        if (s.size() == 2) CHECK(s[1] == sub0[i][1], "block %d second sublayer %d", i, s[1]);
    }
}

static void tiny_blk() {
    const Loaded L = load(fixture("tiny-mx.blk.gguf"), "", "", "");
    CHECK(L.names_map == "blk", "names_map %s", L.names_map.c_str());
    CHECK(!L.metadata_only, "metadata_only");
    check_tiny_geometry(L.geo);
    CHECK(L.tensors.size() == 193, "tensors %zu", L.tensors.size());
    CHECK(L.expert.name == "MXFP4" && L.dense.name == "BF16", "quant %s/%s", L.expert.name.c_str(),
          L.dense.name.c_str());
    CHECK(L.layout == "MXFP4+BF16", "layout %s", L.layout.c_str());
    const ModelSpec s = describe(L.geo, L.expert, L.dense, &L.tensor_types);
    // the real file's per-tensor types: F32 kinds at 4 B, the rest BF16
    CHECK(s.expert_bytes == 6528, "expert bytes %ld", (long)s.expert_bytes);
    CHECK(s.expert_groups == 4 && s.experts_per_group == 16 && s.expert_topk == 4, "expert groups");
    CHECK(s.kv_layers == 3 && s.kv_per_layer == 132 && s.kv_per_cell == 396, "kv %d %ld %ld", s.kv_layers,
          (long)s.kv_per_layer, (long)s.kv_per_cell);
    CHECK(s.index_layers == 3 && s.index_per_layer == 33 && s.index_per_cell == 99, "index");
    CHECK(s.gdp_state_layers == 5 && s.gdp_fixed == 412160, "gdp %d %ld", s.gdp_state_layers, (long)s.gdp_fixed);
    CHECK(s.mtp_window_fixed == 1648640, "mtp windows %ld", (long)s.mtp_window_fixed);
    CHECK(s.params_trunk == 2223300 && s.params_routed == 589824 && s.params_mtp == 376464, "params %ld %ld %ld",
          (long)s.params_trunk, (long)s.params_routed, (long)s.params_mtp);
    CHECK(s.dense_trunk == 3214096 && s.dense_mtp == 367168 && s.head_bytes == 65536 &&
          s.embedding_bytes == 65536, "dense %ld %ld %ld %ld", (long)s.dense_trunk, (long)s.dense_mtp,
          (long)s.head_bytes, (long)s.embedding_bytes);
    CHECK(s.decode_experts == 78336 && s.decode_dense_head == 3279632 && s.decode_total == 3357968, "decode %ld %ld %ld",
          (long)s.decode_experts, (long)s.decode_dense_head, (long)s.decode_total);
    CHECK(s.det == "E1" && s.answer_reserve == 32768, "det/reserve");
    const std::string j = to_json(s, "tiny-mx.blk.gguf", false, "blk");
    CHECK(j.find("\"bytes_per_cell\": 396") != std::string::npos, "json kv");
    CHECK(j.find("\"layout\": \"MXFP4+BF16\"") != std::string::npos, "json layout");
    CHECK(j.find("\"answer_reserve\": 32768") != std::string::npos, "json reserve");

    // the sidecar expert index: 4 MoE blocks x 16 experts, contiguous 3264 B slices (64x96 MXFP4)
    const ExpertIndex ix = build_expert_index(L);
    CHECK(ix.records.size() == 64, "index records %zu", ix.records.size());
    for (const auto& r : ix.records) {
        CHECK(r.up_bytes == 3264 && r.down_bytes == 3264, "slice bytes %ld %ld", (long)r.up_bytes,
              (long)r.down_bytes);
        CHECK(r.up_offset >= L.file->data_start() && r.up_offset + r.up_bytes <= L.file->file_size(),
              "up slice in file");
        CHECK(r.down_offset >= L.file->data_start() && r.down_offset + r.down_bytes <= L.file->file_size(),
              "down slice in file");
    }
    for (size_t i = 1; i < ix.records.size(); ++i)
        if (ix.records[i].block == ix.records[i - 1].block)
            CHECK(ix.records[i].up_offset - ix.records[i - 1].up_offset == 3264, "contiguity at %zu", i);
    expert_index_verify(ix, L);
    ExpertIndex tampered = ix;
    tampered.records[5].up_offset += 1;
    CHECK_THROWS(expert_index_verify(tampered, L), "does not match", "tampered index");
    const ExpertIndex rt = expert_index_from_text(expert_index_to_text(ix));
    CHECK(rt.records.size() == 64, "round-trip records");
    expert_index_verify(rt, L);

    // overrides must match the file
    CHECK_THROWS(load(fixture("tiny-mx.blk.gguf"), "", "IQ3_S", ""), "does not match", "expert override");
    CHECK_THROWS(load(fixture("tiny-mx.blk.gguf"), "", "", "F16"), "does not match", "dense override");
    const Loaded ok = load(fixture("tiny-mx.blk.gguf"), "", "MXFP4", "BF16");
    CHECK(ok.layout == "MXFP4+BF16", "matching overrides");
}

static void tiny_mixed() {
    const Loaded L = load(fixture("tiny-mx-mixed.blk.gguf"), "", "", "");
    CHECK(L.expert.name == "MXFP4" && L.dense.name == "BF16", "quant %s/%s", L.expert.name.c_str(),
          L.dense.name.c_str());
    const ExpertIndex ix = build_expert_index(L);
    CHECK(ix.records.size() == 64, "index records %zu", ix.records.size());
    for (const auto& r : ix.records) {
        CHECK(r.up_bytes == 3264 && r.down_bytes == 12288, "slice bytes %ld %ld", (long)r.up_bytes,
              (long)r.down_bytes);
        CHECK(r.up_offset >= L.file->data_start() && r.up_offset + r.up_bytes <= L.file->file_size(),
              "up slice in file");
        CHECK(r.down_offset >= L.file->data_start() && r.down_offset + r.down_bytes <= L.file->file_size(),
              "down slice in file");
    }
    expert_index_verify(ix, L);
}

static void tiny_orig() {
    const Loaded L = load(fixture("tiny-mx.orig.gguf"), "", "", "");
    CHECK(L.names_map == "orig", "names_map %s", L.names_map.c_str());
    check_tiny_geometry(L.geo);
    CHECK(L.tensors.size() == 193, "tensors %zu", L.tensors.size());
    CHECK(L.expert.name == "MXFP4" && L.dense.name == "BF16", "quant %s/%s", L.expert.name.c_str(),
          L.dense.name.c_str());
    const ModelSpec s = describe(L.geo, L.expert, L.dense, &L.tensor_types);
    CHECK(s.params_trunk == 2223300 && s.expert_bytes == 6528 && s.kv_per_cell == 396, "orig describe");
    // every spec's release name is in the file, maps back, and holds the same bytes as the blk file
    const Loaded B = load(fixture("tiny-mx.blk.gguf"), "", "", "");
    const std::vector<Spec> sp = specs(L.geo);
    CHECK(sp.size() == 193, "specs %zu", sp.size());
    for (const auto& x : sp) {
        const std::string on = orig_name(L.geo, x);
        CHECK(!on.empty(), "orig name for %s", x.blk().c_str());
        CHECK(blk_from_orig(L.geo, on) == x.blk(), "invert %s", on.c_str());
        const auto t = L.file->find(on);
        CHECK(t != nullptr, "file lacks %s", on.c_str());
        if (!t) continue;
        const auto bt = B.tensors.find(x.blk());
        CHECK(bt != B.tensors.end(), "blk file lacks %s", x.blk().c_str());
        if (bt == B.tensors.end()) continue;
        int be = 0, bb = 0;
        CHECK(block_geometry_ext(t->type, be, bb), "type of %s", on.c_str());
        const uint64_t n = t->elements();
        const uint64_t nb = be > 0 ? n / (uint64_t)be * (uint64_t)bb : 0;
        CHECK(std::memcmp(L.file->tensor_data(*t), B.file->tensor_data(*bt->second), nb) == 0, "bytes of %s",
              on.c_str());
    }
    CHECK_THROWS(blk_from_orig(L.geo, "layers.99.attention.wq.weight"), "is in no block", "unknown sublayer");
    CHECK_THROWS(blk_from_orig(L.geo, "not.a.tensor"), "unknown release", "unknown name");
}

// ---- the nano metadata, in memory (the arrays geometry.py's gguf_metadata(nano()) writes)
static maya::MetaValue u32(int64_t v) {
    maya::MetaValue m;
    m.type = maya::MetaType::U32;
    m.u = (uint64_t)v;
    return m;
}
static maya::MetaValue f32v(double v) {
    maya::MetaValue m;
    m.type = maya::MetaType::F32;
    m.f = v;
    return m;
}
static maya::MetaValue boolv(bool b) {
    maya::MetaValue m;
    m.type = maya::MetaType::BOOL;
    m.u = b ? 1 : 0;
    return m;
}
static maya::MetaValue str(const std::string& s) {
    maya::MetaValue m;
    m.type = maya::MetaType::STRING;
    m.s = s;
    return m;
}
static maya::MetaValue u32arr(const std::vector<int64_t>& v) {
    maya::MetaValue m;
    m.type = maya::MetaType::ARRAY;
    m.elem = maya::MetaType::U32;
    m.count = v.size();
    for (auto x : v) m.items.push_back(u32(x));
    return m;
}

static std::map<std::string, maya::MetaValue> nano_meta() {
    std::map<std::string, maya::MetaValue> m;
    m["general.architecture"] = str("nemochonk");
    m["general.name"] = str("NemoChonk nano (test)");
    m["nemochonk.block_count"] = u32(41);
    m["nemochonk.vocab_size"] = u32(262144);
    m["nemochonk.context_length"] = u32(1048576);
    m["nemochonk.embedding_length"] = u32(3072);
    m["nemochonk.attention.head_count"] = u32(16);
    m["nemochonk.attention.key_length"] = u32(256);
    m["nemochonk.expert_count"] = u32(512);
    m["nemochonk.expert_used_count"] = u32(10);
    m["nemochonk.expert_shared_count"] = u32(1);
    m["nemochonk.moe_latent_size"] = u32(768);
    m["nemochonk.attention.indexer.head_count"] = u32(4);
    m["nemochonk.attention.indexer.key_length"] = u32(128);
    m["nemochonk.attention.indexer.top_k"] = u32(2048);
    m["nemochonk.attention.layer_norm_epsilon"] = f32v(1e-6);
    m["nemochonk.ssm.conv_kernel"] = u32(4);
    m["nemochonk.ssm.group_count"] = u32(24);
    m["nemochonk.ssm.state_size"] = u32(128);
    m["nemochonk.ssm.time_step_rank"] = u32(24);
    m["nemochonk.ssm.inner_size"] = u32(1536);
    m["nemochonk.hyper_connection.count"] = u32(3);
    m["nemochonk.router_bias_space"] = str("score");
    m["nemochonk.expert_weights_scale"] = f32v(3.16);
    m["nemochonk.expert_weights_norm"] = boolv(true);
    m["nemochonk.nextn_predict_layers"] = u32(1);
    m["nemochonk.attention.head_count_kv"] = u32arr({0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1});
    m["nemochonk.feed_forward_length"] = u32arr({12288, 12288, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12288, 12288, 0});
    m["nemochonk.expert_feed_forward_length"] = u32arr({0, 0, 0, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 4096, 0, 4096, 4096, 4096, 0, 4096, 4096, 0, 0, 4096});
    return m;
}

static void nano_uniform(const Quant& expert, const Quant& dense, int64_t exp_bytes, int64_t dec_exp,
                         int64_t dec_head, int64_t dec_tot, int64_t d_trunk, int64_t d_mtp, int64_t d_head,
                         int64_t d_emb, double total_gib) {
    const Geometry g = geometry_from_meta(nano_meta(), "nemochonk");
    CHECK(g.blocks.size() == 41 && g.n_trunk() == 40 && g.has_mtp, "nano blocks");
    CHECK(g.n_gdp() == 32 && g.n_dsa() == 8 && g.n_moe() == 28 && g.n_dense() == 4,
          "nano counts gdp %d dsa %d moe %d dense %d", g.n_gdp(), g.n_dsa(), g.n_moe(), g.n_dense());
    CHECK(g.gdp_channels() == 16896, "nano channels %ld", (long)g.gdp_channels());
    const ModelSpec s = describe(g, expert, dense, nullptr);
    // the plan's section 3: trunk 95.19 B, routed 90.19 B, MTP 3.30 B
    CHECK(s.params_trunk == 95192439439, "trunk params %ld", (long)s.params_trunk);
    CHECK(s.params_routed == 90194313216, "routed params %ld", (long)s.params_routed);
    CHECK(s.params_mtp == 3300300288, "mtp params %ld", (long)s.params_mtp);
    CHECK(std::llround(s.params_trunk / 1e8) == 952 && std::llround(s.params_routed / 1e8) == 902 &&
          std::llround(s.params_mtp / 1e8) == 33, "plan figures");
    CHECK(s.expert_bytes == exp_bytes, "expert bytes %ld", (long)s.expert_bytes);
    CHECK(s.expert_groups == 29 && s.experts_per_group == 512 && s.expert_topk == 10, "expert groups");
    CHECK(s.expert_params == 6291456, "expert params %ld", (long)s.expert_params);
    // the plan's section 3: K/V 9 x 528 = 4752 B a cell, indexer 9 x 132 = 1188, 6.23 GB (5.80 GiB) a 1M
    CHECK(s.kv_layers == 9 && s.kv_per_layer == 528 && s.kv_per_cell == 4752, "kv");
    CHECK(s.index_layers == 9 && s.index_per_layer == 132 && s.index_per_cell == 1188, "index");
    CHECK((s.kv_per_cell + s.index_per_cell) * 1048576 == 6228541440, "1M state bytes");
    // the plan's section 3: the GDP state 25.2 + 6.5 = 31.7 MB
    CHECK(s.gdp_state_layers == 32 && s.gdp_fixed == 31653888, "gdp %d %ld", s.gdp_state_layers,
          (long)s.gdp_fixed);
    CHECK(s.mtp_window_fixed == 126615552, "mtp windows");
    CHECK(s.decode_experts == dec_exp && s.decode_dense_head == dec_head && s.decode_total == dec_tot,
          "decode %ld %ld %ld", (long)s.decode_experts, (long)s.decode_dense_head, (long)s.decode_total);
    CHECK(s.dense_trunk == d_trunk && s.dense_mtp == d_mtp && s.head_bytes == d_head &&
          s.embedding_bytes == d_emb, "dense %ld %ld %ld %ld", (long)s.dense_trunk, (long)s.dense_mtp,
          (long)s.head_bytes, (long)s.embedding_bytes);
    const int64_t gib_total = (int64_t)29 * 512 * s.expert_bytes + s.dense_trunk + s.dense_mtp + s.head_bytes +
                              s.embedding_bytes;
    CHECK(std::fabs((double)gib_total / (double)(1ULL << 30) - total_gib) < 1e-6, "layout total %g",
          (double)gib_total / (double)(1ULL << 30));
}

static void nano() {
    // MXFP4 + BF16: the release bytes; decode 0.94 + 8.39 = 9.32 GB (the plan's section 3 table)
    nano_uniform(quant_for("MXFP4"), quant_for("BF16"), 3342336, 935854080, 8385639710, 9321493790, 6775026974,
                 158149632, 1610612736, 1610612736, 55.675773886963725);
    // MXFP4 + Q8_0: the ggml-org MXFP4 file's shape; 0.94 + 4.46 = 5.39 GB
    nano_uniform(quant_for("MXFP4"), quant_for("Q8_0"), 3342336, 935854080, 4454871096, 5390725176, 3599233080,
                 84016992, 855638016, 855638016, 51.24279393994948);
    // IQ3_S + Q8_0: 0.76 + 4.46 = 5.22 GB
    nano_uniform(quant_for("IQ3_S"), quant_for("Q8_0"), 2703360, 756940800, 4454871096, 5211811896, 3599233080,
                 84016992, 855638016, 855638016, 42.40685643994948);
    // IQ2_M (the plan's 2.75-bit estimate) + Q8_0: 0.60 + 4.46 = 5.05 GB
    nano_uniform(quant_for("IQ2_M"), quant_for("Q8_0"), 2162688, 605552640, 4454871096, 5060423736, 3599233080,
                 84016992, 855638016, 855638016, 34.93029393994948);
    // IQ2_S (the tree's own 2-bit type the IQ2_M file's class may carry): 0.56 + 4.46 GB
    nano_uniform(quant_for("IQ2_S"), quant_for("Q8_0"), 2015232, 564264960, 4454871096, 5019136056, 3599233080,
                 84016992, 855638016, 855638016, 32.89123143994948);
}

// ---- the flash geometry (tools/nemochonk/geometry.py's FLASH_PARAMS): 52 trunk blocks + the MTP block
// blk.52, the plan's 3F block map (DSA+MoE at 3,7,11,15,19,23,27,32,36,40,44,48; dense at 0,1,50,51;
// the 12 FFN-less GDP blocks at 2,6,10,14,18,22,26,31,35,39,43,47; the other 24 GDP blocks MoE), the
// tiny fixture's dimensions, and Flash's two config values: the ssm.decay_min -20 floor and the
// logit-space router bias. The arrays are the writer's output for that geometry (the Python side pins
// the file against the same maps).
static std::map<std::string, maya::MetaValue> flash_meta() {
    std::map<std::string, maya::MetaValue> m;
    m["general.architecture"] = str("nemochonk");
    m["general.name"] = str("NemoChonk tiny mx");
    m["nemochonk.block_count"] = u32(53);
    m["nemochonk.vocab_size"] = u32(256);
    m["nemochonk.context_length"] = u32(4096);
    m["nemochonk.embedding_length"] = u32(128);
    m["nemochonk.attention.head_count"] = u32(4);
    m["nemochonk.attention.key_length"] = u32(64);
    m["nemochonk.expert_count"] = u32(16);
    m["nemochonk.expert_used_count"] = u32(4);
    m["nemochonk.expert_shared_count"] = u32(1);
    m["nemochonk.moe_latent_size"] = u32(64);
    m["nemochonk.attention.indexer.head_count"] = u32(4);
    m["nemochonk.attention.indexer.key_length"] = u32(32);
    m["nemochonk.attention.indexer.top_k"] = u32(8);
    m["nemochonk.attention.layer_norm_epsilon"] = f32v(1e-6);
    m["nemochonk.ssm.conv_kernel"] = u32(4);
    m["nemochonk.ssm.group_count"] = u32(2);
    m["nemochonk.ssm.state_size"] = u32(128);
    m["nemochonk.ssm.time_step_rank"] = u32(2);
    m["nemochonk.ssm.inner_size"] = u32(128);
    m["nemochonk.hyper_connection.count"] = u32(3);
    m["nemochonk.router_bias_space"] = str("logit");
    m["nemochonk.expert_weights_scale"] = f32v(3.16);
    m["nemochonk.expert_weights_norm"] = boolv(true);
    m["nemochonk.nextn_predict_layers"] = u32(1);
    m["nemochonk.ssm.decay_min"] = f32v(-20.0);
    std::vector<int64_t> kv(53, 0), ff(53, 0), fe(53, 0);
    for (int i : {3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48}) kv[i] = 1;
    kv[52] = 1;                                     // the MTP block is DSA
    for (int i : {0, 1, 50, 51}) ff[i] = 256;       // the dense blocks
    for (int i : {3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29, 30,
                  32, 33, 34, 36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49, 52})
        fe[i] = 96;                                 // the 36 MoE blocks + the MTP block
    m["nemochonk.attention.head_count_kv"] = u32arr(kv);
    m["nemochonk.feed_forward_length"] = u32arr(ff);
    m["nemochonk.expert_feed_forward_length"] = u32arr(fe);
    return m;
}

static void flash() {
    const Geometry g = geometry_from_meta(flash_meta(), "nemochonk");
    CHECK(g.blocks.size() == 53 && g.n_trunk() == 52 && g.has_mtp, "blocks %zu trunk %d mtp %d",
          g.blocks.size(), g.n_trunk(), (int)g.has_mtp);
    CHECK(g.n_gdp() == 40 && g.n_dsa() == 12 && g.n_moe() == 36 && g.n_dense() == 4,
          "counts gdp %d dsa %d moe %d dense %d", g.n_gdp(), g.n_dsa(), g.n_moe(), g.n_dense());
    // the plan's 3F map, block by block: the 12 DSA blocks carry MoE, the dense blocks are GDP, the
    // 12 FFN-less blocks are GDP, the other 24 are GDP + MoE, and the MTP block is DSA + MoE
    static const int dsa[] = {3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48};
    static const int dense[] = {0, 1, 50, 51};
    static const int none[] = {2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47};
    for (int i : dsa)
        CHECK(g.blocks[i].mixer == 'd' && g.blocks[i].ffn == 'm' && !g.blocks[i].mtp,
              "blk.%d: %c%c", i, g.blocks[i].mixer, g.blocks[i].ffn);
    for (int i : dense)
        CHECK(g.blocks[i].mixer == 'g' && g.blocks[i].ffn == 'd' && !g.blocks[i].mtp,
              "blk.%d: %c%c", i, g.blocks[i].mixer, g.blocks[i].ffn);
    for (int i : none)
        CHECK(g.blocks[i].mixer == 'g' && g.blocks[i].ffn == 'n' && !g.blocks[i].mtp,
              "blk.%d: %c%c", i, g.blocks[i].mixer, g.blocks[i].ffn);
    for (int i = 0; i < 52; ++i) {
        const bool in = std::find(std::begin(dsa), std::end(dsa), i) != std::end(dsa) ||
                        std::find(std::begin(dense), std::end(dense), i) != std::end(dense) ||
                        std::find(std::begin(none), std::end(none), i) != std::end(none);
        if (!in)
            CHECK(g.blocks[i].mixer == 'g' && g.blocks[i].ffn == 'm' && !g.blocks[i].mtp,
                  "blk.%d: %c%c", i, g.blocks[i].mixer, g.blocks[i].ffn);
    }
    // the named slice of 7F / F-G0: blk.0 GDP+dense, blk.3 the first DSA+MoE, blk.6 GDP without FFN,
    // blk.48 a late DSA+MoE, blk.52 the MTP block
    CHECK(g.blocks[0].mixer == 'g' && g.blocks[0].ffn == 'd', "blk.0 %c%c", g.blocks[0].mixer,
          g.blocks[0].ffn);
    CHECK(g.blocks[3].mixer == 'd' && g.blocks[3].ffn == 'm', "blk.3 %c%c", g.blocks[3].mixer,
          g.blocks[3].ffn);
    CHECK(g.blocks[6].mixer == 'g' && g.blocks[6].ffn == 'n', "blk.6 %c%c", g.blocks[6].mixer,
          g.blocks[6].ffn);
    CHECK(g.blocks[48].mixer == 'd' && g.blocks[48].ffn == 'm', "blk.48 %c%c", g.blocks[48].mixer,
          g.blocks[48].ffn);
    CHECK(g.blocks[52].mtp && g.blocks[52].mixer == 'd' && g.blocks[52].ffn == 'm', "blk.52 mtp %c%c",
          g.blocks[52].mixer, g.blocks[52].ffn);
    // the sublayers: 92 contiguous over the trunk, the MTP block covers none
    int sub = 0;
    for (int i = 0; i < 52; ++i) {
        const int cnt = 1 + (g.blocks[i].ffn != 'n' ? 1 : 0);
        CHECK((int)g.blocks[i].sublayers.size() == cnt, "blk.%d sublayer count %zu", i,
              g.blocks[i].sublayers.size());
        for (int s : g.blocks[i].sublayers) CHECK(s == sub++, "blk.%d sublayer %d, wanted %d", i, s, sub - 1);
    }
    CHECK(sub == 92, "sublayers %d", sub);
    CHECK(g.blocks[52].sublayers.empty(), "mtp sublayers %zu", g.blocks[52].sublayers.size());
    // Flash's two config values, read from the file's keys
    CHECK(g.has_decay_min && g.decay_min == -20.0, "decay_min %g", g.decay_min);
    CHECK(g.router_bias_space == "logit", "router_bias_space %s", g.router_bias_space.c_str());
    // the geometry passes the kernels' validation (3 Householder, clamp 16, the int8 K/V multiples)
    bool valid = true;
    try {
        validate_geometry(g);
    } catch (const std::exception&) {
        valid = false;
    }
    CHECK(valid, "validate_geometry");
}

// ---- F2: the real Flash file's geometry (the plan's 3F numbers) at this tree's block_count convention
// (52 trunk + the MTP block = 53, the 53-entry arrays; the real file's trunk-only 52 is flagged for the
// manager in REPORT-nc-f1's item 1). The 36 trunk MoE blocks + the MTP block, in block order.
static const std::vector<int> kFlashMoe = {3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25,
                                           27, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41, 42, 44, 45, 46, 48,
                                           49, 52};

static std::map<std::string, maya::MetaValue> flash_real_meta() {
    std::map<std::string, maya::MetaValue> m;
    m["general.architecture"] = str("nemochonk");
    m["general.name"] = str("NemoChonk Flash 422B-A24B (test)");
    m["nemochonk.block_count"] = u32(53);
    m["nemochonk.vocab_size"] = u32(262144);
    m["nemochonk.context_length"] = u32(1048576);
    m["nemochonk.embedding_length"] = u32(5632);
    m["nemochonk.attention.head_count"] = u32(32);
    m["nemochonk.attention.key_length"] = u32(256);
    m["nemochonk.expert_count"] = u32(512);
    m["nemochonk.expert_used_count"] = u32(10);
    m["nemochonk.expert_shared_count"] = u32(1);
    m["nemochonk.moe_latent_size"] = u32(1536);
    m["nemochonk.attention.indexer.head_count"] = u32(8);
    m["nemochonk.attention.indexer.key_length"] = u32(128);
    m["nemochonk.attention.indexer.top_k"] = u32(2048);
    m["nemochonk.attention.layer_norm_epsilon"] = f32v(1e-6);
    m["nemochonk.ssm.conv_kernel"] = u32(4);
    m["nemochonk.ssm.group_count"] = u32(40);
    m["nemochonk.ssm.state_size"] = u32(128);
    m["nemochonk.ssm.time_step_rank"] = u32(40);
    m["nemochonk.ssm.inner_size"] = u32(2560);
    m["nemochonk.hyper_connection.count"] = u32(3);
    m["nemochonk.router_bias_space"] = str("logit");
    m["nemochonk.expert_weights_scale"] = f32v(3.16);
    m["nemochonk.expert_weights_norm"] = boolv(true);
    m["nemochonk.nextn_predict_layers"] = u32(1);
    m["nemochonk.ssm.decay_min"] = f32v(-20.0);
    std::vector<int64_t> kv(53, 0), ff(53, 0), fe(53, 0);
    for (int i : {3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48}) kv[i] = 1;
    kv[52] = 1;                                      // the MTP block is DSA
    for (int i : {0, 1, 50, 51}) ff[i] = 22528;      // the dense blocks
    for (int i : kFlashMoe) fe[i] = 7168;            // the 36 MoE blocks + the MTP block
    m["nemochonk.attention.head_count_kv"] = u32arr(kv);
    m["nemochonk.feed_forward_length"] = u32arr(ff);
    m["nemochonk.expert_feed_forward_length"] = u32arr(fe);
    return m;
}

// describe() vs the plan's 3F / section 9 numbers at the real geometry, and the three published
// per-block expert type maps at those geometry's sizes (1536 x 7168 a half, 22,020,096 elements an
// expert up+down): the Q2_K file's up-MXFP4 / down-Q2_K pair (9.46 MB = 5.85 + 3.61), the Xylolabs
// step-ups (IQ1_S with the first 4 MoE blocks at IQ2_XXS), Q3_K_XL (Q3_K with the first 4 at MXFP4).
static void flash_describe() {
    const Geometry g = geometry_from_meta(flash_real_meta(), "nemochonk");
    // the 3F geometry, read from the file's keys
    CHECK(g.dim == 5632 && g.vocab_size == 262144 && g.context == 1048576, "dim %ld vocab %ld ctx %ld",
          (long)g.dim, (long)g.vocab_size, (long)g.context);
    CHECK(g.n_gdp() == 40 && g.n_dsa() == 12 && g.n_moe() == 36 && g.n_dense() == 4,
          "counts gdp %d dsa %d moe %d dense %d", g.n_gdp(), g.n_dsa(), g.n_moe(), g.n_dense());
    CHECK(g.gdp_channels() == 28160, "conv channels %ld", (long)g.gdp_channels());
    CHECK(g.idx_heads == 8 && g.idx_dim == 128 && g.idx_topk == 2048, "indexer");
    CHECK(g.n_heads == 32 && g.head_dim == 256 && g.n_kv_heads == 1, "mqa %ld %ld %ld", (long)g.n_heads,
          (long)g.head_dim, (long)g.n_kv_heads);
    CHECK(g.latent == 1536 && g.expert_hidden == 7168 && g.n_experts == 512 && g.topk == 10, "moe shapes");
    CHECK(g.has_decay_min && g.decay_min == -20.0 && g.router_bias_space == "logit", "flash config");
    // MXFP4 + Q8_0 uniform: the 3F sizes
    const ModelSpec s = describe(g, quant_for("MXFP4"), quant_for("Q8_0"), nullptr);
    CHECK(s.expert_bytes == 11698176, "expert bytes %ld", (long)s.expert_bytes);          // 11.70 MB
    CHECK(s.expert_params == 22020096, "expert params %ld", (long)s.expert_params);
    CHECK(s.expert_groups == 37 && s.experts_per_group == 512 && s.expert_topk == 10, "expert groups");
    CHECK(s.params_routed == 405874409472, "routed params %ld", (long)s.params_routed);   // 405.9 B
    CHECK(std::llround(s.params_routed / 1e8) == 4059, "routed figure");
    CHECK(s.expert_bytes_total == (int64_t)37 * 512 * 11698176, "expert total %ld", (long)s.expert_bytes_total);
    const int64_t trunk_experts = (int64_t)36 * 512 * 11698176;
    CHECK(trunk_experts == 215620780032 && std::llround(trunk_experts / 1e8) == 2156,
          "215.6 GB of experts");
    // the 3F state: K/V 13 x 528 = 6864 B a cell (7.20 GB at 1M), indexer 13 x 132 = 1716 (1.80 GB),
    // the GDP state 65.9 MB
    CHECK(s.kv_layers == 13 && s.kv_per_layer == 528 && s.kv_per_cell == 6864, "kv %d %ld %ld", s.kv_layers,
          (long)s.kv_per_layer, (long)s.kv_per_cell);
    CHECK(s.kv_per_cell * 1048576 == 7197425664 && std::llround(s.kv_per_cell * 1048576 / 1e9 * 10) == 72,
          "kv at 1M");
    CHECK(s.index_layers == 13 && s.index_per_layer == 132 && s.index_per_cell == 1716 &&
          s.index_per_cell * 1048576 == 1799356416 && std::llround(s.index_per_cell * 1048576 / 1e9 * 10) == 18,
          "index at 1M");
    CHECK(s.gdp_state_layers == 40 && s.gdp_fixed == 65945600, "gdp %d %ld", s.gdp_state_layers,
          (long)s.gdp_fixed);
    CHECK(s.decode_experts == (int64_t)36 * 10 * 11698176, "decode experts %ld", (long)s.decode_experts);
    // the card's total: 422.1 B (the trunk; the MTP block's own params ride on top)
    CHECK(std::fabs((double)s.params_trunk / 1e9 - 422.1) < 1.5, "trunk params %ld", (long)s.params_trunk);
    // the per-block hparam lists and the block roles, as describe emits them
    CHECK(s.kv_per_block.size() == 53 && s.ff_per_block.size() == 53 && s.fe_per_block.size() == 53,
          "per-block arrays");
    int ones = 0, ff4 = 0, fe37 = 0;
    for (auto v : s.kv_per_block)
        if (v) ++ones;
    for (auto v : s.ff_per_block)
        if (v == 22528) ++ff4;
    for (auto v : s.fe_per_block)
        if (v == 7168) ++fe37;
    CHECK(ones == 13 && ff4 == 4 && fe37 == 37, "hparam lists %d %d %d", ones, ff4, fe37);
    CHECK(s.block_roles[0] == "gdp+dense" && s.block_roles[3] == "dsa+moe" && s.block_roles[6] == "gdp" &&
          s.block_roles[52] == "mtp", "roles");
    const std::string j = to_json(s, "flash-meta.gguf", false, "blk");
    CHECK(j.find("\"roles\"") != std::string::npos, "json roles");
    CHECK(j.find("\"hparams_per_block\"") != std::string::npos, "json hparams");
    CHECK(j.find("\"head_count_kv\": [0, 0, 0, 1") != std::string::npos, "json kv array");
    // the Q2_K file's pair: up MXFP4 + down Q2_K in every MoE block
    std::vector<ExpertPair> q2k;
    for (int i : kFlashMoe) q2k.push_back(ExpertPair{i, "MXFP4", "Q2_K"});
    const ModelSpec q = describe(g, quant_for("MXFP4"), quant_for("Q8_0"), nullptr, nullptr, &q2k);
    CHECK(q.expert_block_infos.size() == 37, "pair infos %zu", q.expert_block_infos.size());
    CHECK(q.expert_block_infos[0].up == "MXFP4" && q.expert_block_infos[0].down == "Q2_K", "pair types");
    CHECK(q.expert_block_infos[0].up_bytes == 5849088, "up bytes %ld", (long)q.expert_block_infos[0].up_bytes);
    CHECK(q.expert_block_infos[0].down_bytes == 3612672, "down bytes %ld",
          (long)q.expert_block_infos[0].down_bytes);
    CHECK(q.expert_block_infos[0].bytes == 9461760, "pair bytes %ld", (long)q.expert_block_infos[0].bytes);
    CHECK(q.expert_bytes == 9461760 && q.expert_bytes_total == (int64_t)37 * 512 * 9461760, "pair totals");
    CHECK(q.decode_experts == (int64_t)36 * 10 * 9461760, "pair decode %ld", (long)q.decode_experts);
    CHECK(q.expert_mixed && q.expert_quant == "MXFP4/Q2_K" && q.layout == "MXFP4/Q2_K+Q8_0", "pair label %s %s",
          q.expert_quant.c_str(), q.layout.c_str());
    CHECK(q.params_routed == s.params_routed, "pair params unchanged");
    // the step-ups: IQ1_S with the first 4 MoE blocks (3, 4, 5, 7) one tier up at IQ2_XXS
    std::vector<ExpertPair> step;
    for (int i : kFlashMoe) {
        const bool up = i == 3 || i == 4 || i == 5 || i == 7;
        step.push_back(ExpertPair{i, up ? "IQ2_XXS" : "IQ1_S", up ? "IQ2_XXS" : "IQ1_S"});
    }
    const ModelSpec st = describe(g, quant_for("IQ2_XXS"), quant_for("Q6_K"), nullptr, nullptr, &step);
    CHECK(st.expert_block_infos[0].block == 3 && st.expert_block_infos[0].up == "IQ2_XXS" &&
          st.expert_block_infos[0].bytes == 2 * 2838528, "step-up first block");
    int seen8 = 0;
    for (const auto& bi : st.expert_block_infos)
        if (bi.block == 8) {
            CHECK(bi.up == "IQ1_S" && bi.bytes == 2 * 2150400, "step-up block 8");
            ++seen8;
        }
    CHECK(seen8 == 1, "block 8 seen %d", seen8);
    CHECK(st.expert_mixed && st.expert_quant == "mixed" && st.layout == "mixed+Q6_K", "step-up label");
    // Q3_K_XL: Q3_K with the first 4 MoE blocks bumped to MXFP4
    std::vector<ExpertPair> xl;
    for (int i : kFlashMoe) {
        const bool up = i == 3 || i == 4 || i == 5 || i == 7;
        xl.push_back(ExpertPair{i, up ? "MXFP4" : "Q3_K", up ? "MXFP4" : "Q3_K"});
    }
    const ModelSpec x = describe(g, quant_for("Q3_K"), quant_for("Q8_0"), nullptr, nullptr, &xl);
    int seen3 = 0, seen8x = 0;
    for (const auto& bi : x.expert_block_infos) {
        if (bi.block == 3) {
            CHECK(bi.up == "MXFP4" && bi.bytes == 2 * 5849088, "q3_k_xl block 3");
            ++seen3;
        }
        if (bi.block == 8) {
            CHECK(bi.up == "Q3_K" && bi.bytes == 2 * 4730880, "q3_k_xl block 8");
            ++seen8x;
        }
    }
    CHECK(seen3 == 1 && seen8x == 1, "q3_k_xl blocks seen");
    CHECK(x.expert_mixed && x.layout == "mixed+Q8_0", "q3_k_xl label");
    // the F2 formats' block geometries at the real expert half (11,010,048 elements)
    CHECK(quant_for("IQ1_S").bytes(11010048) == 2150400, "IQ1_S");
    CHECK(quant_for("Q2_K").bytes(11010048) == 3612672, "Q2_K");
    CHECK(quant_for("Q3_K").bytes(11010048) == 4730880, "Q3_K");
    CHECK(quant_for("IQ2_XXS").bytes(11010048) == 2838528, "IQ2_XXS");
    CHECK(quant_for("IQ4_NL").bytes(11010048) == 6193152, "IQ4_NL");
    CHECK(quant_for("Q5_K").bytes(11010048) == 7569408, "Q5_K");
    CHECK(quant_for("Q6_K").bytes(11010048) == 9031680, "Q6_K");
    int be = 0, bb = 0;
    CHECK(block_geometry_ext(19, be, bb) && be == 256 && bb == 50, "IQ1_S geometry %d/%d", be, bb);
}

// F3 / F4: the layer's shapes come off the file, not off a model's constants (loader/layer_shapes.hpp).
// The same four reads at the tiny fixture's geometry, at Nano's real one (24 heads, 16,896 channels, no
// decay floor, indexer 4 x 128 -> 1 / sqrt(512), 16 query heads) and at Flash's real one (40 heads,
// 28,160 channels, the -20 floor, indexer 8 x 128 -> 1 / sqrt(1024), 32 query heads) - each pinned both
// against the plan's numbers and against the kernels' own named Config, and the GDP shape against the
// loader's own gdp_channels() so the two mirrors of the same formula cannot drift apart.
static void layer_shapes() {
    // ---- the tiny fixture (the files the goldens are cut from): 2 heads, 1408 channels, no floor
    {
        const Loaded L = load(fixture("tiny-mx.blk.gguf"), "", "", "");
        const Geometry& g = L.geo;
        const nemochonk::kernels::GdpShapes sh = gdp_shapes(g);
        CHECK(sh.d == 128 && sh.h == 2 && sh.v == 64 && sh.r == 3 && sh.conv == 4,
              "tiny gdp %ld %ld %ld %ld %ld", (long)sh.d, (long)sh.h, (long)sh.v, (long)sh.r, (long)sh.conv);
        CHECK(gdp_channels(sh) == 1408 && gdp_channels(sh) == g.gdp_channels(),
              "tiny channels %ld vs the loader's %ld", (long)gdp_channels(sh), (long)g.gdp_channels());
        CHECK(!decay_floor(g).second, "tiny: a decay floor where the file carries none");
        const nemochonk::dsa::Config dc = dsa_config(g);
        CHECK(dc.heads == 4 && dc.dim == 32 && dc.topk == 8, "tiny indexer %d %d %d", dc.heads, dc.dim, dc.topk);
        CHECK(std::fabs(dc.scale() - 1.0f / std::sqrt(128.0f)) < 1e-9f, "tiny indexer scale %g",
              (double)dc.scale());
        const nemochonk::mqa::Config mc = mqa_config(g);
        CHECK(mc.heads == 4 && mc.dim == 64 && mc.topk == 8 && mc.scale == 0.125f, "tiny mqa %d %d %d %g",
              mc.heads, mc.dim, mc.topk, (double)mc.scale);
    }

    // ---- Nano: 24 heads x (128 + 3 * (128 + 64)) = 16,896 channels, no decay_min key at all
    {
        const Geometry g = geometry_from_meta(nano_meta(), "nemochonk");
        const nemochonk::kernels::GdpShapes sh = gdp_shapes(g);
        CHECK(sh.d == 128 && sh.h == 24 && sh.v == 64 && sh.r == 3 && sh.conv == 4,
              "nano gdp %ld %ld %ld %ld %ld", (long)sh.d, (long)sh.h, (long)sh.v, (long)sh.r, (long)sh.conv);
        CHECK(sh.h == nemochonk::kernels::kGdpNano.h && sh.d == nemochonk::kernels::kGdpNano.d && sh.v == nemochonk::kernels::kGdpNano.v &&
                  sh.r == nemochonk::kernels::kGdpNano.r && sh.conv == nemochonk::kernels::kGdpNano.conv,
              "nano gdp is not the kernels' kGdpNano");
        CHECK(gdp_channels(sh) == 16896 && gdp_channels(sh) == g.gdp_channels(), "nano channels %ld",
              (long)gdp_channels(sh));
        CHECK(!g.has_decay_min && !decay_floor(g).second && decay_floor(g).first == 0.0,
              "nano: a decay floor where the file carries none");
        const nemochonk::dsa::Config dc = dsa_config(g);
        CHECK(dc.heads == nemochonk::dsa::kNano.heads && dc.dim == nemochonk::dsa::kNano.dim &&
                  dc.topk == nemochonk::dsa::kNano.topk && dc.eps == nemochonk::dsa::kNano.eps,
              "nano indexer is not the kernels' kNano");
        CHECK(std::fabs(dc.scale() - 1.0f / std::sqrt(512.0f)) < 1e-9f, "nano indexer scale %g",
              (double)dc.scale());
        const nemochonk::mqa::Config mc = mqa_config(g);
        CHECK(mc.heads == nemochonk::mqa::kMqaNano.heads && mc.dim == nemochonk::mqa::kMqaNano.dim &&
                  mc.topk == nemochonk::mqa::kMqaNano.topk && mc.scale == nemochonk::mqa::kMqaNano.scale,
              "nano mqa is not the kernels' kMqaNano");
        CHECK(mc.scale == 0.0625f && nemochonk::mqa::mqa_scale(256) == 0.0625f, "mqa_scale(256) %g",
              (double)nemochonk::mqa::mqa_scale(256));
    }

    // ---- Flash at its real geometry: 40 heads, 28,160 channels, the -20 floor, indexer 8 x 128, 32 heads
    {
        const Geometry g = geometry_from_meta(flash_real_meta(), "nemochonk");
        const nemochonk::kernels::GdpShapes sh = gdp_shapes(g);
        CHECK(sh.d == 128 && sh.h == 40 && sh.v == 64 && sh.r == 3 && sh.conv == 4,
              "flash gdp %ld %ld %ld %ld %ld", (long)sh.d, (long)sh.h, (long)sh.v, (long)sh.r, (long)sh.conv);
        CHECK(sh.h == nemochonk::kernels::kGdpFlash.h && sh.d == nemochonk::kernels::kGdpFlash.d && sh.v == nemochonk::kernels::kGdpFlash.v &&
                  sh.r == nemochonk::kernels::kGdpFlash.r && sh.conv == nemochonk::kernels::kGdpFlash.conv,
              "flash gdp is not the kernels' kGdpFlash");
        // the plan's 4F / N0.3: conv channels = q + k + v widths, 40 * (128 + 3 * (128 + 64)) = 28,160
        CHECK(gdp_channels(sh) == 28160 && gdp_channels(sh) == g.gdp_channels(), "flash channels %ld",
              (long)gdp_channels(sh));
        CHECK(sh.h * sh.d == 5120 && sh.r * sh.h * sh.d == 15360 && sh.r * sh.h * sh.v == 7680,
              "flash q / k / v widths %ld %ld %ld", (long)(sh.h * sh.d), (long)(sh.r * sh.h * sh.d),
              (long)(sh.r * sh.h * sh.v));
        const auto fl = decay_floor(g);
        CHECK(g.has_decay_min && fl.second && fl.first == -20.0, "flash floor %g %d", fl.first, (int)fl.second);
        const nemochonk::dsa::Config dc = dsa_config(g);
        CHECK(dc.heads == nemochonk::dsa::kFlash.heads && dc.dim == nemochonk::dsa::kFlash.dim &&
                  dc.topk == nemochonk::dsa::kFlash.topk && dc.eps == nemochonk::dsa::kFlash.eps,
              "flash indexer is not the kernels' kFlash");
        // the plan's 4F / N0.5: 8 x 128, scale 1 / sqrt(1024) - not Nano's 1 / sqrt(512)
        CHECK(std::fabs(dc.scale() - 1.0f / std::sqrt(1024.0f)) < 1e-9f, "flash indexer scale %g",
              (double)dc.scale());
        CHECK(dc.scale() != nemochonk::dsa::kNano.scale(), "the indexer's scale did not move with the config");
        const nemochonk::mqa::Config mc = mqa_config(g);
        CHECK(mc.heads == nemochonk::mqa::kMqaFlash.heads && mc.dim == nemochonk::mqa::kMqaFlash.dim &&
                  mc.topk == nemochonk::mqa::kMqaFlash.topk && mc.scale == nemochonk::mqa::kMqaFlash.scale,
              "flash mqa is not the kernels' kMqaFlash");
        CHECK(mc.heads == 32 && mc.dim == 256 && mc.scale == 0.0625f, "flash mqa %d %d %g", mc.heads, mc.dim,
              (double)mc.scale);
        // the attention layers' state counts follow the file's DSA blocks (12 trunk + the MTP)
        CHECK(g.n_dsa() + (g.has_mtp ? 1 : 0) == nemochonk::dsa::kAttnLayersFlash, "flash attention layers %d",
              g.n_dsa() + (g.has_mtp ? 1 : 0));
    }

    // ---- Flash at the tiny fixture's dimensions (the F1 / F2 fixture): the block map is Flash's, the
    // shapes are the fixture's - the two are read independently, and the fixture carries no 40 heads
    {
        const Geometry g = geometry_from_meta(flash_meta(), "nemochonk");
        const nemochonk::kernels::GdpShapes sh = gdp_shapes(g);
        CHECK(gdp_channels(sh) == 1408 && sh.h == 2, "flash-fixture channels %ld", (long)gdp_channels(sh));
        const auto fl = decay_floor(g);
        CHECK(fl.second && fl.first == -20.0, "flash-fixture floor %g %d", fl.first, (int)fl.second);
        const nemochonk::dsa::Config dc = dsa_config(g);
        CHECK(dc.heads == 4 && dc.dim == 32, "flash-fixture indexer %d %d", dc.heads, dc.dim);
        const nemochonk::mqa::Config mc = mqa_config(g);
        CHECK(mc.heads == 4 && mc.dim == 64, "flash-fixture mqa %d %d", mc.heads, mc.dim);
    }
    std::printf("layer shapes: nano 24 heads / 16896 ch / no floor / 4x128 / 16 heads, "
                "flash 40 heads / 28160 ch / -20 floor / 8x128 / 32 heads\n");
}

static void refusals() {
    Geometry g = geometry_from_meta(nano_meta(), "nemochonk");
    g.num_householder = 4;
    CHECK_THROWS(validate_geometry(g), "update count", "householder 4");
    g = geometry_from_meta(nano_meta(), "nemochonk");
    g.relu2_clamp_scale = 8;
    CHECK_THROWS(validate_geometry(g), "update count", "scale 8");
    g = geometry_from_meta(nano_meta(), "nemochonk");
    g.head_dim = 48;
    CHECK_THROWS(validate_geometry(g), "multiples of 32", "head_dim 48");
    CHECK_THROWS(quant_for("BOGUS"), "unknown quant", "bogus quant");
    CHECK(quant_for("IQ2_M").estimate && quant_for("IQ2_M").bytes(6291456) == 2162688, "IQ2_M estimate");
    CHECK(quant_for("MXFP4").bytes(3145728) == 1671168, "MXFP4 matrix");
    CHECK(quant_for("IQ3_S").bytes(3145728) == 1351680, "IQ3_S matrix");
    CHECK_THROWS(geometry_from_meta([]() {
                     auto m = nano_meta();
                     m["general.architecture"] = str("qwen4exp");
                     return m;
                 }(),
                 "nemochonk"),
                 "requires 'nemochonk'", "wrong architecture");
    CHECK_THROWS(build_expert_index([]() {
                     Loaded L;
                     L.metadata_only = true;
                     return L;
                 }()),
                 "metadata-only", "index of a metadata-only file");
}

int main() {
    tiny_blk();
    tiny_mixed();
    tiny_orig();
    nano();
    flash();
    flash_describe();
    layer_shapes();
    refusals();
    std::printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}