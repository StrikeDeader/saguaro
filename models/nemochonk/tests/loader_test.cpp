// N0.2's loader test: the tiny fixtures through both name maps, the nano geometry from metadata at the
// plan's section 3/6 numbers (the binding test), the refusals, and the sidecar expert index. CPU only.
#include "nemochonk/loader/gguf_loader.hpp"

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
    refusals();
    std::printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}