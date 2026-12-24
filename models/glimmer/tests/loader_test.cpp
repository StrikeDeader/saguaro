// GL0.2's loader test: the tiny + slice fixtures through the loader and the pack, the real geometry from
// metadata at the plan's section 3 numbers (the binding table test), the mmproj locate/size-check, the
// unsupported-type lines (D-054) and the refusals. CPU only.
#include "glimmer/loader/gguf_loader.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace glimmer::loader;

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

#ifndef GLIMMER_FIXTURE_DIR
#define GLIMMER_FIXTURE_DIR ""
#endif
static std::string fixture(const std::string& f) {
    return std::string(GLIMMER_FIXTURE_DIR) + "/" + f;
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

// ---- metadata builders (the nano_meta pattern of nemochonk's loader test)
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
static maya::MetaValue boolarr(const std::vector<bool>& v) {
    maya::MetaValue m;
    m.type = maya::MetaType::ARRAY;
    m.elem = maya::MetaType::BOOL;
    m.count = v.size();
    for (bool b : v) {
        maya::MetaValue e;
        e.type = maya::MetaType::BOOL;
        e.u = b ? 1 : 0;
        m.items.push_back(e);
    }
    return m;
}
static maya::MetaValue i32arr(const std::vector<int64_t>& v) {
    maya::MetaValue m;
    m.type = maya::MetaType::ARRAY;
    m.elem = maya::MetaType::I32;
    m.count = v.size();
    for (int64_t x : v) {
        maya::MetaValue e;
        e.type = maya::MetaType::I32;
        e.u = (uint64_t)x;
        m.items.push_back(e);
    }
    return m;
}

// the real 30B's hparams (PLAN-glimmer section 1/3: 52 layers [local, local, local, global] x 13, window
// 2048, theta 500K, 32 Q / 2 K/V heads of 128, SwiGLU 19,968, 202,048 tokens, 1M context, softcap 20,
// logit_scale 0.19612)
static std::map<std::string, maya::MetaValue> real_glimmer_meta() {
    std::map<std::string, maya::MetaValue> m;
    const std::string p = "muse-glimmer.";
    m["general.architecture"] = str("muse-glimmer");
    m["general.name"] = str("Muse Glimmer 1.5 30B (test)");
    m[p + "vocab_size"] = u32(202048);
    m[p + "context_length"] = u32(1048576);
    m[p + "embedding_length"] = u32(6656);
    m[p + "block_count"] = u32(52);
    m[p + "feed_forward_length"] = u32(19968);
    m[p + "attention.head_count"] = u32(32);
    m[p + "attention.head_count_kv"] = u32(2);
    m[p + "attention.key_length"] = u32(128);
    m[p + "attention.value_length"] = u32(128);
    m[p + "attention.layer_norm_rms_epsilon"] = f32v(1e-5);
    m[p + "rope.freq_base"] = f32v(500000);
    m[p + "rope.freq_base_swa"] = f32v(500000);
    m[p + "rope.dimension_count"] = u32(128);
    m[p + "attention.sliding_window"] = u32(2048);
    std::vector<bool> pat;
    for (int i = 0; i < 52; ++i) pat.push_back(i % 4 != 3);
    m[p + "attention.sliding_window_pattern"] = boolarr(pat);
    m[p + "final_logit_softcapping"] = f32v(20);
    m[p + "logit_scale"] = f32v(0.1961161345243454);
    return m;
}

// the real drafter's hparams (5 layers, 32 Q / 8 K/V heads of 128, taps [2, 14, 26, 38, 50], block 16,
// conv kernel 2 group 16, selector rank 256 top-k 16)
static std::map<std::string, maya::MetaValue> real_dflash_meta() {
    std::map<std::string, maya::MetaValue> m;
    const std::string p = "dflash.";
    m["general.architecture"] = str("dflash");
    m["general.name"] = str("Muse Glimmer 1.5 DFlash2 (test)");
    m[p + "vocab_size"] = u32(202048);
    m[p + "context_length"] = u32(1048576);
    m[p + "embedding_length"] = u32(6656);
    m[p + "block_count"] = u32(5);
    m[p + "feed_forward_length"] = u32(19968);
    m[p + "attention.head_count"] = u32(32);
    m[p + "attention.head_count_kv"] = u32(8);
    m[p + "attention.key_length"] = u32(128);
    m[p + "attention.layer_norm_rms_epsilon"] = f32v(1e-5);
    m[p + "rope.freq_base"] = f32v(500000);
    m[p + "attention.sliding_window"] = u32(2048);
    m[p + "attention.causal"] = boolv(false);
    m[p + "block_size"] = u32(16);
    m[p + "conv_kernel_size"] = u32(2);
    m[p + "conv_group_size"] = u32(16);
    m[p + "selector_rank"] = u32(256);
    m[p + "selector_top_k"] = u32(16);
    m[p + "target_layers"] = i32arr({2, 14, 26, 38, 50});
    m[p + "attention.sliding_window_pattern"] = boolarr({true, true, true, true, true});
    return m;
}

// the published Q4_K file's per-tensor types: the norms F32, the drafter's conv + selector BF16, the rest Q4_K
static std::map<std::string, std::string> real_types(const std::vector<Spec>& sp, bool drafter) {
    static const std::set<std::string> bf16 = {"attn_conv_base",
                                               "attn_conv_proj.weight",
                                               "ffn_conv_base",
                                               "ffn_conv_proj.weight",
                                               "selector_hidden.weight",
                                               "selector_predecessor.weight",
                                               "selector_successor.weight"};
    std::map<std::string, std::string> t;
    for (const Spec& s : sp) {
        std::string tn = "Q4_K";
        if (ends_with(s.kind, "_norm.weight")) tn = "F32";
        else if (drafter && bf16.count(s.kind)) tn = "BF16";
        t[s.name()] = tn;
    }
    return t;
}

// ---- the tiny trunk (tools/glimmer/geometry.py's GLIMMER_PARAMS): 4 layers = 3 local + 1 global
static void tiny_trunk() {
    const ModelFile m = load_model(fixture("tiny-glimmer.gguf"));
    const Geometry& g = m.geo;
    CHECK(g.n_layer == 4 && g.n_local() == 3 && g.n_global() == 1, "layers %ld %ld %ld", (long)g.n_layer,
          (long)g.n_local(), (long)g.n_global());
    CHECK(g.is_swa.size() == 4 && g.is_swa[0] && g.is_swa[1] && g.is_swa[2] && !g.is_swa[3], "pattern");
    CHECK(g.global_layers() == std::vector<int64_t>({3}), "global ids");
    CHECK(g.embd == 128 && g.vocab == 256 && g.context == 4096 && g.ffn == 256, "dims");
    CHECK(g.n_head == 2 && g.n_kv == 1 && g.head_dim == 64 && g.rope_dim == 64, "heads");
    CHECK(g.window == 2048 && std::fabs(g.freq_base - 500000) < 1e-6 && std::fabs(g.freq_base_swa - 500000) < 1e-6,
          "rope/window");
    CHECK(std::fabs(g.logit_scale - 0.1961161345243454) < 1e-9, "logit_scale %g", g.logit_scale);
    CHECK(std::fabs(g.softcap - 20) < 1e-9 && std::fabs(g.norm_eps - 1e-5) < 1e-11 &&
              std::fabs(g.post_eps - 1e-8) < 1e-15,
          "softcap/eps");
    CHECK(m.L.tensors.size() == 59, "tensors %zu", m.L.tensors.size());
    CHECK(m.L.dominant == "F32", "dominant %s", m.L.dominant.c_str());
    CHECK(m.L.quant_bytes.size() == 1 && m.L.quant_bytes.at("F32") == 2894336, "quant bytes");
    const ModelSpec s = describe(g, quant_for("F32"), &m.L.tensor_types, nullptr, Quant{}, nullptr);
    // F32 tiny: 723,456 B a layer, head + embedding 131,072, on-card 3,024,896
    CHECK(s.per_layer == 657920, "per_layer %ld", (long)s.per_layer);
    CHECK(s.head_bytes == 131072 && s.embedding_bytes == 131072 && s.output_norm_bytes == 512, "head/embd/norm");
    CHECK(s.on_card == 2762752 && s.file_total == 2894336, "on_card %ld total %ld", (long)s.on_card,
          (long)s.file_total);
    // the K/V table at the tiny geometry: 1 global layer, hd 64, 1 K/V head
    CHECK(s.kv_global_int4 == 80 && s.kv_global_int8 == 132 && s.kv_global_fp16 == 256, "kv global");
    CHECK(s.kv_local_per_token == 768 && s.kv_local_fixed == 1585152, "kv local %ld %ld", (long)s.kv_local_per_token,
          (long)s.kv_local_fixed);
    CHECK(s.answer_reserve == 32768 && s.det == "E1" && s.reasoning_default == "xhigh", "policy");
    Pack p;
    p.model.path = "tiny-glimmer.gguf";
    const std::string j = to_json(s, p);
    CHECK(j.find("\"answer_reserve\": 32768") != std::string::npos, "json reserve");
    CHECK(j.find("\"default\": \"int4\"") != std::string::npos, "json kv default");
    CHECK(j.find("\"turbo\": {}") != std::string::npos, "json turbo");
    CHECK(j.find("\"reasoning_default\": \"xhigh\"") != std::string::npos, "json reasoning");
}

static void tiny_drafter() {
    const DrafterFile d = load_drafter(fixture("tiny-dflash.gguf"));
    const DFlashGeometry& g = d.geo;
    CHECK(g.n_layer == 2 && g.embd == 128 && g.ffn == 256 && g.vocab == 256, "dims");
    CHECK(g.n_head == 2 && g.n_kv == 1 && g.head_dim == 64, "heads");
    CHECK(g.target_layers == std::vector<int64_t>({1, 2}), "taps");
    CHECK(g.block_size == 16 && g.conv_kernel == 2 && g.conv_group == 16, "block/conv");
    CHECK(g.selector_rank == 64 && g.selector_top_k == 10 && !g.causal, "selector/causal");
    CHECK(g.conv_groups() == 8 && g.conv_projected() == 32, "conv geometry");
    CHECK(g.window == 2048 && g.is_swa.size() == 2 && g.is_swa[0] && g.is_swa[1], "window/pattern");
    CHECK(d.L.tensors.size() == 36, "tensors %zu", d.L.tensors.size());
    CHECK(d.L.dominant == "F32", "dominant %s", d.L.dominant.c_str());
    validate_taps(g, 4);
    CHECK_THROWS(validate_taps(g, 2), "past the trunk's", "tap past a 2-layer trunk");
    // the derivation the published drafter's header needs (it carries no dflash.vocab_size): the tiny
    // fixture's selector_predecessor.weight [64, 256] carries rank 64, so the vocab derives to 256
    {
        const LoadedFile f = open_file(fixture("tiny-dflash.gguf"));
        CHECK(derive_dflash_vocab(*f.file, d.geo) == 256, "derive vocab from the selector tensor");
    }
}

// ---- the 2-block slice of the tiny trunk: block_count 2, the pattern subset, 31 tensors
static void slice() {
    const ModelFile m = load_model(fixture("tiny-glimmer.slice.gguf"));
    CHECK(m.geo.n_layer == 2 && m.geo.n_local() == 2 && m.geo.n_global() == 0, "slice layers");
    CHECK(m.L.tensors.size() == 31, "slice tensors %zu", m.L.tensors.size());
    CHECK(m.L.file->find("blk.0.attn_norm.weight") != nullptr, "blk.0");
    CHECK(m.L.file->find("blk.1.attn_norm.weight") != nullptr, "blk.1");
    CHECK(m.L.file->find("blk.2.attn_norm.weight") == nullptr, "blk.2 gone");
    CHECK(m.L.file->find("token_embd.weight") != nullptr && m.L.file->find("output.weight") != nullptr,
          "globals kept");
    const ModelSpec s = describe(m.geo, quant_for("F32"), &m.L.tensor_types, nullptr, Quant{}, nullptr);
    CHECK(s.per_layer == 657920 && s.on_card == 1446912, "slice bytes %ld %ld", (long)s.per_layer, (long)s.on_card);
    CHECK(s.kv_global_int4 == 0 && s.kv_global_int8 == 0, "slice kv global");
}

// ---- the pack: the drafter located beside the model by name, the mmproj absent in the fixture dir
static void pack() {
    const Pack p = load_pack(fixture("tiny-glimmer.gguf"), "", "");
    CHECK(p.has_drafter, "drafter located");
    CHECK(ends_with(p.drafter.path, "tiny-dflash.gguf"), "drafter path %s", p.drafter.path.c_str());
    CHECK(!p.mmproj.present, "no mmproj");
    const ModelSpec s = describe(p.geo, quant_for(p.model.dominant), &p.model.tensor_types,
                                 p.has_drafter ? &p.dgeo : nullptr, quant_for(p.drafter.dominant),
                                 &p.drafter.tensor_types);
    CHECK(s.has_drafter, "spec drafter");
    CHECK(s.drafter_total == 1552384, "drafter total %ld", (long)s.drafter_total);
    CHECK(s.drafter_kv_per_token == 512 && s.drafter_kv_fixed == 1048576, "drafter kv %ld %ld",
          (long)s.drafter_kv_per_token, (long)s.drafter_kv_fixed);
    CHECK(s.drafter_taps_bytes == 512, "drafter taps %ld", (long)s.drafter_taps_bytes);
    const std::string j = to_json(s, p);
    CHECK(j.find("\"drafter\": null") == std::string::npos, "json drafter present");
    CHECK(j.find("\"mmproj\": null") != std::string::npos, "json mmproj null");
}

// ---- the mmproj: located by name, size-checked (magic + version + bytes), never loaded; a bad file refused
static void mmproj() {
    const std::filesystem::path dir = std::filesystem::current_path() / "gl02-mmproj-test";
    std::filesystem::create_directories(dir);
    {
        std::ofstream ok(dir / "mmproj-a.gguf", std::ios::binary);
        const uint32_t head[3] = {0x46554747u, 3, 0};
        ok.write(reinterpret_cast<const char*>(head), sizeof head);
        char pad[84] = {};
        ok.write(pad, sizeof pad);
    }
    {
        std::ofstream bad(dir / "mmproj-z.gguf", std::ios::binary);
        bad.write("NOTAGGUFXXXX", 12);
    }
    CHECK(locate_pack_file(dir.string(), "mmproj").ends_with("mmproj-a.gguf"), "locate mmproj");
    const MmprojInfo m = size_check_gguf((dir / "mmproj-a.gguf").string());
    CHECK(m.present && m.bytes == 96, "mmproj bytes %lu", (unsigned long)m.bytes);
    CHECK_THROWS(size_check_gguf((dir / "mmproj-z.gguf").string()), "not a GGUF", "bad mmproj");
    const Pack p = load_pack(fixture("tiny-glimmer.gguf"), "", (dir / "mmproj-a.gguf").string());
    CHECK(p.mmproj.present && p.mmproj.bytes == 96, "pack mmproj");
    std::filesystem::remove_all(dir);
}

// ---- the real geometry from metadata: the plan's section 3 table (the binding test)
static void real_table() {
    const Geometry g = geometry_from_meta(real_glimmer_meta());
    validate_geometry(g);
    CHECK(g.n_layer == 52 && g.n_local() == 39 && g.n_global() == 13, "layers %ld %ld %ld", (long)g.n_layer,
          (long)g.n_local(), (long)g.n_global());
    const std::vector<int64_t> ids = g.global_layers();
    CHECK(ids.size() == 13 && ids.front() == 3 && ids.back() == 51 && ids[1] == 7, "global ids");
    const DFlashGeometry d = dflash_geometry_from_meta(real_dflash_meta());
    validate_dflash_geometry(d);
    validate_taps(d, g.n_layer);

    const std::vector<Spec> sp = main_specs(g);
    CHECK(sp.size() == 731, "main specs %zu", sp.size());
    const std::map<std::string, std::string> types = real_types(sp, false);
    const std::map<std::string, std::string> dtypes = real_types(dflash_specs(d), true);
    const ModelSpec s = describe(g, quant_for("Q4_K"), &types, &d, quant_for("Q4_K"), &dtypes);
    // PLAN section 3: 272.3 MB a layer, head + embedding 756 MB, 13.89 GiB on the card
    CHECK(s.per_layer == 272311296, "per_layer %ld", (long)s.per_layer);
    CHECK(s.head_bytes == 756467712 && s.embedding_bytes == 756467712, "head/embd %ld %ld", (long)s.head_bytes,
          (long)s.embedding_bytes);
    CHECK(s.output_norm_bytes == 26624, "output_norm %ld", (long)s.output_norm_bytes);
    CHECK(s.on_card == 14916655104, "on_card %ld", (long)s.on_card);
    CHECK(std::llround(s.on_card / (double)(1ULL << 30) * 100) == 1389, "on_card_gib %.4f", s.on_card_gib);
    CHECK(s.file_total == 15673149440, "file_total %ld", (long)s.file_total);
    // the K/V table: 4,160 INT4 / 6,760 INT8 / 13,312 FP16 a token; the 39,936 + 82 MB local ring;
    // the drafter's 20,480 + 42 MB ring and its 5 x 6656 FP16 taps
    CHECK(s.kv_global_int4 == 4160 && s.kv_global_int8 == 6760 && s.kv_global_fp16 == 13312, "kv global %ld %ld %ld",
          (long)s.kv_global_int4, (long)s.kv_global_int8, (long)s.kv_global_fp16);
    CHECK(s.kv_local_per_token == 39936 && s.kv_local_fixed == 82427904, "kv local %ld %ld",
          (long)s.kv_local_per_token, (long)s.kv_local_fixed);
    CHECK(s.drafter_kv_per_token == 20480 && s.drafter_kv_fixed == 41943040, "drafter kv %ld %ld",
          (long)s.drafter_kv_per_token, (long)s.drafter_kv_fixed);
    CHECK(s.drafter_taps_bytes == 66560, "drafter taps %ld", (long)s.drafter_taps_bytes);
    // the drafter's published bytes: 1.87 GB (1.74 GiB)
    CHECK(s.drafter_total == 1870369792, "drafter total %ld", (long)s.drafter_total);
    CHECK(std::llround(s.drafter_total / (double)(1ULL << 30) * 100) == 174, "drafter GiB %.4f",
          s.drafter_total / (double)(1ULL << 30));
    // the uniform estimate (no per-tensor types): the norms at the dense quant's bits, rounded at the end
    const ModelSpec u = describe(g, quant_for("Q4_K"), nullptr, nullptr, Quant{}, nullptr);
    CHECK(u.per_layer == 272218896, "uniform per_layer %ld", (long)u.per_layer);
    CHECK(u.head_bytes == 756467712 && u.output_norm_bytes == 3744, "uniform head/norm");
    // the JSON carries the policy the plan fixes
    Pack p;
    p.model.path = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
    const std::string j = to_json(s, p);
    CHECK(j.find("\"bytes_per_token\": {\"int4\": 4160, \"int8\": 6760, \"fp16\": 13312}") != std::string::npos,
          "json kv");
    CHECK(j.find("\"default\": \"int4\"") != std::string::npos, "json default");
    CHECK(j.find("\"fixed_bytes\": 82427904") != std::string::npos, "json ring");
    CHECK(j.find("\"bytes_per_pending_position\": 66560") != std::string::npos, "json taps");
    CHECK(j.find("\"turbo\": {}") != std::string::npos, "json turbo");
    CHECK(j.find("\"answer_reserve\": 32768") != std::string::npos, "json reserve");
    CHECK(j.find("\"det\": \"E1\"") != std::string::npos, "json det");
}

// ---- the unsupported-type lines (D-054): named, one line each; the published types map
static void type_lines() {
    CHECK(unsupported_type_line(12, "blk.0.ffn_gate.weight").empty(), "Q4_K maps");
    CHECK(unsupported_type_line(14, "x").empty(), "Q6_K maps");
    CHECK(unsupported_type_line(8, "x").empty(), "Q8_0 maps");
    CHECK(unsupported_type_line(30, "x").empty(), "BF16 maps");
    CHECK(unsupported_type_line(1, "x").empty(), "F16 maps");
    CHECK(unsupported_type_line(0, "x").empty(), "F32 maps");
    CHECK(unsupported_type_line(16, "x").empty(), "IQ2_XXS maps");
    CHECK(unsupported_type_line(17, "x").empty(), "IQ2_XS maps");
    CHECK(unsupported_type_line(22, "x").empty(), "IQ2_S maps");
    CHECK(unsupported_type_line(18, "x").empty(), "IQ3_XXS maps");
    CHECK(unsupported_type_line(21, "x").empty(), "IQ3_S maps");
    CHECK(unsupported_type_line(23, "x").empty(), "IQ4_XS maps");
    CHECK(unsupported_type_line(20, "x").empty(), "IQ4_NL maps");
    CHECK(unsupported_type_line(10, "x").empty(), "Q2_K maps");
    CHECK(unsupported_type_line(11, "x").empty(), "Q3_K maps");
    CHECK(unsupported_type_line(13, "x").empty(), "Q5_K maps");
    const std::string iq1m = unsupported_type_line(29, "blk.0.attn_q.weight");
    CHECK(iq1m.find("blk.0.attn_q.weight") != std::string::npos && iq1m.find("ggml id 29") != std::string::npos,
          "IQ1_M line (geometry but no name): %s", iq1m.c_str());
    const std::string iq1 = unsupported_type_line(19, "blk.3.ffn_down.weight");
    CHECK(iq1.find("blk.3.ffn_down.weight") != std::string::npos && iq1.find("IQ1_S") != std::string::npos,
          "IQ1_S line: %s", iq1.c_str());
    const std::string q8k = unsupported_type_line(15, "blk.0.attn_q.weight");
    CHECK(q8k.find("blk.0.attn_q.weight") != std::string::npos && q8k.find("Q8_K") != std::string::npos,
          "Q8_K line: %s", q8k.c_str());
    const std::string unk = unsupported_type_line(99, "blk.0.attn_q.weight");
    CHECK(unk.find("ggml id 99") != std::string::npos, "unknown id line: %s", unk.c_str());
    CHECK(quant_for("Q4_K").bytes(256) == 144 && quant_for("Q4_K").bytes(255) == 0, "Q4_K geometry");
    CHECK(quant_for("Q6_K").bytes(256) == 210 && quant_for("Q8_0").bytes(32) == 34, "Q6_K/Q8_0 geometry");
    CHECK_THROWS(quant_for("BOGUS"), "unknown quant", "bogus quant");
}

static void refusals() {
    auto bad_arch = real_glimmer_meta();
    bad_arch["general.architecture"] = str("qwen4exp");
    CHECK_THROWS(geometry_from_meta(bad_arch), "requires 'muse-glimmer'", "wrong architecture");
    auto short_pat = real_glimmer_meta();
    std::vector<bool> pat(51);
    for (int i = 0; i < 51; ++i) pat[i] = i % 4 != 3;
    short_pat["muse-glimmer.attention.sliding_window_pattern"] = boolarr(pat);
    CHECK_THROWS(geometry_from_meta(short_pat), "entries, block_count", "pattern length");
    Geometry g = geometry_from_meta(real_glimmer_meta());
    g.head_dim = 48;
    CHECK_THROWS(validate_geometry(g), "multiple of 32", "head_dim 48");
    g = geometry_from_meta(real_glimmer_meta());
    g.rope_dim = 64;
    CHECK_THROWS(validate_geometry(g), "full head dim", "rope_dim");
    g = geometry_from_meta(real_glimmer_meta());
    g.n_head = 33;
    CHECK_THROWS(validate_geometry(g), "do not divide", "heads divide");
    g = geometry_from_meta(real_glimmer_meta());
    g.window = 0;
    CHECK_THROWS(validate_geometry(g), "must be positive", "window 0");
    g = geometry_from_meta(real_glimmer_meta());
    g.is_swa.assign(52, 0);
    CHECK_THROWS(validate_geometry(g), "at least one local", "all-global");
    g = geometry_from_meta(real_glimmer_meta());
    g.norm_eps = 0;
    CHECK_THROWS(validate_geometry(g), "not usable", "eps 0");
    DFlashGeometry d = dflash_geometry_from_meta(real_dflash_meta());
    d.selector_top_k = 90;
    CHECK_THROWS(validate_dflash_geometry(d), "top_k*(top_k+1)", "selector top-k");
    d = dflash_geometry_from_meta(real_dflash_meta());
    d.conv_group = 5;
    CHECK_THROWS(validate_dflash_geometry(d), "does not divide embd", "conv group");
    d = dflash_geometry_from_meta(real_dflash_meta());
    d.target_layers.clear();
    CHECK_THROWS(validate_dflash_geometry(d), "no target_layers", "no taps");
    d = dflash_geometry_from_meta(real_dflash_meta());
    d.target_layers[2] = -1;
    CHECK_THROWS(validate_dflash_geometry(d), "negative", "negative tap");
    auto bad_dflash = real_dflash_meta();
    bad_dflash["general.architecture"] = str("muse-glimmer");
    CHECK_THROWS(dflash_geometry_from_meta(bad_dflash), "requires 'dflash'", "drafter arch");
    // the published drafter's header has no vocab key: it parses to 0 and load_drafter derives it; a key
    // that is there but not an integer stays a refusal
    auto no_vocab = real_dflash_meta();
    no_vocab.erase("dflash.vocab_size");
    CHECK(dflash_geometry_from_meta(no_vocab).vocab == 0, "drafter without a vocab key parses to 0");
    auto str_vocab = real_dflash_meta();
    str_vocab["dflash.vocab_size"] = str("lots");
    CHECK_THROWS(dflash_geometry_from_meta(str_vocab), "dflash.vocab_size", "non-integer vocab");
    CHECK_THROWS(load_model(fixture("missing-no-such-file.gguf")), "cannot open", "missing file");
}

int main() {
    tiny_trunk();
    tiny_drafter();
    slice();
    pack();
    mmproj();
    real_table();
    type_lines();
    refusals();
    std::printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}