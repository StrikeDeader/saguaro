// models/mm3/tests/mm3_spec_test.cpp - the MiniMax-M3.1 declaration over a made-up small GGUF-style pack (6 layers, 8
// experts, 2 KB of names and a sparse file): geometry, state parts, placement, refusals, and the parts' runs as the
// engine's per-layer caches.  No GPU, no engine.
#include "mm3/mm3_runtime.hpp"
#include "mm3/mm3_spec.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

namespace sm = saguaro::model;
namespace fam = saguaro::model::mm3;

static int g_checks = 0, g_failures = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #c); \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

constexpr int kLayers = 6, kDense = 1, kExperts = 8, kDim = 256, kFf = 256, kVocab = 300;
constexpr int64_t kTrained = 65536;

// the pack: mm3.txt, tensors.txt, one file of zeros that holds every tensor
static std::string write_pack(const std::filesystem::path& dir, bool short_file = false) {
    std::filesystem::create_directories(dir);
    std::ofstream m(dir / "mm3.txt"), t(dir / "tensors.txt");
    std::string moe, sparse;
    for (int i = 0; i < kLayers; ++i) {
        moe += std::string(i ? "," : "") + (i < kDense ? "0" : "1");
        sparse += i ? ",1" : "1";
    }
    m << "hidden_size " << kDim << "\nnum_hidden_layers " << kLayers << "\nnum_attention_heads 64\nnum_key_value_heads 4\n"
      << "head_dim 128\nrotary_dim 64\nvocab_size " << kVocab << "\nnum_local_experts " << kExperts
      << "\nnum_experts_per_tok 4\nintermediate_size " << kFf << "\ndense_intermediate_size 512\nshared_intermediate_size 256\n"
      << "rope_theta 10000000.0\nrms_norm_eps 1e-06\nrouted_scaling_factor 2.0\nswiglu_alpha 1.702\nswiglu_limit 7.0\n"
      << "max_position_embeddings " << kTrained << "\nmoe_layer_freq " << moe
      << "\nsparse_attention_config.sparse_attention_freq " << sparse
      << "\nsparse_attention_config.sparse_num_index_heads 4\nsparse_attention_config.sparse_index_dim 128\n"
      << "sparse_attention_config.sparse_topk_blocks 16\nsparse_attention_config.sparse_block_size 128\n"
      << "sparse_attention_config.sparse_local_block 1\nbos_token_id 1\neos_token_id 2\nformat gguf\nquant_name tiny-mm3\n"
      << "model_dir " << dir.string() << "\n";
    uint64_t off = 0;
    t << "file 0 weights.bin\n";
    auto add = [&](const std::string& n, const char* ty, uint64_t bytes, int a, int b) {
        t << "t " << n << " " << ty << " 0 " << off << " " << bytes << " " << a;
        if (b) t << " " << b;
        t << "\n";
        off += bytes;
    };
    const uint64_t q8 = kDim / 32 * 34;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "language_model.model.layers." + std::to_string(l) + ".";
        add(p + "input_layernorm.weight", "F32", kDim * 4, kDim, 0);
        add(p + "self_attn.q_proj.weight", "Q8_0", 8192 * q8, 8192, kDim);
        add(p + "self_attn.index_q_proj.weight", "Q8_0", 512 * q8, 512, kDim);
        if (l < kDense) {
            add(p + "mlp.gate_proj.weight", "Q8_0", 512 * q8, 512, kDim);
            continue;
        }
        for (int e = 0; e < kExperts; ++e)
            for (const char* r : {"w1", "w3", "w2"})   // (the last layer's experts larger: the slot is the largest's)
                add(p + "block_sparse_moe.experts." + std::to_string(e) + "." + r + ".weight", "IQ2_XXS",
                    l == kLayers - 1 ? 20000 : 17000, kFf, kDim);
    }
    add("language_model.lm_head.weight", "Q8_0", (uint64_t) kVocab * q8, kVocab, kDim);
    std::ofstream(dir / "weights.bin").put(0);
    std::filesystem::resize_file(dir / "weights.bin", short_file ? off - 1 : off);
    return dir.string();
}

static sm::ModelConfig config(const std::string& pack, std::vector<int> devs) {
    sm::ModelConfig c;
    c.pack = pack;
    c.devices = std::move(devs);
    c.max_context = 8192;
    c.parallel = 2;
    for (int d : c.devices) {
        saguaro::exec::DeviceFact f;
        f.id = d;
        f.vram_bytes = 16ull << 30;
        f.numa_node = d / 2;
        c.topology.devices.push_back(f);
    }
    return c;
}

static void test_declaration(const std::string& pack) {
    const sm::ModelSpec s = fam::describe_family(config(pack, {0}));
    CHECK(s.info.family == "mm3" && s.info.name == "tiny-mm3" && s.info.layers == kLayers && s.info.vocab == kVocab);
    CHECK(s.info.trained_context == kTrained && s.answer_reserve == 32768);
    CHECK(!s.caps.kv_host_tier && !s.caps.images && s.caps.drafts.empty() && !s.vision);
    CHECK(s.state.size() == 5);
    uint64_t cell = 0;
    for (const sm::StatePart& p : s.state) {
        CHECK(p.blocks == kLayers && p.bytes_per_cell % p.blocks == 0 && p.fixed_bytes == 0 && p.dev == 0);
        cell += p.bytes_per_cell;
    }
    // (today's cache: K and V int8 with an F32 scale a row of 128, 4 KV heads, and a 128-value BF16 index key)
    CHECK(cell == (uint64_t) kLayers * (2 * 4 * (128 + 4) + 256));
    CHECK(s.placement && s.placement->devices.size() == 1 && s.placement->logits_dev == -1);
    const sm::DevicePlace& d = s.placement->devices[0];
    CHECK(d.cache_slot_bytes == 3 * ::mm3::up(20000));
    CHECK(d.cache_slots == (kLayers - kDense) * kExperts && d.cache_min_slots == kLayers - kDense);
    CHECK(s.experts.size() == (size_t) (kLayers - kDense) && s.experts[0].bytes_per_expert == 3 * ::mm3::up(17000));
    const uint64_t q8 = kDim / 32 * 34;
    CHECK(d.weight_bytes == kLayers * (kDim * 4 + (8192 + 512) * q8) + 512 * q8 + kVocab * q8 + kDim * 4);
}

static void test_placement(const std::string& pack) {
    const sm::ModelSpec one = fam::describe_family(config(pack, {0}));
    const sm::ModelSpec s = fam::describe_family(config(pack, {2, 3}));
    CHECK(s.placement && s.placement->devices.size() == 2 && s.state.size() == 10);
    if (!s.placement || s.placement->devices.size() != 2) return;
    const auto& d = s.placement->devices;
    CHECK(d[0].dev == 2 && d[1].dev == 3 && d[0].numa == 1);
    CHECK(d[0].layers.begin == 0 && d[0].layers.end == d[1].layers.begin && d[1].layers.end == kLayers);
    CHECK(d[0].weight_bytes + d[1].weight_bytes == one.placement->devices[0].weight_bytes);
    CHECK(d[0].cache_slots + d[1].cache_slots == one.placement->devices[0].cache_slots);
    uint64_t a = 0, b = 0;
    for (const auto& p : one.state) a += p.bytes_per_cell;
    std::set<std::string> names;
    for (size_t i = 0; i < s.state.size(); ++i) {
        b += s.state[i].bytes_per_cell;
        names.insert(s.state[i].name);
        CHECK(s.state[i].dev == (i < 5 ? 2 : 3));
    }
    CHECK(a == b && names.size() == 10);
    // a longer context: larger block-score buffers, the same weights
    sm::ModelConfig c = config(pack, {2, 3});
    c.max_context = 65536;
    const sm::ModelSpec l = fam::describe_family(c);
    CHECK(l.placement->devices[0].work_bytes > d[0].work_bytes);
}

static void test_refusals(const std::string& pack, const std::string& broken) {
    auto why = [](const sm::ModelConfig& c) {
        const sm::ModelSpec s = fam::describe_family(c);
        return s.placement && s.placement->devices.empty() && !s.placement->notes.empty() ? s.placement->notes.front() : std::string();
    };
    sm::ModelConfig c = config(pack, {0});
    CHECK(why(c).empty());
    c.parallel = 9;
    CHECK(why(c).find("at most 8 conversations") != std::string::npos);
    c = config(pack, {0});
    c.tp = 2;
    CHECK(why(c).find("tensor parallel") != std::string::npos);
    c = config(pack, {0});
    c.layout = "tp-stages";
    CHECK(why(c).find("no layout") != std::string::npos);
    c = config(pack, {0});
    c.topology.devices[0].cc_major = 6;
    CHECK(why(c).find("7.0") != std::string::npos);
    CHECK(why(config(pack, {0, 1, 2, 3, 4, 5, 6, 7})).find("name fewer cards") != std::string::npos);
    CHECK(why(config(broken, {0})).find("outside its file") != std::string::npos);
    CHECK(why(config(pack + "-none", {0})).find("mm3.txt") != std::string::npos);
}

static void test_caches(const std::string& pack) {
    const sm::ModelSpec s = fam::describe_family(config(pack, {0, 1}));
    constexpr int64_t kCells = 512;
    std::vector<std::vector<uint8_t>> mem;
    std::vector<sm::PartView> parts;
    for (const sm::StatePart& p : s.state) {
        mem.emplace_back((size_t) (p.bytes_per_cell * kCells));
        sm::PartView v;
        v.vram = {mem.back().data(), mem.back().size(), kCells, p.dev};
        parts.push_back(v);
    }
    std::vector<::mm3::HostKv> kv;
    std::string err;
    CHECK(fam::layer_caches(s, sm::KvView{parts}, kCells, kv, err) && kv.size() == (size_t) kLayers);
    // every layer's runs are filled whole with a mark of their own: no byte is missed and none is shared
    int mark = 0;
    const size_t rows = (size_t) kCells * 4;
    for (const ::mm3::HostKv& h : kv) {
        uint8_t* at[5] = {h.kc, h.ks, h.vc, h.vs, (uint8_t*) h.ic};
        const size_t n[5] = {rows * 128, rows * 4, rows * 128, rows * 4, (size_t) kCells * 256};
        for (int i = 0; i < 5; ++i) {
            CHECK(at[i] != nullptr);
            if (at[i] == nullptr) return;
            ++mark;
            bool clean = true;
            for (size_t b = 0; b < n[i]; ++b) clean &= at[i][b] == 0, at[i][b] = (uint8_t) mark;
            CHECK(clean);
        }
    }
    bool full = true;
    for (const auto& m : mem)
        for (uint8_t b : m) full &= b != 0;
    CHECK(full);
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, kCells + 1, kv, err) && err.find("does not hold") != std::string::npos);
    parts[3].split = 128;   // (a window: the older rows in host RAM - not served)
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, kCells, kv, err));
    parts.pop_back();
    CHECK(!fam::layer_caches(s, sm::KvView{parts}, 1, kv, err) && err.find("state parts") != std::string::npos);
}

static void test_registry(const std::string& pack) {
    fam::register_mm3();
    const sm::Family* f = sm::find_family("mm3");
    CHECK(f != nullptr);
    if (!f) return;
    const auto m = f->factory(config(pack, {0}));
    CHECK(m != nullptr);
    sm::ReadCtx ctx;
    const int32_t tok = 1;
    const sm::Status st = m->prefill(sm::SeqView{}, std::span<const int32_t>(&tok, 1), ctx);
    CHECK(!st.ok && st.message.rfind("mm3: ", 0) == 0);   // (unbound, or a build without the engine: by name)
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("mm3_spec_test." + std::to_string(std::filesystem::hash_value(std::filesystem::current_path())));
    std::filesystem::remove_all(dir);
    const std::string pack = write_pack(dir / "pack"), broken = write_pack(dir / "short", true);
    test_declaration(pack);
    test_placement(pack);
    test_refusals(pack, broken);
    test_caches(pack);
    test_registry(pack);
    std::filesystem::remove_all(dir);
    std::printf("mm3_spec_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
