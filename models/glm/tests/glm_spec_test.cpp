// models/glm/tests/glm_spec_test.cpp - the GLM family's declaration (PLAN-p7-glm-port-1 unit 1): the KV
// arithmetic (the engine's kv_rb / lat8_rec_bytes / pool rows re-derived), describe()'s ModelSpec (the state
// parts, the caps, the compiled answer_reserve, the scratch), the pack's GGUF geometry (fill_geometry on a
// synthetic header + a fixture GGUF file), and the family registry. CPU only: no GPU, no engine, no pack.
#include "glm/glm_spec.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>

using namespace saguaro::model;
namespace gs = saguaro::model::glm;

static int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

// ---- the KV row arithmetic (the engine's kv_rb / lat8_rec_bytes / the pool's rows) ---------------------------

static void test_rows() {
    gs::Geometry g;
    g.kv_lora = 512;
    g.idx_key = 128;
    g.idx_kpool = 4;
    // F16: the bare latent (kv_lora halves, the nope-only MLA), 2 bytes a value (glm_model.cu:978's F16 branch)
    g.kv_q8 = false;
    CHECK(gs::kv_row_bytes(g) == 1024);   // 512 * 2
    // q8: the latent int8 with a 1/16 scale (lat8_rec_bytes, glm_fast.hpp:268)
    g.kv_q8 = true;
    CHECK(gs::kv_row_bytes(g) == 544);    // 512 + 512/16 = 512 + 32
    // the engine's own arithmetic, recomputed here the way lat8_rec_bytes writes it
    auto engine_q8 = [](int kv_lora) { return (size_t) kv_lora + (size_t) kv_lora / 16; };
    for (int kl : {32, 64, 128, 256, 512, 1024}) {
        g.kv_lora = kl;
        g.kv_q8 = true;
        CHECK(gs::kv_row_bytes(g) == engine_q8(kl));
        g.kv_q8 = false;
        CHECK(gs::kv_row_bytes(g) == (size_t) kl * 2);
    }
    // the indexer's pooled keys: one idx_key x F32 row per completed group of idx_kpool positions,
    // rounded up (glm_pool_rows_start's row count, glm_memory.hpp:401; the F32 row glm_model.cu:2611)
    g.kv_lora = 512;
    g.idx_key = 128;
    g.idx_kpool = 4;
    CHECK(gs::pool_row_bytes(g) == 128);        // ceil(128 * 4 / 4)
    g.idx_kpool = 3;
    CHECK(gs::pool_row_bytes(g) == 171);        // ceil(512 / 3) = 171
    g.idx_key = 64;
    g.idx_kpool = 4;
    CHECK(gs::pool_row_bytes(g) == 64);         // ceil(64 * 4 / 4)
    // the per-position bytes over the DSA layers (the KDA layers' state is the rings' fixed part)
    g.idx_key = 128;
    g.idx_kpool = 4;
    g.layers = 4;
    g.head_kv = {64, 0, 64, 0};                 // 2 DSA, 2 KDA
    CHECK(g.dsa_layers() == 2);
    CHECK(g.recr_layers() == 2);
    CHECK(gs::kv_bytes_per_cell(g) == 2u * 1024u);
    CHECK(gs::indexer_bytes_per_cell(g) == 2u * 128u);
    // an empty geometry's rows are 0 (describe() stays total)
    CHECK(gs::kv_row_bytes(gs::Geometry{}) == 0);
    CHECK(gs::pool_row_bytes(gs::Geometry{}) == 0);
    CHECK(gs::kv_bytes_per_cell(gs::Geometry{}) == 0);
}

// ---- a fully sized geometry (a GLM-5.3-Flash shape: 45 trunk layers, 23 DSA + 22 KDA, 512's latent rows) -----

static gs::Geometry sized_geometry() {
    gs::Geometry g;
    g.family = "glm";
    g.architecture = "glm5-next";
    g.name = "GLM-5.3-Flash";
    g.trained_context = 0;   // the GGUF carries no context key (unit 1 leaves it 0)
    g.vocab = 154880;
    g.layers = 45;
    g.nextn = 1;
    g.n_embd = 4096;
    g.n_head = 64;
    g.kv_lora = 512;
    g.qk_nope = 256;
    g.v_head = 256;
    g.kda_head_dim = 128;
    g.d_conv = 4;
    g.idx_key = 128;
    g.idx_kpool = 4;
    g.idx_top_k = 2048;
    g.hc = 4;
    g.head_kv.assign(45, 0);
    for (int i = 0; i < 45; i += 2) g.head_kv[(size_t) i] = 64;   // 23 DSA layers (even), 22 KDA (odd)
    g.kv_q8 = false;
    g.n_experts = 288;
    g.experts_per_token = 8;
    g.n_ff_exp = 2048;
    g.n_shared = 1;
    g.dense_layers = 3;
    g.expert_bytes = 4300000;
    g.expert_quant = "Q4_K";
    g.expert_staging_bytes = 1024;
    g.weights_bytes_per_layer = 20000000;
    g.rings_fixed_bytes = 1234567;
    g.has_drafter = true;
    g.scratch_bytes_per_slot = 8192;
    g.vision = false;   // unit 1: the main GGUF declares none (the tower is the separate mmproj)
    g.vision_peak_bytes = 0;
    return g;
}

static void test_describe() {
    const gs::Geometry g = sized_geometry();
    CHECK(g.dsa_layers() == 23);
    CHECK(g.recr_layers() == 22);
    CHECK(g.d_inner() == 128 * 64);
    const ModelSpec s = gs::describe(g);

    CHECK(s.info.family == "glm");
    CHECK(s.info.architecture == "glm5-next");
    CHECK(s.info.name == "GLM-5.3-Flash");
    CHECK(s.info.vocab == 154880);
    CHECK(s.info.layers == 45);

    // the caps (ARCH 3; GLM's today): a read MAY run beside decode, a picture's tower the separate mmproj
    // (unit 1: none), the K/V host tier IS the conversation's latent rows, the two parallel shapes, the MTP drafts
    CHECK(s.caps.read_beside);
    CHECK(s.caps.keep_read);
    CHECK(s.caps.layer_pause);
    CHECK(!s.caps.images);          // unit 1: the main GGUF carries no vision tower
    CHECK(s.caps.kv_host_tier);     // the KV streaming's pinned host rows are the conversations'
    CHECK(s.caps.parallel.size() == 2);
    CHECK(s.caps.drafts.size() == 1 && s.caps.drafts[0] == DraftKind::mtp);
    CHECK(s.caps.turbo.empty());

    // the must / experts groups
    CHECK(s.must.size() == 1);
    CHECK(s.must[0].name == "dense");
    CHECK(s.must[0].bytes == 20000000u);
    CHECK(s.must[0].layers.begin == 0 && s.must[0].layers.end == 45);
    CHECK(s.experts.size() == 1);
    CHECK(s.experts[0].n == 288);
    CHECK(s.experts[0].bytes_per_expert == 4300000u);
    CHECK(s.experts[0].layers.begin == 3 && s.experts[0].layers.end == 45);
    CHECK(s.experts[0].staging_bytes == 1024u);

    // the state parts (DRAFT-3: the drafter's declared with the conversation's)
    CHECK(s.state.size() == 4);
    CHECK(s.state[0].name == "kv");
    CHECK(s.state[0].tiers == Tier::both);   // (the KV streaming: VRAM's ring + the host's every row)
    // 23 DSA layers x 1024 bytes a row (F16)
    CHECK(s.state[0].bytes_per_cell == 23u * 1024u);
    CHECK(s.state[0].fixed_bytes == 0);
    CHECK(s.state[1].name == "indexer");
    CHECK(s.state[1].tiers == Tier::vram);
    CHECK(s.state[1].bytes_per_cell == 23u * 128u);
    CHECK(s.state[2].name == "rings");
    CHECK(s.state[2].tiers == Tier::vram);   // (the engine allocates the rings' rows on the GPUs)
    CHECK(s.state[2].bytes_per_cell == 0);
    CHECK(s.state[2].fixed_bytes == 1234567u);
    CHECK(s.state[2].numa.node == -1);       // CTX-3a: the runtime places it on the device's node
    CHECK(s.state[3].name == "drafter");
    CHECK(s.state[3].tiers == Tier::vram);   // (the MTP block stands on the head's GPU alone)
    CHECK(s.state[3].bytes_per_cell == 1024u);   // (the block's own latent row of one position)
    CHECK(s.state[3].fixed_bytes == 0);

    // the scratch (the per-slot figure times the shape's slots)
    CHECK(s.scratch != nullptr);
    CHECK(s.scratch(StepShape{2, 3}) == 2u * 3u * 8192u);
    CHECK(s.scratch(StepShape{1, 1}) == 8192u);

    // no vision (unit 1) + the determinism class + the compiled answer_reserve (D-001; the table's row)
    CHECK(!s.vision.has_value());
    CHECK(s.det == DeterminismClass::E1);
    int64_t table_cells = 0;
    bool found = false;
    for (const saguaro::config::FamilyAnswerReserve& row : saguaro::config::kAnswerReserve) {
        if (std::string(row.family) == "glm") {
            table_cells = row.cells;
            found = true;
        }
    }
    CHECK(found);
    CHECK(s.answer_reserve == 32768);
    CHECK(s.answer_reserve == table_cells);   // the table's row is the source, never a retyped constant
}

static void test_describe_unsized_and_q8() {
    // an empty geometry: the shape is declared with zeros, no group without a layer range
    const ModelSpec empty = gs::describe(gs::Geometry{});
    CHECK(empty.state.size() == 3);   // kv, indexer, rings (no drafter: has_drafter false)
    CHECK(empty.state[0].bytes_per_cell == 0);
    CHECK(empty.must.empty());
    CHECK(empty.experts.empty());
    CHECK(!empty.vision.has_value());
    CHECK(empty.answer_reserve == 32768);

    // the q8 layout: the latent rows are lat8_rec_bytes' (the pool's rows are F32 either way)
    gs::Geometry g = sized_geometry();
    g.kv_q8 = true;
    const ModelSpec s = gs::describe(g);
    CHECK(s.state[0].bytes_per_cell == 23u * 544u);    // 23 * (512 + 512/16)
    CHECK(s.state[1].bytes_per_cell == 23u * 128u);    // the pooled keys stay F32
    CHECK(s.state[3].bytes_per_cell == 544u);

    // no drafter: the state is three parts (the MTP block absent)
    g = sized_geometry();
    g.has_drafter = false;
    g.nextn = 0;
    CHECK(gs::describe(g).state.size() == 3);
}

// ---- the answer_reserve (the compiled table; the fallback keeps describe() total) -----------------------------

static void test_answer_reserve() {
    CHECK(gs::answer_reserve_cells("glm") == 32768);
    CHECK(gs::answer_reserve_cells("nonexistent-family") == 32768);   // the fallback
}

// ---- the pack's GGUF geometry (fill_geometry on a synthetic header; the engine's from_gguf keys) ---------------

using Meta = std::map<std::string, maya::MetaValue>;

static maya::MetaValue u32(uint32_t x) {
    maya::MetaValue v;
    v.type = maya::MetaType::U32;
    v.u = x;
    return v;
}

static maya::MetaValue str(std::string s) {
    maya::MetaValue v;
    v.type = maya::MetaType::STRING;
    v.s = std::move(s);
    return v;
}

static maya::MetaValue hkv_array(const std::vector<uint32_t>& vals) {
    maya::MetaValue v;
    v.type = maya::MetaType::ARRAY;
    v.elem = maya::MetaType::U32;
    v.count = vals.size();
    for (uint32_t x : vals) v.items.push_back(u32(x));
    return v;
}

// The standard GLM header under a prefix: 45 trunk layers (block_count 46, nextn 1), 23 DSA (even layers'
// head_count_kv 64) + 22 KDA (odd's 0), the nope-MLA's 256/256 (the defaults), hc 4.
static Meta standard_meta(const std::string& arch, const std::string& p) {
    Meta m;
    m["general.architecture"] = str(arch);
    m[p + "embedding_length"] = u32(4096);
    m[p + "attention.head_count"] = u32(64);
    m[p + "attention.kv_lora_rank"] = u32(512);
    m[p + "kda.head_dim"] = u32(128);
    m[p + "ssm.conv_kernel"] = u32(4);
    m[p + "attention.indexer.key_length"] = u32(128);
    m[p + "attention.indexer.kpool"] = u32(4);
    m[p + "attention.indexer.top_k"] = u32(2048);
    m[p + "hyper_connection.count"] = u32(4);
    m[p + "expert_count"] = u32(288);
    m[p + "expert_used_count"] = u32(8);
    m[p + "expert_feed_forward_length"] = u32(2048);
    m[p + "leading_dense_block_count"] = u32(3);
    m[p + "vocab_size"] = u32(154880);
    m[p + "block_count"] = u32(46);
    m[p + "nextn_predict_layers"] = u32(1);
    std::vector<uint32_t> hkv(46);
    for (int i = 0; i < 46; ++i) hkv[(size_t) i] = (i % 2 == 0) ? 64u : 0u;
    m[p + "attention.head_count_kv"] = hkv_array(hkv);
    return m;   // (key_length_mla / value_length_mla absent -> the 256/256 defaults)
}

static void test_fill_geometry() {
    // the llama.cpp spelling
    {
        Meta m = standard_meta("glm5-next", "glm5-next.");
        gs::Geometry g;
        std::string err;
        CHECK(gs::fill_geometry(m, {}, g, err));
        CHECK(err.empty());
        CHECK(g.architecture == "glm5-next");
        CHECK(g.n_embd == 4096);
        CHECK(g.n_head == 64);
        CHECK(g.kv_lora == 512);
        CHECK(g.kda_head_dim == 128);
        CHECK(g.d_conv == 4);
        CHECK(g.idx_key == 128);
        CHECK(g.idx_kpool == 4);
        CHECK(g.idx_top_k == 2048);
        CHECK(g.hc == 4);
        CHECK(g.n_experts == 288);
        CHECK(g.experts_per_token == 8);
        CHECK(g.dense_layers == 3);
        CHECK(g.vocab == 154880);
        CHECK(g.nextn == 1);
        CHECK(g.layers == 45);          // block_count 46 - nextn 1 (trunk_block_count absent)
        CHECK(g.has_drafter);
        CHECK(g.qk_nope == 256 && g.v_head == 256);   // the defaults
        CHECK((int) g.head_kv.size() == 45);          // the trunk's layers (the NextN block's entry dropped)
        CHECK(g.dsa_layers() == 23);
        CHECK(g.recr_layers() == 22);
        // the sizing is not in the GGUF header: the later unit's pack reader fills them (the fields stay 0)
        CHECK(g.expert_bytes == 0);
        CHECK(g.weights_bytes_per_layer == 0);
        CHECK(g.rings_fixed_bytes == 0);
        CHECK(!g.vision);
    }
    // the unsloth spelling (the key prefix follows the file's arch string)
    {
        Meta m = standard_meta("glm5next", "glm5next.");
        gs::Geometry g;
        std::string err;
        CHECK(gs::fill_geometry(m, {}, g, err));
        CHECK(g.architecture == "glm5-next");   // normalised to the engine's spelling
        CHECK(g.layers == 45);
        CHECK(g.dsa_layers() == 23);
    }
    // an explicit trunk_block_count wins over block_count - nextn
    {
        Meta m = standard_meta("glm5-next", "glm5-next.");
        m["glm5-next.trunk_block_count"] = u32(40);
        gs::Geometry g;
        std::string err;
        CHECK(gs::fill_geometry(m, {}, g, err));
        CHECK(g.layers == 40);
        CHECK((int) g.head_kv.size() == 40);
    }
}

static void test_fill_geometry_refusals() {
    // a foreign architecture
    {
        Meta m = standard_meta("llama", "llama.");
        gs::Geometry g;
        std::string err;
        CHECK(!gs::fill_geometry(m, {}, g, err));
        CHECK(err.find("general.architecture") != std::string::npos);
    }
    // a missing required key
    {
        Meta m = standard_meta("glm5-next", "glm5-next.");
        m.erase("glm5-next.embedding_length");
        gs::Geometry g;
        std::string err;
        CHECK(!gs::fill_geometry(m, {}, g, err));
        CHECK(err.find("embedding_length") != std::string::npos);
    }
    // the k-pool indexer's contract: kpool must be > 1
    {
        Meta m = standard_meta("glm5-next", "glm5-next.");
        m["glm5-next.attention.indexer.kpool"] = u32(1);
        m["glm5-next.attention.indexer.top_k"] = u32(2048);
        gs::Geometry g;
        std::string err;
        CHECK(!gs::fill_geometry(m, {}, g, err));
        CHECK(err.find("k-pool") != std::string::npos);
    }
    // ... and top_k % kpool == 0
    {
        Meta m = standard_meta("glm5-next", "glm5-next.");
        m["glm5-next.attention.indexer.top_k"] = u32(2046);   // 2046 % 4 == 2
        gs::Geometry g;
        std::string err;
        CHECK(!gs::fill_geometry(m, {}, g, err));
        CHECK(err.find("k-pool") != std::string::npos);
    }
    // the nope-MLA's qk_nope == v_head
    {
        Meta m = standard_meta("glm5-next", "glm5-next.");
        m["glm5-next.attention.key_length_mla"] = u32(256);
        m["glm5-next.attention.value_length_mla"] = u32(255);
        gs::Geometry g;
        std::string err;
        CHECK(!gs::fill_geometry(m, {}, g, err));
        CHECK(err.find("nope-MLA") != std::string::npos);
    }
    // the pinned hc == 4
    {
        Meta m = standard_meta("glm5-next", "glm5-next.");
        m["glm5-next.hyper_connection.count"] = u32(2);
        gs::Geometry g;
        std::string err;
        CHECK(!gs::fill_geometry(m, {}, g, err));
        CHECK(err.find("hc != 4") != std::string::npos);
    }
    // a header that marks no DSA layer (no KV to stream)
    {
        Meta m = standard_meta("glm5-next", "glm5-next.");
        std::vector<uint32_t> hkv(46, 0);
        m["glm5-next.attention.head_count_kv"] = hkv_array(hkv);
        gs::Geometry g;
        std::string err;
        CHECK(!gs::fill_geometry(m, {}, g, err));
        CHECK(err.find("DSA") != std::string::npos);
    }
}

// ---- a fixture GGUF file (geometry_from_gguf opens it end-to-end: the file branch, the reader, fill_geometry) --

static void put32(std::ostream& o, uint32_t x) { o.write((const char*) &x, 4); }
static void put64(std::ostream& o, uint64_t x) { o.write((const char*) &x, 8); }
static void putstr(std::ostream& o, const std::string& s) {
    put64(o, s.size());
    o.write(s.data(), (std::streamsize) s.size());
}

// A minimal metadata-only GGUF (zero tensors) of the map's pairs. The test uses U32 / STRING / ARRAY(U32)
// only, so the writer handles those three (the reader's read_value walks the same shapes).
static void write_gguf(const std::string& path, const Meta& m) {
    std::ofstream f(path, std::ios::binary);
    // A value's payload. Array ELEMENTS are payload-only: the reader's read_value takes each element's type
    // from the array's elem field, so it reads no per-element type from the stream (a top-level value does
    // carry one - parse() reads it before the payload).
    std::function<void(const maya::MetaValue&)> putpayload = [&](const maya::MetaValue& v) {
        if (v.type == maya::MetaType::STRING) {
            putstr(f, v.s);
        } else if (v.type == maya::MetaType::ARRAY) {
            put32(f, (uint32_t) v.elem);
            put64(f, v.count);
            for (const maya::MetaValue& e : v.items) putpayload(e);
        } else {
            put32(f, (uint32_t) v.u);   // U32: 4 bytes (every integer the test writes is a U32)
        }
    };
    put32(f, 0x46554747u);   // "GGUF"
    put32(f, 3);             // version
    put64(f, 0);             // n_tensors (a metadata-only shard: unsloth's shard 1's shape)
    put64(f, m.size());      // n_kv
    for (const auto& [k, v] : m) {
        putstr(f, k);
        put32(f, (uint32_t) v.type);   // the top-level value's type, then its payload
        putpayload(v);
    }
}

static void test_geometry_from_gguf() {
    static int run = 0;
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("glm_spec_test-" + std::to_string(++run));
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "GLM-5.3-Flash-00001-of-00002.gguf").string();
    write_gguf(path, standard_meta("glm5-next", "glm5-next."));

    std::string err;
    const gs::Geometry g = gs::geometry_from_gguf(dir.string(), err);   // the folder: the first shard's header
    CHECK(err.empty());
    CHECK(g.layers == 45);
    CHECK(g.dsa_layers() == 23);
    CHECK(g.kv_lora == 512);
    CHECK(g.name == "glm_spec_test-" + std::to_string(run));   // the folder's name

    // a single .gguf path reads directly (the file branch)
    err.clear();
    const gs::Geometry g2 = gs::geometry_from_gguf(path, err);
    CHECK(err.empty());
    CHECK(g2.layers == 45);
    CHECK(g2.name == "GLM-5.3-Flash-00001-of-00002");

    // a pack with no GGUF: the error names the folder
    err.clear();
    const std::string empty_dir = (dir / "empty").string();
    std::filesystem::create_directories(empty_dir);
    const gs::Geometry g3 = gs::geometry_from_gguf(empty_dir, err);
    CHECK(!err.empty());
    CHECK(g3.layers == 0);

    // a path that does not exist: the error names it
    err.clear();
    const gs::Geometry g4 = gs::geometry_from_gguf((dir / "nope").string(), err);
    CHECK(!err.empty());
    CHECK(g4.layers == 0);

    std::filesystem::remove_all(dir);
}

// ---- the JSON (ARCH 3's --describe prints the ModelSpec as JSON) --------------------------------------------

static void test_json() {
    const ModelSpec s = gs::describe(sized_geometry());
    const std::string j = gs::to_json(s);
    CHECK(j.find("\"family\": \"glm\"") != std::string::npos);
    CHECK(j.find("\"architecture\": \"glm5-next\"") != std::string::npos);
    CHECK(j.find("\"det\": \"E1\"") != std::string::npos);
    CHECK(j.find("\"answer_reserve\": 32768") != std::string::npos);
    CHECK(j.find("\"name\": \"kv\"") != std::string::npos);
    CHECK(j.find("\"bytes_per_cell\": 23552") != std::string::npos);   // 23 * 1024
    CHECK(j.find("\"name\": \"drafter\"") != std::string::npos);
    CHECK(j.find("\"vision\"") == std::string::npos);   // unit 1: no vision tower

    // a vision geometry prints the vision block
    gs::Geometry vg = sized_geometry();
    vg.vision = true;
    vg.vision_peak_bytes = 500000000;
    const std::string jv = gs::to_json(gs::describe(vg));
    CHECK(jv.find("\"vision\"") != std::string::npos);
    CHECK(jv.find("500000000") != std::string::npos);
}

// ---- the family registry (ARCH 3's register_family; the fake stands in for a family) -------------------------

namespace {

struct FakeModel final : public Model {
    Status bind(const BindInput&) override { return {}; }
    Status prefill(const SeqView&, std::span<const int32_t>, ReadCtx&) override { return {}; }
    Status decode(const Step&, StepOut&) override { return {}; }
};

ModelSpec fake_describe(const ModelConfig&) {
    ModelSpec s;
    s.info.family = "glm-fake-test";
    return s;
}

std::unique_ptr<Model> fake_factory(const ModelConfig&) { return std::make_unique<FakeModel>(); }

}  // namespace

static void test_registry() {
    CHECK(find_family("glm-fake-test") == nullptr);
    CHECK(find_family("glm") == nullptr);   // unit 1's test binary does not link register.cpp
    register_family("glm-fake-test", &fake_describe, &fake_factory);
    const Family* f = find_family("glm-fake-test");
    CHECK(f != nullptr);
    CHECK(f && f->family == "glm-fake-test");
    CHECK(f && f->describe != nullptr && f->factory != nullptr);
    if (f != nullptr && f->describe != nullptr && f->factory != nullptr) {
        const ModelSpec s = f->describe(ModelConfig{});
        CHECK(s.info.family == "glm-fake-test");
        std::unique_ptr<Model> m = f->factory(ModelConfig{});
        CHECK(m != nullptr);
    }
    bool listed = false;
    for (const std::string& n : family_names()) listed |= (n == "glm-fake-test");
    CHECK(listed);
    // a re-registration replaces the family's entry (the tests' fakes' shape)
    register_family("glm-fake-test", &fake_describe, &fake_factory);
    CHECK(find_family("glm-fake-test") != nullptr);
}

int main() {
    test_rows();
    test_describe();
    test_describe_unsized_and_q8();
    test_answer_reserve();
    test_fill_geometry();
    test_fill_geometry_refusals();
    test_geometry_from_gguf();
    test_json();
    test_registry();
    if (g_failures != 0) {
        std::fprintf(stderr, "glm_spec_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("glm_spec_test: ok\n");
    return 0;
}