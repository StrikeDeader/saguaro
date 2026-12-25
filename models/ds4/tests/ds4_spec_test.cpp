// models/ds4/tests/ds4_spec_test.cpp - the DS4 family's declaration (PLAN-p7-ds4-port-1 unit 1):
// the KV arithmetic (the engine's ds4_kernels.cuh:33 rows re-derived), describe()'s ModelSpec (the
// state parts, the caps, the compiled answer_reserve, the scratch), the pack's ds4.txt parser (a
// fixture file) and the family registry. CPU only: no GPU, no engine, no pack.
#include "ds4/ds4_spec.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace saguaro::model;

static int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

// ---- the KV row arithmetic (the engine's kv_row_bytes, ds4_kernels.cuh:33) --------------------------------

static void test_rows() {
    // kKvFp4 (the compressed KV): d/2 codes + d/16 scales, padded to 16
    CHECK(ds4::ckv_row_bytes(512) == 288);   // (512/2 + 512/16 + 15)/16*16 = 303/16*16 = 288
    CHECK(ds4::ckv_row_bytes(128) == 80);    // (64 + 8 + 15)/16*16 = 87/16*16 = 80
    CHECK(ds4::ckv_row_bytes(0) == 0);
    // kKvFp4p (the index keys): d/2 codes + d/32 scales, padded to 16
    CHECK(ds4::ik_row_bytes(128) == 80);     // (64 + 4 + 15)/16*16 = 83/16*16 = 80
    CHECK(ds4::ik_row_bytes(512) == 272);    // (256 + 16 + 15)/16*16 = 287/16*16 = 272
    // the engine's own arithmetic, recomputed here the way ds4_kernels.cuh writes it
    auto engine_ckv = [](int d) { return (size_t) (d / 2 + d / 16 + 15) / 16 * 16; };
    auto engine_ik = [](int d) { return (size_t) (d / 2 + d / 32 + 15) / 16 * 16; };
    for (int d : {16, 32, 64, 128, 256, 512, 1024}) {
        CHECK(ds4::ckv_row_bytes(d) == engine_ckv(d));
        CHECK(ds4::ik_row_bytes(d) == engine_ik(d));
    }
}

// ---- a fully sized geometry (a DeepSeek-V4.1-Flash shape: head_dim 512, index_head_dim 128) ----------------

static ds4::Geometry sized_geometry() {
    ds4::Geometry g;
    g.name = "DeepSeek-V4.1-Flash";
    g.trained_context = 163840;
    g.vocab = 129280;
    g.layers = 30;
    g.head_dim = 512;
    g.index_head_dim = 128;
    g.kv_source_layers = {1, 3, 5};
    g.index_source_layers = {2, 4};
    g.compress_ratios.assign(32, 2);   // every source at 2 (the fixture's own ratios)
    g.n_experts = 128;
    g.experts_per_token = 8;
    g.dense_layers = 1;
    g.expert_bytes = 4300000;
    g.expert_quant = "EXL3";
    g.expert_staging_bytes = 1024;
    g.weights_bytes_per_layer = 20000000;
    g.rings_fixed_bytes = 1234567;
    g.has_drafter = true;
    g.drafter_bytes_per_cell = 64;
    g.drafter_fixed_bytes = 4096;
    g.scratch_bytes_per_slot = 8192;
    g.vision = true;
    g.vision_peak_bytes = 500000000;
    return g;
}

static void test_describe() {
    const ds4::Geometry g = sized_geometry();
    const ModelSpec s = ds4::describe(g);

    CHECK(s.info.family == "ds4");
    CHECK(s.info.architecture == "deepseek-v4.1-flash");
    CHECK(s.info.name == "DeepSeek-V4.1-Flash");
    CHECK(s.info.trained_context == 163840);
    CHECK(s.info.vocab == 129280);
    CHECK(s.info.layers == 30);

    // the caps (ARCH 3; DS4's today)
    CHECK(s.caps.read_beside);
    CHECK(s.caps.keep_read);
    CHECK(s.caps.layer_pause);
    CHECK(s.caps.images);            // the fixture has a vision tower
    CHECK(!s.caps.kv_host_tier);     // the RAM store is the experts' tier, not the conversations'
    CHECK(s.caps.parallel.size() == 4);
    CHECK(s.caps.drafts.size() == 1 && s.caps.drafts[0] == DraftKind::dspark);
    CHECK(s.caps.turbo.size() == 2);

    // the must / experts groups
    CHECK(s.must.size() == 1);
    CHECK(s.must[0].name == "dense");
    CHECK(s.must[0].bytes == 20000000u);
    CHECK(s.must[0].layers.begin == 0 && s.must[0].layers.end == 30);
    CHECK(s.experts.size() == 1);
    CHECK(s.experts[0].n == 128);
    CHECK(s.experts[0].bytes_per_expert == 4300000u);
    CHECK(s.experts[0].layers.begin == 1 && s.experts[0].layers.end == 30);
    CHECK(s.experts[0].staging_bytes == 1024u);

    // the state parts (DRAFT-3: the drafter's declared with the conversation's; GL1's StatePart rule -
    // a part is fixed or per cell, never both - splits the DSpark blocks into their two shapes)
    CHECK(s.state.size() == 5);
    CHECK(s.state[0].name == "kv");
    CHECK(s.state[0].tiers == Tier::vram);
    // 3 sources at ratio 2: 3 * ceil(288/2) = 3 * 144 = 432
    CHECK(s.state[0].bytes_per_cell == 432);
    CHECK(s.state[1].name == "index_keys");
    // 2 sources at ratio 2: 2 * ceil(80/2) = 2 * 40 = 80
    CHECK(s.state[1].bytes_per_cell == 80);
    CHECK(s.state[2].name == "rings");
    CHECK(s.state[2].tiers == Tier::host);
    CHECK(s.state[2].fixed_bytes == 1234567u);
    CHECK(s.state[2].numa.node == -1);   // CTX-3a: the runtime places it on the device's node
    CHECK(s.state[3].name == "drafter");
    CHECK(s.state[3].tiers == Tier::both);
    CHECK(s.state[3].bytes_per_cell == 64);
    CHECK(s.state[3].fixed_bytes == 0);   // per cell, never both (the interface's rule)
    CHECK(s.state[4].name == "drafter_rings");
    CHECK(s.state[4].tiers == Tier::host);
    CHECK(s.state[4].bytes_per_cell == 0);
    CHECK(s.state[4].fixed_bytes == 4096);
    CHECK(s.state[4].numa.node == -1);

    // the scratch (the per-slot figure times the shape's slots)
    CHECK(s.scratch != nullptr);
    CHECK(s.scratch(StepShape{2, 3}) == 2u * 3u * 8192u);
    CHECK(s.scratch(StepShape{1, 1}) == 8192u);

    // the vision + the determinism class + the compiled answer_reserve (D-001; the table's row)
    CHECK(s.vision.has_value());
    CHECK(s.vision->peak_bytes == 500000000u);
    CHECK(s.det == DeterminismClass::E1);
    int64_t table_cells = 0;
    bool found = false;
    for (const saguaro::config::FamilyAnswerReserve& row : saguaro::config::kAnswerReserve) {
        if (std::string(row.family) == "ds4") {
            table_cells = row.cells;
            found = true;
        }
    }
    CHECK(found);
    CHECK(s.answer_reserve == 32768);
    CHECK(s.answer_reserve == table_cells);   // the table's row is the source, never a retyped constant
}

static void test_describe_unsized_and_ernie() {
    // an empty geometry: the shape is declared with zeros, no group without a layer range
    const ModelSpec empty = ds4::describe(ds4::Geometry{});
    CHECK(empty.state.size() == 3);   // kv, index_keys, rings (no drafter)
    CHECK(empty.state[0].bytes_per_cell == 0);
    CHECK(empty.must.empty());
    CHECK(empty.experts.empty());
    CHECK(!empty.vision.has_value());
    CHECK(empty.answer_reserve == 32768);

    // ERNIE-5.5 rides the same engine: the arch names it, the drafter is absent (a GGUF set has none)
    ds4::Geometry g = sized_geometry();
    g.architecture = "ernie55";
    g.has_drafter = false;
    const ModelSpec s = ds4::describe(g);
    CHECK(s.info.architecture == "ernie55");
    CHECK(s.state.size() == 3);

    // a ratio <= 0 is no compressed source (ERNIE's MLA entry, Geo::from's ratios[il] = 0)
    g = sized_geometry();
    g.compress_ratios.assign(32, 2);
    g.compress_ratios[1] = 0;
    CHECK(ds4::kv_bytes_per_cell(g) == 288);   // source 1 skipped: 2 * 144 left
    g.compress_ratios[3] = -2;
    CHECK(ds4::kv_bytes_per_cell(g) == 144);   // sources 1 and 3 skipped: source 5's 144 left
    // a source whose layer is past the ratios' end takes ratio 1
    g = sized_geometry();
    g.compress_ratios.clear();
    g.kv_source_layers = {7};
    CHECK(ds4::kv_bytes_per_cell(g) == 288);
}

// ---- the pack's ds4.txt parser (a fixture file; the engine's Pack::load reads the same keys) ---------------

static void test_ds4_txt_parser() {
    // a unique folder per run (the counter keeps two runs of the suite from colliding; no getpid: the
    // tree builds on Windows too)
    static int run = 0;
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("ds4_spec_test-" + std::to_string(++run));
    std::filesystem::create_directories(dir);
    {
        std::ofstream f(dir / "ds4.txt");
        f << "vocab_size 129280\n";
        f << "hidden_size 4096\n";
        f << "num_hidden_layers 30\n";
        f << "num_attention_heads 32\n";
        f << "head_dim 512\n";
        f << "qk_rope_head_dim 64\n";
        f << "index_n_heads 64\n";
        f << "index_head_dim 128\n";
        f << "n_routed_experts 128\n";
        f << "num_experts_per_tok 8\n";
        f << "first_k_dense_replace 1\n";
        f << "compress_ratios 2,2,2,2,2,2,2,2\n";
        f << "kv_source_layer_ids 1,3,5,7\n";
        f << "index_source_layer_ids 2,4,6\n";
        f << "rope_scaling.original_max_position_embeddings 163840\n";
        f << "dspark_block_size 3\n";
        f << "image_token_id 128001\n";
        f << "model_dir /somewhere\n";
    }
    std::string err;
    const ds4::Geometry g = ds4::geometry_from_ds4_txt(dir.string(), err);
    CHECK(err.empty());
    CHECK(g.vocab == 129280);
    CHECK(g.layers == 30);
    CHECK(g.head_dim == 512);
    CHECK(g.index_head_dim == 128);
    CHECK(g.n_experts == 128);
    CHECK(g.experts_per_token == 8);
    CHECK(g.dense_layers == 1);
    CHECK(g.trained_context == 163840);
    CHECK(g.has_drafter);
    CHECK(g.vision);
    CHECK(g.architecture == "deepseek-v4.1-flash");
    CHECK(g.kv_source_layers.size() == 4);
    CHECK(g.index_source_layers.size() == 3);
    CHECK(g.compress_ratios.size() == 8);
    // the pack's sizing is not in ds4.txt: unit 2's pack reader fills them (the fields stay 0)
    CHECK(g.expert_bytes == 0);
    CHECK(g.weights_bytes_per_layer == 0);
    CHECK(g.rings_fixed_bytes == 0);

    // ERNIE's arch key names the architecture
    {
        std::ofstream f(dir / "ds4.txt");
        f << "arch ernie55\n";
        f << "num_hidden_layers 30\n";
    }
    err.clear();
    const ds4::Geometry e = ds4::geometry_from_ds4_txt(dir.string(), err);
    CHECK(err.empty());
    CHECK(e.architecture == "ernie55");
    CHECK(e.layers == 30);

    // a pack without ds4.txt: the error names the file (the engine's Pack::load's words)
    err.clear();
    const ds4::Geometry m = ds4::geometry_from_ds4_txt((dir / "nope").string(), err);
    CHECK(!err.empty());
    CHECK(err.find("ds4.txt") != std::string::npos);
    CHECK(m.layers == 0);

    std::filesystem::remove_all(dir);
}

// ---- the JSON (ARCH 3's --describe prints the ModelSpec as JSON) -------------------------------------------

static void test_json() {
    const ModelSpec s = ds4::describe(sized_geometry());
    const std::string j = ds4::to_json(s);
    CHECK(j.find("\"family\": \"ds4\"") != std::string::npos);
    CHECK(j.find("\"det\": \"E1\"") != std::string::npos);
    CHECK(j.find("\"answer_reserve\": 32768") != std::string::npos);
    CHECK(j.find("\"name\": \"kv\"") != std::string::npos);
    CHECK(j.find("\"bytes_per_cell\": 432") != std::string::npos);
    CHECK(j.find("\"name\": \"drafter\"") != std::string::npos);
    CHECK(j.find("\"vision\"") != std::string::npos);
}

// ---- the family registry (ARCH 3's register_family; the fake stands in for a family) ------------------------

namespace {

struct FakeModel final : public Model {
    Status bind(const BindInput&) override { return {}; }
    Status prefill(const SeqView&, std::span<const int32_t>, ReadCtx&) override { return {}; }
    Status decode(const Step&, StepOut&) override { return {}; }
};

ModelSpec fake_describe(const ModelConfig&) {
    ModelSpec s;
    s.info.family = "fake-test";
    return s;
}

std::unique_ptr<Model> fake_factory(const ModelConfig&) { return std::make_unique<FakeModel>(); }

}  // namespace

static void test_registry() {
    CHECK(find_family("fake-test") == nullptr);
    CHECK(find_family("ds4") == nullptr);   // unit 1's test binary does not link register.cpp
    register_family("fake-test", &fake_describe, &fake_factory);
    const Family* f = find_family("fake-test");
    CHECK(f != nullptr);
    CHECK(f && f->family == "fake-test");
    CHECK(f && f->describe != nullptr && f->factory != nullptr);
    if (f != nullptr && f->describe != nullptr && f->factory != nullptr) {
        const ModelSpec s = f->describe(ModelConfig{});
        CHECK(s.info.family == "fake-test");
        std::unique_ptr<Model> m = f->factory(ModelConfig{});
        CHECK(m != nullptr);
    }
    bool listed = false;
    for (const std::string& n : family_names()) listed |= (n == "fake-test");
    CHECK(listed);
    // a re-registration replaces the family's entry (the tests' fakes' shape)
    register_family("fake-test", &fake_describe, &fake_factory);
    CHECK(find_family("fake-test") != nullptr);
}

int main() {
    test_rows();
    test_describe();
    test_describe_unsized_and_ernie();
    test_ds4_txt_parser();
    test_json();
    test_registry();
    if (g_failures != 0) {
        std::fprintf(stderr, "ds4_spec_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ds4_spec_test: ok\n");
    return 0;
}