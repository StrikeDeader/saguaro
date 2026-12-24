// tests/core/qwen4_geometry_select_test.cpp - the --plan geometry check on a Qwen4 file (the block_count guard).
//
// `saguaro-qfn --plan --settings-file <config>` is invoked with only the config: the model file it names (--native)
// is read from there, not from argv.  The load picks the compiled shape from the model file at startup
// (select_geometry_for_file, the --native/--print-path scan); --plan did not, so geometry_from_gguf's guard compared
// a Qwen4-35B-A3B file (40 layers) against Flash-Next's compiled shape (48) and refused it with
// "qwen4exp.block_count = 40, the kernels are compiled for 48" - the update's CTX-8 check could not answer for a
// Qwen4 config.  The fix selects the shape from the file first (generate.cpp's --plan block).
//
// Synthetic GGUFs, no model, no GPU: a 40-layer Qwen4 fake is refused while the compiled shape is Flash-Next's,
// select_geometry_for_file on it switches the compiled shape to Qwen4's and the guard accepts it, and a
// Flash-Next file still selects back to Flash-Next (the fix is a no-op for it).
#include "gguf_fixture.hpp"

#include "saguaro_qfn/core/geometry_table.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::ModelGeometry;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-qwen4-geometry-select-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

/// Qwen4-35B-A3B (qwen4exp, 40 layers) as its GGUF carries it: the shape geometry.hpp's qwen4_35b_a3b() names,
/// every key read_geometry and the compiled guard pins.  One pooling block (4) on each full-attention layer
/// (every 4th), as the layer split requires.
std::vector<fixture::Kv> qwen4_keys() {
    using namespace fixture;
    const std::string p = "qwen4exp.";
    const size_t vocab = 1000;
    std::vector<std::string> tokens(vocab);
    for (size_t i = 0; i < vocab; ++i) tokens[i] = "t" + std::to_string(i);
    std::vector<uint64_t> cr(40, 0);
    for (int64_t l = 3; l < 40; l += 4) cr[(size_t) l] = 4;
    return {str("general.architecture", "qwen4exp"),
            u32(p + "block_count", 40),
            u32(p + "context_length", 262144),
            u32(p + "embedding_length", 2048),
            u32(p + "attention.head_count", 16),
            u32(p + "attention.head_count_kv", 2),
            f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
            u32(p + "expert_count", 256),
            u32(p + "expert_used_count", 8),
            u32(p + "attention.key_length", 256),
            u32(p + "attention.value_length", 256),
            u32(p + "expert_feed_forward_length", 512),
            u32(p + "expert_shared_feed_forward_length", 512),
            u32(p + "ssm.conv_kernel", 4),
            u32(p + "ssm.state_size", 128),
            u32(p + "ssm.group_count", 16),
            u32(p + "ssm.time_step_rank", 32),
            u32(p + "ssm.inner_size", 4096),
            u32(p + "full_attention_interval", 4),
            u32(p + "rope.dimension_count", 64),
            u32(p + "hyper_connection.count", 4),
            u32(p + "hyper_connection.low_rank", 256),
            u32(p + "attention.indexer.head_count", 4),
            u32(p + "attention.indexer.key_length", 128),
            u32(p + "attention.indexer.top_k", 2048),
            u32s(p + "attention.compress_ratios", cr),
            str("tokenizer.ggml.model", "gpt2"),
            strs("tokenizer.ggml.tokens", tokens)};
}

/// Qwen3.8-Flash-Next (qwen4exp, 48 layers): the compiled shape's own defaults, the guard's reference file.
std::vector<fixture::Kv> flashnext_keys() {
    using namespace fixture;
    const std::string p = "qwen4exp.";
    const size_t vocab = 1000;
    std::vector<std::string> tokens(vocab);
    for (size_t i = 0; i < vocab; ++i) tokens[i] = "t" + std::to_string(i);
    std::vector<uint64_t> cr(48, 0);
    for (int64_t l = 3; l < 48; l += 4) cr[(size_t) l] = 4;
    return {str("general.architecture", "qwen4exp"),
            u32(p + "block_count", 48),
            u32(p + "context_length", 262144),
            u32(p + "embedding_length", 2560),
            u32(p + "attention.head_count", 24),
            u32(p + "attention.head_count_kv", 2),
            f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
            u32(p + "expert_count", 512),
            u32(p + "expert_used_count", 10),
            u32(p + "attention.key_length", 256),
            u32(p + "attention.value_length", 256),
            u32(p + "expert_feed_forward_length", 640),
            u32(p + "expert_shared_feed_forward_length", 640),
            u32(p + "ssm.conv_kernel", 4),
            u32(p + "ssm.state_size", 128),
            u32(p + "ssm.group_count", 16),
            u32(p + "ssm.time_step_rank", 48),
            u32(p + "ssm.inner_size", 6144),
            u32(p + "full_attention_interval", 4),
            u32(p + "rope.dimension_count", 64),
            u32(p + "hyper_connection.count", 4),
            u32(p + "hyper_connection.low_rank", 320),
            u32(p + "attention.indexer.head_count", 4),
            u32(p + "attention.indexer.key_length", 128),
            u32(p + "attention.indexer.top_k", 2048),
            u32s(p + "attention.compress_ratios", cr),
            str("tokenizer.ggml.model", "gpt2"),
            strs("tokenizer.ggml.tokens", tokens)};
}
}  // namespace

int main() {
    std::printf("qwen4_geometry_select_test\n");
    TempDir d;
    const fs::path qwen4 = d.path / "qwen4-35b-a3b.gguf";
    const fs::path flash = d.path / "flash-next.gguf";
    fixture::write(qwen4, qwen4_keys(), {});
    fixture::write(flash, flashnext_keys(), {});

    // The guard as --plan hit it before the fix: the compiled shape is still Flash-Next's (the program default), so
    // the 40-layer Qwen4 file is refused on its first pinned key, block_count - the update's CTX-8 check's failure.
    {
        const strata::GgufFile f(qwen4.string());
        const std::string guard = strata::check_architecture(f);
        check(guard == "qwen4exp.block_count = 40, the kernels are compiled for 48",
              "before selection the guard refuses the Qwen4 file on block_count: " + guard);
    }
    // The fix: --plan selects the compiled shape from the model file first, then the guard reads it.  The 40-layer
    // Qwen4 file now matches the compiled shape, is accepted, and the geometry --plan prices is the file's.
    {
        strata::core::select_geometry_for_file(qwen4.string());
        const strata::GgufFile f(qwen4.string());
        const std::string guard = strata::check_architecture(f);
        check(guard.empty(), "after select_geometry_for_file the guard accepts the Qwen4 file" +
                                 (guard.empty() ? std::string() : ": " + guard));
        strata::GgufFile m(qwen4.string());
        ModelGeometry g;
        int64_t k = 0;
        std::string err;
        const bool ok = strata::core::geometry_from_gguf(m, g, k, err);
        check(ok && g.n_layers == 40 && k == 8,
              "geometry_from_gguf reads the Qwen4 file: 40 layers, top-8" + (err.empty() ? std::string() : ": " + err));
    }
    // No regression for the common case: select_geometry_for_file on a Flash-Next file selects back to Flash-Next
    // (it reverts a mismatch), so the guard still accepts it - the fix is a no-op for a Flash-Next model.
    {
        strata::core::select_geometry_for_file(flash.string());
        const strata::GgufFile f(flash.string());
        const std::string guard = strata::check_architecture(f);
        check(guard.empty(), "a Flash-Next file still selects Flash-Next and is accepted" +
                                 (guard.empty() ? std::string() : ": " + guard));
    }
    std::printf(g_fail ? "qwen4_geometry_select_test: %d FAILED\n" : "qwen4_geometry_select_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}