// include/saguaro_qfn/core/geometry_table.hpp - which engine path runs a model file's geometry.
//
// Two paths take a qwen4exp / qwen35moe file:
//   * Compiled: Flash-Next's engine (generate / verify / prefill).  Its kernels fix the shape at compile time
//     (kCompiledGeometry, ~190 constants and tiles); a file that matches it runs there, a Qwen4 file of Flash-Next's
//     size included (PLE optional, the layer types / arch names are the converter's business).
//   * Runtime: the src/qwen35 driver.  Every dimension is a run-time value (its kernels loop over n_embd, heads and
//     widths; the few fixed numbers are the limits below), so a new size is a table row and no rebuild.
// kGeometryRows names the shapes we know.  A file of an unlisted shape still runs on the runtime path when it is
// inside that path's limits; otherwise it is refused with its own dims.  SAGUARO_QWEN4_PATH=runtime forces a
// Flash-Next-sized qwen4exp file onto the runtime driver (day-one fallback).  The compiled engine takes two indexer
// widths (128 and 256, core::compiled_indexer_ok), PLE on or off.
//
// Header-only and GPU-free: the engine, the q36 driver and tests/core/geometry_table_test.cpp share it.
#pragma once

#include "saguaro_qfn/core/family_layout.hpp"
#include "saguaro_qfn/core/geometry.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::core {

enum class GeometryPath { Compiled, Runtime, Refused };

inline const char* geometry_path_name(GeometryPath p) {
    return p == GeometryPath::Compiled ? (geo::kQwen4 ? "compiled (Qwen4-35B-A3B engine)" : "compiled (Flash-Next engine)") : p == GeometryPath::Runtime ? "runtime (q36 driver)" : "refused";
}

/// Qwen3.6-35B-A3B (qwen35moe): the runtime driver's first model; listed so one table names every shape we run.
constexpr ModelGeometry qwen36_35b_a3b() {
    ModelGeometry g = qwen4_35b_a3b();
    g.family = ModelFamily::Qwen35Moe;
    g.hc = g.hc_lr = 0;
    g.idx_q_heads = g.idx_key_dim = 0;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_mtp_layers = 1;
    g.n_ple_layers = 0;
    g.ple_dim = 160;
    return g;
}

/// Qwen4 at Flash-Next's size with the transformers config's indexer (16 heads x 256): the compiled engine's second
/// indexer width (the MoE config's 4 x 256 runs there too, off the table).
constexpr ModelGeometry qwen4_flash_wide_indexer() {
    ModelGeometry g;
    g.idx_key_dim = 256;
    g.idx_q_heads = 16;
    return g;
}

struct GeometryRow {
    const char* name;
    GeometryPath path;
    ModelGeometry g;
};

/// The known shapes.  The expert count, top-k and vocabulary are free in every row (pruned variants); a new
/// runtime row needs no rebuild, a new compiled row is a second kernel build (not offered yet).
/// saguaro-qfn runs both shapes compiled (the sizes selected at load: select_geometry_for_file).
inline constexpr GeometryPath kFlashNextPath = GeometryPath::Compiled, kQwen4Path = GeometryPath::Compiled;
inline constexpr GeometryRow kGeometryRows[] = {
    {"Qwen3.8-Flash-Next / Qwen4 at Flash-Next's size", kFlashNextPath, ModelGeometry{}},
    {"Qwen4 at Flash-Next's size, indexer 16 x 256", kFlashNextPath, qwen4_flash_wide_indexer()},
    {"Qwen4-35B-A3B", kQwen4Path, qwen4_35b_a3b()},
    {"Qwen3.6-35B-A3B", GeometryPath::Runtime, qwen36_35b_a3b()},
};

/// The row whose shape `g` has (the expert count, top-k, vocabulary and PLE presence free), or nullptr.
inline const GeometryRow* geometry_row(const ModelGeometry& g) {
    for (const GeometryRow& r : kGeometryRows) {
        const ModelGeometry& c = r.g;
        if (g.family == c.family && g.is_dense() == c.is_dense() && g.n_embd == c.n_embd && g.n_layers == c.n_layers &&
            g.qsa_interval == c.qsa_interval && g.ssm_state_size == c.ssm_state_size &&
            g.ssm_k_heads == c.ssm_k_heads && g.ssm_v_heads == c.ssm_v_heads && g.ssm_d_conv == c.ssm_d_conv &&
            g.n_head == c.n_head && g.n_head_kv == c.n_head_kv && g.head_dim == c.head_dim &&
            g.idx_q_heads == c.idx_q_heads && g.idx_key_dim == c.idx_key_dim && g.hc == c.hc && g.hc_lr == c.hc_lr &&
            g.n_ff == c.n_ff && g.n_ff_shexp == c.n_ff_shexp)
            return &r;
    }
    return nullptr;
}

/// One line of the file's dims, for logs and refusals.
inline std::string describe_geometry(const ModelGeometry& g, int64_t top_k) {
    char b[512];
    std::snprintf(b, sizeof b,
                  "%s: hidden %lld, %lld layers (attention every %lld), attention %lld/%lld x %lld (rope %lld), GDN %lld K / "
                  "%lld V x %lld (conv %lld), indexer %lld x %lld (block %lld, budget %lld), hc %lld (rank %lld), %s, "
                  "PLE layers %lld, vocab %lld",
                  model_family_arch(g.family), (long long) g.n_embd, (long long) g.n_layers, (long long) g.qsa_interval,
                  (long long) g.n_head, (long long) g.n_head_kv, (long long) g.head_dim, (long long) g.n_rot,
                  (long long) g.ssm_k_heads, (long long) g.ssm_v_heads, (long long) g.ssm_state_size,
                  (long long) g.ssm_d_conv, (long long) g.idx_q_heads, (long long) g.idx_key_dim, (long long) g.idx_block,
                  (long long) g.idx_top_k, (long long) g.hc, (long long) g.hc_lr,
                  g.is_dense() ? ("dense FFN " + std::to_string(g.n_ff)).c_str()
                               : ("MoE " + std::to_string(g.n_expert) + " experts top-" + std::to_string(top_k) + " FF " +
                                  std::to_string(g.n_ff) + " shared " + std::to_string(g.n_ff_shexp))
                                     .c_str(),
                  (long long) g.n_ple_layers, (long long) g.n_vocab);
    return b;
}

/// The runtime driver's limits (its kernels' fixed numbers); "" when it can run `g`.
inline std::string runtime_geometry_unsupported(const ModelGeometry& g, int64_t top_k) {
    auto no = [](const std::string& s) { return "the runtime driver takes " + s; };
    if (g.family != ModelFamily::Qwen4Exp && g.family != ModelFamily::Qwen35Moe) return no("qwen4exp / qwen35moe only");
    if (g.head_dim != 256) return no("attention heads of 256 (attention.key_length is " + std::to_string(g.head_dim) + ")");
    if (g.ssm_state_size != 128) return no("GDN heads of 128 (ssm.state_size is " + std::to_string(g.ssm_state_size) + ")");
    if (g.ssm_d_conv != 4) return no("a GDN conv of 4 (ssm.conv_kernel is " + std::to_string(g.ssm_d_conv) + ")");
    if (g.ssm_conv_channels % 128) return no("GDN conv channels in 128s");
    if (g.n_embd % 128) return no("a hidden size in 128s (embedding_length is " + std::to_string(g.n_embd) + ")");
    if (g.n_rot <= 0 || g.n_rot % 2 || g.n_rot > g.head_dim) return no("an even rope slice of the head");
    if (!g.is_dense() && (g.n_expert > 512 || top_k > 15))
        return no("at most 512 experts, top-15 (the file has " + std::to_string(g.n_expert) + ", top-" + std::to_string(top_k) + ")");
    if (g.family == ModelFamily::Qwen4Exp) {
        if (g.hc < 2 || g.hc > 16 || g.hc_lr <= 0) return no("hyper-connections of 2..16 streams");
        if (g.idx_q_heads <= 0 || g.idx_q_heads > 64 || g.idx_key_dim <= 0 || g.idx_key_dim % 32 || g.idx_key_dim > 1024 ||
            g.n_rot > g.idx_key_dim)
            return no("an indexer of 1..64 heads x a width in 32s up to 1024, at least the rope slice");
        if (g.idx_block < 1 || g.idx_block > 64 || g.idx_top_k < g.idx_block || g.idx_top_k % g.idx_block)
            return no("a pooling block of 1..64 cells and a budget in whole blocks");
        if (g.n_ple_layers > 1)
            return no("one PLE layer, as llama.cpp (the file lists " + std::to_string(g.n_ple_layers) + ")");
    }
    return {};
}

struct GeometryChoice {
    GeometryPath path = GeometryPath::Refused;
    const GeometryRow* row = nullptr;   // the known shape, or nullptr (an unlisted shape inside the runtime limits)
    std::string why;                    // the refusal, or a note (a forced path)
};

/// The path for a geometry read without the compiled guard (geometry_from_gguf(..., false)).  `force` is
/// SAGUARO_QWEN4_PATH's value or nullptr.
inline GeometryChoice choose_geometry(const ModelGeometry& g, int64_t top_k, const char* force) {
    GeometryChoice c;
    c.row = geometry_row(g);
    const std::string rt = runtime_geometry_unsupported(g, top_k);
    if (g.family == ModelFamily::Qwen35Moe) {
        c.path = rt.empty() ? GeometryPath::Runtime : GeometryPath::Refused;
        c.why = rt;
        return c;
    }
    const bool compiled = compiled_geometry_mismatch(g).empty();
    const std::string f = force ? force : "";
    if (compiled && f == "runtime" && rt.empty()) {
        c.path = GeometryPath::Runtime;
        c.why = "SAGUARO_QWEN4_PATH=runtime: the Flash-Next-sized file on the runtime driver";
        return c;
    }
    if (compiled) {
        c.path = GeometryPath::Compiled;
        return c;
    }
    if (rt.empty()) {
        c.path = GeometryPath::Runtime;
        return c;
    }
    c.why = "no engine path for this geometry (" + describe_geometry(g, top_k) + "): the compiled engine: " +
            compiled_geometry_mismatch(g) + "; " + rt;
    return c;
}

/// The path for a model file: geometry_from_gguf without the compiled guard, then choose_geometry (the environment
/// read for the force switch).  A read error is a refusal with the reader's message.
inline GeometryChoice choose_geometry_for(const strata::GgufFile& meta, ModelGeometry& g, int64_t& top_k) {
    GeometryChoice c;
    std::string err;
    if (!geometry_from_gguf(meta, g, top_k, err, false)) {
        c.why = err;
        return c;
    }
    return choose_geometry(g, top_k, std::getenv("SAGUARO_QWEN4_PATH"));
}

/// The one dispatch point: the shape of the model file `gguf` (Qwen4-35B-A3B's or Flash-Next's),
/// selected once at the start, before anything reads the sizes.  A file of neither shape keeps Flash-Next's (the
/// compiled guards refuse it later with the key that differs).
inline void select_geometry_for_file(const std::string& gguf) {
    select_geometry(false);
    try {
        const strata::GgufFile meta(gguf);
        ModelGeometry g;
        int64_t k = 0;
        std::string err;
        if (model_family(meta) == ModelFamily::Unknown || !geometry_from_gguf(meta, g, k, err, false)) return;
        select_geometry(true);
        if (!compiled_geometry_mismatch(g).empty()) select_geometry(false);
    } catch (const std::exception&) {
    }
}

/// `saguaro-qfn --print-path GGUF`'s answer: one JSON line {"path", "row", "reason", "dims"} for the front end; `runtime`
/// false (a build without the runtime driver) turns a runtime choice into a refusal.  Exit code: 0 runs, 1 refused.
inline int print_geometry_path(const std::string& gguf, bool runtime, std::FILE* out) {
    auto esc = [](const std::string& s) {
        std::string r;
        for (char ch : s) {
            if (ch == '"' || ch == '\\') r += '\\';
            if ((unsigned char) ch >= 0x20) r += ch;
        }
        return r;
    };
    ModelGeometry g;
    int64_t k = 0;
    GeometryChoice c;
    std::string dims;
    try {
        const strata::GgufFile meta(gguf);
        if (model_family(meta) == ModelFamily::Unknown) {
            c.why = check_architecture(meta);
        } else {
            c = choose_geometry_for(meta, g, k);
            if (c.path != GeometryPath::Refused || g.n_embd > 0) dims = describe_geometry(g, k);
        }
    } catch (const std::exception& e) {
        c.path = GeometryPath::Refused;
        c.why = e.what();
    }
    if (c.path == GeometryPath::Runtime && !runtime) {
        c.path = GeometryPath::Refused;
        c.why = "this build has no runtime driver (src/qwen35): " + c.why;
    }
    const char* name = c.path == GeometryPath::Compiled ? "compiled" : c.path == GeometryPath::Runtime ? "runtime" : "refused";
    std::fprintf(out, "{\"path\": \"%s\", \"row\": \"%s\", \"reason\": \"%s\", \"dims\": \"%s\"}\n", name,
                 c.row ? esc(c.row->name).c_str() : "", esc(c.why).c_str(), esc(dims).c_str());
    return c.path == GeometryPath::Refused ? 1 : 0;
}

}  // namespace strata::core
