// models/qfn/tests/qfn_spec_test.cpp - PLAN-p4-qfn-model-1 part 1: the QFN family's declaration
// (models/qfn/qfn_spec.hpp) pinned.  The design's eight state parts (ref/DESIGN-metal-unify.md section 2
// rule 2's names and order, saguaro_qfn/core/step.hpp's StatePart names), at the CUDA/HIP session's shape:
// the per-cell and fixed figures for both shapes the engine runs - Qwen4-35B-A3B (qwen4_35b_a3b()) and
// Qwen3.8-Flash-Next (the default ModelGeometry) - as explicit constants read off the engine's carve
// (session.cpp's session_bytes / gdn_state_floats / ple_hist_bytes, layer.cpp's qsa_state_bytes), the
// run structure (blocks), the tiers, the caps, the compiled answer_reserve (the table's qfn row) and
// describe()/describe_config()'s totality (the empty spec on a pack that will not read; the drafter off
// dropping mtp_kv).  CPU only, no device, no engine, no pack file - synthetic geometry (the
// metal_state_test pattern for a pure declaration).
//
// Build (standalone, the house pattern for a pure-header unit; model.hpp needs C++20's std::span):
//   g++ -std=c++20 -O2 -I models -I include -I engines/qfn/include -I runtime/mem/include
//       -I runtime/exec/include -I runtime/sample/include models/qfn/tests/qfn_spec_test.cpp -o qfn_spec_test
// (registered as a ctest target too - models/qfn/CMakeLists.txt's MAYA_BUILD_TESTS block.)
#include "qfn/qfn_spec.hpp"

#include "saguaro_qfn/core/geometry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using saguaro::model::qfn::Geometry;
using saguaro::model::qfn::state_parts;
using saguaro::model::qfn::describe;
using saguaro::model::qfn::describe_config;
using saguaro::model::qfn::empty_spec;
using saguaro::model::qfn::read_geometry;
using saguaro::model::qfn::kFamily;
namespace sm = saguaro::model;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

static void check_eq(uint64_t got, uint64_t want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s (got %llu, want %llu)\n", what, (unsigned long long) got,
                     (unsigned long long) want);
        ++failures;
    }
}

static const sm::StatePart* by_name(const std::vector<sm::StatePart>& parts, const std::string& name) {
    for (const sm::StatePart& p : parts)
        if (p.name == name) return &p;
    return nullptr;
}

// One shape's declaration: the eight parts, the design's order and names, the per-cell and fixed figures
// as explicit constants, the run structure and the tiers.
static void check_shape(const strata::core::ModelGeometry& g, const char* shape, uint64_t kv_q8_cell,
                        uint64_t kv_scale_cell, uint64_t pooled_cell, uint64_t gdn, uint64_t conv_hist,
                        uint64_t ple_hist, uint64_t indexer_tail) {
    Geometry geo;
    geo.g = g;
    geo.architecture = "qwen4exp";
    geo.name = "test-" + std::string(shape) + ".gguf";
    const sm::ModelSpec s = describe(geo);

    // the identity (the pack's facts; the trained context the engine names)
    check(s.info.family == kFamily, "the family is qfn");
    check(s.info.architecture == "qwen4exp", "the architecture is qwen4exp");
    check_eq((uint64_t) s.info.trained_context, 262144, "the trained context is 262144");
    check_eq((uint64_t) s.info.vocab, (uint64_t) g.n_vocab, "the vocab is the geometry's");
    check_eq((uint64_t) s.info.layers, (uint64_t) g.n_layers, "the layers are the geometry's");

    // the design's eight parts, in the design's order (rule 2; step.hpp's StatePart names)
    static const char* kNames[8] = {"kv_q8", "kv_scale", "pooled", "gdn", "conv_hist", "ple_hist",
                                    "indexer_tail", "mtp_kv"};
    check_eq(s.state.size(), 8, "eight state parts");
    for (int i = 0; i < 8 && i < (int) s.state.size(); ++i) {
        std::string what = std::string("part ") + std::to_string(i) + " is " + kNames[i] + " (" + shape + ")";
        check(i < (int) s.state.size() && s.state[i].name == kNames[i], what.c_str());
    }

    // the per-cell parts: the session's figures (cited at each part in qfn_spec.hpp), the run structure,
    // the host tier (QFN's KV streaming), never both shapes at once (model.hpp's StatePart)
    const sm::StatePart* kv_q8 = by_name(s.state, "kv_q8");
    const sm::StatePart* kv_scale = by_name(s.state, "kv_scale");
    const sm::StatePart* pooled = by_name(s.state, "pooled");
    const sm::StatePart* mtp_kv = by_name(s.state, "mtp_kv");
    check(kv_q8 && kv_scale && pooled && mtp_kv, "the per-cell parts are named");
    if (kv_q8) {
        check_eq(kv_q8->bytes_per_cell, kv_q8_cell, "kv_q8 is the QSA layers' int8 K+V a cell");
        check_eq(kv_q8->fixed_bytes, 0, "kv_q8 is per cell");
        check(kv_q8->tiers == sm::Tier::both, "kv_q8 may live on the host tier (KV streaming)");
        check_eq((uint64_t) kv_q8->blocks, (uint64_t) (2 * g.n_qsa_layers()), "kv_q8 runs one per (QSA layer, side)");
    }
    if (kv_scale) {
        check_eq(kv_scale->bytes_per_cell, kv_scale_cell, "kv_scale is the QSA layers' FP16-per-64 scales a cell");
        check_eq((uint64_t) kv_scale->blocks, (uint64_t) (2 * g.n_qsa_layers()), "kv_scale runs as kv_q8's");
    }
    if (pooled) {
        check_eq(pooled->bytes_per_cell, pooled_cell, "pooled is the QSA layers' fp32 pooled keys a cell");
        check_eq((uint64_t) pooled->blocks, (uint64_t) g.n_qsa_layers(), "pooled runs one per QSA layer");
    }
    if (mtp_kv) {
        const uint64_t combined = (kv_q8 ? kv_q8->bytes_per_cell : 0) + (kv_scale ? kv_scale->bytes_per_cell : 0) +
                                  (pooled ? pooled->bytes_per_cell : 0);
        check_eq(mtp_kv->bytes_per_cell, combined, "mtp_kv carries the kv parts' combined bytes a cell");
        check_eq(mtp_kv->fixed_bytes, 0, "mtp_kv is per cell");
        // one position-major run a cell: the drafter's K, V, scale and pooled bytes have unequal natural runs
        // (512 / 16 / 128), which the run-major layout (every run bytes_per_cell / blocks) cannot represent -
        // a 3-run declaration truncated (11840 over 30 is not whole) and left the session file short of its
        // declared size (qfn_store_test's G4 round trip caught it)
        check_eq((uint64_t) mtp_kv->blocks, (uint64_t) 1, "mtp_kv is one position-major run a cell");
    }

    // every per-cell part's runs are equal (the store's run-major layout: bytes_per_cell / blocks exactly, or the
    // session file comes out runs x used x (bytes_per_cell / blocks) bytes - short of its declared size): the
    // declaration guard for the bug qfn_store_test's round trip caught on mtp_kv
    for (const sm::StatePart& p : s.state)
        if (p.bytes_per_cell != 0)
            check(p.bytes_per_cell % (uint64_t) std::max(1, p.blocks) == 0,
                  "a per-cell part's runs are equal (blocks divides bytes_per_cell)");

    // the fixed parts: the session's figures for this shape (the engine's carve, cited in qfn_spec.hpp)
    const sm::StatePart* gdn_p = by_name(s.state, "gdn");
    const sm::StatePart* conv = by_name(s.state, "conv_hist");
    const sm::StatePart* ple = by_name(s.state, "ple_hist");
    const sm::StatePart* tail = by_name(s.state, "indexer_tail");
    check(gdn_p && conv && ple && tail, "the fixed parts are named");
    if (gdn_p) {
        check_eq(gdn_p->fixed_bytes, gdn, "gdn is the session's GDN recurrence state for this shape");
        check_eq(gdn_p->bytes_per_cell, 0, "gdn is fixed");
        check(gdn_p->tiers == sm::Tier::vram, "gdn lives on the device");
    }
    if (conv) check_eq(conv->fixed_bytes, conv_hist, "conv_hist is the session's conv history for this shape");
    if (ple) check_eq(ple->fixed_bytes, ple_hist, "ple_hist is the session's PLE history for this shape");
    if (tail) check_eq(tail->fixed_bytes, indexer_tail, "indexer_tail is the session's tails+dead for this shape");

    // every fixed part is fixed, every per-cell part is per cell (a part is never both - model.hpp)
    for (const sm::StatePart& p : s.state) {
        const bool per_cell = p.bytes_per_cell != 0;
        const bool fixed = p.fixed_bytes != 0;
        check(!(per_cell && fixed), "a part is per cell or fixed, never both");
        if (p.name == "gdn" || p.name == "conv_hist" || p.name == "ple_hist" || p.name == "indexer_tail")
            check(fixed && !per_cell, "the four fixed parts are fixed");
    }

    // the caps (QFN's today), the compiled answer_reserve (the table's qfn row) and the determinism class
    check(s.caps.read_beside && s.caps.keep_read && s.caps.layer_pause, "the read caps");
    check(s.caps.images, "the family has a vision tower");
    check(s.caps.kv_host_tier, "the K/V host tier (the streaming window)");
    check(s.caps.parallel.size() == 2 && s.caps.parallel[0] == sm::ParallelMode::layer_split &&
              s.caps.parallel[1] == sm::ParallelMode::cpu_lane,
          "the parallel shapes are the layer split and the CPU lane");
    check(s.caps.drafts.size() == 1 && s.caps.drafts[0] == sm::DraftKind::mtp, "the drafter is the MTP head");
    check(s.caps.turbo.size() == 2 && s.caps.turbo[0] == "drop" && s.caps.turbo[1] == "skip",
          "the Turbo features are the engine's own names");
    check_eq((uint64_t) s.answer_reserve, 32768, "the answer_reserve is the table's qfn row");
    check(s.det == sm::DeterminismClass::E1, "the determinism class is E1");
    check(!s.placement.has_value(), "the family reports no placement until the split search prices one");

    // the unsized weight groups (the pack's tensors size them at bind - the DS4 unit-1 precedent)
    check(s.must.size() == 1 && s.must[0].name == "dense" && s.must[0].bytes == 0,
          "the dense group is declared, unsized");
    check(s.experts.size() == 1 && s.experts[0].n == (int) g.n_expert && s.experts[0].bytes_per_expert == 0,
          "the expert group is declared, unsized");
}

int main() {
    // Qwen4-35B-A3B (qwen4_35b_a3b()): 40 layers -> 10 QSA / 30 GDN, n_head_kv 2, head_dim 256,
    // idx_key_dim 128, idx_block 4, ssm 128 x 32, conv channels 8192, n_embd 2048, hc 4:
    //   kv_q8        10 * 2*2*256        =    10,240 a cell (20 runs)
    //   kv_scale     10 * 2*2*4*2        =       320 a cell (20 runs)
    //   pooled       10 * 128*4/4        =     1,280 a cell (10 runs)
    //   gdn          30 * 128*32*128*4   = 62,914,560   (the window's figure too - metal_state_test)
    //   conv_hist    30 * 8192*3*4       =  2,949,120   (the window's figure too)
    //   ple_hist      9 * 4*2048*4       =    294,912   (the window's figure too)
    //   indexer_tail 10 * (3*128*4+512)  =     20,480   (the session's - the store's figure, settled
    //                                                   qfn-mu6b-2; the window's ts is one row more, redundant
    //                                                   with pooled - metal_state.hpp's note)
    //   mtp_kv       10,240 + 320 + 1,280 = 11,840 a cell (1 run - the unequal K/V/scale/pooled runs)
    check_shape(strata::core::qwen4_35b_a3b(), "Qwen4-35B-A3B", 10240, 320, 1280, 62914560ull, 2949120ull,
                294912ull, 20480ull);
    // Flash-Next (the default ModelGeometry): 48 layers -> 12 QSA / 36 GDN, ssm 128 x 48, conv channels
    // 10240, n_embd 2560:
    //   kv_q8        12 * 1024           =    12,288 a cell (24 runs)
    //   kv_scale     12 * 32             =       384 a cell (24 runs)
    //   pooled       12 * 128            =     1,536 a cell (12 runs)
    //   gdn          36 * 128*48*128*4   = 113,246,208  (the window's figure too)
    //   conv_hist    36 * 10240*3*4      =  4,423,680  (the window's figure too)
    //   ple_hist      9 * 4*2560*4       =    368,640  (the window's figure too)
    //   indexer_tail 12 * 2048           =     24,576  (the session's)
    //   mtp_kv       12,288 + 384 + 1,536 = 14,208 a cell (1 run)
    check_shape(strata::core::ModelGeometry{}, "Flash-Next", 12288, 384, 1536, 113246208ull, 4423680ull,
                368640ull, 24576ull);

    // describe() is total: a pack that will not read lands the empty spec (the family's identity, zeros),
    // and bind() names the error (ARCH 3)
    {
        const sm::ModelSpec e = empty_spec();
        check(e.info.family == kFamily && e.info.architecture == "qwen4exp", "the empty spec carries the identity");
        check(e.state.empty() && e.must.empty() && e.experts.empty(), "the empty spec declares nothing else");
        sm::ModelConfig cfg;
        cfg.pack = "models/qfn/tests/no-such-pack.gguf";
        const sm::ModelSpec s = describe_config(cfg);
        check(s.info.family == kFamily && s.state.empty(), "describe_config lands the empty spec on a bad pack");
        Geometry geo;
        std::string err;
        bool threw = false;
        try {
            read_geometry(cfg.pack, geo, err);
        } catch (const std::exception&) {
            threw = true;   // the engine's reader throws on an unreadable file; describe_config catches it
        }
        check(threw, "read_geometry throws on a pack that is not there (describe_config lands the empty spec)");
    }

    if (failures != 0) {
        std::fprintf(stderr, "qfn_spec_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("qfn_spec_test: OK\n");
    return 0;
}