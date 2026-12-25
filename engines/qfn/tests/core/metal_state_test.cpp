// engines/qfn/tests/core/metal_state_test.cpp - MU-6b: the Metal decode window's eight state parts, as declared by
// saguaro_qfn/core/metal_state.hpp (ref/DESIGN-metal-unify.md section 2 rule 2).  The declaration's shape (eight parts,
// the design's names in the design's order, the per-cell figures step.hpp committed) and its fixed figures - the
// window's own slot_alloc / checkpoint_save byte counts, read off the compiled geometry for both shapes the engine
// runs (Qwen4-35B-A3B and Qwen3.8-Flash-Next).  CPU only, no device: the declaration allocates nothing.
//
// Build (standalone, the house pattern for a pure-header unit; model.hpp needs C++20's std::span):
//   g++ -std=c++20 -O2 -I include -I engines/qfn/include -I runtime/exec/include
//       -I runtime/mem/include -I runtime/sample/include
//       engines/qfn/tests/core/metal_state_test.cpp -o metal_state_test
// (registered as a ctest target too - the top CMakeLists.txt's MAYA_BUILD_TESTS block, metal_state_test.)
#include "saguaro_qfn/core/metal_state.hpp"

#include "saguaro_qfn/core/compiled_geo.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace geo = strata::geo;
namespace core = strata::core;
using saguaro::model::StatePart;
using saguaro::model::Tier;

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

static const StatePart* by_name(const std::vector<StatePart>& parts, const std::string& name) {
    for (const StatePart& p : parts)
        if (p.name == name) return &p;
    return nullptr;
}

// One shape's declaration: the eight parts, the design's order and names, the per-cell figures, and the fixed
// figures the window's slot_alloc / checkpoint_save give for that shape's geometry.
static void check_shape(bool qwen4, uint64_t gdn, uint64_t conv_hist, uint64_t ple_hist, uint64_t indexer_tail) {
    geo::select(qwen4);
    const std::vector<StatePart> parts = core::metal_state_parts();
    const char* shape = qwen4 ? "Qwen4-35B-A3B" : "Flash-Next";

    // the design's eight parts, in the design's order
    static const char* kNames[8] = {"kv_q8", "kv_scale", "pooled", "gdn", "conv_hist", "ple_hist", "indexer_tail",
                                    "mtp_kv"};
    check_eq(parts.size(), 8, "eight state parts");
    for (int i = 0; i < 8 && i < (int) parts.size(); ++i) {
        std::string what = std::string("part ") + std::to_string(i) + " is " + kNames[i] + " (" + shape + ")";
        check(i < (int) parts.size() && parts[i].name == kNames[i], what.c_str());
    }

    // the per-cell figures: step.hpp's bytes (512+512, 16+16, 128 - pooled settled at 128 a cell by the MSL
    // stride, qfn-mu6b-2), and mtp_kv the kv parts combined
    const StatePart* kv_q8 = by_name(parts, "kv_q8");
    const StatePart* kv_scale = by_name(parts, "kv_scale");
    const StatePart* pooled = by_name(parts, "pooled");
    const StatePart* mtp_kv = by_name(parts, "mtp_kv");
    check(kv_q8 != nullptr && kv_scale != nullptr && pooled != nullptr && mtp_kv != nullptr, "the kv parts are named");
    if (kv_q8) {
        check_eq(kv_q8->bytes_per_cell, 512 + 512, "kv_q8 is 512+512 a cell");
        check_eq(kv_q8->fixed_bytes, 0, "kv_q8 is per cell");
        check(kv_q8->tiers == Tier::vram, "kv_q8 lives on the device");
        check_eq(kv_q8->layers.end - kv_q8->layers.begin, (uint64_t) geo::kQsaLayers, "kv_q8 spans the QSA layers");
    }
    if (kv_scale) check_eq(kv_scale->bytes_per_cell, 16 + 16, "kv_scale is 16+16 a cell");
    if (pooled) check_eq(pooled->bytes_per_cell, 128, "pooled is 128 a cell (the MSL stride's figure, qfn-mu6b-2)");
    if (mtp_kv) {
        const uint64_t combined = (kv_q8 ? kv_q8->bytes_per_cell : 0) + (kv_scale ? kv_scale->bytes_per_cell : 0) +
                                  (pooled ? pooled->bytes_per_cell : 0);
        check_eq(mtp_kv->bytes_per_cell, combined, "mtp_kv carries the kv parts' combined bytes a cell");
        check_eq(mtp_kv->fixed_bytes, 0, "mtp_kv is per cell");
    }

    // the fixed parts: the window's own figures for this shape
    const StatePart* gdn_p = by_name(parts, "gdn");
    const StatePart* conv = by_name(parts, "conv_hist");
    const StatePart* ple = by_name(parts, "ple_hist");
    const StatePart* tail = by_name(parts, "indexer_tail");
    check(gdn_p && conv && ple && tail, "the fixed parts are named");
    if (gdn_p) {
        check_eq(gdn_p->fixed_bytes, gdn, "gdn is the window's GDN state for this shape");
        check_eq(gdn_p->bytes_per_cell, 0, "gdn is fixed");
    }
    if (conv) check_eq(conv->fixed_bytes, conv_hist, "conv_hist is the window's conv history for this shape");
    if (ple) check_eq(ple->fixed_bytes, ple_hist, "ple_hist is the window's PLE history for this shape");
    if (tail) {
        check_eq(tail->fixed_bytes, indexer_tail, "indexer_tail is the window's indexer tails+dead for this shape");
        check_eq(tail->bytes_per_cell, 0, "indexer_tail is fixed");
    }
    // every fixed part is fixed, every per-cell part is per cell (a part is never both - model.hpp's StatePart)
    for (const StatePart& p : parts) {
        bool per_cell = p.bytes_per_cell != 0;
        bool fixed = p.fixed_bytes != 0;
        check(!(per_cell && fixed), "a part is per cell or fixed, never both");
        if (p.name == "gdn" || p.name == "conv_hist" || p.name == "ple_hist" || p.name == "indexer_tail")
            check(fixed && !per_cell, "the four fixed parts are fixed");
    }
}

int main() {
    // Qwen4-35B-A3B (select(true)): kLayers 40 -> 10 QSA / 30 GDN layers, kVHeads 32, kC 8192, kHCD 8192
    //   gdn          30 * 4*128*32*128 = 62,914,560
    //   conv_hist    30 * 4*8192*3     =  2,949,120
    //   ple_hist      4*9*8192         =    294,912
    //   indexer_tail 10 * (2048 + 512) =     25,600
    check_shape(true, 62914560ull, 2949120ull, 294912ull, 25600ull);
    // Flash-Next (select(false)): kLayers 48 -> 12 QSA / 36 GDN layers, kVHeads 48, kC 10240, kHCD 10240
    //   gdn          36 * 4*128*48*128 = 113,246,208
    //   conv_hist    36 * 4*10240*3    =  4,423,680
    //   ple_hist      4*9*10240        =    368,640
    //   indexer_tail 12 * (2048 + 512) =     30,720
    check_shape(false, 113246208ull, 4423680ull, 368640ull, 30720ull);

    if (failures != 0) {
        std::fprintf(stderr, "metal_state_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("metal_state_test: OK\n");
    return 0;
}