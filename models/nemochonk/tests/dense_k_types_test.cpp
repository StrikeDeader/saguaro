// models/nemochonk/tests/dense_k_types_test.cpp - PLAN-nc-dense-k-types step 1: the loader-level dense-type
// check, no card.  Over the committed fixture (dense_k_types_fixture.hpp - the dense tensor name + type lists
// of the four unsloth UD files and the two ggml-org ones) it asks every type test the GPU build's load path
// uses whether it takes each type:
//
//   ops::mat_supported   the `mat` lambda's gate (nc_model.cpp) and the head's - the GPU dense matmul path.
//                        On a card build this is nc_ops_gpu.cu's (mm_type: F32 / BF16 / Q8_0 / Q4_K / Q5_K /
//                        Q6_K); on this CPU build it is nc_ops_cpu.cpp's (mm_type || moe::type_supported).  The
//                        two agree on every type the fixture carries - the six dense types are taken by both,
//                        IQ4_XS by neither - so this check is faithful to the card build's answer here; the
//                        card build's own mm_type is compiled in the CUDA / HIP build (the REPORT's owed check).
//   moe::type_supported  the MoE library's set - the embedding reader's gate (nc_model.cpp's token_embd check,
//                        type_supported || F16), moe::row_bytes, and the CPU matmul's dense_mm fallback.
//   moe::row_bytes       the upload size the `mat` lambda, the tensor-parallel mat_rows and the head split all
//                        index by (a Q*_K row is a 256-value block, so a split must land on one - step 3).
//   moe::decode_row      the embedding reader's per-row decode (its correctness vs ggml is moe_ggml_test's;
//                        here just that an accepted type decodes and a refused one has no row bytes at all).
//   k::mm_act_of / k::mm_row_bytes   the mm library half of the GPU dense path - what nc_ops_gpu.cu dispatches
//                        to - carries the K-quants (the Q8_K activation rounding + the ggml block sizes).
//
// The plan names the paths to ask; each reduces to the predicates above, so this check asks all of them: the
// `mat` lambda (nc_model.cpp:347), the MTP block's tensors (they resolve through the same `mat` / mat_rows /
// shape_only, nc_model.cpp:511) and the head's matmul (the `mat` lambda, or head_split_on's split at
// nc_model.cpp:428) all gate on ops::mat_supported - head_split_on (nc_model.cpp:1648) is
// dev::on_device() && mat_supported(type) && !getenv("NEMOCHONK_HEAD_ONE"), whose type part is mat_supported's
// (the device / env conjuncts are not type tests); the embedding reader gates on moe::type_supported (+ F16)
// and decodes with decode_row (nc_model.cpp:419); the tensor-parallel split's grouped GEMV takes Q8_0 rows
// only (its gate `info(n).type != kTypeQ8_0 -> nullptr`, nc_model.cpp:386), so the K-quants refuse the split
// and load single-card through `mat` - the split refuses, not the file - and mat_rows indexes the rows by
// moe::row_bytes; shape_only (nc_model.cpp:400) is a shape descriptor with no type gate at all.
//
// The expected answer is the contract: the six dense types (F32 / BF16 / Q8_0 and the K-quants Q4_K / Q5_K /
// Q6_K) are taken everywhere; IQ4_XS - UD-IQ2_XXS's one layer's ffn - is carried by the MoE library and the
// CPU build, and refused by name on a card build (no MmWeight for it).  A regression that drops K-quant
// support turns this red.
//
// No card, no GPU, no fixtures: the type tests are the pure predicates the load path calls.
#include "nemochonk/model/nc_ops.hpp"

#include "nemochonk/kernels/mm.hpp"
#include "nemochonk/moe/moe.hpp"

#include "dense_k_types_fixture.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ops = nemochonk::model::ops;
namespace k = nemochonk::kernels;
namespace moe = nemochonk::moe;
namespace fx = nemochonk::test;

static int g_checks = 0, g_fail = 0;
#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::fprintf(stderr, __VA_ARGS__);                         \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

// the contract: the dense types the GPU build's matmul path takes (the six). The fixture's other type, IQ4_XS,
// is one the MoE library carries: the CPU build's dense path takes it too, a card build refuses it by name.
static bool dense_taken(uint32_t t) {
    return t == moe::kTypeF32 || t == moe::kTypeBF16 || t == moe::kTypeQ8_0 || t == moe::kTypeQ4_K ||
           t == moe::kTypeQ5_K || t == moe::kTypeQ6_K;
}

static bool library_carries(uint32_t t) { return dense_taken(t) || t == fx::kTypeIQ4_XS; }
#if NEMOCHONK_TEST_GPU_OPS
static bool mat_taken(uint32_t t) { return dense_taken(t); }
#else
static bool mat_taken(uint32_t t) { return library_carries(t); }
#endif

static const char* type_name(uint32_t t) {
    switch (t) {
    case moe::kTypeF32: return "F32";
    case moe::kTypeF16: return "F16";
    case moe::kTypeBF16: return "BF16";
    case moe::kTypeQ8_0: return "Q8_0";
    case moe::kTypeQ4_K: return "Q4_K";
    case moe::kTypeQ5_K: return "Q5_K";
    case moe::kTypeQ6_K: return "Q6_K";
    case fx::kTypeIQ4_XS: return "IQ4_XS";
    default: return "?";
    }
}

// one file's dense list against every type test the load path uses
static void check_file(const fx::DenseTypeFile& f) {
    for (size_t i = 0; i < f.count; ++i) {
        const fx::DenseType& d = f.tensors[i];
        const bool mat = mat_taken(d.type), want = library_carries(d.type);
        const std::string where = std::string(f.published) + " " + d.name + " (" + type_name(d.type) + ")";

        // the `mat` lambda / head / MTP gate: this build's own dense matmul
        CHECK(ops::mat_supported(d.type) == mat, "%s: mat_supported says %s, the contract says %s",
              where.c_str(), ops::mat_supported(d.type) ? "taken" : "refused", mat ? "taken" : "refused");
        // the MoE library's set: the embedding reader's gate, row_bytes, the CPU dense_mm fallback
        CHECK(moe::type_supported(d.type) == want, "%s: moe::type_supported disagrees with the contract",
              where.c_str());
        // the upload size every path indexes by: a taken type has row bytes, a refused one has none
        const size_t rb = moe::row_bytes(d.type, 256);   // 256: one Q*_K block, eight Q8_0 blocks
        CHECK((rb > 0) == want, "%s: moe::row_bytes(%s, 256) = %zu, expected %s", where.c_str(),
              type_name(d.type), rb, want ? "row bytes" : "none (refused)");

        if (want) {
            // the embedding reader decodes an accepted type's row (a zero block decodes, it does not throw)
            std::vector<uint8_t> raw(rb, 0);
            std::vector<float> out(256, -1.0f);
            bool threw = false;
            try {
                moe::decode_row(d.type, raw.data(), 256, out.data());
            } catch (...) {
                threw = true;
            }
            CHECK(!threw, "%s: decode_row threw on a zero block", where.c_str());
            bool finite = true;
            for (float v : out) finite = finite && std::isfinite(v);
            CHECK(finite, "%s: decode_row produced a non-finite value on a zero block", where.c_str());
        } else {
            // the refused seam: no row bytes means no upload, so the load path refuses the tensor by name
            CHECK(rb == 0, "%s: the refused type still has row bytes", where.c_str());
        }
    }
}

// the mm library half of the GPU dense path: it carries the K-quants (what nc_ops_gpu.cu's mm_type maps to)
static void check_mm_library() {
    CHECK(k::mm_act_of(k::MmWeight::Q4_K) == k::MmAct::Q8_K, "Q4_K does not take the Q8_K activations");
    CHECK(k::mm_act_of(k::MmWeight::Q5_K) == k::MmAct::Q8_K, "Q5_K does not take the Q8_K activations");
    CHECK(k::mm_act_of(k::MmWeight::Q6_K) == k::MmAct::Q8_K, "Q6_K does not take the Q8_K activations");
    // the ggml block sizes the GPU uploads at (moe::row_bytes' K-quant figures, the mm library's own)
    CHECK(k::mm_row_bytes(k::MmWeight::Q4_K, 256) == 144, "Q4_K row bytes %zu != 144",
          k::mm_row_bytes(k::MmWeight::Q4_K, 256));
    CHECK(k::mm_row_bytes(k::MmWeight::Q5_K, 256) == 176, "Q5_K row bytes %zu != 176",
          k::mm_row_bytes(k::MmWeight::Q5_K, 256));
    CHECK(k::mm_row_bytes(k::MmWeight::Q6_K, 256) == 210, "Q6_K row bytes %zu != 210",
          k::mm_row_bytes(k::MmWeight::Q6_K, 256));
}

int main() {
    for (const fx::DenseTypeFile& f : fx::kDenseTypeFiles) check_file(f);
    check_mm_library();
    std::printf("nemochonk_dense_k_types_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}