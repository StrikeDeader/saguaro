// src/kernels/dp4a_tile_bench.cpp - CPU-side cost of the Pascal dp4a tile's shared arithmetic
// (include/saguaro_qfn/kernels/dp4a_mmq.hpp), timed on the routed experts' shapes WITHOUT a GPU.
//
// This is not a prediction of the kernel's wall clock (no memory hierarchy, no tiling here) and the per-block
// numbers run the header's HOST reference for `dot4` (byte-wise, not the device's one-instruction `__dp4a`), so
// the MAC/s below is a scalar floor rather than the Pascal rate.  What it gives is the block-walk STRUCTURE's cost
// at the routed experts' shapes - the value/byte indexing and the fmaf chain - and the weight bytes and MAC counts
// per type, which is the read path the sm_61 kernel is bounded by.
//
//     build/dp4a_tile_bench [--rows 1536] [--cols 2048] [--toks 32]
#include "saguaro_qfn/kernels/dp4a_mmq.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace dk = strata::kernels::dp4a;

static volatile float g_sink;   // keeps the accumulator chain live through the timing loop (a file-scope volatile
                                // so the compiler cannot fold the walks away and GCC raises no set-but-unused)

namespace {

int arg_int(int argc, char** argv, const char* name, int dflt) {
    for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == name) return std::atoi(argv[i + 1]);
    return dflt;
}

// one expert's weights: `rows` rows x `cols` values in blocks of the kind, plus `toks` token activation rows.
struct Bench {
    int kind, blk_bytes, blk_values;
    std::vector<uint8_t> w;        // rows x (cols/blk_values)*blk_bytes
    std::vector<uint8_t> xq;       // toks x (cols/32) q8_1 blocks
    int rows, cols;
};

Bench make_bench(int kind, int rows, int cols, int toks, std::mt19937& rng) {
    Bench b;
    b.kind = kind;
    b.rows = rows;
    b.cols = cols;
    b.blk_values = (kind == dk::KIND_Q5_1 || kind == dk::KIND_Q8_0) ? 32 : 256;
    b.blk_bytes = dk::block_bytes(kind);   // the header's table, asserted against ggml-common.h in the .cu
    if (cols % b.blk_values != 0) {
        std::fprintf(stderr, "dp4a_tile_bench: cols %d not a multiple of %d (type %d): skipped\n", cols, b.blk_values, kind);
        std::exit(2);
    }
    const int64_t nblk = (int64_t) rows * (cols / b.blk_values);
    b.w.assign((size_t) nblk * b.blk_bytes, 0);
    std::uniform_int_distribution<int> byte_(0, 255), exp_(1, 30);
    for (int64_t k = 0; k < nblk; ++k) {
        uint8_t* blk = b.w.data() + (size_t) k * b.blk_bytes;
        for (int i = 0; i < b.blk_bytes; ++i) blk[i] = (uint8_t) byte_(rng);
        const uint16_t d = (uint16_t) (exp_(rng) << 10), dm = (uint16_t) (exp_(rng) << 10);
        if (kind == dk::KIND_Q6_K) {   // d is LAST
            blk[b.blk_bytes - 2] = d & 0xFF;
            blk[b.blk_bytes - 1] = d >> 8;
        } else {
            blk[0] = d & 0xFF; blk[1] = d >> 8; blk[2] = dm & 0xFF; blk[3] = dm >> 8;
        }
    }
    const int64_t nab = cols / 32;
    b.xq.assign((size_t) toks * nab * dk::Q81_BYTES, 0);
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    std::vector<float> x(32);
    for (int t = 0; t < toks; ++t)
        for (int64_t a = 0; a < nab; ++a) {
            for (int i = 0; i < 32; ++i) x[i] = u(rng);
            dk::q81_block(x.data(), b.xq.data() + ((size_t) t * nab + a) * dk::Q81_BYTES);
        }
    return b;
}

void run_bench(const Bench& b, int toks, double& macs_per_s, double& gbs) {
    const int nab = b.cols / 32;
    const int64_t nblk_row = b.cols / b.blk_values;
    const int64_t nab_w = b.blk_values / dk::QK_G1;   // activation blocks per weight block: 8 for the K-quants
                                                      // (a 256-value block spans eight 32-value q8_1 blocks)
    // warm a few rows so the weights miss L2 the way a read does; time the full [rows x toks] product.
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < toks; ++t) {
        const uint8_t* ax = b.xq.data() + (size_t) t * nab * dk::Q81_BYTES;
        for (int r = 0; r < b.rows; ++r) {
            const uint8_t* wr = b.w.data() + (size_t) r * nblk_row * b.blk_bytes;
            float acc = 0.0f;
            for (int64_t k = 0; k < nblk_row; ++k)
                dk::block_walk(b.kind, wr + (size_t) k * b.blk_bytes,
                               ax + (size_t) k * nab_w * dk::Q81_BYTES, acc);   // the kernel's dispatch
            g_sink = acc;   // never; keeps `acc` observable
        }
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (dt <= 0) { macs_per_s = gbs = 0; return; }
    const double nmac = (double) b.rows * b.cols * toks;
    const double wbytes = (double) b.rows * nblk_row * b.blk_bytes * toks;
    macs_per_s = nmac / dt;
    gbs = wbytes / dt / 1e9;
}

}  // namespace

int main(int argc, char** argv) {
    const int rows = arg_int(argc, argv, "--rows", 1536);
    const int cols = arg_int(argc, argv, "--cols", 2048);
    const int toks = arg_int(argc, argv, "--toks", 32);
    std::mt19937 rng(1u);
    const char* names[5] = {"Q4_K", "Q5_K", "Q6_K", "Q5_1", "Q8_0"};
    std::printf("dp4a_tile_bench (CPU, header walks): %d rows x %d cols x %d tokens per pass\n", rows, cols, toks);
    for (int kind = 0; kind < 5; ++kind) {
        if (cols % ((kind <= 2) ? 256 : 32) != 0) {   // cols must fit the type's block
            std::printf("  %-5s skipped (cols %% %d != 0)\n", names[kind], (kind <= 2) ? 256 : 32);
            continue;
        }
        Bench b = make_bench(kind, rows, cols, toks, rng);
        double warm_a, warm_b;
        run_bench(b, toks, warm_a, warm_b);           // one warmup so the timing pass is not the cold one
        double macs, gbs;
        run_bench(b, toks, macs, gbs);
        std::printf("  %-5s %8.1f M int8-MAC/s   %6.2f GB/s weights\n", names[kind], macs / 1e6, gbs);
    }
    return 0;
}
