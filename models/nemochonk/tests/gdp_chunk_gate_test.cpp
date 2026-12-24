// The chunked prefill's dispatch gate (N0.4): the rules alone, no device - gdp_chunk_path_of_cuda /
// gdp_chunk_path_of_hip and the tile sizes the launches, the opt-ins and this test all read (the
// gdn_chunk_arch_gate_test.cpp lesson: one definition, and the gate turns on the sizes the tiles are
// actually made of).  The G14 rule the CUDA half pins: a device whose OWN opt-in ceiling does not admit
// a TC tile never reaches it - the FP32 FMA scan takes the call.
#include "nemochonk/kernels/gdp_chunk.hpp"

#include <cstdio>

using namespace nemochonk::kernels;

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

int main() {
    // the tiles' sizes, as the header defines them - the launch sites and the gate read these same
    // constants, and a drift here is a drift in every kernel
    static_assert(kGdpChunkWmmaSmem == 49280, "the WMMA / HipWmma tile");
    static_assert(gdp_chunk_sm75_smem() == 41472, "the sm_75 scan tile");
    static_assert(gdp_chunk_kkt_smem(kGdpChunkD) == 33024, "the FMA kkt tile at the family's d");
    static_assert(gdp_chunk_ap_elems(kGdpChunkR) == 3072, "the FMA A + P tile at the family's r");
    static_assert(gdp_chunk_sm75_tiles() == 4224, "the sm_75 T + P tiles in halves");
    CHECK(kGdpChunkM == 48 && kGdpChunkCH == 16 && kGdpChunkSEG == 32, "the family's chunk geometry");
    // the FMA kkt tile (padded rows) stays under the 48 KB default for every d the tier admits (d <= 128)
    static_assert(gdp_chunk_kkt_smem(kGdpChunkD) <= 48 * 1024, "constexpr");
    // the TC tiles are past the 48 KB default (the WMMA / HipWmma one) or under it (the sm_75 one, no
    // opt-in needed there); the CUDA gate reads the device's OWN ceiling either way
    static_assert(kGdpChunkWmmaSmem > 48 * 1024 - 1024, "constexpr");
    static_assert(gdp_chunk_sm75_smem() <= 48 * 1024, "constexpr");

    // ---- CUDA: cc 6.x (the P40 and friends) always the FMA scan, whatever the ceiling says
    CHECK(gdp_chunk_path_of_cuda(60, 49152) == GdpChunkTier::Fma, "GP100");
    CHECK(gdp_chunk_path_of_cuda(61, 49152) == GdpChunkTier::Fma, "the P40");
    CHECK(gdp_chunk_path_of_cuda(61, 98304) == GdpChunkTier::Fma, "the P40, a big ceiling");
    static_assert(gdp_chunk_path_of_cuda(61, 49152) == GdpChunkTier::Fma, "constexpr");

    // cc 70-74: the WMMA tier where its 49280 B tile fits the device's OWN opt-in, else the FMA scan
    CHECK(gdp_chunk_path_of_cuda(70, 98304) == GdpChunkTier::Wmma, "V100");
    CHECK(gdp_chunk_path_of_cuda(70, kGdpChunkWmmaSmem) == GdpChunkTier::Wmma, "exactly at the tile");
    CHECK(gdp_chunk_path_of_cuda(70, kGdpChunkWmmaSmem - 1) == GdpChunkTier::Fma, "a byte short");
    CHECK(gdp_chunk_path_of_cuda(70, 0) == GdpChunkTier::Fma, "the card said nothing: refuse");
    CHECK(gdp_chunk_path_of_cuda(70, -1) == GdpChunkTier::Fma, "a failed query: refuse");
    static_assert(gdp_chunk_path_of_cuda(72, 98304) == GdpChunkTier::Wmma, "constexpr");

    // cc 75+ (the T4 and newer): the hi/lo tier wherever its 41472 B tile fits - it is the smaller tile,
    // so a ceiling that admits it also admits nothing the WMMA tier would run on (49280 > 41472: the
    // "WMMA fits, hi/lo does not" case cannot occur); below it, the FMA scan
    CHECK(gdp_chunk_path_of_cuda(75, 65536) == GdpChunkTier::Sm75, "the T4");
    CHECK(gdp_chunk_path_of_cuda(75, gdp_chunk_sm75_smem()) == GdpChunkTier::Sm75, "exactly at the tile");
    CHECK(gdp_chunk_path_of_cuda(75, gdp_chunk_sm75_smem() - 1) == GdpChunkTier::Fma,
          "the hi/lo tile refused: the FMA scan (the WMMA tile is the larger one)");
    CHECK(gdp_chunk_path_of_cuda(75, kGdpChunkWmmaSmem - 1) == GdpChunkTier::Sm75,
          "past the hi/lo tile, short of the WMMA one: still hi/lo");
    CHECK(gdp_chunk_path_of_cuda(75, 0) == GdpChunkTier::Fma, "the card said nothing: refuse");
    CHECK(gdp_chunk_path_of_cuda(80, 167936) == GdpChunkTier::Sm75, "A100");
    CHECK(gdp_chunk_path_of_cuda(86, 102400) == GdpChunkTier::Sm75, "the 3090");
    CHECK(gdp_chunk_path_of_cuda(89, 102400) == GdpChunkTier::Sm75, "the 4090");
    CHECK(gdp_chunk_path_of_cuda(90, 232448) == GdpChunkTier::Sm75, "H100");
    CHECK(gdp_chunk_path_of_cuda(0, 98304) == GdpChunkTier::Fma, "a failed cc query: refuse");
    CHECK(gdp_chunk_path_of_cuda(-1, 98304) == GdpChunkTier::Fma, "nonsense: refuse");
    static_assert(gdp_chunk_path_of_cuda(75, 65536) == GdpChunkTier::Sm75, "constexpr");

    // ---- HIP: gfx11 / gfx12 take the new WMMA tier (the tile is under RDNA's 64 KB LDS - no opt-in
    // reads here); every other card, and a build whose arch list carries no WMMA card, the FMA scan
    CHECK(gdp_chunk_path_of_hip("gfx1201", 1) == GdpChunkTier::HipWmma, "mortar's card");
    CHECK(gdp_chunk_path_of_hip("gfx1200", 1) == GdpChunkTier::HipWmma, "gfx1200");
    CHECK(gdp_chunk_path_of_hip("gfx1100", 1) == GdpChunkTier::HipWmma, "gfx1100");
    CHECK(gdp_chunk_path_of_hip("gfx1101", 1) == GdpChunkTier::HipWmma, "gfx1101");
    CHECK(gdp_chunk_path_of_hip("gfx1150", 1) == GdpChunkTier::HipWmma, "gfx1150");
    CHECK(gdp_chunk_path_of_hip("gfx1030", 1) == GdpChunkTier::Fma, "RDNA2: no WMMA");
    CHECK(gdp_chunk_path_of_hip("gfx906", 1) == GdpChunkTier::Fma, "CDNA: no WMMA");
    CHECK(gdp_chunk_path_of_hip("gfx1201", 0) == GdpChunkTier::Fma, "a build without WMMA");
    CHECK(gdp_chunk_path_of_hip(nullptr, 1) == GdpChunkTier::Fma, "no arch name: refuse");
    static_assert(gdp_chunk_path_of_hip("gfx1201", 1) == GdpChunkTier::HipWmma, "constexpr");

    // ---- the launch shapes (N0.11): the table's size, the default being N0.4's own launches, the
    // staging constraint (the kkt kernel stages a row per thread: kkt_block >= kGdpChunkM), and the
    // setter's clamp (an out-of-range index lands on the default - the card batch cannot wedge it)
    static_assert(kGdpChunkNSHapes == 3, "the candidate table");
    static_assert(kGdpChunkShapes[0].scan_block == 64 && kGdpChunkShapes[0].kkt_block == 128 &&
                      kGdpChunkShapes[0].seg == kGdpChunkSEG,
                  "constexpr");
    for (int i = 0; i < kGdpChunkNSHapes; ++i) {
        CHECK(kGdpChunkShapes[i].kkt_block >= kGdpChunkM, "the kkt staging fits the block");
        CHECK(kGdpChunkShapes[i].scan_block > 0 && kGdpChunkShapes[i].seg > 0, "the shapes are positive");
    }
    CHECK(gdp_chunk_shape().scan_block == 64 && gdp_chunk_shape().kkt_block == 128 &&
              gdp_chunk_shape().seg == 32,
          "the load-time default is N0.4's launches");
    gdp_chunk_set_shape(-1);
    CHECK(gdp_chunk_shape().scan_block == 64, "the setter clamps a negative index to the default");
    gdp_chunk_set_shape(kGdpChunkNSHapes);
    CHECK(gdp_chunk_shape().seg == 32, "the setter clamps a past-the-table index to the default");
    gdp_chunk_set_shape(2);
    CHECK(gdp_chunk_shape().seg == 16 && gdp_chunk_shape().kkt_block == 64, "the setter selects");
    gdp_chunk_set_shape(0);

    // ---- the build's own tile maxes (the backend macro the family CMake seat defines)
#if defined(NEMOCHONK_BACKEND_CPU)
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Fma) == kGdpChunkCH, "CPU: Fma");
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Wmma) == 0, "CPU: no Wmma");
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Sm75) == 0, "CPU: no Sm75");
    CHECK(gdp_chunk_tile_max(GdpChunkTier::HipWmma) == 0, "CPU: no HipWmma");
#elif defined(NEMOCHONK_BACKEND_CUDA)
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Fma) == kGdpChunkCH, "CUDA: Fma");
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Wmma) == kGdpChunkCH, "CUDA: Wmma");
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Sm75) == kGdpChunkCH, "CUDA: Sm75");
    CHECK(gdp_chunk_tile_max(GdpChunkTier::HipWmma) == 0, "CUDA: no HipWmma");
#elif defined(NEMOCHONK_BACKEND_HIP)
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Fma) == kGdpChunkCH, "HIP: Fma");
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Wmma) == 0, "HIP: no Wmma");
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Sm75) == 0, "HIP: no Sm75");
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
    CHECK(gdp_chunk_tile_max(GdpChunkTier::HipWmma) == kGdpChunkCH, "HIP: HipWmma");
#else
    CHECK(gdp_chunk_tile_max(GdpChunkTier::HipWmma) == 0, "HIP: no WMMA card in the arch list");
#endif
#else
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Fma) == kGdpChunkCH, "no backend macro: the Fma tier");
    CHECK(gdp_chunk_tile_max(GdpChunkTier::Wmma) == 0, "no backend macro: no Wmma");
#endif

    if (g_fail == 0) std::printf("nemochonk_gdp_chunk_gate_test: ok\n");
    return g_fail ? 1 : 0;
}