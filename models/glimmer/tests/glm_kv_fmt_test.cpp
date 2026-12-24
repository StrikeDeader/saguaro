// GL0.3a's format test: the INT4-g32 and INT8-g32 record round-trips vs Meta's formula (the job's listed
// input, qat_quantization_spec.json rev a40eef960bfb, transcribed here independently of the MAYA_HD
// quantisers it checks), the record layouts and the plan's byte figures (the 4,160 B/token INT4 and
// 6,760 B/token INT8: 13 layers x 2 sides x 2 heads x 80 / 130 B at head_dim 128), and the FP16 / F32
// records' load path.  The fp16 converter is the tree's verified one (f16_bits.hpp); every other step of
// the formula - the span rule, the /15, the 2^-24 floor, the rtne clamp, the nibble order, the metadata
// placement - is re-derived here from the spec's text.
#include "glimmer/kernels/glm_kv_fmt.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace glimmer::kernels;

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

// the deterministic stream the other GL0.3a tests use (splitmix64)
struct Rng {
    uint64_t s;
    float next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        const double u = (double) (z >> 11) * (1.0 / 9007199254740992.0);   // [0, 1)
        return (float) ((2.0 * u - 1.0) * 1000.0);
    }
};

// Meta's formula, transcribed from the spec's text: one group's expected codes + meta.  The fp16 rounding
// is the verified converter's; the span rule, the 2^-24 floor, the rtne and the clamps are this test's.
static void expect_group(const float* x, uint8_t* codes, uint16_t* meta) {
    std::memset(codes, 0, 16);
    float low = x[0], high = x[0];
    for (int i = 1; i < 32; ++i) {
        low = fminf(low, x[i]);
        high = fmaxf(high, x[i]);
    }
    const float span = (high - low > 0.0f) ? (high - low) : fabsf(high);
    float s = span / 15.0f;
    if (!(s > std::ldexp(1.0f, -24))) s = std::ldexp(1.0f, -24);   // the 2^-24 floor, derived here (not transcribed): a wrong literal in the formula fails this test
    const uint16_t sb = maya::kernels::f16_from_f32(s);
    const float scale = maya::kernels::f32_from_f16(sb);
    const uint16_t ob = maya::kernels::f16_from_f32(low / scale);
    const float offset = maya::kernels::f32_from_f16(ob);
    meta[0] = sb;
    meta[1] = ob;
    for (int i = 0; i < 32; ++i) {
        float q = std::nearbyintf(x[i] / scale - offset);
        q = q < 0.0f ? 0.0f : (q > 15.0f ? 15.0f : q);
        const int b = i / 2, sh = 4 * (i % 2);
        codes[b] = (uint8_t) (codes[b] | (uint8_t) (((uint32_t) q) << sh));
    }
}

static void check_group(const char* what, const std::vector<float>& g) {
    std::vector<uint8_t> codes_g(16, 0xAA), codes_e(16, 0x55);
    std::vector<uint16_t> meta_g(2, 0x1234), meta_e(2, 0xABCD);
    glm_int4_quant_group(g.data(), codes_g.data(), meta_g.data());
    expect_group(g.data(), codes_e.data(), meta_e.data());
    CHECK(std::memcmp(codes_g.data(), codes_e.data(), 16) == 0, "%s: codes differ", what);
    CHECK(meta_g[0] == meta_e[0] && meta_g[1] == meta_e[1], "%s: meta bits differ (%04x %04x vs %04x %04x)", what,
          meta_g[0], meta_g[1], meta_e[0], meta_e[1]);
    // the round-trip's bound: rtne's half-step in the group's own scale (the f32 division's slack on top)
    const float scale = maya::kernels::f32_from_f16(meta_g[0]);
    std::vector<float> deq(32);
    glm_int4_dequant_group(codes_g.data(), meta_g.data(), deq.data());
    float worst = 0.0f;
    for (int i = 0; i < 32; ++i) worst = fmaxf(worst, fabsf(g[i] - deq[i]));
    CHECK(worst <= 0.501f * scale + 1e-30f, "%s: round-trip error %.3g > half a step (%.3g)", what, worst,
          0.5f * scale);
    // the loader reads a whole RECORD back (codes then the group's metadata), bit for bit
    std::vector<uint8_t> rec((size_t) glm_int4_record_bytes(32));
    std::memcpy(rec.data(), codes_g.data(), 16);
    std::memcpy(rec.data() + 16, meta_g.data(), 4);
    for (int d = 0; d < 32; ++d) {
        const float v = glm_int4_g32_load(rec.data(), 32, d);
        CHECK(v == deq[d], "%s: loader dim %d reads %.9g, dequant says %.9g", what, d, v, deq[d]);
    }
}

// the INT8 record's round-trip: the scale bits vs the formula's transcription, the codes' clamp, the
// layout (hd codes then the FP16 scale), the load path.
static void check_int8(const char* what, const std::vector<float>& x) {
    const int64_t hd = (int64_t) x.size();
    float amax = 0.0f;
    for (float v : x) amax = fmaxf(amax, fabsf(v));
    float s = amax / 127.0f;
    if (!(s > std::ldexp(1.0f, -24))) s = std::ldexp(1.0f, -24);   // the 2^-24 floor, derived here (not transcribed)
    const uint16_t bits_e = maya::kernels::f16_from_f32(s);
    const uint16_t bits = glm_int8_scale_bits(amax);
    CHECK(bits == bits_e, "%s: scale bits %04x, the formula says %04x", what, bits, bits_e);
    const float scale = maya::kernels::f32_from_f16(bits);
    std::vector<int8_t> codes((size_t) hd);
    std::vector<uint8_t> rec((size_t) hd + 2);
    for (int64_t d = 0; d < hd; ++d) {
        maya::kernels::glm_int8_quant_value(x[(size_t) d], scale, &codes[(size_t) d]);
        rec[(size_t) d] = (uint8_t) codes[(size_t) d];
        // (int8_t cannot exceed 127; the floor -128 is what the clamp exists for)
        CHECK((int) codes[(size_t) d] >= -127, "%s: code %d below the clamp's floor", what,
              (int) codes[(size_t) d]);
    }
    std::memcpy(rec.data() + hd, &bits, 2);
    // the shared load path reads the record back, and the error stays inside the half-step
    float worst = 0.0f;
    for (int64_t d = 0; d < hd; ++d) {
        const float v = maya::kernels::glm_kv_load(rec.data(), maya::kernels::kGlmKvInt8G32, hd, d);
        CHECK(v == (float) codes[(size_t) d] * scale, "%s: load dim %d reads %.9g", what, (int) d, v);
        worst = fmaxf(worst, fabsf(x[(size_t) d] - v));
    }
    CHECK(worst <= 0.501f * scale + 1e-30f, "%s: round-trip error %.3g > half a step (%.3g)", what, worst,
          0.5f * scale);
    CHECK(maya::kernels::glm_kv_int8_scale_off(hd) == hd, "the INT8 scale's offset");
}

int main() {
    // the plan's byte figures
    CHECK(glm_int4_record_bytes(128) == 80, "INT4 record at hd 128 is %lld B, the plan says 80",
          (long long) glm_int4_record_bytes(128));
    CHECK(glm_int4_record_bytes(64) == 40 && glm_int4_record_bytes(256) == 160, "INT4 record bytes");
    CHECK(13 * 2 * 2 * glm_int4_record_bytes(128) == 4160, "the plan's 4,160 B/token INT4 figure");
    CHECK(maya::kernels::glm_kv_record_bytes(maya::kernels::kGlmKvInt8G32, 128) == 130,
          "INT8 record at hd 128 is %lld B, the plan says 130",
          (long long) maya::kernels::glm_kv_record_bytes(maya::kernels::kGlmKvInt8G32, 128));
    CHECK(13 * 2 * 2 * maya::kernels::glm_kv_record_bytes(maya::kernels::kGlmKvInt8G32, 128) == 6760,
          "the plan's 6,760 B/token INT8 figure");
    CHECK(glm_int4_groups(128) == 4 && glm_int4_groups(64) == 2, "group counts");

    // hand-crafted records: the nibble order (low first), the metadata's place after the codes, the load
    {
        const int64_t hd = 128;
        std::vector<uint8_t> rec((size_t) glm_int4_record_bytes(hd), 0);
        for (int d = 0; d < (int) hd; ++d) {
            const uint32_t q = (uint32_t) (d % 16);
            rec[d / 2] = (uint8_t) (rec[d / 2] | (q << (4 * (d % 2))));
        }
        for (int g = 0; g < 4; ++g) {
            uint16_t* meta = glm_int4_meta(rec.data(), hd, g);
            meta[0] = maya::kernels::f16_from_f32(0.25f);   // scale 1/4
            meta[1] = maya::kernels::f16_from_f32(-1.5f);   // offset -3/2
        }
        for (int d = 0; d < (int) hd; ++d) {
            const float want = ((float) (d % 16) - 1.5f) * 0.25f;
            const float got = glm_int4_g32_load(rec.data(), hd, d);
            CHECK(got == want, "hand-crafted record dim %d reads %.9g, want %.9g", d, got, want);
        }
    }

    // the INT4 groups: zeros, constants, the sign cases, the scale floor, magnitudes, random
    {
        check_group("all zero", std::vector<float>(32, 0.0f));
        check_group("all one", std::vector<float>(32, 1.0f));
        check_group("all -2.5", std::vector<float>(32, -2.5f));
        std::vector<float> pos_only(32), neg_only(32);
        for (int i = 0; i < 32; ++i) {
            pos_only[i] = 0.1f + 0.05f * i;
            neg_only[i] = -0.1f - 0.05f * i;
        }
        check_group("positive only", pos_only);
        check_group("negative only", neg_only);
        std::vector<float> tiny(32, 1e-7f);   // the span under the 2^-24 floor: the scale clamps
        check_group("the scale floor", tiny);
        std::vector<float> huge(32);
        for (int i = 0; i < 32; ++i) huge[i] = (i % 2 ? 1.0f : -1.0f) * 1e4f * (1.0f + 0.01f * i);
        check_group("large magnitudes", huge);
        Rng rng{0x5DEECE66Dull};
        for (int case_i = 0; case_i < 64; ++case_i) {
            std::vector<float> g(32);
            // the formula's own domain: the FP16 scale caps a group's span at 15 x 65504 (above it the
            // spec's scale overflows to inf); the trained model's post-QK-norm K and post-v_proj V stay
            // orders of magnitude below that, so the test stays inside it too
            const float mag = (case_i % 4 == 0) ? 1e-3f : (case_i % 4 == 1) ? 1e-1f
                                                                            : (case_i % 4 == 2) ? 1e1f : 1e2f;
            for (int i = 0; i < 32; ++i) g[i] = rng.next() * mag;
            char name[64];
            std::snprintf(name, sizeof name, "random group %d (mag %g)", case_i, mag);
            check_group(name, g);
        }
    }

    // the INT8 records: zeros, the clamp edges, random
    {
        check_int8("all zero", std::vector<float>(128, 0.0f));
        check_int8("all one", std::vector<float>(128, 1.0f));
        std::vector<float> edge(128, 0.0f);
        edge[0] = 3.0f;
        edge[7] = -3.0f;
        check_int8("the clamp edges", edge);
        Rng rng{0x2545F4914F6CDD1Dull};
        for (int case_i = 0; case_i < 32; ++case_i) {
            std::vector<float> x(64);
            const float mag = (case_i % 2) ? 1e-2f : 1e3f;
            for (float& v : x) v = rng.next() * mag;
            char name[64];
            std::snprintf(name, sizeof name, "random INT8 record %d", case_i);
            check_int8(name, x);
        }
    }

    // the F32 / FP16 records' load path (the ring's formats)
    {
        Rng rng{0x1234ABCDull};
        std::vector<float> x(64);
        for (float& v : x) v = rng.next();
        std::vector<float> f32rec(x);
        std::vector<uint16_t> f16rec(64);
        for (int d = 0; d < 64; ++d) f16rec[d] = maya::kernels::f16_from_f32(x[d]);
        for (int d = 0; d < 64; ++d) {
            CHECK(maya::kernels::glm_kv_load(f32rec.data(), maya::kernels::kGlmKvF32, 64, d) == x[d],
                  "F32 load dim %d", d);
            const float got = maya::kernels::glm_kv_load(f16rec.data(), maya::kernels::kGlmKvF16, 64, d);
            CHECK(fabsf(got - x[d]) <= 6.1e-4f * fabsf(x[d]) + 1e-30f, "F16 load dim %d reads %.9g, want %.9g", d,
                  got, x[d]);
        }
        CHECK(maya::kernels::glm_kv_record_bytes(maya::kernels::kGlmKvF32, 64) == 256 &&
                  maya::kernels::glm_kv_record_bytes(maya::kernels::kGlmKvF16, 64) == 128,
              "F32 / FP16 record bytes");
    }

    std::printf("glm_kv_fmt_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}