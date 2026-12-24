// models/nemochonk/tests/mm_gemv_parity_device_test.cpp - the GEMV rows-a-warp geometries on a card
// (PLAN-nc-speed-mmvq's nemochonk-device test): every R / RPW the tables and the tune hook can name runs bit
// for bit the card's default run's output - the dense Q8_0 GEMVs (kernels/mm.cu's mm and mm_q8_multi, each
// instantiation 1 / 4 / 8 rows a warp) and the grouped experts (moe/moe_gpu.cu's launch_gemv: the per-row
// gemv_kernel at R = 1, the MXFP4 rows kernel at RPW 2 / 4, and the old stage / per-row dispatch a cell of 0
// or one no kernel takes declines to), over moe's own buffer plan.  The tables' rule is that a cell is only
// speed (docs/MMVQ_IL_TABLE.md:6-8: every cell is bitwise native_mmvq's output); this is the card's half of
// the pin - the kernels' own bits under every geometry - where tests/mm_il_table_test.cpp is the off-card
// half (the map, the switch, the env rows, the guards).  A card run: label nemochonk-device, the manager
// runs it (a CPU-only build never registers it).
//
// The reference of every comparison is the tune-0 run - the card's own default: the table's cell on a keyed
// card (sm_75 / sm_61 / gfx1201), the old fixed dispatch everywhere else (mm_il_table.hpp's gemv_rows).  rc2
// ships the table path off until the card window measures it, so the test sets NEMOCHONK_MMVQ_IL=1 itself at
// the first line of main (before the read-once statics run) - the reference is then the table's cell on a
// keyed card as it always was.  Run with NEMOCHONK_MMVQ_IL=0 the same binary takes the old dispatch as the
// reference and every tune declines to it - the switch's on-card arm.  The synthetic weights / activations are
// deterministic (one LCG), so a failure is reproducible; nothing here reads a fixture or a real file.
#include "nemochonk/kernels/mm.hpp"
#include "nemochonk/kernels/mm_il_table.hpp"
#include "nemochonk/moe/moe.hpp"
#include "nemochonk/moe/moe_buffers.hpp"
#include "nemochonk/moe/moe_gpu.cuh"
#include "nemochonk/model/nc_dev.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace dev = nemochonk::model::dev;
namespace k = nemochonk::kernels;
namespace il = nemochonk::kernels::il_table;
namespace m = nemochonk::moe;

namespace {
int checks = 0, fails = 0;

// one LCG (uint32 wrap is defined): the same bytes on every run and every card
uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// one buffer's bits against the reference's; the first differing byte is reported once (as its f32 too)
void check_bits(const char* what, int tag, const void* a, const void* b, size_t n) {
    ++checks;
    const uint8_t* pa = (const uint8_t*) a;
    const uint8_t* pb = (const uint8_t*) b;
    for (size_t i = 0; i < n; ++i)
        if (pa[i] != pb[i]) {
            const size_t w = i & ~(size_t) 3;
            float fa = 0, fb = 0;
            std::memcpy(&fa, pa + w, 4);
            std::memcpy(&fb, pb + w, 4);
            std::printf("FAIL: %s #%d: byte %zu: %02x vs %02x (f32 at %zu: %g vs %g)\n", what, tag, i, pa[i], pb[i], w,
                        fa, fb);
            ++fails;
            return;
        }
}

// a Q8_0 block: the f16 scale (moe.hpp's f32_to_f16, the blocks' own packer; little-endian as ggml's) + 32
// int8 codes (mm.cu's kernel reads them the same way)
void q8_block(uint8_t* dst, float d, const int8_t* codes) {
    const uint16_t h = m::f32_to_f16(d);
    dst[0] = (uint8_t) (h & 0xff);
    dst[1] = (uint8_t) (h >> 8);
    std::memcpy(dst + 2, codes, 32);
}

// an MXFP4 block: the e8m0 scale byte + 16 nibble bytes (the low nibble value j, the high j + 16 - the order
// moe.hpp's wcode32 reads and the device's fp4_lut mirrors)
void mx_block(uint8_t* dst, uint8_t e8m0, const uint8_t* nib) {
    dst[0] = e8m0;
    std::memcpy(dst + 1, nib, 16);
}

// the activation pattern: 17 distinct values over any 32 consecutive (no all-zero Q8_0 block), small enough
// that no dot approaches an overflow
void act_fill(float* x, size_t n, int phase) {
    for (size_t i = 0; i < n; ++i) x[i] = 0.05f * (float) (((int) (i + phase)) % 17 - 8);
}

// ---- the dense Q8_0 GEMVs: mm and mm_q8_multi at every geometry the tables can name
void dense_parity() {
    std::printf("dense Q8_0 (mm / mm_q8_multi): in 3072, out 512 / 3072 / 4096 / 12288, rows 1 / 3 / 6 / 8\n");
    const size_t in = 3072;   // nano's dim
    const size_t rb = k::mm_row_bytes(k::MmWeight::Q8_0, in);
    const int outs[] = {512, 3072, 4096, 12288};   // the n_out classes 0 / 1 / 2 / 3's representatives (the
                                                    // head's 262144 is the 4th class's twin for the tables -
                                                    // one row per type - and an 855 MB matrix is no test's
                                                    // business)
    const int rows_set[] = {1, 3, 6, 8};           // the rows classes 0 / 1 / 2, and the family's cap
    const float scales[] = {0.5f, 0.25f, 0.125f, 1.0f};

    // the weights, once per out (shared across the row counts); host-built, then uploaded
    std::vector<dev::Buf> dW(4);
    for (int s = 0; s < 4; ++s) {
        std::vector<uint8_t> w((size_t) outs[s] * rb);
        uint32_t st = 12345u + (uint32_t) s;
        for (size_t o = 0; o < (size_t) outs[s]; ++o)
            for (size_t b = 0; b < in / 32; ++b) {
                int8_t codes[32];
                for (int j = 0; j < 32; ++j) codes[j] = (int8_t) ((lcg(st) & 255u) - 128);
                q8_block(w.data() + (o * in / 32 + b) * 34, scales[lcg(st) & 3], codes);
            }
        dW[s] = dev::Buf(w.size());
        dev::h2d(dW[s].get(), w.data(), w.size());
    }

    for (int rows : rows_set) {
        std::vector<float> x((size_t) rows * in);
        act_fill(x.data(), x.size(), rows);
        dev::Buf dx(x.size() * 4);
        dev::h2d(dx.get(), x.data(), x.size() * 4);

        // the singles' y, one buffer per out, and the multi's over the three smaller
        std::vector<dev::Buf> dy(4), dym(3);
        std::vector<std::vector<float>> y_s(4);
        for (int s = 0; s < 4; ++s) {
            dy[s] = dev::Buf((size_t) rows * outs[s] * 4);
            if (s < 3) dym[s] = dev::Buf((size_t) rows * outs[s] * 4);
        }
        k::MmSeg segs[3];
        for (int s = 0; s < 3; ++s) {
            segs[s].W = dW[s].get();
            segs[s].y = dym[s].as<float>();
            segs[s].out_dim = (size_t) outs[s];
            segs[s].ldy = (size_t) outs[s];
        }

        // the reference: tune 0 - the card's default (its table's cell, or the old dispatch)
        il::il_tune(il::kTypeQ8_0, 0);
        for (int s = 0; s < 4; ++s) {
            k::mm(dW[s].get(), k::MmWeight::Q8_0, dx.as<float>(), dy[s].as<float>(), (size_t) rows, (size_t) outs[s],
                  in, nullptr);
        }
        dev::sync();
        for (int s = 0; s < 4; ++s) {
            y_s[s].resize((size_t) rows * outs[s]);
            dev::d2h(y_s[s].data(), dy[s].get(), y_s[s].size() * 4);
        }

        // every tune the hook can name (0: the card's default; 1 / 4 / 8: every R the Q8_0 kernel
        // instantiates - a tune that does not cover the rows must fall back bit for bit, the guard,
        // mm_il_table.hpp's rows_valid), and the multi against the singles at it
        for (int r : {0, 1, 4, 8}) {
            il::il_tune(il::kTypeQ8_0, r);
            for (int s = 0; s < 4; ++s) {
                dev::zero(dy[s].get(), y_s[s].size() * 4);
                k::mm(dW[s].get(), k::MmWeight::Q8_0, dx.as<float>(), dy[s].as<float>(), (size_t) rows,
                      (size_t) outs[s], in, nullptr);
            }
            bool ok = k::mm_q8_multi(segs, 3, dx.as<float>(), (size_t) rows, in, nullptr);
            ++checks;
            if (!ok) std::printf("FAIL: mm_q8_multi declined at rows %d (it takes the GEMV path on a card)\n", rows);
            dev::sync();
            for (int s = 0; s < 4; ++s) {
                std::vector<float> got((size_t) rows * outs[s]);
                dev::d2h(got.data(), dy[s].get(), got.size() * 4);
                char tag[64];
                std::snprintf(tag, sizeof(tag), "mm r%d rows%d out%d", r, rows, outs[s]);
                check_bits(tag, 0, got.data(), y_s[s].data(), got.size() * 4);
            }
            for (int s = 0; s < 3; ++s) {
                std::vector<float> got((size_t) rows * outs[s]);
                dev::d2h(got.data(), dym[s].get(), got.size() * 4);
                char tag[64];
                std::snprintf(tag, sizeof(tag), "multi vs single r%d rows%d out%d", r, rows, outs[s]);
                check_bits(tag, 0, got.data(), y_s[s].data(), got.size() * 4);
            }
            if (!ok) ++fails;
        }
        il::il_tune(il::kTypeQ8_0, 0);
    }
}

// ---- the grouped experts: one synthetic tiny layer, the experts' type under test, every cell the hook can
// name.  dim / latent / ffn are multiples of 128 so the experts' rows are 4-byte aligned (the rows kernel's
// gate, moe_gpu.cu:1178) and T * k stays under the decode GEMV path's 64 items (moe_gpu.cu:1425)
void moe_parity(uint32_t t_exp) {
    const char* tname = t_exp == m::kTypeMXFP4 ? "MXFP4" : "Q8_0";
    std::printf("experts %s (launch_gemv): dim / latent / ffn 128, 4 experts, top 2, T 4\n", tname);
    m::LayerParams p;
    p.dim = 128;
    p.latent = 128;
    p.ffn = 128;
    p.experts = 4;
    p.top_k = 2;
    p.routed_scale = 3.16f;
    p.renorm = true;
    p.clamp = 16.0f;
    p.eps = 1e-5f;
    p.bias_in_score_space = true;
    const size_t T = 4;

    m::Layer L;
    L.p = p;
    L.t_gate = L.t_lat_down = L.t_lat_up = L.t_sh_up = L.t_sh_down = m::kTypeF32;
    L.t_up = L.t_down = t_exp;

    uint32_t st = 777u;
    std::vector<float> gate(p.experts * p.dim), lat_down(p.latent * p.dim), lat_up(p.dim * p.latent),
        sh_up(p.ffn * p.dim), sh_down(p.dim * p.ffn), bias(p.experts), routed_norm(p.latent);
    auto f32_fill = [&](float* v, size_t n) {
        for (size_t i = 0; i < n; ++i) v[i] = (float) ((lcg(st) & 2047u) - 1024) / 512.0f;
    };
    f32_fill(gate.data(), gate.size());
    f32_fill(lat_down.data(), lat_down.size());
    f32_fill(lat_up.data(), lat_up.size());
    f32_fill(sh_up.data(), sh_up.size());
    f32_fill(sh_down.data(), sh_down.size());
    f32_fill(bias.data(), bias.size());
    f32_fill(routed_norm.data(), routed_norm.size());

    const size_t rb_up = m::row_bytes(t_exp, p.latent), rb_dn = m::row_bytes(t_exp, p.ffn);
    std::vector<uint8_t> up(p.experts * p.ffn * rb_up), down(p.experts * p.latent * rb_dn);
    // the experts' blocks, one at a time: MXFP4's e8m0 scales stay tame (0.25 / 0.5 / 1 / 2) so no dot
    // approaches an overflow; Q8_0's scales alternate 0.25 / 0.5, the codes random
    auto fill_exp = [&](std::vector<uint8_t>& w, size_t nblocks) {
        for (size_t b = 0; b < nblocks; ++b) {
            if (t_exp == m::kTypeMXFP4) {
                uint8_t nib[16];
                for (int j = 0; j < 16; ++j) nib[j] = (uint8_t) (lcg(st) & 255u);
                mx_block(w.data() + b * 17, (uint8_t) (126 + (lcg(st) % 4)), nib);
            } else {
                int8_t codes[32];
                for (int j = 0; j < 32; ++j) codes[j] = (int8_t) ((lcg(st) & 255u) - 128);
                q8_block(w.data() + b * 34, (b & 1) ? 0.25f : 0.5f, codes);
            }
        }
    };
    const size_t blk = t_exp == m::kTypeMXFP4 ? 17 : 34;
    fill_exp(up, up.size() / blk);
    fill_exp(down, down.size() / blk);
    // the Layer's 2-D weights are raw bytes in every type; the dense parts are F32 here
    L.gate = (const uint8_t*) gate.data();
    L.lat_down = (const uint8_t*) lat_down.data();
    L.lat_up = (const uint8_t*) lat_up.data();
    L.sh_up = (const uint8_t*) sh_up.data();
    L.sh_down = (const uint8_t*) sh_down.data();
    L.bias = bias.data();
    L.routed_norm = routed_norm.data();
    L.up = up.data();
    L.down = down.data();

    std::vector<float> x(T * p.dim), routed(T * p.dim);
    act_fill(x.data(), x.size(), 3);
    act_fill(routed.data(), routed.size(), 11);

    const m::Plan P = m::moe_plan(L, T);
    m::Buffers B;
    m::moe_buffers_alloc(B, P, nullptr);
    m::moe_buffers_upload(B, L, x.data(), routed.data(), P, nullptr);

    // the cells the hook can name for this type: MXFP4 takes the rows kernel at 2 / 4 and the per-row kernel
    // at 1, 8 declines (rows_valid); Q8_0's experts run one activation row an item, so only 1 is taken and
    // 4 / 8 must decline to the old dispatch (the piece-3 fix, moe_gpu.cu's launch_gemv)
    const std::vector<int> tunes = t_exp == m::kTypeMXFP4 ? std::vector<int> {0, 1, 2, 4, 8}
                                                          : std::vector<int> {0, 1, 4, 8};
    m::MoeResult ref;
    for (int r : tunes) {
        il::il_tune((int) t_exp, r);
        m::MoeResult R;
        m::moe_gpu_run(B, L, T, nullptr);
        m::moe_buffers_download(B, R, T, P, nullptr);
        if (r == tunes[0]) {
            ref = R;
            continue;
        }
        // every seam the download carries, one at a time (margin stays with the CPU core - download
        // zeroes it, so there is nothing to compare); the picks' ids are int32, compared as bytes
        char tag[64];
        auto cmp = [&](const char* seam, const void* a, const void* b, size_t n) {
            std::snprintf(tag, sizeof(tag), "%s %s r%d", tname, seam, r);
            check_bits(tag, 0, a, b, n);
        };
        cmp("y", R.y.data(), ref.y.data(), R.y.size() * 4);
        cmp("acc", R.acc.data(), ref.acc.data(), R.acc.size() * 4);
        cmp("routed", R.routed.data(), ref.routed.data(), R.routed.size() * 4);
        cmp("shared", R.shared.data(), ref.shared.data(), R.shared.size() * 4);
        cmp("latent", R.latent.data(), ref.latent.data(), R.latent.size() * 4);
        cmp("logits", R.logits.data(), ref.logits.data(), R.logits.size() * 4);
        cmp("probs", R.probs.data(), ref.probs.data(), R.probs.size() * 4);
        cmp("sel", R.sel.data(), ref.sel.data(), R.sel.size() * 4);
        cmp("ids", R.ids.data(), ref.ids.data(), R.ids.size() * 4);
        cmp("weights", R.weights.data(), ref.weights.data(), R.weights.size() * 4);
    }
    il::il_tune((int) t_exp, 0);
    m::moe_buffers_free(B, nullptr);
}
}  // namespace

int main() {
    // rc2: the table path ships off until the card window measures it - this test's every comparison is the
    // table path's, so it turns the one switch on here, before the read-once statics run
    setenv("NEMOCHONK_MMVQ_IL", "1", 0);
    std::printf("nemochonk_mm_gemv_parity_device_test: the GEMV rows-a-warp geometries on this card, bit for bit\n");
    dense_parity();
    moe_parity(m::kTypeMXFP4);
    moe_parity(m::kTypeQ8_0);
    std::printf("nemochonk_mm_gemv_parity_device_test: %d checks, %d wrong\n", checks, fails);
    return fails ? 1 : 0;
}