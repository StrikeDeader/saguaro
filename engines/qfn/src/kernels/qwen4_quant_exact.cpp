// src/kernels/qwen4_quant_exact.cpp - every routed-expert type of the Qwen4 quant ladder at Qwen4-35B-A3B's shape
// (2048 x 512), GPU and CPU, against the format's reference dot.
//
//     build/qwen4_quant_exact                 every gate/up x down pair unsloth's Qwen4 files use, then the CPU rows
//     build/qwen4_quant_exact GU/DN ...       the named pairs (ggml type names, e.g. iq1_s/iq2_xxs)
//
// GPU (native_expert_grouped: the decode kernels at 1 entry a group, the multi-entry kernels at 2..8): the activations
// are exactly representable in q8_1 (x = q * 2^-6 with a +-127 in every block and |sum q| <= 2048, so d, the codes and
// the block sum are the q8_1 block's exactly), and the reference is the float64 sum of ggml's to_float(weights) times
// those activations - the value the format's dot computes (llama.cpp's vec_dot_*_q8_1: integer sums of the codes, the
// block scales applied in float).  Gate and up (scratch, SAGUARO_GU_SWIGLU=0) are checked against it, and the down rows
// against the same sum over the q8_1 h the kernel wrote (the scratch's hq).  The bound is 2e-6 of sum |w x| per output
// (float32 accumulation; a weight rounded to BF16 - what --compat-bf16 did to the hc projections - is ~4e-3).  The
// decode-once kernels must also be bitwise equal to the per-entry ones (SAGUARO_OLD_IQ_MMVQ's).
// CPU (native_gu_rows / native_down_rows at 1..8 tokens): bitwise equal to ggml-cpu's own vec_dot (the reference).
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/kernel_geo.hpp"
#include "saguaro_qfn/kernels/cpu/native_expert.hpp"
#include "saguaro_qfn/kernels/iq_kernels.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace k = strata::kernels;
namespace cpu = strata::kernels::cpu;

namespace {

constexpr int64_t H = ::strata::geo::Qwen4Shape::kN, FF = ::strata::geo::Qwen4Shape::kFF;   // (main selects the shape)
int g_fail = 0;
bool g_fused = false;   // a fused gate/up + SwiGLU layout ran (its gate / up are checked through h)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
template<typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(strata::mem_route::routed_cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
int type_of(const std::string& name) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char* n = ggml_type_name((ggml_type) t);
        if (n && name == n) return t;
    }
    return -1;
}
const char* tn(int t) { return ggml_type_name((ggml_type) t); }

// `rows` rows of n values of type t: random codes, then finite block scales of a realistic size
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = ggml_row_size((ggml_type) t, n), bs = ggml_type_size((ggml_type) t);
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    auto half = [&](int e) { return (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (e << 10) | man(rng)); };
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == GGML_TYPE_IQ1_M) {   // its fp16 scale: the top nibbles of the four scale words (2^-11 .. 2^-3)
            const uint8_t nib = (uint8_t) ((sgn(rng) ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else if (t == GGML_TYPE_Q6_K) {   // d last
            const uint16_t h = half(ex(rng));
            std::memcpy(&w[o + bs - 2], &h, 2);
        } else {
            const bool km = t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K;
            const uint16_t h = half(km ? 1 + ex(rng) % 4 : ex(rng));
            std::memcpy(&w[o], &h, 2);
            if (km) { const uint16_t m = half(1 + ex(rng) % 4); std::memcpy(&w[o + 2], &m, 2); }
        }
    }
    return w;
}

std::vector<float> to_float(int t, const uint8_t* row, int64_t n) {
    std::vector<float> v((size_t) n);
    ggml_get_type_traits((ggml_type) t)->to_float(row, v.data(), n);
    return v;
}

struct Q81 { float d, s; int8_t q[32]; };   // a q8_1 block as read back (ds as floats)
Q81 read_q81(const uint8_t* p) {
    Q81 b;
    b.d = ggml_fp16_to_fp32(*(const ggml_fp16_t*) p);
    b.s = ggml_fp16_to_fp32(*(const ggml_fp16_t*) (p + 2));
    std::memcpy(b.q, p + 4, 32);
    return b;
}

// out = sum w a over n values, a from q8_1 blocks; bound = sum |w a|
std::pair<double, double> ref_dot(const std::vector<float>& w, const Q81* a, int64_t n) {
    double s = 0, m = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double x = (double) a[i / 32].q[i % 32] * a[i / 32].d, p = (double) w[(size_t) i] * x;
        s += p;
        m += std::fabs(p);
    }
    return {s, m};
}

// IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS: llama.cpp's CUDA dot applies the 4-bit scales in integers with C's truncating division
// (sumi * (2 ls + 1) / 8, (sumi0 ls0 + sumi1 ls1 + (sumi0 + sumi1) / 2) / 4, (ls sumi + sumi / 2) / 2) - its reference, not the float dequant's.  The
// signed grid codes come from to_float of the block with d = 1.
std::pair<double, double> ref_dot_t(int t, const uint8_t* row, int64_t n, const Q81* a) {
    if (t != GGML_TYPE_IQ2_XXS && t != GGML_TYPE_IQ2_XS && t != GGML_TYPE_IQ2_S && t != GGML_TYPE_IQ3_XXS)
        return ref_dot(to_float(t, row, n), a, n);
    const size_t bs = ggml_type_size((ggml_type) t);
    double s = 0, m = 0;
    for (int64_t b = 0; b < n / 256; ++b) {
        std::vector<uint8_t> blk(row + b * bs, row + (b + 1) * bs);
        const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t*) blk.data());
        const ggml_fp16_t one = ggml_fp32_to_fp16(1.0f);
        std::memcpy(blk.data(), &one, 2);
        const auto w1 = to_float(t, blk.data(), 256);
        for (int ib = 0; ib < 8; ++ib) {
            const Q81& x = a[b * 8 + ib];
            int ls0, ls1;
            if (t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ3_XXS) {
                uint32_t aux;
                std::memcpy(&aux, blk.data() + (t == GGML_TYPE_IQ3_XXS ? 66 + 4 * ib : 2 + 8 * ib + 4), 4);
                ls0 = ls1 = (int) (aux >> 28);
            } else {
                const uint8_t sc = blk[t == GGML_TYPE_IQ2_XS ? 66 + ib : 74 + ib];
                ls0 = sc & 0xF;
                ls1 = sc >> 4;
            }
            int s0 = 0, s1 = 0;
            for (int j = 0; j < 32; ++j) {
                const int ls = j < 16 ? ls0 : ls1;
                const int g = (int) std::lround(w1[(size_t) (ib * 32 + j)] / ((0.5 + ls) * (t == GGML_TYPE_IQ3_XXS ? 0.5 : 0.25)));
                (j < 16 ? s0 : s1) += g * x.q[j];
                m += std::fabs((double) w1[(size_t) (ib * 32 + j)] * d * x.q[j] * x.d);
            }
            const int sumi = t == GGML_TYPE_IQ2_XXS ? (s0 + s1) * (2 * ls0 + 1) / 8
                           : t == GGML_TYPE_IQ3_XXS ? (ls0 * (s0 + s1) + (s0 + s1) / 2) / 2
                           : (s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4;
            s += (double) d * x.d * sumi;
        }
    }
    return {s, m};
}

struct Worst {
    double r = 0;
    void add(double err, double mag) { if (mag > 0) r = std::max(r, err / mag); }
};

int check_gpu(int gu, int dt, std::mt19937& rng, cudaStream_t s, double& worst_gu, double& worst_dn) {
    if (!k::native_expert_supported(gu, dt, H, FF)) {
        std::printf("%-8s/%-8s GPU: no kernels (native_expert_supported is false)  FAIL\n", tn(gu), tn(dt));
        return 1;
    }
    const k::NativeExpertLayout L = k::native_expert_layout(gu, dt, H, FF);
    const int NB = 6, T = 8, cap = NB * T;
    const size_t slot = (L.bytes + 255) & ~(size_t) 255;
    std::vector<std::vector<uint8_t>> blob(NB);
    uint8_t* blobs = dalloc<uint8_t>(slot * NB);
    for (int b = 0; b < NB; ++b) {
        blob[b] = random_rows(gu, 2 * FF, H, rng);
        const auto d = random_rows(dt, H, FF, rng);
        blob[b].insert(blob[b].end(), d.begin(), d.end());
        if (blob[b].size() != L.bytes) { std::fprintf(stderr, "blob size\n"); std::exit(2); }
        ck(cudaMemcpy(blobs + slot * b, blob[b].data(), L.bytes, cudaMemcpyHostToDevice), "blob");
    }
    // T tokens of exactly representable activations
    std::uniform_int_distribution<int> qd(-127, 127);
    std::vector<float> x((size_t) T * H);
    for (int t = 0; t < T; ++t)
        for (int64_t b = 0; b < H / 32; ++b) {
            int q[32], sum;
            do {
                sum = 0;
                for (int j = 0; j < 32; ++j) { q[j] = qd(rng); sum += q[j]; }
                q[rng() % 32] = (rng() & 1) ? 127 : -127;
                sum = 0;
                for (int j = 0; j < 32; ++j) sum += q[j];
            } while (std::abs(sum) > 2048);
            for (int j = 0; j < 32; ++j) x[(size_t) t * H + b * 32 + j] = (float) q[j] * 0.015625f;
        }
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    uint8_t* xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
    k::quantize_q8_1_rows(dx, T, H, xq, s);
    std::vector<uint8_t> xqh((size_t) T * (H / 32) * 36);
    ck(cudaMemcpy(xqh.data(), xq, xqh.size(), cudaMemcpyDeviceToHost), "xq");
    std::vector<Q81> xa((size_t) T * (H / 32));
    for (size_t i = 0; i < xa.size(); ++i) {
        xa[i] = read_q81(xqh.data() + i * 36);
        double s0 = 0;
        for (int j = 0; j < 32; ++j) s0 += x[i * 32 + j];
        if (xa[i].d != 0.015625f || xa[i].s != (float) s0) { std::printf("activation block %zu is not exact\n", i); std::exit(2); }
    }
    const size_t fbytes = (size_t) cap * FF * 4, fa = (fbytes + 255) & ~(size_t) 255;
    const size_t scr_bytes = k::native_expert_scratch_bytes(cap, FF);
    uint8_t* scr = dalloc<uint8_t>(scr_bytes);
    float* out = dalloc<float>((size_t) cap * H);
    unsigned long long* ptr = dalloc<unsigned long long>(cap);
    int32_t *start = dalloc<int32_t>(cap + 1), *ng = dalloc<int32_t>(1), *dst = dalloc<int32_t>(cap), *tok = dalloc<int32_t>(cap);
    int bad = 0;
    // plans: n entries a group (1 = decode, 2..8 the multi-entry kernels), every blob a group, tokens 0..n-1 (+ a shift)
    for (const int per : {1, 2, 3, 4, 5, 8}) {
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, 0), tk, ds;
        for (int b = 0; b < NB; ++b) {
            p.push_back((unsigned long long) (blobs + slot * b));
            for (int j = 0; j < per; ++j) tk.push_back((j + b) % T);
            st.push_back(st.back() + per);
        }
        const int n = st.back(), ngh = NB;
        for (int e = 0; e < n; ++e) ds.push_back(n - 1 - e);   // reversed destinations
        ck(cudaMemcpy(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(ng, &ngh, 4, cudaMemcpyHostToDevice), "ng");
        ck(cudaMemcpy(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(tok, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice), "tok");
        std::vector<float> o[2];
        std::vector<uint8_t> hq;
        std::vector<float> gate((size_t) n * FF), up((size_t) n * FF);
        for (int old = 0; old < 2; ++old) {
            k::iq_set_old_kernels(old == 1);
            ck(cudaMemset(scr, 0xFF, scr_bytes), "scr");   // (NaN bits: a layout that fuses SwiGLU leaves gate / up so)
            ck(cudaMemset(out, 0xFF, (size_t) cap * H * 4), "out");
            k::native_expert_grouped(L, ptr, start, ng, dst, tok, NB, cap, xq, scr, out, s);
            ck(cudaStreamSynchronize(s), "run");
            o[old].resize((size_t) n * H);
            ck(cudaMemcpy(o[old].data(), out, o[old].size() * 4, cudaMemcpyDeviceToHost), "out");
            if (old == 0) {
                ck(cudaMemcpy(gate.data(), scr, gate.size() * 4, cudaMemcpyDeviceToHost), "gate");
                ck(cudaMemcpy(up.data(), scr + fa, up.size() * 4, cudaMemcpyDeviceToHost), "up");
                hq.resize((size_t) n * (FF / 32) * 36);
                ck(cudaMemcpy(hq.data(), scr + 3 * fa, hq.size(), cudaMemcpyDeviceToHost), "hq");
            }
        }
        k::iq_set_old_kernels(false);
        if (std::memcmp(o[0].data(), o[1].data(), o[0].size() * 4) != 0) {
            std::printf("  %s/%s %d a group: decode-once kernels differ from the per-entry ones  FAIL\n", tn(gu), tn(dt), per);
            ++bad;
        }
        Worst wg, wd;
        // the fused layouts (mode 8: Pascal / Volta; SAGUARO_GU_SWIGLU) write no gate / up floats - then the q8_1 h they
        // wrote is checked against the reference SwiGLU instead: every code within 1 of round(h / d), d the kernel's
        uint32_t gbits0;
        std::memcpy(&gbits0, gate.data(), 4);
        const bool floats = gbits0 != 0xFFFFFFFFu;
        size_t codes = 0, off1 = 0, off2 = 0;
        for (int b = 0; b < NB; ++b)
            for (int j = 0; j < per; ++j) {
                const int e = b * per + j, t = tk[(size_t) e];
                const Q81* a = &xa[(size_t) t * (H / 32)];
                std::vector<double> href((size_t) FF);
                for (int64_t r = 0; r < FF; ++r) {
                    const auto [g, gm] = ref_dot_t(gu, blob[b].data() + r * L.gu_row, H, a);
                    const auto [u, um] = ref_dot_t(gu, blob[b].data() + L.up_off + r * L.gu_row, H, a);
                    if (floats) {
                        wg.add(std::fabs(gate[(size_t) e * FF + r] - g), gm);
                        wg.add(std::fabs(up[(size_t) e * FF + r] - u), um);
                    }
                    href[(size_t) r] = g / (1.0 + std::exp(-g)) * u;
                }
                std::vector<Q81> h((size_t) FF / 32);
                for (size_t i = 0; i < h.size(); ++i) {
                    h[i] = read_q81(hq.data() + ((size_t) e * (FF / 32) + i) * 36);
                    for (int j = 0; j < 32; ++j) {
                        const double want = h[i].d != 0 ? std::nearbyint(href[i * 32 + j] / h[i].d) : 0.0;
                        const double dq = std::fabs(want - h[i].q[j]);
                        ++codes;
                        off1 += dq >= 1.0;
                        off2 += dq > 1.0;
                    }
                }
                for (int64_t r = 0; r < H; ++r) {
                    const auto [y, ym] = ref_dot_t(dt, blob[b].data() + L.down_off + r * L.d_row, FF, h.data());
                    wd.add(std::fabs(o[0][(size_t) ds[(size_t) e] * H + r] - y), ym);
                }
            }
        worst_gu = std::max(worst_gu, wg.r);
        worst_dn = std::max(worst_dn, wd.r);
        if (wg.r > 2e-6 || wd.r > 2e-6 || !std::isfinite(wg.r) || !std::isfinite(wd.r) || off2 || off1 * 100 > codes) {
            std::printf("  %s/%s %d a group: gate/up err %.3g%s, down err %.3g of sum|w x|; h codes off by 1: %zu, by more: %zu "
                        "of %zu  FAIL\n", tn(gu), tn(dt), per, wg.r, floats ? "" : " (fused: not written)", wd.r, off1, off2, codes);
            ++bad;
        }
        if (!floats) g_fused = true;
    }
    strata::mem_route::routed_cudaFree(blobs); strata::mem_route::routed_cudaFree(dx); strata::mem_route::routed_cudaFree(xq); strata::mem_route::routed_cudaFree(scr); strata::mem_route::routed_cudaFree(out);
    strata::mem_route::routed_cudaFree(ptr); strata::mem_route::routed_cudaFree(start); strata::mem_route::routed_cudaFree(ng); strata::mem_route::routed_cudaFree(dst); strata::mem_route::routed_cudaFree(tok);
    return bad;
}

// The CPU rows (the engine's own multi-token kernels where it has them) against ggml-cpu's vec_dot, bit for bit
int check_cpu(int gu, int dt, std::mt19937& rng, double& cpu_worst) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, dt, H, FF, f, err)) { std::printf("%-8s/%-8s CPU: %s  FAIL\n", tn(gu), tn(dt), err.c_str()); return 1; }
    auto blob = random_rows(gu, 2 * FF, H, rng);
    const auto d = random_rows(dt, H, FF, rng);
    blob.insert(blob.end(), d.begin(), d.end());
    std::normal_distribution<float> nd(0.f, 1.f);
    const int T = 8;
    std::vector<std::vector<uint8_t>> act(T, std::vector<uint8_t>(f.act_bytes)), hq(T, std::vector<uint8_t>(f.h_bytes));
    std::vector<const void*> ap(T), hp(T);
    for (int t = 0; t < T; ++t) {
        std::vector<float> x((size_t) H), h((size_t) FF);
        for (auto& v : x) v = nd(rng);
        for (auto& v : h) v = 0.05f * nd(rng);
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::native_quant_h(f, h.data(), hq[t].data());
        ap[t] = act[t].data();
        hp[t] = hq[t].data();
    }
    const auto* tg = ggml_get_type_traits_cpu((ggml_type) gu);
    const auto* td = ggml_get_type_traits_cpu((ggml_type) dt);
    int bad = 0;
    for (int nt = 1; nt <= T; ++nt) {
        std::vector<std::vector<float>> ff(nt, std::vector<float>((size_t) FF)), out(nt, std::vector<float>((size_t) H));
        std::vector<float*> fp(nt), op(nt);
        for (int t = 0; t < nt; ++t) { fp[t] = ff[t].data(); op[t] = out[t].data(); }
        cpu::native_gu_rows(f, blob.data(), ap.data(), nt, fp.data(), 0, (int) FF);
        cpu::native_down_rows(f, blob.data(), hp.data(), nt, op.data(), 0, (int) H);
        // one token: ggml's own dot, bit for bit; 2+ tokens: the engine's multi-token rows where it has them (the same
        // integer sums, the float additions in their own order - #152), within 1e-5 of the largest output
        size_t diff = 0;
        double dmax = 0, rmax = 0;
        for (int t = 0; t < nt; ++t) {
            for (int64_t r = 0; r < FF; ++r) {
                float g = 0.f, u = 0.f;
                tg->vec_dot((int) H, &g, 0, blob.data() + r * f.gu_row, 0, ap[t], 0, 1);
                tg->vec_dot((int) H, &u, 0, blob.data() + f.up_off + r * f.gu_row, 0, ap[t], 0, 1);
                const float ref = (g / (1.f + std::exp(-g))) * u;
                diff += std::memcmp(&ref, &ff[t][r], 4) != 0;
                dmax = std::max(dmax, (double) std::fabs(ref - ff[t][r]));
                rmax = std::max(rmax, (double) std::fabs(ref));
            }
            for (int64_t r = 0; r < H; ++r) {
                float y = 0.f;
                td->vec_dot((int) FF, &y, 0, blob.data() + f.down_off + r * f.d_row, 0, hp[t], 0, 1);
                diff += std::memcmp(&y, &out[t][r], 4) != 0;
                dmax = std::max(dmax, (double) std::fabs(y - out[t][r]));
                rmax = std::max(rmax, (double) std::fabs(y));
            }
        }
        if ((nt == 1 && diff) || !(dmax <= 1e-5 * rmax)) {
            std::printf("  %s/%s CPU %d tokens: %zu outputs differ from ggml's vec_dot, max %.3g of the largest  FAIL\n", tn(gu),
                        tn(dt), nt, diff, rmax > 0 ? dmax / rmax : dmax);
            ++bad;
        }
        cpu_worst = std::max(cpu_worst, rmax > 0 ? dmax / rmax : 0.0);
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ::strata::core::select_geometry(true);   // Qwen4-35B-A3B: the kernels and CPU rows run its shape
    // the gate / up floats are read from the scratch: the split launches write them (the fused SwiGLU does not)
    setenv("SAGUARO_GU_SWIGLU", "0", 1);
    ggml_cpu_init();
    // every gate/up x down pair of unsloth's Qwen4-35B-A3B GGUFs (tools/qfn/quant_census.py, layers 0-39), then the
    // remaining ladder types each once
    std::vector<std::pair<int, int>> pairs = {
        {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS},
        {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S}, {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S}, {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS},
        {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S}, {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}, {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS},
        {GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}, {GGML_TYPE_IQ3_S, GGML_TYPE_Q4_K}, {GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K},
        {GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K}, {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}, {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K},
        {GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}, {GGML_TYPE_Q6_K, GGML_TYPE_Q6_K}, {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0},
    };
    if (argc > 1) {
        pairs.clear();
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const size_t sl = a.find('/');
            const int g = sl == std::string::npos ? -1 : type_of(a.substr(0, sl)), d = sl == std::string::npos ? -1 : type_of(a.substr(sl + 1));
            if (g < 0 || d < 0) { std::fprintf(stderr, "%s: not GU/DOWN ggml type names\n", a.c_str()); return 2; }
            pairs.emplace_back(g, d);
        }
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(2048);
    std::printf("qwen4_quant_exact: %lld x %lld experts\n", (long long) H, (long long) FF);
    for (const auto& [gu, dt] : pairs) {
        double wg = 0, wd = 0, wc = 0;
        const int bad = check_gpu(gu, dt, rng, s, wg, wd);
        const int cbad = check_cpu(gu, dt, rng, wc);
        std::printf("%-8s/%-8s GPU 1-8 entries: gate/up err %.1e, down %.1e of sum|w x| (decode-once == per-entry); "
                    "CPU: 1 token == ggml's dot, 2-8 within %.1e: %s\n", tn(gu), tn(dt), wg, wd, wc, bad + cbad ? "FAIL" : "ok");
        g_fail += bad + cbad;
    }
    if (g_fused) std::printf("(this card's layout fuses gate / up with SwiGLU for some types: those are checked through the q8_1 h "
                             "they write, every code within 1 of round(silu(g) u / d) from the reference sums)\n");
    std::printf("qwen4_quant_exact: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}
