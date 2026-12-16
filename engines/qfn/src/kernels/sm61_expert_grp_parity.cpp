// src/kernels/sm61_expert_grp_parity.cpp - SAGUARO_SM61_EXPERT_GRP's grouped dp4a expert kernel (sm61_expert_grp.cuh,
// issue #16's port) against the kernels it replaces, on Qwen4's own shape (n_embd 2048, n_ff 512): random Q4_K / Q5_K /
// Q6_K / Q8_0 gate/up and Q4_K / Q5_K / Q6_K / Q8_0 downs, synthetic blobs, no model.
//
//     build/sm61_expert_grp_parity <ref file> dump    the switch OFF arm: run the calls, write the reference
//                                                     (ctest sm61_expert_grp_parity_ref, SAGUARO_SM61_EXPERT_GRP=0)
//     build/sm61_expert_grp_parity <ref file> check   the switch ON arm: re-run and compare
//                                                     (ctest sm61_expert_grp_parity, SAGUARO_SM61_EXPERT_GRP=1
//                                                      and SAGUARO_SM61_EXPERT_GRP_SM75=1)
//
// Two arms of one binary because the switches are read once per process (the lambda's statics): this file sets them
// before the first kernel call (q8_one_copy_parity's pattern, the ctest ENVIRONMENT properties matching), and selects
// the Qwen4 geo (compiled_geo.hpp's select(), the engine's load-time call) so the dispatching entry points route to
// the compiled Qwen4 copy - the one the kernel exists in.  Needs a GPU and compute capability 6.1 - or 7.5, where
// the kernel is gated in by SAGUARO_SM61_EXPERT_GRP_SM75=1, which the check arm sets itself; elsewhere both arms
// skip (77).  On a 7.5 card the off arm's reference is what the card's other expert paths answer (KQL's Turing
// default there, the per-entry kernels on a P40) - the same row_dot bits, the bound below covering the re-ordering.
//
// The bound: the kernel is NOT row_dot's summation tree - the same terms in another order - and the fused call
// requantizes the SwiGLU output to q8_1 between the two products, so a last-bit gate/up difference can flip a code:
// the tolerance cases are held to the house activation-rounding bound (relative L1 3e-2 of the off arm's values,
// native_expert_parity's), with the measured relative L1/L2 and the hq code differences printed per case.  The
// fall-throughs must be BITWISE: a shape the guard declines (2560) and a type the kernel does not cover (Q2_0 both
// halves) take the current kernels and must equal the off arm's bits word for word.  The unaligned-base case (check
// arm only) runs zero blobs with the first group's base +1 - the kernel's byte-at-a-time copy path - against the same
// run aligned: the same bits, and nothing but zeros written (zero weights).  The down_off misalignment fall-through
// is not constructible here: native_expert_layout derives down_off, and for these shapes it is always a 16-byte
// multiple (2 * n_ff * gu_row), so that half of the check is launch-time insurance the layout cannot violate.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/core/compiled_geo.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;
int g_out_diffs = 0, g_hq_diffs = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 42: return "Q2_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 8: return "Q8_0";
        default: return "?";
    }
}
int block_values(int t) { return t == 42 ? 64 : t == 8 ? 32 : 256; }

// `rows` rows of `n` values of format t: random bytes, then a finite fp16 scale in every block - Q6_K's is the
// block's LAST two bytes (d @ 208: ql@0 qh@128 scales@192 d@208), the Q4_K / Q5_K ones its first two plus dmin
// (@ 2, whose scales start at 4), Q8_0's its first two (d @ 0 - offset 2 is its qs, left random)
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        const int e = t == 12 || t == 13 ? 1 + ex(rng) % 4 : ex(rng);
        const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (e << 10) | man(rng));
        std::memcpy(t == 14 ? &w[o + 208] : &w[o], &h, 2);
        if (t == 12 || t == 13) {   // dmin, the second fp16, as small
            const int em = 1 + ex(rng) % 4;
            const uint16_t m = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (em << 10) | man(rng));
            std::memcpy(&w[o + 2], &m, 2);
        }
    }
    return w;
}

struct Rec {
    std::vector<uint32_t> out;
    std::vector<uint8_t> hq;
};

// one window's worth of expert calls on one format pair, as native_grouped_parity's Setup (minus its v1 toggle):
// gate rows | up rows (format gu, H values each) | down rows (format dt, FF values each) in one blob per expert
struct Setup {
    k::NativeExpertLayout L;
    int T = 0, K = 0, cap = 0, n_blobs = 0;
    int active_lo = 0, active_hi = 0;
    size_t slot = 0;
    uint8_t* blobs = nullptr;
    uint8_t* xq = nullptr;
    uint8_t* scr = nullptr;
    size_t scr_bytes = 0;
    float* out = nullptr;
    size_t out_floats = 0;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *n = nullptr, *dst = nullptr, *tok = nullptr;

    Setup(int gu, int dt, int64_t H, int64_t FF, int tokens, int k_per_token, int blobs_n, std::mt19937& rng,
          cudaStream_t s, bool zero_blobs = false) {
        L = k::native_expert_layout(gu, dt, H, FF);
        T = tokens; K = k_per_token; cap = T * K; n_blobs = blobs_n;
        slot = (L.bytes + 255) & ~(size_t) 255;
        blobs = dalloc<uint8_t>(slot * (size_t) n_blobs);
        for (int b = 0; b < n_blobs; ++b) {
            std::vector<uint8_t> blob;
            if (zero_blobs) {
                blob.assign((size_t) L.bytes, 0);
            } else {
                auto gu_rows = random_rows(gu, 2 * FF, H, rng);
                auto down = random_rows(dt, H, FF, rng);
                blob.insert(blob.end(), gu_rows.begin(), gu_rows.end());
                blob.insert(blob.end(), down.begin(), down.end());
            }
            if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
            ck(cudaMemcpy(blobs + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        k::quantize_q8_1_rows(dx, T, H, xq, s);
        ck(cudaStreamSynchronize(s), "quantize");
        cudaFree(dx);
        scr_bytes = k::native_expert_scratch_bytes(cap, FF);
        scr = dalloc<uint8_t>(scr_bytes);
        out_floats = (size_t) cap * H;
        out = dalloc<float>(out_floats);
        ptr = dalloc<unsigned long long>(cap);
        start = dalloc<int32_t>(cap + 1);
        n = dalloc<int32_t>(1);
        dst = dalloc<int32_t>(cap);
        tok = dalloc<int32_t>(cap);
    }
    ~Setup() {
        cudaFree(blobs); cudaFree(xq); cudaFree(scr); cudaFree(out);
        cudaFree(ptr); cudaFree(start); cudaFree(n); cudaFree(dst); cudaFree(tok);
    }
    // groups of these sizes from entry `base` on, each its own blob, scattered destinations, random tokens
    int plan_sizes(const std::vector<int>& sizes, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> tk(0, T - 1);
        std::vector<int> order(n_blobs);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, base), tk_v, ds(cap);
        for (const int m : sizes) {
            p.push_back((unsigned long long) (blobs + slot * (size_t) order[p.size() % order.size()]));
            st.push_back(st.back() + m);
        }
        if (st.back() > cap) { std::fprintf(stderr, "plan: %d entries > cap %d\n", st.back(), cap); std::exit(2); }
        const int ng = (int) p.size();
        active_lo = base;
        active_hi = st.back();
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), rng);
        for (int e = 0; e < cap; ++e) tk_v.push_back(tk(rng));
        if (ng) ck(cudaMemcpy(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(n, &ng, 4, cudaMemcpyHostToDevice), "n");
        ck(cudaMemcpy(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(tok, tk_v.data(), tk_v.size() * 4, cudaMemcpyHostToDevice), "tok");
        return ng;
    }
    // `out` and the active hq rows after one call from the NaN pattern, the scratch holding `junk`
    Rec result(int64_t gy, int junk, cudaStream_t s) {
        ck(cudaMemset(out, 0xFF, out_floats * 4), "memset");
        ck(cudaMemset(scr, junk, scr_bytes), "memset");
        k::native_expert_grouped(L, ptr, start, n, dst, tok, cap, cap, xq, scr, out, s, gy);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<uint32_t> o(out_floats);
        ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        const size_t fa = ((size_t) cap * L.n_ff * sizeof(float) + 255) & ~(size_t) 255;
        const size_t qrow = (size_t) (L.n_ff / 32) * 36;
        const size_t qb = (size_t) (active_hi - active_lo) * qrow;
        std::vector<uint8_t> hq(qb);
        if (qb) ck(cudaMemcpy(hq.data(), scr + 3 * fa + active_lo * qrow, qb, cudaMemcpyDeviceToHost), "active hq");
        return { std::move(o), std::move(hq) };
    }
};

float word_f(uint32_t w) {
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

void cmp_tol(const char* tag, int gu, int dt, int64_t H, int64_t FF, const Rec& ref, const Rec& got) {
    double num = 0, den = 0, num2 = 0, den2 = 0;
    size_t diffs = 0, bad = 0;
    if (ref.out.size() != got.out.size() || ref.hq.size() != got.hq.size()) {
        std::printf("%-8s %-6s %-6s %5lld x %4lld record sizes differ (%zu/%zu, %zu/%zu)  FAIL\n", tag, name_of(gu), name_of(dt),
                    (long long) H, (long long) FF, ref.out.size(), got.out.size(), ref.hq.size(), got.hq.size());
        ++g_fail;
        return;
    }
    for (size_t i = 0; i < ref.out.size(); ++i) {
        const float r = word_f(ref.out[i]);
        if (!std::isnan(r)) { den += std::fabs((double) r); den2 += (double) r * r; }
        if (ref.out[i] == got.out[i]) continue;
        ++diffs;
        const float g = word_f(got.out[i]);
        if (std::isnan(r) || std::isnan(g)) { ++bad; continue; }
        num += std::fabs((double) g - r);
        num2 += (double) (g - r) * (g - r);
    }
    size_t hqdiff = 0;
    for (size_t i = 0; i < ref.hq.size(); ++i) hqdiff += ref.hq[i] != got.hq[i];
    const double l1 = num / (den + 1e-30), l2 = std::sqrt(num2 / (den2 + 1e-30));
    const bool ok = bad == 0 && l1 < 3e-2;
    std::printf("%-8s %-6s %-6s %5lld x %4lld rel L1 %.2e  rel L2 %.2e  %zu of %zu out words, %zu of %zu hq bytes differ  %s\n",
                tag, name_of(gu), name_of(dt), (long long) H, (long long) FF, l1, l2, diffs, ref.out.size(), hqdiff, ref.hq.size(),
                ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
    g_out_diffs += (int) diffs;
    g_hq_diffs += (int) hqdiff;
}

void cmp_bits(const char* tag, int gu, int dt, int64_t H, int64_t FF, const Rec& ref, const Rec& got) {
    size_t diffs = 0, hqdiff = 0;
    const bool sized = ref.out.size() == got.out.size() && ref.hq.size() == got.hq.size();
    if (sized) {
        for (size_t i = 0; i < ref.out.size(); ++i) diffs += ref.out[i] != got.out[i];
        for (size_t i = 0; i < ref.hq.size(); ++i) hqdiff += ref.hq[i] != got.hq[i];
    }
    const bool ok = sized && diffs == 0 && hqdiff == 0;
    std::printf("%-8s %-6s %-6s %5lld x %4lld %s%zu of %zu out words, %zu of %zu hq bytes differ  %s\n", tag, name_of(gu), name_of(dt),
                (long long) H, (long long) FF, sized ? "" : "record sizes differ: ", diffs, ref.out.size(), hqdiff, ref.hq.size(),
                ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
    g_out_diffs += (int) diffs;
    g_hq_diffs += (int) hqdiff;
}

void write_recs(const std::string& path, const std::vector<Rec>& recs) {
    std::ofstream f(path, std::ios::binary);
    const uint32_t magic = 0x53364750u, ver = 1;
    const int32_t nrec = (int32_t) recs.size();
    f.write((const char*) &magic, 4);
    f.write((const char*) &ver, 4);
    f.write((const char*) &nrec, 4);
    for (size_t i = 0; i < recs.size(); ++i) {
        const int32_t idx = (int32_t) i;
        const uint32_t no = (uint32_t) recs[i].out.size(), nh = (uint32_t) recs[i].hq.size();
        f.write((const char*) &idx, 4);
        f.write((const char*) &no, 4);
        f.write((const char*) &nh, 4);
        if (no) f.write((const char*) recs[i].out.data(), no * 4);
        if (nh) f.write((const char*) recs[i].hq.data(), nh);
    }
    if (!f) { std::fprintf(stderr, "sm61_expert_grp_parity: cannot write %s\n", path.c_str()); std::exit(2); }
}

std::vector<Rec> read_recs(const std::string& path, int expect) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "sm61_expert_grp_parity: no reference file at %s - the dump arm (sm61_expert_grp_parity_ref) runs first\n", path.c_str());
        std::exit(1);
    }
    uint32_t magic = 0, ver = 0;
    int32_t nrec = 0;
    f.read((char*) &magic, 4);
    f.read((char*) &ver, 4);
    f.read((char*) &nrec, 4);
    if (magic != 0x53364750u || ver != 1 || nrec != expect) {
        std::fprintf(stderr, "sm61_expert_grp_parity: %s is not this test's reference (magic %08x, ver %u, %d records, expected %d)\n",
                     path.c_str(), magic, ver, nrec, expect);
        std::exit(1);
    }
    std::vector<Rec> recs((size_t) nrec);
    for (int32_t i = 0; i < nrec; ++i) {
        int32_t idx = 0;
        uint32_t no = 0, nh = 0;
        f.read((char*) &idx, 4);
        f.read((char*) &no, 4);
        f.read((char*) &nh, 4);
        if (idx != i) { std::fprintf(stderr, "sm61_expert_grp_parity: record %d out of order in %s\n", idx, path.c_str()); std::exit(1); }
        recs[(size_t) i].out.resize(no);
        recs[(size_t) i].hq.resize(nh);
        if (no) f.read((char*) recs[(size_t) i].out.data(), no * 4);
        if (nh) f.read((char*) recs[(size_t) i].hq.data(), nh);
    }
    return recs;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "";
    const std::string mode = argc > 2 ? argv[2] : "";
    if (argc != 3 || path.empty() || (mode != "dump" && mode != "check")) {
        std::fprintf(stderr, "usage: sm61_expert_grp_parity <ref file> dump|check\n"
                             "  dump   the switch off arm: run the calls, write the reference file (the ctest fixture)\n"
                             "  check  the switch on arm: re-run the calls and compare against it\n");
        return 2;
    }
    const bool dump = mode == "dump";
    // before the first kernel call: the switches are read once (the SM75 one only matters on a 7.5 card - the check
    // arm sets it so the kernel is gated in there, the dump arm keeps it off)
    set_env("SAGUARO_SM61_EXPERT_GRP", dump ? "0" : "1");
    set_env("SAGUARO_SM61_EXPERT_GRP_SM75", dump ? "0" : "1");
    strata::geo::select(true);   // the dispatching entry points route on geo::kQwen4; the kernel lives in the Qwen4 copy
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("sm61_expert_grp_parity: SKIP (no CUDA device)\n");
        return 77;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::printf("sm61_expert_grp_parity: SKIP (no device properties)\n");
        return 77;
    }
    if (!((prop.major == 6 && prop.minor == 1) || (prop.major == 7 && prop.minor == 5))) {
        std::printf("sm61_expert_grp_parity: SKIP (the kernel is gated to cc 6.1, and to 7.5 with "
                    "SAGUARO_SM61_EXPERT_GRP_SM75=1; this card is %d.%d)\n", prop.major, prop.minor);
        return 77;
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::printf("sm61_expert_grp_parity: %s arm on a %d.%d card (bound: relative L1 3e-2)\n", dump ? "dump (switch off)" : "check (switch on)",
                prop.major, prop.minor);

    struct Case { int gu, dt; int64_t H, FF; int kind; int base; std::vector<int> sizes; int64_t gy; };
    std::vector<Case> cases;
    const std::vector<int> types = {8, 12, 13,
#ifdef SAGUARO_Q6K_EXPERTS
                                    14,
#endif
                                                       };
    for (int gu : types)
        for (int dt : types) {
            cases.push_back({gu, dt, 2048, 512, 0, 0, {1, 2, 3, 4}, 0});   // tolerance: plan A
            cases.push_back({gu, dt, 2048, 512, 0, 7, {2, 5}, 1});         // tolerance: plan B, grid_groups 1 (the kernel strides its groups)
        }
    cases.push_back({12, 13, 2560, 512, 1, 0, {1, 2, 3}, 0});   // bitwise: a shape the guard declines
    cases.push_back({42, 42, 2048, 512, 1, 0, {1, 2, 3}, 0});   // bitwise: a type the kernel does not cover, both halves
    std::vector<Rec> recs;
    if (dump) {
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const Case& c = cases[ci];
            std::mt19937 rng(1000 + (int) ci);
            Setup S(c.gu, c.dt, c.H, c.FF, 6, 4, 9, rng, s);
            S.plan_sizes(c.sizes, c.base, rng);
            recs.push_back(S.result(c.gy, (ci & 1) ? 0x7F : 0x00, s));
        }
        write_recs(path, recs);
        std::printf("sm61_expert_grp_parity: %zu records written to %s\n", recs.size(), path.c_str());
    } else {
        recs = read_recs(path, (int) cases.size());
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const Case& c = cases[ci];
            std::mt19937 rng(1000 + (int) ci);
            Setup S(c.gu, c.dt, c.H, c.FF, 6, 4, 9, rng, s);
            S.plan_sizes(c.sizes, c.base, rng);
            const Rec got = S.result(c.gy, (ci & 1) ? 0x7F : 0x00, s);
            const char* tag = c.kind == 0 ? (c.gy ? "tol-B" : "tol-A") : (c.H == 2560 ? "bit-shape" : "bit-type");
            if (c.kind == 0) cmp_tol(tag, c.gu, c.dt, c.H, c.FF, recs[ci], got);
            else cmp_bits(tag, c.gu, c.dt, c.H, c.FF, recs[ci], got);
        }
        // the unaligned-base fallback (this arm only): zero blobs, the first group's base +1 - the kernel's
        // byte-at-a-time copy - against the same run aligned: the same bits, and nothing but zeros written
        {
            std::mt19937 rng(7777);
            Setup S(13, 13, 2048, 512, 6, 4, 9, rng, s, true);
            S.plan_sizes({1, 2, 3}, 0, rng);
            const Rec aligned = S.result(0, 0x00, s);
            unsigned long long p0 = 0;
            ck(cudaMemcpy(&p0, S.ptr, 8, cudaMemcpyDeviceToHost), "ptr");
            ++p0;
            ck(cudaMemcpy(S.ptr, &p0, 8, cudaMemcpyHostToDevice), "ptr+1");
            const Rec unaligned = S.result(0, 0x00, s);
            size_t diffs = 0, nonzero = 0;
            for (size_t i = 0; i < aligned.out.size(); ++i) {
                diffs += aligned.out[i] != unaligned.out[i];
                const float g = word_f(unaligned.out[i]);
                nonzero += !std::isnan(g) && std::fabs(g) > 1e-30f;
            }
            for (size_t i = 0; i < aligned.hq.size(); ++i) diffs += aligned.hq[i] != unaligned.hq[i];
            const bool ok = diffs == 0 && nonzero == 0;
            std::printf("%-6s %-6s %-6s %5lld x %4lld base+1 vs aligned: %zu words differ, %zu nonzero written  %s\n",
                        "fb-1B", name_of(13), name_of(13), (long long) 2048, (long long) 512, diffs, nonzero, ok ? "ok" : "FAIL");
            if (!ok) ++g_fail;
        }
    }
    std::printf("sm61_expert_grp_parity: %d failures (%d output words, %d hq bytes differed in all)\n", g_fail, g_out_diffs, g_hq_diffs);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}