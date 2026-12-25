// src/kernels/metal/glimmer_linear.cpp - glimmer_linear.hpp's entries on Metal: the launchers over QFN's Metal runtime
// (gpu/runtime.cpp).  Same names, arguments and formats as src/kernels/cuda/glimmer_linear.cu; the kernels are
// glimmer_linear_msl.inc.  Weight types so far: F32, F16, BF16, Q4_K.  Glimmer's activations stay q8_1 on Metal, so the
// per-token INT8 entries throw.
#include "saguaro/kernels/glimmer_linear.hpp"

#include <initializer_list>
#include <map>
#include <mutex>
#include <string>

#include "saguaro/kernels/glimmer_linear_body.inc"

#include "glimmer_gemv.hpp"
#include "launch.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace maya::kernels {
namespace {

const char* const kSource =
#include "glimmer_linear_msl.inc"
    ;

// The MSL structs' layouts (a device pointer is its 8-byte GPU address).
struct GemvPart { const void* w; float* y; uint32_t n_out, groups; };
struct GemvArgs { const void* w; const void* x; float* y; uint64_t wrow, xrow, yrow; uint32_t n_in, n_out; float scale, cap, inv_cap; uint32_t rows; GemvPart parts[4]; };
struct QuantArgs { const float* x; void* xq; uint32_t blocks; };
struct NormArgs { const float* x; const float* w; float* y; float eps; uint32_t n; };
struct SiluArgs { const float* gate; const float* up; float* act; void* actq; uint64_t n; };
struct SandwichArgs {
    const float* y; const float* xin; const float* post_w; const float* pre_w;
    float* res; float* pre; void* preq; float eps_post, eps; uint32_t n;
};

template <class A>
void launch(const std::string& fn, const A& a, int64_t groups, uint32_t threads, void* stream) {
    metal::launch("glimmer_linear", kSource, fn, a, {(uint32_t) groups}, threads, stream);
}
using metal::sync;

void require(int type, int64_t n_in) {
    if (!supported(type)) throw std::runtime_error("maya::kernels: unsupported ggml type " + std::to_string(type));
    if (n_in < min_n_in(type) || n_in % min_n_in(type) != 0)
        throw std::runtime_error("maya::kernels: n_in " + std::to_string(n_in) + " is not a multiple of type " +
                                 std::to_string(type) + "'s block");
}

/// A stream's room for mma_prep's output (a stream's launches run in order, so one is enough).  A graph keeps the address it
/// was recorded with: outgrown room stays.
const uint8_t* cells(void* stream, size_t n) {
    constexpr size_t kCell = 1152, kLeast = 2 * (33280 / 64);   // 16 rows of the widest input, the drafter's five taps: 1.2 MB
    struct Room { void* p = nullptr; size_t n = 0; };
    static std::mutex mu;
    static std::map<void*, Room> rooms;
    std::lock_guard<std::mutex> lk(mu);
    Room& r = rooms[stream];
    if (r.n < n) {
        r.n = std::max(n, kLeast);
        metal::check("mma_prep room", metal::gpu::malloc_device(&r.p, r.n * kCell));
    }
    return (const uint8_t*) r.p;
}

// Q4_K by q8_1 activations: up to four matrices over the same rows in one launch.  y_row 0: each part's own n_out.
void q4k_rows(std::initializer_list<GemvPart> parts, const void* x, int64_t n_in, int64_t rows, int64_t y_row, float scale, float cap,
              void* stream) {
    const size_t xrow = q8_1_row_bytes(n_in);
    for (int64_t r = 0; r < rows;) {   // a last row alone takes the one-row kernel
        const int64_t left = rows - r, m = left > 1 && left % 8 == 1 ? left - 1 : left, outs = m == 1 ? 12 : m <= 8 ? 32 : 96;   // a threadgroup's outputs
        GemvArgs a{nullptr, (const uint8_t*) x + (size_t) r * xrow, nullptr, weight_bytes(kQ4_K, n_in, 1), xrow, (uint64_t) y_row,
                   (uint32_t) n_in, 0, scale, cap, cap > 0.0f ? 1.0f / cap : 0.0f, (uint32_t) m, {}};
        uint32_t groups = 0;
        int i = 0;
        for (const GemvPart& p : parts) {
            a.parts[i] = {p.w, p.y + r * (y_row ? y_row : p.n_out), p.n_out, (uint32_t) ((p.n_out + outs - 1) / outs)};
            groups += a.parts[i++].groups;
        }
        if (m > 1) {
            GemvArgs prep = a;
            prep.w = cells(stream, (size_t) (n_in / 64) * (size_t) ((m + 7) / 8));
            metal::launch("glimmer_linear", kSource, "mma_prep", prep, {(uint32_t) (n_in / 64), (uint32_t) ((m + 7) / 8)}, 32, stream);
            a.x = prep.w;
        }
        metal::launch("glimmer_linear", kSource, m == 1 ? "gemv_q4k" : m <= 8 ? "mma_q4k_t1" : "mma_q4k_t3", a, {groups, (uint32_t) ((m + 7) / 8)}, 128, stream);
        r += m;
    }
}

[[noreturn]] void no_int8() { throw std::runtime_error("maya::kernels: per-token INT8 activations are not on Metal (q8_1 is)"); }

}  // namespace

void metal::gemv_rows(bool q, int type, const void* w, const void* x, float* y, int64_t n_in, int64_t n_out, int64_t rows,
                      int64_t y_row, float scale, float cap, void* stream) {
    require(type, n_in);
    if (type != kF32 && type != kF16 && type != kBF16 && type != kQ4_K)
        throw std::runtime_error("maya::kernels: ggml type " + std::to_string(type) + " has no Metal kernel yet");
    if (rows <= 0 || n_out <= 0) return;
    if (q && type == kQ4_K) return q4k_rows({{w, y, (uint32_t) n_out}}, x, n_in, rows, y_row, scale, cap, stream);
    const size_t xrow = q ? q8_1_row_bytes(n_in) : (size_t) n_in * 4;
    if (!q && type == kBF16 && rows > 1 && n_in % 32 == 0) {
        const GemvArgs a{w, x, y, weight_bytes(type, n_in, 1), xrow, (uint64_t) y_row, (uint32_t) n_in, (uint32_t) n_out,
                         scale, cap, cap > 0.0f ? 1.0f / cap : 0.0f, (uint32_t) rows, {}};
        return launch("glimmer_linear", kSource, "mma_bf16", a, {(uint32_t) ((n_out + 15) / 16), (uint32_t) ((rows + 7) / 8)}, 256, stream);
    }
    for (int64_t r = 0; r < rows; r += 8) {
        const int64_t m = std::min<int64_t>(8, rows - r);
        const GemvArgs a{w, (const uint8_t*) x + (size_t) r * xrow, y + r * y_row, weight_bytes(type, n_in, 1), xrow, (uint64_t) y_row,
                         (uint32_t) n_in, (uint32_t) n_out, scale, cap, cap > 0.0f ? 1.0f / cap : 0.0f, (uint32_t) m, {}};
        kernels::launch("gemv_t" + std::to_string(type) + (q ? "_true_r" : "_false_r") + std::to_string(m), a, (n_out + 3) / 4, 128, stream);
    }
}

bool glm_mmvq_on() { return true; }   // (the drafter and its head quantise their inputs once: gemv_q is the fast multiply here)
void gemv_q_reserve(void*) {}

void quantize_q8_1(const float* x, void* xq, int64_t n_in, int64_t rows, void* stream) {
    if (rows <= 0 || n_in <= 0 || n_in % 32 != 0) return;
    const int64_t blocks = rows * (n_in / 32);
    launch("quantize_q8_1", QuantArgs{x, xq, (uint32_t) blocks}, (blocks + 7) / 8, 256, stream);
    sync("maya::kernels::quantize_q8_1", stream);
}

void gemv(int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t rows, void* stream) {
    metal::gemv_rows(false, type, w, x, y, n_in, n_out, rows, n_out, 1.0f, 0.0f, stream);
    sync("maya::kernels::gemv", stream);
}

void gemv_q(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t rows, void* stream) {
    metal::gemv_rows(true, type, w, xq, y, n_in, n_out, rows, n_out, 1.0f, 0.0f, stream);
    sync("maya::kernels::gemv_q", stream);
}

void qkv_gate(int type, const void* wq, const void* w_gate, const void* wk, const void* wv, const float* x, void* xq,
              float* y_q, float* y_gate, float* y_k, float* y_v, int64_t n_in, int64_t n_q, int64_t n_gate, int64_t n_k,
              int64_t n_v, int64_t rows, void* stream) {
    quantize_q8_1(x, xq, n_in, rows, stream);
    if (type == kQ4_K && n_in >= min_n_in(type) && n_in % min_n_in(type) == 0) {
        q4k_rows({{wq, y_q, (uint32_t) n_q}, {w_gate, y_gate, (uint32_t) n_gate}, {wk, y_k, (uint32_t) n_k}, {wv, y_v, (uint32_t) n_v}}, xq, n_in,
                 rows, 0, 1.0f, 0.0f, stream);
        return sync("maya::kernels::qkv_gate", stream);
    }
    gemv_q(type, wq, xq, y_q, n_in, n_q, rows, stream);
    gemv_q(type, w_gate, xq, y_gate, n_in, n_gate, rows, stream);
    gemv_q(type, wk, xq, y_k, n_in, n_k, rows, stream);
    gemv_q(type, wv, xq, y_v, n_in, n_v, rows, stream);
}

void silu_mul(const float* gate, const float* up, float* act, int64_t n, void* stream) {
    if (n <= 0) return;
    launch("silu_mul", SiluArgs{gate, up, act, nullptr, (uint64_t) n}, (n + 255) / 256, 256, stream);
    sync("maya::kernels::silu_mul", stream);
}

void swiglu(const float* gate, const float* up, float* act, void* actq, int64_t n, int64_t rows, void* stream) {
    if (n <= 0 || rows <= 0) return;
    const int64_t all = n * rows;
    launch("silu_mul", SiluArgs{gate, up, act, n % 32 == 0 ? actq : nullptr, (uint64_t) all}, (all + 255) / 256, 256, stream);
    sync("maya::kernels::swiglu", stream);
}

void rms_norm(const float* x, const float* w, float eps, int64_t n, int64_t rows, float* y, void* stream) {
    if (rows <= 0 || n <= 0) return;
    launch("rms_norm", NormArgs{x, w, y, eps, (uint32_t) n}, rows, 256, stream);
    sync("maya::kernels::rms_norm", stream);
}

void sandwich(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post, float eps,
              float* res_out, float* pre, void* preq, int64_t n, int64_t rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    launch("sandwich", SandwichArgs{y, xin, post_w, pre_w, res_out, pre, n % 32 == 0 ? preq : nullptr, eps_post, eps, (uint32_t) n},
           rows, 256, stream);
    sync("maya::kernels::sandwich", stream);
}

// On the host by design, as on every backend.
void embd_norm(int type, const void* w, const std::int32_t* tokens, float eps, int64_t n_embd, int64_t n_tokens,
               float* out, void*) {
    require(type, n_embd);
    const size_t wr = weight_bytes(type, n_embd, 1);
    std::vector<float> row((size_t) n_embd);
    for (int64_t t = 0; t < n_tokens; ++t) {
        detail::dequant_row(type, (const uint8_t*) w + (size_t) tokens[t] * wr, row.data(), n_embd);
        double ss = 0.0;
        for (float v : row) ss += (double) v * (double) v;
        const float scale = detail::rms_scale(detail::rms_mean(ss, n_embd), eps);
        for (int64_t i = 0; i < n_embd; ++i) out[t * n_embd + i] = detail::rms_elem(row[(size_t) i], scale, 1.0f);
    }
}

void quantize_act_i8(const float*, void*, int64_t, int64_t, void*) { no_int8(); }
void gemv_q_i8(int, const void*, const void*, float*, int64_t, int64_t, int64_t, void*) { no_int8(); }
void mmq_i8(int, const void*, const void*, float*, int64_t, int64_t, int64_t, void*) { no_int8(); }
void qkv_gate_i8(int, const void*, const void*, const void*, const void*, const float*, void*, float*, float*, float*, float*,
                 int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void*) { no_int8(); }
void swiglu_i8(const float*, const float*, float*, void*, int64_t, int64_t, void*) { no_int8(); }
void sandwich_i8(const float*, const float*, const float*, const float*, float, float, float*, float*, void*, int64_t, int64_t,
                 void*) { no_int8(); }

}  // namespace maya::kernels
