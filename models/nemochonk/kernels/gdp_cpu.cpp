// models/nemochonk/kernels/gdp_cpu.cpp - the GDP kernels' CPU backend: the same per-column body as
// gdp.cu (gdp_body.inc) run as plain host loops.  This is the backend the N0 parity tests run and the
// one a build without CUDA / HIP gets; the API's contracts live in gdp.hpp.
#include "nemochonk/kernels/gdp.hpp"
#include "nemochonk/kernels/step_tab.hpp"

#include "gdp_body.inc"

#include <cmath>
#include <cstring>

namespace nemochonk::kernels {

void gdp_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t rows,
                   int64_t channels, int64_t d_conv, void* stream) {
    (void) stream;
    if (rows <= 0 || channels <= 0 || d_conv < 2) return;
    for (int64_t row = 0; row < rows; ++row) {
        float* st = conv_state + row * (d_conv - 1) * channels;
        const float* xr = x + row * channels;
        float* orow = out + row * channels;
        for (int64_t c = 0; c < channels; ++c)
            orow[c] = gdp_conv_elem(st + c, channels, kW + c * d_conv, xr[c], d_conv);
    }
}

void gdp_silu_inplace(float* x, int64_t n, void* stream) {
    (void) stream;
    for (int64_t i = 0; i < n; ++i) x[i] = gdp_silu_f(x[i]);
}

void gdp_l2_norm(float* x, int64_t rows, int64_t cols, double eps, void* stream) {
    (void) stream;
    if (rows <= 0 || cols <= 0) return;
    for (int64_t r = 0; r < rows; ++r) {
        float* p = x + r * cols;
        double ss = 0.0;
        for (int64_t i = 0; i < cols; ++i) ss += (double) p[i] * (double) p[i];
        const double den = std::sqrt(ss + eps);
        for (int64_t i = 0; i < cols; ++i) p[i] = (float) ((double) p[i] / den);
    }
}

void gdp_beta_gate(float* beta, int64_t n, void* stream) {
    (void) stream;
    for (int64_t i = 0; i < n; ++i) beta[i] = gdp_sigmoid_f(beta[i]);
}

void gdp_decay_prep(float* gg, const float* raw, const float* dt_bias, const float* a_log, int64_t rows,
                    int64_t h, double lo, bool has_floor, void* stream) {
    (void) stream;
    if (rows <= 0 || h <= 0) return;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t hh = 0; hh < h; ++hh) {
            float g = gdp_softplus_f(raw[r * h + hh] + dt_bias[hh]) * a_log[hh];
            if (has_floor) g = fminf(fmaxf(g, (float) lo), 0.0f);
            gg[r * h + hh] = g;
        }
}

void gdp_step(float* state, const float* q, const float* k, const float* v, const float* decay,
              const float* beta, float* o, const GdpShapes& s, int64_t rows, float* ckpt, int64_t slot0,
              void* stream) {
    (void) stream;
    if (rows <= 0 || s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return;
    if (ckpt != nullptr && slot0 < 0) return;
    const int64_t S = gdp_state_elems(s);
    const float qdiv = (float) std::sqrt((double) s.d);
    for (int64_t row = 0; row < rows; ++row) {
        float* st = state + row * S;
        const float* qrow = q + row * s.h * s.d;
        const float* krow = k + row * s.r * s.h * s.d;
        const float* vrow = v + row * s.r * s.h * s.v;
        const float* brow = beta + row * s.r * s.h;
        const float* drow = decay + row * s.h;
        float* orow = o + row * s.h * s.v;
        for (int64_t hh = 0; hh < s.h; ++hh) {
            const float dec = gdp_decay_f(drow[hh]);
            for (int64_t j = 0; j < s.v; ++j) {
                float* ck = nullptr;
                int64_t ck_stride = 0;
                if (ckpt != nullptr) {
                    ck = ckpt + (slot0 + 1) * rows * S + row * S + hh * s.v + j;
                    ck_stride = rows * S;
                }
                gdp_step_col(st + hh * s.v + j, s.h * s.v, krow + hh * s.d, s.h * s.d,
                             vrow + hh * s.v + j, s.h * s.v, brow + hh, s.h, qrow + hh * s.d,
                             orow + hh * s.v + j, s.d, s.r, dec, qdiv, ck, ck_stride);
            }
        }
    }
}

void gdp_ckpt_save(float* dst, const float* state, int64_t rows, const GdpShapes& s, void* stream) {
    (void) stream;
    if (rows <= 0) return;
    std::memcpy(dst, state, (size_t) rows * (size_t) gdp_state_elems(s) * sizeof(float));
}

void gdp_ckpt_restore(float* state, const float* ckpt, int64_t rows, const GdpShapes& s, void* stream) {
    gdp_ckpt_save(state, ckpt, rows, s, stream);
}

void gdp_rollback(float* state, const float* ckpts, int64_t updates, int64_t rows, const GdpShapes& s,
                  void* stream) {
    if (updates < 0 || rows <= 0) return;
    gdp_ckpt_restore(state, ckpts + (size_t) updates * (size_t) rows * (size_t) gdp_state_elems(s), rows,
                     s, stream);
}

void gdp_out_norm(const float* core, const float* gate, const float* norm_w, float* y, int64_t rows,
                  const GdpShapes& s, float eps, void* stream) {
    (void) stream;
    if (rows <= 0 || s.h <= 0 || s.v <= 0) return;
    for (int64_t row = 0; row < rows; ++row)
        for (int64_t hh = 0; hh < s.h; ++hh) {
            const float* c = core + (row * s.h + hh) * s.v;
            const float* g = gate + (row * s.h + hh) * s.v;
            const float* w = norm_w + hh * s.v;
            float* yp = y + (row * s.h + hh) * s.v;
            double ss = 0.0;
            for (int64_t j = 0; j < s.v; ++j) {
                const float z = gdp_z_elem(c[j], g[j]);
                ss += (double) z * (double) z;
            }
            const float mean = (float) (ss / (double) s.v);
            const float inv = 1.0f / sqrtf(mean + eps);
            for (int64_t j = 0; j < s.v; ++j) yp[j] = gdp_norm_elem(gdp_z_elem(c[j], g[j]), inv, w[j]);
        }
}

// --------------------------------------------------------------------------------------------- the fused
// decode chain's CPU backend (gdp.hpp's fused section; the device kernels are gdp.cu's): the same
// per-element and per-column arithmetic in the same order as the plain entries above, so every fused
// entry is bit-identical to the chain it replaces on this backend too - the column body is the shared
// gdp_body.inc template (gdp_step_col_s), the L2 the sequential double sum gdp_l2_norm runs, the
// snapshots the same bytes gdp_ckpt_save / the caller's copies would write.

bool gdp_prep_fused(float* conv_state, const float* qkv, const float* kW, float* q, float* k, float* v,
                    float* beta, const float* raw, const float* dt_bias, const float* a_log, float* gg,
                    const GdpShapes& s, int64_t rows, int64_t w, double eps, double lo, bool has_floor,
                    float* win, int64_t win_slot, void* stream) {
    (void) stream;
    if (rows <= 0 || w <= 0 || s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0 || s.conv < 2) return false;
    if (conv_state == nullptr || qkv == nullptr || kW == nullptr || q == nullptr || k == nullptr ||
        v == nullptr || beta == nullptr || raw == nullptr || dt_bias == nullptr || a_log == nullptr ||
        gg == nullptr)
        return false;
    if (win != nullptr && (rows != 1 || win_slot <= 0)) return false;
    const int64_t C = gdp_channels(s), hd = s.h * s.d, rhd = s.r * s.h * s.d, rhv = s.r * s.h * s.v;
    const int64_t ce = (s.conv - 1) * C, S = gdp_state_elems(s);
    for (int64_t ri = 0; ri < rows; ++ri) {
        float* cstate = conv_state + ri * ce;
        for (int64_t j = 0; j < w; ++j) {
            const int64_t tok = j * rows + ri;
            const float* xrow = qkv + tok * C;
            float* qrow = q + tok * hd;
            float* krow = k + tok * rhd;
            float* vrow = v + tok * rhv;
            for (int64_t c = 0; c < C; ++c) {
                const float y = gdp_silu_f(gdp_conv_elem(cstate + c, C, kW + c * s.conv, xrow[c], s.conv));
                if (c < hd) qrow[c] = y;
                else if (c < hd + rhd) krow[c - hd] = y;
                else vrow[c - hd - rhd] = y;
            }
            if (win != nullptr) {
                float* wconv = win + (size_t) (j + 1) * win_slot + S;
                std::memcpy(wconv, cstate, (size_t) ce * sizeof(float));
            }
            for (int64_t hr = 0; hr < s.h + s.r * s.h; ++hr) {
                float* p = hr < s.h ? qrow + hr * s.d : krow + (hr - s.h) * s.d;
                double ss = 0.0;
                for (int64_t i = 0; i < s.d; ++i) ss += (double) p[i] * (double) p[i];
                const double den = std::sqrt(ss + eps);
                for (int64_t i = 0; i < s.d; ++i) p[i] = (float) ((double) p[i] / den);
            }
            for (int64_t i = 0; i < s.r * s.h; ++i) {
                float* bp = beta + tok * s.r * s.h + i;
                *bp = gdp_sigmoid_f(*bp);
            }
            for (int64_t i = 0; i < s.h; ++i) {
                float g = gdp_softplus_f(raw[tok * s.h + i] + dt_bias[i]) * a_log[i];
                if (has_floor) g = fminf(fmaxf(g, (float) lo), 0.0f);
                gg[tok * s.h + i] = g;
            }
        }
    }
    return true;
}

bool gdp_step_fused(float* state, const float* q, const float* k, const float* v, const float* decay,
                    const float* beta, float* o, const GdpShapes& s, int64_t rows, int64_t w,
                    float* ckpt, int64_t slot0, float* win, int64_t win_slot, void* stream) {
    (void) stream;
    if (rows <= 0 || w <= 0 || s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return false;
    if (s.d > kGdpFusedD) return false;
    if (ckpt != nullptr && slot0 < 0) return false;
    if (win != nullptr && (rows != 1 || win_slot <= 0)) return false;
    const int64_t S = gdp_state_elems(s);
    const float qdiv = (float) std::sqrt((double) s.d);
    for (int64_t t = 0; t < w; ++t) {
        for (int64_t row = 0; row < rows; ++row) {
            const int64_t tok = t * rows + row;
            float* st = state + row * S;
            const float* qrow = q + tok * s.h * s.d;
            const float* krow = k + tok * s.r * s.h * s.d;
            const float* vrow = v + tok * s.r * s.h * s.v;
            const float* brow = beta + tok * s.r * s.h;
            const float* drow = decay + tok * s.h;
            float* orow = o + tok * s.h * s.v;
            for (int64_t hh = 0; hh < s.h; ++hh) {
                const float dec = gdp_decay_f(drow[hh]);
                for (int64_t j = 0; j < s.v; ++j) {
                    float* ck = nullptr;
                    int64_t ck_stride = 0;
                    if (ckpt != nullptr) {
                        ck = ckpt + (slot0 + t * s.r + 1) * rows * S + row * S + hh * s.v + j;
                        ck_stride = rows * S;
                    }
                    float* ws = nullptr;
                    if (win != nullptr) ws = win + (size_t) (t + 1) * win_slot + row * S + hh * s.v + j;
                    float col[kGdpFusedD];
                    for (int64_t i = 0; i < s.d; ++i) col[i] = st[i * s.h * s.v + hh * s.v + j];
                    gdp_step_col_s<kGdpFusedD>(col, s.d, s.r, krow + hh * s.d, s.h * s.d,
                                               vrow + hh * s.v + j, s.h * s.v, brow + hh, s.h,
                                               qrow + hh * s.d, orow + hh * s.v + j, dec, qdiv, ck,
                                               ck_stride, ws, s.h * s.v);
                    for (int64_t i = 0; i < s.d; ++i) st[i * s.h * s.v + hh * s.v + j] = col[i];
                }
            }
        }
    }
    return true;
}

bool gdp_scan(float*, const float*, const float*, const float*, const float*, const float*, float*, const GdpShapes&,
              int64_t, int64_t, float*, int64_t, void*) {
    return false;
}

void gdp_out_norm_silu(const float* core, const float* gate_raw, const float* norm_w, float* y,
                       int64_t rows, const GdpShapes& s, float eps, void* stream) {
    (void) stream;
    if (rows <= 0 || s.h <= 0 || s.v <= 0) return;
    for (int64_t row = 0; row < rows; ++row)
        for (int64_t hh = 0; hh < s.h; ++hh) {
            const float* c = core + (row * s.h + hh) * s.v;
            const float* g = gate_raw + (row * s.h + hh) * s.v;
            const float* w = norm_w + hh * s.v;
            float* yp = y + (row * s.h + hh) * s.v;
            double ss = 0.0;
            for (int64_t j = 0; j < s.v; ++j) {
                const float z = gdp_z_elem(c[j], gdp_silu_f(g[j]));
                ss += (double) z * (double) z;
            }
            const float mean = (float) (ss / (double) s.v);
            const float inv = 1.0f / sqrtf(mean + eps);
            for (int64_t j = 0; j < s.v; ++j)
                yp[j] = gdp_norm_elem(gdp_z_elem(c[j], gdp_silu_f(g[j])), inv, w[j]);
        }
}

}  // namespace nemochonk::kernels
// step_tab.cu's: a card's alone (supported() says no here)
namespace nemochonk::kernels::step {
bool supported(const GdpShapes&, int, int, int, int) { return false; }
void gdp_prep(const GdpRow*, const float*, const float*, float*, float*, float*, float*, const float*, const float*,
              const float*, float*, const GdpShapes&, int, int, float, bool, std::int64_t, void*) {}
void gdp_scan(const GdpRow*, const float*, const float*, const float*, const float*, const float*, float*,
              const GdpShapes&, int, int, std::int64_t, void*) {}
void attn_store(const AttnRow*, const float*, const float*, const float*, float, const float*, const float*, int, int,
                void*) {}
void attn_picks(const AttnRow*, const float*, const float*, float, int, int, int, float*, std::int64_t, int*, float*,
                void*) {}
void attn(const AttnRow*, const float*, const int*, int, int, int, int, float, float*, float*, void*) {}
}  // namespace nemochonk::kernels::step
