// models/nemochonk/kernels/gdp_chunk_cpu.cpp - the chunked WY prefill's CPU backend: the Fma tier's math
// (gdp_chunk_body.inc) as plain host loops, the per-(row, head) chunk-serial scan with the chunk's A / P
// tiles built once and every v-column run through the same gdp_chunk_col_scan the device's FMA kernels
// run.  This is the backend the N0 parity tests run and the one a build without CUDA / HIP gets; the
// API's contracts live in gdp_chunk.hpp.
#include "nemochonk/kernels/gdp_chunk.hpp"

#include "gdp_body.inc"
#include "gdp_chunk_body.inc"

#include <cmath>

namespace nemochonk::kernels {

bool gdp_chunk_prefill(float* state, const float* q, const float* k, const float* v, const float* decay,
                       const float* beta, float* o, const GdpShapes& s, int64_t rows, int64_t T,
                       GdpChunkTier tier, void* stream) {
    (void) stream;
    if (tier != GdpChunkTier::Fma) return false;   // the CPU backend has the Fma tier only
    if (rows <= 0 || T <= 0) return false;
    if (s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return false;
    if (s.d > kGdpChunkD || s.r > kGdpChunkR) return false;   // the column / delta arrays' bounds (gdp_chunk.hpp)
    const int64_t d = s.d, h = s.h, nv = s.v, r = s.r;   // nv: the parameter `v` is the value buffer
    const int64_t at = r * kGdpChunkCH;   // the uniform A / P tile row stride (the workspace's, per chunk)
    const float qdiv = (float) std::sqrt((double) d);
    const int64_t ktok = rows * r * h * d, kup = h * d;
    const int64_t vt = rows * r * h * nv, vu = h * nv;
    const int64_t qt = rows * h * d;
    const int64_t bt = rows * r * h, bpu = h;
    const int64_t ostride = rows * h * nv;
    const int64_t ggstride = rows * h;
    const int64_t S = gdp_state_elems(s);

    // the per-(row, head) scratch: the chunk's tiles (A then P, the uniform stride) + the column's
    // working set - the FMA kernels' shapes, on the stack (no allocation: N0's library copies nothing)
    float ap[kGdpChunkR * kGdpChunkCH * kGdpChunkR * kGdpChunkCH +
             kGdpChunkCH * kGdpChunkR * kGdpChunkCH];
    float col[kGdpChunkD], dlt[kGdpChunkM], c[kGdpChunkCH];
    float* A = ap;
    float* P = ap + at * at;

    for (int64_t row = 0; row < rows; ++row) {
        float* st = state + row * S;
        for (int64_t hh = 0; hh < h; ++hh) {
            for (int64_t t0 = 0; t0 < T; t0 += kGdpChunkCH) {
                const int64_t n = (kGdpChunkCH < T - t0) ? kGdpChunkCH : (T - t0);
                const float* kbase = k + ((t0 * rows + row) * r * h + hh) * d;
                const float* vbase = v + ((t0 * rows + row) * r * h + hh) * nv;
                const float* qbase = q + ((t0 * rows + row) * h + hh) * d;
                const float* betabase = beta + ((t0 * rows + row) * r * h + hh);
                const float* ggbase = decay + (t0 * rows + row) * h + hh;
                gdp_chunk_cumsum(ggbase, ggstride, c, n);
                gdp_chunk_build_ap(A, P, c, kbase, ktok, kup, qbase, qt, betabase, bt, bpu, at, d, r, n);
                for (int64_t j = 0; j < nv; ++j) {
                    for (int64_t i = 0; i < d; ++i) col[i] = st[(i * h + hh) * nv + j];
                    gdp_chunk_col_scan(A, P, c, col, dlt, kbase, ktok, kup, vbase + j, vt, vu, qbase, qt,
                                       betabase, bt, bpu, o + ((t0 * rows + row) * h + hh) * nv + j,
                                       ostride, at, d, r, n, qdiv);
                    for (int64_t i = 0; i < d; ++i) st[(i * h + hh) * nv + j] = col[i];
                }
            }
        }
    }
    return true;
}

GdpChunkTier gdp_chunk_path() { return GdpChunkTier::Fma; }

}  // namespace nemochonk::kernels