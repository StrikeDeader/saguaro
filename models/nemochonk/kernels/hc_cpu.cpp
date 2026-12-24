// models/nemochonk/kernels/hc_cpu.cpp - the wide residual's CPU backend: the same per-element body as
// hc.cu (hc_body.inc) run as plain host loops.  This is the backend the N0 parity tests run and the
// one a build without CUDA / HIP gets; the API's contracts live in hc.hpp.
#include "nemochonk/kernels/hc.hpp"

#include "hc_body.inc"

#include <cmath>

namespace nemochonk::kernels {

void hc_read_norm(const float* streams, const float* w, const float* norm_w, float* out, size_t rows,
                  size_t S, size_t E, double eps, MmAct act, void* stream) {
    (void) stream;
    if (rows == 0 || S == 0 || E == 0) return;
    if (act == MmAct::Q8_0 && E % 32 != 0) return;   // the contract: whole blocks per row
    const float epsf = (float) eps;
    for (size_t r = 0; r < rows; ++r) {
        const float* srow = streams + r * S * E;
        float* orow = out + r * E;
        double ss = 0.0;
        for (size_t e = 0; e < E; ++e) {
            const float s = hc_read_at(srow, w, S, E, e);
            ss += (double) s * (double) s;
        }
        const float mean = (float) (ss / (double) E);
        const float inv = 1.0f / sqrtf(mean + epsf);
        for (size_t e = 0; e < E; ++e) {
            const float s = hc_read_at(srow, w, S, E, e);
            float v = hc_norm_elem(s, inv, norm_w[e]);
            if (act == MmAct::BF16) v = nc_round_bf16(v);
            orow[e] = v;
        }
        if (act == MmAct::Q8_0)
            for (size_t b = 0; b < E / 32; ++b) nc_q8_0_block(orow + b * 32, orow + b * 32);
    }
}

void hc_write(const float* streams, const float* mix, const float* w, const float* upd, float* out,
              size_t rows, size_t S, size_t E, void* stream) {
    (void) stream;
    if (rows == 0 || S == 0 || E == 0) return;
    for (size_t r = 0; r < rows; ++r) {
        const float* srow = streams + r * S * E;
        const float* urow = upd + r * E;
        for (size_t s = 0; s < S; ++s) {
            float* orow = out + (r * S + s) * E;
            for (size_t e = 0; e < E; ++e)
                orow[e] = hc_write_elem(srow, mix, w[s], urow[e], S, E, s, e);
        }
    }
}

}  // namespace nemochonk::kernels