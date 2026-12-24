// src/kernels/rope_host.cpp - the host half of src/kernels/cuda/rope.cu (MU-11, PLAN-migration P4 item 7): the
// process's rope config, the content-table switch and the float64 angle-table builders, moved verbatim out of the
// .cu.  Backend-neutral: CUDA, HIP and the later Metal build share this file; the rotation kernel and its launch
// stay in rope.cu.
#include "saguaro_qfn/kernels/rope.hpp"
#include "saguaro_qfn/kernels/rope_scaling.hpp"

#include <cmath>
#include <cstddef>

namespace strata::kernels {

namespace {
// The process's rope config (rope_scaling.hpp).  One writer - the engine's startup thread, before
// session_init builds any table or captures any graph - and readers after it.
RopeScaling g_rope_scaling;
}  // namespace

void rope_scaling_set(const RopeScaling& scaling) { g_rope_scaling = scaling; }
const RopeScaling& rope_scaling() { return g_rope_scaling; }

namespace {
RopeScaling g_rope_content;
bool g_rope_content_on = false;
}  // namespace
void rope_content_set(const RopeScaling& scaling) { g_rope_content = scaling; g_rope_content_on = true; }
const RopeScaling& rope_content() { return g_rope_content_on ? g_rope_content : g_rope_scaling; }

namespace {
void rope_rows(int n_rot, double theta, int p0, int p1, float* cos_tab, float* sin_tab) {
    const int half = n_rot / 2;
    for (int p = p0; p < p1; ++p) {
        for (int i = 0; i < half; ++i) {
            // float64 throughout, in the reference's order: inv, then ang, then cos/sin
            const double inv = std::pow(theta, -2.0 * (double) i / (double) n_rot);
            const double ang = (double) p * inv;
            cos_tab[(size_t) (p - p0) * half + i] = (float) std::cos(ang);
            sin_tab[(size_t) (p - p0) * half + i] = (float) std::sin(ang);
        }
    }
}
}  // namespace

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab) {
    rope_rows(n_rot, theta, 0, max_pos, cos_tab, sin_tab);
}

void build_rope_table(int n_rot, const RopeScaling& sc, int max_pos, float* cos_tab, float* sin_tab) {
    build_rope_table_range(n_rot, sc, 0, max_pos, cos_tab, sin_tab);
}

void build_rope_table_range(int n_rot, const RopeScaling& sc, int p0, int p1, float* cos_tab, float* sin_tab) {
    if (sc.type == RopeScalingType::None) {
        rope_rows(n_rot, sc.freq_base, p0, p1, cos_tab, sin_tab);   // the original loop, verbatim
        return;
    }
    const int half = n_rot / 2;
    const double fs = sc.freq_scale();
    const double ms = sc.mscale();
    double cd[2];
    sc.corr_dims(n_rot, cd);
    const bool correct = sc.ext_factor != 0;   // ggml: the correction rides on ext_factor, not the type
    for (int p = p0; p < p1; ++p) {
        for (int i = 0; i < half; ++i) {
            const double inv = std::pow(sc.freq_base, -2.0 * (double) i / (double) n_rot);
            const double extrap = (double) p * inv;    // the trained angle, ggml's theta_extrap
            const double interp = fs * extrap;         // ggml's theta_interp
            double ang = interp;
            if (correct) {
                const double ramp = (double) rope_yarn_ramp((float) cd[0], (float) cd[1], i) * sc.ext_factor;
                ang = interp * (1.0 - ramp) + extrap * ramp;
            }
            cos_tab[(size_t) (p - p0) * half + i] = (float) (std::cos(ang) * ms);
            sin_tab[(size_t) (p - p0) * half + i] = (float) (std::sin(ang) * ms);
        }
    }
}

}  // namespace strata::kernels
