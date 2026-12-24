// models/nemochonk/vision/vit_shared.hpp - the vision-tower ops that are the SAME op in more than one family's tower.
//
// WHY THIS FILE IS SEPARATE.  N1.6 (the Pixtral tower) and the gl1-5 tower (job gl1-5-vision, running in parallel on
// the same base) are both patch-embed ViTs of the SigLIP / Pixtral class: a stride-patch convolution or an unfolded
// patch matrix, a pre-norm, N pre-LayerNorm blocks of q / k / v / out with 2-D rotary positions and a SwiGLU FFN, a
// spatial patch merger, and a projection into the text model's embedding.  Every one of those steps is literally the
// same operation in both towers - the same loop, the same accumulation order, the same rounding - differing only in
// the geometry (patch side, merge, hidden, heads, layers) and in the file the weights come from.  So the steps live
// here, in one file, parameterised by the geometry, and neither tower restates them.
//
// THE INTEGRATION JOINS THE TWO TOWERS OVER THIS FILE.  gl1-5-vision was written against the same base without seeing
// this job, so its own copy of these ops (if it has one) is a parallel transcription, not a conflict: joining them is
// a matter of deleting one copy and pointing both towers here.  The list below is what is shared; the report
// (REPORT-nc-n1-6-vision.md) names each item and says where the two towers' facts differ.
//
// WHAT IS *NOT* HERE, on purpose:
//   - the geometry and the tensor names (pixtral.hpp, mmproj.hpp) - the two towers read different mmproj files with
//     different key schemes, and the geometry is a parameter of every op below, not a constant of it;
//   - the resize policy's other filters.  The area resize below IS here - section 5 carries the whole
//     area-resize machinery (round_half_even, target_size, build_area_axis, resize_area_f32) - and it is Mistral's
//     (Pixtral's image processor resizes with an area / box average, capped at the model's max side, then ceil'd to
//     a multiple of patch x merge).  What is not here is any other filter: another family's tower may resize with a
//     Lanczos or a bilinear one instead, and that filter is a policy, not an op - it stays with the tower that owns
//     it until a second family asks for this one;
//   - the attention itself.  Every ViT block's attention is a softmax over the picture's own patches, but the tile
//     shape, the K/V store and the rows dimension differ per family (NemoChonk's trunk has no K/V store at all for
//     the vision pass); the tower owns it.
//
// ARITHMETIC.  One op order, every backend.  The rms norm accumulates its sum of squares in double and takes the
// reciprocal square root once in f32 (the family's rule, moe.hpp's rms_norm and mtp.hpp's mtp_rms_norm: the same
// arithmetic in one place, so a kernel checked against another copy of itself proves nothing); the element ops are
// the same expressions on every backend; the rotary table is built in double and stored in f32.  A dot product's
// order is the tower's own (its matmul), not this file's.
//
// Library, not a runtime piece (the N0 rule the family's jobs follow): no allocation inside the marked cores, no
// device, no env knobs (CFG-2).  Everything marked NEMOCHONK_HD is host and device code (kernels/dsa.hpp's macro);
// the vector-building helpers are host-only, as in the rest of the family.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// host and device under nvcc / hipcc, nothing in a plain C++ build (the family's macro, kernels/dsa.hpp:29-34;
// guarded so a translation unit that includes both headers defines it once)
#ifndef NEMOCHONK_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEMOCHONK_HD __host__ __device__
#else
#define NEMOCHONK_HD
#endif
#endif

namespace nemochonk::vision {

// ---------------------------------------------------------------- the element ops (shared: every ViT block)

/// SiLU / swish, the SwiGLU gate's activation.  Written the way the two branches need: the positive branch never
/// overflows, the negative one factors exp(x) out so e^-x cannot overflow for a very negative x.
NEMOCHONK_HD inline float silu(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + std::exp(-x));
    }
    const float e = std::exp(x);
    return x * (e / (1.0f + e));
}

/// GELU, the tanh approximation (the projector's `projector_gelu_tanh_approximate`): the form PyTorch's
/// nn.GELU(approximate='tanh') and ggml's GGML_GELU_QUICK-adjacent tanh path use.
NEMOCHONK_HD inline float gelu_tanh(float x) {
    constexpr float k_sqrt_2_over_pi = 0.7978845608028654f;   // sqrt(2 / pi)
    return 0.5f * x * (1.0f + std::tanh(k_sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
}

/// GELU, the exact (erf) form - the other value the projector's flag can take.
NEMOCHONK_HD inline float gelu_exact(float x) {
    constexpr float k_inv_sqrt2 = 0.7071067811865475f;        // 1 / sqrt(2)
    return 0.5f * x * (1.0f + std::erff(x * k_inv_sqrt2));
}

/// The projector's activation, by its flag.
NEMOCHONK_HD inline float gelu_sel(float x, bool tanh_approx) {
    return tanh_approx ? gelu_tanh(x) : gelu_exact(x);
}

// ---------------------------------------------------------------- the norms (shared: pre-norm, per-block pre-norms)

/// One row's RMS norm: y = (x / sqrt(mean(x^2) + eps)) * w.  The sum of squares is accumulated in double (the
/// family's rule: the same order in moe.hpp's rms_norm and mtp.hpp's mtp_rms_norm) and the reciprocal is taken
/// once in f32, so the row's result does not depend on the block size, the thread count or the backend.
/// dim <= 0 is a no-op; w may be null (a norm without weights).
NEMOCHONK_HD inline void rms_norm_row(const float* x, const float* w, float* y, int64_t dim, float eps) {
    if (dim <= 0) return;
    double sum = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
        sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(dim)) + eps);
    for (int64_t i = 0; i < dim; ++i) {
        const float v = x[i] * inv;
        y[i] = w ? v * w[i] : v;
    }
}

// ---------------------------------------------------------------- the 2-D rotary positions (shared: every block)
//
// A ViT of this class does not rotate by a token index: each patch has a (row, column) on the patch grid, and the
// head's hd entries carry hd / 2 complex pairs split between the two axes - the first hd / 4 pairs rotate by the
// patch's row, the second hd / 4 pairs by its column (Mistral's pixtral.py precompute_freqs_cis_2d, and the reason
// the tower's attention is permutation-invariant over patches only up to these positions).  hd must be a multiple
// of 4 for the split to be exact; mmproj.hpp checks it at load.

/// The head's frequencies: freqs[j] = theta^(-2j / hd), j = 0 .. hd / 2 - 1, built in double.
inline void rope2d_freqs(float theta, int64_t hd, std::vector<double>& freqs) {
    const int64_t half = hd / 2;
    freqs.assign(static_cast<size_t>(half), 0.0);
    for (int64_t j = 0; j < half; ++j) {
        freqs[static_cast<size_t>(j)] = 1.0 / std::pow(static_cast<double>(theta),
                                                       static_cast<double>(2 * j) / static_cast<double>(hd));
    }
}

/// The cos / sin table for a picture's patch grid, [ph * pw][hd / 2] each, row-major over the patches in
/// (row, column) order - the order pack_patches produces.  Patches [0, quarter) of a head's pairs take the row,
/// [quarter, half) the column, quarter = hd / 4.
inline void rope2d_table(int64_t ph, int64_t pw, int64_t hd, const std::vector<double>& freqs,
                         std::vector<float>& cos_t, std::vector<float>& sin_t) {
    const int64_t half = hd / 2;
    const int64_t quarter = half / 2;
    const int64_t n = ph * pw;
    cos_t.assign(static_cast<size_t>(n * half), 0.0f);
    sin_t.assign(static_cast<size_t>(n * half), 0.0f);
    for (int64_t pr = 0; pr < ph; ++pr) {
        for (int64_t pc = 0; pc < pw; ++pc) {
            const int64_t p = pr * pw + pc;
            float* cs = cos_t.data() + static_cast<size_t>(p * half);
            float* sn = sin_t.data() + static_cast<size_t>(p * half);
            for (int64_t k = 0; k < quarter; ++k) {
                const double ah = static_cast<double>(pr) * freqs[static_cast<size_t>(2 * k)];
                const double aw = static_cast<double>(pc) * freqs[static_cast<size_t>(2 * k + 1)];
                cs[k] = static_cast<float>(std::cos(ah));
                sn[k] = static_cast<float>(std::sin(ah));
                cs[quarter + k] = static_cast<float>(std::cos(aw));
                sn[quarter + k] = static_cast<float>(std::sin(aw));
            }
        }
    }
}

/// One patch's q or k row rotated in place: the pairs (2j, 2j+1) of every head, by the table's entry j.
/// vec is one patch's D = heads * hd entries; cs / sn are that patch's hd / 2 entries.
NEMOCHONK_HD inline void apply_rope2d(float* vec, const float* cs, const float* sn, int64_t heads, int64_t hd) {
    const int64_t half = hd / 2;
    for (int64_t hi = 0; hi < heads; ++hi) {
        float* p = vec + hi * hd;
        for (int64_t j = 0; j < half; ++j) {
            const float x0 = p[2 * j + 0];
            const float x1 = p[2 * j + 1];
            p[2 * j + 0] = x0 * cs[j] - x1 * sn[j];
            p[2 * j + 1] = x0 * sn[j] + x1 * cs[j];
        }
    }
}

// ---------------------------------------------------------------- the patch geometry (shared: embed + merger)

/// The picture's RGB888 pixels into the patch matrix, [ph * pw][3 * ps * ps], each patch's entries in
/// (channel, kernel row, kernel column) order - the order a stride-ps convolution's weight rows are stored in, so
/// the embedding is one matmul and no convolution kernel is needed.  chw is [3][height][width], normalised.
inline void pack_patches(const float* chw, int64_t width, int64_t height, int64_t ps, float* patches) {
    const int64_t ph = height / ps;
    const int64_t pw = width / ps;
    const int64_t patch_in = 3 * ps * ps;
    for (int64_t pr = 0; pr < ph; ++pr) {
        for (int64_t pc = 0; pc < pw; ++pc) {
            float* dst = patches + (pr * pw + pc) * patch_in;
            int64_t idx = 0;
            for (int64_t c = 0; c < 3; ++c) {
                const float* plane = chw + c * height * width;
                for (int64_t ky = 0; ky < ps; ++ky) {
                    const float* row = plane + (pr * ps + ky) * width + pc * ps;
                    for (int64_t kx = 0; kx < ps; ++kx) {
                        dst[idx++] = row[kx];
                    }
                }
            }
        }
    }
}

/// The spatial merger's unfold: every merge x merge block of patches becomes one row of D * merge^2 entries,
/// channel-major (d, dr, dc) - the order F.unfold over the 2 x 2 block and the merger's weight rows agree on, and
/// the order the merger's matmul reads.  x is [ph * pw][D] in (row, column) patch order; merged is
/// [(ph / merge) * (pw / merge)][D * merge^2] in (block row, block column) order.  merge == 1 is the identity
/// (the caller then skips the merger's matmul and feeds x straight on).
inline void merge_unfold(const float* x, int64_t ph, int64_t pw, int64_t d, int64_t merge, float* merged) {
    const int64_t m2 = merge * merge;
    const int64_t nx = pw / merge;
    for (int64_t rm = 0; rm < ph / merge; ++rm) {
        for (int64_t cm = 0; cm < nx; ++cm) {
            const int64_t mi = rm * nx + cm;
            float* dst = merged + mi * (d * m2);
            for (int64_t dd = 0; dd < d; ++dd) {
                for (int64_t dr = 0; dr < merge; ++dr) {
                    for (int64_t dc = 0; dc < merge; ++dc) {
                        const int64_t p = (rm * merge + dr) * pw + (cm * merge + dc);
                        dst[dd * m2 + dr * merge + dc] = x[p * d + dd];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- the preprocessing (Mistral's resize policy)

/// Round to nearest, ties to even - the rounding Mistral's image processor uses for the capped sides, so a picture
/// whose long side is exactly at the cap keeps its aspect instead of drifting a pixel.
inline int32_t round_half_even(double x) {
    const double f = std::floor(x);
    const double d = x - f;
    if (d > 0.5) return static_cast<int32_t>(f + 1.0);
    if (d < 0.5) return static_cast<int32_t>(f);
    const int64_t fi = static_cast<int64_t>(f);
    return static_cast<int32_t>((fi & 1) ? fi + 1 : fi);
}

/// A picture's target sides: the long side capped at max_side (aspect kept, round-half-even), then each side
/// ceil'd to a multiple of factor (= patch x merge).  {0, 0} for sides the tower cannot read.  A cap that is not
/// a multiple of the factor: the ceil'd side lands on the largest multiple the cap admits, never above it (the
/// published geometry's cap is exact - 1540 = 55 * 28 - and never reaches this; a geometry whose max_side is not
/// a multiple of its factor gets sides it can read, which encode_chw then accepts).
inline void target_size(int32_t width, int32_t height, int32_t factor, int32_t max_side, int32_t& out_w,
                        int32_t& out_h) {
    out_w = 0;
    out_h = 0;
    if (width <= 0 || height <= 0 || factor <= 0 || max_side < factor) return;
    int32_t w = width;
    int32_t h = height;
    const double ratio = std::max(static_cast<double>(h) / static_cast<double>(max_side),
                                  static_cast<double>(w) / static_cast<double>(max_side));
    if (ratio > 1.0) {
        w = std::max<int32_t>(1, round_half_even(static_cast<double>(w) / ratio));
        h = std::max<int32_t>(1, round_half_even(static_cast<double>(h) / ratio));
    }
    const int32_t ncols = (w - 1) / factor + 1;
    const int32_t nrows = (h - 1) / factor + 1;
    const int32_t cap_mult = (max_side / factor) * factor;   // the largest multiple of factor the cap admits (>= factor)
    out_w = std::min(ncols * factor, cap_mult);
    out_h = std::min(nrows * factor, cap_mult);
}

/// One axis of the area resize: the taps (source index, weight) each destination pixel averages over.
struct AreaAxis {
    std::vector<int32_t> off;      // [dst + 1]: the taps of destination d are off[d] .. off[d + 1]
    std::vector<std::pair<int32_t, float>> taps;
};

/// One axis's taps.  Downsample (src >= dst) is the exact box overlap - the area each source pixel contributes to
/// the destination pixel, normalised.  Upsample is the INTER_AREA zoom-in rule: a two-tap linear filter whose
/// fraction comes from the scale, which is what OpenCV's INTER_AREA does when it magnifies.
inline AreaAxis build_area_axis(int32_t src_n, int32_t dst_n) {
    AreaAxis ax;
    ax.off.assign(static_cast<size_t>(dst_n) + 1, 0);
    const double scale = static_cast<double>(src_n) / static_cast<double>(dst_n);
    const double inv_scale = static_cast<double>(dst_n) / static_cast<double>(src_n);
    if (src_n >= dst_n) {
        for (int32_t d = 0; d < dst_n; ++d) {
            ax.off[static_cast<size_t>(d)] = static_cast<int32_t>(ax.taps.size());
            const double s0 = static_cast<double>(d) * scale;
            const double s1 = std::min(static_cast<double>(src_n), static_cast<double>(d + 1) * scale);
            const int32_t i0 = std::max<int32_t>(0, static_cast<int32_t>(std::floor(s0)));
            const int32_t i1 = std::min<int32_t>(src_n, static_cast<int32_t>(std::ceil(s1)));
            const double inv_span = 1.0 / std::max(1e-12, s1 - s0);
            for (int32_t s = i0; s < i1; ++s) {
                const double lo = std::max(s0, static_cast<double>(s));
                const double hi = std::min(s1, static_cast<double>(s + 1));
                const double wgt = hi - lo;
                if (wgt > 1e-12) {
                    ax.taps.push_back({s, static_cast<float>(wgt * inv_span)});
                }
            }
        }
    } else {
        for (int32_t d = 0; d < dst_n; ++d) {
            ax.off[static_cast<size_t>(d)] = static_cast<int32_t>(ax.taps.size());
            int32_t sx = static_cast<int32_t>(std::floor(static_cast<double>(d) * scale));
            double fx = static_cast<double>(d + 1) - static_cast<double>(sx + 1) * inv_scale;
            fx = fx <= 0.0 ? 0.0 : fx - std::floor(fx);
            if (sx < 0) {
                sx = 0;
                fx = 0.0;
            }
            if (sx >= src_n - 1) {
                sx = src_n - 1;
                fx = 0.0;
            }
            if (fx <= 0.0) {
                ax.taps.push_back({sx, 1.0f});
            } else {
                ax.taps.push_back({sx, static_cast<float>(1.0 - fx)});
                ax.taps.push_back({sx + 1, static_cast<float>(fx)});
            }
        }
    }
    ax.off[static_cast<size_t>(dst_n)] = static_cast<int32_t>(ax.taps.size());
    return ax;
}

/// The area resize, RGB888 in, f32 out ([0, 255], not clamped - the caller normalises and clamps).  Two passes:
/// horizontal into a [src_h][dst_w][3] scratch, then vertical.  An identity (same sides) is a straight widen.
/// Host-only: the resize is the server's / the vision process's step, before the pixels reach a card.
inline void resize_area_f32(const uint8_t* src, int32_t src_w, int32_t src_h, int32_t dst_w, int32_t dst_h,
                            std::vector<float>& out) {
    out.assign(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3u, 0.0f);
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
    if (src_w == dst_w && src_h == dst_h) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(src[i]);
        return;
    }
    const AreaAxis ax_x = build_area_axis(src_w, dst_w);
    const AreaAxis ax_y = build_area_axis(src_h, dst_h);

    std::vector<float> tmp(static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3u, 0.0f);
    for (int32_t sy = 0; sy < src_h; ++sy) {
        const uint8_t* srow = src + static_cast<size_t>(sy) * static_cast<size_t>(src_w) * 3u;
        float* trow = tmp.data() + static_cast<size_t>(sy) * static_cast<size_t>(dst_w) * 3u;
        for (int32_t dx = 0; dx < dst_w; ++dx) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t ti = ax_x.off[static_cast<size_t>(dx)]; ti < ax_x.off[static_cast<size_t>(dx) + 1]; ++ti) {
                const auto& tap = ax_x.taps[static_cast<size_t>(ti)];
                const uint8_t* px = srow + static_cast<size_t>(tap.first) * 3u;
                r += tap.second * static_cast<float>(px[0]);
                g += tap.second * static_cast<float>(px[1]);
                b += tap.second * static_cast<float>(px[2]);
            }
            trow[static_cast<size_t>(dx) * 3u + 0] = r;
            trow[static_cast<size_t>(dx) * 3u + 1] = g;
            trow[static_cast<size_t>(dx) * 3u + 2] = b;
        }
    }
    for (int32_t dy = 0; dy < dst_h; ++dy) {
        float* drow = out.data() + static_cast<size_t>(dy) * static_cast<size_t>(dst_w) * 3u;
        for (int32_t ti = ax_y.off[static_cast<size_t>(dy)]; ti < ax_y.off[static_cast<size_t>(dy) + 1]; ++ti) {
            const auto& tap = ax_y.taps[static_cast<size_t>(ti)];
            const float* trow = tmp.data() + static_cast<size_t>(tap.first) * static_cast<size_t>(dst_w) * 3u;
            const float wgt = tap.second;
            for (size_t k = 0; k < static_cast<size_t>(dst_w) * 3u; ++k) {
                drow[k] += wgt * trow[k];
            }
        }
    }
}

/// The RGB888 -> normalised CHW step the tower's first matmul reads: each channel (px / 255 - mean) / std,
/// [3][height][width].  mean / std are the file's (clip.vision.image_mean / image_std), per channel.
inline void normalize_chw(const float* rgb, int64_t width, int64_t height, const float mean[3], const float stdv[3],
                          float* chw) {
    const size_t plane = static_cast<size_t>(height) * static_cast<size_t>(width);
    for (int c = 0; c < 3; ++c) {
        const float inv_std = 1.0f / stdv[c];
        float* dst = chw + static_cast<size_t>(c) * plane;
        for (size_t i = 0; i < plane; ++i) {
            dst[i] = (rgb[i * 3u + static_cast<size_t>(c)] * (1.0f / 255.0f) - mean[c]) * inv_std;
        }
    }
}

}  // namespace nemochonk::vision