// include/saguaro_qfn/core/kernel_geo.hpp - the GPU kernels' compile-time view of the two model shapes.
//
// The sizes in compiled_geo.hpp are variables (one binary runs Qwen3.8-Flash-Next and Qwen4-35B-A3B, select() at load).
// A kernel keeps its tiles compile-time by taking a Shape: geo::Shape<false> is Flash-Next's, geo::Shape<true> Qwen4's,
// and the host side picks one once per launch (geo::with_shape).  A source whose every kernel is shaped is compiled
// twice instead (SAGUARO_KGEO_TU, below): each copy in its own namespace, its entry points dispatching on geo::kQwen4.
#pragma once

#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/core/geometry.hpp"

namespace strata::geo {

template <bool Q4>
struct Shape {
    static constexpr bool kQwen4 = Q4;
    static constexpr int kN = Q4 ? 2048 : 2560;
    static constexpr int kLayers = Q4 ? 40 : 48;
    static constexpr int kNHead = Q4 ? 16 : 24;
    static constexpr int kVHeads = Q4 ? 32 : 48;
    static constexpr int kLR = Q4 ? 256 : 320;
    static constexpr int kNE = Q4 ? 256 : 512;
    static constexpr int kTopK = Q4 ? 8 : 10;
    static constexpr int kFF = Q4 ? 512 : 640;
    static constexpr int kPleRow = Q4 ? 128 : 160;
    static constexpr int kHC = geo::kHC, kNKV = geo::kNKV, kHD = geo::kHD, kRot = geo::kRot, kS = geo::kS,
                         kHK = geo::kHK, kConv = geo::kConv, kVocab = geo::kVocab;
    static constexpr int kG = kNHead / kNKV;
    static constexpr int kZV = kS * kVHeads;
    static constexpr int kC = 2 * kS * kHK + kZV;
    static constexpr int kHCD = kHC * kN;
    static constexpr int kQG = 2 * kNHead * kHD;
    static constexpr int kQW = kNHead * kHD;
    static constexpr int kQsaLayers = kLayers / 4;
    static constexpr int kGdnLayers = kLayers - kQsaLayers;
    static_assert(kNHead % kNKV == 0 && kN % 256 == 0 && kFF % 128 == 0 && kLR % 32 == 0 && kPleRow % 32 == 0,
                  "kernel_geo: the kernels tile these in 32s, 128s and 256s");
    static_assert(kN <= kMaxN && kLayers <= kMaxLayers && kNHead <= kMaxNHead && kVHeads <= kMaxVHeads &&
                      kLR <= kMaxLR && kNE <= kMaxNE && kTopK <= kMaxTopK && kFF <= kMaxFF && kPleRow <= kMaxPleRow,
                  "kernel_geo: the caps");
};
template <bool Q4>
constexpr core::ModelGeometry shape_geometry() { return Q4 ? core::qwen4_35b_a3b() : core::ModelGeometry{}; }
template <bool Q4>
constexpr bool shape_matches() {
    using S = Shape<Q4>;
    constexpr core::ModelGeometry g = shape_geometry<Q4>();
    return g.n_embd == S::kN && g.n_layers == S::kLayers && g.n_head == S::kNHead && g.n_head_kv == S::kNKV &&
           g.ssm_v_heads == S::kVHeads && g.ssm_value_dim == S::kZV && g.ssm_conv_channels == S::kC && g.hc_lr == S::kLR &&
           g.hc == S::kHC && g.n_ff == S::kFF && g.n_expert == S::kNE && g.n_expert_used == S::kTopK &&
           g.ple_dim == S::kPleRow && g.head_dim == S::kHD && g.ssm_state_size == S::kS && g.ssm_k_heads == S::kHK;
}
static_assert(shape_matches<false>() && shape_matches<true>(), "core/geometry.hpp and core/kernel_geo.hpp disagree");
/// A size both shapes share (a kernel fixing it compiles once): its value, else -1.
template <class T>
constexpr T shared_size(T core::ModelGeometry::*m) {
    return shape_geometry<false>().*m == shape_geometry<true>().*m ? shape_geometry<false>().*m : T(-1);
}

using FlashNextShape = Shape<false>;
using Qwen4Shape = Shape<true>;

/// f(Shape<...>{}) for the loaded model's shape: the one runtime branch, at a launch site.
template <class F>
inline decltype(auto) with_shape(F&& f) {
    if (kQwen4) return f(Qwen4Shape{});
    return f(FlashNextShape{});
}

}  // namespace strata::geo

// A source compiled once per shape: <file>.cu is Flash-Next's copy (SAGUARO_KGEO_QWEN4 0) and carries the entry
// points, and the Qwen4 copy is the same source compiled again under SAGUARO_KGEO_QWEN4 1 by
// saguaro_kernel_variants() (cmake/saguaro_kernel_variants.cmake, BLD-4; the <file>_qwen4.cu wrapper files are
// gone).  The shaped code sits in namespace SAGUARO_KGEO_NS (geo_flash / geo_qwen4) and reads its sizes from KG;
// SAGUARO_KGEO_API lists the entry points ((ret, name, params, args) each) so the Flash-Next copy declares
// Qwen4's and defines the dispatching ones.
#if defined(SAGUARO_KGEO_TU)
#if !defined(SAGUARO_KGEO_QWEN4)
#define SAGUARO_KGEO_QWEN4 0
#endif
#if SAGUARO_KGEO_QWEN4
#define SAGUARO_KGEO_NS geo_qwen4
#else
#define SAGUARO_KGEO_NS geo_flash
#endif
#define SAGUARO_KGEO_DECL(ret, name, params, args) ret name params;
#define SAGUARO_KGEO_DISPATCH(ret, name, params, args) \
    ret name params { return ::strata::geo::kQwen4 ? geo_qwen4::name args : geo_flash::name args; }
/// The entry points of one twice-compiled source: in the Flash-Next copy, Qwen4's declared and the public ones defined.
#if SAGUARO_KGEO_QWEN4
#define SAGUARO_KGEO_ENTRY_POINTS(LIST)
#else
#define SAGUARO_KGEO_ENTRY_POINTS(LIST)        \
    namespace geo_qwen4 {                      \
    LIST(SAGUARO_KGEO_DECL)                    \
    }                                          \
    LIST(SAGUARO_KGEO_DISPATCH)
#endif
#endif
