// include/saguaro_qfn/core/compiled_geo.hpp - the one place the engine's model sizes are written.
//
// Two shapes: Qwen3.8-Flash-Next's and Qwen4-35B-A3B's (same graph, smaller widths).  One binary runs both on every
// backend: the sizes are variables set once at load from the model file (select()); the GPU kernels are compiled for
// each shape and dispatched on kQwen4 (core/kernel_geo.hpp).  Dependency-free on purpose: CUDA, HIP, Metal-host and
// CPU sources include it.
#pragma once

namespace strata::geo {

/// A size derived from the shape, computed on each read: the stand-in for a derived constexpr.
template <class T>
struct Derived {
    T (*f)();
    constexpr Derived(T (*g)()) : f(g) {}
    operator T() const { return f(); }
};
#define SAGUARO_GEO_DERIVED(T, name, expr) inline constexpr ::strata::geo::Derived<T> name{[]() -> T { return (expr); }}
#define SAGUARO_GEO_ALIAS(name, var) inline int& name = var
#define SAGUARO_GEO_CONST const          // (a local copy of a size)

// Flash-Next's until select()
inline bool kQwen4 = false;
inline int kN = 2560;        // n_embd (Qwen4 2048)
inline int kLayers = 48;     // the trunk (40; Qwen4's GGUF blk.40 is the MTP/NextN block)
inline int kNHead = 24;      // query heads (16)
inline int kVHeads = 48;     // GDN value heads (32)
inline int kLR = 320;        // hc_lr (256)
inline int kNE = 512;        // routed experts (256)
inline int kTopK = 10;       // experts per token (8)
inline int kFF = 640;        // expert and shared expert FF (512)
inline int kPleRow = 160;    // embedding_length_per_layer_input (128)

// the same in both shapes
inline constexpr int kHC = 4;          // hyper-connection streams
inline constexpr int kNKV = 2;         // KV heads
inline constexpr int kHD = 256;        // attention head width
inline constexpr int kRot = 64;        // rope slice
inline constexpr int kS = 128;         // GDN state (key and value head width)
inline constexpr int kHK = 16;         // GDN key heads
inline constexpr int kConv = 4;        // GDN conv kernel
inline constexpr int kVocab = 248320;

// derived (Flash-Next's to start: constant initialization, no static-init order to mind)
inline int kG = 12, kZV = 6144, kC = 10240, kHCD = 10240, kQG = 12288, kQW = 6144, kQsaLayers = 12, kGdnLayers = 36;

// the larger of the two shapes (Flash-Next's), for what is sized at compile time
inline constexpr int kMaxN = 2560, kMaxLayers = 48, kMaxNHead = 24, kMaxVHeads = 48, kMaxLR = 320, kMaxNE = 512,
                     kMaxTopK = 10, kMaxFF = 640, kMaxPleRow = 160;

/// The shape a model file takes; select() is called once at load, before anything reads the sizes.
inline void select(bool qwen4) {
    kQwen4 = qwen4;
    kN = qwen4 ? 2048 : 2560;
    kLayers = qwen4 ? 40 : 48;
    kNHead = qwen4 ? 16 : 24;
    kVHeads = qwen4 ? 32 : 48;
    kLR = qwen4 ? 256 : 320;
    kNE = qwen4 ? 256 : 512;
    kTopK = qwen4 ? 8 : 10;
    kFF = qwen4 ? 512 : 640;
    kPleRow = qwen4 ? 128 : 160;
    kG = kNHead / kNKV;
    kZV = kS * kVHeads;
    kC = 2 * kS * kHK + kZV;
    kHCD = kHC * kN;
    kQG = 2 * kNHead * kHD;
    kQW = kNHead * kHD;
    kQsaLayers = kLayers / 4;
    kGdnLayers = kLayers - kQsaLayers;
}

}  // namespace strata::geo
