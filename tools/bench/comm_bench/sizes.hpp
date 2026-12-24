// tools/bench/comm_bench/sizes.hpp - the engines' real message sizes (PLAN-p9-comm-bench: "at the engines'
// real message sizes (QFN layer split hand-off, DS4 EP pairs, tensor-split all-reduce sizes - read them from
// the engines' code and list them)").  Each entry carries the file:line the figure is read from, so the card
// run's table says exactly what it measured.  The entries are the message CLASSES the engines move; the bench
// times every op (all-reduce, all-gather, send, recv) at every size, and --size ID=BYTES adds rows for the
// pack-derived sizes the engines read from their model files at load (Hy4 / Ling / MM3 / IK2's tensor-parallel
// widths live in the packs, not in the tree - the manager adds them with --size).
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace bench {

/// One message size: the id the table / JSON name it by, the bytes, and where the figure comes from.
struct SizeEntry {
    std::string id;
    size_t bytes = 0;
    std::string source;   // the engine code the figure is read from (file:line)
    std::string note;
};

// The constants the figures derive from, each read from the engine code it names.

// DS4's hidden (g.dim) is read from its GGUF pack at load (src/ds4/ds4_model.cu uses g.dim throughout); the
// tree carries no figure for it, so the DS4 rows are parameterised (--ds4-dim) and the default is a labelled
// placeholder the manager's run replaces with the pack's dim.
inline constexpr size_t kDs4DimDefault = 7168;
inline constexpr size_t kDs4Win = 16;        // kWin: src/ds4/ds4_kernels.cuh:22 "tokens a window takes at most"
inline constexpr size_t kDs4ArBytesPerElem = 2;   // the TP all-reduce's FP16 partials: src/ds4/ds4_host_ar.cpp
                                                  // ("the members' FP16 partials"), src/ds4/ds4_kernels.cuh:634
inline constexpr size_t kQfnChunk = 2048;    // the layer split's chunk: engines/qfn/src/program/generate.cpp:4161
                                             // ("a split keeps ... 2048-token chunks, priced into the split search");
                                             // the 2048 default chunk: generate.cpp:4175 (own_chunk = ... ? 2048 : ...)
inline constexpr size_t kQfnN = 2048;        // kN, the Qwen4 shape: compiled_geo.hpp's select() (kN = 2048)
inline constexpr size_t kQfnHc = 4;          // kHC: engines/qfn/include/saguaro_qfn/core/compiled_geo.hpp:35
inline constexpr size_t kQfnRowFloats = kQfnN * kQfnHc;   // D = kN * kHC: prefill.cpp:161
inline constexpr size_t kQfnRowBytes = kQfnRowFloats * 4; // the hand-off rows are F32: prefill.cpp:1709 (* 4)

/// The default table: the five engine-message classes the plan names, in the engines' own order.
inline std::vector<SizeEntry> default_sizes(size_t ds4_dim = kDs4DimDefault) {
    return {
        {"qfn-handoff", kQfnChunk * kQfnRowBytes,
         "engines/qfn/src/prefill/prefill.cpp:1709 (the hand-off buffer is chunk * D * 4); D = kN * kHC "
         "(prefill.cpp:161), kHC = 4 (engines/qfn/include/saguaro_qfn/core/compiled_geo.hpp:35), kN = 2048 (the "
         "Qwen4 shape, compiled_geo.hpp's select); chunk = 2048 tokens (program/generate.cpp:4161, the 2048 "
         "default chunk at generate.cpp:4175)",
         "the layer split's hand-off chunk (F32 rows of D floats).  SAGUARO_HANDOFF_PIPE (prefill.cpp:427) "
         "moves one in P row pieces (P = 2..16, opt-in): a piece is bytes / P"},
        {"ds4-ep-x", kDs4Win * ds4_dim * 4,
         "src/ds4/ds4_model.cu:18608 (the EP partner's input is P.x = kWin * D floats); kWin = 16 "
         "(src/ds4/ds4_kernels.cuh:22)",
         "DS4_EP's window activations to the partner (F32).  dim = the pack's g.dim (--ds4-dim; the default "
         "is a placeholder - the tree carries no figure for it)"},
        {"ds4-ep-res", kDs4Win * ds4_dim * 4,
         "src/ds4/ds4_model.cu:18596 (the partner's answer lands in an ep_res slot of kWin * D floats, "
         "host-mapped); kWin = 16 (src/ds4/ds4_kernels.cuh:22)",
         "DS4_EP's partner's weighted sum back (F32) - the same size as ds4-ep-x; the engine's own transport "
         "is host-mapped (not standalone-callable), so the send / recv rows at this size stand in for it"},
        {"ds4-tp-ar-window", kDs4Win * ds4_dim * kDs4ArBytesPerElem,
         "src/ds4/ds4_model.cu:28453 (the TP group all-reduces T * D per decode window, T <= kWin = 16); "
         "FP16 partials: src/ds4/ds4_host_ar.cpp, src/ds4/ds4_kernels.cuh:634",
         "the tensor-split all-reduce of a decode window (FP16); DS4_AR_F16=0 puts the wire at FP32 (x2)"},
        {"ds4-tp-ar-token", 1 * ds4_dim * kDs4ArBytesPerElem,
         "src/ds4/ds4_model.cu:28222 (allreduce(d.ao, T * D) at T = 1 for a single token); FP16 partials as "
         "above",
         "the tensor-split all-reduce of one decoded token (FP16)"},
    };
}

}  // namespace bench