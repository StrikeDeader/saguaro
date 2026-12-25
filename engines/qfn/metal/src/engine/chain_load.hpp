// metal/src/engine/chain_load.hpp - the engine's model-loading rules, shared with the timing tools
// (tests/token_chain.cpp, tests/prompt_chain.cpp).  PLAN-mac-chain-tools: the tools could not run on the
// Mac - a 24.7 GB shard (Qwen4-35B-A3B UD-Q4_K_XL) is bigger than one Metal buffer, and token_chain's Q8_0
// hyper-connection read assumed a BF16 file (a file whose HC matrices are Q8_0 already left it a zero-byte
// buffer).  The engine loads these same files: it wraps the mapping in overlapping chunks sized by the
// largest range bound at one offset, binds a layer's routed experts as one range at their first tensor, and
// reads each HC matrix from its load-time Q8_0 copy or from the file's own Q8_0 tensor.  Every rule below
// is the engine's own, verbatim from the site named in its comment; the tools call these instead of
// carrying a second copy that drifts (prompt_chain.cpp's stale unit_of is exactly that drift: it said
// IQ3_XXS dequantizes at 32 where the kernel's unit - and the engine's pc_unit_of - is 16).  Pure host
// code: no Metal, no GPU - tests/chain_load_test.cpp pins it on Linux.
#pragma once

#include "model_file.hpp"
#include "ref_quant.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace strata::metal_engine {

// The n-gram table's tensor: the host reads it from the SSD, the GPU never binds it - out of the span
// (window.cpp's init span loop skips it; in a Gyro file it is 28.8 GB of the one file).
inline constexpr const char* chain_ngram_tensor = "per_layer_token_embd.weight";

// The chunks of a model bigger than one Metal buffer overlap by the largest range bound at one offset: a
// tensor, or a layer's routed experts (gate, up and down, bound together at the first of them:
// chain_moe_rebase).  window.cpp's init span loop, verbatim (nlayers = the engine's NL; the loop reaches
// blk.<nlayers> too - an in-file MTP block's experts, bound as one range by the drafter).
inline size_t chain_span(const ModelFile& f, int nlayers) {
    size_t span = 0;
    for (const auto& kv : f.tensors)
        if (kv.first != chain_ngram_tensor) span = std::max<size_t>(span, kv.second.bytes);
    for (int l = 0; l <= nlayers; ++l) {   // (blk.<nlayers>: an in-file MTP block's experts)
        const std::string b = "blk." + std::to_string(l) + ".";
        const ModelTensor *g = f.find(b + "ffn_gate_exps.weight"), *u = f.find(b + "ffn_up_exps.weight"),
                        *d = f.find(b + "ffn_down_exps.weight");
        if (!g || !u || !d) continue;
        const uint64_t lo = std::min({g->offset, u->offset, d->offset});
        const uint64_t hi = std::max({g->offset + g->bytes, u->offset + u->bytes, d->offset + d->bytes});
        span = std::max<size_t>(span, (size_t)(hi - lo));
    }
    return span;
}

// A layer's routed experts bound as one range at their first tensor's offset: the base the buffer is bound
// at, the three offsets made relative to it.  0 when the wrap is one buffer (no chunks) - the offsets stay
// file-relative.  window.cpp's moe_rebase, verbatim (its stream_ arm is the engine's streamed arena, which
// binds the experts per layer's first expert tensor in the arena's own chunks; the tools never stream).
inline size_t chain_moe_rebase(uint64_t& g, uint64_t& u, uint64_t& d, bool chunked) {
    if (!chunked) return 0;
    const uint64_t b = std::min({g, u, d});
    g -= b; u -= b; d -= b;
    return (size_t) b;
}

// The chunk a file offset binds in a chunked wrap: mtl_rt.mm's BO, verbatim.  The stride is
// maxBufferLength - span, so any range of up to span bytes that starts in a chunk fits that chunk.
inline size_t chain_chunk_of(size_t off, size_t stride, size_t nchunks) {
    return std::min(off / stride, nchunks - 1);
}

// The HC read's Q8_0 rule (window.cpp's load-time loop): a file's BF16 down / up / inject matrices are
// quantized once at load (ggml's q8_0 rule); the Gyro file's Q6_K / IQ4_NL ones go through BF16 first, so
// the Q8_0 copy is made from the same numbers.  A tensor the rule copies (the engine gates BF16 on its
// SAGUARO_HC_Q8 switch, default on - the tools' Q8 read is the default too).
inline bool chain_hc_copy(int type, const std::string& name) {
    const bool conv = type == ref::BF16 || type == ref::Q6_K || type == ref::IQ4_NL;
    return conv && name.find("hc_") != std::string::npos && name.find("_norm") == std::string::npos;
}

// One copied matrix's bytes in the Q8_0 buffer (window.cpp's load-time loop): ne / 32 * 34, ggml's q8_0
// rule.  A tensor whose element count is not a whole number of 32-value blocks rounds down, as the engine's
// loop does (the HC matrices are always whole: 2560 and 320 are multiples of 32).
inline size_t chain_q8_copy_bytes(uint64_t ne) { return (size_t) (ne / 32 * 34); }

// The Q8_0 buffer's allocation: page-rounded, PLUS a page - window.cpp's "+ a page: a file with Q8_0 HC
// already has no copies".  Without the page a file whose HC matrices are Q8_0 in the file (Qwen4-35B-A3B's
// are) allocates a ZERO-BYTE buffer, which is the zero-byte buffer token_chain died on; with none of the
// three matrices copied the read takes the file's own tensors (chain_hc_src) and the buffer is never bound.
inline size_t chain_q8_buf_bytes(size_t tot) { return (tot + 4095) / 4096 * 4096 + 4096; }

// Where one HC matrix is read from (window.cpp's gr_read src()/is_q8()): a load-time Q8_0 copy, or the
// file's own tensor - Unsloth's HC matrices are Q8_0 already, their inject rows F32 (the q8f down kernel
// reads those).  Unusable: no copy and a type neither the Q8_0 nor the BF16 kernel family reads - the
// caller says so instead of binding a buffer the kernels would misread.
enum class ChainHcSrc { Copy, File, Unusable };
inline ChainHcSrc chain_hc_src(bool has_copy, int type) {
    if (has_copy) return ChainHcSrc::Copy;
    return type == ref::Q8_0 || type == ref::BF16 || type == ref::F32 ? ChainHcSrc::File : ChainHcSrc::Unusable;
}

// The dense dequantize (dq_f16) grid's unit per type: the elements one thread decodes.  prompt_chain.inc's
// pc_unit_of, verbatim - the 16-unit formats (Q2_0, the i-quants, BF16, F32) and the 32-unit rest; the
// kernel's own guard (dq_f16: u * UNIT >= n_in) makes a too-large grid safe, a too-small one silently
// leaves units undecoded, which is why the tools' stale copy (IQ3_XXS at 32) had to go.
inline int chain_dq_unit(int t) {
    return t == ref::Q2_0 || t == ref::IQ3_S || t == ref::BF16 || t == ref::F32 || t == ref::IQ3_XXS ||
                   t == ref::IQ2_XXS || t == ref::IQ2_XS || t == ref::IQ2_S
               ? 16
               : 32;
}

// The v2 (no matrix-unit layout) expert tiles and their indirect grids: window.cpp's gu2_tn / gu2_tile /
// dn2_tile, verbatim.  The K-quants need TK 128 and a 16-row tile whose grid is NFF / 16 at meta[11] (the
// 64-row tiles' grid, NFF / 64, at meta[2] computes a quarter of the rows on a 16-row tile - 472c19adbd);
// Q8_0 / IQ4_XS take their 32-value units at TK 32; the rest TK 16.
inline int gu2_tn(int t) { return t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K ? 16 : 64; }
inline std::string gu2_tile(int t) {
    if (t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K) return "_16_16_128_2";   // the M4's best (513fc615)
    if (t == ref::Q8_0 || t == ref::IQ4_XS) return "_16_64_32_2";
    return "_16_64_16_2";
}
inline std::string dn2_tile(int t) {
    if (t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K) return "_16_64_128_2";   // Qwen4's K-quant down (UD-Q4_K_XL: Q5_K / Q6_K)
    return t == ref::IQ4_NL || t == ref::Q5_1 || t == ref::Q8_0 || t == ref::IQ4_XS ? "_16_64_32_2" : "_16_64_16_2";
}

}  // namespace strata::metal_engine