
// src/core/layer.cpp - the GDN layer, composed.  See the header for the operation order and its traps.
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro/mem/host_arena.hpp"   // p3-host-arena: the elastic host K/V's pre-registered chunks (host_arena())
#include "saguaro/mem/pregrow_wiring.hpp"   // p3-mem-thread-pregrow item 3: the mem worker's handler over the arena (pregrow_wiring())
#include "saguaro_qfn/kernels/verify_kernels.hpp"
#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/route_window.hpp"
#include "saguaro_qfn/core/conversation_memory.hpp"
#include "saguaro_qfn/core/devnotes.hpp"
#include "saguaro_qfn/core/host_ring.hpp"   // P125z2: the silent host-range event ring (pins, unpins, bound failures)
#include "saguaro_qfn/core/host_grow_room.hpp"
#include "saguaro_qfn/core/kv_host_growth.hpp"
#include "saguaro_qfn/core/conversation_buffer.hpp"   // ram-after-long-chat-142: anon_resident_bytes() for the trim step's RssAnon line
#include "saguaro_qfn/core/kv_resident_elastic.hpp"   // SAGUARO_KV_RESIDENT_ELASTIC: the window's pure sizing arithmetic
#include "saguaro_qfn/core/vram_policy.hpp"           // the card's paging floor (the window's fresh-VRAM cap)
#include "saguaro_qfn/core/layer.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/slot_sizing.hpp"
#include "saguaro_qfn/core/vmm_grow.hpp"
#include "saguaro_qfn/core/pin_budget.hpp"
#include "saguaro_qfn/core/progress.hpp"   // hang-2111: a finished host K/V (un)registration step beats
#include "saguaro_qfn/platform/numa.hpp"
#include "saguaro_qfn/platform/address_range.hpp"   // the elastic host copies' reserve / commit / give-back (Windows too)
#include "saguaro_qfn/core/native_dense.hpp"
#include "saguaro_qfn/core/native_head.hpp"
#include "saguaro_qfn/kernels/bf16_bits.hpp"
#include "saguaro_qfn/kernels/bf16_gemv.hpp"
#include "saguaro_qfn/kernels/elementwise.hpp"
#include "saguaro_qfn/kernels/gdn.hpp"
#include "saguaro_qfn/kernels/qsa.hpp"
#include "saguaro_qfn/kernels/kv_q4.hpp"
#include "saguaro_qfn/kernels/kv_q8.hpp"
#include "saguaro_qfn/kernels/split_copy.hpp"
#include "saguaro_qfn/kernels/quantize_act.hpp"
#include "saguaro_qfn/kernels/fuse_decode.hpp"
#include "saguaro_qfn/kernels/gdn_conv_fuse.hpp"
#include "saguaro_qfn/kernels/rope.hpp"
#include "saguaro_qfn/kernels/yarn_step.hpp"
#include "saguaro_qfn/kernels/router_top10.hpp"
#include "saguaro_qfn/kernels/s2_gemv_q8.hpp"
#include "saguaro_qfn/kernels/s_gemv.hpp"
#include "saguaro_qfn/kernels/shared_expert.hpp"
#include "saguaro_qfn/kernels/native_mmvq.hpp"
#include "saguaro_qfn/kernels/native_moe.hpp"
#include "saguaro_qfn/kernels/native_gdn.hpp"
#include "saguaro_qfn/kernels/native_gdn_preprocess.hpp"
#include "saguaro_qfn/kernels/native_router.hpp"
#include "saguaro_qfn/kernels/native_qsa.hpp"
#include "saguaro_qfn/kernels/native_qsa_indexer.hpp"
#include "saguaro_qfn/kernels/mrope.hpp"
#include "saguaro_qfn/kernels/native_rope.hpp"
#include "saguaro_qfn/kernels/native_flash_attn.hpp"
#include "saguaro_qfn/kernels/fused_gr.hpp"
#include "saguaro_qfn/kernels/cvec.hpp"
#include "saguaro_qfn/kernels/qsa_decode_attn.hpp"
#include "saguaro_qfn/kernels/fused_gdn.hpp"
#include "saguaro_qfn/kernels/qsa_select.hpp"
#include <algorithm>
#include <functional>
#include <optional>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <map>
#include <memory>
#include <mutex>
#include <atomic>
#include <numeric>
#include <vector>
#include <saguaro_qfn/core/guarded_waits.hpp>   // last: from here on a whole-device wait is checked
namespace strata::core {
namespace { bool g_shared_early = true; bool g_fused_gr = false; bool g_fast_attn = true; bool g_publish_kernel = true; bool g_fused_gdn = true; bool g_fast_select = true; }
namespace {constexpr int Q8K_BYTES_PER_BLOCK = 292;
constexpr int Q8K_ELEMS_PER_BLOCK = 256;
constexpr float RMS_EPS = 1e-6f;
const std::string EMBEDDING_NAME = "token_embd.weight";
// qwen4exp.attention.layer_norm_rms_epsilon, used for BOTH norms here
/// A Q8_K buffer needs `n` a multiple of 256 and `n/256` blocks of 292 bytes.
uint64_t q8k_bytes(int64_t n) { return (uint64_t) (n / Q8K_ELEMS_PER_BLOCK) * Q8K_BYTES_PER_BLOCK; }
/// `s_gemv_q8k` takes the canonical-form attributes; a `WeightRef` carries them, and a tensor that is NOT
/// quantized has none.  Returns false and names the tensor rather than building a form out of zeroes - which
/// would decode every code as `0 + bias` and produce a perfectly finite wrong answer.
bool sform_of(const WeightRef& r, strata::kernels::SForm& f, const std::string& name, std::string& err) {    if (!r.quantized()) {        err = name + " is not a quantized tensor, so it has no S-form";        return false;    }    f.code_bits = r.code_bits;    f.code_bias = r.code_bias;    f.group_elems = r.group_elems;    f.codebook = r.codebook_iq4nl ? strata::kernels::Codebook::Iq4Nl : strata::kernels::Codebook::Affine;    f.has_offset = r.has_offset;    f.act_kind = r.act_kind;
// carried, not derived - see the note on `SForm::act_kind`
return true;}
/// The three canonical planes of a quantized tensor, located INSIDE the loaded region.
//
//
// **THIS FUNCTION USED TO RE-DERIVE THE LAYOUT, AND THAT IS HOW A WIDTH BUG SURVIVED A ROUND.**  It computed
/// `n_groups = n_in / group_elems` and then `scales_bytes = n_out * n_groups * sizeof(float)` - 4 bytes per
/// scale for every tensor.  90 of the 303 quantized tensors hold fp16 scales in the pack (all 58 Q2_0 expert
/// tensors, plus Q4_0, Q5_0, Q8_0 and IQ4_NL), so for those the computed plane was TWICE the real one and the
/// three planes did not add up to the tensor.  The first diagnosis was "the manifest's `group_elems` must be
/// wrong, the real group is 64"; it is not, and an audit of all 303 tensors against `scales_fp16` found zero
/// inconsistencies.  **The unexamined input was the scale WIDTH, not the group COUNT.**
//
//
// The loader now widens fp16 scales to f32 on the way into the arena and records the resulting plane sizes in
/// the `WeightRef`, so this function has nothing left to derive - it reads what was loaded.  The redundancy is
/// deliberate: the sizes come from ONE place (the index, checked against the manifest by `pack_index.py` and
/// against the span by the loader), and this function only checks that they describe the tensor it was given.
//
//
// **THE PLANE KEY IS `offsets`, NOT `mins`, AND THAT COST 136 MiB.**  `tools/pack_index.py` and
/// `tools/pack_budget.py` both looked for `mins` and both therefore omitted the offset plane of 54 Q4_K/Q5_K
/// tensors - so the arena was sized without it AND the bytes were never copied.  Two tools agreeing is only
/// evidence when they do not share the assumption that is wrong.  This function refuses rather than guessing,
/// which is what caught it.
struct Planes {    const uint8_t* codes = nullptr;    const float* scales = nullptr;    const float* offset = nullptr;
///< null when the form has none
};
bool plane_ptrs(const WeightRef& r, const std::string& name, Planes& out, std::string& err) {
// S2, S4 AND S8 ALL SPLIT THE SAME WAY.  The plane LOCATION does not depend on the code width - the three
// sizes come from the index and are checked against the tensor below - so the guard is here to catch a
// tensor that is not quantized at all, not to pick a decoder.  WHICH KERNEL reads the planes is the
// caller's choice and the two differ: an S2 tensor's activation contract is Q8_0 (`s2_gemv_q8`) while a
// K-quant's is Q8_K (`s_gemv_q8k`).  This used to accept only 4 and 8, which refused `attn_q` - a Q2_0
// tensor and the reason the QSA layer could not be composed at all.
if (r.code_bits != 2 && r.code_bits != 4 && r.code_bits != 8) {        err = name + ": code_bits " + std::to_string(r.code_bits) + " is not an S2/S4/S8 form";        return false;    }    const uint64_t end = r.codes_bytes + r.scales_bytes + r.offset_bytes;    if (r.codes_bytes == 0 || r.scales_bytes == 0 || end != r.bytes) {        char buf[320];        std::snprintf(buf, sizeof buf,                      "%s: the planes add up to %llu B but the tensor is %llu B (codes %llu, scales %llu, "                      "offsets %llu) - what the loader recorded is not the layout that was loaded",                      name.c_str(), (unsigned long long) end, (unsigned long long) r.bytes,                      (unsigned long long) r.codes_bytes, (unsigned long long) r.scales_bytes,                      (unsigned long long) r.offset_bytes);        err = buf;        return false;    }    if (r.has_offset != (r.offset_bytes != 0)) {        err = name + ": has_offset is " + std::to_string(r.has_offset ? 1 : 0) + " but the offset plane is " +              std::to_string(r.offset_bytes) + " B";        return false;    }    const uint8_t* base = (const uint8_t*) r.data;    out.codes = base;    out.scales = (const float*) (base + r.codes_bytes);    out.offset = r.offset_bytes ? (const float*) (base + r.codes_bytes + r.scales_bytes) : nullptr;    return true;}
constexpr int TPR = 32;
bool native_bf16_projections = false;
bool native_flash_attn_short = false;

void project_bf16(const float* x, const uint16_t* x_bf16, const uint16_t* weights, float* out,
                  int64_t n_in, int64_t n_out, bool split, void* stream) {
    using namespace strata::kernels;
    if (native_bf16_projections) bf16_gemv_fp32_mmvf(x, weights, out, n_in, n_out, stream);
    else if (split) bf16_gemv_split(x_bf16, weights, out, n_in, n_out, TPR, stream);
    else bf16_gemv(x_bf16, weights, out, n_in, n_out, stream);
}
#if defined(SAGUARO_PRE75_BUILD)
// TWO BF16 projections of the SAME x in ONE kernel (`ssm_alpha`/`ssm_beta`, `indexer.q`/`indexer.k`).
// `bf16_gemv_pair` reproduces the warp-per-row accumulation, which is what `bf16_gemv_split` at TPR 32
// always runs and what plain `bf16_gemv` runs at n_out >= 64 - below that the plain entry uses the naive
// one-thread-per-row sum and the pair would round differently, so those shapes keep two calls.
void project_bf16_pair(const float* x, const uint16_t* x_bf16, const uint16_t* w1, float* o1, int64_t n_out1,
                       const uint16_t* w2, float* o2, int64_t n_out2, int64_t n_in, bool split, void* stream) {
    using namespace strata::kernels;
    if (native_bf16_projections) {
        bf16_gemv_fp32_mmvf(x, w1, o1, n_in, n_out1, stream);
        bf16_gemv_fp32_mmvf(x, w2, o2, n_in, n_out2, stream);
    } else if (split || (n_out1 >= 64 && n_out2 >= 64)) {
        bf16_gemv_pair(x_bf16, w1, o1, n_out1, w2, o2, n_out2, n_in, stream);
    } else {
        bf16_gemv(x_bf16, w1, o1, n_in, n_out1, stream);
        bf16_gemv(x_bf16, w2, o2, n_in, n_out2, stream);
    }
}
#endif
///< threads per row for the row-split GEMVs.
/// **MEASURED, NOT ASSUMED, AND 64 IS NOT BETTER.**  `dense_pass.exe` drives the same split kernels at
/// threads_per_row 64 and reports 248.5 GB/s, so matching it looked like free performance.  It is not:
/// TPR=64 gives 11.75 tok/s against 32's 11.99 with experts, and 20.19 against 20.26 without - identical
/// inside noise and marginally worse on both.  That is also what the stage table predicts, because the GEMVs
/// are only ~16% of a token, so a few percent there cannot move the total.  Kept at 32; the sweep that would
/// actually settle it is per-tensor, not global, and belongs with the fusion work rather than before it.
///< threads per row for the row-split GEMVs
/// Writes the sequence number into MAPPED PINNED memory.  A KERNEL, not cudaEventRecord - round 199 found
/// that an event record inside a capture is silently dropped, while this is captured normally and the host can
/// read its result MID-GRAPH.  One thread: it is a store.
// (the ring kernel lives in src/kernels/cuda/elementwise.cu; this file is HOST code)
/// WHICH ACTIVATION A QUANTIZED WEIGHT WANTS, AND IT IS A PROPERTY OF THE **TENSOR**, NOT OF ITS ROLE.
//
//
// Rounds 205-215 ran `gdn_layer` and `qsa_layer` on the assumption that a name implies a family: `attn_qkv` is
/// a K-quant, `attn_q` is Q2_0, and so on.  **The pack does not work that way.**  The same name is quantized
/// per LAYER, and the spread is wide:
//
//
//     attn_qkv     IQ4_XS x13, Q3_K x18, Q2_0 x1,  Q4_K x4      (36 GDN layers)
///     attn_gate    Q3_K x25,  IQ4_XS x4, Q4_K x3,  Q2_0 x4
///     attn_q       Q3_K x6,   IQ4_XS x4, Q2_0 x2                (12 QSA layers)
//
//
// `docs/activation-contract.md` fixes the rule per TYPE, and it is short:
//
//
//     code_bits == 2           ->  Q8_0,  via `quantize_q8_0` + `s2_gemv_q8`
///     anything else quantized  ->  Q8_K,  via `quantize_q8_K` + `s_gemv_q8k_split`
//
//
// Getting it wrong is worth 0.6-1.4% on the GEMV - a plausible vector, not a broken one - which is exactly
/// what Gate C1 exists to find and what nothing before C1 would have.  `s_gemv_q8k`'s own guard is what caught
/// it here (`code_bits 2 has no Q8_K contract`).
//
//
// `x80` and `xq8k` are the two quantized images of the SAME activation; a caller produces both once and this
/// picks.  Producing only the one it thinks it needs is how the assumption gets baked in again.
bool gemv_quantized(const WeightRef& w, const Planes& p, const strata::kernels::SForm& f, const uint8_t* x80, const uint8_t* xq8k,                    float* y, int64_t n_in, int64_t n_out, const std::string& name, void* stream,                    std::string& err, const float* x_f32 = nullptr, bool x_q8_1_ready = false) {
    using namespace strata::kernels;
    if (w.native_data) {
        if (!x_f32 || !w.native_q8_1 || !stream || n_in != w.ne0 || n_out != w.ne1) {
            err = name + ": native projection requires matching FP32 input and session scratch";
            return false;
        }
        try {
            // Plan v0.3 P3: a caller whose previous native projection quantized the SAME x into the shared
            // scratch, with no native projection in between, passes x_q8_1_ready and the quantize is skipped.
            if (w.native_type == 30)   // Qwen4 UD-Q8_K_XL's BF16 rows: the BF16 GEMV on the float input
                bf16_gemv_fp32_mmvf(x_f32, (const uint16_t*) w.native_data, y, n_in, n_out, stream);
            else {
            if (!x_q8_1_ready) native_quantize_q8_1(x_f32, w.native_q8_1, (int) n_in, 1, stream);
            native_mmvq(w.native_type, w.native_data, w.native_q8_1, y,
                        (int) n_in, (int) n_out, 1, stream);
            }
        } catch (const std::exception& error) {
            err = name + ": " + error.what();
            return false;
        }
        return true;
    }
    if ((w.code_bits == 2 || !w.wants_q8k()) ? !x80 : !xq8k) {
        err = name + ": missing canonical quantized activation";
        return false;
    }
    if (w.code_bits == 2) {
// S2 carries no offset plane and no SForm: its attributes are fixed (2 bits, group 64, bias -1), which
// is why `s2_gemv_q8` takes neither.
if (w.has_offset || p.offset != nullptr) {            err = name + ": an S2 form must have no offset plane";            return false;        }        if (w.group_elems != 64 || w.code_bias != -1) {            err = name + ": an S2 form must be group 64 with bias -1, this one is group " +                  std::to_string(w.group_elems) + " with bias " + std::to_string(w.code_bias);            return false;        }        s2_gemv_q8(x80, p.codes, p.scales, y, n_in, n_out, TPR, stream);        return true;    }
// **A LEGACY 4/8-BIT FORM WANTS Q8_0, NOT Q8_K, AND `code_bits` CANNOT TELL YOU WHICH.**  This used to be
// `code_bits == 2 ? Q8_0 : Q8_K`, which is CORRECT ONLY BY LUCK: every legacy tensor in this pack apart
// from `ffn_down_shexp` is Q2_0, whose attributes happen to be S2's.  Q5_0 and Q5_K are both 8-bit with
// bias -16 and differ only in `has_offset`; IQ4_NL and IQ4_XS differ in NOTHING the S-form carries.  The
// kind therefore comes from the manifest's `source_type`, through the index (LEDGER L54/L55).
if (!w.wants_q8k()) {        s_gemv_q8_0_split(x80, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);        return true;    }    s_gemv_q8k_split(xq8k, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);    return true;}}
// namespace
void layer_set_native_bf16(bool enabled) { native_bf16_projections = enabled; }
void layer_set_native_flash_attn_short(bool enabled) { native_flash_attn_short = enabled; }
namespace { bool g_kv_int8 = false, g_kv_q4 = false, g_kv_hybrid = false, g_kv_int8_rot = false; }
void qsa_set_kv_int8(bool enabled) { g_kv_int8 = enabled; }
void qsa_set_kv_int8_rotate(bool enabled) { g_kv_int8_rot = enabled; }
bool qsa_kv_int8() { return g_kv_int8; }
void qsa_set_kv_q4(bool enabled) { g_kv_q4 = enabled; }
bool qsa_kv_q4() { return g_kv_q4; }
void qsa_set_kv_hybrid(bool enabled) { g_kv_hybrid = enabled; }
bool qsa_kv_hybrid() { return g_kv_hybrid; }
uint64_t gdn_buffers_bytes(const ModelGeometry& g) {    const int64_t C = g.ssm_conv_channels;    const int64_t V = g.ssm_value_dim;    const uint64_t parts[] = {        q8k_bytes(g.n_embd),
// x_q8k
(uint64_t) (g.n_embd / 32) * 34,
// x_q8_0
(uint64_t) g.n_embd * 2,
// x_bf16
(uint64_t) C * 4,
// qkv
(uint64_t) C * 4,
// conv_out
(uint64_t) C * 4,
// h
(uint64_t) g.ssm_v_heads * 4,
// alpha
(uint64_t) g.ssm_v_heads * 4,
// beta
(uint64_t) g.ssm_v_heads * 4,
// gate
(uint64_t) g.ssm_v_heads * g.ssm_state_size * 4,
// o
(uint64_t) V * 4,
// z
(uint64_t) V * 4,
// y
q8k_bytes(V),
// y_q8k
(uint64_t) (V / 32) * 34,
// y_q8_0
(uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * 4,
// state
(uint64_t) C * (g.ssm_d_conv - 1) * 4,
// conv_state
};    uint64_t total = 0;    for (uint64_t v : parts) total += (v + 15) & ~(uint64_t) 15;    return total;}
uint64_t gdn_buffers_init(const ModelGeometry& g, void* base, GdnBuffers& b) {    const int64_t C = g.ssm_conv_channels;    const int64_t V = g.ssm_value_dim;    const uint64_t parts[] = {        q8k_bytes(g.n_embd), (uint64_t) (g.n_embd / 32) * 34, (uint64_t) g.n_embd * 2, (uint64_t) C * 4,        (uint64_t) C * 4, (uint64_t) C * 4,        (uint64_t) g.ssm_v_heads * 4, (uint64_t) g.ssm_v_heads * 4, (uint64_t) g.ssm_v_heads * 4,        (uint64_t) g.ssm_v_heads * g.ssm_state_size * 4, (uint64_t) V * 4, (uint64_t) V * 4, q8k_bytes(V),        (uint64_t) (V / 32) * 34,        (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * 4, (uint64_t) C * (g.ssm_d_conv - 1) * 4,    };    uint8_t* p = (uint8_t*) base;    void* ptr[16];    uint64_t total = 0;    for (int i = 0; i < 16; ++i) {        ptr[i] = p;        const uint64_t al = (parts[i] + 15) & ~(uint64_t) 15;        p += al;        total += al;    }    b.x_q8k = (uint8_t*) ptr[0];    b.x_q8_0 = (uint8_t*) ptr[1];    b.x_bf16 = (uint16_t*) ptr[2];    b.qkv = (float*) ptr[3];    b.conv_out = (float*) ptr[4];    b.h = (float*) ptr[5];    b.alpha = (float*) ptr[6];    b.beta = (float*) ptr[7];    b.gate = (float*) ptr[8];    b.o = (float*) ptr[9];    b.z = (float*) ptr[10];    b.y = (float*) ptr[11];    b.y_q8k = (uint8_t*) ptr[12];    b.y_q8_0 = (uint8_t*) ptr[13];    b.state = (float*) ptr[14];    b.conv_state = (float*) ptr[15];    return total;}
void gdn_buffers_zero_state(const GdnBuffers& b, const ModelGeometry& g, void* stream) {    const uint64_t st = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * sizeof(float);    const uint64_t cs = (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * sizeof(float);    cudaMemsetAsync(b.state, 0, st, (cudaStream_t) stream);    cudaMemsetAsync(b.conv_state, 0, cs, (cudaStream_t) stream);}
// Forward-declared because `gdn_layer` and `qsa_layer` are both defined above the timer's own definition, and
// the sub-stage marks live inside them.
static void st_begin(int64_t layer, int slot, void* stream);
static void st_end(int64_t layer, int slot, void* stream);
bool gdn_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const GdnBuffers& b,               const float* mixed, float* out, void* stream, std::string& err) {    const LayerView v(tables, layer);    const int64_t C = g.ssm_conv_channels;
// ---- resolve.  Every one of these was shape-checked by `check_layer` at load time, so a miss here is a
//      NAME problem and not a geometry one, and the message says which name.
const WeightRef* w_qkv = v.get("attn_qkv.weight");    const WeightRef* w_gate = v.get("attn_gate.weight");    const WeightRef* w_out = v.get("ssm_out.weight");    const WeightRef* w_alpha = v.get("ssm_alpha.weight");    const WeightRef* w_beta = v.get("ssm_beta.weight");    const WeightRef* w_conv = v.get("ssm_conv1d.weight");    const WeightRef* w_norm = v.get("ssm_norm.weight");    const WeightRef* w_dt = v.get("ssm_dt.bias");    const WeightRef* w_a = v.get("ssm_a");    const char* missing = !w_qkv ? "attn_qkv.weight" : !w_gate ? "attn_gate.weight"                          : !w_out ? "ssm_out.weight" : !w_alpha ? "ssm_alpha.weight"                          : !w_beta ? "ssm_beta.weight" : !w_conv ? "ssm_conv1d.weight"                          : !w_norm ? "ssm_norm.weight" : !w_dt ? "ssm_dt.bias"                          : !w_a ? "ssm_a" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }
// The conv kernel and the two norms are F32 source types, and the loader copied them verbatim - so their
// device bytes ARE f32 and can be handed straight to the kernels that want `const float*`.
const float* conv_kernel = (const float*) w_conv->data;    const float* ssm_norm = (const float*) w_norm->data;    const float* dt = (const float*) w_dt->data;    const float* ssm_a = (const float*) w_a->data;    strata::kernels::SForm f_qkv, f_gate, f_out;    if (!sform_of(*w_qkv, f_qkv, v.name("attn_qkv.weight"), err)) return false;    if (!sform_of(*w_gate, f_gate, v.name("attn_gate.weight"), err)) return false;    if (!sform_of(*w_out, f_out, v.name("ssm_out.weight"), err)) return false;    Planes p_qkv, p_gate, p_out;    if (!plane_ptrs(*w_qkv, v.name("attn_qkv.weight"), p_qkv, err)) return false;    if (!plane_ptrs(*w_gate, v.name("attn_gate.weight"), p_gate, err)) return false;    if (!plane_ptrs(*w_out, v.name("ssm_out.weight"), p_out, err)) return false;    using namespace strata::kernels;    cudaStream_t st = (cudaStream_t) stream;
// ---- 1. the activation, in EVERY format a weight on this layer might ask for.  BOTH quantized images are
//         produced, because which one is wanted is a property of the TENSOR and the pack mixes them by
//         layer - producing only the "right" one is how the per-role assumption gets baked back in.
st_begin(layer, 8, stream);
    // Plan v0.3 P3: the canonical activation images only when a canonical projection reads them.
    if (!w_qkv->native_data || !w_gate->native_data) {
#if defined(SAGUARO_PRE75_BUILD)
    if (strata::kernels::fuse_decode()) {
        quantize_act_images(mixed, g.n_embd, b.x_q8_0, b.x_q8k, nullptr, stream);   // ONE pass, was two kernels
    } else
#endif
    {
        quantize_q8_K(mixed, b.x_q8k, g.n_embd, stream);
        quantize_q8_0(mixed, b.x_q8_0, g.n_embd, stream);
    }
    }
    st_end(layer, 8, stream);
// ---- 2. qkv = wqkv @ x, with the activation THIS layer's `attn_qkv` asks for
st_begin(layer, 9, stream);
// Plan v0.3 P3: under the native contract, conv + SiLU + both L2 norms are one kernel, and alpha/beta with their
// epilogues another (`fused_gdn.hpp`).
const bool fused_pre = g_fused_gdn && native_gdn_enabled() && native_bf16_projections && g.ssm_d_conv == 4 &&
                       g.ssm_state_size == 128;
// qe5 (idea 6 of the QEngine survey): SAGUARO_GDN_CONV_FUSE=1 moves the LEGACY path's causal conv + SiLU
// into the qkv in-projection's epilogue - one launch where there were three, BITWISE the unfused sequence
// (`gdn_conv_fuse.cu`; `fusions_parity` checks it on a card, `gdn_conv_fuse_test` pins the expressions on a
// CPU).  The fused kernel declines a form or shape outside its contract and returns false, and the sequence
// below runs as before; the native and fused_pre paths keep their kernels.
const bool conv_fused = !fused_pre && !native_gdn_enabled() && !w_qkv->native_data &&
                        strata::kernels::gdn_conv_fuse() &&
                        strata::kernels::gdn_qkv_conv_silu(b.x_q8_0, b.x_q8k, f_qkv, p_qkv.codes, p_qkv.scales,
                                                           p_qkv.offset, b.h, g.n_embd, C, b.conv_state,
                                                           conv_kernel, g.ssm_d_conv, stream);
if (!conv_fused) {
    if (!gemv_quantized(*w_qkv, p_qkv, f_qkv, b.x_q8_0, b.x_q8k, b.qkv, g.n_embd, C,
                        v.name("attn_qkv.weight"), stream, err, mixed)) return false;
}
st_end(layer, 9, stream);
// ---- 3. conv, then SiLU on the WHOLE conv output - before the q|k|v split, which is what
//         `ref/gdn.py` L262 says and what makes the split a reshape rather than a copy.
st_begin(layer, 10, stream);
if (fused_pre) {
    fused_gdn_conv_l2(b.conv_state, b.qkv, conv_kernel, b.h, (int) C, (int) (2 * g.ssm_k_heads), RMS_EPS, stream);
} else if (!conv_fused)
try {
    if (native_gdn_enabled()) native_gdn_conv_silu(b.conv_state, b.qkv, conv_kernel, b.conv_out, b.h, C, g.ssm_d_conv, stream);
    else {
        gdn_conv_step(b.conv_state, b.qkv, conv_kernel, b.conv_out, C, g.ssm_d_conv, stream);
        cudaMemcpyAsync(b.h, b.conv_out, (size_t) C * 4, cudaMemcpyDeviceToDevice, st);
        silu_inplace(b.h, C, stream);
    }
} catch (const std::exception& error) { err = v.name("gdn_conv_silu") + ": " + error.what(); return false; }
st_end(layer, 10, stream);
// ---- 4. q,k = l2_norm; v is NOT normalised.  The three views are contiguous runs of the same buffer:
//         q at [0, 2048), k at [2048, 4096), v at [4096, 10240), each 128-wide heads.    const
st_begin(layer, 11, stream);    int64_t qk = g.ssm_state_size * g.ssm_k_heads;
if (!fused_pre) try {
    if (native_gdn_enabled()) {
        native_gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
        native_gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
    } else {
        gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
        gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
    }
} catch (const std::exception& error) { err = v.name("gdn_l2_norm") + ": " + error.what(); return false; }
// The recurrence needs another 1/sqrt(S) beyond Q/K normalization. The legacy
// recurrence consumes prescaled Q; pinned CUDA applies it after the readout dot.
// Keep the scale at that backend-specific boundary to preserve rounding order.
if (!native_gdn_enabled()) scale_inplace(b.h, qk, 1.0f / std::sqrt((float) g.ssm_state_size), stream);
st_end(layer, 11, stream);
// ---- 5. beta and the gate. The weights are BF16. Native single-token CUDA MMVF
//         consumes F32 activations; the legacy path rounds them to BF16 first.
//
//         THE ROW-SPLIT FORM, and here the case is stronger than the router's: `ssm_v_heads` is **48**, so
//         the plain one-thread-per-row form puts 48 threads on a 48-SM GPU and each walks 2,560 elements
//         alone.  Measured 0.1072 ms each, against 0.0277 for the split - and there are two of them, in all
//         36 GDN layers.
st_begin(layer, 12, stream);
    const bool ab_q8 = w_alpha->hc_q8 != nullptr && w_beta->hc_q8 != nullptr;   // Qwen4: the GGUF's Q8_0 rows (exact)
    if (ab_q8) {
        strata::kernels::gdn_ab_multi_q8(mixed, w_alpha->hc_q8, w_beta->hc_q8, dt, ssm_a, b.gate, b.beta, (int) g.n_embd,
                                         (int) g.ssm_v_heads, 1, stream);
    } else if (fused_pre) {
        fused_gdn_ab(mixed, (const uint16_t*) w_alpha->data, (const uint16_t*) w_beta->data, dt, ssm_a, b.gate, b.beta,
                     (int) g.n_embd, (int) g.ssm_v_heads, stream);
    } else {
    if (!native_bf16_projections) f32_to_bf16_bulk(mixed, b.x_bf16, g.n_embd, stream);
#if defined(SAGUARO_PRE75_BUILD)
    if (strata::kernels::fuse_decode()) {
    project_bf16_pair(mixed, b.x_bf16, (const uint16_t*) w_alpha->data, b.alpha, g.ssm_v_heads,
                      (const uint16_t*) w_beta->data, b.beta, g.ssm_v_heads, g.n_embd, true, stream);
    } else
#endif
    {
    project_bf16(mixed, b.x_bf16, (const uint16_t*) w_alpha->data, b.alpha, g.n_embd, g.ssm_v_heads, true, stream);
    project_bf16(mixed, b.x_bf16, (const uint16_t*) w_beta->data, b.beta, g.n_embd, g.ssm_v_heads, true, stream);
    }
    }
    if (!fused_pre && !ab_q8) try {
        if (native_gdn_enabled()) {
            native_gdn_beta_gate(b.beta, g.ssm_v_heads, stream);
            native_gdn_gate(b.alpha, dt, ssm_a, b.gate, g.ssm_v_heads, stream);
        } else {
            gdn_beta_gate(b.beta, g.ssm_v_heads, stream);
            gdn_gate(b.alpha, dt, ssm_a, b.gate, 1, g.ssm_v_heads, stream);
        }
    } catch (const std::exception& error) { err = v.name("gdn_gate") + ": " + error.what(); return false; }
    st_end(layer, 12, stream); st_begin(layer, 13, stream);
    GdnShapes gs{g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads};
    // Plan v0.3 P3: with the native contract the step and the output norm are one kernel (after the z GEMV).
    const bool fused_gdn = g_fused_gdn && native_gdn_enabled() && g.ssm_state_size == 128;
    if (!fused_gdn) try {
        if (native_gdn_enabled()) native_gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.o, gs, stream);
        else gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.o, gs, stream);
    } catch (const std::exception& error) {
        err = v.name("gdn_step") + ": " + error.what();
        return false;
    }
    st_end(layer, 13, stream); st_begin(layer, 14, stream);
// ---- 6. the recurrence.  q and k are the (16, 128) views; v is the (48, 128) view.  The stage marks for
// it live at the end of the alpha/beta/gate line above, because the gate and the step are one sequence.
// ---- 7. z, then y = rms_norm(o) * ssm_norm * sigmoid(z).  SIGMOID, not SiLU.
// qkv's native quantize of `mixed` is still in the shared q8_1 scratch: nothing native ran in between.
if (!gemv_quantized(*w_gate, p_gate, f_gate, b.x_q8_0, b.x_q8k, b.z, g.n_embd, g.ssm_value_dim, v.name("attn_gate.weight"), stream, err, mixed,
                    w_qkv->native_data != nullptr && w_gate->native_data != nullptr)) return false;
try {
    if (fused_gdn) fused_gdn_step_norm(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.z, ssm_norm, RMS_EPS, b.y,
                                       (int) g.ssm_k_heads, (int) g.ssm_v_heads, stream);
    else if (native_gdn_enabled()) native_gdn_out_norm(b.o, b.z, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
    else gdn_out_norm(b.o, b.z, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
} catch (const std::exception& error) { err = v.name("gdn_out_norm") + ": " + error.what(); return false; }
st_end(layer, 14, stream);
// ---- 8. out = ssm_out @ y, whose activation is whatever THIS layer's `ssm_out` asks for
st_begin(layer, 15, stream);
    if (!w_out->native_data) {
#if defined(SAGUARO_PRE75_BUILD)
    if (strata::kernels::fuse_decode()) {
        quantize_act_images(b.y, g.ssm_value_dim, b.y_q8_0, b.y_q8k, nullptr, stream);   // ONE pass, was two
    } else
#endif
    {
        quantize_q8_K(b.y, b.y_q8k, g.ssm_value_dim, stream);
        quantize_q8_0(b.y, b.y_q8_0, g.ssm_value_dim, stream);
    }
    }    if (!gemv_quantized(*w_out, p_out, f_out, b.y_q8_0, b.y_q8k, out, g.ssm_value_dim, g.n_embd,                        v.name("ssm_out.weight"), stream, err, b.y)) return false;    st_end(layer, 15, stream);    return true;}
// ================================ the MoE block ================================
uint64_t moe_buffers_bytes(const ModelGeometry& g, int64_t k) {    const uint64_t parts[] = {        (uint64_t) g.n_embd * 2,
// x_bf16
(uint64_t) g.n_embd * 2,
// x_f16
(uint64_t) g.n_expert * 4,
// logits
(uint64_t) k * 4,
// ids (int32)
(uint64_t) k * 4,
// weights
(uint64_t) g.n_embd * 4,
// shared
strata::kernels::shared_expert_scratch_bytes(g.n_ff),
// the shared expert's own scratch
(uint64_t) (g.n_embd / 32) * 34,
// x_q8_0
q8k_bytes(g.n_embd),
// x_q8k
};    uint64_t total = 0;    for (uint64_t v : parts) total += (v + 15) & ~(uint64_t) 15;    return total;}
uint64_t moe_buffers_init(const ModelGeometry& g, int64_t k, void* base, MoEBuffers& b) {    const uint64_t parts[] = {        (uint64_t) g.n_embd * 2, (uint64_t) g.n_embd * 2, (uint64_t) g.n_expert * 4,        (uint64_t) k * 4, (uint64_t) k * 4, (uint64_t) g.n_embd * 4,        strata::kernels::shared_expert_scratch_bytes(g.n_ff),        (uint64_t) (g.n_embd / 32) * 34, q8k_bytes(g.n_embd),    };    uint8_t* p = (uint8_t*) base;    void* ptr[9];    uint64_t total = 0;    for (int i = 0; i < 9; ++i) {        ptr[i] = p;        const uint64_t al = (parts[i] + 15) & ~(uint64_t) 15;        p += al;        total += al;    }    b.x_bf16 = (uint16_t*) ptr[0];    b.x_f16 = (uint16_t*) ptr[1];    b.logits = (float*) ptr[2];    b.ids = (int*) ptr[3];    b.weights = (float*) ptr[4];    b.shared = (float*) ptr[5];    b.sh_scratch = (float*) ptr[6];    b.x_q8_0 = (uint8_t*) ptr[7];    b.x_q8k = (uint8_t*) ptr[8];    return total;}
bool moe_route(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,               const float* x, void* stream, std::string& err, const Doorbell* db, const strata::kernels::TurboRoute* tr) {    using namespace strata::kernels;    const LayerView v(tables, layer);    const WeightRef* w_router = v.get("ffn_gate_inp.weight");    if (w_router == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }    if (k < 1 || k > 64) { err = "moe_route: k must be 1..64"; return false; }
// ---- the router's activation.  The router's weight is BF16 and that is the one `ref/moe.py` singles out.
if (!native_bf16_projections) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
// ---- logits = ffn_gate_inp @ bf16(x).  The weight is BF16, so this is `bf16_gemv` and not `s_gemv` -
//      and using the fp16 activation here instead is the 8.100e-03 error that flips a selection.
//
//      **THE ROW-SPLIT VARIANT, BECAUSE THE PLAIN ONE'S PARALLELISM IS THE OUTPUT WIDTH.**  `bf16_gemv` is
//      one thread per output row: for the router that is 512 threads over 48 SMs, each walking 2,560
//      elements sequentially, and it measured **0.2711 ms for a 2.6 MB weight** - about 65x its
//      memory-bound floor and the largest single item left inside the MoE after the top-10 was fixed.
//      `bf16_gemv_split` exists for precisely this case; its own header says so.  Measured here:
//      LEDGER L41 -> L42.
project_bf16(x, b.x_bf16, (const uint16_t*) w_router->data, b.logits, g.n_embd, g.n_expert, true, stream);
// ---- routing: softmax over ALL experts, stable descending argsort with ties by index, gather, renormalise
// the native fused router is the compiled shape's (512x10, or 256x8 for Qwen4); anything else takes the generic top-k kernel
if (native_router_enabled() && native_router_geo_fits(g.n_expert, k)) {
    try { native_router_geo(b.logits, b.ids, b.weights, stream, tr); }
    catch (const std::exception& error) { err = v.name("router") + ": " + error.what(); return false; }
} else {
    router_top10(b.logits, 1, (int) g.n_expert, (int) k, b.ids, b.weights, stream);
    if (tr != nullptr && (tr->drop != nullptr || tr->skip != nullptr)) {
        try { turbo_drop_apply(b.ids, b.weights, 1, (int) k, *tr, stream); }
        catch (const std::exception& error) { err = v.name("router") + ": " + error.what(); return false; }
    }
}
// ---- THE DOORBELL, AND IT IS THE WHOLE POINT OF THE PROTOCOL.  The routed experts' INPUT (`x`) and the
//      miss list (`ids`, `weights`) are published to the host HERE, before anything that depends on them,
//      so a CPU pool can start on them while the GPU keeps working.  Both the copy and the ring are
//      captured into `G[l]` like anything else - a kernel writing mapped pinned memory, which round 209
//      measured the host seeing 0.050 ms into a 39.8 ms graph.
if (db != nullptr && g_publish_kernel) {
    strata::kernels::doorbell_publish(x, b.ids, b.weights, g.n_embd, k, db->d_x_f, db->d_ids, db->d_weights, db->d_seq,
                                      stream);
} else if (db != nullptr) {        if (cudaMemcpyAsync(db->d_x_f, x, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice,                            (cudaStream_t) stream) != cudaSuccess ||            cudaMemcpyAsync(db->d_ids, b.ids, (size_t) k * 4, cudaMemcpyDeviceToDevice,                            (cudaStream_t) stream) != cudaSuccess ||            cudaMemcpyAsync(db->d_weights, b.weights, (size_t) k * 4, cudaMemcpyDeviceToDevice,                            (cudaStream_t) stream) != cudaSuccess) {            err = "moe_route: the doorbell handoff copy failed";            return false;        }
// THE RING IS LAST, so a host that sees it knows every byte above is in place.  Ordering within a
// stream is what makes that true; it is not a timing assumption.
// THE RING LIVES IN A .cu: this file is compiled by the HOST compiler, where `__global__` and `<<<>>>` do
// not exist.  The sequence value is read from the HOST copy and incremented, which is what makes the
// write idempotent across replays of the same graph - a captured literal would ring the same number
// forever and the host would never see a change.
strata::kernels::doorbell_ring(db->d_seq, stream);    }    return true;}
// The verify window's routing: n tokens' logits in one BF16 projection and their top-k in one launch, each token
// bitwise what `moe_route` gives it (the projection is the same kernel per column, the top-k kernel is per token).
// Anything else (a native router, the canonical BF16 GEMVs, a doorbell) takes the per-token `moe_route`.
bool moe_route_window(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                      const float* x, float* logits, int32_t* ids, float* weights, int n, void* stream, std::string& err) {
    using namespace strata::kernels;
    // The batched path's gate (route_window.hpp, the CPU test's predicate): a native-shaped model, the native
    // BF16 projections off or SAGUARO_ROUTE_PER_TOKEN set, or one row's window take the per-token calls below.
    const bool batched = route_window_batched(native_bf16_projections,
                                              native_router_enabled() && native_router_geo_fits(g.n_expert, k),
                                              std::getenv("SAGUARO_ROUTE_PER_TOKEN") != nullptr, n);
    if (!batched) {
        for (int t = 0; t < n; ++t) {
            MoEBuffers mb = b;
            mb.logits = logits + t * g.n_expert; mb.ids = ids + t * k; mb.weights = weights + t * k;
            if (!moe_route(tables, g, layer, k, mb, x + t * g.n_embd, stream, err, nullptr)) return false;
        }
        return true;
    }
    const LayerView v(tables, layer);
    const WeightRef* w_router = v.get("ffn_gate_inp.weight");
    if (w_router == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }
    if (std::getenv("SAGUARO_ROUTE_PROJ_PER_TOKEN"))
        for (int t = 0; t < n; ++t)
            bf16_gemv_fp32_mmvf(x + t * g.n_embd, (const uint16_t*) w_router->data, logits + t * g.n_expert, g.n_embd,
                                g.n_expert, stream);
    else
        bf16_gemv_fp32_mmvf_cols(x, (const uint16_t*) w_router->data, logits, g.n_embd, g.n_expert, n, stream);
    router_top10(logits, n, (int) g.n_expert, (int) k, ids, weights, stream);
    return true;
}
bool moe_shared(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const MoEBuffers& b,                const float* x, void* stream, std::string& err) {    using namespace strata::kernels;    const LayerView v(tables, layer);    const WeightRef* w_ginp = v.get("ffn_gate_inp_shexp.weight");    const WeightRef* w_sgate = v.get("ffn_gate_shexp.weight");    const WeightRef* w_sup = v.get("ffn_up_shexp.weight");    const WeightRef* w_sdown = v.get("ffn_down_shexp.weight");    const char* missing = !w_ginp ? "ffn_gate_inp_shexp.weight" : !w_sgate ? "ffn_gate_shexp.weight"                          : !w_sup ? "ffn_up_shexp.weight" : !w_sdown ? "ffn_down_shexp.weight" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }
// ---- the shared expert.  Its three weights are quantized, so they need their planes.
SForm f_gate, f_up, f_down;    if (!sform_of(*w_sgate, f_gate, v.name("ffn_gate_shexp.weight"), err)) return false;    if (!sform_of(*w_sup, f_up, v.name("ffn_up_shexp.weight"), err)) return false;    if (!sform_of(*w_sdown, f_down, v.name("ffn_down_shexp.weight"), err)) return false;    Planes p_gate, p_up, p_down;    if (!plane_ptrs(*w_sgate, v.name("ffn_gate_shexp.weight"), p_gate, err)) return false;    if (!plane_ptrs(*w_sup, v.name("ffn_up_shexp.weight"), p_up, err)) return false;    if (!plane_ptrs(*w_sdown, v.name("ffn_down_shexp.weight"), p_down, err)) return false;
// `ffn_gate_inp_shexp` is a 1-D BF16 vector, so THE ARENA HOLDS 2 BYTES PER ELEMENT, not 4 - the loader
// re-rounded it to the engine form like any other BF16 tensor.  Reading it as f32 is 5120 bytes past the
// end of a 5120-byte tensor inside a 4.5 GiB arena, where nothing faults.  Refuse here rather than trust
// the layout check to have run: this function is reachable without it.
if (w_ginp->kind != WeightKind::Bf16InF32) {        err = v.name("ffn_gate_inp_shexp.weight") + " is engine form " +              std::to_string((int) w_ginp->kind) + " (" + std::to_string(w_ginp->bytes) +              " B); the scalar gate reads it as bf16, so it must be form 1 (" +              std::to_string((uint64_t) g.n_embd * 2) + " B)";        return false;    }
// THE SHARED EXPERT'S WEIGHTS ARE NOT ONE FAMILY: `ffn_gate_shexp` is Q2_0 on 21 layers and a K-quant on
// the rest, `ffn_up_shexp` Q2_0 on 13, and `ffn_down_shexp` is LEGACY in every layer (IQ4_NL/Q4_0/Q5_0/
// Q8_0/Q2_0, `n_in` 640 so Q8_K is impossible).  So BOTH quantized images of the activation are produced
// and each projection takes the one its own form asks for.
// ONE pass over `x` produces the bf16 image and both quantized images (was three kernels): which quantized
// one is wanted is a property of the TENSOR and the pack mixes them by layer, so both are produced.
    if (!w_sgate->native_data || !w_sup->native_data) {
#if defined(SAGUARO_PRE75_BUILD)
    if (strata::kernels::fuse_decode()) {
        quantize_act_images(x, g.n_embd, b.x_q8_0, b.x_q8k, b.x_bf16, stream);   // ONE pass, was three kernels
    } else
#endif
    {
        f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
        quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
        quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
    }
    } else {
        f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    }
    NativeSharedWeights native;
    native.gate_type = w_sgate->native_type; native.gate_data = w_sgate->native_data;
    native.up_type = w_sup->native_type; native.up_data = w_sup->native_data;
    native.down_type = w_sdown->native_type; native.down_data = w_sdown->native_data;
    // The NativeDense owner publishes one shared workspace for this ordered session stream.
    native.q8_1 = w_sgate->native_q8_1 ? w_sgate->native_q8_1 :
                  w_sup->native_q8_1 ? w_sup->native_q8_1 : w_sdown->native_q8_1;
    try {
        shared_expert(b.x_q8_0, b.x_q8k, b.x_bf16, f_gate, p_gate.codes, p_gate.scales, p_gate.offset,
                      f_up, p_up.codes, p_up.scales, p_up.offset, f_down, p_down.codes, p_down.scales,
                      p_down.offset, (const uint16_t*) w_ginp->data, b.sh_scratch, b.shared,
                      g.n_embd, g.n_ff, /*tpr=*/32, stream, x, &native);
    } catch (const std::exception& error) {
        err = v.name("shared_expert") + ": " + error.what();
        return false;
    }
    return true;
}
bool moe_combine_parts(const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts,
                       float* out, void* stream, std::string& err) {
    using namespace strata::kernels;
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    // ---- the combination: sum of w[i] * parts[i], plus the shared output ADDED PLAIN.
//
// **`parts` IS COMBINED WITH `b.weights`, WHICH `moe_route` WROTE FOR *THIS* LAYER.**  That is the whole
// reason this is a separate function: a caller that passes the previous layer's expert vectors gets
// `sum_j w_l[j] * expert_{ids_{l-1},j}(x_{l-1})`, which is finite, fluent and not the model.
try {
    if (native_moe_combine_enabled()) native_moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
    else moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
} catch (const std::exception& error) {
    err = "blk." + std::to_string(layer) + ".moe_combine" + ": " + error.what();
    return false;
}
return true;}
bool moe_finish(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                const float* x, const float* parts, float* out, void* stream, std::string& err) {
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    if (!moe_shared(tables, g, layer, b, x, stream, err)) return false;
    return moe_combine_parts(g, layer, k, b, parts, out, stream, err);
}
bool layer_verify_compatible(std::string& why) {
    // Plan v0.3 P6: the verify window reproduces exactly this configuration's per-token arithmetic.
    if (!native_bf16_projections) why = "the native BF16 projections are off";
    else if (!g_fused_gr) why = "the fused hyper-connection read is off";
    else if (!g_fused_gdn || !strata::kernels::native_gdn_enabled()) why = "the fused native GDN kernels are off";
    else if (!g_fast_attn || native_flash_attn_short) why = "the split-K decode attention is off";
    else if (!g_fast_select) why = "the block top-k selection is off";
    else if (!strata::kernels::native_qsa_indexer_enabled()) why = "the native QSA indexer is off";
    else return true;
    return false;
}
void layer_set_publish_kernel(bool enabled) { g_publish_kernel = enabled; }
void layer_set_fused_gdn(bool enabled) { g_fused_gdn = enabled; }
void layer_set_fast_select(bool enabled) { g_fast_select = enabled; }
void layer_set_fast_attn(bool enabled) { g_fast_attn = enabled; }
void layer_set_fused_gr(bool enabled) { g_fused_gr = enabled; }
bool layer_fused_gr() { return g_fused_gr; }
void layer_set_shared_early(bool enabled) { g_shared_early = enabled; }
bool layer_shared_early() { return g_shared_early; }
bool moe_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,               const float* x, const float* parts, float* out, void* stream, std::string& err,               const Doorbell* db) {
// The two halves in sequence.  `moe_route` publishes `ids`/`weights` for THIS layer and `moe_finish`
// combines `parts` with them, so a caller of this wrapper must have `parts` ready BEFORE the call - which
// is what `session_token` (the uncaptured path) does and what the captured loop CANNOT, which is why the
// loop uses the halves separately.
if (!moe_route(tables, g, layer, k, b, x, stream, err, db)) return false;    return moe_finish(tables, g, layer, k, b, x, parts, out, stream, err);}
// ================================ the QSA mixer ================================
namespace {using strata::kernels::QsaIndexerBuffers;using strata::kernels::QsaShapes;
// `qsa_shapes(g)` (layout.hpp): the geometry the QSA kernels want, every field from the model's geometry
uint64_t align_up16(uint64_t n) { return (n + 15) & ~15ull; }
/// One cursor over an arena, so every region is 16-byte aligned without a list of hand-added offsets.
struct Cursor {    uint8_t* p;    uint64_t used = 0;    template <typename T>    T* take(uint64_t count) {        T* r = (T*) (p + used);        used = align_up16(used + count * sizeof(T));        return r;    }    uint8_t* take_bytes(uint64_t n) {        uint8_t* r = p + used;        used = align_up16(used + n);        return r;    }};
// `TPR` and `gemv_quantized` live in the FIRST anonymous namespace, above, because `gdn_layer` needs the
// dispatch too and the two must not be able to drift.
}
// namespace
namespace {
// KV streaming (docs/kv-streaming-design.md): 0 keeps every cell in VRAM.
int64_t g_kv_resident = 0;
std::atomic<uint64_t> g_kv_host_bytes{0};   // pinned now
std::atomic<uint64_t> g_kv_host_reserved{0};   // ... and the addresses the host copies have

// The KV host copy: pinned and device-mapped. cudaHostAlloc is the default, but under WSL2 the driver caps what
// cudaHostAlloc(Mapped) may pin at about 1 GiB in all, while cudaHostRegister of ordinary memory is not capped there:
// the expert arena registers tens of GiB the same way (pinned.cu). So under WSL2, detected as generate.cpp's
// under_wddm() does (/dev/dxg, the device its GPU goes through to the Windows driver), the copy is anonymous memory
// registered Portable|Mapped before any page is touched, which also leaves WSL's small cudaHostAlloc budget to the
// staging buffers. Elsewhere cudaHostAlloc stays first. Either way the other method is the fallback when the first
// is refused. SAGUARO_KV_HOST_REGISTER=1/0 forces registering first or cudaHostAlloc first. Like the cudaHostAlloc
// copy it lives as long as the process.
uint8_t* kv_host_alloc(uint64_t bytes) {
    auto host_alloc = [](uint64_t n) -> uint8_t* {
        uint8_t* h = nullptr;
        if (strata::core::host_alloc_guarded((void**) &h, n, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) return h;
        (void) cudaGetLastError();
        return nullptr;
    };
#ifdef _WIN32
    return host_alloc(bytes);
#else
    static const bool register_first = [] {
        const char* e = std::getenv("SAGUARO_KV_HOST_REGISTER");
        if (e != nullptr && (e[0] == '0' || e[0] == '1')) return e[0] == '1';
        return std::filesystem::exists("/dev/dxg");
    }();
    auto register_anon = [](uint64_t n) -> uint8_t* {
        void* m = mmap(nullptr, (size_t) n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return nullptr;
        if (const int node = strata::core::numa_place_current_node(); node >= 0)   // SAGUARO_NUMA_PLACE: the stage's node
            (void) strata::platform::numa_bind(m, n, node, strata::platform::numa_place_mode() == 2);
        if (strata::mem_route::routed_cudaHostRegister(m, (size_t) n, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            munmap(m, (size_t) n);
            return nullptr;
        }
        static bool said = false;
        if (!said) {
            std::fprintf(stderr, "saguaro: KV streaming: the host copy is pinned with cudaHostRegister\n");
            said = true;
        }
        return (uint8_t*) m;
    };
    // rocm-pressure-swap (ARCH 5.6): on ROCm hipHostMalloc pages count against TTM's global limit, and past
    // it the kernel swaps other programs' buffers out. A copy the TTM gate does not admit is registered
    // instead (not TTM-counted); the gate admits everything off ROCm and before its first reading.
    if (register_first || !strata::mem_route::ttm_gate_admit(bytes)) {
        if (uint8_t* m = register_anon(bytes)) return m;
        return host_alloc(bytes);
    }
    if (uint8_t* h = host_alloc(bytes)) return h;
    return register_anon(bytes);
#endif
}

// ---- SAGUARO_KV_HOST_ELASTIC (default on with elastic slots and --serve; =0: off): a streamed state's host copy is one
// address range for the whole context (MAP_NORESERVE: no RAM until pinned), backed and pinned as the conversation's
// cells grow (qsa_host_grow, from session_slot_fit / session_host_fit) and given back when it is trimmed (P124e: the
// memory follows USE, not --max-context - a 1M setting costs the start step, about 32768 cells, like 262144 does).
// Two backing modes, chosen once at the first state (host_elastic_on):
//  - pieces: each array pinned in steps of SAGUARO_KV_HOST_STEP cells, one kHostPiece-byte registration per piece.
//    The kernels keep the one pointer per array, so this needs a registered page's device address to BE its host
//    address: the attribute (cudaDevAttrCanUseHostPointerForRegisteredMem) says so on NVIDIA, and when it does not
//    (HIP reports it unsupported although ROCm's flat VA keeps the address) one real piece decides it empirically.
//  - prefix (P124e): a card whose registered pages the kernels must reach through cudaHostGetDevicePointer cannot
//    share one pointer across separate registrations - so each array is ONE registered prefix and every grow/trim
//    re-registers it whole and rewrites the state's host pointers (the chunked pinned allocations step 3 asks for:
//    the arrays are the chunks, no copy is ever mid-prefix).  Growth works in this mode too.
// (the VRAM-follow state is not host memory: on every OS)
bool g_vram_main = false;   // qsa_set_vram_elastic_main: their VRAM pools and pooled keys in slot pools too
// P124e (round 4, manager card test): qsa_set_vram_elastic - the VRAM half of the host-elastic rule (see the header).
// Scoped exactly like g_host_main / g_host_slot: on around the conversation holders' states at load, off again after,
// so a state built anywhere else (the CLI path, every pinned-whole fallback) is carved as today, byte for byte.
bool g_vram_follow = false;
std::atomic<bool> g_dev_failed{false};    // P124e: the last qsa_follow_grow ran out of VRAM (qsa_dev_pin_failed)
std::atomic<bool> g_follow_live{true};    // P124e: off once the load decided to back the context state whole
// SAGUARO_KV_RESIDENT_ELASTIC (docs/design/kv-vram-elastic.md): the streamed state's resident K/V window
// grows into free VRAM and gives it back, behind the giveway band.  Default off; off (or a card that
// cannot do VMM, or --kv-resident 0) the window is the load-time constant exactly as today, byte for byte.
// Scoped like g_vram_follow: on around the conversation holders' states at load, so a state built anywhere
// else (the CLI single-shot path, every fallback) is carved as today.
bool g_kv_win_elastic = false;
int64_t g_kv_win_step = 8192;   // SAGUARO_KV_RESIDENT_ELASTIC_STEP: the logical step in cells (the kvg.step precedent)
int64_t g_kv_win_cap = 0;       // SAGUARO_KV_RESIDENT_ELASTIC_MAX: a ceiling in cells (0: none past --max-context)
struct HostPool {
    uint8_t* base = nullptr;
    uint64_t total = 0;
    std::vector<uint64_t> off, per;   // each array's offset in the range, its bytes per page
    std::vector<int64_t> pinned;      // pieces mode: each array's pinned pieces (a prefix, kHostPiece bytes each)
    int64_t pages = 0, unit = 0;      // logical pages; pages per growth step
    int64_t page_size = 4;            // cells per page
    int dev = -1;
    // P124e prefix mode: every array registered as ONE prefix [off, off + backed*per), its device base in d
    bool prefix = false;
    int64_t backed = 0;               // pages every array's prefix covers
    std::vector<uint8_t*> d;          // each array's device base (null: nothing registered)
    QsaState* owner = nullptr;        // the state whose `host` follows the prefixes (rewrite on every remap)
    bool fmt_hybrid = false, fmt_q4 = false, fmt_int8 = false;   // kv_per_slot's order for the owner
    // P125z2 Part 1: the pool's gate - enqueues that may touch these bytes cross it for the enqueue only; the
    // give-backs (grow/trim/reregister) hold it exclusive across the device sync and the (un)registrations.
    // Its `backed` is the Part-2 bound (cells), its `epoch` what a captured graph compares before replay.
    strata::core::HostGate gate;
};
// pinned in pieces of kHostPiece bytes at kHostPiece-aligned addresses: the bulk copies split at the same boundaries
// (kernels::memcpy_async_split), so no copy spans two registrations (one cudaMemcpyAsync across two is refused)
constexpr uint64_t kHostPiece = strata::kernels::kSplitCopyBytes;
std::mutex g_host_mu;
std::vector<std::unique_ptr<HostPool>> g_host_pools;
bool g_host_main = false;   // qsa_set_host_elastic_main: the solo sessions' streamed states too
bool g_host_slot = false;   // qsa_set_host_elastic_slots: the --serve --batch slot states' host copies too
                            // (P124e manager card test: the slots and their drafters must pin the small start at
                            // load and grow with their conversations, whatever the VRAM ring does)
bool g_host_prefix = false;   // host_elastic_on's decision: prefix mode instead of pieces (see above)
bool g_host_prefix_forced = false;   // SAGUARO_KV_HOST_PREFIX=1 (#31): prefix mode on any card, every remap a moved alias
std::atomic<uint64_t> g_host_short{0};
std::atomic<bool> g_host_failed{false};   // qsa_host_pin_failed: the last qsa_host_grow ran out of RAM
// Does registering one step's piece answer cudaHostGetDevicePointer with the piece's own address?  That is what the
// kernels' one-pointer-per-array arithmetic needs; the attribute is a promise, this is the proof (HIP: unsupported
// attribute, flat VA nonetheless, P124e on mortar's RX 9070 XT).
bool probe_registered_page_address() {
    void* m = strata::platform::reserve_range(2 * kHostPiece);
    if (m == nullptr) { (void) cudaGetLastError(); return false; }
    uint8_t* a = (uint8_t*) (((uintptr_t) m + kHostPiece - 1) / kHostPiece * kHostPiece);
    bool ok = false;
    if (strata::platform::commit_range(a, kHostPiece) &&
        strata::mem_route::routed_cudaHostRegister(a, (size_t) kHostPiece, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
        void* d = nullptr;
        ok = cudaHostGetDevicePointer(&d, a, 0) == cudaSuccess && d == (void*) a;
        (void) cudaHostUnregister(a);
    }
    (void) cudaGetLastError();
    strata::platform::release_range(m, 2 * kHostPiece);
    return ok;
}
bool host_elastic_on() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_KV_HOST_ELASTIC");
        if (v != nullptr && v[0] == '0') return false;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { (void) cudaGetLastError(); return false; }
        // #31 repro switch: the prefix mode a card that cannot use a registered page's host address takes (the Windows
        // P40), on a card that can; its re-registrations come back at the same address here, so each one is counted as
        // a moved alias (the epoch bumps and every graph that baked a base must re-capture, as on that card).  It
        // cannot reproduce the P40's fault (the old address stays valid here): the re-capture's log lines show the fix
        if (const char* f = std::getenv("SAGUARO_KV_HOST_PREFIX"); f != nullptr && f[0] == '1') {
            std::fprintf(stderr, "saguaro: KV streaming: SAGUARO_KV_HOST_PREFIX=1: the host copies grow as one registered "
                                 "prefix per array (P124e), every re-registration counted as a moved alias\n");
            g_host_prefix = g_host_prefix_forced = true;
            return true;
        }
        bool same = true;
        for (int d = 0; d < n && same; ++d) {
            int attr = 0;
            if (cudaDeviceGetAttribute(&attr, cudaDevAttrCanUseHostPointerForRegisteredMem, d) != cudaSuccess || !attr) {
                (void) cudaGetLastError();
                same = false;
            }
        }
        // the attribute is a promise, the probe the proof - and on EVERY device (P124e nit): pieces mode would
        // fail every grow on a second card that answers the probe differently, where prefix mode still works.
        // The probe runs whatever the attribute says (P124e review finding 1): a card that LACKS the attribute
        // but answers the probe with its own address (HIP's flat VA) earns pieces mode; seeding `proved` from
        // `same` could only ever DEMOTE attribute-true cards and left mortar in prefix mode behind the report's
        // pieces-mode claim.  The stderr lines below still say which class refused.
        bool proved = true;
        for (int d = 0; d < n && proved; ++d) {
            const strata::core::OnDevice on_dev(d);
            if (!probe_registered_page_address()) proved = false;
        }
        if (proved) return true;   // pieces: the light mode
        if (same)
            std::fprintf(stderr, "saguaro: KV streaming: a card answers the host-address attribute but registering a "
                                 "piece did not come back with its own address: the host copies grow as one "
                                 "registered prefix per array (P124e)\n");
        else
            std::fprintf(stderr, "saguaro: KV streaming: a card cannot use a registered page's host address: the host "
                                 "copies grow as one registered prefix per array (P124e)\n");
        g_host_prefix = true;
        return true;   // prefix mode: chunked pinned allocations, remapped as the conversation grows
    }();
    return on;
}
bool host_prefix_mode() { (void) host_elastic_on(); return g_host_prefix; }
int host_pool_dev(const QsaState& st) {
    std::lock_guard<std::mutex> lk(g_host_mu);
    return g_host_pools[(size_t) st.host_elastic]->dev;
}
// P124e (round 4): the VRAM half of the rule.  It needs everything the host half needs (the same growth driver, the
// same give-way-on-RAM pressure) PLUS a card that does virtual memory: where VMM is missing (an old driver, Metal,
// Windows) nothing follows and every state is carved whole as today - which is also what SAGUARO_KV_HOST_ELASTIC=0
// means for both halves.  qsa_set_vram_elastic / qsa_vram_follow_wanted are defined with the pools below.
// SAGUARO_KV_HOST_MIB=N: the K/V host copies pin at most N MiB in all (0: what the OS gives); past it a step fails as
// when the RAM is out
uint64_t host_cap() {
    static const uint64_t cap = [] {
        const char* v = std::getenv("SAGUARO_KV_HOST_MIB");
        const long long n = v != nullptr ? std::atoll(v) : 0;
        return n > 0 ? (uint64_t) n << 20 : (uint64_t) 0;
    }();
    return cap;
}
// p3-host-arena item 2 (SAGUARO_KV_HOST_ARENA, opt-in): the elastic host copies take their pages from the
// process HostArena - the pool's array runs are adopted at make, the arena puts their DMA registration
// AHEAD of need (the ensure at slot_admit_fit's tail, off the step), and the growth path skips the
// registration when the arena already holds it, so cudaHostRegister never runs on the step path (PERF-9,
// ARCH 2.4).  Off (default): today's per-grow registration, byte for byte - the manager's CB1 G3 rows
// A/B the flag; p3-mem-thread-pregrow moves the ensure to the mem thread.  p3-memory-modes (MEM-11):
// dedicated mode rides the arena too - host_arena_set_dedicated's flag (below) makes the arena on:
// ARCH 5.6's "in dedicated mode it is all at load".
bool g_arena_dedicated = false;    // (p3-memory-modes: the settings read sets it before the arena's first use)
uint64_t g_arena_ttm_limit = 0;    // (p3-memory-modes: the ROCm TTM pages_limit, CTX-3a)
saguaro::mem::HostArena* g_arena_ptr = nullptr;   // (the arena, made at first use - leaked on purpose, like the Ledger)
// (host_arena_on moved out of the anonymous namespace below - p3-pregrow-wiring: generate.cpp's serve setup
// gates its pregrow wiring on the same switch, and the declaration now lives in saguaro_qfn/core/layer.hpp.)
// p3-host-arena item 2: does the arena already hold the registration for EVERY array's prefix at `pages`
// pages?  True means the growth path takes the pages without registering (the off-step ensure put them
// ahead - PERF-9).  Prefix mode only: pieces mode registers piece by piece and checks is_backed per piece.
bool arena_backed_all(const HostPool& p, int64_t pages) {
    if (!host_arena_on()) return false;
    for (size_t i = 0; i < p.per.size(); ++i)
        if (!host_arena().is_backed(p.base + p.off[i], kv_host_prefix_bytes(pages, p.per[i], 4096)))
            return false;
    return true;
}
// p3-host-arena item 2: the pool's re-register cycle's outcome back into the arena's bookkeeping - the
// range's registered prefix is what the cycle left standing (p.backed's prefix; note_registered is max,
// and the cycle's entry already forgot what it was about to unregister, so a failed cycle leaves 0).
void host_arena_sync(const HostPool& p) {
    if (!host_arena_on()) return;
    for (size_t i = 0; i < p.per.size(); ++i)
        host_arena().note_registered(p.base + p.off[i],
                                     p.backed > 0 ? kv_host_prefix_bytes(p.backed, p.per[i], 4096) : 0);
}
// The step, and the arithmetic of pieces/prefixes for `pages` pages, live in kv_host_growth.hpp (P124e: unit-tested).
int64_t host_step_pages(int64_t page_size) {
    static const int64_t cells = [] {
        const char* v = std::getenv("SAGUARO_KV_HOST_STEP");
        const long long n = v != nullptr ? std::atoll(v) : 0;
        // P124e: the start and the step are one VRAM resident's worth (32768 cells): at load a conversation holds about
        // that many positions and nothing more, whatever --max-context says.
        return n > 0 ? (int64_t) n : (int64_t) 32768;
    }();
    return std::max<int64_t>(1, (cells + page_size - 1) / page_size);
}
// hang-2111 follow-up 2: the bounded pin/release step.  SAGUARO_KV_HOST_PIN_STEP_MIB caps how much RAM ONE
// qsa_host_grow / qsa_host_trim call pins or gives back (default 256 MiB; 0: unbounded, the pre-fix one-long-
// call).  The cap is in the pool's logical pages - the step's bytes over the arrays' bytes-per-page summed -
// so it means the same RAM whatever the layout.  A capped grow/trim still makes a whole growth step's
// progress (kv_host_bounded_grow_pages / kv_host_bounded_trim_pages); the remainder is the next call's, and
// the scheduler's own refit (the read's per-chunk fit, the slot fit's coverage check) drives it - no new thread.
int64_t host_pin_step_pages(const HostPool& p) {
    static const int64_t mib = [] {
        const char* v = std::getenv("SAGUARO_KV_HOST_PIN_STEP_MIB");
        if (v == nullptr) return (int64_t) 256;
        const long long n = std::atoll(v);
        return n >= 0 ? (int64_t) n : (int64_t) 256;
    }();
    if (mib <= 0) return 0;   // unbounded: the pre-fix path
    uint64_t per_page = 0;
    for (const uint64_t b : p.per) per_page += b;
    if (per_page == 0) return 0;
    return std::max<int64_t>(1, (int64_t) (((uint64_t) mib << 20) / per_page));
}
// A state's host copy as addresses only; `arr` gets the arrays' bases (null in prefix mode until the first grow).
// -1: not made (the caller pins it whole).
int32_t host_pool_make(const std::vector<uint64_t>& per, int64_t pages, int64_t page_size, uint8_t** arr,
                       QsaState& st) {
    auto pool = std::make_unique<HostPool>();
    pool->pages = pages;
    pool->page_size = page_size;
    pool->unit = host_step_pages(page_size);
    pool->prefix = host_prefix_mode();
    pool->owner = &st;
    pool->fmt_hybrid = st.kv_hybrid;
    pool->fmt_q4 = st.kv_q4;
    pool->fmt_int8 = st.kv_int8;
    for (const uint64_t b : per) {
        pool->off.push_back(pool->total);
        pool->per.push_back(b);
        pool->pinned.push_back(0);
        pool->d.push_back(nullptr);
        pool->total += ((uint64_t) pages * b + kHostPiece - 1) / kHostPiece * kHostPiece;
    }
    // (an extra piece to align the base: mmap gives page alignment only, VirtualAlloc 64 KiB)
    void* m = strata::platform::reserve_range(pool->total + kHostPiece);
    if (m == nullptr) return -1;
    pool->base = (uint8_t*) (((uintptr_t) m + kHostPiece - 1) / kHostPiece * kHostPiece);
    const int bind_node = strata::core::numa_place_current_node();   // SAGUARO_NUMA_PLACE: the stage's node
    if (bind_node >= 0)
        (void) strata::platform::numa_bind(pool->base, (size_t) pool->total, bind_node, strata::platform::numa_place_mode() == 2);
    // p3-host-arena item 2 (SAGUARO_KV_HOST_ARENA): the pool's array runs are ADOPTED by the process
    // HostArena - the arena puts their DMA registration ahead of need (the ensure at slot_admit_fit's
    // tail, off the step), so the growth path's is_backed check finds the pages already pinned and
    // cudaHostRegister never runs on the step (PERF-9).  The pool keeps its own VA (grow-in-place,
    // stable pointers): the arena adopts the REGISTRATION, not the memory (host_arena.hpp's adopted
    // ranges).  Off (default): no adoption, today's per-grow registration, byte for byte.
    if (host_arena_on())
        for (size_t i = 0; i < per.size(); ++i)
            host_arena().adopt_range(bind_node, pool->base + pool->off[i],
                                     ((uint64_t) pages * per[i] + kHostPiece - 1) / kHostPiece * kHostPiece);
    (void) cudaGetDevice(&pool->dev);
    if (!pool->prefix)
        for (size_t i = 0; i < per.size(); ++i) arr[i] = pool->base + pool->off[i];
    // (prefix mode: nothing is registered yet - the first qsa_host_grow backs and pins the start step, and the
    // state's `host` pointers arrive with it; the arrays' addresses stay the owner's business)
    g_kv_host_reserved += (uint64_t) pages * std::accumulate(per.begin(), per.end(), (uint64_t) 0);
    // (SAGUARO_DEBUG_VA: the elastic copy's whole host range - backed pieces/prefixes log their own pin/unpin)
    va_log("reserve", pool->dev, (uint64_t) (uintptr_t) pool->base, pool->total, "kv host copy VA (elastic)");
    std::lock_guard<std::mutex> lk(g_host_mu);
    g_host_pools.push_back(std::move(pool));
    const int32_t idx = (int32_t) g_host_pools.size() - 1;
    HostPool& made = *g_host_pools[(size_t) idx];
    // P125z2 Part 1: the owner's writes cross THIS pool's gate, and a launch that writes rows checks its backed
    // bound (0 now: the first qsa_host_grow publishes the start step) before queueing.
    st.host_gate = &made.gate;
    made.gate.backed.store(0, std::memory_order_relaxed);
    // P125z2 Part 3: the ring sees the address range before anything of it is registered
    strata::core::host_ring::record(strata::core::host_ring::kReserve, made.dev, idx, 0,
                                    (uint64_t) (uintptr_t) made.base, made.total, 0, "kv host copy VA (elastic)");
    return idx;
}
// array i's pieces for the first `pages` pages, rounded up to whole growth steps
int64_t host_pieces(const HostPool& p, size_t i, int64_t pages) {
    return kv_host_pieces(pages, p.unit, p.pages, p.per[i], kHostPiece);
}
// P125z2 Part 3: the pool's range events into the silent ring (reserve/pin/unpin; re-registrations log as the
// unpin+pin pair they are).  Called with g_host_mu held, so the registry - and the index it answers - is stable.
int32_t host_pool_index(const HostPool& p) {
    for (size_t i = 0; i < g_host_pools.size(); ++i)
        if (g_host_pools[i].get() == &p) return (int32_t) i;
    return -1;
}
void host_ring_record(const HostPool& p, int32_t op, uint64_t base, uint64_t size, uint64_t dptr,
                      const char* what) {
    strata::core::host_ring::record(op, p.dev, host_pool_index(p),
                                    p.gate.epoch.load(std::memory_order_relaxed), base, size, dptr, what);
}
void host_unpin_locked(HostPool& p, int64_t pages) {
    // p3-host-arena item 2: the trim's unpins may kill pieces the arena holds - the arena must not vouch
    // for what may not stand (SAGUARO_KV_HOST_ARENA; conservative: the growth falls back to its own
    // registration until the next off-step ensure re-covers the run).
    if (host_arena_on())
        for (size_t i = 0; i < p.per.size(); ++i)
            host_arena().forget_registration(p.base + p.off[i]);
    for (size_t i = 0; i < p.per.size(); ++i) {
        const int64_t keep = std::max<int64_t>(1, host_pieces(p, i, pages));
        for (; p.pinned[i] > keep; --p.pinned[i]) {
            uint8_t* a = p.base + p.off[i] + (uint64_t) (p.pinned[i] - 1) * kHostPiece;
            (void) cudaHostUnregister(a);
            (void) cudaGetLastError();
            va_log("unpin", p.dev, (uint64_t) (uintptr_t) a, kHostPiece, "kv host piece");   // (SAGUARO_DEBUG_VA)
            host_ring_record(p, strata::core::host_ring::kUnpin, (uint64_t) (uintptr_t) a, kHostPiece, 0,
                             "kv host piece");   // (P125z2 ring: silent, no I/O)
            strata::platform::discard_range(a, kHostPiece);
            g_kv_host_bytes -= kHostPiece;
        }
    }
}
// ---- the prefix mode's one registration per array (P124e) ----
uint64_t host_prefix_bytes(const HostPool& p, int64_t pages) {   // bytes its arrays hold registered
    uint64_t n = 0;
    for (size_t i = 0; i < p.per.size(); ++i) n += kv_host_prefix_bytes(pages, p.per[i], 4096);
    return n;
}
// points the owner's `host` at `a` (kv_per_slot's order); nulls are the copy being unbacked between steps.
void host_apply(HostPool& p, uint8_t* const* a) {
    if (p.owner == nullptr) return;
    QsaState& st = *p.owner;
    if (p.fmt_hybrid) { st.host.k_q = (int8_t*) a[0]; st.host.k_scale = (uint16_t*) a[1]; st.host.v_q4 = a[2]; }
    else if (p.fmt_q4) { st.host.k_q4 = a[0]; st.host.v_q4 = a[1]; }
    else if (p.fmt_int8) {
        st.host.k_q = (int8_t*) a[0];
        st.host.v_q = (int8_t*) a[1];
        st.host.k_scale = (uint16_t*) a[2];
        st.host.v_scale = (uint16_t*) a[3];
    } else { st.host.k_pool = (uint16_t*) a[0]; st.host.v_pool = (uint16_t*) a[1]; }
}
// Re-registers every array's prefix to cover `pages` pages: all or nothing (a refusal leaves the old prefixes
// standing as far as they re-register).  Returns the bytes the new state holds registered; `ok` says it came out
// whole.  The device must be quiet (its kernels read the old device bases until this returns) - AND the CPU must
// be quiet BY OWNERSHIP: this rewrites the live owner's `host` pointers, so the caller must be the thread that
// launches this state's copies (its session's admit thread, via session_slot_fit/session_host_fit - the serve
// paths guarantee it) and no other thread may launch a copy for this state while grow/trim runs: the device
// sync drains queued GPU work, but a CPU thread that latched an old base just before host_apply would copy
// through a dead device mapping (prefix mode: d != a).  P125z2: the rule is now ENFORCED, not a comment - the
// grow/trim callers hold the pool's HostGate exclusive across the sync and this function (host_gate.hpp), so no
// thread can start an enqueue against an old base while the remap runs, and the pool epoch bumps (when an alias
// moved) so graphs that baked a base notice before replaying it.  `alias_changed` (P125z2) reports whether any
// device base the kernels were given moved - the grow caller bumps the epoch only then, so a grow that keeps the
// aliases (flat-VA cards) does not invalidate the captured graphs.
// `announce`: log the "the host copy backs N cells now (... ms)" step - grows only; a trim gives memory BACK and
// the card script greps that line for growth-step timings, so a park must not print it (P124e nit).
// A `pages` smaller than what is backed also MADV_DONTNEEDs the run the new prefix no longer covers: unregistering
// alone leaves the populated NORESERVE pages resident, and the trim would report RAM the process still holds.
uint64_t host_prefix_reregister_locked(HostPool& p, int64_t pages, bool& ok, bool announce = true,
                                       cudaError_t* err = nullptr, bool* alias_changed = nullptr) {   // (P124e nit: the CUDA string of the refusal; P125z2: did a device alias move?)
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t old_backed = p.backed;
    // P125z2: a fold of the device bases the kernels hold NOW - if the new prefixes answer the same aliases,
    // graphs that baked them stay valid and the caller need not bump the pool epoch.
    auto fold_of = [](const std::vector<uint8_t*>& v) {
        uint64_t f = 1469598103934665603ull;
        for (const uint8_t* x : v) f = (f ^ (uint64_t) (uintptr_t) x) * 1099511628211ull;
        return f;
    };
    const uint64_t old_fold = fold_of(p.d);
    auto done = [&](bool whole_now) {
        if (alias_changed != nullptr) *alias_changed = old_fold != fold_of(p.d) || (g_host_prefix_forced && old_backed > 0);
        (void) whole_now;
    };
    const uint64_t had = host_prefix_bytes(p, old_backed);
    // p3-host-arena item 2 (SAGUARO_KV_HOST_ARENA): a GROWTH the arena already holds - the pages are
    // taken without (un)registering: the standing registration covers the target and its aliases stand
    // (the off-step ensure put them ahead), so cudaHostRegister never runs on the step path (PERF-9).
    // A trim re-cycles through the code below (the registration must shrink with the prefix), and a
    // GetDevicePointer refusal falls through to the cycle - the arena's registration did not answer.
    if (pages > old_backed && arena_backed_all(p, pages)) {
        std::vector<uint8_t*> nd(p.per.size(), nullptr);
        uint64_t got = 0;
        bool whole = true;
        for (size_t i = 0; i < p.per.size(); ++i) {
            uint8_t* at = p.base + p.off[i];
            const uint64_t bytes = kv_host_prefix_bytes(pages, p.per[i], 4096);
            void* d = nullptr;
            const cudaError_t e2 = cudaHostGetDevicePointer(&d, at, 0);
            if (e2 == cudaSuccess && d != nullptr) {
                nd[i] = (uint8_t*) d;
                got += bytes;
            } else {
                whole = false;
                if (err != nullptr && *err == cudaSuccess)
                    *err = e2 != cudaSuccess ? e2 : cudaErrorUnknown;
                (void) cudaGetLastError();
                break;
            }
        }
        if (whole) {
            p.d = nd;
            p.backed = pages;
            g_kv_host_bytes -= had;   // (re-review N-f: inside the guard - a !whole fall-through leaves the cycle's single subtraction below to do the work)
            g_kv_host_bytes += got;
            host_apply(p, p.d.data());
            done(true);
            ok = true;
            host_arena_sync(p);   // (p3-host-arena: the cycle's re-registration is the range's new prefix)
            strata::core::progress_beat();   // hang-2111: a finished step is progress, not a hang (see the cycle's end)
            if (announce)
                std::fprintf(stderr, "saguaro: KV streaming: the host copy backs %lld cells now (%.2f GiB pinned for "
                                 "K/V in all, %lld ms)\n", (long long) (pages * p.page_size),
                             (double) g_kv_host_bytes.load() / 1073741824.0,
                             (long long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
                                 .count());
            return got;
        }
        // (the fall-through below re-does the whole attempt the ordinary way)
    }
    // The cycle below (un)registers: the arena must not vouch for a range it is about to change -
    // whatever stands is re-synced by host_arena_sync at every exit (SAGUARO_KV_HOST_ARENA).
    if (host_arena_on())
        for (size_t i = 0; i < p.per.size(); ++i)
            host_arena().forget_registration(p.base + p.off[i]);
    g_kv_host_bytes -= had;
    // amd-host-trim-keeps-ram: the give-back's madvise answer is kept, not dropped.  A trim that unregisters and
    // then MADV_DONTNEEDs the run the new prefix no longer covers reports the RAM gone (g_kv_host_bytes falls) while
    // the process still holds it when the OS refuses the discard - the pages stay populated.  The refusals are summed
    // across the arrays and said in ONE line below (the errno + the bytes really still held); the pieces path's
    // host_unpin_locked gives its pieces back the same way and works on the cards measured, so this is the prefix
    // path's own answer being surfaced, not a new policy.  (The cudaHostUnregister above still drops its result: a
    // refused or deferred unpin is the card probe tools/card_tests/host_trim_probe.cpp's job to tell apart.)
    uint64_t refuse_bytes = 0;
    int refuse_errno = 0;
    for (size_t i = 0; i < p.d.size(); ++i) {
        if (p.d[i] == nullptr) continue;
        (void) cudaHostUnregister(p.base + p.off[i]);
        (void) cudaGetLastError();
        va_log_ptr("unpin", p.dev, (uint64_t) (uintptr_t) (p.base + p.off[i]),
                   kv_host_prefix_bytes(old_backed, p.per[i], 4096), (uint64_t) (uintptr_t) p.d[i],
                   "kv host prefix");   // (SAGUARO_DEBUG_VA: d= the alias the kernels were reading - P125z)
        host_ring_record(p, strata::core::host_ring::kUnpin, (uint64_t) (uintptr_t) (p.base + p.off[i]),
                         kv_host_prefix_bytes(old_backed, p.per[i], 4096), (uint64_t) (uintptr_t) p.d[i],
                         "kv host prefix");   // (P125z2 ring: the alias that just died - a replay must not use it)
        p.d[i] = nullptr;
        if (pages < old_backed) {   // P124e review finding 2: unpinning is not releasing - the range is a
                                    // MAP_NORESERVE mapping whose pages STAY populated once touched, so a trim
                                    // that only unregisters reports RAM it keeps holding (the pieces path
                                    // madvises every piece it unpins, layer.cpp's host_unpin_locked).  Give the
                                    // run the new prefix does not cover - [prefix for `pages`, prefix for
                                    // `old_backed`), the whole registered run when `pages` <= 0 - away, AFTER
                                    // the unregister and BEFORE any re-registration covers it again
            const uint64_t lo = kv_host_prefix_bytes(pages, p.per[i], 4096);
            const uint64_t hi = kv_host_prefix_bytes(old_backed, p.per[i], 4096);
            if (hi > lo) {
                const int de = strata::platform::discard_range(p.base + p.off[i] + lo, hi - lo);
                if (de != 0) {
                    refuse_bytes += hi - lo;
                    if (refuse_errno == 0) refuse_errno = de;
                }
            }
        }
    }
    if (refuse_bytes > 0)   // ONE line per trim: the errno, and the K/V bytes the OS would not release - really held
        std::fprintf(stderr, "saguaro: KV streaming: giving K/V pages back: the OS would not release %llu bytes "
                             "(error %d%s%s); that many K/V bytes are really still held\n",
                     (unsigned long long) refuse_bytes, refuse_errno,
#if defined(_WIN32)
                     "", "");   // (GetLastError's code: strerror has no words for it)
#else
                     ": ", std::strerror(refuse_errno));
#endif
    if (pages <= 0) {   // nothing registered: say so in `backed` too, or a later grow to the old size would
                        // answer "already backed" with null pointers (P124e review: the booby trap)
        p.backed = 0;
        host_apply(p, p.d.data());
        done(false);
        ok = true;
        return 0;
    }
    std::vector<uint8_t*> nd(p.per.size(), nullptr);
    uint64_t got = 0;
    bool whole = true;
    for (size_t i = 0; i < p.per.size(); ++i) {
        uint8_t* at = p.base + p.off[i];
        const uint64_t bytes = kv_host_prefix_bytes(pages, p.per[i], 4096);
        void* d = nullptr;
        cudaError_t e;
        if (!strata::platform::commit_range(at, bytes)) {
            e = cudaErrorMemoryAllocation;   // (Windows: commit first)
        } else {
            e = strata::mem_route::routed_cudaHostRegister(at, (size_t) bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
#if defined(_WIN32)
            // (nit: a committed range whose registration was refused keeps its commit charge until it is decommitted -
            // give it back here or the pressure monitor reads RAM the run no longer uses; Linux commits nothing.
            // Only THIS attempt's own new tail: the head [at, at + kv_host_prefix_bytes(old_backed, ...)) was
            // committed before this call and holds the conversation's live K/V - the walk-down below re-registers
            // it and its data must survive; a trim commits no new charge, and old_backed == 0 (the first pin)
            // degenerates to the whole fresh range, which is right)
            if (e != cudaSuccess) {
                const uint64_t head = kv_host_prefix_bytes(old_backed, p.per[i], 4096);
                if (bytes > head) strata::platform::discard_range(at + head, bytes - head);
            }
#endif
        }
        const cudaError_t e2 = e == cudaSuccess ? cudaHostGetDevicePointer(&d, at, 0) : e;
        if (e == cudaSuccess && e2 == cudaSuccess && d != nullptr) {
            nd[i] = (uint8_t*) d;
            got += bytes;
            va_log_ptr("pin", p.dev, (uint64_t) (uintptr_t) at, bytes, (uint64_t) (uintptr_t) d,
                       "kv host prefix");   // (SAGUARO_DEBUG_VA: prefix mode's kernels use d, not at - P125z)
            host_ring_record(p, strata::core::host_ring::kPin, (uint64_t) (uintptr_t) at, bytes,
                             (uint64_t) (uintptr_t) d, "kv host prefix");   // (P125z2 ring: the new alias)
        } else {
            whole = false;
            if (err != nullptr && *err == cudaSuccess)
                *err = e != cudaSuccess ? e : (e2 != cudaSuccess ? e2 : cudaErrorUnknown);   // (d == null: no alias)
            // P124e r3 finding 2: a registration that SUCCEEDED but answered no usable alias must give its
            // registration back (the pieces path does the same at the grow loop's `d != a` bail): the `!whole`
            // rollback unregisters only the arrays whose alias arrived, so without this the refused array's run
            // stays registered, uncounted in g_kv_host_bytes - and every later registration at that address
            // fails with it, dooming every grow of this copy to the fallback.
            if (e == cudaSuccess) {
                (void) cudaHostUnregister(at);
                va_log("unpin", p.dev, (uint64_t) (uintptr_t) at, bytes, "kv host prefix (no alias)");   // (SAGUARO_DEBUG_VA)
                host_ring_record(p, strata::core::host_ring::kUnpin, (uint64_t) (uintptr_t) at, bytes, 0,
                                 "kv host prefix (no alias)");   // (P125z2 ring)
            }
            (void) cudaGetLastError();
            break;
        }
    }
    if (!whole) {   // give the attempt back and take what the old prefixes were (the RAM left may be less)
        for (size_t i = 0; i < nd.size(); ++i) {
            if (nd[i] == nullptr) continue;
            (void) cudaHostUnregister(p.base + p.off[i]);
            (void) cudaGetLastError();
        }
        // P124e r3 finding 3: on the TRIM path (pages < what was backed) the walk-down starts at `pages`, not at
        // the old backed count.  The trim already MADV_DONTNEED'd the run between the wanted prefix and the old
        // one (above, per array), so starting at old_backed re-registered the run this call had just discarded:
        // it re-faulted its zero pages into RAM (re-pinning the room the park came to give back) and answered a
        // prefix whose tail was now zeros, while the bytes past `keep` were nobody's data any more.  `pages` > 0
        // here (the pages <= 0 path returned above), and on the grow path min() keeps the old start.
        // P124e r3 finding 4: the GROW path gets exactly ONE step - the old prefix itself.  Its conversation is
        // LIVE at p.backed: a fallback that stepped down to a smaller prefix would stand it on a mapping that
        // ends below its own cells (the next read writes past a dead device base), and the pieces path's
        // rollback-to-`had` never drops a failed step below the old pinned prefix either.  So grow retries the
        // old size once (RAM the failed target attempt held is back by now, so this usually succeeds - the copy
        // then stands exactly where it did before the failed grow and only the grow is reported); if even the
        // old, already-populated run is refused (relief has failed - a driver limit, not transient RAM), nothing
        // can stand and the nulling below is the honest answer: the caller's line says so, ram_reclaim parks
        // what can park, and a later grow re-registers the still-populated pages whole.
        const bool trimming = pages < old_backed;
        int64_t kept = trimming ? pages : old_backed;
        for (int64_t pg = kept; pg > 0 && (trimming || pg == kept); pg = pg > p.unit ? pg - p.unit : 0) {   // step by step back down
            bool fits = true;
            std::vector<uint8_t*> rd(p.per.size(), nullptr);
            uint64_t rb = 0;
            for (size_t i = 0; i < p.per.size() && fits; ++i) {
                uint8_t* at = p.base + p.off[i];
                void* d = nullptr;
                const uint64_t bytes = kv_host_prefix_bytes(pg, p.per[i], 4096);
                cudaError_t e;
                if (!strata::platform::commit_range(at, bytes)) {
                    e = cudaErrorMemoryAllocation;
                } else {
                    e = strata::mem_route::routed_cudaHostRegister(at, (size_t) bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
                    // (no Windows give-back here, unlike the grow loop above: pg is always at or below the call's
                    // start size, so this commit_range adds no new charge - the range is the old prefix's, already
                    // committed and holding the conversation's live K/V, which a discard would decommit)
                }
                const cudaError_t e2 = e == cudaSuccess ? cudaHostGetDevicePointer(&d, at, 0) : e;
                if (e == cudaSuccess && e2 == cudaSuccess && d != nullptr) {
                    rd[i] = (uint8_t*) d;
                    rb += bytes;
                    // (P125z: the walk-down's re-registration is a pin too - the log must not lose an alias)
                    va_log_ptr("pin", p.dev, (uint64_t) (uintptr_t) at, bytes, (uint64_t) (uintptr_t) d,
                               "kv host prefix (retry)");   // (SAGUARO_DEBUG_VA)
                    host_ring_record(p, strata::core::host_ring::kPin, (uint64_t) (uintptr_t) at, bytes,
                                     (uint64_t) (uintptr_t) d, "kv host prefix (retry)");   // (P125z2 ring)
                } else {
                    // P124e r3 finding 2 (here too): the array whose registration this step brought in but whose
                    // alias was refused must not stay registered - the give-back loop below walks the arrays that
                    // ANSWERED an alias (rd != null) and would skip it, poisoning the address for every later step
                    // and every later grow of this copy.
                    if (e == cudaSuccess) {
                        (void) cudaHostUnregister(at);
                        va_log("unpin", p.dev, (uint64_t) (uintptr_t) at, bytes, "kv host prefix (no alias)");   // (SAGUARO_DEBUG_VA)
                        host_ring_record(p, strata::core::host_ring::kUnpin, (uint64_t) (uintptr_t) at, bytes, 0,
                                         "kv host prefix (no alias)");   // (P125z2 ring)
                    }
                    (void) cudaGetLastError();
                    fits = false;
                }
            }
            if (fits) {
                p.d = rd;
                p.backed = pg;
                g_kv_host_bytes += rb;
                host_apply(p, p.d.data());
                done(false);
                ok = false;
                host_arena_sync(p);   // (p3-host-arena: the walk-down's re-registration is the range's new prefix)
                return rb;
            }
            for (size_t i = 0; i < rd.size(); ++i) {
                if (rd[i] == nullptr) continue;
                (void) cudaHostUnregister(p.base + p.off[i]);
                (void) cudaGetLastError();
            }
        }
        p.backed = 0;
        host_apply(p, p.d.data());
        done(false);
        ok = false;
        return 0;
    }
    p.d = nd;
    p.backed = pages;
    g_kv_host_bytes += got;
    host_apply(p, p.d.data());
    done(true);
    ok = true;
    host_arena_sync(p);   // (p3-host-arena: the cycle's re-registration is the range's new prefix)
    // hang-2111 (mangonel 12-19 21:11): each step pins its pool's whole prefix and runs on the serve loop; under
    // CPU load a 258K conversation's 11 steps took 42 s with no window between them, and the watchdog ended the
    // engine for a hang.  A finished step beats: a slow grow keeps its engine, a step that never ends still fires.
    strata::core::progress_beat();
    if (announce)
        std::fprintf(stderr, "saguaro: KV streaming: the host copy backs %lld cells now (%.2f GiB pinned for K/V in "
                             "all, %lld ms)\n", (long long) (pages * p.page_size),
                     (double) g_kv_host_bytes.load() / 1073741824.0,
                     (long long) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
                         .count());
    return got;
}
// P125z2 Part 2: the cells every pieces-mode array has pinned, in whole pages (the arrays grow in lockstep; a
// failed step rolls them back equal, so the min is what every array backs - qsa_host_backed_cells' formula,
// published to the gate so a writer's launch site can check it with one relaxed load).
int64_t pieces_backed_cells(const HostPool& p) {
    int64_t pg = p.pages;
    for (size_t i = 0; i < p.per.size(); ++i)
        pg = std::min(pg, p.per[i] > 0 ? (int64_t) ((uint64_t) p.pinned[i] * kHostPiece / p.per[i]) : (int64_t) 0);
    return pg * p.page_size;
}
// P124e: Linux lets a pin succeed while ANY RAM is left, so the reactive relief below (on a refused pin) came too
// late: a 546K conversation pinned +8 GiB, the 68 GiB expert tier kept all of it and the box swapped.  Before a grow
// pins `bytes`, the RAM it leaves should stay above SAGUARO_HOST_GROW_RESERVE_MIB (default 10240: the 2560 MiB guard
// floor + the read's own buffers + the kernel's page cache, measured on mortar); the expert RAM tier gives the shortfall back first.
// paul-oom-140b6: and the grow REFUSES when, with the give-way answered, the pin would cross D-019's host reserve
// (max(4 GiB, 10 %) of min(MemTotal, cgroup) - the planner's and the guarantee's own reserve).  The same Linux rule
// means the pin itself never fails before the OOM killer acts: on Paul's 1.4.0-beta.6 gate 272 grows logged "the
// expert RAM tier gave 0.00 GiB back" and pinned anyway, down to 3.55 GiB available, and the kernel killed the
// engine.  A refusal here is the refused pin the callers already handle: the idle conversations and the
// conversation cache give way (ram_reclaim), the fit retries, and only when nothing is left does THAT request end
// with the numbers (D-053/D-054).  `gate` false: the load's first step (no reserve check - the load has its own).
// fix-host-grow-need: the refusal's pair (the "grows by" / "may not grow" lines below) is said once when the
// wait begins and at most every 10 s while the refusals go on - a held slot's grow is refused and retried every
// pump tick, and on ref/paul-0421.log's gate the pair printed ~900 times in a second.  A grow that makes it
// (qsa_host_grow_step's success, with bytes pinned) resets the gate: the next wait says its pair at once.
namespace {
std::mutex g_pair_mu;
strata::core::host_grow::RefusalPair g_pair;
int64_t pair_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
void pair_grew(uint64_t bytes) {
    std::lock_guard<std::mutex> lk(g_pair_mu);
    g_pair.grew(bytes);
}
}  // namespace
bool host_make_room(uint64_t bytes, bool gate) {
    static const uint64_t ask_reserve = [] {
        const char* v = std::getenv("SAGUARO_HOST_GROW_RESERVE_MIB");
        const long long m = v != nullptr ? std::atoll(v) : 10240;
        return (uint64_t) std::max<long long>(0, m) << 20;
    }();
    if (bytes == 0) return true;
    const auto rd = sample_host_memory();
    if (!rd) return true;   // (no reading: nothing to judge, as before)
    const uint64_t reserve = strata::core::host_grow::reserve_bytes(rd->limit);
    const std::optional<uint64_t> av = rd->available;
    uint64_t got = 0;
    const uint64_t ask = strata::core::host_grow::ask(av, bytes, std::max(ask_reserve, reserve));
    if (ask > 0) got = host_relief(ask);
    // (the give-way ran whatever the verdict says; the LINES ride the verdict: the "grows by" line as today
    //  when the grow may go on, and with the refusal's pair below when it may not)
    const auto say_grows = [&] {
        std::fprintf(stderr, "saguaro: KV streaming: the host copy grows by %.2f GiB with %.2f GiB of RAM available: the "
                             "expert RAM tier gave %.2f GiB back (%.2f asked)\n", (double) bytes / 1073741824.0,
                     (double) *av / 1073741824.0, (double) got / 1073741824.0, (double) ask / 1073741824.0);
    };
    if (!gate) {
        if (ask > 0) say_grows();
        return true;
    }
    const std::optional<uint64_t> after = got > 0 ? available_host_bytes() : av;
    const strata::core::host_grow::Verdict v = strata::core::host_grow::judge(after, bytes, reserve);
    if (v.fits) {
        if (ask > 0) say_grows();
        return true;
    }
    g_host_short = v.short_by;
    {   // (fix-host-grow-need: the pair, once per wait then at most every 10 s - the refusals go on, the
         //  waiting slot's BWAIT and the engine's lines carry the state; this is the diagnostic beside them)
        std::lock_guard<std::mutex> lk(g_pair_mu);
        const int64_t now = pair_now_ms();
        if (g_pair.due(now)) {
            g_pair.say(now);
            say_grows();
            std::fprintf(stderr, "saguaro: KV streaming: the host copy may not grow by %.2f GiB: %.2f GiB of RAM available after "
                             "the give-way (%.2f GiB given), short by %.2f GiB under the host reserve of %.2f GiB (D-019: "
                             "max(4 GiB, 10 %% of %.2f GiB)) - refused before the kernel's OOM killer would act; the idle "
                             "conversations give way next, then this request ends with these numbers (D-053/D-054)\n",
                         (double) bytes / 1073741824.0, after ? (double) *after / 1073741824.0 : 0.0,
                         (double) got / 1073741824.0, (double) v.short_by / 1073741824.0, (double) reserve / 1073741824.0,
                         (double) rd->limit / 1073741824.0);
        }
    }
    return false;
}
}  // namespace
// p3-host-arena item 2 (SAGUARO_KV_HOST_ARENA, opt-in): the elastic host copies take their pages from the
// process HostArena - the pool's array runs are adopted at make, the arena puts their DMA registration
// AHEAD of need (the ensure at slot_admit_fit's tail, off the step), and the growth path skips the
// registration when the arena already holds it, so cudaHostRegister never runs on the step path (PERF-9,
// ARCH 2.4).  Off (default): today's per-grow registration, byte for byte - the manager's CB1 G3 rows
// A/B the flag.  p3-mem-thread-pregrow's landing moved the pieces-mode ensure to the mem thread (the tail
// of qsa_host_arena_ensure posts it; p3-pregrow-wiring wires the step around it - the gate, the clock, the
// drain); the PREFIX shape stays on the caller's thread under the pool's gate (ARCH 2.3).  Exported for
// generate.cpp's serve setup, which gates its pregrow wiring on this same switch (p3-pregrow-wiring).
bool host_arena_on() {
    static const bool on = [] {
        if (g_arena_dedicated) return true;   // (p3-memory-modes: dedicated mode's all-at-load registration)
        const char* v = std::getenv("SAGUARO_KV_HOST_ARENA");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
// ---- p3-host-arena (1.4 P3 item 7; ref/ARCH-saguaro.md 5.6 + 2.4, ref/SPEC-saguaro.md CTX-3a, MEM-1, PERF-9) ----
// The process-wide HostArena: the pre-registered 1 GiB chunks per NUMA node the elastic host K/V's pages come
// from.  The registration (the DMA pin) happens in ensure_ahead()/ensure_all() - which the caller runs off the
// decode step - never in the growth path, so cudaHostRegister never runs on the step path (ARCH 2.4: "Host K/V
// growth takes pages from a pre-registered HostArena").  The ops are wired to the platform: a chunk is an
// anonymous mapping bound to its NUMA node (numa_place's binding), registered AND unregistered for DMA through
// the route (routed_cudaHostRegister / routed_cudaHostUnregister - the route's Record stays balanced, review N4;
// MEM-1) and recorded in the process Ledger under Owner::kv on its node.  Shared mode by default (lazy, one
// chunk past the pre-grow watermark); p3-memory-modes sets dedicated mode + the ROCm TTM limit (CTX-3a), where
// a chunk past the TTM pinned cap stays pageable and is staged through the bounce ring (ARCH 5.6), logged once.
// Item 2's adopted ranges (SAGUARO_KV_HOST_ARENA) ride the same ops: the engine's pool-owned array runs are
// adopted (host_arena().adopt_range) and their registration moved off the step (qsa_host_arena_ensure below).
saguaro::mem::HostArena& host_arena() {
    // Thread-safe first-use init (the C++11 magic-static guarantee the base had, restored per the
    // p3-memory-modes review's F2): the arena is made exactly once, whoever ensures first - a bare
    // check-then-create would be a data race / double creation once p3-mem-thread-pregrow or
    // p3-grow-path moves the first ensure off the main thread.  g_arena_ptr stays the handle
    // host_arena_set_dedicated's already-exists check reads (the mode is fixed at first use).
    static std::once_flag arena_once;
    std::call_once(arena_once, [] {
        saguaro::mem::HostArenaOps ops;
        ops.alloc = [](size_t bytes, int node) -> void* {
            int n = node;
            if (n < 0) n = strata::core::numa_place_current_node();   // SAGUARO_NUMA_PLACE: the current card's node
            if (n < 0) n = 0;
            return strata::platform::numa_map((uint64_t) bytes, n, strata::platform::numa_place_mode() == 2);
        };
        ops.free = [](void* p, size_t) { (void) strata::platform::numa_unmap(p); };
        ops.reg = [](void* p, size_t bytes, int) {
#if defined(SAGUARO_RANGE_LOCK)
            if (!strata::platform::commit_range(p, bytes)) return false;   // (an adopted range may be locked)
#endif
            return strata::mem_route::routed_cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess;
        };
        ops.unreg = [](void* p) { return strata::mem_route::routed_cudaHostUnregister(p) == cudaSuccess; };   // (review N4: the ROUTED unregister - the route's Record stays balanced against ops.reg)
        saguaro::mem::HostArenaConfig cfg;
        if (g_arena_dedicated) {   // (p3-memory-modes, MEM-11 / ARCH 5.6: dedicated registers every chunk at load - ensure_all - and nothing is ever registered again; the TTM limit is CTX-3a's)
            cfg.mode = saguaro::mem::HostArenaMode::dedicated;
            cfg.ttm_limit_bytes = (size_t) g_arena_ttm_limit;
        }
        g_arena_ptr = new saguaro::mem::HostArena(&strata::mem_route::ledger(), std::move(ops), cfg);
    });
    return *g_arena_ptr;
}
// p3-memory-modes (MEM-11, ARCH 5.6): put the process-wide HostArena in dedicated mode - every chunk
// registers at load (the dedicated block's ensure_all) and nothing is ever registered again
// (ensure_ahead refuses, review N5), the elastic pools' adoption registers whole ranges (adopt_range's
// dedicated arm).  Called at load, BEFORE the arena's first use (the settings read - generate.cpp);
// false when the arena already exists (the mode is fixed at first use - the caller says so and keeps
// shared mode's lazy registration).  ttm_limit_bytes: the ROCm TTM pages_limit (CTX-3a) - past the
// cap a chunk stays pageable and stages through the bounce ring, logged once (ARCH 5.6).
bool host_arena_set_dedicated(uint64_t ttm_limit_bytes) {
    if (g_arena_ptr != nullptr) return false;
    g_arena_dedicated = true;
    g_arena_ttm_limit = ttm_limit_bytes;
    return true;
}

/// Takes `p`'s gate exclusive and drains its card (P125z2 Part 1: exclusive first, then the sync is the last queued
/// writer).  The capture lock is held for the sync: a device-wide wait beside another thread's open capture on this
/// card, of whatever pool, invalidates that capture and is refused itself.
static void host_pool_quiesce(HostPool& p) {
    const strata::core::OnDevice on(p.dev);
    strata::core::host_gate_lock_beside(p.gate, strata::core::capture_mutex(), [] {
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
    });
}

// ---- p3-mem-thread-pregrow (1.4 P3 item 7) ----------------------------------------------------------------
// The engine's VMM map hook - the wiring's back/unback/remap jobs' act (p3-pregrow-wiring: the hook the
// engine hands PregrowWiring at its construction line).  It REFUSES every such job today, and the refusal is
// the honest state of the tree, not a stub: the engine's VMM map acts are qsa_kv_elastic_grow /
// qsa_kv_elastic_shrink above, and neither may run on the worker's thread - they walk g_pools with no lock
// of their own (the serve loop is their only caller today, so a worker calling them would race the serve
// loop's own grow), qsa_kv_elastic_grow ends in a device sync, and pool_grow clears each fresh chunk with a
// device memset: the worker must never touch the device while the step runs (ARCH 2.1's rule).  A refused
// job is refused, not lost (pregrow_wiring.hpp's contract): the step's growth waits at the next compare,
// counted (PregrowGate's stall).  When PLAN-p3-conv-owned-kv's conversation windows give the engine a
// worker-safe map act - mapping new memory into unused VA needs no quiet point (ARCH 2.3) - this hook is
// where it goes.
static int64_t qsa_pregrow_vmm(const saguaro::mem::Job&) { return -1; }
// The engine's ONE PregrowWiring: the `mem` worker thread over the process-wide arena (the plan: "HostArena's
// ensure_ahead() and the VMM maps of growth move onto this thread").  qsa_host_arena_ensure's pieces tail posts
// the safe-shape ensures through it; the PREFIX shape never posts (the handler refuses grain == 0 as well as the
// builders documenting it: a cycle can move the device aliases and needs the pool's gate with the device quiet -
// ARCH 2.3 - so it stays on the caller's thread).  The VMM hook is the engine's qsa_pregrow_vmm above: it
// refuses back/unback/remap until the engine has a worker-safe VMM map act, so those jobs are refused, not
// lost (the step's growth waits at the next compare, counted) - the wiring is arena-only until then, as
// pregrow_wiring.hpp's own contract says.  A function-local static like host_arena()'s: built on first use -
// p3-pregrow-wiring moves the first use to generate.cpp's serve setup (the thread exists for the whole serve;
// generate.cpp's gate attaches to it there) - and ~PregrowWiring drains and joins the worker at exit, after
// the serve loop has ended, so nothing posts again.
saguaro::mem::PregrowWiring& pregrow_wiring() {
    static saguaro::mem::PregrowWiring pw(host_arena(), &qsa_pregrow_vmm);   // the engine's VMM hook (refuses until a worker-safe map act exists)
    return pw;
}
// p3-foreign-pressure item A step 3 (MEM-9): the host-RAM pressure give order's third step - when the host is
// short of RAM, a growing conversation's NEW K/V host copy goes to ordinary swappable memory instead of pinned
// (slower, alive).  The arena is where that lives: its set_pin_paused makes the NEXT chunk it ensures stay
// pageable and stage through the bounce ring (ARCH 5.6's measured trade) instead of adding to the pinned bytes
// (pinned host memory is the real Linux OOM risk - it cannot swap).  The serve loop's foreign_host_tick drives
// this from the pressure thread's host ask; the pressure's end pins again.  Chunks already pinned are untouched
// (unpinning a standing registration would move the device aliases the kernels hold), and the pool path's own
// registrations (the non-arena grow-in-place arrays) are unchanged - their growth waits under pressure, never
// refuses (the plan's item 3).
void qsa_set_host_unpin(bool on) { host_arena().set_pin_paused(on); }
bool qsa_host_unpin() { return host_arena().pin_paused(); }
// p3-host-arena item 2 (SAGUARO_KV_HOST_ARENA): the arena's registration for one state's elastic host
// copy, OFF the step.  Keep the arena's adopted ranges registered up to the bytes the copy's next
// growth step will need (the plan's watermark - the same arithmetic qsa_host_grow will run), so the
// growth path's is_backed check finds the pages already pinned and cudaHostRegister never runs on
// the step (PERF-9, ARCH 2.4).  generate.cpp's slot_admit_fit tail runs it where the slots are backed
// a step ahead; p3-mem-thread-pregrow's landing posts the pieces-mode ensure onto the mem worker from
// this tail (a refused post falls back to the inline ensure), and p3-pregrow-wiring brackets the
// boundary with the step's clock and drains the worker there.
//
// Prefix mode: the arena's ensure CYCLES a standing registration to the superset (a registration may
// not overlap another), which can MOVE the device aliases the kernels hold - so a cycle runs under
// the pool's gate with the device quiet (the pool's grow's own rule), the aliases are refreshed and
// the epoch bumps only when one moved; a cycle that lost the standing prefix AND its restore falls
// back to the pool's own re-register (the disaster path - the same refusal its grow would have hit).
// Pieces mode: piece by piece, no standing registration touched, no alias moves - no gate, no sync.
void qsa_host_arena_ensure(const QsaState& st, int64_t cells) {
    if (st.host_elastic < 0) return;
    if (!host_arena_on()) return;
    std::lock_guard<std::mutex> lk(g_host_mu);
    HostPool& p = *g_host_pools[(size_t) st.host_elastic];
    const int64_t pages = kv_host_pages_for(cells, p.page_size);
    if (p.prefix) {
        const int64_t target = kv_host_grow_pages(p.backed, std::min(pages, p.pages), p.pages, p.unit);
        if (target <= p.backed) return;   // already backed a step past the watermark
        bool cycle_due = false;
        for (size_t i = 0; i < p.per.size(); ++i) {
            const size_t was = host_arena().adopted_registered(p.base + p.off[i]);
            if (was > 0 && was < kv_host_prefix_bytes(target, p.per[i], 4096)) cycle_due = true;
        }
        if (!cycle_due) {
            // nothing stands to disturb: the fresh registrations need no gate and no device sync
            for (size_t i = 0; i < p.per.size(); ++i) {
                uint8_t* at = p.base + p.off[i];
                const uint64_t bytes = kv_host_prefix_bytes(target, p.per[i], 4096);
                if (host_arena().ensure_ahead(at, bytes) != saguaro::mem::HostArena::RangeEnsure::registered)
                    continue;
                void* d = nullptr;
                if (cudaHostGetDevicePointer(&d, at, 0) == cudaSuccess) {
                    va_log_ptr("pin", p.dev, (uint64_t) (uintptr_t) at, bytes, (uint64_t) (uintptr_t) d,
                               "kv host prefix (arena)");   // (SAGUARO_DEBUG_VA: the off-step registration)
                    host_ring_record(p, strata::core::host_ring::kPin, (uint64_t) (uintptr_t) at, bytes,
                                     (uint64_t) (uintptr_t) d, "kv host prefix (arena)");   // (P125z2 ring)
                }
            }
            return;
        }
        // A standing prefix must cycle to the superset: the pool's grow's protocol - gate exclusive,
        // device quiet, aliases refreshed, epoch bumped only on a move.
        host_pool_quiesce(p);
        bool moved = false;
        bool lost = false;
        std::vector<uint8_t*> nd(p.per.size(), nullptr);
        for (size_t i = 0; i < p.per.size(); ++i) {
            uint8_t* at = p.base + p.off[i];
            const uint64_t bytes = kv_host_prefix_bytes(target, p.per[i], 4096);
            const size_t was = host_arena().adopted_registered(at);
            const saguaro::mem::HostArena::RangeEnsure r = host_arena().ensure_ahead(at, bytes);
            if (r == saguaro::mem::HostArena::RangeEnsure::lost) lost = true;
            if (r != saguaro::mem::HostArena::RangeEnsure::registered &&
                r != saguaro::mem::HostArena::RangeEnsure::restored)
                continue;   // already / refused: this array's registration stands as it was
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, at, 0) == cudaSuccess && d != nullptr) {
                nd[i] = (uint8_t*) d;
                if (p.d[i] != nullptr && p.d[i] != nd[i]) moved = true;
                if (was > 0 && p.d[i] != nullptr)   // (the cycle killed the old alias: the ring says so)
                    host_ring_record(p, strata::core::host_ring::kUnpin, (uint64_t) (uintptr_t) at, was,
                                     (uint64_t) (uintptr_t) p.d[i], "kv host prefix (arena cycle)");
                va_log_ptr("pin", p.dev, (uint64_t) (uintptr_t) at, bytes, (uint64_t) (uintptr_t) d,
                           "kv host prefix (arena)");
                host_ring_record(p, strata::core::host_ring::kPin, (uint64_t) (uintptr_t) at, bytes,
                                 (uint64_t) (uintptr_t) d, "kv host prefix (arena)");
            }
        }
        if (lost) {
            // The cycle lost the standing prefix and the restore was refused.  With a backed extent the
            // pool's pointers are dead aliases - the pool's own machinery re-registers the backed
            // extent (the walk-down or the backed-0 answer follows, as a refused grow's would).  With
            // none (the ensure ran before the first grow), nothing stands and nothing was ever baked.
            if (p.backed > 0) {
                bool ok2 = false;
                (void) host_prefix_reregister_locked(p, p.backed, ok2, false);
            }
            strata::core::host_backed_publish(p.gate, p.backed * p.page_size);
            strata::core::host_gate_unlock(p.gate, /*bump=*/p.backed > 0);
            return;
        }
        if (moved) {
            for (size_t i = 0; i < p.per.size(); ++i)
                if (nd[i] != nullptr) p.d[i] = nd[i];
            host_apply(p, p.d.data());
        }
        strata::core::host_gate_unlock(p.gate, /*bump=*/moved);
        return;
    }
    // pieces mode: the coverage grows piece by piece (disjoint registrations; no standing alias
    // moves), so no gate and no sync - the arena's pieces join the pool's own from the front.
    // p3-mem-thread-pregrow item 3: THIS is the safe shape, and it runs on the mem worker's thread -
    // the post; the worker runs HostArena::ensure_ahead under the arena's own mutex while the step
    // sub-allocates.  A refused post (queue full, worker stopped) falls back to the inline ensure -
    // today's behaviour exactly - so the step never waits and never loses the registration.  The serve
    // loop is the only poster and the only drainer (MemWorker's rule): this tail runs on it, and
    // p3-pregrow-wiring's step-boundary drain (generate.cpp's slot_admit_fit tail - the sole caller
    // chain, via session_host_arena_ensure) takes the consumption over, superseding this tail's own
    // drain (the stopgap until that drain landed).  The posted jobs' completions are informational
    // here (the fallback is synchronous), and the backlog stays bounded by what was posted since the
    // last boundary.  A new caller of this function must run on the serve loop and drain at its step
    // boundary (MemWorker's rule).
    saguaro::mem::PregrowWiring& pw = pregrow_wiring();
    for (size_t i = 0; i < p.per.size(); ++i) {
        const int64_t want = host_pieces(p, i, pages);
        if (want <= p.pinned[i]) continue;
        if (!pw.post_arena_ensure_range(p.base + p.off[i], (uint64_t) want * kHostPiece, kHostPiece))
            (void) host_arena().ensure_ahead(p.base + p.off[i], (uint64_t) want * kHostPiece, kHostPiece);
    }
}
// P125z2 Part 2: the launch sites' cheap backed check.  TRUE: a host write up to (exclusive) `end_cell` lands
// inside what every array's registration covers now (or the copy is pinned whole: always covered).  FALSE: the
// rows would leave the registration into the still-mmap'd but UNREGISTERED tail - the P125z candidate 2 fault
// (RW:1 past `backed`).  The caller must then SUPPRESS the host write (launch with no host pools); the event
// goes to the ring (silent, one compare and a relaxed load when it passes - no logging, no I/O on a pass).
// Review #11 F5: the failure is LATCHED per pool per epoch.  The check runs once per layer per decode token
// (and per prompt chunk), so recording every failing check - the mode where a copy genuinely runs short is
// exactly the `SAGUARO_KV_HOST_MIB` cap or a refused grow - wrote n_layers events per token: the 512-slot ring
// turned over within a couple of tokens (the reserve/pin/unpin history it exists to keep was gone before
// anything printed it) and every token paid a clock + a thread-id hash + an atomic RMW.  One entry per pool
// per epoch keeps the history, and a still-failing check after the latch is one relaxed load and a compare.
bool qsa_host_write_covers(const QsaState& st, int64_t end_cell) {
    if (st.host_gate == nullptr) return true;
    strata::core::HostGate& g = *st.host_gate;
    if (end_cell <= g.backed.load(std::memory_order_relaxed)) return true;
    const uint64_t ep = strata::core::host_gate_epoch(g);
    uint64_t prev = g.bound_fail_epoch.load(std::memory_order_relaxed);
    if (prev != ep && g.bound_fail_epoch.compare_exchange_strong(prev, ep, std::memory_order_relaxed))
        strata::core::host_ring::record(strata::core::host_ring::kBoundFail, -1, st.host_elastic, ep, 0,
                                        (uint64_t) end_cell, 0,
                                        end_cell > 0 ? "host write past backed: suppressed" : "host write past backed");
    return false;
}
static bool qsa_host_grow_step(const QsaState& st, int64_t cells);
// grow-524k (v1.4.0-beta.15, mortar's grow-ctx: "the K/V staging and the backed context hold 524288 cells, the
// chunk reaches 540672"): a true grow means BACKED for `cells` - the request-start and admission fits back the
// whole prompt with it and the read's loan is laid out from that backing (generate.cpp's solo read: "the fits at
// the request's start backed the whole prompt"; the --batch admission: "the admission's fit backed it for the
// whole prompt").  hang-2111 follow-up 2 bounded each pin to SAGUARO_KV_HOST_PIN_STEP_MIB but returned true after
// ONE step, so a jump past one step's worth stayed short and prefill refused the chunk past it.  The bounded
// steps now repeat until covered (kv_host_covering_grow_pages): each step is still one bounded pin, the pool lock
// and the card's quiet dropped between steps (other threads' windows run there) and each step beats progress.
bool qsa_host_grow(const QsaState& st, int64_t cells) {
    if (st.host_elastic < 0) return true;
    int64_t page_size = 1, max_pages = 1;
    {
        std::lock_guard<std::mutex> lk(g_host_mu);
        const HostPool& p = *g_host_pools[(size_t) st.host_elastic];
        page_size = std::max<int64_t>(p.page_size, 1);
        max_pages = p.pages;
    }
    const int64_t need_pages = kv_host_pages_for(cells, page_size);
    for (int64_t prev = -1;;) {
        if (!qsa_host_grow_step(st, cells)) return false;
        const int64_t now = qsa_host_backed_cells(st) / page_size;
        if (kv_host_grow_covers(now, need_pages, max_pages)) return true;
        if (now <= prev) return false;   // no progress: not covered, never claim it
        prev = now;
    }
}
static bool qsa_host_grow_step(const QsaState& st, int64_t cells) {
    if (st.host_elastic < 0) return true;
    // prefix mode stops the card: the gap between two windows first, then the locks the serving thread wants too
    std::optional<strata::core::QuietDevice> quiet;
    const int pool_dev = host_pool_dev(st);
    const bool moves = host_prefix_mode() && !strata::core::host_backed_covers(st.host_gate, cells);
    if (moves) quiet.emplace(pool_dev);
    std::unique_lock<std::mutex> lk(g_host_mu);
    // (the RAM give-way waits for every card: with none of these held.  The caller owns this state, so its pool stands)
    const auto unlocked = [&](const std::function<uint64_t()>& f) {
        lk.unlock();
        quiet.reset();
        const uint64_t got = f();
        if (moves) quiet.emplace(pool_dev);
        lk.lock();
        return quiet && !quiet->ok() ? 0 : got;
    };
    if (quiet && !quiet->ok()) { g_host_failed = true; return false; }
    HostPool& p = *g_host_pools[(size_t) st.host_elastic];
    const int64_t pages = kv_host_pages_for(cells, p.page_size);
    if (p.prefix) {   // P124e: one registration per array - grow the prefixes, remap, done (the device must be
                      // quiet, and the caller must OWN this state's copy launches: the remap rewrites st.host -
                      // see host_prefix_reregister_locked; serve grows on the session's own admit thread)
        // hang-2111 follow-up 2: bounded step - one call pins at most SAGUARO_KV_HOST_PIN_STEP_MIB of NEW pages
        // (the 12-19 21:10 re-pin registered ~2.5 GiB in one call and stopped the card for 42 s).  The remainder
        // is the next refit's (the read's per-chunk fit, the slot fit's coverage check), so decode runs between them.
        const int64_t target = kv_host_bounded_grow_pages(p.backed, std::min(pages, p.pages), p.pages, p.unit,
                                                          host_pin_step_pages(p));
        if (target <= p.backed) { g_host_failed = false; return true; }
        const uint64_t want = host_prefix_bytes(p, target);
        const uint64_t have = host_prefix_bytes(p, p.backed);
        const bool capped = host_cap() > 0 && g_kv_host_bytes.load() + (want - have) > host_cap();
        // (P124e: room first, not after a refused pin; paul-oom-140b6: a grow the reserve refuses fails here, as a
        //  refused pin - the caller's ram_reclaim gives way and retries)
        const bool room = capped || unlocked([&] { return (uint64_t) (host_make_room(want - have, p.backed > 0) ? 1 : 0); }) != 0;
        if (quiet && !quiet->ok()) { g_host_failed = true; return false; }
        if (!room) { g_host_failed = true; return false; }
        // P125z2 Part 1: take the pool gate EXCLUSIVE before stopping the card - no enqueue that may touch these
        // bytes can start anywhere after this point, and the ones already in the gate leave at the end of their
        // launch (never across a sync), so the device sync below really is the last queued writer.
        if (!capped) host_pool_quiesce(p);   // (the card may be reading the current prefixes: stop it before the remap)
        bool ok = false;
        cudaError_t why = cudaSuccess;   // (P124e nit: the prefix line names the refusal too, as the pieces one does)
        bool alias_moved = false;
        if (!capped) (void) host_prefix_reregister_locked(p, target, ok, true, &why, &alias_moved);
        if (!ok && !capped) {   // the expert RAM tier gives way, then one try more
            // (what still stands is published first: a launch in between writes nothing past it)
            p.gate.backed.store(std::min(p.gate.backed.load(), p.backed * p.page_size), std::memory_order_release);
            strata::core::host_gate_unlock(p.gate, /*bump=*/true);
            const uint64_t gave = unlocked([&] { return host_relief(want - have); });
            // (nothing given, or no quiet moment on the card: the gate alone - a sync then would hold the capture lock
            //  beside a window that spins until the serving thread, which may want that lock, answers it)
            if (gave == 0) strata::core::host_gate_lock(p.gate);
            else host_pool_quiesce(p);
            if (gave > 0) {
                const strata::core::OnDevice on(p.dev);
                (void) host_prefix_reregister_locked(p, target, ok, true, &why, &alias_moved);
            }
        }
        if (!capped) {
            // the new extent is publishable only now (nothing registered is below it that a launch may target),
            // and the epoch bumps only when a device base the kernels hold actually moved: graphs that baked the
            // old alias re-capture, a grow that kept the aliases (flat-VA) leaves them valid.
            // review #12 F3: a widen after a latched bound-fail bumps too (the graphs that baked the suppressed
            // write recapture with it)
            const bool rearm = strata::core::host_backed_publish(p.gate, p.backed * p.page_size);
            if (rearm) host_ring_record(p, strata::core::host_ring::kRearm, 0, 0, 0, "backed widened after a bound-fail");
            strata::core::host_gate_unlock(p.gate, /*bump=*/alias_moved || rearm);
        }
        if (!ok) {
            const std::string err = capped ? std::string("SAGUARO_KV_HOST_MIB reached")
                                           : std::string("RAM or the driver refused: ") + cudaGetErrorString(why);
            g_host_failed = true;
            std::fprintf(stderr, "saguaro: KV streaming: backing more of a host copy failed (%s; %.2f GiB pinned for "
                                 "K/V in all)\n", err.c_str(), (double) g_kv_host_bytes.load() / 1073741824.0);
            return false;
        }
        g_host_failed = false;
        pair_grew(want - have);
        return true;
    }
    // hang-2111 follow-up 2: bounded step - one call pins at most SAGUARO_KV_HOST_PIN_STEP_MIB of NEW pieces.
    // The pieces path registers piece by piece, so capping the ask bounds this call's work directly (the prefix
    // path above caps its target instead); host_pieces rounds the cap up to a whole growth step, so a call always
    // makes a step's progress.  The remainder is the next refit's (the read's per-chunk fit, the slot fit's
    // coverage check), so decode runs between the steps - no new thread.
    const int64_t step_pages = host_pin_step_pages(p);
    const int64_t pin_pages = step_pages > 0
        ? std::min(pages, pieces_backed_cells(p) / p.page_size + step_pages)
        : pages;
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<int64_t> had = p.pinned;   // (a failed step gives back what it pinned, every array)
    {   // (P124e: room first - what this grow will pin, all arrays)
        uint64_t grow = 0;
        for (size_t i = 0; i < p.per.size(); ++i)
            grow += (uint64_t) std::max<int64_t>(0, host_pieces(p, i, pin_pages) - p.pinned[i]) * kHostPiece;
        bool started = false;   // (the load's first step is not gated: the load has its own RAM checks)
        for (size_t i = 0; i < had.size(); ++i) started = started || had[i] > 0;
        const bool room = unlocked([&] { return (uint64_t) (host_make_room(grow, started) ? 1 : 0); }) != 0;
        if (!room) { g_host_failed = true; return false; }   // (paul-oom-140b6: refused under the reserve)
    }
    cudaError_t why = cudaSuccess;               // (P124e nit: the refusal's CUDA string belongs in the log line a
                                                 // manager has to read - not every failure is "RAM or the driver")
    for (int round = 0;; ++round) {
        bool failed = false;
        for (size_t i = 0; i < p.per.size() && !failed; ++i) {
            const int64_t want = host_pieces(p, i, pin_pages);
            while (p.pinned[i] < want) {
                uint8_t* a = p.base + p.off[i] + (uint64_t) p.pinned[i] * kHostPiece;
                void* d = nullptr;
                const bool capped = host_cap() > 0 && g_kv_host_bytes.load() + kHostPiece > host_cap();
                cudaError_t e;
                bool arena_hold = false;   // (p3-host-arena: the arena already holds this piece's registration)
                if (capped || !strata::platform::commit_range(a, kHostPiece)) {
                    e = cudaErrorMemoryAllocation;
                } else if (host_arena_on() && host_arena().is_backed(a, kHostPiece)) {
                    e = cudaSuccess;   // (p3-host-arena item 2: the growth takes the pages WITHOUT
                                       //  registering - the off-step ensure put them ahead (PERF-9))
                    arena_hold = true;
                } else {
                    e = strata::mem_route::routed_cudaHostRegister(a, (size_t) kHostPiece, cudaHostRegisterPortable | cudaHostRegisterMapped);
#if defined(_WIN32)
                    if (e != cudaSuccess) strata::platform::discard_range(a, kHostPiece);   // (nit: the refused piece's commit charge back - the give-back below only walks pinned pieces)
#endif
                }
                const cudaError_t e2 = e == cudaSuccess ? cudaHostGetDevicePointer(&d, a, 0) : e;
                if (e != cudaSuccess || e2 != cudaSuccess || d != (void*) a) {
                    why = e != cudaSuccess ? e : (e2 != cudaSuccess ? e2 : cudaErrorUnknown);   // (d != a: no alias)
                    if (e == cudaSuccess) {
                        (void) cudaHostUnregister(a);   // (the device address is not the host's)
                        if (arena_hold)   // (the bail's unregister killed the arena's registration covering
                            host_arena().forget_registration(p.base + p.off[i]);   //  the piece: the arena must not vouch)
                        va_log("unpin", p.dev, (uint64_t) (uintptr_t) a, kHostPiece, "kv host piece (no alias)");   // (SAGUARO_DEBUG_VA)
                        host_ring_record(p, strata::core::host_ring::kUnpin, (uint64_t) (uintptr_t) a, kHostPiece,
                                         0, "kv host piece (no alias)");   // (P125z2 ring)
                    }
                    (void) cudaGetLastError();
                    failed = true;
                    break;
                }
                ++p.pinned[i];
                g_kv_host_bytes += kHostPiece;
                va_log("pin", p.dev, (uint64_t) (uintptr_t) a, kHostPiece, "kv host piece");   // (SAGUARO_DEBUG_VA)
                host_ring_record(p, strata::core::host_ring::kPin, (uint64_t) (uintptr_t) a, kHostPiece,
                                 (uint64_t) (uintptr_t) a, "kv host piece");   // (P125z2 ring: pieces: d == a)
            }
        }
        if (!failed) {
            if (round > 0 || p.pinned != had)   // (P124e nit: the pieces line carries the grow call's time too - the
                                                // card script's "(..., N ms)" criteria quote it for BOTH modes now)
                std::fprintf(stderr, "saguaro: KV streaming: the host copy backs %lld cells now (%.2f GiB pinned for "
                                     "K/V in all, %lld ms)\n", (long long) (std::min(pin_pages, p.pages) * p.page_size),
                             (double) g_kv_host_bytes.load() / 1073741824.0,
                             (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                                             std::chrono::steady_clock::now() - t0).count());
            // P125z2 Part 2: publish the wider extent AFTER the registrations it describes are in place (release),
            // so a launch that sees it can reach the new bytes.  No exclusive hold and no epoch bump: pieces grow
            // registers new pieces, moves no pointer and unregisters nothing, so no base a kernel holds moved.
            // Review #12 F3: unless a bound-fail is latched at this epoch - graphs captured while it failed baked
            // the suppressed write, so the widen bumps (a short exclusive hold, no device sync: no base moved).
            if (strata::core::host_backed_publish(p.gate, pieces_backed_cells(p))) {
                strata::core::host_gate_lock(p.gate);
                host_ring_record(p, strata::core::host_ring::kRearm, 0, 0, 0, "backed widened after a bound-fail");
                strata::core::host_gate_unlock(p.gate, /*bump=*/true);
            }
            if (host_arena_on())   // (p3-host-arena item 2: the pieces this grow registered - the arena's
                for (size_t i = 0; i < p.per.size(); ++i)   //  prefix follows (max: the pool's pieces and the
                    host_arena().note_registered(p.base + p.off[i], (uint64_t) p.pinned[i] * kHostPiece);   //  arena's are contiguous from the run's base)
            strata::core::progress_beat();   // hang-2111: a finished pieces step beats (the prefix cycle's note)
            g_host_failed = false;
            pair_grew(p.pinned != had ? kHostPiece : 0);
            return true;
        }
        uint64_t need = 0;   // the bytes this grow still wants (what a give-way must free at least)
        for (size_t i = 0; i < p.per.size(); ++i)
            need += (uint64_t) std::max<int64_t>(0, host_pieces(p, i, pin_pages) - p.pinned[i]) * kHostPiece;
        for (size_t j = 0; j < p.per.size(); ++j)
            for (; p.pinned[j] > had[j]; --p.pinned[j]) {
                uint8_t* q = p.base + p.off[j] + (uint64_t) (p.pinned[j] - 1) * kHostPiece;
                (void) cudaHostUnregister(q);
                va_log("unpin", p.dev, (uint64_t) (uintptr_t) q, kHostPiece, "kv host piece (give-back)");   // (SAGUARO_DEBUG_VA)
                strata::platform::discard_range(q, kHostPiece);
                g_kv_host_bytes -= kHostPiece;
            }
        if (host_arena_on())   // (p3-host-arena: the give-back's unpins may have killed arena-held pieces -
            for (size_t j = 0; j < p.per.size(); ++j)   //  the arena must not vouch for what may not stand)
                host_arena().forget_registration(p.base + p.off[j]);
        (void) cudaGetLastError();
        if (round == 0 && unlocked([&] { return host_relief(need); }) > 0) continue;   // the expert tier gave way: try the whole step once more
        const bool capped = host_cap() > 0 && g_kv_host_bytes.load() + kHostPiece > host_cap();
        const std::string err = capped ? std::string("SAGUARO_KV_HOST_MIB reached")
                                       : std::string("RAM or the driver refused: ") + cudaGetErrorString(why);
        g_host_failed = true;
        std::fprintf(stderr, "saguaro: KV streaming: pinning more of a slot's host copy failed (%s; %.2f GiB pinned "
                             "for K/V in all)\n", err.c_str(), (double) g_kv_host_bytes.load() / 1073741824.0);
        return false;
    }
}
// ram-after-long-chat-142 (amd-host-trim-fix): the bounded steps repeat until the ask is covered - the
// grow-524k rule for the grow (qsa_host_grow's loop above), ported to the trim.  A park's trim used to give
// back ONE bounded step and leave the rest to "the next trim" (hang-2111 follow-up 2's note in the step below)
// - but for a parked slot there IS no next trim: elastic_idle skips a slot once its ring is at the keep and
// skips host-only slots outright (generate.cpp's elastic_idle), and every park path fits a state exactly once.
// So a finished long chat's K/V stayed pinned and resident under the ledger's give-back line (mortar's RX 9070
// XT soak: K/V -3.18 GiB, RssAnon flat - docs/research/RAM-AFTER-LONG-CHAT.md).  Each step is still one bounded
// give-back; the pool lock and the card's quiet drop between the steps, so decode runs between them (hang-2111)
// and each finished step beats the watchdog (host_prefix_reregister_locked's progress_beat).  With
// SAGUARO_DEBUG_VA=1 each step also says RssAnon before and after it - the deciding line for the card check.
uint64_t qsa_host_trim(const QsaState& st, int64_t cells) {
    if (st.host_elastic < 0) return 0;
    uint64_t gave = 0;   // (summed under the lock: between two steps another pool may grow the shared count)
    int64_t want = -1;   // the full ask's keep in pages (kv_host_trim_pages at entry; -1: not read yet)
    for (;;) {
        const strata::core::QuietDevice quiet(host_pool_dev(st));   // (before the locks: the serving thread wants them too)
        if (!quiet.ok()) break;
        std::lock_guard<std::mutex> lk(g_host_mu);
        HostPool& p = *g_host_pools[(size_t) st.host_elastic];
        const int64_t pages = kv_host_pages_for(cells, p.page_size);
        if (want < 0) want = kv_host_trim_pages(p.backed, std::min(pages, p.pages), p.unit, p.unit);
        const uint64_t before = g_kv_host_bytes.load();
        const double rss0 = va_debug_on() ? (double) anon_resident_bytes() / 1048576.0 : 0.0;
        bool done = false;
        if (p.prefix) {   // give the prefixes back to the step the conversation still needs (P124e); same ownership
                          // rule as the grow above: park/reset/end run on the thread that launches this state's copies
            // hang-2111 follow-up 2: bounded release - one call gives back at most SAGUARO_KV_HOST_PIN_STEP_MIB
            // (the give-back re-registers the prefix; a whole conversation's worth at once stopped the card just the
            // same).  The remainder goes at the next round of this call's loop, so decode runs between them.
            const int64_t keep = kv_host_bounded_trim_pages(p.backed, std::min(pages, p.pages), p.unit, p.unit,
                                                            host_pin_step_pages(p));
            if (keep >= p.backed) break;   // nothing to give (the ask is at or under the keep): done
            // P125z2 Part 1: exclusive first, then the device sync: no enqueue may reach the bytes being given back,
            // in flight or about to start.  The remap moves (or shortens) the prefix, so the epoch always bumps -
            // graphs baked against the old extent re-capture rather than write past the smaller mapping.
            host_pool_quiesce(p);   // nothing on the card may still read or write the bytes given back
            bool ok = false;
            (void) host_prefix_reregister_locked(p, keep, ok, false);   // a trim is not a growth step (no announce)
            p.gate.backed.store(p.backed * p.page_size, std::memory_order_release);   // the new (smaller) bound
            strata::core::host_gate_unlock(p.gate, /*bump=*/true);
            if (!ok) {   // the smaller prefix was refused: the fallback left the copy standing on MORE pages than the
                         // park needs (or none) - the conversation keeps running, but the room did not come back (nit)
                std::fprintf(stderr, "saguaro: KV streaming: giving K/V pages back failed to re-register the smaller "
                                     "prefix; the copy keeps what it could (%.2f GiB pinned for K/V in all)\n",
                             (double) g_kv_host_bytes.load() / 1073741824.0);
                done = true;
            } else {
                done = p.backed <= want;   // covered: the bounded steps reached the ask's keep
            }
        } else {
            // hang-2111 follow-up 2: bounded release - one call gives back at most SAGUARO_KV_HOST_PIN_STEP_MIB of pieces
            // (the unpins are per-piece, so this bounds the call's work directly; the prefix path above caps its keep
            // instead).  A whole step's worth even when the step is under the growth unit (progress: a trim that gives
            // nothing back re-does the same unregistration for nothing).  The remainder goes at the next round of this
            // call's loop.
            // (Review N1: this is the bounded trim INLINE, not kv_host_bounded_trim_pages's answer - the give-back is
            // not rounded down to whole growth units first.  host_pieces rounds the target up to a whole step
            // (kv_host_pieces, kv_host_growth.hpp), so the unpin target lands where the helper's whole-step rounding
            // lands; the inline form bounds the per-piece unpin loop directly.  tools/test_hang_2111_bounded_steps.py
            // pins this wiring.)
            const int64_t step_pages = host_pin_step_pages(p);
            const int64_t pin_pages = step_pages > 0
                ? std::max(pages, pieces_backed_cells(p) / p.page_size - std::max(step_pages, p.unit))
                : pages;
            bool more = false;
            for (size_t i = 0; i < p.per.size(); ++i) more = more || p.pinned[i] > std::max<int64_t>(1, host_pieces(p, i, pin_pages));
            if (!more) break;   // nothing to give: done
            // P125z2 Part 1: exclusive first (no new enqueue against the pieces being given back), then the device sync
            // drains the queued writers; the pieces' unregistration moves no base, but the range shrinks and the epoch
            // bumps so a replayed graph re-checks its backed bound.
            host_pool_quiesce(p);   // nothing on the card may still read or write the pages given back
            host_unpin_locked(p, pin_pages);
            p.gate.backed.store(pieces_backed_cells(p), std::memory_order_release);
            strata::core::host_gate_unlock(p.gate, /*bump=*/true);
            strata::core::progress_beat();   // hang-2111: a finished give-back step beats (the prefix cycle's note)
            done = pieces_backed_cells(p) / p.page_size <= want;
        }
        gave += before - g_kv_host_bytes.load();
        if (va_debug_on())
            std::fprintf(stderr, "saguaro va: trim step dev %d: RssAnon %.1f -> %.1f MiB, %s (%.2f GiB pinned for "
                                 "K/V in all)\n", p.dev, rss0, (double) anon_resident_bytes() / 1048576.0,
                         done ? "the trim is done" : "another bounded step follows",
                         (double) g_kv_host_bytes.load() / 1073741824.0);
        if (done) break;
        // (the pool lock and the card's quiet drop here - the next bounded step is the next round's, and decode
        //  runs between them, as hang-2111 follow-up 2 requires)
    }
    return gave;
}
uint64_t qsa_host_backed_bytes(const QsaState& st) {
    if (st.host_elastic < 0) return 0;
    std::lock_guard<std::mutex> lk(g_host_mu);
    const HostPool& p = *g_host_pools[(size_t) st.host_elastic];
    if (p.prefix) return host_prefix_bytes(p, p.backed);
    uint64_t n = 0;
    for (const int64_t k : p.pinned) n += (uint64_t) k * kHostPiece;
    return n;
}
bool qsa_host_elastic_prefix() {
    return host_prefix_mode();   // (makes the mode decision on first use, as every other elastic entry does)
}
int64_t qsa_host_backed_cells(const QsaState& st) {
    if (st.host_elastic < 0) return -1;   // pinned whole: there is no "backed so far"
    std::lock_guard<std::mutex> lk(g_host_mu);
    const HostPool& p = *g_host_pools[(size_t) st.host_elastic];
    int64_t pages = p.pages;
    if (p.prefix) pages = p.backed;
    else   // pieces: the run every array has pinned, in whole pages (the arrays grow in lockstep; a failed
           // step rolls them back equal, so the min is what every array backs)
        for (size_t i = 0; i < p.per.size(); ++i)
            pages = std::min(pages, p.per[i] > 0 ? (int64_t) ((uint64_t) p.pinned[i] * kHostPiece / p.per[i]) : (int64_t) 0);
    return pages * p.page_size;
}
int64_t qsa_host_step_cells() {
    return host_step_pages(4) * 4;   // (the streamed copy's page is 4 cells, as qsa_host_grow's `page_size`)
}

namespace {
// ---- the elastic K/V (--kv-grow): one VMM range per state, each pool array at a chunk boundary in it
bool g_kv_elastic = false;
int64_t g_kv_elastic_init = 16384;
struct ElasticPool {
    strata::core::VmmRange range;
    std::vector<uint64_t> off, per_slot;   // each array's offset in the range (whole chunks) and bytes per page slot
    int64_t n_slots = 0, page_size = 0;
};
std::vector<std::unique_ptr<ElasticPool>> g_pools;

int64_t pool_chunks(const ElasticPool& p, size_t a, int64_t slots) {
    const uint64_t G = strata::core::vmm_granularity();
    return (int64_t) (((uint64_t) slots * p.per_slot[a] + G - 1) / G);
}
int64_t pool_slots(const ElasticPool& p, int64_t cells) {
    return std::min<int64_t>(p.n_slots, std::max<int64_t>((cells + p.page_size - 1) / p.page_size, 1));
}
/// Whole page slots every array of the pool has mapped.
int64_t pool_slots_mapped(const ElasticPool& p) {
    const uint64_t G = strata::core::vmm_granularity();
    int64_t slots = p.n_slots;
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = (int64_t) (p.off[a] / G);
        const int64_t end = a + 1 < p.off.size() ? (int64_t) (p.off[a + 1] / G) : p.range.chunks();
        int64_t c = 0;
        while (c0 + c < end && p.range.mapped(c0 + c)) ++c;
        slots = std::min<int64_t>(slots, (int64_t) ((uint64_t) c * G / p.per_slot[a]));
    }
    return slots;
}
bool pool_grow(ElasticPool& p, int64_t cells, const std::function<strata::core::VmmChunk()>& take) {
    const uint64_t G = strata::core::vmm_granularity();
    const int64_t slots = pool_slots(p, cells);
    for (size_t a = 0; a < p.off.size(); ++a) {
        const int64_t c0 = (int64_t) (p.off[a] / G), c1 = c0 + pool_chunks(p, a, slots);
        std::vector<int64_t> fresh;
        for (int64_t c = c0; c < c1; ++c)
            if (!p.range.mapped(c)) fresh.push_back(c);
        if (fresh.empty()) continue;
        if (!p.range.map_range(c0, c1, take)) {
            std::fprintf(stderr, "saguaro: the elastic K/V could not map %zu chunks (the driver has no VRAM left)\n",
                         fresh.size());
            return false;
        }
        // what the chunk held before (another pool's cells, an expert) is not K/V: zeroed, as a new session is
        for (const int64_t c : fresh)
            if (strata::core::legacy_memset(p.range.base() + (uint64_t) c * G, 0, (size_t) G) != cudaSuccess) {   // (capture-safe)
                std::fprintf(stderr, "saguaro: the elastic K/V could not clear a chunk: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return false;
            }
    }
    return true;
}
}  // namespace

void qsa_set_kv_elastic(bool enabled, int64_t init_cells) {
    g_kv_elastic = enabled && strata::core::vmm_available();
    if (init_cells > 0) g_kv_elastic_init = init_cells;
}
bool qsa_kv_elastic() { return g_kv_elastic; }
int64_t qsa_kv_elastic_cells() {
    int64_t cells = std::numeric_limits<int64_t>::max();
    for (const auto& p : g_pools) cells = std::min<int64_t>(cells, pool_slots_mapped(*p) * p->page_size);
    return cells;
}
int64_t qsa_kv_elastic_need(int64_t cells) {
    const uint64_t G = strata::core::vmm_granularity();
    int64_t n = 0;
    for (const auto& p : g_pools) {
        const int64_t slots = pool_slots(*p, cells);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const int64_t c0 = (int64_t) (p->off[a] / G), c1 = c0 + pool_chunks(*p, a, slots);
            for (int64_t c = c0; c < c1; ++c) n += !p->range.mapped(c);
        }
    }
    return n;
}
bool qsa_kv_elastic_grow(int64_t cells, const std::function<strata::core::VmmChunk()>& take) {
    for (auto& p : g_pools)
        if (!pool_grow(*p, cells, take)) return false;
    return strata::core::device_sync() == cudaSuccess;
}
int64_t qsa_kv_elastic_shrink(int64_t cells, const std::function<void(strata::core::VmmChunk)>& give) {
    const uint64_t G = strata::core::vmm_granularity();
    int64_t n = 0;
    for (auto& p : g_pools) {
        const int64_t slots = pool_slots(*p, cells);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const int64_t c0 = (int64_t) (p->off[a] / G), c1 = c0 + pool_chunks(*p, a, slots);
            const int64_t end = a + 1 < p->off.size() ? (int64_t) (p->off[a + 1] / G) : p->range.chunks();
            for (int64_t c = c1; c < end; ++c)
                if (const strata::core::VmmChunk h = p->range.unmap(c)) { give(h); ++n; }
        }
    }
    return n;
}
uint64_t qsa_kv_elastic_mapped_bytes() {
    uint64_t n = 0;
    for (const auto& p : g_pools) n += (uint64_t) p->range.mapped_count() * strata::core::vmm_granularity();
    return n;
}
uint64_t qsa_kv_elastic_full_bytes() {
    uint64_t n = 0;
    for (const auto& p : g_pools) n += (uint64_t) p->range.chunks() * strata::core::vmm_granularity();
    return n;
}
namespace {

/// How one state holds its K/V: `mode` as in QsaState::kv_mode, `slots` VRAM pages of `pages` logical ones.
struct KvPlan {
    int mode = 0;
    int64_t pages = 0, slots = 0, pooled_rows = 0;
};
KvPlan kv_plan(const QsaShapes& s, int64_t max_cells, int64_t ring_cells) {
    KvPlan p;
    p.pages = (max_cells + s.page_size - 1) / s.page_size;
    p.slots = p.pages;
    p.pooled_rows = max_cells / s.idx_block + 2;
    if (g_kv_resident <= 0 || ring_cells < 0) return p;   // ring_cells < 0: always fully resident
    // A/B only: SAGUARO_KV_RING_OFF keeps the drafter fully resident, SAGUARO_KV_MAIN_OFF the main layers
    static const bool ring_off = std::getenv("SAGUARO_KV_RING_OFF") != nullptr;
    static const bool main_off = std::getenv("SAGUARO_KV_MAIN_OFF") != nullptr;
    if (ring_cells > 0 ? ring_off : main_off) return p;
    if (ring_cells > 0) {
        const int64_t r = (ring_cells + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 2; p.slots = r; p.pooled_rows = 2; }   // the drafter has no indexer
    } else {
        const int64_t r = (std::max(g_kv_resident, qsa_kv_resident_min()) + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 1; p.slots = r; }
    }
    return p;
}
uint64_t kv_pool_bytes(const QsaShapes& s, int64_t pages, bool hybrid, bool int8) {
    if (hybrid) {   // K8V4: the INT8 K half (codes + scales) plus the Q4_0 V half (kv_q4.hpp's rotation)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 +
               rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim) + 64;
    }
    if (g_kv_q4) return (uint64_t) pages * s.page_size * strata::kernels::kv_q4_bytes_per_cell(s) + 64;
    return int8 ? (uint64_t) pages * s.page_size * strata::kernels::kv_q8_bytes_per_cell(s) + 64
                : (uint64_t) pages * s.n_head_kv * s.page_size * s.head_dim * 2 * 2;
}
/// Bytes per page slot of each K/V pool array, in the order qsa_state_init assigns them.
std::vector<uint64_t> kv_per_slot(const QsaShapes& s, bool hybrid, bool q4, bool int8) {
    const uint64_t slot_rows = (uint64_t) s.n_head_kv * s.page_size;
    const uint64_t scale_row = (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
    const uint64_t q4_row = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    if (hybrid) return {slot_rows * s.head_dim, slot_rows * scale_row, slot_rows * q4_row};
    if (q4) return {slot_rows * q4_row, slot_rows * q4_row};
    if (int8) return {slot_rows * s.head_dim, slot_rows * s.head_dim, slot_rows * scale_row, slot_rows * scale_row};
    return {slot_rows * s.head_dim * 2, slot_rows * s.head_dim * 2};
}

// ---- the elastic --batch slot sessions (SAGUARO_ELASTIC_SLOTS, qsa_slot_*): a slot state's arrays larger than a chunk
// in a VMM range of its own on its device, backed from that device's slot budget as its conversation grows
struct SlotPool {
    strata::core::VmmRange range;
    std::vector<strata::core::SlotArray> arr;
    int64_t page_size = 0, idx_block = 0;
    // P124e (round 4, manager card test): a FOLLOW pool - the context-scaled arrays of a streamed state whose VRAM
    // follows the conversation (qsa_set_vram_elastic).  Its chunks come from the driver (fresh) and the card's relief,
    // never from the slots' budget, and a trim frees them instead of parking them in it.
    bool follow = false;
};
std::vector<std::unique_ptr<SlotPool>> g_slot_pools;
struct SlotBudget {
    std::vector<strata::core::VmmChunk> free;
    int64_t total = 0, made = 0;   // chunks it holds (made at load + given by the expert cache), and made at load
    cudaStream_t zero = nullptr;   // non-blocking: clearing a new chunk never waits for a window in flight
};
std::map<int, SlotBudget> g_slot_budget;
std::mutex g_slot_mu;

/// Mapped chunks from the start of array a of pool p.
int64_t slot_mapped_prefix(const SlotPool& p, size_t a) {
    const uint64_t G = p.range.granularity();
    const int64_t c0 = (int64_t) (p.arr[a].off / G);
    const int64_t end = a + 1 < p.arr.size() ? (int64_t) (p.arr[a + 1].off / G) : p.range.chunks();
    int64_t c = 0;
    while (c0 + c < end && p.range.mapped(c0 + c)) ++c;
    return c;
}
/// Units of kind `kv` every such array of the pool holds now (`full` when the pool has none of that kind).
int64_t slot_units_mapped(const SlotPool& p, bool kv, int64_t full) {
    int64_t u = full;
    for (size_t a = 0; a < p.arr.size(); ++a)
        if (p.arr[a].kv == kv)
            u = std::min<int64_t>(u, strata::core::slot_units_in(p.arr[a], slot_mapped_prefix(p, a), p.range.granularity()));
    return u;
}
int64_t slot_need_locked(const SlotPool& p, int64_t cells) {
    const uint64_t G = p.range.granularity();
    int64_t n = 0;
    for (const auto& a : p.arr) {
        const int64_t c0 = (int64_t) (a.off / G);
        const int64_t c1 = c0 + strata::core::slot_chunks(a, strata::core::slot_units(a, cells, p.page_size, p.idx_block), G);
        for (int64_t c = c0; c < c1; ++c) n += !p.range.mapped(c);
    }
    return n;
}
}  // namespace

// ---- SAGUARO_KV_RESIDENT_ELASTIC: the elastic resident window (docs/design/kv-vram-elastic.md).  A streamed
// state's K/V pool arrays live in a VmmRange of their own, sized for the window's CEILING (max_slots) and mapped
// for the start step (--kv-resident, the window as today); the residency map's five arrays are over-carved for
// max_slots in the arena (qsa_state_init) and filled (-1 / -1 / 0).  qsa_window_grow / qsa_window_shrink move
// the live slot count (ctl[10]) as the conversation and the giveway band move.  The window is a mode-1 (streamed)
// thing only: the drafter's ring (mode 2) and a context that fits (mode 0) are not it.
namespace {
struct KvWindow {
    strata::core::VmmRange range;
    std::vector<uint64_t> off, per_slot;   // each pool array's offset in the range (whole chunks) and bytes per page slot
    int dev = 0;
    int64_t n_slots = 0;      // the floor / start: what the load maps (== m.n_slots, the window as today)
    int64_t max_slots = 0;    // the ceiling: the reserved addresses
    int64_t live_slots = 0;   // mapped now (the ctl[10] value)
    int64_t page_size = 0;
    int64_t budget_held = 0;  // chunks held from the card's slot budget (a shrink gives those back to it first)
    KvWindowLimits lim;       // the window's shape (start/floor/max/step cells), for the grow/settle targets
};
std::vector<std::unique_ptr<KvWindow>> g_windows;
std::mutex g_win_mu;
// The giveway band's width (bytes) the window's fresh-VRAM cap keeps above the paging floor - generate.cpp sets
// it from the ONE giveway band (gw_lim.band_bytes), so the window, the cache and the slots hysteresis together.
std::atomic<uint64_t> g_win_band_b{512ull << 20};

/// The window's pool-array layout: each array at a chunk boundary of the range, sized for `max_slots` slots.
/// Returns the range's bytes.  (The ElasticPool layout, layer.cpp's mode-0 treatment, extended to the window.)
uint64_t kv_window_layout(KvWindow& w, const std::vector<uint64_t>& per, int64_t max_slots, uint64_t G) {
    w.per_slot = per;
    w.off.clear();
    uint64_t at = 0;
    for (const uint64_t b : per) {
        w.off.push_back(at);
        at += ((uint64_t) max_slots * b + G - 1) / G * G;
    }
    return at;
}
/// Map the START step's chunks - the first `slots` slots of every pool array - zeroed, as a new session is.
/// `slots` <= max_slots.  False: the driver refused (what landed stays landed; the window is then smaller).
bool kv_window_map_start(KvWindow& w, int64_t slots) {
    const uint64_t G = w.range.granularity();
    const strata::core::OnDevice on(w.dev);
    for (size_t a = 0; a < w.off.size(); ++a) {
        const int64_t c0 = (int64_t) (w.off[a] / G);
        const int64_t c1 = c0 + strata::core::kvw_chunks(slots, w.per_slot[a], G);
        std::vector<int64_t> fresh;
        for (int64_t c = c0; c < c1; ++c)
            if (!w.range.mapped(c)) fresh.push_back(c);
        if (fresh.empty()) continue;
        if (!w.range.map_range(c0, c1, [] { return (strata::core::VmmChunk) 0; })) return false;
        for (const int64_t c : fresh)
            if (cudaMemset(w.range.base() + (uint64_t) c * G, 0, (size_t) G) != cudaSuccess) return false;
    }
    return true;
}
/// The window's limits from the load's numbers (the pure helper, kv_resident_elastic.hpp).  page_size is not
/// part of the limits - the caller applies it at kvw_slots (cells -> slots).
KvWindowLimits kv_window_limits(int64_t max_cells) {
    return kvw_limits(qsa_kv_resident(), qsa_kv_resident_min(), max_cells, g_kv_win_cap, g_kv_win_step);
}
}  // namespace

uint64_t qsa_slot_budget_add(int dev, uint64_t bytes) {
    const strata::core::OnDevice on(dev);
    const uint64_t G = strata::core::vmm_granularity(dev);
    if (G == 0) return 0;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotBudget& b = g_slot_budget[dev];
    if (b.zero == nullptr && cudaStreamCreateWithFlags(&b.zero, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        b.zero = nullptr;
        return 0;
    }
    uint64_t made = 0;
    for (; made + G <= bytes; made += G) {
        const strata::core::VmmChunk h = strata::core::vmm_chunk_new(dev);
        if (h == 0) break;
        b.free.push_back(h);
        ++b.total;
        ++b.made;
    }
    return made;
}
void qsa_slot_budget_give(int dev, strata::core::VmmChunk h) {   // (SAGUARO_DEBUG_VA: physical chunks carry no VA -
                                                                  //  they get one where a pool's map_range maps them)
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotBudget& b = g_slot_budget[dev];
    b.free.push_back(h);
    ++b.total;
    va_log("budget+", dev, h, vmm_granularity(dev), "chunk -> slot budget");   // (SAGUARO_DEBUG_VA: handle, no VA yet)
}
int64_t qsa_slot_budget_take(int dev, int64_t n, std::vector<strata::core::VmmChunk>& out) {
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotBudget& b = g_slot_budget[dev];
    int64_t k = 0;
    for (; k < n && !b.free.empty(); ++k) {
        out.push_back(b.free.back());
        b.free.pop_back();
        --b.total;
    }
    if (k > 0) va_log("budget-", dev, 0, (uint64_t) k * vmm_granularity(dev), "slot budget chunks -> grow");   // (SAGUARO_DEBUG_VA)
    return k;
}
int64_t qsa_slot_budget_release(int dev, int64_t n) {
    std::vector<strata::core::VmmChunk> out;
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        SlotBudget& b = g_slot_budget[dev];
        for (; (int64_t) out.size() < n && !b.free.empty(); b.free.pop_back()) out.push_back(b.free.back());
        b.total -= (int64_t) out.size();
        b.made = std::max<int64_t>(0, b.made - (int64_t) out.size());
        if (!out.empty())
            va_log("budget-free", dev, 0, (uint64_t) out.size() * vmm_granularity(dev), "slot budget chunks -> driver");   // (SAGUARO_DEBUG_VA)
    }
    for (const strata::core::VmmChunk h : out) strata::core::vmm_chunk_free(h);
    return (int64_t) out.size();
}
namespace {
std::mutex g_relief_mu;
VramRelief g_relief;
std::mutex g_host_relief_mu;
HostRelief g_host_relief;
}  // namespace
void set_vram_relief(VramRelief f) {
    std::lock_guard<std::mutex> lk(g_relief_mu);
    g_relief = std::move(f);
}
uint64_t vram_relief(int dev, uint64_t bytes) {
    VramRelief f;
    {
        std::lock_guard<std::mutex> lk(g_relief_mu);
        f = g_relief;
    }
    return f ? f(dev, bytes) : 0;
}
// P124e: the same idea for the host's RAM - a K/V grow that RAM refuses asks the give-way hook (set_host_relief in
// generate.cpp), which takes from the evictable consumers, cheapest to refetch first: the park pool's idle blocks
// and the held captures, then the PLE row cache, and only then the resident expert tier from its coldest experts;
// returns the bytes it handed back, 0 when none.  (rc2c-nits-141 B8: the hook grew the pool and the PLE cache since
// P124e - the comment said only the expert tier gave.)
void set_host_relief(HostRelief f) {
    std::lock_guard<std::mutex> lk(g_host_relief_mu);
    g_host_relief = std::move(f);
}
uint64_t host_relief(uint64_t bytes) {
    HostRelief f;
    {
        std::lock_guard<std::mutex> lk(g_host_relief_mu);
        f = g_host_relief;
    }
    return f ? f(bytes) : 0;
}
int64_t qsa_slot_budget_chunks(int dev, int64_t* free, int64_t* made) {
    std::lock_guard<std::mutex> lk(g_slot_mu);
    const SlotBudget& b = g_slot_budget[dev];
    if (free) *free = (int64_t) b.free.size();
    if (made) *made = b.made;
    return b.total;
}
int64_t qsa_slots_need(const std::vector<const QsaState*>& states, int64_t cells) {
    std::lock_guard<std::mutex> lk(g_slot_mu);
    int64_t need = 0;
    for (const QsaState* st : states)
        if (st->slot_elastic >= 0) need += slot_need_locked(*g_slot_pools[(size_t) st->slot_elastic], cells);
    return need;
}
void qsa_slot_budget(int dev, uint64_t& total, uint64_t& free) {
    const uint64_t G = strata::core::vmm_granularity(dev);
    std::lock_guard<std::mutex> lk(g_slot_mu);
    const auto it = g_slot_budget.find(dev);
    total = it == g_slot_budget.end() ? 0 : (uint64_t) it->second.total * G;
    free = it == g_slot_budget.end() ? 0 : (uint64_t) it->second.free.size() * G;
}
namespace {
// P124e (round 4): what a fresh chunk of array `a` of pool `p` must HOLD.  Every new chunk arrives zero-filled
// (a driver's VMM chunk is not guaranteed zero, and the pools have always zeroed explicitly).  A streamed state's
// page table needs -1 ("not resident", exactly what kv_stream_reset writes) and a ring's the formula `block %
// n_slots` - both read by the kernels at any live block index, including ones whose chunk was mapped long after
// the conversation started, so the fill runs on EVERY map path (grow, fresh, follow) for the fresh spans.
// `fresh`: the newly mapped chunk indices inside the array's span.  Synchronous on `cs`.
bool follow_fill_locked(SlotPool& p, size_t ai, const std::vector<int64_t>& fresh, cudaStream_t cs = nullptr) {
    const strata::core::SlotArray& a = p.arr[ai];
    const uint64_t G = p.range.granularity();
    for (const int64_t c : fresh)
        if (cudaMemsetAsync(p.range.base() + (uint64_t) c * G, 0, (size_t) G, cs) != cudaSuccess) return false;
    if (a.fill == strata::core::SlotArray::kSlotFillZero)
        return cs == nullptr || cudaStreamSynchronize(cs) == cudaSuccess;
    // the fresh chunks, consecutive runs of the array's unit span
    for (size_t i = 0; i < fresh.size();) {
        size_t j = i;
        while (j + 1 < fresh.size() && fresh[j + 1] == fresh[j] + 1) ++j;
        const int64_t u0 = (int64_t) ((uint64_t) fresh[i] * G / a.per_unit);
        int64_t u1 = (int64_t) ((uint64_t) (fresh[j] + 1) * G / a.per_unit);
        if (u1 > a.units) u1 = a.units;
        if (u1 > u0 && a.fill == strata::core::SlotArray::kSlotFillPending &&
            cudaMemsetAsync(p.range.base() + a.off + (uint64_t) u0 * a.per_unit, 0xFF,
                            (size_t) (u1 - u0) * a.per_unit, cs) != cudaSuccess)
            return false;
        if (u1 > u0 && a.fill == strata::core::SlotArray::kSlotFillRing) {
            // the ring formula is a kernel: the zeroing above must have landed first (same stream, in order)
            strata::kernels::kv_ring_fill((int32_t*) (p.range.base() + a.off), u0, u1, a.ring_slots, cs);
        }
        i = j + 1;
    }
    return cs == nullptr || cudaStreamSynchronize(cs) == cudaSuccess;
}
}  // namespace

bool qsa_slots_grow_fresh(const QsaState& st, int64_t cells) {
    if (st.slot_elastic < 0) return true;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotPool& p = *g_slot_pools[(size_t) st.slot_elastic];
    const uint64_t G = p.range.granularity();
    const int dev = p.range.device();
    const strata::core::OnDevice on(dev);
    for (size_t ai = 0; ai < p.arr.size(); ++ai) {
        const auto& a = p.arr[ai];
        const int64_t c0 = (int64_t) (a.off / G);
        const int64_t c1 = c0 + strata::core::slot_chunks(a, strata::core::slot_units(a, cells, p.page_size, p.idx_block), G);
        std::vector<int64_t> fresh;
        for (int64_t c = c0; c < c1; ++c)
            if (!p.range.mapped(c)) fresh.push_back(c);
        if (fresh.empty()) continue;
        if (!p.range.map_range(c0, c1, [dev] { return strata::core::vmm_chunk_new(dev); })) return false;
        if (!follow_fill_locked(p, ai, fresh)) return false;
    }
    return true;
}
bool qsa_slots_grow(const std::vector<const QsaState*>& states, int64_t cells) {
    std::lock_guard<std::mutex> lk(g_slot_mu);
    int dev = -1;
    int64_t need = 0;
    for (const QsaState* st : states) {
        if (st->slot_elastic < 0) continue;
        const SlotPool& p = *g_slot_pools[(size_t) st->slot_elastic];
        dev = p.range.device();
        need += slot_need_locked(p, cells);
    }
    if (need == 0) return true;
    SlotBudget& b = g_slot_budget[dev];
    if ((int64_t) b.free.size() < need || b.zero == nullptr) return false;   // all or nothing: the budget is short
    const strata::core::OnDevice on(dev);
    for (const QsaState* st : states) {
        if (st->slot_elastic < 0) continue;
        SlotPool& p = *g_slot_pools[(size_t) st->slot_elastic];
        const uint64_t G = p.range.granularity();
        for (size_t ai = 0; ai < p.arr.size(); ++ai) {
            const auto& a = p.arr[ai];
            const int64_t c0 = (int64_t) (a.off / G);
            const int64_t c1 = c0 + strata::core::slot_chunks(a, strata::core::slot_units(a, cells, p.page_size, p.idx_block), G);
            std::vector<int64_t> fresh;
            for (int64_t c = c0; c < c1; ++c)
                if (!p.range.mapped(c)) fresh.push_back(c);
            if (fresh.empty()) continue;
            if (!p.range.map_range(c0, c1, [&b] {
                    if (b.free.empty()) return (strata::core::VmmChunk) 0;
                    const strata::core::VmmChunk h = b.free.back();
                    b.free.pop_back();
                    return h;
                })) {
                std::fprintf(stderr, "saguaro: elastic slots: mapping %zu chunks on CUDA%d failed: %s\n", fresh.size(), dev,
                             strata::core::vmm_last_error());   // P124e round 6: the driver's words, never "no error"
                for (const int64_t c : fresh)   // never mapped and not cleared
                    if (const strata::core::VmmChunk h = p.range.unmap(c)) b.free.push_back(h);
                return false;
            }
            // a chunk taken back from another slot still holds that slot's cells: zeroed, as a new session is
            // (and a page table's fresh run filled: -1, or the ring formula - P124e)
            if (!follow_fill_locked(p, ai, fresh, b.zero)) {
                std::fprintf(stderr, "saguaro: elastic slots: clearing a chunk failed: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return false;
            }
        }
    }
    return true;
}
int64_t qsa_slot_trim(const QsaState& st, int64_t cells) {
    if (st.slot_elastic < 0) return 0;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotPool& p = *g_slot_pools[(size_t) st.slot_elastic];
    SlotBudget& b = g_slot_budget[p.range.device()];
    const uint64_t G = p.range.granularity();
    int64_t n = 0;
    for (size_t a = 0; a < p.arr.size(); ++a) {
        const int64_t c0 = (int64_t) (p.arr[a].off / G);
        const int64_t c1 = c0 + strata::core::slot_chunks(p.arr[a], strata::core::slot_units(p.arr[a], cells, p.page_size, p.idx_block), G);
        const int64_t end = a + 1 < p.arr.size() ? (int64_t) (p.arr[a + 1].off / G) : p.range.chunks();
        for (int64_t c = c1; c < end; ++c)
            if (const strata::core::VmmChunk h = p.range.unmap(c)) {
                // a follow pool's chunk is the driver's, not the slots' budget: give it straight back (P124e)
                if (p.follow) strata::core::vmm_chunk_free(h);
                else b.free.push_back(h);
                ++n;
            }
    }
    return n;
}
int64_t qsa_slot_rest(const QsaState& st) {
    if (st.slot_elastic < 0 || st.kv_mode == 0) return 0;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotPool& p = *g_slot_pools[(size_t) st.slot_elastic];
    if (p.follow) return 0;
    SlotBudget& b = g_slot_budget[p.range.device()];
    const uint64_t G = p.range.granularity();
    int64_t n = 0;
    for (size_t a = 0; a < p.arr.size(); ++a) {
        if (!p.arr[a].kv || p.arr[a].fill != strata::core::SlotArray::kSlotFillZero) continue;
        const int64_t c0 = (int64_t) (p.arr[a].off / G) + 1;   // (its first chunk stays: position 0 is always backed)
        const int64_t end = a + 1 < p.arr.size() ? (int64_t) (p.arr[a + 1].off / G) : p.range.chunks();
        for (int64_t c = c0; c < end; ++c)
            if (const strata::core::VmmChunk h = p.range.unmap(c)) { b.free.push_back(h); ++n; }
    }
    return n;
}
uint64_t qsa_slot_backed_bytes(const QsaState& st) {
    if (st.slot_elastic < 0) return 0;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    const SlotPool& p = *g_slot_pools[(size_t) st.slot_elastic];
    return (uint64_t) p.range.mapped_count() * p.range.granularity();
}
uint64_t qsa_slot_reserved_bytes(const QsaState& st) {
    if (st.slot_elastic < 0) return 0;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    const SlotPool& p = *g_slot_pools[(size_t) st.slot_elastic];
    return (uint64_t) p.range.chunks() * p.range.granularity();
}

// ---- P124e (round 4, manager card test): THE VRAM HALF OF THE HOST-ELASTIC RULE (see qsa_set_vram_elastic).
namespace {
// Every array a follow pool tracks for "backed cells": the pooled rows and the page table.  (The K/V ring arrays,
// when the same state also runs under SAGUARO_ELASTIC_SLOTS, stay budget-grown as before and are not counted.)
bool follow_array(const strata::core::SlotArray& a) { return !a.kv || a.fill != 0; }
int64_t follow_units_cells(const SlotPool& p, const strata::core::SlotArray& a, int64_t units) {
    if (units <= 0) return 0;
    // P124e (round 9, manager card): the pooled-rows answer is the EXACT inverse of the need's `cells / idx_block +
    // 2` (slot_sizing.hpp): U units index every cell c with c / idx_block + 2 <= U, i.e. c <= (U-1) * idx_block - 1.
    // The old (U-2) * idx_block under-reported a mapped row's last block by idx_block - 1 cells - enough for the
    // read's piece loop to refuse cells the request-start fit had just backed, and for the gate to name a cell
    // lower than the grow had promised.
    return a.kv ? std::min<int64_t>(units, a.units) * p.page_size      // the page table: units are pages
                : (units - 1) * p.idx_block - 1;                       // pooled rows: row r holds cells < (r+1) * 4
}
// The start every conversation holds at load: the host copies' step (SAGUARO_KV_HOST_STEP, 32768 cells by default).
int64_t follow_start_cells() {
    const int64_t s = qsa_host_step_cells();
    return s > 0 ? s : 32768;
}
// Chunks every follow array still lacks for `cells` cells.  With the pool's lock held.
int64_t follow_need_locked(SlotPool& p, int64_t cells) {
    const uint64_t G = p.range.granularity();
    int64_t need = 0;
    for (size_t ai = 0; ai < p.arr.size(); ++ai) {
        if (!follow_array(p.arr[ai])) continue;
        const auto& a = p.arr[ai];
        const int64_t c0 = (int64_t) (a.off / G);
        const int64_t c1 = c0 + strata::core::slot_chunks(a, strata::core::slot_units(a, cells, p.page_size, p.idx_block), G);
        for (int64_t c = c0; c < c1; ++c) need += !p.range.mapped(c);
    }
    return need;
}
// The grow's failure line (P124e round 6, manager card): what the driver's call actually returned (vmm_last_error -
// a driver-API refusal leaves cudaGetLastError() clean, which is how "could not be mapped: no error" was born),
// which allocation, how much was asked, how much VRAM the card has free NOW, and whether the expert cache was
// asked to give way and what it gave.  The device must be current for the free-memory read (the callers hold
// their `OnDevice`).
void report_vmm_grow_failure(int dev, const char* what, int64_t chunks, uint64_t G,
                             const strata::core::VmmRoomStat& room) {
    uint64_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); fb = tb = 0; }
    const std::string line = strata::core::vmm_grow_failure_text(dev, what, strata::core::vmm_last_error(), chunks, G,
                                                                 fb, tb, room.relief_ask, room.relief_got);
    std::fprintf(stderr, "saguaro: %s\n", line.c_str());
}
// Maps the chunks `cells` cells need in every follow array and fills them (-1 / the ring formula).  With the
// pool's lock held - and NEVER the relief caller: the relief hook runs on a thread that takes this very lock
// through the slot budget, so the room is TAKEN OUTSIDE the lock first (`follow_room`), and every chunk this
// maps comes from `got`, already in hand (P124e round 6: the cache has given way before the map is tried).
// false: the driver refused (what landed stays landed - a page table never reads past its live blocks, so half
// a grow is harmless; nothing is stepped down).  `room` says what the relief was asked and what it gave - the
// failure line names it (P124e round 6: never "no error").
bool follow_map_locked(SlotPool& p, int64_t cells, std::vector<strata::core::VmmChunk>& got,
                       const strata::core::VmmRoomStat& room) {
    const uint64_t G = p.range.granularity();
    const int dev = p.range.device();
    const strata::core::OnDevice on(dev);
    size_t gi = 0;
    for (size_t ai = 0; ai < p.arr.size(); ++ai) {
        if (!follow_array(p.arr[ai])) continue;
        const auto& a = p.arr[ai];
        const int64_t c0 = (int64_t) (a.off / G);
        const int64_t c1 = c0 + strata::core::slot_chunks(a, strata::core::slot_units(a, cells, p.page_size, p.idx_block), G);
        std::vector<int64_t> fresh;
        for (int64_t c = c0; c < c1; ++c)
            if (!p.range.mapped(c)) fresh.push_back(c);
        if (fresh.empty()) continue;
        // P124y: take_grown_chunk removes a handed chunk from `got`, so the caller's "what the map did
        // not take" release loop (and this failure loop) never re-releases a handle the range holds.
        if (!p.range.map_range(c0, c1, [&] { return strata::core::take_grown_chunk(got, gi); })) {
            report_vmm_grow_failure(dev, "mapped", (int64_t) fresh.size(), G, room);
            for (const int64_t c : fresh)   // what the probe promised but the map still could not take
                if (const strata::core::VmmChunk h = p.range.unmap(c)) strata::core::vmm_chunk_free(h);
            return false;
        }
        if (!follow_fill_locked(p, ai, fresh, nullptr)) {
            std::fprintf(stderr, "saguaro: filling the context's device state failed on CUDA%d\n", dev);
            return false;
        }
    }
    return true;
}
// The room a grow needs, TAKEN and HELD before the mapping is tried (P124e round 6, manager card - the card's
// order, in vmm_grow.hpp).  Probing one chunk at a time (make, free, make, ...) proved only that ONE chunk fits
// at a time: with the card nearly full it promised GiBs it did not have, never asked the relief for room (a
// single chunk always fit), and the map then failed mid-run - the 546K conversation, "could not be mapped: no
// error".  Now every chunk is in hand before the map starts, and the driver's first refusal asks the card's
// relief ONCE for the whole remaining shortfall (the expert cache's coldest residents first, the plan's
// take-from-experts in VRAM).  NO layer lock may be held: the relief's give path takes the slot budget's lock.
// false: the room never arrived; `got` holds the chunks made anyway (the caller frees them) and `st` says what
// was asked and given, for the failure line.
bool follow_room(int dev, int64_t n, uint64_t G, bool may_relief, std::vector<strata::core::VmmChunk>& got,
                 strata::core::VmmRoomStat& st) {
    const strata::core::OnDevice on(dev);
    return strata::core::vmm_grow_room(
        n, G, [&] { return (strata::core::GrowChunk) strata::core::vmm_chunk_new(dev); },
        [&](uint64_t bytes) { return vram_relief(dev, bytes); }, may_relief, got, st);
}
}  // namespace

// The grow, in its three steps (measure - take the room + relief, lock-free - map), so no lock is carried into
// the relief, and the relief has run before the map is tried (P124e round 6).
bool qsa_follow_grow_at(const QsaState& st, int64_t cells) {
    if (st.follow_elastic < 0 || !g_follow_live.load()) return true;
    int64_t need = 0;
    uint64_t G = 0;
    int dev = -1;
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        SlotPool& p = *g_slot_pools[(size_t) st.follow_elastic];
        if (!p.follow) return true;
        need = follow_need_locked(p, cells);
        G = p.range.granularity();
        dev = p.range.device();
    }
    if (need == 0) {
        g_dev_failed.store(false);
        return true;
    }
    // P124e (round 6, manager card): the chunks are TAKEN and HELD first - the expert cache gives way (coldest
    // first) at the driver's first refusal, for the whole shortfall - and only then is the map tried.  A room
    // that never arrives says so here (it said nothing at all before), and the caller's ERR says VRAM, not RAM.
    std::vector<strata::core::VmmChunk> got;
    strata::core::VmmRoomStat room;
    if (!follow_room(dev, need, G, true, got, room)) {
        const strata::core::OnDevice on(dev);
        report_vmm_grow_failure(dev, "grown", need, G, room);
        for (const strata::core::VmmChunk h : got) strata::core::vmm_chunk_free(h);
        g_dev_failed.store(true);
        return false;
    }
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotPool& p = *g_slot_pools[(size_t) st.follow_elastic];
    const bool ok = p.follow && follow_map_locked(p, cells, got, room);
    for (const strata::core::VmmChunk h : got) strata::core::vmm_chunk_free(h);   // (what the map never took)
    g_dev_failed.store(!ok);
    return ok;
}

bool qsa_vram_follow_wanted() {
#ifndef _WIN32
    // the host half on (the same rule, the same growth driver), KV streaming (the ring is what makes the context
    // arrays the only context-scaled ones left), and a card that does virtual memory
    return g_follow_live && g_vram_follow && g_kv_resident > 0 && host_elastic_on() && strata::core::vmm_available();
#else
    return false;
#endif
}
void qsa_vram_follow_off() { g_follow_live.store(false); }   // (the pools stay as they are: what is backed stays backed)
const char* qsa_vram_follow_why() {
    // P124e (round 5, manager card): the same conditions qsa_vram_follow_wanted checks, in words, first refusal first.
#ifndef _WIN32
    if (!g_follow_live.load())
        return "the load decided the card's expert cache cannot give room (the context state was backed whole)";
    if (!g_vram_follow) return "SAGUARO_KV_VRAM_ELASTIC=0, or not --serve";
    if (g_kv_resident <= 0) return "no KV streaming (--kv-resident keeps everything in VRAM)";
    if (!host_elastic_on()) return "the host copies are not elastic (SAGUARO_KV_HOST_ELASTIC=0, or the card cannot use a registered page's address)";
    if (!strata::core::vmm_available()) return strata::core::vmm_reason();
    return nullptr;
#else
    return "Windows (the VRAM half needs virtual memory, not ported there yet; the host half is)";
#endif
}
bool qsa_vram_follow_active() {
    if (!g_follow_live.load()) return false;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    for (const auto& p : g_slot_pools)
        if (p->follow) return true;
    return false;
}
bool qsa_state_follow(const QsaState& st) {
    if (st.follow_elastic < 0) return false;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    return g_slot_pools[(size_t) st.follow_elastic]->follow && g_follow_live.load();
}
// P124e: how far a streamed state's page table may be WRITTEN now (a follow pool's is -1-filled chunk by chunk;
// kv_stream_reset must not touch the unmapped tail).  All of it for a carved table.
int64_t qsa_table_backed_pages(const QsaState& st) {
    if (st.follow_elastic < 0) return st.n_pages;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    const SlotPool& p = *g_slot_pools[(size_t) st.follow_elastic];
    int64_t lim = st.n_pages;
    for (size_t ai = 0; ai < p.arr.size(); ++ai)
        if (p.arr[ai].kv && p.arr[ai].fill != 0)
            lim = std::min(lim, strata::core::slot_units_in(p.arr[ai], slot_mapped_prefix(p, ai),
                                                            p.range.granularity()));
    return lim;
}
int64_t qsa_follow_backed_cells(const QsaState& st) {
    if (st.follow_elastic < 0 || !g_follow_live.load()) return std::numeric_limits<int64_t>::max();
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotPool& p = *g_slot_pools[(size_t) st.follow_elastic];
    if (!p.follow) return std::numeric_limits<int64_t>::max();
    int64_t n = std::numeric_limits<int64_t>::max();
    for (size_t ai = 0; ai < p.arr.size(); ++ai) {
        if (!follow_array(p.arr[ai])) continue;
        n = std::min(n, follow_units_cells(p, p.arr[ai],
                                           strata::core::slot_units_in(p.arr[ai], slot_mapped_prefix(p, ai),
                                                                       p.range.granularity())));
    }
    return n;
}
bool qsa_follow_grow(const QsaState& st, int64_t cells) {
    return qsa_follow_grow_at(st, std::max<int64_t>(cells, follow_start_cells()));
}
bool qsa_follow_start(const QsaState& st) {   // (init: the driver's own room, no relief asked - none is installed yet)
    if (st.follow_elastic < 0) return true;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotPool& p = *g_slot_pools[(size_t) st.follow_elastic];
    std::vector<strata::core::VmmChunk> none;   // (the load's start step maps the driver's fresh chunks, as ever)
    return follow_map_locked(p, follow_start_cells(), none, strata::core::VmmRoomStat());
}
uint64_t qsa_follow_trim(const QsaState& st, int64_t cells) {
    if (st.follow_elastic < 0 || !g_follow_live.load()) return 0;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotPool& p = *g_slot_pools[(size_t) st.follow_elastic];
    if (!p.follow) return 0;
    const int64_t keep = std::max<int64_t>(cells, follow_start_cells());
    const uint64_t G = p.range.granularity();
    const strata::core::OnDevice on(p.range.device());
    uint64_t freed = 0;
    for (size_t ai = 0; ai < p.arr.size(); ++ai) {
        if (!follow_array(p.arr[ai])) continue;
        const auto& a = p.arr[ai];
        const int64_t c0 = (int64_t) (a.off / G);
        const int64_t c1 = c0 + strata::core::slot_chunks(a, strata::core::slot_units(a, keep, p.page_size, p.idx_block), G);
        const int64_t end = ai + 1 < p.arr.size() ? (int64_t) (p.arr[ai + 1].off / G) : p.range.chunks();
        for (int64_t c = c1; c < end; ++c)
            if (const strata::core::VmmChunk h = p.range.unmap(c)) {
                strata::core::vmm_chunk_free(h);
                freed += G;
            }
    }
    return freed;
}
bool qsa_follow_back_whole(const QsaState& st) {
    if (st.follow_elastic < 0) return true;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    SlotPool& p = *g_slot_pools[(size_t) st.follow_elastic];
    std::vector<strata::core::VmmChunk> none;   // (the fallback takes the driver's chunks itself, as it always did)
    return !p.follow || follow_map_locked(p, st.max_cells, none, strata::core::VmmRoomStat());
}
bool qsa_dev_pin_failed() { return g_dev_failed.load(); }
uint64_t qsa_follow_reserved_bytes(const QsaState& st) {
    if (st.follow_elastic < 0) return 0;
    std::lock_guard<std::mutex> lk(g_slot_mu);
    const SlotPool& p = *g_slot_pools[(size_t) st.follow_elastic];
    if (!p.follow) return 0;
    uint64_t n = 0;
    for (const auto& a : p.arr)
        if (follow_array(a)) n += (uint64_t) a.units * a.per_unit;
    return n;
}
uint64_t qsa_follow_backed_bytes() {
    std::lock_guard<std::mutex> lk(g_slot_mu);
    const uint64_t G = strata::core::vmm_granularity();
    uint64_t n = 0;
    for (const auto& p : g_slot_pools) {
        if (!p->follow) continue;
        for (size_t ai = 0; ai < p->arr.size(); ++ai) {
            if (!follow_array(p->arr[ai])) continue;
            n += (uint64_t) slot_mapped_prefix(*p, ai) * (p->range.granularity() ? p->range.granularity() : G);
        }
    }
    return n;
}

// The session's block-score scratch (`cell_scores`, one fp32 per cell of the selection): with the follow rule it
// lives in a VMM range of its own instead of the buffers arena.  P124e (round 4, manager card test): it is the
// fourth --max-context-scaled device allocation of a session (1 MiB at 262144, 4 MiB at 1048576 - per full
// session).  The kernels touch cells below the live count only (qsa_index_kernel's `b > n_bid` return, the
// selection writers' `b0 + j < n_bid` guards), so an unmapped tail is never read; it is scratch - nothing to fill.
namespace {
struct ScoresPool {
    strata::core::VmmRange range;
    int64_t unit = 4;   // bytes per cell
};
std::vector<std::unique_ptr<ScoresPool>> g_scores_pools;
std::mutex g_scores_mu;
// Maps the scratch's first `cells`-worth of chunks from `got` - the chunks follow_room took and held BEFORE the
// map is tried (P124e round 6).  With the scratch's lock held; `room` is for the failure line.
bool scores_grow_locked(ScoresPool& sp, int64_t cells, std::vector<strata::core::VmmChunk>& got,
                        const strata::core::VmmRoomStat& room) {
    const uint64_t G = sp.range.granularity();
    const strata::core::OnDevice on(sp.range.device());
    const int64_t c1 = (int64_t) (((uint64_t) std::max<int64_t>(cells, 1) * sp.unit + G - 1) / G);
    int64_t fresh = 0;
    for (int64_t c = 0; c < c1; ++c) fresh += !sp.range.mapped(c);
    size_t gi = 0;
    if (!sp.range.map_range(0, c1, [&] { return strata::core::take_grown_chunk(got, gi); })) {   // P124y: hand the taken chunks over (see follow_map_locked)
        report_vmm_grow_failure(sp.range.device(), "mapped", fresh, G, room);   // P124e round 6: named, not silence
        g_dev_failed.store(true);
        return false;
    }
    g_dev_failed.store(false);
    return true;
}
// Chunks the scratch still lacks for `cells` (the room probed OUTSIDE the lock, as the follow pools' - the relief
// hook runs threads that take the slot budget's lock, and the give path can end up here).
int64_t scores_need_locked(const ScoresPool& sp, int64_t cells) {
    const uint64_t G = sp.range.granularity();
    const int64_t c1 = (int64_t) (((uint64_t) std::max<int64_t>(cells, 1) * sp.unit + G - 1) / G);
    int64_t need = 0;
    for (int64_t c = 0; c < c1; ++c) need += !sp.range.mapped(c);
    return need;
}
}  // namespace

// ---- SAGUARO_KV_RESIDENT_ELASTIC: the resident window's GROW (docs/design/kv-vram-elastic.md 3.4).  The window
// grows into free VRAM and gives it back; the grow is the "into" half.  The chunks a grow needs are TAKEN and HELD
// before any mapping is tried (vmm_grow.hpp's order - the room first, the map only with the room in hand), from the
// design's sources in order: the card's slot budget's spare, fresh VRAM while free stays above the paging floor +
// the giveway band, then the card's relief (the expert cache's give path) at the first refusal.  ctl[10] is written
// AFTER the chunks are mapped (design 3.2).  The grow is SOFT: a refusal leaves the window as it is - the
// conversation decodes with the window it has, exactly as today (design 3.6: the correctness arrays are backed
// first, the window is performance).
void qsa_set_kv_window_band(uint64_t band_bytes) { g_win_band_b.store(band_bytes, std::memory_order_relaxed); }

int64_t qsa_window_live_cells(const QsaState& st) {
    if (st.win_elastic < 0) return -1;
    std::lock_guard<std::mutex> lk(g_win_mu);
    const KvWindow& w = *g_windows[(size_t) st.win_elastic];
    return w.live_slots * w.page_size;
}

bool qsa_window_grow_at(const QsaState& st, int64_t target_cells, int64_t fresh_cap_chunks) {
    if (st.win_elastic < 0) return true;
    int64_t target_slots = 0, live_slots = 0, page_size = 0;
    uint64_t G = 0;
    int dev = -1;
    std::vector<uint64_t> per;
    {
        std::lock_guard<std::mutex> lk(g_win_mu);
        const KvWindow& w = *g_windows[(size_t) st.win_elastic];
        G = w.range.granularity();
        if (G == 0) return true;
        dev = w.dev;
        per = w.per_slot;
        page_size = w.page_size;
        live_slots = w.live_slots;
        target_slots = std::min<int64_t>(w.max_slots, kvw_slots(target_cells, page_size));
        target_slots = std::max<int64_t>(target_slots, live_slots);   // a grow never shrinks
    }
    if (target_slots <= live_slots) return true;
    int64_t need = 0;
    for (const uint64_t b : per) need += kvw_grow_chunks(live_slots, target_slots, b, G);
    if (need == 0) return true;   // the tail chunk already holds the target's slots
    // The room, taken and held BEFORE the map - NO layer lock is carried into it (the relief's give path takes the
    // slot budget's lock; vmm_grow.hpp's order).  The budget's spare first, then fresh VRAM while free stays above
    // the floor + band, then the relief (the cache's give) at the first refusal.
    const strata::core::OnDevice on(dev);
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    int64_t fresh_left = fresh_cap_chunks;
    if (fresh_left < 0) {   // auto: fresh while free stays above the paging floor + the band
        const uint64_t keep = ((uint64_t) strata::core::vram::safe_floor_mib() << 20) +
                              g_win_band_b.load(std::memory_order_relaxed);
        fresh_left = fb > keep ? (int64_t) ((fb - keep) / G) : 0;
    }
    bool relief_asked = false;
    std::vector<strata::core::VmmChunk> got;
    strata::core::VmmRoomStat room;
    int64_t from_pool = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok_room = strata::core::vmm_grow_room_pooled(
        need, G,
        [&](int64_t want, std::vector<strata::core::VmmChunk>& out) {
            return strata::core::qsa_slot_budget_take(dev, want, out);
        },
        [&] {
            const bool pre = !relief_asked;
            if (pre && fresh_left <= 0) return (strata::core::VmmChunk) 0;   // the fresh cap: refuse until the relief is asked
            const strata::core::VmmChunk h = strata::core::vmm_chunk_new(dev);
            if (h != 0 && pre) --fresh_left;
            return h;
        },
        [&](uint64_t bytes) { relief_asked = true; return vram_relief(dev, bytes); },
        true, got, room, &from_pool);
    if (!ok_room) {
        for (size_t i = 0; i < got.size(); ++i) {
            if ((int64_t) i < from_pool) strata::core::qsa_slot_budget_give(dev, got[i]);
            else strata::core::vmm_chunk_free(got[i]);
        }
        return false;   // soft: the window stays as it is
    }
    size_t gi = 0;
    bool mapped = true;
    std::vector<strata::core::VmmChunk> refused;   // the refused array's unmapped chunks, given back below OUTSIDE
    int64_t refused_budget = 0;                    // the window lock - the budget's free list first, the rest to
    {                                              // the driver (qsa_slots_grow's rule; the leaf rule's order)
        std::lock_guard<std::mutex> lk(g_win_mu);
        KvWindow& w = *g_windows[(size_t) st.win_elastic];
        const strata::core::OnDevice on2(dev);
        for (size_t a = 0; a < w.off.size() && mapped; ++a) {
            const int64_t c0 = (int64_t) (w.off[a] / G);
            const int64_t c1 = c0 + kvw_chunks(target_slots, per[a], G);
            std::vector<int64_t> fresh;
            for (int64_t c = c0; c < c1; ++c)
                if (!w.range.mapped(c)) fresh.push_back(c);
            if (fresh.empty()) continue;
            // The map takes got's chunks in order, so the chunks it mapped are got's front ones at these
            // positions: the first min(from_pool, ...) of them are the budget's - on a refusal those go back to
            // the budget's free list, not to the driver (the budget's capacity must not leak on a refused map;
            // qsa_slots_grow's rule, and the leftover loop below's).  (The one chunk map_range itself refused -
            // its take's handle, a map of an already-created chunk failing - the driver has back already; at
            // most one per failed grow, and the VA is reserved whole, so this is the rarest of the rare.)
            const int64_t gi0 = (int64_t) gi;
            if (!w.range.map_range(c0, c1, [&] { return strata::core::take_grown_chunk(got, gi); })) {
                int64_t m = 0;
                for (const int64_t c : fresh) m += w.range.mapped(c) ? 1 : 0;
                refused_budget = std::max<int64_t>(0, std::min(from_pool, gi0 + m) - gi0);
                for (const int64_t c : fresh)   // what landed stays landed; the refused array's fresh is given back
                    if (const strata::core::VmmChunk h = w.range.unmap(c)) refused.push_back(h);
                mapped = false;
                break;
            }
            for (const int64_t c : fresh) {   // a chunk that held another customer's cells is zeroed, as a new session is
                if (cudaMemsetAsync(w.range.base() + (uint64_t) c * G, 0, (size_t) G, nullptr) != cudaSuccess) {
                    (void) cudaGetLastError();
                    refused_budget = std::max<int64_t>(0, std::min(from_pool, (int64_t) gi) - gi0);
                    for (const int64_t cc : fresh)
                        if (const strata::core::VmmChunk h = w.range.unmap(cc)) refused.push_back(h);
                    mapped = false;
                    break;
                }
            }
        }
        if (mapped) {
            // ctl[10] up, AFTER the chunks are mapped (design 3.2): one 4-byte copy on a quiet card.  A failure here
            // is not fatal (the kernels fall back to m.n_slots) but is said.
            const int32_t live = (int32_t) target_slots;
            if (strata::core::legacy_copy(st.map.ctl + strata::kernels::kKvCtlLiveSlots, &live, 4, cudaMemcpyHostToDevice) !=
                cudaSuccess) {   // (capture-safe: a host fit beside the serving thread's window captures)
                (void) cudaGetLastError();
                std::fprintf(stderr, "saguaro: the resident window's ctl[%d] write failed; the window stays at its carved size\n",
                             strata::kernels::kKvCtlLiveSlots);
            }
            w.live_slots = target_slots;
            // Only the budget's chunks the map ACTUALLY took are the window's to give back first (design 3.5 step
            // 4): what the map never took went back to the budget below, and counting it here would drift the
            // shrink's budget_return into handing the budget fresh chunks that were never its.
            w.budget_held += std::min<int64_t>(from_pool, (int64_t) gi);
        }
    }
    // The refused array's chunks: the budget's back to the budget's free list, the rest to the driver.  Outside
    // the window lock (qsa_slot_budget_give takes the budget's lock - no layer lock is carried into it).
    for (size_t i = 0; i < refused.size(); ++i) {
        if ((int64_t) i < refused_budget) strata::core::qsa_slot_budget_give(dev, refused[i]);
        else strata::core::vmm_chunk_free(refused[i]);
    }
    for (size_t i = gi; i < got.size(); ++i) {   // (what the map never took)
        if ((int64_t) i < from_pool) strata::core::qsa_slot_budget_give(dev, got[i]);
        else strata::core::vmm_chunk_free(got[i]);
    }
    if (!mapped) return false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int64_t from_cache = room.relief_got / (int64_t) G;
    const int64_t from_fresh = room.made - from_cache;
    const uint64_t gained = kvw_mapped_bytes(target_slots, per, G) - kvw_mapped_bytes(live_slots, per, G);
    std::fprintf(stderr, "saguaro: the resident window grew to %lld cells (%.1f MiB, +%.1f MiB) in %.1f ms - "
                         "%lld chunks from the slot budget, %lld from the expert cache's give, %lld fresh VRAM\n",
                 (long long) (target_slots * page_size), (double) kvw_mapped_bytes(target_slots, per, G) / 1048576.0,
                 (double) gained / 1048576.0, ms, (long long) from_pool, (long long) from_cache, (long long) from_fresh);
    return true;
}

bool qsa_window_grow(const QsaState& st, int64_t cells, int64_t fresh_cap_chunks) {
    if (st.win_elastic < 0) return true;
    int64_t live = 0, target = 0;
    KvWindowLimits lim;
    {
        std::lock_guard<std::mutex> lk(g_win_mu);
        const KvWindow& w = *g_windows[(size_t) st.win_elastic];
        lim = w.lim;
        live = w.live_slots * w.page_size;
        target = kvw_grow_target(cells, live, lim);
    }
    if (target <= live) return true;
    return qsa_window_grow_at(st, target, fresh_cap_chunks);
}

bool qsa_window_settle(const QsaState& st, int64_t conv_cells) {
    if (st.win_elastic < 0) return true;
    int64_t live = 0;
    KvWindowLimits lim;
    {
        std::lock_guard<std::mutex> lk(g_win_mu);
        const KvWindow& w = *g_windows[(size_t) st.win_elastic];
        lim = w.lim;
        live = w.live_slots * w.page_size;
    }
    if (conv_cells <= live) return true;
    const int64_t target = kvw_settle_target(live, conv_cells, lim);   // at most one step a round (the band is the hysteresis)
    if (target <= live) return true;
    return qsa_window_grow_at(st, target, -1);
}

// ---- SAGUARO_KV_RESIDENT_ELASTIC: the resident window's SHRINK (docs/design/kv-vram-elastic.md 3.5).  The
// window gives chunks back under pressure - the giveway trigger (free VRAM under the trigger: the window gives
// BEFORE the cache gives to the driver, design 3.5 trigger 1), the expert cache's short hold (trigger 2), a
// budget shortfall for the correctness arrays (design 3.6: the window's chunks go first), an idle park (a
// parked slot's window trims to the floor first, trigger 4).  The window is a MAPPED PREFIX - the captured
// clock sweep claims any slot below ctl[10], so a hole (an unmapped chunk under the live count) would fault the
// copy kernel - so a shrink gives back from the TAIL: evict the slots past the target (their blocks go back to
// "not resident", the host copy authoritative, the next resolve re-stages them as a miss), sync, unmap the tail
// chunks and hand them back (the budget's chunks to the budget's free list, the rest to the driver), then
// ctl[10] down.  The coldness ranking (kvw_cold_order) is the bookkeeping for the follow-up that teaches the
// sweep to skip unmapped chunks, so a shrink can evict the coldest wherever they sit; until then the tail goes.
// SOFT: a shrink never fails its caller.  The caller has quiesced the card (the quiet-card rule).
namespace {
int64_t kv_window_shrink_slots(const QsaState& st, int64_t target_slots) {
    if (st.win_elastic < 0) return 0;
    int64_t live_slots, floor_slots, page_size;
    uint64_t G;
    int dev;
    std::vector<uint64_t> per;
    {
        std::lock_guard<std::mutex> lk(g_win_mu);
        const KvWindow& w = *g_windows[(size_t) st.win_elastic];
        G = w.range.granularity();
        if (G == 0) return 0;
        dev = w.dev;
        per = w.per_slot;
        page_size = w.page_size;
        live_slots = w.live_slots;
        floor_slots = kvw_slots(w.lim.floor_cells, page_size);
        target_slots = std::max<int64_t>(target_slots, floor_slots);
        target_slots = std::min<int64_t>(target_slots, live_slots);
    }
    if (target_slots >= live_slots) return 0;   // nothing to give
    const auto t0 = std::chrono::steady_clock::now();
    const strata::core::OnDevice on(dev);
    const strata::core::QuietDevice quiet(dev);
    if (!quiet.ok()) return 0;
    if (strata::core::device_sync() != cudaSuccess) (void) cudaGetLastError();   // step 1: quiesce + sync
    // step 3: evict before unmap - the evicted slots' blocks go back to "not resident" (one small kernel).
    strata::kernels::kv_stream_release(st.map, target_slots, live_slots, nullptr);
    if (strata::core::device_sync() != cudaSuccess) (void) cudaGetLastError();   // step 4: sync, THEN unmap
    // step 4: unmap the tail chunks (reverse order) and hand them back.  The hand-back is OUTSIDE the window
    // lock (qsa_slot_budget_give takes the budget's lock - no layer lock is carried into it).
    std::vector<strata::core::VmmChunk> unmapped;
    int64_t budget_return = 0;
    {
        std::lock_guard<std::mutex> lk(g_win_mu);
        KvWindow& w = *g_windows[(size_t) st.win_elastic];
        for (size_t a = 0; a < w.off.size(); ++a) {
            const int64_t base = (int64_t) (w.off[a] / G);
            const int64_t c0 = base + kvw_chunks(target_slots, per[a], G);
            const int64_t c1 = base + kvw_chunks(live_slots, per[a], G);
            for (int64_t c = c1 - 1; c >= c0; --c)
                if (const strata::core::VmmChunk h = w.range.unmap(c)) unmapped.push_back(h);
        }
        w.live_slots = target_slots;
        budget_return = std::min<int64_t>((int64_t) unmapped.size(), w.budget_held);
        w.budget_held -= budget_return;
    }
    for (size_t i = 0; i < unmapped.size(); ++i) {
        if ((int64_t) i < budget_return) strata::core::qsa_slot_budget_give(dev, unmapped[i]);
        else strata::core::vmm_chunk_free(unmapped[i]);
    }
    // step 5: ctl[10] down.
    const int32_t live = (int32_t) target_slots;
    if (strata::core::legacy_copy(st.map.ctl + strata::kernels::kKvCtlLiveSlots, &live, 4, cudaMemcpyHostToDevice) != cudaSuccess)
        (void) cudaGetLastError();
    // one line per shrink (design 3.5 step 5, design 4's logging): cells, MiB, to whom, the milliseconds -
    // the grow line's shape.  Said even when the tail freed no whole chunk (the live count still moved down).
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "saguaro: the resident window shrank to %lld cells (%.1f MiB, -%.1f MiB) in %.1f ms - "
                         "%lld chunks back to the slot budget, %lld to the driver\n",
                 (long long) (target_slots * page_size), (double) kvw_mapped_bytes(target_slots, per, G) / 1048576.0,
                 (double) ((uint64_t) unmapped.size() * G) / 1048576.0, ms, (long long) budget_return,
                 (long long) ((int64_t) unmapped.size() - budget_return));
    return (int64_t) unmapped.size() * (int64_t) G;
}
}  // namespace

int64_t qsa_window_device(const QsaState& st) {
    if (st.win_elastic < 0) return -1;
    std::lock_guard<std::mutex> lk(g_win_mu);
    return g_windows[(size_t) st.win_elastic]->dev;
}

uint64_t qsa_window_mapped_bytes(int dev) {   // the card's resident-window VRAM (every window state on it)
    std::lock_guard<std::mutex> lk(g_win_mu);
    uint64_t n = 0;
    for (const auto& w : g_windows)
        if (w->dev == dev) n += (uint64_t) w->range.mapped_count() * w->range.granularity();
    return n;
}

int64_t qsa_window_trim(const QsaState& st, int64_t cells) {
    if (st.win_elastic < 0) return 0;
    int64_t floor_slots, page_size, live = 0;
    {
        std::lock_guard<std::mutex> lk(g_win_mu);
        const KvWindow& w = *g_windows[(size_t) st.win_elastic];
        page_size = w.page_size;
        floor_slots = kvw_slots(w.lim.floor_cells, page_size);
        live = w.live_slots;
    }
    const int64_t target = std::max<int64_t>(kvw_slots(cells, page_size), floor_slots);
    if (target >= live) return 0;
    return kv_window_shrink_slots(st, target);
}

int64_t qsa_window_give(const QsaState& st, uint64_t ask_bytes, uint64_t step_bytes) {
    if (st.win_elastic < 0 || ask_bytes == 0) return 0;
    int64_t live_slots, floor_slots;
    uint64_t G;
    std::vector<uint64_t> per;
    {
        std::lock_guard<std::mutex> lk(g_win_mu);
        const KvWindow& w = *g_windows[(size_t) st.win_elastic];
        G = w.range.granularity();
        if (G == 0) return 0;
        per = w.per_slot;
        live_slots = w.live_slots;
        floor_slots = kvw_slots(w.lim.floor_cells, w.page_size);
    }
    if (live_slots <= floor_slots) return 0;
    const uint64_t cap = step_bytes > 0 ? std::min(ask_bytes, step_bytes) : ask_bytes;
    uint64_t freed = 0;
    const int64_t target = kvw_shrink_target(live_slots, floor_slots, cap, per, G, &freed);
    if (target >= live_slots) return 0;
    return kv_window_shrink_slots(st, target);
}

// The scratch's addresses, before qsa_buffers_init carves the arena around it (which skips what lives here).
// -1: not made (the caller carves the scratch whole, as it always did).
int32_t qsa_scores_make(int64_t cells) {
    auto sp = std::make_unique<ScoresPool>();
    // P124e (round 5, manager card): addresses for --max-context plus the start step - accounted.
    const strata::core::DeviceNote scores_note("the block-score scratch (addresses for --max-context and the start step)",
                                               (uint64_t) cells * 4ull);
    std::vector<strata::core::VmmChunk> got;
    strata::core::VmmRoomStat room;   // (the load's room: the relief is not asked yet - nothing to give way for)
    sp->range.set_va_tag("scores scratch");   // (SAGUARO_DEBUG_VA: the owner in the op lines)
    const bool ok = sp->range.reserve((uint64_t) cells * (uint64_t) sp->unit) &&
                    follow_room(sp->range.device(), scores_need_locked(*sp, follow_start_cells()),
                                sp->range.granularity(), false, got, room) &&
                    scores_grow_locked(*sp, follow_start_cells(), got, room);
    for (const strata::core::VmmChunk h : got) strata::core::vmm_chunk_free(h);   // (what the map never took)
    if (!ok) return -1;
    std::lock_guard<std::mutex> lk(g_scores_mu);
    g_scores_pools.push_back(std::move(sp));
    return (int32_t) g_scores_pools.size() - 1;
}
float* qsa_scores_base(int32_t i) {
    if (i < 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_scores_mu);
    return (float*) g_scores_pools[(size_t) i]->range.base();
}
bool qsa_scores_grow(int32_t i, int64_t cells) {
    if (i < 0 || !g_follow_live.load()) return true;
    int64_t need = 0;
    uint64_t G = 0;
    int dev = -1;
    {
        std::lock_guard<std::mutex> lk(g_scores_mu);
        ScoresPool& sp = *g_scores_pools[(size_t) i];
        need = scores_need_locked(sp, cells);
        G = sp.range.granularity();
        dev = sp.range.device();
    }
    if (need == 0) return true;
    std::vector<strata::core::VmmChunk> got;
    strata::core::VmmRoomStat room;
    if (!follow_room(dev, need, G, true, got, room)) {   // (P124e round 6: the cache gives way before the map)
        const strata::core::OnDevice on(dev);
        report_vmm_grow_failure(dev, "grown", need, G, room);   // the scratch's room failing says so too
        for (const strata::core::VmmChunk h : got) strata::core::vmm_chunk_free(h);
        g_dev_failed.store(true);
        return false;
    }
    std::lock_guard<std::mutex> lk(g_scores_mu);
    const bool ok = scores_grow_locked(*g_scores_pools[(size_t) i], cells, got, room);
    for (const strata::core::VmmChunk h : got) strata::core::vmm_chunk_free(h);   // (what the map never took)
    return ok;
}
uint64_t qsa_scores_trim(int32_t i, int64_t cells) {
    if (i < 0 || !g_follow_live.load()) return 0;
    std::lock_guard<std::mutex> lk(g_scores_mu);
    ScoresPool& sp = *g_scores_pools[(size_t) i];
    const uint64_t G = sp.range.granularity();
    const int64_t keep = (int64_t) (((uint64_t) std::max<int64_t>(cells, follow_start_cells()) * sp.unit + G - 1) / G);
    const strata::core::OnDevice on(sp.range.device());
    uint64_t freed = 0;
    for (int64_t c = keep; c < sp.range.chunks(); ++c)
        if (const strata::core::VmmChunk h = sp.range.unmap(c)) {
            strata::core::vmm_chunk_free(h);
            freed += G;
        }
    return freed;
}
bool qsa_scores_back_whole(int32_t i, int64_t cells) {
    if (i < 0) return true;
    std::lock_guard<std::mutex> lk(g_scores_mu);
    std::vector<strata::core::VmmChunk> none;   // (the fallback takes the driver's chunks itself, as it always did)
    return scores_grow_locked(*g_scores_pools[(size_t) i], cells, none, strata::core::VmmRoomStat());
}
uint64_t qsa_scores_reserved_bytes(int32_t i) {
    if (i < 0) return 0;
    std::lock_guard<std::mutex> lk(g_scores_mu);
    return (uint64_t) g_scores_pools[(size_t) i]->range.chunks() * g_scores_pools[(size_t) i]->range.granularity();
}
uint64_t qsa_scores_backed_bytes(int32_t i) {
    if (i < 0) return 0;
    std::lock_guard<std::mutex> lk(g_scores_mu);
    return (uint64_t) g_scores_pools[(size_t) i]->range.mapped_count() * g_scores_pools[(size_t) i]->range.granularity();
}

void qsa_set_kv_resident(int64_t cells) { g_kv_resident = cells > 0 ? cells : 0; }
int64_t qsa_kv_resident() { return g_kv_resident; }
int64_t qsa_kv_resident_min() { return 20480; }
// SAGUARO_KV_RESIDENT_ELASTIC (docs/design/kv-vram-elastic.md): the elastic resident window's switch.
// generate.cpp gates it (--kv-resident > 0, serve mode, a card that does VMM) and the step/cap knobs are
// read here; off (the default) the window is the load-time constant exactly as today, byte for byte.  Set
// before sizing and initializing the session - the over-carve is priced by qsa_state_bytes once it is on.
void qsa_set_kv_resident_elastic(bool on) {
    g_kv_win_elastic = on;
    if (const char* v = std::getenv("SAGUARO_KV_RESIDENT_ELASTIC_STEP"); v != nullptr && std::atoll(v) > 0)
        g_kv_win_step = std::atoll(v);
    if (const char* v = std::getenv("SAGUARO_KV_RESIDENT_ELASTIC_MAX"); v != nullptr && std::atoll(v) > 0)
        g_kv_win_cap = std::atoll(v);
}
bool qsa_kv_resident_elastic() { return g_kv_win_elastic; }
int64_t qsa_kv_resident_elastic_step() { return g_kv_win_step; }
int64_t qsa_kv_resident_elastic_cap() { return g_kv_win_cap; }
uint64_t qsa_kv_host_bytes() { return g_kv_host_bytes.load(); }
uint64_t qsa_kv_host_reserved_bytes() { return g_kv_host_reserved.load(); }

namespace {
bool g_rope_lazy = false;   // SAGUARO_ROPE_TABLE_LAZY (qsa_set_rope_table_lazy)
}  // namespace
void qsa_set_rope_table_lazy(bool enabled) { g_rope_lazy = enabled; }
bool qsa_rope_table_skipped() {
#if defined(SAGUARO_GPU_METAL)
    return false;
#else
    return g_rope_lazy && !strata::kernels::rope_table_enabled() && strata::kernels::native_rope_enabled() &&
           strata::kernels::native_qsa_indexer_enabled();
#endif
}
// P124e (round 12, manager card A): one growth step across every elastic host copy, in bytes - the lead
// a copy runs ahead of its conversation with (kv_host_growth.hpp: it backs about a step past the cells it
// has reached), so this is the RAM the next step may pin before the conversation gets there.  The P124x
// resident-budget margin counts qsa_kv_host_bytes() + this, never the reserved ceiling.
uint64_t qsa_kv_host_step_bytes() {
    std::lock_guard<std::mutex> lk(g_host_mu);
    uint64_t s = 0;
    for (const auto& p : g_host_pools)
        s += (uint64_t) p->unit * std::accumulate(p->per.begin(), p->per.end(), (uint64_t) 0);
    return s;
}
uint64_t qsa_kv_bytes_per_cell(const ModelGeometry& g) {
    // the same arrays qsa_state_init carves (kv_per_slot's order), per page over the K/V dtype's codes and scales
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const bool hybrid = g_kv_hybrid;
    uint64_t per_page = 0;
    for (const uint64_t b : kv_per_slot(s, hybrid, !hybrid && g_kv_q4, !hybrid && g_kv_int8 && !g_kv_q4)) per_page += b;
    return per_page / (uint64_t) (s.page_size > 0 ? s.page_size : 1);
}
void qsa_set_vram_elastic_main(bool on) { g_vram_main = on; }
// P124e (round 4): the follow rule's scope switch (declared in the header, defined here at namespace scope; the
// state builder reads it through qsa_vram_follow_wanted, which also checks streaming, the host rule and VMM).
void qsa_set_vram_elastic(bool on) {
#ifndef _WIN32
    g_vram_follow = on;
#else
    (void) on;
#endif
}
void qsa_host_pin_clear() { g_host_failed.store(false); g_host_short.store(0); }
uint64_t qsa_host_pin_short() { return g_host_short.load(); }
bool qsa_host_pin_failed() {
    return g_host_failed.load();
}
void qsa_set_host_elastic_main(bool on) {
    g_host_main = on;
}
void qsa_set_host_elastic_slots(bool on) {
    g_host_slot = on;
}

namespace {
// ---- SAGUARO_ROPE_GROW (default on with the elastic solo pools, past a 262144 context; =0: off): a session's RoPE table
// in two VMM ranges of the whole context, the first 262144 positions backed at load and more from the card's slot budget
// as conversations pass them (qsa_rope_grow at session_slot_fit / session_vram_fit).  Its address never moves, so the
// captured graphs and the states sharing it keep their pointers.
struct RopeGrow {
    strata::core::VmmRange cos, sin;
    int n_rot = 0;
    int64_t max_cells = 0, cells = 0;   // positions the table has, and backed and filled
    strata::kernels::RopeScaling sc;    // what it holds (the session's rope_scaling(), or the YaRN level's)
};
std::vector<std::unique_ptr<RopeGrow>> g_rope_grow;
std::mutex g_rope_mu;
// every table a session owns (grown or whole), so a SAGUARO_YARN_ELASTIC level step rebuilds them in place
struct RopeOwner {
    float *cos = nullptr, *sin = nullptr;
    int n_rot = 0;
    int64_t max_cells = 0;
    int dev = 0;
    RopeGrow* yarn = nullptr;   // SAGUARO_YARN_ELASTIC: the card's YaRN-level table (positions kRopeYarnOff + p)
};
std::vector<RopeOwner> g_rope_owners;
bool g_rope_rows = false;             // qsa_set_rope_yarn: per-conversation levels
strata::kernels::RopeScaling g_rope_yarn;
RopeGrow* yarn_of(const float* cos_tab) {
    for (const RopeOwner& o : g_rope_owners)
        if (o.cos == cos_tab) return o.yarn;
    return nullptr;
}
// P124e (round 12, manager card B0): keep the KERNEL-REGISTRABLE extent of a grown RoPE table equal to its
// MAPPED extent.  rope_table_set registers a table with the kernels up to `max_pos`, and the rope kernels
// read through there (rope_tab_cs indexes row p - min_pos directly); the elastic tables reserve the whole
// --max-context and back only the prefix their conversations reached, so registering the RESERVED extent let
// a read step off the mapped prefix into an unmapped VMM chunk - a GPU page fault whose wave retries forever
// (mortar, 2026-11-27: the 546K read's prompt rope_kernel<true> died 3 s into it, the launch never returned).
// Every registration of a grown table and every map/trim of one goes through here (g_rope_mu held), so the
// rows a kernel can reach are exactly the rows that are mapped; a read that races past the backing computes
// its angle instead of faulting (the read-back gate already refuses such a read - a wrong number is
// recoverable, a wedged GPU is not).  An ungrown table is registered for its extent as always: it is whole.
void rope_registry_sync(const RopeGrow& r) {   // (the caller holds g_rope_mu)
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    for (const RopeOwner& o : g_rope_owners) {
        if (o.dev != dev) continue;   // (the registry is per device: never write another card's entry)
        if (o.yarn == &r) {           // the card's YaRN-level table: readable rows kRopeYarnOff .. + r.cells
            strata::kernels::rope_table_set((const float*) r.cos.base(), (const float*) r.sin.base(),
                                            strata::kernels::kRopeYarnOff + (int) r.cells,
                                            strata::kernels::rope_scaling(), strata::kernels::kRopeYarnOff);
            return;
        }
        if (!g_rope_rows && o.n_rot == 64 && o.cos == (const float*) r.cos.base()) {   // (2749's gate)
            strata::kernels::rope_table_set(o.cos, o.sin, (int) r.cells, strata::kernels::rope_scaling());
            return;
        }
    }
}

constexpr int64_t kRopeBase = 262144, kRopeMargin = 4096;   // backed at load; past the cells asked for (drafts)
bool rope_grow_on(int64_t max_cells) {
    static const bool env = [] { const char* v = std::getenv("SAGUARO_ROPE_GROW"); return v == nullptr || v[0] != '0'; }();
    // P124e (round 4): the same rule as the host copies and the follow pools - the table (256 B per cell of the
    // context: 256 MiB at 1M, 64 MiB at 262K, once per session) is not something --max-context may pin at load.
    // Its addresses are reserved for the whole context and the first 262144 positions (the trained context, the
    // same bytes the carve took at 262144) are backed; qsa_rope_grow maps more as a conversation needs them.
    return env && (g_vram_main || qsa_vram_follow_wanted()) && max_cells > kRopeBase && strata::core::vmm_available();
}
RopeGrow* rope_grow_of(const float* cos_tab) {
    for (auto& r : g_rope_grow)
        if ((const float*) r->cos.base() == cos_tab) return r.get();
    return nullptr;
}
uint64_t rope_row_bytes(const RopeGrow& r) { return (uint64_t) (r.n_rot / 2) * 4; }
/// The chunks of one table that back its first `cells` positions.
int64_t rope_chunks(const RopeGrow& r, int64_t cells) {
    const uint64_t G = r.cos.granularity();
    return (int64_t) (((uint64_t) cells * rope_row_bytes(r) + G - 1) / G);
}
int64_t rope_target(const RopeGrow& r, int64_t cells) { return std::min(r.max_cells, cells + kRopeMargin); }
int64_t rope_need(const RopeGrow& r, int64_t cells) {
    const int64_t c1 = rope_chunks(r, rope_target(r, cells));
    int64_t n = 0;
    for (int64_t c = 0; c < c1; ++c) n += !r.cos.mapped(c) + !r.sin.mapped(c);
    return n;
}
/// Backs both tables for `cells` positions (whole chunks) and fills the positions new to them.
bool rope_map(RopeGrow& r, int64_t cells, const std::function<strata::core::VmmChunk()>& take) {
    const int64_t c1 = rope_chunks(r, rope_target(r, cells));
    const int64_t to = std::min<int64_t>(r.max_cells, (int64_t) ((uint64_t) c1 * r.cos.granularity() / rope_row_bytes(r)));
    if (to <= r.cells) return true;
    if (!r.cos.map_range(0, c1, take) || !r.sin.map_range(0, c1, take)) return false;
    const size_t rows = (size_t) (to - r.cells), half = (size_t) (r.n_rot / 2);
    std::vector<float> hc(rows * half), hs(rows * half);
    strata::kernels::build_rope_table_range(r.n_rot, r.sc, (int) r.cells, (int) to, hc.data(),
                                            hs.data());
    const uint64_t at = (uint64_t) r.cells * rope_row_bytes(r);
    // (capture-safe: a host fit - the slot pregrow, a read's ahead-fit - runs beside the serving thread's window captures)
    if (strata::core::legacy_copy(r.cos.base() + at, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        strata::core::legacy_copy(r.sin.base() + at, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "saguaro: the RoPE table could not be filled: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    r.cells = to;
    rope_registry_sync(r);   // (B0: what just became readable is what just became mapped)
    return true;
}
}  // namespace

bool qsa_rope_grow(const QsaState& st, int64_t cells) {
    // P124e (round 4): the relief it may ask runs threads that take the rope lock (the give path's low-water
    // check counts the RoPE chunks), so nothing is held across it: measure, get the chunks, then map.
    // P124e (round 7, manager card): the shortfall runs the card's give-before-map order (vmm_grow_room, the
    // follow pools' and the scratch's own path) - the old loop asked the relief per refused chunk; now the
    // driver's FIRST refusal asks the expert cache once for the whole shortfall and every chunk is in hand
    // before the map is tried.
    RopeGrow* r = nullptr;
    int64_t need = 0;
    uint64_t G = 0;
    int dev = -1;
    {
        std::lock_guard<std::mutex> lk(g_rope_mu);
        r = st.cos_tab != nullptr ? rope_grow_of(st.cos_tab) : nullptr;
        if (r == nullptr || rope_target(*r, cells) <= r->cells) return true;
        need = rope_need(*r, cells);
        G = r->cos.granularity();
        dev = r->cos.device();
    }
    std::vector<strata::core::VmmChunk> got;
    strata::core::VmmRoomStat room;
    int64_t from_budget = 0;
    if (!strata::core::vmm_grow_room_pooled(
            need, G,
            [&](int64_t n2, std::vector<strata::core::VmmChunk>& out) { return qsa_slot_budget_take(dev, n2, out); },
            [&] { return (strata::core::GrowChunk) strata::core::vmm_chunk_new(dev); },
            [&](uint64_t bytes) { return vram_relief(dev, bytes); }, true, got, room, &from_budget)) {
        const strata::core::OnDevice on(dev);
        report_vmm_grow_failure(dev, "grown", need - from_budget, G, room);   // (it said nothing at all before)
        for (size_t i = (size_t) from_budget; i < got.size(); ++i) strata::core::vmm_chunk_free(got[i]);
        for (size_t i = 0; i < (size_t) from_budget; ++i) qsa_slot_budget_give(dev, got[i]);
        g_dev_failed.store(true);   // (round 6's wording rule: a rope refusal must answer VRAM, not RAM)
        return false;
    }
    const strata::core::OnDevice on(dev);
    std::lock_guard<std::mutex> lk(g_rope_mu);
    size_t i = 0;
    const int64_t had = r->cells;
    if (!rope_map(*r, cells, [&] { return strata::core::take_grown_chunk(got, i); })) {   // P124y: hand the taken chunks over
        report_vmm_grow_failure(dev, "mapped", need, G, room);   // P124e round 7: the rope map names its refusal too
        for (; i < got.size(); ++i) strata::core::vmm_chunk_free(got[i]);   // (never handed to the map)
        g_dev_failed.store(true);
        return false;
    }
    for (; i < got.size(); ++i) strata::core::vmm_chunk_free(got[i]);       // (the map needed fewer than measured)
    g_dev_failed.store(false);
    if (r->cells > had)
        std::fprintf(stderr, "saguaro: CUDA%d's RoPE table covers %lld positions now (was %lld)\n", dev,
                     (long long) r->cells, (long long) had);
    return true;
}
int64_t qsa_rope_need(const QsaState& st, int64_t cells) {
    std::lock_guard<std::mutex> lk(g_rope_mu);
    const RopeGrow* r = st.cos_tab != nullptr ? rope_grow_of(st.cos_tab) : nullptr;
    return r == nullptr || rope_target(*r, cells) <= r->cells ? 0 : rope_need(*r, cells);
}
void qsa_rope_release(const float* cos_tab) {
    std::lock_guard<std::mutex> lk(g_rope_mu);
    const float* yarn_cos = nullptr;
    for (auto it = g_rope_owners.begin(); it != g_rope_owners.end(); ++it)
        if (it->cos == cos_tab) {
            if (it->yarn != nullptr) yarn_cos = (const float*) it->yarn->cos.base();
            g_rope_owners.erase(it);
            break;
        }
    if (yarn_cos != nullptr) {
        strata::kernels::rope_table_release(yarn_cos);
        for (auto it = g_rope_grow.begin(); it != g_rope_grow.end(); ++it)
            if ((const float*) (*it)->cos.base() == yarn_cos) { g_rope_grow.erase(it); break; }
    }
    for (auto it = g_rope_grow.begin(); it != g_rope_grow.end(); ++it)
        if ((const float*) (*it)->cos.base() == cos_tab) { g_rope_grow.erase(it); return; }
}

void qsa_set_rope_yarn(const strata::kernels::RopeScaling* yarn) {
    g_rope_rows = yarn != nullptr;
    if (yarn != nullptr) g_rope_yarn = *yarn;
}

bool qsa_rope_yarn_fit(const QsaState& st, int64_t cells) {
    // P124e (round 7, manager card): the YaRN rows took room ONLY from the slot budget (and when the card had no
    // budget, map_range made fresh chunks with no relief asked): a conversation crossing 262144 on a full card
    // died at "no VRAM for the YaRN RoPE rows" without the expert cache ever being asked to give way.  Now the
    // same path as every other growth allocation (vmm_grow_room_pooled): the budget's chunks, then the driver's,
    // the cache giving way for the WHOLE shortfall BEFORE the map - and, like qsa_rope_grow, measure / room /
    // map as three steps, since the relief's give path counts the RoPE chunks through this very lock.
    RopeGrow* r = nullptr;
    int64_t need = 0;
    uint64_t G = 0;
    int dev = -1;
    {
        std::lock_guard<std::mutex> lk(g_rope_mu);
        r = st.cos_tab != nullptr ? yarn_of(st.cos_tab) : nullptr;
        if (r == nullptr) return !g_rope_rows;
        if (rope_target(*r, cells) <= r->cells) return true;
        need = rope_need(*r, cells);
        G = r->cos.granularity();
        dev = r->cos.device();
    }
    std::vector<strata::core::VmmChunk> got;
    strata::core::VmmRoomStat room;
    int64_t from_budget = 0;
    if (!strata::core::vmm_grow_room_pooled(
            need, G,
            [&](int64_t n2, std::vector<strata::core::VmmChunk>& out) { return qsa_slot_budget_take(dev, n2, out); },
            [&] { return (strata::core::GrowChunk) strata::core::vmm_chunk_new(dev); },
            [&](uint64_t bytes) { return vram_relief(dev, bytes); }, true, got, room, &from_budget)) {
        const strata::core::OnDevice on(dev);
        report_vmm_grow_failure(dev, "grown", need - from_budget, G, room);
        for (size_t i = (size_t) from_budget; i < got.size(); ++i) strata::core::vmm_chunk_free(got[i]);
        for (size_t i = 0; i < (size_t) from_budget; ++i) qsa_slot_budget_give(dev, got[i]);
        g_dev_failed.store(true);   // (the card's ERR says VRAM for this refusal too)
        return false;
    }
    const strata::core::OnDevice on(dev);
    std::lock_guard<std::mutex> lk(g_rope_mu);
    size_t i = 0;
    const int64_t had = r->cells;
    if (!rope_map(*r, cells, [&] { return strata::core::take_grown_chunk(got, i); })) {   // P124y: hand the taken chunks over
        report_vmm_grow_failure(dev, "mapped", need, G, room);
        for (; i < got.size(); ++i) strata::core::vmm_chunk_free(got[i]);   // (never handed to the map)
        g_dev_failed.store(true);
        return false;
    }
    for (; i < got.size(); ++i) strata::core::vmm_chunk_free(got[i]);       // (the map needed fewer than measured)
    g_dev_failed.store(false);
    std::fprintf(stderr, "saguaro: CUDA%d's YaRN RoPE table covers %lld positions now (was %lld)\n", dev,
                 (long long) r->cells, (long long) had);
    return true;
}
int64_t qsa_rope_yarn_need(const QsaState& st, int64_t cells) {
    std::lock_guard<std::mutex> lk(g_rope_mu);
    const RopeGrow* r = st.cos_tab != nullptr ? yarn_of(st.cos_tab) : nullptr;
    return r == nullptr || rope_target(*r, cells) <= r->cells ? 0 : rope_need(*r, cells);
}
int64_t qsa_rope_backed_cells(const QsaState& st, bool yarn) {
    // P124e (round 8): the kernel registers the table for the WHOLE context (rope_table_set at the owner's init
    // says max_pos = the extent) while only r->cells positions are MAPPED - a read whose rotary positions pass
    // them steps off the backed VMM prefix into the guard.  A whole (ungrown) table is backed for its extent.
    std::lock_guard<std::mutex> lk(g_rope_mu);
    if (st.cos_tab == nullptr) return std::numeric_limits<int64_t>::max();
    const RopeGrow* r = yarn ? yarn_of(st.cos_tab) : rope_grow_of(st.cos_tab);
    return r == nullptr ? st.max_cells : r->cells;
}

static int64_t yarn_trim_device(int only) {
    const strata::core::QuietDevice quiet(only);
    if (!quiet.ok()) return 0;
    const strata::core::OnDevice on(only);
    if (strata::core::device_sync_whole() != cudaSuccess) (void) cudaGetLastError();   // (a step that read the rows has finished)
    std::lock_guard<std::mutex> lk(g_rope_mu);   // (after the capture lock device_sync takes, never around it)
    int64_t n = 0;
    for (const RopeOwner& o : g_rope_owners) {
        RopeGrow* r = o.yarn;
        if (r == nullptr || r->cells == 0) continue;
        const int dev = r->cos.device();
        if (dev != only) continue;
        const bool budget = qsa_slot_budget_chunks(dev, nullptr, nullptr) > 0;
        for (strata::core::VmmRange* v : {&r->cos, &r->sin})
            for (int64_t c = 0; c < v->chunks(); ++c)
                if (const strata::core::VmmChunk h = v->unmap(c); h != 0) {
                    if (budget) qsa_slot_budget_give(dev, h);
                    else strata::core::vmm_chunk_free(h);
                    ++n;
                }
        std::fprintf(stderr, "saguaro: CUDA%d's YaRN RoPE table given back (%lld positions; no YaRN conversation is live)\n",
                     dev, (long long) r->cells);
        r->cells = 0;
        rope_registry_sync(*r);   // (B0: the rows just unmapped are no longer kernel-readable; the next
                                  //  YaRN conversation re-fits them and re-registers through rope_map)
    }
    return n;
}
int64_t qsa_rope_yarn_trim() {
    std::vector<int> devs;   // (each card between two of its windows, and before the rope lock)
    {
        std::lock_guard<std::mutex> lk(g_rope_mu);
        for (const RopeOwner& o : g_rope_owners)
            if (o.yarn != nullptr && o.yarn->cells > 0 && std::find(devs.begin(), devs.end(), o.yarn->cos.device()) == devs.end())
                devs.push_back(o.yarn->cos.device());
    }
    int64_t n = 0;
    for (const int d : devs) n += yarn_trim_device(d);
    return n;
}

bool qsa_test_host_pool(QsaState& st, const std::vector<uint64_t>& per, int64_t pages, int64_t page_size) {
    uint8_t* arr[8] = {};
    st.host_elastic = host_pool_make(per, pages, page_size, arr, st);
    return st.host_elastic >= 0;
}
void qsa_test_yarn_rows() {
    std::lock_guard<std::mutex> lk(g_rope_mu);
    g_rope_grow.push_back(std::make_unique<RopeGrow>());
    g_rope_grow.back()->cells = 1;
    g_rope_owners.push_back({nullptr, nullptr, 0, 0, 0, g_rope_grow.back().get()});
}

bool qsa_rope_move(const QsaShapes& s, const std::vector<std::pair<const QsaState*, int64_t>>& states, void* stream,
                   const int32_t* thw) {
    const int64_t P = 32768;   // cells per pass
    const size_t half = (size_t) (s.n_rot / 2);
    int64_t reach = 0;
    for (const auto& [st, cells] : states) reach = std::max(reach, cells);
    if (reach <= 0) return true;
    // SAGUARO_IDX_FP16 (port of PR #8319): the pooled keys are fp16 bits, and the re-rotation below reads them as
    // f32 (and the spare row after it is rewritten from the f32 `dead` at 4 bytes a key) - refuse rather than
    // corrupt: run without SAGUARO_IDX_FP16 for a conversation that crosses the trained context.
    for (const auto& p : states)
        if (p.first->idx_fp16) {
            std::fprintf(stderr, "saguaro: SAGUARO_YARN_ELASTIC: the conversation's K/V cannot move to YaRN: "
                                 "SAGUARO_IDX_FP16=1 stores the indexer keys as FP16 and the re-rotation reads them as "
                                 "FP32 - restart without SAGUARO_IDX_FP16\n");
            return false;
        }
    // a pass's positions [pb, pb + m): its cells' own, or the span of a picture conversation's (t, h, w)
    auto span = [&](int64_t p0, int64_t n, int64_t& pb) {
        if (thw == nullptr) { pb = p0; return n; }
        int64_t lo = INT64_MAX, hi = -1;
        for (int64_t k = p0 * 3; k < (p0 + n) * 3; ++k) { lo = std::min<int64_t>(lo, thw[k]); hi = std::max<int64_t>(hi, thw[k]); }
        pb = lo;
        return hi - lo + 1;
    };
    int64_t M = 0;
    for (int64_t p0 = 0, pb = 0; p0 < reach; p0 += P) M = std::max(M, span(p0, std::min(P, reach - p0), pb));
    float* tab = nullptr;
    float* tab_dev = nullptr;
    int32_t* pthw = nullptr;
    int32_t* pthw_dev = nullptr;
    if (strata::mem_route::routed_cudaHostAlloc((void**) &tab, (size_t) M * half * 4 * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess || cudaHostGetDevicePointer((void**) &tab_dev, tab, 0) != cudaSuccess ||
        (thw != nullptr && (strata::mem_route::routed_cudaHostAlloc((void**) &pthw, (size_t) P * 3 * sizeof(int32_t),
                                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                            cudaHostGetDevicePointer((void**) &pthw_dev, pthw, 0) != cudaSuccess))) {
        std::fprintf(stderr, "saguaro: SAGUARO_YARN_ELASTIC: no pinned memory for the re-rotation table\n");
        if (tab != nullptr) cudaFreeHost(tab);
        return false;
    }
    auto dev_of = [](const void* p) {
        cudaPointerAttributes a{};
        return cudaPointerGetAttributes(&a, p) == cudaSuccess && a.type == cudaMemoryTypeDevice ? a.device : -1;
    };
    const float theta_scale = powf((float) strata::kernels::rope_scaling().freq_base, -2.0f / (float) s.n_rot);
    cudaStream_t cs = (cudaStream_t) stream;
    std::vector<float> nc((size_t) M * half), ns((size_t) M * half);
    bool ok = true;
    for (int64_t p0 = 0; ok && p0 < reach; p0 += P) {
        const int64_t n = std::min(P, reach - p0);
        int64_t pb = 0;
        const int64_t m = span(p0, n, pb);
        if (pthw != nullptr) std::memcpy(pthw, thw + p0 * 3, (size_t) n * 3 * sizeof(int32_t));
        // the old rows exactly as the kernels computed them (plain), the new ones as the YaRN table holds them
        strata::kernels::build_rope_table_range((int) s.n_rot, g_rope_yarn, (int) pb, (int) (pb + m), nc.data(), ns.data());
        for (size_t k = 0; k < (size_t) m * half; ++k) { tab[k * 4 + 2] = nc[k]; tab[k * 4 + 3] = ns[k]; }
        int last = -1;
        for (const auto& [stp, cells] : states) {
            const QsaState& st = *stp;
            if (cells <= p0) continue;
            const int dev = dev_of(st.page_table);
            if (dev < 0) { ok = false; break; }
            const strata::core::OnDevice on(dev);
            if (dev != last) {   // (the plain rows are written into the mapped table from this device, once a pass)
                strata::kernels::rope_plain_rows(tab_dev, pb, m, theta_scale, cs);
                if (cudaStreamSynchronize(cs) != cudaSuccess) { ok = false; break; }
                last = dev;
            }
            const int64_t nb = (cells + s.page_size - 1) / s.page_size;
            const int64_t lim = std::min<int64_t>(n, cells - p0);
            // P125z2 (candidate 3, Part 1 + Part 2): the re-rotation rewrites host rows through the state's
            // host pointers - elastic copies only cover `backed` - so the host half is clamped to the live
            // registration (rows past it hold nothing: their pages were given back) and the enqueue crosses
            // the pool's gate. A pass that reaches past `backed` records one ring event.
            {   // P125z2 FIX-FIRST 6: the guard covers the re-rotation ENQUEUE only. The cudaStreamSynchronize below
                // is OUTSIDE the hold (the plan rule: never a guard across a synchronize) - a give-back waiting to
                // drain this thread's reader count would otherwise stall for the whole re-rotation.
                strata::core::HostGateGuard host_guard(st.host_gate);
                // review #12 F2: bound and clamp read INSIDE the gate - a trim cannot shrink `backed` before the enqueue
                (void) qsa_host_write_covers(st, p0 + lim);
                const int64_t hlim = st.host_gate == nullptr
                                         ? lim
                                         : std::max<int64_t>(0, std::min<int64_t>(lim, st.host_gate->backed.load(std::memory_order_relaxed) - p0));
                if (hlim > 0 && st.host.k_q != nullptr) strata::kernels::kv_q8_rerotate(st.host.k_q, st.host.k_scale, nullptr, 0, nb, p0, hlim, tab_dev, s, cs, pthw_dev, pb);
                else if (hlim > 0 && st.host.k_pool != nullptr) strata::kernels::kv_f16_rerotate(st.host.k_pool, nullptr, 0, nb, p0, hlim, tab_dev, s, cs, pthw_dev, pb);
                if (st.kv_mode != 1) {   // a streamed state's VRAM refills from its host copy (reset below)
                    const int64_t b0 = st.kv_mode == 2 ? std::max<int64_t>(0, nb - st.n_slots) : 0;
                    if (st.k_q != nullptr) strata::kernels::kv_q8_rerotate(st.k_q, st.k_scale, st.page_table, b0, nb, p0, lim, tab_dev, s, cs, pthw_dev, pb);
                    else if (st.k_pool != nullptr) strata::kernels::kv_f16_rerotate(st.k_pool, st.page_table, b0, nb, p0, lim, tab_dev, s, cs, pthw_dev, pb);
                }
                if (st.idx_pooled_rows > 2 && st.idx_pooled != nullptr) {
                    strata::kernels::idx_pooled_rerotate(st.idx_pooled, 0, std::min<int64_t>(cells / s.idx_block, st.idx_pooled_rows),
                                                         p0, lim, tab_dev, (int) s.idx_dim, cs, pthw_dev, pb);
                    if (p0 == 0) strata::kernels::idx_pooled_rerotate(st.idx_dead, 0, 1, 0, 1, tab_dev, (int) s.idx_dim, cs, nullptr, pb);
                }
            }
            if (cudaStreamSynchronize(cs) != cudaSuccess) { ok = false; break; }
        }
    }
    // the dead row after the last whole block is the (moved) spare again; a streamed ring refills from its host copy
    for (const auto& [stp, cells] : states) {
        const QsaState& st = *stp;
        if (!ok) break;
        const strata::core::OnDevice on(dev_of(st.page_table));
        if (cells > 0 && st.idx_pooled_rows > 2 && st.idx_pooled != nullptr) {
            const int64_t row = cells / s.idx_block;
            if (row < st.idx_pooled_rows &&
                cudaMemcpyAsync(st.idx_pooled + row * s.idx_dim, st.idx_dead, (size_t) s.idx_dim * 4, cudaMemcpyDeviceToDevice,
                                cs) != cudaSuccess)
                ok = false;
        }
        if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, cs, qsa_table_backed_pages(st));
        ok = ok && cudaStreamSynchronize(cs) == cudaSuccess;
    }
    cudaFreeHost(tab);
    if (pthw != nullptr) cudaFreeHost(pthw);
    return ok;
}

float qsa_rope_yarn_spare_scale() {
    float c[32], sn[32];
    strata::kernels::build_rope_table_range(64, g_rope_yarn, 0, 1, c, sn);   // row 0 (every pair the same): cos(0) * mscale
    return c[0];
}

// A state whose sequence arrays lie outside it (session_init's slot 3): the caller points them at their memory.
static thread_local bool g_state_external = false;
void qsa_set_state_external(bool on) { g_state_external = on; }
// Its card window of a streamed K/V is backed as the conversation grows (qsa_window_back): nothing at the start.
static bool ext_window_grows(int mode) {
    return g_state_external && mode == 1 && g_kv_int8 && !g_kv_q4 && !g_kv_hybrid && !g_kv_win_elastic && strata::core::vmm_available();
}
bool qsa_window_back(const QsaState& st, int64_t cells) {
    if (st.kv_mode != 1 || st.kv_elastic < 0) return true;
    ElasticPool& p = *g_pools[(size_t) st.kv_elastic];
    if (pool_slots_mapped(p) >= pool_slots(p, cells)) return true;
    if (!pool_grow(p, cells, [] { return (strata::core::VmmChunk) 0; })) return false;
    // the clock sweep keeps to the slots that hold memory
    const int32_t live = (int32_t) pool_slots_mapped(p);
    return strata::core::legacy_copy(st.map.ctl + strata::kernels::kKvCtlLiveSlots, &live, 4, cudaMemcpyHostToDevice) == cudaSuccess;
}
uint64_t qsa_window_short(const QsaState& st, int64_t cells) {
    if (st.kv_mode != 1 || st.kv_elastic < 0) return 0;
    const ElasticPool& p = *g_pools[(size_t) st.kv_elastic];
    const int64_t have = pool_slots_mapped(p), want = pool_slots(p, cells);
    int64_t chunks = 0;
    for (size_t a = 0; want > have && a < p.off.size(); ++a) chunks += pool_chunks(p, a, want) - pool_chunks(p, a, have);
    return (uint64_t) chunks * strata::core::vmm_granularity();
}

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells,
                         bool elastic_slot, bool follow) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    const uint64_t gran = strata::core::vmm_granularity();
    // P124e (round 4): `follow` - this state's context-scaled arrays (page table, pooled keys) in a VMM range of
    // their own, backed for the start step only (qsa_state_init builds it; the session fits grow it).  A streamed
    // state only: a mode-0 (fully resident) table is the identity the whole context needs, and its pools are the
    // ring's own business; the rule exists for what --kv-resident streams out of VRAM.
    const bool foll = p.mode != 0 && (follow || qsa_vram_follow_wanted());
    // SAGUARO_KV_RESIDENT_ELASTIC (docs/design/kv-vram-elastic.md 3.1): a streamed state's K/V pool arrays live in
    // a VmmRange of their own sized for the window's CEILING, and the residency map's five arrays are over-carved
    // for it here (qsa_state_init carves them at the same ceiling and fills them).  Off (the default), a card
    // without VMM, or a non-streamed state: the pool arrays are carved / pooled exactly as today, byte for byte.
    const bool win = g_kv_win_elastic && p.mode == 1 && strata::core::vmm_available();
    const int64_t win_slots = win ? kvw_slots(kv_window_limits(max_cells).max_cells, s.page_size) : p.slots;
    const bool ext = g_state_external;
    const uint64_t G = !ext && (elastic_slot || (g_vram_main && ring_cells == 0)) ? gran : 0;
    const uint64_t FG = foll ? gran : 0;
    const bool pt_pool = FG > 0 && strata::core::slot_array_elastic((uint64_t) p.pages * 4, FG);
    const bool rows_pool = strata::core::slot_array_elastic(
        (uint64_t) p.pooled_rows * s.idx_dim * strata::kernels::qsa_idx_key_bytes(strata::kernels::qsa_idx_fp16()),
        G > FG ? G : FG);
    uint64_t n = 0;
    if (G > 0) {   // an elastic slot: only the arrays that stay carved (qsa_state_init)
        const bool hybrid = g_kv_hybrid && ring_cells <= 0;
        if (!win)   // win: the K/V pool arrays are in the window's VmmRange, not the arena or the slot pool
            for (const uint64_t b : kv_per_slot(s, hybrid, !hybrid && g_kv_q4, !hybrid && g_kv_int8 && !g_kv_q4))
                if (!strata::core::slot_array_elastic((uint64_t) p.slots * b, G)) n += align_up16((uint64_t) p.slots * b);
        n += 64 + 4 * 16;
    } else if (ext_window_grows(p.mode)) {
        const std::vector<uint64_t> per = kv_per_slot(s, false, false, true);
        n += align_up16((uint64_t) p.slots * per[2]) + align_up16((uint64_t) p.slots * per[3]) + 4 * 16;   // (the scales stay carved)
    } else if (!win && !((g_kv_elastic || ext) && p.mode == 0))
        n += kv_pool_bytes(s, p.slots, g_kv_hybrid && ring_cells <= 0,
                           g_kv_int8 || g_kv_hybrid) + 4 * 16;   // K/V pools (the VRAM slots)
    if (!pt_pool) n += (uint64_t) p.pages * 4;                               // page_table (else in the follow pool)
    if (p.mode == 1) n += strata::kernels::kv_stream_map_bytes(win ? win_slots : p.slots) + 6 * 16;   // the residency map (over-carved to the window's ceiling when win)
    if (!ext) n += (uint64_t) (s.idx_block - 1) * s.idx_dim * 4;               // tail
    if (!ext) n += (uint64_t) s.idx_dim * 4;                                   // dead
    if (!rows_pool && !ext)
        n += (uint64_t) p.pooled_rows * s.idx_dim *
             strata::kernels::qsa_idx_key_bytes(strata::kernels::qsa_idx_fp16());   // pooled
    n += 16;                                                                   // block_pos
    if (with_rope && !rope_grow_on(max_cells) && !qsa_rope_table_skipped())
        n += (uint64_t) max_cells * (s.n_rot / 2) * 4 * 2;                     // cos + sin tables
    n += strata::kernels::qsa_step_bytes() + 16;                               // counts and aligned attention status
    n += (uint64_t) s.n_head * 4;                                              // pos_dev
    return align_up16(n) + 256;
}

uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope, int64_t ring_cells, bool elastic_slot, bool host_elastic,
                        bool follow) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    const int64_t pages = p.pages;
    Cursor c{(uint8_t*) base};
    st.kv_int8 = g_kv_int8 && !g_kv_q4;
    st.kv_q4 = g_kv_q4;
    // Hybrid K8V4, main layers only (the drafter's state is created with the globals toggled to INT8 -
    // mtp.cpp). A streamed one keeps its host copy in the same three runs (kv_stream.cu, kKvHybrid).
    if (g_kv_hybrid && ring_cells <= 0) {
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || (st.kv_int8 && g_kv_int8_rot);   // K8V4 rotates only V (below)
    st.kv_mode = p.mode;
    st.n_slots = p.slots;
    const uint64_t rows = (uint64_t) p.slots * s.n_head_kv * s.page_size;   // VRAM rows: the slots
    const uint64_t q4_row = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    st.kv_elastic = -1;
    st.slot_elastic = -1;
    st.host_elastic = -1;
    st.follow_elastic = -1;   // P124e round 4
    st.win_elastic = -1;      // SAGUARO_KV_RESIDENT_ELASTIC: the window block below sets it when the switch is on
    // the pool arrays' pointers, in kv_per_slot's order
    auto assign = [&st](uint8_t* const* a) {
        if (st.kv_hybrid) { st.k_q = (int8_t*) a[0]; st.k_scale = (uint16_t*) a[1]; st.v_q4 = a[2]; }
        else if (st.kv_q4) { st.k_q4 = a[0]; st.v_q4 = a[1]; }
        else if (st.kv_int8) {
            st.k_q = (int8_t*) a[0];
            st.v_q = (int8_t*) a[1];
            st.k_scale = (uint16_t*) a[2];
            st.v_scale = (uint16_t*) a[3];
        } else { st.k_pool = (uint16_t*) a[0]; st.v_pool = (uint16_t*) a[1]; }
    };
    // as qsa_state_bytes decided (a solo session's state under qsa_set_vram_elastic_main too: session_vram_fit)
    const uint64_t gran = strata::core::vmm_granularity();
    const bool foll = p.mode != 0 && (follow || qsa_vram_follow_wanted());   // P124e round 4: streamed states only
    const bool ext = g_state_external;
    const uint64_t slot_G = !ext && (elastic_slot || (g_vram_main && ring_cells == 0)) ? gran : 0;
    const uint64_t fG = foll ? gran : 0;
    const bool rows_b = slot_G > 0 && strata::core::slot_array_elastic(
                            (uint64_t) p.pooled_rows * s.idx_dim * strata::kernels::qsa_idx_key_bytes(strata::kernels::qsa_idx_fp16()),
                            slot_G);
    const bool rows_f = !ext && !rows_b && fG > 0 && strata::core::slot_array_elastic(
                            (uint64_t) p.pooled_rows * s.idx_dim * strata::kernels::qsa_idx_key_bytes(strata::kernels::qsa_idx_fp16()),
                            fG);
    const bool pt_f = fG > 0 && strata::core::slot_array_elastic((uint64_t) pages * 4, fG);
    std::unique_ptr<SlotPool> spool;
    std::unique_ptr<SlotPool> fpool;   // P124e: the follow pool (page table, pooled keys)
    int rows_idx = -1;                 // the pooled rows' index in spool->arr (the budget pool), when it is there
    int f_rows_idx = -1, f_pt_idx = -1;   // ... and in the follow pool
    // SAGUARO_KV_RESIDENT_ELASTIC (docs/design/kv-vram-elastic.md 3.1): a streamed state's K/V pool arrays get a
    // VmmRange of their own sized for the window's CEILING (win_slots), the start step (--kv-resident, the window
    // as today) mapped.  Off (the default), a card without VMM, or a non-streamed state: win is false and the
    // chain below carves / pools them exactly as today, byte for byte.  The residency map's five arrays are
    // over-carved for win_slots further down (and filled -1 / -1 / 0).
    const bool win = g_kv_win_elastic && p.mode == 1 && strata::core::vmm_available();
    const KvWindowLimits win_lim = win ? kv_window_limits(max_cells) : KvWindowLimits();
    const int64_t win_slots = win ? kvw_slots(win_lim.max_cells, s.page_size) : p.slots;
    std::unique_ptr<KvWindow> wpool;
    if (win) {
        wpool = std::make_unique<KvWindow>();
        wpool->page_size = s.page_size;
        wpool->n_slots = p.slots;
        wpool->max_slots = win_slots;
        wpool->live_slots = p.slots;
        wpool->lim = win_lim;
        const std::vector<uint64_t> wper = kv_per_slot(s, st.kv_hybrid, st.kv_q4, st.kv_int8);
        const uint64_t wG = strata::core::vmm_granularity();
        const uint64_t wbytes = kv_window_layout(*wpool, wper, win_slots, wG);
        wpool->range.set_va_tag("kv window (resident window)");   // (SAGUARO_DEBUG_VA: the owner)
        // P124e (round 5): accounted like the grown RoPE table - the note wraps the reservation AND the start
        // step's mapping, so the load's table says what the addresses are and what the card charged for the
        // start step's physical VRAM (an address reservation can cost 0).
        const strata::core::DeviceNote win_note(
            "the resident window's K/V pools (SAGUARO_KV_RESIDENT_ELASTIC: the ceiling's addresses; the start step backed)",
            wbytes);
        if (!wpool->range.reserve(wbytes) || !kv_window_map_start(*wpool, p.slots)) {
            std::fprintf(stderr, "saguaro: the resident window could not reserve its addresses or map its start step\n");
            return 0;
        }
        wpool->dev = wpool->range.device();
        uint8_t* wa[4] = {};
        for (size_t i = 0; i < wper.size(); ++i) wa[i] = wpool->range.base() + wpool->off[i];
        assign(wa);
        std::lock_guard<std::mutex> lk(g_win_mu);
        st.win_elastic = (int32_t) g_windows.size();
        g_windows.push_back(std::move(wpool));
        // The load's one line (design 4): the window's start cells, what is reserved, and that it is engaged -
        // said once (every state of a load shares the window's shape).
        static bool win_said = false;
        if (!win_said) {
            win_said = true;
            const KvWindowLimits wl = kv_window_limits(max_cells);
            std::fprintf(stderr,
                         "saguaro: KV streaming: the resident window is ELASTIC (SAGUARO_KV_RESIDENT_ELASTIC): it "
                         "starts at %lld cells, each streamed state's pool addresses are reserved for %lld slots "
                         "(%.0f MiB) and the residency map is over-carved to match; the window grows into free VRAM "
                         "and gives it back in %lld-cell steps behind the giveway band\n",
                         (long long) wl.start_cells, (long long) win_slots, (double) wbytes / 1048576.0,
                         (long long) wl.step_cells);
        }
    }
    if (slot_G > 0) {
        spool = std::make_unique<SlotPool>();
        spool->page_size = s.page_size;
        spool->idx_block = s.idx_block;
        std::vector<int> in_range;   // per kv pool array: its index in spool->arr, or -1
        auto add = [&](uint64_t per, int64_t units, bool kv, int fill = 0, int64_t ring = 0) {
            if (!strata::core::slot_array_elastic((uint64_t) units * per, slot_G)) { in_range.push_back(-1); return -1; }
            in_range.push_back((int) spool->arr.size());
            strata::core::SlotArray a{per, units, kv, 0, fill, ring};
            spool->arr.push_back(a);
            return (int) spool->arr.size() - 1;
        };
        if (!win)   // win: the K/V pool arrays are in the window's VmmRange, not the slot pool (the rows stay)
            for (const uint64_t b : kv_per_slot(s, st.kv_hybrid, st.kv_q4, st.kv_int8)) add(b, p.slots, true);
        rows_idx = add((uint64_t) s.idx_dim * strata::kernels::qsa_idx_key_bytes(strata::kernels::qsa_idx_fp16()),
                       p.pooled_rows, false);
        spool->range.set_va_tag("slot pool (elastic kv/indexer arrays)");   // (SAGUARO_DEBUG_VA: the owner)
        if (!spool->arr.empty() && !spool->range.reserve(strata::core::slot_layout(spool->arr, slot_G))) {
            std::fprintf(stderr, "saguaro: elastic slots: reserving a slot state's addresses failed\n");
            return 0;
        }
        if (!win) {   // win: the K/V pointers were assigned from the window's range above; only the rows are here
            const std::vector<uint64_t> per = kv_per_slot(s, st.kv_hybrid, st.kv_q4, st.kv_int8);
            uint8_t* a[4] = {};
            for (size_t i = 0; i < per.size(); ++i)
                a[i] = in_range[i] >= 0 ? spool->range.base() + spool->arr[(size_t) in_range[i]].off
                                        : c.take_bytes((uint64_t) p.slots * per[i]);
            assign(a);
        }
    } else if (ext && p.mode == 0) {
        // (the K/V pools are the caller's)
    } else if (ext_window_grows(p.mode)) {
        const std::vector<uint64_t> per = kv_per_slot(s, false, false, true);
        auto pool = std::make_unique<ElasticPool>();
        const uint64_t G = strata::core::vmm_granularity(), one = ((uint64_t) p.slots * per[0] + G - 1) / G * G;
        pool->off = {0, one};
        pool->per_slot = {per[0], per[1]};
        pool->n_slots = p.slots;
        pool->page_size = s.page_size;
        pool->range.set_va_tag("kv window (a seat's)");
        if (!pool->range.reserve(2 * one)) {
            std::fprintf(stderr, "saguaro: a seat's K/V window could not reserve its addresses\n");
            return 0;
        }
        uint8_t* a[4] = {pool->range.base(), pool->range.base() + one, nullptr, nullptr};
        a[2] = c.take_bytes((uint64_t) p.slots * per[2]);
        a[3] = c.take_bytes((uint64_t) p.slots * per[3]);
        assign(a);
        st.kv_elastic = (int32_t) g_pools.size();
        g_pools.push_back(std::move(pool));
    } else if (g_kv_elastic && p.mode == 0) {
        // the elastic K/V: each array at a chunk boundary of the state's own range, the first cells mapped
        const std::vector<uint64_t> per = kv_per_slot(s, st.kv_hybrid, st.kv_q4, st.kv_int8);
        auto pool = std::make_unique<ElasticPool>();
        const uint64_t G = strata::core::vmm_granularity();
        uint64_t at = 0;
        for (const uint64_t b : per) {
            pool->off.push_back(at);
            at += ((uint64_t) p.slots * b + G - 1) / G * G;
        }
        pool->per_slot = per;
        pool->n_slots = p.slots;
        pool->page_size = s.page_size;
        pool->range.set_va_tag("kv pools (vram-elastic arrays)");   // (SAGUARO_DEBUG_VA: the owner)
        if (!pool->range.reserve(at) || !pool_grow(*pool, g_kv_elastic_init, [] { return (strata::core::VmmChunk) 0; })) {
            std::fprintf(stderr, "saguaro: the elastic K/V could not reserve or map its pools\n");
            return 0;
        }
        uint8_t* a[4] = {};
        for (size_t i = 0; i < per.size(); ++i) a[i] = pool->range.base() + pool->off[i];
        assign(a);
        st.kv_elastic = (int32_t) g_pools.size();
        g_pools.push_back(std::move(pool));
    } else if (!win && st.kv_hybrid) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (!win && st.kv_q4) {
        st.k_q4 = c.take<uint8_t>(rows * q4_row);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (!win && st.kv_int8) {   // st, not the global: the drafter's ring is INT8 under --kv k8v4 too
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.v_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        st.v_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
    } else if (!win) {
        st.k_pool = c.take<uint16_t>(rows * s.head_dim);
        st.v_pool = c.take<uint16_t>(rows * s.head_dim);
    }
    if (rows_f || pt_f) {
        // P124e (round 4): the state's context-scaled arrays in a follow pool: addresses for the whole --max-context,
        // the START step's physical VRAM (mapped just below), the rest as the conversation grows (qsa_follow_grow,
        // driven from the session's host-copy fits).  A fresh chunk arrives filled (pending / ring formula).
        fpool = std::make_unique<SlotPool>();
        fpool->page_size = s.page_size;
        fpool->idx_block = s.idx_block;
        fpool->follow = true;
        if (rows_f) {
            f_rows_idx = (int) fpool->arr.size();
            fpool->arr.push_back({(uint64_t) s.idx_dim * strata::kernels::qsa_idx_key_bytes(strata::kernels::qsa_idx_fp16()),
                                  p.pooled_rows, false, 0, strata::core::SlotArray::kSlotFillZero, 0});
        }
        if (pt_f) {
            f_pt_idx = (int) fpool->arr.size();
            fpool->arr.push_back({4, pages, true, 0,
                                  p.mode == 2 ? strata::core::SlotArray::kSlotFillRing
                                              : strata::core::SlotArray::kSlotFillPending,
                                  p.slots});
        }
        // P124e (round 5, manager card): accounted, so the load says what the addresses are and whether the card
        // charged anything for them (the delta, beside the bytes asked).
        const uint64_t follow_va = strata::core::slot_layout(fpool->arr, fG);
        const strata::core::DeviceNote follow_va_note("the streamed states' context device addresses (follow pools, --max-context)",
                                                      follow_va);
        fpool->range.set_va_tag("follow pool (device follow state)");   // (SAGUARO_DEBUG_VA: the owner)
        if (!fpool->range.reserve(follow_va)) {
            std::fprintf(stderr, "saguaro: reserving a state's context device addresses failed\n");
            return 0;
        }
    }
    st.page_table = f_pt_idx >= 0 ? (int32_t*) (fpool->range.base() + fpool->arr[(size_t) f_pt_idx].off)
                                  : c.take<int32_t>((uint64_t) pages);
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map = strata::kernels::KvStreamMap{};
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = p.slots;
    if (p.mode == 1) {
        // SAGUARO_KV_RESIDENT_ELASTIC (design 3.1): over-carve the residency map's five arrays for the window's
        // CEILING (win_slots), not just the start step - the window grows into them.  Off / no VMM: win_slots ==
        // p.slots and the carve is exactly today's.  A fresh run must hold -1 / -1 / 0 or nothing reads them
        // legally (follow_fill_locked's kSlotFillPending); the reset below clears the start step's slots and the
        // over-carved tail keeps this fill until the window grows into it.
        const int64_t map_slots = win ? win_slots : p.slots;
        st.map.slot_block = c.take<int32_t>((uint64_t) map_slots);
        st.map.slot_stamp = c.take<int32_t>((uint64_t) map_slots);
        st.map.slot_ref = c.take<int32_t>((uint64_t) map_slots);
        st.map.miss_block = c.take<int32_t>((uint64_t) map_slots);
        st.map.miss_slot = c.take<int32_t>((uint64_t) map_slots);
        st.map.ctl = c.take<int32_t>((uint64_t) strata::kernels::kKvCtlInts);
        if (win) {
            cudaMemsetAsync(st.map.slot_block, 0xFF, (size_t) map_slots * 4, nullptr);
            cudaMemsetAsync(st.map.slot_stamp, 0xFF, (size_t) map_slots * 4, nullptr);
            cudaMemsetAsync(st.map.slot_ref, 0, (size_t) map_slots * 4, nullptr);
            cudaMemsetAsync(st.map.miss_block, 0xFF, (size_t) map_slots * 4, nullptr);
            cudaMemsetAsync(st.map.miss_slot, 0xFF, (size_t) map_slots * 4, nullptr);
        }
    }
    st.idx_tail = ext ? nullptr : c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = ext ? nullptr : c.take<float>((uint64_t) s.idx_dim);
    st.idx_pooled_rows = p.pooled_rows;
    st.idx_fp16 = strata::kernels::qsa_idx_fp16();
    if (ext) st.idx_pooled = nullptr;
    else if (rows_idx >= 0) st.idx_pooled = (float*) (spool->range.base() + spool->arr[(size_t) rows_idx].off);
    else if (f_rows_idx >= 0) st.idx_pooled = (float*) (fpool->range.base() + fpool->arr[(size_t) f_rows_idx].off);
    else st.idx_pooled = st.idx_fp16
                            ? reinterpret_cast<float*>(c.take<uint16_t>((uint64_t) p.pooled_rows * s.idx_dim))
                            : c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);
    st.idx_block_pos = c.take<int32_t>(1);
    const bool rope_skip = share_rope == nullptr && qsa_rope_table_skipped();
    bool rope_grown = false;
    if (share_rope != nullptr) {
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
    } else if (rope_skip) {
        st.cos_tab = nullptr;
        st.sin_tab = nullptr;
    } else if (rope_grow_on(max_cells)) {
        auto r = std::make_unique<RopeGrow>();
        r->n_rot = (int) s.n_rot;
        r->max_cells = max_cells;
        r->sc = strata::kernels::rope_scaling();
        const uint64_t bytes = (uint64_t) max_cells * (s.n_rot / 2) * 4;
        // P124e (round 5, manager card): the grown table's addresses and its first 262144 positions, accounted.
        const strata::core::DeviceNote rope_note("the grown RoPE table (addresses; the trained positions backed)", bytes * 2);
        r->cos.set_va_tag("rope cos (grown session table)");   // (SAGUARO_DEBUG_VA: the owner in the op lines)
        r->sin.set_va_tag("rope sin (grown session table)");
        if (!r->cos.reserve(bytes) || !r->sin.reserve(bytes) ||
            !rope_map(*r, kRopeBase - kRopeMargin, [] { return (strata::core::VmmChunk) 0; })) {
            std::fprintf(stderr, "saguaro: SAGUARO_ROPE_GROW: the RoPE table's addresses or first positions failed\n");
            return 0;
        }
        st.cos_tab = (float*) r->cos.base();
        st.sin_tab = (float*) r->sin.base();
        {
            std::lock_guard<std::mutex> lk(g_rope_mu);
            g_rope_grow.push_back(std::move(r));
        }
        rope_grown = true;
    } else {
        st.cos_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
        st.sin_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
    }
    st.step = c.take<int32_t>((uint64_t) strata::kernels::kStepCount);
    st.attention_status = c.take<int32_t>(1);
    st.pos_dev = c.take<int32_t>((uint64_t) s.n_head);
    // the pinned staging the uploads copy FROM - see the note on `host_step` in the header
    if (strata::core::host_alloc_guarded((void**) &st.host_step, strata::kernels::qsa_step_bytes() + sizeof(int32_t),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        strata::core::host_alloc_guarded((void**) &st.host_pos, (size_t) s.n_head * 4, cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess) {
        return 0;   // the caller sees a zero byte count; a half-built state is worse than none
    }
    st.host_step[strata::kernels::kStepCount] = 0;
    // KV streaming: the authoritative K/V of every cell, pinned and device-mapped, in the identity layout
    st.host = strata::kernels::KvHostPools{};
    uint8_t* hel[4] = {};   // SAGUARO_KV_HOST_ELASTIC: an elastic slot's host arrays, addresses only until pinned
    // P124e (manager card test, 11-26): `g_host_slot` extends this to the --batch slots' states too - the slots'
    // "own rule" used to be the VRAM rule (`slot_G`), which left every slot and slot drafter pinning its host K/V
    // for the whole --max-context at load while only the solo session grew (262144: 6.18 GiB pinned for them,
    // 1048576: ~24.7).  An elastic host copy is orthogonal to the VRAM ring: the same helper, the same step,
    // given back on park/reset/end, ring carved or elastic alike.
    if (!ext && ((p.mode == 1 && (slot_G > 0 || g_host_main || g_host_slot)) || (p.mode == 2 && host_elastic)) && host_elastic_on())
        st.host_elastic = host_pool_make(kv_per_slot(s, st.kv_hybrid, st.kv_q4, st.kv_int8), pages, s.page_size, hel, st);
    if (st.host_elastic >= 0) {   // (kv_per_slot's order, as the carve below)
        if (st.kv_hybrid) { st.host.k_q = (int8_t*) hel[0]; st.host.k_scale = (uint16_t*) hel[1]; st.host.v_q4 = hel[2]; }
        else if (st.kv_q4) { st.host.k_q4 = hel[0]; st.host.v_q4 = hel[1]; }
        else if (st.kv_int8) {
            st.host.k_q = (int8_t*) hel[0];
            st.host.v_q = (int8_t*) hel[1];
            st.host.k_scale = (uint16_t*) hel[2];
            st.host.v_scale = (uint16_t*) hel[3];
        } else { st.host.k_pool = (uint16_t*) hel[0]; st.host.v_pool = (uint16_t*) hel[1]; }
    } else if (p.mode != 0 && !ext) {
        const uint64_t hrows = (uint64_t) pages * s.n_head_kv * s.page_size;
        const uint64_t bytes = (uint64_t) pages * strata::kernels::kv_block_bytes(s, qsa_kv_format(st)) + 4 * 256;
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        if ((h = kv_host_alloc(bytes)) == nullptr ||
            cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
            // both cudaHostRegister and cudaHostAlloc were refused (kv_host_alloc): usually not enough free RAM
            if (p.mode == 1) std::fprintf(stderr, "saguaro: KV streaming: cannot pin %.2f GiB of RAM for a layer's KV copy "
                                 "(%.2f GiB pinned so far): RAM or the driver refused to pin it - lower the context, "
                                 "or run without --kv-resident\n", (double) bytes / 1073741824.0,
                                 (double) g_kv_host_bytes.load() / 1073741824.0);
            return 0;
        }
        g_kv_host_bytes += bytes;
        g_kv_host_reserved += bytes;
        // (P125z: the carve below hands st.host the ALIAS d, not h - the kernels write through d, so a fault
        //  address maps to this range only if the log line names d as well)
        va_log_ptr("pin", -1, (uint64_t) (uintptr_t) h, bytes, (uint64_t) (uintptr_t) d,
                   "kv host copy (pinned whole)");   // (SAGUARO_DEBUG_VA)
        // P125z2: the ring knows the static ranges too (pool -1): a fault address that is NOT in any
        // elastic range is then provably in a pinned-whole copy or outside every mapping.
        strata::core::host_ring::record(strata::core::host_ring::kPin, -1, -1, 0, (uint64_t) (uintptr_t) h,
                                        bytes, (uint64_t) (uintptr_t) d, "kv host copy (pinned whole)");
        Cursor hc{d};
        if (st.kv_hybrid) {
            st.host.k_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.k_scale = hc.take<uint16_t>(hrows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_q4) {
            st.host.k_q4 = hc.take<uint8_t>(hrows * q4_row);
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_int8) {
            st.host.k_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.v_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.k_scale = hc.take<uint16_t>(hrows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
            st.host.v_scale = hc.take<uint16_t>(hrows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        } else {
            st.host.k_pool = hc.take<uint16_t>(hrows * s.head_dim);
            st.host.v_pool = hc.take<uint16_t>(hrows * s.head_dim);
        }
    }
    // THE ROPE TABLE IS BUILT ON THE HOST IN FLOAT64 and uploaded once, because the reference computes its
    // frequencies in float64 and reproducing that on device means double-precision `pow`/`cos` that need not
    // agree with the host's libm.  A table shorter than the sequence would have the rotation read past it.
    // The process's rope scaling (none by default) is INSIDE the table - the rotation kernels cannot tell.
    if (share_rope == nullptr && !rope_skip) {
        if (!rope_grown) {   // (a grown table filled its first positions above)
            std::vector<float> hc((size_t) max_cells * (s.n_rot / 2)), hs((size_t) max_cells * (s.n_rot / 2));
            strata::kernels::build_rope_table((int) s.n_rot, strata::kernels::rope_scaling(), (int) max_cells,
                                              hc.data(), hs.data());
            cudaMemcpy(st.cos_tab, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(st.sin_tab, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        }
        st.owns_rope = true;
        {
            int dev = 0;
            cudaGetDevice(&dev);
            RopeGrow* y = nullptr;
            if (g_rope_rows) {   // the YaRN level's table: addresses for the whole context, backed as conversations need
                auto r = std::make_unique<RopeGrow>();
                r->n_rot = (int) s.n_rot;
                r->max_cells = max_cells;
                r->sc = g_rope_yarn;
                const uint64_t bytes = (uint64_t) max_cells * (s.n_rot / 2) * 4;
                // P124e (round 5, manager card): its addresses are --max-context-sized too - accounted, no backing yet.
                const strata::core::DeviceNote yarn_note("the YaRN level's RoPE table (addresses for --max-context)", bytes * 2);
                r->cos.set_va_tag("yarn cos (YaRN-level table)");   // (SAGUARO_DEBUG_VA: the owner in the op lines)
                r->sin.set_va_tag("yarn sin (YaRN-level table)");
                if (!r->cos.reserve(bytes) || !r->sin.reserve(bytes)) {
                    std::fprintf(stderr, "saguaro: SAGUARO_YARN_ELASTIC: the YaRN table's addresses failed\n");
                    return 0;
                }
                y = r.get();
                std::lock_guard<std::mutex> lk(g_rope_mu);
                g_rope_grow.push_back(std::move(r));
            }
            std::lock_guard<std::mutex> lk(g_rope_mu);
            g_rope_owners.push_back({st.cos_tab, st.sin_tab, (int) s.n_rot, max_cells, dev, y});
            if (y != nullptr)   // the kernels: rows at kRopeYarnOff + p read it, the plain ones compute their
                rope_registry_sync(*y);   // angle.  (B0: registered for its BACKED rows - none yet - so no
                                          //  kernel reads an unmapped one before the first YaRN fit)
        }
        if (s.n_rot == 64 && !g_rope_rows)   // the native and prompt-path rope kernels read it (mrope.hpp, SAGUARO_ROPE_TABLE=1)
        {   // (B0 too: a grown plain table is registered for its backed prefix - the trained positions - and
            //  grows with qsa_rope_grow; an ungrown one is whole, and says so, as its carve always was)
            std::lock_guard<std::mutex> lk(g_rope_mu);
            const RopeGrow* pr = rope_grown ? rope_grow_of(st.cos_tab) : nullptr;
            if (pr != nullptr) rope_registry_sync(*pr);
            else strata::kernels::rope_table_set(st.cos_tab, st.sin_tab, (int) max_cells, strata::kernels::rope_scaling());
        }
    }
    // the page table starts as the IDENTITY, which is the simplest legal mapping and what a caller that does
    // not page at all wants; a streamed state starts with nothing resident, a ring at `block % n_slots`.
    // (P124e: a pooled page table is written only where it is mapped - the fresh chunks' fill (-1 / the ring
    // formula) covers the start step below, and nothing reads an entry before its block is live.)
    if (p.mode == 0) {
        std::vector<int32_t> tab((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) i;
        cudaMemcpy(st.page_table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
    } else if (p.mode == 1) {
        // kv_stream_reset now PRESERVES ctl[kKvCtlLiveSlots] (the elastic window's live slot count), so the
        // control array is zeroed here: the carved arena is not guaranteed zeroed, and a state that never
        // engages the switch must read ctl[10] = 0 - the kernels then fall back to m.n_slots, exactly as today.
        cudaMemsetAsync(st.map.ctl, 0, (size_t) strata::kernels::kKvCtlInts * 4, nullptr);
        strata::kernels::kv_stream_reset(st.map, nullptr, pt_f ? 0 : pages);
    } else {
        strata::kernels::kv_ring_table(st.page_table, pt_f ? 0 : pages, p.slots, nullptr);
    }
    strata::core::device_sync();
    if (spool && !spool->arr.empty()) {   // nothing backed yet: qsa_slots_grow, from the device's slot budget
        std::lock_guard<std::mutex> lk(g_slot_mu);
        st.slot_elastic = (int32_t) g_slot_pools.size();
        g_slot_pools.push_back(std::move(spool));
    }
    if (fpool) {   // P124e: registered as a follow pool, and its start step backed now from new chunks
        std::lock_guard<std::mutex> lk(g_slot_mu);
        st.follow_elastic = (int32_t) g_slot_pools.size();
        g_slot_pools.push_back(std::move(fpool));
        SlotPool& fp = *g_slot_pools[(size_t) st.follow_elastic];
        // P124e (round 5, manager card): what the START STEP really costs - the load's accounting table says it.
        const uint64_t start_bytes = (uint64_t) follow_need_locked(fp, follow_start_cells()) * fp.range.granularity();
        const strata::core::DeviceNote start_note("the streamed states' context device state: the start step (backed)", start_bytes);
        std::vector<strata::core::VmmChunk> none2;   // (the load's start step maps the driver's fresh chunks, as ever)
        if (!follow_map_locked(fp, follow_start_cells(), none2, strata::core::VmmRoomStat())) {
            std::fprintf(stderr, "saguaro: KV streaming: backing a state's first context cells failed\n");
            return 0;
        }
    }
    // a solo session's state (qsa_set_vram_elastic_main): its first cells now, before anything at load uses it
    if (!elastic_slot && st.slot_elastic >= 0 && !qsa_slots_grow_fresh(st, 1)) {
        std::fprintf(stderr, "saguaro: KV streaming: backing a solo session state's first cells failed\n");
        return 0;
    }
    return c.used;
}

void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    // An elastic state zeroes what is mapped (the rest is zeroed when it is mapped).  With the resident window
    // on (SAGUARO_KV_RESIDENT_ELASTIC) the K/V pool arrays live in the window's VmmRange, not the slot pool,
    // so live_slots below is the START (st.n_slots) and the K/V memsets cover [0, n_slots) only: the window's
    // grown slots keep the previous conversation's K/V across session_zero.  That is safe - kv_stream_reset
    // clears the slot metadata over the full live range (ctl[10]), the page table is reset whole (every block
    // a miss, re-staged from the authoritative host copy) and the copy kernel overwrites a victim slot's data
    // before any read - stale data is never read.  Zeroing the grown window here would memset it whole at
    // every new conversation, the work the window exists to avoid.
    int64_t live_slots = st.kv_elastic >= 0 ? pool_slots_mapped(*g_pools[(size_t) st.kv_elastic]) : st.n_slots;
    int64_t pooled_rows = st.idx_pooled_rows;
    int64_t table_pages = st.n_pages;   // P124e: a follow pool's page table is written only where it is mapped
    if (st.slot_elastic >= 0) {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        const SlotPool& p = *g_slot_pools[(size_t) st.slot_elastic];
        live_slots = slot_units_mapped(p, true, st.n_slots);
        pooled_rows = slot_units_mapped(p, false, pooled_rows);
    }
    if (st.follow_elastic >= 0) {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        const SlotPool& p = *g_slot_pools[(size_t) st.follow_elastic];
        for (size_t ai = 0; ai < p.arr.size(); ++ai) {
            const int64_t u = strata::core::slot_units_in(p.arr[ai], slot_mapped_prefix(p, ai), p.range.granularity());
            if (!p.arr[ai].kv) pooled_rows = std::min(pooled_rows, u);
            else table_pages = std::min(table_pages, u);
        }
    }
    const size_t rows = (size_t) live_slots * s.n_head_kv * s.page_size;
    if (st.kv_hybrid) {
        cudaMemsetAsync(st.k_q, 0, rows * s.head_dim, cs);
        cudaMemsetAsync(st.k_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
        cudaMemsetAsync(st.v_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
    } else if (st.kv_q4) {
        cudaMemsetAsync(st.k_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
        cudaMemsetAsync(st.v_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
    } else if (st.kv_int8) {
        cudaMemsetAsync(st.k_q, 0, rows * s.head_dim, cs);
        cudaMemsetAsync(st.v_q, 0, rows * s.head_dim, cs);
        cudaMemsetAsync(st.k_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
        cudaMemsetAsync(st.v_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
    } else {
        cudaMemsetAsync(st.k_pool, 0, rows * s.head_dim * 2, cs);
        cudaMemsetAsync(st.v_pool, 0, rows * s.head_dim * 2, cs);
    }
    // A streamed state starts over with nothing resident. Its host copy is not cleared (GBs over PCIe per new
    // conversation): no reader names a cell before this sequence has written it, and a block copied in whole
    // carries the unwritten cells past the end, which nothing reads.
    if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, stream, table_pages);
    cudaMemsetAsync(st.idx_tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_dead, 0, (size_t) s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_pooled, 0,
                    (size_t) pooled_rows * s.idx_dim * strata::kernels::qsa_idx_key_bytes(st.idx_fp16), cs);
}

strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    strata::kernels::QsaAttnPools pools;
    pools.page_table = st.page_table;
    if (st.kv_hybrid) { pools.k_q = st.k_q; pools.k_scale = st.k_scale; pools.v_q4 = st.v_q4; }
    else if (st.kv_q4) { pools.k_q4 = st.k_q4; pools.v_q4 = st.v_q4; }
    else if (st.kv_int8) { pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale; }
    else { pools.k_pool = st.k_pool; pools.v_pool = st.v_pool; }
    return pools;
}

void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream) {
    if (st.kv_mode != 1) return;
    // P125z2 Part 1: the miss-resolve kernel READS the host copy - the RW:0 class of the same fault.  The
    // enqueue crosses the pool's gate (a pinned-whole copy pays one null test; never held across a sync).
    strata::core::HostGateGuard host_guard(st.host_gate);
    strata::kernels::kv_stream_resolve(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), ids, steps, n_q, cap,
                                       qsa_shapes(g), stream);
}

uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells) {    const QsaShapes s = qsa_shapes(g);    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);    uint64_t n = 0;    n += (uint64_t) q8k_bytes(g.n_embd);    n += (uint64_t) (g.n_embd / 32) * 34;
// block_q8_0
n += (uint64_t) g.n_embd * 2;    n += (uint64_t) g.n_head * 2 * g.head_dim * 4;    n += (uint64_t) g.n_head * g.head_dim * 4;    n += (uint64_t) g.n_head_kv * g.head_dim * 4 * 2;    n += (uint64_t) g.idx_key_dim * 4;    n += (uint64_t) g.idx_q_heads * g.idx_key_dim * 4;    // P124e (round 4): with the rule on, the block-score scratch (one fp32 per cell) lives in a follow range of
    // its own (session_init makes it before carving this arena) - not one more thing --max-context pins at load.
    if (!qsa_vram_follow_wanted()) n += (uint64_t) max_cells * 4;
    n += (uint64_t) cap * 4;    n += (uint64_t) cap * g.n_head_kv * g.head_dim * 2 * 2;    n += (uint64_t) g.n_head * g.head_dim * 4;
// attn
n += (uint64_t) g.n_head * g.head_dim * 2;
// attn16
n += (uint64_t) g.n_head * g.head_dim * 4;
// attn32
n += (uint64_t) q8k_bytes(g.n_head * g.head_dim);
// attn_q8k
n += strata::kernels::qsa_decode_attn_scratch_floats(cap, s) * 4 + 16;
// attn_scratch
return align_up16(n) + 256;}
uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b, float* cell_scores_follow) {    const QsaShapes s = qsa_shapes(g);    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);    Cursor c{(uint8_t*) base};    b.x_q8k = c.take_bytes(q8k_bytes(g.n_embd));    b.x_q8_0 = c.take_bytes((uint64_t) (g.n_embd / 32) * 34);    b.x_bf16 = c.take<uint16_t>((uint64_t) g.n_embd);    b.q_full = c.take<float>((uint64_t) g.n_head * 2 * g.head_dim);    b.qcur = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.kcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);    b.vcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);    b.idx_raw = c.take<float>((uint64_t) g.idx_key_dim);    b.q_idx = c.take<float>((uint64_t) g.idx_q_heads * g.idx_key_dim);    b.cell_scores = cell_scores_follow != nullptr ? cell_scores_follow : c.take<float>((uint64_t) max_cells);    b.ids = c.take<int32_t>((uint64_t) cap);    b.k_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);    b.v_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);    b.attn = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.attn16 = c.take<uint16_t>((uint64_t) g.n_head * g.head_dim);    b.attn32 = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.attn_q8k = c.take_bytes(q8k_bytes(g.n_head * g.head_dim));    b.attn_scratch = c.take<float>(strata::kernels::qsa_decode_attn_scratch_floats(cap, s));    return c.used;}
// ================================ PER-STAGE TIMING, DEBUG ONLY ================================
//
// **THE ENGINE SPENDS 1.047 ms PER LAYER WITH THE EXPERTS OFF, AND EVERY COST MODEL IN `bench/` PREDICTS LESS
// THAN HALF OF THAT.**  `dense_pass.exe` puts all 302 dense GEMVs at 11.64 ms/token and the 1.377 GiB of
// BF16/F32 weights they exclude at another ~5.9, so ~17.5 ms of the 50.25 ms captured no-pool floor is
// accounted for and ~33 ms is not.  Arithmetic has already discounted the obvious candidates - the GDN
// recurrence moves 6.2 MB of state per token, the QSA attention at 1,024 tokens is 75M MACs over twelve
// layers, and `gr_norm_kernel`'s 4-block launch moves 40 KB - so the attribution has to come from the engine.
//
// Event pairs are recorded per (layer, stage) and read once at the end, so **NOTHING IS SYNCHRONISED DURING
// THE RUN** and the measurement does not perturb what it measures.  That matters here more than usual: a
// per-stage `cudaEventSynchronize` would serialise the pipeline and report the serialised time.
//
// **IT CANNOT BE USED WITH CAPTURED GRAPHS.**  An event record inside a stream capture is silently dropped
// (round 199: 2 nodes for two kernels plus an event record, and the event never completed across a 41 ms
// graph), so this is gated on the `--no-capture` path where the layers are ordinary launches.
constexpr int STAGE_SLOTS = 20;

struct StageTimer {
    bool on = false;
    cudaEvent_t a[64][STAGE_SLOTS] = {};
    cudaEvent_t b[64][STAGE_SLOTS] = {};
    const char* names[STAGE_SLOTS] = {};
    int nslots = 0;
};

static StageTimer g_st;

bool stage_timing_enable() {
    if (g_st.on) return true;
    for (int l = 0; l < 64; ++l) {
        for (int s = 0; s < STAGE_SLOTS; ++s) {
            if (cudaEventCreate(&g_st.a[l][s]) != cudaSuccess) return false;
            if (cudaEventCreate(&g_st.b[l][s]) != cudaSuccess) return false;
        }
    }
    g_st.on = true;
    return true;
}

void stage_timing_name(int slot, const char* name) {
    if (slot >= 0 && slot < STAGE_SLOTS) {
        g_st.names[slot] = name;
        if (slot + 1 > g_st.nslots) g_st.nslots = slot + 1;
    }
}

void stage_mark_begin(int64_t layer, int slot, void* stream) { st_begin(layer, slot, stream); }
void stage_mark_end(int64_t layer, int slot, void* stream) { st_end(layer, slot, stream); }

static void st_begin(int64_t layer, int slot, void* stream) {
    if (g_st.on && layer < 64) cudaEventRecord(g_st.a[layer][slot], (cudaStream_t) stream);
}

static void st_end(int64_t layer, int slot, void* stream) {
    if (g_st.on && layer < 64) cudaEventRecord(g_st.b[layer][slot], (cudaStream_t) stream);
}

void stage_timing_report(int64_t n_layers) {
    if (!g_st.on) return;
    strata::core::device_sync();
    double tot[STAGE_SLOTS] = {};
    for (int s = 0; s < g_st.nslots; ++s) {
        for (int64_t l = 0; l < n_layers && l < 64; ++l) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, g_st.a[l][s], g_st.b[l][s]) == cudaSuccess) tot[s] += (double) ms;
        }
    }
    double sum = 0;
    for (int s = 0; s < g_st.nslots; ++s) sum += tot[s];
    std::fprintf(stderr, "\nper-stage GPU time, summed over %lld layers (one token):\n", (long long) n_layers);
    for (int s = 0; s < g_st.nslots; ++s) {
        std::fprintf(stderr, "  %-22s %8.3f ms/token   %6.3f ms/layer   %5.1f%%\n",
                     g_st.names[s] ? g_st.names[s] : "(unnamed)", tot[s], tot[s] / (double) n_layers,
                     sum > 0 ? 100.0 * tot[s] / sum : 0.0);
    }
    std::fprintf(stderr, "  %-22s %8.3f ms/token\n", "sum of stages", sum);
    // ---- THE PER-LAYER SPLIT, because the attention block is 55% of the token and the engine mixes two
    // entirely different attention implementations: GDN on 36 layers and QSA on the twelve where
    // `full_attention_interval` divides the index.  A single total cannot say which one is expensive, and the
    // two have nothing in common to optimise.
    std::fprintf(stderr, "\nper-layer, the attention block (ms).  A `*` marks a QSA layer:\n");
    double gdn = 0, qsa = 0;
    int ng = 0, nq = 0;
    for (int64_t l = 0; l < n_layers && l < 64; ++l) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, g_st.a[l][1], g_st.b[l][1]) != cudaSuccess) continue;
        const bool is_qsa = (l % 4) == 3;
        if (is_qsa) { qsa += ms; ++nq; } else { gdn += ms; ++ng; }
        std::fprintf(stderr, "  %s%2lld %7.3f%s", is_qsa ? "*" : " ", (long long) l, (double) ms,
                     ((l + 1) % 8 == 0) ? "\n" : "");
    }
    std::fprintf(stderr, "\n  GDN: %d layers, %.3f ms total, %.4f ms/layer\n", ng, gdn, ng ? gdn / ng : 0.0);
    std::fprintf(stderr, "  QSA: %d layers, %.3f ms total, %.4f ms/layer\n", nq, qsa, nq ? qsa / nq : 0.0);
}

// Declared here because `qsa_layer` is defined above `block_layer_pre`, where the body lives.  The dump buffer
// is a plain host pointer and the copy is a graph node of whichever layer's capture is running, so the helper
// needs nothing from the layer it is called for beyond its index.
static void dump_slot(float* dump, const ModelGeometry& g, int64_t layer, const float* src, uint64_t off,
                      uint64_t n, void* stream);
bool qsa_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base,               const QsaState& st, const QsaBuffers& b, const float* x, float* out, void* stream,               std::string& err, float* dump) {    using namespace strata::kernels;    const QsaShapes s = qsa_shapes(g);    const LayerView v(tables, layer);    const int64_t n_kv = pos + 1;    /* P7 audit: RoPE reads cos/sin row pos_base + pos, and the table holds max_cells rows. */    if ((int64_t) pos_base + pos >= st.max_cells || pos_base < 0) {        err = "qsa_layer: position " + std::to_string((long long) pos_base + pos) + " is outside the RoPE table (" + std::to_string((long long) st.max_cells) + " rows)";        return false;    }    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);
const auto normalize_rotate = [&](float* data, const WeightRef* norm, int rows, int cols) {
    try {
        if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, RMS_EPS, stream);
        else rms_norm_weighted(data, (const float*) norm->data, rows, cols, RMS_EPS, stream);
        if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), st.pos_dev, stream);
        else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, st.pos_dev, stream);
        return true;
    } catch (const std::exception& error) {
        err = v.name("qsa_norm_rope") + ": " + error.what();
        return false;
    }
};
// ---- resolve every tensor by name, and REFUSE rather than reading a null.  `check_layer` has already
// asserted the shapes at load time; a missing name here is a wiring mistake.
struct Req { const char* suf; };    const WeightRef* w_idxk = v.get("indexer.k_proj.weight");    const WeightRef* w_attnq = v.get("attn_q.weight");    const WeightRef* w_attnk = v.get("attn_k.weight");    const WeightRef* w_attnv = v.get("attn_v.weight");    const WeightRef* w_attno = v.get("attn_output.weight");    const WeightRef* w_idxq = v.get("indexer.q_proj.weight");    const WeightRef* w_qn = v.get("attn_q_norm.weight");    const WeightRef* w_kn = v.get("attn_k_norm.weight");    const WeightRef* w_iqn = v.get("indexer.q_norm.weight");    const WeightRef* w_ikn = v.get("indexer.k_norm.weight");    const char* missing = !w_idxk ? "indexer.k_proj.weight" : !w_attnq ? "attn_q.weight"                          : !w_attnk ? "attn_k.weight" : !w_attnv ? "attn_v.weight"                          : !w_attno ? "attn_output.weight" : !w_idxq ? "indexer.q_proj.weight"                          : !w_qn ? "attn_q_norm.weight" : !w_kn ? "attn_k_norm.weight"                          : !w_iqn ? "indexer.q_norm.weight" : !w_ikn ? "indexer.k_norm.weight" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }    if (pos < 0 || pos >= st.max_cells) {        err = "qsa_layer: pos " + std::to_string(pos) + " is outside the state's 0.." +              std::to_string(st.max_cells - 1);        return false;    }
// THE TWO BF16 PROJECTIONS: the arena holds them re-rounded to 2 B/elem, which is what `bf16_gemv` wants.
// Reading one as f32 would walk 2x its length inside the arena without faulting.
if (w_idxk->kind != WeightKind::Bf16InF32 || w_idxq->kind != WeightKind::Bf16InF32) {        err = v.name("indexer.*_proj.weight") + " must be engine form 1 (bf16); they are " +              std::to_string((int) w_idxk->kind) + " and " + std::to_string((int) w_idxq->kind);        return false;    }
// ---- 1. the three activation formats, once each
bool images_fused = false;
#if defined(SAGUARO_PRE75_BUILD)
if (strata::kernels::fuse_decode() && (!w_attnk->native_data || !w_attnv->native_data || !w_attnq->native_data)) {
    quantize_act_images(x, g.n_embd, b.x_q8_0, b.x_q8k,
                        native_bf16_projections ? nullptr : b.x_bf16, stream);   // ONE pass, was two or three
    images_fused = true;
}
#endif
if (!images_fused) {
    if (!w_attnk->native_data || !w_attnv->native_data || !w_attnq->native_data) {
        quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
        quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
    }
    if (!native_bf16_projections) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
}
// ---- 2. the step state: ONE H2D carries every per-token count the kernels need.  Nothing below passes a
// per-token scalar as an argument, which is what keeps this layer capturable.
//
// THE SOURCES ARE `st.host_step`/`st.host_pos`, WHICH LIVE AS LONG AS THE STATE DOES.  A stack array or a
// local vector here would be captured as a dangling POINTER and replayed as garbage - see the note in
// `layer.hpp`.  That is a silent failure, not a fault: the copy succeeds, the counts are wrong, and the
// token that comes out is plausible.
{        qsa_step_fill(st.host_step, pos, s);        for (int64_t h = 0; h < g.n_head; ++h) st.host_pos[h] = (int32_t) (pos_base + pos);
        int32_t* m_step = nullptr;
        int32_t* m_pos = nullptr;
        if (g_publish_kernel && cudaHostGetDevicePointer((void**) &m_step, st.host_step, 0) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &m_pos, st.host_pos, 0) == cudaSuccess) {
            strata::kernels::copy_i32_from_mapped(st.step, m_step, strata::kernels::kStepCount, stream);
            strata::kernels::copy_i32_from_mapped(st.pos_dev, m_pos, g.n_head, stream);
        } else
        if (cudaMemcpyAsync(st.step, st.host_step, qsa_step_bytes(), cudaMemcpyHostToDevice,                            (cudaStream_t) stream) != cudaSuccess ||            cudaMemcpyAsync(st.pos_dev, st.host_pos, (size_t) g.n_head * 4, cudaMemcpyHostToDevice,                            (cudaStream_t) stream) != cudaSuccess) {            err = "qsa_layer: the step-state upload failed";            return false;        }    }
// ---- 3. the indexer's RAW key (and, with the V100 switch, its QUERY in the same kernel; was two launches)
bool idx_pair = false;
#if defined(SAGUARO_PRE75_BUILD)
if (strata::kernels::fuse_decode()) {
    // two BF16 projections of the same x in ONE kernel: the query is needed only at step 7 and nothing in between
    // touches it, so computing it here changes no order that matters; `idx_raw` is still appended at step 5.
    project_bf16_pair(x, b.x_bf16, (const uint16_t*) w_idxk->data, b.idx_raw, g.idx_key_dim,
                      (const uint16_t*) w_idxq->data, b.q_idx, g.idx_q_heads * g.idx_key_dim, g.n_embd,
                      false, stream);
    idx_pair = true;
}
#endif
if (!idx_pair)
    project_bf16(x, b.x_bf16, (const uint16_t*) w_idxk->data, b.idx_raw, g.n_embd, g.idx_key_dim, false, stream);
// ---- 4. K and V, in Q8_K, then norm and rotate K only
SForm f_k, f_v, f_o, f_q;    if (!sform_of(*w_attnk, f_k, v.name("attn_k.weight"), err)) return false;    if (!sform_of(*w_attnv, f_v, v.name("attn_v.weight"), err)) return false;    if (!sform_of(*w_attno, f_o, v.name("attn_output.weight"), err)) return false;    if (!sform_of(*w_attnq, f_q, v.name("attn_q.weight"), err)) return false;    Planes p_k, p_v, p_o, p_q;    if (!plane_ptrs(*w_attnk, v.name("attn_k.weight"), p_k, err)) return false;    if (!plane_ptrs(*w_attnv, v.name("attn_v.weight"), p_v, err)) return false;    if (!plane_ptrs(*w_attno, v.name("attn_output.weight"), p_o, err)) return false;    if (!plane_ptrs(*w_attnq, v.name("attn_q.weight"), p_q, err)) return false;
// k and v, with the activation THIS layer's tensors ask for.  Both are K-quants in every QSA layer of this
// artifact, but the dispatch is here for the same reason it is in `gdn_layer`: the pack decides per tensor,
// and "it happens to be uniform here" is the assumption that was wrong for `attn_q`.
if (!gemv_quantized(*w_attnk, p_k, f_k, b.x_q8_0, b.x_q8k, b.kcur, g.n_embd, g.n_head_kv * g.head_dim,                        v.name("attn_k.weight"), stream, err, x)) return false;
    if (!gemv_quantized(*w_attnv, p_v, f_v, b.x_q8_0, b.x_q8k, b.vcur, g.n_embd, g.n_head_kv * g.head_dim,                        v.name("attn_v.weight"), stream, err, x, w_attnk->native_data && w_attnv->native_data)) return false;    dump_slot(dump, g, layer, b.vcur,                            (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim,                            (uint64_t) g.n_head_kv * g.head_dim, stream);
    if (!normalize_rotate(b.kcur, w_kn, (int) g.n_head_kv, (int) g.head_dim)) return false;
// ---- 5. into the cache, and the indexer's append (which pools AND rotates on a block completion).
// EVERY ENTRY POINT FROM HERE ON IS THE CAPTURABLE ONE: the per-token counts come from `st.step` and every
// launch is sized from a capacity in `st`/`b`, so this sequence can be captured and replayed.  The
// host-scalar wrappers would be correct here today and silently wrong in a graph.
// P125z2 Parts 1+2: the append below writes this token's row of the elastic host copy (the kernel takes the
// row from `st.step` - position `pos`), and the resolve further down READS the host copy on a cache miss:
// the enqueues cross the pool's gate (never across a sync; a pinned-whole copy pays one null test), and the
// host write is suppressed - with a ring event - if the registration does not cover this row.
strata::core::HostGateGuard host_guard(st.host_gate);
const bool host_covers = qsa_host_write_covers(st, pos + 1);
if (st.kv_hybrid) {
    // K8V4: only V is rotated (kv_q4.hpp's H); the scores pair unrotated q with unrotated INT8 K, and the
    // output - a mix of rotated values - is rotated back after attention. Each append/gather call folds the
    // unused half's lanes onto the used pool (a bit-identical duplicate write), so no kernel variants exist.
    // Streamed (--kv-resident), each half also writes its part of the host copy (kv_hybrid_*_half).
    strata::kernels::fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
    const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                       hv = strata::kernels::kv_hybrid_v_half(st.host);
    const bool mirror = st.host.present() && host_covers;   // P125z2: suppressed past the registration
    kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, st.step, b.kcur, b.kcur, s, stream,
                      mirror ? &hk : nullptr);
    strata::kernels::kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, st.step, b.vcur, b.vcur, s, stream,
                                       mirror ? &hv : nullptr);
} else {
if (st.kv_rot) {   // rotated K and V (kv_q4.hpp): Q4_0, and INT8 with SAGUARO_KV_ROT=1
    strata::kernels::fwht256_inplace_cuda(b.kcur, g.n_head_kv, stream);
    strata::kernels::fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
}
if (st.kv_q4) {
    strata::kernels::kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, st.step, b.kcur, b.vcur, s, stream, host_covers ? &st.host : nullptr);
} else if (st.kv_int8) kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, st.step, b.kcur, b.vcur, s, stream, host_covers ? &st.host : nullptr);    else kv_append_step(st.k_pool, st.v_pool, st.page_table, st.step, b.kcur, b.vcur, s, stream, host_covers ? &st.host : nullptr); }   /* not K8V4; P125z2: rows past the registration suppressed */    {        const uint64_t nvk = (uint64_t) g.n_head_kv * g.head_dim;        const uint64_t base = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim + 2 * nvk + 8;        if (!st.kv_int8 && !st.kv_hybrid) dump_slot(dump, g, layer, (const float*) st.k_pool, base, nvk / 2, stream);        if (!st.kv_int8 && !st.kv_hybrid) dump_slot(dump, g, layer, (const float*) st.v_pool, base + nvk / 2, nvk / 2, stream);        dump_slot(dump, g, layer, b.vcur, base + nvk, nvk, stream);        dump_slot(dump, g, layer, b.kcur, base + 2 * nvk, nvk, stream);    }    {        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};        if (native_qsa_indexer_enabled()) {
    try {
        native_qsa_indexer_append(b.idx_raw, st.step + kStepPos, pos_base,
            (const float*) w_ikn->data, RMS_EPS, ib, s, st.max_cells, rope_scaling(), stream);
    } catch (const std::exception& error) { err = v.name("native_indexer") + ": " + error.what(); return false; }
} else indexer_key_append(b.idx_raw, st.pos_dev, pos_base, (const float*) w_ikn->data, RMS_EPS, ib, s,
                          st.cos_tab, st.sin_tab, stream);    }
// ---- 6. the query projection, and the HALF-SPLIT into q and gate.
//
// **`attn_q` IS *NOT* ALWAYS Q2_0.**  It is Q2_0 on TWO of the twelve QSA layers, Q3_K on six and IQ4_XS on
// four, and this line used to call `s2_gemv_q8` unconditionally - so TEN of the twelve layers decoded an
// S4 code plane with a Q8_0 activation.  Both are "a quantized activation", both produce a plausible
// vector, and the difference is 0.6-1.4%.
if (!gemv_quantized(*w_attnq, p_q, f_q, b.x_q8_0, b.x_q8k, b.q_full, g.n_embd, g.n_head * 2 * g.head_dim,                        v.name("attn_q.weight"), stream, err, x, w_attnv->native_data && w_attnq->native_data)) return false;
// `per_head[:, :head_dim]` - the FIRST half of each head's 2*head_dim block, copied out contiguously so
// the norm and the rotation see whole rows.  A 2-D copy is a memcpy node, which captures (`pinned_capture`
// case A) and needs no kernel.
if (cudaMemcpy2DAsync(b.qcur, (size_t) g.head_dim * 4, b.q_full, (size_t) g.head_dim * 2 * 4,                          (size_t) g.head_dim * 4, (size_t) g.n_head, cudaMemcpyDeviceToDevice,                          (cudaStream_t) stream) != cudaSuccess) {        err = "qsa_layer: the q/gate split failed";        return false;    }    if (!normalize_rotate(b.qcur, w_qn, (int) g.n_head, (int) g.head_dim)) return false;
// ---- 7. the indexer's query: with the V100 switch it was projected at step 3 (paired with the raw key);
// the trunk projects it here.  Either way, norm and rotate it now.
if (!idx_pair) project_bf16(x, b.x_bf16, (const uint16_t*) w_idxq->data, b.q_idx, g.n_embd, g.idx_q_heads * g.idx_key_dim,
             false, stream);
if (!normalize_rotate(b.q_idx, w_iqn, (int) g.idx_q_heads, (int) g.idx_key_dim)) return false;
// ---- 8. score, select, gather, attend.  `max_blocks` and `cap` are CAPACITIES from the state, not this
// token's counts: a grid or a shared-memory size that follows the sequence length is baked into a captured
// graph, and the kernels guard for the surplus.    const
int64_t max_blocks = (st.max_cells / s.idx_block) + 2;
    if (g_fast_select) {
        // Plan v0.3 P7: block-level FP32 scores and a radix selection over blocks (qsa_select.hpp).
        qsa_block_scores(st.idx_pooled, st.idx_dead, b.q_idx, st.step, 1, max_blocks, s, b.cell_scores, stream);
        qsa_block_topk(b.cell_scores, st.step, 1, max_blocks, cap, s, b.ids, stream);
    } else {
    qsa_index_step(st.idx_pooled, b.q_idx, nullptr, s, st.step, max_blocks, b.cell_scores, stream);    topk_512_step(b.cell_scores, s, cap, st.step, b.ids, stream);
    }
    // KV streaming: every block the selection names is made resident before anything reads it
    qsa_kv_resolve(st, g, b.ids, st.step, 1, cap, stream);
    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(b.qcur, g.n_head, stream);   // <Hq, Hk> = <q, k>
    if (g_fast_attn && !native_flash_attn_short && dump == nullptr) {
        const strata::kernels::QsaAttnPools pools = qsa_attn_pools(st);
        strata::kernels::qsa_decode_attn_step(b.qcur, pools, b.ids, st.step, cap, s, b.attn_scratch, b.attn, stream);
    } else {
    if (st.kv_hybrid) {
        kv_gather_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, b.ids, st.step, cap, s,
                          b.k_scratch, b.k_scratch, stream);
        strata::kernels::kv_gather_q4_step(st.v_q4, st.v_q4, st.page_table, b.ids, st.step, cap, s,
                                           b.v_scratch, b.v_scratch, stream);
    }
    else if (st.kv_q4) strata::kernels::kv_gather_q4_step(st.k_q4, st.v_q4, st.page_table, b.ids, st.step, cap, s, b.k_scratch, b.v_scratch, stream);
    else if (st.kv_int8) kv_gather_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, b.ids, st.step, cap, s,                                 b.k_scratch, b.v_scratch, stream);
    else kv_gather_step(st.k_pool, st.v_pool, st.page_table, b.ids, st.step, cap, s, b.k_scratch, b.v_scratch,                   stream);
    if (native_flash_attn_short) {
    if (st.max_cells < 1 || st.max_cells > 256 || !st.attention_status || !st.host_step) {
        err = v.name("native_flash_attn") + ": short adapter requires context <=256 and persistent status storage";
        return false;
    }
    try {
        native_flash_attn_short_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap,
            (int) st.max_cells, s, b.attn, st.attention_status, nullptr, stream);
    } catch (const std::exception& error) { err = v.name("native_flash_attn") + ": " + error.what(); return false; }
    if (cudaMemcpyAsync(st.host_step + kStepCount, st.attention_status, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess) {
        err = v.name("native_flash_attn") + ": status readback failed"; return false;
    }
} else qsa_attend_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap, s, b.attn, nullptr, stream);
    }
    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(b.attn, g.n_head, stream);   // the output back: H is self-inverse
    dump_slot(dump, g, layer, b.attn, (uint64_t) 2 * g.n_embd + 2 * g.hc,                            (uint64_t) g.n_head * g.head_dim, stream);    {        const uint64_t vs = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim +                            (uint64_t) 2 * g.n_head_kv * g.head_dim;        dump_slot(dump, g, layer, (const float*) b.v_scratch, vs,                            (uint64_t) g.n_head_kv * g.head_dim / 2, stream);        dump_slot(dump, g, layer, (const float*) b.ids, vs + (uint64_t) g.n_head_kv * g.head_dim / 2, 4, stream);        dump_slot(dump, g, layer, (const float*) st.step,                            vs + (uint64_t) g.n_head_kv * g.head_dim / 2 + 4, 4, stream);    }
// ---- 9. Gate the attention output before its projection. Native CUDA keeps F32
// sigmoid/multiply arithmetic and uses Q8_1 for the native quantized projection.
// The canonical fallback retains its prior FP64 gate and Q8_K projection.
try {
    if (native_qsa_enabled()) native_qsa_gate_apply(b.attn, b.q_full, b.attn32, (int) g.n_head, (int) g.head_dim, stream);
    else qsa_gate_apply_f32(b.attn, b.q_full, s, b.attn32, stream);
} catch (const std::exception& error) { err = v.name("qsa_gate") + ": " + error.what(); return false; }
    if (!w_attno->native_data) quantize_q8_K(b.attn32, b.attn_q8k, g.n_head * g.head_dim, stream);
    if (w_attno->native_data) {
    if (!gemv_quantized(*w_attno, p_o, f_o, nullptr, b.attn_q8k, out,
        g.n_head * g.head_dim, g.n_embd, v.name("attn_output.weight"), stream, err, b.attn32)) return false;
} else {
    s_gemv_q8k_split(b.attn_q8k, p_o.codes, p_o.scales, p_o.offset, out,
                    g.n_head * g.head_dim, g.n_embd, f_o, stream);
}    return true;}
// ================================ THE DOORBELL ================================
namespace {}
// namespace
uint64_t doorbell_init(const ModelGeometry& g, int64_t k, Doorbell& db) {    db.n_embd = g.n_embd;    db.k = k;    uint64_t bytes = 0;
// ONE region per field, each MAPPED PINNED, so the device and the host have different pointers to the same
// bytes and no copy is needed to publish them.
auto alloc = [&](size_t n, void** h, void** d, const char* what) {        if (strata::mem_route::routed_cudaHostAlloc(h, n, cudaHostAllocMapped) != cudaSuccess) {            std::fprintf(stderr, "doorbell_init: cudaHostAlloc(%s) failed\n", what);            return false;        }        if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {            std::fprintf(stderr, "doorbell_init: cudaHostGetDevicePointer(%s) failed\n", what);            return false;        }        std::memset(*h, 0, n);        bytes += n;        return true;    };    if (!alloc((size_t) g.n_embd * 4, (void**) &db.h_x_f, (void**) &db.d_x_f, "x_f")) return 0;    if (!alloc((size_t) k * 4, (void**) &db.h_ids, (void**) &db.d_ids, "ids")) return 0;    if (!alloc((size_t) k * 4, (void**) &db.h_weights, (void**) &db.d_weights, "weights")) return 0;    if (!alloc(4, (void**) &db.h_seq, (void**) &db.d_seq, "seq")) return 0;    if (!alloc(4, (void**) &db.h_flag, (void**) &db.d_flag, "flag")) return 0;    return bytes;}
void doorbell_free(Doorbell& db) {    if (db.h_x_f) (void) cudaFreeHost(db.h_x_f);    if (db.h_ids) (void) cudaFreeHost(db.h_ids);    if (db.h_weights) (void) cudaFreeHost(db.h_weights);    if (db.h_seq) (void) cudaFreeHost(db.h_seq);    if (db.h_flag) (void) cudaFreeHost(db.h_flag);    db = Doorbell{};}
void doorbell_reset(const Doorbell& db) {
    if (db.h_seq) *db.h_seq = 0;
    if (db.h_flag) *(volatile uint32_t*) db.h_flag = 0;
}
// ================================ THE TWO ENDS OF A TOKEN ================================
bool embed_row(const WeightTable& tables, const ModelGeometry& g, int64_t token, float* out_dev,
               void* stream, std::string& err) {
    if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table (IQ model files)
        if (token < 0 || out_dev == nullptr) { err = "embed_row: invalid token or output"; return false; }
        ne->gather_one(token, out_dev, stream);
        return true;
    }
    const WeightRef* w = tables.find(EMBEDDING_NAME);
    if (w == nullptr) { err = "token_embd.weight is missing"; return false; }
    if (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8) {
        err = "embed_row: token_embd.weight is not an S2/S4/S8 tensor";
        return false;
    }
    if (w->codebook_iq4nl) {
        err = "embed_row: an IQ4NL embedding is not supported";
        return false;
    }
    if (w->data == nullptr || out_dev == nullptr || w->ne0 <= 0 || w->ne1 <= 0 ||
        w->ne0 != g.n_embd || w->group_elems <= 0 ||
        w->ne0 % w->group_elems != 0 || w->ne0 % (8 / w->code_bits) != 0) {
        err = "embed_row: invalid embedding pointers, dimensions or group size";
        return false;
    }
    if (token < 0 || token >= w->ne1) {
        err = "embed_row: token " + std::to_string(token) + " is outside 0.." + std::to_string(w->ne1 - 1);
        return false;
    }

    const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
    const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
    const uint64_t rows = (uint64_t) w->ne1;
    // Division-based checks avoid overflow in rows * row_bytes and reject partial
    // code/group rows before any device pointer arithmetic.
    if (w->codes_bytes > w->bytes || w->scales_bytes > w->bytes - w->codes_bytes ||
        w->offset_bytes != w->bytes - w->codes_bytes - w->scales_bytes ||
        w->codes_bytes % row_codes != 0 || w->codes_bytes / row_codes != rows ||
        w->codes_bytes % alignof(float) != 0 || w->scales_bytes % sizeof(float) != 0 ||
        (w->scales_bytes / sizeof(float)) % row_groups != 0 ||
        (w->scales_bytes / sizeof(float)) / row_groups != rows ||
        w->has_offset != (w->offset_bytes != 0) ||
        (w->has_offset && w->offset_bytes != w->scales_bytes)) {
        err = "embed_row: embedding planes do not match the loaded tensor shape";
        return false;
    }

    const auto* codes = static_cast<const uint8_t*>(w->data);
    const auto* scales = reinterpret_cast<const float*>(codes + w->codes_bytes);
    const auto* offsets = w->has_offset ? reinterpret_cast<const float*>(codes + w->codes_bytes + w->scales_bytes)
                                       : nullptr;
    const uint64_t group_offset = (uint64_t) token * row_groups;
    strata::kernels::embedding_gather(codes + (uint64_t) token * row_codes, scales + group_offset,
                                       offsets ? offsets + group_offset : nullptr, w->ne0,
                                       w->code_bits, w->code_bias, w->group_elems, out_dev, stream);
    return true;
}
bool lm_head_mix(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
                 void* stream, std::string& err) {
    const WeightRef* wn = tables.find("output_hc_norm.weight");
    const WeightRef* wd = tables.find("output_hc_down.weight");
    const WeightRef* wu = tables.find("output_hc_up.weight");
    if (!wn || !wd || !wu) {
        err = "lm_head: an output_hc_* weight is missing";
        return false;
    }
    if (wn->kind != WeightKind::F32 || wd->kind != WeightKind::Bf16InF32 ||
        wu->kind != WeightKind::Bf16InF32) {
        err = "lm_head: the output_hc_* weights have the wrong engine forms";
        return false;
    }
    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    strata::kernels::gr_read(bb.R, (const float*) wn->data, (const uint16_t*) wd->data,
                            (const uint16_t*) wu->data, nullptr, RMS_EPS, gs, bb.gr,
                            bb.mixed, bb.inject, stream);
    return true;
}

bool lm_head(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
             float* logits, void* stream, std::string& err) {
    const WeightRef* wo = tables.find("output.weight");
    if (!wo) { err = "output.weight is missing"; return false; }
    strata::kernels::SForm form;
    Planes planes;
    if (!sform_of(*wo, form, "output.weight", err) ||
        !plane_ptrs(*wo, "output.weight", planes, err)) return false;
    if (g.n_embd % Q8K_ELEMS_PER_BLOCK != 0) {
        err = "lm_head: n_embd is not a multiple of 256";
        return false;
    }
    if (!lm_head_mix(tables, g, bb, stream, err)) return false;
    strata::kernels::quantize_q8_K(bb.mixed, bb.head_q8k, g.n_embd, stream);
    return gemv_quantized(*wo, planes, form, bb.head_q8k, bb.head_q8k, logits,
                          g.n_embd, wo->ne1, "output.weight", stream, err);
}
// ================================ ONE WHOLE BLOCK ================================
uint64_t block_buffers_bytes(const ModelGeometry& g) {    const strata::kernels::GrShapes s{g.n_embd, g.hc, g.hc_lr};    uint64_t n = 0;    n += (uint64_t) g.hc * g.n_embd * 4;
// R
n += (uint64_t) g.n_embd * 4;
// mixed
n += (uint64_t) g.n_embd * 4;
// block_out
n += (uint64_t) g.hc * 4;
// inject
n += (uint64_t) g.hc * 4 * 2 + 32;
// inject2, gr_rs
n += q8k_bytes(g.n_embd);
// head_q8k
n += strata::kernels::gr_workspace_bytes(s);    return align_up16(n) + 256;}
uint64_t block_buffers_init(const ModelGeometry& g, void* base, BlockBuffers& b) {    const strata::kernels::GrShapes s{g.n_embd, g.hc, g.hc_lr};    Cursor c{(uint8_t*) base};    b.R = c.take<float>((uint64_t) g.hc * g.n_embd);    b.mixed = c.take<float>((uint64_t) g.n_embd);    b.block_out = c.take<float>((uint64_t) g.n_embd);    b.inject = c.take<float>((uint64_t) g.hc);    b.inject2 = c.take<float>((uint64_t) g.hc);    b.gr_rs = c.take<float>((uint64_t) g.hc);    b.head_q8k = c.take_bytes(q8k_bytes(g.n_embd));    uint8_t* grw = c.take_bytes(strata::kernels::gr_workspace_bytes(s));    strata::kernels::gr_workspace_init(s, grw, b.gr);    return c.used;}
// ---- THE HALF-LEVEL C1 ORACLE.  `dump` is a HOST buffer of `2 * n_embd + 2 * hc + n_head * head_dim` floats
// per layer; this enqueues one slice of it as a device-to-host copy.  **IT RUNS INSIDE THE CAPTURE**, which is
// the point: the copy becomes a node of that layer's graph and replays with it, so the layer functions stay one
// function each and no per-layer plumbing reaches `generate.cpp`.  A null `dump` is the default and skips the
// enqueue entirely, so the fast path records no extra node.
uint64_t dump_stride_floats(const ModelGeometry& g) {
    // Layout per layer, all in floats:
    //   [0, 2*n_embd)                     the two halves' block_out
    //   [2*n_embd, +2*hc)                 the two halves' inject
    //   [+NH*HD)                          the QSA pre-gate attention
    //   [+2*NKV*HD)                       the QSA RAW vcur  (as floats)
    //   [+NKV*HD/2)                       the gathered v_scratch, as fp16 pairs
    //   [+4) [+4)                         ids[0..3], then step[0..3]
    //   [+NKV*HD/2)                       the v_pool prefix, as fp16 pairs
    //   [+NKV*HD)                         the post-norm POST-ROPE kcur
    // The last four are what separate a wrong projection from a wrong pool round trip.
    const uint64_t nvk = (uint64_t) g.n_head_kv * g.head_dim;
    return (uint64_t) 2 * g.n_embd + (uint64_t) 2 * g.hc + (uint64_t) g.n_head * g.head_dim + 5 * nvk + 8;
}
static void dump_slot(float* dump, const ModelGeometry& g, int64_t layer, const float* src, uint64_t off,
                      uint64_t n, void* stream) {
    if (dump == nullptr || src == nullptr || n == 0) return;
    cudaMemcpyAsync(dump + (size_t) layer * dump_stride_floats(g) + off, src, n * sizeof(float),
                    cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}
static void dump_half(const BlockBuffers& bb, const ModelGeometry& g, int64_t layer, const float* src,
                      uint64_t off, uint64_t n, void* stream) {
    dump_slot(bb.dump, g, layer, src, off, n, stream);
}
bool block_layer_pre(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos,                     int32_t pos_base, const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb,                     const MoEBuffers& mb, int64_t k, const BlockBuffers& bb, void* stream, std::string& err,                     const Doorbell* db, const PleRun* ple, int half, int stage_prefix) {
    // ================================ THE PLE, AT LAYER 1 ONLY ================================
    //
    // **THIS IS THE CALL WHOSE ABSENCE FAILED GATE C1.**  Layer 1 carries the six `blk.1.ple_*` tensors and no
    // other layer does; every part of the module was built and parity-tested and none of it was reachable from
    // here.  The block's output is `hidden + gated + silu(conv)` on the RESIDUAL STACK ITSELF, so it is a
    // residual update applied BEFORE layer 1's own `gr_read` - which is what the architecture means by the
    // gathered rows arriving "before layer 2".
    //
    // **THE HASH AND THE GATHER ARE *NOT* HERE, AND THAT IS THE WHOLE REASON `ple_stage_token` EXISTS.**  Both
    // are HOST operations - the hash is 64-bit multiply/xor that `qwen4exp.cpp` says is host-side because "ggml
    // has no int64 and no xor", and the table is a host mapping.  This function is CAPTURED, so anything host
    // side in it runs ONCE, at capture time, and the graph then replays that result for every token: the engine
    // would gather the capture-time token's rows forever and produce a perfectly finite, perfectly stable,
    // completely wrong answer.  It is the same bug as the doorbell's cloned literal, and it is silent.
    //
    // So the driver calls `ple_stage_token` once per token, BEFORE the graphs, and what is captured here is only
    // the device half: `ple_block` reading `emb_dev`, and the history shift.
    const bool fused = g_fused_gr && stage_prefix == 0 && half == 0 &&
                       strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
    // layer-1's FFN write has not been applied to R yet - unless a control vector follows it, which needs R
    bool pending_ffn = fused && layer > 0 && !strata::kernels::cvec().covers(layer - 1);
    if (ple != nullptr && ple->ready() && layer == 1 && (half == 0 || half == 1)) {
        if (pending_ffn) {
            const strata::kernels::GrShapes gs0{g.n_embd, g.hc, g.hc_lr};
            gr_write(bb.R, bb.block_out, bb.inject2, gs0, bb.R, stream);
            pending_ffn = false;
        }
        const int64_t hcd = strata::kernels::NG_HC_DIM;
        strata::kernels::PleOut po;
        // Exports must not alias the block's internal workspace. The previous diagnostic views used a
        // different layout inside that workspace: exporting gated values overwrote normalized values
        // before the latter were copied to history. Allocate only the one export the recurrence needs.
        po.normalized = (float*) ((uint8_t*) ple->scratch + strata::kernels::ple_block_scratch_bytes());
        // `result` IS THE RESIDUAL, in place: the block computes `hidden[i] + gated[i] + conv[i]` elementwise,
        // so reading and writing `R` at the same index is well-defined.
        po.result = bb.R;
        try {
            strata::kernels::ple_block(ple->emb_dev, bb.R, ple->hist, ple->w, po, ple->scratch, stream);
        } catch (const std::exception& error) {
            err = std::string("block_layer_pre PLE: ") + error.what();
            return false;
        }

        // ---- AND THE HISTORY ADVANCES, ONCE PER TOKEN, WHICH IS WHAT MAKES IT A CONV HISTORY.
        //
        // `ple_block` deliberately does NOT write back to the history - "the caller keeps ownership of its
        // state and this stays a pure function of its inputs, which is what makes the chunked-versus-single-shot
        // property testable" - so the shift is here.  The layout is ROW-FASTEST (`hist[row + NG_HIST*channel]`,
        // from `ggml_reshape_3d(state, d_conv-1, conv_channels, n_seqs)`), so a row shift is a STRIDED copy of
        // NG_HIST-1 elements per channel and an append is a strided copy of one - not a flat memmove, which
        // would be the natural reading and would scramble the channels.
        strata::kernels::ple_history_advance(ple->hist, po.normalized, stream);
        if (cudaPeekAtLastError() != cudaSuccess) {
            err = "block_layer_pre: the PLE history shift failed";
            return false;
        }
    }
    const bool qsa = is_qsa_layer(g, layer);    const LayerView v(tables, layer);    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
// ---- the two halves' GR tensors.  Both halves have the same four names with a different prefix, and the
// prefix is the ONLY thing that distinguishes them - so it is built rather than written twice.
const char* pre[2] = {"hc_attn_", "hc_ffn_"};    const WeightRef* w_norm[2];    const WeightRef* w_down[2];    const WeightRef* w_up[2];    const WeightRef* w_inject[2];    for (int h = 0; h < 2; ++h) {        const std::string a = std::string(pre[h]) + "norm.weight";        const std::string d = std::string(pre[h]) + "down.weight";        const std::string u = std::string(pre[h]) + "up.weight";        const std::string i = std::string(pre[h]) + "inject.weight";        w_norm[h] = v.get(a.c_str());        w_down[h] = v.get(d.c_str());        w_up[h] = v.get(u.c_str());        w_inject[h] = v.get(i.c_str());        if (!w_norm[h] || !w_down[h] || !w_up[h] || !w_inject[h]) {            err = v.name((std::string(pre[h]) + "{norm,down,up,inject}.weight").c_str()) + " is missing";            return false;        }
// The GR weights are BF16 and the arena holds them re-rounded to 2 B/elem.  `gr_read` wants exactly
// that; handing it f32 bytes would walk 2x the tensor inside the arena without faulting.
if (w_down[h]->kind != WeightKind::Bf16InF32 || w_up[h]->kind != WeightKind::Bf16InF32 ||            w_inject[h]->kind != WeightKind::Bf16InF32 || w_norm[h]->kind != WeightKind::F32) {            err = v.name(pre[h]) + "has the wrong engine forms (norm must be F32, the other three bf16)";            return false;        }    }
// ---- half 1: the mixer
float* R = bb.R;
    // R0.11: WHICH STAGES TO RUN.  `stage_prefix == 0` means "as `half` says", so every caller that predates
    // this parameter is bit-for-bit unaffected; `stage_prefix == k` runs stages 0..k-1 and ignores `half`.
    const bool run0 = stage_prefix > 0 ? (stage_prefix >= 1) : (half == 0 || half == 1);
    const bool run1 = stage_prefix > 0 ? (stage_prefix >= 2) : (half == 0 || half == 1);
    const bool run2 = stage_prefix > 0 ? (stage_prefix >= 3) : (half == 0 || half == 1);
    const bool run3 = stage_prefix > 0 ? (stage_prefix >= 4) : (half == 0 || half == 2);
    const bool run4 = stage_prefix > 0 ? (stage_prefix >= 5) : (half == 0 || half == 2);        // R0.9: this is the MIXER half, and `half == 2` skips it entirely.  A `half` of 1 or 0 runs it,
    // and 0 is what every caller before this used.
    if (run0) {
st_begin(layer, 0, stream);
    if (fused) {
        strata::kernels::FusedGrArgs fa;
        fa.R = R; fa.R_out = R; fa.apply = pending_ffn; fa.bo_prev = bb.block_out; fa.inj_prev = bb.inject2;
        fa.w_norm = (const float*) w_norm[0]->data; fa.w_down = NativeDense::hc_bf16_view(*w_down[0], stream, 0, 1);
        fa.w_up = NativeDense::hc_bf16_view(*w_up[0], stream, 1, 1); fa.s_down = w_down[0]->q8_scale; fa.s_up = w_up[0]->q8_scale; fa.w_inject = (const uint16_t*) w_inject[0]->data;
        fa.eps = RMS_EPS; fa.lo = bb.gr.lo; fa.rs = bb.gr_rs; fa.inject_out = bb.inject; fa.mixed = bb.mixed;
        strata::kernels::fused_gr_read(fa, stream);
    } else {
    if (w_down[0]->q8_scale || w_up[0]->q8_scale) { err = "SAGUARO_HC_REQ8 needs the fused hyper-connection read"; return false; }    gr_read(R, (const float*) w_norm[0]->data, NativeDense::hc_bf16_view(*w_down[0], stream, 0, 1),            NativeDense::hc_bf16_view(*w_up[0], stream, 1, 1), (const uint16_t*) w_inject[0]->data, RMS_EPS, gs, bb.gr, bb.mixed,            bb.inject, stream);
    }
    st_end(layer, 0, stream);    dump_half(bb, g, layer, bb.inject, 2 * g.n_embd, g.hc, stream);        }
    if (run1) {
    st_begin(layer, 1, stream);    if (qsa) {        if (!qsa_layer(tables, g, layer, pos, pos_base, qst, qb, bb.mixed, bb.block_out, stream, err,                            bb.dump))            return false;    } else {        if (!gdn_layer(tables, g, layer, gb, bb.mixed, bb.block_out, stream, err)) return false;    }    st_end(layer, 1, stream);    dump_half(bb, g, layer, bb.block_out, 0, g.n_embd, stream);        }
    if (run2) {
    st_begin(layer, 2, stream);    if (!fused) gr_write(R, bb.block_out, bb.inject, gs, R, stream);    st_end(layer, 2, stream);
// ---- half 2, UP TO AND INCLUDING THE ROUTER.  `gr_read` leaves the normed activation in `bb.mixed` and
// the per-stream injection in `bb.inject`, and BOTH must survive until `block_layer_post` runs - which is
// the contract the two functions have with each other and with the host loop's ordering.
    }
    // R0.9: the FFN front and the ROUTER.  It reads `bb.mixed`/`bb.inject`, which the mixer left -
    // the same contract `block_layer_post` has, and the reason the two are only meaningful in order.
    if (run3) {
st_begin(layer, 3, stream);
    if (fused) {
        strata::kernels::FusedGrArgs fa;
        fa.R = R; fa.R_out = R; fa.apply = true; fa.bo_prev = bb.block_out; fa.inj_prev = bb.inject;
        fa.w_norm = (const float*) w_norm[1]->data; fa.w_down = NativeDense::hc_bf16_view(*w_down[1], stream, 0, 1);
        fa.w_up = NativeDense::hc_bf16_view(*w_up[1], stream, 1, 1); fa.s_down = w_down[1]->q8_scale; fa.s_up = w_up[1]->q8_scale; fa.w_inject = (const uint16_t*) w_inject[1]->data;
        fa.eps = RMS_EPS; fa.lo = bb.gr.lo; fa.rs = bb.gr_rs; fa.inject_out = bb.inject2; fa.mixed = bb.mixed;
        strata::kernels::fused_gr_read(fa, stream);
    } else {
    if (w_down[1]->q8_scale || w_up[1]->q8_scale) { err = "SAGUARO_HC_REQ8 needs the fused hyper-connection read"; return false; }    gr_read(R, (const float*) w_norm[1]->data, NativeDense::hc_bf16_view(*w_down[1], stream, 0, 1),            NativeDense::hc_bf16_view(*w_up[1], stream, 1, 1), (const uint16_t*) w_inject[1]->data, RMS_EPS, gs, bb.gr, bb.mixed,            bb.inject, stream);
    }
    st_end(layer, 3, stream);        }
    if (run4) {
    st_begin(layer, 4, stream);    {        const bool ok = moe_route(tables, g, layer, k, mb, bb.mixed, stream, err, db);        st_end(layer, 4, stream);        if (!ok) return false;    }
    // Plan v0.3 P3: after the ring, so the GPU computes the shared expert while the host runs the pool.
    if (g_shared_early && !moe_shared(tables, g, layer, mb, bb.mixed, stream, err)) return false;
    }
    // Every stage this call was asked to run has run.  There is no other way out: the old `return ok;`
    // lived inside the stage-4 block and restructuring that left the function with no return at all.
    return true;
}
bool ple_issue_token(const PleRun& p, std::string& err) {
    if (!p.ready()) { err = "ple_issue_token: the PLE run is not ready"; return false; }
    uint32_t rows[strata::kernels::PLE_N_HEADS];
    strata::kernels::ngram_rows(p.token, p.prev, 1, p.consts, rows);
    if (!p.table->issue(rows)) { err = "ple_issue_token: the previous token's rows were never collected"; return false; }
    return true;
}

bool ple_finish_token(const PleRun& p, void* stream, std::string& err) {
    if (!p.ready()) { err = "ple_finish_token: the PLE run is not ready"; return false; }
    if (!p.table->collect(p.emb_host, err)) { err = "ple_finish_token: " + err; return false; }
    if (cudaMemcpyAsync(p.emb_dev, p.emb_host, (size_t) strata::kernels::NG_N_EMBD * sizeof(float),
                        cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess) {
        err = "ple_finish_token: the row upload failed";
        return false;
    }
    return true;
}

bool ple_stage_token(const PleRun& p, void* stream, std::string& err) {
    if (!ple_issue_token(p, err)) return false;
    return ple_finish_token(p, stream, err);
}

uint64_t ple_run_scratch_bytes() {
    // Internal workspace followed by a disjoint normalized export used for the next history row.
    return strata::kernels::ple_block_scratch_bytes() + strata::kernels::NG_HC_DIM * sizeof(float);
}

bool block_layer_post(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k,                      const MoEBuffers& mb, const BlockBuffers& bb, const float* parts, void* stream,                      std::string& err) {    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
// `bb.mixed` and `bb.inject` are what `block_layer_pre` left, and NOTHING between the two calls may touch
// them - that is what makes `post[l]` safe to launch after the host has run the pool.
st_begin(layer, 5, stream);
    if (g_shared_early ? !moe_combine_parts(g, layer, k, mb, parts, bb.block_out, stream, err)
                       : !moe_finish(tables, g, layer, k, mb, bb.mixed, parts, bb.block_out, stream, err)) return false;
    st_end(layer, 5, stream);    dump_half(bb, g, layer, bb.block_out, (uint64_t) g.n_embd, g.n_embd, stream);    dump_half(bb, g, layer, bb.inject, (uint64_t) 2 * g.n_embd + g.hc, g.hc, stream);    st_begin(layer, 6, stream);
    const bool steer = strata::kernels::cvec().covers(layer);   // --control-vector-scaled: after this write
    try {
        if (!(g_fused_gr && strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr))) {
            gr_write(bb.R, bb.block_out, bb.inject, gs, bb.R, stream);
            if (steer) strata::kernels::cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false, stream);
        } else if (layer == g.n_layers - 1) {
            gr_write(bb.R, bb.block_out, bb.inject2, gs, bb.R, stream);   // materialise R for the head
            if (steer) strata::kernels::cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false, stream);
        } else if (steer) {
            // the write the next layer's fused read would have folded, then the vector
            strata::kernels::cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, bb.block_out, g.n_embd, bb.inject2, g.hc,
                                        true, stream);
        }
    } catch (const std::exception& e) {
        err = std::string("block_layer_post: ") + e.what();
        return false;
    }
    st_end(layer, 6, stream);    return true;}
bool block_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base,                 const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb, const MoEBuffers& mb,                 int64_t k, const BlockBuffers& bb, const float* parts, void* stream, std::string& err,                 const Doorbell* db, const PleRun* ple) {
// The two halves back to back.  `parts` must be THIS layer's experts and must be ready before the call -
// which holds for `session_token`, where the caller supplies them, and does NOT hold for a host loop that
// has only just seen the router.  That is why the captured path calls the halves separately.
if (!block_layer_pre(tables, g, layer, pos, pos_base, gb, qst, qb, mb, k, bb, stream, err, db, ple))        return false;    return block_layer_post(tables, g, layer, k, mb, bb, parts, stream, err);}}
// namespace strata::core
