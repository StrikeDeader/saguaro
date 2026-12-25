#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/kernel_settings.hpp"   // settings-1311-env-to-toml: hc_p40 / qkv_packed (was SAGUARO_HC_P40 / SAGUARO_QKV_PACKED)
#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/native_dense.hpp"
#include <cstdlib>
#include "saguaro_qfn/core/weights.hpp"
#include "saguaro_qfn/artifact/gguf_reader.hpp"
#include "saguaro_qfn/kernels/dequant_bf16.hpp"
#include "saguaro_qfn/kernels/fused_gr.hpp"
#include "saguaro_qfn/kernels/gfx_arch.hpp"
#include "saguaro_qfn/kernels/native_mmvq.hpp"
#include "saguaro_qfn/kernels/q8_one_copy_rule.hpp"
#include "saguaro_qfn/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
// `load` makes one cudaMalloc per projection matrix, and the driver backs each call with 2 MiB granules
// (measured on the RTX 5060: 300 buffers of 6.73 MiB asked 2019 MiB and cost 2400).  So a stage's real
// footprint is the granule-rounded sum, not the payload sum.  This rule - a granule for every matrix of a
// MiB or more, the payload for the rest - prices the iq3_s pack's 300 matrices at 2255 MiB where they
// really take 2238 (+0.8%).  It over-prices, which is the safe side.  (Pricing every matrix at a granule is
// far worse, 2378 MiB: the driver packs the sub-MiB matrices into the slack of the rounded ones.)
constexpr uint64_t kAllocGranule = 2ull << 20;
constexpr uint64_t kSmallAlloc = 1ull << 20;
uint64_t alloc_bytes(uint64_t bytes) {
    return bytes < kSmallAlloc ? bytes : (bytes + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
}
// The build's GPU backend.  The prompt path's quantized MMQ (SAGUARO_DENSE_MMQ) is compiled HIP-only and reads the
// GGUF blocks with no packed-planes reader, so the one copy's per-matrix guard (q8_one_copy_rule.hpp) is inert on a
// CUDA build.  SAGUARO_USE_HIP is the HIP backend's define (cmake/hip_backend.cmake's strata_hip_runtime) - the same
// one hc_q8_env() below reads.
#if defined(SAGUARO_USE_HIP)
constexpr bool kHipBuild = true;
#else
constexpr bool kHipBuild = false;
#endif
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
// S23 experiment (SAGUARO_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
bool hc_q8_env() {
    // Qwen4 (every card, no switch): the GGUF's Q8_0 hyper-connection projections ARE the model's weights - the pack's
    // BF16 copy rounds them (max |err| 0.0078 on UD-Q4_K_XL), so the decode reads the Q8_0 rows (dequantized exactly).
    // Flash-Next - SAGUARO_HC_Q8: 1 = on (a Q8_0 copy quantized at load); 0 = off; unset / auto = on for gfx12 (RDNA4:
    // the R9700 decode +2.5 to +4%, KL 0.0003-0.0010 over its noise floor) unless SAGUARO_GFX12_DEFAULTS=0; also on for
    // gfx1151 (Strix Halo, SAGUARO_HC_Q8=0 turns it off), off elsewhere
    static const bool on = [] {
        if (::strata::geo::kQwen4) return true;
        const char* v = std::getenv("SAGUARO_HC_Q8");
        if (v != nullptr && v[0] == '1') return true;
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return false;
#if defined(SAGUARO_USE_HIP)
        {   // Strix Halo (gfx1151): on by default (decode +9.5%, json/code/tool/chat/agent +7.9..+10.7%); the answers differ in
            // near-tie tokens by about the size of the engine's own CPU-vs-GPU expert rounding (docs/AMD_HIP.md);
            // SAGUARO_HC_Q8=0 keeps the bf16 read
            int dev1151 = 0;
            cudaDeviceProp p1151;
            const bool g1151 = cudaGetDevice(&dev1151) == cudaSuccess && cudaGetDeviceProperties(&p1151, dev1151) == cudaSuccess &&
                               strata::kernels::gfx_arch_is_gfx1151(p1151.gcnArchName);
            (void) cudaGetLastError();
            if (g1151) {
                std::fprintf(stderr, "saguaro: Strix Halo (gfx1151): 8-bit hyper-connection weights are on (decode about 9%% faster, "
                                     "answers can differ in near-tie tokens); SAGUARO_HC_Q8=0 keeps the bf16 read\n");
                return true;
            }
        }
        const char* d = std::getenv("SAGUARO_GFX12_DEFAULTS");
        if (d != nullptr && d[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp p;
        const bool g12 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        (void) cudaGetLastError();
        if (g12) std::fprintf(stderr, "saguaro: gfx12 (RDNA4): the hyper-connection projections are read as Q8_0 (quantized at load, "
                                      "decode faster, answers differ slightly); SAGUARO_HC_Q8=0 keeps the bf16 read\n");
        return g12;
#else
        return false;
#endif
    }();
    return on;
}
bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                     ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight",
                                     // Qwen4's merged down + inject rows (WeightTable's row views; the views take the rows)
                                     ".hc_attn_down_inject.weight", ".hc_ffn_down_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// S25: the GGUF keeps the inject rows as F32 - quantized here to Q8_0 (ggml's reference rounding) so the Q8_0 read
// covers every hc projection
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
// A bf16 matrix (the pack file's values) as Q8_0, ggml's reference rounding; the blocks are independent, so a few threads
std::vector<uint8_t> q8_0_of_bf16(const uint16_t* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // an in-file NextN block past the trunk (CYBER-FROST: blk.48) is not run: its projections stay in the file
    if (std::strtol(name.c_str() + 4, nullptr, 10) >= strata::core::kCompiledGeometry.n_layers) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".attn_qkv_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
struct DeviceFree { void operator()(void* p) const { if (p) strata::mem_route::routed_cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    DevicePtr data;
    DevicePtr packed;   // SAGUARO_Q8_PACKED=1 copy, or null
    bool planes = false;   // SAGUARO_Q8_SM60 one copy: `data` holds the packed planes, no GGUF blocks
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && strata::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
// The byte walk `load` does for the layers [lb, le), without the allocations: the same filters in the same order,
// reading the GGUF headers and the canonical table only, so it needs no device.  A later stage's projections are not
// on the card when the split search prices that stage, and `load` runs one cudaMalloc per matrix (#1238).  The two
// have to stay in step.  A repeated name is skipped rather than refused (`load` refuses it).
bool NativeDense::weight_bytes_for(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t lb, int64_t le, uint64_t& out, std::string& err) {
    out = 0;
    try {
        std::set<std::string> seen;
        uint64_t total = 0;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key)) continue;
                if (tensor.name.rfind("blk.", 0) == 0) {
                    const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                    if (l < lb || l >= le) continue;
                }
                if (!seen.insert(tensor.name).second) continue;
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                const auto& ref = found->second;
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                total += alloc_bytes(strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1));
            }
        }
        out = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
// p3-plan-at-load (Q16): the whole model's served matrices, the GGUF headers only - the same filters as
// served_names (the set the canonical arena skips) and the same per-matrix figure as weight_bytes_for
// (native_mmvq_weight_bytes, rounded to the granule), with no canonical table and no device.  The plan's
// must-stay weights price the native dense with it before the weights move; a repeated name is skipped
// rather than refused (`load` refuses it, and the plan is an estimate, not the load's verdict).
// B12 (nits-g3): beside the served matrices, the hyper-connection Q8_0 copies `load`'s hc_q8_env() block
// uploads from the same shard headers after the gate (the Q8_0 hc rows, Qwen4's merged ssm_beta_alpha /
// ple_value rows and its Q4_K / Q6_K hc_*_up rows - none of them in eligible's suffix set, so the served
// walk alone under-priced them by ~0.3-0.5 GiB on Qwen4 and the gate could pass a load that then failed).
// The same predicates as `load`'s block, minus its canonical-table lookups (the estimate counts a matrix
// `load` would refuse, as above); the bf16 requantization block stays the load's (it needs the table).
bool NativeDense::served_weight_bytes(const std::vector<std::string>& shards, bool include_ple_key,
                                      uint64_t& out, std::string& err) {
    out = 0;
    try {
        std::set<std::string> seen;
        uint64_t total = 0;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key)) continue;
                if (!seen.insert(tensor.name).second) continue;
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                if (tensor.shape.size() != 2) continue;
                total += alloc_bytes(strata::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) tensor.shape[0], (int) tensor.shape[1]));
            }
        }
        if (hc_q8_env()) {
            std::set<std::string> hc_seen;
            for (const auto& path : shards) {
                strata::GgufFile gguf(path);
                for (const auto& tensor : gguf.tensors()) {
                    if (tensor.shape.size() != 2) continue;
                    const bool ab = ::strata::geo::kQwen4 && (tensor.name.ends_with(".ssm_beta_alpha.weight") ||
                                                              tensor.name == "blk.1.ple_value.weight");
                    const bool kq_up = ::strata::geo::kQwen4 && (tensor.type == 12 || tensor.type == 14) &&
                                       tensor.name.ends_with("_up.weight") && hc_q8_name(tensor.name);
                    if (((tensor.type != 8 || !(hc_q8_name(tensor.name) || ab)) && !kq_up)) continue;
                    if (!hc_seen.insert(tensor.name).second) continue;
                    total += kq_up
                        ? (uint64_t) strata::kernels::native_mmvq_weight_bytes(
                              (int) tensor.type, (int) tensor.shape[0], (int) tensor.shape[1])
                        : (uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1];
                }
            }
        }
        out = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

// SAGUARO_HC_Q8 without a bf16 copy: the two dequantization scratches (one bf16 matrix each) of `hc_bf16_view`, per device,
// allocated by `load` - never on first use, so a graph capture cannot meet the allocation
static void* g_hc_scratch[64][2][2] = {};     // [device][class][slot]
static cudaEvent_t g_hc_ev[64][2] = {};        // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};

NativeDense::~NativeDense() {
    for (auto& dev : g_hc_scratch)
        for (auto& cl : dev)
            for (void*& b : cl)
                if (b != nullptr && std::find(weights_.begin(), weights_.end(), b) != weights_.end()) b = nullptr;
    for (const void* p : packed_keys_) strata::kernels::native_q8_0_packed_unregister(p);
    for (const void* p : hc_p40_keys_) strata::kernels::hc_p40_forget(p);
    for (const void* p : qkv_packed_keys_) strata::kernels::native_q8_0_sm60_release(p);   // (the packed planes the kernel side owns)
    if (scratch_) strata::mem_route::routed_cudaFree(scratch_);
    for (void* p : weights_) strata::mem_route::routed_cudaFree(p);
}

void NativeDense::release_second_copies() {
    for (size_t i = 0; i < hc_p40_keys_.size(); ++i) {
        strata::kernels::hc_p40_forget(hc_p40_keys_[i]);
        void* p = hc_p40_copies_[i];
        if (p != nullptr) {
            auto it = std::find(weights_.begin(), weights_.end(), p);
            if (it != weights_.end()) *it = nullptr;   // (the destructor's cudaFree of a null is a no-op)
            strata::mem_route::routed_cudaFree(p);
        }
    }
    hc_p40_keys_.clear();
    hc_p40_copies_.clear();
    for (const void* p : qkv_packed_keys_) strata::kernels::native_q8_0_sm60_release(p);
    qkv_packed_keys_.clear();
    second_copy_default_ = false;
    second_copy_forced_ = false;
    second_copy_bytes_ = 0;
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        std::vector<Pending> pending;
        std::vector<WeightRef*> bf16_refs;   // (Qwen4 BF16 projections: native_type 30, native_data = the arena's bytes)
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, allocated = 0;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        std::set<std::string> merged_parents;
        for (const auto& [vn, mv] : table.merged_views()) merged_parents.insert(mv.parent);
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                err = strata::check_engine_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                // the uploads below read these: ask for them now so the reads overlap
                if (eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                    strata::kernels::native_mmvq_supported(tensor.type))
                    strata::platform::advise_willneed(gguf.tensor_data(tensor), bytes);
            }
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                // Qwen4's UD-Q8_K_XL keeps attention / ssm_out / the shared expert in BF16: those are read in place from
                // the arena (the pack's bytes are the GGUF's) by the BF16 GEMVs, with float activations
                if (::strata::geo::kQwen4 && tensor.type == 30 && ref.data != nullptr && tensor.shape.size() == 2 &&
                    tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1 &&
                    ref.bytes == (uint64_t) ref.ne0 * (uint64_t) ref.ne1 * 2) {
                    bf16_refs.push_back(&ref);
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                const bool packable = tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&   // the PLE has its own kernel
                    !tensor.name.ends_with(".attn_qkv_gate.weight") &&   // read through row views (merged_views)
                    strata::kernels::native_q8_0_packed_enabled() &&
                    strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1);
                // The one copy: only the packed planes go up, and every reader takes them (decode GEMVs, the prompt
                // GEMMs' dequant) - not a merged parent, whose views read its GGUF rows at an offset, and not while the
                // prompt path's quantized MMQ (SAGUARO_DENSE_MMQ, HIP-only) could read them: it has no planes reader.
                // q8_one_copy_matrix_ok is the one place the decision is written (q8_one_copy_rule.hpp, tested); on a
                // CUDA build (kHipBuild false) the prompt guard is inert and this is the condition it was before.
                const bool one_copy = strata::kernels::q8_one_copy_matrix_ok(
                    packable, strata::kernels::native_q8_0_one_copy(), !merged_parents.count(tensor.name),
                    ::strata::geo::kQwen4, std::getenv("SAGUARO_Q8_ONE_COPY"), kHipBuild, std::getenv("SAGUARO_DENSE_MMQ"));
                std::vector<uint8_t> planes;
                if (one_copy) {
                    planes.resize(bytes);
                    strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), planes.data(), (int) ref.ne0,
                                                           (int) ref.ne1);
                }
                void* allocation = nullptr;
                auto status = strata::mem_route::routed_cudaMalloc(&allocation, bytes);
                DevicePtr data(allocation);
                if (status == cudaSuccess)
                    status = cudaMemcpy(data.get(), one_copy ? (const void*) planes.data() : gguf.tensor_data(tensor), bytes,
                                        cudaMemcpyHostToDevice);
                if (status != cudaSuccess) {
                    err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                allocated += alloc_bytes(bytes);
                if (one_copy) {
                    pending.push_back(Pending{&ref, (int) tensor.type, bytes, std::move(data), DevicePtr(), true});
                    continue;
                }
                // SAGUARO_Q8_PACKED=1: a second, packed copy of an eligible Q8_0 matrix for the decode MMVQ (the GGUF
                // copy stays: the prompt path's GEMMs read it).
                DevicePtr packed;
                if (packable) {
                    std::vector<uint8_t> host(bytes);
                    strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), host.data(), (int) ref.ne0,
                                                           (int) ref.ne1);
                    void* packed_allocation = nullptr;
                    auto packed_status = strata::mem_route::routed_cudaMalloc(&packed_allocation, bytes);
                    packed.reset(packed_allocation);
                    if (packed_status == cudaSuccess)
                        packed_status = cudaMemcpy(packed.get(), host.data(), bytes, cudaMemcpyHostToDevice);
                    if (packed_status != cudaSuccess) {
                        err = "native dense packed upload " + tensor.name + ": " + cudaGetErrorString(packed_status);
                        return false;
                    }
                }
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, std::move(data), std::move(packed)});
            }
            if (hc_q8_env())
                for (const auto& tensor : gguf.tensors()) {
                    // (S25: the F32 inject rows hold BF16-exact values: the read takes the pack's BF16 rows)
                    // Qwen4: the GDN gates' merged ssm_beta_alpha too (gdn_ab_multi_q8 reads its Q8_0 rows)
                    const bool ab = ::strata::geo::kQwen4 && (tensor.name.ends_with(".ssm_beta_alpha.weight") ||
                                                              tensor.name == "blk.1.ple_value.weight");   // (PleWeights::value_native_data)
                    // Qwen4's lower quants store hc_*_up as Q4_K / Q6_K (one 256-value block a row): the read takes those rows too
                    const bool kq_up = ::strata::geo::kQwen4 && (tensor.type == 12 || tensor.type == 14) &&
                                       tensor.name.ends_with("_up.weight") && hc_q8_name(tensor.name);
                    if (((tensor.type != 8 || !(hc_q8_name(tensor.name) || ab)) && !kq_up) ||
                        tensor.shape.size() != 2) continue;
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr) continue;
                    auto& ref = found->second;
                    if (tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 % (kq_up ? 256 : 32) != 0) {
                        err = "native dense (SAGUARO_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t bytes = kq_up ? (uint64_t) strata::kernels::native_mmvq_weight_bytes((int) tensor.type, (int) ref.ne0, (int) ref.ne1)
                                                 : (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                    void* p = nullptr;
                    if (strata::mem_route::routed_cudaMalloc(&p, bytes) != cudaSuccess ||
                        cudaMemcpy(p, gguf.tensor_data(tensor), bytes,
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (SAGUARO_HC_Q8) upload " + tensor.name; return false;
                    }
                    ref.hc_q8 = p;
                    ref.hc_q8_type = kq_up ? (int) tensor.type : 8;
                    weights_.push_back(p);
                    hc_q8_bytes += bytes;
                }
        }
        if (hc_q8_env())   // Qwen4's merged hc_*_down_inject: the down and inject views read the parent's GGUF Q8_0 rows
            for (const auto& [vn, mv] : table.merged_views()) {
                const auto pa = table.table_.find(mv.parent);
                const auto vi = table.table_.find(vn);
                if (pa == table.table_.end() || vi == table.table_.end() || pa->second.hc_q8 == nullptr || vi->second.hc_q8) continue;
                vi->second.hc_q8 = (const uint8_t*) pa->second.hc_q8 + (uint64_t) mv.first_row * (uint64_t) (pa->second.ne0 / 32) * 34;
            }
        if (hc_q8_env()) {
            // a bf16 pack stores no Q8_0 copy: quantize the layers' down / up projections. A row the arena kept
            // (--keep-canonical, a layer split) is quantized on the GPU from the arena's bf16; a skipped row (the
            // single-GPU default: add_hc_skip) from the pack file on the host, and has no bf16 copy at all. The
            // inject rows stay bf16 (82 KB), the final mixer stays bf16 (it runs once a window).
            uint64_t made = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                const bool skipped = ref.data == nullptr;
                if (skipped && ref.resident) continue;
                if (ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 || (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                    err = "native dense (SAGUARO_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                const uint64_t nb = (uint64_t) ref.elements / 32, bytes = nb * 34;
                void* p = nullptr;
                if (strata::mem_route::routed_cudaMalloc(&p, bytes) != cudaSuccess) { err = "native dense (SAGUARO_HC_Q8) alloc " + name; return false; }
                weights_.push_back(p);
                if (skipped) {
                    std::vector<uint16_t> host;
                    if (!table.read_bf16_host(name, host, err)) return false;
                    const std::vector<uint8_t> q8 = q8_0_of_bf16(host.data(), (uint64_t) host.size());
                    if (cudaMemcpy(p, q8.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (SAGUARO_HC_Q8) upload " + name; return false;
                    }
                } else {
                    strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) ref.data, (uint8_t*) p, (int64_t) nb, nullptr);
                }
                ref.hc_q8 = p;
                hc_q8_bytes += bytes;
                allocated += alloc_bytes(bytes);
                ++made;
            }
            if (made && (cudaGetLastError() != cudaSuccess || strata::core::device_sync() != cudaSuccess)) {
                err = "native dense (SAGUARO_HC_Q8): quantizing the projections failed"; return false;
            }
        }
        if (hc_q8_env()) {   // P40 (settings' hc_p40, was SAGUARO_HC_P40; hc_p40.cuh): a second copy of the down / up projections in the Pascal read's order
            // settings-1311-env-to-toml: the switch is the config's "settings" block now (kernel_settings.hpp's
            // store, published at load): "auto" the measured default, "on" forced, "off" the GGUF-layout read
            const std::string hc_mode = ::strata::core::kernel_switches().hc_p40;
            const bool hc_forced = hc_mode == "on";   // the env's "=1 (or any other value) forces; unset/empty is the default"
            size_t np = 0;
            uint64_t nb = 0;
            for (int pass = 0; pass < 2; ++pass)   // (the merged down + inject parents first: their down view shares the address)
                for (const auto& [name, ref] : table.table_) {
                    const bool merged = name.ends_with("_down_inject.weight");
                    const bool up = name.ends_with("_up.weight"), down = merged || name.ends_with("_down.weight");
                    if ((pass == 0) != merged || (!up && !down) || ref.hc_q8 == nullptr || ref.hc_q8_type != 8) continue;
                    if (name.rfind("blk.", 0) == 0 && !in_range(name)) continue;   // (this card's layers only)
                    void* p = strata::kernels::hc_p40_pack(ref.hc_q8, (int) ref.ne1, up);
                    if (p == nullptr) continue;
                    weights_.push_back(p);
                    hc_p40_keys_.push_back(ref.hc_q8);
                    hc_p40_copies_.push_back(p);
                    ++np;
                    nb += (uint64_t) ref.ne1 * (uint64_t) (ref.ne0 + ref.ne0 / 32 * (up ? 2 : 4));
                }
            if (np) {
                second_copy_bytes_ += nb;
                if (hc_forced) second_copy_forced_ = true; else second_copy_default_ = true;
                std::fprintf(stderr, "native dense: hc_p40: %zu hyper-connection projections packed for the Pascal read, %.0f MiB more VRAM\n", np, (double) nb / 1048576.0);
            }
        }
        if (hc_q8_env()) {   // the scratches of hc_bf16_view (rows without a bf16 copy), here and not on first use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);
            int dev = 0;
            if (elems != 0 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_hc_scratch[dev][0][0] == nullptr) {
                for (int c = 0; c < 2; ++c)
                    for (int i = 0; i < 2; ++i) {
                        void* b = nullptr;
                        if (strata::mem_route::routed_cudaMalloc(&b, (size_t) elems * 2) != cudaSuccess) { err = "native dense (SAGUARO_HC_Q8): scratch alloc"; return false; }
                        weights_.push_back(b);
                        g_hc_scratch[dev][c][i] = b;
                    }
                for (int i = 0; i < 2; ++i)
                    if (g_hc_ev[dev][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[dev][i], cudaEventDisableTiming) != cudaSuccess) {
                        err = "native dense (SAGUARO_HC_Q8): scratch event"; return false;
                    }
            }
        }
        if (pending.empty() && bf16_refs.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status = strata::mem_route::routed_cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }
        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        uint64_t packed_bytes = 0, one_copy_bytes = 0;
        size_t packed_count = 0, one_copy_count = 0;
        for (auto& item : pending) {
            item.ref->native_data = item.data.get();
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            if (item.planes) {
                strata::kernels::native_q8_0_planes_register(item.data.get(), (int) item.ref->ne0, (int) item.ref->ne1);
                packed_keys_.push_back(item.data.get());
                one_copy_bytes += alloc_bytes(item.bytes);
                ++one_copy_count;
            }
            if (item.packed) {
                strata::kernels::native_q8_0_packed_register(item.data.get(), item.packed.get(), (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data.get());
                packed_bytes += item.bytes;
                ++packed_count;
                ++packed_copies_;
                weights_.push_back(item.packed.release());
            }
            weights_.push_back(item.data.release());
        }
        for (WeightRef* r : bf16_refs) {
            r->native_data = r->data;
            r->native_type = 30;
            r->native_q8_1 = scratch.get();
        }
        // Qwen4's merged tensors: each view reads its parent's GGUF rows at its first row
        for (const auto& [vn, mv] : table.merged_views()) {
            const auto pa = table.table_.find(mv.parent);
            const auto vi = table.table_.find(vn);
            if (pa == table.table_.end() || vi == table.table_.end() || pa->second.native_data == nullptr) continue;
            const WeightRef& p = pa->second;
            vi->second.native_data = (const uint8_t*) p.native_data +
                (uint64_t) mv.first_row * strata::kernels::native_mmvq_weight_bytes(p.native_type, (int) p.ne0, 1);
            vi->second.native_type = p.native_type;
            vi->second.native_q8_1 = p.native_q8_1;
        }
        // P40 (settings' qkv_packed, was SAGUARO_QKV_PACKED; default on where the Pascal Q8_0 kernel runs; "off"): a merged qkv/gate view gets its
        // own packed planes, as every other Q8_0 projection (the GGUF rows stay: the prompt path's GEMMs read them)
        // (settings-1311-env-to-toml: kernel_settings.hpp's store - "auto" the measured default, "on" forced, "off" the GGUF-layout kernel)
        const std::string qkv_mode = ::strata::core::kernel_switches().qkv_packed;
        if (qkv_mode != "off") {
            const bool qkv_forced = qkv_mode == "on";   // the env's "=1 (or any other value) forces; unset/empty is the default"
            size_t np = 0;
            uint64_t nb = 0;
            for (const auto& [vn, mv] : table.merged_views()) {
                const auto vi = table.table_.find(vn);
                if (vi == table.table_.end() || vi->second.native_data == nullptr || vi->second.native_type != 8 ||
                    !(vn.ends_with(".attn_qkv.weight") || vn.ends_with(".attn_gate.weight"))) continue;
                const WeightRef& r = vi->second;
                if (!strata::kernels::native_q8_0_sm60_pack_exact(r.native_data, (int) r.ne0, (int) r.ne1, vn.c_str())) continue;
                qkv_packed_keys_.push_back(r.native_data);
                ++np;
                nb += (uint64_t) r.ne0 / 32 * 34 * (uint64_t) r.ne1;
            }
            if (np) {
                second_copy_bytes_ += nb;
                if (qkv_forced) second_copy_forced_ = true; else second_copy_default_ = true;
                std::fprintf(stderr, "native dense: qkv_packed: %zu merged qkv / gate views packed for the Pascal kernel, %.0f MiB more VRAM\n", np, (double) nb / 1048576.0);
            }
        }
        if (packed_count)
            std::fprintf(stderr, "native dense: SAGUARO_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        if (one_copy_count) {
            const size_t packable_count = one_copy_count + packed_count;   // every packable matrix is one copy or a packed pair
#if defined(SAGUARO_USE_HIP)
            std::fprintf(stderr, "saguaro: Q8 one-copy: %zu of %zu dense Q8_0 matrices kept as packed planes only "
                                 "(decode and prompt read them), %.1f MiB of VRAM freed for the expert cache "
                                 "(SAGUARO_Q8_ONE_COPY=0 keeps both copies)\n",
                         one_copy_count, packable_count, one_copy_bytes / 1048576.0);
#else
            std::fprintf(stderr, "native dense: SAGUARO_Q8_SM60=1 one copy: %zu of %zu Q8_0 matrices only in the packed "
                                 "layout (decode and prompt read it), %.1f MiB of VRAM freed (SAGUARO_Q8_ONE_COPY=0 keeps both)\n",
                         one_copy_count, packable_count, one_copy_bytes / 1048576.0);
#endif
        }
#if defined(SAGUARO_USE_HIP)
        else if (strata::kernels::native_q8_0_one_copy()) {
            // one copy was asked for (SAGUARO_Q8_ONE_COPY=1, the packed kernel on) but no matrix took it: say why, so a
            // run that meant to free the VRAM does not look like it did
            const char* mmq = std::getenv("SAGUARO_DENSE_MMQ");
            std::fprintf(stderr, "saguaro: Q8 one-copy: asked for but no matrix took it%s - the dense Q8_0 matrices keep both copies\n",
                         mmq && mmq[0] == '1' ? " (SAGUARO_DENSE_MMQ=1: the prompt MMQ reads the GGUF layout, no planes reader)"
                                              : " (no eligible dense Q8_0 matrix)");
        }
#endif
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        allocated_ = allocated;
        if (hc_q8_env())
            std::fprintf(stderr, "saguaro: SAGUARO_HC_Q8=1: %.2f GiB of Q8_0 hyper-connection projections for the verify read\n",
                         (double) hc_q8_bytes / 1073741824.0);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

bool NativeDense::add_hc_skip(const std::string& pack_dir, std::set<std::string>& skip) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return false;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (n.rfind("blk.", 0) == 0 && hc_q8_name(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) skip.insert(n);
    }
    std::fclose(f);
    return true;
}

bool NativeDense::add_hc_skip(const std::string& pack_dir, const std::vector<std::string>& shards, std::set<std::string>& skip) {
    std::set<std::string> all;
    if (!add_hc_skip(pack_dir, all)) return false;
    std::set<std::string> q8;
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& t : gguf.tensors())
                if (hc_q8_name(t.name) && (t.type == 8 || ((t.type == 12 || t.type == 14) && t.name.ends_with("_up.weight"))))
                    q8.insert(t.name);
        }
    } catch (const std::exception&) {
        return false;
    }
    for (const auto& n : all)
        if (q8.count(n)) skip.insert(n);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr) return nullptr;
    // the device's scratch (allocated at load, one pair per device): the prompt path and the single-token read run one
    // after the other on a device, and each use is stream-ordered after the previous GEMM that read the slot
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    void* buf = g_hc_scratch[dev][cls][slot];
    if (buf == nullptr) return nullptr;
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (cls == 0 && g_hc_ev_set[dev][slot]) cudaStreamWaitEvent((cudaStream_t) stream, g_hc_ev[dev][slot], 0);
    if (w.hc_q8_type != 8)   // a Q4_K / Q6_K hc_*_up (Qwen4)
        strata::kernels::dequant_bf16(w.hc_q8_type, w.hc_q8, 0, w.ne1, w.ne0, (uint16_t*) buf, stream);
    else
        strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_hc_ev[dev][slot] == nullptr) return;
    cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream);
    g_hc_ev_set[dev][slot] = true;
}
} // namespace strata::core
