// models/nemochonk/model/nc_ops_gpu.cu - the Model's composite ops on a card (nc_ops.hpp), CUDA and HIP from one
// source: the N0 libraries' device entries - kernels/mm.cu (F32 / BF16 / Q8_0 and the K-quants Q4_K / Q5_K /
// Q6_K - the UD-Q4_K_XL file's dense tensors, PLAN-nc-dense-kquant-gpu), dsa.cu's layer_norm_device /
// index_scores_*_device / topk_device, mqa.cu's gather / attn / merge launchers over mqa.hpp's workspace layout,
// mtp.cu's rms norm and per-head attention launches, moe_gpu.cu's moe_gpu_run over the layer's buffer plan.
// The element kernels here (add, scale, the int8 stores) run the libraries' inline quantizers (NEMOCHONK_HD),
// one thread a value / a row: the Model's wiring, not tuned kernels (N1.2 owns the fusion).
// The dense matmuls additionally carry the native MMVQ route (PLAN-nc-ud-fast-routes.md): the accepted
// K-quants' rows (kernels/mm_route.hpp's decision over glm_mmvq.hpp's route()) onto native_mmvq's family -
// NEMOCHONK_MMVQ (the note at mmvq_on).
#include "nemochonk/model/nc_ops.hpp"

#include "nemochonk/kernels/dsa_device.hpp"
#include "nemochonk/kernels/gdp.hpp"
#include "nemochonk/kernels/gdp_chunk.hpp"
#include "nemochonk/kernels/mm.hpp"
#include "nemochonk/kernels/mm_route.hpp"
#include "nemochonk/kernels/mqa_device.hpp"
#include "nemochonk/kernels/read_attn.hpp"
#include "nemochonk/kernels/scratch_moves.hpp"
#include "nemochonk/model/nc_dev.hpp"
#include "nemochonk/moe/moe_buffers.hpp"
#include "nemochonk/moe/moe_act.hpp"
#include "nemochonk/moe/moe_gpu.cuh"
#include "nemochonk/moe/moe_pick.hpp"
#include "nemochonk/moe/moe_read.hpp"
#include "nemochonk/mtp/mtp.hpp"
#include "saguaro/kernels/mmvq_tc.hpp"
#include "saguaro/kernels/native_mmvq.hpp"
#if NEMOCHONK_MMQ
#include "saguaro/prefill/moe_mmq.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <vector>

#include "nemochonk/kernels/gdp_body.inc"

namespace nemochonk::model::ops {

namespace k = nemochonk::kernels;
namespace mmr = nemochonk::kernels::mm_route;   // the dense route's decision (kernels/mm_route.hpp)
namespace gmm = maya::kernels::glm_mmvq;        // the route helper this family reuses (glm_mmvq.hpp)
namespace nm = maya::kernels;                   // the native MMVQ family the route lands on (native_mmvq.hpp)

namespace {

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk model ") + what + ": " + cudaGetErrorString(e));
}

unsigned blocks_for(int64_t n, int threads) { return (unsigned) ((n + threads - 1) / threads); }

__global__ void add_kernel(float* y, const float* a, const float* b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
__global__ void scale_kernel(float* x, float s, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * s;
}
__global__ void kv_store_kernel(std::int8_t* code, long long cs, float* scale, long long ss, const float* kk,
                                const float* v, int64_t rows, int dim) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    mqa::quant_kv_token(kk + r * dim, v + r * dim, dim, code + r * cs, scale + r * ss);
}
__global__ void key_store_kernel(std::int8_t* code, float* scale, const float* ik, int64_t rows, int dim) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) dsa::quant_key(ik + r * dim, dim, code + r * dim, scale + r);
}

__global__ void np_kernel(int* np, int n0, int T, int topk) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) np[t] = min(n0 + t + 1, topk);
}

__global__ void conv_seq_kernel(const float* seq, const float* kW, float* out, int64_t T, int64_t C, int64_t K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    const int64_t t = i / C, c = i % C;
    float st[8];
    for (int64_t j = 0; j < K - 1; ++j) st[j] = seq[(t + j) * C + c];
    out[i] = gdp_conv_elem(st, 1, kW + c * K, seq[(t + K - 1) * C + c], K);
}

// a scratch the size of the largest request so far, per card (the layer split runs a stage per card; each
// card's step is serial on its stream)
struct Scratch {
    dev::Buf b;
    void* need(size_t bytes) {
        if (b.size() < bytes) b = dev::Buf(bytes), ++k::scratch_moves();
        return b.get();
    }
};
constexpr int kMaxCards = 16;
// One set of MoE activation buffers a card, shared by every MoE layer on it (QFN allocates its MoE hit scratch
// once for the layer walk, generate.cpp R4.2c, not a layer each): a card's stage walks its layers one after
// another on its stream, and a layer writes its x / routed_in before it reads anything else. Each buffer is the
// largest any of the card's layers asked for (moe_act.hpp; the placement report books one set a card).
struct ActArena {
    dev::Buf b[moe::ActSizes::kBuffers];
};
ActArena& act_arena(int d) {
    static ActArena a[kMaxCards];
    if (d < 0 || d >= kMaxCards) throw std::runtime_error("nemochonk model: card index past the MoE arena table");
    return a[d];
}
void act_grow(int d, const moe::ActSizes& A) {
    ActArena& a = act_arena(d);
    for (int i = 0; i < moe::ActSizes::kBuffers; ++i)
        if (a.b[i].size() < A.at(i)) a.b[i] = dev::Buf(A.at(i)), ++nemochonk::kernels::scratch_moves();
}
Scratch& scratch(int slot) {
    static Scratch s[kMaxCards][3];
    const int d = dev::current_device();
    if (d < 0 || d >= kMaxCards) throw std::runtime_error("nemochonk model: card index past the ops scratch table");
    return s[d][slot];
}

bool mm_type(uint32_t t, k::MmWeight& w) {
    if (t == moe::kTypeF32) w = k::MmWeight::F32;
    else if (t == moe::kTypeBF16) w = k::MmWeight::BF16;
    else if (t == moe::kTypeQ8_0) w = k::MmWeight::Q8_0;
    else if (t == moe::kTypeQ4_K) w = k::MmWeight::Q4_K;
    else if (t == moe::kTypeQ5_K) w = k::MmWeight::Q5_K;
    else if (t == moe::kTypeQ6_K) w = k::MmWeight::Q6_K;
    else return false;
    return true;
}

// ---- the native MMVQ route (PLAN-nc-ud-fast-routes.md): the UD files' K-quants' dense rows onto the
// native family.  The decision is kernels/mm_route.hpp's (the family's acceptance set over
// glm_mmvq.hpp's route() - the gl-fast-routes merge's helper, reused not written twice); this is the
// backend's wiring - the switch, the card's compute capability, the q8_1 image's scratch - and the
// launches the route's answer names.  The call shape is QFN's (engines/qfn/src/core/verify.cpp:1784-
// 1804's quant_in and :1812-1826's mm lambda: quantise once, then native_mmvq, or
// native_q8_1_interleave + native_mmvq_il where the rows-a-warp table says the interleaved kernel
// takes the shape; the wide window's column groups of 8 are the same file's mmvq_columns :1386-1395,
// kVerifyMaxT = 8 at engines/qfn/include/saguaro_qfn/kernels/verify_kernels.hpp:22, and the one-column
// shape is engines/qfn/src/core/layer.cpp:211-213); the row-group walk is gl-fast-routes' gemv_q's
// (src/kernels/cuda/glimmer_linear.cu).
//
// NEMOCHONK_MMVQ, on by default; =0 keeps the K-quants on the tiled path (UD-IQ2_XXS, 4 T4: 1.1 s a step of
// 4 rows).  Q8_0 / F32 / BF16 rows never take this route.
bool mmvq_on() {
    static const bool on = [] {
        const char* v = std::getenv("NEMOCHONK_MMVQ");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// This device's compute capability for the tables (major * 10 + minor), per device ordinal; 0 off
// CUDA - the HIP build has no IL kernel (native_mmvq.hpp's note, QFN's own rule), so a HIP card's
// route answer is native_mmvq's multi-column kernels (the 9070 XT's answer, glm_mmvq.hpp's gfx1201
// note).  gl-fast-routes' device_cc (src/kernels/cuda/glimmer_linear.cu) and kernels/mm.cu's il_cc's
// shape; the query is idempotent and the race benign (mm.cu's note).
int route_cc() {
#if defined(__HIPCC__)
    return 0;
#else
    static int cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        cc[dev] = maj * 10 + mnr;
    }
    return cc[dev];
#endif
}

// The stream a routed call enqueues on: the caller's, or the legacy one when the caller passed null
// (native_mmvq's contract: an explicit non-null stream, native_mmvq.hpp:11 - this file's launches ride
// the null stream, and cudaStreamLegacy orders them the same way).  gl-fast-routes' routed_stream
// (src/kernels/cuda/glimmer_linear.cu).
void* routed_stream(void* stream) { 
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
    return stream != nullptr ? stream : (void*) cudaStreamPerThread;
#else
    return stream != nullptr ? stream : (void*) cudaStreamLegacy;
#endif
}

// The route's scratch, per card: the round's q8_1 image, the IL copy and the staging for matmul_multi's
// strided segments.  Had only when the switch is on (off = today's path byte for byte); grow-only,
// reserved at bind then (kernel_scratch_reserve books the shape's widest, so a captured step allocates
// nothing - the mmq_dev_ pattern beside it); the on-demand growth in the walk is the fallback for a
// shape the booking did not cover.
struct RouteScratch {
    dev::Buf q8_1, il, stage, tc;
};
RouteScratch route_scratch_[kMaxCards];
void scr_grow(dev::Buf& b, size_t bytes) {
    if (b.size() < bytes) ++k::scratch_moves();   // (the recorded steps that hold it are stale)
    b.grow(bytes);
}
RouteScratch& route_scr(int d) {
    if (d < 0 || d >= kMaxCards)
        throw std::runtime_error("nemochonk model: card index past the route scratch table");
    return route_scratch_[d];
}

// The round's q8_1 image: x (rows, n_in) quantised once for every weight the call reads (QFN's
// quant_in's shape: column groups of kVerifyMaxT = 8 - native_quantize_q8_1's ncols contract is 1..8 -
// into the one packed image, row j's blocks at j * n_in / 32, native_mmvq.hpp:17).  The card's
// scratch, grown on demand.
const uint8_t* route_quantise(const float* x, int64_t rows, int64_t n_in, void* stream) {
    RouteScratch& R = route_scr(dev::current_device());
    const size_t xr = nm::native_q8_1_bytes((int) n_in, 1);
    scr_grow(R.q8_1, (size_t) rows * xr);
    uint8_t* const xq = R.q8_1.as<uint8_t>();
    void* const s = routed_stream(stream);
    for (int64_t c0 = 0; c0 < rows; c0 += 8) {
        const int64_t m = rows - c0 < 8 ? rows - c0 : 8;
        nm::native_quantize_q8_1(x + (size_t) c0 * (size_t) n_in, xq + (size_t) c0 * xr, (int) n_in, (int) m,
                             (cudaStream_t) s);
    }
    return xq;
}

// One mat's routed walk over the q8_1 image: a call of more than kRouteMaxRows rows runs in ROW
// GROUPS of route_group()'s size (gl-fast-routes step 1's widening, glm_mmvq.hpp's note - the native
// family's column ceiling is 8), each group's own route() answer deciding its launch: 2..4 rows take
// the interleaved kernel where the card's table has a cell (QFN's shape, verify.cpp:1812-1825:
// native_q8_1_interleave's copy of the group's blocks, then native_mmvq_il), the rest native_mmvq's
// multi-column kernels.  The output layout is unchanged: group g's rows land at y + r0 * ldy
// (native_mmvq's own column contract: output column j is y + j * n_out, native_mmvq.hpp:17-18).  ldy
// past n_out (matmul_multi's strided segments) stages the call's rows and copies them in -
// matmul_multi's own fallback's shape.
// Q4_K / Q5_K rows take mmvq_tc where glm_mmvq.hpp's tc_takes() says it is the fastest, up to 64 rows a launch;
// tc_ready: its copy of these very activations was made by the call's previous weight.
void route_walk(const Mat& m, const uint8_t* xq, float* y, int64_t ldy, int64_t rows, void* stream, bool* tc_ready = nullptr) {
    void* const s = routed_stream(stream);
    const int64_t xr = (int64_t) nm::native_q8_1_bytes((int) m.in, 1);
    const int cc = route_cc();
    RouteScratch& R = route_scr(dev::current_device());
    float* yw = y;
    if (ldy != m.out) {
        scr_grow(R.stage, (size_t) rows * (size_t) m.out * sizeof(float));
        yw = R.stage.as<float>();
    }
    try {
        for (int64_t r0 = 0, rc = 0; r0 < rows; r0 += rc) {
            const bool tc = nm::mmvq_tc_supported((int) m.type, m.w, (int) m.in, (int) std::min<int64_t>(rows - r0, nm::kMmvqTcMaxRows));
            rc = tc ? gmm::route_group(cc, (int) m.type, rows - r0, m.in, m.out)
                    : std::min(rows - r0, gmm::route_group(rows));
            const gmm::Route route = mmr::route(true, cc, m.type, rc, m.in, m.out, tc);
            const uint8_t* const xg = xq + (size_t) r0 * (size_t) xr;
            float* const yg = yw + (size_t) r0 * (size_t) m.out;
            if (route == gmm::kMmvqTc) {
                scr_grow(R.tc, nm::mmvq_tc_act_bytes((int) m.in, (int) rc));
                const bool whole = rc == rows;
                if (!(whole && tc_ready && *tc_ready)) nm::mmvq_tc_prepare(xg, R.tc.get(), (int) m.in, (int) rc, s);
                if (whole && tc_ready) *tc_ready = true;
                nm::mmvq_tc((int) m.type, m.w, R.tc.get(), yg, (int) m.in, (int) m.out, (int) rc, s);
            } else if (route == gmm::kMmvqIl) {
                const size_t ilb = nm::native_q8_1_il_bytes((int) m.in, (int) rc);
                scr_grow(R.il, ilb);
                uint8_t* const xil = R.il.as<uint8_t>();
                nm::native_q8_1_interleave(xg, xil, (int) m.in, (int) rc, (cudaStream_t) s);
                nm::native_mmvq_il((int) m.type, m.w, xg, xil, yg, (int) m.in, (int) m.out, (int) rc,
                                   (cudaStream_t) s);
            } else {
                nm::native_mmvq((int) m.type, m.w, xg, yg, (int) m.in, (int) m.out, (int) rc, (cudaStream_t) s);
            }
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("nemochonk model: the native MMVQ route: ") + e.what());
    }
    if (yw != y) dev::copy2d(y, (size_t) ldy * 4, yw, (size_t) m.out * 4, (size_t) m.out * 4, (size_t) rows);
}

}  // namespace

bool mat_supported(uint32_t type) {
    k::MmWeight w;
    if (mm_type(type, w)) return true;
    // the native route's types (PLAN-nc-ud-fast-routes.md): the accepted K-quants load when the route
    // is on - the route is their card kernel (matmul's routed walk reads their GGUF blocks unmodified);
    // off, they are refused at bind as today ("no dense matmul on this backend")
    return mmr::only_route(type) || (mmvq_on() && mmr::accepted(type));
}

#if NEMOCHONK_MMQ
// QFN's prompt products (engines/qfn/src/prefill/moe_mmq.cu, the DS4 dense use in src/ds4/ds4_iq.cu mmq_up): a
// Q8_0 or K-quant (Q4_K / Q5_K / Q6_K) matrix times rows past the GEMV's through llama.cpp's MMQ - q8_1
// activations laid out (DS) for the weight type, int8 tensor cores, f32 out
namespace {
constexpr int64_t kMmqMinRows = 9;
struct MmqDev {
    maya::prefill::mmq::Context* ctx = nullptr;
    dev::Buf xq, b, ids;
    int64_t rows = 0, cols = 0;
};
MmqDev mmq_dev_[16];
__global__ void mmq_setup_kernel(int32_t* b, int32_t* ids, int64_t rows, int64_t n_ids) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_ids) ids[i] = (int32_t) (i < rows ? i : 0);
    if (i == 0) b[0] = 0, b[1] = (int32_t) rows;
}
bool mmq_on() {
    static const bool off = [] {
        const char* e = std::getenv("NEMOCHONK_MMQ");
        return e && e[0] == '0';
    }();
    return !off;
}
// x (rows, cols) quantized once for every product of a group; false: not taken (the caller's kernels run).
// `type` is the weight's ggml type: the q8_1 activations are laid out (DS) for it, so it must be the type
// mmq_run puts in Product.type - the DS4 dense pattern (src/ds4/ds4_iq.cu's quantize / p.type pair)
MmqDev* mmq_prepare(const float* x, int64_t rows, int64_t cols, int type) {
    if (!mmq_on() || rows < kMmqMinRows || cols % 256) return nullptr;
    const int d = dev::current_device();
    if (d < 0 || d >= 16) return nullptr;
    MmqDev& M = mmq_dev_[d];
    const int64_t pad = maya::prefill::mmq::IDS_PAD;
    if (M.rows < rows || M.cols < cols) {
        M.rows = std::max(M.rows, rows), M.cols = std::max(M.cols, cols);
        ++k::scratch_moves();
        M.xq = dev::Buf(maya::prefill::mmq::q8_bytes(M.rows, M.cols));
        M.ids = dev::Buf((size_t) (M.rows + pad) * 4);
        M.b = dev::Buf(16);
    }
    if (!M.ctx) M.ctx = new maya::prefill::mmq::Context();
    mmq_setup_kernel<<<blocks_for(rows + pad, 256), 256>>>(M.b.as<int32_t>(), M.ids.as<int32_t>(), rows, rows + pad);
    maya::prefill::mmq::quantize(x, nullptr, M.xq.get(), type, cols, cols, rows, dev::stream());
    return &M;
}
void mmq_run(MmqDev& M, const Mat& m, float* y, int64_t ldy, int64_t rows) {
    maya::prefill::mmq::Product p{};
    p.w = m.w;
    p.type = (int) m.type;
    p.w_rows = m.out;
    p.w_cols = m.in;
    p.expert_bytes = 0;
    p.n = 1;
    p.xq = M.xq.get();
    p.bounds = M.b.as<const int32_t>();
    p.ids = M.ids.as<const int32_t>();
    p.total_rows = rows;
    p.max_rows = rows;
    p.dst = y;
    p.ld_dst = ldy;
    M.ctx->run(p, dev::stream());
}
void mmq_release() {
    for (MmqDev& M : mmq_dev_) {
        delete M.ctx;
        M = MmqDev{};
    }
}
}  // namespace
#else
namespace {
void mmq_release() {}
}  // namespace
#endif

void matmul(const Mat& m, const float* x, float* y, int64_t rows) {
    if (rows <= 0) return;
#if NEMOCHONK_MMQ
    if (maya::prefill::mmq::supported((int) m.type))   // Q8_0 and the K-quants the MMQ library carries
        if (MmqDev* M = mmq_prepare(x, rows, m.in, (int) m.type)) {
            mmq_run(*M, m, y, m.out, rows);
            ck("matmul mmq");
            return;
        }
#endif
    // the native MMVQ route (PLAN-nc-ud-fast-routes.md): the accepted K-quants' dense rows onto the
    // native family - the activation quantised once (QFN's quant_in's shape), the call walked in row
    // groups, each group's own route() answer deciding its launch.  The first group's answer decides
    // the call (the gates - the switch, the type, n_in's block alignment - do not depend on the row
    // count, glm_mmvq.hpp's note); a shape the route declines (n_in past the type's block) has no
    // kernel here either, and names the shape rather than throwing the generic line.
    if (mmr::only_route(m.type) || (mmvq_on() && mmr::accepted(m.type))) {
        if (mmr::route(true, route_cc(), m.type, gmm::route_group(rows), m.in, m.out) != gmm::kOldKernel) {
            const uint8_t* const xq = route_quantise(x, rows, m.in, nullptr);
            route_walk(m, xq, y, m.out, rows, nullptr);
            return;
        }
        throw std::runtime_error("nemochonk model: ggml type " + std::to_string(m.type) + " at n_in " +
                                 std::to_string(m.in) +
                                 " cannot take the native route (n_in must be a multiple of the type's block)"
                                 " and the GPU dense path is F32 / BF16 / Q8_0");
    }
    k::MmWeight w;
    if (!mm_type(m.type, w))
        throw std::runtime_error("nemochonk model: no device matmul for ggml type " + std::to_string(m.type) +
                                 " (the GPU dense path is F32 / BF16 / Q8_0 / Q4_K / Q5_K / Q6_K)");
    k::mm(m.w, w, x, y, (size_t) rows, (size_t) m.out, (size_t) m.in, nullptr);
}


namespace {
dev::Buf multi_stage[16];
}

namespace { struct EpFar; void ep_release(); void read_release(); }
void release_scratch() {
    for (dev::Buf& b : multi_stage) b = dev::Buf();
    ep_release();
    read_release();
    for (int d = 0; d < kMaxCards; ++d) act_arena(d) = ActArena{};
    mmq_release();
    for (int d = 0; d < kMaxCards; ++d) route_scratch_[d] = RouteScratch{};
}

void matmul_multi(const MatOut* outs, int n, const float* x, int64_t rows) {
    if (rows <= 0) return;
    // the native MMVQ route's group (PLAN-nc-ud-fast-routes.md): a group of accepted K-quant weights
    // over one input - the activation quantised once for the group (qkv_gate's shape,
    // src/kernels/cuda/glimmer_linear.cu: quantise once, every projection reading that one buffer,
    // the route's answer each projection's own), each weight's own row-group walk over the one image.
    // The group's weights must all be accepted and share the input width; anything else keeps today's
    // path (the per-weight matmul below, each of which routes on its own when it can).
    // (a read's rows go through MMQ below, a weight at a time)
#if NEMOCHONK_MMQ
    const bool read = mmq_on() && rows >= kMmqMinRows && outs[0].m->in % 256 == 0;
#else
    const bool read = false;
#endif
    if (mmvq_on() && n > 0 && !read) {
        bool all = true;
        for (int i = 0; i < n && all; ++i)
            all = mmr::accepted(outs[i].m->type) && outs[i].m->in == outs[0].m->in;
        if (all && mmr::route(true, route_cc(), outs[0].m->type, gmm::route_group(rows), outs[0].m->in,
                              outs[0].m->out) != gmm::kOldKernel) {
            const uint8_t* const xq = route_quantise(x, rows, outs[0].m->in, nullptr);
            bool tc_ready = false;
            for (int i = 0; i < n; ++i)
                route_walk(*outs[i].m, xq, outs[i].y,
                           outs[i].ldy ? outs[i].ldy : outs[i].m->out, rows, nullptr, &tc_ready);
            return;
        }
    }
    bool same = n <= k::kMmSegMax;
    for (int i = 0; i < n && same; ++i) same = outs[i].m->type == moe::kTypeQ8_0 && outs[i].m->in == outs[0].m->in;
#if NEMOCHONK_MMQ
    if (same && n > 0)
        if (MmqDev* M = mmq_prepare(x, rows, outs[0].m->in, (int) outs[0].m->type)) {   // the activations quantized once for the group
            for (int i = 0; i < n; ++i)
                mmq_run(*M, *outs[i].m, outs[i].y, outs[i].ldy ? outs[i].ldy : outs[i].m->out, rows);
            ck("matmul_multi mmq");
            return;
        }
#endif
    if (same) {
        k::MmSeg seg[k::kMmSegMax];
        for (int i = 0; i < n; ++i)
            seg[i] = {outs[i].m->w, outs[i].y, (size_t) outs[i].m->out, (size_t) (outs[i].ldy ? outs[i].ldy : outs[i].m->out)};
        if (k::mm_q8_multi(seg, n, x, (size_t) rows, (size_t) outs[0].m->in, nullptr)) return;
    }
    for (int i = 0; i < n; ++i) {
        const Mat& m = *outs[i].m;
        if (!outs[i].ldy || outs[i].ldy == m.out) {
            matmul(m, x, outs[i].y, rows);
            continue;
        }
        dev::Buf* tb = multi_stage;   // a grow-only staging a card (the calls on one card are ordered)
        dev::Buf& t = tb[std::max(0, std::min(15, dev::current_device()))];
        if (t.size() < (size_t) rows * (size_t) m.out * 4) t = dev::Buf((size_t) rows * (size_t) m.out * 4), ++k::scratch_moves();
        matmul(m, x, t.as<float>(), rows);
        dev::copy2d(outs[i].y, (size_t) outs[i].ldy * 4, t.get(), (size_t) m.out * 4, (size_t) m.out * 4, (size_t) rows);
    }
}

__global__ void argmax_rows_kernel(const float* x, int64_t V, int32_t* out) {
    const float* v = x + (int64_t) blockIdx.x * V;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int64_t i = threadIdx.x; i < V; i += blockDim.x)
        if (v[i] > bv) bv = v[i], bi = (int) i;   // ascending i: the first of a tie kept
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    if (l == 0) sv[w] = bv, si[w] = bi;
    __syncthreads();
    if (w == 0) {
        bv = l < (int) (blockDim.x / 32) ? sv[l] : -INFINITY;
        bi = l < (int) (blockDim.x / 32) ? si[l] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (l == 0) out[blockIdx.x] = bi == 0x7fffffff ? 0 : bi;
    }
}

void argmax_rows(const float* x, int64_t V, int64_t rows, int32_t* out) {
    if (rows <= 0) return;
    argmax_rows_kernel<<<(unsigned) rows, 1024>>>(x, V, out);
    ck("argmax_rows");
}

__global__ void __launch_bounds__(1024) prob_rows_kernel(const float* x, int64_t V, const int32_t* idx, float* p) {
    __shared__ float part[32];
    const float* v = x + (int64_t) blockIdx.x * V;
    const float top = v[idx[blockIdx.x]];
    float z = 0.0f;
    for (int64_t i = threadIdx.x; i < V; i += blockDim.x) z += __expf(v[i] - top);
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    if (l == 0) part[w] = z;
    __syncthreads();
    if (w) return;
    z = l < (int) (blockDim.x / 32) ? part[l] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if (l == 0) p[blockIdx.x] = 1.0f / z;
}
void argmax_prob_rows(const float* x, int64_t V, int64_t rows, int32_t* idx, float* p) {
    if (rows <= 0) return;
    argmax_rows(x, V, rows, idx);
    prob_rows_kernel<<<(unsigned) rows, 1024>>>(x, V, idx, p);
    ck("argmax_prob_rows");
}

struct ScatterArgs {
    float* y[8];
    int64_t ldy[8], rows[8], off[9];   // off: each segment's first float of the stage
    int n;
    int64_t T;
};
__global__ void scatter_segs_kernel(const float* stage, const ScatterArgs a) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.off[a.n]) return;
    int s = 0;
    while (s + 1 < a.n && i >= a.off[s + 1]) ++s;
    const int64_t j = i - a.off[s], t = j / a.rows[s], c = j % a.rows[s];
    a.y[s][t * a.ldy[s] + c] = stage[i];
}

void scatter_segs(const float* stage, const ScatterSeg* segs, int n, int64_t T) {
    if (n <= 0 || T <= 0) return;
    if (n > 8) throw std::runtime_error("nemochonk model: scatter_segs takes 8 segments");
    ScatterArgs a{};
    a.n = n;
    a.T = T;
    for (int i = 0; i < n; ++i) {
        a.y[i] = segs[i].y;
        a.ldy[i] = segs[i].ldy;
        a.rows[i] = segs[i].rows;
        a.off[i + 1] = a.off[i] + T * segs[i].rows;
    }
    scatter_segs_kernel<<<blocks_for(a.off[n], 256), 256>>>(stage, a);
    ck("scatter_segs");
}

void rms_norm_rows(const float* x, const float* w, float* y, int64_t rows, int64_t n, float eps) {
    if (rows > 0) mtp::mtp_rms_norm_launch(x, y, w, rows, n, eps, nullptr);
}

void layer_norm_rows(const float* x, const float* w, const float* b, float* y, int64_t rows, int64_t n, float eps) {
    if (rows > 0) dsa::layer_norm_device(x, w, b, (int) n, eps, (int) rows, y, nullptr);
}

void mtp_entry_norms(const float* emb, const float* hin, const float* ew, const float* hw, float eps, float* cat,
                     int64_t rows, int64_t n) {
    if (rows > 0) mtp::mtp_entry_norms_launch(emb, hin, ew, hw, eps, cat, rows, n, nullptr);
}

__global__ void gather_rows_kernel(uint32_t* dst, const uint32_t* src, size_t words, const int* pairs) {
    const int i = blockIdx.x;
    uint32_t* d = dst + (size_t) pairs[2 * i] * words;
    const uint32_t* s = src + (size_t) pairs[2 * i + 1] * words;
    for (size_t w = threadIdx.x; w < words; w += blockDim.x) d[w] = s[w];
}

void gather_rows(void* dst, const void* src, size_t row_bytes, const int* pairs, int n) {
    if (n <= 0) return;
    if (row_bytes % 4) throw std::runtime_error("nemochonk model: gather_rows wants 4-byte rows");
    gather_rows_kernel<<<(unsigned) n, 128>>>(static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src),
                                               row_bytes / 4, pairs);
    ck("gather_rows");
}

void gdp_conv_seq(const float* seq, const float* kW, float* out, int64_t T, int64_t C, int64_t K) {
    if (K < 2 || K > 8) throw std::runtime_error("nemochonk model: the conv kernel width must be 2..8");
    if (T <= 0) return;
    conv_seq_kernel<<<blocks_for(T * C, 256), 256>>>(seq, kW, out, T, C, K);
    ck("gdp_conv_seq");
}

void add(float* y, const float* a, const float* b, int64_t n) {
    if (n <= 0) return;
    add_kernel<<<blocks_for(n, 256), 256>>>(y, a, b, n);
    ck("add");
}

void scale(float* x, float s, int64_t n) {
    if (n <= 0) return;
    scale_kernel<<<blocks_for(n, 256), 256>>>(x, s, n);
    ck("scale");
}

__global__ void tp_sum_kernel(NcTpPartsF32 parts, int64_t nm, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // the member order fixed (glm_tp_sum.inc:24-29's body, nc_ops_cpu.cpp's twin): parts.p[0] first, the
    // adds in order - every member lands the same bits.  The peers' partials are the group's receive
    // slots, readable through UVA (peer access enabled, the probe's job)
    float a = parts.p[0][i];
    for (int64_t j = 1; j < nm; ++j) a += parts.p[j][i];
    out[i] = a;
}

void tp_sum_f32(const NcTpPartsF32& parts, int64_t nm, float* out, int64_t n, void* stream) {
    (void) stream;   // the file's launches ride the null stream (streams are the engine's / P9's wiring)
    if (n <= 0) return;
    tp_sum_kernel<<<blocks_for(n, 256), 256>>>(parts, nm, out, n);
    ck("tp_sum");
}

void kv_store(std::int8_t* code, long long code_stride, float* scale, long long scale_stride, const float* kk,
              const float* v, int64_t rows, int dim) {
    if (rows <= 0) return;
    kv_store_kernel<<<blocks_for(rows, 64), 64>>>(code, code_stride, scale, scale_stride, kk, v, rows, dim);
    ck("kv_store");
}

void key_store(std::int8_t* code, float* scale, const float* ik, int64_t rows, int dim) {
    if (rows <= 0) return;
    key_store_kernel<<<blocks_for(rows, 64), 64>>>(code, scale, ik, rows, dim);
    ck("key_store");
}

__global__ void step_pend_in_kernel(float* const* tab, const float* h, float* hin, int w, int64_t E) {
    const int t = blockIdx.x, j = t % w;
    const float* s = j ? h + (int64_t) (t - 1) * E : tab[2 * (t / w) + 1];
    for (int64_t i = threadIdx.x; i < E; i += blockDim.x) hin[(int64_t) t * E + i] = s[i];
}
__global__ void step_pend_out_kernel(float* const* tab, const float* h, const float* hin, int w, int64_t E) {
    const int r = blockIdx.x, j = blockIdx.y;   // j 0: the pending row; past it the window's rows
    float* to = tab[2 * r] + (int64_t) j * E;
    const float* s = j == 0 ? h + (int64_t) (r * w + w - 1) * E : j == 1 ? hin + (int64_t) (r * w) * E : h + (int64_t) (r * w + j - 2) * E;
    for (int64_t i = threadIdx.x; i < E; i += blockDim.x) to[i] = s[i];
}
void step_pend_in(const void* tab, const float* h, float* hin, int R, int w, int64_t E) {
    step_pend_in_kernel<<<(unsigned) (R * w), 256>>>(static_cast<float* const*>(tab), h, hin, w, E);
    ck("step_pend_in");
}
void step_pend_out(const void* tab, const float* h, const float* hin, int R, int w, int64_t E) {
    step_pend_out_kernel<<<dim3((unsigned) R, w > 1 ? (unsigned) w + 2 : 1u), 256>>>(static_cast<float* const*>(tab), h, hin, w, E);
    ck("step_pend_out");
}
// kernels/read_attn.cu's scores and attention (NEMOCHONK_READ_TC=0: the general kernels)
static bool read_tc_on() { return dev::switches().read_tc; }
void key_store_ln(std::int8_t* code, float* scale, const float* x, const float* w, const float* b, float eps,
                  int64_t rows, int dim) {
    if (rows <= 0) return;
    dsa::layer_norm_key_store_device(x, w, b, dim, eps, (int) rows, code, scale, nullptr);
    ck("key_store_ln");
}

void index_scores_i8(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0, int T,
                     int n, int heads, int dim, float* out) {
    if (read_tc_on() && k::read_index_scores(iq, iw, kcode, kscale, n0, T, n, heads, dim, out, nullptr)) return;
    dsa::index_scores_i8_device(iq, iw, kcode, kscale, n0, T, n, heads, dim, out, nullptr);
    ck("index_scores_i8");
}

void index_scores_f32(const float* iq, const float* iw, const float* ik, int n0, int T, int n, int heads, int dim,
                      float* out) {
    dsa::index_scores_f32_device(iq, ik, iw, n0, T, n, heads, dim, out, nullptr);
    ck("index_scores_f32");
}

void index_picks(const float* score, long long stride, int n0, int T, int topk, int* picks, float* margin) {
    if (cudaMemset(picks, 0xff, (size_t) T * topk * sizeof(int)) != cudaSuccess)   // -1 past each row's count
        throw std::runtime_error("nemochonk model: cudaMemset (picks)");
    dsa::topk_device(score, stride, n0, T, topk, picks, margin, nullptr);
    ck("index_picks");
}

namespace {
// The fused decode attention (flash-decoding over the int8 store; QFN's decode attention reads its K/V once a
// step - invented here for the one K/V head the 16 query heads share): block (row, group of kHg heads, split), a
// warp a picked position at a time, each lane 8 of the 256 channels: K dequantized in registers, the kHg dots
// reduced over the warp, an online softmax per head, V accumulated in registers; the warps merged in shared
// memory into mqa.hpp's (m, l, o) partial, which mqa_merge combines over the splits.  f32 throughout.
constexpr int kHg = 4, kMqWarps = 8, kMqDim = 256;
__global__ void __launch_bounds__(32 * kMqWarps) mqa_flash_kernel(const float* q, const std::int8_t* code,
                                                                  long long cs, const float* scale, long long ss,
                                                                  const int* picks, int pstride, const int* np,
                                                                  int heads, float scl, int splits, double* partials) {
    __shared__ float qs[kHg][kMqDim];
    __shared__ float wm[kMqWarps][kHg], wl[kMqWarps][kHg];
    __shared__ float wo[kMqWarps][kHg][kMqDim];
    const int row = blockIdx.x, hg = blockIdx.y, sp = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int t = threadIdx.x; t < kHg * kMqDim; t += blockDim.x)
        qs[t / kMqDim][t % kMqDim] = q[((size_t) row * heads + hg * kHg + t / kMqDim) * kMqDim + t % kMqDim];
    __syncthreads();
    const int n = np[row];
    const int lo = (int) ((long long) n * sp / splits), hi = (int) ((long long) n * (sp + 1) / splits);
    const int d0 = lane * 8, nbk = kMqDim / dsa::kKvBlock;
    float m[kHg], l[kHg], o[kHg][8];
#pragma unroll
    for (int h = 0; h < kHg; ++h) {
        m[h] = -INFINITY, l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[h][j] = 0.0f;
    }
    for (int i = lo + warp; i < hi; i += kMqWarps) {
        const int pos = picks[(size_t) row * pstride + i];
        const std::int8_t* kc = code + (size_t) pos * cs;
        const float* sc = scale + (size_t) pos * ss;
        const int2 kv = *reinterpret_cast<const int2*>(kc + d0);
        const int2 vv = *reinterpret_cast<const int2*>(kc + kMqDim + d0);
        const float ks = sc[d0 / dsa::kKvBlock], vs = sc[nbk + d0 / dsa::kKvBlock];
        float kf[8], vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            kf[j] = (float) (signed char) (kv.x >> (8 * j)) * ks, kf[4 + j] = (float) (signed char) (kv.y >> (8 * j)) * ks;
            vf[j] = (float) (signed char) (vv.x >> (8 * j)) * vs, vf[4 + j] = (float) (signed char) (vv.y >> (8 * j)) * vs;
        }
#pragma unroll
        for (int h = 0; h < kHg; ++h) {
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += qs[h][d0 + j] * kf[j];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            const float sv = d * scl, mn = fmaxf(m[h], sv);
            const float corr = __expf(m[h] - mn), p = __expf(sv - mn);
            l[h] = l[h] * corr + p;
#pragma unroll
            for (int j = 0; j < 8; ++j) o[h][j] = o[h][j] * corr + p * vf[j];
            m[h] = mn;
        }
    }
#pragma unroll
    for (int h = 0; h < kHg; ++h) {
        if (lane == 0) wm[warp][h] = m[h], wl[warp][h] = l[h];
#pragma unroll
        for (int j = 0; j < 8; ++j) wo[warp][h][d0 + j] = o[h][j];
    }
    __syncthreads();
    const size_t w = (size_t) (2 + kMqDim);
    for (int t = threadIdx.x; t < kHg * kMqDim; t += blockDim.x) {
        const int h = t / kMqDim, d = t % kMqDim;
        float M = -INFINITY;
        for (int k = 0; k < kMqWarps; ++k) M = fmaxf(M, wm[k][h]);
        float L = 0.0f, O = 0.0f;
        if (M != -INFINITY)
            for (int k = 0; k < kMqWarps; ++k) {
                const float f = wm[k][h] == -INFINITY ? 0.0f : __expf(wm[k][h] - M);
                L += wl[k][h] * f, O += wo[k][h][d] * f;
            }
        double* part = partials + (((size_t) row * heads + hg * kHg + h) * splits + sp) * w;
        if (d == 0) part[0] = M == -INFINITY ? -HUGE_VAL : (double) M, part[1] = (double) L;
        part[2 + d] = (double) O;
    }
}
bool mqa_flash_on() {
    static const bool on = [] {
        const char* e = std::getenv("NEMOCHONK_MQA_FLASH");
        return !(e && e[0] == '0');
    }();
    return on;
}
}  // namespace

void mqa_i8(const float* q, const std::int8_t* code, long long cs, const float* scale, long long ss,
            const int* picks, int n0, int T, const mqa::Config& c, int splits, float* out, int call_T) {
    if (T <= 0) return;
    call_T = std::max(call_T, T);
    if (call_T >= 16 && read_tc_on() && k::read_attention(q, code, cs, scale, ss, picks, c.topk, n0, T, c.heads, c.dim, c.scale, out, nullptr))
        return;
    if (splits < 1) splits = 1;
    if (mqa_flash_on() && c.dim == kMqDim && c.heads % kHg == 0 && cs % 8 == 0 && call_T <= 64) {
        const int np_max = std::min(n0 + T, c.topk);
        const int sp = std::max(1, std::min(32, (np_max + 127) / 128));   // ~128 picks a block
        int* dnp = static_cast<int*>(scratch(0).need((size_t) T * sizeof(int)));
        np_kernel<<<blocks_for(T, 128), 128>>>(dnp, n0, T, c.topk);
        double* partials = static_cast<double*>(
            scratch(1).need((size_t) T * c.heads * sp * (2 + c.dim) * sizeof(double)));
        mqa_flash_kernel<<<dim3((unsigned) T, (unsigned) (c.heads / kHg), (unsigned) sp), 32 * kMqWarps>>>(
            q, code, cs, scale, ss, picks, c.topk, dnp, c.heads, c.scale, sp, partials);
        mqa::mqa_merge_device(partials, T, sp, c.heads, c.dim, out, nullptr);
        ck("mqa_i8 flash");
        return;
    }
    const int tile = std::min(T, 64);
    const int np_max = std::min(n0 + T, c.topk);
    int* dnp = static_cast<int*>(scratch(0).need((size_t) T * sizeof(int)));
    np_kernel<<<blocks_for(T, 128), 128>>>(dnp, n0, T, c.topk);   // on the card: no host copy on the step
    const mqa::Layout L = mqa::ws_layout(tile, c.heads, c.dim, np_max, splits);
    char* ws = static_cast<char*>(scratch(1).need(L.bytes));
    float* gathered = reinterpret_cast<float*>(ws);
    double* partials = reinterpret_cast<double*>(ws + L.gathered);
    double* sc = reinterpret_cast<double*>(ws + L.gathered + L.partials);
    for (int r0 = 0; r0 < T; r0 += tile) {
        const int nt = std::min(tile, T - r0);
        mqa::mqa_gather_device(code, cs, scale, ss, picks + (size_t) r0 * c.topk, c.topk, dnp + r0, nt, c.dim,
                               np_max, gathered, nullptr);
        mqa::mqa_attn_device(q + (size_t) r0 * c.heads * c.dim, gathered, dnp + r0, nt, c.heads, c.dim, c.scale,
                             splits, np_max, partials, sc, nullptr);
        mqa::mqa_merge_device(partials, nt, splits, c.heads, c.dim, out + (size_t) r0 * c.heads * c.dim, nullptr);
    }
    ck("mqa_i8");
}

void scratch_release() {
    const int d = dev::current_device();
    if (d < 0 || d >= kMaxCards) return;
    for (int i = 0; i < 3; ++i) scratch(i).b = dev::Buf();
    act_arena(d) = ActArena{};
}

void mqa_reserve(int heads, int dim, int topk, int splits, size_t max_T) {
    if (topk <= 0) return;
    scratch(0).need(max_T * sizeof(int));
    scratch(1).need(mqa::ws_layout(64, heads, dim, topk, std::max(1, splits)).bytes);
}

void attn_f32(const float* q, const float* K, const float* V, const int* picks, int T, int heads, int head_dim,
              int topk, float* out) {
    mtp::mtp_attn_launch(q, K, V, picks, T, heads, head_dim, topk, out, nullptr);
    ck("attn_f32");
}

struct MoeLayer {
    moe::Layer L;
    moe::Plan P;
    moe::Buffers B;   // the layer's weights; its activation pointers stay null (the card's ActArena holds them)
    size_t max_T = 0;
    int dev = 0;
    bool grouped = false;   // moe_read_reserve() took it: its types on its cards
};

// the layer's buffers with the card's activations in (the order of moe_act.hpp ActSizes::at)
static moe::Buffers bufs(const MoeLayer& L) {
    moe::Buffers B = L.B;
    ActArena& a = act_arena(L.dev);
    B.x = a.b[0].as<float>();
    B.routed_in = a.b[1].as<float>();
    B.logits = a.b[2].as<float>();
    B.probs = a.b[3].as<float>();
    B.sel = a.b[4].as<float>();
    B.ids = a.b[5].as<int32_t>();
    B.weights = a.b[6].as<float>();
    B.latent = a.b[7].as<float>();
    B.acc = a.b[8].as<float>();
    B.routed = a.b[9].as<float>();
    B.a = a.b[10].as<float>();
    B.slots = a.b[11].as<float>();
    B.shared_inter = a.b[12].as<float>();
    B.shared = a.b[13].as<float>();
    B.y = a.b[14].as<float>();
    B.counts = a.b[15].as<int32_t>();
    B.offsets = a.b[16].as<int32_t>();
    B.items_t = a.b[17].as<int32_t>();
    B.items_j = a.b[18].as<int32_t>();
    return B;
}
void MoeLayerDeleter::operator()(MoeLayer* p) const {
    if (!p) return;
    moe::moe_buffers_free(p->B, nullptr);
    delete p;
}

MoeLayerPtr moe_make(const moe::Layer& host_in, size_t max_T, bool experts_on_card) {
    MoeLayerPtr p(new MoeLayer);
    moe::Layer host = host_in;
    p->L = host;
    p->max_T = max_T;
    p->P = moe::moe_plan(host, max_T);
    p->dev = dev::current_device();
    if (!experts_on_card) {   // the residency's tables hold the experts (N1.3)
        p->P.total -= p->P.w_up + p->P.w_down;
        p->P.w_up = p->P.w_down = 0;
        host.up = host.down = nullptr;
    }
    // the weights the layer's own; the activations the card's arena (moe_device_bytes: the weights only)
    const moe::ActSizes A = moe::act_sizes(host.p.dim, host.p.experts, host.p.top_k, host.p.latent, host.p.ffn, max_T);
    moe::Plan W = p->P;
    W.x = W.routed_in = W.logits = W.probs = W.sel = W.ids = W.weights = W.latent = W.acc = W.routed = W.a = W.slots =
        W.shared_inter = W.shared = W.y = W.counts = W.offsets = W.items_t = W.items_j = 0;
    W.total = p->P.total - A.total();
    moe::moe_buffers_alloc(p->B, W, nullptr);
    moe::moe_buffers_upload(p->B, host, nullptr, nullptr, W, nullptr);
    act_grow(p->dev, A);
    p->P.total = W.total;
    return p;
}

void moe_run(MoeLayer& L, const float* x, const float* routed, size_t T, float* y) {
    if (T == 0) return;
    if (T > L.max_T) throw std::runtime_error("nemochonk model: an MoE step past its planned rows");
    const size_t bytes = T * L.L.p.dim * sizeof(float);
    moe::Buffers B = bufs(L);
    dev::d2d(B.x, x, bytes);
    dev::d2d(B.routed_in, routed, bytes);
    moe::moe_gpu_run(B, L.L, T, nullptr);
    dev::d2d(y, B.y, bytes);
}

size_t moe_device_bytes(const MoeLayer& L) { return L.P.total; }

const moe::Layer& moe_layer(const MoeLayer& L) { return L.L; }
bool moe_routes_on_card() { return true; }
bool moe_experts_on_card_ok(uint32_t t_up, uint32_t t_down) { return moe::moe_gpu_expert_types(t_up, t_down); }

void moe_front(MoeLayer& L, const float* routed, size_t T, int32_t* ids_h, float* latent_h) {
    if (T > L.max_T) throw std::runtime_error("nemochonk model: an MoE step past its planned rows");
    moe::Buffers B = bufs(L);
    B.routed_in = const_cast<float*>(routed);   // (read in place)
    moe::moe_gpu_front(B, L.L, T, nullptr);
    if (ids_h) dev::d2h(ids_h, B.ids, T * L.L.p.top_k * 4);   // null: the picks stay on the card (a decode step)
    if (latent_h) dev::d2h(latent_h, B.latent, T * L.L.p.latent * 4);
}

void moe_put_slots(MoeLayer& L, size_t T, const float* slots_h) {
    dev::h2d(bufs(L).slots, slots_h, T * L.L.p.top_k * L.L.p.latent * 4);
}

void moe_experts(MoeLayer& L, size_t T, const uint8_t* const* up_tab, const uint8_t* const* down_tab) {
    moe::Buffers B = bufs(L);
    moe::moe_gpu_experts(B, L.L, T, nullptr, up_tab, down_tab);
}

namespace {
// the owner's slots take the far card's rows where the owner's table has no expert and the far table has it (a
// pick neither holds - a miss the CPU lane ran into slots - keeps the lane's row)
__global__ void ep_merge_kernel(float* slots, const float* far_slots, const int32_t* ids,
                                const uint8_t* const* up_tab, const uint8_t* const* far_up_own, int64_t items, int lat) {
    const int64_t i = blockIdx.x;
    if (i >= items || ids[i] < 0 || up_tab[ids[i]] || !far_up_own[ids[i]]) return;
    for (int c = threadIdx.x; c < lat; c += blockDim.x) slots[i * lat + c] = far_slots[i * lat + c];
}
struct EpFar {   // a far card's work buffers (shared by every EP layer it helps: its stream orders them)
    moe::Buffers B;
    size_t ids = 0, latent = 0, slots = 0, a = 0, ne = 0;
    dev::Buf stage;   // on the owner: the far rows back
    void* ev_a = nullptr;
    void* ev_b = nullptr;
};
EpFar ep_far_[16][16];
void ep_release() {
    for (auto& row : ep_far_)
        for (EpFar& F : row) {
            moe::moe_buffers_free(F.B, nullptr);
            F.stage = dev::Buf();
            dev::event_free(F.ev_a);
            dev::event_free(F.ev_b);
            F = EpFar{};
        }
}
EpFar& ep_far(int own, int far_dev, const moe::Plan& P) {
    auto& f = ep_far_;
    if (own < 0 || own >= 16 || far_dev < 0 || far_dev >= 16) throw std::runtime_error("nemochonk model: EP card past 16");
    EpFar& F = f[own][far_dev];
    auto grow = [](float*& p, size_t& have, size_t want) {
        if (have >= want) return;
        ++k::scratch_moves();
        if (p) cudaFree(p);
        if (cudaMalloc(reinterpret_cast<void**>(&p), want) != cudaSuccess)
            throw std::runtime_error("nemochonk model: EP buffers");
        have = want;
    };
    auto growi = [](int32_t*& p, size_t have, size_t want) {
        if (p && have >= want) return;
        ++k::scratch_moves();
        if (p) cudaFree(p);
        if (cudaMalloc(reinterpret_cast<void**>(&p), want) != cudaSuccess)
            throw std::runtime_error("nemochonk model: EP buffers");
    };
    {
        dev::OnDevice on(far_dev);
        if (F.ids < P.ids || F.ne < P.offsets) {
            const size_t ni = std::max(F.ids, P.ids), nn = std::max(F.ne, P.offsets);
            growi(F.B.ids, F.ids, ni);
            growi(F.B.items_t, F.ids, ni);
            growi(F.B.items_j, F.ids, ni);
            growi(F.B.counts, F.ne, nn);
            growi(F.B.offsets, F.ne, nn);
            F.ids = ni, F.ne = nn;
        }
        grow(F.B.latent, F.latent, P.latent);
        grow(F.B.a, F.a, P.a);
        size_t sl = F.slots;
        grow(F.B.slots, sl, P.slots);
        F.slots = sl;
        if (!F.ev_b) F.ev_b = dev::event_new(far_dev);
    }
    dev::OnDevice on(own);
    if (F.stage.size() < P.slots) F.stage = dev::Buf(P.slots), ++k::scratch_moves();
    if (!F.ev_a) F.ev_a = dev::event_new(own);
    return F;
}
}  // namespace

void moe_ep_reserve(MoeLayer& L, int own_dev, int far_dev) {
    ep_far(own_dev, far_dev, L.P);
}

void ep_merge(float* slots, const float* far_slots, const int32_t* ids, const uint8_t* const* up_tab,
              const uint8_t* const* far_up_own, int64_t items, int lat) {
    if (items <= 0) return;
    ep_merge_kernel<<<(unsigned) items, 128>>>(slots, far_slots, ids, up_tab, far_up_own, items, lat);
    ck("ep_merge");
}

void moe_experts_ep(MoeLayer& L, size_t T, const uint8_t* const* up_tab, const uint8_t* const* down_tab, int own_dev,
                    int far_dev, const uint8_t* const* far_up, const uint8_t* const* far_down,
                    const uint8_t* const* far_up_own) {
    const size_t k = L.L.p.top_k, lat = L.L.p.latent, items = T * k;
    EpFar& F = ep_far(own_dev, far_dev, L.P);
    const moe::Buffers B = bufs(L);
    dev::event_record(F.ev_a);
    {
        dev::OnDevice on(far_dev);
        dev::stream_wait_event(F.ev_a);
        dev::peer_async(F.B.ids, far_dev, B.ids, own_dev, items * 4);
        dev::peer_async(F.B.latent, far_dev, B.latent, own_dev, T * lat * 4);
        if (!moe::moe_gpu_direct(B, L.L, T)) {   // the tiled form's work list (moe_gpu_front's)
            dev::peer_async(F.B.items_t, far_dev, B.items_t, own_dev, items * 4);
            dev::peer_async(F.B.items_j, far_dev, B.items_j, own_dev, items * 4);
            dev::peer_async(F.B.counts, far_dev, B.counts, own_dev, L.P.counts);
            dev::peer_async(F.B.offsets, far_dev, B.offsets, own_dev, L.P.offsets);
        }
        moe::moe_gpu_experts(F.B, L.L, T, nullptr, far_up, far_down);
        dev::peer_async(F.stage.get(), own_dev, F.B.slots, far_dev, items * lat * 4);
        dev::event_record(F.ev_b);
    }
    moe::moe_gpu_experts(B, L.L, T, nullptr, up_tab, down_tab);
    dev::stream_wait_event(F.ev_b);
    ep_merge(B.slots, F.stage.as<const float>(), B.ids, up_tab, far_up_own, (int64_t) items, (int) lat);
}

void moe_back(MoeLayer& L, const float* x, size_t T, float* y) {
    moe::Buffers B = bufs(L);
    B.x = const_cast<float*>(x), B.y = y;   // (in place: y is written last)
    moe::moe_gpu_back(B, L.L, T, nullptr);
}

// ---- a prompt read's MoE through the grouped products (moe/moe_read.hpp): each card of the pair sums its own picks,
// the owner adds the partner's (T, latent) sum - no pick's rows cross the link
#if NEMOCHONK_MOE_READ
namespace {
constexpr size_t kReadMinRows = 64;
struct ReadCard {
    dev::Buf scratch, in, sum, far;   // the products' scratch; the partner's picks here; this card's sum; the partner's
    void* ev_in = nullptr;
    void* ev_out = nullptr;
};
ReadCard read_card_[kMaxCards];
void read_release() {
    for (ReadCard& R : read_card_) {
        dev::event_free(R.ev_in);
        dev::event_free(R.ev_out);
        R = ReadCard{};
    }
}
size_t read_in_bytes(const moe::LayerParams& p, size_t T) { return T * (p.latent + 2 * p.top_k) * 4; }
moe::rd::Part read_part(const moe::Layer& L, size_t T, int dev) {
    ActArena& A = act_arena(dev);
    moe::rd::Part p;
    p.t_up = L.t_up, p.t_down = L.t_down;
    p.T = (int64_t) T, p.k = L.p.top_k, p.ne = L.p.experts, p.lat = L.p.latent, p.ffn = L.p.ffn;
    p.clamp = L.p.clamp;
    p.a = A.b[10].as<float>(), p.y = A.b[11].as<float>();
    p.batch = (int64_t) (A.b[10].size() / (L.p.ffn * 4));
    p.scratch = read_card_[dev].scratch.get();
    p.sum = read_card_[dev].sum.as<float>();
    return p;
}
}  // namespace
bool moe_read_ready(const MoeLayer& L, size_t T) {
    return dev::switches().moe_read && T >= kReadMinRows && L.grouped;
}
size_t moe_read_bytes(size_t dim, size_t experts, size_t top_k, size_t latent, size_t ffn, size_t max_T) {
    const int64_t batch = (int64_t) (moe::act_sizes(dim, experts, top_k, latent, ffn, max_T).a / (ffn * 4));
    const size_t each = 2 << 20;   // (the allocator's rounding, four buffers)
    return moe::rd::scratch_bytes((int64_t) max_T, (int64_t) top_k, (int64_t) experts, (int64_t) latent, (int64_t) ffn, batch) +
           max_T * (3 * latent + 2 * top_k) * 4 + 4 * each;
}
void moe_picks_install() { moe::rd::install_picks(); }
void moe_read_reserve(MoeLayer& L, int far_dev) {
    const moe::LayerParams& p = L.L.p;
    for (int d : {L.dev, far_dev}) {
        if (d < 0) continue;
        dev::OnDevice on(d);
        if (!moe::rd::supported(L.L.t_up, L.L.t_down, p.latent, p.ffn)) return;
    }
    for (int d : {L.dev, far_dev}) {
        if (d < 0) continue;
        dev::OnDevice on(d);
        act_grow(d, moe::act_sizes(p.dim, p.experts, p.top_k, p.latent, p.ffn, L.max_T));
        ReadCard& R = read_card_[d];
        auto grow = [](dev::Buf& b, size_t n) {
            if (b.size() < n) b = dev::Buf(n);
        };
        const int64_t batch = (int64_t) (act_arena(d).b[10].size() / (p.ffn * 4));
        grow(R.scratch, moe::rd::scratch_bytes((int64_t) L.max_T, p.top_k, p.experts, p.latent, p.ffn, batch));
        grow(R.sum, L.max_T * p.latent * 4);
        if (far_dev >= 0) grow(d == L.dev ? R.far : R.in, d == L.dev ? L.max_T * p.latent * 4 : read_in_bytes(p, L.max_T));
        if (!R.ev_in) R.ev_in = dev::event_new(d);
        if (!R.ev_out) R.ev_out = dev::event_new(d);
    }
    L.grouped = true;
}
void moe_read_front(MoeLayer& L, const float* routed, size_t T) {
    if (T > L.max_T) throw std::runtime_error("nemochonk model: an MoE read past its planned rows");
    moe::Buffers B = bufs(L);
    B.routed_in = const_cast<float*>(routed);
    moe::moe_gpu_route(B, L.L, T, nullptr);
    matmul({B.lat_down, L.L.t_lat_down, (int64_t) L.L.p.dim, (int64_t) L.L.p.latent}, routed, B.latent, (int64_t) T);
}
void moe_read_finish(MoeLayer& L, const float* x, size_t T, float* y, const uint8_t* const* up_tab,
                     const uint8_t* const* down_tab, int far_dev, const uint8_t* const* far_up,
                     const uint8_t* const* far_down) {
    const moe::LayerParams& p = L.L.p;
    const moe::Buffers B = bufs(L);
    const size_t lat = p.latent, k = p.top_k;
    ReadCard& O = read_card_[L.dev];
    moe::rd::Part own = read_part(L.L, T, L.dev);
    own.latent = B.latent, own.ids = B.ids, own.weights = B.weights;
    own.up_tab = up_tab, own.down_tab = down_tab;
    const float* far_sum = nullptr;
    if (far_dev >= 0) {
        ReadCard& F = read_card_[far_dev];
        dev::event_record(O.ev_out);
        dev::OnDevice on(far_dev);
        dev::stream_wait_event(O.ev_out);
        char* in = F.in.as<char>();
        moe::rd::Part f = read_part(L.L, T, far_dev);
        f.latent = reinterpret_cast<float*>(in);
        f.ids = reinterpret_cast<int32_t*>(in + T * lat * 4);
        f.weights = reinterpret_cast<float*>(in + T * (lat + k) * 4);
        f.up_tab = far_up, f.down_tab = far_down;
        dev::peer_async(in, far_dev, B.latent, L.dev, T * lat * 4);
        dev::peer_async(in + T * lat * 4, far_dev, B.ids, L.dev, T * k * 4);
        dev::peer_async(in + T * (lat + k) * 4, far_dev, B.weights, L.dev, T * k * 4);
        moe::rd::run(f, dev::stream());
        dev::peer_async(O.far.get(), L.dev, f.sum, far_dev, T * lat * 4);
        dev::event_record(F.ev_in);
        far_sum = O.far.as<const float>();
    }
    moe::rd::run(own, dev::stream());
    const Mat su{B.sh_up, L.L.t_sh_up, (int64_t) p.dim, (int64_t) p.ffn}, sd{B.sh_down, L.L.t_sh_down, (int64_t) p.ffn, (int64_t) p.dim};
    matmul(su, x, B.shared_inter, (int64_t) T);
    k::ffn_relu2_clamp(B.shared_inter, T * p.ffn, p.clamp, nullptr);
    matmul(sd, B.shared_inter, B.shared, (int64_t) T);
    if (far_sum) dev::stream_wait_event(read_card_[far_dev].ev_in);
    moe::rd::merge_norm(own.sum, far_sum, B.routed_norm, B.routed, (int64_t) T, (int64_t) lat, p.eps, dev::stream());
    matmul({B.lat_up, L.L.t_lat_up, (int64_t) lat, (int64_t) p.dim}, B.routed, y, (int64_t) T);
    add(y, y, B.shared, (int64_t) (T * p.dim));
}
#else
namespace {
void read_release() {}
}  // namespace
bool moe_read_ready(const MoeLayer&, size_t) { return false; }
size_t moe_read_bytes(size_t, size_t, size_t, size_t, size_t, size_t) { return 0; }
void moe_read_reserve(MoeLayer&, int) {}
void moe_picks_install() {}
void moe_read_front(MoeLayer&, const float*, size_t) {}
void moe_read_finish(MoeLayer&, const float*, size_t, float*, const uint8_t* const*, const uint8_t* const*, int,
                     const uint8_t* const*, const uint8_t* const*) {}
#endif

void KernelScratchShape::merge(const KernelScratchShape& o) {
    rows = std::max(rows, o.rows), mm_in = std::max(mm_in, o.mm_in), mm_out = std::max(mm_out, o.mm_out);
    moe_in = std::max(moe_in, o.moe_in), moe_items = std::max(moe_items, o.moe_items);
    native |= o.native;
    if (o.gdp_rh > gdp_rh) gdp_rh = o.gdp_rh, gdp_tier = o.gdp_tier;
    mqa_heads = std::max(mqa_heads, o.mqa_heads), mqa_dim = std::max(mqa_dim, o.mqa_dim);
    mqa_topk = std::max(mqa_topk, o.mqa_topk);
}

namespace {
size_t mqa_ws_bytes(const KernelScratchShape& s) {
    if (s.mqa_heads <= 0 || s.mqa_dim <= 0 || s.rows <= 0) return 0;
    const int T = (int) s.rows, np_max = std::min(T + s.mqa_topk, s.mqa_topk);
    const int sp = std::max(1, std::min(32, (np_max + 127) / 128));
    const size_t flash = (size_t) std::min(T, 64) * s.mqa_heads * sp * (2 + s.mqa_dim) * sizeof(double);
    const size_t tiled = mqa::ws_layout(std::min(T, 64), s.mqa_heads, s.mqa_dim, np_max, 4).bytes;
    return std::max(flash, tiled);
}
}  // namespace

size_t nc_kernel_scratch_bytes(int dev, const KernelScratchShape& s) {
    (void) dev;
    const size_t mm_n = (size_t) s.rows * (size_t) s.mm_in;
    size_t b = k::mm_scratch_bytes(mm_n);
    b += moe::moe_gpu_scratch_bytes((size_t) s.rows * (size_t) s.moe_in, (size_t) s.moe_items);
    b += k::gdp_chunk_ws_bytes(s.rows, s.gdp_rh, (k::GdpChunkTier) s.gdp_tier);
    b += (size_t) s.rows * sizeof(int) + mqa_ws_bytes(s);
    b += (size_t) s.rows * (size_t) s.mm_out * sizeof(float);   // matmul_multi's staging
    // the native route's scratch (PLAN-nc-ud-fast-routes.md): the q8_1 image at the shape's widest,
    // the IL copy and the route's staging for matmul_multi's strided segments - booked only for a file that
    // has such matrices (else it takes room from the experts) and a shape that could route (256-value blocks)
    if (s.native && s.rows > 0 && s.mm_in > 0 && s.mm_in % 256 == 0) {
        b += (size_t) (mmvq_on() ? s.rows : std::min<int64_t>(s.rows, 64)) * nm::native_q8_1_bytes((int) s.mm_in, 1);
        b += nm::native_q8_1_il_bytes((int) s.mm_in, 4);
        if (mmvq_on()) b += (size_t) s.rows * (size_t) s.mm_out * sizeof(float);
        b += nm::mmvq_tc_act_bytes((int) s.mm_in, nm::kMmvqTcMaxRows);
    }
#if NEMOCHONK_MMQ
    if (s.rows >= kMmqMinRows && s.mm_in % 256 == 0)
        b += maya::prefill::mmq::q8_bytes(s.rows, s.mm_in) + (size_t) (s.rows + maya::prefill::mmq::IDS_PAD) * 4 + 16;
#endif
    return b;
}

bool kernel_scratch_reserve(int dev, const KernelScratchShape& s) {
    if (dev < 0 || dev >= kMaxCards) return false;
    dev::OnDevice on(dev);
    bool ok = k::mm_scratch_reserve((size_t) s.rows * (size_t) s.mm_in);
    ok = moe::moe_gpu_scratch_reserve((size_t) s.rows * (size_t) s.moe_in, (size_t) s.moe_items) && ok;
    if (s.gdp_rh > 0) k::gdp_chunk_ws_reserve(s.rows, s.gdp_rh, (k::GdpChunkTier) s.gdp_tier);   // refused: step loop
    scratch(0).need((size_t) std::max<int64_t>(1, s.rows) * sizeof(int));
    if (const size_t m = mqa_ws_bytes(s)) scratch(1).need(m);
    dev::Buf& t = multi_stage[dev];
    const size_t ms = (size_t) s.rows * (size_t) s.mm_out * 4;
    if (t.size() < ms) t = dev::Buf(ms);
#if NEMOCHONK_MMQ
    if (s.rows >= kMmqMinRows && s.mm_in % 256 == 0) {
        MmqDev& M = mmq_dev_[dev];
        if (M.rows < s.rows || M.cols < s.mm_in) {
            M.rows = std::max(M.rows, s.rows), M.cols = std::max(M.cols, s.mm_in);
            M.xq = dev::Buf(maya::prefill::mmq::q8_bytes(M.rows, M.cols));
            M.ids = dev::Buf((size_t) (M.rows + maya::prefill::mmq::IDS_PAD) * 4);
            M.b = dev::Buf(16);
        }
        if (!M.ctx) M.ctx = new maya::prefill::mmq::Context();
    }
#endif
    // the native route's scratch (PLAN-nc-ud-fast-routes.md): the q8_1 image and the IL copy at the
    // shape's widest, and the route's staging - reserved only when the switch is on (off = today's
    // path byte for byte) so a step allocates nothing (the walk's on-demand growth is the fallback
    // for a shape the booking did not cover)
    // (IQ4_XS rows take the route with the switch off: a step's rows, before any step is recorded over the buffers)
    if (s.native && s.rows > 0 && s.mm_in > 0 && s.mm_in % 256 == 0) {
        RouteScratch& R = route_scratch_[dev];
        scr_grow(R.q8_1, (size_t) (mmvq_on() ? s.rows : std::min<int64_t>(s.rows, 64)) * nm::native_q8_1_bytes((int) s.mm_in, 1));
        scr_grow(R.il, nm::native_q8_1_il_bytes((int) s.mm_in, 4));
        scr_grow(R.tc, nm::mmvq_tc_act_bytes((int) s.mm_in, nm::kMmvqTcMaxRows));
        if (mmvq_on()) scr_grow(R.stage, (size_t) s.rows * (size_t) s.mm_out * sizeof(float));
    }
    return ok;
}

}  // namespace nemochonk::model::ops
