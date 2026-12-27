// src/mm3/mm3_model.cu - maya-mm3's model (mm3_model.hpp): loading, placement over the GPUs, and the forward.
//
// A layer's forward, as transformers' MiniMaxM3VLDecoderLayer:
//   x = rms(h) (1 + w);  q, k, v = x Wq, x Wk, x Wv (EXL3);  per-head RMSNorm, RoPE on 64 of 128 dims;  K, V -> cache
//   the indexer: iq = x Wiq, ik = x Wik (F32 GEMMs over the FP16 weights), normed and rotated, ik -> its cache; each
//   query's block scores (the max over a block's keys), its own block and the 15 best kept, per KV group
//   attention over the kept blocks -> x Wo;  h += it
//   x = rms(h) (1 + w');  layers 0-2: the dense swigluoai MLP;  else the router (F32 logits, sigmoid, + bias, top 4,
//   renormalised), the routed experts (EXL3 sets: the resident ones in one pass, the staged ones in passes of the
//   staging slots), the shared expert, h += 2.0 * routed + shared
#include "mm3_model.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <array>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <tuple>
#if defined(__linux__)
#include <sys/mman.h>
#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "../core/ablate_capture.hpp"   // (SAGUARO_ABLATE_CAPTURE: the direction fitting's read-out)
#include "mm3_ablate.hpp"
#include "mm3_cands.hpp"
#include "mm3_cpu.hpp"
#include "mm3_env.hpp"
#include "mm3_dspark.hpp"
#include "mm3_exl3.hpp"
#include "mm3_geo.hpp"
#include "mm3_gguf.cuh"
#include "mm3_gguf_host.hpp"
#include "mm3_kernels.cuh"
#include "mm3_kv_host_growth.hpp"
#include "mm3_kv_relief.hpp"
#include "mm3_lane_plan.hpp"
#include "mm3_link.cuh"
#include "mm3_os.hpp"
#include "mm3_sizes.hpp"
#include "mm3_state_gate.hpp"
#include "mm3_tp.hpp"
#include "mm3_vision.hpp"
#include "mm3_vmm.hpp"
#include "mm3_wscan.hpp"
#include "../core/vram_late.hpp"   // (#1026: the reserve held for the whole run)
#include "saguaro/program/read_layers.hpp"

namespace mm3 {
namespace x3 = maya::mm3::exl3;

#define CK(call)                                                                       \
    do {                                                                               \
        const cudaError_t e_ = (call);                                                 \
        if (e_ != cudaSuccess) {                                                       \
            err = std::string(#call) + ": " + cudaGetErrorString(e_);                  \
            return false;                                                              \
        }                                                                              \
    } while (0)
#define CB(call)                                                                       \
    do {                                                                               \
        const cublasStatus_t b_ = (call);                                              \
        if (b_ != CUBLAS_STATUS_SUCCESS) {                                             \
            err = std::string(#call) + ": cublas status " + std::to_string((int) b_);  \
            return false;                                                              \
        }                                                                              \
    } while (0)

namespace {

constexpr int kHeadRows = 32;   // the output head's rows a GEMM (its F32 logits buffer)
constexpr int kWin = 16;        // a window's tokens at most (the token path's kernels: mv's columns, win_experts)
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}


struct Src {   // an expert's nine pieces in the mapped files: (w1, w3, w2) x (trellis, suh, svh) - a GGUF's: the three
               // matrices' rows alone (pieces 0, 3, 6; the others empty)
    const uint8_t* p[9];
    size_t n[9];
};

struct Layer {
    int dev = 0;
    bool moe = false;
    float *in1 = nullptr, *post1 = nullptr, *qn1 = nullptr, *kn1 = nullptr, *iqn1 = nullptr, *ikn1 = nullptr;
    x3::Mat q, k, v, o, mg, mu, md, sg, su, sd;
    float *wiq = nullptr, *wik = nullptr, *gate = nullptr, *bias = nullptr;
    // (a GGUF's Q8_0 indexer projections: kept as stored instead of wiq / wik - the token kernels read the blocks, the
    //  prompt path decodes them into Dev::wtmp for its F32 GEMM: the F32 values either way, a quarter of the bytes)
    const uint8_t *wiq8 = nullptr, *wik8 = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr, *ic = nullptr;
    k::IcRef icr;   // (the index cache as the kernels take it: ic, or tiered VRAM / host - SAGUARO_MM3_IC_STREAM)
    k::KvQ kvq;   // (--kv-cache: K's / V's quantized caches - a format other than BF16 instead of kc / vc)
    k::KvHost kvh;   // (--kv-streaming: the caches above a ring, every position in host memory too)
    // (--parallel) every sequence's caches - kc / vc / ic / kvq above are the bound one's (Model::bind)
    struct SeqKv {
        uint16_t *kc = nullptr, *vc = nullptr, *ic = nullptr;
        k::IcRef icr;
        vmm::Range icv;   // (SAGUARO_MM3_ELASTIC: ic's range, mapped as the conversation grows)
        k::KvQ kvq;
        k::KvHost kvh;   // (KV streaming: this conversation's ring tags and host rows)
    };
    std::vector<SeqKv> sk;
    x3::ExpertLayout lay;
    GgFmt gf;   // (a GGUF's experts: their format on the CPU lane)
    size_t blob = 0;
    std::vector<Src> src;
    std::vector<int> res_slot;     // expert -> its slot in the resident region (-1: none)
    std::vector<int> res_ids;      // slot -> expert
    uint8_t* res_base = nullptr;   // the resident region: res_ids.size() blobs, blob bytes apart
    vmm::Range resv;               // (SAGUARO_MM3_ELASTIC: the region's range - its tail given to the index keys)
    int res_cap = 0;               // (... its slots at the load)
    std::vector<const uint8_t*> host_blob;   // expert -> its assembled blob in the pinned pool (null: none)
    // host-free (every routed expert of the layer in VRAM): the decode's plan made on the device from exp_tab (expert ->
    // its blob's device address) - no wait for the routing, no round trip through the host
    bool hf = false;
    unsigned long long* exp_tab = nullptr;
};

struct Dev {
    int id = 0;
    cudaStream_t s = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t hop = nullptr;   // (a forward crossing to the next GPU: its stream waits on this, not the host)
    // a side stream (CUDA): a token's / a window's indexer and router beside its attention's and shared expert's
    // GEMVs - small latency-bound kernels in the shadow of bandwidth-bound ones (fev / jev: the fork, the join)
    cudaStream_t s2 = nullptr;
    cudaEvent_t fev = nullptr, jev = nullptr;
    std::vector<int> layers;
    size_t free0 = 0;
    size_t el_floor = 0;   // (SAGUARO_MM3_ELASTIC: the VRAM kept free - the load's free less a slack)
    // (SAGUARO_MM3_KV_GATHER, elastic + KV streaming int8) a prompt chunk's host K / V blocks copied into VRAM once: the
    // four arrays' ranges (slots of [blk][Hkv] rows each, mapped as a read gets deeper), the block map, a counter
    vmm::Range kgr[4];
    int kg_slots = 0;
    uint8_t* hgr[4] = {};   // (Options::host_gather: the same four regions, allocated at the load)
    int *kg_map = nullptr, *kg_cnt = nullptr;
    // staging
    uint8_t* stg = nullptr;
    size_t slot_bytes = 0;
    int n_slots = 0;
    std::vector<long long> slot_owner;   // layer * 1024 + expert, -1
    std::vector<long long> slot_used;    // the forward counter at its last use
    // the promotions (Options::promote): a slot being filled on the copy stream (pending: its key, its event) is no
    // one's until the copy is done
    cudaStream_t cs = nullptr;
    // S7 (a conversation parked off the serve thread): the park's stream and its two events live on the PARK JOB, not
    // here - park_begin (serve thread) records a job's gate on d.s and park_capture / park_end (a worker) wait and
    // copy on the job's own stream and events, so no CUDA object is ever used from two threads at once (review M1).
    std::vector<cudaEvent_t> slot_ev;
    std::vector<long long> slot_pend;    // the key a pending slot will hold (-1: none)
    std::vector<long long> slot_iss;     // the forward at whose end its copy began
    int n_pending = 0;
    struct Promo {
        int slot;
        const uint8_t* src;
        size_t bytes;
    };
    std::vector<Promo> promo_q;          // the promotions a forward chose, copied at its end (its own copies done)
    uint8_t* pin = nullptr;              // a pinned blob for the copies
    std::vector<uint8_t*> fring;         // (file_readers: pinned blobs a prompt pass's file experts are read into, side by side)
    unsigned long long* plan_h = nullptr;   // pinned: the token's plan (8 pointers, then 8 weights)
    unsigned long long* plan_d = nullptr;
    unsigned char* turbo_h = nullptr;   // PLAN-turbo-live: pinned, then on the device: a byte per conversation
    unsigned char* turbo_d = nullptr;   //   (turbo_drop | turbo_skip << 4, 0: exact) - the router reads the device one
    float* xh_h = nullptr;               // pinned: the token's normed input (the CPU lane's x), then its part + flag
    // pinned staging of a forward's inputs and the head's logits: the copies are the stream's own DMA commands, in its
    // order (a copy from or to pageable memory is not: on Windows + AMD, whose queued work starts only at a host wait,
    // such a copy may run before the kernels queued ahead of it - stale logits)
    float* emb_h = nullptr;              // [chunk][dim] the embeddings (the first layer's GPU)
    int* pos_h = nullptr;                // [chunk] the positions
    int* top_h = nullptr;                // [chunk][k] a prompt chunk's routing, read back
    float* lg_h = nullptr;               // [kHeadRows][vocab] the head's logits (the head's GPU)
    float* cpu_d = nullptr;              // the CPU lane's part [dim] and its flag (an int after it)
    // a window (2 .. kWin tokens: a DSpark verify): the readback (routes, weights, normed inputs), the plan for
    // win_experts (pinned, then on the device), the CPU lane's parts and flags in mapped memory with the flag the
    // device waits on, and the experts' scratch
    uint8_t* win_rb = nullptr;           // pinned: top [kWin][8] int, w [kWin][8] float, x [kWin][dim] float
    uint8_t* win_plan_h = nullptr;       // pinned: plan_ptr [kWin][8], plan_w [kWin][8], grp_ptr [kWin 8], grp_start
    uint8_t* win_plan_d = nullptr;       //   [kWin 8 + 1], grp_ent [kWin 8], n_groups
    float* win_cpu = nullptr;            // mapped: the CPU parts [kWin][dim], then the flags [kWin] int, the wait word
    unsigned win_wait = 0;
    float *win_h = nullptr, *win_part = nullptr;
    float* attp = nullptr;               // a token's / a window's attention splits' partials (k::attn_part_floats)
    float* wtmp = nullptr;               // (Q8_0 indexer projections) the prompt path's F32 copy of one of them
    float* abl_r = nullptr;              // (--ablate) the direction projected out of each residual write (null: off)
    // scratch (chunk rows)
    float *h = nullptr, *xn = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *iq = nullptr, *ik = nullptr;
    float *bs = nullptr, *att = nullptr, *ao = nullptr, *g = nullptr, *u = nullptr, *logit = nullptr, *w = nullptr;
    float *y = nullptr, *sh = nullptr, *inv = nullptr, *out = nullptr, *lg = nullptr;   // (lg: the head's rows)
    uint16_t *xn16 = nullptr, *att16 = nullptr, *h16 = nullptr;
    int *pos = nullptr, *kept = nullptr, *top = nullptr, *rowidx = nullptr, *invrow = nullptr, *bounds = nullptr;
    size_t nblk = 0;
    unsigned* prof_d = nullptr;   // (host-free layers) their routings counted on the device, [layer][expert]
};

size_t g_up = 0;   // (the load's upload_mat / upload_f32 bytes so far: the Monitor's dense weights)

// a GGUF's matrix (pack_gguf.py: <pre>.weight, [n][k] in a ggml block type) onto the device as it is stored
x3::Mat upload_gg(const Tensor& t, const Pack& pk, const std::string& pre, std::vector<void*>& owned, std::string& err) {
    x3::Mat m;
    const int ty = gg::type_of(t.dtype);
    if (t.shape.size() != 2 || !gg::dense_type(ty)) {
        err = pre + ": a " + t.dtype + " tensor the GGUF kernels do not take as a matrix";
        return m;
    }
    m.fmt = gg::kFmtGG;
    m.gg_type = ty;
    m.n = (int) t.shape[0];
    m.k = (int) t.shape[1];
    const size_t rb = gg::row_bytes(ty, m.k);
    if (rb == 0 || t.bytes != rb * (size_t) m.n || m.k % 256 != 0) {
        err = pre + ": " + std::to_string(t.bytes) + " bytes for [" + std::to_string(m.n) + "][" + std::to_string(m.k) +
              "] " + t.dtype;
        return m;
    }
    m.ld = (int) rb;
    void* d = nullptr;
    if (cudaMalloc(&d, t.bytes) != cudaSuccess) {
        err = pre + ": out of device memory";
        return m;
    }
    owned.push_back(d);
    g_up += t.bytes;
    cudaMemcpy(d, pk.data(t), t.bytes, cudaMemcpyHostToDevice);
    m.raw = d;
    return m;
}

x3::Mat upload_mat(const Pack& pk, const std::string& pre, std::vector<void*>& owned, std::string& err) {
    x3::Mat m;
    if (const Tensor* w = pk.get(pre + ".weight"); w != nullptr && gg::type_of(w->dtype) > 0)
        return upload_gg(*w, pk, pre, owned, err);
    const Tensor* tr = pk.get(pre + ".trellis");
    const Tensor* su = pk.get(pre + ".suh");
    const Tensor* sv = pk.get(pre + ".svh");
    if (!tr || !su || !sv || !pk.get(pre + ".mul1") || tr->shape.size() != 3) {
        err = pre + ": not an EXL3 (mul1) matrix";
        return m;
    }
    void *dt = nullptr, *ds = nullptr, *dv = nullptr;
    if (cudaMalloc(&dt, tr->bytes) != cudaSuccess || cudaMalloc(&ds, su->bytes) != cudaSuccess ||
        cudaMalloc(&dv, sv->bytes) != cudaSuccess) {
        err = pre + ": out of device memory";
        return m;
    }
    owned.insert(owned.end(), {dt, ds, dv});
    g_up += tr->bytes + su->bytes + sv->bytes;
    cudaMemcpy(dt, pk.data(*tr), tr->bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, pk.data(*su), su->bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, pk.data(*sv), sv->bytes, cudaMemcpyHostToDevice);
    m.trellis = (const uint32_t*) dt;
    m.suh = (const uint16_t*) ds;
    m.svh = (const uint16_t*) dv;
    m.k = (int) (su->bytes / 2);
    m.n = (int) (sv->bytes / 2);
    m.k2 = (int) tr->shape[2] / 8;
    m.cb = 2;
    if (!x3::supported(m)) err = pre + ": shape / bits not covered by the EXL3 kernels";
    return m;
}

// a tensor's stored bytes on the device as they are (a GGUF's Q8_0 indexer projections: k::rows_dot_q8's blocks)
const uint8_t* upload_raw(const Pack& pk, const std::string& name, std::vector<void*>& owned, std::string& err) {
    const Tensor* t = pk.get(name);
    if (!t) {
        err = name + ": missing";
        return nullptr;
    }
    void* dp = nullptr;
    if (cudaMalloc(&dp, t->bytes) != cudaSuccess) {
        err = name + ": out of device memory";
        return nullptr;
    }
    owned.push_back(dp);
    g_up += t->bytes;
    cudaMemcpy(dp, pk.data(*t), t->bytes, cudaMemcpyHostToDevice);
    return (const uint8_t*) dp;
}

// a float vector on the device: the stored F32 / F16 / BF16 tensor (+ add to every value); a GGUF's Q8_0 (the
// indexer's projections) dequantized exactly - ggml's value, an F16 scale times an int8
float* upload_f32(const Pack& pk, const std::string& name, float add, std::vector<void*>& owned, size_t& n,
                  std::string& err) {
    const Tensor* t = pk.get(name);
    if (!t) {
        err = name + ": missing";
        return nullptr;
    }
    const bool q8 = t->dtype == "Q8_0";
    const size_t es = t->dtype == "F32" ? 4 : 2;
    n = q8 ? t->bytes / 34 * 32 : t->bytes / es;
    std::vector<float> h(n);
    const uint8_t* d = pk.data(*t);
    for (size_t i = 0; i < n; ++i) {
        float v;
        if (q8) {
            const uint8_t* b = d + i / 32 * 34;
            v = gg::host_f16((uint16_t) (b[0] | b[1] << 8)) * (float) (int8_t) b[2 + i % 32];
        } else if (t->dtype == "F32") {
            std::memcpy(&v, d + 4 * i, 4);
        } else if (t->dtype == "BF16") {
            uint16_t b;
            std::memcpy(&b, d + 2 * i, 2);
            const uint32_t u = (uint32_t) b << 16;
            std::memcpy(&v, &u, 4);
        } else if (t->dtype == "F16") {
            uint16_t b;
            std::memcpy(&b, d + 2 * i, 2);
            // FP16 -> F32
            const uint32_t s = (uint32_t) (b & 0x8000) << 16, e = (b >> 10) & 0x1f, m = b & 0x3ff;
            uint32_t u;
            if (e == 0) {
                if (m == 0) {
                    u = s;
                } else {   // subnormal
                    float f = (float) m / 1024.0f / 16384.0f;
                    std::memcpy(&u, &f, 4);
                    u |= s;
                }
            } else if (e == 31) {
                u = s | 0x7f800000u | (m << 13);
            } else {
                u = s | ((e + 112) << 23) | (m << 13);
            }
            std::memcpy(&v, &u, 4);
        } else {
            err = name + ": dtype " + t->dtype;
            return nullptr;
        }
        h[i] = v + add;
    }
    void* dp = nullptr;
    if (cudaMalloc(&dp, n * 4) != cudaSuccess) {
        err = name + ": out of device memory";
        return nullptr;
    }
    owned.push_back(dp);
    g_up += n * 4;
    cudaMemcpy(dp, h.data(), n * 4, cudaMemcpyHostToDevice);
    return (float*) dp;
}

// the prefill calibration's key of this PC: the GPUs (name, architecture, memory), the GPU runtime and driver - a
// calibration measured elsewhere (another GPU, a new driver) is not taken
std::string tune_key_of(const std::vector<int>& gpus) {
    std::string k = "mm3-prefill-1";
    for (int id : gpus) {
        cudaDeviceProp pr{};
        if (cudaGetDeviceProperties(&pr, id) != cudaSuccess) continue;
#if defined(MAYA_USE_HIP)
        std::string arch = pr.gcnArchName;
        if (arch.find(':') != std::string::npos) arch.resize(arch.find(':'));
#else
        const std::string arch = "sm_" + std::to_string(pr.major) + std::to_string(pr.minor);
#endif
        std::string name = pr.name;
        for (char& c : name)
            if (c == '\t' || c == '\n' || c == '|') c = ' ';
        k += "|" + name + " " + arch + " " + std::to_string((pr.totalGlobalMem + (1u << 29)) >> 30) + "GB";
    }
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    return k + "|rt" + std::to_string(rt) + "|drv" + std::to_string(drv);
}

}  // namespace

// SAGUARO_MM3_NUMA_POOL=1 (Linux, several NUMA nodes): the pinned pool split by the cards' NUMA nodes - the experts of a
// card's layers in RAM on that card's node (mbind MPOL_PREFERRED, then registered), so its staging copies do not cross
// the socket link (DS4_NUMA_STAGE's lesson on this 2 + 2 box).  Placement only: the same values, the same tokens.
static int numa_nodes_online() {
#if defined(__linux__)
    int n = 0;
    for (int k = 0; k < 64; ++k) {
        const std::string pth = "/sys/devices/system/node/node" + std::to_string(k);
        if (std::FILE* f = std::fopen((pth + "/cpulist").c_str(), "r")) {
            std::fclose(f);
            ++n;
        }
    }
    return n;
#else
    return 1;
#endif
}
static int dev_node(int dev) {
    char bus[32] = {};
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) return -1;
    std::string id(bus);
    for (char& c : id) c = (char) std::tolower((unsigned char) c);
    std::FILE* f = std::fopen(("/sys/bus/pci/devices/" + id + "/numa_node").c_str(), "r");
    if (f == nullptr) return -1;
    int node = -1;
    if (std::fscanf(f, "%d", &node) != 1) node = -1;
    std::fclose(f);
    return node;
}
static uint8_t* numa_map(size_t bytes, int node) {
#if defined(__linux__)
    void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    unsigned long mask[4] = {0, 0, 0, 0};
    mask[node / 64] = 1ul << (node % 64);
    if (syscall(SYS_mbind, m, bytes, 1 /* MPOL_PREFERRED */, mask, 256, 0) != 0)
        std::fprintf(stderr, "saguaro mm3: NOTE: mbind to NUMA node %d failed: the pool's pages go where they are touched\n", node);
    if (cudaHostRegister(m, bytes, cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        ::munmap(m, bytes);
        return nullptr;
    }
    return (uint8_t*) m;
#else
    (void) bytes, (void) node;
    return nullptr;
#endif
}
static void numa_unmap(uint8_t* p, size_t bytes) {
#if defined(__linux__)
    if (p) ::munmap(p, bytes);
#else
    (void) p, (void) bytes;
#endif
}
// The pinned pool as anonymous memory registered with the GPU (cudaHostRegister), not cudaHostAlloc's: on AMD,
// hipHostMalloc's pages count against TTM's page limit (half the RAM by default), past which the kernel swaps them out -
// a 69 GB pool on a 91 GB PC swapped in and out at 100-400 MB/s and read a 1K prompt at 3.5 tok/s; registered memory
// stays out of that accounting (the GLM engine's RAM tier, the same way; not VmPin-pinned on this ROCm either - the
// win is measured with SAGUARO_MM3_FILE_EVICT keeping the page cache off the pool).  SAGUARO_MM3_POOL_REGISTER=1/0;
// AMD Linux's default 1, NVIDIA's and Windows HIP's 0 (cudaHostAlloc as before - reg_map is Linux-only).
static bool pool_register() {
    static const bool on = [] {
#if !defined(__linux__)
        return false;   // (reg_map is Linux-only: the pool stays cudaHostAlloc's, on Windows HIP as before)
#else
        const char* v = ::mm3::env("MM3_POOL_REGISTER");
#if defined(MAYA_USE_HIP)
        return v == nullptr || std::atoi(v) != 0;
#else
        return v != nullptr && std::atoi(v) != 0;
#endif
#endif
    }();
    return on;
}
static uint8_t* reg_map(size_t bytes) {
#if defined(__linux__)
    void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    if (cudaHostRegister(m, bytes, cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        ::munmap(m, bytes);
        return nullptr;
    }
    return (uint8_t*) m;
#else
    (void) bytes;
    return nullptr;
#endif
}

struct Model::Impl {
    Options o;
    Pack pk;
    Geo g;
    Stats st;
    bool gguf = false;   // (the pack's format: a GGUF's - tools/mm3/pack_gguf.py - else EXL3)
    // the RMSNorm weights' Gemma offset: the checkpoint stores w (the engine multiplies by 1 + w); llama.cpp's
    // converter writes w + 1 into a GGUF already - added once either way
    float norm_add() const { return gguf ? 0.0f : 1.0f; }
    std::vector<Layer> L;
    std::vector<Dev> D;
    std::vector<void*> owned;   // (cudaFree at exit, by device)
    std::vector<int> owned_dev;
    x3::Mat head;
    float* norm1 = nullptr;
    int head_dev = 0;
    // a token's and a verify window's attention: each query's kept blocks in this many runs on blocks of their own,
    // combined in run order (k::sparse_attn's splits - one block a KV group walking all of them left the GPU idle: a
    // query's sums depend on the splits alone, so a window's rows keep the token path's bits).  SAGUARO_MM3_ATTN_SPLIT=1:
    // one run (the decode as before)
    int attn_splits = 16;
    std::vector<float> inv_freq;
    std::vector<float*> inv_dev;
    long long fwd = 0;
    int cur_pos = 0;                 // the last position of the chunk running
    // --parallel: the sequence whose caches the layers' kc / vc / ic / kvq are (bind), and a forward_rows step's rows -
    // row r sequence rseq[r]'s token at position rpos[r] (empty: the forward of the bound sequence)
    int bound = 0;
    std::vector<int> rseq, rpos;
    void bind(int s) {
        if (s == bound || s < 0 || L.empty() || s >= (int) L[0].sk.size()) return;
        for (Layer& l : L) {
            const Layer::SeqKv& c = l.sk[(size_t) s];
            l.kc = c.kc;
            l.vc = c.vc;
            l.ic = c.ic;
            l.icr = c.icr;
            l.kvq = c.kvq;
            if (c.kvh.ring > 0 || o.host_kv) l.kvh = c.kvh;
        }
        bound = s;
    }
    std::vector<std::string> info;
    std::vector<std::string> vram;   // the Monitor's VRAM lines (serve/gpu_map.py), measured at the load's end
    // ---- S7: a conversation's state copied off the serve thread (SlotStore's park pool, src/mm3/mm3_park.hpp).
    // park_begin() plans a job on the serve thread (the layers' source rows, the gate events recorded - no device
    // wait), park_capture() is the worker's one wait and every copy, park_write() puts the image in a file.  The
    // image is exactly what state_save() writes, in the same order, so a file is the same bytes either way.
    static constexpr int kParkJobs = 4;   // (a park in flight per conversation at most; more queue behind)
    struct ParkPlan {   // one layer's rows and where the image holds them
        const uint8_t *kc = nullptr, *ks = nullptr, *vc = nullptr, *vs = nullptr;   // (the streamed layout: the host
        const uint16_t* ic_dev = nullptr;   // (the index-key rows still in VRAM: the first `rv)
        const uint16_t* ic_host = nullptr;  // ... and the tier's rows past it (null: none)
        uint8_t* dst = nullptr;
        size_t rows = 0, kcb = 0, ksb = 0, vcb = 0, vsb = 0, icb = 0;   // (icb: all n rows, 2 bytes a value)
        int rv = 0x7fffffff;   // (the index-key rows in VRAM: min(n, icr.rv))
        int dev = 0;
        bool dev_rows = false;   // (M2, the resident layout: kc / ks / vc / vs above are the VRAM cache's device
    };                           //  rows - the park copies them out on its stream behind the gate, not with a memcpy)
    struct ParkJob {
        // the slot's in-use flag, and the only word two threads touch about a job: park_begin (the serve thread)
        // claims it LAST, once the job is planned, and park_end (a park worker) clears it LAST, once every field
        // is torn down - so park_begin's scan never takes a slot whose last job is still being emptied beside it
        // (the write lambda's park_end runs while the serve loop keeps decoding, request N+1's park_begin beside it)
        std::atomic<bool> live{false};
        int n = 0;
        uint8_t* dst = nullptr;
        size_t bytes = 0;
        std::vector<ParkPlan> plans;   // (the layers' plans, capacity L.size() from the first park: reused every one)
        // (bl4) the draft's section, planned by park_begin into the image right after the layers' rows -
        // the same bytes state_save appends: the header's bytes staged here, and the ring's runs (device
        // -> image, in the image's order) the worker copies behind the head GPU's gate.  dsec_dst null:
        // this park has no draft.
        std::array<uint8_t, kDsparkHeaderBytes> dhdr{};
        uint8_t* dsec_dst = nullptr;
        std::vector<DsparkSeg> dsegs;
        // one entry per GPU (the D order): this slot's own copy stream and its two events, made at its first park
        // and kept for the next - `gate` is recorded on d.s by park_begin, `done` ends the job's own copies.  A job's
        // CUDA objects are touched by the serve thread only through d.s (its own queue) and by one worker otherwise,
        // so two parks in flight never share an event handle or fill a stream another thread is synchronizing
        std::vector<cudaStream_t> park_s;
        std::vector<cudaEvent_t> gate, done;
        ParkJob() = default;
        ParkJob(const ParkJob&) = delete;
        ParkJob& operator=(const ParkJob&) = delete;
        ParkJob(ParkJob&& o) noexcept   // (only the vector's first sizing needs it; the slots never move after)
            : live(o.live.load(std::memory_order_relaxed)), n(o.n), dst(o.dst), bytes(o.bytes),
              plans(std::move(o.plans)), dhdr(o.dhdr), dsec_dst(o.dsec_dst), dsegs(std::move(o.dsegs)),
              park_s(std::move(o.park_s)), gate(std::move(o.gate)), done(std::move(o.done)) {}
    };
    std::vector<ParkJob> park_jobs;   // (sized at the first park, then never reallocated: no allocation per park)
    std::vector<uint16_t> ic_scratch;   // (state_save / state_load's index-key rows: grown, not allocated per call)
    std::vector<int> tag_scratch;       // ... and the ring's tags
    std::vector<uint8_t> kv_scratch;    // (M2) the resident layout's K / V rows, position-chunked between the VRAM
                                        //  cache and the file (state_save / state_load; a park stages into its pool)
    // one layer's K / V array bytes a row (the formats in use, every head) and its index keys - the file's row.
    // One rule with the park image's size and the .bin's, both cache layouts (mm3_state_gate.hpp): the streamed
    // path reads these rows from the host copy the ring streams from, the resident path from the VRAM caches.
    mm3::StateRows state_rows() const {
        const size_t H = (size_t) g.n_kv;
        return {k::kv_code_bytes(o.kv_k) * H, k::kv_scale_bytes(o.kv_k) * H, k::kv_code_bytes(o.kv_v) * H,
                k::kv_scale_bytes(o.kv_v) * H, (size_t) g.ix_dim * 2};
    }
    size_t kv_row_all() const { return state_rows().per_pos(); }
    // dalloc's bytes by what they hold, a device id's (the dense weights: upload_mat's / upload_f32's tally)
    enum { kAW, kAKV, kAAct, kAPool, kADraft, kAN };
    int acat = kAAct;
    std::map<int, std::array<size_t, kAN>> acct;
    std::map<int, size_t> acct_kvh;
    uint8_t* kv_host = nullptr;      // KV streaming: every layer's whole K / V cache (pinned, mapped)
    // ---- elastic host K/V (SAGUARO_MM3_KV_HOST_ELASTIC, on by default; =0: pinned whole at the load as before):
    // the streaming cache is ONE address range for the whole context (mmap, MAP_NORESERVE: no RAM until a page
    // is pinned) and each conversation's rows are pinned with cudaHostRegister as it grows through them, the
    // way QFN's streamed host copies do (kv_host_growth.hpp; the same grow / trim rule in mm3_kv_host_growth.hpp).
    // A registration never moves an address and never re-registers a live one, so the kernels' host pointers -
    // the whole cache's rows at position * row bytes, read over PCIe where the VRAM ring no longer holds a key -
    // stay as carved.  cudaHostUnregister only takes a base, so each grow registers ONE run [backed, target) and
    // a trim can only give whole runs back at the starts they were registered at (kvh_runs, kvh_trim_bound) -
    // the run a trim falls inside stays pinned whole.  Linux only (mmap / madvise); the pinned-whole allocation
    // below stays every other case.
    bool kvh_elastic = false;
    size_t kv_host_span = 0;         // (elastic) the reserved range's bytes (munmap at the end)
    int kvh_step = 32768;            // positions a grow pins at once (SAGUARO_MM3_KV_HOST_STEP, a multiple of 4096)
    struct KvSlab {                  // one (layer, conversation)'s host arrays, its bytes inside kv_host
        int seq = 0;
        uint8_t* a[4] = {};          // K's codes, K's scales, V's codes, V's scales (null: an array that format lacks)
        size_t bpp[4] = {};          // bytes a position of each costs (Hkv rows of that array's row bytes)
    };
    std::vector<KvSlab> kv_slabs;
    std::vector<int> kvh_backed;     // each conversation's pinned positions so far
    std::vector<std::vector<int>> kvh_runs;   // each conversation's registration STARTS (the grow-time `kvh_backed`
                                     // values, ascending, first 0): cudaHostUnregister only takes a base (a run's
                                     // end is the next start, the last run's the conversation's `kvh_backed`), so
                                     // grows append their start and trims / teardown can only give whole runs back
    mutable int kvh_probe_ = -1;     // (kvh_probe_ok: -1 undecided, 0 refused, 1 a registered page keeps its address)
    bool kvh_host_wanted(int max_ctx) const {   // (env + the page-alignment + the address proof, once per load)
        if (const char* v = ::mm3::env("MM3_KV_HOST_ELASTIC"); v != nullptr && std::atoi(v) == 0) return false;
#if !defined(__linux__)
        return false;
#else
        return max_ctx % 4096 == 0 && kvh_probe_ok();   // (a ragged context, or no card to prove it, pins whole)
#endif
    }
    // The kernels read the host rows through the host address itself (as they already read the whole-cache
    // mapping today), so elastic steps need a registered page's device address to BE its host address - QFN's
    // probe, the attribute's proof: one real page decides it (NVIDIA answers yes, so does HIP's flat VA).
    static bool kvh_probe_same_addr() {
#if defined(__linux__)
        void* m = ::mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (m == MAP_FAILED) {
            (void) cudaGetLastError();
            return false;
        }
        uint8_t* a = (uint8_t*) (((uintptr_t) m + 4095) / 4096 * 4096);
        bool ok = false;
        if (cudaHostRegister(a, 4096, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
            void* d = nullptr;
            ok = cudaHostGetDevicePointer(&d, a, 0) == cudaSuccess && d == (void*) a;
            (void) cudaHostUnregister(a);
        }
        (void) cudaGetLastError();
        (void) ::munmap(m, 8192);
        return ok;
#else
        return false;
#endif
    }
    bool kvh_probe_ok() const {   // (every GPU this model runs on must answer with its own address, like QFN:
                                  //  a step on the card that answers differently would fault every grow)
        if (kvh_probe_ < 0) {
            kvh_probe_ = 0;
#if defined(__linux__)
            if (!D.empty()) {
                int cur = 0;
                if (cudaGetDevice(&cur) != cudaSuccess) (void) cudaGetLastError();
                bool ok = true;
                for (const Dev& d : D) {
                    cudaSetDevice(d.id);
                    if (!kvh_probe_same_addr()) {
                        ok = false;
                        break;
                    }
                }
                cudaSetDevice(cur);
                kvh_probe_ = ok ? 1 : 0;
            }
#endif
        }
        return kvh_probe_ == 1;
    }
    static int kvh_host_step() {   // SAGUARO_MM3_KV_HOST_STEP positions at a grow (QFN's: one VRAM resident's worth)
        static const int s = [] {
            const char* v = ::mm3::env("MM3_KV_HOST_STEP");
            const int n = v != nullptr ? std::atoi(v) : 0;
            return std::max(4096, (n > 0 ? n : 32768) / 4096 * 4096);   // (whole 4 KB pages of every array)
        }();
        return s;
    }
    uint8_t* ic_host = nullptr;      // (SAGUARO_MM3_IC_STREAM) the index cache's host tier
    // the index cache's VRAM rows a layer: all (o.max_ctx) unless SAGUARO_MM3_IC_STREAM=<positions> tiers it
    int ic_rows() const {
        const char* v = ::mm3::env("MM3_IC_STREAM");
        const int n = v ? std::atoi(v) : 0;
        return n >= 4096 && n < o.max_ctx ? n / 128 * 128 : o.max_ctx;
    }
    // ---- elastic index keys (SAGUARO_MM3_ELASTIC=<positions>): each conversation's index cache an address range of
    // o.max_ctx rows, el_pos of them mapped at the load and the rest as it grows - VRAM short, the coldest resident
    // experts of that GPU give their slots (ctx_take); an idle engine takes them back (ctx_give).  0: off
    int el_pos = 0;
    long el_taken = 0, el_given = 0;
    std::vector<size_t> el_load;   // (PLAN-vram-live) each layer's resident region as the load mapped it (bytes)
    size_t el_min = (size_t) 256 << 20;   // (VRAM always left free: SAGUARO_MM3_ELASTIC_MIN_FREE_MB)
    size_t ic_row_bytes() const { return (size_t) g.ix_dim * 2; }
    int ctx_room(int s) const {
        if (el_pos <= 0 || L.empty() || s < 0 || s >= (int) L[0].sk.size()) return o.max_ctx;
        size_t m = SIZE_MAX;
        for (const Layer& l : L) m = std::min(m, l.sk[(size_t) s].icv.mapped);
        return (int) std::min<size_t>((size_t) o.max_ctx, m / ic_row_bytes());
    }
    // sequence s's index keys mapped for positions 0 .. n - 1 (can_take: the GPUs idle between calls - experts may
    // give their slots).  Elastic host K/V first: its rows follow the same "positions 0 .. n - 1 are live" promise
    // the forwards make here (a token's store writes both caches at its position).
    bool ctx_ensure(int s, int n, bool can_take, std::string& err) {
        if (!kvh_ensure(s, n, err)) return false;
        if (el_pos <= 0 || L.empty() || s < 0 || s >= (int) L[0].sk.size()) return true;
        const size_t want = (size_t) std::min(n, o.max_ctx) * ic_row_bytes();
        for (Dev& d : D) {
            size_t need = 0;
            for (int li : d.layers) {
                const vmm::Range& r = L[(size_t) li].sk[(size_t) s].icv;
                const size_t w = std::min(r.round(want), r.cap);
                if (w > r.mapped) need += w - r.mapped;
            }
            if (need == 0) continue;
            CK(cudaSetDevice(d.id));
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            // (the floor follows what the forwards' lazy buffers left free - never below el_min)
            d.el_floor = std::max(el_min, std::min(d.el_floor, fr));
            if (fr < need + d.el_floor) {
                if (!can_take) {
                    err = "elastic context: CUDA" + std::to_string(d.id) + " needs its experts' VRAM with work in flight";
                    return false;
                }
                if (!ctx_take(d, need + d.el_floor - fr, err)) return false;
            }
            for (int li : d.layers) {
                vmm::Range& r = L[(size_t) li].sk[(size_t) s].icv;
                const size_t m0 = r.mapped;
                if (!r.grow(want, err)) {
                    const size_t more = std::min(r.round(want), r.cap) - r.mapped + d.el_floor;
                    err.clear();
                    if (!can_take || !ctx_take(d, more, err) || !r.grow(want, err)) {
                        acct[d.id][kAKV] += r.mapped - m0;
                        err = "elastic context: " + err;
                        return false;
                    }
                }
                acct[d.id][kAKV] += r.mapped - m0;
            }
        }
        return true;
    }
    // sequence s's index keys past position n (at least el_pos) unmapped: its rows there are not read again
    void ctx_trim(int s, int n) {
        kvh_trim(s, n);
        if (el_pos <= 0 || L.empty() || s < 0 || s >= (int) L[0].sk.size()) return;
        const size_t keep = (size_t) std::max(n, el_pos) * ic_row_bytes();
        for (Dev& d : D) {
            bool any = false;
            for (int li : d.layers) any |= L[(size_t) li].sk[(size_t) s].icv.mapped > L[(size_t) li].sk[(size_t) s].icv.round(keep);
            if (!any) continue;
            cudaSetDevice(d.id);
            cudaDeviceSynchronize();
            for (int li : d.layers) {
                vmm::Range& r = L[(size_t) li].sk[(size_t) s].icv;
                const size_t m0 = r.mapped;
                r.shrink(keep);
                acct[d.id][kAKV] -= m0 - r.mapped;
            }
        }
    }
    // at least `bytes` of d's VRAM freed: the coldest resident experts (the profile's and this run's routings) leave
    // VRAM - each layer's kept ones moved into the slots below its new end, the region's tail unmapped.  A layer keeps
    // a quarter of its load's experts; a host-free layer keeps all
    bool ctx_take(Dev& d, size_t bytes, std::string& err) {
        struct C {
            uint32_t n;
            int li, e;
        };
        std::vector<C> c;
        for (int li : d.layers) {
            const Layer& l = L[(size_t) li];
            if (!l.moe || l.hf || l.resv.base == 0) continue;
            for (int e : l.res_ids) c.push_back({prof[(size_t) li * g.n_exp + e], li, e});
        }
        std::stable_sort(c.begin(), c.end(), [](const C& a, const C& b) { return a.n < b.n; });
        std::map<int, std::vector<int>> pick;
        auto freed_of = [&](int li, size_t k) {
            const Layer& l = L[(size_t) li];
            return l.resv.mapped - std::min(l.resv.mapped, l.resv.round((l.res_ids.size() - k) * l.blob));
        };
        size_t freed = 0;
        for (const C& x : c) {
            if (freed >= bytes) break;
            const Layer& l = L[(size_t) x.li];
            std::vector<int>& v = pick[x.li];
            if ((int) (l.res_ids.size() - v.size()) <= std::max(1, o.host_kv ? 0 : l.res_cap / 4)) continue;
            const size_t before = freed_of(x.li, v.size());
            v.push_back(x.e);
            freed += freed_of(x.li, v.size()) - before;
        }
        if (freed < bytes) {
            err = "CUDA" + std::to_string(d.id) + ": no VRAM for the context (" + std::to_string(bytes >> 20) +
                  " MB wanted, the experts that may leave give " + std::to_string(freed >> 20) + " MB)";
            return false;
        }
        CK(cudaSetDevice(d.id));
        CK(cudaDeviceSynchronize());
        long n = 0;
        for (auto& kv : pick) {
            Layer& l = L[(size_t) kv.first];
            if (kv.second.empty()) continue;
            const size_t n0 = l.res_ids.size(), n1 = n0 - kv.second.size();
            std::vector<char> gone((size_t) g.n_exp, 0);
            for (int e : kv.second) gone[(size_t) e] = 1;
            std::vector<size_t> holes, movers;
            for (size_t s = 0; s < n1; ++s)
                if (gone[(size_t) l.res_ids[s]]) holes.push_back(s);
            for (size_t s = n1; s < n0; ++s)
                if (!gone[(size_t) l.res_ids[s]]) movers.push_back(s);
            for (size_t i = 0; i < holes.size(); ++i) {
                const int e = l.res_ids[movers[i]];
                CK(cudaMemcpyAsync(l.res_base + holes[i] * l.blob, l.res_base + movers[i] * l.blob, l.blob,
                                   cudaMemcpyDeviceToDevice, d.s));
                l.res_ids[holes[i]] = e;
                l.res_slot[(size_t) e] = (int) holes[i];
            }
            for (int e : kv.second) l.res_slot[(size_t) e] = -1;
            l.res_ids.resize(n1);
            n += (long) kv.second.size();
            st.resident -= (long) kv.second.size();
            st.vram_gb -= (double) (kv.second.size() * l.blob) / (1u << 30);
        }
        CK(cudaStreamSynchronize(d.s));
        for (auto& kv : pick) {
            Layer& l = L[(size_t) kv.first];
            l.resv.shrink(l.res_ids.size() * l.blob);
        }
        graphs_clear();
        el_taken += n;
        std::fprintf(stderr, "saguaro mm3: elastic context: CUDA%d gave %ld experts' VRAM (%zu MB) to the %s\n",
                     d.id, n, freed >> 20, o.host_kv ? "conversations" : "index keys");
        return true;
    }
    // (an idle engine) experts back into the regions while VRAM is free past the floor, the most routed first - for at
    // most budget_s seconds; true: more to give
    // SAGUARO_MM3_KV_GATHER: 1 (default) on, 0 off, 2 every other prompt chunk (a speed check in one load)
    static int kv_gather_mode() {
        static const int m = [] {
            const char* v = ::mm3::env("MM3_KV_GATHER");
            return v ? std::atoi(v) : 1;
        }();
        return m;
    }
    long kg_chunk = 0;
    // a prompt chunk up to pmax: the gather's slots for every block past the ring mapped on each GPU
    bool kvg_ensure(int pmax, std::string& err) {
        if (o.host_kv) return true;   // (Options::host_gather's slots stay)
        for (Dev& d : D) d.kg_slots = 0;
        if (el_pos <= 0 || L.empty() || L[0].kvh.ring <= 0 || pmax < L[0].kvh.ring) return true;
        if (kv_gather_mode() == 2 && (kg_chunk++ & 1)) return true;
        for (Dev& d : D) {
            if (d.kgr[0].base == 0) continue;
            const int want = std::min((int) d.nblk, (pmax + 1 - L[0].kvh.ring) / g.blk + 2);
            const size_t rb[4] = {128, 128, 4, 4};
            size_t need = 0;
            for (int a = 0; a < 4; ++a) {
                const size_t w = d.kgr[a].round((size_t) want * g.blk * g.n_kv * rb[a]);
                if (w > d.kgr[a].mapped) need += w - d.kgr[a].mapped;
            }
            if (need > 0) {
                CK(cudaSetDevice(d.id));
                size_t fr = 0, tot = 0;
                CK(cudaMemGetInfo(&fr, &tot));
                d.el_floor = std::max(el_min, std::min(d.el_floor, fr));
                if (fr < need + d.el_floor && !ctx_take(d, need + d.el_floor - fr, err)) return false;
                for (int a = 0; a < 4; ++a) {
                    const size_t m0 = d.kgr[a].mapped;
                    if (!d.kgr[a].grow((size_t) want * g.blk * g.n_kv * rb[a], err)) return false;
                    acct[d.id][kAKV] += d.kgr[a].mapped - m0;
                }
            }
            d.kg_slots = want;
        }
        return true;
    }
    // a prompt read's end: its gather slots unmapped and the experts they displaced copied back before the decode
    void read_end() {
        bool any = false;
        for (Dev& d : D) any |= d.kgr[0].mapped > 0;
        if (!any) return;
        for (Dev& d : D)
            if (d.kgr[0].mapped > 0) {
                cudaSetDevice(d.id);
                cudaDeviceSynchronize();
                for (vmm::Range& r : d.kgr) {
                    acct[d.id][kAKV] -= r.mapped;
                    r.shrink(0);
                }
                d.kg_slots = 0;
            }
        graphs_clear();
        while (ctx_give(1.0)) {
        }
    }
    // (only / limit / took: the model host's take_back - one GPU, at most `limit` bytes mapped, no floor of our own)
    bool ctx_give(double budget_s, int only = -1, size_t limit = SIZE_MAX, size_t* took = nullptr) {
        if (el_pos <= 0 && !o.host_kv) return false;
        const double t0 = now();
        bool more = false;
        for (Dev& d : D)   // (a deep read's gather slots given back first)
            if (d.kgr[0].mapped > 0) {
                cudaSetDevice(d.id);
                cudaDeviceSynchronize();
                for (vmm::Range& r : d.kgr) {
                    acct[d.id][kAKV] -= r.mapped;
                    r.shrink(0);
                }
                d.kg_slots = 0;
            }
        for (Dev& d : D) {
            if (only >= 0 && d.id != only) continue;
            cudaSetDevice(d.id);
            long n = 0;
            for (;;) {
                int bl = -1, be = -1;
                uint32_t bn = 0;
                for (int li : d.layers) {
                    const Layer& l = L[(size_t) li];
                    if (!l.moe || l.resv.base == 0 || (int) l.res_ids.size() >= l.res_cap) continue;
                    for (int e = 0; e < g.n_exp; ++e)
                        if (l.res_slot[(size_t) e] < 0 && (bl < 0 || prof[(size_t) li * g.n_exp + e] > bn)) {
                            bl = li;
                            be = e;
                            bn = prof[(size_t) li * g.n_exp + e];
                        }
                }
                if (bl < 0) break;
                if (now() - t0 > budget_s) {
                    more = true;
                    break;
                }
                Layer& l = L[(size_t) bl];
                const size_t at = l.res_ids.size() * l.blob;
                const size_t need = l.resv.round(at + l.blob) - l.resv.mapped;
                if (took != nullptr && *took + need > limit) break;
                size_t fr = 0, tot = 0;
                const size_t floor = o.host_kv ? 0 : std::max(d.el_floor, 2 * el_min) + l.resv.gran * 8;
                if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < need + floor) break;
                std::string err;
                if (!l.resv.grow(at + l.blob, err)) break;
                if (n == 0) cudaDeviceSynchronize();   // (d.pin and the streams idle)
                const uint8_t* src = pooled(l, be) ? l.host_blob[(size_t) be] : nullptr;
                std::vector<uint8_t> pg;
                if (src == nullptr) {
                    uint8_t* dst = d.pin;
                    if (dst == nullptr) {
                        pg.resize(l.blob);
                        dst = pg.data();
                    }
                    assemble(l, be, dst);
                    src = dst;
                }
                if (cudaMemcpy(l.res_base + at, src, l.blob, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaGetLastError();
                    l.resv.shrink(at);
                    break;
                }
                l.res_slot[(size_t) be] = (int) l.res_ids.size();
                l.res_ids.push_back(be);
                if (took != nullptr) *took += need;
                ++n;
                ++st.resident;
                st.vram_gb += (double) l.blob / (1u << 30);
            }
            if (n > 0) {
                graphs_clear();
                el_given += n;
                std::fprintf(stderr, "saguaro mm3: elastic context: CUDA%d took %ld experts back into VRAM\n", d.id, n);
            }
            if (more) break;
        }
        return more;
    }
    // ---- the elastic host K/V's steps (mm3_kv_host_growth.hpp's rule): pin positions [from, to) of one slab's
    // arrays as ONE registration at `from` (fresh pages only - a live registration is never touched, so no
    // device wait and no pointer moves), and give a WHOLE registration back: unregister at the base it was
    // made at, then release its pages (the device must be quiet: every give-back - ctx_trim's and the relief's
    // kvh_release_conv below - syncs the cards first).  p is ALWAYS a run's base - cudaHostUnregister unmaps
    // "the memory range whose base address is specified by ptr", an interior pointer is InvalidValue, and pages
    // must never be madvised away under a live registration; bytes is that run's size, what the madvise after a
    // SUCCESSFUL unregister frees
    static bool kvh_register(uint8_t* p, size_t bytes, std::string& err) {
        if (bytes == 0) return true;
#if defined(__linux__) && defined(MAYA_USE_HIP)
        if (::mprotect(p, bytes, PROT_READ | PROT_WRITE) != 0) {   // (kvh_unregister locked it: ROCm keeps the registration)
            cudaGetLastError();
            err = "KV streaming: " + std::to_string(bytes >> 20) + " MB of pinned host memory not unlocked (range lock?)";
            return false;
        }
#endif
        if (cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            cudaGetLastError();
            err = "KV streaming: " + std::to_string(bytes >> 20) + " MB of pinned host memory not registered (RAM?)";
            return false;
        }
        return true;
    }
    static bool kvh_unregister(uint8_t* p, size_t bytes) {
        if (bytes == 0) return true;
        if (cudaHostUnregister(p) != cudaSuccess) { cudaGetLastError(); return false; }   // (still pinned: keep the pages)
#if defined(__linux__) && defined(MAYA_USE_HIP)
        // (fault 3, ref/SECOND-LOOKS-142B.md section 1: the lock failing means the MADV_DONTNEED below never runs,
        // so the RAM is still resident - answer false so a caller's freed figure does not count what it kept)
        if (::mprotect(p, bytes, PROT_NONE) != 0) return false;   // (lock first: ROCm faults the discarded pages back in)
#endif
#if defined(__linux__)
        (void) ::madvise(p, bytes, MADV_DONTNEED);
#endif
        return true;
    }
    // conversation s's host rows for positions 0 .. n - 1 pinned, in whole steps: a conversation with nothing
    // pinned takes ONE step (the start --max-context must not buy), a deeper one doubles what it holds
    bool kvh_ensure(int s, int n, std::string& err) {
        if (!kvh_elastic || s < 0 || s >= (int) kvh_backed.size()) return true;
        const int want = std::min(n, o.max_ctx);
        const int have = kvh_backed[(size_t) s];
        if (want <= have) return true;
        const int target = kvh_grow_pos(have, want, o.max_ctx, kvh_step);
        // one attempt: register [have, target) as one run per slab array; a refusal hands back exactly this
        // step's pages (all or nothing) and answers false, `pinned` the bytes this attempt registered
        size_t want_bytes = 0;   // (the step's whole pinned bytes - what the relief is asked for)
        for (const KvSlab& sl : kv_slabs)
            if (sl.seq == s)
                for (int i = 0; i < 4; ++i)
                    if (sl.a[i] != nullptr) want_bytes += (size_t) (target - have) * sl.bpp[i];
        auto attempt = [&](std::vector<std::pair<uint8_t*, size_t>>& made, size_t& pinned) -> bool {
            made.clear();
            pinned = 0;
            for (KvSlab& sl : kv_slabs) {
                if (sl.seq != s) continue;
                for (int i = 0; i < 4; ++i) {
                    if (sl.a[i] == nullptr) continue;
                    const size_t bytes = (size_t) (target - have) * sl.bpp[i];
                    if (kvh_register(sl.a[i] + (size_t) have * sl.bpp[i], bytes, err)) {
                        made.push_back({sl.a[i] + (size_t) have * sl.bpp[i], bytes});
                        pinned += bytes;
                        continue;
                    }
                    while (!made.empty()) {   // all or nothing: hand back exactly this step's pages, nothing more
                        kvh_unregister(made.back().first, made.back().second);
                        made.pop_back();
                    }
                    pinned = 0;
                    return false;
                }
            }
            return true;
        };
        std::vector<std::pair<uint8_t*, size_t>> made;   // what THIS grow registered: the exact rollback,
        size_t pinned = 0;                               // each run at the base it was made at
        if (!attempt(made, pinned)) {
            // kv-priority (Ken 12-07, RULE memory: context-wins-over-caches): a grow that cannot pin asks the
            // EVICTABLE consumers for the bytes it still wants - never by refusing while a cache could give way -
            // and retries the whole grow once with what they hand back (QFN's reactive relief:
            // engines/qfn/src/core/layer.cpp:1309's round-0-asks-then-retries; the walk src/mm3/mm3_main.cpp).
            const uint64_t got = kv_relief(want_bytes, s);
            std::vector<std::pair<uint8_t*, size_t>> made2;
            size_t pinned2 = 0;
            if (got == 0 || !attempt(made2, pinned2)) {
                // the last refusal carries the numbers (the rule: only when MUST + K/V alone does not fit may a
                // request be refused, and then with the numbers): what was wanted, what the caches gave, the span
                err = "KV streaming: conversation " + std::to_string(s) + " needs " +
                      std::to_string(want_bytes >> 20) + " MB more pinned host K / V (" +
                      std::to_string(target - have) + " of " + std::to_string(o.max_ctx) + " positions); the "
                      "caches gave " + std::to_string(got >> 20) + " MB" +
                      (got > 0 ? " and the driver still refused (RAM?)" : " (RAM?)");
                return false;
            }
            made = std::move(made2);
            pinned = pinned2;
        }
        kvh_backed[(size_t) s] = target;
        kvh_runs[(size_t) s].push_back(have);   // (the run's base: where its unregister must go)
        if (pinned > 0)
            std::fprintf(stderr, "saguaro mm3: KV streaming: conversation %d pinned %zu MB more host K / V "
                                 "(%d positions of %d)\n", s, pinned >> 20, target, o.max_ctx);
        return true;
    }
    // conversation s shortened to n positions: the whole REGISTRATIONS past that unregistered at their own
    // bases and released, the run the boundary falls inside kept (ctx_fit's pause, the device quiet like
    // ctx_trim's)
    void kvh_trim(int s, int n) {
        if (!kvh_elastic || s < 0 || s >= (int) kvh_backed.size()) return;
        const int keep = kvh_trim_pos(kvh_backed[(size_t) s], std::min(n, o.max_ctx), kvh_step);
        if (keep >= kvh_backed[(size_t) s]) return;
        // only whole registrations go back: the boundary snaps to the first run start past `keep`
        // (kvh_trim_bound), so every unregister lands on a base and the run `keep` falls inside stays whole
        std::vector<int>& runs = kvh_runs[(size_t) s];
        const int cut = kvh_trim_bound(kvh_backed[(size_t) s], keep, runs);
        if (cut >= kvh_backed[(size_t) s]) return;   // (no whole run past `keep`: nothing can be given back)
        for (const Dev& d : D) {
            cudaSetDevice(d.id);
            cudaDeviceSynchronize();
        }
        size_t j = runs.size();
        while (j > 0 && runs[j - 1] >= cut) {   // the topmost runs first, each unregistered at its own base
            --j;
            const size_t from = (size_t) runs[j], to = j + 1 < runs.size() ? (size_t) runs[j + 1]
                                                                           : (size_t) kvh_backed[(size_t) s];
            for (KvSlab& sl : kv_slabs) {
                if (sl.seq != s) continue;
                for (int i = 0; i < 4; ++i)
                    if (sl.a[i] != nullptr)
                        kvh_unregister(sl.a[i] + from * sl.bpp[i], (to - from) * sl.bpp[i]);
            }
        }
        runs.resize(j);
        kvh_backed[(size_t) s] = cut;
    }
    // kv-priority (Ken 12-07 RULE context-wins-over-caches): an IDLE conversation's host K/V is the relief a
    // growing conversation's K/V takes from before a request is refused.  Gives back conversation s's WHOLE
    // elastic host K/V - every registration at the base it was made at, its pages back to the OS - and answers
    // the bytes freed (0 when s has nothing pinned, before touching the device).  The device is made quiet first
    // (a registration given back must not be mid-read - the same quiet kvh_trim waits for); the conversation
    // reads from token 0, or its saved file, when it comes back, so nothing of it is lost but the pin.
    size_t kvh_release_conv(int s) {
        if (!kvh_elastic || s < 0 || s >= (int) kvh_backed.size()) return 0;
        const int backed = kvh_backed[(size_t) s];
        if (backed <= 0) return 0;   // (nothing pinned here: no device call, nothing given back)
        std::vector<int>& runs = kvh_runs[(size_t) s];
        if (runs.empty()) return 0;
        for (const Dev& d : D) {   // the device quiet: no queued copy may still read the pages about to go
            cudaSetDevice(d.id);
            cudaDeviceSynchronize();
        }
        size_t freed = 0;
        for (size_t j = 0; j < runs.size(); ++j) {
            const size_t from = (size_t) runs[j];
            const size_t to = j + 1 < runs.size() ? (size_t) runs[j + 1] : (size_t) backed;
            for (KvSlab& sl : kv_slabs) {
                if (sl.seq != s) continue;
                for (int i = 0; i < 4; ++i)
                    if (sl.a[i] != nullptr) {
                        const size_t bytes = (to - from) * sl.bpp[i];
                        // (fault 3: count only the bytes the unregister really gave back - a run whose lock failed
                        // kept its RAM resident, and the freed figure the relief reports must not claim it)
                        if (kvh_unregister(sl.a[i] + from * sl.bpp[i], bytes)) freed += bytes;
                    }
            }
        }
        kvh_backed[(size_t) s] = 0;
        runs.clear();
        return freed;
    }
    // (PLAN-vram-live) the Monitor's lines as the books stand now: the elastic index keys and a prompt's gather slots
    // hold what they have mapped (ctx_ensure / kvg_ensure keep `acct`'s KV term live), and ctx_take gives a resident
    // region's tail while ctx_give maps it back.  The same fields and format as the load's lines; the device is
    // asked (cudaMemGetInfo, the PCI id) only here, at print time.
    std::vector<std::string> vram_lines_live() const {
        std::vector<std::string> out;
        // PLAN-context-panel, output only: the K/V budget fields.  kv_room is what this card can hold for chat
        // state - the index keys' K/V mapped now plus, with the elastic context on, the pool's room they can
        // still map back; kv_ram_room is the pinned host cache KV streaming was given (its bytes are the budget,
        // allocated at the load; 0 without streaming), the same engine-wide figure on every line; parked: this
        // engine parks nothing in RAM outside its slots, so 0.  The load's lines and the TP variant carry them too.
        size_t host_total = 0;
        for (const auto& e : acct_kvh) host_total += e.second;
        for (const Dev& d : D) {
            cudaSetDevice(d.id);
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) { (void) cudaGetLastError(); continue; }
            std::array<size_t, kAN> a{};
            if (auto it = acct.find(d.id); it != acct.end()) a = it->second;
            const bool head = &d - D.data() == (size_t) head_dev;
            const size_t drafter = a[kADraft] + (head && draftm ? draftm->bytes() : 0);
            const size_t vision = vis && vis->device() == d.id ? vis->bytes() : 0;
            long long slots = d.n_slots;
            size_t given = 0;
            for (int li : d.layers) {
                slots += (long long) L[(size_t) li].res_ids.size();
                if ((size_t) li < el_load.size() && L[(size_t) li].resv.mapped < el_load[(size_t) li])
                    given += el_load[(size_t) li] - L[(size_t) li].resv.mapped;
            }
            const size_t pool = a[kAPool] > given ? a[kAPool] - given : 0;
            const size_t kvh = acct_kvh.count(d.id) ? acct_kvh.at(d.id) : 0;
            const size_t kv_room = a[kAKV] + (el_pos > 0 ? pool : 0);
            char pci[32] = "-";
            if (cudaDeviceGetPCIBusId(pci, sizeof pci, d.id) != cudaSuccess) std::snprintf(pci, sizeof pci, "-");
            char b[512];
            std::snprintf(b, sizeof b,
                          "VRAM dev=%d pci=%s total=%zu free=%zu weights=%zu kv=%zu kv_ram=%zu act=%zu drafter=%zu "
                          "window=0 pool=%zu tail=0 borrow=0 vision=0 vision_own=%zu prompt=0 tp=0 tp_n=1 slots=%lld "
                          "ctx=%d layers=%d-%d kv_room=%zu kv_ram_room=%zu parked=%zu",
                          d.id, pci, tot, fr, a[kAW], a[kAKV], kvh, a[kAAct], drafter, pool, vision, slots, o.max_ctx,
                          d.layers.front(), d.layers.back(), kv_room, host_total, (size_t) 0);
            out.push_back(b);
        }
        return out;
    }
    // ... and the cheap version the beat asks between the steps: the bookkeeping the lines follow, a card
    // (the KV the elastic holds, the resident bytes given up) - no device call, no locks.
    std::vector<std::string> vram_live_fp() const {
        std::vector<std::string> out;
        for (const Dev& d : D) {
            std::array<size_t, kAN> a{};
            if (auto it = acct.find(d.id); it != acct.end()) a = it->second;
            size_t given = 0;
            for (int li : d.layers)
                if ((size_t) li < el_load.size() && L[(size_t) li].resv.mapped < el_load[(size_t) li])
                    given += el_load[(size_t) li] - L[(size_t) li].resv.mapped;
            char b[96];
            std::snprintf(b, sizeof b, "%d:%zu:%zu", d.id, a[kAKV], given);
            out.push_back(b);
        }
        return out;
    }
    std::vector<uint32_t> prof;      // routings [layer][expert]: the loaded profile's plus this run's
    std::vector<uint32_t> cpu_seen;  // (MM3_MISS_STATS: the CPU lane's computations [layer][expert] this run)
    // the promotions' scores: an expert not in VRAM, each use (on the CPU lane, or from a slot) adds 1, decayed by
    // kDecay a forward; at kPromote it is copied into the slot whose expert scores least
    std::vector<float> use_score;
    std::vector<long long> use_last;
    static constexpr float kDecay = 0.95f, kPromote = 1.8f;
    static constexpr int kMaxPending = 4;
    uint8_t* pool = nullptr;         // the pinned pool
    size_t pool_reg = 0;             // (pool_register(): its bytes, mapped + registered; 0: cudaHostAlloc's)
    std::vector<std::pair<uint8_t*, size_t>> node_pools;   // (SAGUARO_MM3_NUMA_POOL: a pool a NUMA node, mapped + registered)
    std::unique_ptr<CpuLane> lane;
    std::unique_ptr<Draft> draftm;   // the DSpark draft (on the head's GPU)
    double draft_plan = 0.0;         // plan_memory's room for it (bytes: the draft, its taps, a margin)
    int last_done = 0;               // the last forward's tokens in the cache
    int chunk_run = 0;               // (the prefill calibration: a forward's chunk, at most o.chunk - 0: o.chunk)
    int run_chunk() const { return chunk_run > 0 ? std::min(chunk_run, o.chunk) : o.chunk; }
    std::string tkey, tfile;         // (the prefill calibration's key of this PC and its file)
    // (#1026) the reserve held for the whole run: what each GPU's start and requests allocate after the residency,
    // read from the pack's vram-late.txt at the residency and kept free beside the reserve (src/core/vram_late.hpp;
    // SAGUARO_MM3_LATE_FILE / SAGUARO_MM3_LATE_MB or SAGUARO_VRAM_LATE_*)
    maya::vramlate::Tracker late;
    std::unique_ptr<Vision> vis;     // the vision tower (Options::vision)
    std::vector<Model::Image> imgs;  // the pictures the image tokens of the next forwards take their rows from
    float* taps = nullptr;           // its context's input: [taps][chunk][dim] F32 (the head's GPU)
    std::vector<int> tap_of;         // layer -> its tap (-1: none)
    // --ablate (mm3_ablate.hpp): the unit direction (empty: off; a copy on every GPU, Dev::abl_r) and its scale
    std::vector<float> abl_dir;
    float abl_scale = 0.0f;
    // ... per sequence whether its forwards project it out (set_ablate; empty: no direction)
    std::vector<uint8_t> abl_on;
    bool abl_row(int s) const { return s >= 0 && s < (int) abl_on.size() && abl_on[(size_t) s] != 0; }
    // PLAN-turbo-live: a byte per conversation, its request's live Turbo (turbo_drop | turbo_skip << 4, 0: exact):
    // the router drops the row's picks off the device byte (set_turbo copies it down, stream-ordered), and the
    // host tier decisions read it here (skip: leave out what the SSD / a non-VRAM read would serve).
    std::vector<unsigned char> turbo_on;
    unsigned char turbo_row(int s) const { return s >= 0 && s < (int) turbo_on.size() ? turbo_on[(size_t) s] : 0; }
    int turbo_seq(int t, int T) const {   // a window row's conversation (forward_rows' rseq, else the bound one)
        return !rseq.empty() && (int) rseq.size() == T ? rseq[(size_t) t] : bound;
    }
    unsigned long long turbo_rows(int T) const {   // four bits a row: its conversation's index (the router's map)
        unsigned long long r = 0;
        for (int t = 0; t < T && t < 16; ++t) r |= (unsigned long long) (turbo_seq(t, T) & 15) << (4 * t);
        return r;
    }
    // whether any row of this forward (T rows: forward_rows' rseq, else the bound sequence's) projects it out - the
    // prompt path's split products (gemm_acc, the MoE's write into out) only then, else its fused adds as without
    bool abl_any(const Dev& d, int T) const {
        if (d.abl_r == nullptr || abl_on.empty()) return false;
        if (rseq.empty() || (int) rseq.size() != T) return abl_row(bound);
        for (int s : rseq)
            if (abl_row(s)) return true;
        return false;
    }
    // a residual write y [T][dim] (the attention's or the FFN's, before h += y) loses its component along it - the rows
    // whose sequence asks, a run of rows of one setting at a time (the kernel is a block a row: a row comes out the same
    // whatever else the launch holds; a row left out is not touched)
    void ablate(const Dev& d, float* y, int T) const {
        if (d.abl_r == nullptr || abl_on.empty()) return;
        if (rseq.empty() || (int) rseq.size() != T) {
            if (!abl_row(bound)) return;
            if (maya::ablcap::on()) return maya::ablcap::put(y, T, g.dim, d.s);   // (a fitting run: read out)
            k::project_out(y, d.abl_r, abl_scale, T, g.dim, d.s);
            return;
        }
        for (int t = 0; t < T;) {
            const bool on = abl_row(rseq[(size_t) t]);
            int u = t + 1;
            while (u < T && abl_row(rseq[(size_t) u]) == on) ++u;
            if (on) k::project_out(y + (size_t) t * g.dim, d.abl_r, abl_scale, u - t, g.dim, d.s);
            t = u;
        }
    }

    // ---- SAGUARO_MM3_PROF=1 (one GPU): each forward's GPU time by part, from events on the stream - the time between two
    // marks goes to the second's part (a host wait before it included); printed at the end by kind of forward
    enum { kPAttnIn, kPIxProj, kPIndex, kPIxSel, kPAttn, kPOGemm, kPOut, kPDense, kPRouter, kPRoute, kPSync, kPExperts,
           kPHead, kPDraft, kPN };
    struct Prof {
        bool on = false;
        bool sync = false;        // (SAGUARO_MM3_PROF=2: the host waits at each mark and times it - AMD's events may be
                                  //  stamped as their packet is dispatched, ahead of the kernels before them)
        std::vector<double> ht;
        std::vector<cudaEvent_t> ev;
        std::vector<int> part;
        size_t used = 0;
        double ms[3][kPN] = {};   // [token, window, prompt]
        long fwd[3] = {}, tok[3] = {};
        double wall[3] = {};
    } pf;
    void pmark(Dev& d, int part) {
        if (!pf.on) return;
        if (pf.sync) {
            cudaStreamSynchronize(d.s);
            if (pf.used == pf.ht.size()) {
                pf.ht.push_back(0.0);
                pf.part.push_back(0);
            }
            pf.ht[pf.used] = now();
            pf.part[pf.used++] = part;
            return;
        }
        if (pf.used == pf.ev.size()) {
            cudaEvent_t e = nullptr;
            if (cudaEventCreate(&e) != cudaSuccess) return;
            pf.ev.push_back(e);
            pf.part.push_back(0);
        }
        cudaEventRecord(pf.ev[pf.used], d.s);
        pf.part[pf.used++] = part;
    }
    void pcollect(int kind, int T, double wall_s) {
        if (!pf.on) return;
        if (pf.sync)
            for (size_t i = 1; i < pf.used; ++i) pf.ms[kind][pf.part[i]] += 1e3 * (pf.ht[i] - pf.ht[i - 1]);
        else if (pf.used > 1 && cudaEventSynchronize(pf.ev[pf.used - 1]) == cudaSuccess)
            for (size_t i = 1; i < pf.used; ++i) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, pf.ev[i - 1], pf.ev[i]) == cudaSuccess) pf.ms[kind][pf.part[i]] += ms;
            }
        pf.used = 0;
        ++pf.fwd[kind];
        pf.tok[kind] += T;
        pf.wall[kind] += wall_s;
        static const bool each = ::mm3::env("MM3_PROF_EACH") != nullptr;   // (each prompt chunk's own line)
        if (each && kind == 2) {
            std::fprintf(stderr, "MM3 PROF chunk at %d:", cur_pos);
            preport();
            for (int i = 0; i < kPN; ++i) pf.ms[2][i] = 0;
            pf.fwd[2] = 0;
            pf.tok[2] = 0;
            pf.wall[2] = 0;
        }
    }
    void preport() const {
        if (!pf.on) return;
        static const char* names[kPN] = {"attn-in", "ix-proj", "indexer", "ix-select", "attention", "o-gemm",
                                         "attn-out", "dense-ffn", "router", "router+shared", "route-sync", "experts",
                                         "head", "draft-ctx"};
        static const char* kinds[3] = {"token", "window", "prompt"};
        for (int k = 0; k < 3; ++k) {
            if (pf.fwd[k] == 0) continue;
            double tot = 0;
            for (int i = 0; i < kPN; ++i) tot += pf.ms[k][i];
            std::fprintf(stderr, "MM3 PROF %s: %ld forwards, %ld tokens, %.2f ms a forward (wall %.2f ms):", kinds[k],
                         pf.fwd[k], pf.tok[k], tot / pf.fwd[k], 1e3 * pf.wall[k] / pf.fwd[k]);
            for (int i = 0; i < kPN; ++i)
                if (pf.ms[k][i] > 0) std::fprintf(stderr, " %s %.2f", names[i], pf.ms[k][i] / pf.fwd[k]);
            std::fprintf(stderr, "\n");
        }
    }

    ~Impl() {
        preport();
        if (st.help_experts > 0)
            std::fprintf(stderr, "saguaro mm3: decode help: %ld experts computed by the card beside (CPU lane %ld)\n",
                         st.help_experts, st.cpu_experts);
        graphs_clear();
        for (cudaEvent_t e : pf.ev) cudaEventDestroy(e);
        for (Dev& d : D)
            for (vmm::Range& r : d.kgr)
                if (r.base) {
                    cudaSetDevice(d.id);
                    cudaDeviceSynchronize();
                    r.close();
                }
        for (Layer& l : L) {   // (elastic ranges)
            if (l.resv.base || std::any_of(l.sk.begin(), l.sk.end(), [](const Layer::SeqKv& c) { return c.icv.base != 0; })) {
                cudaSetDevice(D[(size_t) l.dev].id);
                cudaDeviceSynchronize();
            }
            for (Layer::SeqKv& c : l.sk) c.icv.close();
            l.resv.close();
        }
        if (::mm3::env("MM3_MISS_STATS") && !cpu_seen.empty()) {
            long tot = 0, distinct = 0, twice = 0;
            for (uint32_t c : cpu_seen) {
                tot += c;
                distinct += c > 0;
                twice += c > 1 ? c - 1 : 0;
            }
            std::fprintf(stderr, "CPU lane: %ld expert computations, %ld distinct experts, %ld repeats (%.0f%%)\n", tot,
                         distinct, twice, tot ? 100.0 * twice / tot : 0.0);
        }
        for (size_t i = 0; i < owned.size(); ++i) {
            cudaSetDevice(owned_dev[i]);
            cudaFree(owned[i]);
        }
        for (auto& kv : ov_events)
            for (cudaEvent_t e : kv.second) cudaEventDestroy(e);
        for (auto& kv : help_ev) cudaEventDestroy(kv.second);
        if (pool && node_pools.empty()) {
            if (pool_reg) {
                cudaHostUnregister(pool);
                numa_unmap(pool, pool_reg);
            } else {
                cudaFreeHost(pool);
            }
        }
        for (auto& np : node_pools) {
            cudaHostUnregister(np.first);
            numa_unmap(np.first, np.second);
        }
        if (kvh_elastic) {   // (elastic: unregister every run at its own base, then give the address range back)
            for (const KvSlab& sl : kv_slabs) {
                if (sl.seq < 0 || sl.seq >= (int) kvh_runs.size()) continue;
                const std::vector<int>& runs = kvh_runs[(size_t) sl.seq];
                const int b = sl.seq < (int) kvh_backed.size() ? kvh_backed[(size_t) sl.seq] : 0;
                for (size_t j = 0; j < runs.size(); ++j) {   // (a single unregister at the base would free only
                    const size_t from = (size_t) runs[j];    //  the first run and leak the rest of the steps)
                    const size_t to = j + 1 < runs.size() ? (size_t) runs[j + 1] : (size_t) b;
                    for (int i = 0; i < 4; ++i)
                        if (sl.a[i] != nullptr)
                            kvh_unregister(sl.a[i] + from * sl.bpp[i], (to - from) * sl.bpp[i]);
                }
            }
#if defined(__linux__)
            if (kv_host) ::munmap(kv_host, kv_host_span);
#endif
        } else if (kv_host) cudaFreeHost(kv_host);
        if (ic_host) cudaFreeHost(ic_host);
        for (size_t di = 0; di < D.size(); ++di) {
            Dev& d = D[di];
            cudaSetDevice(d.id);
            if (d.cs) cudaStreamSynchronize(d.cs);
            // (S7: every park slot's own stream and events - a park's copies are waited for before its host
            //  buffer goes, so nothing is freed under one, and SlotStore::finish() drained every park first)
            for (ParkJob& pj : park_jobs) {
                if (di < pj.park_s.size() && pj.park_s[di] != nullptr) {
                    cudaStreamSynchronize(pj.park_s[di]);
                    cudaStreamDestroy(pj.park_s[di]);
                    pj.park_s[di] = nullptr;
                }
                if (di < pj.gate.size() && pj.gate[di] != nullptr) { cudaEventDestroy(pj.gate[di]); pj.gate[di] = nullptr; }
                if (di < pj.done.size() && pj.done[di] != nullptr) { cudaEventDestroy(pj.done[di]); pj.done[di] = nullptr; }
            }
            for (cudaEvent_t e : d.slot_ev) cudaEventDestroy(e);
            if (d.cs) cudaStreamDestroy(d.cs);
            if (d.plan_h) cudaFreeHost(d.plan_h);
            if (d.emb_h) cudaFreeHost(d.emb_h);
            if (d.pos_h) cudaFreeHost(d.pos_h);
            if (d.top_h) cudaFreeHost(d.top_h);
            if (d.lg_h) cudaFreeHost(d.lg_h);
            if (d.xh_h) cudaFreeHost(d.xh_h);
            if (d.win_rb) cudaFreeHost(d.win_rb);
            if (d.win_plan_h) cudaFreeHost(d.win_plan_h);
            if (d.win_cpu) cudaFreeHost(d.win_cpu);
            if (d.pin) cudaFreeHost(d.pin);
            for (uint8_t* b : d.fring) cudaFreeHost(b);
            if (d.blas) cublasDestroy(d.blas);
            if (d.hop) cudaEventDestroy(d.hop);
            if (d.fev) cudaEventDestroy(d.fev);
            if (d.jev) cudaEventDestroy(d.jev);
            if (d.s2) cudaStreamDestroy(d.s2);
            if (d.s) cudaStreamDestroy(d.s);
        }
    }

    template <class T>
    bool dalloc(int dev, T*& p, size_t n, std::string& err) {
        void* v = nullptr;
        if (cudaMalloc(&v, std::max<size_t>(n * sizeof(T), 16)) != cudaSuccess) {
            err = "CUDA" + std::to_string(dev) + ": out of device memory (" + std::to_string(n * sizeof(T) >> 20) +
                  " MB)";
            return false;
        }
        owned.push_back(v);
        owned_dev.push_back(dev);
        acct[dev][(size_t) acat] += std::max<size_t>(n * sizeof(T), 16);
        p = (T*) v;
        return true;
    }
    void own_since(size_t n0, int dev) {
        while (owned_dev.size() < owned.size()) owned_dev.push_back(dev);
        (void) n0;
    }

    // a GGUF's experts (pack_gguf.py: experts.E.w1 / w3 / w2.weight, each expert's slice of the GGUF's stacked tensor):
    // the blob gate | up | down, each [rows][blocks] as stored, 256-byte aligned; gate, up and down of any types the
    // kernels take (one each for the layer's 128 experts)
    bool expert_layout_gg(Layer& l, int li, std::string& err) {
        const std::string E = P + "layers." + std::to_string(li) + ".block_sparse_moe.experts.";
        const char* parts[3] = {"w1", "w3", "w2"};
        l.src.assign((size_t) g.n_exp, {});
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            const int n = r < 2 ? g.ff : g.dim, k = r < 2 ? g.dim : g.ff;
            const Tensor* t0 = pk.get(E + "0." + parts[r] + ".weight");
            const int ty = t0 ? gg::type_of(t0->dtype) : -1;
            const size_t bytes = (size_t) n * gg::row_bytes(ty, k);
            if (t0 == nullptr || !gg::expert_type(ty) || bytes == 0 || t0->bytes != bytes) {
                err = E + "0." + parts[r] + ": not a [" + std::to_string(n) + "][" + std::to_string(k) +
                      "] expert matrix the GGUF kernels take (" + (t0 ? t0->dtype : std::string("missing")) + ")";
                return false;
            }
            for (int e = 0; e < g.n_exp; ++e) {
                const Tensor* t = pk.get(E + std::to_string(e) + "." + parts[r] + ".weight");
                if (t == nullptr || t->dtype != t0->dtype || t->bytes != bytes) {
                    err = E + std::to_string(e) + "." + parts[r] + ": missing, or not expert 0's type and size";
                    return false;
                }
                Src& s = l.src[(size_t) e];
                s.p[r * 3] = pk.data(*t);
                s.n[r * 3] = bytes;
                for (int q = 1; q < 3; ++q) {
                    s.p[r * 3 + q] = nullptr;
                    s.n[r * 3 + q] = 0;
                }
            }
            l.lay.trellis[r] = l.lay.suh[r] = l.lay.svh[r] = off;
            l.lay.gg_type[r] = ty;
            l.lay.k2[r] = 0;
            off += up(bytes);
        }
        l.lay.fmt = gg::kFmtGG;
        l.lay.cb = 0;
        l.blob = off;
        if (o.cpu_threads >= 0 && !gg_fmt(l.lay.gg_type[0], l.lay.gg_type[1], l.lay.gg_type[2], g.dim, g.ff, l.gf, err)) {
            // (a build without ggml-cpu, or a type it has no dot for: the experts outside VRAM are staged instead)
            info.push_back("NOTE: no CPU lane - layer " + std::to_string(li) + "'s experts: " + err);
            std::fprintf(stderr, "saguaro mm3: %s\n", info.back().c_str());
            err.clear();
            o.cpu_threads = -1;
        }
        return true;
    }

    bool expert_layout(Layer& l, int li, std::string& err) {
        if (gguf) return expert_layout_gg(l, li, err);
        const std::string E = P + "layers." + std::to_string(li) + ".block_sparse_moe.experts.";
        const char* parts[3] = {"w1", "w3", "w2"};   // gate, up, down
        const char* pieces[3] = {".trellis", ".suh", ".svh"};
        l.src.assign((size_t) g.n_exp, {});
        size_t off = 0;
        for (int e = 0; e < g.n_exp; ++e) {
            size_t o2 = 0;
            for (int r = 0; r < 3; ++r) {
                for (int q = 0; q < 3; ++q) {
                    const Tensor* t = pk.get(E + std::to_string(e) + "." + parts[r] + pieces[q]);
                    if (!t) {
                        err = E + std::to_string(e) + "." + parts[r] + pieces[q] + ": missing";
                        return false;
                    }
                    l.src[(size_t) e].p[r * 3 + q] = pk.data(*t);
                    l.src[(size_t) e].n[r * 3 + q] = t->bytes;
                    if (e == 0) {
                        if (q == 0) {
                            l.lay.trellis[r] = o2;
                            l.lay.k2[r] = (int) t->shape[2] / 8;
                        } else if (q == 1) {
                            l.lay.suh[r] = o2;
                        } else {
                            l.lay.svh[r] = o2;
                        }
                    } else if (q == 0 && (int) t->shape[2] / 8 != l.lay.k2[r]) {
                        err = E + std::to_string(e) + "." + parts[r] + ": bits differ from expert 0's";
                        return false;
                    }
                    o2 += up(t->bytes);
                }
            }
            if (e == 0) off = o2;
            else if (o2 != off) {
                err = E + std::to_string(e) + ": pieces differ in size from expert 0's";
                return false;
            }
        }
        l.lay.cb = 2;
        l.blob = off;
        if (l.lay.k2[0] != l.lay.k2[1]) {
            err = E + ": gate and up at different bits";
            return false;
        }
        return true;
    }

    // expert e's blob assembled in host memory dst (l.lay's offsets)
    void assemble(const Layer& l, int e, uint8_t* dst) const {
        const Src& s = l.src[(size_t) e];
        for (int r = 0; r < 3; ++r) {
            std::memcpy(dst + l.lay.trellis[r], s.p[r * 3 + 0], s.n[r * 3 + 0]);
            if (s.n[r * 3 + 1] > 0) std::memcpy(dst + l.lay.suh[r], s.p[r * 3 + 1], s.n[r * 3 + 1]);   // (a GGUF's: none)
            if (s.n[r * 3 + 2] > 0) std::memcpy(dst + l.lay.svh[r], s.p[r * 3 + 2], s.n[r * 3 + 2]);
        }
    }

    // expert e's pieces dropped from the mapped files' pages once copied (MM3_LOAD_DROP_PAGES=0: kept - a restart then
    // starts warm and a pack that fits in RAM loads a few seconds faster without the calls)
    // the experts the pinned pool leaves to the model's files: their pages evicted once read (a staging copy assembled,
    // the CPU lane's sums done), so the page cache never grows past them.  Kept, a pool that holds most of the RAM plus
    // the files' pages over-commit it, and the kernel swaps the pool itself (91 GB RX 9070 XT PC, Maya-S: 27 GB swapped
    // in and out for a 1K prompt and 64 tokens, 0.39 tok/s); each such expert is read from the SSD at each use instead.
    // SAGUARO_MM3_FILE_EVICT=1/0; AMD's default 1, NVIDIA's 0 (as before).  Nothing to do when the pool holds them all.
    static bool file_evict() {
        static const bool on = [] {
            const char* v = ::mm3::env("MM3_FILE_EVICT");
#if defined(MAYA_USE_HIP)
            return v == nullptr || std::atoi(v) != 0;
#else
            return v != nullptr && std::atoi(v) != 0;
#endif
        }();
        return on;
    }
    // ---- the experts the pool leaves to the files, read unbuffered (O_DIRECT, as GLM's fast path) into pinned staging or
    // the CPU lane's own blobs: through the page cache (a page fault at a time, the cache reclaimed beside a pool that
    // holds most of the RAM) they came in at ~0.3 GB/s from an SSD that reads 10 GB/s.  SAGUARO_MM3_DIRECT=1/0; AMD's
    // default 1, NVIDIA's 0 (the mapping, as before); a file the OS will not open unbuffered keeps the mapping.
    struct DFile {
        const uint8_t* base = nullptr;
        size_t bytes = 0;
        int fd = -1;
    };
    std::vector<DFile> dfiles;
    std::once_flag dfiles_once;
    static bool direct_wanted() {
        static const bool on = [] {
            const char* v = ::mm3::env("MM3_DIRECT");
#if defined(MAYA_USE_HIP)
            return v == nullptr || std::atoi(v) != 0;
#else
            return v != nullptr && std::atoi(v) != 0;
#endif
        }();
        return on;
    }
    bool direct() {
#if defined(__linux__) && defined(O_DIRECT)
        if (!direct_wanted()) return false;
        std::call_once(dfiles_once, [&] {
            for (size_t i = 0; i < pk.files.size(); ++i) {
                const int fd = ::open((pk.model_dir + "/" + pk.files[i]).c_str(), O_RDONLY | O_DIRECT);
                if (fd < 0) continue;   // (a file the OS will not open unbuffered keeps its mapping: dread has no
                                        //  handle for it, its experts are read through the mapping and evicted after)
                DFile f;
                f.base = pk.map[i];
                f.bytes = pk.map_bytes[i];
                f.fd = fd;
                dfiles.push_back(f);
            }
        });
        return !dfiles.empty();
#else
        return false;
#endif
    }
    // (an expert's pieces all have an unbuffered handle: its read will not touch the page cache)
    bool direct_covers(const Src& s) const {
#if defined(__linux__) && defined(O_DIRECT)
        for (int i = 0; i < 9; ++i)
            if (s.n[i] > 0) {
                const DFile* f = nullptr;
                for (const DFile& x : dfiles)
                    if (s.p[i] >= x.base && s.p[i] + s.n[i] <= x.base + x.bytes) f = &x;
                if (f == nullptr) return false;
            }
        return true;
#else
        (void) s;
        return false;
#endif
    }
    // [p, p + n) of a mapped file into dst: the 4 KB-aligned span around it read unbuffered into this thread's bounce
    // buffer, the bytes copied out (false: no unbuffered handle for that file - the caller reads the mapping)
    bool dread(const uint8_t* p, size_t n, uint8_t* dst) {
#if defined(__linux__) && defined(O_DIRECT)
        const DFile* f = nullptr;
        for (const DFile& x : dfiles)
            if (p >= x.base && p + n <= x.base + x.bytes) f = &x;
        if (f == nullptr || f->fd < 0) return false;
        const uint64_t off = (uint64_t) (p - f->base), a = off & ~(uint64_t) 4095;
        const size_t len = (size_t) (((off + n + 4095) & ~(uint64_t) 4095) - a);
        struct Bounce {   // (freed with its thread: the readers are short-lived threads)
            uint8_t* p = nullptr;
            size_t cap = 0;
            ~Bounce() { std::free(p); }
        };
        thread_local Bounce bb;
        if (bb.cap < len) {
            std::free(bb.p);
            bb.p = nullptr;
            bb.cap = 0;
            if (posix_memalign((void**) &bb.p, 4096, len) != 0) return false;
            bb.cap = len;
        }
        uint8_t* const buf = bb.p;
        size_t got = 0;
        while (got < (size_t) (off - a) + n) {
            const ssize_t r = ::pread(f->fd, buf + got, len - got, (off_t) (a + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            got += (size_t) r;
        }
        std::memcpy(dst, buf + (off - a), n);
        return true;
#else
        (void) p, (void) n, (void) dst;
        return false;
#endif
    }
    // expert e's blob assembled from the files unbuffered (false: read it through the mapping)
    bool assemble_direct(const Layer& l, int e, uint8_t* dst) {
        if (!direct()) return false;
        const Src& s = l.src[(size_t) e];
        const size_t* at[3] = {l.lay.trellis, l.lay.suh, l.lay.svh};
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < 3; ++k)
                if (s.n[r * 3 + k] > 0 && !dread(s.p[r * 3 + k], s.n[r * 3 + k], dst + at[k][r])) return false;
        return true;
    }
    // the CPU lane's file experts of one call read side by side into lane_blobs (unbuffered), their CpuExperts pointed
    // there; the answer says which were (ok[i]: read unbuffered - the rest stay on the mapping, and the caller evicts
    // their pages after the lane's sums).  At most file_readers() threads at a time, as stage_files is capped.
    std::vector<std::vector<uint8_t>> lane_blobs;
    std::vector<char> lane_direct(const Layer& l, const std::vector<int>& es, std::vector<CpuExpert>& cpu,
                                  const std::vector<int>& slot) {
        std::vector<char> ok(es.size(), 0);
        if (es.empty() || !gguf || !direct()) return ok;
        if (lane_blobs.size() < es.size()) lane_blobs.resize(es.size());
        const size_t K = (size_t) std::max(1, file_readers());
        for (size_t w0 = 0; w0 < es.size(); w0 += K) {
            std::vector<std::thread> th;
            for (size_t i = w0; i < std::min(es.size(), w0 + K); ++i) {
                if (lane_blobs[i].size() < l.blob) lane_blobs[i].resize(l.blob);
                th.emplace_back([&, i] { ok[i] = assemble_direct(l, es[i], lane_blobs[i].data()); });
            }
            for (auto& t : th) t.join();
        }
        for (size_t i = 0; i < es.size(); ++i)
            if (ok[i]) {
                CpuExpert& c = cpu[(size_t) slot[i]];
                for (int r = 0; r < 3; ++r) c.gg[r] = lane_blobs[i].data() + l.lay.trellis[r];
            }
        return ok;
    }
    // (file_evict: an expert about to be read from the files asked for at once - MADV_WILLNEED starts the reads of its
    //  pieces, so the few a token or a prompt pass needs come in side by side instead of one page fault after another)
    void willneed_src(const Layer& l, int e) const {
#if defined(__linux__)
        const Src& s = l.src[(size_t) e];
        for (int i = 0; i < 9; ++i)
            if (s.n[i] > 0) {
                const uintptr_t a = (uintptr_t) s.p[i] & ~(uintptr_t) 4095;
                (void) ::madvise((void*) a, (size_t) ((uintptr_t) s.p[i] + s.n[i] - a), MADV_WILLNEED);
            }
#else
        (void) l, (void) e;
#endif
    }
    // (file_evict: a prompt pass's experts from the files read by this many threads side by side into pinned blobs, then
    //  copied - one at a time through d.pin, each copy waited for, the SSD sat mostly idle: ~0.4 GB/s.
    //  SAGUARO_MM3_FILE_READERS=N, 0: one at a time as before; default 8)
    static int file_readers() {
        static const int n = [] {
            const char* v = ::mm3::env("MM3_FILE_READERS");
            return std::max(0, std::min(32, v ? std::atoi(v) : 8));
        }();
        return file_evict() ? n : 0;
    }
    // a staged pass's experts the files serve (slot, expert), read by file_readers() threads at a time into d.fring and
    // copied into their slots on cs; their slots then belong to them (the pass's loop finds them staged).  An expert
    // whose unbuffered read fails is assembled through the mapping and evicted (per file, as the CPU lane's does).
    bool stage_files(const Layer& l, Dev& d, int lid, const std::vector<std::pair<int, int>>& fx, cudaStream_t cs,
                     std::string& err) {
        const size_t K = (size_t) file_readers();
        while (d.fring.size() < K) {
            uint8_t* b = nullptr;
            CK(cudaMallocHost(&b, d.slot_bytes));
            d.fring.push_back(b);
        }
        for (size_t w0 = 0; w0 < fx.size(); w0 += K) {
            const size_t n = std::min(K, fx.size() - w0);
            CK(cudaStreamSynchronize(cs));   // (the ring's last copies done)
            std::vector<std::thread> th;
            for (size_t i = 0; i < n; ++i)
                th.emplace_back([&, i] {
                    if (!assemble_direct(l, fx[w0 + i].second, d.fring[i])) {
                        assemble(l, fx[w0 + i].second, d.fring[i]);
                        evict_src(l, fx[w0 + i].second);
                    }
                });
            for (auto& t : th) t.join();
            for (size_t i = 0; i < n; ++i) {
                const int s = fx[w0 + i].first;
                CK(cudaMemcpyAsync(d.stg + (size_t) s * d.slot_bytes, d.fring[i], l.blob, cudaMemcpyHostToDevice, cs));
                d.slot_owner[(size_t) s] = lid * 1024 + fx[w0 + i].second;
                ++st.staged;
            }
        }
        return true;
    }
    void evict_src(const Layer& l, int e) const {
        const Src& s = l.src[(size_t) e];
        for (int i = 0; i < 9; ++i)
            if (s.n[i] > 0) os::drop_mapped(s.p[i], s.n[i]);
    }

    void drop_src(const Layer& l, int e) const {
        static const bool on = [] {
            const char* v = ::mm3::env("MM3_LOAD_DROP_PAGES");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (!on) return;
        const Src& s = l.src[(size_t) e];
        for (int i = 0; i < 9; ++i)
            if (s.n[i] > 0) os::drop_mapped(s.p[i], s.n[i]);
    }

    // ---- the CPU lane or a staging copy, by their measured costs (as maya-ds4's PCIe lane): a token's experts that are
    // neither in VRAM nor in a staging slot are computed on the CPU lane, or - those in the pinned pool - copied into a
    // staging slot and computed by the GPU (the copies run on the GPU's copy engine while the CPU lane computes the
    // others, and the slot keeps the expert for the next tokens).  calibrate_lane times both on this PC at the load:
    // an expert's copy from the pool, and the CPU lane's time for one expert and for four.  MM3_LANE_SPLIT=0: every such
    // expert on the CPU lane (as before)
    double lane_cpu1 = 0, lane_cpu_add = 0, lane_copy = 0;   // ms (lane_copy 0: not measured - no split)
    LaneRetime lane_rt;   // (decode's own timing of the CPU lane: its decoded tokens' calls - mm3_lane_plan.hpp)

    // a decoded token's CPU-lane call (n experts, ms): the split's costs timed again in decode where the start-up's do
    // not hold (#552: a busy start staged experts the CPU lane computes faster for the whole run)
    void lane_retime(int n, double ms) {
        const double c1 = lane_cpu1, add = lane_cpu_add;
        if (!lane_rt.note(n, ms, lane_cpu1, lane_cpu_add)) return;
        std::fprintf(stderr, "saguaro mm3: the CPU lane timed again in decode: an expert %.2f ms (+%.2f ms each more), "
                             "planned with %.2f (+%.2f); %.2f ms to copy - 4 such experts: %d staged\n",
                     lane_cpu1, lane_cpu_add, c1, add, lane_copy, lane_split(4));
    }

    // of m such experts (each in the pool), how many to stage: the fewest that bring max(CPU lane, copies) down by more
    // than a tenth
    // two links (DECODE_HELP): how many of m to stage when the copies split between d's link and the helper's
    int lane_split2(int m) const {
        if (lane_copy <= 0 || m <= 0) return 0;
        const auto cpu = [&](int c) { return c > 0 ? lane_cpu1 + (c - 1) * lane_cpu_add : 0.0; };
        int best = 0;
        double bt = cpu(m);
        for (int s = 1; s <= m; ++s) {
            const double t = std::max(cpu(m - s), ((s + 1) / 2) * lane_copy + 0.1);   // (+0.1 ms: the helper's hand-offs)
            if (t < bt * 0.9) {
                bt = t;
                best = s;
            }
        }
        return best;
    }
    int helper_of_any(const Dev& d) {   // (the card beside d on its NUMA node, whatever MM3_READ_HELP says)
        auto it = dhelper_cache.find(d.id);
        if (it != dhelper_cache.end()) return it->second;
        int best = -1;
        const int nd = dev_node(d.id);
        for (size_t i = 0; i < D.size() && best < 0; ++i) {
            const Dev& c = D[i];
            if (c.id != d.id && c.n_slots >= 2 && c.xn != nullptr && c.out != nullptr && c.xh_h != nullptr &&
                c.plan_h != nullptr && dev_node(c.id) == nd)
                best = (int) i;
        }
        dhelper_cache[d.id] = best;
        return best;
    }
    std::map<int, int> dhelper_cache;

    int lane_split(int m) const {
        if (lane_copy <= 0 || m <= 0) return 0;
        const auto cpu = [&](int c) { return c > 0 ? lane_cpu1 + (c - 1) * lane_cpu_add : 0.0; };
        int best = 0;
        double bt = cpu(m);
        for (int s = 1; s <= m; ++s) {
            const double t = std::max(cpu(m - s), s * lane_copy);
            if (t < bt * 0.9) {
                bt = t;
                best = s;
            }
        }
        return best;
    }

    void calibrate_lane() {
        if (!lane || !pool) return;
        if (const char* v = ::mm3::env("MM3_LANE_SPLIT"); v != nullptr && std::atoi(v) == 0) return;
        // eight pooled experts of one GPU's layers (different ones: the CPU's caches must not hold them yet), all of the
        // first one's format - the lane's call for four takes one layer's format for them all (with few experts outside
        // VRAM the eight can span layers whose experts differ in type: a GGUF's IQ1_S and IQ2_XXS - it read past them).
        // A round whose four experts took no longer than one was disturbed (#548: the PC busy for that moment - a
        // previous engine's pinned memory still being released - read 3.98 ms an expert instead of 0.31 and staged every
        // expert for the session): another round on eight other experts, up to kRounds, and the least disturbed one
        // (the fastest expert) is kept.  A first round that reads consistently is the only one, as before
        constexpr int kRounds = 3;
        Dev* dp = nullptr;
        std::vector<std::pair<const Layer*, int>> ex;
        const auto same_fmt = [&](const Layer& a, const Layer& b) {
            if (a.blob != b.blob) return false;
            for (int r = 0; r < 3; ++r)
                if (a.lay.gg_type[r] != b.lay.gg_type[r] || a.lay.k2[r] != b.lay.k2[r]) return false;
            return true;
        };
        for (Dev& d : D) {
            if (d.n_slots <= 0) continue;
            ex.clear();
            for (int li : d.layers) {
                const Layer& l = L[(size_t) li];
                if (!ex.empty() && !same_fmt(l, *ex[0].first)) continue;
                for (int e = 0; e < g.n_exp && ex.size() < 8 * kRounds && !l.host_blob.empty(); ++e)
                    if (l.host_blob[(size_t) e] != nullptr) ex.push_back({&l, e});
            }
            if (ex.size() >= 8) {
                dp = &d;
                break;
            }
        }
        if (dp == nullptr) return;
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        cudaSetDevice(dp->id);
        std::vector<float> x((size_t) g.dim), out((size_t) g.dim);
        for (int i = 0; i < g.dim; ++i) x[(size_t) i] = 0.01f * (float) ((i * 37) % 101 - 50);
        const int rounds = (int) ex.size() / 8;
        int round = 0, disturbed = 0;
        double best1 = 0, best_add = 0, best_copy = 0;
        for (; round < rounds; ++round) {
            const size_t b0 = (size_t) round * 8;   // (this round's eight experts)
            std::vector<double> tc;
            for (int r = 0; r < 5; ++r) {   // (the first warms the path up)
                const Layer& l = *ex[b0 + (size_t) r].first;
                const double t0 = now();
                if (cudaMemcpyAsync(dp->stg, l.host_blob[(size_t) ex[b0 + (size_t) r].second], l.blob,
                                    cudaMemcpyHostToDevice, dp->s) != cudaSuccess ||
                    cudaStreamSynchronize(dp->s) != cudaSuccess) {
                    cudaGetLastError();
                    dp->slot_owner.assign((size_t) dp->n_slots, -1);
                    if (round == 0) return;
                    break;   // (an earlier round's numbers stand)
                }
                if (r > 0) tc.push_back(1e3 * (now() - t0));
            }
            if (tc.size() < 4) break;
            dp->slot_owner.assign((size_t) dp->n_slots, -1);   // (slot 0 was written)
            std::vector<double> t1;
            for (int r = 0; r < 4; ++r) {
                const std::vector<CpuExpert> one{
                    cpu_expert(*ex[b0 + (size_t) r].first, ex[b0 + (size_t) r].second, 1.0f)};
                const double t0 = now();
                lane_run(one, x.data(), out.data());
                t1.push_back(1e3 * (now() - t0));
            }
            std::vector<CpuExpert> four;
            for (int r = 4; r < 8; ++r)
                four.push_back(cpu_expert(*ex[b0 + (size_t) r].first, ex[b0 + (size_t) r].second, 0.25f));
            const double t0 = now();
            lane_run(four, x.data(), out.data());
            const double t4 = 1e3 * (now() - t0);
            const double c1 = med(t1);
            if (round == 0 || c1 < best1) {
                best1 = c1;
                best_add = std::max(0.0, (t4 - c1) / 3.0);
                best_copy = med(tc);
            }
            if (t4 > c1) break;   // (four took longer than one: a consistent reading)
            ++disturbed;
        }
        lane_copy = best_copy;
        lane_cpu1 = best1;
        lane_cpu_add = best_add;
        char b[260];
        std::snprintf(b, sizeof b, "CPU lane vs staging (measured): an expert %.2f ms on the CPU lane (+%.2f ms each more), "
                      "%.2f ms to copy - 4 such experts: %d staged%s", lane_cpu1, lane_cpu_add, lane_copy, lane_split(4),
                      disturbed == 0 ? "" : disturbed == 1 ? " (one disturbed reading measured again)"
                                                           : " (disturbed readings measured again)");
        info.push_back(b);
        if (disturbed > 0 && lane_split(4) >= 4)
            std::fprintf(stderr, "mm3: the CPU lane's timing at load stayed disturbed (the PC busy?): every expert outside "
                                 "VRAM is staged this session - restart when the PC is quiet, or MM3_LANE_SPLIT=0\n");
    }

    // RAM a load leaves free (the OS, the page cache's working set, the engine's own threads):
    // the RAM left to the OS beside the pinned pool and KV streaming's host cache: SAGUARO_MM3_RAM_HEADROOM_GB, else a
    // tenth of the RAM (4-16 GB); on AMD 16 GB - ROCm's pinned host memory is TTM pages the kernel swaps out under
    // pressure (a 9 GB headroom on 91 GB with a third of the experts read from the files: swap-ins at ~400 MB/s, a 1K
    // prompt not read in 4 minutes), and the experts read from the files need the page cache
    static double ram_headroom() {
        if (const char* h = ::mm3::env("MM3_RAM_HEADROOM_GB")) return std::max(0.0, std::atof(h)) * (1u << 30);
#if defined(MAYA_USE_HIP)
        return 16.0 * (1u << 30);
#else
        const double t = (double) os::ram_total();
        return t > 0 ? std::min(16.0, std::max(4.0, t / 10.0 / (1u << 30))) * (1u << 30) : 8.0 * (1u << 30);
#endif
    }

    // the decode's indexer projections (a token's or a window's T rows of xn -> iq, ik): both Q8_0 matrices in one
    // launch, else each as it is held
    void index_proj(const Layer& l, Dev& d, int T, cudaStream_t s) {
        const int nq = g.ix_heads * g.ix_dim;
        if (l.wiq8 != nullptr) {
            k::rows_dot_q8(l.wiq8, nq, l.wik8, g.ix_dim, g.dim, d.xn, T, d.iq, d.ik, s);
            return;
        }
        k::rows_dot(l.wiq, nq, g.dim, d.xn, T, d.iq, s);
        k::rows_dot(l.wik, g.ix_dim, g.dim, d.xn, T, d.ik, s);
    }
    // the side stream's branch: it waits for d.s's work so far (fork, its stream returned - d.s without one, or `use`
    // false), d.s for the branch's (join).  (A token's host-free layer keeps one stream: measured on the V100s, the
    // two cross-stream waits a branch costs outweighed what the branch hid; a window's or a layer whose routing the
    // host waits for gains.)
    cudaStream_t fork(Dev& d, bool use = true) {
        if (d.s2 == nullptr || !use) return d.s;
        cudaEventRecord(d.fev, d.s);
        cudaStreamWaitEvent(d.s2, d.fev, 0);
        return d.s2;
    }
    void join(Dev& d, bool use = true) {
        if (d.s2 == nullptr || !use) return;
        cudaEventRecord(d.jev, d.s2);
        cudaStreamWaitEvent(d.s, d.jev, 0);
    }
    // the routing the host reads (n ids) names real experts: the router's kernel leaves 0x7fffffff where a token's
    // logits are NaN (no expert compares better), and the host indexed its per-expert tables with it - an access
    // violation with nothing in the log (#672: Windows, an RTX 4070 Ti SUPER + 5070 Ti, the first request).  Such a
    // request now ends with an error that says where.
    // l, d, T given (the router's T rows of input in d.xn, its logits in d.logit): the error also says where the NaN
    // came from - the router's input and logits, the layer's gate and bias on the GPU against the model's files, and
    // the first NaN / Inf the files hold in the layers up to this one (a damaged download keeps its size; #672: the
    // same layer on every GPU and split).  SAGUARO_MM3_DUMP_ROUTER=<file>: the input and logits rows written there too.
    bool routes_ok(const int* top, int n, size_t li, std::string& err, const Layer* l = nullptr, Dev* d = nullptr,
                   int T = 0) const {
        for (int i = 0; i < n; ++i)
            if (top[i] < 0 || top[i] >= g.n_exp) {
                const cudaError_t e = cudaGetLastError();
                err = "layer " + std::to_string(li) + ": the router picked expert " + std::to_string(top[i]) +
                      " of " + std::to_string(g.n_exp) + " (row " + std::to_string(i / std::max(1, g.k_exp)) +
                      ") - the layer's input holds NaN/Inf or its routing did not run (last CUDA error: " +
                      cudaGetErrorString(e) + ")";
                if (l != nullptr && d != nullptr && T > 0) err += route_diag(*l, *d, T, li);
                return false;
            }
        return true;
    }
    std::string route_diag(const Layer& l, Dev& d, int T, size_t li) const {
        namespace ws = ::mm3::wscan;
        const auto num = [](double v) {
            char b[32];
            std::snprintf(b, sizeof b, "%.4g", v);
            return std::string(b);
        };
        const auto stats = [&](const char* what, const ws::Stats& s) {
            std::string r = std::string(what) + ": " + std::to_string(s.bad()) + " of " + std::to_string(s.n) +
                            " not finite (" + std::to_string(s.nan) + " NaN, " + std::to_string(s.inf) + " Inf)";
            if (s.bad() < s.n) r += ", the finite ones " + num(s.lo) + " .. " + num(s.hi);
            return r;
        };
        std::string r;
        int cur = 0;
        (void) cudaGetDevice(&cur);
        (void) cudaSetDevice(d.id);
        (void) cudaDeviceSynchronize();   // (the router's side stream too)
        (void) cudaSetDevice(cur);
        std::vector<float> xn((size_t) T * g.dim), lg((size_t) T * g.n_exp), gw((size_t) g.n_exp * g.dim),
            bw((size_t) g.n_exp);
        const bool got = cudaMemcpy(xn.data(), d.xn, xn.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                         cudaMemcpy(lg.data(), d.logit, lg.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                         l.gate != nullptr && l.bias != nullptr &&
                         cudaMemcpy(gw.data(), l.gate, gw.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                         cudaMemcpy(bw.data(), l.bias, bw.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (!got) return std::string(" [no read-back: ") + cudaGetErrorString(cudaGetLastError()) + "]";
        const ws::Stats sx = ws::finite_stats(xn.data(), xn.size()), sl = ws::finite_stats(lg.data(), lg.size());
        r += " [" + stats("router input", sx);
        if (sx.first_bad >= 0) r += ", first in row " + std::to_string(sx.first_bad / g.dim);
        r += "; " + stats("logits", sl);
        // the gate and bias on the GPU against the model's files (F32 as stored: the same bytes, or the VRAM's copy
        // changed)
        const std::string M = P + "layers." + std::to_string(li) + ".block_sparse_moe.";
        for (int w = 0; w < 2; ++w) {
            const std::vector<float>& v = w == 0 ? gw : bw;
            const Tensor* t = pk.get(M + (w == 0 ? "gate.weight" : "e_score_correction_bias"));
            r += std::string("; ") + (w == 0 ? "gate" : "bias") + ": " +
                 std::to_string(ws::finite_stats(v.data(), v.size()).bad()) + " not finite on the GPU";
            if (t != nullptr && t->dtype == "F32" && t->bytes == v.size() * 4)
                r += std::memcmp(pk.data(*t), v.data(), t->bytes) == 0 ? ", the same bytes as the file"
                                                                        : ", NOT the file's bytes";
        }
        r += "]";
        // the model's files: the first NaN / Inf in the embedding and layers 0..li as stored (read once a run - its
        // time is the error's, a few seconds for the experts)
        static std::atomic<bool> scanned{false};
        if (!scanned.exchange(true)) {
            std::fprintf(stderr, "saguaro mm3: layer %zu's router: reading the model's files for NaN/Inf (layers 0-%zu) ...\n",
                         li, li);
            std::string hit;
            int unread = 0;
            for (const auto& [name, t] : pk.t) {
                if (name.rfind(P, 0) != 0) continue;
                bool want = name == P + "embed_tokens.weight";
                for (size_t j = 0; j <= li && !want; ++j)
                    want = name.rfind(P + "layers." + std::to_string(j) + ".", 0) == 0;
                if (!want) continue;
                const ws::Hit h = ws::scan_blocks(t.dtype, pk.data(t), t.bytes);
                if (!h.known) ++unread;
                if (h.found) {
                    hit = name + " (" + t.dtype + ", its " + h.what + " at byte " + std::to_string(h.at) + ", file " +
                          pk.files[(size_t) t.file] + " offset " + std::to_string(t.off + h.at) + ")";
                    break;
                }
            }
            r += hit.empty() ? " [the model's files: no NaN/Inf in layers 0-" + std::to_string(li) + "'s weights" +
                                   (unread ? " (" + std::to_string(unread) + " tensors of types not read)" : "") +
                                   " - it arose on the GPU]"
                             : " [the model's files hold NaN/Inf: " + hit +
                                   " - a damaged download; check the shards' sha256 against the published ones]";
        }
        if (const char* dp = ::mm3::env("MM3_DUMP_ROUTER")) {   // header: layer, T, dim, n_exp (int32); then xn, logits
            if (std::FILE* f = std::fopen(dp, "wb")) {
                const int hdr[4] = {(int) li, T, g.dim, g.n_exp};
                std::fwrite(hdr, 4, 4, f);
                std::fwrite(xn.data(), 4, xn.size(), f);
                std::fwrite(lg.data(), 4, lg.size(), f);
                std::fclose(f);
                r += " [router input and logits written to " + std::string(dp) + "]";
            }
        }
        return r;
    }
    // (mm3_sizes.hpp: the pack's bytes, as models/mm3's declaration counts them)
    bool q8_index(const std::string& name) const { return ::mm3::q8_index(pk, g, name); }
    size_t dense_bytes(int li) const { return ::mm3::dense_bytes(pk, g, li); }
    size_t blob_estimate(int li) const { return ::mm3::blob_estimate(pk, li); }
    // plan_memory: the context (o.max_ctx), KV streaming's ring and the staging slots that fit each GPU and the RAM.
    // Per GPU: its layers' dense weights, the scratch of a chunk, the staging slots, the output head (the last GPU),
    // the DSpark draft and the vision tower (estimates), then per position its layers' K / V rows (the ring's with KV
    // streaming) and index keys - with reserve_gb and 1 GB for the experts' first slots kept free.  The host cache of
    // KV streaming against the RAM this process can still get, less ram_headroom().
    bool plan_memory(int& kv_ring, std::string& err) {
        if (o.host_kv) {   // (the host planned the cards before the load)
            kv_ring = 0;
            return true;
        }
        const double GB = (double) (1u << 30);
        const size_t kvpos = k::kv_bytes(o.kv_k, o.kv_v, (size_t) g.n_kv);   // a layer's K / V of one position
        const size_t idxpos = (size_t) g.ix_dim * 2;                         // ... and its index key
        const double reserve = (o.reserve_gb < 0 ? 1.0 : o.reserve_gb) * GB + 1.0 * GB;
        size_t blob_max = 0;
        for (int li = 0; li < g.n_layers; ++li)
            if (g.moe[(size_t) li]) blob_max = std::max(blob_max, blob_estimate(li));
        // the DSpark draft's room on the head's GPU: what its load will hold (Draft::plan_bytes, its MXFP8 matrices as
        // stored), its taps buffer and 0.1 GB beside (was a flat 3 GB: MiniMax-M3.1-Flash's draft holds 2.5 GB, its taps
        // 0.13 GB at --chunk 1024, 0.5 GB at 4096); a draft geometry the pack does not give: 3 GB
        draft_plan = 0.0;
        if (o.dspark) {
            const size_t db = Draft::plan_bytes(pk, o.chunk);
            const size_t taps = pk.ints("dspark.dspark_target_layer_ids").size() * (size_t) o.chunk * (size_t) g.dim * 4;
            draft_plan = db > 0 ? (double) (db + taps) + 0.1 * GB : 3.0 * GB;
        }
        auto fixed_of = [&](size_t di, int slots) {
            double b = 0;
            for (int li : D[di].layers) b += (double) dense_bytes(li);
            const double T = (double) o.chunk;
            b += T * g.dim * 4 * 9 + T * g.n_head * g.hd * 6 + T * std::max({g.ff_dense, g.ff_shared, g.ff}) * 8 +
                 T * g.k_exp * (double) g.dim * 4 + T * g.k_exp * (double) g.ff * 2;   // (the chunk's scratch)
            b += (double) slots * (double) blob_max + 0.2 * GB;                    // (staging; the window's buffers)
            if (di + 1 == D.size()) {                                               // (the output head, its logits)
                const Tensor* h = pk.get(gguf ? "language_model.lm_head.weight" : "language_model.lm_head.trellis");
                b += (h ? (double) h->bytes : 0.0) + 32.0 * g.vocab * 4;
                b += draft_plan;
            }
            // (the vision tower: no room - it stays in host memory, a picture's room lent by the staging slots)
            if (gguf) b += (double) gg::scratch_bytes();   // (the GGUF kernels' activations, FP16 bands, cuBLAS)
            if (gguf) b += 4.0 * g.ix_heads * g.ix_dim * g.dim;   // (wtmp: a Q8_0 indexer projection in F32)
            else if (x3::blas_wanted()) b += 0.2 * GB;
            return b;
        };
        auto kv_of = [&](size_t di, int ctx, int ring) {   // (--parallel: a cache for each conversation)
            const double n = (double) D[di].layers.size() * (double) std::max(1, o.seqs);
            const char* icv = ::mm3::env("MM3_IC_STREAM");   // (tiered index cache: its VRAM rows + the bounds)
            double icn = icv && std::atoi(icv) >= 4096 ? std::min<double>(ctx, std::atoi(icv)) : (double) ctx;
            const double bounds = icn < ctx ? (double) ctx * 8.0 : 0.0;
            if (el_pos > 0) icn = std::min<double>(ctx, el_pos);   // (elastic: the rest taken from experts as it grows)
            return n * ((double) (ring > 0 ? ring : ctx) * (double) kvpos + icn * (double) idxpos + bounds);
        };
        auto fits = [&](int ctx, int ring, int slots, std::string* worst) {
            bool ok = true;
            for (size_t di = 0; di < D.size(); ++di) {
                const double need = fixed_of(di, slots) + kv_of(di, ctx, ring) + reserve;
                if (need > (double) D[di].free0) {
                    ok = false;
                    if (worst)
                        *worst = "CUDA" + std::to_string(D[di].id) + " needs " + std::to_string(need / GB).substr(0, 5) +
                                 " GB, has " + std::to_string((double) D[di].free0 / GB).substr(0, 5) + " GB free";
                }
            }
            return ok;
        };
        const int want_ctx = o.max_ctx;
        int ctx = o.max_ctx, ring = kv_ring, slots = o.staging;
        std::string why;
        if (!fits(ctx, ring, slots, &why) && ring == 0 && ctx > 32768 && o.seqs <= 1) {
            ring = 32768;   // (KV streaming: the last 32768 positions a layer in VRAM, all of them in host memory)
            info.push_back("KV streaming on: the whole context's K / V do not fit beside the model (" + why + ")");
        }
        while (!fits(ctx, ring, slots, &why) && ctx > 8192) {
            ctx = std::max(8192, ctx / 2 / 4096 * 4096);
            if (ring >= ctx) ring = 0;
        }
        while (!fits(ctx, ring, slots, &why) && slots > 16) slots = std::max(16, slots / 2);
        if (!fits(ctx, ring, slots, &why)) {
            err = "not enough GPU memory for MiniMax-M3.1's dense part at 8K positions (" + why +
                  "): more GPUs, or a smaller --chunk";
            return false;
        }
        // KV streaming's host cache: every position of every layer pinned - or, elastic (the default), one address
        // range whose RAM follows each conversation's use: no context cap from the RAM then, just a NOTE with the
        // full-context figure the steps grow toward
        if (ring > 0) {
            const double per = (double) g.n_layers * (double) (kvpos + (::mm3::env("MM3_IC_STREAM") ? idxpos : 0)) *
                               (double) std::max(1, o.seqs);
            const double avail = (double) os::ram_avail() - ram_headroom();
            if (kvh_host_wanted(ctx)) {
                info.push_back("KV streaming elastic: the host cache pins as a conversation grows (" +
                               std::to_string(kvh_host_step()) + "-position steps, " +
                               std::to_string((int) ((double) ctx * per / GB + 0.5)) + " GB at the full " +
                               std::to_string(ctx) + "); SAGUARO_MM3_KV_HOST_ELASTIC=0 pins it whole at the load");
            } else if (os::ram_avail() > 0 && (double) ctx * per > avail) {
                int c2 = (int) std::max(0.0, std::floor(avail / per / 4096.0) * 4096.0);
                if (c2 < 8192) {
                    err = "KV streaming: " + std::to_string((int) ((double) ctx * per / GB + 0.5)) + " GB of pinned RAM "
                          "for a context of " + std::to_string(ctx) + " positions, " +
                          std::to_string((int) std::max(0.0, avail / GB)) + " GB to spare: a smaller --max-context";
                    return false;
                }
                info.push_back("KV streaming: the RAM holds " + std::to_string(c2) + " positions' K / V, not " +
                               std::to_string(ctx));
                ctx = c2;
                if (ring >= ctx) ring = 0;
            }
        }
        if (ctx != want_ctx)
            info.push_back("context " + std::to_string(ctx) + " positions (asked " + std::to_string(want_ctx) +
                           "): what this PC's GPU memory and RAM hold" +
                           (o.seqs > 1 ? " with " + std::to_string(o.seqs) + " conversations' caches (--parallel)"
                                       : std::string()));
        if (slots != o.staging)
            info.push_back("staging slots " + std::to_string(slots) + " a GPU (asked " + std::to_string(o.staging) +
                           "): GPU memory");
        o.max_ctx = ctx;
        o.staging = slots;
        if (ring > 0) ring = std::max({4096, o.chunk, (ring + g.blk - 1) / g.blk * g.blk});
        kv_ring = ring >= o.max_ctx ? 0 : ring;
        return true;
    }

    bool load(const Options& opt, std::string& err) {
        const double t0 = now();
        o = opt;
        o.seqs = std::max(1, std::min(o.seqs, 8));
        turbo_on.assign((size_t) o.seqs, 0);   // PLAN-turbo-live: every conversation starts exact (set_turbo moves it)
        if (o.seqs > 1) {   // (--parallel: one conversation's machinery left out, each with a NOTE)
            const std::string par = "--parallel " + std::to_string(o.seqs) + ": ";
            if (o.dspark) {
                o.dspark = false;
                info.push_back("NOTE: " + par + "no DSpark draft - the conversations decode together without it");
            }
            static const bool ps = [] {   // (SAGUARO_MM3_PAR_STREAM=1: each conversation its own ring + host rows)
                const char* v = ::mm3::env("MM3_PAR_STREAM");
                return v != nullptr && std::atoi(v) != 0;
            }();
            if (o.kv_resident > 0 && ps) {
                info.push_back("--parallel " + std::to_string(o.seqs) + " with KV streaming: each conversation's ring of "
                               "the last positions in VRAM, all of them in host memory");
            } else if (o.kv_resident > 0) {
                o.kv_resident = 0;
                info.push_back("NOTE: " + par + "no KV streaming - each conversation's K / V in VRAM (a shorter "
                                              "context where they do not fit)");
            }
        }
        if (!pk.load(o.pack, err) || !g.read(pk, err)) return false;
        if (!o.ablate.empty()) {   // (--ablate: the direction read once, a copy on every GPU with the scratch)
            abl_scale = o.ablate_scale;
            std::string what;
            if (!::mm3::ablate::load(o.ablate,o.ablate_layer, g.dim, abl_scale, abl_dir, what, err)) return false;
            info.push_back(what);
            abl_on.assign((size_t) std::max(1, o.seqs), o.ablate_default ? 1 : 0);
        }
        gguf = is_gguf(pk);
        if (o.host_kv) {
            if (o.dspark || o.kv_resident > 0 || ic_rows() < o.max_ctx) {
                err = "the model host's conversations: no DSpark draft, KV streaming or SAGUARO_MM3_IC_STREAM";
                return false;
            }
            info.push_back("conversations in the model host's memory");
        }
        if (gguf) {   // (the prompt GEMMs' backend; hipBLASLt's measured kernels kept beside the pack)
            const char* ls = ::mm3::env("MM3_LT_STORE");
            gg::set_lt_store(ls != nullptr ? ls : (o.pack + "/lt-picks.txt").c_str());
            gg::set_gemm(o.prefill_gemm > 0 ? 1 : 0);
        }
        if (gguf) {
            const Tensor* emb = pk.get(P + "embed_tokens.weight");
            if (emb == nullptr || gg::host_row_bytes(emb->dtype, g.dim) * (size_t) g.vocab != emb->bytes) {
                err = "the GGUF's token embedding: " + (emb ? emb->dtype + " of " + std::to_string(emb->bytes) + " bytes"
                                                            : std::string("missing")) + ", not [vocab][dim] in a type read here";
                return false;
            }
            info.push_back("weights: GGUF " + pk.str("quant_name", "?") + " (dense " + pk.str("gguf.dense", "?") +
                           ", experts " + pk.str("gguf.experts", "?") + ")");
            if (o.dspark && !pk.has("dspark.num_hidden_layers")) {
                // (the DSpark draft is the EXL3 repo's dspark/: tools/mm3/pack_gguf.py indexes it from --companions)
                info.push_back("NOTE: DSpark drafting: this GGUF pack has no draft (tools/mm3/pack_gguf.py --companions) "
                               "- off");
                o.dspark = false;
            }
        }
        int ndev = 0;
        CK(cudaGetDeviceCount(&ndev));
        if (o.gpus.empty())
            for (int i = 0; i < ndev; ++i) o.gpus.push_back(i);
        for (int id : o.gpus) {
            if (id < 0 || id >= ndev) {
                err = "no CUDA" + std::to_string(id);
                return false;
            }
            Dev d;
            d.id = id;
            CK(cudaSetDevice(id));
            CK(cudaStreamCreateWithFlags(&d.s, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&d.hop, cudaEventDisableTiming));
#if !defined(MAYA_USE_HIP)
            if (const char* sv = ::mm3::env("MM3_SIDE"); sv == nullptr || std::atoi(sv) != 0) {
                CK(cudaStreamCreateWithFlags(&d.s2, cudaStreamNonBlocking));
                CK(cudaEventCreateWithFlags(&d.fev, cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&d.jev, cudaEventDisableTiming));
            }
#endif
            CB(cublasCreate(&d.blas));
            CB(cublasSetStream(d.blas, d.s));
            CB(cublasSetMathMode(d.blas, CUBLAS_PEDANTIC_MATH));   // F32 GEMMs in F32 (no TF32)
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            d.free0 = fr;
            D.push_back(std::move(d));
        }
        // (G7) elastic index keys on by default: a conversation starts with 32768 positions' index rows mapped and
        // takes the rest from the coldest resident experts as it grows - context not in use costs no VRAM.
        // SAGUARO_MM3_ELASTIC=<positions> asks for another start, =0 keeps the whole context's index rows carved
        // at the load.  "Where it fits": it needs the virtual-memory API, no tiered index cache, no --tp, and a
        // context longer than the start step (a silent no on those, a NOTE when the switch itself was asked for)
        {
            const char* ev = ::mm3::env("MM3_ELASTIC");
            const bool ask = ev != nullptr && std::atoi(ev) > 0;
            const bool off = o.host_kv || (ev != nullptr && std::atoi(ev) <= 0);
            const int want = ask ? std::atoi(ev) : 32768;
            if (!off) {
                const size_t gr = vmm::granule(D[0].id), rb = (size_t) g.ix_dim * 2;
                const int step = gr > 0 && gr % rb == 0 ? (int) (gr / rb) : 0;
                if (step == 0 || ::mm3::env("MM3_IC_STREAM") || o.tp > 0) {
                    if (ask)
                        info.push_back("NOTE: SAGUARO_MM3_ELASTIC: off (no virtual memory API, SAGUARO_MM3_IC_STREAM or --tp)");
                } else {
                    el_pos = (want + step - 1) / step * step;
                    if (const char* mv = ::mm3::env("MM3_ELASTIC_MIN_FREE_MB")) el_min = (size_t) std::max(0, std::atoi(mv)) << 20;
                    if (el_pos >= o.max_ctx) el_pos = 0;
                    else
                        info.push_back("elastic context: index keys for " + std::to_string(el_pos) + " positions a "
                                       "conversation at the load, more taken from the coldest resident experts as one grows");
                }
            }
        }
        // the layers over the GPUs by what each needs against each GPU's free memory: a layer's dense weights, its routed
        // experts and its caches, the last GPU's room less the output head (and the DSpark draft) - so every GPU keeps
        // about the same share of its memory over (the dense layers hold no experts: by layer count the first GPU kept
        // GBs free while the others' experts went to the CPU lane).  SAGUARO_MM3_SPLIT_OLD=1: by layer count and free memory
        {
            const bool old = ::mm3::env("MM3_SPLIT_OLD") != nullptr;
            std::vector<double> w((size_t) g.n_layers, 1.0), cap(D.size());
            const double ctx = (double) o.max_ctx, ns = (double) std::max(1, o.seqs);
            const double kvr = o.kv_resident > 0 ? std::min(ctx, (double) o.kv_resident) : ctx;
            for (int li = 0; li < g.n_layers && !old; ++li)
                w[(size_t) li] = (double) dense_bytes(li) +
                                 (g.moe[(size_t) li] ? (double) g.n_exp * (double) blob_estimate(li) : 0.0) +
                                 ns * (kvr * (double) k::kv_bytes(o.kv_k, o.kv_v, (size_t) g.n_kv) +
                                       (el_pos > 0 ? std::min<double>(ctx, el_pos) : ctx) * g.ix_dim * 2.0);
            for (size_t i = 0; i < D.size(); ++i) {
                cap[i] = (double) D[i].free0;
                if (!old && i + 1 == D.size()) {
                    const Tensor* h = pk.get(gguf ? "language_model.lm_head.weight" : "language_model.lm_head.trellis");
                    cap[i] -= (h ? (double) h->bytes : 0.0) + 32.0 * g.vocab * 4 + (o.dspark ? 3.0 * (1u << 30) : 0.0);
                }
                cap[i] = std::max(cap[i], 0.05 * (double) D[i].free0);
            }
            size_t di = 0;
            L.assign((size_t) g.n_layers, {});
            const auto& sp = o.layer_split;
            if (!sp.empty() && (sp.size() + 1 != D.size() || !std::is_sorted(sp.begin(), sp.end()) || sp.front() < 1 ||
                                sp.back() >= g.n_layers || std::adjacent_find(sp.begin(), sp.end()) != sp.end())) {
                err = "--layer-split: " + std::to_string(D.size() - 1) + " increasing first layers in 1 .. " +
                      std::to_string(g.n_layers - 1) + " (one for each GPU after the first)";
                return false;
            }
            const std::vector<int> by_need = split_layers(w, cap);
            for (int li = 0; li < g.n_layers; ++li) {
                if (sp.empty()) {
                    di = (size_t) by_need[(size_t) li];
                } else {
                    while (di < sp.size() && li >= sp[di]) ++di;
                }
                L[(size_t) li].dev = (int) di;
                D[di].layers.push_back(li);
            }
        }
        inv_freq.resize((size_t) g.n_rot / 2);
        k::rope_inv_freq(g.theta, g.n_rot, inv_freq.data());
        inv_dev.resize(D.size());
        if (const char* sv = ::mm3::env("MM3_ATTN_SPLIT")) attn_splits = std::max(1, std::atoi(sv));
        attn_splits = std::min(attn_splits, g.topk);
        const int T = o.chunk;
        // KV streaming (--kv-resident): the VRAM caches a ring of the last kv_ring positions (whole blocks, 4096 and a
        // prompt chunk at least), the rest of the context read from host memory; 0: all in VRAM
        int kv_ring = 0;
        if (o.kv_resident > 0) {
            kv_ring = std::max({4096, o.chunk, (o.kv_resident + g.blk - 1) / g.blk * g.blk});
            if (kv_ring >= o.max_ctx) kv_ring = 0;
        }
        // the context this PC holds: each GPU's dense weights, scratch, staging slots and caches against its free memory,
        // the KV streaming host cache against the RAM - too little turns KV streaming on, then gives a shorter context,
        // then fewer staging slots, each with a NOTE; an error only when even 8K positions do not fit
        if (!plan_memory(kv_ring, err)) return false;
        const size_t nblk = (size_t) (o.max_ctx + g.blk - 1) / g.blk;
        // the dense part, caches and scratch, GPU by GPU
        for (size_t di = 0; di < D.size(); ++di) {
            Dev& d = D[di];
            CK(cudaSetDevice(d.id));
            const size_t n0 = owned.size(), up0 = g_up;
            const int dv = d.id;
            auto A = [&](auto*& p, size_t n) { return dalloc(dv, p, n, err); };
            const int ffmax = std::max({g.ff_dense, g.ff_shared, g.ff});
            const int rows = T * g.k_exp;
            d.nblk = nblk;
            if (o.host_kv && o.host_gather > 0) {
                const size_t rb[4] = {128, 128, 4, 4}, n = (size_t) o.host_gather * g.blk * g.n_kv;
                for (int a = 0; a < 4; ++a)
                    if (!A(d.hgr[a], n * rb[a])) return false;
                if (!A(d.kg_map, nblk) || !A(d.kg_cnt, 1)) return false;
                d.kg_slots = o.host_gather;
            }
            if (!A(d.h, (size_t) T * g.dim) || !A(d.xn, (size_t) T * g.dim) || !A(d.q, (size_t) T * g.n_head * g.hd) ||
                !A(d.k, (size_t) T * g.n_kv * g.hd) || !A(d.v, (size_t) T * g.n_kv * g.hd) ||
                !A(d.iq, (size_t) T * g.ix_heads * g.ix_dim) || !A(d.ik, (size_t) T * g.ix_dim) ||
                !A(d.bs, (size_t) g.ix_heads * T * nblk) || !A(d.att, (size_t) T * g.n_head * g.hd) ||
                !A(d.ao, (size_t) T * g.dim) || !A(d.g, (size_t) T * ffmax) || !A(d.u, (size_t) T * ffmax) ||
                !A(d.logit, (size_t) T * g.n_exp) || !A(d.w, (size_t) T * g.k_exp) ||
                !A(d.y, (size_t) rows * g.dim) || !A(d.sh, (size_t) T * g.dim) || !A(d.out, (size_t) T * g.dim) ||
                !A(d.xn16, (size_t) T * g.dim) || !A(d.att16, (size_t) T * g.n_head * g.hd) ||
                !A(d.h16, (size_t) std::max((size_t) rows * g.ff, (size_t) T * ffmax)) || !A(d.pos, (size_t) T) ||
                !A(d.kept, (size_t) g.ix_heads * T * g.topk) || !A(d.top, (size_t) T * g.k_exp) ||
                !A(d.rowidx, (size_t) rows) || !A(d.invrow, (size_t) rows) || !A(d.bounds, (size_t) g.n_exp + 1) ||
                !A(inv_dev[di], inv_freq.size()))
                return false;
            CK(cudaMemcpy(inv_dev[di], inv_freq.data(), inv_freq.size() * 4, cudaMemcpyHostToDevice));
            if (!abl_dir.empty()) {
                if (!A(d.abl_r, abl_dir.size())) return false;
                CK(cudaMemcpy(d.abl_r, abl_dir.data(), abl_dir.size() * 4, cudaMemcpyHostToDevice));
            }
            // before sm_80 (V100, T4, RTX 20): the prompt path's busy matrices as cuBLAS FP16 GEMMs over their decoded
            // weights - a handle and 160 MB of scratch for this GPU's stream (none: the tensor-core tiles take them)
            if (gguf) {   // (a GGUF's kernels: their activations' rows, FP16 weight bands and cuBLAS, before the weights)
                if (!gg::prepare(d.s)) {
                    err = "CUDA" + std::to_string(dv) + ": the GGUF kernels' scratch did not fit";
                    return false;
                }
                acct[dv][kAAct] += gg::scratch_bytes();
            } else if (x3::blas_wanted()) {
                if (x3::blas_enable(d.s, 160)) acct[dv][kAAct] += x3::blas_bytes(d.s);
                else info.push_back("CUDA" + std::to_string(dv) + ": no VRAM for the prompt path's FP16 GEMMs (tiles instead)");
            }
            for (int li : d.layers) {
                Layer& l = L[(size_t) li];
                const std::string N = P + "layers." + std::to_string(li) + ".";
                const std::string AT = N + "self_attn.";
                size_t n = 0;
                std::vector<void*> ow;
                l.moe = g.moe[(size_t) li] != 0;
                l.in1 = upload_f32(pk, N + "input_layernorm.weight", norm_add(), ow, n, err);
                l.post1 = upload_f32(pk, N + "post_attention_layernorm.weight", norm_add(), ow, n, err);
                l.qn1 = upload_f32(pk, AT + "q_norm.weight", norm_add(), ow, n, err);
                l.kn1 = upload_f32(pk, AT + "k_norm.weight", norm_add(), ow, n, err);
                l.iqn1 = upload_f32(pk, AT + "index_q_norm.weight", norm_add(), ow, n, err);
                l.ikn1 = upload_f32(pk, AT + "index_k_norm.weight", norm_add(), ow, n, err);
                if (q8_index(AT + "index_q_proj.weight") && q8_index(AT + "index_k_proj.weight")) {
                    l.wiq8 = upload_raw(pk, AT + "index_q_proj.weight", ow, err);
                    l.wik8 = upload_raw(pk, AT + "index_k_proj.weight", ow, err);
                    if (!err.empty()) return false;
                    if (d.wtmp == nullptr && !A(d.wtmp, (size_t) std::max(g.ix_heads, 1) * g.ix_dim * g.dim)) return false;
                } else {
                    l.wiq = upload_f32(pk, AT + "index_q_proj.weight", 0.0f, ow, n, err);
                    l.wik = upload_f32(pk, AT + "index_k_proj.weight", 0.0f, ow, n, err);
                }
                if (!err.empty()) return false;
                l.q = upload_mat(pk, AT + "q_proj", ow, err);
                l.k = upload_mat(pk, AT + "k_proj", ow, err);
                l.v = upload_mat(pk, AT + "v_proj", ow, err);
                l.o = upload_mat(pk, AT + "o_proj", ow, err);
                if (!err.empty()) return false;
                if (l.moe) {
                    const std::string M = N + "block_sparse_moe.";
                    l.gate = upload_f32(pk, M + "gate.weight", 0.0f, ow, n, err);
                    l.bias = upload_f32(pk, M + "e_score_correction_bias", 0.0f, ow, n, err);
                    if (!err.empty()) return false;
                    l.sg = upload_mat(pk, M + "shared_experts.gate_proj", ow, err);
                    l.su = upload_mat(pk, M + "shared_experts.up_proj", ow, err);
                    l.sd = upload_mat(pk, M + "shared_experts.down_proj", ow, err);
                    if (!err.empty() || !expert_layout(l, li, err)) return false;
                    d.slot_bytes = std::max(d.slot_bytes, l.blob);
                    ++st.experts;
                } else {
                    l.mg = upload_mat(pk, N + "mlp.gate_proj", ow, err);
                    l.mu = upload_mat(pk, N + "mlp.up_proj", ow, err);
                    l.md = upload_mat(pk, N + "mlp.down_proj", ow, err);
                    if (!err.empty()) return false;
                }
                for (void* x : ow) {
                    owned.push_back(x);
                    owned_dev.push_back(dv);
                }
                acat = kAKV;
                const size_t kvrows = (size_t) (kv_ring > 0 ? kv_ring : o.max_ctx) * g.n_kv;
                l.sk.resize((size_t) std::max(1, o.seqs));   // (--parallel: a cache each; the first one bound)
                for (Layer::SeqKv& c : l.sk) {
                    if (o.host_kv) {   // (set_host_kv gives the pointers)
                        c.kvq.kf = o.kv_k;
                        c.kvq.vf = o.kv_v;
                        c.kvq.rot = o.kv_rot ? 3 : 0;
                        continue;
                    }
                    uint8_t* kvb = nullptr;
                    if (!A(kvb, k::kv_bytes(o.kv_k, o.kv_v, kvrows))) return false;
                    k::kv_carve(kvb, kvrows, o.kv_k, o.kv_v, o.kv_rot ? 3 : 0, c.kc, c.vc, c.kvq);
                    if (el_pos > 0) {
                        const size_t rb = (size_t) g.ix_dim * 2;
                        if (!c.icv.open(dv, (size_t) o.max_ctx * rb, err) || !c.icv.grow((size_t) el_pos * rb, err))
                            return false;
                        c.ic = (uint16_t*) c.icv.ptr();
                        acct[dv][kAKV] += c.icv.mapped;
                    } else if (!A(c.ic, (size_t) ic_rows() * g.ix_dim)) {
                        return false;
                    }
                    c.icr = k::IcRef(c.ic);
                    if (ic_rows() < o.max_ctx) {   // (tiered: the rest in host memory - below; the blocks' bounds here)
                        const size_t nb = (size_t) (o.max_ctx + 127) / 128 * 128;
                        if (!A(c.icr.bmn, nb) || !A(c.icr.bmx, nb) || !A(c.icr.bc, nb) || !A(c.icr.br, nb / 128))
                            return false;
                        c.icr.rv = ic_rows();
                    }
                }
                l.kc = l.sk[0].kc;
                l.vc = l.sk[0].vc;
                l.ic = l.sk[0].ic;
                l.icr = l.sk[0].icr;
                l.kvq = l.sk[0].kvq;
                if (kv_ring > 0) {
                    for (Layer::SeqKv& c : l.sk) {
                        c.kvh.ring = kv_ring;
                        if (!A(c.kvh.tag, (size_t) kv_ring)) return false;
                        CK(cudaMemset(c.kvh.tag, 0xff, (size_t) kv_ring * 4));
                    }
                    l.kvh = l.sk[0].kvh;
                }
                acat = kAAct;
            }
            if (di + 1 == D.size()) {
                head_dev = (int) di;
                if (!A(d.lg, (size_t) kHeadRows * g.vocab)) return false;
                CK(cudaMallocHost(&d.lg_h, (size_t) kHeadRows * g.vocab * sizeof(float)));
                std::vector<void*> ow;
                size_t n = 0;
                norm1 = upload_f32(pk, P + "norm.weight", norm_add(), ow, n, err);
                if (!err.empty()) return false;
                head = upload_mat(pk, "language_model.lm_head", ow, err);
                if (!err.empty()) return false;
                for (void* x : ow) {
                    owned.push_back(x);
                    owned_dev.push_back(dv);
                }
            }
            own_since(n0, dv);
            acct[dv][kAW] += g_up - up0;
            if (d.slot_bytes > 0) {
                d.n_slots = o.staging;
                acat = kAPool;
                const bool sok = A(d.stg, (size_t) d.n_slots * d.slot_bytes);
                acat = kAAct;
                if (!sok) return false;
                d.slot_owner.assign((size_t) d.n_slots, -1);
                d.slot_used.assign((size_t) d.n_slots, -1);
                d.slot_pend.assign((size_t) d.n_slots, -1);
                d.slot_iss.assign((size_t) d.n_slots, 0);
                CK(cudaStreamCreateWithFlags(&d.cs, cudaStreamNonBlocking));
                d.slot_ev.resize((size_t) d.n_slots);
                for (auto& e : d.slot_ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                CK(cudaMallocHost(&d.pin, d.slot_bytes));
            }
            CK(cudaMallocHost(&d.plan_h, 16 * sizeof(unsigned long long)));
            CK(cudaMallocHost(&d.pos_h, (size_t) T * sizeof(int)));
            CK(cudaMallocHost(&d.top_h, (size_t) T * g.k_exp * sizeof(int)));
            if (L[(size_t) 0].dev == (int) di) CK(cudaMallocHost(&d.emb_h, (size_t) T * g.dim * sizeof(float)));
            if (!A(d.plan_d, 16)) return false;
            CK(cudaMallocHost(&d.turbo_h, 16));   // (PLAN-turbo-live: all zero at load: every conversation exact)
            std::memset(d.turbo_h, 0, 16);
            if (!A(d.turbo_d, 16)) return false;
            CK(cudaMemcpyAsync(d.turbo_d, d.turbo_h, 16, cudaMemcpyHostToDevice, d.s));
            CK(cudaMallocHost(&d.xh_h, (size_t) (2 * g.dim + 4) * sizeof(float)));
            if (!A(d.cpu_d, (size_t) g.dim + 4)) return false;
            CK(cudaMallocHost(&d.win_rb, win_rb_bytes()));
            CK(cudaMallocHost(&d.win_plan_h, win_plan_bytes()));
            if (!A(d.win_plan_d, win_plan_bytes())) return false;
            CK(cudaHostAlloc(&d.win_cpu, ((size_t) kWin * g.dim + kWin + 4) * 4, cudaHostAllocMapped | cudaHostAllocPortable));
            if (!A(d.win_h, (size_t) kWin * 8 * g.ff) || !A(d.win_part, (size_t) kWin * 8 * g.dim)) return false;
            if (attn_splits > 1 && !A(d.attp, k::attn_part_floats(kWin, g.n_kv, attn_splits))) return false;
        }
        // KV streaming: every layer's whole cache in host memory (one mapped allocation, carved), written as the
        // VRAM ring is and read where the ring no longer holds a key.  Elastic (the default, SAGUARO_MM3_KV_HOST_
        // ELASTIC): the allocation is an address range for the whole context whose pages are pinned, per
        // conversation, as its forwards reach them - a 1M context costs its first step, not its GB, at the load
        if (kv_ring > 0) {
            const size_t rows = (size_t) o.max_ctx * g.n_kv;
            const size_t nb = k::kv_bytes(o.kv_k, o.kv_v, rows);
            size_t total = 0;
            for (const Layer& l : L) total += l.kvh.ring > 0 ? nb * l.sk.size() : 0;
            CK(cudaSetDevice(D[0].id));
#if defined(__linux__)
            if (kvh_host_wanted(o.max_ctx)) {
                // every carve offset is rows * (some row bytes) and every step a whole multiple of 4096
                // positions, so all of them land on page borders whenever max_ctx does - what the switch checked
                // (kvh_host_wanted already proved the registered address on every card of this model)
                const int seqs_n = (int) (L.empty() ? 1 : L[0].sk.size());
                const size_t span = (total + 4095) / 4096 * 4096;
                void* m = ::mmap(nullptr, span, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                if (m != MAP_FAILED) {
                    kv_host = (uint8_t*) m;
                    kv_host_span = span;
                    kvh_elastic = true;
                    kvh_step = kvh_host_step();
                    kvh_backed.assign((size_t) seqs_n, 0);
                    kvh_runs.assign((size_t) seqs_n, {});   // (the registrations, per conversation)
                } else
                    info.push_back("NOTE: SAGUARO_MM3_KV_HOST_ELASTIC: the " + std::to_string(total >> 20) +
                                   " MB address range is not there: the host K / V is pinned whole at the load");
            }
#endif
            if (!kvh_elastic &&
                cudaHostAlloc((void**) &kv_host, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                kv_host = nullptr;
                err = "KV streaming: " + std::to_string(total >> 20) + " MB of pinned host memory not allocated";
                return false;
            }
            size_t off = 0;
            for (Layer& l : L) {
                if (l.kvh.ring <= 0) continue;
                for (Layer::SeqKv& c : l.sk) {
                    k::kv_carve(kv_host + off, rows, o.kv_k, o.kv_v, o.kv_rot ? 3 : 0, c.kvh.kc, c.kvh.vc, c.kvh.q);
                    if (kvh_elastic) {   // (the same arrays, as grow / trim / teardown register and release their steps)
                        const size_t cbK = k::kv_code_bytes(o.kv_k), sbK = k::kv_scale_bytes(o.kv_k);
                        const size_t cbV = k::kv_code_bytes(o.kv_v), sbV = k::kv_scale_bytes(o.kv_v);
                        KvSlab sl;
                        sl.seq = (int) (&c - l.sk.data());
                        const int f[2] = {o.kv_k, o.kv_v};
                        uint8_t* b = kv_host + off;
                        for (int r = 0; r < 2; ++r) {
                            if (f[r] == k::kKvBf16) {
                                sl.a[r * 2] = b;
                                sl.bpp[r * 2] = (size_t) k::kv_code_bytes(f[r]) * (size_t) g.n_kv;
                            } else {
                                sl.a[r * 2] = b;
                                sl.bpp[r * 2] = (size_t) k::kv_code_bytes(f[r]) * (size_t) g.n_kv;
                                sl.a[r * 2 + 1] = b + rows * k::kv_code_bytes(f[r]);
                                sl.bpp[r * 2 + 1] = (size_t) k::kv_scale_bytes(f[r]) * (size_t) g.n_kv;
                            }
                            b += rows * k::kv_row_bytes(f[r]);
                        }
                        kv_slabs.push_back(sl);
                    }
                    off += nb;
                    acct_kvh[D[(size_t) l.dev].id] += nb;
                }
                l.kvh = l.sk[(size_t) std::max(0, bound)].kvh;
            }
            st.kv_ring = kv_ring;
            if (el_pos > 0 && kv_gather_mode() > 0 && o.kv_k == k::kKvI8 && o.kv_v == k::kKvI8)
                for (Dev& d : D) {
                    CK(cudaSetDevice(d.id));
                    const size_t rows = (size_t) d.nblk * g.blk * g.n_kv;
                    const size_t by[4] = {rows * 128, rows * 128, rows * 4, rows * 4};
                    for (int a = 0; a < 4; ++a)
                        if (!d.kgr[a].open(d.id, by[a], err)) return false;
                    if (!dalloc(d.id, d.kg_map, d.nblk, err) || !dalloc(d.id, d.kg_cnt, 1, err)) return false;
                }
            st.kv_host_gb = (double) total / (1u << 30);
            st.kv_host_bytes = (long long) total;   // (the INFO's kv_ram_bytes: pinned now, this load - elastic: the
                                                    //  reserved range, what the steps grow toward: the budget either way)
        }
        if (ic_rows() < o.max_ctx) {   // the index cache's host tier: every position (rows below rv unused), pinned, mapped
            const size_t per = (size_t) o.max_ctx * g.ix_dim * 2;
            size_t total = 0;
            for (const Layer& l : L) total += per * l.sk.size();
            CK(cudaSetDevice(D[0].id));
            if (cudaHostAlloc((void**) &ic_host, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                ic_host = nullptr;
                err = "index cache tier: " + std::to_string(total >> 20) + " MB of pinned host memory not allocated";
                return false;
            }
            size_t off = 0;
            for (Layer& l : L) {
                for (Layer::SeqKv& c : l.sk) {
                    c.icr.h = (uint16_t*) (ic_host + off);
                    off += per;
                }
                l.icr = l.sk[(size_t) std::max(0, bound)].icr;
            }
            info.push_back("index cache: " + std::to_string(ic_rows()) + " positions a layer in VRAM, all " +
                           std::to_string(o.max_ctx) + " in host memory (" + std::to_string(total >> 30) +
                           " GB pinned; a token reads only the blocks whose bound reaches its top " +
                           std::to_string(g.topk) + ")");
        }
        // the DSpark draft on the head's GPU, before the experts take the memory
        tap_of.assign((size_t) g.n_layers, -1);
        if (o.dspark) {
            Dev& hd = D[(size_t) head_dev];
            CK(cudaSetDevice(hd.id));
            draftm = std::make_unique<Draft>();
            const Tensor* et = pk.get(P + "embed_tokens.weight");
            if (gguf)   // (the GGUF's table in its block type: a row dequantized as ggml does, then BF16 - the draft's dtype)
                draftm->set_emb_rows([this, et](int id, uint16_t* dst) {
                    std::vector<float> r((size_t) g.dim);
                    gg::host_row(et->dtype, pk.data(*et), g.dim, id, r.data());
                    for (int i = 0; i < g.dim; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &r[(size_t) i], 4);
                        dst[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);   // (round to nearest even)
                    }
                });
            if (!draftm->load(pk, hd.id, hd.s, hd.blas, &head, (const uint16_t*) pk.data(*et), o.chunk, err))
                return false;
            const auto& tl = draftm->geo().taps;
            for (size_t j = 0; j < tl.size(); ++j) {
                if (tl[j] < 0 || tl[j] >= g.n_layers) {
                    err = "dspark: a tap at layer " + std::to_string(tl[j]);
                    return false;
                }
                tap_of[(size_t) tl[j]] = (int) j;
            }
            acat = kADraft;
            const bool tok = dalloc(hd.id, taps, tl.size() * (size_t) o.chunk * g.dim, err);
            acat = kAAct;
            if (!tok) return false;
            info.push_back("DSpark draft: " + std::to_string(draftm->bytes() >> 20) + " MB on CUDA" +
                           std::to_string(hd.id) + ", block " + std::to_string(draftm->geo().block) + ", taps " +
                           std::to_string(tl.size()));
            const double held = (double) draftm->bytes() + (double) (tl.size() * (size_t) o.chunk * g.dim * 4);
            if (held > draft_plan)   // (Draft::plan_bytes no longer what load() holds: the placement left too little)
                info.push_back("DSpark draft: " + std::to_string((long long) held >> 20) + " MB with its taps, over the " +
                               std::to_string((long long) draft_plan >> 20) + " MB the placement planned");
        }
        // the vision tower, also before the experts take the memory (on by default: a pack without one runs text only)
        if (o.vision && o.vision_auto && !Vision::in_pack(pk)) {
            o.vision = false;
            info.push_back("vision: the pack has no vision tower - text only");
        }
        if (o.vision) {
            if (!Vision::in_pack(pk)) {
                err = "--vision: the pack has no vision tower (pack it again with tools/mm3/pack.py)";
                return false;
            }
            if (o.vision_gpu < 0 || o.vision_gpu >= (int) D.size()) {
                err = "--vision-gpu " + std::to_string(o.vision_gpu) + ": not one of the " + std::to_string(D.size()) +
                      " GPUs";
                return false;
            }
            vis = std::make_unique<Vision>();
            if (!vis->load(pk, D[(size_t) o.vision_gpu].id, err)) {
                if (o.vision_must) return false;
                info.push_back("NOTE: vision off: the tower did not load on CUDA" +
                               std::to_string(D[(size_t) o.vision_gpu].id) + " (" + err + ") - text only");
                std::fprintf(stderr, "saguaro mm3: %s\n", info.back().c_str());
                err.clear();
                cudaGetLastError();
                vis.reset();
                o.vision = false;
            }
            if (vis) {
                const size_t vi = (size_t) o.vision_gpu;
                vis->set_lender([this, vi](size_t need) { return lend_slots(D[vi], need); },
                                [this, vi]() { drop_slots(D[vi]); });
                info.push_back("vision tower: on demand - its " + std::to_string(vis->host_bytes() >> 20) +
                               " MB in host memory (the pack's mapping), a picture at a time on CUDA" +
                               std::to_string(vis->device()) + " (up to " + std::to_string(vis->room_bytes() >> 20) +
                               " MB, given back after it), up to " + std::to_string(vis->geo().max_pixels) +
                               " pixels a picture");
                info.push_back("NOTE: pictures: the vision tower is not kept in VRAM - each picture copies it in, the "
                               "first one slower (its weights read from the SSD)");
            }
        }
        // the profile: routings [layer][expert] (a wrong size is ignored)
        prof.assign((size_t) g.n_layers * g.n_exp, 0);
        bool have_prof = false;
        if (!o.profile.empty()) {
            if (std::FILE* f = std::fopen(o.profile.c_str(), "rb")) {
                std::fseek(f, 0, SEEK_END);
                const long n = std::ftell(f);
                std::fseek(f, 0, SEEK_SET);
                if (n == (long) (prof.size() * 4) && std::fread(prof.data(), 4, prof.size(), f) == prof.size())
                    have_prof = true;
                std::fclose(f);
            }
            info.push_back(have_prof ? "expert profile " + o.profile
                                     : "expert profile " + o.profile + ": not read (missing or another geometry)");
            if (!have_prof) std::fill(prof.begin(), prof.end(), 0u);
        }
        // the routed experts kept in VRAM while the GPU keeps reserve_gb free: by the profile, the most routed of the
        // GPU's layers first; without one round robin over its layers (expert 0 of every layer, then 1, ...)
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            size_t reserve = (size_t) ((o.reserve_gb < 0 ? 1.0 : o.reserve_gb) * (1u << 30));
            std::vector<int> moe_layers;
            for (int li : d.layers)
                if (L[(size_t) li].moe) moe_layers.push_back(li);
            // every expert of this GPU's layers in VRAM when its staging slots give way to them: then the slots are
            // only a prompt's and a picture's fallback (nothing is staged: every MoE layer host-free) - a few kept
            // (kMinSlots), the rest of their memory to the experts; and (the reserve not asked for) the GPU keeps
            // half a GB free instead of one - what the load has not taken by now is small (the BLAS's workspace, the
            // graphs) - or a picture's room more on the vision tower's GPU.  SAGUARO_MM3_SLOTS_FIT=0: as before
            if (d.n_slots > kMinSlots && o.resident_cap < 0 && !o.host_kv) {
                const char* sv = ::mm3::env("MM3_SLOTS_FIT");
                size_t all = 0;
                for (int li : moe_layers) all += (size_t) g.n_exp * L[(size_t) li].blob;
                const size_t gain = (size_t) (d.n_slots - kMinSlots) * d.slot_bytes;
                size_t rfit = reserve;
                if (o.reserve_gb < 0) {
                    rfit = (size_t) 1 << 29;
                    if (vis && vis->device() == d.id) rfit += vis->room_bytes();
                    rfit = std::min(rfit, reserve);
                }
                if ((sv == nullptr || std::atoi(sv) != 0) && fr > rfit && all > fr - reserve &&
                    all <= fr - rfit + gain && resize_slots(d, kMinSlots, err)) {
                    CK(cudaMemGetInfo(&fr, &tot));
                    reserve = rfit;
                    info.push_back("CUDA" + std::to_string(d.id) + ": " + std::to_string(kMinSlots) + " staging slots " +
                                   "(asked " + std::to_string(o.staging) + "), " + std::to_string(reserve >> 20) +
                                   " MB kept free: every expert of its layers fits in VRAM");
                }
                if (!err.empty()) return false;
            }
            // (#1026) ... beside it what this PC's start and requests allocated after the residency before (the default
            // reserve keeps v1.1.73's residency unless the measured figure uses it up)
            if (!o.host_kv) {
                const size_t di = (size_t) (&d - D.data());
                if (late.gpus.size() != D.size()) late.init("mm3", o.pack, "SAGUARO_MM3_LATE_FILE", "SAGUARO_MM3_LATE_MB", D.size());
                cudaDeviceProp pr{};
                if (cudaGetDeviceProperties(&pr, d.id) != cudaSuccess) (void) cudaGetLastError();
                char kb[256];
                std::snprintf(kb, sizeof kb, "|gpu %d %s %x:%x %zu MiB|ctx %d seqs %d staging %d cap %d dspark %d vision %d",
                              d.id, pr.name, (unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID, tot >> 20, o.max_ctx,
                              o.seqs, d.n_slots, o.resident_cap, (int) o.dspark, vis != nullptr ? 1 : 0);
                reserve += late.read(di, "mm3 late|" + tkey + "|pack " + o.pack + kb, reserve,
                                     maya::vramlate::asked(o.reserve_gb >= 0, reserve), d.id);
                late.set_reserve(di, reserve - late.gpus[di].g.late);
                late.set_room(di, fr > reserve ? fr - reserve : 0);   // (the experts' room: all of it can give way)
            }
            size_t budget = fr > reserve ? fr - reserve : 0;
            const size_t hdi = (size_t) (&d - D.data());
            const bool counted = o.host_kv && hdi < o.host_slots.size() && o.host_slots[hdi] >= 0;
            const bool ranged = el_pos > 0 || (counted && vmm::granule(d.id) > 0);   // (regions that can shrink)
            if (o.host_kv) {   // (the host's count, each slot the largest expert's bytes; else all of them)
                size_t all = 0, big = 0;
                for (int li : moe_layers) {
                    all += (size_t) g.n_exp * L[(size_t) li].blob;
                    big = std::max(big, L[(size_t) li].blob);
                }
                budget = counted ? std::min(all, (size_t) o.host_slots[hdi] * big) : all;
            }
            if (el_pos > 0) budget -= std::min(budget, moe_layers.size() * vmm::granule(d.id));   // (each range's last granule)
            std::vector<int> nres(moe_layers.size(), 0);
            const int cap = o.resident_cap < 0 ? g.n_exp : std::min(o.resident_cap, g.n_exp);
            std::vector<std::vector<int>> chosen(moe_layers.size());
            if (have_prof) {
                struct C {
                    uint32_t n;
                    int i, e;
                };
                std::vector<C> c;
                for (size_t i = 0; i < moe_layers.size(); ++i)
                    for (int e = 0; e < g.n_exp; ++e)
                        c.push_back({prof[(size_t) moe_layers[i] * g.n_exp + e], (int) i, e});
                std::stable_sort(c.begin(), c.end(), [](const C& a, const C& b) { return a.n > b.n; });
                for (const C& x : c) {
                    const Layer& l = L[(size_t) moe_layers[(size_t) x.i]];
                    if (nres[(size_t) x.i] < cap && budget >= l.blob) {
                        budget -= l.blob;
                        ++nres[(size_t) x.i];
                        chosen[(size_t) x.i].push_back(x.e);
                    }
                }
                for (auto& v : chosen) std::sort(v.begin(), v.end());
            }
            for (bool grew = !have_prof; grew;) {
                grew = false;
                for (size_t i = 0; i < moe_layers.size(); ++i) {
                    const Layer& l = L[(size_t) moe_layers[i]];
                    if (nres[i] < cap && budget >= l.blob) {
                        budget -= l.blob;
                        ++nres[i];
                        grew = true;
                    }
                }
            }
            for (size_t i = 0; i < moe_layers.size(); ++i) {
                Layer& l = L[(size_t) moe_layers[i]];
                l.res_slot.assign((size_t) g.n_exp, -1);
                l.res_ids.clear();
                if (nres[i] > 0 && ranged) {   // (elastic: a range, its tail given away and mapped back)
                    if (!l.resv.open(d.id, (size_t) nres[i] * l.blob, err) || !l.resv.grow((size_t) nres[i] * l.blob, err))
                        return false;
                    l.res_base = l.resv.ptr();
                    l.res_cap = nres[i];
                } else if (nres[i] > 0 && !dalloc(d.id, l.res_base, (size_t) nres[i] * l.blob, err)) {
                    return false;
                }
                for (int sl = 0; sl < nres[i]; ++sl) {
                    const int e = have_prof ? chosen[i][(size_t) sl] : sl;
                    l.res_slot[(size_t) e] = sl;
                    l.res_ids.push_back(e);
                }
                st.resident += nres[i];
                st.vram_gb += (double) ((size_t) nres[i] * l.blob) / (1u << 30);
            }
        }
        st.experts = 0;
        for (const Layer& l : L)
            if (l.moe) {
                st.experts += g.n_exp;
                st.all_gb += (double) ((size_t) g.n_exp * l.blob) / (1u << 30);
            }
        // the resident blobs from the files, one thread a GPU
        {
            std::vector<std::thread> th;
            std::atomic<int> bad{0};
            std::mutex em;
            for (Dev& d : D) {
                th.emplace_back([&, dp = &d] {
                    cudaSetDevice(dp->id);
                    uint8_t* pin[2] = {nullptr, nullptr};
                    cudaEvent_t ev[2];
                    size_t mx = 0;
                    for (int li : dp->layers) mx = std::max(mx, L[(size_t) li].blob);
                    if (mx == 0) return;
                    bool pinned = true;   // (two pinned buffers in turn; the OS refusing them: one pageable, copied in turn)
                    for (int b = 0; b < 2; ++b) {
                        if (cudaMallocHost(&pin[b], mx) != cudaSuccess) {
                            cudaGetLastError();
                            pin[b] = nullptr;
                            pinned = false;
                        }
                        cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming);
                        cudaEventRecord(ev[b], dp->s);
                    }
                    std::vector<uint8_t> pageable;
                    if (!pinned) pageable.resize(mx);
                    int n = 0;
                    bool failed = false;
                    for (int li : dp->layers) {
                        const Layer& l = L[(size_t) li];
                        for (size_t s = 0; s < l.res_ids.size() && !failed; ++s, ++n) {
                            if (!pinned) {
                                assemble(l, l.res_ids[s], pageable.data());
                                failed = cudaMemcpy(l.res_base + s * l.blob, pageable.data(), l.blob,
                                                    cudaMemcpyHostToDevice) != cudaSuccess;
                                drop_src(l, l.res_ids[s]);
                                continue;
                            }
                            const int b = n & 1;
                            cudaEventSynchronize(ev[b]);
                            assemble(l, l.res_ids[s], pin[b]);
                            drop_src(l, l.res_ids[s]);
                            cudaMemcpyAsync(l.res_base + s * l.blob, pin[b], l.blob, cudaMemcpyHostToDevice, dp->s);
                            cudaEventRecord(ev[b], dp->s);
                        }
                    }
                    if (failed || cudaStreamSynchronize(dp->s) != cudaSuccess) {
                        std::lock_guard<std::mutex> lk(em);
                        ++bad;
                    }
                    for (int b = 0; b < 2; ++b) {
                        if (pin[b]) cudaFreeHost(pin[b]);
                        cudaEventDestroy(ev[b]);
                    }
                });
            }
            for (auto& t : th) t.join();
            if (bad) {
                err = "copying the resident experts failed";
                return false;
            }
        }
        // the pinned pool: the experts not in VRAM assembled once (a staging copy is then one DMA, the CPU lane reads them
        // from it) - as many as the RAM this process can still get holds beside ram_headroom(), the most routed first
        // (the expert profile); the rest are read from the model's mapped files.  A pool the OS will not pin whole is
        // tried at three quarters of the size, down to an eighth
        if (o.pin_pool) {
            struct Cand {
                uint32_t n;
                int li, e;
            };
            std::vector<Cand> cand;
            size_t total = 0;
            for (size_t li = 0; li < L.size(); ++li) {
                const Layer& l = L[li];
                if (!l.moe) continue;
                for (int e = 0; e < g.n_exp; ++e)
                    if (l.res_slot[(size_t) e] < 0) {
                        cand.push_back({prof[li * g.n_exp + e], (int) li, e});
                        total += l.blob;
                    }
            }
            std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.n > b.n; });
            const double avail = (double) os::ram_avail();   // (the page cache counts: the mapped files can be read again)
            double budget = avail > 0 ? avail - ram_headroom() : (double) total;
            // (SAGUARO_MM3_RAM_GB: the setup's "How much RAM can Saguaro use?" - the pool at most this many GB)
            if (o.host_pool_gb >= 0) budget = std::min(budget, o.host_pool_gb * (double) (1u << 30));
            if (const char* c = ::mm3::env("MM3_RAM_GB"); c != nullptr && std::atof(c) > 0)
                budget = std::min(budget, std::atof(c) * 1e9);
            size_t want = 0, nw = 0;
            for (; nw < cand.size(); ++nw) {
                const size_t b = L[(size_t) cand[nw].li].blob;
                if ((double) (want + b) > budget) break;
                want += b;
            }
            CK(cudaSetDevice(D[0].id));
            // (SAGUARO_MM3_NUMA_POOL=1: one pool a node - the first nw candidates by their layer's card's node)
            std::map<int, size_t> by_node;
            const char* nv = ::mm3::env("MM3_NUMA_POOL");
            if (nv != nullptr && std::atoi(nv) != 0 && numa_nodes_online() > 1 && want > 0) {
                for (size_t i = 0; i < nw; ++i) {
                    const Layer& l = L[(size_t) cand[i].li];
                    by_node[dev_node(D[(size_t) l.dev].id)] += l.blob;
                }
                if (by_node.count(-1)) by_node.clear();   // (a card's node unknown: the one pool)
                for (auto& kv : by_node) {
                    uint8_t* m = numa_map(kv.second, kv.first);
                    if (m == nullptr) {
                        for (auto& np : node_pools) {
                            cudaHostUnregister(np.first);
                            numa_unmap(np.first, np.second);
                        }
                        node_pools.clear();
                        by_node.clear();
                        break;
                    }
                    node_pools.push_back({m, kv.second});
                }
            }
            if (!node_pools.empty()) pool = node_pools[0].first;   // (the pool is there: its experts below, by node)
            while (want > 0 && node_pools.empty() &&
                   (pool_register() ? (pool = reg_map(want)) == nullptr
                                    : cudaHostAlloc((void**) &pool, want, cudaHostAllocPortable) != cudaSuccess)) {
                pool = nullptr;
                cudaGetLastError();
                const size_t next = want / 4 * 3;
                if (next < total / 8) {
                    want = 0;
                    break;
                }
                while (nw > 0 && want > next) want -= L[(size_t) cand[--nw].li].blob;
            }
            if (pool != nullptr && node_pools.empty() && pool_register()) pool_reg = want;
            if (want == 0 || pool == nullptr) {
                pool = nullptr;
                if (total > 0)
                    info.push_back("pinned pool: none - " + std::to_string(total >> 30) + " GB of experts outside VRAM, " +
                                   std::to_string((long long) std::max(0.0, budget / (1u << 30))) +
                                   " GB of RAM to spare: the CPU lane reads them from the model's files");
            } else {
                std::vector<std::pair<int, int>> todo;
                size_t off = 0;
                std::map<int, std::pair<uint8_t*, size_t>> at;   // (node pools: each node's base and offset)
                {
                    size_t k = 0;
                    for (auto& kv : by_node) at[kv.first] = {node_pools[k++].first, 0};
                }
                for (Layer& l : L)
                    if (l.moe) l.host_blob.assign((size_t) g.n_exp, nullptr);
                for (size_t i = 0; i < nw; ++i) {
                    Layer& l = L[(size_t) cand[i].li];
                    if (!node_pools.empty()) {
                        auto& a = at[dev_node(D[(size_t) l.dev].id)];
                        l.host_blob[(size_t) cand[i].e] = a.first + a.second;
                        a.second += l.blob;
                    } else {
                        l.host_blob[(size_t) cand[i].e] = pool + off;
                        off += l.blob;
                    }
                    todo.push_back({cand[i].li, cand[i].e});
                }
                std::atomic<size_t> next{0};
                std::vector<std::thread> th;
                const unsigned nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
                for (unsigned t = 0; t < nt; ++t)
                    th.emplace_back([&] {
                        for (size_t i; (i = next.fetch_add(1)) < todo.size();) {
                            const Layer& l = L[(size_t) todo[i].first];
                            assemble(l, todo[i].second, (uint8_t*) l.host_blob[(size_t) todo[i].second]);
                            drop_src(l, todo[i].second);
                        }
                    });
                for (auto& t : th) t.join();
                st.pinned_gb = (double) want / (1u << 30);
                if (!node_pools.empty()) {
                    std::string w = "pinned pool by NUMA node (SAGUARO_MM3_NUMA_POOL):";
                    for (auto& kv : by_node) w += " node " + std::to_string(kv.first) + " " + std::to_string(kv.second >> 30) + " GB";
                    info.push_back(w);
                }
                st.pooled = (long) todo.size();
                if (nw < cand.size())
                    info.push_back("pinned pool: " + std::to_string(nw) + " of the " + std::to_string(cand.size()) +
                                   " experts outside VRAM (" + std::to_string(want >> 30) + " GB: the RAM to spare), the "
                                   "most routed; the rest from the model's files");
            }
        }
        // host-free layers: a MoE layer with every routed expert in VRAM makes its decode plan on the device (the routing
        // read, the experts' addresses looked up and a window's experts grouped there) - a token or a verify window is
        // enqueued whole, with no wait for the host between its layers.  SAGUARO_MM3_HOST_FREE=0: every layer through the
        // host as before (the same plan values, so the same tokens either way)
        {
            const char* hv = ::mm3::env("MM3_HOST_FREE");
            const bool on = hv == nullptr || std::atoi(hv) != 0;
            int nhf = 0, nmoe = 0;
            for (Layer& l : L) {
                if (!l.moe) continue;
                ++nmoe;
                if (!on || (int) l.res_ids.size() != g.n_exp) continue;
                Dev& d = D[(size_t) l.dev];
                // (the model host may ask this GPU's experts back: its layers' plans stay on the host)
                if (o.host_kv && (size_t) l.dev < o.host_slots.size() && o.host_slots[(size_t) l.dev] >= 0) continue;
                CK(cudaSetDevice(d.id));
                std::vector<unsigned long long> tab((size_t) g.n_exp);
                for (int e = 0; e < g.n_exp; ++e)
                    tab[(size_t) e] = (unsigned long long) (l.res_base + (size_t) l.res_slot[(size_t) e] * l.blob);
                if (!dalloc(d.id, l.exp_tab, tab.size(), err)) return false;
                CK(cudaMemcpy(l.exp_tab, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
                if (d.prof_d == nullptr) {
                    if (!dalloc(d.id, d.prof_d, (size_t) g.n_layers * g.n_exp, err)) return false;
                    CK(cudaMemset(d.prof_d, 0, (size_t) g.n_layers * g.n_exp * sizeof(unsigned)));
                }
                l.hf = true;
                ++nhf;
            }
            if (nhf > 0)
                info.push_back("decode: " + std::to_string(nhf) + " of " + std::to_string(nmoe) +
                               " MoE layers host-free (every expert in VRAM: the routing stays on the GPU)");
            // a token's and a window's whole forward as a graph (graph_ready): one GPU, every MoE layer host-free
            const char* gv = ::mm3::env("MM3_GRAPH");
            // (several GPUs: the copies between them - mm3_link.cuh: a peer copy only where the driver offers it, the
            //  IOMMU translates neither GPU and a test copy arrives intact, else through host memory; every pair a
            //  tested peer copy: the forward's copies across them plain device copies.  MM3_HOST_STAGE=1: host memory
            //  for all; MM3_PEER=1: peer copies tried (and tested) where the IOMMU translates too)
            if (D.size() > 1) {
                const size_t n = D.size();
                std::vector<int> ids(n);
                std::vector<char> used(n * n, 1);   // (the hops, the head's rows, the prompt's stages, the draft's taps)
                std::vector<void*> tb(n);
                std::vector<cudaStream_t> ss(n);
                for (size_t i = 0; i < n; ++i) ids[i] = D[i].id, tb[i] = D[i].h, ss[i] = D[i].s, used[i * n + i] = 0;
                const char* hs = ::mm3::env("MM3_HOST_STAGE");
                const char* hp = ::mm3::env("MM3_PEER");
                const char* sm = ::mm3::env("MM3_STAGE_MB");
                const size_t hb = (size_t) o.chunk * g.dim * 4;
                if (!links.setup(ids, used, tb, hb, ss, hs && std::atoi(hs) != 0, hp && std::atoi(hp) != 0, hb,
                                 (size_t) std::max(1, sm ? std::atoi(sm) : 8) << 20, "MM3_HOST_STAGE", err))
                    return false;
                p2p_all = links.all_peer;
                info.push_back("hand-offs between GPUs: " + links.say);
            }
            graph_on = (gv == nullptr || std::atoi(gv) != 0) && D.size() == 1 && nhf > 0 && nhf == nmoe &&
                       !o.verbose &&
                       ::mm3::env("MM3_DUMP_HS") == nullptr &&
                       !maya::ablcap::on();   // (a fitting run's read-out waits on the host: not in a capture)
            if (graph_on) info.push_back("decode: a token's and a verify window's forward replayed as a graph");
        }
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            if (!x3::prepare(d.s)) {
                err = "exl3 prepare failed on CUDA" + std::to_string(d.id);
                return false;
            }
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            int nr = 0;
            for (int li : d.layers) nr += (int) L[(size_t) li].res_ids.size();

            info.push_back("CUDA" + std::to_string(d.id) + ": layers " + std::to_string(d.layers.front()) + "-" +
                           std::to_string(d.layers.back()) + ", " + std::to_string(nr) + " experts resident, " +
                           std::to_string(d.n_slots) + " staging slots, " + std::to_string(fr >> 20) + " MB free");
        }
        if (o.cpu_threads >= 0) {
            lane = std::make_unique<CpuLane>(o.cpu_threads, g.dim, g.ff, g.alpha, g.limit);
            info.push_back("CPU lane: " + std::to_string(lane->threads()) + " threads");
            st.cpu_threads = lane->threads();
            calibrate_lane();
        }
        {
            st.kv_pos_bytes = (long long) (k::kv_bytes(o.kv_k, o.kv_v, (size_t) g.n_kv) * (size_t) g.n_layers);
            std::string kv = std::string("KV cache: K ") + k::kv_name(o.kv_k) + ", V " + k::kv_name(o.kv_v) +
                             (o.kv_rot && (o.kv_k || o.kv_v) ? " (rows rotated)" : "") + ", " +
                             std::to_string(st.kv_pos_bytes / 1024) + " KB a position";
            if (o.host_kv)
                kv += ", in the model host's memory";
            else if (o.seqs > 1)
                kv += ", " + std::to_string(o.seqs) + " conversations at once (--parallel): a cache of " +
                      std::to_string(o.max_ctx) + " positions each";
            if (st.kv_ring > 0) {
                kv += ", streamed: " + std::to_string(st.kv_ring) + " positions a layer in VRAM, all " +
                      std::to_string(o.max_ctx) + " in host memory (" +
                      (kvh_elastic ? std::to_string(kvh_step) + "-position steps up to " +
                                       std::to_string((int) (st.kv_host_gb + 0.5)) + " GB, pinned with use"
                                    : std::to_string((int) (st.kv_host_gb + 0.5)) + " GB pinned") +
                      ")";
                // (G7: the elastic keys are on by default now, so the prompt K / V gather that keys off el_pos
                //  runs by default too - name the coupling, SAGUARO_MM3_KV_GATHER=0 keeps reading the host rows)
                if (el_pos > 0 && kv_gather_mode() > 0 && o.kv_k == k::kKvI8 && o.kv_v == k::kKvI8)
                    kv += ", with the elastic keys the prompt's host blocks past the ring gather into VRAM "
                          "(SAGUARO_MM3_KV_GATHER=1 by default, =0 reads the host rows)";
            }
            info.push_back(kv);
        }
        // the Monitor's map of each GPU: the dense weights, the KV caches, the scratch, the DSpark draft, the routed
        // experts' slots (resident and staging), the vision tower
        for (Dev& d : D) {
            cudaSetDevice(d.id);
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            if (el_pos > 0) {   // (what the load left free stays free, less a slack the index keys may use first)
                const char* sv = ::mm3::env("MM3_ELASTIC_SLACK_MB");
                const size_t slack = (size_t) (sv ? std::max(0, std::atoi(sv)) : 128) << 20;
                d.el_floor = fr > slack ? fr - slack : 0;
            }
            std::array<size_t, kAN> a{};
            if (auto it = acct.find(d.id); it != acct.end()) a = it->second;
            const bool head = &d - D.data() == head_dev;
            const size_t drafter = a[kADraft] + (head && draftm ? draftm->bytes() : 0);
            const size_t vision = vis && vis->device() == d.id ? vis->bytes() : 0;
            long long slots = d.n_slots;
            for (int li : d.layers) slots += (long long) L[(size_t) li].res_ids.size();
            char pci[32] = "-";
            if (cudaDeviceGetPCIBusId(pci, sizeof pci, d.id) != cudaSuccess) std::snprintf(pci, sizeof pci, "-");
            char b[512];
            // PLAN-context-panel: the K/V budget fields (see vram_lines_live) - what the card can hold for chat
            // state (the elastic pool's room included), the pinned host cache streaming was given, and 0 parked
            size_t host_total = 0;
            for (const auto& e : acct_kvh) host_total += e.second;
            std::snprintf(b, sizeof b,
                          "VRAM dev=%d pci=%s total=%zu free=%zu weights=%zu kv=%zu kv_ram=%zu act=%zu drafter=%zu "
                          "window=0 pool=%zu tail=0 borrow=0 vision=0 vision_own=%zu prompt=0 tp=0 tp_n=1 slots=%lld "
                          "ctx=%d layers=%d-%d kv_room=%zu kv_ram_room=%zu parked=%zu",
                          d.id, pci, tot, fr, a[kAW], a[kAKV], acct_kvh.count(d.id) ? acct_kvh.at(d.id) : 0, a[kAAct],
                          drafter, a[kAPool], vision, slots, o.max_ctx, d.layers.front(), d.layers.back(),
                          a[kAKV] + (el_pos > 0 ? a[kAPool] : 0), host_total, (size_t) 0);
            vram.push_back(b);
        }
        // (PLAN-vram-live) remember the resident regions as the load mapped them: what ctx_take gives the index keys
        // afterwards is the difference the re-printed VRAM lines show as a smaller pool
        el_load.assign(L.size(), 0);
        for (size_t li = 0; li < L.size(); ++li) el_load[li] = L[(size_t) li].resv.mapped;
        // the load's work on the legacy stream (cudaMemset of the KV rings' tags, the copies) done before the first
        // forward's on the non-blocking streams: nothing else orders the two (Windows + AMD submit queued work only when
        // the host waits - a pending memset there read as done)
        for (const Dev& d : D) {
            CK(cudaSetDevice(d.id));
            CK(cudaDeviceSynchronize());
        }
        if (const char* pv = ::mm3::env("MM3_PROF")) {
            pf.on = std::atoi(pv) != 0 && (D.size() == 1 || std::atoi(pv) == 2);   // (several GPUs: the host-timed mode)
            pf.sync = std::atoi(pv) == 2;
        }
        for (size_t di = 0; di < D.size(); ++di)   // (the pipeline's stages: the GPUs holding layers)
            if (!D[di].layers.empty()) stage_dev.push_back((int) di);
        st.load_s = now() - t0;
        return true;
    }

    // expert e of layer l into staging slot s of d (in stream order: the slot's earlier readers are before it)
    // STAGE_OVERLAP: device d's events - [0] / [1] a half's copies done (copy stream), [2] / [3] its last pass computed
    std::map<int, std::array<cudaEvent_t, 4>> ov_events;
    cudaEvent_t ov_ev(Dev& d, int i) {
        auto it = ov_events.find(d.id);
        if (it == ov_events.end()) {
            std::array<cudaEvent_t, 4> a{};
            cudaSetDevice(d.id);
            for (auto& e : a) {
                cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
                cudaEventRecord(e, d.s);   // (passed: nothing to wait for yet)
            }
            it = ov_events.emplace(d.id, a).first;
        }
        return it->second[(size_t) i];
    }
    // stage on stream `cs` (STAGE_OVERLAP): a blob not in the pinned pool is assembled into d.pin once the copy
    // stream's copies from it are done
    bool stage_on(const Layer& l, Dev& d, int e, int s, cudaStream_t cs, std::string& err) {
        const uint8_t* src = l.host_blob.empty() ? nullptr : l.host_blob[(size_t) e];
        if (src == nullptr) {
            CK(cudaStreamSynchronize(cs));
            if (!assemble_direct(l, e, d.pin)) {
                assemble(l, e, d.pin);
                if (file_evict()) evict_src(l, e);
            }
            src = d.pin;
        }
        CK(cudaMemcpyAsync(d.stg + (size_t) s * d.slot_bytes, src, l.blob, cudaMemcpyHostToDevice, cs));
        ++st.staged;
        return true;
    }

    bool stage(const Layer& l, Dev& d, int e, int s, std::string& err) {
        const uint8_t* src = l.host_blob.empty() ? nullptr : l.host_blob[(size_t) e];
        if (src == nullptr) {
            CK(cudaStreamSynchronize(d.s));   // (the pinned blob is free)
            if (!assemble_direct(l, e, d.pin)) {
                assemble(l, e, d.pin);
                if (file_evict()) evict_src(l, e);
            }
            src = d.pin;
        }
        CK(cudaMemcpyAsync(d.stg + (size_t) s * d.slot_bytes, src, l.blob, cudaMemcpyHostToDevice, d.s));
        ++st.staged;
        return true;
    }

    // the device address of expert e of layer l for this call, staging it if it is not in VRAM (busy: the slots this
    // call already took)
    bool locate(Layer& l, Dev& d, int e, std::vector<char>& busy, unsigned long long& ptr, std::string& err) {
        const int rs = l.res_slot[(size_t) e];
        if (rs >= 0) {
            ptr = (unsigned long long) (l.res_base + (size_t) rs * l.blob);
            return true;
        }
        const long long key = (long long) (&l - L.data()) * 1024 + e;
        int at = -1;
        for (int s = 0; s < d.n_slots; ++s)
            if (d.slot_owner[(size_t) s] == key) at = s;
        if (at >= 0) score(key, true);   // (a promoted expert's use keeps it)
        if (at < 0) {
            for (int s = 0; s < d.n_slots; ++s)
                if (!busy[(size_t) s] && d.slot_pend[(size_t) s] < 0 &&
                    (at < 0 || d.slot_used[(size_t) s] < d.slot_used[(size_t) at]))
                    at = s;
            if (at < 0) {
                err = "no free staging slot";
                return false;
            }
            if (!stage(l, d, e, at, err)) return false;
            d.slot_owner[(size_t) at] = key;
        }
        busy[(size_t) at] = 1;
        d.slot_used[(size_t) at] = fwd;
        ptr = (unsigned long long) (d.stg + (size_t) at * d.slot_bytes);
        return true;
    }

    size_t win_rb_bytes() const { return (size_t) kWin * 8 * 8 + (size_t) kWin * g.dim * 4; }
    size_t win_plan_bytes() const { return (size_t) kWin * 8 * 8 * 2 + (size_t) kWin * 8 * 4 * 3 + 64; }

    // a window of T tokens' layer on the token path's kernels: the dense matrices on mv (T columns, each weight
    // decoded once for them all), the routed experts on win_experts (each distinct expert read once for every token that
    // picked it), the ones neither in VRAM nor staged on the CPU lane meanwhile (its parts in mapped memory, the device
    // waits for them before the combine)
    bool layer_window(Layer& l, Dev& d, int di, int T, std::string& err) {
        return window_pre(l, d, di, T, err) && window_post(l, d, T, err);
    }
    // (the pipeline: a layer's first half - through its routing's copies to the host - enqueued before the host turns
    //  to another GPU, the second half - the wait for the routing, the plan, the experts - when it comes back)
    bool window_pre(Layer& l, Dev& d, int di, int T, std::string& err) {
        const auto job = [&](const x3::Mat& m, const float* x, int ldx, float* y, int ldy) {
            x3::MvJob j;
            j.m = &m;
            j.xf = x;
            j.y = y;
            j.ncol = T;
            j.xf_cs = (size_t) ldx;
            j.y_cs = (size_t) ldy;
            return j;
        };
        const int Q = g.n_head * g.hd, KV = g.n_kv * g.hd;
        // (--parallel's rows: each row's cache work - its index key and K / V written, its blocks chosen, its attention
        //  - the token path's own calls on its sequence's caches; the projections and the rest for all rows at once)
        const bool rows = !rseq.empty();
        const int IQ = g.ix_heads * g.ix_dim;
        k::rms(d.h, l.in1, T, g.dim, g.eps, d.xn, nullptr, d.s);
        {   // the indexer's branch (the side stream) beside q / k / v
            const cudaStream_t xs = fork(d);
            index_proj(l, d, T, xs);
            if (!rows) {
                k::index_norm_rope(d.iq, d.ik, l.iqn1, l.ikn1, d.pos, T, g.ix_heads, g.ix_dim, g.n_rot,
                                   inv_dev[(size_t) di], g.eps, l.icr, xs);
                const int nblk = cur_pos / g.blk + 1;
                k::block_scores(d.iq, l.icr, d.pos, T, g.ix_heads, nblk, g.blk, d.bs, xs);
                k::select_blocks(d.bs, d.pos, T, g.ix_heads, nblk, g.blk, g.topk, d.kept, xs);
            } else {
                for (int r = 0; r < T; ++r) {
                    const Layer::SeqKv& c = l.sk[(size_t) rseq[(size_t) r]];
                    const int nb = rpos[(size_t) r] / g.blk + 1;
                    float* iq = d.iq + (size_t) r * IQ;
                    float* bs = d.bs + (size_t) r * g.ix_heads * d.nblk;
                    k::index_norm_rope(iq, d.ik + (size_t) r * g.ix_dim, l.iqn1, l.ikn1, d.pos + r, 1, g.ix_heads,
                                       g.ix_dim, g.n_rot, inv_dev[(size_t) di], g.eps, c.icr, xs);
                    k::block_scores(iq, c.icr, d.pos + r, 1, g.ix_heads, nb, g.blk, bs, xs, g.topk);
                    k::select_blocks(bs, d.pos + r, 1, g.ix_heads, nb, g.blk, g.topk,
                                     d.kept + (size_t) r * g.ix_heads * g.topk, xs);
                }
            }
        }
        const x3::MvJob qkv[3] = {job(l.q, d.xn, g.dim, d.q, Q), job(l.k, d.xn, g.dim, d.k, KV),
                                  job(l.v, d.xn, g.dim, d.v, KV)};
        if (!x3::mv(qkv, 3, d.s)) {
            join(d);
            err = "mv q/k/v (window)";
            return false;
        }
        if (!rows)
            k::qk_norm_rope(d.q, d.k, d.v, l.qn1, l.kn1, d.pos, T, g.n_head, g.n_kv, g.hd, g.n_rot, inv_dev[(size_t) di],
                            g.eps, l.kc, l.vc, d.s, 0, l.kvq, l.kvh);
        else
            for (int r = 0; r < T; ++r) {
                const Layer::SeqKv& c = l.sk[(size_t) rseq[(size_t) r]];
                k::qk_norm_rope(d.q + (size_t) r * Q, d.k + (size_t) r * KV, d.v + (size_t) r * KV, l.qn1, l.kn1,
                                d.pos + r, 1, g.n_head, g.n_kv, g.hd, g.n_rot, inv_dev[(size_t) di], g.eps, c.kc, c.vc,
                                d.s, 0, c.kvq, c.kvh);
            }
        pmark(d, kPAttnIn);
        join(d);
        pmark(d, kPIndex);
        if (!rows)
            k::sparse_attn(d.q, l.kc, l.vc, d.kept, d.pos, T, g.n_head, g.n_kv, g.topk, g.blk,
                           1.0f / std::sqrt((float) g.hd), d.att, d.s, l.kvq, l.kvh, attn_splits, d.attp);
        else
            for (int r = 0; r < T; ++r) {
                const Layer::SeqKv& c = l.sk[(size_t) rseq[(size_t) r]];
                k::sparse_attn(d.q + (size_t) r * Q, c.kc, c.vc, d.kept + (size_t) r * g.ix_heads * g.topk, d.pos + r, 1,
                               g.n_head, g.n_kv, g.topk, g.blk, 1.0f / std::sqrt((float) g.hd), d.att + (size_t) r * Q,
                               d.s, c.kvq, c.kvh, attn_splits, d.attp);
            }
        pmark(d, kPAttn);
        const x3::MvJob oj = job(l.o, d.att, Q, d.ao, g.dim);
        if (!x3::mv(&oj, 1, d.s)) {
            err = "mv o (window)";
            return false;
        }
        ablate(d, d.ao, T);
        k::add(d.h, d.ao, (size_t) T * g.dim, d.s);
        k::rms(d.h, l.post1, T, g.dim, g.eps, d.xn, nullptr, d.s);
        pmark(d, kPOut);
        if (!l.moe) {
            const x3::MvJob gu[2] = {job(l.mg, d.xn, g.dim, d.g, g.ff_dense), job(l.mu, d.xn, g.dim, d.u, g.ff_dense)};
            if (!x3::mv(gu, 2, d.s)) {
                err = "mv dense gate/up (window)";
                return false;
            }
            k::swigluoai(d.g, d.u, (size_t) T * g.ff_dense, g.alpha, g.limit, d.g, nullptr, d.s);
            const x3::MvJob dj = job(l.md, d.g, g.ff_dense, d.ao, g.dim);
            if (!x3::mv(&dj, 1, d.s)) {
                err = "mv dense down (window)";
                return false;
            }
            ablate(d, d.ao, T);
            k::add(d.h, d.ao, (size_t) T * g.dim, d.s);
            pmark(d, kPDense);
            return true;
        }
        {   // the router's branch (the side stream) beside the shared expert
            const cudaStream_t xs = fork(d);
            k::rows_dot(l.gate, g.n_exp, g.dim, d.xn, T, d.logit, xs);
            k::route(d.logit, l.bias, T, g.n_exp, g.k_exp, d.top, d.w, xs, d.turbo_d, turbo_rows(T));
        }
        const x3::MvJob sgu[2] = {job(l.sg, d.xn, g.dim, d.g, g.ff_shared), job(l.su, d.xn, g.dim, d.u, g.ff_shared)};
        if (!x3::mv(sgu, 2, d.s)) {
            join(d);
            err = "mv shared gate/up (window)";
            return false;
        }
        k::swigluoai(d.g, d.u, (size_t) T * g.ff_shared, g.alpha, g.limit, d.g, nullptr, d.s);
        const x3::MvJob sdj = job(l.sd, d.g, g.ff_shared, d.sh, g.dim);
        if (!x3::mv(&sdj, 1, d.s)) {
            join(d);
            err = "mv shared down (window)";
            return false;
        }
        join(d);
        pmark(d, kPRoute);
        if (!l.hf) {   // (the routing - and the CPU lane's rows - to the host)
            CK(cudaMemcpyAsync(d.win_rb, d.top, (size_t) T * g.k_exp * 4, cudaMemcpyDeviceToHost, d.s));
            CK(cudaMemcpyAsync(d.win_rb + (size_t) kWin * 8 * 4, d.w, (size_t) T * g.k_exp * 4, cudaMemcpyDeviceToHost,
                               d.s));
            if (lane)
                CK(cudaMemcpyAsync(d.win_rb + (size_t) kWin * 8 * 8, d.xn, (size_t) T * g.dim * 4,
                                   cudaMemcpyDeviceToHost, d.s));
        }
        return true;
    }
    bool window_post(Layer& l, Dev& d, int T, std::string& err) {
        if (!l.moe) return true;
        // the device plan's layout (win_plan_d): plan_ptr [kWin][8], plan_w [kWin][8], grp_ptr [kWin 8], grp_start
        // [kWin 8 + 1], grp_ent [kWin 8], n_groups
        const size_t off_w = (size_t) kWin * 8 * 8, off_gp = off_w + (size_t) kWin * 8 * 4,
                     off_gs = off_gp + (size_t) kWin * 8 * 8, off_ge = off_gs + ((size_t) kWin * 8 + 1) * 4,
                     off_ng = off_ge + (size_t) kWin * 8 * 4;
        const auto win_args = [&]() {
            x3::WinArgs a;
            a.grp_ptr = (const unsigned long long*) (d.win_plan_d + off_gp);
            a.grp_start = (const int*) (d.win_plan_d + off_gs);
            a.grp_ent = (const int*) (d.win_plan_d + off_ge);
            a.n_groups = (const int*) (d.win_plan_d + off_ng);
            a.plan_ptr = (const unsigned long long*) d.win_plan_d;
            a.plan_w = (const float*) (d.win_plan_d + off_w);
            a.x = d.xn;
            a.x_stride = (size_t) g.dim;
            a.h = d.win_h;
            a.part = d.win_part;
            a.sh_out = d.sh;
            a.out = d.out;
            a.out_stride = (size_t) g.dim;
            a.lay = l.lay;
            a.T = T;
            a.k = g.k_exp;
            a.n_embd = g.dim;
            a.n_ff = g.ff;
            a.limit = g.limit;
            return a;
        };
        if (l.hf) {   // host-free: the plan and its grouping made on the device (the host's values), nothing waited for
            const size_t lh = (size_t) (&l - L.data());
            if (!k::plan_dev(d.top, d.w, T, g.k_exp, l.exp_tab, g.scale, (unsigned long long*) d.win_plan_d,
                             (float*) (d.win_plan_d + off_w), d.prof_d + lh * g.n_exp,
                             (unsigned long long*) (d.win_plan_d + off_gp), (int*) (d.win_plan_d + off_gs),
                             (int*) (d.win_plan_d + off_ge), (int*) (d.win_plan_d + off_ng), d.s)) {
                err = "plan_dev (window)";
                return false;
            }
            st.profiled += (long) T * g.k_exp;
            if (!x3::win_experts(win_args(), d.s)) {
                err = "win_experts";
                return false;
            }
            ablate(d, d.out, T);
            k::add(d.h, d.out, (size_t) T * g.dim, d.s);
            pmark(d, kPExperts);
            return true;
        }
        int* rtop = (int*) d.win_rb;
        float* rw = (float*) (d.win_rb + (size_t) kWin * 8 * 4);
        float* rx = (float*) (d.win_rb + (size_t) kWin * 8 * 8);
        const double ts = now();
        CK(cudaStreamSynchronize(d.s));
        st.t_sync += now() - ts;
        const size_t li = (size_t) (&l - L.data());
        if (!routes_ok(rtop, T * g.k_exp, li, err, &l, &d, T)) return false;
        // the plan: each token's experts (its 8 slots, k used), their pointers (0: the CPU lane's), the groups
        unsigned long long* pp = (unsigned long long*) d.win_plan_h;
        float* pw = (float*) (pp + (size_t) kWin * 8);
        unsigned long long* gp = (unsigned long long*) (pw + (size_t) kWin * 8);
        int* gs = (int*) (gp + (size_t) kWin * 8);
        int* ge = gs + kWin * 8 + 1;
        int* ng = ge + kWin * 8;
        std::vector<char> busy((size_t) d.n_slots, 0);
        std::vector<CpuExpert> cpu;
        std::vector<int> from_files, from_slot;   // (file_evict: the CPU lane's experts from the files, their cpu index)
        std::vector<std::vector<std::pair<int, float>>> users;
        std::vector<std::pair<int, int>> order;   // the CPU entries (expert, its user) token by token, slot by slot
        std::vector<int> cpu_of((size_t) g.n_exp, -1);
        std::vector<std::vector<int>> by_ptr_ent;
        std::vector<unsigned long long> by_ptr;
        std::vector<char> stage_it((size_t) g.n_exp, 0);   // (lane_split's: distinct experts staged instead)
        if (lane && lane_copy > 0) {
            std::vector<int> cand;
            for (int t = 0; t < T; ++t) {
                // PLAN-turbo-live (review finding 4): the same filter the token path uses - a pick its request's
                // turbo_drop left out (the -1 marker) or its turbo_skip=ram leaves un-served is no candidate:
                // it would copy a blob over PCIe for a token that goes without the expert (the window path's
                // decision loop below leaves those out).
                const bool tskip2 = (turbo_row(turbo_seq(t, T)) >> 4) == 2;
                for (int i = 0; i < g.k_exp; ++i) {
                    const int x = rtop[t * g.k_exp + i];
                    if (rw[t * g.k_exp + i] >= 0.0f && !tskip2 && on_cpu(l, d, x) && pooled(l, x) &&
                        std::find(cand.begin(), cand.end(), x) == cand.end())
                        cand.push_back(x);
                }
            }
            const int s = std::min((int) cand.size(), std::min(lane_split((int) cand.size()), d.n_slots / 2));
            for (int i = 0; i < s; ++i) stage_it[(size_t) cand[(size_t) i]] = 1;
        }
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < 8; ++i) {
                const int e = t * 8 + i;
                pp[e] = 0;
                pw[e] = 0.0f;
                if (i >= g.k_exp) continue;
                const int x = rtop[t * g.k_exp + i];
                const float wt = rw[t * g.k_exp + i] * g.scale;
                if (wt < 0.0f) continue;   // (PLAN-turbo-live: the turbo_drop marker - no weight, no plan, no count)
                ++prof[li * g.n_exp + x];
                const int tsk = turbo_row(turbo_seq(t, T)) >> 4;
                if ((tsk == 2 || (tsk == 1 && !pooled(l, x))) && on_cpu(l, d, x))
                    continue;   // (PLAN-turbo-live: turbo_skip - routed and counted, but its tier leaves it un-served)
                pw[e] = wt;
                if (lane && on_cpu(l, d, x) && !stage_it[(size_t) x]) {
                    if (cpu_seen.empty()) cpu_seen.assign((size_t) g.n_layers * g.n_exp, 0);
                    if (cpu_of[(size_t) x] < 0) ++cpu_seen[li * g.n_exp + x];
                    if (cpu_of[(size_t) x] < 0) consider_promotion(l, d, x);
                    if (cpu_of[(size_t) x] < 0) {
                        cpu_of[(size_t) x] = (int) cpu.size();
                        if (!pooled(l, x) && file_evict()) {
                            from_files.push_back(x);
                            from_slot.push_back((int) cpu.size());
                            if (!direct() || !direct_covers(l.src[(size_t) x])) willneed_src(l, x);
                        }
                        cpu.push_back(cpu_expert(l, x, 1.0f));
                        users.emplace_back();
                    }
                    users[(size_t) cpu_of[(size_t) x]].push_back({t, wt});
                    order.push_back({cpu_of[(size_t) x], (int) users[(size_t) cpu_of[(size_t) x]].size() - 1});
                    continue;
                }
                if (!locate(l, d, x, busy, pp[e], err)) return false;
                size_t gi = 0;
                while (gi < by_ptr.size() && by_ptr[gi] != pp[e]) ++gi;
                if (gi == by_ptr.size()) {
                    by_ptr.push_back(pp[e]);
                    by_ptr_ent.emplace_back();
                }
                by_ptr_ent[gi].push_back(e);
            }
        st.profiled += (long) T * g.k_exp;
        int ne = 0;
        for (size_t gi = 0; gi < by_ptr.size(); ++gi) {
            gp[gi] = by_ptr[gi];
            gs[gi] = ne;
            for (int e : by_ptr_ent[gi]) ge[ne++] = e;
        }
        gs[by_ptr.size()] = ne;
        *ng = (int) by_ptr.size();
        CK(cudaMemcpyAsync(d.win_plan_d, d.win_plan_h, win_plan_bytes(), cudaMemcpyHostToDevice, d.s));
        float* cpu_rows = d.win_cpu;
        int* cpu_flags = (int*) (d.win_cpu + (size_t) kWin * g.dim);
        unsigned* wait_word = (unsigned*) (cpu_flags + kWin);
        x3::WinArgs a = win_args();
        const bool with_cpu = !cpu.empty();
        if (with_cpu) {
            a.cpu_part = cpu_rows;
            a.cpu_stride = (size_t) g.dim;
            a.cpu_flag = cpu_flags;
            a.wait_ptr = wait_word;
            a.wait_val = ++d.win_wait;
        }
        if (!x3::win_experts(a, d.s)) {
            if (with_cpu) *(volatile unsigned*) wait_word = d.win_wait;   // (never leave the device waiting)
            err = "win_experts";
            return false;
        }
        if (with_cpu) {   // the CPU lane's parts while the device runs the others; then the word it waits on
            const double tl = now();
            const std::vector<char> lane_ok = lane_direct(l, from_files, cpu, from_slot);
            lane_run_multi(cpu, users, rx, T, cpu_rows, &order);
            for (size_t i = 0; i < from_files.size(); ++i)   // (the ones the mapping served: evict; the unbuffered
                if (!lane_ok[i]) evict_src(l, from_files[i]);  //  reads never entered the page cache, nothing to evict)
            for (int t = 0; t < T; ++t) cpu_flags[t] = 0;
            for (const auto& u : users)
                for (const auto& tu : u) cpu_flags[tu.first] = 1;
            st.t_lane += now() - tl;
            st.cpu_experts += (long) cpu.size();
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile unsigned*) wait_word = d.win_wait;
        }
        ablate(d, d.out, T);
        k::add(d.h, d.out, (size_t) T * g.dim, d.s);
        pmark(d, kPExperts);
        return true;
    }

    // a non-resident expert's use: its decayed score, now
    float score(long long key, bool add) {
        if (use_score.empty()) {
            use_score.assign((size_t) g.n_layers * 1024, 0.0f);
            use_last.assign(use_score.size(), 0);
        }
        float& sc = use_score[(size_t) key];
        sc *= std::pow(kDecay, (float) (fwd - use_last[(size_t) key]));
        use_last[(size_t) key] = fwd;
        if (add) sc += 1.0f;
        return sc;
    }

    // the promotions' copies on the copy stream - at a forward's end: during it, each 20+ MB copy would hold up the
    // forward's own small copies behind it on the GPU's one host -> device engine (its plans, the CPU lane's parts)
    void issue_promotions(Dev& d) {
        for (const Dev::Promo& q : d.promo_q) {
            cudaMemcpyAsync(d.stg + (size_t) q.slot * d.slot_bytes, q.src, q.bytes, cudaMemcpyHostToDevice, d.cs);
            cudaEventRecord(d.slot_ev[(size_t) q.slot], d.cs);
            d.slot_iss[(size_t) q.slot] = fwd;
        }
        d.promo_q.clear();
    }

    // the pending slots become their expert's - at a forward's start only, their copies waited for: which experts a
    // forward finds in VRAM follows from the tokens before it, not from when a copy happened to end (the GPU's and the
    // CPU lane's sums of an expert differ in their last bits: the answer is the same from run to run this way)
    // a picture's room (Vision::set_lender) when its GPU has none free: the staging slots, between forwards - their
    // experts dropped, staged or promoted again as the forwards after it ask (drop_slots)
    // (the load, before the experts are placed) d's staging slots reallocated as n of them - their old region freed
    static constexpr int kMinSlots = 4;
    bool resize_slots(Dev& d, int n, std::string& err) {
        if (d.stg == nullptr || n <= 0 || n >= d.n_slots) return false;
        CK(cudaSetDevice(d.id));
        CK(cudaDeviceSynchronize());
        for (size_t i = 0; i < owned.size(); ++i)
            if (owned[i] == (void*) d.stg) {
                owned.erase(owned.begin() + (long) i);
                owned_dev.erase(owned_dev.begin() + (long) i);
                break;
            }
        CK(cudaFree(d.stg));
        acct[d.id][kAPool] -= std::min(acct[d.id][kAPool], std::max<size_t>((size_t) d.n_slots * d.slot_bytes, 16));
        d.stg = nullptr;
        acat = kAPool;
        const bool ok = dalloc(d.id, d.stg, (size_t) n * d.slot_bytes, err);
        acat = kAAct;
        if (!ok) return false;
        for (size_t s = (size_t) n; s < d.slot_ev.size(); ++s) cudaEventDestroy(d.slot_ev[s]);
        d.slot_ev.resize((size_t) n);
        d.n_slots = n;
        d.slot_owner.assign((size_t) n, -1);
        d.slot_used.assign((size_t) n, -1);
        d.slot_pend.assign((size_t) n, -1);
        d.slot_iss.assign((size_t) n, 0);
        d.n_pending = 0;
        return true;
    }

    void* lend_slots(Dev& d, size_t need) {
        if (d.stg == nullptr || (size_t) d.n_slots * d.slot_bytes < need) return nullptr;
        cudaSetDevice(d.id);
        if (cudaStreamSynchronize(d.s) != cudaSuccess || (d.cs && cudaStreamSynchronize(d.cs) != cudaSuccess))
            return nullptr;
        return d.stg;
    }
    void drop_slots(Dev& d) {
        for (int s = 0; s < d.n_slots; ++s) {
            d.slot_owner[(size_t) s] = -1;
            d.slot_used[(size_t) s] = -1;
            d.slot_pend[(size_t) s] = -1;
            d.slot_iss[(size_t) s] = 0;
        }
        d.n_pending = 0;
        d.promo_q.clear();
    }

    void refresh_slots(Dev& d) {
        issue_promotions(d);   // (a forward that failed before its end)
        if (d.n_pending == 0) return;
        const double tw = now();
        for (int s = 0; s < d.n_slots; ++s)
            if (d.slot_pend[(size_t) s] >= 0 && fwd - d.slot_iss[(size_t) s] >= o.promote_lag &&
                cudaEventSynchronize(d.slot_ev[(size_t) s]) == cudaSuccess) {
                d.slot_owner[(size_t) s] = d.slot_pend[(size_t) s];
                d.slot_pend[(size_t) s] = -1;
                d.slot_used[(size_t) s] = fwd;
                --d.n_pending;
            }
        st.t_promo += now() - tw;
    }

    // expert e of layer l ran on the CPU lane: when it keeps coming back, copied into a staging slot meanwhile (the
    // slot whose expert scores least, not used in this forward nor pending)
    void consider_promotion(const Layer& l, Dev& d, int e) {
        const long long key = (long long) (&l - L.data()) * 1024 + e;
        const float sc = score(key, true);
        if (!o.promote || l.host_blob.empty() || l.host_blob[(size_t) e] == nullptr || sc < kPromote ||
            d.n_pending >= kMaxPending || d.n_slots == 0)
            return;
        int best = -1;
        float bs = sc;
        for (int s = 0; s < d.n_slots; ++s) {
            if (d.slot_pend[(size_t) s] >= 0 || d.slot_used[(size_t) s] == fwd) continue;
            const long long ok = d.slot_owner[(size_t) s];
            const float os = ok < 0 ? -1.0f : score(ok, false);
            if (os < bs) {
                bs = os;
                best = s;
            }
        }
        if (best < 0) return;
        d.slot_owner[(size_t) best] = -1;
        d.slot_pend[(size_t) best] = key;
        ++d.n_pending;
        d.promo_q.push_back({best, l.host_blob[(size_t) e], l.blob});
        ++st.promoted;
    }

    // the CPU lane's experts: the EXL3 lane's rows, or a GGUF's (mm3_cpu_gg.cpp) - one layer's experts a call
    void lane_run(const std::vector<CpuExpert>& ex, const float* x, float* out) {
        if (gguf) gg_run(*lane, g.dim, g.ff, g.limit, ex, x, out);
        else lane->run(ex, x, out);
    }
    void lane_run_multi(const std::vector<CpuExpert>& ex, const std::vector<std::vector<std::pair<int, float>>>& users,
                        const float* x, int T, float* out, const std::vector<std::pair<int, int>>* order) {
        if (gguf) gg_run_multi(*lane, g.dim, g.ff, g.limit, ex, users, x, T, out, order);
        else lane->run_multi(ex, users, x, T, out, order);
    }

    // whether expert e of layer l has its blob in the pinned pool (a staging copy is then one DMA)
    bool pooled(const Layer& l, int e) const { return !l.host_blob.empty() && l.host_blob[(size_t) e] != nullptr; }

    // whether expert e of layer l is the CPU lane's this token: neither in VRAM nor in one of d's staging slots
    bool on_cpu(const Layer& l, const Dev& d, int e) const {
        if (l.res_slot[(size_t) e] >= 0) return false;
        const long long key = (long long) (&l - L.data()) * 1024 + e;
        for (int s = 0; s < d.n_slots; ++s)
            if (d.slot_owner[(size_t) s] == key) return false;
        return true;
    }

    // expert e of layer l in host memory (the pinned pool's blob, or the mapped files' pieces) for the CPU lane
    CpuExpert cpu_expert(const Layer& l, int e, float w) const {
        CpuExpert c;
        c.w = w;
        const uint8_t* blob = l.host_blob.empty() ? nullptr : l.host_blob[(size_t) e];
        if (gguf) {   // (the three matrices' rows: the pool's blob, or the GGUF's mapping)
            c.gf = &l.gf;
            for (int r = 0; r < 3; ++r) c.gg[r] = blob ? blob + l.lay.trellis[r] : l.src[(size_t) e].p[r * 3];
            return c;
        }
        for (int r = 0; r < 3; ++r) {
            maya::kernels::cpu::Exl3Part& m = c.p[r];
            if (blob) {
                m.trellis = (const uint32_t*) (blob + l.lay.trellis[r]);
                m.suh = (const uint16_t*) (blob + l.lay.suh[r]);
                m.svh = (const uint16_t*) (blob + l.lay.svh[r]);
            } else {
                const Src& sp = l.src[(size_t) e];
                m.trellis = (const uint32_t*) sp.p[r * 3 + 0];
                m.suh = (const uint16_t*) sp.p[r * 3 + 1];
                m.svh = (const uint16_t*) sp.p[r * 3 + 2];
            }
            m.k = r < 2 ? g.dim : g.ff;
            m.n = r < 2 ? g.ff : g.dim;
            m.k2 = l.lay.k2[r];
        }
        return c;
    }

    // one token's layer on the decode kernels
    bool layer_token(Layer& l, Dev& d, int di, std::string& err) {
        const auto job = [](const x3::Mat& m, const float* x, float* y) {
            x3::MvJob j;
            j.m = &m;
            j.xf = x;
            j.y = y;
            return j;
        };
        k::rms(d.h, l.in1, 1, g.dim, g.eps, d.xn, nullptr, d.s);
        {   // the indexer's branch (the side stream) beside q / k / v
            const cudaStream_t xs = fork(d, !l.hf);
            index_proj(l, d, 1, xs);
            k::index_norm_rope(d.iq, d.ik, l.iqn1, l.ikn1, d.pos, 1, g.ix_heads, g.ix_dim, g.n_rot,
                               inv_dev[(size_t) di], g.eps, l.icr, xs);
            const int nblk = cur_pos / g.blk + 1;
            k::block_scores(d.iq, l.icr, d.pos, 1, g.ix_heads, nblk, g.blk, d.bs, xs, g.topk);
            k::select_blocks(d.bs, d.pos, 1, g.ix_heads, nblk, g.blk, g.topk, d.kept, xs);
        }
        const x3::MvJob qkv[3] = {job(l.q, d.xn, d.q), job(l.k, d.xn, d.k), job(l.v, d.xn, d.v)};
        if (!x3::mv(qkv, 3, d.s)) {
            join(d, !l.hf);
            err = "mv q/k/v";
            return false;
        }
        k::qk_norm_rope(d.q, d.k, d.v, l.qn1, l.kn1, d.pos, 1, g.n_head, g.n_kv, g.hd, g.n_rot, inv_dev[(size_t) di],
                        g.eps, l.kc, l.vc, d.s, 0, l.kvq, l.kvh);
        pmark(d, kPAttnIn);
        join(d, !l.hf);
        pmark(d, kPIndex);
        k::sparse_attn(d.q, l.kc, l.vc, d.kept, d.pos, 1, g.n_head, g.n_kv, g.topk, g.blk, 1.0f / std::sqrt((float) g.hd),
                       d.att, d.s, l.kvq, l.kvh, attn_splits, d.attp);
        pmark(d, kPAttn);
        const x3::MvJob oj = job(l.o, d.att, d.ao);
        if (!x3::mv(&oj, 1, d.s)) {
            err = "mv o";
            return false;
        }
        ablate(d, d.ao, 1);
        k::add(d.h, d.ao, (size_t) g.dim, d.s);
        k::rms(d.h, l.post1, 1, g.dim, g.eps, d.xn, nullptr, d.s);
        pmark(d, kPOut);
        if (!l.moe) {
            const x3::MvJob gu[2] = {job(l.mg, d.xn, d.g), job(l.mu, d.xn, d.u)};
            if (!x3::mv(gu, 2, d.s)) {
                err = "mv dense gate/up";
                return false;
            }
            k::swigluoai(d.g, d.u, (size_t) g.ff_dense, g.alpha, g.limit, d.g, nullptr, d.s);
            const x3::MvJob dj = job(l.md, d.g, d.ao);
            if (!x3::mv(&dj, 1, d.s)) {
                err = "mv dense down";
                return false;
            }
            ablate(d, d.ao, 1);
            k::add(d.h, d.ao, (size_t) g.dim, d.s);
            pmark(d, kPDense);
            return true;
        }
        {   // the router's branch (the side stream) beside the shared expert
            const cudaStream_t xs = fork(d, !l.hf);
            k::rows_dot(l.gate, g.n_exp, g.dim, d.xn, 1, d.logit, xs);
            k::route(d.logit, l.bias, 1, g.n_exp, g.k_exp, d.top, d.w, xs, d.turbo_d,
                     (unsigned long long) (unsigned) (bound & 15));   // PLAN-turbo-live: row 0 is the bound one's
        }
        // the shared expert into sh (while the router's answer comes back)
        const x3::MvJob sgu[2] = {job(l.sg, d.xn, d.g), job(l.su, d.xn, d.u)};
        if (!x3::mv(sgu, 2, d.s)) {
            join(d, !l.hf);
            err = "mv shared gate/up";
            return false;
        }
        k::swigluoai(d.g, d.u, (size_t) g.ff_shared, g.alpha, g.limit, d.g, nullptr, d.s);
        const x3::MvJob sdj = job(l.sd, d.g, d.sh);
        if (!x3::mv(&sdj, 1, d.s)) {
            join(d, !l.hf);
            err = "mv shared down";
            return false;
        }
        join(d, !l.hf);
        pmark(d, kPRoute);
        if (l.hf) {   // host-free: the plan made on the device (the host's values), nothing waited for
            const size_t lh = (size_t) (&l - L.data());
            if (!k::plan_dev(d.top, d.w, 1, g.k_exp, l.exp_tab, g.scale, d.plan_d, (float*) (d.plan_d + 8),
                             d.prof_d + lh * g.n_exp, nullptr, nullptr, nullptr, nullptr, d.s)) {
                err = "plan_dev";
                return false;
            }
            st.profiled += g.k_exp;
            x3::MoeArgs a;
            a.plan_ptr = d.plan_d;
            a.plan_w = (const float*) (d.plan_d + 8);
            a.lay = l.lay;
            a.k = g.k_exp;
            a.n_embd = g.dim;
            a.n_ff = g.ff;
            a.limit = g.limit;
            x3::moe_gate_up(a, d.xn, nullptr, d.s);
            x3::moe_down(a, nullptr, d.sh, d.out, d.s);
            ablate(d, d.out, 1);
            k::add(d.h, d.out, (size_t) g.dim, d.s);
            pmark(d, kPExperts);
            return true;
        }
        int top[8];
        float w[8];
        CK(cudaMemcpyAsync(d.plan_h, d.top, (size_t) g.k_exp * 4, cudaMemcpyDeviceToHost, d.s));
        CK(cudaMemcpyAsync(d.plan_h + 4, d.w, (size_t) g.k_exp * 4, cudaMemcpyDeviceToHost, d.s));
        if (lane) CK(cudaMemcpyAsync(d.xh_h, d.xn, (size_t) g.dim * 4, cudaMemcpyDeviceToHost, d.s));
        const double ts = now();
        CK(cudaStreamSynchronize(d.s));
        st.t_sync += now() - ts;
        std::memcpy(top, d.plan_h, (size_t) g.k_exp * 4);
        std::memcpy(w, d.plan_h + 4, (size_t) g.k_exp * 4);
        const size_t li = (size_t) (&l - L.data());
        if (!routes_ok(top, g.k_exp, li, err, &l, &d, 1)) return false;
        // PLAN-turbo-live: this conversation's request's skip level (its byte's top nibble; turbo_skip): "ram" (2)
        // goes without every pick not in VRAM, "ssd" (1) without every pick the files (not the RAM pool) would
        // serve; the router already marked the picks its turbo_drop left out (weight -1: no plan, no count - a
        // real zero-weight pick, no Turbo asked for, keeps today's path).  0: no branch opens, today's bits.
        const int tskip = turbo_row(bound) >> 4;
        for (int i = 0; i < g.k_exp; ++i)
            if (w[i] >= 0.0f) ++prof[li * g.n_exp + top[i]];   // (a dropped pick is not a routing: not counted)
        st.profiled += g.k_exp;
        std::vector<char> busy((size_t) d.n_slots, 0);
        unsigned long long* ph = d.plan_h;
        float* pw = (float*) (d.plan_h + 8);
        std::vector<CpuExpert> cpu;
        std::vector<int> from_files, from_slot;   // (file_evict: the CPU lane's experts from the files, their cpu index)
        // (of the experts the CPU lane would take, lane_split's - ones in the pinned pool - to staging slots instead)
        int to_stage = 0, to_help = 0;
        // SAGUARO_MM3_DECODE_HELP=1: the card beside d (its NUMA node) stages and computes some of them over its own link
        Dev* hd = nullptr;
        if (lane && lane_copy > 0) {
            int cand = 0;
            for (int i = 0; i < g.k_exp; ++i)
                cand += w[i] >= 0.0f && tskip != 2 && on_cpu(l, d, top[i]) && pooled(l, top[i]);
            static const bool dh_on = [] {
                const char* v = ::mm3::env("MM3_DECODE_HELP");
                return v != nullptr && std::atoi(v) != 0;
            }();
            const int hi = dh_on && cand >= 2 ? helper_of_any(d) : -1;
            if (hi >= 0 && D[(size_t) hi].slot_bytes >= l.blob) {
                hd = &D[(size_t) hi];
                const int s2 = lane_split2(cand);   // (two links: the copies split between them)
                to_help = s2 / 2;
                to_stage = s2 - to_help;
            } else {
                to_stage = lane_split(cand);
            }
        }
        int help_e[8], help_n = 0;
        for (int i = 0; i < g.k_exp; ++i) {
            if (w[i] < 0.0f) {   // (PLAN-turbo-live: the router's drop marker: no plan entry, no weight)
                ph[i] = 0;
                pw[i] = 0.0f;
                continue;
            }
            pw[i] = w[i] * g.scale;
            if ((tskip == 2 || (tskip == 1 && !pooled(l, top[i]))) && on_cpu(l, d, top[i])) {
                ph[i] = 0;   // (PLAN-turbo-live: turbo_skip - no read, no copy, no CPU lane, no promotion)
                pw[i] = 0.0f;
                continue;
            }
            if (hd && on_cpu(l, d, top[i]) && to_help > 0 && pooled(l, top[i])) {
                --to_help;   // (the helper's: off d's plan)
                help_e[help_n++] = i;
                ph[i] = 0;
                continue;
            }
            if (lane && on_cpu(l, d, top[i]) && to_stage > 0 && pooled(l, top[i])) {
                --to_stage;   // (staged: locate below)
            } else if (lane && on_cpu(l, d, top[i])) {   // (not in VRAM nor in a staging slot: the CPU lane's)
                if (cpu_seen.empty()) cpu_seen.assign((size_t) g.n_layers * g.n_exp, 0);
                ++cpu_seen[li * g.n_exp + top[i]];
                consider_promotion(l, d, top[i]);
                ph[i] = 0;
                if (!pooled(l, top[i]) && file_evict()) {
                    from_files.push_back(top[i]);
                    from_slot.push_back((int) cpu.size());
                    if (!direct() || !direct_covers(l.src[(size_t) top[i]])) willneed_src(l, top[i]);
                }
                cpu.push_back(cpu_expert(l, top[i], pw[i]));
                continue;
            }
            if (!locate(l, d, top[i], busy, ph[i], err)) return false;
        }
        if (help_n > 0) {   // the helper: d's normed input (on the host already), its experts staged, their sum
            Dev& c = *hd;
            CK(cudaSetDevice(c.id));
            unsigned long long* hph = c.plan_h;
            float* hpw = (float*) (c.plan_h + 8);
            for (int i = 0; i < 8; ++i) {
                hph[i] = 0;
                hpw[i] = 0.0f;
            }
            CK(cudaMemcpyAsync(c.xn, d.xh_h, (size_t) g.dim * 4, cudaMemcpyHostToDevice, c.s));
            std::vector<char> hbusy((size_t) c.n_slots, 0);
            for (int k2 = 0; k2 < help_n; ++k2) {
                const int i = help_e[k2];
                if (!locate(l, c, top[i], hbusy, hph[i], err)) return false;
                hpw[i] = pw[i];
            }
            CK(cudaMemcpyAsync(c.plan_d, hph, 16 * sizeof(unsigned long long), cudaMemcpyHostToDevice, c.s));
            x3::MoeArgs ha;
            ha.plan_ptr = c.plan_d;
            ha.plan_w = (const float*) (c.plan_d + 8);
            ha.lay = l.lay;
            ha.k = g.k_exp;
            ha.n_embd = g.dim;
            ha.n_ff = g.ff;
            ha.limit = g.limit;
            x3::moe_gate_up(ha, c.xn, nullptr, c.s);
            x3::moe_down(ha, nullptr, nullptr, c.out, c.s);
            CK(cudaMemcpyAsync(c.xh_h, c.out, (size_t) g.dim * 4, cudaMemcpyDeviceToHost, c.s));
            CK(cudaEventRecord(helper_event(c), c.s));
            CK(cudaSetDevice(d.id));
            st.help_experts += help_n;
        }
        CK(cudaMemcpyAsync(d.plan_d, ph, 16 * sizeof(unsigned long long), cudaMemcpyHostToDevice, d.s));
        x3::MoeArgs a;
        a.plan_ptr = d.plan_d;
        a.plan_w = (const float*) (d.plan_d + 8);
        a.lay = l.lay;
        a.k = g.k_exp;
        a.n_embd = g.dim;
        a.n_ff = g.ff;
        a.limit = g.limit;
        x3::moe_gate_up(a, d.xn, nullptr, d.s);
        if (lane) {   // the CPU lane's part while the GPU runs the others' gate / up
            float* part = d.xh_h + g.dim;
            int flag = 0;
            if (!cpu.empty()) {
                const double tl = now();
                const std::vector<char> lane_ok = lane_direct(l, from_files, cpu, from_slot);
                lane_run(cpu, d.xh_h, part);
                for (size_t i = 0; i < from_files.size(); ++i)   // (mapping-served: evict; unbuffered: nothing to evict)
                    if (!lane_ok[i]) evict_src(l, from_files[i]);
                const double dt = now() - tl;
                st.t_lane += dt;
                flag = 1;
                st.cpu_experts += (long) cpu.size();
                if (lane_copy > 0) lane_retime((int) cpu.size(), 1e3 * dt);
            }
            if (help_n > 0) {   // (the helper's experts' sum joins the CPU lane's part)
                if (cpu.empty()) std::memset(part, 0, (size_t) g.dim * 4);
                CK(cudaEventSynchronize(helper_event(*hd)));
                const float* hp = hd->xh_h;
                for (int j = 0; j < g.dim; ++j) part[j] += hp[j];
                flag = 1;
            }
            std::memcpy(part + g.dim, &flag, 4);
            CK(cudaMemcpyAsync(d.cpu_d, part, (size_t) (g.dim + 1) * 4, cudaMemcpyHostToDevice, d.s));
            a.cpu_part = d.cpu_d;
            a.cpu_flag = (const int*) (d.cpu_d + g.dim);
        }
        x3::moe_down(a, nullptr, d.sh, d.out, d.s);
        ablate(d, d.out, 1);
        k::add(d.h, d.out, (size_t) g.dim, d.s);
        pmark(d, kPExperts);
        // (the plan's pinned copy is rewritten by the next MoE layer of this GPU after its routing sync, which
        //  waits on this one's kernels)
        return true;
    }

    // the routed experts of layer l for this chunk: top [T][K] on the host -> y rows (by the sorted rows' order) and
    // invrow; a pass over the resident experts (by resident slot), then one a batch of the staged experts (by staging
    // slot: an expert already in a slot keeps it, the others take the least recently used slots)
    // SAGUARO_MM3_READ_HELP=1 (with STAGE_OVERLAP, a prompt's chunk): the card beside d on its NUMA node stages and computes
    // half of the layer's staged experts over its own PCIe link - the rows (xn, xn16) copied to it, its experts' output
    // rows copied back before the combine.  The same kernels on the same rows: the same bits.
    int helper_of(const Dev& d) {
        static const bool on = [] {
            const char* v = ::mm3::env("MM3_READ_HELP");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (!on) return -1;
        auto it = helper_cache.find(d.id);
        if (it != helper_cache.end()) return it->second;
        int best = -1;
        const int nd = dev_node(d.id);
        for (size_t i = 0; i < D.size(); ++i) {
            const Dev& c = D[i];
            if (c.id == d.id || c.n_slots < 2 || c.cs == nullptr || c.xn == nullptr || c.y == nullptr) continue;
            if (dev_node(c.id) != nd) continue;
            best = (int) i;
            break;
        }
        helper_cache[d.id] = best;
        return best;
    }
    std::map<int, int> helper_cache;
    std::map<int, cudaEvent_t> help_ev;   // (per helper card: its output rows copied back)
    cudaEvent_t helper_event(Dev& c) {
        auto it = help_ev.find(c.id);
        if (it != help_ev.end()) return it->second;
        cudaEvent_t e = nullptr;
        cudaSetDevice(c.id);
        cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
        help_ev[c.id] = e;
        return e;
    }

    bool experts(Layer& l, Dev& d, int T, const std::vector<int>& top, std::string& err) {
        const int K = g.k_exp;
        std::vector<std::vector<int>> rows_of((size_t) g.n_exp);   // expert -> its (t * K + slot) entries
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < K; ++i) rows_of[(size_t) top[(size_t) t * K + i]].push_back(t * K + i);
        std::vector<int> staged;
        for (int e = 0; e < g.n_exp; ++e)
            if (!rows_of[(size_t) e].empty() && l.res_slot[(size_t) e] < 0) staged.push_back(e);
        struct Pass {
            const uint8_t* wbase;
            size_t stride;
            std::vector<int> slot_expert;   // the pass's experts by position (-1: none)
            int row0 = 0, rows = 0, max_rows = 0;
            std::vector<int> bounds;
            bool staged = false;
            Dev* dev = nullptr;             // (the card that computes it: d, or the read helper)
            int half = 0;
        };
        std::vector<Pass> passes;
        if (!l.res_ids.empty()) {
            passes.push_back({l.res_base, l.blob, l.res_ids});
            passes.back().dev = &d;
        }
        const long long lid = (long long) (&l - L.data());
        // SAGUARO_MM3_STAGE_OVERLAP=1 (a prompt's chunk): the staging slots in two halves - a pass's copies (on the copy
        // stream) into one half while the pass before computes from the other - instead of copy, compute, wait
        static const bool ov_on = [] {
            const char* v = ::mm3::env("MM3_STAGE_OVERLAP");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool ov = ov_on && T > kWin && d.cs != nullptr && d.n_slots >= 2;
        const int hi = ov && gguf && staged.size() >= 8 ? helper_of(d) : -1;
        Dev* hd = hi >= 0 && D[(size_t) hi].slot_bytes >= l.blob ? &D[(size_t) hi] : nullptr;   // (its slots: sized by
                                                                   //  its own layers' blobs - a larger one does not fit)
        std::vector<int> mine, theirs;
        for (size_t i = 0; i < staged.size(); ++i) (hd && (i & 1) ? theirs : mine).push_back(staged[i]);
        auto build = [&](Dev& c, std::vector<int>& list) {
            const int cap = ov ? c.n_slots / 2 : c.n_slots;
            int half = 0;
            for (size_t si = 0; si < list.size();) {
                const int s0 = ov ? half * cap : 0, s1 = s0 + cap;
                std::vector<int> se((size_t) c.n_slots, -1), fresh;
                for (int n = 0; si < list.size() && n < cap; ++si, ++n) {
                    const int e = list[si];
                    int at = -1;
                    for (int s = s0; s < s1; ++s)
                        if (c.slot_owner[(size_t) s] == lid * 1024 + e) at = s;
                    if (at >= 0 && se[(size_t) at] < 0) se[(size_t) at] = e;
                    else fresh.push_back(e);
                }
                for (size_t fi = 0; fi < fresh.size(); ++fi) {
                    int best = -1;
                    for (int s = s0; s < s1; ++s)
                        if (se[(size_t) s] < 0 && c.slot_pend[(size_t) s] < 0 &&
                            (best < 0 || c.slot_used[(size_t) s] < c.slot_used[(size_t) best]))
                            best = s;
                    if (best < 0) {   // (every free slot pending: the rest first in the next batch)
                        list.insert(list.begin() + (long) si, fresh.begin() + (long) fi, fresh.end());
                        break;
                    }
                    se[(size_t) best] = fresh[fi];
                }
                Pass p{c.stg, c.slot_bytes, std::move(se)};
                p.staged = true;
                p.dev = &c;
                p.half = half;
                passes.push_back(std::move(p));
                half ^= 1;
            }
        };
        build(d, mine);
        const size_t first_help = passes.size();
        if (hd) build(*hd, theirs);
        std::vector<int> rowidx, invrow((size_t) T * K, -1);
        rowidx.reserve((size_t) T * K);
        for (Pass& p : passes) {
            p.row0 = (int) rowidx.size();
            for (int e : p.slot_expert) {
                p.bounds.push_back((int) rowidx.size());
                if (e < 0) continue;
                for (int ent : rows_of[(size_t) e]) {
                    invrow[(size_t) ent] = (int) rowidx.size();
                    rowidx.push_back(ent / K);
                }
                p.max_rows = std::max(p.max_rows, (int) rows_of[(size_t) e].size());
            }
            p.bounds.push_back((int) rowidx.size());
            p.rows = (int) rowidx.size() - p.row0;
        }
        if ((int) rowidx.size() != T * K) {
            err = "internal: routed rows " + std::to_string(rowidx.size());
            return false;
        }
        CK(cudaMemcpyAsync(d.rowidx, rowidx.data(), rowidx.size() * 4, cudaMemcpyHostToDevice, d.s));
        CK(cudaMemcpyAsync(d.invrow, invrow.data(), invrow.size() * 4, cudaMemcpyHostToDevice, d.s));
        const int help_row0 = first_help < passes.size() ? passes[first_help].row0 : T * K;
        if (hd && help_row0 < T * K) {   // the helper: d's normed rows (both forms) and the row index, after d wrote them
            cudaEvent_t ex = helper_event(d);
            CK(cudaEventRecord(ex, d.s));
            CK(cudaSetDevice(hd->id));
            CK(cudaStreamWaitEvent(hd->s, ex, 0));
            if (!copy_peer(hd->xn, *hd, d.xn, d, (size_t) T * g.dim * 4, hd->s, err) ||
                !copy_peer(hd->xn16, *hd, d.xn16, d, (size_t) T * g.dim * 2, hd->s, err))
                return false;
            CK(cudaMemcpyAsync(hd->rowidx, rowidx.data(), rowidx.size() * 4, cudaMemcpyHostToDevice, hd->s));
            CK(cudaSetDevice(d.id));
        }
        // the passes: the helper's interleaved with d's (each card's own streams), so both links copy at once
        std::vector<size_t> order;
        {
            size_t a = 0, b = first_help;
            while (a < first_help || b < passes.size()) {
                if (a < first_help) order.push_back(a++);
                if (b < passes.size()) order.push_back(b++);
            }
        }
        for (size_t oi : order) {
            const Pass& p = passes[oi];
            if (p.rows == 0) continue;
            Dev& c = *p.dev;
            if (&c != &d) CK(cudaSetDevice(c.id));
            if (p.staged) {
                if (ov) CK(cudaStreamWaitEvent(c.cs, ov_ev(c, 2 + p.half), 0));   // (its half's last pass computed)
                if (file_readers() > 0) {   // (the pass's experts the files serve: read side by side, then copied)
                    std::vector<std::pair<int, int>> fx;
                    for (int s = 0; s < c.n_slots; ++s) {
                        const int e = p.slot_expert[(size_t) s];
                        if (e >= 0 && c.slot_owner[(size_t) s] != lid * 1024 + e && !pooled(l, e)) fx.push_back({s, e});
                    }
                    if (!fx.empty() && !stage_files(l, c, lid, fx, ov ? c.cs : c.s, err)) return false;
                }
                for (int s = 0; s < c.n_slots; ++s) {
                    const int e = p.slot_expert[(size_t) s];
                    if (e < 0) continue;
                    if (c.slot_owner[(size_t) s] != lid * 1024 + e) {
                        if (!(ov ? stage_on(l, c, e, s, c.cs, err) : stage(l, c, e, s, err))) return false;
                        c.slot_owner[(size_t) s] = lid * 1024 + e;
                    }
                    c.slot_used[(size_t) s] = fwd;
                }
                if (ov) {
                    CK(cudaEventRecord(ov_ev(c, p.half), c.cs));
                    CK(cudaStreamWaitEvent(c.s, ov_ev(c, p.half), 0));
                }
            }
            CK(cudaMemcpyAsync(c.bounds, p.bounds.data(), p.bounds.size() * 4, cudaMemcpyHostToDevice, c.s));
            x3::SetArgs sa;
            sa.wbase = p.wbase;
            sa.stride = p.stride;
            sa.lay = l.lay;
            sa.n_exp = (int) p.slot_expert.size();
            sa.bounds = c.bounds;
            sa.row0 = p.row0;
            sa.max_rows = p.max_rows;
            sa.n_embd = g.dim;
            sa.n_ff = g.ff;
            sa.limit = g.limit;
            sa.hbounds = p.bounds.data();   // (before sm_80: the busy experts through the FP16 GEMM)
            if (gguf) {   // (the rows also as FP16 - rms' xn16 - and the gate's sums of a layer whose gate and up differ
                          //  in type in this pass's own y rows, which its down writes only after them)
                sa.x16 = c.xn16;
                sa.graw = c.y + (size_t) p.row0 * g.dim;
            }
            x3::set_gate_up(sa, c.xn, g.dim, c.rowidx + p.row0, c.h16, g.ff, c.s);
            x3::set_down(sa, c.h16, g.ff, c.y + (size_t) p.row0 * g.dim, g.dim, c.s);
            if (&c != &d) CK(cudaSetDevice(d.id));
            if (ov) {   // (stream order keeps the bounds and h16 of the next pass after this one; the host keeps p.bounds
                        //  until the end - a staged pass's half is free once its event is passed)
                if (p.staged) CK(cudaEventRecord(ov_ev(c, 2 + p.half), c.s));
                continue;
            }
            // (the next pass rewrites the bounds and h16: let this one finish with them)
            CK(cudaStreamSynchronize(d.s));
        }
        if (hd && help_row0 < T * K) {   // the helper's output rows back into d's y, before d's combine
            CK(cudaSetDevice(hd->id));
            if (!copy_peer(d.y + (size_t) help_row0 * g.dim, d, hd->y + (size_t) help_row0 * g.dim, *hd,
                           (size_t) (T * K - help_row0) * g.dim * 4, hd->s, err))
                return false;
            cudaEvent_t ey = helper_event(*hd);
            CK(cudaEventRecord(ey, hd->s));
            CK(cudaSetDevice(d.id));
            CK(cudaStreamWaitEvent(d.s, ey, 0));
        }
        return true;
    }

    bool layer(int li, int T, int pmax, std::string& err) {
        Layer& l = L[(size_t) li];
        Dev& d = D[(size_t) l.dev];
        const int di = l.dev;
        if (T == 1 && o.fast_decode && rseq.empty()) return layer_token(l, d, di, err);   // (rows: the window's)
        if (T <= kWin && o.fast_decode) return layer_window(l, d, di, T, err);
        // h += x W: the BLAS's beta 1; with hipBLASLt (beta 0 products only) or --ablate the product into ao, then the
        // add - the same sum of the product and h (projected first: ablate)
        const auto gemm_acc = [&](const x3::Mat& m, const uint16_t* x16, int ldx) {
            if ((gguf && gg::gemm_backend() == 1) || abl_any(d, T)) {
                x3::gemm_rows(m, x16, ldx, T, d.ao, g.dim, 0.0f, d.s);
                ablate(d, d.ao, T);
                k::add(d.h, d.ao, (size_t) T * g.dim, d.s);
            } else {
                x3::gemm_rows(m, x16, ldx, T, d.h, g.dim, 1.0f, d.s);
            }
        };
        // attention
        k::rms(d.h, l.in1, T, g.dim, g.eps, d.xn, d.xn16, d.s);
        x3::gemm_rows(l.q, d.xn16, g.dim, T, d.q, g.n_head * g.hd, 0.0f, d.s);
        x3::gemm_rows(l.k, d.xn16, g.dim, T, d.k, g.n_kv * g.hd, 0.0f, d.s);
        x3::gemm_rows(l.v, d.xn16, g.dim, T, d.v, g.n_kv * g.hd, 0.0f, d.s);
        k::qk_norm_rope(d.q, d.k, d.v, l.qn1, l.kn1, d.pos, T, g.n_head, g.n_kv, g.hd, g.n_rot, inv_dev[(size_t) di],
                        g.eps, l.kc, l.vc, d.s, 0, l.kvq, l.kvh);
        pmark(d, kPAttnIn);
        const float one = 1.0f, zero = 0.0f;
        const int nq = g.ix_heads * g.ix_dim;
        // (Q8_0 projections: each decoded into wtmp first - the F32 values of an F32 upload, the same GEMM)
        if (l.wiq8 != nullptr) k::q8_0_f32(l.wiq8, (size_t) nq * g.dim, d.wtmp, d.s);
        CB(cublasSgemm(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, nq, T, g.dim, &one, l.wiq8 ? d.wtmp : l.wiq, g.dim, d.xn, g.dim,
                       &zero, d.iq, nq));
        if (l.wik8 != nullptr) k::q8_0_f32(l.wik8, (size_t) g.ix_dim * g.dim, d.wtmp, d.s);
        CB(cublasSgemm(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, g.ix_dim, T, g.dim, &one, l.wik8 ? d.wtmp : l.wik, g.dim, d.xn, g.dim, &zero,
                       d.ik, g.ix_dim));
        k::index_norm_rope(d.iq, d.ik, l.iqn1, l.ikn1, d.pos, T, g.ix_heads, g.ix_dim, g.n_rot, inv_dev[(size_t) di],
                           g.eps, l.icr, d.s);
        pmark(d, kPIxProj);
        const int nblk = pmax / g.blk + 1;
        k::block_scores(d.iq, l.icr, d.pos, T, g.ix_heads, nblk, g.blk, d.bs, d.s, T == 1 ? g.topk : 0);
        pmark(d, kPIndex);
        k::select_blocks(d.bs, d.pos, T, g.ix_heads, nblk, g.blk, g.topk, d.kept, d.s);
        pmark(d, kPIxSel);
        if (const char* dp = ::mm3::env("MM3_DUMP_KEPT")) {   // (debugging: the kept blocks, int32 records)
            std::vector<int> kh((size_t) g.ix_heads * T * g.topk);
            CK(cudaMemcpyAsync(kh.data(), d.kept, kh.size() * 4, cudaMemcpyDeviceToHost, d.s));
            CK(cudaStreamSynchronize(d.s));
            if (std::FILE* f = std::fopen(dp, li == 0 && cur_pos - T + 1 == 0 ? "wb" : "ab")) {
                const int hdr[5] = {li, cur_pos - T + 1, T, g.ix_heads, g.topk};
                std::fwrite(hdr, 4, 5, f);
                std::fwrite(kh.data(), 4, kh.size(), f);
                std::fclose(f);
            }
        }
        k::KvHost hs = l.kvh;
        if (d.kg_slots > 0 && (hs.ring > 0 || hs.split > 0)) {   // (the chunk's host blocks into VRAM once)
            hs.gq.kc = o.host_kv ? d.hgr[0] : d.kgr[0].ptr();
            hs.gq.vc = o.host_kv ? d.hgr[1] : d.kgr[1].ptr();
            hs.gq.ks = o.host_kv ? d.hgr[2] : d.kgr[2].ptr();
            hs.gq.vs = o.host_kv ? d.hgr[3] : d.kgr[3].ptr();
            k::kv_gather(d.kept, T, g.n_kv, g.topk, nblk, g.blk, pmax, hs, d.kg_map, d.kg_slots, d.kg_cnt, d.s);
            static int checks = ::mm3::env("MM3_KV_GATHER_CHECK") ? std::atoi(::mm3::env("MM3_KV_GATHER_CHECK")) : 0;
            if (checks > 0 && hs.gmap) {   // (debugging: the attention without the copy, compared bit for bit)
                --checks;
                const size_t n = (size_t) T * g.n_head * g.hd;
                float* ref = nullptr;
                CK(cudaMalloc(&ref, n * 4));
                k::sparse_attn(d.q, l.kc, l.vc, d.kept, d.pos, T, g.n_head, g.n_kv, g.topk, g.blk,
                               1.0f / std::sqrt((float) g.hd), ref, d.s, l.kvq, l.kvh);
                k::sparse_attn(d.q, l.kc, l.vc, d.kept, d.pos, T, g.n_head, g.n_kv, g.topk, g.blk,
                               1.0f / std::sqrt((float) g.hd), d.att, d.s, l.kvq, hs);
                std::vector<float> a(n), b(n);
                int used = 0;
                CK(cudaMemcpyAsync(a.data(), ref, n * 4, cudaMemcpyDeviceToHost, d.s));
                CK(cudaMemcpyAsync(b.data(), d.att, n * 4, cudaMemcpyDeviceToHost, d.s));
                CK(cudaMemcpyAsync(&used, d.kg_cnt, 4, cudaMemcpyDeviceToHost, d.s));
                CK(cudaStreamSynchronize(d.s));
                cudaFree(ref);
                std::fprintf(stderr, "saguaro mm3: kv gather check layer %d pos %d: %d host blocks copied (%d slots), %s\n",
                             li, pmax, used, d.kg_slots,
                             std::memcmp(a.data(), b.data(), n * 4) == 0 ? "BIT-IDENTICAL" : "DIFFERENT");
            }
        }
        k::sparse_attn(d.q, l.kc, l.vc, d.kept, d.pos, T, g.n_head, g.n_kv, g.topk, g.blk, 1.0f / std::sqrt((float) g.hd),
                       d.att, d.s, l.kvq, hs);
        pmark(d, kPAttn);
        k::to_f16(d.att, T, g.n_head * g.hd, g.n_head * g.hd, d.att16, g.n_head * g.hd, d.s);
        gemm_acc(l.o, d.att16, g.n_head * g.hd);   // h += attn Wo
        pmark(d, kPOGemm);
        // MLP
        k::rms(d.h, l.post1, T, g.dim, g.eps, d.xn, d.xn16, d.s);
        pmark(d, kPOut);
        if (!l.moe) {
            x3::gemm_rows(l.mg, d.xn16, g.dim, T, d.g, g.ff_dense, 0.0f, d.s);
            x3::gemm_rows(l.mu, d.xn16, g.dim, T, d.u, g.ff_dense, 0.0f, d.s);
            k::swigluoai(d.g, d.u, (size_t) T * g.ff_dense, g.alpha, g.limit, nullptr, d.h16, d.s);
            gemm_acc(l.md, d.h16, g.ff_dense);   // h += mlp
            pmark(d, kPDense);
            return true;
        }
        CB(cublasSgemm(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, g.n_exp, T, g.dim, &one, l.gate, g.dim, d.xn, g.dim, &zero,
                       d.logit, g.n_exp));
        k::route(d.logit, l.bias, T, g.n_exp, g.k_exp, d.top, d.w, d.s);
        pmark(d, kPRouter);
        // the shared expert into sh
        x3::gemm_rows(l.sg, d.xn16, g.dim, T, d.g, g.ff_shared, 0.0f, d.s);
        x3::gemm_rows(l.su, d.xn16, g.dim, T, d.u, g.ff_shared, 0.0f, d.s);
        k::swigluoai(d.g, d.u, (size_t) T * g.ff_shared, g.alpha, g.limit, nullptr, d.h16, d.s);
        x3::gemm_rows(l.sd, d.h16, g.ff_shared, T, d.sh, g.dim, 0.0f, d.s);
        pmark(d, kPRoute);
        CK(cudaMemcpyAsync(d.top_h, d.top, (size_t) T * g.k_exp * 4, cudaMemcpyDeviceToHost, d.s));
        CK(cudaStreamSynchronize(d.s));
        const std::vector<int> top(d.top_h, d.top_h + (size_t) T * g.k_exp);
        if (!routes_ok(top.data(), (int) top.size(), (size_t) li, err, &l, &d, T)) return false;
        for (int e : top) ++prof[(size_t) li * g.n_exp + e];
        st.profiled += (long) top.size();
        pmark(d, kPSync);
        if (!experts(l, d, T, top, err)) return false;
        if (abl_any(d, T)) {   // (--ablate: the MoE's write alone into out, projected, then added to h)
            k::moe_combine(nullptr, d.y, d.invrow, d.w, d.sh, T, g.k_exp, g.dim, g.scale, d.out, d.s);
            ablate(d, d.out, T);
            k::add(d.h, d.out, (size_t) T * g.dim, d.s);
        } else {
            k::moe_combine(d.h, d.y, d.invrow, d.w, d.sh, T, g.k_exp, g.dim, g.scale, d.out, d.s);
            std::swap(d.h, d.out);
        }
        pmark(d, kPExperts);
        return true;
    }

    // ---- graphs: a token's or a verify window's whole forward (its layers and the head's GEMV) captured once as a
    // CUDA / HIP graph and replayed - the same kernels with the same arguments, so the same bits, without a launch a
    // kernel from the host (Windows + AMD: ~2000 launches a token, each a host-side cost that left the GPU waiting).
    // Only where nothing in the forward needs the host: one GPU, every MoE layer host-free, the token kernels.  A
    // graph is keyed by its tokens, its head rows, the indexer's block count (the one argument that moves with the
    // position: every 128 tokens - a new capture then) and the residual stream's buffer (a prompt's MoE layers swap h
    // and out: a graph captured before a prompt would read the other one after it).  SAGUARO_MM3_GRAPH=0: no graphs
    // (--parallel: the key also holds the bound sequence - its caches are the graph's - and a forward_rows step's
    //  rows' sequences and block counts; graphs are dropped least recently used first, kGraphKeep kept)
    struct GraphEntry {
        cudaGraphExec_t exec = nullptr;
        long profiled = 0;   // (st.profiled's count of one replay: the capture's)
        long long used = 0;
    };
    std::map<std::vector<long long>, GraphEntry> graphs;
    long long graph_clock = 0;
    static constexpr size_t kGraphKeep = 12;
    bool graph_on = false;   // (load: the conditions above, and the setting)
    bool graph_ready(int T, int want) const {
        return graph_on && T <= kWin && o.fast_decode && (want == 0 || want <= kWin) && !pf.on;
    }
    void graphs_clear() {
        for (auto& kv : graphs)
            if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        graphs.clear();
    }
    template <class F>
    bool run_graph(int T, int want, F& body, std::string& err) {
        Dev& d = D[(size_t) 0];
        const bool rows = !rseq.empty();
        const int nblk = rows ? -1 : cur_pos / g.blk + 1;
        std::vector<long long> key{T, want, nblk, (long long) (uintptr_t) d.h, rows ? -1 : bound};
        for (size_t r = 0; r < rseq.size(); ++r) {
            key.push_back(rseq[r]);
            key.push_back(rpos[r] / g.blk + 1);
        }
        auto it = graphs.find(key);
        if (it == graphs.end()) {
            if (o.seqs <= 1) {   // (the graphs of other block counts are behind the position now: dropped)
                for (auto g2 = graphs.begin(); g2 != graphs.end();) {
                    if (g2->first[2] != nblk) {
                        cudaGraphExecDestroy(g2->second.exec);
                        g2 = graphs.erase(g2);
                    } else {
                        ++g2;
                    }
                }
            } else {   // (several conversations' positions: the least recently used beyond kGraphKeep)
                while (graphs.size() >= kGraphKeep) {
                    auto lru = graphs.begin();
                    for (auto g2 = graphs.begin(); g2 != graphs.end(); ++g2)
                        if (g2->second.used < lru->second.used) lru = g2;
                    cudaGraphExecDestroy(lru->second.exec);
                    graphs.erase(lru);
                }
            }
            const long p0 = st.profiled;
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            bool ok = cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            const bool ran = ok && body(true);
            const cudaError_t ee = cudaStreamEndCapture(d.s, &gr);   // (always: the stream leaves capture)
            ok = ok && ran && ee == cudaSuccess && gr != nullptr && cudaGraphInstantiate(&ex, gr, 0) == cudaSuccess;
            if (gr) cudaGraphDestroy(gr);
            const long added = st.profiled - p0;
            st.profiled = p0;
            if (!ok) {   // (nothing of the capture ran: the forward the usual way, and no graphs from now on)
                if (ex) cudaGraphExecDestroy(ex);
                cudaGetLastError();
                graph_on = false;
                info.push_back("NOTE: graphs off: a forward did not capture (" + (err.empty() ? std::string("CUDA") : err) +
                               ") - the kernels launched one by one");
                std::fprintf(stderr, "saguaro mm3: %s\n", info.back().c_str());
                err.clear();
                return body(false);
            }
            it = graphs.emplace(key, GraphEntry{ex, added}).first;
        }
        it->second.used = ++graph_clock;
        CK(cudaGraphLaunch(it->second.exec, d.s));
        st.profiled += it->second.profiled;
        return true;
    }

    // a forward's residual rows from GPU a's stream to b's (dst on b): b's stream waits on a's work there through an
    // event, the host goes on enqueueing (CUDA; HIP - whose queued work Windows submits only at a host wait - and
    // SAGUARO_MM3_HOP_EVENTS=0: the host waits for a's stream first, as before)
    bool hop_events = [] {
#if defined(MAYA_USE_HIP)
        return false;
#else
        const char* v = ::mm3::env("MM3_HOP_EVENTS");
        return v == nullptr || std::atoi(v) != 0;
#endif
    }();
    bool hop(Dev& a, Dev& b, size_t bytes, float* dst, std::string& err) {
        CK(cudaSetDevice(a.id));
        if (hop_events) {
            CK(cudaEventRecord(a.hop, a.s));
            CK(cudaSetDevice(b.id));
            CK(cudaStreamWaitEvent(b.s, a.hop, 0));
        } else {
            CK(cudaStreamSynchronize(a.s));
            CK(cudaSetDevice(b.id));
        }
        return copy_peer(dst, b, a.h, a, bytes, b.s, err);
    }
    // the copies between the GPUs (load: links.setup): every pair a tested peer copy - a plain device copy, one a graph
    // can hold; else each pair's own (mm3_link.cuh: a peer or driver copy on s, or through host memory - out on the
    // source's stream, in on the destination's)
    gpulink::Links links;
    bool p2p_all = false;
    bool copy_peer(void* dst, const Dev& db, const void* src, const Dev& sb, size_t bytes, cudaStream_t s,
                   std::string& err) {
        if (p2p_all) CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
        else if (!links.copy((int) (&sb - D.data()), sb.s, src, (int) (&db - D.data()), db.s, dst, bytes, s, err))
            return false;
        return true;
    }

    bool chunk(const int* ids, int T, int pos0, int want, float* logits, std::string& err) {
        const double tc = now();
        const bool ok = chunk_(ids, T, pos0, want, logits, err);
        if (T == 1) st.t_token += now() - tc;
        if (pf.on) {
            if (ok) pcollect(T == 1 ? 0 : T <= kWin && o.fast_decode ? 1 : 2, T, now() - tc);
            pf.used = 0;
        }
        return ok;
    }

    // the embeddings of T tokens (rows from the file: BF16, or a GGUF's block type dequantized as ggml does) -> F32 h
    bool embed(const int* ids, int T, float* h, std::string& err) const {
        const Tensor* emb = pk.get(P + "embed_tokens.weight");
        const uint16_t* e16 = (const uint16_t*) pk.data(*emb);
        for (int t = 0; t < T; ++t) {
            if (ids[t] < 0 || ids[t] >= g.vocab) {
                err = "token id " + std::to_string(ids[t]) + " outside the vocabulary";
                return false;
            }
            if (emb->dtype != "BF16") {
                if (!gg::host_row(emb->dtype, pk.data(*emb), g.dim, ids[t], &h[(size_t) t * g.dim])) {
                    err = "the token embedding's type " + emb->dtype + " is not read here";
                    return false;
                }
                continue;
            }
            const uint16_t* r = e16 + (size_t) ids[t] * g.dim;
            for (int i = 0; i < g.dim; ++i) {
                const uint32_t u = (uint32_t) r[i] << 16;
                std::memcpy(&h[(size_t) t * g.dim + i], &u, 4);
            }
        }
        return true;
    }

    // ---- --parallel on a layer split: the GPUs as a pipeline (Model::pipe_tick).  A group - one token of each of its
    // conversations, as forward_rows' rows - enters the first GPU's layers while the groups before it run the later
    // GPUs'.  A tick runs each GPU's group through that GPU's layers, one layer of each GPU in turn (the oldest group
    // first): a GPU's wait for its routing on the host leaves the others running what is queued; then the last GPU's
    // group's logits are read and every other group moves one GPU on.  Each row the same bits as forward_rows' (the
    // window kernels, its attention on the token path's calls over its own cache).
    struct PGroup {
        int tag = -1;   // (-1: no group)
        std::vector<int> ids, seq, pos;
    };
    std::vector<int> stage_dev;          // the GPUs holding layers, in layer order
    std::vector<PGroup> pst;             // the group at each stage
    std::deque<std::pair<int, std::vector<float>>> pout;   // finished groups: tag, logits [rows][vocab]
    int pipe_busy() const {
        int n = 0;
        for (const PGroup& q : pst) n += q.tag >= 0;
        return n;
    }
    void pipe_drop() {
        for (PGroup& q : pst) q.tag = -1;
        pout.clear();
        for (Dev& d : D) {
            cudaSetDevice(d.id);
            cudaStreamSynchronize(d.s);
        }
        cudaGetLastError();
    }
    bool pipe_tick(const int* ids, const int* sq, const int* ps, int R, int tag, std::string& err) {
        const int S = (int) stage_dev.size();
        if (pst.size() != (size_t) S) pst.assign((size_t) S, PGroup{});
        if (R > 0) {
            if (pst[0].tag >= 0 || R > kWin || tag < 0) {
                err = "pipe_tick: the first GPU is not free, or a group of " + std::to_string(R) + " rows";
                return false;
            }
            for (int r = 0; r < R; ++r) {   // (a sequence in one row of one group at most)
                bool clash = sq[r] < 0 || sq[r] >= (int) L[0].sk.size() || std::find(sq, sq + r, sq[r]) != sq + r ||
                             ps[r] + 1 > o.max_ctx;
                for (const PGroup& q : pst)
                    if (q.tag >= 0 && std::find(q.seq.begin(), q.seq.end(), sq[r]) != q.seq.end()) clash = true;
                if (clash) {
                    err = "pipe_tick: sequence " + std::to_string(sq[r]) + " at " + std::to_string(ps[r]) +
                          ": busy, out of range or past the context";
                    return false;
                }
            }
            PGroup& q = pst[0];
            q.tag = tag;
            q.ids.assign(ids, ids + R);
            q.seq.assign(sq, sq + R);
            q.pos.assign(ps, ps + R);
            Dev& d0 = D[(size_t) stage_dev[0]];
            if (!embed(ids, R, d0.emb_h, err)) {
                q.tag = -1;
                return false;
            }
            CK(cudaSetDevice(d0.id));
            CK(cudaMemcpyAsync(d0.h, d0.emb_h, (size_t) R * g.dim * 4, cudaMemcpyHostToDevice, d0.s));
        }
        ++fwd;
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            refresh_slots(d);
        }
        for (int s = 0; s < S; ++s) {   // (each GPU's positions: its group's)
            const PGroup& q = pst[(size_t) s];
            if (q.tag < 0) continue;
            Dev& d = D[(size_t) stage_dev[(size_t) s]];
            for (size_t r = 0; r < q.pos.size(); ++r) d.pos_h[r] = q.pos[r];
            CK(cudaSetDevice(d.id));
            CK(cudaMemcpyAsync(d.pos, d.pos_h, q.pos.size() * 4, cudaMemcpyHostToDevice, d.s));
        }
        // (each GPU's turn: the second half of its last layer - the wait for its routing, its experts - then the first
        //  half of its next one, so the GPU has that queued while the host turns to the others)
        std::vector<size_t> at((size_t) S, 0);
        std::vector<int> pend((size_t) S, -1);
        bool ok = true;
        for (bool more = true; more && ok;) {
            more = false;
            for (int s = S - 1; s >= 0 && ok; --s) {
                const PGroup& q = pst[(size_t) s];
                Dev& d = D[(size_t) stage_dev[(size_t) s]];
                if (q.tag < 0) continue;
                rseq = q.seq;
                rpos = q.pos;
                cur_pos = *std::max_element(rpos.begin(), rpos.end());
                const int R = (int) q.seq.size();
                ok = cudaSetDevice(d.id) == cudaSuccess;
                if (ok && pend[(size_t) s] >= 0) {
                    ok = window_post(L[(size_t) pend[(size_t) s]], d, R, err);
                    pend[(size_t) s] = -1;
                    more = true;
                }
                if (ok && at[(size_t) s] < d.layers.size()) {
                    Layer& l = L[(size_t) d.layers[at[(size_t) s]++]];
                    ok = window_pre(l, d, l.dev, R, err);
                    if (l.moe) pend[(size_t) s] = (int) (&l - L.data());
                    more = true;
                }
                k::submit(d.s);
            }
        }
        rseq.clear();
        rpos.clear();
        if (!ok) {
            if (err.empty()) err = "pipe_tick: a layer failed";
            return false;
        }
        const PGroup& last = pst[(size_t) S - 1];
        const int RL = last.tag >= 0 ? (int) last.seq.size() : 0;
        Dev& hd = D[(size_t) head_dev];
        if (RL > 0) {   // (the last GPU's group: the head's GEMV, as a token's)
            CK(cudaSetDevice(hd.id));
            k::rms(hd.h, norm1, RL, g.dim, g.eps, hd.xn, hd.xn16, hd.s);
            const int cols = std::max(1, x3::mv_cols(head));
            for (int c0 = 0; c0 < RL; c0 += cols) {
                x3::MvJob j;
                j.m = &head;
                j.xf = hd.xn + (size_t) c0 * g.dim;
                j.y = hd.lg + (size_t) c0 * g.vocab;
                j.ncol = std::min(cols, RL - c0);
                j.xf_cs = (size_t) g.dim;
                j.y_cs = (size_t) g.vocab;
                if (!x3::mv(&j, 1, hd.s)) {
                    err = "mv head";
                    return false;
                }
            }
            CK(cudaMemcpyAsync(hd.lg_h, hd.lg, (size_t) RL * g.vocab * 4, cudaMemcpyDeviceToHost, hd.s));
        }
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            CK(cudaStreamSynchronize(d.s));
        }
        if (const int e = x3::launch_errors()) {
            err = "EXL3 launch errors: " + std::to_string(e);
            return false;
        }
        for (Dev& d : D)
            if (!d.promo_q.empty()) {
                CK(cudaSetDevice(d.id));
                issue_promotions(d);
            }
        if (RL > 0) {
            pout.emplace_back(last.tag, std::vector<float>(hd.lg_h, hd.lg_h + (size_t) RL * g.vocab));
            pst[(size_t) S - 1].tag = -1;
        }
        for (int s = S - 2; s >= 0; --s) {   // (the others one GPU on, the later ones first: each one's room is free)
            PGroup& q = pst[(size_t) s];
            if (q.tag < 0) continue;
            Dev& a = D[(size_t) stage_dev[(size_t) s]];
            Dev& b = D[(size_t) stage_dev[(size_t) s + 1]];
            CK(cudaSetDevice(b.id));
            if (!copy_peer(b.h, b, a.h, a, q.seq.size() * (size_t) g.dim * 4, b.s, err)) return false;
            CK(cudaStreamSynchronize(b.s));
            std::swap(pst[(size_t) s + 1], q);
            q.tag = -1;
        }
        return true;
    }

    bool chunk_(const int* ids, int T, int pos0, int want, float* logits, std::string& err) {
        ++fwd;
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            refresh_slots(d);
        }
        const bool rows = !rseq.empty();   // (forward_rows: row t is sequence rseq[t]'s token at rpos[t])
        cur_pos = rows ? *std::max_element(rpos.begin(), rpos.end()) : pos0 + T - 1;
        if ((rows ? cur_pos + 1 : pos0 + T) > o.max_ctx) {
            err = "the context is full (" + std::to_string(o.max_ctx) + ")";
            return false;
        }
        float* h = D[(size_t) L[0].dev].emb_h;   // (pinned: the previous forward's copy of it is done - it waited)
        if (!embed(ids, T, h, err)) return false;
        for (const Model::Image& im : imgs) {   // (a picture's image tokens: its rows)
            if (rows) break;   // (the pictures are the bound sequence's prompt's)
            const int n = (int) (im.rows.size() / (size_t) g.dim);
            for (int q = std::max(im.start, pos0); q < std::min(im.start + n, pos0 + T); ++q)
                std::memcpy(&h[(size_t) (q - pos0) * g.dim], im.rows.data() + (size_t) (q - im.start) * g.dim,
                            (size_t) g.dim * 4);
        }
        for (Dev& d : D) {
            for (int t = 0; t < T; ++t) d.pos_h[t] = rows ? rpos[(size_t) t] : pos0 + t;
            CK(cudaSetDevice(d.id));
            CK(cudaMemcpyAsync(d.pos, d.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, d.s));
        }
        int cur = L[0].dev;
        CK(cudaSetDevice(D[(size_t) cur].id));
        CK(cudaMemcpyAsync(D[(size_t) cur].h, h, (size_t) T * g.dim * 4, cudaMemcpyHostToDevice, D[(size_t) cur].s));
        pmark(D[(size_t) cur], kPAttnIn);   // (SAGUARO_MM3_PROF: the forward's start)
        // a token's or a verify window's rows through the head's GEMV (the same bits for each row), else the prompt's
        // head below
        const bool fast_head = want > 0 && want <= kWin && o.fast_decode;
        // the layers (and a fast head's GEMV): enqueued as they come, or (cap) captured into a graph
        auto body = [&](bool cap) -> bool {
            for (int li = 0; li < g.n_layers; ++li) {
                const int dv = L[(size_t) li].dev;
                if (dv != cur) {
                    if (!hop(D[(size_t) cur], D[(size_t) dv], (size_t) T * g.dim * 4, D[(size_t) dv].h, err)) return false;
                    cur = dv;
                }
                CK(cudaSetDevice(D[(size_t) dv].id));
                if (!layer(li, T, pos0 + T - 1, err)) return false;
                if (!cap && T > kWin)   // (int-134: a prompt chunk's live read beat between the layers, read_layers.hpp)
                    maya::program::read_layers::tick(0, pos0, li + 1, g.n_layers, T);
                // (a token's or a window's layer: Windows + AMD start its queued work now - a host-free layer has no
                //  wait of its own that would, so the GPU runs this layer while the host enqueues the next)
                if (!cap && T <= kWin && o.fast_decode) k::submit(D[(size_t) dv].s);
                if (draftm && tap_of[(size_t) li] >= 0) {   // (the draft's context: this layer's output rows)
                    Dev& a = D[(size_t) dv];
                    Dev& hd = D[(size_t) head_dev];
                    float* dst = taps + (size_t) tap_of[(size_t) li] * T * g.dim;
                    if (dv == head_dev)
                        CK(cudaMemcpyAsync(dst, a.h, (size_t) T * g.dim * 4, cudaMemcpyDeviceToDevice, a.s));
                    else if (!copy_peer(dst, hd, a.h, a, (size_t) T * g.dim * 4, a.s, err))
                        return false;
                }
                if (const char* dp = ::mm3::env("MM3_DUMP_HS")) {   // (debugging: every layer's residual stream, F32 rows)
                    std::vector<float> hh((size_t) T * g.dim);
                    CK(cudaMemcpyAsync(hh.data(), D[(size_t) dv].h, hh.size() * 4, cudaMemcpyDeviceToHost,
                                       D[(size_t) dv].s));
                    CK(cudaStreamSynchronize(D[(size_t) dv].s));
                    if (std::FILE* f = std::fopen(dp, li == 0 && pos0 == 0 ? "wb" : "ab")) {
                        std::fwrite(hh.data(), 4, hh.size(), f);
                        std::fclose(f);
                    }
                }
                if (o.verbose) {
                    CK(cudaStreamSynchronize(D[(size_t) dv].s));
                    const int e = x3::launch_errors();
                    if (e) {
                        err = "EXL3 launch errors: " + std::to_string(e);
                        return false;
                    }
                }
            }
            if (want <= 0) return true;
            Dev& a = D[(size_t) cur];
            Dev& hd = D[(size_t) head_dev];
            if (cur != head_dev &&   // (the last layer on another GPU: its rows across; on the head's GPU stream order holds)
                !hop(a, hd, (size_t) T * g.dim * 4, hd.h, err))
                return false;
            CK(cudaSetDevice(hd.id));
            const float* last = hd.h + (size_t) (T - want) * g.dim;
            k::rms(last, norm1, want, g.dim, g.eps, hd.xn, hd.xn16, hd.s);
            if (fast_head) {
                const int cols = std::max(1, x3::mv_cols(head));   // (the split partials' scratch: ~5 rows a pass)
                for (int c0 = 0; c0 < want; c0 += cols) {
                    x3::MvJob j;
                    j.m = &head;
                    j.xf = hd.xn + (size_t) c0 * g.dim;
                    j.y = hd.lg + (size_t) c0 * g.vocab;
                    j.ncol = std::min(cols, want - c0);
                    j.xf_cs = (size_t) g.dim;
                    j.y_cs = (size_t) g.vocab;
                    if (!x3::mv(&j, 1, hd.s)) {
                        err = "mv head";
                        return false;
                    }
                }
            }
            return true;
        };
        if (!(graph_ready(T, want) ? run_graph(T, want, body, err) : body(false))) return false;
        if (want > 0) {
            Dev& hd = D[(size_t) head_dev];
            CK(cudaSetDevice(hd.id));
            if (fast_head) {
                pmark(hd, kPHead);
                CK(cudaMemcpyAsync(hd.lg_h, hd.lg, (size_t) want * g.vocab * 4, cudaMemcpyDeviceToHost, hd.s));
                CK(cudaStreamSynchronize(hd.s));
                std::memcpy(logits, hd.lg_h, (size_t) want * g.vocab * 4);
                want = 0;
            }
            // the head's output kHeadRows rows at a time
            for (int r0 = 0; r0 < want; r0 += kHeadRows) {
                const int nr = std::min<int>(kHeadRows, want - r0);
                x3::gemm_rows(head, hd.xn16 + (size_t) r0 * g.dim, g.dim, nr, hd.lg, g.vocab, 0.0f, hd.s);
                CK(cudaMemcpyAsync(hd.lg_h, hd.lg, (size_t) nr * g.vocab * 4, cudaMemcpyDeviceToHost, hd.s));
                CK(cudaStreamSynchronize(hd.s));
                std::memcpy(logits + (size_t) r0 * g.vocab, hd.lg_h, (size_t) nr * g.vocab * 4);
            }
            if (want > 0) pmark(hd, kPHead);
        }
        for (Dev& d : D) {
            CK(cudaSetDevice(d.id));
            CK(cudaStreamSynchronize(d.s));
        }
        const int e = x3::launch_errors();
        if (e) {
            err = "EXL3 launch errors: " + std::to_string(e);
            return false;
        }
        for (Dev& d : D)
            if (!d.promo_q.empty()) {
                CK(cudaSetDevice(d.id));
                issue_promotions(d);
            }
        if (draftm && !rows) {
            CK(cudaSetDevice(D[(size_t) head_dev].id));
            if (!draftm->context(taps, T, pos0, err)) return false;
            pmark(D[(size_t) head_dev], kPDraft);
        }
        return true;
    }
};

Model::Model() : p(new Impl) {}
Model::~Model() {
    delete tpe;
    delete p;
}
bool Model::load(const Options& o_in, std::string& err) {
    Options o = o_in;
    if (o.gpus.empty()) {   // (no --gpus: the GPUs this engine runs on - compute capability 7.0 or newer; a display card
                            //  beside them, e.g. a Quadro P400, is left out with a NOTE)
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
            err = "no CUDA device";
            return false;
        }
        std::vector<std::string> skipped;
        for (int i = 0; i < n; ++i) {
            cudaDeviceProp pr{};
            if (cudaGetDeviceProperties(&pr, i) != cudaSuccess) continue;
            if (pr.major * 10 + pr.minor >= 70) o.gpus.push_back(i);
            else skipped.push_back("CUDA" + std::to_string(i) + " (" + pr.name + ", sm_" + std::to_string(pr.major) +
                                   std::to_string(pr.minor) + ")");
        }
        if (o.gpus.empty()) {
            err = "no GPU of compute capability 7.0 or newer (MiniMax-M3.1's engine needs a V100 or newer)";
            return false;
        }
        for (const auto& s : skipped)
            std::fprintf(stderr, "saguaro mm3: NOTE: %s left out - compute capability below 7.0 (--gpus to choose)\n",
                         s.c_str());
    }
    // the prefill calibration of this PC (maya-mm3 --calibrate-prefill, the setup's calibration step): its chunk and
    // GEMM backend, where --chunk / --prefill-gemm do not choose; none: the engine's defaults, with a NOTE
    p->tkey = tune_key_of(o.gpus);
    p->tfile = o.prefill_tune.empty() ? o.pack + "/prefill-tune.txt" : o.prefill_tune;
    std::string tuned;
    bool other_calibration = false;   // (a line of another key on file: another GPU list, runtime or driver)
    if (o.tune && o.tp <= 0) {
        std::ifstream f(p->tfile);
        for (std::string line; std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            if (line.compare(0, tab, p->tkey) != 0) {
                if (line.compare(0, 14, "mm3-prefill-1|") == 0) other_calibration = true;
                continue;
            }
            std::istringstream is(line.substr(tab + 1));
            for (std::string kv; is >> kv;) {
                const size_t eq = kv.find('=');
                if (eq == std::string::npos) continue;
                const std::string k = kv.substr(0, eq);
                const int v = std::atoi(kv.c_str() + eq + 1);
                if (k == "chunk" && !o.chunk_given && v >= 64 && v <= 16384) o.chunk = v;
                else if (k == "gemm" && o.prefill_gemm < 0) o.prefill_gemm = v;
            }
            tuned = line.substr(tab + 1);
        }
    }
    if (o.tp > 0 && o.seqs > 1) {   // (--parallel: the layer split's batched steps - the tensor-parallel path runs one)
        Options o2 = o;
        o2.tp = 0;
        const bool ok = load(o2, err);
        p->info.insert(p->info.begin(), "NOTE: --tp " + std::to_string(o.tp) + " with --parallel " +
                                            std::to_string(o.seqs) + ": the layer split instead (the tensor-parallel "
                                            "path runs one conversation at a time)");
        return ok;
    }
    if (o.tp > 0) {   // (a GGUF pack: the layer split - the tensor-parallel path splits EXL3 matrices only)
        bool gg_pack = false;
        std::ifstream f(o.pack + "/mm3.txt");
        for (std::string line; std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            gg_pack = gg_pack || line == "format gguf";
        }
        if (gg_pack) {
            Options o2 = o;
            o2.tp = 0;
            const bool ok = p->load(o2, err);
            p->info.insert(p->info.begin(), "NOTE: --tp " + std::to_string(o.tp) + ": not with a GGUF pack - the layer "
                                            "split instead");
            return ok;
        }
    }
    if (o.tp > 0 && !o.ablate.empty() && !o.ablate_default) {
        // (--ablate-default off - the server's per-request switch: the tensor-parallel path the user picked stays, the
        //  direction is not loaded - no INFO ablate, so the page says the switch is not there with --tp)
        Options o2 = o;
        o2.ablate.clear();
        const bool ok = load(o2, err);
        p->info.insert(p->info.begin(), "NOTE: --tp " + std::to_string(o.tp) + ": no --ablate (the tensor-parallel "
                                        "path does not project; the layer split does)");
        return ok;
    }
    if (o.tp > 0 && !o.ablate.empty()) {   // (--ablate: the layer split's residual writes - not the host's sums)
        Options o2 = o;
        o2.tp = 0;
        const bool ok = load(o2, err);   // (as --parallel's: the layer split's prefill calibration read)
        p->info.insert(p->info.begin(), "NOTE: --tp " + std::to_string(o.tp) + " with --ablate: the layer split "
                                        "instead (the tensor-parallel path does not project)");
        return ok;
    }
#if defined(_WIN32)
    // Windows: the tensor-parallel path's host waits on the GPUs' counters depend on its launches being submitted as
    // they are enqueued, which the WDDM driver batches - the layer split there (SAGUARO_MM3_TP_WINDOWS=1: try it anyway)
    if (o.tp > 0 && !(std::getenv("SAGUARO_MM3_TP_WINDOWS") && std::atoi(std::getenv("SAGUARO_MM3_TP_WINDOWS")) != 0)) {
        Options o2 = o;
        o2.tp = 0;
        const bool ok = p->load(o2, err);
        p->info.insert(p->info.begin(), "--tp " + std::to_string(o.tp) + ": not on Windows - the layer split instead");
        return ok;
    }
#endif
    if (o.tp > 0) {
        tpe = new TpEngine;
        if (tpe->load(o, err)) return true;
        // (the tensor-parallel path does not fit this PC - its memory, its GPUs: the layer split instead, which sizes
        //  itself to the memory, with a NOTE; its own error when that does not load either)
        const std::string why = err;
        delete tpe;   // (frees its GPU memory and pinned pool first)
        tpe = nullptr;
        Options o2 = o;
        o2.tp = 0;
        err.clear();
        std::fprintf(stderr, "saguaro mm3: --tp %d did not load (%s): the layer split instead\n", o.tp, why.c_str());
        if (!p->load(o2, err)) {
            err = "--tp " + std::to_string(o.tp) + ": " + why + "; the layer split: " + err;
            return false;
        }
        p->info.insert(p->info.begin(), "NOTE: --tp " + std::to_string(o.tp) + " did not fit (" + why +
                                            "): the layer split instead");
        return true;
    }
    if (!p->load(o, err)) return false;
    if (!tuned.empty())
        p->info.push_back("prefill: this PC's calibration (" + p->tfile + "): chunk " + std::to_string(p->o.chunk) +
                          (p->gguf ? std::string(", ") + (gg::gemm_backend() == 1 ? "hipBLASLt" : "BLAS") + " GEMMs" : ""));
    else if (o.tune && o.tp <= 0)
        p->info.push_back("NOTE: prefill not calibrated on this PC (./saguaro.sh --calibrate measures it): chunk " +
                          std::to_string(p->o.chunk) +
                          (other_calibration ? std::string("; ") + p->tfile + " holds a calibration of other GPUs, "
                                               "another GPU list or another runtime / driver: run it again for this setup"
                                             : std::string()));
    return true;
}
bool Model::state_ok() const {
    // (M2: the cache layout is not asked - the streamed rows are taken from the host copy the ring streams
    //  from, the resident ones (--kv-streaming off, and every --parallel conversation) from the VRAM caches;
    //  the .bin's rows are the same bytes either way.  bl4: the drafter is not asked either - its ring rows
    //  ride the file's trailing "dspark" section.  bl5: nor is the tensor-parallel engine - its caches live
    //  in mm3_tp.cu's body, and its state_save / state_load gather the members' head shards into the same
    //  rows; state_id forwards there too, so the folder's identity says nothing about which path wrote it)
    return (tpe != nullptr || !p->L.empty()) && mm3::state_ok_rule();
}
std::string Model::state_refusal() const {   // (asked where state_ok() said no: no engine says no now - bl5)
    return mm3::state_refusal_note();
}
std::string Model::state_id() const {
    if (tpe)   // (bl5: the tensor-parallel path's caches - the same string a layer-split run of the same
               //  pack and cache formats writes, so the two restore each other's files; mm3_tp.cu)
        return tpe->state_id();
    const auto& g = p->g;
    return "mm3-state-1 layers=" + std::to_string(g.n_layers) + " kv=" + std::to_string(g.n_kv) + " ix=" +
           std::to_string(g.ix_dim) + " kf=" + std::to_string(p->o.kv_k) + " vf=" + std::to_string(p->o.kv_v) +
           " rot=" + std::to_string(p->o.kv_rot ? 1 : 0);
}
namespace {
// one cache array's rows [0, n) (row bytes rb) of the host copy to / from f
bool rows_io(std::FILE* f, uint8_t* host, size_t n, size_t rb, bool save, size_t skip = 0) {
    const size_t b = n * rb;
    if (b == 0) return true;
    if (save) return std::fwrite(host, 1, b, f) == b;
    return std::fread(host, 1, b, f) == b && (skip == 0 || os::seek_cur(f, (uint64_t) (skip * rb)) == 0);
}
// (M2, the resident layout) the same for a VRAM cache array, position-chunked through `scratch`: the file's
// rows of one array stay contiguous, the bus carries one chunk at a time - a conversation of 262K positions
// is never held whole in host RAM here (the streamed layout's host copy already lives there; this one does not)
constexpr size_t kStateChunk = 4096;
bool rows_io_dev(std::FILE* f, uint8_t* dev, size_t n, size_t rb, bool save, size_t skip, uint8_t* scratch) {
    const size_t b = n * rb;
    if (b == 0) return true;
    for (size_t a = 0; a < n; a += kStateChunk) {
        const size_t m = std::min(kStateChunk, n - a);
        if (save) {
            if (cudaMemcpy(scratch, dev + a * rb, m * rb, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            if (std::fwrite(scratch, 1, m * rb, f) != m * rb) return false;
        } else {
            if (std::fread(scratch, 1, m * rb, f) != m * rb) return false;
            if (cudaMemcpy(dev + a * rb, scratch, m * rb, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
    }
    return save || skip == 0 || os::seek_cur(f, (uint64_t) (skip * rb)) == 0;
}
}  // namespace
bool Model::state_save(int n, std::FILE* f, std::string& err) {
    if (tpe)   // (bl5: --tp's caches live in TpEngine's body - p was never loaded, so its settings are not
               //  this run's to check; the members' head shards are gathered into the same rows there)
        return tpe->state_save(n, f, err);
    if (!state_ok() || n <= 0 || n > p->o.max_ctx) {
        err = "saved conversations: not with this model's settings";
        return false;
    }
    auto& I = *p;
    for (auto& d : I.D) {
        cudaSetDevice(d.id);
        cudaDeviceSynchronize();
    }
    const int H = I.g.n_kv;
    I.ic_scratch.resize((size_t) n * I.g.ix_dim);   // (grown once and kept: a park does not allocate it afresh)
    uint16_t* ic = I.ic_scratch.data();
    const size_t icn = I.ic_scratch.size();
    const auto& rw = I.state_rows();
    const size_t maxrb = std::max(std::max(rw.kcb, rw.ksb), std::max(rw.vcb, rw.vsb));
    if (I.kv_scratch.size() < kStateChunk * maxrb) I.kv_scratch.resize(kStateChunk * maxrb);
    for (auto& l : I.L) {
        const size_t kcb = k::kv_code_bytes(I.o.kv_k) * H, ksb = k::kv_scale_bytes(I.o.kv_k) * H;
        const size_t vcb = k::kv_code_bytes(I.o.kv_v) * H, vsb = k::kv_scale_bytes(I.o.kv_v) * H;
        if (l.kvh.ring > 0) {
            // (the streamed layout: every position in the host copy the ring streams from - as the file's rows)
            const auto& q = l.kvh.q;
            uint8_t* kc = I.o.kv_k == k::kKvBf16 ? (uint8_t*) l.kvh.kc : q.kc;
            uint8_t* vc = I.o.kv_v == k::kKvBf16 ? (uint8_t*) l.kvh.vc : q.vc;
            if (!rows_io(f, kc, (size_t) n, kcb, true) || (ksb && !rows_io(f, q.ks, (size_t) n, ksb, true)) ||
                !rows_io(f, vc, (size_t) n, vcb, true) || (vsb && !rows_io(f, q.vs, (size_t) n, vsb, true))) {
                err = "saved conversations: a write failed";
                return false;
            }
        } else {
            // (M2, the resident layout: the bound conversation's VRAM caches (bind() ran) - the same rows in
            //  the same order, out of device memory; --parallel saves each sequence's own cache this way)
            cudaSetDevice(I.D[(size_t) l.dev].id);
            uint8_t* kc = I.o.kv_k == k::kKvBf16 ? (uint8_t*) l.kc : l.kvq.kc;
            uint8_t* vc = I.o.kv_v == k::kKvBf16 ? (uint8_t*) l.vc : l.kvq.vc;
            if (!rows_io_dev(f, kc, (size_t) n, kcb, true, 0, I.kv_scratch.data()) ||
                (ksb && !rows_io_dev(f, l.kvq.ks, (size_t) n, ksb, true, 0, I.kv_scratch.data())) ||
                !rows_io_dev(f, vc, (size_t) n, vcb, true, 0, I.kv_scratch.data()) ||
                (vsb && !rows_io_dev(f, l.kvq.vs, (size_t) n, vsb, true, 0, I.kv_scratch.data()))) {
                err = "saved conversations: a cache row did not come out of VRAM";
                return false;
            }
        }
        cudaSetDevice(I.D[(size_t) l.dev].id);
        const size_t nv = (size_t) std::min(n, l.icr.rv) * I.g.ix_dim;   // (tiered: the rest from the host tier)
        if (nv < icn) std::memcpy(ic + nv, l.icr.h + nv, (icn - nv) * 2);
        if (cudaMemcpy(ic, l.ic, nv * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
            std::fwrite(ic, 2, icn, f) != icn) {
            err = "saved conversations: the index keys not written";
            return false;
        }
    }
    if (I.draftm) {   // (bl4) the trailing "dspark" section: the drafter's ring rows for the last
                      // min(n, window) positions - the same bytes park_begin stages into a park image
        if (!I.draftm->state_save(n, f, err)) {
            err = "saved conversations: " + err;
            return false;
        }
    }
    return true;
}
bool Model::state_load(int n, std::FILE* f, std::string& err, int n_file) {
    if (tpe)   // (bl5: --tp's caches live in TpEngine's body - the file's full rows are scattered back
               //  into the members' head shards there; p was never loaded, so its settings are not checked)
        return tpe->state_load(n, f, err, n_file);
    if (n_file < n) n_file = n;
    const size_t sk = (size_t) (n_file - n);   // (the file's rows past the n read: skipped)
    if (!state_ok() || n <= 0 || n > p->o.max_ctx) {
        err = "saved conversations: not with this model's settings";
        return false;
    }
    auto& I = *p;
    if (!I.ctx_ensure(I.bound, n, true, err)) return false;
    for (auto& d : I.D) {
        cudaSetDevice(d.id);
        cudaDeviceSynchronize();
    }
    const int H = I.g.n_kv;
    I.ic_scratch.resize((size_t) n * I.g.ix_dim);   // (the same grown-once scratch the park path uses)
    uint16_t* ic = I.ic_scratch.data();
    const size_t icn = I.ic_scratch.size();
    const auto& rw = I.state_rows();
    const size_t maxrb = std::max(std::max(rw.kcb, rw.ksb), std::max(rw.vcb, rw.vsb));
    if (I.kv_scratch.size() < kStateChunk * maxrb) I.kv_scratch.resize(kStateChunk * maxrb);
    for (auto& l : I.L) {
        const size_t kcb = k::kv_code_bytes(I.o.kv_k) * H, ksb = k::kv_scale_bytes(I.o.kv_k) * H;
        const size_t vcb = k::kv_code_bytes(I.o.kv_v) * H, vsb = k::kv_scale_bytes(I.o.kv_v) * H;
        if (l.kvh.ring > 0) {
            // (the streamed layout: the rows land in the host copy and the ring behind it; the file is read
            //  in the same order and with the same bytes as the resident layout below reads it into VRAM)
            auto& q = l.kvh.q;
            uint8_t* kc = I.o.kv_k == k::kKvBf16 ? (uint8_t*) l.kvh.kc : q.kc;
            uint8_t* vc = I.o.kv_v == k::kKvBf16 ? (uint8_t*) l.kvh.vc : q.vc;
            if (!rows_io(f, kc, (size_t) n, kcb, false, sk) || (ksb && !rows_io(f, q.ks, (size_t) n, ksb, false, sk)) ||
                !rows_io(f, vc, (size_t) n, vcb, false, sk) || (vsb && !rows_io(f, q.vs, (size_t) n, vsb, false, sk))) {
                err = "saved conversations: a read failed";
                return false;
            }
        } else {
            // (M2, the resident layout: straight into the bound conversation's VRAM caches - the rows land at
            //  their positions and the forwards read them there.  Rows past n keep whatever an earlier
            //  conversation left: no read reaches above the length the restored state says)
            cudaSetDevice(I.D[(size_t) l.dev].id);
            uint8_t* kc = I.o.kv_k == k::kKvBf16 ? (uint8_t*) l.kc : l.kvq.kc;
            uint8_t* vc = I.o.kv_v == k::kKvBf16 ? (uint8_t*) l.vc : l.kvq.vc;
            if (!rows_io_dev(f, kc, (size_t) n, kcb, false, sk, I.kv_scratch.data()) ||
                (ksb && !rows_io_dev(f, l.kvq.ks, (size_t) n, ksb, false, sk, I.kv_scratch.data())) ||
                !rows_io_dev(f, vc, (size_t) n, vcb, false, sk, I.kv_scratch.data()) ||
                (vsb && !rows_io_dev(f, l.kvq.vs, (size_t) n, vsb, false, sk, I.kv_scratch.data()))) {
                err = "saved conversations: a read failed";
                return false;
            }
        }
        if (std::fread(ic, 2, icn, f) != icn ||
            (sk && os::seek_cur(f, (uint64_t) (sk * (size_t) I.g.ix_dim * 2)) != 0)) {
            err = "saved conversations: a read failed";
            return false;
        }
        Dev& d = I.D[(size_t) l.dev];
        cudaSetDevice(d.id);
        const size_t nv = (size_t) std::min(n, l.icr.rv) * I.g.ix_dim;
        if (nv < icn) std::memcpy(l.icr.h + nv, ic + nv, (icn - nv) * 2);
        if (cudaMemcpy(l.ic, ic, nv * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "saved conversations: the index keys not uploaded";
            return false;
        }
        k::ic_bounds_all(l.icr, n, d.s);   // (tiered: the blocks' bounds from the rows read back)
        cudaStreamSynchronize(d.s);
        if (l.kvh.ring <= 0) continue;   // (the resident layout has no ring to fill: the rows are where they live)
        auto& q = l.kvh.q;
        // the VRAM ring: the last positions' rows, every other row's tag none
        const int R = l.kvh.ring;
        I.tag_scratch.assign((size_t) R, -1);   // (grown once and kept, like the index keys' scratch)
        int* tag = I.tag_scratch.data();
        const int p0 = std::max(0, n - R);
        uint8_t* vk = I.o.kv_k == k::kKvBf16 ? (uint8_t*) l.kc : l.kvq.kc;
        uint8_t* vv = I.o.kv_v == k::kKvBf16 ? (uint8_t*) l.vc : l.kvq.vc;
        const uint8_t* hc = I.o.kv_k == k::kKvBf16 ? (const uint8_t*) l.kvh.kc : q.kc;
        const uint8_t* hv = I.o.kv_v == k::kKvBf16 ? (const uint8_t*) l.kvh.vc : q.vc;
        for (int a = p0; a < n;) {
            const int r = a % R, m = std::min(n - a, R - r);   // (a run of positions to the ring's end)
            struct Arr { uint8_t* dst; const uint8_t* src; size_t rb; };
            const Arr arrs[4] = {{vk, hc, kcb}, {l.kvq.ks, q.ks, ksb}, {vv, hv, vcb}, {l.kvq.vs, q.vs, vsb}};
            for (const Arr& x : arrs)
                if (x.rb && x.dst && cudaMemcpy(x.dst + (size_t) r * x.rb, x.src + (size_t) a * x.rb, (size_t) m * x.rb,
                                                cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "saved conversations: the ring not filled";
                    return false;
                }
            for (int i = 0; i < m; ++i) tag[(size_t) (r + i)] = a + i;
            a += m;
        }
        if (cudaMemcpy(l.kvh.tag, tag, (size_t) R * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "saved conversations: the ring's tags not set";
            return false;
        }
    }
    if (I.draftm) {   // (bl4) the trailing section, when the file has one: its rows are placed at their
                      // positions and mark the draft's valid run.  An old file (no section - the read ends
                      // with the layers' rows), a short one, or one whose section is not the loaded draft's
                      // resets the window: propose() then drafts from what context() feeds it again.  A file
                      // WITH a section on a run without the drafter is never reached - the target's rows
                      // end the read and the caller closes the file.
        uint8_t hdr[kDsparkHeaderBytes];
        DsparkSection hs{};
        const bool sec = std::fread(hdr, 1, sizeof hdr, f) == sizeof hdr;
        if (sec) dspark_header_get(hdr, hs);
        const auto& dg = I.draftm->geo();
        // (the window too: a file saved by a pack with a larger sliding_window would otherwise give
        //  state_load an m_use past this run's ring - ring_runs assumes m <= ring, so the second run's
        //  rows would read / write past the kc / vc allocation; a mismatch resets the window instead)
        if (sec && dspark_header_ok(hs) && hs.layers == (uint64_t) dg.n_layers &&
            hs.kv == (uint64_t) dg.n_kv * dg.hd && hs.window == (uint64_t) dg.window) {
            if (!I.draftm->state_load(n, n_file, hs, f, err)) {
                err = "saved conversations: " + err;
                return false;
            }
        } else
            I.draftm->reset();
    }
    return true;
}

// ---- S7: a conversation parked off the serve thread (the pool in src/mm3/mm3_park.hpp, the worker in mm3_main.cpp).
// The same bytes state_save writes, in the same order: staged in the caller's buffer first (park_capture, on the
// worker), then written to the file (park_write) - so the copy and the write both run while the serve loop keeps
// decoding the other conversations.  A park is three calls: park_begin on the serve thread (plan the rows, gate each
// GPU's queue: no device wait), park_capture and park_write on the worker, park_end when the buffer is no longer
// needed - park_end waits for every copy it queued, so a pooled buffer is never freed or handed to the next park
// while a queued copy may still write it (the host-memory rule P125z's QFN fault taught).
size_t Model::park_bytes(int n) const {
    if (tpe) return tpe->park_bytes(n);   // (bl5: --tp's image is the TpEngine's - the same bytes its
                                          //  state_save writes, the members' head shards gathered)
    if (p->L.empty() || n <= 0) return 0;
    // (bl4) the draft's section rides the image too (the same bytes state_save appends after the
    // layers' rows), so a parked conversation restores with its drafter's window intact
    return p->kv_row_all() * (size_t) n * p->L.size() + (p->draftm ? p->draftm->state_bytes(n) : 0);
}
int Model::park_begin(int n, uint8_t* dst, size_t bytes, std::string& err) {
    if (tpe) return tpe->park_begin(n, dst, bytes, err);   // (bl5: as state_save - the job is the TpEngine's)
    if (!state_ok() || n <= 0 || n > p->o.max_ctx) {
        err = "saved conversations: not with this model's settings";
        return -1;
    }
    auto& I = *p;
    const size_t want = park_bytes(n);
    if (want == 0 || bytes < want) {
        err = "saved conversations: the park buffer is smaller than the conversation";
        return -1;
    }
    if (I.park_jobs.empty()) {
        I.park_jobs.resize(Impl::kParkJobs);
        for (auto& j : I.park_jobs) j.plans.reserve(I.L.size());   // (the one allocation these jobs ever make)
    }
    int id = -1;
    for (size_t i = 0; i < I.park_jobs.size(); ++i)
        if (!I.park_jobs[i].live.load(std::memory_order_acquire)) { id = (int) i; break; }
    if (id < 0) {
        err = "saved conversations: no park buffer free";
        return -1;
    }
    Impl::ParkJob& j = I.park_jobs[(size_t) id];
    j.n = n;
    j.dst = dst;
    j.bytes = want;
    j.plans.clear();
    const size_t H = (size_t) I.g.n_kv;
    uint8_t* at = dst;
    for (const Layer& l : I.L) {   // (the bound conversation's caches: bind() ran before this)
        Impl::ParkPlan pl;
        pl.rows = (size_t) n;
        pl.dev = l.dev;
        pl.kcb = k::kv_code_bytes(I.o.kv_k) * H;
        pl.ksb = k::kv_scale_bytes(I.o.kv_k) * H;
        pl.vcb = k::kv_code_bytes(I.o.kv_v) * H;
        pl.vsb = k::kv_scale_bytes(I.o.kv_v) * H;
        pl.icb = (size_t) n * (size_t) I.g.ix_dim * 2;
        if (l.kvh.ring > 0) {   // (the streamed layout: a memcpy out of the host copy the ring streams from)
            pl.kc = I.o.kv_k == k::kKvBf16 ? (const uint8_t*) l.kvh.kc : l.kvh.q.kc;
            pl.ks = l.kvh.q.ks;
            pl.vc = I.o.kv_v == k::kKvBf16 ? (const uint8_t*) l.kvh.vc : l.kvh.q.vc;
            pl.vs = l.kvh.q.vs;
        } else {
            // (M2, the resident layout: the VRAM cache's device rows - the park copies them out on its own
            //  stream behind the gate; under --parallel these are THIS sequence's arrays, bind() picked them)
            pl.kc = I.o.kv_k == k::kKvBf16 ? (const uint8_t*) l.kc : l.kvq.kc;
            pl.ks = l.kvq.ks;
            pl.vc = I.o.kv_v == k::kKvBf16 ? (const uint8_t*) l.vc : l.kvq.vc;
            pl.vs = l.kvq.vs;
            pl.dev_rows = true;
        }
        pl.ic_dev = l.ic;
        pl.ic_host = l.icr.h;
        pl.rv = std::min(n, l.icr.rv);   // (tiered index keys: the rows below rv are the GPU's, the rest host)
        pl.dst = at;
        at += pl.rows * (pl.kcb + pl.ksb + pl.vcb + pl.vsb) + pl.icb;
        j.plans.push_back(pl);
    }
    // (bl4) the draft's section: planned into the image right after the layers' rows - the same bytes
    // state_save appends (the header's bytes staged in the job, the ring's runs copied by the worker
    // behind the head GPU's gate)
    j.dsec_dst = nullptr;
    j.dsegs.clear();
    if (I.draftm) {
        I.draftm->park_state(n, at, j.dhdr, j.dsegs);
        j.dsec_dst = at;
    }
    // the gate: what the parked caches could still be written by is in each GPU's queue at this point - the park
    // waits for that alone (a cudaDeviceSynchronize would wait for the conversations still decoding beside it)
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) {
        (void) cudaGetLastError();
        prev = I.D.empty() ? 0 : I.D.front().id;
    }
    const auto bail = [&](const std::string& why) {
        cudaSetDevice(prev);
        j.plans.clear();   // (live was never set: the slot is still nobody's)
        j.dsegs.clear();
        j.dsec_dst = nullptr;
        err = why;
        return -1;
    };
    if (j.park_s.empty()) {   // (the slot's CUDA objects, once: no stream or event is made per park)
        j.park_s.assign(I.D.size(), nullptr);
        j.gate.assign(I.D.size(), nullptr);
        j.done.assign(I.D.size(), nullptr);
    }
    for (size_t di = 0; di < I.D.size(); ++di) {
        Dev& d = I.D[di];
        if (cudaSetDevice(d.id) != cudaSuccess) return bail("park: CUDA" + std::to_string(d.id) + ": no device");
        if (j.park_s[di] == nullptr && cudaStreamCreateWithFlags(&j.park_s[di], cudaStreamNonBlocking) != cudaSuccess)
            return bail("park: a copy stream did not start");
        if (j.gate[di] == nullptr && cudaEventCreateWithFlags(&j.gate[di], cudaEventDisableTiming) != cudaSuccess)
            return bail("park: a gate event did not start");
        if (j.done[di] == nullptr && cudaEventCreateWithFlags(&j.done[di], cudaEventDisableTiming) != cudaSuccess)
            return bail("park: a copy event did not start");
        if (cudaEventRecord(j.gate[di], d.s) != cudaSuccess) return bail("park: the gate did not record");
    }
    cudaSetDevice(prev);
    j.live.store(true, std::memory_order_release);   // (claimed last: a worker that gets this id sees a whole job)
    return id;
}
bool Model::park_capture(int id, std::string& err) {
    if (tpe) return tpe->park_capture(id, err);   // (bl5: the job is the TpEngine's - its members' rows)
    auto& I = *p;
    if (id < 0 || id >= (int) I.park_jobs.size() || !I.park_jobs[(size_t) id].live.load(std::memory_order_acquire)) {
        err = "park: no such job";
        return false;
    }
    Impl::ParkJob& j = I.park_jobs[(size_t) id];
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) {
        (void) cudaGetLastError();
        prev = I.D.empty() ? 0 : I.D.front().id;
    }
    bool ok = true;
    // (1) the one wait: the parked conversation's own last forwards are done before a row is read - and nothing
    // the other conversations queue meanwhile, so their decode does not stop for this
    for (size_t di = 0; di < I.D.size(); ++di) {
        cudaSetDevice(I.D[di].id);
        if (di >= j.gate.size() || j.gate[di] == nullptr || cudaEventSynchronize(j.gate[di]) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "park: waiting for the parked conversation's forwards failed";
            ok = false;
            break;
        }
    }
    // (2) every row: the streamed layout's K / V arrays out of the host copy, the resident layout's out of the
    // VRAM caches on the park's stream behind the gate, and the index keys' VRAM rows on that stream too
    for (size_t li = 0; ok && li < j.plans.size(); ++li) {
        const Impl::ParkPlan& pl = j.plans[li];
        Dev& d = I.D[(size_t) pl.dev];
        if (cudaSetDevice(d.id) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "park: CUDA" + std::to_string(pl.dev) + ": no device";
            ok = false;
            break;
        }
        const size_t di = (size_t) pl.dev;
        if (di >= j.park_s.size() || j.park_s[di] == nullptr ||
            cudaStreamWaitEvent(j.park_s[di], j.gate[di], 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "park: the park stream did not follow the gate";
            ok = false;
            break;
        }
        uint8_t* at = pl.dst;
        if (!pl.dev_rows) {   // (the host rows: no device work to wait for - the gate is already synced above)
            std::memcpy(at, pl.kc, pl.rows * pl.kcb);
            at += pl.rows * pl.kcb;
            if (pl.ksb != 0) {
                std::memcpy(at, pl.ks, pl.rows * pl.ksb);
                at += pl.rows * pl.ksb;
            }
            std::memcpy(at, pl.vc, pl.rows * pl.vcb);
            at += pl.rows * pl.vcb;
            if (pl.vsb != 0) {
                std::memcpy(at, pl.vs, pl.rows * pl.vsb);
                at += pl.rows * pl.vsb;
            }
        } else {
            // (M2, the resident rows: they ride out on the park's stream, behind the gate this thread waited
            //  for - the other conversations may already be queueing new work on the device streams beside)
            const uint8_t* srcs[4] = {pl.kc, pl.ks, pl.vc, pl.vs};
            const size_t rbs[4] = {pl.kcb, pl.ksb, pl.vcb, pl.vsb};
            for (int ai = 0; ai < 4; ++ai) {
                if (rbs[ai] == 0) continue;
                if (cudaMemcpyAsync(at, srcs[ai], pl.rows * rbs[ai], cudaMemcpyDeviceToHost,
                                    j.park_s[di]) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "park: a K / V cache row did not come out of VRAM";
                    ok = false;
                    break;
                }
                at += pl.rows * rbs[ai];
            }
            if (!ok) break;
        }
        uint16_t* ic = (uint16_t*) at;
        const size_t ixn = (size_t) I.g.ix_dim, nv = (size_t) pl.rv * ixn, all = pl.rows * ixn;
        if (nv < all && pl.ic_host != nullptr) std::memcpy(ic + nv, pl.ic_host + nv, (all - nv) * 2);
        if (cudaMemcpyAsync(ic, pl.ic_dev, nv * 2, cudaMemcpyDeviceToHost, j.park_s[di]) != cudaSuccess ||
            cudaEventRecord(j.done[di], j.park_s[di]) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "park: the index keys did not copy";
            ok = false;
            break;
        }
    }
    // (bl4) the draft's section: the header's bytes, then the ring's runs out of the head GPU's VRAM on this
    // job's stream for it behind its gate - the gate above already waited, so the runs are stable.  The done
    // event is recorded again after them, so the wait below covers every copy of the job.
    if (ok && j.dsec_dst != nullptr) {
        const size_t di = (size_t) I.head_dev;
        std::memcpy(j.dsec_dst, j.dhdr.data(), j.dhdr.size());
        if (di >= j.park_s.size() || j.park_s[di] == nullptr || di >= j.gate.size() || j.gate[di] == nullptr) {
            (void) cudaGetLastError();
            err = "park: the draft's GPU has no park stream";
            ok = false;
        } else if (cudaStreamWaitEvent(j.park_s[di], j.gate[di], 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "park: the park stream did not follow the gate";
            ok = false;
        } else {
            for (const DsparkSeg& sg : j.dsegs) {
                if (cudaMemcpyAsync(sg.dst, sg.src, sg.bytes, cudaMemcpyDeviceToHost, j.park_s[di]) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "park: the draft's ring did not come out of VRAM";
                    ok = false;
                    break;
                }
            }
            if (ok && cudaEventRecord(j.done[di], j.park_s[di]) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "park: the draft's copy event did not start";
                ok = false;
            }
        }
    }
    // (3) the copies are waited for here: when this returns, no queued copy reads the rows it copied (the serve loop
    // may write over that conversation again) and none writes the buffer (so it can be written out, freed, reused)
    for (size_t di = 0; di < I.D.size(); ++di) {
        cudaSetDevice(I.D[di].id);
        if (di >= j.done.size() || j.done[di] == nullptr) continue;
        if (cudaEventSynchronize(j.done[di]) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "park: a copy did not land";
            ok = false;
        }
    }
    cudaSetDevice(prev);
    return ok;
}
bool Model::park_write(int id, std::FILE* f, std::string& err) {
    if (tpe) return tpe->park_write(id, f, err);   // (bl5: the job is the TpEngine's)
    auto& I = *p;
    if (id < 0 || id >= (int) I.park_jobs.size() || !I.park_jobs[(size_t) id].live.load(std::memory_order_acquire)) {
        err = "park: no such job";
        return false;
    }
    const Impl::ParkJob& j = I.park_jobs[(size_t) id];
    if (std::fwrite(j.dst, 1, j.bytes, f) != j.bytes) {
        err = "saved conversations: a write failed";
        return false;
    }
    return true;
}
void Model::park_end(int id) {
    if (tpe) {
        tpe->park_end(id);   // (bl5: the job is the TpEngine's)
        return;
    }
    if (p->D.empty()) return;
    auto& I = *p;
    if (id < 0 || id >= (int) I.park_jobs.size() || !I.park_jobs[(size_t) id].live.load(std::memory_order_acquire)) return;
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) {
        (void) cudaGetLastError();
        prev = I.D.front().id;
    }
    Impl::ParkJob& j = I.park_jobs[(size_t) id];
    for (size_t di = 0; di < I.D.size(); ++di) {
        cudaSetDevice(I.D[di].id);
        if (di < j.park_s.size() && j.park_s[di] != nullptr) cudaStreamSynchronize(j.park_s[di]);
    }
    cudaSetDevice(prev);
    j.n = 0;
    j.dst = nullptr;
    j.bytes = 0;
    j.plans.clear();
    j.dsegs.clear();   // (and the draft's section: the next park_begin resets them anyway - cleared here so a
                       //  dead job holds no pointers, the way it holds no plans)
    j.dsec_dst = nullptr;
    j.live.store(false, std::memory_order_release);   // (last: the slot reads free only once it is wholly empty, so
                                                      //  a park_begin beside this worker cannot take a half-torn job)
}

int Model::chunk() const { return tpe ? 0 : p->run_chunk(); }
int Model::chunk_max() const { return tpe ? 0 : p->o.chunk; }
void Model::set_chunk(int c) { p->chunk_run = c; }
void Model::set_prefill_gemm(int b) { gg::set_gemm(b); }
int Model::prefill_gemm() const { return gg::gemm_backend(); }
bool Model::lt_available() const { return !tpe && p->gguf && gg::gemm_lt_available(); }
std::string Model::tune_key() const { return p->tkey; }
std::string Model::tune_file() const { return p->tfile; }
bool Model::write_tune(const std::string& settings, std::string& err) const {
    std::vector<std::string> keep;
    {
        std::ifstream f(p->tfile);
        for (std::string line; std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t tab = line.find('\t');
            if (!line.empty() && (tab == std::string::npos || line.compare(0, tab, p->tkey) != 0)) keep.push_back(line);
        }
    }
    keep.push_back(p->tkey + "\t" + settings);
    const std::string tmp = p->tfile + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        for (const auto& l : keep) f << l << "\n";
        if (!f) {
            err = tmp + ": cannot write";
            return false;
        }
    }
    if (!maya::ds4::os::replace_file(tmp, p->tfile)) {
        err = p->tfile + ": cannot replace";
        return false;
    }
    return true;
}
int Model::vocab() const { return tpe ? tpe->vocab() : p->g.vocab; }
int Model::n_layers() const { return tpe ? tpe->n_layers() : p->g.n_layers; }
int Model::max_ctx() const { return tpe ? tpe->max_ctx() : p->o.max_ctx; }
int Model::bos() const { return tpe ? tpe->bos() : p->g.bos; }
int Model::eos() const { return tpe ? tpe->eos() : p->g.eos; }
const Stats& Model::stats() const { return tpe ? tpe->stats() : p->st; }
std::vector<std::string> Model::info_lines() const { return tpe ? tpe->info_lines() : p->info; }
std::vector<std::string> Model::vram_lines() const { return tpe ? tpe->vram_lines() : p->vram; }
std::vector<std::string> Model::vram_lines_live() const { return tpe ? vram_lines() : p->vram_lines_live(); }
// (--tp: no elastic context, so the split never moves and a member's fingerprint never changes - but the beat still
// has one fingerprint per member, so the 60 s heartbeat re-reports the TP cards (parity 7, PLAN-vram-live))
std::vector<std::string> Model::vram_live_fp() const { return tpe ? tpe->vram_live_fp() : p->vram_live_fp(); }

int Model::draft_block() const {
    if (tpe) return tpe->draft_block();
    return p->draftm ? p->draftm->geo().block : 0;
}

const VisionGeo* Model::vision() const {
    if (tpe) return tpe->vision();
    return p->vis ? &p->vis->geo() : nullptr;
}

bool Model::encode_image(const uint8_t* rgb, int width, int height, std::vector<float>& rows, std::string& err) {
    if (tpe) return tpe->encode_image(rgb, width, height, rows, err);
    if (!p->vis) {
        err = "no vision tower loaded (--vision on)";
        return false;
    }
    return p->vis->encode(rgb, width, height, rows, err);
}

void Model::set_images(std::vector<Image> images) {
    if (tpe) tpe->set_images(std::move(images));
    else p->imgs = std::move(images);
}

bool Model::draft(int anchor, int pos, int n, std::vector<int>& drafts, std::vector<float>& conf, std::string& err) {
    if (tpe) return tpe->draft(anchor, pos, n, drafts, conf, err);
    if (!p->draftm) {
        err = "no DSpark draft loaded (--dspark)";
        return false;
    }
    cudaSetDevice(p->D[(size_t) p->head_dev].id);
    return p->draftm->propose(anchor, pos, n, drafts, conf, nullptr, err);
}

bool Model::draft_sampled(int anchor, int pos, int n, const DraftSampling& ds, const std::vector<float>& u,
                          std::vector<int>& drafts, std::vector<float>& conf,
                          std::vector<std::vector<std::pair<int, float>>>& q, std::string& err) {
    if (tpe) return tpe->draft_sampled(anchor, pos, n, ds, u, drafts, conf, q, err);
    if (!p->draftm) {
        err = "no DSpark draft loaded (--dspark)";
        return false;
    }
    k::SampleArgs sa;
    sa.temperature = ds.temperature;
    sa.top_p = ds.top_p;
    sa.min_p = ds.min_p;
    sa.top_k = ds.top_k;
    cudaSetDevice(p->D[(size_t) p->head_dev].id);
    return p->draftm->propose_sampled(anchor, pos, n, sa, u, drafts, conf, q, err);
}

bool Model::save_profile(const std::string& path, std::string& err) const {
    if (tpe) return tpe->save_profile(path, err);
    // (the host-free layers' routings were counted on their GPUs: added in)
    std::vector<uint32_t> all = p->prof, dc(all.size());
    for (const auto& d : p->D) {
        if (d.prof_d == nullptr) continue;
        cudaSetDevice(d.id);
        if (cudaMemcpy(dc.data(), d.prof_d, dc.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            err = "the expert profile's device counts not read";
            return false;
        }
        for (size_t i = 0; i < all.size(); ++i) all[i] += dc[i];
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(all.data(), 4, all.size(), f) != all.size()) {
        if (f) std::fclose(f);
        err = path + ": cannot write";
        return false;
    }
    std::fclose(f);
    return true;
}

bool Model::forward(const int* ids, int n, int pos0, int want, float* logits_out, std::string& err) {
    if (tpe) return tpe->forward(ids, n, pos0, want, logits_out, err);
    p->last_done = 0;
    if (!p->ctx_ensure(p->bound, pos0 + n, true, err)) return false;
    want = std::min(want, n);
    const int C = p->run_chunk();
    for (int a = 0; a < n; a += C) {
        const int T = std::min(C, n - a);
        // the logits this chunk owns: the call's last `want` positions that fall in it
        const int first = n - want;
        const int w0 = std::max(first, a), w1 = a + T;
        const int w = logits_out && w1 > w0 ? w1 - w0 : 0;
        if (w > 0 && w0 != a + T - w) {
            err = "internal: logits rows";
            return false;
        }
        if (T > 16 && !p->kvg_ensure(pos0 + a + T - 1, err)) return false;
        if (!p->chunk(ids + a, T, pos0 + a, w, w > 0 ? logits_out + (size_t) (w0 - first) * p->g.vocab : nullptr,
                      err))
            return false;
    }
    p->last_done = n;
    return true;
}

void Model::set_progress(std::function<bool(int)> f) {
    if (tpe) tpe->set_progress(std::move(f));
}
int Model::done() const { return tpe ? tpe->done() : p->last_done; }
bool Model::pipelined() const { return tpe != nullptr; }
bool Model::forward_ppl(const int* ids, int n, std::string& err) {
    if (!tpe) {
        err = "forward_ppl: the tensor-parallel path's (--tp); the layer-split path's --ppl takes its logits";
        return false;
    }
    tpe->set_ppl(true);
    const bool ok = tpe->forward(ids, n, 0, 0, nullptr, err);
    tpe->set_ppl(false);
    return ok;
}
const std::vector<double>& Model::ppl_nll() const {
    static const std::vector<double> none;
    return tpe ? tpe->ppl_nll() : none;
}

int Model::seqs() const { return tpe || p->L.empty() ? 1 : (int) std::max<size_t>(1, p->L[0].sk.size()); }
void Model::bind(int s) {
    if (!tpe) p->bind(s);
}
bool Model::set_host_kv(int s, const HostKv* layers, std::string& err) {
    if (tpe != nullptr || !p->o.host_kv || s < 0 || s >= seqs()) {
        err = "set_host_kv: sequence " + std::to_string(s) + " of an engine that holds its own caches";
        return false;
    }
    bool moved = false;
    for (size_t li = 0; li < p->L.size(); ++li) {
        Layer& l = p->L[li];
        Layer::SeqKv& c = l.sk[(size_t) s];
        const HostKv& h = layers[li];
        const bool k16 = p->o.kv_k == k::kKvBf16, v16 = p->o.kv_v == k::kKvBf16;
        if (h.split > 0 && (k16 || v16 || !h.hkc || !h.hks || !h.hvc || !h.hvs)) {
            err = "set_host_kv: layer " + std::to_string(li) + " has no host rows below position " + std::to_string(h.split);
            return false;
        }
        if (h.kc == nullptr || h.vc == nullptr || h.ic == nullptr || (!k16 && h.ks == nullptr) || (!v16 && h.vs == nullptr)) {
            err = "set_host_kv: layer " + std::to_string(li) + " has no memory for its caches";
            return false;
        }
        moved |= c.ic != h.ic || (k16 ? (uint8_t*) c.kc : c.kvq.kc) != h.kc || (v16 ? (uint8_t*) c.vc : c.kvq.vc) != h.vc ||
                 c.kvq.ks != h.ks || c.kvq.vs != h.vs || c.kvh.split != h.split || c.kvh.q.kc != h.hkc ||
                 c.kvh.q.ks != h.hks || c.kvh.q.vc != h.hvc || c.kvh.q.vs != h.hvs;
        (k16 ? (uint8_t*&) c.kc : c.kvq.kc) = h.kc;
        (v16 ? (uint8_t*&) c.vc : c.kvq.vc) = h.vc;
        c.kvq.ks = h.ks;
        c.kvq.vs = h.vs;
        c.ic = h.ic;
        c.icr = k::IcRef(c.ic);
        c.kvh.split = h.split;
        c.kvh.q.kc = h.hkc;
        c.kvh.q.ks = h.hks;
        c.kvh.q.vc = h.hvc;
        c.kvh.q.vs = h.hvs;
        if (s == p->bound) {
            l.kvh = c.kvh;
            l.kc = c.kc;
            l.vc = c.vc;
            l.ic = c.ic;
            l.icr = c.icr;
            l.kvq = c.kvq;
        }
    }
    if (moved) p->graphs_clear();   // (a graph holds the addresses it was captured with)
    return true;
}
size_t Model::give_way(int dev, size_t bytes) {
    if (tpe != nullptr || !p->o.host_kv || bytes == 0) return 0;
    for (Dev& d : p->D) {
        if (d.id != dev) continue;
        const auto mapped = [&] {
            size_t b = 0;
            for (int li : d.layers) b += p->L[(size_t) li].resv.mapped;
            return b;
        };
        const size_t was = mapped();
        std::string err;
        if (!p->ctx_take(d, bytes, err)) std::fprintf(stderr, "saguaro mm3: %s\n", err.c_str());
        return was - mapped();
    }
    return 0;
}
size_t Model::take_back(int dev, size_t bytes) {
    size_t took = 0;
    if (tpe == nullptr && p->o.host_kv) p->ctx_give(1.0, dev, bytes, &took);
    return took;
}
bool Model::ablate_loaded() const { return !tpe && !p->abl_on.empty(); }
void Model::set_ablate(bool on) {
    if (ablate_loaded() && p->bound >= 0 && p->bound < (int) p->abl_on.size()) p->abl_on[(size_t) p->bound] = on ? 1 : 0;
}
bool Model::ablating() const { return ablate_loaded() && p->abl_row(p->bound); }
int Model::late_check(bool loaded) {
    if (tpe != nullptr) return 0;   // (the tensor-parallel path: its plan keeps its own reserve)
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) (void) cudaGetLastError();
    for (size_t i = 0; i < p->D.size() && i < p->late.gpus.size(); ++i) {
        size_t fr = 0, tot = 0;
        if (cudaSetDevice(p->D[i].id) != cudaSuccess || cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        p->late.check(i, fr, tot, loaded, p->D[i].id);
    }
    cudaSetDevice(cur);
    return loaded ? p->late.short_mib : 0;
}

void Model::set_turbo(int seq, int drop, int skip) {
    const int d = drop > 0 ? std::min(drop, 9) : 0;
    const int s = skip > 0 ? std::min(skip, 2) : 0;
    if (tpe) {   // PLAN-turbo-live: the tensor-parallel path routes on its own host loop and does not apply the lossy
                 // options yet - a request that asks for them runs exact (said once, like QFN's batch slots)
        static std::atomic<bool> told{false};
        if ((d || s) && !told.exchange(true))
            std::fprintf(stderr, "saguaro mm3: --tp: turbo drop=%d skip=%s asked for - this build does not apply it on "
                                 "the tensor-parallel path; the request runs exact (said once)\n",
                         d, s == 2 ? "ram" : s == 1 ? "ssd" : "off");
        return;
    }
    if (seq < 0 || seq >= (int) p->turbo_on.size()) return;
    const unsigned char byte = (unsigned char) (d | (s << 4));
    if (p->turbo_on[(size_t) seq] == byte) return;   // (no change, no device writes: absent/off stays today's)
    p->turbo_on[(size_t) seq] = byte;   // (the host's tier decisions read this now; the router reads the copy below)
    int dev0 = 0;
    cudaGetDevice(&dev0);   // (leave the caller's current device as it was: the serve loop is device-sensitive)
    for (Dev& dv : p->D) {  // (whichever card routes this conversation's tokens reads the same byte)
        if (dv.turbo_d == nullptr) continue;
        dv.turbo_h[seq] = byte;
        cudaSetDevice(dv.id);
        cudaMemcpyAsync(dv.turbo_d + seq, dv.turbo_h + seq, 1, cudaMemcpyHostToDevice, dv.s);
    }
    cudaSetDevice(dev0);
}

bool Model::forward_rows(const int* ids, const int* seq, const int* pos, int R, float* logits_out, std::string& err) {
    if (R <= 0) return true;
    if (pipe_busy() > 0) {
        err = "forward_rows: groups in the pipeline (pipe_take them first)";
        return false;
    }
    for (int r = 0; r < R; ++r)
        if (seq[r] < 0 || seq[r] >= seqs() || std::find(seq, seq + r, seq[r]) != seq + r) {
            err = "forward_rows: sequence " + std::to_string(seq[r]) + " (" + std::to_string(seqs()) +
                  " of them, each in one row at most)";
            return false;
        }
    // (one at a time where the batched step does not apply: one row, the prompt path's tokens - --no-fast-decode)
    if (tpe || R == 1 || R > kWin || !p->o.fast_decode) {
        for (int r = 0; r < R; ++r) {
            bind(seq[r]);
            if (!forward(ids + r, 1, pos[r], 1, logits_out + (size_t) r * vocab(), err)) return false;
        }
        return true;
    }
    for (int r = 0; r < R; ++r)
        if (!p->ctx_ensure(seq[r], pos[r] + 1, true, err)) return false;
    p->rseq.assign(seq, seq + R);
    p->rpos.assign(pos, pos + R);
    p->last_done = 0;
    const bool ok = p->chunk(ids, R, 0, R, logits_out, err);
    p->rseq.clear();
    p->rpos.clear();
    if (ok) p->last_done = R;
    return ok;
}

int Model::pipe_stages() const {
    if (tpe || seqs() < 2 || !p->o.fast_decode || p->stage_dev.size() < 2 || p->stage_dev.back() != p->head_dev)
        return 1;
    return (int) p->stage_dev.size();
}
int Model::pipe_busy() const { return tpe ? 0 : p->pipe_busy(); }
int Model::ctx_room(int s) const { return tpe ? max_ctx() : p->ctx_room(s); }
bool Model::ctx_fit(int s, int n, std::string& err) {
    if (tpe) return true;
    if (p->pipe_busy() == 0) p->ctx_trim(s, n);
    return p->ctx_ensure(s, n, p->pipe_busy() == 0, err);
}
size_t Model::kvh_release_conv(int s) { return tpe ? 0 : p->kvh_release_conv(s); }
bool Model::ctx_give(double budget_s) { return !tpe && p->ctx_give(budget_s); }
void Model::read_end() {
    if (!tpe) p->read_end();
}
bool Model::pipe_tick(const int* ids, const int* seq, const int* pos, int R, int tag, std::string& err) {
    if (pipe_stages() < 2) {
        err = "pipe_tick: no pipeline here (one GPU, or one sequence)";
        return false;
    }
    for (int r = 0; r < R; ++r)
        if (!p->ctx_ensure(seq[r], pos[r] + 1, p->pipe_busy() == 0, err)) return false;
    return p->pipe_tick(ids, seq, pos, R, tag, err);
}
bool Model::pipe_take(int& tag, std::vector<float>& logits) {
    if (tpe || p->pout.empty()) return false;
    tag = p->pout.front().first;
    logits = std::move(p->pout.front().second);
    p->pout.pop_front();
    return true;
}
void Model::pipe_drop() {
    if (!tpe) p->pipe_drop();
}

// (the layer-split path: the logits on the host, the candidates from them)
bool Model::forward_cands(const int* ids, int n, int pos0, int want, Cands& c, std::string& err) {
    if (tpe) return tpe->forward_cands(ids, n, pos0, want, c, err);
    want = std::max(0, std::min(want, n));
    std::vector<float> lg((size_t) want * vocab());
    if (!forward(ids, n, pos0, want, lg.data(), err)) return false;
    c.top.assign((size_t) want, {});
    c.ex.assign((size_t) want, {});
    for (int r = 0; r < want; ++r)
        host_cands(lg.data() + (size_t) r * vocab(), vocab(), c.kc, c.extra, c.top[(size_t) r], c.ex[(size_t) r]);
    return true;
}

}  // namespace mm3
