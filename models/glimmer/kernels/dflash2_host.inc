// models/glimmer/kernels/dflash2_host.inc - the drafter's host helpers (errors, copies, device scratch), the per-pass
// structs, the gate and the load-time widening, shared by dflash2.cu (CUDA / HIP) and dflash2_metal.cpp.  Written on the
// CUDA runtime's names.  Included once, inside namespace glimmer::kernels, before the backend's launchers.
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void sync(const char* what, void* stream) {
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void* xcuda_malloc(size_t bytes) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess || p == nullptr) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: cudaMalloc(%zu): %s\n", bytes,
                     cudaGetErrorString(e));
        std::exit(1);
    }
    return p;
}

void xcuda_free(void* p) {
    if (p == nullptr) return;
    const cudaError_t e = cudaFree(p);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: cudaFree: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void xcuda_memset(void* p, int v, size_t n) {
    const cudaError_t e = cudaMemset(p, v, n);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: cudaMemset(%zu): %s\n", n,
                     cudaGetErrorString(e));
        std::exit(1);
    }
}

/// `src` stays alive until the stream is drained.
void xcuda_memcpy_h2d(void* dst, const void* src, size_t n, void* stream) {
    const cudaError_t e = cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: cudaMemcpyAsync(%zu): %s\n", n,
                     cudaGetErrorString(e));
        std::exit(1);
    }
    sync("glimmer::kernels::Dflash2", stream);
}

/// The class's stream has landed (a null stream's launches synced on their own).
void drain(void* stream) {
    if (stream == nullptr) return;
    const cudaError_t e = cudaStreamSynchronize((cudaStream_t) stream);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// The drafter's device scratch, per device and use: grown on demand, never shrunk (the glimmer_linear.cu
// il_scratch pattern - one thread drives a round and its launches run in order, so a buffer is idle by its
// next use; cudaFree waits for the device before the old one goes).
enum { kScrXq = 0, kScrTopk, kScrAttn, kScrUses };
uint8_t* dev_scratch(int use, std::size_t bytes) {
    static uint8_t* buf[kScrUses][16] = {};
    static std::size_t have[kScrUses][16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    if (have[use][dev] < bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        if (buf[use][dev] != nullptr) {
            cudaDeviceSynchronize();
            xcuda_free(buf[use][dev]);
        }
        buf[use][dev] = (uint8_t*) p;
        have[use][dev] = bytes;
    }
    return buf[use][dev];
}

/// The round's quantised activation: one buffer prices the round's widest input, every projection reuses it.
uint8_t* xq_scratch(std::size_t bytes) { return dev_scratch(kScrXq, bytes); }

/// The K (or V) rings of a pass's conversations, by value in a kernel's arguments.
struct Rings {
    float* at[kDf2Chats];
};

struct AttnChats {
    const float* k[kDf2Chats];   ///< each conversation's K ring, V ring and context length
    const float* v[kDf2Chats];
    int64_t s[kDf2Chats];
};

struct Anchors {
    int32_t tok[kDf2Chats];
};

}  // namespace

// ---- the gate (the CPU backend's, verbatim - the two agree on every geometry the entries run)

bool dflash2_gate_ok(const DFlash2Geometry& g, std::string& why) {
    if (g.taps.empty()) {
        why = "the drafter names no target tap layers";
        return false;
    }
    {
        std::vector<int> sorted = g.taps;
        std::sort(sorted.begin(), sorted.end());
        if (sorted.front() < 0 || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            why = "target tap layers must be distinct and nonnegative";
            return false;
        }
    }
    if (g.head_dim < 2 || g.head_dim % 2 != 0 || g.head_dim > kHeadDimMax) {
        why = "head dim must be even in 2..256";
        return false;
    }
    if (g.n_layer < 1 || g.n_layer > 64) {
        why = "the drafter must have 1..64 layers";
        return false;
    }
    if (g.q_heads < 1 || g.kv_heads < 1 || g.q_heads % g.kv_heads != 0) {
        why = "query heads must be a whole multiple of the key/value heads";
        return false;
    }
    if (g.n_embd < 32 || g.n_embd % 32 != 0) {
        why = "hidden must be a positive multiple of 32";
        return false;
    }
    if (g.n_ff < 32 || g.n_ff % 32 != 0) {
        why = "the intermediate must be a positive multiple of 32";
        return false;
    }
    if (g.conv_group < 1 || g.n_embd % g.conv_group != 0) {
        why = "the convolution group must divide hidden";
        return false;
    }
    const int64_t projected = dflash2_conv_stride(g);
    if (projected < 32 || projected % 32 != 0) {
        why = "the convolution's dynamic projection must be a multiple of 32";
        return false;
    }
    if (g.conv_kernel < 1 || g.conv_kernel > g.block) {
        why = "the convolution must have 1..block taps";
        return false;
    }
    if (g.block < 2) {
        why = "the block must have at least 2 rows (the anchor and a mask)";
        return false;
    }
    if (g.window < 1) {
        why = "the sliding window must be positive";
        return false;
    }
    if (g.rank < 1 || g.rank > 256) {
        why = "the selector's rank must be in 1..256";
        return false;
    }
    if (g.top_k < 1 || g.top_k > 256) {
        why = "the selector's top-k must be in 1..256";
        return false;
    }
    if (g.n_embd < (int64_t) g.top_k * (g.top_k + 1)) {
        why = "hidden size is too small for the selector lattice";   // llama.cpp's dflash.cpp check
        return false;
    }
    if (g.vocab <= 0 || g.mask_token < 0 || g.mask_token >= g.vocab) {
        why = "the vocabulary or the mask token is out of range";
        return false;
    }
    if (!(g.rope_theta > 0.0f) || !(g.eps > 0.0f)) {
        why = "the rope theta and the eps must be positive";
        return false;
    }
    return true;
}

// ---- the load-time widening (the plan's "BF16 conv / selector widened to FP16 at load (clamp out
// of range) or FP32 on sm_60/61"): F32 exact, FP16 clamped - the CPU backend's, verbatim, over the
// body's bf16_to_f32, so both backends widen to the same bits.  Host-only (load-time transforms).

void df2_widen_bf16(const uint16_t* src, float* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] = df2::bf16_to_f32(src[i]);
}

void df2_widen_bf16_fp16(const uint16_t* src, uint16_t* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        dst[i] = maya::kernels::f16_from_f32(detail::clamp_fp16(df2::bf16_to_f32(src[i])));
}
