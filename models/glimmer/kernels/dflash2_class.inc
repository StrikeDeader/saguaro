// models/glimmer/kernels/dflash2_class.inc - the drafter's entries and class over a backend's launchers (df2_gemv_wide,
// conv_rows, norm_rope_rows, ring_rows, attention_rows, select_rows, df2_rope_table, df2_topk), shared by dflash2.cu
// (CUDA / HIP) and dflash2_metal.cpp.  Included once, inside namespace glimmer::kernels, after the launchers.
namespace {
/// True when this input's projections take the route: the switch on, the type one native_mmvq reads,
/// n_in a multiple of its block, the shape inside native MMVQ's int range, and the round's scratch had.
/// The caller quantises the input once when this is true; false keeps maya::kernels::gemv on the f32
/// activations, exactly as today.
inline bool df2_routes(int type, int64_t n_in, int64_t n_out, const uint8_t* xq) {
    return xq != nullptr && maya::kernels::glm_mmvq_routes(type, n_in, n_out);
}

/// One of the drafter's projections.  A routed input arrives already quantised in `xq`; a null `xq`
/// (or a shape the route refuses) is today's maya::kernels::gemv on the f32 activations.  The F32
/// matrices are not an MMQ route at all - native_mmvq reads no element type - so the SWITCH decides
/// their shape: df2_gemv_wide when it is on, today's one thread per output in double
/// when it is off.  So the switch decides the whole drafter, as the plan's step 4 asks.
void df2_proj(int type, const void* w, const float* x, const uint8_t* xq, float* y, int64_t n_in,
              int64_t n_out, int64_t rows, void* stream) {
    if (type == kF32 || type == maya::kernels::kBF16) {
        if (maya::kernels::glm_mmvq_on())
            df2_gemv_wide(type, w, x, y, n_in, n_out, rows, stream);
        else
            gemv(type, w, x, y, n_in, n_out, rows, stream);   // today's path, byte for byte
        return;
    }
    if (!maya::kernels::glm_mmvq_routes(type, n_in, n_out) || xq == nullptr) {
        gemv(type, w, x, y, n_in, n_out, rows, stream);   // today's path, byte for byte
        return;
    }
    gemv_q(type, w, xq, y, n_in, n_out, rows, stream);
}

/// Rows [skip, skip + keep) of each of `m` blocks of `block` rows, put together in dst (dst and src apart).
void gather_rows(float* dst, const float* src, int64_t width, int64_t m, int64_t block, int64_t skip, int64_t keep,
                 void* stream) {
    const size_t row = (size_t) width * sizeof(float);
    const cudaError_t e = cudaMemcpy2DAsync(dst, (size_t) keep * row, src + (size_t) skip * (size_t) width,
                                            (size_t) block * row, (size_t) keep * row, (size_t) m,
                                            cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: cudaMemcpy2DAsync: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    sync("glimmer::kernels::Dflash2", stream);
}
}  // namespace

void df2_conv(const float* x, const float* dyn, int64_t dyn_stride, const float* base,
              const float* resid, float* out, int64_t rows, int64_t H, int64_t group, int64_t kernel,
              void* stream) {
    conv_rows(x, dyn, dyn_stride, base, resid, out, rows, rows, H, group, kernel, stream);
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk,
                      const float* table, float* qo, float* ko, int64_t rows, int64_t q_heads,
                      int64_t k_heads, int64_t head_dim, float eps, void* stream) {
    norm_rope_rows(q, k, gq, gk, table, qo, ko, rows, rows, rows, q_heads, k_heads, head_dim, eps, stream);
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos,
                 const float* table, float* kring, float* vring, int64_t slots, int64_t rows,
                 int64_t heads, int64_t head_dim, float eps, void* stream) {
    Rings k{}, v{};
    k.at[0] = kring;
    v.at[0] = vring;
    ring_rows(kin, vin, gk, pos, table, k, v, 0, std::max<int64_t>(rows, 1), slots, rows, heads, head_dim, eps, stream);
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk,
                   const float* vblk, int64_t s, int64_t slots, int64_t window, int64_t rows,
                   int64_t q_heads, int64_t kv_heads, int64_t head_dim, bool causal, float* out,
                   void* stream) {
    AttnChats one{};
    one.k[0] = kring;
    one.v[0] = vring;
    one.s[0] = s;
    attention_rows(q, one, 1, kblk, vblk, slots, window, rows, rows, q_heads, kv_heads, head_dim, causal, out, stream);
}

void df2_select(const float* hp, const float* val, const int32_t* tok, const float* pred_cb,
                const float* succ_cb, int64_t rank, int64_t top_k, int64_t vocab, int64_t rows,
                int32_t prev0, int32_t* out_tok, float* out_prob, void* stream) {
    (void) vocab;
    Anchors one{};
    one.tok[0] = prev0;
    select_rows(hp, val, tok, kF32, pred_cb, succ_cb, rank, top_k, rows, one, 1, out_tok, out_prob, stream);
}

// The embedding gather runs on the HOST on every backend (linear.hpp's embd_norm precedent): the
// rows dequantised here - the weight's host pointer, the plan's "embedding in host RAM" - and the
// gathered block copied to the device.
void df2_embed(int type, const void* w, const std::int32_t* tokens, int64_t n_embd, int64_t n,
               float* out, void* stream) {
    if (!supported(type))
        throw std::runtime_error("glimmer::kernels: unsupported ggml type " + std::to_string(type));
    if (n <= 0) return;
    const std::size_t wr = weight_bytes(type, n_embd, 1);
    std::vector<float> rows((size_t) n * (size_t) n_embd);
    const uint8_t* wp = (const uint8_t*) w;
    for (int64_t t = 0; t < n; ++t)
        detail::dequant_row(type, wp + (size_t) tokens[t] * wr,
                            rows.data() + (size_t) t * (size_t) n_embd, n_embd);
    const cudaError_t e = cudaMemcpyAsync(out, rows.data(), rows.size() * sizeof(float),
                                          cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::df2_embed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    sync("glimmer::kernels::df2_embed", stream);
}

// ---- the class (the CPU backend's, with the state in the device's pointer space and the small
// host-built buffers - the chunk's and the block's positions - staged through the copies)

Dflash2::Dflash2(const DFlash2Geometry& geom) : g_(geom) {
    std::string why;
    if (!dflash2_gate_ok(g_, why)) throw std::invalid_argument("glimmer::kernels::Dflash2: " + why);
    alloc_scratch();
    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) {
        cudaGetLastError();
        st = nullptr;   // the legacy stream: every launch syncs, as before
    }
    stream_ = st;
}

Dflash2::~Dflash2() {
    if (stream_ != nullptr) {
        cudaStreamSynchronize((cudaStream_t) stream_);
        cudaStreamDestroy((cudaStream_t) stream_);
    }
    xcuda_free(own_ring_);
    xcuda_free(scr_);
    xcuda_free(toptok_);
    xcuda_free(pos_);
}

namespace {
// `chats` conversations a pass: their blocks one after another, and as many times the context chunk
ScratchPlan chats_plan(DFlash2Geometry g, int chats, int64_t& npos, int64_t& ntop) {
    g.block *= chats;
    ScratchPlan p = scratch_plan(g);
    for (int64_t* c : {&p.ctx_a, &p.ctx_k, &p.ctx_v, &p.ctx_tab}) *c *= chats;
    npos = std::max<int64_t>(kCtxChunk * chats, g.block);
    ntop = (int64_t) (g.block - 1) * g.top_k;
    return p;
}
}  // namespace

size_t dflash2_state_bytes(const DFlash2Geometry& g, int chats) {
    int64_t npos = 0, ntop = 0;
    const ScratchPlan p = chats_plan(g, std::clamp(chats, 1, kDf2Chats), npos, ntop);
    return scratch_floats(p) * sizeof(float) + (size_t) (npos + ntop) * sizeof(std::int32_t);
}

void Dflash2::alloc_scratch() {
    int64_t npos = 0, ntop = 0;
    const ScratchPlan p = chats_plan(g_, chats_, npos, ntop);
    scr_ = (float*) xcuda_malloc(scratch_floats(p) * sizeof(float));
    toptok_ = (int32_t*) xcuda_malloc((size_t) ntop * sizeof(int32_t));
    pos_ = (int32_t*) xcuda_malloc((size_t) npos * sizeof(int32_t));
    float* q = scr_;
    ctx_a_ = q;  q += p.ctx_a;
    ctx_k_ = q;  q += p.ctx_k;
    ctx_v_ = q;  q += p.ctx_v;
    ctx_tab_ = q;  q += p.ctx_tab;
    inpL_ = q;  q += p.inpL;
    xn_ = q;  q += p.xn;
    xn2_ = q;  q += p.xn2;
    dyn_ = q;  q += p.dyn;
    q_ = q;  q += p.q;
    k_ = q;  q += p.k;
    qn_ = q;  q += p.qn;
    kblk_ = q;  q += p.kblk;
    v_ = q;  q += p.v;
    ao_ = q;  q += p.ao;
    o_ = q;  q += p.o;
    gate_ = q;  q += p.gate;
    up_ = q;  q += p.up;
    act_ = q;  q += p.act;
    mlp_ = q;  q += p.mlp;
    tab_ = q;  q += p.tab;
    hp_ = q;  q += p.hp;
    topval_ = q;
    scratch_bytes_ = scratch_floats(p) * sizeof(float) +
                     (size_t) (ntop + npos) * sizeof(std::int32_t);
}

void Dflash2::reserve(int chats) {
    chats = std::clamp(chats, 1, kDf2Chats);
    if (chats <= chats_) return;
    drain(stream_);
    xcuda_free(scr_);
    xcuda_free(toptok_);
    xcuda_free(pos_);
    chats_ = chats;
    alloc_scratch();
}

void Dflash2::reset() { have_ctx_ = 0; }

// The class's own ring is made by its first use: the engine's conversations bring theirs.
void Dflash2::use_ring(float* ring) {
    if (ring == nullptr && own_ring_ == nullptr) {
        own_ring_ = (float*) xcuda_malloc(ring_bytes());
        xcuda_memset(own_ring_, 0, ring_bytes());
    }
    ring_ = ring != nullptr ? ring : own_ring_;
}

void Dflash2::bind_weights(const DFlash2Weights& w) {
    const int64_t L = g_.n_layer;
    if (!supported(w.matrix_type))
        throw std::runtime_error("glimmer::kernels::Dflash2: unsupported matrix ggml type " +
                                 std::to_string(w.matrix_type));
    if (w.conv_type != kF32 && w.conv_type != maya::kernels::kBF16)
        throw std::runtime_error("glimmer::kernels::Dflash2: the convolution projections are F32 or BF16, not type " +
                                 std::to_string(w.conv_type));
    if (w.fc == nullptr || w.enc_norm == nullptr || w.out_norm == nullptr || w.sel_hidden == nullptr ||
        w.pred_cb == nullptr || w.succ_cb == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: a weight is missing");
    if ((int64_t) w.q.size() != L || (int64_t) w.k.size() != L || (int64_t) w.v.size() != L ||
        (int64_t) w.o.size() != L || (int64_t) w.gate.size() != L || (int64_t) w.up.size() != L ||
        (int64_t) w.down.size() != L || (int64_t) w.attn_norm.size() != L ||
        (int64_t) w.ffn_norm.size() != L || (int64_t) w.q_norm.size() != L ||
        (int64_t) w.k_norm.size() != L || (int64_t) w.attn_conv_proj.size() != L ||
        (int64_t) w.ffn_conv_proj.size() != L || (int64_t) w.attn_conv_base.size() != L ||
        (int64_t) w.ffn_conv_base.size() != L)
        throw std::runtime_error(
            "glimmer::kernels::Dflash2: the per-layer weight counts disagree with the geometry");
    for (int64_t l = 0; l < L; ++l) {
        const bool null = w.q[l] == nullptr || w.k[l] == nullptr || w.v[l] == nullptr ||
                          w.o[l] == nullptr || w.gate[l] == nullptr || w.up[l] == nullptr ||
                          w.down[l] == nullptr || w.attn_norm[l] == nullptr || w.ffn_norm[l] == nullptr ||
                          w.q_norm[l] == nullptr || w.k_norm[l] == nullptr ||
                          w.attn_conv_proj[l] == nullptr || w.ffn_conv_proj[l] == nullptr ||
                          w.attn_conv_base[l] == nullptr || w.ffn_conv_base[l] == nullptr;
        if (null)
            throw std::runtime_error("glimmer::kernels::Dflash2: a layer-" + std::to_string(l) +
                                     " weight is missing");
    }
    w_ = w;
}

void Dflash2::bind_target(int embd_type, const void* embd) {
    if (!supported(embd_type))
        throw std::runtime_error("glimmer::kernels::Dflash2: unsupported embedding ggml type " +
                                 std::to_string(embd_type));
    if (embd == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: the target embedding is not bound");
    embd_type_ = embd_type;
    mask_row_.clear();
    embd_ = embd;
}

void Dflash2::context(const float* taps, int64_t n, int64_t pos0) {
    if (ring_ == nullptr) use_ring(nullptr);
    const DFlash2Chat own{ring_, pos0, 0};
    context_chats(taps, &own, 1, n);
}

void Dflash2::context_chats(const float* taps, const DFlash2Chat* chats, int64_t m, int64_t n) {
    if (w_.fc == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2::context: weights not bound");
    if (n < 0) throw std::invalid_argument("glimmer::kernels::Dflash2::context: n is negative");
    if (n == 0 || m <= 0) return;
    const int64_t N = g_.n_embd, NKV = g_.kv_heads, HD = g_.head_dim, L = g_.n_layer;
    const int64_t slots = ring_slots(), tap_n = (int64_t) g_.taps.size() * N, chunk = kCtxChunk * chats_;
    if (m > kDf2Chats) {
        for (int64_t i = 0; i < m; i += kDf2Chats)
            context_chats(taps + (size_t) (i * n) * (size_t) tap_n, chats + i, std::min<int64_t>(kDf2Chats, m - i), n);
        return;
    }
    // The chunk's quantised activations (step 2): the taps rows and the encoder output are each
    // quantised once into this scratch, and the fc and the per-layer K / V read that one buffer.
    // The scratch is only had when the route is on, so the switch off costs no allocation either.
    uint8_t* const xq = maya::kernels::glm_mmvq_on()
                            ? xq_scratch((size_t) chunk * q8_1_row_bytes(std::max<int64_t>(tap_n, N)))
                            : nullptr;
    // one host row a position, alive until the drain (an async copy may still read it)
    const int64_t rows = m * n;
    std::vector<std::int32_t> host_pos((size_t) rows);
    for (int64_t r = 0; r < rows; ++r) host_pos[(size_t) r] = (int32_t) (chats[r / n].pos + r % n);
    for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
        const int64_t c = std::min<int64_t>(chunk, rows - r0);
        const float* const t = taps + (size_t) r0 * (size_t) tap_n;
        xcuda_memcpy_h2d(pos_, host_pos.data() + r0, (size_t) c * sizeof(std::int32_t), stream_);
        df2_rope_table(pos_, c, g_.rope_theta, HD, ctx_tab_, stream_);
        const bool fc_r = df2_routes(w_.matrix_type, tap_n, N, xq);
        if (fc_r) quantize_q8_1(t, xq, tap_n, c, stream_);
        df2_proj(w_.matrix_type, w_.fc, t, fc_r ? xq : nullptr, ctx_a_, tap_n, N, c, stream_);
        rms_norm(ctx_a_, w_.enc_norm, g_.eps, N, c, ctx_a_, stream_);
        // the per-layer K and V read the encoder output: quantise it once, then both read that buffer
        const bool kv_r = df2_routes(w_.matrix_type, N, NKV * HD, xq);
        if (kv_r) quantize_q8_1(ctx_a_, xq, N, c, stream_);
        for (int64_t l = 0; l < L; ++l) {
            df2_proj(w_.matrix_type, w_.k[l], ctx_a_, kv_r ? xq : nullptr, ctx_k_, N, NKV * HD, c, stream_);
            df2_proj(w_.matrix_type, w_.v[l], ctx_a_, kv_r ? xq : nullptr, ctx_v_, N, NKV * HD, c, stream_);
            Rings kr{}, vr{};
            for (int64_t i = 0; i < m; ++i) {
                kr.at[i] = chats[i].ring + (size_t) l * 2 * (size_t) NKV * (size_t) slots * (size_t) HD;
                vr.at[i] = kr.at[i] + (size_t) NKV * (size_t) slots * (size_t) HD;
            }
            ring_rows(ctx_k_, ctx_v_, w_.k_norm[l], pos_, ctx_tab_, kr, vr, r0, n, slots, c, NKV, HD, g_.eps,
                      stream_);
        }
    }
    drain(stream_);   // the caller's taps and rings are its own again
    for (int64_t i = 0; i < m; ++i) have_ctx_ = std::max(have_ctx_, chats[i].pos + n);
}

void Dflash2::block(const float* taps, int64_t n_new, int64_t pos0, int32_t anchor, float* fn, int64_t want) {
    if (n_new < 0)
        throw std::invalid_argument("glimmer::kernels::Dflash2::block: n_new is negative");
    if (fn == nullptr)
        throw std::invalid_argument("glimmer::kernels::Dflash2::block: fn is null");
    if (n_new > 0) context(taps, n_new, pos0);
    if (ring_ == nullptr) use_ring(nullptr);
    const DFlash2Chat own{ring_, pos0 + n_new, anchor};
    block_pass(&own, 1, want, fn);
}

/// One pass over m <= chats_ conversations' blocks, one after another in every buffer.  fn: [m][want + 1] rows
/// when want cuts the block, else [m][block].
void Dflash2::block_pass(const DFlash2Chat* chats, int64_t m, int64_t want, float* fn) {
    if (w_.fc == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2::block: weights not bound");
    if (embd_ == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2::block: the target embedding is not bound");
    const int64_t N = g_.n_embd, I = g_.n_ff, L = g_.n_layer, NH = g_.q_heads, NKV = g_.kv_heads;
    const int64_t HD = g_.head_dim, B = g_.block, projected = dflash2_conv_stride(g_);
    const int64_t groups = N / g_.conv_group, R = m * B;
    const int64_t kept = want > 0 && want < B - 1 ? want + 1 : B;   // a block's rows the asked drafts read
    // The block's quantised activations (step 2): xn2_, the attention output and the SwiGLU's act are
    // each quantised once into this scratch and every projection reading them goes through the routed
    // gemv_q - q, k and v read xn2_ after the attention prepare convolution (one quantise, three
    // projections), gate and up read it again after the FFN prepare convolution rewrote it (a second
    // quantise), the o projection reads ao_ and the down reads act_.  The route off (the default) is
    // today's path, byte for byte.
    uint8_t* const xq = maya::kernels::glm_mmvq_on()
                            ? xq_scratch((size_t) (chats_ * B) *
                                         q8_1_row_bytes(std::max<int64_t>(N, std::max<int64_t>(I, NH * HD))))
                            : nullptr;
    // a block's tokens are the anchor and block - 1 masks (block_tokens): the mask's row is dequantised once
    const std::size_t wr = weight_bytes(embd_type_, N, 1);
    const uint8_t* const emb = (const uint8_t*) embd_;
    if ((int64_t) mask_row_.size() != N) {
        mask_row_.resize((size_t) N);
        detail::dequant_row(embd_type_, emb + (size_t) g_.mask_token * wr, mask_row_.data(), N);
    }
    std::vector<float> host_emb((size_t) (R * N));
    std::vector<std::int32_t> host_pos((size_t) R);
    for (int64_t r = 0; r < R; ++r) {
        const DFlash2Chat& c = chats[r / B];
        host_pos[(size_t) r] = (int32_t) (c.pos + r % B);
        if (r % B == 0) detail::dequant_row(embd_type_, emb + (size_t) c.anchor * wr, host_emb.data() + r * N, N);
        else std::copy(mask_row_.begin(), mask_row_.end(), host_emb.begin() + r * N);
    }
    xcuda_memcpy_h2d(inpL_, host_emb.data(), host_emb.size() * sizeof(float), stream_);
    xcuda_memcpy_h2d(pos_, host_pos.data(), (size_t) R * sizeof(std::int32_t), stream_);
    df2_rope_table(pos_, R, g_.rope_theta, HD, tab_, stream_);
    const int64_t slots = ring_slots();
    for (int64_t l = 0; l < L; ++l) {
        AttnChats ac{};
        for (int64_t i = 0; i < m; ++i) {
            ac.k[i] = chats[i].ring + (size_t) l * 2 * (size_t) NKV * (size_t) slots * (size_t) HD;
            ac.v[i] = ac.k[i] + (size_t) NKV * (size_t) slots * (size_t) HD;
            ac.s[i] = chats[i].pos;
        }
        // the last layer's output is read by the asked drafts alone (the convolutions look back, never
        // ahead): past its keys and values it runs those rows only, put together when blocks follow each other
        const bool cut = l == L - 1 && kept < B && (m == 1 || projected <= N), gather = cut && m > 1;
        const int64_t q = cut ? kept : B, Q = m * q;
        rms_norm(inpL_, w_.attn_norm[l], g_.eps, N, R, xn_, stream_);
        df2_proj(w_.conv_type, w_.attn_conv_proj[l], xn_, nullptr, dyn_, N, projected, R, stream_);
        conv_rows(xn_, dyn_, projected, w_.attn_conv_base[l], nullptr, xn2_, R, B, N, g_.conv_group,
                  g_.conv_kernel, stream_);
        // k, v and q read xn2_ - the attention prepare convolution's output - so it is quantised once
        // here and the three read that one buffer (a gathered q quantises its own rows)
        const bool qkv_r = df2_routes(w_.matrix_type, N, NH * HD, xq);
        if (qkv_r) quantize_q8_1(xn2_, xq, N, R, stream_);
        df2_proj(w_.matrix_type, w_.k[l], xn2_, qkv_r ? xq : nullptr, k_, N, NKV * HD, R, stream_);
        df2_proj(w_.matrix_type, w_.v[l], xn2_, qkv_r ? xq : nullptr, v_, N, NKV * HD, R, stream_);
        const float *xs = xn2_, *dyn = dyn_, *res = inpL_;
        if (gather) {
            gather_rows(xn_, xn2_, N, m, B, 0, q, stream_);
            if (qkv_r) quantize_q8_1(xn_, xq, N, Q, stream_);
            xs = xn_;
        }
        df2_proj(w_.matrix_type, w_.q[l], xs, qkv_r ? xq : nullptr, q_, N, NH * HD, Q, stream_);
        if (gather) {   // xn_ and mlp_ are free from here to the FFN
            gather_rows(xn_, dyn_, projected, m, B, 0, q, stream_);
            gather_rows(mlp_, inpL_, N, m, B, 0, q, stream_);
            dyn = xn_;
            res = mlp_;
        }
        norm_rope_rows(q_, k_, w_.q_norm[l], w_.k_norm[l], tab_, qn_, kblk_, R, B, q, NH, NKV, HD, g_.eps, stream_);
        attention_rows(qn_, ac, m, kblk_, v_, slots, g_.window, B, q, NH, NKV, HD, g_.causal, ao_, stream_);
        const bool o_r = df2_routes(w_.matrix_type, NH * HD, N, xq);
        if (o_r) quantize_q8_1(ao_, xq, NH * HD, Q, stream_);
        df2_proj(w_.matrix_type, w_.o[l], ao_, o_r ? xq : nullptr, o_, NH * HD, N, Q, stream_);
        conv_rows(o_, dyn + (size_t) g_.conv_kernel * (size_t) groups, projected,
                  w_.attn_conv_base[l] + (size_t) N * (size_t) g_.conv_kernel, res, inpL_, Q, q, N,
                  g_.conv_group, g_.conv_kernel, stream_);
        rms_norm(inpL_, w_.ffn_norm[l], g_.eps, N, Q, xn_, stream_);
        df2_proj(w_.conv_type, w_.ffn_conv_proj[l], xn_, nullptr, dyn_, N, projected, Q, stream_);
        conv_rows(xn_, dyn_, projected, w_.ffn_conv_base[l], nullptr, xn2_, Q, q, N, g_.conv_group,
                  g_.conv_kernel, stream_);
        // gate and up read xn2_ again - the FFN prepare convolution rewrote it - so it is quantised
        // again here and the two read that one buffer
        const bool gu_r = df2_routes(w_.matrix_type, N, I, xq);
        if (gu_r) quantize_q8_1(xn2_, xq, N, Q, stream_);
        df2_proj(w_.matrix_type, w_.gate[l], xn2_, gu_r ? xq : nullptr, gate_, N, I, Q, stream_);
        df2_proj(w_.matrix_type, w_.up[l], xn2_, gu_r ? xq : nullptr, up_, N, I, Q, stream_);
        swiglu(gate_, up_, act_, nullptr, I, Q, stream_);
        const bool d_r = df2_routes(w_.matrix_type, I, N, xq);
        if (d_r) quantize_q8_1(act_, xq, I, Q, stream_);
        df2_proj(w_.matrix_type, w_.down[l], act_, d_r ? xq : nullptr, mlp_, I, N, Q, stream_);
        conv_rows(mlp_, dyn_ + (size_t) g_.conv_kernel * (size_t) groups, projected,
                  w_.ffn_conv_base[l] + (size_t) N * (size_t) g_.conv_kernel, inpL_, inpL_, Q, q, N,
                  g_.conv_group, g_.conv_kernel, stream_);
    }
    if (kept < B && m > 1 && projected > N) {   // the uncut form: the kept rows put together here
        gather_rows(xn_, inpL_, N, m, B, 0, kept, stream_);
        rms_norm(xn_, w_.out_norm, g_.eps, N, m * kept, fn, stream_);
    } else {
        rms_norm(inpL_, w_.out_norm, g_.eps, N, m * kept, fn, stream_);
    }
    drain(stream_);
    for (int64_t i = 0; i < m; ++i) have_ctx_ = std::max(have_ctx_, chats[i].pos);
}

void Dflash2::select(const float* fn, int32_t anchor, const DFlash2Head& hd, int32_t* drafts,
                     float* probs, int64_t want) {
    const int64_t D = want > 0 ? std::min<int64_t>(want, g_.block - 1) : g_.block - 1;   // the drafts made
    const DFlash2Chat own{ring_, 0, anchor};
    select_pass(fn, g_.block, &own, 1, D, hd, drafts, probs);
}

/// The tail for m conversations: fn holds fn_rows rows each, of which rows 1..D draft.
void Dflash2::select_pass(const float* fn, int64_t fn_rows, const DFlash2Chat* chats, int64_t m, int64_t D,
                          const DFlash2Head& hd, int32_t* drafts, float* probs) {
    if (w_.sel_hidden == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2::select: weights not bound");
    if (fn == nullptr || hd.win == nullptr || hd.w == nullptr || drafts == nullptr || probs == nullptr)
        throw std::invalid_argument("glimmer::kernels::Dflash2::select: a pointer is null");
    if (hd.vocab != g_.vocab)
        throw std::invalid_argument(
            "glimmer::kernels::Dflash2::select: the head's vocabulary disagrees with the geometry");
    if (hd.width < 1)
        throw std::invalid_argument("glimmer::kernels::Dflash2::select: the window width is below 1");
    const int64_t N = g_.n_embd, R = g_.rank, TK = g_.top_k, T = m * D;
    const float* rows = fn + N;   // the first block's mask rows; several blocks' are put together
    if (m > 1) {
        gather_rows(xn_, fn, N, m, fn_rows, 1, D, stream_);
        rows = xn_;
    }
    // The head and the selector's gate are this round's last two matrices (PLAN-gl-fast-routes.md
    // steps 2 and 3).  The head's weight is quantised like the drafter's own, so its input is
    // quantised once and head_q - the routed entry - reads it; a shape the route refuses, and the
    // switch off (the default), keep today's head() on the f32 activations, byte for byte.  The
    // selector's gate is a float matrix: it takes df2_gemv_wide when the route is on.
    uint8_t* const hxq = maya::kernels::glm_mmvq_on() ? xq_scratch((size_t) T * q8_1_row_bytes(N)) : nullptr;
    const bool h_r = df2_routes(hd.type, N, hd.vocab, hxq);
    if (h_r) {
        quantize_q8_1(rows, hxq, N, T, stream_);
        head_q(hd.type, hd.w, hxq, hd.win, N, hd.vocab, T, hd.width, 0, hd.vocab, hd.logit_scale,
               hd.softcap, stream_);
    } else {
        head(hd.type, hd.w, rows, hd.win, N, hd.vocab, T, hd.width, 0, hd.vocab, hd.logit_scale,
             hd.softcap, stream_);
    }
    df2_topk(hd.win, hd.width * hd.vocab, hd.vocab, T, TK, topval_, toptok_, stream_);
    df2_proj(w_.conv_type, w_.sel_hidden, rows, nullptr, hp_, N, R, T, stream_);
    Anchors a{};
    for (int64_t i = 0; i < m; ++i) a.tok[i] = chats[i].anchor;
    select_rows(hp_, topval_, toptok_, w_.cb_type, w_.pred_cb, w_.succ_cb, R, TK, D, a, m, drafts, probs, stream_);
    drain(stream_);
}

void Dflash2::draft_chats(const DFlash2Chat* chats, int64_t m, int64_t want, const DFlash2Head& hd, float* fn,
                          int32_t* drafts, float* probs) {
    if (fn == nullptr)
        throw std::invalid_argument("glimmer::kernels::Dflash2::draft_chats: fn is null");
    const int64_t B = g_.block, D = want > 0 ? std::min<int64_t>(want, B - 1) : B - 1;
    for (int64_t i = 0; i < m; i += chats_) {
        const int64_t k = std::min<int64_t>(chats_, m - i);
        block_pass(chats + i, k, D, fn);
        select_pass(fn, D < B - 1 ? D + 1 : B, chats + i, k, D, hd, drafts + i * D, probs + i * D);
    }
}

void Dflash2::draft(const float* taps, int64_t n_new, int64_t pos0, int32_t anchor,
                    const DFlash2Head& hd, int32_t* drafts, float* probs) {
    // the round's final-norm buffer: this backend's pointer space is the device's, so the
    // composition stages it there (a malloc per round - correctness-first, as everywhere here)
    float* fn = (float*) xcuda_malloc((size_t) g_.block * (size_t) g_.n_embd * sizeof(float));
    block(taps, n_new, pos0, anchor, fn);
    select(fn, anchor, hd, drafts, probs);
    xcuda_free(fn);
}
