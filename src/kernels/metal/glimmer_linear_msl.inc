// src/kernels/metal/glimmer_linear_msl.inc - glimmer_linear.cu's kernels in MSL, compiled at run time by glimmer_linear.cpp.
// Same block formats and per-element rules as glimmer_linear_body.inc; Metal has no double, so a dot is 32 lanes' f32 sums.
R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GemvPart { device const uchar* w; device float* y; uint n_out, groups; };
struct GemvArgs {
    device const uchar* w; device const uchar* x; device float* y; ulong wrow, xrow, yrow; uint n_in, n_out;
    float scale, cap, inv_cap; uint rows;   // the head's epilogue (glimmer_linear_body.inc head_epilogue); 1 and 0 elsewhere
    GemvPart parts[4];   // the Q4_K x q8_1 kernels' matrices, all over x: small ones share a launch, or most of the GPU waits
};
inline GemvPart part_of(constant GemvArgs& a, thread uint& g) {
    int i = 0;
    while (i < 3 && g >= a.parts[i].groups) g -= a.parts[i++].groups;
    return a.parts[i];
}
struct QuantArgs { device const float* x; device uchar* xq; uint blocks; };
struct NormArgs { device const float* x; device const float* w; device float* y; float eps; uint n; };
struct SiluArgs { device const float* gate; device const float* up; device float* act; device uchar* actq; ulong n; };
struct SandwichArgs {
    device const float* y; device const float* xin; device const float* post_w; device const float* pre_w;
    device float* res; device float* pre; device uchar* preq; float eps_post; float eps; uint n;
};

// One q8_1 block (fp16 scale, fp16 sum of the floats, 32 codes) by one simdgroup, a lane a value.
inline void put_q81(float x, device uchar* out, uint lane) {
    float amax = fabs(x), sum = x;
    for (ushort off = 16; off > 0; off >>= 1) {
        amax = fmax(amax, simd_shuffle_xor(amax, off));
        sum += simd_shuffle_xor(sum, off);
    }
    const float d = fmin(amax / 127.0f, 65504.0f);
    if (lane == 0) {
        device half* h = (device half*) out;
        h[0] = half(d);
        h[1] = half(clamp(sum, -65504.0f, 65504.0f));
    }
    ((device char*) out)[4 + lane] = amax == 0.0f ? char(0) : char(clamp(round(x / d), -127.0f, 127.0f));
}

// Element `lane` of a weight row's 32-value chunk c, by ggml type id.
template <int T> inline float weight(device const uchar* w, uint c, uint lane);
template <> inline float weight<0>(device const uchar* w, uint c, uint lane) { return ((device const float*) w)[c * 32 + lane]; }
template <> inline float weight<1>(device const uchar* w, uint c, uint lane) { return float(((device const half*) w)[c * 32 + lane]); }
template <> inline float weight<30>(device const uchar* w, uint c, uint lane) { return as_type<float>(uint(((device const ushort*) w)[c * 32 + lane]) << 16); }
template <> inline float weight<12>(device const uchar* w, uint c, uint lane) {
    device const uchar* b = w + ulong(c >> 3) * 144;
    const uint j = c & 7;
    device const uchar* s = b + 4;
    uint sc, m;
    if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
    const uint q = b[16 + 32 * (j >> 1) + lane];
    device const half* h = (device const half*) b;
    return float(h[0]) * float(sc) * float((j & 1) ? q >> 4 : q & 15) - float(h[1]) * float(m);
}

template <bool Q> inline float act(device const uchar* x, uint c, uint lane);
template <> inline float act<false>(device const uchar* x, uint c, uint lane) { return ((device const float*) x)[c * 32 + lane]; }
template <> inline float act<true>(device const uchar* x, uint c, uint lane) {
    device const uchar* b = x + ulong(c) * 36;
    return float(((device const char*) b)[4 + lane]) * float(*(device const half*) b);
}

// One simdgroup an output: its weight row is read once for all R activation rows.
template <int T, bool Q, int R>
[[max_total_threads_per_threadgroup(128)]] kernel void gemv(constant GemvArgs& a [[buffer(0)]],
        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint o = tg * 4 + sg;
    if (o >= a.n_out) return;
    device const uchar* w = a.w + ulong(o) * a.wrow;
    float acc[R];
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (uint c = 0; c < a.n_in / 32; ++c) {
        const float v = weight<T>(w, c, lane);
        for (int r = 0; r < R; ++r) acc[r] += v * act<Q>(a.x + ulong(r) * a.xrow, c, lane);
    }
    for (int r = 0; r < R; ++r) {
        const float s = simd_sum(acc[r]) * a.scale;
        if (lane == 0) a.y[ulong(r) * a.yrow + o] = a.cap > 0.0f ? precise::tanh(s * a.inv_cap) * a.cap : s;
    }
}
#define GEMV(T, Q, R) template [[host_name("gemv_t" #T "_" #Q "_r" #R)]] kernel void gemv<T, Q, R>(constant GemvArgs&, uint, uint, uint);
#define GEMV_R(T, Q) GEMV(T, Q, 1) GEMV(T, Q, 2) GEMV(T, Q, 3) GEMV(T, Q, 4) GEMV(T, Q, 5) GEMV(T, Q, 6) GEMV(T, Q, 7) GEMV(T, Q, 8)
GEMV_R(0, false) GEMV_R(0, true) GEMV_R(1, false) GEMV_R(1, true) GEMV_R(12, false) GEMV_R(30, false) GEMV_R(30, true)

// Q4_K by q8_1, one activation row: a simdgroup owns 3 outputs, a lane 32 weights of every fourth 256-weight block (8 of
// each of 4 sub-blocks, so a block's header is unpacked for 32 weights at once; llama.cpp's kernel_mul_mv_q4_K layout, MIT).
// The nibbles stay in place in their 16 bits and the products and sums are integers a float holds exactly; the scales
// come after them.
constant int T = 3;
[[max_total_threads_per_threadgroup(128)]] kernel void gemv_q4k(constant GemvArgs& a [[buffer(0)]],
        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const GemvPart part = part_of(a, tg);
    const uint o0 = (tg * 4 + sg) * T;
    if (o0 >= part.n_out) return;
    device const uchar* w[T];
    for (int t = 0; t < T; ++t) w[t] = part.w + ulong(min(o0 + t, part.n_out - 1)) * a.wrow;
    const uint h = (lane >> 2) & 1, at = lane & 3;   // sub-blocks 2h, 2h + 1, 2h + 4, 2h + 5; values 8 at .. 8 at + 7 of each
    float acc[T];
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (uint b = lane >> 3; b < a.n_in / 256; b += 4) {
        float4 x[4][2];
        float4 dx, xm;
        for (uint i = 0; i < 4; ++i) {
            device const uchar* q = a.x + b * 288 + (h * 2 + (i & 1) + (i >> 1) * 4) * 36;
            const uint2 c = uint2(*(device const packed_uint2*) (q + 4 + 8 * at));
            const float4 u = float4(as_type<char4>(c.x)), v = float4(as_type<char4>(c.y));
            x[i][0] = float4(u.xz, v.xz), x[i][1] = float4(u.yw, v.yw);   // the even and the odd values
            dx[i] = float(*(device const half*) q);
            const float4 s = x[i][0] + x[i][1];
            xm[i] = dx[i] * (s.x + s.y + s.z + s.w);
        }
        for (int t = 0; t < T; ++t) {
            device const uchar* k = w[t] + b * 144;
            device const ushort* sc = (device const ushort*) (k + 4) + h;
            const ushort s0 = sc[0], s1 = sc[2], s2 = sc[4];
            const float4 ws = float4(uchar4(as_type<uchar2>(ushort(s0 & 0x3F3F)), as_type<uchar2>(ushort((s2 & 0x0F0F) | ((s0 & 0xC0C0) >> 2)))));
            const float4 wm = float4(uchar4(as_type<uchar2>(ushort(s1 & 0x3F3F)), as_type<uchar2>(ushort(((s2 >> 4) & 0x0F0F) | ((s1 & 0xC0C0) >> 2)))));
            const float2 dm = float2(*(device const half2*) k);
            device const uchar* q = k + 16 + 32 * h + 8 * at;
            float4 v;   // the four sub-blocks' dots
            for (uint i = 0; i < 2; ++i) {
                const ushort4 c = ushort4(*(device const packed_ushort4*) (q + 64 * i));
                v[2 * i] = dot(float4(c & 0x000F), x[2 * i][0]) + 0.00390625f * dot(float4(c & 0x0F00), x[2 * i][1]);
                v[2 * i + 1] = 0.0625f * dot(float4(c & 0x00F0), x[2 * i + 1][0]) + 0.000244140625f * dot(float4(c & 0xF000), x[2 * i + 1][1]);
            }
            acc[t] += dm.x * dot(ws * dx, v) - dm.y * dot(wm, xm);
        }
    }
    for (int t = 0; t < T; ++t) {
        const float s = simd_sum(acc[t]) * a.scale;
        if (lane == 0 && o0 + t < part.n_out) part.y[o0 + t] = a.cap > 0.0f ? precise::tanh(s * a.inv_cap) * a.cap : s;
    }
}

// Q4_K by q8_1, eight activation rows a tile, on the matrix units.  A simdgroup owns TILES x 8 outputs, four of them
// a threadgroup, and walks the whole input, 64 weights (sub-blocks 2p and 2p + 1) a round.  One tile keeps the GPU's cores
// busy at eight rows, three save input reads when sixteen rows give twice the threadgroups.  Lane l holds matrix row fm and the
// columns fn, fn + 1 (the lane layout and the interleaved byte order are llama.cpp's kernel_mul_mv_mma and
// muse-glimmer-apple-silicon's Q4_K version of it, both MIT).  Integer activations keep every product and sum exact, as in
// gemv_q4k.  mma_prep lays the eight rows out once a launch as the lanes read them: unpacking them in every simdgroup
// took a quarter of the time.
struct Cell {   // 64 values of eight rows, by sub-block (32 values)
    half2 b[2][32][4];   // [lane][step]: the lane's two rows
    float2 dx[2][4], xm[2][4];   // [pair of rows]: the scale, and the scale x the values' sum
};   // 1,152 bytes: kCell in glimmer_linear.cpp
[[max_total_threads_per_threadgroup(32)]] kernel void mma_prep(constant GemvArgs& a [[buffer(0)]],
        uint2 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device Cell& o = ((device Cell*) a.w)[g.y * (a.n_in / 64) + g.x];
    const uint fm = ((l >> 2) & 4) + ((l >> 1) & 3), fn = ((l >> 2) & 2) * 2 + (l & 1) * 2;
    const uint at = 4 + 8 * (fm >> 1) + 2 * (fm & 1);
    for (int h = 0; h < 2; ++h) {
        short2 u = 0;
        half2 b[4];
        float2 dx;
        for (int e = 0; e < 2; ++e) {
            device const uchar* y = a.x + ulong(min(g.y * 8 + fn + e, a.rows - 1)) * a.xrow + g.x * 72 + h * 36;
            const char4 v = as_type<char4>(ushort2(*(device const ushort*) (y + at), *(device const ushort*) (y + at + 4)));
            for (int i = 0; i < 4; ++i) b[i][e] = half(v[i]);
            u[e] = short(v.x) + short(v.y) + short(v.z) + short(v.w);
            dx[e] = float(*(device const half*) y);
        }
        for (int i = 0; i < 4; ++i) o.b[h][l][i] = b[i];
        u += simd_shuffle_xor(u, 2); u += simd_shuffle_xor(u, 4); u += simd_shuffle_xor(u, 16);
        if (fm == 0) o.dx[h][fn >> 1] = dx, o.xm[h][fn >> 1] = dx * float2(u);
    }
}
template <int TILES>
[[max_total_threads_per_threadgroup(128)]] kernel void mma_q4k(constant GemvArgs& a [[buffer(0)]],
        uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    const uint fm = ((l >> 2) & 4) + ((l >> 1) & 3), fn = ((l >> 2) & 2) * 2 + (l & 1) * 2;
    uint tg = g.x;   // g.y: the eight rows
    const GemvPart part = part_of(a, tg);
    const uint o0 = (tg * 4 + sg) * 8 * TILES;
    if (o0 >= part.n_out) return;
    device const uchar* w[TILES];
    for (int t = 0; t < TILES; ++t) w[t] = part.w + ulong(min(o0 + 8 * t + fm, part.n_out - 1)) * a.wrow;
    device const Cell* cell = (device const Cell*) a.x + g.y * (a.n_in / 64);
    float2 acc[TILES];
    for (int t = 0; t < TILES; ++t) acc[t] = 0.0f;
    for (uint c = 0; c < a.n_in / 64; ++c) {
        const uint p = c & 3, sh = (p & 1) * 16;
        const bool low = p < 2;
        device const Cell& e = cell[c];
        half2 b[2][4];
        float2 dx[2], xm[2];
        for (int h = 0; h < 2; ++h) {
            const half2x4 z = *(device const half2x4*) e.b[h][l];
            b[h][0] = z[0].xy, b[h][1] = z[0].zw, b[h][2] = z[1].xy, b[h][3] = z[1].zw;
            dx[h] = e.dx[h][fn >> 1], xm[h] = e.xm[h][fn >> 1];
        }
        for (int t = 0; t < TILES; ++t) {
            device const uint* k = (device const uint*) (w[t] + (c >> 2) * 144);
            const uint s0 = k[1] >> sh, s1 = k[2] >> sh, s2 = k[3] >> sh;
            const uint2 q = ((device const uint2*) (k + 4 + 8 * p))[fn >> 1];
            const uint sc = low ? s0 & 0x3F3F : (s2 & 0x0F0F) | ((s0 >> 2) & 0x3030);
            const uint mn = low ? s1 & 0x3F3F : ((s2 >> 4) & 0x0F0F) | ((s1 >> 2) & 0x3030);
            const float2 dm = float2(as_type<half2>(k[0]));
            const float2 ws = dm.x * float2(sc & 0xFF, sc >> 8) * float2(1.0f, 0.0625f), wm = dm.y * float2(mn & 0xFF, mn >> 8);
            for (int h = 0; h < 2; ++h) {
                simdgroup_float8x8 m = make_filled_simdgroup_matrix<float, 8>(0.0f);
                for (int i = 0; i < 4; ++i) {
                    const uint qv = (q[i >> 1] >> (8 * (i & 1))) & (h ? 0x00F000F0u : 0x000F000Fu);
                    const half2 f = as_type<half2>(qv | 0x64006400u) - 1024.0h;   // exact: q < 1024 (the high nibbles stay in place: 16 q)
                    simdgroup_half8x8 ma, mb;
                    ma.thread_elements()[0] = f.x, ma.thread_elements()[1] = f.y;
                    mb.thread_elements()[0] = b[h][i].x, mb.thread_elements()[1] = b[h][i].y;
                    simdgroup_multiply_accumulate(m, ma, mb, m);
                }
                const float2 dot = float2(m.thread_elements()[0], m.thread_elements()[1]);
                acc[t] += dx[h] * ws[h] * dot - wm[h] * xm[h];
            }
        }
    }
    for (int t = 0; t < TILES; ++t)
        for (int e = 0; e < 2; ++e) {
            const uint o = o0 + 8 * t + fm, row = g.y * 8 + fn + e;
            const float v = acc[t][e] * a.scale;
            if (o < part.n_out && row < a.rows) part.y[ulong(row) * (a.yrow ? a.yrow : part.n_out) + o] = a.cap > 0.0f ? precise::tanh(v * a.inv_cap) * a.cap : v;
        }
}
template [[host_name("mma_q4k_t1")]] kernel void mma_q4k<1>(constant GemvArgs&, uint2, uint, uint);
template [[host_name("mma_q4k_t3")]] kernel void mma_q4k<3>(constant GemvArgs&, uint2, uint, uint);

[[max_total_threads_per_threadgroup(256)]] kernel void quantize_q8_1(constant QuantArgs& a [[buffer(0)]],
        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg * 8 + sg;
    if (b < a.blocks) put_q81(a.x[ulong(b) * 32 + lane], a.xq + ulong(b) * 36, lane);
}

[[max_total_threads_per_threadgroup(256)]] kernel void silu_mul(constant SiluArgs& a [[buffer(0)]],
        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const ulong b = ulong(tg) * 8 + sg, i = b * 32 + lane;
    if (b * 32 >= a.n) return;
    float v = 0.0f;
    if (i < a.n) {
        const float g = a.gate[i];
        v = g / (1.0f + precise::exp(-g)) * a.up[i];
        if (a.act) a.act[i] = v;
    }
    if (a.actq) put_q81(v, a.actq + b * 36, lane);   // (the launcher asks for it only when 32 divides a row)
}

inline float group_sum(float v, threadgroup float* ws, uint sg) {
    ws[sg] = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < 8; ++i) t += ws[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}
inline float rms_scale(float ss, uint n, float eps) { return 1.0f / precise::sqrt(ss / float(n) + eps); }

// One threadgroup a row.
[[max_total_threads_per_threadgroup(256)]] kernel void rms_norm(constant NormArgs& a [[buffer(0)]],
        uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[8];
    const uint t = sg * 32 + lane;
    device const float* x = a.x + ulong(row) * a.n;
    float ss = 0.0f;
    for (uint i = t; i < a.n; i += 256) ss += x[i] * x[i];
    const float s = rms_scale(group_sum(ss, ws, sg), a.n, a.eps);
    for (uint i = t; i < a.n; i += 256) a.y[ulong(row) * a.n + i] = x[i] * s * (a.w ? a.w[i] : 1.0f);
}

[[max_total_threads_per_threadgroup(256)]] kernel void sandwich(constant SandwichArgs& a [[buffer(0)]],
        uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ws[8];
    const uint t = sg * 32 + lane;
    const ulong at = ulong(row) * a.n;
    float ss = 0.0f;
    for (uint i = t; i < a.n; i += 256) ss += a.y[at + i] * a.y[at + i];
    const float s1 = rms_scale(group_sum(ss, ws, sg), a.n, a.eps_post);
    ss = 0.0f;
    for (uint i = t; i < a.n; i += 256) {
        const float r = a.y[at + i] * s1 * (a.post_w ? a.post_w[i] : 1.0f) + a.xin[at + i];
        a.res[at + i] = r;
        ss += r * r;
    }
    const float s2 = rms_scale(group_sum(ss, ws, sg), a.n, a.eps);
    for (uint i = t; i < a.n; i += 256) {   // a thread reads back only what it wrote
        const float p = a.res[at + i] * s2 * (a.pre_w ? a.pre_w[i] : 1.0f);
        a.pre[at + i] = p;
        if (a.preq) put_q81(p, a.preq + (at + i) / 32 * 36, lane);
    }
}

// BF16 by f32 activations for 2 rows and more on the 8 x 8 matrices, float throughout: a threadgroup owns 16 outputs x 8
// rows and its 8 simdgroups an eighth of the input each (these matrices are too small to fill the GPU by outputs alone).
[[max_total_threads_per_threadgroup(256)]] kernel void mma_bf16(constant GemvArgs& a [[buffer(0)]],
        uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    threadgroup float4 parts[256];
    const uint fm = ((l >> 2) & 4) + ((l >> 1) & 3), fn = ((l >> 2) & 2) * 2 + (l & 1) * 2;
    device const ushort* w[2];
    for (uint i = 0; i < 2; ++i) w[i] = (device const ushort*) (a.w + ulong(min(g.x * 16 + 8 * i + fm, a.n_out - 1)) * a.wrow);
    device const float* x0 = (device const float*) (a.x + ulong(min(g.y * 8 + fn, a.rows - 1)) * a.xrow);
    device const float* x1 = (device const float*) (a.x + ulong(min(g.y * 8 + fn + 1, a.rows - 1)) * a.xrow);
    simdgroup_float8x8 m[2];
    m[0] = m[1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const uint n = a.n_in / 8;
    for (uint c = sg * n / 8 * 8; c < (sg + 1) * n / 8 * 8; c += 8) {
        simdgroup_float8x8 ma, mb;
        mb.thread_elements()[0] = x0[c + fm], mb.thread_elements()[1] = x1[c + fm];
        for (uint i = 0; i < 2; ++i) {
            const uint2 v = uint2(*(device const packed_ushort2*) (w[i] + c + fn)) << 16;
            ma.thread_elements()[0] = as_type<float>(v.x), ma.thread_elements()[1] = as_type<float>(v.y);
            simdgroup_multiply_accumulate(m[i], ma, mb, m[i]);
        }
    }
    parts[t] = float4(m[0].thread_elements()[0], m[0].thread_elements()[1], m[1].thread_elements()[0], m[1].thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) return;
    float4 sum = 0.0f;
    for (uint i = l; i < 256; i += 32) sum += parts[i];
    for (uint i = 0; i < 4; ++i) {
        const uint o = g.x * 16 + 8 * (i >> 1) + fm, row = g.y * 8 + fn + (i & 1);
        const float v = sum[i] * a.scale;
        if (o < a.n_out && row < a.rows) a.y[ulong(row) * a.yrow + o] = a.cap > 0.0f ? precise::tanh(v * a.inv_cap) * a.cap : v;
    }
}
)MSL"
