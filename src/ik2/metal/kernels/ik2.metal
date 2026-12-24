// src/ik2/metal/kernels/ik2.metal - Inkling-2-Mini's decode ops on Metal; each kernel's arithmetic is the function of
// the same name in ../ik2_metal_ref.hpp (the parity tests hold them to it).  Compiled at run time by mtl_rt.
//
// Row dots read the GGUF blocks as the file holds them, a "unit" of 16 values a lane: NVFP4's sub-block (8 bytes and
// its UE4M3 scale), half a Q8_0 block; the K-quants (not in UD-Q4_K_XL) go through the generic value decoder.

constant int kF16 = 1, kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kNVFP4 = 40;
constant float kNV[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float ue4m3(uchar x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF, m = x & 7;
    return e == 0 ? ldexp((float) m, -10) : ldexp(1.0f + (float) m / 8.0f, e - 8);
}
// the precise tanh: fast math's is off everywhere (Inkling-2-Mini's KL to the CPU ops 2.6e-4 -> 5.7e-6) and zeroed
// a saturated SwiGLU (g / gcap = 43.7) on an M2 Max
inline float tanh_(float x) { return precise::tanh(x); }
inline float h16(device const uchar* b) { return (float) as_type<half>(ushort(b[0] | (b[1] << 8))); }

// one value of a block row (ref decode_value)
inline float decode_value(int type, device const uchar* blocks, ulong v) {
    if (type == kNVFP4) {
        device const uchar* b = blocks + (v / 64) * 36;
        const int i = (int) (v % 64), sb = i / 16, j = i % 16;
        const uchar byte = b[4 + sb * 8 + (j & 7)];
        return kNV[j < 8 ? (byte & 0xF) : (byte >> 4)] * ue4m3(b[sb]);
    }
    if (type == kQ8_0) {
        device const uchar* b = blocks + (v / 32) * 34;
        return h16(b) * (float) (char) b[2 + v % 32];
    }
    if (type == kQ4_K || type == kQ5_K) {
        const bool five = type == kQ5_K;
        device const uchar* b = blocks + (v / 256) * (five ? 176 : 144);
        const int i = (int) (v % 256), j64 = i / 64, half_ = (i % 64) / 32, l = i % 32;
        const float d = h16(b), mn = h16(b + 2);
        device const uchar* q = b + 4;
        const int is = 2 * j64 + half_;
        int sc, mm;
        if (is < 4) {
            sc = q[is] & 63, mm = q[is + 4] & 63;
        } else {
            sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4), mm = (q[is + 4] >> 4) | ((q[is] >> 6) << 4);
        }
        const uchar lo = b[(five ? 48 : 16) + 32 * j64 + l];
        int val = half_ ? (lo >> 4) : (lo & 0xF);
        if (five) val += ((b[16 + l] >> (2 * j64 + half_)) & 1) ? 16 : 0;
        return d * (float) sc * (float) val - mn * (float) mm;
    }
    if (type == kQ6_K) {
        device const uchar* b = blocks + (v / 256) * 210;
        const int i = (int) (v % 256), n = i / 128, lq = i % 128, qd = lq / 32, l = lq % 32;
        device const uchar* ql = b + n * 64;
        device const uchar* qh = b + 128 + n * 32;
        device const char* sc = (device const char*) b + 192 + n * 8;
        const float d = h16(b + 208);
        const uchar lo = ql[l + ((qd & 1) ? 32 : 0)];
        const int nib = qd >= 2 ? (lo >> 4) : (lo & 0xF);
        const int q = (int) (char) (nib | (((qh[l] >> (2 * qd)) & 3) << 4)) - 32;
        return d * (float) sc[l / 16 + 2 * qd] * (float) q;
    }
    return 0.0f;
}
inline ulong row_bytes(int type, int K) {
    if (type == kNVFP4) return (ulong) K * 36 / 64;
    if (type == kQ8_0) return (ulong) K * 34 / 32;
    if (type == kQ4_K) return (ulong) K * 144 / 256;
    if (type == kQ5_K) return (ulong) K * 176 / 256;
    if (type == kQ6_K) return (ulong) K * 210 / 256;
    if (type == kF16) return (ulong) K * 2;
    return 0;
}

// x as float or half (the down rows read the FP16 activations)
template <typename X> inline float4 ld4(device const X* x, int i) { return float4(*(device const vec<X, 4>*) (x + i)); }

// one 16-value unit (unit u of a row) decoded: lo = values 0..7, hi = 8..15 of the unit (float4 pairs), scale apart -
// NVFP4's sub-block u (its codes; the UE4M3 scale returned), or half u of Q8_0 block u/2 (int8s; the F16 scale)
struct Unit { float4 a, b, c, d; float s; };   // values 0-3, 4-7, 8-11, 12-15
// an NVFP4 code's doubled e2m1 value from the low 4 bits of q: the magnitudes 0 1 2 3 4 6 8 12 packed as nibbles
// (a shift, not a table: a divergent constant-memory lookup serializes the simdgroup)
inline float nv(uint q) {
    const float m = (float) ((0xC8643210u >> ((q & 7u) * 4u)) & 0xFu);
    return (q & 8u) ? -m : m;
}
// the low nibbles of q's four bytes as values x 2^-15: an e2m1 code s|e|m set into FP16's bits as s at 15 and e m at
// 10..9 reads 2^(e-15) (1 + m/2) (e > 0) or m 2^-15 (e = 0) - the doubled e2m1 value times 2^-15, exactly
inline float4 nv4(uint q) {
    const uint t = q & 0x0F0F0F0Fu;
    const uint p01 = (t & 0xFu) | ((t & 0xF00u) << 8), p23 = ((t >> 16) & 0xFu) | ((t >> 8) & 0xF0000u);
    const uint b01 = ((p01 & 0x70007u) << 9) | ((p01 & 0x80008u) << 12);
    const uint b23 = ((p23 & 0x70007u) << 9) | ((p23 & 0x80008u) << 12);
    return float4(float2(as_type<half2>(b01)), float2(as_type<half2>(b23)));
}
template <int TY> inline Unit unit_decode(device const uchar* row, int u) {
    Unit w;
    if (TY == kNVFP4) {
        device const uchar* b = row + (u >> 2) * 36;
        const int sb = u & 3;
        const uint2 q = *(device const uint2*) (b + 4 + sb * 8);   // (36-byte blocks: 4-aligned)
        w.a = nv4(q.x), w.b = nv4(q.y), w.c = nv4(q.x >> 4), w.d = nv4(q.y >> 4);
        w.s = ue4m3(b[sb]) * 32768.0f;   // (nv4's values are the codes x 2^-15)
    } else {   // Q8_0
        device const uchar* b = row + (u >> 1) * 34;
        device const char* q = (device const char*) (b + 2 + (u & 1) * 16);
        w.a = float4(q[0], q[1], q[2], q[3]), w.b = float4(q[4], q[5], q[6], q[7]);
        w.c = float4(q[8], q[9], q[10], q[11]), w.d = float4(q[12], q[13], q[14], q[15]);
        w.s = h16(b);
    }
    return w;
}
template <typename X> inline float unit_dot_x(thread const Unit& w, device const X* x, int u) {
    const int base = u * 16;
    return (dot(w.a, ld4(x, base)) + dot(w.b, ld4(x, base + 4)) + dot(w.c, ld4(x, base + 8)) +
            dot(w.d, ld4(x, base + 12))) * w.s;
}

// a row's dots with NT token rows of x (stride K) by one simdgroup: lane-strided units, simd_sum each (NT a
// compile-time count: the accumulators stay in registers)
template <int TY, typename X, int NT>
inline void row_dots(device const uchar* row, device const X* x, int K, ushort lane, thread float* out) {
    float a[NT];
    for (int j = 0; j < NT; ++j) a[j] = 0.0f;
    if (TY == kNVFP4 || TY == kQ8_0) {
        for (int u = lane; u < K / 16; u += 32) {
            const Unit w = unit_decode<TY>(row, u);
            for (int j = 0; j < NT; ++j) a[j] += unit_dot_x(w, x + (ulong) j * K, u);
        }
    } else {
        for (int v = lane; v < K; v += 32) {
            const float w = decode_value(TY, row, (ulong) v);
            for (int j = 0; j < NT; ++j) a[j] += w * (float) x[(ulong) j * K + v];
        }
    }
    for (int j = 0; j < NT; ++j) out[j] = simd_sum(a[j]);
}
// one token's dots with NR rows at once (x's 16 values loaded once for all of them)
template <int TY, typename X, int NR>
inline void rows_dot(device const uchar* const thread* rows, device const X* x, int K, ushort lane, thread float* out) {
    float a[NR];
    for (int r = 0; r < NR; ++r) a[r] = 0.0f;
    if (TY == kNVFP4 || TY == kQ8_0) {
        for (int u = lane; u < K / 16; u += 32) {
            const int base = u * 16;
            const float4 x0 = ld4(x, base), x1 = ld4(x, base + 4), x2 = ld4(x, base + 8), x3 = ld4(x, base + 12);
            for (int r = 0; r < NR; ++r) {
                const Unit w = unit_decode<TY>(rows[r], u);
                a[r] += (dot(w.a, x0) + dot(w.b, x1) + dot(w.c, x2) + dot(w.d, x3)) * w.s;
            }
        }
    } else {
        for (int v = lane; v < K; v += 32)
            for (int r = 0; r < NR; ++r) a[r] += decode_value(TY, rows[r], (ulong) v) * (float) x[v];
    }
    for (int r = 0; r < NR; ++r) out[r] = simd_sum(a[r]);
}
// the same over gathered rows: token j's x at x + idx[j] * K
template <int TY, typename X, int NT>
inline void row_dots_idx(device const uchar* row, device const X* x, int K, thread const int* idx, ushort lane,
                         thread float* out) {
    float a[NT];
    for (int j = 0; j < NT; ++j) a[j] = 0.0f;
    if (TY == kNVFP4 || TY == kQ8_0) {
        for (int u = lane; u < K / 16; u += 32) {
            const Unit w = unit_decode<TY>(row, u);
            for (int j = 0; j < NT; ++j) a[j] += unit_dot_x(w, x + (ulong) idx[j] * K, u);
        }
    } else {
        for (int v = lane; v < K; v += 32) {
            const float w = decode_value(TY, row, (ulong) v);
            for (int j = 0; j < NT; ++j) a[j] += w * (float) x[(ulong) idx[j] * K + v];
        }
    }
    for (int j = 0; j < NT; ++j) out[j] = simd_sum(a[j]);
}

// ---------------------------------------------------------------- products

struct MvArgs { int N, K, ty, T; };
// y[T][N] = W . x[T][K]: a simdgroup a row (8 tokens at a time), 8 rows a threadgroup of 256
template <int TY>
inline void mv_body(constant MvArgs& a, device const uchar* W, device const float* x, device float* y, int r, ushort lane) {
    device const uchar* row = W + (ulong) r * row_bytes(a.ty, a.K);
    int t0 = 0;
    for (; t0 + 8 <= a.T; t0 += 8) {
        float o[8];
        row_dots<TY, float, 8>(row, x + (ulong) t0 * a.K, a.K, lane, o);
        if (lane == 0)
            for (int j = 0; j < 8; ++j) y[(ulong) (t0 + j) * a.N + r] = o[j];
    }
    // (the rest at once: the row read once for them, each token's sums those of a one-token product)
    const int n = a.T - t0;
    float o[7];
    device const float* xt = x + (ulong) t0 * a.K;
    switch (n) {
        case 1: row_dots<TY, float, 1>(row, xt, a.K, lane, o); break;
        case 2: row_dots<TY, float, 2>(row, xt, a.K, lane, o); break;
        case 3: row_dots<TY, float, 3>(row, xt, a.K, lane, o); break;
        case 4: row_dots<TY, float, 4>(row, xt, a.K, lane, o); break;
        case 5: row_dots<TY, float, 5>(row, xt, a.K, lane, o); break;
        case 6: row_dots<TY, float, 6>(row, xt, a.K, lane, o); break;
        case 7: row_dots<TY, float, 7>(row, xt, a.K, lane, o); break;
        default: return;
    }
    if (lane == 0)
        for (int j = 0; j < n; ++j) y[(ulong) (t0 + j) * a.N + r] = o[j];
}
kernel void ik2_mv_blocks(constant MvArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                          device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                          uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg * 8 + sg;
    if (r >= a.N) return;
    if (a.ty == kNVFP4) mv_body<kNVFP4>(a, W, x, y, r, lane);
    else if (a.ty == kQ8_0) mv_body<kQ8_0>(a, W, x, y, r, lane);
    else if (a.ty == kQ4_K) mv_body<kQ4_K>(a, W, x, y, r, lane);
    else if (a.ty == kQ5_K) mv_body<kQ5_K>(a, W, x, y, r, lane);
    else mv_body<kQ6_K>(a, W, x, y, r, lane);
}
// one token: two rows a simdgroup, 16 a threadgroup
template <int TY>
inline void mv1_body(constant MvArgs& a, device const uchar* W, device const float* x, device float* y, int r, ushort lane) {
    const ulong rb = row_bytes(a.ty, a.K);
    device const uchar* rows[2] = {W + (ulong) r * rb, W + (ulong) min(r + 1, a.N - 1) * rb};
    float o[2];
    rows_dot<TY, float, 2>(rows, x, a.K, lane, o);
    if (lane == 0) {
        y[r] = o[0];
        if (r + 1 < a.N) y[r + 1] = o[1];
    }
}
kernel void ik2_mv1_blocks(constant MvArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                           device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                           uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const int r = ((int) tg * 8 + sg) * 2;
    if (r >= a.N) return;
    if (a.ty == kNVFP4) mv1_body<kNVFP4>(a, W, x, y, r, lane);
    else if (a.ty == kQ8_0) mv1_body<kQ8_0>(a, W, x, y, r, lane);
    else if (a.ty == kQ4_K) mv1_body<kQ4_K>(a, W, x, y, r, lane);
    else if (a.ty == kQ5_K) mv1_body<kQ5_K>(a, W, x, y, r, lane);
    else mv1_body<kQ6_K>(a, W, x, y, r, lane);
}

// a few tokens (a verify window) by the one-token kernel's own body: grid (T, N / 16), threadgroup (t, rows) - the rows'
// sums are ik2_mv1_blocks' to the bit, neighbouring threadgroups reading the same rows
kernel void ik2_mv1_blocks_t(constant MvArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                             device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    const int r = ((int) tg.y * 8 + sg) * 2, t = (int) tg.x;
    if (r >= a.N) return;
    device const float* xt = x + (ulong) t * a.K;
    device float* yt = y + (ulong) t * a.N;
    if (a.ty == kNVFP4) mv1_body<kNVFP4>(a, W, xt, yt, r, lane);
    else if (a.ty == kQ8_0) mv1_body<kQ8_0>(a, W, xt, yt, r, lane);
    else if (a.ty == kQ4_K) mv1_body<kQ4_K>(a, W, xt, yt, r, lane);
    else if (a.ty == kQ5_K) mv1_body<kQ5_K>(a, W, xt, yt, r, lane);
    else mv1_body<kQ6_K>(a, W, xt, yt, r, lane);
}

// one token's y = W . x for an F16 matrix (K % 4 == 0): 4 rows a threadgroup of 128, a simdgroup a row, 4 values a load
inline void mv1_f16_body(constant MvArgs& a, device const half* W, device const float* x, device float* y, int r,
                         ushort lane) {
    device const half4* w = (device const half4*) (W + (ulong) r * a.K);
    device const float4* xv = (device const float4*) x;
    float s = 0.0f;
    for (int v = lane; v < a.K / 4; v += 32) s += dot(float4(w[v]), xv[v]);
    s = simd_sum(s);
    if (lane == 0) y[r] = s;
}
kernel void ik2_mv1_f16(constant MvArgs& a [[buffer(0)]], device const half* W [[buffer(1)]],
                        device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                        uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg * 4 + sg;
    if (r >= a.N) return;
    mv1_f16_body(a, W, x, y, r, lane);
}
// ... a few tokens by the same body: grid (T, N / 4)
kernel void ik2_mv1_f16_t(constant MvArgs& a [[buffer(0)]], device const half* W [[buffer(1)]],
                          device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg.y * 4 + sg;
    if (r >= a.N) return;
    mv1_f16_body(a, W, x + (ulong) tg.x * a.K, y + (ulong) tg.x * a.N, r, lane);
}
// a few tokens (2 .. 8) by ik2_mv1_f16's sums, the row read once for them: 4 rows a threadgroup of 128
kernel void ik2_mv_f16_rows(constant MvArgs& a [[buffer(0)]], device const half* W [[buffer(1)]],
                            device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                            uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg * 4 + sg;
    if (r >= a.N) return;
    device const half4* w = (device const half4*) (W + (ulong) r * a.K);
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int K4 = a.K / 4, T = min(a.T, 8);
    for (int v = lane; v < K4; v += 32) {
        const float4 wv = float4(w[v]);
        for (int j = 0; j < T; ++j) s[j] += dot(wv, ((device const float4*) (x + (ulong) j * a.K))[v]);
    }
    for (int j = 0; j < T; ++j) {
        const float o = simd_sum(s[j]);
        if (lane == 0) y[(ulong) j * a.N + r] = o;
    }
}
kernel void ik2_mv_f16(constant MvArgs& a [[buffer(0)]], device const half* W [[buffer(1)]],
                       device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const int r = (int) tg * 8 + sg;
    if (r >= a.N) return;
    device const half* w = W + (ulong) r * a.K;
    for (int t0 = 0; t0 < a.T; t0 += 8) {
        const int nt = min(8, a.T - t0);
        float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int v = lane; v < a.K; v += 32) {
            const float wv = (float) w[v];
            for (int j = 0; j < nt; ++j) s[j] += wv * x[(ulong) (t0 + j) * a.K + v];
        }
        for (int j = 0; j < nt; ++j) {
            const float o = simd_sum(s[j]);
            if (lane == 0) y[(ulong) (t0 + j) * a.N + r] = o;
        }
    }
}

// the token embedding rows decoded: grid (K / 256, T)
struct EmbArgs { int K, ty; };
kernel void ik2_emb_rows(constant EmbArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                         constant int* ids [[buffer(2)]], device float* y [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if ((int) gid.x >= a.K) return;
    y[(ulong) gid.y * a.K + gid.x] = decode_value(a.ty, W + (ulong) ids[gid.y] * row_bytes(a.ty, a.K), gid.x);
}

// ---------------------------------------------------------------- norms, elementwise

// a threadgroup's sum of v (256 threads: 8 simdgroups), every thread gets it
inline float tg_sum(float v, threadgroup float* sh, ushort sg, ushort lane, ushort nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (ushort i = 0; i < nsg; ++i) t += sh[i];
    return t;
}

struct RmsArgs { int D; float eps; int has_w; };
kernel void ik2_rms(constant RmsArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                    device const float* w [[buffer(2)]], device float* y [[buffer(3)]],
                    uint row [[threadgroup_position_in_grid]], ushort t [[thread_position_in_threadgroup]],
                    ushort nt [[threads_per_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[32];
    device const float* xr = x + (ulong) row * a.D;
    device float* yr = y + (ulong) row * a.D;
    float s = 0.0f;
    for (int d = t; d < a.D; d += nt) s += xr[d] * xr[d];
    s = tg_sum(s, sh, sg, lane, nt / 32);
    const float rs = 1.0f / sqrt(s / (float) a.D + a.eps);
    for (int d = t; d < a.D; d += nt) yr[d] = xr[d] * rs * (a.has_w ? w[d] : 1.0f);
}

struct NArgs { uint n; float cap; };
kernel void ik2_softcap(constant NArgs& a [[buffer(0)]], device float* x [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) x[i] = a.cap * tanh_(x[i] / a.cap);
}
kernel void ik2_gate_mul(constant NArgs& a [[buffer(0)]], device float* o [[buffer(1)]], device const float* g [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < a.n) o[i] *= 1.0f / (1.0f + exp(-g[i]));
}
kernel void ik2_copy(constant NArgs& a [[buffer(0)]], device const float* s [[buffer(1)]], device float* d [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < a.n) d[i] = s[i];
}

// argmax over n (ties: the lower index); one threadgroup of 1024
kernel void ik2_argmax(constant NArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device int* out [[buffer(2)]],
                       ushort t [[thread_position_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[32];
    threadgroup int si[32];
    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    for (uint i = t; i < a.n; i += 1024)
        if (x[i] > bv) bv = x[i], bi = (int) i;
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const int oi = simd_shuffle_down(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) sv[sg] = bv, si[sg] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        for (int s = 1; s < 32; ++s)
            if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) bv = sv[s], bi = si[s];
        out[0] = bi;
    }
}

// ---------------------------------------------------------------- clips, cache, attention

// the scaled L2 clip of n groups of D in place (G groups a token, token t at position pos0 + t): v = x sc;
// x = v min(1, th / (|v| + 1e-6)) tau, tau = 1 + alpha ln max(1, (pos + 1) / n_floor) where log_scale.  A simdgroup
// a group.
struct ClipArgs { int n, G, D; float th, alpha, n_floor; int pos0, log_scale, has_sc; };
kernel void ik2_l2clip(constant ClipArgs& a [[buffer(0)]], device float* x [[buffer(1)]], device const float* sc [[buffer(2)]],
                       uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const int gi = (int) tg * 8 + sg;
    if (gi >= a.n) return;
    const int g = gi % a.G, t = gi / a.G;
    const float tau = a.log_scale ? 1.0f + a.alpha * log(max(1.0f, ((float) (a.pos0 + t) + 1.0f) / a.n_floor)) : 1.0f;
    device float* xr = x + (ulong) gi * a.D;
    float s = 0.0f;
    for (int d = lane; d < a.D; d += 32) {
        const float v = xr[d] * (a.has_sc ? sc[g * a.D + d] : 1.0f);
        s += v * v;
    }
    s = simd_sum(s);
    const float f = min(1.0f, a.th / (sqrt(s) + 1e-6f)) * tau;
    for (int d = lane; d < a.D; d += 32) xr[d] = xr[d] * (a.has_sc ? sc[g * a.D + d] : 1.0f) * f;
}

// The cache's element: FP16, or E4M3 (SAGUARO_IK2_KV=fp8, as CUDA's: x * scale rounded to nearest even, saturating at
// 448; read back exactly as half, then / scale - a power of two)
inline uchar e4m3_of(float v) {
    const uint u = as_type<uint>(v), ax = u & 0x7FFFFFFFu;
    const uchar sign = (uchar) ((u >> 24) & 0x80u);
    if (ax > 0x7F800000u) return sign | 0x7Fu;
    if (ax >= 0x43E00000u) return sign | 0x7Eu;
    if (ax < 0x3C800000u) return sign | (uchar) (as_type<uint>(as_type<float>(ax) + 16384.0f) - 0x46800000u);
    const uint lsb = (ax >> 20) & 1u;
    return sign | (uchar) (((ax + 0x7FFFFu + lsb) >> 20) - (120u << 3));
}
inline half e4m3_h(uchar q) { return as_type<half>((ushort) (((q & 0x7Fu) << 7) | ((q & 0x80u) << 8))) * 256.0h; }
inline void kv_put(device half* p, float x, float) { *p = (half) x; }
inline void kv_put(device uchar* p, float x, float sc) { *p = e4m3_of(x * sc); }
inline half4 kv_h4(device const half* p, ulong off, half) { return *(device const half4*) (p + off); }
inline half4 kv_h4(device const uchar* p, ulong off, half inv) {
    const uchar4 b = *(device const uchar4*) (p + off);
    return half4(e4m3_h(b.x), e4m3_h(b.y), e4m3_h(b.z), e4m3_h(b.w)) * inv;
}

// k's clip and v's weightless RMS into the cache: a threadgroup a token (slot (pos0 + t) % ring, ring 0: the
// position itself), a simdgroup a K / V head
struct KvArgs { int KV, D, pos0, ring; float th, eps, ksc, vsc; };
#define IK2_KV_WRITE_ARGS(C) constant KvArgs& a [[buffer(0)]], device const float* k [[buffer(1)]], \
    device const float* v [[buffer(2)]], device C* kc [[buffer(3)]], device C* vc [[buffer(4)]], \
    uint t [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
template <typename C> kernel void ik2_kv_write_t(IK2_KV_WRITE_ARGS(C)) {
    if (sg >= a.KV) return;
    const int pos = a.pos0 + (int) t, slot = a.ring > 0 ? pos % a.ring : pos;
    device const float* kp = k + ((ulong) t * a.KV + sg) * a.D;
    device const float* vp = v + ((ulong) t * a.KV + sg) * a.D;
    float sk = 0.0f, sv = 0.0f;
    for (int d = lane; d < a.D; d += 32) sk += kp[d] * kp[d], sv += vp[d] * vp[d];
    sk = simd_sum(sk);
    sv = simd_sum(sv);
    const float f = min(1.0f, a.th / (sqrt(sk) + 1e-6f)), rs = 1.0f / sqrt(sv / (float) a.D + a.eps);
    device C* kd = kc + ((ulong) slot * a.KV + sg) * a.D;
    device C* vd = vc + ((ulong) slot * a.KV + sg) * a.D;
    for (int d = lane; d < a.D; d += 32) kv_put(kd + d, kp[d] * f, a.ksc), kv_put(vd + d, vp[d] * rs, a.vsc);
}
template [[host_name("ik2_kv_write")]] kernel void ik2_kv_write_t<half>(IK2_KV_WRITE_ARGS(half));
template [[host_name("ik2_kv_write_8")]] kernel void ik2_kv_write_t<uchar>(IK2_KV_WRITE_ARGS(uchar));

// The attention, split over the keys: a threadgroup (4 simdgroups, 4 dims a lane, D <= 128) per (head, token, split)
// keeps an online softmax of its keys; ik2_attn_combine merges the splits with the sink.  Query t at pos0 + t reads
// keys lo .. pos (lo = pos - window + 1, at least 0); the relative bias r[t][h] . proj[dist] rides the q . k sum
// (lanes below d_rel / 4 hold r's dims).  part: [T][H][nsplit][D + 2].
struct AttnArgs { int H, Hkv, D, d_rel, pos0, T, kv_cap, extent, window, chunk, nsplit; float qk_scale, kinv, vinv; };
#define IK2_ATTN_SPLIT_ARGS(C) constant AttnArgs& a [[buffer(0)]], device const float* q [[buffer(1)]], \
    device const float* r [[buffer(2)]], device const float* proj [[buffer(3)]], device const C* kc [[buffer(4)]], \
    device const C* vc [[buffer(5)]], device float* part [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
template <typename C> kernel void ik2_attn_split_t(IK2_ATTN_SPLIT_ARGS(C)) {
    threadgroup float shm[4], shl[4];
    threadgroup float4 sha[4][32];
    const int h = (int) tg.x, t = (int) tg.y, s = (int) tg.z, g = h / (a.H / a.Hkv);
    const int qpos = a.pos0 + t, lo = max(0, qpos - a.window + 1), nk = qpos - lo + 1;
    // (each query its own splits, as a one-token pass at its position takes them: the same sums whatever T)
    const int nsq = max(1, min(a.nsplit, (nk + 63) / 64)), chunk = (nk + nsq - 1) / nsq;
    if (s >= nsq) return;
    const bool on = lane * 4 < a.D, ron = lane * 4 < a.d_rel;
    const float4 qv = on ? *(device const float4*) (q + ((ulong) t * a.H + h) * a.D + lane * 4) * a.qk_scale : float4(0.0f);
    const float4 rv = ron ? *(device const float4*) (r + ((ulong) t * a.H + h) * a.d_rel + lane * 4) : float4(0.0f);
    const int j0 = s * chunk, j1 = min(nk, j0 + chunk);
    float m = -INFINITY, l = 0.0f;
    float4 acc = 0.0f;
    for (int j = j0 + sg; j < j1; j += 4) {
        const int kpos = lo + j, dist = qpos - kpos;
        const int slot = a.kv_cap > 0 ? kpos % a.kv_cap : kpos;
        const ulong off = ((ulong) slot * a.Hkv + g) * a.D + (on ? lane * 4 : 0);
        const float4 kv = on ? float4(kv_h4(kc, off, (half) a.kinv)) : float4(0.0f);
        float part_ = dot(qv, kv);
        if (ron && dist < a.extent) part_ += dot(rv, *(device const float4*) (proj + (ulong) dist * a.d_rel + lane * 4));
        const float lg = simd_sum(part_);
        const float mn = max(m, lg);
        const float c = exp(m - mn), p = exp(lg - mn);
        const float4 vv = on ? float4(kv_h4(vc, off, (half) a.vinv)) : float4(0.0f);
        acc = acc * c + p * vv;
        l = l * c + p;
        m = mn;
    }
    if (lane == 0) shm[sg] = m, shl[sg] = l;
    sha[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = -INFINITY;
        for (int i = 0; i < 4; ++i) M = max(M, shm[i]);
        float L = 0.0f;
        float4 A = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const float c = shm[i] == -INFINITY ? 0.0f : exp(shm[i] - M);
            L += shl[i] * c;
            A += sha[i][lane] * c;
        }
        device float* p = part + (((ulong) t * a.H + h) * a.nsplit + s) * (a.D + 2);
        if (on) *(device float4*) (p + 2 + lane * 4) = A;
        if (lane == 0) p[0] = M, p[1] = L;
    }
}
template [[host_name("ik2_attn_split")]] kernel void ik2_attn_split_t<half>(IK2_ATTN_SPLIT_ARGS(half));
template [[host_name("ik2_attn_split_8")]] kernel void ik2_attn_split_t<uchar>(IK2_ATTN_SPLIT_ARGS(uchar));
// grid (H, T), D threads: out[t][h][D] = the splits merged, the sink (value 0) in the denominator
kernel void ik2_attn_combine(constant AttnArgs& a [[buffer(0)]], device const float* part [[buffer(1)]],
                             device const float* sink [[buffer(2)]], device float* out [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]]) {
    const int h = (int) tg.x, t = (int) tg.y;
    const int qpos = a.pos0 + t, nk = qpos - max(0, qpos - a.window + 1) + 1;
    const int ns = max(1, min(a.nsplit, (nk + 63) / 64));
    device const float* p = part + ((ulong) t * a.H + h) * a.nsplit * (a.D + 2);
    const float sk = sink[t * a.H + h];
    float M = sk;
    for (int s = 0; s < ns; ++s) M = max(M, p[s * (a.D + 2)]);
    float L = exp(sk - M), A = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const float ms = p[s * (a.D + 2)];
        if (ms == -INFINITY) continue;
        const float c = exp(ms - M);
        L += p[s * (a.D + 2) + 1] * c;
        A += p[s * (a.D + 2) + 2 + d] * c;
    }
    out[((ulong) t * a.H + h) * a.D + d] = A / L;
}

// ---------------------------------------------------------------- convs, residuals, loop gates

// the folded short conv over T tokens (ref conv4): a thread a channel
// rec (has_rec): the history before, then the T inputs - [3 + T][C], what a verify window's rollback reads
struct ConvArgs { int C, T, heads, has_dyn, has_res, has_rec; };
kernel void ik2_conv4(constant ConvArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device float* hist [[buffer(2)]],
                      device const float* w [[buffer(3)]], device const float* dyn [[buffer(4)]],
                      device const float* res [[buffer(5)]], device float* y [[buffer(6)]], device float* rec [[buffer(7)]],
                      uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int C = a.C;
    float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
    if (a.has_rec) {
        rec[c] = h0, rec[C + c] = h1, rec[2 * C + c] = h2;
        for (int t = 0; t < a.T; ++t) rec[(ulong) (3 + t) * C + c] = x[(ulong) t * C + c];
    }
    const float4 wc = *(device const float4*) (w + c * 4);
    const int hd = (int) c / (C / a.heads);
    for (int t = 0; t < a.T; ++t) {
        const ulong tc = (ulong) t * C + c;
        const float xn = x[tc];
        float s = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * xn;
        if (a.has_dyn) {
            device const float* dc = dyn + (ulong) t * a.heads * 4 + hd * 4;
            s += dc[0] * xn + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
        }
        if (a.has_res) s += res[tc];
        y[tc] = s;
        h0 = h1, h1 = h2, h2 = xn;
    }
    hist[c] = h0, hist[C + c] = h1, hist[2 * C + c] = h2;
}

// conv4 over a chunk with a thread a (channel, token): the same sums as ik2_conv4, the earlier values read from x or
// the history (left as it was: ik2_conv4_hist moves it on after); grid (C / 256, T)
inline float conv_at(device const float* x, device const float* hist, int C, int c, int j) {
    return j >= 0 ? x[(ulong) j * C + c] : hist[(3 + j) * C + c];
}
kernel void ik2_conv4p(constant ConvArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                       device const float* hist [[buffer(2)]], device const float* w [[buffer(3)]],
                       device const float* dyn [[buffer(4)]], device const float* res [[buffer(5)]],
                       device float* y [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x, t = (int) gid.y, C = a.C;
    if (c >= C) return;
    const float h0 = conv_at(x, hist, C, c, t - 3), h1 = conv_at(x, hist, C, c, t - 2), h2 = conv_at(x, hist, C, c, t - 1);
    const ulong tc = (ulong) t * C + c;
    const float xn = x[tc];
    const float4 wc = *(device const float4*) (w + c * 4);
    float s = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * xn;
    if (a.has_dyn) {
        device const float* dc = dyn + (ulong) t * a.heads * 4 + (c / (C / a.heads)) * 4;
        s += dc[0] * xn + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
    }
    if (a.has_res) s += res[tc];
    y[tc] = s;
}
kernel void ik2_conv4_hist(constant ConvArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                           device float* hist [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int C = a.C, T = a.T;
    const float h0 = conv_at(x, hist, C, c, T - 3), h1 = conv_at(x, hist, C, c, T - 2), h2 = conv_at(x, hist, C, c, T - 1);
    hist[c] = h0, hist[C + c] = h1, hist[2 * C + c] = h2;
}

// the attention residual: a threadgroup (256) a (query, token) over the n states; state i of token t at
// st + i * st_stride + t * C (floats); out [nq][T][C]
struct ResArgs { int n, C, st_stride, T; float eps; };
kernel void ik2_attn_res(constant ResArgs& a [[buffer(0)]], device const float* st [[buffer(1)]], device const float* q [[buffer(2)]],
                         device float* out [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                         ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[32];
    threadgroup float p[32];
    const int C = a.C, qi = (int) tg.x, tok = (int) tg.y;
    device const float* qr = q + (ulong) qi * C;
    device const float* s0 = st + (ulong) tok * C;
    const float isc = 1.0f / sqrt((float) C);
    for (int i = 0; i < a.n; ++i) {
        device const float* s = s0 + (ulong) i * a.st_stride;
        float ss = 0.0f, dd = 0.0f;
        for (int c = t; c < C; c += 256) ss += s[c] * s[c], dd += qr[c] * s[c];
        ss = tg_sum(ss, sh, sg, lane, 8);
        dd = tg_sum(dd, sh, sg, lane, 8);
        if (t == 0) {
            const float rs = 1.0f / sqrt(ss / (float) C + a.eps);
            p[i] = dd * rs * isc;
            p[16 + i] = rs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY;
    for (int i = 0; i < a.n; ++i) m = max(m, p[i]);
    float sum = 0.0f;
    for (int i = 0; i < a.n; ++i) sum += exp(p[i] - m);
    device float* o = out + ((ulong) qi * a.T + tok) * C;
    for (int c = t; c < C; c += 256) {
        float v = 0.0f;
        for (int i = 0; i < a.n; ++i) v += exp(p[i] - m) / sum * p[16 + i] * s0[(ulong) i * a.st_stride + c];
        o[c] = v;
    }
}

// the loop gate's low-rank code g[t][R] (a threadgroup of 256 a token: the norms, then a simdgroup a rank row)
struct GateArgs { int C, R; float eps; };
kernel void ik2_loop_gate_g(constant GateArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                            device const float* m [[buffer(2)]], device const float* D [[buffer(3)]],
                            device float* g [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    // grid (R / 4, T), 128 threads: each threadgroup the two norms (cheap, cached) and 4 rank rows, a simdgroup a row
    threadgroup float sh[32];
    const int C = a.C, tok = (int) tg.y, r = (int) tg.x * 4 + sg;
    x += (ulong) tok * C, m += (ulong) tok * C, g += (ulong) tok * a.R;
    float sx = 0.0f, sm = 0.0f;
    for (int c = t * 4; c < C; c += 128 * 4) {
        const float4 xv = *(device const float4*) (x + c), mv = *(device const float4*) (m + c);
        sx += dot(xv, xv), sm += dot(mv, mv);
    }
    sx = tg_sum(sx, sh, sg, lane, 4);
    sm = tg_sum(sm, sh, sg, lane, 4);
    if (r >= a.R) return;
    const float rx = 1.0f / sqrt(sx / (float) C + a.eps), rm = 1.0f / sqrt(sm / (float) C + a.eps);
    device const float* dr = D + (ulong) r * 2 * C;
    float ax = 0.0f, am = 0.0f;
    for (int c = lane * 4; c < C; c += 32 * 4) {
        ax += dot(*(device const float4*) (dr + c), *(device const float4*) (x + c));
        am += dot(*(device const float4*) (dr + C + c), *(device const float4*) (m + c));
    }
    ax = simd_sum(ax);
    am = simd_sum(am);
    if (lane == 0) g[r] = rx * ax + rm * am;
}
// y = (1 - tanh(F g)) x + tanh(G g) m: grid (C / 256, T), a thread a channel (x and y may alias)
kernel void ik2_loop_gate_y(constant GateArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                            device const float* m [[buffer(2)]], device const float* F [[buffer(3)]],
                            device const float* G [[buffer(4)]], device const float* g [[buffer(5)]],
                            device float* y [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x, tok = (int) gid.y;
    if (c >= a.C) return;
    device const float* gt = g + (ulong) tok * a.R;
    float f = 0.0f, gn = 0.0f;
    for (int r = 0; r < a.R; ++r) f += F[(ulong) r * a.C + c] * gt[r], gn += G[(ulong) r * a.C + c] * gt[r];
    const ulong i = (ulong) tok * a.C + c;
    y[i] = (1.0f - tanh_(f)) * x[i] + tanh_(gn) * m[i];
}

// the same two over a chunk: the norms a threadgroup a token (nr[t] = rx, rm, as ik2_loop_gate_g sums them), then
// the rank rows over 8 tokens a threadgroup (D, F and G read once for the 8)
kernel void ik2_loop_gate_n(constant GateArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                            device const float* m [[buffer(2)]], device float* nr [[buffer(3)]],
                            uint tok [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[32];
    const int C = a.C;
    x += (ulong) tok * C, m += (ulong) tok * C;
    float sx = 0.0f, sm = 0.0f;
    for (int c = t * 4; c < C; c += 128 * 4) {
        const float4 xv = *(device const float4*) (x + c), mv = *(device const float4*) (m + c);
        sx += dot(xv, xv), sm += dot(mv, mv);
    }
    sx = tg_sum(sx, sh, sg, lane, 4);
    sm = tg_sum(sm, sh, sg, lane, 4);
    if (t == 0) nr[2 * tok] = 1.0f / sqrt(sx / (float) C + a.eps), nr[2 * tok + 1] = 1.0f / sqrt(sm / (float) C + a.eps);
}
kernel void ik2_loop_gate_g8(constant GateArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                             device const float* m [[buffer(2)]], device const float* D [[buffer(3)]],
                             device const float* nr [[buffer(4)]], device float* g [[buffer(5)]],
                             constant int& T [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int C = a.C, t0 = (int) tg.y * 8, nt = min(8, T - t0), r = (int) tg.x * 4 + sg;
    if (r >= a.R) return;
    device const float* dr = D + (ulong) r * 2 * C;
    float ax[8], am[8];
    for (int j = 0; j < 8; ++j) ax[j] = 0.0f, am[j] = 0.0f;
    for (int c = lane * 4; c < C; c += 32 * 4) {
        const float4 d0 = *(device const float4*) (dr + c), d1 = *(device const float4*) (dr + C + c);
        for (int j = 0; j < nt; ++j) {
            ax[j] += dot(d0, *(device const float4*) (x + (ulong) (t0 + j) * C + c));
            am[j] += dot(d1, *(device const float4*) (m + (ulong) (t0 + j) * C + c));
        }
    }
    for (int j = 0; j < nt; ++j) {
        const float sx = simd_sum(ax[j]), sm = simd_sum(am[j]);
        if (lane == 0) g[(ulong) (t0 + j) * a.R + r] = nr[2 * (t0 + j)] * sx + nr[2 * (t0 + j) + 1] * sm;
    }
}
kernel void ik2_loop_gate_y8(constant GateArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                             device const float* m [[buffer(2)]], device const float* F [[buffer(3)]],
                             device const float* G [[buffer(4)]], device const float* g [[buffer(5)]],
                             device float* y [[buffer(6)]], constant int& T [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float gs[8 * 128];   // (R <= 128)
    const int c = (int) tg.x * 256 + tid, t0 = (int) tg.y * 8, nt = min(8, T - t0);
    for (int i = tid; i < nt * a.R; i += 256) gs[(i / a.R) * 128 + i % a.R] = g[(ulong) t0 * a.R + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= a.C) return;
    float f[8], gn[8];
    for (int j = 0; j < 8; ++j) f[j] = 0.0f, gn[j] = 0.0f;
    for (int r = 0; r < a.R; ++r) {
        const float fr = F[(ulong) r * a.C + c], gr = G[(ulong) r * a.C + c];
        for (int j = 0; j < 8; ++j) f[j] += fr * gs[j * 128 + r], gn[j] += gr * gs[j * 128 + r];
    }
    for (int j = 0; j < nt; ++j) {
        const ulong i = (ulong) (t0 + j) * a.C + c;
        y[i] = (1.0f - tanh_(f[j])) * x[i] + tanh_(gn[j]) * m[i];
    }
}

// ---------------------------------------------------------------- the MoE

// the router (ref route), a threadgroup (256) a token: E <= 256, K <= 64.  The K picks one at a time, each the largest
// of sigmoid + bias not yet taken (ties: the lower expert), then ascending.  wt[t][k] gets the down tensor's
// per-expert scale folded in, sgu[t][k] the gate_up one (1 where the tensor has none: the caller's buffers are ones)
struct RouteArgs { int E, K, T; float scale; };
kernel void ik2_route(constant RouteArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]],
                      device const float* bias [[buffer(2)]], device const float* gu_scale [[buffer(3)]],
                      device const float* dn_scale [[buffer(4)]], device int* top [[buffer(5)]],
                      device float* w [[buffer(6)]], device float* wt [[buffer(7)]], device float* sgu [[buffer(8)]],
                      uint t [[threadgroup_position_in_grid]], ushort e [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float bv[8];
    threadgroup int bi[8];
    threadgroup int picks[64];
    logits += (ulong) t * a.E;
    const bool on = e < a.E;
    const float sig = on ? 1.0f / (1.0f + exp(-logits[e])) : 0.0f;
    float v = on ? sig + bias[e] : -INFINITY;
    for (int k = 0; k < a.K; ++k) {
        float mv = v;
        int mi = on && v > -INFINITY ? (int) e : 0x7FFFFFFF;
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_down(mv, o);
            const int oi = simd_shuffle_down(mi, o);
            if (ov > mv || (ov == mv && oi < mi)) mv = ov, mi = oi;
        }
        if (lane == 0) bv[sg] = mv, bi[sg] = mi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float best = bv[0];
        int besti = bi[0];
        for (int i = 1; i < 8; ++i)
            if (bv[i] > best || (bv[i] == best && bi[i] < besti)) best = bv[i], besti = bi[i];
        if ((int) e == besti) v = -INFINITY;   // (taken)
        if (e == 0) picks[k] = besti;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (e == 0) {
        int tp[64];
        for (int k = 0; k < a.K; ++k) tp[k] = picks[k];
        for (int i = 1; i < a.K; ++i) {
            const int x = tp[i];
            int b = i - 1;
            for (; b >= 0 && tp[b] > x; --b) tp[b + 1] = tp[b];
            tp[b + 1] = x;
        }
        float sum = 0.0f, ww[64];
        for (int k = 0; k < a.K; ++k) sum += (ww[k] = 1.0f / (1.0f + exp(-logits[tp[k]])));
        for (int k = 0; k < a.K; ++k) {
            const float x = ww[k] / (sum + 1e-20f) * a.scale;
            const int i = (int) t * a.K + k;
            top[i] = tp[k];
            w[i] = x;
            wt[i] = x * dn_scale[tp[k]];
            sgu[i] = gu_scale[tp[k]];
        }
    }
}

inline float swiglu_cap(float g, float u, float gcap, float ucap) {
    return gcap * tanh_(g / gcap) * (1.0f / (1.0f + exp(-g))) * ucap * tanh_(u / ucap);
}

// A few tokens (decode, a verify window): gate and up rows of each token's K picked experts and the softcapped SwiGLU:
// grid (F / 8, T K), a simdgroup a row i (gate row i and up row F + i of expert top[k]); h16[k][F]
struct ExpArgs { int C, F, ty, T, K; ulong per, rb; float gcap, ucap; };
template <int TY>
inline void gate_up_body(constant ExpArgs& a, device const uchar* gu, device const int* top, device const float* sgu,
                         device const float* x, device half* h, uint2 tg, ushort sg, ushort lane) {
    const int i = (int) tg.x * 8 + sg, k = (int) tg.y;   // (k: a pick t K + slot of the T tokens)
    if (i >= a.F) return;
    device const uchar* ex = gu + (ulong) top[k] * a.per;
    device const uchar* rows[2] = {ex + (ulong) i * a.rb, ex + (ulong) (a.F + i) * a.rb};   // (gate's, up's)
    float o[2];
    rows_dot<TY, float, 2>(rows, x + (ulong) (k / a.K) * a.C, a.C, lane, o);
    if (lane == 0) h[k * a.F + i] = (half) swiglu_cap(o[0] * sgu[k], o[1] * sgu[k], a.gcap, a.ucap);
}
kernel void ik2_experts_gate_up(constant ExpArgs& a [[buffer(0)]], device const uchar* gu [[buffer(1)]],
                                device const int* top [[buffer(2)]], device const float* sgu [[buffer(3)]],
                                device const float* x [[buffer(4)]], device half* h [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    if (a.ty == kNVFP4) gate_up_body<kNVFP4>(a, gu, top, sgu, x, h, tg, sg, lane);
    else if (a.ty == kQ8_0) gate_up_body<kQ8_0>(a, gu, top, sgu, x, h, tg, sg, lane);
    else gate_up_body<kQ4_K>(a, gu, top, sgu, x, h, tg, sg, lane);   // (any other: the generic decoder)
}
// down rows: y[k][C] = down_e . h16[k], grid (C / 16, K): two rows a simdgroup
template <int TY>
inline void down_body(constant ExpArgs& a, device const uchar* dn, device const int* top, device const half* h,
                      device float* y, uint2 tg, ushort sg, ushort lane) {
    const int r = ((int) tg.x * 8 + sg) * 2, k = (int) tg.y;
    if (r >= a.C) return;
    device const uchar* ex = dn + (ulong) top[k] * a.per;
    device const uchar* rows[2] = {ex + (ulong) r * a.rb, ex + (ulong) min(r + 1, a.C - 1) * a.rb};
    float o[2];
    rows_dot<TY, half, 2>(rows, h + k * a.F, a.F, lane, o);
    if (lane == 0) {
        y[k * a.C + r] = o[0];
        if (r + 1 < a.C) y[k * a.C + r + 1] = o[1];
    }
}
kernel void ik2_experts_down(constant ExpArgs& a [[buffer(0)]], device const uchar* dn [[buffer(1)]],
                             device const int* top [[buffer(2)]], device const half* h [[buffer(3)]],
                             device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (a.ty == kNVFP4) down_body<kNVFP4>(a, dn, top, h, y, tg, sg, lane);
    else if (a.ty == kQ8_0) down_body<kQ8_0>(a, dn, top, h, y, tg, sg, lane);
    else down_body<kQ4_K>(a, dn, top, h, y, tg, sg, lane);
}

// A prompt chunk: grid (rows / 8, E), a threadgroup an expert - it gathers the (token, slot) picks of its expert
// (pair p = t K + k; at most one a token) and reads each row once for up to 4 of them at a time.
inline int gather_picks(constant ExpArgs& a, device const int* top, int e, threadgroup ushort* list,
                        threadgroup atomic_int* cnt, ushort tid) {
    if (tid == 0) atomic_store_explicit(cnt, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = tid; p < a.T * a.K; p += 256)
        if (top[p] == e) list[atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed)] = (ushort) p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return atomic_load_explicit(cnt, memory_order_relaxed);
}
template <int TY, int NT>
inline void gate_up_grp_n(constant ExpArgs& a, device const uchar* ex, device const float* sgu, device const float* x,
                          device half* h, threadgroup ushort* list, int j0, int i, ushort lane) {
    int tok[NT], pr[NT];
    for (int j = 0; j < NT; ++j) pr[j] = list[j0 + j], tok[j] = pr[j] / a.K;
    float gd[NT], ud[NT];
    row_dots_idx<TY, float, NT>(ex + (ulong) i * a.rb, x, a.C, tok, lane, gd);
    row_dots_idx<TY, float, NT>(ex + (ulong) (a.F + i) * a.rb, x, a.C, tok, lane, ud);
    if (lane == 0)
        for (int j = 0; j < NT; ++j)
            h[(ulong) pr[j] * a.F + i] = (half) swiglu_cap(gd[j] * sgu[pr[j]], ud[j] * sgu[pr[j]], a.gcap, a.ucap);
}
template <int TY>
inline void gate_up_grp_body(constant ExpArgs& a, device const uchar* gu, device const int* top, device const float* sgu,
                             device const float* x, device half* h, threadgroup ushort* list, int n, int e, int i,
                             ushort lane) {
    device const uchar* ex = gu + (ulong) e * a.per;
    int j0 = 0;
    for (; j0 + 4 <= n; j0 += 4) gate_up_grp_n<TY, 4>(a, ex, sgu, x, h, list, j0, i, lane);
    for (; j0 < n; ++j0) gate_up_grp_n<TY, 1>(a, ex, sgu, x, h, list, j0, i, lane);
}
kernel void ik2_experts_gate_up_grp(constant ExpArgs& a [[buffer(0)]], device const uchar* gu [[buffer(1)]],
                                    device const int* top [[buffer(2)]], device const float* sgu [[buffer(3)]],
                                    device const float* x [[buffer(4)]], device half* h [[buffer(5)]],
                                    uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort list[1024];
    threadgroup atomic_int cnt;
    const int e = (int) tg.y, n = gather_picks(a, top, e, list, &cnt, tid), i = (int) tg.x * 8 + sg;
    if (n == 0 || i >= a.F) return;
    if (a.ty == kNVFP4) gate_up_grp_body<kNVFP4>(a, gu, top, sgu, x, h, list, n, e, i, lane);
    else if (a.ty == kQ8_0) gate_up_grp_body<kQ8_0>(a, gu, top, sgu, x, h, list, n, e, i, lane);
    else gate_up_grp_body<kQ4_K>(a, gu, top, sgu, x, h, list, n, e, i, lane);
}
template <int TY, int NT>
inline void down_grp_n(constant ExpArgs& a, device const uchar* row, device const half* h, device float* y,
                       threadgroup ushort* list, int j0, int r, ushort lane) {
    int pr[NT];
    for (int j = 0; j < NT; ++j) pr[j] = list[j0 + j];
    float v[NT];
    row_dots_idx<TY, half, NT>(row, h, a.F, pr, lane, v);
    if (lane == 0)
        for (int j = 0; j < NT; ++j) y[(ulong) pr[j] * a.C + r] = v[j];
}
template <int TY>
inline void down_grp_body(constant ExpArgs& a, device const uchar* dn, device const half* h, device float* y,
                          threadgroup ushort* list, int n, int e, int r, ushort lane) {
    device const uchar* row = dn + (ulong) e * a.per + (ulong) r * a.rb;
    int j0 = 0;
    for (; j0 + 4 <= n; j0 += 4) down_grp_n<TY, 4>(a, row, h, y, list, j0, r, lane);
    for (; j0 < n; ++j0) down_grp_n<TY, 1>(a, row, h, y, list, j0, r, lane);
}
kernel void ik2_experts_down_grp(constant ExpArgs& a [[buffer(0)]], device const uchar* dn [[buffer(1)]],
                                 device const int* top [[buffer(2)]], device const half* h [[buffer(3)]],
                                 device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort list[1024];
    threadgroup atomic_int cnt;
    const int e = (int) tg.y, n = gather_picks(a, top, e, list, &cnt, tid), r = (int) tg.x * 8 + sg;
    if (n == 0 || r >= a.C) return;
    if (a.ty == kNVFP4) down_grp_body<kNVFP4>(a, dn, h, y, list, n, e, r, lane);
    else if (a.ty == kQ8_0) down_grp_body<kQ8_0>(a, dn, h, y, list, n, e, r, lane);
    else down_grp_body<kQ4_K>(a, dn, h, y, list, n, e, r, lane);
}

// out[t][C] = conv(sum_k wt[t][k] y[t K + k]) + res[t], the tokens in order (the conv's history rolls); a thread a
// channel
struct CombArgs { int K, C, has_res, T, has_rec; };
kernel void ik2_moe_combine_conv(constant CombArgs& a [[buffer(0)]], device const float* y [[buffer(1)]],
                                 device const float* wt [[buffer(2)]], device float* hist [[buffer(3)]],
                                 device const float* w [[buffer(4)]], device const float* res [[buffer(5)]],
                                 device float* out [[buffer(6)]], device float* rec [[buffer(7)]],
                                 uint c [[thread_position_in_grid]]) {
    if ((int) c >= a.C) return;
    const int C = a.C;
    float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
    if (a.has_rec) rec[c] = h0, rec[C + c] = h1, rec[2 * C + c] = h2;
    const float4 wc = *(device const float4*) (w + c * 4);
    for (int t = 0; t < a.T; ++t) {
        float s = 0.0f;
        for (int k = 0; k < a.K; ++k) s += wt[t * a.K + k] * y[((ulong) t * a.K + k) * C + c];
        float b = wc.x * h0 + wc.y * h1 + wc.z * h2 + wc.w * s;
        if (a.has_rec) rec[(ulong) (3 + t) * C + c] = s;
        if (a.has_res) b += res[(ulong) t * C + c];
        out[(ulong) t * C + c] = b;
        h0 = h1, h1 = h2, h2 = s;
    }
    hist[c] = h0, hist[C + c] = h1, hist[2 * C + c] = h2;
}

// s[t][C] = sum_k wt[t][k] y[t K + k] (ik2_moe_combine_conv's sums, a thread a (channel, token)); grid (C / 256, T)
kernel void ik2_moe_sum(constant CombArgs& a [[buffer(0)]], device const float* y [[buffer(1)]],
                        device const float* wt [[buffer(2)]], device float* s [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const int c = (int) gid.x, t = (int) gid.y;
    if (c >= a.C) return;
    float v = 0.0f;
    for (int k = 0; k < a.K; ++k) v += wt[t * a.K + k] * y[((ulong) t * a.K + k) * a.C + c];
    s[(ulong) t * a.C + c] = v;
}

// ---------------------------------------------------------------- prompt chunks: 64 x 32 tiles (llama.cpp's mul_mm)
// A tile is 64 weight rows x 32 token rows, K in steps of 32: 128 threads, each decoding one 16-value unit of W and
// loading 8 values of x a step, both kept as 8x8 blocks in threadgroup memory.  Simdgroup sg owns rows 32 (sg % 2)
// .. +32 and tokens 16 (sg / 2) .. +16 (8 accumulators).  SA holds W: half where its values are exact in FP16 (NVFP4's
// e2m1 x UE4M3, F16), float otherwise; SB is x's type (float, or the FP16 h), so no input is rounded.

// thread tid's 16 values of W row `row` at k0 + 16 (tid % 2), in registers
template <int TY> inline void t64_w(device const uchar* row, int k0, ushort il, thread float* v) {
    if (TY == kNVFP4 || TY == kQ8_0) {
        const Unit w = unit_decode<TY>(row, k0 / 16 + il);
        const float4 a = w.a * w.s, b = w.b * w.s, c = w.c * w.s, d = w.d * w.s;
        for (int i = 0; i < 4; ++i) v[i] = a[i], v[4 + i] = b[i], v[8 + i] = c[i], v[12 + i] = d[i];
    } else if (TY == kF16) {
        device const half4* hp = (device const half4*) ((device const half*) row + k0 + il * 16);
        for (int j = 0; j < 4; ++j) {
            const float4 h = float4(hp[j]);
            for (int i = 0; i < 4; ++i) v[4 * j + i] = h[i];
        }
    } else {
        for (int i = 0; i < 16; ++i) v[i] = decode_value(TY, row, (ulong) (k0 + il * 16 + i));
    }
}
// into sa: value i is k = 16 il + i of tile row lr -> block (k / 8, lr / 8) at [k % 8][lr % 8]
template <typename SA> inline void t64_put_w(thread const float* v, ushort il, ushort lr, threadgroup SA* sa) {
    threadgroup SA* d = sa + 64 * (16 * il + lr / 8) + lr % 8;
    for (int i = 0; i < 8; ++i) d[8 * i] = (SA) v[i], d[512 + 8 * i] = (SA) v[8 + i];
}
// x's 8 values of token row lt at k0 + 8 (tid % 4) -> block (tid % 4, lt / 8) at [lt % 8][0..7]
template <typename X, typename SB> inline void t64_put_x(device const X* xr, ushort tid, ushort lt, threadgroup SB* sb) {
    threadgroup SB* d = sb + 64 * (4 * (tid % 4) + lt / 8) + 8 * (lt % 8);
    const float4 a = ld4(xr, 0), b = ld4(xr, 4);
    for (int i = 0; i < 4; ++i) d[i] = (SB) a[i], d[4 + i] = (SB) b[i];
}
// one K step's products: mc[i] += x tokens (8 (i / 4)) . W rows (8 (i % 4)) of the simdgroup's part, [token][row];
// NB of its two 8-token blocks (1: the second holds no token, its products skipped)
template <typename SA, typename SB, int NB>
inline void t64_mma(threadgroup const SA* sa, threadgroup const SB* sb, ushort sg, thread simdgroup_float8x8* mc) {
    threadgroup const SA* la = sa + 4 * 64 * (sg % 2);
    threadgroup const SB* lb = sb + 2 * 64 * (sg / 2);
    for (int ik = 0; ik < 4; ++ik) {
        simdgroup_matrix<SA, 8, 8> ma[4];
        simdgroup_matrix<SB, 8, 8> mb[NB];
        for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], la + 64 * i, 8);
        for (int i = 0; i < NB; ++i) simdgroup_load(mb[i], lb + 64 * i, 8);
        for (int i = 0; i < 4 * NB; ++i) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
        la += 8 * 64, lb += 4 * 64;
    }
}
// the accumulators into threadgroup memory as [32 tokens][64 rows] floats (after a barrier: sa / sb are reused)
inline void t64_store(thread simdgroup_float8x8* mc, ushort sg, threadgroup float* out) {
    threadgroup float* o = out + (16 * (sg / 2)) * 64 + 32 * (sg % 2);
    for (int i = 0; i < 8; ++i) simdgroup_store(mc[i], o + 8 * (i % 4) + 8 * 64 * (i / 4), 64);
}
// the K loop of a tile: W rows at row (tile row tid / 2, clamped), x token row xr (tile token tid / 4, clamped);
// nt the tile's tokens (the products of 8-token blocks past them skipped)
template <int TY, typename SA, typename X, typename SB>
inline void t64_loop(device const uchar* row, device const X* xr, int K, ushort tid, ushort sg, int nt,
                     threadgroup float* shm, thread simdgroup_float8x8* mc) {
    threadgroup SA* sa = (threadgroup SA*) shm;
    threadgroup SB* sb = (threadgroup SB*) (shm + 64 * 32 * sizeof(SA) / 4);
    const ushort il = tid % 2, lr = tid / 2, lt = tid / 4;
    for (int i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int b0 = 2 * (sg / 2);   // (the simdgroup's first 8-token block)
    const bool on = 8 * b0 < nt, two = 8 * (b0 + 1) < nt;
    for (int k0 = 0; k0 < K; k0 += 32) {
        float v[16];
        t64_w<TY>(row, k0, il, v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        t64_put_w<SA>(v, il, lr, sa);
        t64_put_x<X, SB>(xr + k0, tid, lt, sb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (two) t64_mma<SA, SB, 2>(sa, sb, sg, mc);
        else if (on) t64_mma<SA, SB, 1>(sa, sb, sg, mc);
    }
}
// the tile through threadgroup memory, [32 tokens][64 rows] floats
inline void t64_out(thread simdgroup_float8x8* mc, ushort sg, threadgroup float* shm) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    t64_store(mc, sg, shm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// dense: y[t][N] = W . x[t], grid (ceil(N / 64), ceil(T / 32)), 128 threads
template <int TY, typename SA>
inline void mm64_body(constant MvArgs& a, device const uchar* W, device const float* x, device float* y, uint2 tg,
                      ushort tid, ushort sg, threadgroup float* shm) {
    const int r0 = (int) tg.x * 64, t0 = (int) tg.y * 32, nr = min(64, a.N - r0), nt = min(32, a.T - t0);
    const int lr = min((int) tid / 2, nr - 1), lt = min((int) tid / 4, nt - 1);
    device const uchar* row = W + (ulong) (r0 + lr) * row_bytes(a.ty, a.K);
    device const float* xr = x + (ulong) (t0 + lt) * a.K + 8 * (tid % 4);
    simdgroup_float8x8 mc[8];
    t64_loop<TY, SA, float, float>(row, xr, a.K, tid, sg, nt, shm, mc);
    t64_out(mc, sg, shm);
    for (int i = tid; i < 32 * 64; i += 128) {
        const int t = i / 64, r = i % 64;
        if (t < nt && r < nr) y[(ulong) (t0 + t) * a.N + r0 + r] = shm[i];
    }
}
kernel void ik2_mm64(constant MvArgs& a [[buffer(0)]], device const uchar* W [[buffer(1)]],
                     device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float shm[64 * 32 + 32 * 32];
    if (a.ty == kNVFP4) mm64_body<kNVFP4, half>(a, W, x, y, tg, tid, sg, shm);
    else if (a.ty == kF16) mm64_body<kF16, half>(a, W, x, y, tg, tid, sg, shm);
    else if (a.ty == kQ8_0) mm64_body<kQ8_0, float>(a, W, x, y, tg, tid, sg, shm);
    else if (a.ty == kQ4_K) mm64_body<kQ4_K, float>(a, W, x, y, tg, tid, sg, shm);
    else if (a.ty == kQ5_K) mm64_body<kQ5_K, float>(a, W, x, y, tg, tid, sg, shm);
    else mm64_body<kQ6_K, float>(a, W, x, y, tg, tid, sg, shm);
}

// The chunk's picks by expert, once a visit: one threadgroup of 256 (E <= 256).  list holds expert 0's pairs
// p = t K + k, then expert 1's, ... (in no set order: a pair's sums do not depend on its tile); tiles[0] is the tile
// count, then (expert, first list index, picks) per tile of up to 32 picks.
struct MapArgs { int TK, E; };
kernel void ik2_moe_map(constant MapArgs& a [[buffer(0)]], device const int* top [[buffer(1)]],
                        device int* tiles [[buffer(2)]], device ushort* list [[buffer(3)]],
                        ushort e [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int cnt[256], fill[256];
    threadgroup int base[256];
    atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
    atomic_store_explicit(&fill[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = e; p < a.TK; p += 256) atomic_fetch_add_explicit(&cnt[top[p]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        int b = 0, nt = 0;
        for (int x = 0; x < a.E; ++x) {
            const int n = atomic_load_explicit(&cnt[x], memory_order_relaxed);
            base[x] = b;
            for (int k = 0; k < n; k += 32) {
                tiles[1 + 3 * nt] = x, tiles[2 + 3 * nt] = b + k, tiles[3 + 3 * nt] = min(32, n - k);
                ++nt;
            }
            b += n;
        }
        tiles[0] = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = e; p < a.TK; p += 256) {
        const int x = top[p];
        list[base[x] + atomic_fetch_add_explicit(&fill[x], 1, memory_order_relaxed)] = (ushort) p;
    }
}

// gate / up of a chunk by tile: grid (F / 32, the tile bound), 128 threads; the tile's rows are gate rows i0 .. i0 + 31
// and up rows F + i0 ..; the softcapped SwiGLU on the tile, h16[pair][F]
template <int TY, typename SA>
inline void mm64_gate_up_body(constant ExpArgs& a, device const uchar* gu, device const int* tiles,
                              device const ushort* list, device const float* sgu, device const float* x, device half* h,
                              uint2 tg, ushort tid, ushort sg, threadgroup float* shm) {
    const int tile = (int) tg.y;
    if (tile >= tiles[0]) return;
    const int e = tiles[1 + 3 * tile], j0 = tiles[2 + 3 * tile], n = tiles[3 + 3 * tile], i0 = (int) tg.x * 32;
    const int lr = tid / 2, fr = lr < 32 ? i0 + lr : a.F + i0 + lr - 32;
    const int pr = list[j0 + min((int) tid / 4, n - 1)];
    device const uchar* row = gu + (ulong) e * a.per + (ulong) fr * a.rb;
    device const float* xr = x + (ulong) (pr / a.K) * a.C + 8 * (tid % 4);
    simdgroup_float8x8 mc[8];
    t64_loop<TY, SA, float, float>(row, xr, a.C, tid, sg, n, shm, mc);
    t64_out(mc, sg, shm);
    for (int q = tid; q < 32 * 32; q += 128) {   // (shm [token][64]: gate row r, up row 32 + r)
        const int t = q / 32, r = q % 32;
        if (t < n) {
            const int p = list[j0 + t];
            const float s = sgu[p];
            h[(ulong) p * a.F + i0 + r] = (half) swiglu_cap(shm[t * 64 + r] * s, shm[t * 64 + 32 + r] * s, a.gcap, a.ucap);
        }
    }
}
#define IK2_GATE_UP_ARGS constant ExpArgs& a [[buffer(0)]], device const uchar* gu [[buffer(1)]], \
    device const int* tiles [[buffer(2)]], device const ushort* list [[buffer(3)]], device const float* sgu [[buffer(4)]], \
    device const float* x [[buffer(5)]], device half* h [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], \
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]
// NVFP4 (W in half: 8 KB of threadgroup memory, more threadgroups a core) and the rest (W in float)
kernel void ik2_mm64_gate_up_nv(IK2_GATE_UP_ARGS) {
    threadgroup float shm[64 * 32];
    mm64_gate_up_body<kNVFP4, half>(a, gu, tiles, list, sgu, x, h, tg, tid, sg, shm);
}
kernel void ik2_mm64_gate_up(IK2_GATE_UP_ARGS) {
    threadgroup float shm[64 * 32 + 32 * 32];
    if (a.ty == kQ8_0) mm64_gate_up_body<kQ8_0, float>(a, gu, tiles, list, sgu, x, h, tg, tid, sg, shm);
    else mm64_gate_up_body<kQ4_K, float>(a, gu, tiles, list, sgu, x, h, tg, tid, sg, shm);
}

// down of a chunk by tile: grid (C / 64, the tile bound), 128 threads; y[pair][C] = down_e . h16[pair]
template <int TY, typename SA>
inline void mm64_down_body(constant ExpArgs& a, device const uchar* dn, device const int* tiles,
                           device const ushort* list, device const half* h, device float* y, uint2 tg, ushort tid,
                           ushort sg, threadgroup float* shm) {
    const int tile = (int) tg.y;
    if (tile >= tiles[0]) return;
    const int e = tiles[1 + 3 * tile], j0 = tiles[2 + 3 * tile], n = tiles[3 + 3 * tile], r0 = (int) tg.x * 64;
    const int pr = list[j0 + min((int) tid / 4, n - 1)];
    device const uchar* row = dn + (ulong) e * a.per + (ulong) (r0 + tid / 2) * a.rb;
    device const half* xr = h + (ulong) pr * a.F + 8 * (tid % 4);
    simdgroup_float8x8 mc[8];
    t64_loop<TY, SA, half, half>(row, xr, a.F, tid, sg, n, shm, mc);
    // straight from the accumulators: a lane holds (token fm, rows fn and fn + 1) of each 8 x 8
    const ushort lane = tid % 32, qd = lane / 4, fm = (qd & 4) + (lane / 2) % 4, fn = (qd & 2) * 2 + (lane % 2) * 2;
    for (int i = 0; i < 8; ++i) {
        const int t = 16 * (sg / 2) + 8 * (i / 4) + fm, rr = r0 + 32 * (sg % 2) + 8 * (i % 4) + fn;
        if (t < n)
            *(device float2*) (y + (ulong) list[j0 + t] * a.C + rr) = float2(mc[i].thread_elements()[0],
                                                                            mc[i].thread_elements()[1]);
    }
}
#define IK2_DOWN_ARGS constant ExpArgs& a [[buffer(0)]], device const uchar* dn [[buffer(1)]], \
    device const int* tiles [[buffer(2)]], device const ushort* list [[buffer(3)]], device const half* h [[buffer(4)]], \
    device float* y [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]]
kernel void ik2_mm64_down_nv(IK2_DOWN_ARGS) {
    threadgroup float shm[(64 * 32 * 2 + 32 * 32 * 2) / 4];
    mm64_down_body<kNVFP4, half>(a, dn, tiles, list, h, y, tg, tid, sg, shm);
}
kernel void ik2_mm64_down(IK2_DOWN_ARGS) {
    threadgroup float shm[(64 * 32 * 4 + 32 * 32 * 2) / 4];
    if (a.ty == kQ8_0) mm64_down_body<kQ8_0, float>(a, dn, tiles, list, h, y, tg, tid, sg, shm);
    else mm64_down_body<kQ4_K, float>(a, dn, tiles, list, h, y, tg, tid, sg, shm);
}

// ---------------------------------------------------------------- prompt chunks: the attention on the matrices
// A threadgroup (4 simdgroups) takes 32 queries of one head; simdgroup sg its 8 rows t0 + 8 sg ... .  Keys go 32 at a
// time through threadgroup memory: S = q . K^T (q pre-scaled) on the matrices, the relative bias, the window and the
// causal mask per element, an online softmax that starts from the sink (its logit in, its value 0), O = c O + P V.
// D = 128, d_rel = 16 (Inkling 2's widths); grid (ceil(T / 32), H).
#define IK2_ATTN_MMA_ARGS(C) constant AttnArgs& a [[buffer(0)]], device const float* q [[buffer(1)]], \
    device const float* r [[buffer(2)]], device const float* proj [[buffer(3)]], device const C* kc [[buffer(4)]], \
    device const C* vc [[buffer(5)]], device const float* sink [[buffer(6)]], device float* out [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
template <typename C> kernel void ik2_attn_mma_t(IK2_ATTN_MMA_ARGS(C)) {
    constexpr int D = 128, NK = 16, KQ = NK / 4;
    threadgroup half kv[2 * NK * D];          // K block [key][D], V block
    threadgroup float stage[32 * D];          // q [32][D] (pre-scaled), at the end O
    threadgroup float ss[4][8 * NK];          // a simdgroup's S / P [row][key]
    threadgroup float dg[4][64];              // a simdgroup's diagonal (the rows' rescale)
    const int h = (int) tg.y, t0 = (int) tg.x * 32, nq = min(32, a.T - t0), g = h / (a.H / a.Hkv);
    // q into registers through the staging (rows past T zero)
    for (int i = tid; i < 32 * D / 4; i += 128) {
        const int row = i / (D / 4), c4 = i % (D / 4);
        device const float4* qp = (device const float4*) (q + ((ulong) (t0 + row) * a.H + h) * D) + c4;
        ((threadgroup float4*) stage)[i] = row < nq ? *qp * a.qk_scale : float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 mo[16];
    for (int d = 0; d < 16; ++d) mo[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup const float* qs = stage + (8 * sg) * D;
    // this lane's row (lane / 4) and keys (lane % 4) * 8 .. +8 of each block; its r and its running max / sum
    const int row = lane / 4, rt = 8 * sg + row, kq = (lane % 4) * KQ;
    const bool rv = rt < nq;
    const int qpos = a.pos0 + t0 + rt;
    float rr[16];
    for (int i = 0; i < 16; ++i) rr[i] = rv ? r[((ulong) (t0 + rt) * a.H + h) * a.d_rel + i] : 0.0f;
    float m = rv ? sink[(t0 + rt) * a.H + h] : 0.0f, l = 1.0f;
    const int kmax = a.pos0 + t0 + nq - 1, kmin = max(0, a.pos0 + t0 - a.window + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half* ks = kv;
    threadgroup half* vs = kv + NK * D;
    for (int kb = kmin; kb <= kmax; kb += NK) {
        {   // the block's K and V rows (past kmax: zeros)
            const int j = tid / 8, part = tid % 8, kpos = kb + j;
            threadgroup half4* kd = (threadgroup half4*) (ks + j * D + part * 16);
            threadgroup half4* vd = (threadgroup half4*) (vs + j * D + part * 16);
            if (kpos <= kmax) {
                const int slot = a.kv_cap > 0 ? kpos % a.kv_cap : kpos;
                const ulong off = ((ulong) slot * a.Hkv + g) * D + part * 16;
                for (int i = 0; i < 4; ++i) kd[i] = kv_h4(kc, off + 4 * i, (half) a.kinv), vd[i] = kv_h4(vc, off + 4 * i, (half) a.vinv);
            } else {
                for (int i = 0; i < 4; ++i) kd[i] = half4(0.0h), vd[i] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S [8 rows][32 keys]
        simdgroup_float8x8 s[NK / 8];
        for (int j = 0; j < NK / 8; ++j) s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int d = 0; d < 16; ++d) {
            simdgroup_float8x8 mq;
            simdgroup_load(mq, qs + 8 * d, D);
            for (int j = 0; j < NK / 8; ++j) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, ks + (8 * j) * D + 8 * d, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s[j], mq, kt, s[j]);
            }
        }
        threadgroup float* sp = ss[sg];
        for (int j = 0; j < NK / 8; ++j) simdgroup_store(s[j], sp + 8 * j, NK);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // bias, masks, the online softmax: 4 lanes a row
        float v[KQ], mx = -INFINITY;
        for (int i = 0; i < KQ; ++i) {
            const int kpos = kb + kq + i, dist = qpos - kpos;
            float x = -INFINITY;
            if (rv && dist >= 0 && dist < a.window) {
                x = sp[row * NK + kq + i];
                if (dist < a.extent) {
                    device const float4* pp = (device const float4*) (proj + (ulong) dist * 16);
                    float b = 0.0f;
                    for (int u = 0; u < 4; ++u) b += dot(pp[u], float4(rr[4 * u], rr[4 * u + 1], rr[4 * u + 2], rr[4 * u + 3]));
                    x += b;
                }
            }
            v[i] = x;
            mx = max(mx, x);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float mn = max(m, mx), c = exp(m - mn);
        float ps = 0.0f;
        for (int i = 0; i < KQ; ++i) {
            const float p = exp(v[i] - mn);   // (exp(-inf) = 0)
            sp[row * NK + kq + i] = p;
            ps += p;
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 2);
        l = l * c + ps;
        m = mn;
        // O = diag(c) O + P V (the rescale skipped when no row's max moved)
        const bool same = simd_all(c == 1.0f);
        if (!same) {
            threadgroup float* dd = dg[sg];
            dd[lane] = 0.0f, dd[lane + 32] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane % 4 == 0) dd[row * 9] = c;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (!same) {
            simdgroup_float8x8 md;
            simdgroup_load(md, dg[sg], 8);
            for (int d = 0; d < 16; ++d) simdgroup_multiply(mo[d], md, mo[d]);
        }
        for (int j = 0; j < NK / 8; ++j) {
            simdgroup_float8x8 mp;
            simdgroup_load(mp, sp + 8 * j, NK);
            for (int d = 0; d < 16; ++d) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, vs + (8 * j) * D + 8 * d, D);
                simdgroup_multiply_accumulate(mo[d], mp, mv, mo[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // O / l out, through the staging
    for (int d = 0; d < 16; ++d) simdgroup_store(mo[d], stage + (8 * sg) * D + 8 * d, D);
    if (lane % 4 == 0) ss[sg][row] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 32 * D; i += 128) {
        const int rw = i / D, d = i % D;
        if (rw < nq) out[((ulong) (t0 + rw) * a.H + h) * D + d] = stage[i] / ss[rw / 8][rw % 8];
    }
}
template [[host_name("ik2_attn_mma")]] kernel void ik2_attn_mma_t<half>(IK2_ATTN_MMA_ARGS(half));
template [[host_name("ik2_attn_mma_8")]] kernel void ik2_attn_mma_t<uchar>(IK2_ATTN_MMA_ARGS(uchar));


// ---------------------------------------------------------------- the drafter (ik2_metal_draft.hpp; mref's drafter section)

struct DNArgs { uint n; };
kernel void ik2d_add(constant DNArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float* b [[buffer(2)]],
                     device float* y [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) y[i] = x[i] + b[i];
}
kernel void ik2d_silu_mul(constant DNArgs& a [[buffer(0)]], device const float* g [[buffer(1)]], device const float* u [[buffer(2)]],
                          device float* y [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) y[i] = g[i] / (1.0f + precise::exp(-g[i])) * u[i];
}
// NeoX rotary on [rows][heads][128], row r at pos0 + r: a threadgroup (64) a (row, head); precise trig (angles to 1e5)
struct RopeArgs { int heads, pos0; float theta; };
kernel void ik2d_rope(constant RopeArgs& a [[buffer(0)]], device float* x [[buffer(1)]], uint tg [[threadgroup_position_in_grid]],
                      ushort i [[thread_index_in_threadgroup]]) {
    const int row = (int) tg / a.heads;
    const float inv = 1.0f / precise::pow(a.theta, (float) (2 * i) / 128.0f);
    const float ang = (float) (a.pos0 + row) * inv;
    float cs;
    const float sn = precise::sincos(ang, cs);
    device float* p = x + (ulong) tg * 128;
    const float u = p[i], v = p[i + 64];
    p[i] = u * cs - v * sn;
    p[i + 64] = v * cs + u * sn;
}
// out [rows][C] = rms(sum_k alpha[k] x[k][row]) * w: a threadgroup (256) a row
struct MixArgs { int n_tap, C; uint tap_stride; float eps; };
kernel void ik2d_mix_rms(constant MixArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float* alpha [[buffer(2)]],
                         device const float* w [[buffer(3)]], device float* y [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                         ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sh[8];
    device float* o = y + (ulong) row * a.C;
    float ss = 0.0f;
    for (int c = t; c < a.C; c += 256) {
        float m = 0.0f;
        for (int k = 0; k < a.n_tap; ++k) m += alpha[k] * x[(ulong) k * a.tap_stride + (ulong) row * a.C + c];
        o[c] = m, ss += m * m;
    }
    ss = simd_sum(ss);
    if (lane == 0) sh[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float f = 1.0f / sqrt(tot / (float) a.C + a.eps);
    for (int c = t; c < a.C; c += 256) o[c] = o[c] * f * w[c];
}
// rows [n][row] into a ring of FP16 rows, slot (pos0 + i) % cap: grid (row / 256, n)
struct StoreArgs { int row, cap, pos0; };
kernel void ik2d_store_f16(constant StoreArgs& a [[buffer(0)]], device const float* src [[buffer(1)]], device half* dst [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if ((int) gid.x >= a.row) return;
    dst[(ulong) ((a.pos0 + (int) gid.y) % a.cap) * a.row + gid.x] = (half) src[(ulong) gid.y * a.row + gid.x];
}
// The drafter's attention, split over the keys: a threadgroup (4 simdgroups, 4 dims a lane) a (head, split) for all nq
// (<= 8) queries - a key's K / V rows read once for them - online softmax each; ik2d_attn_comb merges the splits.
// Keys: context j < nc at slot (k_lo + j) % cap (FP16), then the block's own nq rows (F32).  part [S][H][8][130].
struct DAttnArgs { int cap, k_lo, nc, nq, H, Hkv, chunk, nsplit; float scale; };
kernel void ik2d_attn(constant DAttnArgs& a [[buffer(0)]], device const float* q [[buffer(1)]], device const half* kc [[buffer(2)]],
                      device const half* vc [[buffer(3)]], device const float* kb [[buffer(4)]], device const float* vb [[buffer(5)]],
                      device float* part [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float shm[4][8], shl[4][8];
    threadgroup float4 sha[4][8][32];
    const int h = (int) tg.x, s = (int) tg.y, g = h / (a.H / a.Hkv), KD = a.Hkv * 128, nk = a.nc + a.nq;
    float4 qv[8], acc[8];
    float m[8], l[8];
    for (int i = 0; i < 8; ++i) {
        qv[i] = i < a.nq ? *(device const float4*) (q + ((ulong) i * a.H + h) * 128 + lane * 4) * a.scale : float4(0.0f);
        acc[i] = float4(0.0f), m[i] = -INFINITY, l[i] = 0.0f;
    }
    const int j0 = s * a.chunk, j1 = min(nk, j0 + a.chunk);
    for (int j = j0 + sg; j < j1; j += 4) {
        float4 kv, vv;
        if (j < a.nc) {
            const ulong off = (ulong) ((a.k_lo + j) % a.cap) * KD + g * 128 + lane * 4;
            kv = float4(*(device const half4*) (kc + off)), vv = float4(*(device const half4*) (vc + off));
        } else {
            const ulong off = (ulong) (j - a.nc) * KD + g * 128 + lane * 4;
            kv = *(device const float4*) (kb + off), vv = *(device const float4*) (vb + off);
        }
        for (int i = 0; i < 8; ++i) {
            if (i >= a.nq) break;
            const float lg = simd_sum(dot(qv[i], kv));
            const float mn = max(m[i], lg), c = exp(m[i] - mn), p = exp(lg - mn);
            acc[i] = acc[i] * c + p * vv, l[i] = l[i] * c + p, m[i] = mn;
        }
    }
    for (int i = 0; i < a.nq; ++i) {
        if (lane == 0) shm[sg][i] = m[i], shl[sg][i] = l[i];
        sha[sg][i][lane] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = sg; i < a.nq; i += 4) {
        float M = -INFINITY;
        for (int w = 0; w < 4; ++w) M = max(M, shm[w][i]);
        float L = 0.0f;
        float4 A = 0.0f;
        for (int w = 0; w < 4; ++w) {
            const float c = shm[w][i] == -INFINITY ? 0.0f : exp(shm[w][i] - M);
            L += shl[w][i] * c, A += sha[w][i][lane] * c;
        }
        device float* p = part + (((ulong) s * a.H + h) * 8 + i) * 130;
        *(device float4*) (p + 2 + lane * 4) = A;
        if (lane == 0) p[0] = M, p[1] = L;
    }
}
// grid (H, nq), 128 threads: out [nq][H][128] = the splits merged
kernel void ik2d_attn_comb(constant DAttnArgs& a [[buffer(0)]], device const float* part [[buffer(1)]], device float* out [[buffer(2)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort d [[thread_index_in_threadgroup]]) {
    const int h = (int) tg.x, i = (int) tg.y;
    float M = -INFINITY;
    for (int s = 0; s < a.nsplit; ++s) M = max(M, part[(((ulong) s * a.H + h) * 8 + i) * 130]);
    float L = 0.0f, A = 0.0f;
    for (int s = 0; s < a.nsplit; ++s) {
        device const float* p = part + (((ulong) s * a.H + h) * 8 + i) * 130;
        if (p[0] == -INFINITY) continue;
        const float c = exp(p[0] - M);
        L += p[1] * c, A += p[2 + d] * c;
    }
    out[((ulong) i * a.H + h) * 128 + d] = A / L;
}
// the Markov head's input [state (R); w1[prev] (R, BF16); hidden (C); f (C)], prev = toks[it]
struct RnnArgs { int R, C, it; };
kernel void ik2d_rnn_inputs(constant RnnArgs& a [[buffer(0)]], device const float* state [[buffer(1)]], device const ushort* w1 [[buffer(2)]],
                            device const int* toks [[buffer(3)]], device const float* hid [[buffer(4)]], device const float* f [[buffer(5)]],
                            device float* out [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const int R = a.R, C = a.C;
    if ((int) i >= 2 * R + 2 * C) return;
    float v;
    if ((int) i < R) v = state[i];
    else if ((int) i < 2 * R) v = as_type<float>((uint) w1[(ulong) toks[a.it] * R + (i - R)] << 16);
    else if ((int) i < 2 * R + C) v = hid[i - 2 * R];
    else v = f[i - 2 * R - C];
    out[i] = v;
}
kernel void ik2d_rnn_gates(constant RnnArgs& a [[buffer(0)]], device const float* proj [[buffer(1)]], device const float* b [[buffer(2)]],
                           device float* state [[buffer(3)]], device float* latent [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const int R = a.R;
    if ((int) i >= R) return;
    const float gate = 1.0f / (1.0f + precise::exp(-(proj[i] + b[i])));
    state[i] = gate * state[i] + (1.0f - gate) * precise::tanh(proj[R + i] + b[R + i]);
    latent[i] = precise::tanh(proj[2 * R + i] + b[2 * R + i]);
}
// the drafts' noise (ik2_kernels.cuh's gumbel_noise; log1p by its series near 0)
inline float gumbel(uint2 salt2, int pos, int token) {
    ulong z = ((ulong) salt2.x | ((ulong) salt2.y << 32)) + 0x9E3779B97F4A7C15ul * ((ulong) (uint) pos + 1ul) +
              0xD6E8FEB86659FD93ul * ((ulong) (uint) token + 1ul);
    z ^= z >> 30, z *= 0xBF58476D1CE4E5B9ul, z ^= z >> 27, z *= 0x94D049BB133111EBul, z ^= z >> 31;
    const float e = ((float) (uint) (z >> 40) + 0.5f) * (1.0f / 16777216.0f);
    const float l1p = e < 1e-4f ? -e - e * e * 0.5f : precise::log(1.0f - e);   // log1p(-e)
    return -precise::log(-l1p);
}
// argmax over v < n of base[v] + bias[v] + sum_r Wq[r][v] x[r] sc[r] (or its softcapped / tempered + noise): a part a
// threadgroup (256 threads, 4 columns a thread a step), then ik2d_fold_final over the parts
struct FoldArgs { int ld, R, n, pos; float inv_t, cap; uint2 salt; int out_i; };
inline void better(float v, int i, thread float& bv, thread int& bi) {
    if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
}
kernel void ik2d_fold_part(constant FoldArgs& a [[buffer(0)]], device const char* W [[buffer(1)]], device const float* sc [[buffer(2)]],
                           device const float* x [[buffer(3)]], device const float* base [[buffer(4)]],
                           device const float* bias [[buffer(5)]], device float2* part [[buffer(6)]],
                           uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                           ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sx[512];
    threadgroup float sv[8];
    threadgroup int si[8];
    for (int r = t; r < a.R; r += 256) sx[r] = x[r] * sc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    const int n4 = a.n / 4;
    for (int v4 = (int) (tg * 256 + t); v4 < n4; v4 += (int) (ntg * 256)) {
        float4 d = 0.0f;
        device const char4* wr = (device const char4*) (W + v4 * 4);
        for (int r = 0; r < a.R; ++r) d += float4(wr[(ulong) r * (a.ld / 4)]) * sx[r];
        for (int j = 0; j < 4; ++j) {
            const int v = v4 * 4 + j;
            float l = d[j] + base[v] + bias[v];
            if (a.inv_t != 0.0f) l = a.cap * precise::tanh(l / a.cap) * a.inv_t + gumbel(a.salt, a.pos, v);
            better(l, v, bv, bi);
        }
    }
    if (tg == 0)   // (the tail past a multiple of 4)
        for (int v = n4 * 4 + t; v < a.n; v += 256) {
            float d = 0.0f;
            for (int r = 0; r < a.R; ++r) d += (float) W[(ulong) r * a.ld + v] * sx[r];
            float l = d + base[v] + bias[v];
            if (a.inv_t != 0.0f) l = a.cap * precise::tanh(l / a.cap) * a.inv_t + gumbel(a.salt, a.pos, v);
            better(l, v, bv, bi);
        }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const int oi = simd_shuffle_down(bi, o);
        better(ov, oi, bv, bi);
    }
    if (lane == 0) sv[sg] = bv, si[sg] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        for (int i = 1; i < 8; ++i) better(sv[i], si[i], bv, bi);
        part[tg] = float2(bv, as_type<float>(bi));
    }
}
kernel void ik2d_fold_final(constant FoldArgs& a [[buffer(0)]], device const float2* part [[buffer(1)]], device int* toks [[buffer(2)]],
                            constant uint& np [[buffer(3)]], ushort t [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[8];
    threadgroup int si[8];
    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    for (uint i = t; i < np; i += 256) better(part[i].x, as_type<int>(part[i].y), bv, bi);
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_down(bv, o);
        const int oi = simd_shuffle_down(bi, o);
        better(ov, oi, bv, bi);
    }
    if (lane == 0) sv[sg] = bv, si[sg] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        for (int i = 1; i < 8; ++i) better(sv[i], si[i], bv, bi);
        toks[a.out_i] = bi;
    }
}
