// models/glimmer/kernels/glm_read_msl.inc - the prompt read's kernels in MSL: the attention of glm_read.cu and a weight
// multiply over 32 rows a pass.  Matrix tiles follow llama.cpp's kernel_mul_mm (MIT): threadgroup tiles, one simdgroup a
// block of 8 x 8 matrices.
R"MSL(
#include <metal_stdlib>
using namespace metal;

// Where lane l of a simdgroup holds an 8 x 8 matrix: row fm, columns fn and fn + 1.
inline uint lane_row(uint l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
inline uint lane_col(uint l) { return ((l >> 2) & 2) * 2 + (l & 1) * 2; }

struct ReadKv { device const uchar* k[3]; device const uchar* v[3]; long end[3]; long pos0, len, stride; int fmt; int pad; };
struct AttnArgs { ReadKv kv; device const float* q; device float* out; long pos0, window; uint m, n_heads, n_kv; float scale; device float* state; long from, to; };

inline device const uchar* record(constant ReadKv& kv, bool side, long i) {
    const int r = i < kv.end[0] ? 0 : i < kv.end[1] ? 1 : 2;
    return (side ? kv.v[r] : kv.k[r]) + (i - (r ? kv.end[r - 1] : 0)) * kv.stride;
}
// 16 values of a record from d on (d a multiple of 16)
template <bool Int4> inline void unpack(device const uchar* r, uint d, thread half* h) {
    if (Int4) {
        const uint2 c = uint2(((device const uint*) (r + d / 2))[0], ((device const uint*) (r + d / 2))[1]);
        const float2 so = float2(*(device const half2*) (r + 64 + 4 * (d / 32)));
        for (uint j = 0; j < 16; ++j) h[j] = half((float((c[j >> 3] >> (4 * (j & 7))) & 15) + so.y) * so.x);
    } else {
        for (uint j = 0; j < 16; ++j) h[j] = ((device const half*) r)[d + j];
    }
}

// A lane's share of eight query rows' online softmax: o the sums, mx and sum the row's.  T holds the queries and the score
// weights: half in the read (float takes 1.4 times as long), float in the decode.
template <class T> struct Rows { simdgroup_matrix<T, 8, 8> q[16]; simdgroup_float8x8 o[16]; float mx, sum; };
template <class T> inline void rows_begin(thread Rows<T>& r, device const float* q, uint fn) {   // q: the lane's row
    for (uint j = 0; j < 16; ++j) {
        r.q[j].thread_elements()[0] = T(q[8 * j + fn]);
        r.q[j].thread_elements()[1] = T(q[8 * j + fn + 1]);
        r.o[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    r.mx = -INFINITY, r.sum = 0.0f;
}
// One tile of 32 keys from i0 on, K as [dim][key], V as [key][dim]; the lane's row sees the keys [lo, hi].
template <class T> inline void attend(thread Rows<T>& r, threadgroup const half* tk, threadgroup const half* tv, long i0, long lo, long hi, float scale, uint fn) {
    float2 s[4];
    float top = -INFINITY;
    for (uint n = 0; n < 4; ++n) {
        simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint j = 0; j < 16; ++j) {
            simdgroup_half8x8 k;
            simdgroup_load(k, tk + j * 256 + n * 8, 32);
            simdgroup_multiply_accumulate(c, r.q[j], k, c);
        }
        const long i = i0 + 8 * n + fn;
        s[n] = float2(i >= lo && i <= hi ? c.thread_elements()[0] * scale : -INFINITY,
                      i + 1 >= lo && i + 1 <= hi ? c.thread_elements()[1] * scale : -INFINITY);
        top = max(top, max(s[n].x, s[n].y));
    }
    top = max(top, simd_shuffle_xor(top, 1));   // the lanes of this row
    top = max(top, simd_shuffle_xor(top, 8));
    top = max(top, r.mx);
    const float keep = r.mx == top ? 1.0f : precise::exp(r.mx - top);   // (equal covers -inf twice)
    r.mx = top;
    r.sum *= keep;
    for (uint j = 0; j < 16; ++j) r.o[j].thread_elements()[0] *= keep, r.o[j].thread_elements()[1] *= keep;
    for (uint n = 0; n < 4; ++n) {
        const float2 w = select(precise::exp(s[n] - top), float2(0.0f), s[n] == -INFINITY);
        r.sum += w.x + w.y;
        simdgroup_matrix<T, 8, 8> p;
        simdgroup_half8x8 v;
        p.thread_elements()[0] = T(w.x), p.thread_elements()[1] = T(w.y);
        for (uint j = 0; j < 16; ++j) {
            simdgroup_load(v, tv + n * 1024 + j * 8, 128);
            simdgroup_multiply_accumulate(r.o[j], p, v, r.o[j]);
        }
    }
}
inline float rows_sum(float sum) {
    const float s = sum + simd_shuffle_xor(sum, 1);
    return s + simd_shuffle_xor(s, 8);
}

// Causal, optionally windowed attention of one conversation's chunk.  A threadgroup takes 8 positions of 8 query heads (a
// simdgroup a head) and unpacks each tile of 32 keys once for all 64; the softmax is online, tile by tile.  A launch takes the
// keys [from, to): a later one goes on from the sums in `out` and each row's max and lane sums in `state`.
template <bool Int4>
[[max_total_threads_per_threadgroup(256)]] kernel void read_attn(constant AttnArgs& a [[buffer(0)]],
        uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    threadgroup half tk[128 * 32], tv[32 * 128];
    const uint fn = lane_col(l), row = tg.x * 8 + lane_row(l), kvh = tg.y / 2, head = kvh * 16 + (tg.y & 1) * 8 + sg;
    const long kvo = kvh * (a.kv.stride / a.n_kv);
    const ulong at = (ulong(min(row, a.m - 1)) * a.n_heads + head) * 128;
    Rows<half> r;
    rows_begin(r, a.q + at, fn);
    device float* st = a.state + at / 16;
    if (a.from > 0) {
        for (uint j = 0; j < 16; ++j) r.o[j].thread_elements()[0] = a.out[at + 8 * j + fn], r.o[j].thread_elements()[1] = a.out[at + 8 * j + fn + 1];
        r.mx = st[0], r.sum = st[1 + fn / 2];
    }
    // key i is position kv.pos0 + i; a row sees [lo, hi]
    const long base = a.pos0 - a.kv.pos0, hi = base + row, lo = a.window > 0 ? max(0L, hi - a.window + 1) : 0;
    const long first = a.window > 0 ? max(0L, base + long(tg.x) * 8 - a.window + 1) : a.from;
    const long last = min(base + min(tg.x * 8 + 8, a.m), a.to) - 1;
    for (long i0 = first; i0 <= last; i0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint key = t >> 3, d0 = (t & 7) * 16;
        half h[16] = {};
        if (i0 + key < a.kv.len) unpack<Int4>(record(a.kv, false, i0 + key) + kvo, d0, h);
        for (uint j = 0; j < 16; ++j) tk[(d0 + j) * 32 + key] = h[j];
        if (i0 + key < a.kv.len) unpack<Int4>(record(a.kv, true, i0 + key) + kvo, d0, h);
        for (uint j = 0; j < 16; ++j) tv[key * 128 + d0 + j] = h[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        attend(r, tk, tv, i0, lo, hi, a.scale, fn);
    }
    const float sum = rows_sum(r.sum);
    if (row >= a.m) return;
    const bool more = a.to < a.kv.len;
    if (more) {
        if (fn == 0) st[0] = r.mx;
        st[1 + fn / 2] = r.sum;
    }
    const float inv = more ? 1.0f : sum > 0.0f ? 1.0f / sum : 0.0f;
    for (uint j = 0; j < 16; ++j) {
        a.out[at + 8 * j + fn] = r.o[j].thread_elements()[0] * inv;
        a.out[at + 8 * j + fn + 1] = r.o[j].thread_elements()[1] * inv;
    }
}
template [[host_name("read_attn_f16")]] kernel void read_attn<false>(constant AttnArgs&, uint2, uint, uint, uint);
template [[host_name("read_attn_int4")]] kernel void read_attn<true>(constant AttnArgs&, uint2, uint, uint, uint);

// The decode step's split-K partials (glimmer_splitk.hpp's layout) for up to 8 rows a threadgroup, two simdgroups of 8 query
// heads a row: rows of one chat share the key tiles, so eight cells unpack the store once.  Grid (row tiles x n_kv, splits).
struct Span { device const uchar* base; long stride; long count; };
struct View { Span k[2]; Span v[2]; long len; };
struct DecodeArgs { device const View* views; device const float* q; device float* partials; uint rows, n_heads, n_kv, splits; float scale; };
// The keys the rows of one chat read together: base 0 up to wrap, base 1 after it.
struct Run { device const uchar* k[2]; device const uchar* v[2]; long stride, wrap, len; };

// Row w's keys start `at` positions behind its lead's (a ring's window moves a position a row); glm_read.cu's rule.
inline void find_runs(device const View* views, uint n, uint step, threadgroup Run* run, threadgroup uint* lead, threadgroup long* at) {
    for (uint w = 0; w < n; ++w) {
        const View x = views[w * step];
        uint to = w;
        long d = 0;
        for (uint g = 0; g < w; ++g) {
            const View y = views[g * step];
            const long st = y.k[0].stride;
            if (lead[g] != g || st <= 0 || x.k[0].stride != st || x.k[1].base != y.k[1].base || x.v[1].base != y.v[1].base) continue;
            const long dk = long(ulong(x.k[0].base) - ulong(y.k[0].base)), dv = long(ulong(x.v[0].base) - ulong(y.v[0].base));
            if (dk != dv || dk % st != 0) continue;
            long e = dk / st;   // behind the first row: past the ring's end
            if (e < 0 && y.k[1].count > 0) e += long(ulong(y.k[0].base) - ulong(y.k[1].base)) / st + y.k[0].count;
            if (e < 0 || e > 64) continue;
            to = g, d = e;
            break;
        }
        lead[w] = to, at[w] = d;
        if (to == w) run[w] = {{x.k[0].base, x.k[1].base}, {x.v[0].base, x.v[1].base}, x.k[0].stride, LONG_MAX, 0};
        run[to].len = max(run[to].len, d + x.len);
        if (x.k[1].count > 0) run[to].wrap = d + x.k[0].count;
    }
}

template <bool Int4>
[[max_total_threads_per_threadgroup(512)]] kernel void decode_partials(constant DecodeArgs& a [[buffer(0)]],
        uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint2 size [[threads_per_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    threadgroup half tk[128 * 32], tv[32 * 128];
    threadgroup Run run[8];
    threadgroup uint lead[8];
    threadgroup long at[8];
    const uint kvh = tg.x % a.n_kv, first = tg.x / a.n_kv * 8, n = min(8u, a.rows - first), w = sg / 2;
    device const View* views = a.views + first * a.n_kv + kvh;
    if (t == 0) find_runs(views, n, a.n_kv, run, lead, at);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool live = w < n;
    const uint fn = lane_col(l), head = (sg & 1) * 8 + lane_row(l);
    Rows<float> r;
    rows_begin(r, a.q + (ulong(first + (live ? w : 0)) * a.n_heads + kvh * 16 + head) * 128, fn);
    const uint own = live ? lead[w] : n;
    const long lo = live ? at[w] : 0, hi = live ? lo + views[w * a.n_kv].len - 1 : -1;
    for (uint g = 0; g < n; ++g) {
        if (lead[g] != g) continue;
        const Run u = run[g];
        const long tiles = (u.len + 31) / 32, end = long(tg.y + 1) * tiles / long(a.splits);
        for (long tile = long(tg.y) * tiles / long(a.splits); tile < end; ++tile) {
            const long i0 = tile * 32;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = t; c < 512; c += size.x) {   // 16 values each: (side, key, eighth of the record)
                const uint key = (c >> 3) & 31, d0 = (c & 7) * 16, side = c >> 8;
                const long i = i0 + key;
                half h[16] = {};
                if (i < u.len) {
                    const uint part = i < u.wrap ? 0 : 1;
                    unpack<Int4>((side ? u.v[part] : u.k[part]) + (part ? i - u.wrap : i) * u.stride, d0, h);
                }
                if (side) for (uint j = 0; j < 16; ++j) tv[key * 128 + d0 + j] = h[j];
                else for (uint j = 0; j < 16; ++j) tk[(d0 + j) * 32 + key] = h[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (own == g && i0 <= hi) attend(r, tk, tv, i0, lo, hi, a.scale, fn);
        }
    }
    if (!live) return;
    const float sum = rows_sum(r.sum);
    device float* o = a.partials + (((ulong(first + w) * a.n_kv + kvh) * a.splits + tg.y) * 16 + head) * 130;
    if (fn == 0) o[0] = r.mx, o[1] = sum;
    for (uint j = 0; j < 16; ++j) {
        o[2 + 8 * j + fn] = r.o[j].thread_elements()[0];
        o[2 + 8 * j + fn + 1] = r.o[j].thread_elements()[1];
    }
}
template [[host_name("decode_partials_f16")]] kernel void decode_partials<false>(constant DecodeArgs&, uint2, uint, uint2, uint, uint);
template [[host_name("decode_partials_int4")]] kernel void decode_partials<true>(constant DecodeArgs&, uint2, uint, uint2, uint, uint);

// The activations for read_mm: a q8_1 block's 32 values as FP16.
struct PrepArgs { device const uchar* xq; device uchar* xt; uint blocks; };
[[max_total_threads_per_threadgroup(256)]] kernel void read_prepare(constant PrepArgs& a [[buffer(0)]], uint b [[thread_position_in_grid]]) {
    if (b >= a.blocks) return;
    device const uchar* s = a.xq + ulong(b) * 36;
    device half4* d = (device half4*) (a.xt + ulong(b) * 64);
    const float sc = float(*(device const half*) s);
    for (uint i = 0; i < 8; ++i) d[i] = half4(float4(((device const packed_char4*) (s + 4))[i]) * sc);
}

// Q4_K by those activations, 64 outputs x 32 rows a threadgroup, one sub-block of 32 weights a round, both sides FP16
// (the exact integer form of the decode's kernels takes a third longer here).
struct MmArgs { device const uchar* w; device const uchar* xt; device float* y; ulong wrow, xrow; uint n_in, n_out, rows; };
[[max_total_threads_per_threadgroup(128)]] kernel void read_mm_q4k(constant MmArgs& a [[buffer(0)]],
        uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    threadgroup half ta[4 * 64 * 8], tb[4 * 32 * 8];   // weights and activations as 8 x 8 matrices: [k / 8][output][k % 8], [k / 8][row / 8][k % 8][row % 8]
    const uint o0 = tg.x * 64, r0 = tg.y * 32;
    const uint wo = t >> 1, k0 = (t & 1) * 16, xr = t >> 2, x0 = (t & 3) * 8;
    device const uchar* w = a.w + ulong(min(o0 + wo, a.n_out - 1)) * a.wrow;
    device const half4* x = (device const half4*) (a.xt + ulong(min(r0 + xr, a.rows - 1)) * a.xrow + x0 * 2);
    const uint oa = (sg & 1) * 32, ra = (sg >> 1) * 16;
    simdgroup_float8x8 m[4][2];
    for (uint i = 0; i < 4; ++i) m[i][0] = m[i][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint c = 0; c < a.n_in / 32; ++c) {
        const uint j = c & 7, hi = (j & 1) * 4;
        device const uchar* b = w + (c >> 3) * 144;
        device const uchar* s = b + 4;
        const uint js = j & 3;
        const uint sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[js] >> 6) << 4);
        const uint mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
        const float2 d = float2(((device const half2*) b)[0]) * float2(sc, mn);
        const uint4 q = (uint4(((device const packed_uint4*) (b + 16 + 32 * (j >> 1) + k0))[0]) >> hi) & 0x0F0F0F0F;
        const half4 h0 = x[c * 8], h1 = x[c * 8 + 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4; ++i) *(threadgroup half4*) (ta + ((k0 / 8 + i / 2) * 64 + wo) * 8 + (i & 1) * 4) = half4(float4(as_type<uchar4>(q[i])) * d.x - d.y);
        for (uint i = 0; i < 4; ++i) tb[x0 * 32 + (xr & 24) * 8 + i * 8 + (xr & 7)] = h0[i], tb[x0 * 32 + (xr & 24) * 8 + (i + 4) * 8 + (xr & 7)] = h1[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 4; ++k) {
            simdgroup_half8x8 ma, mb[2];
            for (uint g = 0; g < 2; ++g) simdgroup_load(mb[g], tb + k * 256 + (ra + 8 * g) * 8, 8);
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(ma, ta + (k * 64 + oa + 8 * i) * 8, 8);
                for (uint g = 0; g < 2; ++g) simdgroup_multiply_accumulate(m[i][g], ma, mb[g], m[i][g]);
            }
        }
    }
    const uint fm = lane_row(l), fn = lane_col(l);
    for (uint i = 0; i < 4; ++i)
        for (uint g = 0; g < 2; ++g)
            for (uint e = 0; e < 2; ++e) {
                const uint o = o0 + oa + 8 * i + fm, r = r0 + ra + 8 * g + fn + e;
                if (o < a.n_out && r < a.rows) a.y[ulong(r) * a.n_out + o] = m[i][g].thread_elements()[e];
            }
}
)MSL"
