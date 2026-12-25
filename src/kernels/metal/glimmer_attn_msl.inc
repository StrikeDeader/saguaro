// src/kernels/metal/glimmer_attn_msl.inc - glimmer_attn.cu's kernels in MSL.  The decode also reads the family's
// INT4-g32 record (format 3, models/glimmer/kernels/glm_kv_fmt.hpp), so both launchers share one kernel.
R"MSL(
#include <metal_stdlib>
using namespace metal;

struct NormArgs { device const float* x; device const float* w; device float* out; uint vecs; uint hd; float eps; };
struct GateArgs { device const float* attn; device const float* gate; device float* sig; device float* out; uint n; };
struct Span { device const uchar* base; long stride; long count; };
struct View { Span k[2]; Span v[2]; long len; };
struct DecodeArgs {
    device const View* views; device const float* q; device float* partials; device float* out;
    uint n_heads, n_kv, hd, gqa, splits; float scale;
};

[[max_total_threads_per_threadgroup(128)]] kernel void qk_norm(constant NormArgs& a [[buffer(0)]],
        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint v = tg * 4 + sg;
    if (v >= a.vecs) return;
    device const float* p = a.x + ulong(v) * a.hd;
    float acc = 0.0f;
    for (uint i = lane; i < a.hd; i += 32) acc += p[i] * p[i];
    const float s = 1.0f / precise::sqrt(simd_sum(acc) / float(a.hd) + a.eps);
    for (uint i = lane; i < a.hd; i += 32) a.out[ulong(v) * a.hd + i] = p[i] * s * a.w[i];
}

[[max_total_threads_per_threadgroup(256)]] kernel void out_gate(constant GateArgs& a [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const float s = 1.0f / (1.0f + precise::exp(-a.gate[i]));
    if (a.sig) a.sig[i] = s;
    a.out[i] = a.attn[i] * s;
}

// A lane's D consecutive values of a record, by K/V format.
template <int F, int D> inline void load(device const uchar* rec, uint hd, uint lane, thread float* o) {
    const uint d = lane * D;
    if (F == 0) {
        for (int j = 0; j < D; ++j) o[j] = ((device const float*) rec)[d + j];
    } else if (F == 1) {
        for (int j = 0; j < D; ++j) o[j] = float(((device const half*) rec)[d + j]);
    } else if (F == 2) {
        const float s = float(*(device const half*) (rec + hd));
        for (int j = 0; j < D; ++j) o[j] = float(((device const char*) rec)[d + j]) * s;
    } else {   // a lane's values lie in one group: D divides 32
        const half2 so = *(device const half2*) (rec + hd / 2 + 4 * (d / 32));
        for (int j = 0; j < D; ++j) {
            const uint i = d + j, b = rec[i / 2];
            o[j] = (float((i & 1) ? b >> 4 : b & 15) + float(so.y)) * float(so.x);
        }
    }
}
inline device const uchar* record(thread const Span* s, long p) {
    return p < s[0].count ? s[0].base + p * s[0].stride : s[1].base + (p - s[0].count) * s[1].stride;
}

// One threadgroup a (view, split); a simdgroup takes four of the view's query heads and reads each key once for them.
template <int F, int D>
[[max_total_threads_per_threadgroup(512)]] kernel void decode(constant DecodeArgs& a [[buffer(0)]],
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint unit = tg.x, split = tg.y, r0 = sg * 4;
    if (r0 >= a.gqa) return;
    const View view = a.views[unit];
    const long c0 = long(split) * view.len / long(a.splits), c1 = long(split + 1) * view.len / long(a.splits);
    const uint head0 = unit / a.n_kv * a.n_heads + unit % a.n_kv * a.gqa;
    float q[4][D], acc[4][D];
    for (uint h = 0; h < 4; ++h)
        for (int j = 0; j < D; ++j) {
            q[h][j] = a.q[ulong(head0 + min(r0 + h, a.gqa - 1)) * a.hd + lane * D + j];
            acc[h][j] = 0.0f;
        }
    float4 m = -INFINITY, l = 0.0f;
    for (long p = c0; p < c1; ++p) {
        float x[D];
        load<F, D>(record(view.k, p), a.hd, lane, x);
        float4 dot = 0.0f;
        for (uint h = 0; h < 4; ++h)
            for (int j = 0; j < D; ++j) dot[h] += q[h][j] * x[j];
        const float4 s = simd_sum(dot) * a.scale;
        const float4 top = max(m, s), keep = precise::exp(m - top), w = precise::exp(s - top);
        m = top;
        l = l * keep + w;
        load<F, D>(record(view.v, p), a.hd, lane, x);
        for (uint h = 0; h < 4; ++h)
            for (int j = 0; j < D; ++j) acc[h][j] = acc[h][j] * keep[h] + w[h] * x[j];
    }
    device float* part = a.partials + (ulong(unit) * a.splits + split) * a.gqa * (2 + a.hd);
    for (uint h = 0; h < 4 && r0 + h < a.gqa; ++h) {
        device float* o = part + (r0 + h) * (2 + a.hd);
        if (lane == 0) {
            o[0] = m[h];
            o[1] = l[h];
        }
        for (int j = 0; j < D; ++j) o[2 + lane * D + j] = acc[h][j];
    }
}
#define DECODE(F, D) template [[host_name("decode_f" #F "_d" #D)]] kernel void decode<F, D>(constant DecodeArgs&, uint2, uint, uint);
#define DECODE_D(F) DECODE(F, 1) DECODE(F, 2) DECODE(F, 4) DECODE(F, 8)
DECODE_D(0) DECODE_D(1) DECODE_D(2) DECODE_D(3)

// glm_splitk_merge_row: one simdgroup a query row.
[[max_total_threads_per_threadgroup(32)]] kernel void merge(constant DecodeArgs& a [[buffer(0)]],
        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float wt[64];
    const uint unit = tg.x, r = tg.y;
    const ulong stride = a.gqa * (2 + a.hd);
    device const float* p = a.partials + ulong(unit) * a.splits * stride + r * (2 + a.hd);
    device float* o = a.out + ulong(unit / a.n_kv * a.n_heads + unit % a.n_kv * a.gqa + r) * a.hd;
    float m = p[0];
    for (uint s = 1; s < a.splits; ++s) m = max(m, p[s * stride]);
    for (uint s = lane; s < a.splits; s += 32) wt[s] = precise::exp(p[s * stride] - m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l = 0.0f;
    for (uint s = 0; s < a.splits; ++s) l += p[s * stride + 1] * wt[s];
    for (uint d = lane; d < a.hd; d += 32) {
        float v = 0.0f;
        for (uint s = 0; s < a.splits; ++s) v += p[s * stride + 2 + d] * wt[s];
        o[d] = l > 0.0f ? v / l : 0.0f;
    }
}
)MSL"
