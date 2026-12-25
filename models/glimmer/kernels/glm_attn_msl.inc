// models/glimmer/kernels/glm_attn_msl.inc - glm_attn.cu's RoPE and append in MSL (the decode is the shared lane's kernel).
R"MSL(
#include <metal_stdlib>
using namespace metal;

struct RopeArgs { device float* x; device const long* pos; uint heads; uint hd; float ts; };
struct Plan { device uchar* k; device uchar* v; };
struct AppendArgs { device const float* k; device const float* v; device const Plan* plan; uint rows, n_kv, hd, rec; int fmt; };

// cos and sin of an f32 angle up to a million: Metal has no f64, so the multiple of pi/2 is taken off with two exact
// steps first (k * PIO2_1 and theta share a grid of 2^-23, so the first difference has no rounding).
inline float2 cos_sin(float t) {
    const float k = rint(t * 0.636619772f);
    const float r = fma(-k, -4.37113883e-8f, fma(-k, 1.57079637f, t));
    const float c = precise::cos(r), s = precise::sin(r);
    switch (uint(k) & 3) {
        case 0: return float2(c, s);
        case 1: return float2(-s, c);
        case 2: return float2(-c, -s);
        default: return float2(s, -c);
    }
}

// One simdgroup a row; a lane takes pairs lane, lane + 32, ... and walks theta to them in f32 (ref.py's order).
[[max_total_threads_per_threadgroup(32)]] kernel void rope(constant RopeArgs& a [[buffer(0)]],
        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float theta = float(a.pos[row]);
    for (uint s = 0; s < lane; ++s) theta = theta * a.ts;
    for (uint pair = lane; pair < a.hd / 2; pair += 32) {
        if (pair >= 32) for (uint s = 0; s < 32; ++s) theta = theta * a.ts;
        const float2 cs = cos_sin(theta);
        for (uint h = 0; h < a.heads; ++h) {
            device float* x = a.x + (ulong(row) * a.heads + h) * a.hd + 2 * pair;
            const float v0 = x[0], v1 = x[1];
            x[0] = v0 * cs.x - v1 * cs.y;
            x[1] = v0 * cs.y + v1 * cs.x;
        }
    }
}

// One record written by one simdgroup; the bits are glm_kv_fmt.hpp's.
inline void put_record(device const float* src, device uchar* dst, int fmt, uint hd, uint lane) {
    if (fmt == 0) {
        for (uint d = lane; d < hd; d += 32) ((device float*) dst)[d] = src[d];
    } else if (fmt == 1) {
        for (uint d = lane; d < hd; d += 32) ((device half*) dst)[d] = half(src[d]);
    } else if (fmt == 2) {
        float amax = 0.0f;
        for (uint d = lane; d < hd; d += 32) amax = fmax(amax, fabs(src[d]));
        const half s = half(max(simd_max(amax) / 127.0f, 0x1p-24f));
        for (uint d = lane; d < hd; d += 32) ((device char*) dst)[d] = char(clamp(rint(src[d] / float(s)), -127.0f, 127.0f));
        if (lane == 0) *(device half*) (dst + hd) = s;
    } else {
        for (uint g = 0; g < hd / 32; ++g) {
            const float x = src[g * 32 + lane], low = simd_min(x), high = simd_max(x);
            const float span = high - low > 0.0f ? high - low : fabs(high);
            const half s = half(max(span / 15.0f, 0x1p-24f)), o = half(low / float(s));
            const uint q = uint(clamp(rint(x / float(s) - float(o)), 0.0f, 15.0f));
            const uint up = simd_shuffle_xor(q, ushort(1));
            if ((lane & 1) == 0) dst[g * 16 + lane / 2] = uchar(q | (up << 4));
            if (lane == 0) *(device half2*) (dst + hd / 2 + 4 * g) = half2(s, o);
        }
    }
}

// One simdgroup a (row, K/V head, side) record.
[[max_total_threads_per_threadgroup(128)]] kernel void append(constant AppendArgs& a [[buffer(0)]],
        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint w = tg * 4 + sg;
    if (w >= a.rows * a.n_kv * 2) return;
    const uint row = w / (a.n_kv * 2), kv = w % (a.n_kv * 2) / 2;
    const bool side = w & 1;
    put_record((side ? a.v : a.k) + (ulong(row) * a.n_kv + kv) * a.hd, (side ? a.plan[row].v : a.plan[row].k) + ulong(kv) * a.rec,
               a.fmt, a.hd, lane);
}

// glm_read.hpp's destinations: position p at a + slot * stride below the split, else at b.
struct ReadDst { device uchar* ka; device uchar* va; device uchar* kb; device uchar* vb; long ring, base, split, stride; int fmt; int pad; };
struct ReadAppendArgs { device const float* k; device const float* v; ReadDst d; long pos0; uint rows, n_kv, hd; };
[[max_total_threads_per_threadgroup(128)]] kernel void read_append(constant ReadAppendArgs& a [[buffer(0)]],
        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint w = tg * 4 + sg;
    if (w >= a.rows * a.n_kv * 2) return;
    const uint row = w / (a.n_kv * 2), kv = w % (a.n_kv * 2) / 2;
    const bool side = w & 1;
    const long p = a.pos0 + row;
    device uchar* dst = p < a.d.split ? (side ? a.d.va : a.d.ka) + (a.d.ring > 0 ? p % a.d.ring : p - a.d.base) * a.d.stride
                                      : (side ? a.d.vb : a.d.kb) + (p - a.d.split) * a.d.stride;
    put_record((side ? a.v : a.k) + (ulong(row) * a.n_kv + kv) * a.hd, dst + kv * (a.d.stride / a.n_kv), a.d.fmt, a.hd, lane);
}
)MSL"
