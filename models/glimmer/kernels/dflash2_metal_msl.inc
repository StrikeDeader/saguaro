// models/glimmer/kernels/dflash2_metal_msl.inc - the DFlash-2 drafter's kernels in MSL, compiled at run time by
// dflash2_metal.cpp.  Same element bodies and op order as dflash2_body.inc; Metal has no double, so the sums run in f32
// (as the CUDA / HIP backend's do - values agree to rounding, not bit for bit), and cos / sin use the argument-reduced
// form from glm_attn_msl.inc so the f32 theta chain's trig matches the CPU's f64 trig to the grid.
R"MSL(
#include <metal_stdlib>
using namespace metal;

struct ConvArgs {
    device const float* x; device const float* dyn; device const float* base; device const float* resid;
    device float* out; ulong dyn_stride; uint rows; uint block; uint H; uint group; uint ntap; uint has_resid;
};
struct RopeTableArgs { device const int* pos; device float* table; uint rows; uint rope_dim; float ts; };

// cos and sin of t by one Cody-Waite reduction (glm_attn_msl.inc): k * pi/2 subtracted in two steps so a large f32 t keeps
// its low bits, then precise cos / sin of the small remainder.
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

// The grouped dynamic convolution (dflash2_body.inc conv_elem), one output element a thread: the shift stays inside the
// block (rb = r % block, taps o <= rb), the taps summed in f32.
[[max_total_threads_per_threadgroup(256)]] kernel void df2_conv(constant ConvArgs& a [[buffer(0)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= a.rows * a.H) return;
    const uint r = gid / a.H, c = gid % a.H, groups = a.H / a.group, g = c / a.group, rb = r % a.block;
    device const float* dr = a.dyn + ulong(r) * a.dyn_stride;
    float acc = 0.0f;
    for (uint o = 0; o <= rb && o < a.ntap; ++o)
        acc += (a.base[ulong(o) * a.H + c] + dr[o * groups + g]) * a.x[ulong(r - o) * a.H + c];
    a.out[gid] = a.has_resid ? a.resid[gid] + acc : acc;
}

// The rope table (dflash2_body.inc rope_table_row): one thread a (row, pair); it walks the f32 theta chain to its pair
// (t *= ts, i steps - the CUDA backend's order, so the chain's bits are identical) then takes the one cos / sin.
[[max_total_threads_per_threadgroup(256)]] kernel void df2_rope_table(constant RopeTableArgs& a [[buffer(0)]],
        uint gid [[thread_position_in_grid]]) {
    const uint halfd = a.rope_dim / 2;
    if (gid >= a.rows * halfd) return;
    const uint r = gid / halfd, i = gid % halfd;
    float t = float(a.pos[r]);
    for (uint k = 0; k < i; ++k) t = t * a.ts;
    const float2 cs = cos_sin(t);
    device float* row = a.table + ulong(r) * a.rope_dim;
    row[i] = cs.x;
    row[halfd + i] = cs.y;
}

struct NormRopeArgs {
    device const float* q; device const float* k; device const float* gq; device const float* gk;
    device const float* table; device float* qo; device float* ko;
    uint block; uint q_block; uint q_heads; uint k_heads; uint head_dim; float eps;
};
struct KvRingArgs {
    device const float* kin; device const float* vin; device const float* gk; device const int* pos;
    device const float* table; device float* kring[8]; device float* vring[8];
    ulong first; ulong each; ulong slots; uint rows; uint heads; uint head_dim; float eps;
};

// One (row, head) RMS norm over head_dim (gamma `g`) then the NEOX rotation by `tab` (dflash2_body.inc norm_rope_head): a
// simdgroup a head, lanes stride the dims, the sum of squares in f32 by simd_sum, `y` staged for the pair-offset rotation.
// `out` gets the rotated head; a null `tab` writes the normed head unrotated (the ring's V path never calls this).
inline void norm_rope_head(device const float* in, device const float* g, device const float* tab, float eps,
                           uint head_dim, uint lane, threadgroup float* y, device float* out) {
    const uint halfd = head_dim / 2;
    float ss = 0.0f;
    for (uint d = lane; d < head_dim; d += 32) ss += in[d] * in[d];
    ss = simd_sum(ss);
    const float scale = 1.0f / precise::sqrt(ss / float(head_dim) + eps);
    for (uint d = lane; d < head_dim; d += 32) y[d] = in[d] * scale * g[d];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = lane; d < head_dim; d += 32) {
        if (tab == nullptr) { out[d] = y[d]; continue; }
        const uint i = d < halfd ? d : d - halfd;
        const float c = tab[i], s = tab[halfd + i];
        out[d] = d < halfd ? y[d] * c - y[d + halfd] * s : y[d - halfd] * s + y[d] * c;
    }
}

// The block's q and k per (row, head): a simdgroup a head over q_heads then k_heads.  q holds only the first q_block rows of
// each block (the drafter's late-layer cut); k holds every row.  Matches the CUDA norm_rope_qk_kernel's ri mapping.
[[max_total_threads_per_threadgroup(32)]] kernel void df2_norm_rope_qk(constant NormRopeArgs& a [[buffer(0)]],
        uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float y[256];
    const uint heads = a.q_heads + a.k_heads, r = tg / heads, hh = tg % heads;
    const bool isq = hh < a.q_heads;
    if (isq && r % a.block >= a.q_block) return;
    const uint ri = isq ? (r / a.block) * a.q_block + r % a.block : r;
    const uint h = isq ? hh : hh - a.q_heads;
    const uint hcount = isq ? a.q_heads : a.k_heads;
    const ulong at = (ulong(ri) * hcount + h) * a.head_dim;
    norm_rope_head((isq ? a.q : a.k) + at, isq ? a.gq : a.gk, a.table + ulong(r) * a.head_dim, a.eps, a.head_dim, lane,
                   y, (isq ? a.qo : a.ko) + at);
}

// The context update's ring write: K (normed + rotated) and V of each row into the head-major rings at slot pos % slots.
// A simdgroup a (row, head).  The later row wins a slot two rows of one conversation share (the CPU loop's order): a row
// whose slot a later row of the same conversation rewrites writes nothing, so no two blocks race on a slot.
[[max_total_threads_per_threadgroup(32)]] kernel void df2_kv_ring(constant KvRingArgs& a [[buffer(0)]],
        uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float y[256];
    const uint r = tg / a.heads, h = tg % a.heads;
    const ulong slot = ulong(a.pos[r]) % a.slots, chat = (a.first + r) / a.each;
    for (uint r2 = r + 1; r2 < a.rows && (a.first + r2) / a.each == chat; ++r2)   // this conversation's later rows
        if (ulong(a.pos[r2]) % a.slots == slot) return;                           // a later row rewrites this slot
    device float* kring = a.kring[chat];
    device float* vring = a.vring[chat];
    const ulong from = (ulong(r) * a.heads + h) * a.head_dim;
    const ulong at = (ulong(h) * a.slots + slot) * a.head_dim;
    norm_rope_head(a.kin + from, a.gk, a.table + ulong(r) * a.head_dim, a.eps, a.head_dim, lane, y, kring + at);
    for (uint d = lane; d < a.head_dim; d += 32) vring[at + d] = a.vin[from + d];
}

struct AttnArgs {
    device const float* q; device const float* kblk; device const float* vblk; device float* out;
    device const float* k[8]; device const float* v[8]; long s[8];
    int slots, window, rows, q_rows, q_heads, kv_heads, hd, causal;
};

// The block's attention.  A simdgroup takes 8 queries of one KV head and walks that head's keys 32 at a time - the ring in
// slot order (the softmax does not care), then the block's own: a lane scores one key, the softmax runs online, and for P V
// a lane owns U output dims.
template <int U> [[max_total_threads_per_threadgroup(64)]] kernel void df2_attention(constant AttnArgs& a [[buffer(0)]],
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shared[2 * 32 * 8];
    threadgroup float* P = shared + sg * 256;   // [key][query]
    const int gqa = a.q_heads / a.kv_heads, chat = tg.y / a.kv_heads, kvh = tg.y % a.kv_heads;
    const int first = int(tg.x * 2 + sg) * 8, total = a.q_rows * gqa, hd = a.hd;
    if (first >= total) return;
    const long s = a.s[chat];
    const int ring = int(min(s, long(a.slots))), keys = ring + a.rows;
    device const float* kr = a.k[chat] + long(kvh) * a.slots * hd;
    device const float* vr = a.v[chat] + long(kvh) * a.slots * hd;
    device const float* kb = a.kblk + long(chat * a.rows * a.kv_heads + kvh) * hd;
    device const float* vb = a.vblk + long(chat * a.rows * a.kv_heads + kvh) * hd;
    const long bstep = long(a.kv_heads) * hd;
    const float scale = 1.0f / precise::sqrt(float(hd));
    int row[8];
    ulong at[8];
    float m[8], l[8], O[8][U];
    for (int i = 0; i < 8; ++i) {
        const int qi = min(first + i, total - 1);   // past the last query: a repeat, not written
        row[i] = qi / gqa;
        at[i] = (ulong(chat * a.q_rows + row[i]) * a.q_heads + kvh * gqa + qi % gqa) * hd;
        m[i] = -INFINITY;
        l[i] = 0.0f;
        for (int u = 0; u < U; ++u) O[i][u] = 0.0f;
    }
    for (int k0 = 0; k0 < keys; k0 += 32) {
        const int k = k0 + int(lane);
        // a ring key's distance behind the block's first row (1: the newest); row r sees it while r + back < window
        const long back = k < ring ? (s - 1 - k) % a.slots + 1 : 0;
        const bool have = k < keys && (k >= ring || back < a.window);
        float sc[8];
        for (int i = 0; i < 8; ++i) sc[i] = 0.0f;
        if (have) {
            device const float* key = k < ring ? kr + long(k) * hd : kb + long(k - ring) * bstep;
            for (int d = 0; d < hd; d += 2) {
                const float2 kv = float2(key[d], key[d + 1]);
                for (int i = 0; i < 8; ++i) sc[i] += dot(float2(a.q[at[i] + d], a.q[at[i] + d + 1]), kv);
            }
        }
        for (int i = 0; i < 8; ++i) {
            const bool ok = have && (k < ring ? row[i] + back < a.window : (!a.causal || k - ring <= row[i]));
            const float v = ok ? sc[i] * scale : -INFINITY, top = max(m[i], simd_max(v));
            const float keep = m[i] == -INFINITY ? 0.0f : precise::exp(m[i] - top), p = ok ? precise::exp(v - top) : 0.0f;
            P[lane * 8 + i] = p;
            m[i] = top;
            l[i] = l[i] * keep + simd_sum(p);
            for (int u = 0; u < U; ++u) O[i][u] *= keep;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = 0; t < 32 && k0 + t < keys; ++t) {
            const int kt = k0 + t;
            if (kt < ring && (s - 1 - kt) % a.slots + 1 >= a.window) continue;   // no row sees it: its bytes may be stale
            device const float* val = kt < ring ? vr + long(kt) * hd : vb + long(kt - ring) * bstep;
            for (int u = 0; u < U; ++u) {
                const int d = int(lane) * U + u;
                const float x = d < hd ? val[d] : 0.0f;
                for (int i = 0; i < 8; ++i) O[i][u] += P[t * 8 + i] * x;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 8 && first + i < total; ++i)
        for (int u = 0; u < U; ++u) {
            const int d = int(lane) * U + u;
            if (d < hd) a.out[at[i] + d] = O[i][u] / l[i];
        }
}
#define ATTN(U) template [[host_name("df2_attention_u" #U)]] kernel void df2_attention<U>(constant AttnArgs&, uint2, uint, uint);
ATTN(1) ATTN(2) ATTN(4) ATTN(8)

struct TopkArgs {
    device const float* logits; device float* cval; device int* cidx; device float* val; device int* tok;
    long lstride, n; int top_k, chunks;
};
inline bool topk_better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// The threadgroup's best of its threads' (value, index), for all of them.
inline void topk_best(thread float& bv, thread int& bi, threadgroup float* wv, threadgroup int* wi, uint sg) {
    const float v = simd_max(bv);
    const int i = simd_min(bv == v ? bi : INT_MAX);
    threadgroup_barrier(mem_flags::mem_threadgroup);   // the last round's reads are done
    wv[sg] = v;
    wi[sg] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bv = wv[0];
    bi = wi[0];
    for (int w = 1; w < 8; ++w)
        if (topk_better(wv[w], wi[w], bv, bi)) { bv = wv[w]; bi = wi[w]; }
}

// The best top_k of one 4096-wide slice of a row.  A round takes the best value that comes after the last round's pick.
[[max_total_threads_per_threadgroup(256)]] kernel void df2_topk_part(constant TopkArgs& a [[buffer(0)]],
        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float wv[8];
    threadgroup int wi[8];
    const long c0 = long(tg.y) * 4096;
    const int tid = sg * 32 + lane, n = int(min(a.n - c0, 4096l));
    float x[16];
    for (int u = 0; u < 16; ++u) x[u] = tid + u * 256 < n ? a.logits[long(tg.x) * a.lstride + c0 + tid + u * 256] : NAN;
    float pv = INFINITY;
    int pi = -1;
    for (int k = 0; k < a.top_k; ++k) {
        float bv = -INFINITY;
        int bi = INT_MAX;
        for (int u = 0; u < 16; ++u) {
            const int i = int(c0) + tid + u * 256;
            if (topk_better(pv, pi, x[u], i) && topk_better(x[u], i, bv, bi)) { bv = x[u]; bi = i; }
        }
        topk_best(bv, bi, wv, wi, sg);
        if (tid == 0) {
            const long o = (long(tg.x) * a.chunks + tg.y) * a.top_k + k;
            a.cval[o] = bv;
            a.cidx[o] = bi;   // INT_MAX: the slice has no more
        }
        pv = bv;
        pi = bi;
    }
}

[[max_total_threads_per_threadgroup(256)]] kernel void df2_topk_merge(constant TopkArgs& a [[buffer(0)]],
        uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float wv[8];
    threadgroup int wi[8];
    const int tid = sg * 32 + lane, nc = a.chunks * a.top_k;
    device const float* cv = a.cval + long(row) * nc;
    device const int* ci = a.cidx + long(row) * nc;
    float pv = INFINITY;
    int pi = -1;
    for (int k = 0; k < a.top_k; ++k) {
        float bv = -INFINITY;
        int bi = INT_MAX;
        for (int j = tid; j < nc; j += 256)
            if (ci[j] != INT_MAX && topk_better(pv, pi, cv[j], ci[j]) && topk_better(cv[j], ci[j], bv, bi)) { bv = cv[j]; bi = ci[j]; }
        topk_best(bv, bi, wv, wi, sg);
        if (tid == 0) {
            a.val[long(row) * a.top_k + k] = bv;
            a.tok[long(row) * a.top_k + k] = bi == INT_MAX ? 0 : bi;   // (a row of NaN: still a token the walk can read)
        }
        pv = bv;
        pi = bi;
    }
}

struct SelectArgs {
    device const float* hp; device const float* val; device const int* tok; device const float* pred_cb;
    device const float* succ_cb; device int* out_tok; device float* out_prob; int anchor[8]; int rank, top_k, rows;
};

// The candidate walk, a threadgroup a conversation: serial over the rows (a pick seeds the next row), a simdgroup a candidate.
[[max_total_threads_per_threadgroup(256)]] kernel void df2_select(constant SelectArgs& a [[buffer(0)]],
        uint chat [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float vp[256], sc[256];
    threadgroup int prev;
    const int tid = sg * 32 + lane;
    if (tid == 0) prev = a.anchor[chat];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < a.rows; ++i) {
        const long r = long(chat) * a.rows + i;
        if (tid < a.rank) vp[tid] = a.pred_cb[long(prev) * a.rank + tid] * a.hp[r * a.rank + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = sg; j < a.top_k; j += 8) {
            device const float* succ = a.succ_cb + long(a.tok[r * a.top_k + j]) * a.rank;
            float acc = 0.0f;
            for (int d = lane; d < a.rank; d += 32) acc += succ[d] * vp[d];
            acc = simd_sum(acc);
            if (lane == 0) sc[j] = a.val[r * a.top_k + j] + acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int pick = 0;
            for (int j = 1; j < a.top_k; ++j)
                if (sc[j] > sc[pick]) pick = j;
            float z = 0.0f;
            for (int j = 0; j < a.top_k; ++j) z += precise::exp(sc[j] - sc[pick]);
            prev = a.tok[r * a.top_k + pick];
            a.out_tok[r] = prev;
            a.out_prob[r] = 1.0f / z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
)MSL"
