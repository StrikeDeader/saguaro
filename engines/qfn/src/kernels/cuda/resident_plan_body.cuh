// src/kernels/cuda/resident_plan_body.cuh - the all-resident plan of one window (verify_kernels.hpp's resident_plan), run by
// one block of MAXE threads (n <= MAXE entries): resident_plan_kernel's body, shared with the fused launches that end in it.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels {
struct ResidentPlanArgs {
    const int32_t* res; int n_expert; const uint8_t* cache_base; const unsigned long long* slot_off; long long blob;
    int32_t* pl; long long capx; uint32_t* skip; uint32_t ring; volatile uint32_t* plan_err;
};
template <int MAXE>
__device__ __forceinline__ void resident_plan_body(const int32_t* ids, int n, int k, const ResidentPlanArgs& pa) {
    const int32_t* res = pa.res;
    const int n_expert = pa.n_expert;
    const uint8_t* cache_base = pa.cache_base;
    const unsigned long long* slot_off = pa.slot_off;
    const long long blob = pa.blob, capx = pa.capx;
    int32_t* pl = pa.pl;
    uint32_t* skip = pa.skip;
    const uint32_t ring = pa.ring;
    volatile uint32_t* plan_err = pa.plan_err;

    __shared__ int32_t s_ids[MAXE];
    __shared__ bool s_drp[MAXE];
    __shared__ int32_t s_excl[MAXE];
    __shared__ int32_t s_wsum[(MAXE / 32)];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
    }
    __syncthreads();
    // PLAN-turbo-live: a pick repeated within its token is a dropped one (the top-1 at weight 0): not planned
    bool drp = false;
    if (tid < n) {
        for (int j = tid - tid % k; j < tid; ++j)
            if (s_ids[j] == eid) { drp = true; break; }
        s_drp[tid] = drp;
        if (!drp && slot < 0) atomicOr(&s_bad, 1);
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {   // #871: the all-resident graph has no host plan to fall back on
            pl[0] = 0; pl[1] = 0; pl[2] = 0;   // an empty plan: no expert runs on a stale pointer
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n && !drp) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid && !s_drp[j]) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && !drp && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) {
        s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < (MAXE / 32); ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n && !drp) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < (MAXE / 32); ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < (MAXE / 32); ++w) tot += s_wsum[w];
        const int groups = tot & 0xffff, entries = tot >> 16;   // (n when nothing is dropped)
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}
}  // namespace strata::kernels
