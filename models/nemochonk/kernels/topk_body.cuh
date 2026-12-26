// models/nemochonk/kernels/topk_body.cuh - the indexer's pick of one row (dsa.cu's kernel, step_tab.cu's).
#pragma once

#include "nemochonk/kernels/dsa.hpp"
#include "nemochonk/kernels/dsa_device.hpp"

namespace nemochonk::dsa {
namespace {

// ---- the ordered key: the float's bits mapped so an unsigned compare orders the floats (DS4's ord_key, by
// memcpy so no intrinsic is needed), and its inverse for the margin
__device__ __forceinline__ std::uint32_t ord_key(float f) {
    std::uint32_t b;
    std::memcpy(&b, &f, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float un_ord_key(std::uint32_t u) {
    std::uint32_t b = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    if (hi < lo) return lo;
    return v < lo ? lo : (v > hi ? hi : v);
}

// ---- the pick: one block a row, kTopkBlock threads.  The k-th largest value comes out of four 8-bit radix
// passes over the row's ordered keys; the picks are then the positions above it and the first of its ties, in
// position order, each thread's chunk placed by a shared scan of the counts before it.
// vals[0, n) -> row's topk positions; margin: one value.
__device__ __forceinline__ void topk_row(const float* vals, int n, int topk, int* row, float* margin) {
    __shared__ unsigned hist[256];
    __shared__ int cnt_gt[kTopkBlock], cnt_eq[kTopkBlock], base_eq[kTopkBlock], base_sel[kTopkBlock];
    if (n <= topk) {   // the dense path: every position is a pick, in order, and there is no cut to margin
        for (int i = threadIdx.x; i < n; i += blockDim.x) row[i] = i;
        if (threadIdx.x == 0) *margin = HUGE_VALF;
        return;
    }
    const int k = topk;
    const int lo = (int) ((long long) n * threadIdx.x / blockDim.x);
    const int hi = (int) ((long long) n * (threadIdx.x + 1) / blockDim.x);

    // the radix state lives in shared memory: thread 0 picks each pass's digit and every thread must see it
    // (as thread-local values only thread 0 had them - the other threads filtered with prefix 0 / mask 0 and cut
    // at 0, G1's wrong picks on the card)
    __shared__ std::uint32_t s_prefix, s_mask;
    __shared__ int s_remaining;
    if (threadIdx.x == 0) s_prefix = 0, s_mask = 0, s_remaining = k;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        const std::uint32_t prefix = s_prefix, mask = s_mask;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int i = lo; i < hi; ++i) {
            const std::uint32_t u = ord_key(vals[i]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= s_remaining) {
                    s_prefix |= (std::uint32_t) d << shift;
                    s_mask |= 0xffu << shift;
                    s_remaining -= cum;
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }
    const std::uint32_t thr = s_prefix;
    const int remaining = s_remaining;

    int gt = 0, eq = 0, nb = 0;
    std::uint32_t below = 0;
    for (int i = lo; i < hi; ++i) {
        const std::uint32_t u = ord_key(vals[i]);
        gt += u > thr ? 1 : 0;
        eq += u == thr ? 1 : 0;
        if (u < thr) {
            below = below > u ? below : u;
            ++nb;
        }
    }
    cnt_gt[threadIdx.x] = gt;
    cnt_eq[threadIdx.x] = eq;
    // the largest value below the cut, or 0 where this thread has none - no ordinary float's ordered key is 0,
    // so 0 marks "none"
    __shared__ std::uint32_t below_s[kTopkBlock];
    below_s[threadIdx.x] = nb ? below : 0u;
    __syncthreads();
    // one scan: where each thread's picks start (the ones above the threshold and as many of its ties as the
    // block's remaining budget leaves it), so the row comes out in position order - the same every run
    if (threadIdx.x == 0) {
        int a = 0, b = 0, s = 0;
        for (int i = 0; i < (int) blockDim.x; ++i) {
            base_eq[i] = b;
            base_sel[i] = s;
            const int take = clamp_i(cnt_eq[i], 0, remaining - b);
            a += cnt_gt[i];
            b += cnt_eq[i];
            s += cnt_gt[i] + take;
        }
        // the margin is the k-th minus the (k+1)-th largest, the CPU core's own definition: when the ties at
        // the cut reach past the k-th position (a + b > k) the (k+1)-th largest IS the cut, so the margin is
        // 0; else it is the cut minus the largest value strictly below it.  below_s is visible here (the sync
        // above); 0 marks "no value below", and the fallback to the cut itself is what the all-tied row gives
        std::uint32_t mx = 0;
        for (int i = 0; i < (int) blockDim.x; ++i) mx = below_s[i] > mx ? below_s[i] : mx;
        *margin = a + b > k ? 0.0f : un_ord_key(thr) - un_ord_key(mx ? mx : thr);
    }
    __syncthreads();
    const int budget = clamp_i(eq, 0, remaining - base_eq[threadIdx.x]);
    int slot = base_sel[threadIdx.x], taken = 0;
    for (int i = lo; i < hi; ++i) {
        const std::uint32_t u = ord_key(vals[i]);
        if (u > thr) {
            row[slot++] = i;
        } else if (u == thr && taken < budget) {
            row[slot++] = i;
            ++taken;
        }
    }
}

}  // namespace
}  // namespace nemochonk::dsa
