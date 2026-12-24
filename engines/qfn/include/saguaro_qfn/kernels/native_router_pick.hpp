// include/saguaro_qfn/kernels/native_router_pick.hpp - the native router's pick order, shared by the kernel and its
// CPU test: a lane's experts sorted once, the argmax's two integer reductions, and the float-to-integer key map
// they run on.
//
// The shape is Basalt's (jesdga95/basalt c6dc00aa6 + e93ed1a79, MIT License, Copyright (c) 2026 Jesús Gulfo),
// this project's own code: the pre-rewrite pick loop rescanned every lane's experts per pick and cleared the
// winner with a dynamic index; this one sorts each lane's V experts once (value descending, in-lane index
// ascending - the kernel's tie rule, the smallest expert index), reduces the lanes' heads per pick with two
// integer reductions - the largest head key, then the smallest packed (slot, lane) among the lanes holding it,
// which is the smallest expert id - and the winner's lane pops its head.  redux.sync (sm_80+) is not used: the
// fleet's CUDA cards are T4 (sm_75) and P40 (sm_61), and both reductions are xor butterflies there exactly as
// the loop they replace was.
//
// WHY THE KEYS ARE INTEGERS.  A float compares as an integer once its bits are mapped monotonically (mono
// below): a negative's bits reversed, a positive's sign set - the order of every float the router's values can
// hold (the softmax outputs are >= +0, the NaN guard's -FLT_MAX; -0.0 cannot arise: it would need a negative
// expf or reciprocal, and neither exists) maps as it compares.  pack() folds the in-lane index into the low
// bits so one descending sort orders by (value, -index); the reductions then never compare a float, and the
// winner's value comes back exactly through unmono (mono is a bijection on the non-NaN floats).
//
// The bitonic network (sort_desc) is the classic loop form unrolled at compile time for V in {8, 16}: every
// comparator a fixed pair, so the whole sort is predicated exchanges with no data-dependent control flow.
// router_pick_parity.cpp checks it exhaustively at V = 8 (all 40320 orderings) and at random + adversarial
// inputs at V = 16, and the two pick shapes against each other bitwise.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SAGUARO_RP_HD __host__ __device__
#else
#define SAGUARO_RP_HD
#endif

namespace strata::kernels {
namespace router_pick {

/// The float's bits as a uint32 that orders like the float (a bijection on the non-NaN floats).
SAGUARO_RP_HD inline uint32_t mono(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/// mono's inverse: the float the key came from, bit for bit.
SAGUARO_RP_HD inline float unmono(uint32_t m) {
    const uint32_t u = (m & 0x80000000u) ? (m & 0x7FFFFFFFu) : ~m;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// One of a lane's V experts as a sort key: (mono(value) << 32) | (15 - i).  A descending sort of the keys
/// orders by value descending, then i ascending - equal values keep the smaller in-lane index, and the expert
/// id is lane + 32 * i, so within a lane that is the smaller expert id, the kernel's tie rule.
SAGUARO_RP_HD inline uint64_t pack(float value, int i) {
    return ((uint64_t) mono(value) << 32) | (uint32_t) (15 - i);
}

/// A sorted key's in-lane index and its value's key.
SAGUARO_RP_HD inline int pack_i(uint64_t k) { return 15 - (int) (k & 0xFu); }
SAGUARO_RP_HD inline uint32_t pack_key(uint64_t k) { return (uint32_t) (k >> 32); }

/// The bitonic network for V keys, descending.  Compile-time loops (V is a template argument): the comparators
/// are a fixed sequence of predicated exchanges.
template <int V>
SAGUARO_RP_HD inline void sort_desc(uint64_t* sk) {
    static_assert(V == 8 || V == 16, "the router's lanes hold 8 (256 experts) or 16 (512)");
    for (int k = 2; k <= V; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1)
            for (int i = 0; i < V; ++i) {
                const int l = i ^ j;
                if (l > i) {
                    // descending overall: the ascending network's comparators flipped
                    const bool asc = (i & k) != 0;
                    const uint64_t x = sk[i], y = sk[l];
                    if (asc ? (x > y) : (y > x)) {
                        sk[i] = y;
                        sk[l] = x;
                    }
                }
            }
}

}  // namespace router_pick
}  // namespace strata::kernels