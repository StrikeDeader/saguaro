// src/kernels/q8il_one_copy_select_test.cpp - the IL path's one-copy decline rule (#15, native_mmvq.hpp's
// native_mmvq_il_declines_planes): Q8_0 only, and only a key native_q8_0_planes_of() recognizes - a one-copy
// matrix's packed planes alone, no GGUF blocks behind them.  A two-copy GGUF key (SAGUARO_Q8_PACKED, or
// SAGUARO_Q8_ONE_COPY=0) keeps the interleaved kernel; no other IL type is ever registered as planes.
// No GPU: the rule is the pure predicate native_mmvq_il consults.  The card half of the pin is mmvq_il_parity's
// one-copy case (the decline's outputs and its counter, per Q8_0 shape) and q8_one_copy_parity (the planes'
// other readers).
#include "saguaro_qfn/kernels/native_mmvq.hpp"

#include <cstdio>
#include <initializer_list>

int main() {
    using strata::kernels::native_mmvq_il_declines_planes;
    int fails = 0;
    auto check = [&](bool got, bool want, const char* what) {
        if (got != want) {
            std::fprintf(stderr, "FAIL: %s (got %d, want %d)\n", what, (int) got, (int) want);
            ++fails;
        }
    };
    check(native_mmvq_il_declines_planes(8, true), true, "Q8_0, a one-copy key: decline, run native_mmvq");
    check(native_mmvq_il_declines_planes(8, false), false, "Q8_0, a GGUF key (two-copy or unpacked): the kernel keeps its rows");
    for (int t : {23, 12, 13, 14, 11}) {
        check(native_mmvq_il_declines_planes(t, true), false, "another IL type with a planes key (unreachable): not this rule's");
        check(native_mmvq_il_declines_planes(t, false), false, "another IL type, a GGUF key: the kernel keeps its rows");
    }
    if (fails == 0) std::printf("q8il_one_copy_select_test: ok\n");
    return fails == 0 ? 0 : 1;
}
