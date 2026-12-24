// src/core/q8_one_copy_rule_test.cpp - the one copy's selection rules (saguaro_qfn/kernels/q8_one_copy_rule.hpp): the model
// gate (Qwen4 by default, Flash-Next not - pk1b: its output changed on a P40 - SAGUARO_Q8_ONE_COPY=1 on any model),
// the gfx12 prompt-MMQ guard (SAGUARO_DENSE_MMQ reads the GGUF layout with no planes reader, HIP-only), and the
// per-matrix decision native_dense.cpp uploads with.  No GPU.
#include "saguaro_qfn/kernels/q8_one_copy_rule.hpp"

#include <cstdio>

int main() {
    using strata::kernels::q8_one_copy_model_ok;
    using strata::kernels::q8_one_copy_prompt_safe;
    using strata::kernels::q8_one_copy_matrix_ok;
    int fails = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", what);
            ++fails;
        }
    };
    // the model gate
    check(q8_one_copy_model_ok(true, nullptr), "Qwen4, unset: one copy");
    check(!q8_one_copy_model_ok(false, nullptr), "Flash-Next, unset: both copies");
    check(!q8_one_copy_model_ok(false, ""), "Flash-Next, empty: both copies");
    check(q8_one_copy_model_ok(false, "1"), "Flash-Next, =1: one copy (asked for)");
    check(q8_one_copy_model_ok(true, "1"), "Qwen4, =1: one copy");
    check(q8_one_copy_model_ok(true, "0"), "Qwen4, =0: the model gate passes; native_q8_0_one_copy() turns it off");
    check(!q8_one_copy_model_ok(false, "0"), "Flash-Next, =0: both copies");

    // the gfx12 prompt-MMQ guard: CUDA never compiles the dense MMQ path, so it is always safe there; on HIP it is
    // safe only while SAGUARO_DENSE_MMQ is not =1
    check(q8_one_copy_prompt_safe(false, nullptr), "CUDA, MMQ unset: safe (path not compiled)");
    check(q8_one_copy_prompt_safe(false, "1"), "CUDA, MMQ =1: safe (path not compiled)");
    check(q8_one_copy_prompt_safe(false, "0"), "CUDA, MMQ =0: safe");
    check(q8_one_copy_prompt_safe(true, nullptr), "HIP, MMQ unset: safe (path off)");
    check(q8_one_copy_prompt_safe(true, ""), "HIP, MMQ empty: safe (path off)");
    check(q8_one_copy_prompt_safe(true, "0"), "HIP, MMQ =0: safe (path off)");
    check(q8_one_copy_prompt_safe(true, "2"), "HIP, MMQ =2: safe (not =1)");
    check(!q8_one_copy_prompt_safe(true, "1"), "HIP, MMQ =1: not safe (reads the GGUF blocks)");

    // the per-matrix decision.  On CUDA (hip false) it is exactly the pre-gfx12 condition: packable && one-copy mode
    // && not a merged parent && the model gate - the dense_mmq value never enters.
    check(q8_one_copy_matrix_ok(true, true, true, true, "1", false, nullptr), "CUDA, Qwen4, =1: one copy");
    check(q8_one_copy_matrix_ok(true, true, true, true, nullptr, false, "1"), "CUDA: dense_mmq is ignored (path not compiled)");
    check(!q8_one_copy_matrix_ok(false, true, true, true, "1", false, nullptr), "not packable: both copies");
    check(!q8_one_copy_matrix_ok(true, false, true, true, "1", false, nullptr), "one-copy mode off: both copies");
    check(!q8_one_copy_matrix_ok(true, true, false, true, "1", false, nullptr), "merged parent: both copies");
    check(!q8_one_copy_matrix_ok(true, true, true, false, nullptr, false, nullptr), "Flash-Next, unset: both copies");
    check(q8_one_copy_matrix_ok(true, true, true, false, "1", false, nullptr), "Flash-Next, =1: one copy (asked for)");
    // On HIP the prompt-MMQ guard joins: =1 keeps the matrix on both copies, unset/=0 lets it take the one copy.
    check(q8_one_copy_matrix_ok(true, true, true, true, "1", true, nullptr), "HIP, Qwen4, =1, MMQ off: one copy");
    check(q8_one_copy_matrix_ok(true, true, true, true, "1", true, "0"), "HIP, Qwen4, =1, MMQ =0: one copy");
    check(!q8_one_copy_matrix_ok(true, true, true, true, "1", true, "1"), "HIP, Qwen4, =1, MMQ =1: both copies (MMQ guard)");
    check(!q8_one_copy_matrix_ok(true, false, true, true, "1", true, "1"), "HIP, one-copy mode off: both copies (guard moot)");
    check(!q8_one_copy_matrix_ok(true, true, true, false, nullptr, true, nullptr), "HIP, Flash-Next, unset: both copies");
    check(q8_one_copy_matrix_ok(true, true, true, false, "1", true, nullptr), "HIP, Flash-Next, =1, MMQ off: one copy (asked for)");
    // hip false and true agree whenever the MMQ path is not switched on (the guard is inert)
    check(q8_one_copy_matrix_ok(true, true, true, true, "1", false, nullptr) ==
              q8_one_copy_matrix_ok(true, true, true, true, "1", true, nullptr), "CUDA == HIP when MMQ is off");

    if (fails == 0) std::printf("q8_one_copy_rule_test: ok\n");
    return fails == 0 ? 0 : 1;
}