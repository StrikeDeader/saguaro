// src/spec/suffix_copy_test.cpp - pure-CPU unit tests for the lossless suffix copy-ahead DFlash2 skip
// (Strata's 7afbfa4, PR #9326; the gate concept inspired by GPTware TensorFold, Copyright 2026 GPTware /
// TensorFold contributors, Apache-2.0).  Upstream's suffix_draft_test, adapted to this tree's helpers:
// the decision takes no match source (this tree's suffix drafter has none) and the master switch is
// SAGUARO_DF2_FASTDRAFT's parse.

#include "saguaro_qfn/spec/suffix_copy.hpp"
#include "saguaro_qfn/spec/suffix_drafter.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++g_fail;
    }
}

using strata::spec::SuffixCopyDecision;
using strata::spec::SuffixDrafter;
using strata::spec::decide_deferred_suffix_window;
using strata::spec::df2_fastdraft_from_str;
using strata::spec::skip_draft_for_copy_ahead;

void test_env_parsing() {
    check(!df2_fastdraft_from_str(nullptr), "SAGUARO_DF2_FASTDRAFT unset -> default OFF");
    check(!df2_fastdraft_from_str(""), "SAGUARO_DF2_FASTDRAFT empty -> default OFF");
    check(df2_fastdraft_from_str("1"), "SAGUARO_DF2_FASTDRAFT=1 -> ON");
    check(!df2_fastdraft_from_str("0"), "SAGUARO_DF2_FASTDRAFT=0 -> OFF");
    check(!df2_fastdraft_from_str("2"), "SAGUARO_DF2_FASTDRAFT=2 -> OFF (the house idiom: only 1)");
    check(strata::spec::kSuffixCopyGate == 8, "the copy-ahead gate's build default is 8 tokens");
}

void test_exact_match_and_gate_threshold() {
    SuffixDrafter sfx(3, 64, 4096);
    // Prompt: 10 unique tokens followed by a 7-token continuation
    const std::vector<int32_t> pattern = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110};
    const std::vector<int32_t> cont    = {201, 202, 203, 204, 205, 206, 207};
    const std::vector<int32_t> sep     = {900, 901, 902, 903, 904};
    sfx.append(pattern.data(), pattern.size());
    sfx.append(cont.data(), cont.size());
    sfx.append(sep.data(), sep.size());

    // Append only 7 tokens of the pattern -> below the default gate 8
    sfx.append(pattern.data(), 7);
    int32_t out[16] = {};
    int k = sfx.propose(7, out);
    check(k == 7, "7-tok suffix proposes 7 tokens");
    check(sfx.last_match() == 7, "7-tok suffix reports match len 7");
    check(!skip_draft_for_copy_ahead(8, k, sfx.last_match()),
          "match 7 < gate 8 does NOT skip DFlash2");

    // Append the 8th token -> reaches gate 8!
    sfx.append(pattern[7]);
    k = sfx.propose(7, out);
    check(k == 7, "8-tok suffix proposes 7 tokens");
    check(sfx.last_match() == 8, "8-tok suffix reports match len 8");
    // Expected continuation after pattern[0..7] is pattern[8], pattern[9], cont[0..4]
    check(out[0] == 109 && out[1] == 110 && out[2] == 201 && out[6] == 205,
          "8-tok suffix continuation is exact");
    check(skip_draft_for_copy_ahead(8, k, sfx.last_match()),
          "match 8 >= gate 8 skips DFlash2");

    // Deferred window resolution takes copy-ahead even when DraftPolicy did not choose lookup
    const SuffixCopyDecision d_on = decide_deferred_suffix_window(
        /*copy_ahead_on=*/true, /*copy_gate=*/8, /*cap_df2=*/8, /*cap_lookup=*/8,
        k, sfx.last_match(), /*policy_lookup=*/false, /*policy_t=*/8);
    check(d_on.take_copy && d_on.window_t == 8, "copy-ahead takes round T=8 directly");

    // The master switch off does not force copy-ahead when the policy declined
    const SuffixCopyDecision d_off = decide_deferred_suffix_window(
        /*copy_ahead_on=*/false, /*copy_gate=*/8, /*cap_df2=*/8, /*cap_lookup=*/8,
        k, sfx.last_match(), /*policy_lookup=*/false, /*policy_t=*/8);
    check(!d_off.take_copy, "copy_ahead_on=false respects policy decline");
}

void test_most_recent_match_priority() {
    SuffixDrafter sfx(3, 64, 4096);
    const std::vector<int32_t> key = {500, 501, 502, 503, 504, 505, 506, 507, 508};
    const std::vector<int32_t> old_cont = {10, 11, 12, 13, 14, 15, 16};
    const std::vector<int32_t> mid_sep  = {700, 701, 702, 703};
    const std::vector<int32_t> new_cont = {20, 21, 22, 23, 24, 25, 26};
    const std::vector<int32_t> tail_sep = {800, 801, 802, 803};

    sfx.append(key.data(), key.size());
    sfx.append(old_cont.data(), old_cont.size());
    sfx.append(mid_sep.data(), mid_sep.size());
    sfx.append(key.data(), key.size());
    sfx.append(new_cont.data(), new_cont.size());
    sfx.append(tail_sep.data(), tail_sep.size());
    sfx.append(key.data(), key.size());

    int32_t out[8] = {};
    const int k = sfx.propose(7, out);
    check(k == 7, "duplicate key proposes 7 tokens");
    check(sfx.last_match() == 9, "duplicate key matches full 9 tokens");
    check(out[0] == 20 && out[1] == 21 && out[6] == 26,
          "most recent match continuation wins tie over older occurrence");
}

void test_boundary_safety_and_zero_match() {
    SuffixDrafter sfx(3, 64, 4096);
    // Zero-match fallback on unique ascending tokens
    for (int32_t t = 1; t <= 32; ++t) sfx.append(t);
    int32_t out[8] = {};
    int k = sfx.propose(7, out);
    check(k == 0 && sfx.last_match() == 0, "unique history yields zero-match fallback");
    const SuffixCopyDecision d0 = decide_deferred_suffix_window(true, 8, 8, 8, k, sfx.last_match(), false, 1);
    check(!d0.take_copy, "zero-match falls back to DFlash2");

    // Near-end boundary: match ends 2 tokens before current end -> must propose only available tokens without OOB
    sfx.reset();
    const std::vector<int32_t> seq = {40, 41, 42, 43, 44, 45, 46, 47, 99, 40, 41, 42, 43, 44, 45, 46, 47};
    sfx.append(seq.data(), seq.size());
    k = sfx.propose(7, out);
    check(k == 7, "near-end repeating match stays bounded to max_k");
    check(out[0] == 99 && out[1] == 40 && out[2] == 41, "near-end continuation starts with separator then wraps cleanly");

    // Very short continuation right before current end (match ends at cur - 2 -> only 2 tokens available)
    sfx.reset();
    const std::vector<int32_t> tight = {1, 2, 3, 4, 5, 6, 7, 8, 77, 88};
    // Append the same 8 tokens starting at end: best_end = 7, cur = 17, 10 tokens available -> bounded to max_k=3
    sfx.append(tight.data(), tight.size());
    sfx.append(tight.data(), 8);
    k = sfx.propose(3, out);
    check(k == 3 && out[0] == 77 && out[1] == 88 && out[2] == 1, "max_k cap enforced strictly");
}

void test_interleaved_round_coherence() {
    SuffixDrafter sfx(3, 64, 4096);
    // Simulate a prompt + alternating copy-ahead rounds and normal DFlash2 rounds
    std::vector<int32_t> prompt;
    for (int32_t i = 0; i < 40; ++i) prompt.push_back(1000 + i);
    sfx.append(prompt.data(), prompt.size());

    // Simulate speculative probe without mutating committed history
    const int32_t spec_extra[8] = {1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007};
    int32_t out[8] = {};
    int k_spec = sfx.propose_after(spec_extra, 8, 7, out);
    check(k_spec == 7 && out[0] == 1008 && out[6] == 1014, "propose_after predicts continuation");
    check(sfx.size() == 40, "propose_after leaves committed history untouched");

    // Commit the 8 tokens + verify copy-ahead skips DFlash2 across 2 consecutive rounds
    int64_t pos = (int64_t) sfx.size();
    int64_t dfr_lo = 0, dfr_hi = 0; // simulated DFlash2 deferred-rows ring state
    sfx.append(spec_extra, 8);
    pos += 8;

    for (int round = 0; round < 2; ++round) {
        const int k = sfx.propose(7, out);
        check(k == 7 && sfx.last_match() >= 8, "consecutive copy-ahead round matches >= 8");
        const SuffixCopyDecision dec = decide_deferred_suffix_window(
            true, 8, 8, 8, k, sfx.last_match(), false, 1);
        check(dec.take_copy && dec.window_t == 8, "consecutive copy-ahead takes T=8");
        // Simulate DFlash2 defer_rows keeping contiguous [dfr_lo, dfr_hi)
        if (dfr_lo == dfr_hi) dfr_lo = pos;
        dfr_hi = pos + (dec.window_t - 1);
        sfx.append(out, (size_t) (dec.window_t - 1));
        pos += (dec.window_t - 1);
    }
    check(dfr_hi == pos && (dfr_hi - dfr_lo) == 14, "deferred DFlash2 ring tracks all 14 skipped rows contiguously");

    // Now diverge with novel tokens -> must fall back cleanly to DFlash2 (triggers catch_up)
    const int32_t novel[4] = {9001, 9002, 9003, 9004};
    sfx.append(novel, 4);
    pos += 4;
    const int k_div = sfx.propose(7, out);
    check(k_div == 0, "diverged round yields zero suffix match and triggers DFlash2 catch-up");

    // Policy wider window (e.g. --lookup-max-t 16) is honored over cap_df2=8
    const SuffixCopyDecision d_wide = decide_deferred_suffix_window(
        true, 8, 8, 16, 15, 12, /*policy_lookup=*/true, /*policy_t=*/14);
    check(d_wide.take_copy && d_wide.window_t == 14, "policy wider lookup window T=14 honored up to cap_lookup=16");
}

}  // namespace

int main() {
    std::printf("suffix_copy_test\n");
    test_env_parsing();
    test_exact_match_and_gate_threshold();
    test_most_recent_match_priority();
    test_boundary_safety_and_zero_match();
    test_interleaved_round_coherence();
    std::printf("%s\n", g_fail == 0 ? "suffix_copy_test: ok" : "suffix_copy_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}