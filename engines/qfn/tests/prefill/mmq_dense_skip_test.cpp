// SAGUARO_SM61_DENSE_MMQ_SKIP / SAGUARO_PREFILL_MMQ_SKIP: the class exclusion that keeps a tensor's class on the
// prompt's FP16 route instead of the int8 MMQ (the review's KL arms).  The rule is header-only
// (include/saguaro_qfn/prefill/mmq_dense_skip.hpp): a comma-separated list of tensor classes, matched against a tensor's
// role.  CPU only: no device, no model, no CUDA - a plain C++ compiler builds and runs this.
#include "saguaro_qfn/prefill/mmq_dense_skip.hpp"

#include <cstdio>
#include <string>

using strata::prefill::mmq_dense_role;
using strata::prefill::mmq_dense_skipped;

namespace {
int fails = 0;
void expect(bool got, bool want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s (got %s, want %s)\n", what, got ? "true" : "false", want ? "true" : "false");
        ++fails;
    }
}
// the manager's KL arm list (PLAN-pr24-review step 4)
const char* kArmList = "ssm_beta_alpha,attn_k,attn_q,attn_qkv_gate";
}  // namespace

int main() {
    // the role of a GGUF-style name
    expect(mmq_dense_role("blk.5.attn_q.weight") == "attn_q", true, "role attn_q");
    expect(mmq_dense_role("blk.0.attn_qkv_gate.weight") == "attn_qkv_gate", true, "role attn_qkv_gate");
    expect(mmq_dense_role("blk.47.ffn_down_shexp.weight") == "ffn_down_shexp", true, "role ffn_down_shexp");
    expect(mmq_dense_role("no_dot_name") == "no_dot_name", true, "role of a name with no dot");

    // empty list (the default): nothing is skipped, whatever the tensor
    expect(mmq_dense_skipped("", "blk.5.attn_q.weight"), false, "empty list skips nothing (attn_q)");
    expect(mmq_dense_skipped("", "blk.5.ssm_out.weight"), false, "empty list skips nothing (ssm_out)");
    // an empty tensor name is never skipped
    expect(mmq_dense_skipped("attn_q", ""), false, "empty tensor name never skipped");

    // exact role matches
    expect(mmq_dense_skipped("attn_q", "blk.5.attn_q.weight"), true, "attn_q skips attn_q");
    expect(mmq_dense_skipped("attn_k", "blk.5.attn_k.weight"), true, "attn_k skips attn_k");
    expect(mmq_dense_skipped("attn_v", "blk.5.attn_v.weight"), true, "attn_v skips attn_v");
    expect(mmq_dense_skipped("attn_output", "blk.5.attn_output.weight"), true, "attn_output skips attn_output");
    expect(mmq_dense_skipped("ssm_out", "blk.5.ssm_out.weight"), true, "ssm_out skips ssm_out");

    // the whole-role rule: attn_q must NOT catch attn_qkv or attn_qkv_gate
    expect(mmq_dense_skipped("attn_q", "blk.5.attn_qkv.weight"), false, "attn_q does not catch attn_qkv");
    expect(mmq_dense_skipped("attn_q", "blk.5.attn_qkv_gate.weight"), false, "attn_q does not catch attn_qkv_gate");
    expect(mmq_dense_skipped("attn_k", "blk.5.attn_kv.weight"), false, "attn_k does not catch attn_kv");

    // a merged GGUF tensor covers the views the engine splits it into
    expect(mmq_dense_skipped("attn_qkv_gate", "blk.5.attn_qkv.weight"), true, "attn_qkv_gate covers attn_qkv");
    expect(mmq_dense_skipped("attn_qkv_gate", "blk.5.attn_gate.weight"), true, "attn_qkv_gate covers attn_gate");
    expect(mmq_dense_skipped("attn_qkv_gate", "blk.5.attn_q.weight"), false, "attn_qkv_gate does not cover attn_q");
    expect(mmq_dense_skipped("ssm_beta_alpha", "blk.5.ssm_beta.weight"), true, "ssm_beta_alpha covers ssm_beta");
    expect(mmq_dense_skipped("ssm_beta_alpha", "blk.5.ssm_alpha.weight"), true, "ssm_beta_alpha covers ssm_alpha");
    expect(mmq_dense_skipped("ssm_beta_alpha", "blk.5.ssm_out.weight"), false, "ssm_beta_alpha does not cover ssm_out");
    expect(mmq_dense_skipped("hc_attn_down_inject", "blk.5.hc_attn_down.weight"), true, "hc_attn_down_inject covers hc_attn_down");
    expect(mmq_dense_skipped("hc_attn_down_inject", "blk.5.hc_attn_inject.weight"), true, "hc_attn_down_inject covers hc_attn_inject");
    expect(mmq_dense_skipped("hc_ffn_down_inject", "blk.5.hc_ffn_down.weight"), true, "hc_ffn_down_inject covers hc_ffn_down");
    expect(mmq_dense_skipped("hc_ffn_down_inject", "blk.5.hc_ffn_inject.weight"), true, "hc_ffn_down_inject covers hc_ffn_inject");

    // group words: a role prefix, and shexp for the shared experts
    expect(mmq_dense_skipped("attn", "blk.5.attn_v.weight"), true, "attn group catches attn_v");
    expect(mmq_dense_skipped("attn", "blk.5.attn_qkv.weight"), true, "attn group catches attn_qkv");
    expect(mmq_dense_skipped("ssm", "blk.5.ssm_out.weight"), true, "ssm group catches ssm_out");
    expect(mmq_dense_skipped("hc", "blk.5.hc_attn_up.weight"), true, "hc group catches hc_attn_up");
    expect(mmq_dense_skipped("shexp", "blk.5.ffn_gate_shexp.weight"), true, "shexp catches ffn_gate_shexp");
    expect(mmq_dense_skipped("shexp", "blk.5.ffn_up_shexp.weight"), true, "shexp catches ffn_up_shexp");
    expect(mmq_dense_skipped("shexp", "blk.5.ffn_down_shexp.weight"), true, "shexp catches ffn_down_shexp");
    expect(mmq_dense_skipped("shexp", "blk.5.ffn_gate.weight"), false, "shexp does not catch ffn_gate");

    // the manager's exact arm list, with and without spaces after the commas
    expect(mmq_dense_skipped(kArmList, "blk.5.attn_q.weight"), true, "arm list skips attn_q");
    expect(mmq_dense_skipped(kArmList, "blk.5.attn_k.weight"), true, "arm list skips attn_k");
    expect(mmq_dense_skipped(kArmList, "blk.5.attn_qkv.weight"), true, "arm list skips attn_qkv (via attn_qkv_gate)");
    expect(mmq_dense_skipped(kArmList, "blk.5.attn_gate.weight"), true, "arm list skips attn_gate (via attn_qkv_gate)");
    expect(mmq_dense_skipped(kArmList, "blk.5.ssm_beta.weight"), true, "arm list skips ssm_beta (via ssm_beta_alpha)");
    expect(mmq_dense_skipped(kArmList, "blk.5.ssm_alpha.weight"), true, "arm list skips ssm_alpha (via ssm_beta_alpha)");
    // the arm list leaves the rest of the dense projections on the MMQ
    expect(mmq_dense_skipped(kArmList, "blk.5.attn_v.weight"), false, "arm list keeps attn_v on the MMQ");
    expect(mmq_dense_skipped(kArmList, "blk.5.attn_output.weight"), false, "arm list keeps attn_output on the MMQ");
    expect(mmq_dense_skipped(kArmList, "blk.5.ssm_out.weight"), false, "arm list keeps ssm_out on the MMQ");
    expect(mmq_dense_skipped(kArmList, "blk.5.ffn_gate_shexp.weight"), false, "arm list keeps ffn_gate_shexp on the MMQ");
    expect(mmq_dense_skipped("ssm_beta_alpha, attn_k, attn_q, attn_qkv_gate", "blk.5.attn_q.weight"), true,
           "arm list with spaces skips attn_q");
    expect(mmq_dense_skipped("ssm_beta_alpha, attn_k, attn_q, attn_qkv_gate", "blk.5.attn_v.weight"), false,
           "arm list with spaces keeps attn_v");

    // non-tensor names and unknown classes are never skipped by a class list
    expect(mmq_dense_skipped(kArmList, "blk.5.embed_tokens.weight"), false, "embed_tokens never skipped");
    expect(mmq_dense_skipped("nonexistent_class", "blk.5.attn_q.weight"), false, "an unknown class skips nothing");
    // a trailing comma / empty entries do not match everything
    expect(mmq_dense_skipped("attn_q,", "blk.5.attn_q.weight"), true, "trailing comma still matches attn_q");
    expect(mmq_dense_skipped("attn_q,", "blk.5.attn_v.weight"), false, "trailing comma does not match attn_v");
    expect(mmq_dense_skipped(",,", "blk.5.attn_q.weight"), false, "empty entries skip nothing");

    if (fails) {
        std::fprintf(stderr, "mmq_dense_skip_test: %d case(s) failed\n", fails);
        return 1;
    }
    std::printf("mmq_dense_skip_test: all cases passed\n");
    return 0;
}