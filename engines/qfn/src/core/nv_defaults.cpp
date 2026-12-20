// src/core/nv_defaults.cpp - see include/strata/core/nv_defaults.hpp.
#include "strata/core/nv_defaults.hpp"

#include "strata/core/emulate.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::core {

namespace {
bool off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}
}  // namespace

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    std::vector<std::pair<std::string, std::string>> t;
    const int mj = strata::cc_major_of(major), mn = strata::cc_minor_of(minor);
    if (mj == 8 && mn == 6) {
        if (off("SAGUARO_SM86_PERF")) return t;
        t = {
            // 148-nv, RTX 3060 + RTX A4000 (IQ3_XXS, default flags, 8 pairs): the stack +9.6% / +14.6% (8/8 each), identity gate IDENTICAL.
            // Each is in because removing it from the full stack cost speed on a card (drop-one, 4 rounds) and saved none on the other.
            {"SAGUARO_ADAPT_NOWAIT", "1"},        // A4000 -6.3 points when removed (with ADAPT_LAG), 3060 -0.8
            {"SAGUARO_ADAPT_LAG", "2"},
            {"SAGUARO_CPU_IQ_ALL_EXACT1", "1"},   // A4000 -3.3, 3060 -0.6
            {"SAGUARO_SIDE_MIXER", "2"},          // A4000 -1.2, 3060 -2.3
            {"SAGUARO_ATTN_DAILY", "1"},          // -1.2, -1.3
            {"SAGUARO_GR_UP75", "1"},             // -0.9, -1.8
            {"SAGUARO_GU_SWIGLU", "1"},           // -0.8, -1.4
            {"SAGUARO_QSA_ROWS", "1"},            // -0.5, -1.2
            {"SAGUARO_B6_MMVQ_ROWS", "1"},        // A4000 0, 3060 -1.7
        };
    } else if (mj == 7 && mn == 5) {
        // Turing (Tesla T4 / RTX 20): ON by default since K1 - the live 4x T4 box has run this table through its config's
        // env (tools/qfn_fit.py T4_ENV) since 0.1.45, and every member is exact (drop one with NAME=0).  The candidate
        // switches apply to Flash-Next's UD-Q4_K_XL / Q8_0 packs on CUDA (the sm_86 / sm_60 tables' plus the K-quant
        // expert kernels); a card-by-card A/B (the A/B of the "no table measured yet" days) stays open on the manager's
        // T4 with SAGUARO_SM75_STACK=0.
        if (off("SAGUARO_SM75_STACK")) return t;
        t = {
            {"SAGUARO_ADAPT_NOWAIT", "1"},
            {"SAGUARO_ADAPT_LAG", "2"},
            {"SAGUARO_SIDE_MIXER", "2"},
            {"SAGUARO_ATTN_DAILY", "1"},
            {"SAGUARO_QSA_ROWS", "1"},
            {"SAGUARO_KQ_SPLIT", "1"},       // Q4_K / Q5_K / Q8_0 experts decoded once per window, not once per entry
            {"SAGUARO_EXPERT_V2K", "1"},     // UD-Q4_K_XL's Q4_K|Q5_K gate/up + Q5_1|Q8_0 down: 4 rows a warp, activations in LDS
            {"SAGUARO_SM75_Q8ROWS1", "1"},   // dense Q8_0 GEMVs: one row per block at n_out >= 2048 (sm_86's rule)
            {"SAGUARO_MMQ_DIRECT", "1"},     // K3: prompt MMQ reads resident experts in place, no per-chunk gather
                                             // (bitwise; the live T4 configs' env since 11-13, Qwen4's K-quant types
                                             // all in saguaro_kq_tab; a build without SAGUARO_MMQ_TAB ignores it)
        };
    } else if (mj == 6 && mn == 0) {
        if (off("SAGUARO_SM60_PERF")) return t;
        t = {
            // 148-nv, Tesla P100 (IQ3_XXS, default flags, 8 pairs): the stack +17.8% (8/8), identity gate IDENTICAL.
            {"SAGUARO_ADAPT_NOWAIT", "1"},        // -10 points when removed (with ADAPT_LAG)
            {"SAGUARO_ADAPT_LAG", "2"},
            {"SAGUARO_SIDE_MIXER", "2"},          // -1.8
            {"SAGUARO_FUSE_WAIT", "2"},           // -1.6
            {"SAGUARO_B6_MMVQ_ROWS", "1"},        // -1.3
            {"SAGUARO_FUSE_DECODE", "1"},         // -1.3
            {"SAGUARO_GR_UP75", "1"},             // -1.2
            {"SAGUARO_PATTN_SM60", "1"},          // the prompt attention's sm_6x kernels: bit for bit the decode path's
        };
    } else if (mj == 6 && mn == 1) {
        // Pascal GP102 (Tesla P40 / P4, GTX 10): the sm_60 stack above never fires on 6.1.  tools/card_tests/p40_sweep.sh
        // measures the other candidates (the sm_60 stack's seven, QSA_ROWS, ATTN_V3, ARGMAX_ROWS_SM61, SM61_Q8ROWS1,
        // GDN_CHUNK); a switch joins only when it is faster or equal on the card AND its output stays within the rounding
        // spread - the KL against the default's is within the run-to-run noise, not necessarily bit-identical, and Q8_0 is
        // exact.  A member is dropped with NAME=0.
        if (off("SAGUARO_SM61_DEFAULTS")) return t;   // =0 turns the table off, as the other tables' switches do
        t = {
            // issue #4, 2 x P40, Qwen4 Q8_0: reads +4.4 .. +5.8 % (2K - 41K), writing unchanged; bit for bit the
            // decode kernels' attention (qsa_pattn_parity), so the tokens are the same
            {"SAGUARO_PATTN_SM60", "1"},
            // issue #14, 2 x P40, Qwen4 UD-Q6_K - the reporter's numbers: the dense projections' FP16 GEMMs as
            // cublasSgemm on FP32 copies, 8K reads 1295 -> 1328, 32K 1433 -> 1511 tok/s (+4-5 %), identical greedy
            // answers; bitwise the FP16 call at the taken sizes (the reporter's 3218; gemm_f32_parity's Qwen4 shapes
            // pin it on the cuBLAS a build runs).  The manager's card A/B (Paul's P40, UD-Q4_K_XL) was the row's
            // go: card batch 12-13 (card-139) ran it - reads +6.8 % at 8K / +7.3 % at 32K, greedy answers
            // byte-equal - so the row stays (int-138d).
            {"SAGUARO_DENSE_F32", "1"},
            // The staged / decode-once expert family - two of the sm_75 table's expert rows (above) - for Qwen4's
            // 2048 / 512 shape.  Every member is bitwise the per-entry kernel it replaces (the same dot order:
            // iq_multi_parity) and runs on dp4a, native on sm_61 (dp4a.hpp: __dp4a from compute 6.1, the vmad
            // fallback is sm_60-only).  Their gates admit cc 6.1: KQ_SPLIT's launchers key on n_embd == kGeoN
            // (2048 for Qwen4, kernel_geo.hpp:17) and the V2K gate's q36geo is exactly 2048 / 512
            // (iq_kernels.cu:6078); neither has an arch test beyond the env.  Measured on the P40 (issue #16's
            // reporter, 2 x P40 Qwen4 Q8_0, each switch off alone): writing neutral (+0.0 to +1.3 % with the
            // switch off), so both stay (1.3.11); a member drops with NAME=0.
            {"SAGUARO_KQ_SPLIT", "1"},       // Q4_K / Q5_K / Q6_K / Q8_0 experts decoded once per window, not once per entry
            {"SAGUARO_EXPERT_V2K", "1"},     // Q4_K | Q5_K gate/up + Q5_1 | Q8_0 down (Qwen4's 2048 / 512 is q36geo): 4 rows a warp, activations in LDS
            // The sm_75 table's third expert row (SAGUARO_SM75_Q8ROWS1, the dense Q8_0 one-row GEMV rule) left this
            // table in 1.3.11: the same P40 A/B (issue #16's reporter, 2 x P40 Qwen4 Q8_0) has the rule off at
            // +1.1 to +3.3 % writing (reads within ~1 %), so on a P40 it is opt-in again - an explicit
            // SAGUARO_SM75_Q8ROWS1=1 (dev_class reads it on sm_6x) or the Pascal twin SAGUARO_SM61_Q8ROWS1
            // (p40_sweep.sh's arms; its identity gate checks the twin's log line) still turns the rule on.
            // issue #16's grouped dp4a expert kernel (sm61_expert_grp.cuh), on by default on sm_61 (1.3.10):
            // P40 decode +4-5 % (UD-Q4_K_XL), and the GPU parity test PASSes at per-case relative L1 ~1e-7 - the
            // same terms as the per-entry kernels in another summation order (ref/REPORT-sm61-grp-kl-gap.md's
            // CPU reference puts every type's grp-vs-default at ~1e-7).  Not token-identical, so the KL against
            // the old kernel is not the bar for a rounding-order change - the comparison is against the BF16
            // model.  =0 drops it (a switch you set is kept, whatever it is).
            {"SAGUARO_SM61_EXPERT_GRP", "1"},
            // issue #16 (1.3.11): 2 x P40 UD-Q6_K, TSUM on vs off: writing +0.4 to +1.8 %, 4 chats +4.5 %, reads flat; a
            // summation-order change (bench text identical, 6 of 620 answers differ, same score).
            {"SAGUARO_TSUM", "1"},
            // PR #22 (1.3.13): the side mixer's branches in a lone conversation's window too. Paul's P40, UD-Q4_K_XL,
            // default vs =2 interleaved: one chat 68.5 / 69.2 -> 70.5 / 69.9 tok/s, two chats 64.5 / 65.7 -> 69.1 / 66.5,
            // reads equal; the same output (the branches read only the layer's input).
            {"SAGUARO_SIDE_MIXER", "2"},
        };
    }
    return t;
}

std::vector<std::string> apply_nv_defaults(int major, int minor) {
    std::vector<std::string> set;
    for (const auto& kv : nv_default_env(major, minor)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        const int mj = strata::cc_major_of(major), mn = strata::cc_minor_of(minor);
        const bool sm61 = mj == 6 && mn == 1;
        const char* arch = mj == 8 ? "sm_86 (Ampere)" : mj == 7 ? "sm_75 (Turing)"
                       : sm61 ? "sm_61 (Pascal GP102)" : "sm_60 (Pascal)";
        const char* off_name = mj == 8 ? "SAGUARO_SM86_PERF" : mj == 7 ? "SAGUARO_SM75_STACK"
                             : sm61 ? "SAGUARO_SM61_DEFAULTS" : "SAGUARO_SM60_PERF";
        std::fprintf(stderr, "saguaro: %s: %zu exact speed switches on by default (%s=0 turns them off; a switch you set is kept): ",
                     arch, set.size(), off_name);
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    return set;
}

void apply_spec_adapt_default(int major, int minor) {
    const int mj = strata::cc_major_of(major), mn = strata::cc_minor_of(minor);
    // sm_86 only: the P100 (sm_60) gained 4-16% on JSON/code/chat/tool calls but lost 3% on the 4K agent transcript (5/5 pairs), so there it stays opt-in
    // Owner round 9 (2026-10-22): on the z440 A4000s the 5-pair A/B against 0.2.2 was 0.995 (code 0.996, json 1.019, tool 0.973,
    // agent 0.991) and the 3060 was length-confounded, so the earlier +9..17% did not reproduce: opt-in (SAGUARO_SPEC_ADAPT_SM86=1)
    // until a clean A/B shows it.
    const bool sm86 = mj == 8 && mn == 6;
    if (!sm86) return;
    if (const char* v = std::getenv("SAGUARO_SPEC_ADAPT_SM86"); v == nullptr || v[0] != '1') return;
    if (off("SAGUARO_SM86_PERF")) return;
    const std::pair<const char*, const char*> kv[2] = {{"SAGUARO_SPEC_ADAPT_EVERY", "2"}, {"SAGUARO_SPEC_ADAPT_WARM", "200"}};
    for (const auto& p : kv) {
        if (std::getenv(p.first) != nullptr) continue;
#if defined(_WIN32)
        _putenv_s(p.first, p.second);
#else
        setenv(p.first, p.second, 0);
#endif
    }
}

}  // namespace strata::core
