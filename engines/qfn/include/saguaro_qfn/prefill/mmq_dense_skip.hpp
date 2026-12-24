// include/saguaro_qfn/prefill/mmq_dense_skip.hpp - the *_MMQ_SKIP class exclusion (host only, no GPU, no engine).
//
// sm61_dense_mmq_skip (the sm_61 int8 MMQ, gemm.cu's native_mmq_sm61) and prefill_mmq_skip (the HIP
// native_mmq) - settings.toml keys, were SAGUARO_SM61_DENSE_MMQ_SKIP / SAGUARO_PREFILL_MMQ_SKIP (the old
// env names still apply through the settings reader's shim) - name the tensor classes that stay on the FP16
// dequantize + cuBLAS route instead of the prompt's int8 MMQ - the review's KL arms: leaving one sensitive
// class out shows whether it is what moves the answers.  The value
// is a comma-separated list of class names; empty (the default) skips nothing, so every eligible Q8_0 dense
// projection takes the MMQ exactly as before.
//
// A class is the engine's tensor role - the name's component before ".weight" ("blk.5.attn_q.weight" -> "attn_q"):
// attn_q, attn_k, attn_v, attn_output, attn_qkv, attn_gate, ssm_out, ssm_beta, ssm_alpha, ffn_*_shexp, hc_*.  A
// merged GGUF tensor the engine splits into views is named by the merged tensor and covers its views
// (attn_qkv_gate -> attn_qkv + attn_gate, ssm_beta_alpha -> ssm_beta + ssm_alpha, hc_*_down_inject -> *_down +
// *_inject).  Two group words: a role prefix matches every role under it (attn -> attn_q, attn_k, ...; ssm; hc; ffn)
// and shexp matches the three ffn_*_shexp shared-expert projections.  Matching is on the whole role, so "attn_q"
// never catches "attn_qkv".
//
// Host only and header only, so a CPU test (tests/mmq_dense_skip_test.cpp) compiles it with a plain C++ compiler -
// no GPU, no CUDA toolkit, no engine.
#pragma once

#include <cctype>
#include <cstddef>
#include <string>

namespace strata::prefill {

/// The tensor role of a GGUF-style name: the component before ".weight" ("blk.5.attn_q.weight" -> "attn_q").
inline std::string mmq_dense_role(const std::string& name) {
    std::string s = name;
    const std::string suffix = ".weight";
    if (s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0)
        s.erase(s.size() - suffix.size());
    const size_t dot = s.rfind('.');
    return dot == std::string::npos ? s : s.substr(dot + 1);
}

namespace mmq_dense_skip_detail {

inline bool starts_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}
inline bool ends_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}
inline std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

/// One list entry against one role.  A merged GGUF tensor names the views it splits into; a group word matches every
/// role under its prefix (attn, ssm, hc, ffn, ...), and shexp matches every *_shexp.
inline bool entry_matches(const std::string& entry, const std::string& role) {
    if (entry.empty()) return false;
    if (entry == role) return true;
    if (starts_with(role, entry + "_")) return true;   // a group prefix (attn, ssm, hc, ffn, ...)
    // the merged GGUF tensors and the engine views they split into (weights.cpp's add_merged_views rules)
    if (entry == "attn_qkv_gate" && (role == "attn_qkv" || role == "attn_gate")) return true;
    if (entry == "ssm_beta_alpha" && (role == "ssm_beta" || role == "ssm_alpha")) return true;
    if (entry == "hc_attn_down_inject" && (role == "hc_attn_down" || role == "hc_attn_inject")) return true;
    if (entry == "hc_ffn_down_inject" && (role == "hc_ffn_down" || role == "hc_ffn_inject")) return true;
    if (entry == "shexp" && ends_with(role, "_shexp")) return true;   // the shared experts
    return false;
}

}  // namespace mmq_dense_skip_detail

/// True when `tensor_name` (e.g. "blk.5.attn_q.weight") is a tensor the comma-separated `skip_list` keeps off the
/// prompt's int8 MMQ (it stays on the FP16 route).  An empty `skip_list` (the default) skips nothing.
inline bool mmq_dense_skipped(const std::string& skip_list, const std::string& tensor_name) {
    if (skip_list.empty() || tensor_name.empty()) return false;
    const std::string role = mmq_dense_role(tensor_name);
    size_t pos = 0;
    for (;;) {
        const size_t comma = skip_list.find(',', pos);
        const std::string entry =
            mmq_dense_skip_detail::trim(skip_list.substr(pos, comma == std::string::npos ? std::string::npos
                                                                                          : comma - pos));
        if (mmq_dense_skip_detail::entry_matches(entry, role)) return true;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return false;
}

}  // namespace strata::prefill