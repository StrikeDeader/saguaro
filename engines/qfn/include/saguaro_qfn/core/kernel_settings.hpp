#pragma once
// kernel_settings.hpp - the kernel-side switches 1.3.11's env reads became (settings-1311-env-to-toml;
// the 1.4 env ban, CFG-2): config/settings.toml is their schema (the converted section), the engine's
// settings reader (saguaro_qfn/core/settings_file.hpp) parses them into Settings::switches, and generate.cpp
// publishes the loaded settings' switches into the store below once at startup (right after
// --settings-file loads, or the schema's defaults when the config carries none); the P40 kernels' and
// the spec-pipe's readers consult the store instead of getenv.  Every field's default is the schema's
// default = the env-unset behaviour, so a config without the keys runs as 1.3.11 ran with the env unset.
//
// Header-only and JSON-free on purpose: the kernel headers that consult the store are included inside
// namespaces (attn_p40.cuh, scores_p40.cuh, topk_p40.cuh, expert_p40.cuh) and the HIP builds need no
// cross-tree JSON path, so those headers take the store through their including .cu's global-scope
// include of THIS header and a fully qualified ::strata::core::kernel_switches() - settings_file.hpp
// (which pulls the top tree's JSON reader) stays out of the kernel headers.

#include <cstdint>
#include <string>

namespace strata::core {

/// The kernel switches, one field per converted config/settings.toml entry (the file's order).
struct KernelSwitches {
    // the spec-pipe family (issue #17's window-ahead pipe; DRAFT-1).  generate.cpp's batch pump reads
    // these from the loaded settings directly (o.settings.switches) - they are here so one parse fills
    // them and the schema's ranges are the engine's clamps' bounds.
    bool spec_pipe = false;          ///< SAGUARO_SPEC_PIPE: the window ahead on (any non-zero env value was on)
    int64_t spec_pipe_rows = 4;      ///< SAGUARO_SPEC_PIPE_ROWS: the window ahead's rows (generate.cpp clamps to 2..kVerifyMaxT)
    int64_t spec_pipe_chain = 7;     ///< SAGUARO_SPEC_PIPE_CHAIN: the drafts the drafter chains when the key is on (clamps to 1..kVerifyMaxT-1)
    double spec_pipe_gate = 0.69;    ///< SAGUARO_SPEC_PIPE_GATE: the draft probability the window ahead takes
    int64_t spec_pipe_copy_rows = 8; ///< SAGUARO_SPEC_PIPE_COPY_ROWS: the rows copied text takes (clamps to 2..kVerifyMaxT)
    int64_t spec_pipe_copy = 6;      ///< SAGUARO_SPEC_PIPE_COPY: the shortest match whose text is guessed from (0: never)
    double spec_pipe_adapt = 0.0;    ///< SAGUARO_SPEC_PIPE_ADAPT: 0 off; below the running draft-acceptance mean, the short mode
    int64_t spec_pipe_rows_lo = 2;   ///< SAGUARO_SPEC_PIPE_ROWS_LO: the short mode's rows (clamps to 2..kVerifyMaxT)
    double spec_pipe_gate_lo = 0.2;  ///< SAGUARO_SPEC_PIPE_GATE_LO: the short mode's gate

    // the P40 kernels' switches (PLAT-1: sm_61 is a first-class card; the readers are the P40 kernel
    // headers and native_dense.cpp's load).  The three-valued pair keeps the env's three answers:
    // unset = auto (the default behaviour - packed where the shape and the cache fit), "on" = forced,
    // "off" = the GGUF-layout read.
    std::string hc_p40 = "auto";          ///< SAGUARO_HC_P40: auto | on | off - the hyper-connection projections' Pascal read's order
    std::string qkv_packed = "auto";      ///< SAGUARO_QKV_PACKED: auto | on | off - the merged qkv/gate views' packed planes
    bool p40_shgate = true;               ///< SAGUARO_P40_SHGATE: the shared expert's gate row with the P40 router entry
    bool attn_p40 = true;                 ///< SAGUARO_ATTN_P40: the P40 decode attention on a Pascal card
    bool p40_expert = true;               ///< SAGUARO_P40_EXPERT: the grouped expert kernel's fewer-waits register kernels - on by default again (D-063, issue #34: off cost a P40 14-22 % of decode; the kernels' own sm_61 and shape guards keep the switch inert on every other card): they carry the pre-1.4 grouped kernel's values (the reporter's summation order, NOT row_dot's tree); false, sm61_grp_kernel takes the Q5_K / Q6_K gate/up and Q6_K down calls with row_dot's bits
    int64_t router_p40 = 16;              ///< SAGUARO_ROUTER_P40: warps a block (0: off, 8: eight warps, 16: sixteen, the default)
    bool router_p40_dry = true;           ///< SAGUARO_ROUTER_P40_DRY: the router's dry run
    bool scores_p40 = true;               ///< SAGUARO_SCORES_P40: the P40 scores kernel on a Pascal card
    bool topk_p40 = true;                 ///< SAGUARO_TOPK_P40: the P40 top-k kernel on a Pascal card

    // the 1.3.12/1.3.13 reads, converted (env-reads-1313-settings; the six reads rel13x-fwd forwarded from
    // the released engines).  Unlike the family above, these keep their old env names working: the engine's
    // reader (saguaro_qfn/core/settings_file.hpp, legacy_env_settings) takes SAGUARO_<KEY> at load for the keys
    // the config's "settings" block does not name, with the 1.3's parse and one notice line - the block's
    // value wins when it names the key.
    int64_t dirty_cap_mb = 512;           ///< SAGUARO_DIRTY_CAP_MB: the session folder's writer's dirty cap, in MiB (0: pacing off)
    int64_t qsa_beside = 2;               ///< SAGUARO_QSA_BESIDE: blocks per SM the beside query projection launches (0: the usual number)
    bool gdn_p40 = true;                  ///< SAGUARO_GDN_P40: the Pascal GDN step kernel (on where the card is Pascal; 0 answered off)
    std::string prefill_mmq_skip;         ///< SAGUARO_PREFILL_MMQ_SKIP: the HIP prompt MMQ's tensor classes that stay on the FP16 route
    bool sm61_dense_mmq = false;          ///< SAGUARO_SM61_DENSE_MMQ: the sm_61 Q8_0 dense projections through the int8 MMQ (not token-identical)
    std::string sm61_pattn_scores = "exact"; ///< exact | dp2a | dp4a - the prompt attention's scores on sm_61: float, a 16-bit or an 8-bit integer query (qsa_pattn.cu; not token-identical; never had an env name)
    std::string sm61_dense_mmq_skip;      ///< SAGUARO_SM61_DENSE_MMQ_SKIP: the sm_61 int8 MMQ's tensor classes that stay on the FP16 route
};

/// The store: generate.cpp publishes the loaded settings' switches once at startup; every kernel reader
/// takes it.  Before any publish - a standalone binary, a parity test, --plan - it holds the defaults,
/// the schema's defaults = the env-unset behaviour.
inline KernelSwitches& kernel_switches() {
    static KernelSwitches s;
    return s;
}

inline void publish_kernel_switches(const KernelSwitches& s) {
    kernel_switches() = s;
}

}  // namespace strata::core
