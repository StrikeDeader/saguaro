// src/ds4/ds4_arch_defaults.cpp - see ds4_arch_defaults.hpp.  The shape is QFN's: the tables and the
// user-wins apply from engines/qfn/src/core/nv_defaults.cpp (nv_default_env / apply_nv_defaults), the
// gcnArchName matching from arch_defaults.cpp and strata/kernels/gfx_arch.hpp's gfx_arch_is.
#include "ds4_arch_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace maya::ds4 {

namespace {
// gfx_arch_is's semantics (engines/qfn/include/strata/kernels/gfx_arch.hpp): `gcn` is
// hipDeviceProp_t::gcnArchName ("gfx1201", or "gfx1201:sramecc-:xnack-" with the feature suffix): true when
// it is exactly `name`, the suffix out ("gfx12010" is not a match).  Pure string matching (no HIP headers),
// usable from host code of any build.
bool gcn_is(const char* gcn, const char* name) {
    if (gcn == nullptr) return false;
    const std::size_t n = std::strlen(name);
    return std::strncmp(gcn, name, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}
// QFN's apply tail, quoted from nv_defaults.cpp:91-115 / arch_defaults.cpp:134-149: the user's setting wins
// whatever it is, setenv(..., 0) elsewhere, one startup line naming what was set and the off switch.
void set_default(const std::pair<std::string, std::string>& kv) {
#if defined(_WIN32)
    _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
    setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
}
}  // namespace

std::vector<std::pair<std::string, std::string>> ds4_default_env(int major, int minor) {
    std::vector<std::pair<std::string, std::string>> t;
    if (major == 6 && minor == 1) {
        // Tesla P40 / P4 (Pascal GP102).  Empty today, and the reason is the audit this table exists for
        // (DESIGN-per-arch-kernels.md's per-arch rules, as ref/REPORT-ds4-qfn-ideas.md's Brief 2 reads it):
        // no tensor-core switch exists on sm_61 - the indexer's int8 TC needs sm_75+ / gfx11+ and the
        // sparse attention's v7 needs 7.x, its mma 8.0+ (a Pascal card takes the FP32 / DP4A kernels, the
        // sm_61 tier note in CMakeLists.txt) - so the only candidates are the launch-fusion family
        // (SAGUARO_DS4_ROUTE_FUSE and neighbours: byte-identical by their load-time check, speed unmeasured
        // per arch, and ROUTE_FUSE refuses a wave64 build).  A member joins when it is measured exact AND
        // faster on a P40 (the manager's combined card load, open question 3 of the study); drop one with
        // NAME=0.  (The off switch is read by its literal name here, arch_defaults.cpp:23-24's shape and not
        // nv_defaults.cpp's off() helper: the scan in tools/gen_env_switch_table.py sees a literal getenv
        // only, and the name must reach serve/env_switches.py or the server's start warning calls a config
        // carrying it an old name the engine ignores.)
        const char* off61 = std::getenv("SAGUARO_DS4_SM61_DEFAULTS");
        if (off61 != nullptr && off61[0] == '0') return t;
    } else if (major == 7 && minor == 5) {
        // Tesla T4 (Turing) - the EP box's card.  Empty today; the candidates and their classes, for the
        // card load to settle: SAGUARO_DS4_INDEX_TC_SM75 (the indexer's int8 TC, docs/DIVERGENCE.md #7:
        // answer-changing in the last bits, KL 0.0151 accepted against the par5 calibrator's 0.0258 - not
        // byte-identical), SAGUARO_DS4_ATTN_V7_T4 (v7's attention in the T4's 64 KB, docs/DIVERGENCE.md #9:
        // v7's tensor-core sums against the packed kernel's FP32 per row - a rounding class), the
        // launch-fusion family (as the sm_61 row: load-check exact, speed unmeasured per arch).  The EP
        // box's tuned set is the manager's card measurement; sm_70 (V100) is no arch we own a box of and
        // stays out of the table.  (The off switch is read by its literal name, as the sm_61 row's note says.)
        const char* off75 = std::getenv("SAGUARO_DS4_SM75_DEFAULTS");
        if (off75 != nullptr && off75[0] == '0') return t;
    }
    return t;
}

std::vector<std::pair<std::string, std::string>> ds4_default_env(const char* gcn_arch) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!gcn_is(gcn_arch, "gfx1200") && !gcn_is(gcn_arch, "gfx1201")) return t;
    // RDNA4 (the RX 9070 / 9070 XT are gfx1201, the 9060 (XT) gfx1200).  Empty today: what differs on
    // gfx12 is SAGUARO_DS4_INDEX_TC_GFX12=1 (the indexer's int8 TC's own _gfx12 WMMA path, opt-in today,
    // src/ds4/ds4_kernels.cu:4813-4817 - the indexer's sums differ from the CUDA cores' in the last bits,
    // the same class as the sm_75 row's candidate, not byte-identical) and the launch-fusion family (as the
    // sm_61 row).  SAGUARO_DS4_ATTN_WMMA and the indexer's TC need no row here: they are already on by
    // default on gfx11 / gfx12 in ds4_kernels.cu.  A member joins when it is measured exact AND faster on a
    // 9070 XT; drop one with NAME=0.  (The off switch is read by its literal name, as the sm_61 row's note says.)
    const char* off12 = std::getenv("SAGUARO_DS4_GFX12_DEFAULTS");
    if (off12 != nullptr && off12[0] == '0') return t;
    return t;
}

std::vector<std::string> apply_ds4_defaults(int major, int minor) {
    std::vector<std::string> set;
    for (const auto& kv : ds4_default_env(major, minor)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        set_default(kv);
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        const char* arch = (major == 6 && minor == 1) ? "sm_61 (Pascal GP102)" : "sm_75 (Turing)";
        const char* off_name = (major == 6 && minor == 1) ? "SAGUARO_DS4_SM61_DEFAULTS" : "SAGUARO_DS4_SM75_DEFAULTS";
        std::fprintf(stderr, "saguaro ds4: %s: %zu exact speed switches on by default (%s=0 turns them off; a switch you set is kept): ",
                     arch, set.size(), off_name);
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    return set;
}

std::vector<std::string> apply_ds4_defaults(const char* gcn_arch) {
    std::vector<std::string> set;
    for (const auto& kv : ds4_default_env(gcn_arch)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        set_default(kv);
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        std::fprintf(stderr, "saguaro ds4: %s: %zu exact speed switches on by default (%s=0 turns them off; a switch you set is kept): ",
                     gcn_arch, set.size(), "SAGUARO_DS4_GFX12_DEFAULTS");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    return set;
}

}  // namespace maya::ds4
