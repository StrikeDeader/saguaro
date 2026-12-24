// src/core/arch_defaults.cpp - see include/saguaro_qfn/core/arch_defaults.hpp.
#include "saguaro_qfn/core/arch_defaults.hpp"

#include "saguaro_qfn/kernels/gfx_arch.hpp"
#include "saguaro/config/arch_rows_generated.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch) {
    std::vector<std::pair<std::string, std::string>> t;
    // The row, from the compiled table (include/saguaro/config/arch_rows_generated.hpp, generated from
    // runtime/tuning/qfn.toml - PLAN-p6-arch-rows, P6 item 6: this file's hand-written table became
    // rows, value for value; tools/tuning/arch_rows_equiv.py proves it): the exact gcnArchName, the
    // feature suffix out (gfx_arch.hpp's gfx_arch_is; "gfx12010" is not a match), today's matching -
    // the class tree that replaces it is P6 item 2.  The rows' evidence (#1478, notes-142-amd.md, 9165,
    // Aurora s23..s26) and what stays out of them (the 12-13 mortar crash's four batch-stack rows, the
    // bit-changing switches) are the TOML's comments and arch_defaults.hpp's.
    const saguaro::config::ArchDefaultRow* row = nullptr;
    for (const auto& r : saguaro::config::kQfnArchRows) {
        if (strata::kernels::gfx_arch_is(gcn_arch, r.target)) { row = &r; break; }
    }
    if (row == nullptr) return t;
    // The row's off switch, read by its literal name: tools/gen_env_switch_table.py's scan sees a
    // literal getenv only, and the name must reach serve/env_switches.py (serve/test_legacy_env_warn.py
    // pins that file; src/ds4/ds4_arch_defaults.cpp's rows carry the same note).  The row names it
    // (off_switch); the literals below are the scan's half of that contract.
    if (strata::kernels::gfx_arch_is_gfx12(gcn_arch)) {
        const char* off12 = std::getenv("SAGUARO_GFX12_DEFAULTS");
        if (off12 != nullptr && off12[0] == '0') return t;
    } else {
        const char* off = std::getenv("SAGUARO_GFX1151_DEFAULTS");
        if (off != nullptr && off[0] == '0') return t;
    }
    for (std::size_t i = 0; i < row->count; ++i)
        t.emplace_back(row->values[i].key, row->values[i].value);
    return t;
}

bool igpu_prompt_defaults_arch(const char* gcn_arch) {
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx1103") || strata::kernels::gfx_arch_is(gcn_arch, "gfx1150") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1151");
}

bool igpu_prompt_set_enabled(const char* gcn_arch, bool windows) {
    const char* off = std::getenv("SAGUARO_IGPU_DEFAULTS");
    if (off != nullptr && off[0] == '0') return false;
    const char* e = std::getenv("SAGUARO_IGPU_PROMPT_SET");
    if (e != nullptr && e[0] == '1') return true;
    if (e != nullptr && e[0] == '0') return false;
    return kIgpuPromptSetDefaultOn && !windows && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

bool igpu_uma_arena_default(const char* gcn_arch, bool integrated, bool windows, bool on) {
    if (!integrated) return false;
    const char* reg = std::getenv("SAGUARO_UMA_REGISTER");
    if (reg != nullptr && reg[0] == '1') return false;
    // 0.2.1.2: a Strix Halo (gfx1151) on Windows.  Registering the 47 GiB arena with the driver took ALL the free VRAM (91 GiB before,
    // 0 after; BIOS carve-out 64 GB + 32 GB shared): the expert cache got 0 slots and the engine exited ("the embedding buffer
    // failed"), 3 of 3 starts (notes-022-strix.md).  Unregistered, the arena is held by the working-set lock and the cache gets
    // 24,576 slots.  Independent of `on` (that is the 780M's opt-in).  SAGUARO_ARENA_PIN_GIB=N / 0 still registers it.
    if (windows) return strata::kernels::gfx_arch_is(gcn_arch, "gfx1151");
    return on && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

std::vector<std::pair<std::string, std::string>> igpu_default_env(const char* gcn_arch, bool integrated) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!integrated || !igpu_prompt_defaults_arch(gcn_arch)) return t;
#if defined(_WIN32)
    const bool win = true;
#else
    const bool win = false;
#endif
    if (!igpu_prompt_set_enabled(gcn_arch, win)) return t;
    // The five keys, from the compiled table (the igpu rows of runtime/tuning/qfn.toml): the row's
    // values, in the row's order.  The gating above (integrated + the arch + the set's switches) is
    // the table's caller, not the row's; the row's evidence (the 780M's 109.5 -> 214.7 tok/s,
    // notes-153-igpu.md / 021-minipc) is the TOML's comment.
    const saguaro::config::ArchDefaultRow* row = nullptr;
    for (const auto& r : saguaro::config::kQfnIgpuRows) {
        if (strata::kernels::gfx_arch_is(gcn_arch, r.target)) { row = &r; break; }
    }
    if (row == nullptr) return t;   // cannot happen: igpu_prompt_defaults_arch names the row targets
    for (std::size_t i = 0; i < row->count; ++i)
        t.emplace_back(row->values[i].key, row->values[i].value);
    return t;
}

static void set_default(const std::pair<std::string, std::string>& kv) {
#if defined(_WIN32)
    _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
    setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch, bool integrated) {
    std::vector<std::string> set;
    for (const auto& kv : arch_default_env(gcn_arch)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        set_default(kv);
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        const bool g12 = strata::kernels::gfx_arch_is_gfx12(gcn_arch);
        std::fprintf(stderr, "saguaro: %s: %zu exact speed switches on by default (%s=0 turns "
                             "them off; a switch you set is kept): ",
                     g12 ? "gfx12 (RDNA4)" : "gfx1151 (Strix Halo)", set.size(),
                     g12 ? "SAGUARO_GFX12_DEFAULTS" : "SAGUARO_GFX1151_DEFAULTS");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    std::vector<std::string> igpu;
    for (const auto& kv : igpu_default_env(gcn_arch, integrated)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        igpu.push_back(kv.first);
    }
    if (!igpu.empty()) {
        std::fprintf(stderr, "saguaro: integrated GPU (%s): the matrix-core prompt set is on (1.6x to 2x faster prompts on a "
                             "Radeon 780M, the answers differ in the last bits): ", gcn_arch);
        for (size_t i = 0; i < igpu.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", igpu[i].c_str() + 7);
        std::fprintf(stderr, ".  Turn one off with NAME=0 (for example SAGUARO_HC_UPMIX=0), all of them with SAGUARO_IGPU_PROMPT_SET=0");
#if defined(_WIN32)
        std::fprintf(stderr, ".  Not yet tested on Windows");
#endif
        std::fprintf(stderr, "\n");
        set.insert(set.end(), igpu.begin(), igpu.end());
    }
    return set;
}

}  // namespace strata::core
