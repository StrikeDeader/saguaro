// src/ds4/ds4_arch_defaults.cpp - see ds4_arch_defaults.hpp.  The shape is QFN's: the tables and the
// user-wins apply from engines/qfn/src/core/nv_defaults.cpp (nv_default_env / apply_nv_defaults), the
// gcnArchName matching from arch_defaults.cpp and saguaro_qfn/kernels/gfx_arch.hpp's gfx_arch_is.
#include "ds4_arch_defaults.hpp"

#include "saguaro/config/arch_rows_generated.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace maya::ds4 {

namespace {
// gfx_arch_is's semantics (engines/qfn/include/saguaro_qfn/kernels/gfx_arch.hpp): `gcn` is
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
    // The row, from the compiled table (include/saguaro/config/arch_rows_generated.hpp, generated from
    // runtime/tuning/ds4.toml - PLAN-p6-arch-rows, P6 item 6: this file's hand-written tables became
    // rows, value for value; tools/tuning/arch_rows_equiv.py proves it): the exact compute capability,
    // raw as the driver reports it (no emulation here, as today).  The tables ship EMPTY (the candidates
    // and their classes - the audit this table exists for - are ds4_arch_defaults.hpp's and the TOML's
    // comments); the row's existence is the point: load has one key to measure into per arch.
    char target[16];
    std::snprintf(target, sizeof(target), "sm_%d%d", major, minor);
    const saguaro::config::ArchDefaultRow* row = nullptr;
    for (const auto& r : saguaro::config::kDs4CudaRows) {
        if (std::strcmp(r.target, target) == 0) { row = &r; break; }
    }
    if (row == nullptr) return t;
    // The off switch, read by its literal name here - arch_defaults.cpp's shape and not nv_defaults.cpp's
    // off() helper: the scan in tools/gen_env_switch_table.py sees a literal getenv only, and the name
    // must reach serve/env_switches.py or the server's start warning calls a config carrying it an old
    // name the engine ignores.  =0 turns the row off; while the row is empty the switch changes nothing
    // either way (what the test pins is that it parses and one arch's never touches another's row).
    if (major == 6 && minor == 1) {
        const char* off61 = std::getenv("SAGUARO_DS4_SM61_DEFAULTS");
        if (off61 != nullptr && off61[0] == '0') return t;
    } else if (major == 7 && minor == 5) {
        const char* off75 = std::getenv("SAGUARO_DS4_SM75_DEFAULTS");
        if (off75 != nullptr && off75[0] == '0') return t;
    }
    for (std::size_t i = 0; i < row->count; ++i)
        t.emplace_back(row->values[i].key, row->values[i].value);
    return t;
}

std::vector<std::pair<std::string, std::string>> ds4_default_env(const char* gcn_arch) {
    std::vector<std::pair<std::string, std::string>> t;
    // The row, from the compiled table (the hip rows of runtime/tuning/ds4.toml): the exact gcnArchName
    // (gcn_is's semantics above), empty today like the CUDA rows.
    const saguaro::config::ArchDefaultRow* row = nullptr;
    for (const auto& r : saguaro::config::kDs4HipRows) {
        if (gcn_is(gcn_arch, r.target)) { row = &r; break; }
    }
    if (row == nullptr) return t;
    const char* off12 = std::getenv("SAGUARO_DS4_GFX12_DEFAULTS");
    if (off12 != nullptr && off12[0] == '0') return t;
    for (std::size_t i = 0; i < row->count; ++i)
        t.emplace_back(row->values[i].key, row->values[i].value);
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
