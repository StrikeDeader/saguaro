// src/core/nv_defaults.cpp - see include/saguaro_qfn/core/nv_defaults.hpp.
#include "saguaro_qfn/core/nv_defaults.hpp"

#include "saguaro_qfn/core/emulate.hpp"
#include "saguaro/config/arch_rows_generated.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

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
    // The row, from the compiled table (include/saguaro/config/arch_rows_generated.hpp, generated from
    // runtime/tuning/qfn.toml - PLAN-p6-arch-rows, P6 item 6: this file's hand-written table became
    // rows, value for value; tools/tuning/arch_rows_equiv.py proves it): the exact compute capability,
    // today's matching - the class tree that replaces it is P6 item 2.  The rows' evidence (148-nv, K1,
    // the P40 measurements) is the TOML's comments; the admission rule is nv_defaults.hpp's.
    char target[16];
    std::snprintf(target, sizeof(target), "sm_%d%d", mj, mn);
    const saguaro::config::ArchDefaultRow* row = nullptr;
    for (const auto& r : saguaro::config::kQfnNvRows) {
        if (std::strcmp(r.target, target) == 0) { row = &r; break; }
    }
    if (row == nullptr) return t;
    // The row's off switch (=0 turns it off), read by name through off() - the shape the table's own
    // switches had (off("SAGUARO_SM86_PERF") and friends): tools/gen_env_switch_table.py's scan sees a
    // literal getenv only, so these four names are not in serve/env_switches.py today and the rows
    // keep them out of it (the row carries the name - runtime/tuning/qfn.toml's off_switch - and the
    // read's shape, not its literal, is what stays).
    if (off(row->off_switch)) return t;
    for (std::size_t i = 0; i < row->count; ++i)
        t.emplace_back(row->values[i].key, row->values[i].value);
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
