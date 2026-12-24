// src/program/overrides.cpp - SAGUARO_OVERRIDE's parse and gates (see overrides.hpp).  Pure bookkeeping:
// no engine, no device, and the one getenv of the name lives in load_from_env (CFG-2).
#include "overrides.hpp"

#include <cstdlib>

namespace strata::program::overrides {
namespace {

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == ',' || s[i] == ';') {
            out.push_back(trim(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    return out;
}

std::vector<int> version_parts(const std::string& v) {
    std::vector<int> parts;
    size_t start = 0;
    for (size_t i = 0; i <= v.size(); ++i) {
        if (i == v.size() || v[i] == '.') {
            const std::string piece = v.substr(start, i - start);
            int n = 0;
            for (char c : piece)
                if (c >= '0' && c <= '9') n = n * 10 + (c - '0');
            parts.push_back(n);
            start = i + 1;
        }
    }
    return parts;
}

}  // namespace

bool expired(const std::string& version, const std::string& expiry) {
    if (expiry.empty()) return false;
    const std::vector<int> v = version_parts(version), e = version_parts(expiry);
    const size_t n = v.size() > e.size() ? v.size() : e.size();
    for (size_t i = 0; i < n; ++i) {
        const int a = i < v.size() ? v[i] : 0, b = i < e.size() ? e[i] : 0;
        if (a != b) return a >= b;   // the engine has reached (or passed) the expiry
    }
    return true;   // equal: the engine IS the expiry release - "an expiry until 1.5" dies WITH 1.5
}

void Overrides::add(const Registered& r) {
    for (auto& existing : regs_)
        if (existing.name == r.name) { existing = r; return; }
    regs_.push_back(r);
}

const Registered* Overrides::find(const std::string& name) const {
    for (const auto& r : regs_)
        if (r.name == name) return &r;
    return nullptr;
}

Parsed Overrides::check(const std::string& text, const std::string& version, bool production) const {
    Parsed p;
    for (const std::string& item : split(text)) {
        if (item.empty()) continue;
        const size_t eq = item.find('=');
        if (eq == std::string::npos) {
            p.refused.push_back("SAGUARO_OVERRIDE entry \"" + item + "\" refused: not name=value");
            continue;
        }
        const std::string name = trim(item.substr(0, eq)), value = trim(item.substr(eq + 1));
        if (name.empty()) {
            p.refused.push_back("SAGUARO_OVERRIDE entry \"" + item + "\" refused: no name");
            continue;
        }
        // CFG-3: none in production configs - the release gate checks; the engine refuses too, everything.
        if (production) {
            p.refused.push_back("SAGUARO_OVERRIDE " + name + "=" + value +
                                " refused: production configs carry no overrides (the --settings-file load is"
                                " the production one; run standalone for the test context)");
            continue;
        }
        const Registered* r = find(name);
        if (r == nullptr) {
            p.refused.push_back("SAGUARO_OVERRIDE " + name + "=" + value +
                                " refused: not a registered override (CFG-3: registered names only)");
            continue;
        }
        if (!r->values.empty()) {
            bool known = false;
            for (const std::string& allowed : r->values)
                if (allowed == value) { known = true; break; }
            if (!known) {
                std::string allowed;
                for (const std::string& a : r->values) {
                    if (!allowed.empty()) allowed += "|";
                    allowed += a;
                }
                p.refused.push_back("SAGUARO_OVERRIDE " + name + "=" + value + " refused: " + name +
                                    " takes one of " + allowed);
                continue;
            }
        }
        if (expired(version, r->expiry)) {
            p.refused.push_back("SAGUARO_OVERRIDE " + name + "=" + value + " refused: expired at " + r->expiry +
                                " (the engine is " + version + ")");
            continue;
        }
        p.active.push_back(Entry{name, value, r->why});
    }
    return p;
}

std::vector<std::string> Overrides::start_lines(const Parsed& p) const {
    std::vector<std::string> lines;
    for (const auto& e : p.active)
        lines.push_back("override " + e.name + "=" + e.value + (e.why.empty() ? "" : ": " + e.why));
    for (const std::string& r : p.refused)
        lines.push_back(r);
    return lines;
}

std::string Overrides::value(const Parsed& p, const std::string& name, const std::string& fallback) const {
    for (const auto& e : p.active)
        if (e.name == name) return e.value;
    return fallback;
}

Overrides& registry() {
    static Overrides the;
    return the;
}

Parsed load_from_env(const std::string& version, bool production) {
    const char* text = std::getenv("SAGUARO_OVERRIDE");   // CFG-2: the one sanctioned read of the name
    return registry().check(text != nullptr ? text : "", version, production);
}

}  // namespace strata::program::overrides
