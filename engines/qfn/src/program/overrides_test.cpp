// src/program/overrides_test.cpp - SAGUARO_OVERRIDE's gates (PLAN-p3-conv-owned-kv item 2; ref/SPEC-saguaro.md
// CFG-2, CFG-3).  Pure host logic against the parse: no environment, no engine, no GPU (the conv_chunks_test
// pattern).  The rules, one block each:
//   1. a registered name with an allowed value goes active, with its reason on the start line;
//   2. an unregistered name is refused (CFG-3: registered names only);
//   3. a value the registration does not list is refused, naming the allowed values;
//   4. an expired registration (the engine's version has reached its expiry) is refused; below it, active;
//   5. a production load refuses EVERY entry, registered or not (CFG-3: none in production configs);
//   6. the parse: ',' and ';' separate, whitespace trims, an entry without '=' or without a name is refused,
//      empty items are skipped; a re-registration replaces the name.
#include "overrides.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::program::overrides;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

bool contains(const std::vector<std::string>& v, const std::string& needle) {
    for (const std::string& s : v)
        if (s.find(needle) != std::string::npos) return true;
    return false;
}

Registered reg_binding() {
    Registered r;
    r.name = "binding";
    r.values = {"copy", "remap"};
    r.expiry = "1.5";
    r.why = "the K/V binding arm";
    return r;
}

}  // namespace

int main() {
    // 1. A REGISTERED NAME WITH AN ALLOWED VALUE GOES ACTIVE, WITH ITS REASON ON THE START LINE.
    {
        Overrides o;
        o.add(reg_binding());
        const Parsed p = o.check("binding=copy", "0.1.49.2", false);
        check(p.active.size() == 1 && p.refused.empty(), "binding=copy is active, nothing refused");
        check(p.active[0].name == "binding" && p.active[0].value == "copy", "the entry carries name and value");
        check(p.active[0].why == "the K/V binding arm", "the entry carries the registration's reason");
        const std::vector<std::string> lines = o.start_lines(p);
        check(lines.size() == 1, "one start line");
        check(contains(lines, "override binding=copy") && contains(lines, "the K/V binding arm"),
              "the start line names the override and its reason (CFG-3: printed at start)");
        check(o.value(p, "binding", "?") == "copy", "value() reads the active entry");
        check(o.value(p, "other", "fb") == "fb", "value() falls back for an inactive name");
    }

    // 2. AN UNREGISTERED NAME IS REFUSED (CFG-3: registered names only).
    {
        Overrides o;
        o.add(reg_binding());
        const Parsed p = o.check("kv_elastic=1", "0.1.49.2", false);
        check(p.active.empty() && p.refused.size() == 1, "the unregistered name is refused");
        check(contains(p.refused, "not a registered override"), "the refusal says why");
        check(contains(o.start_lines(p), "kv_elastic=1 refused"), "the refusal is on a start line");
    }

    // 3. A VALUE THE REGISTRATION DOES NOT LIST IS REFUSED, NAMING THE ALLOWED VALUES.
    {
        Overrides o;
        o.add(reg_binding());
        const Parsed p = o.check("binding=remappp", "0.1.49.2", false);
        check(p.active.empty() && p.refused.size() == 1, "the bad value is refused");
        check(contains(p.refused, "copy|remap"), "the refusal names the allowed values");
        // the registered values all pass
        const Parsed ok = o.check("binding=remap", "0.1.49.2", false);
        check(ok.active.size() == 1 && ok.refused.empty(), "binding=remap is active");
    }

    // 4. EXPIRY: the engine's version has reached the registration's expiry -> refused; below it -> active.
    {
        Overrides o;
        o.add(reg_binding());
        check(!expired("0.1.49.2", "1.5"), "0.1.49.2 is below 1.5");
        check(expired("1.5", "1.5"), "the engine AT the expiry release is expired (an expiry until 1.5 dies with 1.5)");
        check(expired("1.5.1", "1.5"), "past the expiry is expired");
        check(!expired("1.4.99", "1.5"), "below the expiry is not");
        check(!expired("0.1", ""), "no expiry never expires");
        const Parsed past = o.check("binding=copy", "1.5.0", false);
        check(past.active.empty() && past.refused.size() == 1, "at the expiry the override is refused");
        check(contains(past.refused, "expired at 1.5"), "the refusal names the expiry");
        const Parsed before = o.check("binding=copy", "1.4.99", false);
        check(before.active.size() == 1, "below the expiry the override is active");
    }

    // 5. A PRODUCTION LOAD REFUSES EVERY ENTRY, REGISTERED OR NOT (CFG-3).
    {
        Overrides o;
        o.add(reg_binding());
        const Parsed p = o.check("binding=copy,kv_elastic=1", "0.1.49.2", true);
        check(p.active.empty(), "production activates nothing");
        check(p.refused.size() == 2, "every entry comes back as a refusal");
        check(contains(p.refused, "production configs carry no overrides"), "the refusal says why");
        check(contains(p.refused, "binding=copy") && contains(p.refused, "kv_elastic=1"),
              "both entries are named in their refusals");
    }

    // 6. THE PARSE: separators, whitespace, malformed entries, re-registration.
    {
        Overrides o;
        o.add(reg_binding());
        const Parsed comma = o.check("binding=copy", "0.1", false);
        check(comma.active.size() == 1, "',' separates (single entry)");
        const Parsed mixed = o.check(" binding=copy , kv_elastic=1 ;bad", "0.1", false);
        check(mixed.active.size() == 1 && mixed.refused.size() == 2,
              "whitespace trims, ';' separates, the entry without '=' is refused");
        check(contains(mixed.refused, "not name=value"), "the malformed entry says why");
        const Parsed noname = o.check("=copy", "0.1", false);
        check(noname.refused.size() == 1 && contains(noname.refused, "no name"), "an empty name is refused");
        const Parsed empty = o.check("  ,, ; ", "0.1", false);
        check(empty.active.empty() && empty.refused.empty(), "empty items are skipped, not refused");
        // a re-registration replaces the name's row
        Registered narrow = reg_binding();
        narrow.values = {"copy"};
        o.add(narrow);
        const Parsed p = o.check("binding=remap", "0.1", false);
        check(p.active.empty() && contains(p.refused, "copy"), "the new registration replaced the old one");
    }

    std::printf("overrides_test: %d checks OK\n", checks);
    return 0;
}
