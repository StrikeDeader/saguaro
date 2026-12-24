// src/program/overrides.hpp - SAGUARO_OVERRIDE: the engine's one sanctioned override channel (CFG-2, CFG-3;
// ref/SPEC-saguaro.md).  PLAN-p3-conv-owned-kv item 2 reads the K/V binding's `binding=copy` test override
// through it (CB1 A/B's remap against copy in ONE load).
//
// CFG-3: overrides are REGISTERED NAMES ONLY, each with an EXPIRY, PRINTED AT START, and NONE run in
// production configs (the release gate checks).  This module is the config module CFG-2 names for
// SAGUARO_OVERRIDE: the only getenv of that name lives in overrides.cpp's load_from_env, and every entry
// is checked against the registry before it may move anything.
//
// The rules, in the order check() applies them:
//   - production (a --settings-file load: the server validates the model config's settings block before it
//     spawns the engine, CFG-1 - so a settings-file load IS the production config, and a standalone run is
//     the test context the override exists for): EVERY entry is refused, registered or not;
//   - an unregistered name: refused, "not a registered override" (CFG-3: registered names only);
//   - a value the registration does not list: refused, naming the allowed values;
//   - an expired registration (the engine's version has reached its expiry): refused, "expired at <v>".
// What survives is active; start_lines() is CFG-3's "printed at start" - one line per active entry and one
// per refusal, each carrying the registration's reason.
//
// Pure host logic: the parse and the gates take the env's TEXT, a version and a flag, so the CPU test drives
// every rule without an environment, an engine or a GPU (the conv_chunks_test pattern).
#pragma once

#include <string>
#include <vector>

namespace strata::program::overrides {

/// One registration (CFG-3: a name, what it may be set to, when it dies, what it is for).
struct Registered {
    std::string name;                  ///< the override's name, exactly as SAGUARO_OVERRIDE spells it
    std::vector<std::string> values;   ///< the allowed values (empty: any value is allowed)
    std::string expiry;                ///< the engine version at which the override expires ("" : never)
    std::string why;                   ///< one line saying what it is for, printed with the override
};

/// One override that passed every gate.
struct Entry {
    std::string name;
    std::string value;
    std::string why;                   ///< the registration's reason, for the start line
};

/// What check() gives: the entries that may move something, and one line per refusal saying why.
struct Parsed {
    std::vector<Entry> active;
    std::vector<std::string> refused;
};

/// The registry + the gates.  One per process (registry()); a test builds its own.
class Overrides {
public:
    /// Register a name (CFG-3: only registered names pass).  A second registration of a name replaces it.
    void add(const Registered& r);

    /// Parse SAGUARO_OVERRIDE's text against the registry: `name=value` entries separated by ',' or ';',
    /// whitespace trimmed.  `version` is the engine's (STRATA_VERSION) - an entry whose registration has
    /// reached it is expired.  `production` refuses everything (CFG-3).  Never throws; every problem comes
    /// back as a refusal line, in the env's order.
    Parsed check(const std::string& text, const std::string& version, bool production) const;

    /// CFG-3's "printed at start": one line per active entry ("name=value: why") and per refusal
    /// ("name=value refused: why"), in the env's order.
    std::vector<std::string> start_lines(const Parsed& p) const;

    /// The active entry's value, or `fallback` when the name is not active.
    std::string value(const Parsed& p, const std::string& name, const std::string& fallback) const;

private:
    const Registered* find(const std::string& name) const;
    std::vector<Registered> regs_;
};

/// The process's one registry: every module that offers an override registers it here at start.
Overrides& registry();

/// The sanctioned read (CFG-2): getenv("SAGUARO_OVERRIDE") - the one getenv of that name in the tree -
/// checked against registry().  `production` refuses everything (CFG-3: none in production configs).
Parsed load_from_env(const std::string& version, bool production);

/// The engine version has reached the registration's expiry (a.b.c.d >= expiry, component-wise; a shorter
/// version pads with 0).  Exposed for the test; check() uses it.
bool expired(const std::string& version, const std::string& expiry);

}  // namespace strata::program::overrides
