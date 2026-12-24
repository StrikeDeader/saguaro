// src/ds4/ds4_serve_wire.hpp - the serve loop's control lines (STOP / STOP <rid> / PAUSE / PAUSE keep /
// PAUSE <rid> / PAUSE <rid> keep), as one pure classification so the stdin reader in ds4_main.cpp and the CPU
// unit test (tests/ds4_serve_wire_test.cpp) read the same rule.  Pure C++20 (zero CUDA dependency), like
// src/ling/ling_serve_wire.hpp.  That one is the solo-only shape (Ling's READY says no multi=, so a PAUSE <rid>
// never arrives there); this one also takes the <rid> forms: serve/server.py tags both STOP and PAUSE with the
// request's id when READY said multi=.
//
// The words are what serve/server.py sends: stop() writes `STOP`; pause() writes `PAUSE`, and `PAUSE keep` for a
// request's first slice; with multi it tags them: `STOP <rid>`, `PAUSE <rid>`, `PAUSE <rid> keep`.  A PAUSE arms
// the cut through the same stop flags a STOP arms - the read's stop checks and the decode's round checks already
// watch those - and on this engine a STOP already keeps the conversation's state (a stopped read keeps its
// conversation live at the deepest state it stores - its keep point, its last mark, the restore point behind the
// run it stopped in - and says it as its DONE's reused; a stopped answer stands at the token it wrote), so the
// pause's own flag only says that the pause - not a plain cut - ended the request (its note goes to stderr), and
// `keep` (GLM's first-slice form) is the set-the-prompt-aside ask the slot keep (SAGUARO_DS4_SLOT_KEEP, on by
// default) already is: the displaced conversation is set aside whole, so nothing else changes.
#pragma once

#include <cstdlib>
#include <string>

namespace maya::ds4::wire {

enum class Control { None, Stop, Pause };

struct ControlHit {
    Control kind = Control::None;
    bool keep = false;   // only meaningful for Pause (`PAUSE keep`, `PAUSE <rid> keep`)
    bool all = true;     // bare line (or QUIT's line): every request; false: the one `rid`
    long long rid = 0;   // (valid when !all)
};

inline ControlHit classify_control_line(const std::string& l) {
    if (l == "STOP") return {Control::Stop, false, true, 0};
    // (a `STOP <rest>` stops the one atoll reads out of it, exactly as the reader always did)
    if (l.rfind("STOP ", 0) == 0) return {Control::Stop, false, false, std::atoll(l.c_str() + 5)};
    if (l == "PAUSE") return {Control::Pause, false, true, 0};
    if (l == "PAUSE keep") return {Control::Pause, true, true, 0};
    if (l.rfind("PAUSE ", 0) == 0) {
        const std::string rest = l.substr(6);
        const size_t sp = rest.find(' ');
        const std::string tok = sp == std::string::npos ? rest : rest.substr(0, sp);
        if (tok.empty() || tok.find_first_not_of("0123456789") != std::string::npos) return {};
        if (sp != std::string::npos && rest.substr(sp + 1) != "keep") return {};   // (PAUSE <rid> what: not ours)
        return {Control::Pause, sp != std::string::npos, false, std::atoll(tok.c_str())};
    }
    return {};   // (an ordinary line: GEN, GENI, QUIT and the rest go to the request queue as they always did)
}

}  // namespace maya::ds4::wire
