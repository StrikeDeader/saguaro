// src/mm3/mm3_serve_wire.hpp - the serve loop's control lines (STOP / STOP <rid> / PAUSE / PAUSE keep /
// PAUSE <rid> / PAUSE <rid> keep / WRAP), as one pure classification so the stdin reader in mm3_main.cpp and the CPU
// unit test (tests/mm3_serve_wire_test.cpp) read the same rule.  Pure C++20 (zero CUDA dependency), like
// src/ling/ling_serve_wire.hpp and src/ds4/ds4_serve_wire.hpp - this one carries both of their shapes: the WRAP line
// and the solo words as Ling's header has them, and the <rid> forms as the ds4 header has them (serve/server.py tags
// both STOP and PAUSE with the request's id when READY said multi=; this engine says multi= beside --parallel).
//
// The words are what serve/server.py sends: stop() writes `STOP`; pause() writes `PAUSE`, and `PAUSE keep` for a
// request's first slice; with multi it tags them: `STOP <rid>`, `PAUSE <rid>`, `PAUSE <rid> keep`; WRAP is its
// goodbye (a request still thinking closes its thinking block and answers).  A PAUSE arms the cut through the same
// stop flags a STOP arms - the solo `stop` and the per-request list the read's chunk gate and the decode's checks
// already watch - and on this engine a STOP already keeps what it has (a stopped read keeps its conversation live
// at the token it reached and says how far as its DONE's reused (P124j); a stopped answer stands at the token it
// wrote), so the pause's own flag only says that the pause - not a plain cut - ended the request (its note goes to
// stderr), and `keep` (GLM's first-slice form) is the set-the-prompt-aside ask the slot keep (SAGUARO_MM3_SLOT_DIR)
// already is: the displaced conversation is set aside whole, so nothing else changes.
#pragma once

#include <cstdlib>
#include <string>

namespace mm3::wire {

enum class Control { None, Stop, Pause, Wrap };

struct ControlHit {
    Control kind = Control::None;
    bool keep = false;   // only meaningful for Pause (`PAUSE keep`, `PAUSE <rid> keep`)
    bool all = true;     // bare line (or WRAP's line): every request; false: the one `rid`
    long long rid = 0;   // (valid when !all)
};

inline ControlHit classify_control_line(const std::string& l) {
    if (l == "WRAP") return {Control::Wrap, false, true, 0};
    if (l == "STOP") return {Control::Stop, false, true, 0};
    // (a `STOP <rest>` stops the one the reader always read out of it - atoi there, atoll here: the same number for
    //  every tail the server sends and for plain text, where both give 0)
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

}  // namespace mm3::wire
