// src/ling/ling_serve_wire.hpp - the serve loop's control lines (STOP / STOP <rid> / PAUSE / PAUSE keep /
// PAUSE <rid> [keep] / WRAP), as one pure classification so the stdin reader in ling_main.cu and the CPU unit test
// (tests/ling_unit_test.cpp) read the same rule.  Pure C++20 (zero CUDA dependency), like ling_restore.hpp.
//
// The words are what serve/server.py sends: solo, stop() writes `STOP` and pause() writes `PAUSE` or `PAUSE keep`
// (its first slice) - GLM's wire (src/program/generate.cpp:1320) is the model.  With several conversations at once
// (`READY ... multi=<n>`) the same server routes per request (serve/server.py:2628, :2744): stop() of a request
// writes `STOP <rid>`, pause() writes `PAUSE <rid>` or `PAUSE <rid> keep`; a bare STOP still means every request
// (its stop() and the quiet-request path).  `rid` names the request - 0 says the line named none, which solo reads
// as "the one in flight" and multi reads as "every one"; the server numbers its requests from 1, so 0 never
// collides.  A PAUSE arms the cut through the STOP flag the prefill stop-flag and the decode tick already watch;
// `keep` marks the request whose prompt's state shall stand set aside for its chat's next turn (for Ling that is
// what the snapshot at every full read's end already is, so the flag changes nothing else here).
#pragma once

#include <cctype>
#include <cstdlib>
#include <string>

namespace ling::wire {

enum class Control { None, Stop, Pause, Wrap };

struct ControlHit {
    Control kind = Control::None;
    bool keep = false;      // only meaningful for Pause (`PAUSE keep`, `PAUSE <rid> keep`)
    long long rid = 0;      // 0: the line named no request (solo's in-flight one, multi's every one); >0: that one
};

namespace detail {
inline bool digits_only(const std::string& s) {
    if (s.empty()) return false;
    for (char ch : s)
        if (!std::isdigit((unsigned char) ch)) return false;
    return true;
}
}  // namespace detail

inline ControlHit classify_control_line(const std::string& l) {
    if (l == "WRAP") return {Control::Wrap, false, 0};
    if (l == "STOP") return {Control::Stop, false, 0};
    if (l.rfind("STOP ", 0) == 0) {
        // `STOP <rid>` ends that request alone; anything else behind STOP stays the old catch-all stop of all
        const std::string rest = l.substr(5);
        if (detail::digits_only(rest)) return {Control::Stop, false, std::strtoll(rest.c_str(), nullptr, 10)};
        return {Control::Stop, false, 0};
    }
    if (l == "PAUSE") return {Control::Pause, false, 0};
    if (l.rfind("PAUSE ", 0) == 0) {
        const std::string rest = l.substr(6);
        if (rest == "keep") return {Control::Pause, true, 0};
        const size_t sp = rest.find(' ');
        const std::string head = sp == std::string::npos ? rest : rest.substr(0, sp);
        const std::string tail = sp == std::string::npos ? std::string() : rest.substr(sp + 1);
        if (detail::digits_only(head)) {
            if (tail.empty()) return {Control::Pause, false, std::strtoll(head.c_str(), nullptr, 10)};
            if (tail == "keep") return {Control::Pause, true, std::strtoll(head.c_str(), nullptr, 10)};
        }
        return {Control::None, false, 0};   // (any other tail: an ordinary line, rejected as before)
    }
    return {Control::None, false, 0};
}

}  // namespace ling::wire
