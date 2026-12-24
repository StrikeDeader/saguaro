// park_stage0_device_test.cpp - #28: a snapshot call site that touches stage 0's session must run
// under an OnDevice selecting that stage's card.  The field crash: park_body's stage-0 save ran
// under the caller's OnDevice - solo_vram_fit's OnDevice(eslot_dev(k)), the card short of VRAM -
// so when CUDA1 was the short card, card 0's K/V was copied with CUDA1 current and failed with
// "invalid argument" (ref/issue-28-p40-repro.md); the later stages' loop already selected each
// stage's own device, stage 0 alone did not.
//
// The device is not mockable here (the snapshot copies call the CUDA runtime directly and
// generate.cpp is one main), so this is a source test, in the @rule style: it reads
// engines/qfn/src/program/generate.cpp and pins that
//   A. every conversation_snapshot_* call site in park_body is under an OnDevice,
//   B. every conversation_snapshot_restore/_prefix call site in the file is under an OnDevice,
//   C. park_body's stage-0 sites (park_ss(f, 0)) are under an OnDevice selecting stage0_dev,
//   D. the main session's (`, ss, g,`) device-touching sites (save/restore/restore_prefix/sources)
//      are under an OnDevice selecting primary_device,
//   E. spill_from/turn_capture's stage-0 sources sites (park_ss(f, 0)) are under an OnDevice
//      selecting dev0 (stage0_dev's card),
//   F. park_body's later-stage sites (park_ss(f, k + 1)) are under an OnDevice selecting st->dev.
// A call site is "under" an OnDevice declaration when the declaration's block encloses it: every
// line from the declaration to the call is at least as deeply braced as the declaration's own line.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#ifndef SAGUARO_GENERATE_CPP
#error "SAGUARO_GENERATE_CPP must name engines/qfn/src/program/generate.cpp"
#endif

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// Comments and string/char literals blanked (spaces), line for line, so the brace count below sees
// only code.  State machine across lines: a block comment or a literal may span lines.
std::vector<std::string> strip(const std::vector<std::string>& lines) {
    std::vector<std::string> out;
    enum St { Normal, LineC, BlockC, Str, Chr } st = Normal;
    for (const std::string& l : lines) {
        std::string r(l.size(), ' ');
        for (size_t i = 0; i < l.size(); ++i) {
            const char c = l[i];
            const char nx = i + 1 < l.size() ? l[i + 1] : '\0';
            switch (st) {
                case Normal:
                    if (c == '/' && nx == '/') st = LineC;
                    else if (c == '/' && nx == '*') { st = BlockC; ++i; }
                    else if (c == '"') st = Str;
                    else if (c == '\'') st = Chr;
                    else r[i] = c;
                    break;
                case LineC:
                    break;
                case BlockC:
                    if (c == '*' && nx == '/') { st = Normal; ++i; }
                    break;
                case Str:
                    if (c == '\\') ++i;
                    else if (c == '"') st = Normal;
                    break;
                case Chr:
                    if (c == '\\') ++i;
                    else if (c == '\'') st = Normal;
                    break;
            }
        }
        if (st == LineC) st = Normal;
        out.push_back(r);
    }
    return out;
}

struct Line {
    std::string code;
    int depth = 0;   // braces open at the line's start
};

std::vector<Line> analyze(const std::vector<std::string>& stripped) {
    std::vector<Line> out(stripped.size());
    int d = 0;
    for (size_t i = 0; i < stripped.size(); ++i) {
        out[i].code = stripped[i];
        out[i].depth = d;
        for (char c : out[i].code) {
            if (c == '{') ++d;
            else if (c == '}') --d;
        }
    }
    return out;
}

// A lambda's body region: from the line holding `needle` (its `{` opens the body) to the line
// where the brace balance is back at 0.  false: no such line.
bool lambda_region(const std::vector<Line>& a, const char* needle, int& start, int& end) {
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].code.find(needle) == std::string::npos) continue;
        int bal = 0;
        for (size_t j = i; j < a.size(); ++j) {
            for (char c : a[j].code) {
                if (c == '{') ++bal;
                else if (c == '}') --bal;
            }
            if (bal == 0 && j > i) { start = (int) i; end = (int) j; return true; }
        }
        return false;
    }
    return false;
}

// One conversation_snapshot_* call: the function name and its arguments, the arguments read across
// lines up to the matching ')'.  The record-keeping calls (reset/take/batched) are not device
// touches and are skipped.
struct Site {
    int line = 0;
    size_t col = 0;
    std::string name;
    std::string args;
};

std::vector<Site> sites(const std::vector<Line>& a, int from, int to) {
    std::vector<Site> out;
    static const char* const skip[] = {"conversation_snapshot_reset_split", "conversation_snapshot_take_split",
                                       "conversation_snapshot_batched_calls"};
    for (int i = from; i <= to && i < (int) a.size(); ++i) {
        const std::string& code = a[i].code;
        size_t p = 0;
        while ((p = code.find("conversation_snapshot_", p)) != std::string::npos) {
            const size_t id_end = code.find_first_of(" \t(", p);
            const std::string id = code.substr(p, id_end - p);
            bool skip_it = false;
            for (const char* s : skip)
                if (id == s) skip_it = true;
            p = id_end;
            if (skip_it) continue;
            Site s;
            s.line = i;
            s.col = p;
            s.name = id;
            // the arguments: from the '(' after the name to its match, across lines (nested
            // parentheses are part of the arguments and are kept)
            int depth = 0;
            bool in = false;
            for (int j = i; j <= to && j < (int) a.size(); ++j) {
                for (size_t k = (j == i ? p : 0); k < a[j].code.size(); ++k) {
                    const char c = a[j].code[k];
                    if (c == '(') {
                        ++depth;
                        if (depth == 1) { in = true; continue; }   // the call's own '(': not an argument
                    }
                    if (c == ')') {
                        --depth;
                        if (depth == 0) { in = false; break; }
                    }
                    if (in && depth >= 1) s.args += c;
                }
                if (!in && depth == 0) break;
            }
            out.push_back(s);
        }
    }
    return out;
}

// The OnDevice declaration lines in [from, to].
std::vector<int> decl_lines(const std::vector<Line>& a, int from, int to) {
    std::vector<int> out;
    for (int i = from; i <= to && i < (int) a.size(); ++i)
        if (a[i].code.find("OnDevice") != std::string::npos) out.push_back(i);
    return out;
}

// True when an OnDevice declaration at line L encloses the call at line C: the brace depth at the
// declaration is never undercut on the way to the call, character by character (a `} else {` or
// `} {` between them closes the declaration's block even though both lines start equally deep),
// and, when `needle` is given, the declaration's line mentions it.
int depth_at(const std::vector<Line>& a, int line, size_t col) {
    int d = a[line].depth;
    for (size_t k = 0; k < col && k < a[line].code.size(); ++k) {
        if (a[line].code[k] == '{') ++d;
        else if (a[line].code[k] == '}') --d;
    }
    return d;
}
bool encloses(const std::vector<Line>& a, int L, size_t lcol, int C, size_t ccol) {
    const int dd = depth_at(a, L, lcol);
    int d = dd;
    for (int i = L; i <= C; ++i) {
        const size_t from = i == L ? lcol : 0;
        const size_t to = i == C ? ccol : a[i].code.size();
        if (i != L) d = a[i].depth;
        for (size_t k = from; k < to && k < a[i].code.size(); ++k) {
            if (a[i].code[k] == '{') ++d;
            else if (a[i].code[k] == '}') { if (--d < dd) return false; }
        }
    }
    return true;
}
bool under(const std::vector<Line>& a, const std::vector<int>& decls, const Site& x, const char* needle) {
    for (int L : decls) {
        if (L > x.line) continue;
        const size_t lcol = a[L].code.find("OnDevice");
        if (L == x.line && lcol > x.col) continue;
        if (!encloses(a, L, lcol, x.line, x.col)) continue;
        if (needle != nullptr && a[L].code.find(needle) == std::string::npos) continue;
        return true;
    }
    return false;
}

bool has(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

} // namespace

int main() {
    std::ifstream in(SAGUARO_GENERATE_CPP);
    if (!in) { std::fprintf(stderr, "FAIL: cannot open " SAGUARO_GENERATE_CPP "\n"); return 1; }
    std::vector<std::string> lines;
    for (std::string l; std::getline(in, l);) lines.push_back(l);
    check(lines.size() > 10000, "generate.cpp read");
    const std::vector<Line> a = analyze(strip(lines));

    int pb0 = 0, pb1 = 0, sp0 = 0, sp1 = 0, tc0 = 0, tc1 = 0;
    check(lambda_region(a, "auto park_body = ", pb0, pb1), "park_body found");
    check(lambda_region(a, "auto spill_from = ", sp0, sp1), "spill_from found");
    check(lambda_region(a, "auto turn_capture = ", tc0, tc1), "turn_capture found");
    check(has(lines[pb0], "auto park_body"), "park_body line");

    // the stage-0 device helper the fixes select through
    bool helper = false;
    for (const std::string& l : lines)
        if (has(l, "auto stage0_dev")) helper = true;
    check(helper, "the stage0_dev helper exists");

    // A: every snapshot call site in park_body is under an OnDevice
    {
        const std::vector<Site> s = sites(a, pb0, pb1);
        const std::vector<int> d = decl_lines(a, pb0, pb1);
        check(s.size() >= 8, "park_body has its snapshot call sites");
        for (const Site& x : s) {
            char label[160];
            std::snprintf(label, sizeof label, "park_body:%d %s is under an OnDevice", x.line + 1, x.name.c_str());
            check(under(a, d, x, nullptr), label);
        }
    }
    // C: park_body's stage-0 sites select stage0_dev
    {
        const std::vector<Site> s = sites(a, pb0, pb1);
        const std::vector<int> d = decl_lines(a, pb0, pb1);
        size_t n = 0;
        for (const Site& x : s) {
            if (!has(x.args, "park_ss(f, 0)") && !has(x.args, "park_ss(session_identity_state, f, 0)")) continue;   // (1.4: R41 moved park_ss to strata::conv)
            ++n;
            char label[160];
            std::snprintf(label, sizeof label, "park_body:%d stage-0 %s selects stage0_dev", x.line + 1,
                          x.name.c_str());
            check(under(a, d, x, "stage0_dev"), label);
        }
        check(n >= 5, "park_body's stage-0 sites are all found");
    }
    // F: park_body's later-stage sites select the stage's own device
    {
        const std::vector<Site> s = sites(a, pb0, pb1);
        const std::vector<int> d = decl_lines(a, pb0, pb1);
        size_t n = 0;
        for (const Site& x : s) {
            if (!has(x.args, "park_ss(f, k + 1)") && !has(x.args, "park_ss(session_identity_state, f, k + 1)")) continue;   // (1.4: R41)
            ++n;
            char label[160];
            std::snprintf(label, sizeof label, "park_body:%d later-stage %s selects st->dev", x.line + 1,
                          x.name.c_str());
            check(under(a, d, x, "st->dev"), label);
        }
        check(n >= 3, "park_body's later-stage sites are all found");
    }
    // B: every restore/_prefix call site in the file is under an OnDevice
    {
        const std::vector<Site> s = sites(a, 0, (int) a.size() - 1);
        const std::vector<int> d = decl_lines(a, 0, (int) a.size() - 1);
        size_t n = 0;
        for (const Site& x : s) {
            if (x.name != "conversation_snapshot_restore" && x.name != "conversation_snapshot_restore_prefix")
                continue;
            ++n;
            char label[160];
            std::snprintf(label, sizeof label, "generate.cpp:%d %s is under an OnDevice", x.line + 1,
                          x.name.c_str());
            check(under(a, d, x, nullptr), label);
        }
        check(n >= 9, "every snapshot restore in the file is found");
    }
    // D: the main session's device-touching sites select primary_device
    {
        const std::vector<Site> s = sites(a, 0, (int) a.size() - 1);
        const std::vector<int> d = decl_lines(a, 0, (int) a.size() - 1);
        size_t n = 0;
        for (const Site& x : s) {
            if (x.name != "conversation_snapshot_save" && x.name != "conversation_snapshot_restore" &&
                x.name != "conversation_snapshot_restore_prefix" && x.name != "conversation_snapshot_sources")
                continue;
            if (!has(x.args, ", ss, g,")) continue;
            ++n;
            char label[160];
            std::snprintf(label, sizeof label, "generate.cpp:%d main-session %s selects primary_device",
                          x.line + 1, x.name.c_str());
            check(under(a, d, x, "primary_device"), label);
        }
        check(n >= 6, "the main session's device-touching sites are all found");
    }
    // E: spill_from/turn_capture's stage-0 sources select dev0 (stage0_dev's card)
    {
        const std::vector<Site> s = sites(a, 0, (int) a.size() - 1);
        const std::vector<int> d = decl_lines(a, 0, (int) a.size() - 1);
        size_t n = 0;
        for (const Site& x : s) {
            if (x.name != "conversation_snapshot_sources") continue;
            if (!has(x.args, "park_ss(f, 0)") && !has(x.args, "park_ss(session_identity_state, f, 0)")) continue;   // (1.4: R41 moved park_ss to strata::conv)
            ++n;
            char label[160];
            std::snprintf(label, sizeof label, "generate.cpp:%d stage-0 sources %s selects dev0", x.line + 1,
                          x.name.c_str());
            check(under(a, d, x, "dev0"), label);
        }
        check(n == 2, "spill_from's and turn_capture's stage-0 sources are both found");
    }
    std::printf("park_stage0_device_test: %d checks OK\n", checks);
    return 0;
}