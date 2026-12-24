// batch_primary_device_test.cpp - batch-primary-device: --batch's slot paths select stage 0's card
// through the one eslot_dev helper, and the helper selects the primary.  With
// SAGUARO_PRIMARY_DEVICE != 0 - one card, no layer split - the main session (the conversation the
// serve's slots back) is carved on the primary, but every slot path used a literal 0 for stage 0:
// the carve (1.3.12 generate.cpp :7223's seat), eslot_dev, persist_slot's sync, the slot copies
// (copy_to_slot's 1.4 successors - copy_to_slot itself went with p3-delete-solo-session) and
// init_slots (:12828's seat) - the park-stage0-device audit's Open line.  The fix: one helper,
// eslot_dev, defined once beside bslot_ss's declaration, returning primary_device for stage 0 and
// stages[k - 1]->dev for the later stages; every slot site asks it.
//
// The device is not mockable here (the slot copies call the CUDA runtime directly and generate.cpp
// is one main), so this is a source test, in the @rule style (the park_stage0_device_test pattern):
// it reads engines/qfn/src/program/generate.cpp and pins that
//   A. the eslot_dev helper exists exactly once and selects the primary for stage 0,
//   B. the bug's shape is gone: no `k == 0 ? 0 : stages[k - 1]->dev`, no OnDevice taking a literal
//      0, and the removed dev_of duplicate stays removed,
//   C. the carve takes its device from the helper,
//   D. the plan's named sites select the helper: init_slots' OnDevice, persist_slot's sync,
//      direct_slot_copy's sync + copies and copy_from_slot's loop (its drafter's tail selecting
//      mtp.device(), the one other legitimate selector in that lambda).
// "Under" an OnDevice declaration means the declaration's block encloses the call: every line from
// the declaration to the call is at least as deeply braced, walked character by character (the
// park_stage0_device_test's fc1ccc5cc shape - a scope closed and reopened on one line fails).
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

bool id_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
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

// A lambda's body region: from the line holding `needle` to the line where the brace balance is
// back at 0 after the body opened (a signature may span lines, so the opening `{` is waited for -
// the balance is 0 between the definition line and it).  false: no such line.
bool lambda_region(const std::vector<Line>& a, const char* needle, int& start, int& end) {
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].code.find(needle) == std::string::npos) continue;
        int bal = 0;
        bool opened = false;
        for (size_t j = i; j < a.size(); ++j) {
            for (char c : a[j].code) {
                if (c == '{') { ++bal; opened = true; }
                else if (c == '}') --bal;
            }
            if (opened && bal == 0) { start = (int) i; end = (int) j; return true; }
        }
        return false;
    }
    return false;
}

// One call site: the name as found and the line/column of the name's first character.
struct Site {
    int line = 0;
    size_t col = 0;
    std::string name;
};

// Every `name(` call site in [from, to]: the name preceded by a non-identifier character (so
// `device_sync` is not found inside a longer identifier) and followed by '('.
std::vector<Site> calls(const std::vector<Line>& a, int from, int to, const std::vector<std::string>& names) {
    std::vector<Site> out;
    for (int i = from; i <= to && i < (int) a.size(); ++i) {
        const std::string& code = a[i].code;
        for (const std::string& name : names) {
            size_t p = 0;
            while ((p = code.find(name, p)) != std::string::npos) {
                const bool before_ok = p == 0 || !id_char(code[p - 1]);
                const size_t after = p + name.size();
                const bool call = after < code.size() && code[after] == '(';
                p = after;
                if (!before_ok || !call) continue;
                Site s;
                s.line = i;
                s.col = p;
                s.name = name;
                out.push_back(s);
            }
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
// True when an OnDevice declaration at line L encloses the call at (x.line, x.col) and, when
// `needle` is given, the declaration's line mentions it.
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

// The argument of an `OnDevice name(` declaration, whitespace stripped: empty when the line holds
// no such declaration.  `OnDevice on_k(eslot_dev(k))` -> "eslot_dev(k)"; a literal-0 declaration
// -> "0".
std::string ondevice_arg(const std::string& code) {
    const size_t p = code.find("OnDevice");
    if (p == std::string::npos) return {};
    size_t i = p + 8;
    while (i < code.size() && (code[i] == ' ' || code[i] == '\t')) ++i;
    const size_t name_start = i;
    while (i < code.size() && id_char(code[i])) ++i;
    if (i == name_start || i >= code.size() || code[i] != '(') return {};
    int depth = 0;
    std::string arg;
    for (; i < code.size(); ++i) {
        if (code[i] == '(') {
            ++depth;
            if (depth == 1) continue;
        }
        if (code[i] == ')') {
            --depth;
            if (depth == 0) break;
        }
        arg += code[i];
    }
    std::string t;
    for (char c : arg)
        if (c != ' ' && c != '\t') t += c;
    return t;
}

} // namespace

int main() {
    std::ifstream in(SAGUARO_GENERATE_CPP);
    if (!in) { std::fprintf(stderr, "FAIL: cannot open " SAGUARO_GENERATE_CPP "\n"); return 1; }
    std::vector<std::string> lines;
    for (std::string l; std::getline(in, l);) lines.push_back(l);
    check(lines.size() > 10000, "generate.cpp read");
    const std::vector<Line> a = analyze(strip(lines));
    const int last = (int) a.size() - 1;

    // A: the one helper, and it selects the primary for stage 0
    {
        int n = 0, shaped = 0;
        for (const Line& l : a) {
            if (!has(l.code, "auto eslot_dev")) continue;
            ++n;
            if (has(l.code, "k == 0 ? primary_device : stages[k - 1]->dev")) ++shaped;
        }
        check(n == 1, "eslot_dev is defined exactly once");
        check(shaped == 1, "eslot_dev selects the primary for stage 0 and the stage's card for the rest");
    }
    // B: the bug's shape is gone, and the removed duplicate stays removed
    {
        size_t n_ternary = 0, n_zero = 0, n_devof = 0;
        for (const Line& l : a) {
            if (has(l.code, "k == 0 ? 0 : stages[k - 1]->dev")) ++n_ternary;
            if (has(l.code, "auto dev_of")) ++n_devof;
            if (ondevice_arg(l.code) == "0") ++n_zero;
        }
        check(n_ternary == 0, "no literal-0 stage device expression remains");
        check(n_zero == 0, "no OnDevice declaration takes a literal 0");
        check(n_devof == 0, "the dev_of duplicate stays removed");
    }
    // C: the carve takes its device from the helper
    {
        size_t n = 0;
        for (const Line& l : a)
            if (has(l.code, "const int dev = eslot_dev(k);")) ++n;
        check(n >= 1, "the slot carve selects eslot_dev");
    }
    // D: the plan's named sites select the helper
    {   // init_slots: the call site, under an OnDevice selecting eslot_dev
        const std::vector<Site> s = calls(a, 0, last, {"vk.init_slots"});
        check(s.size() >= 1, "the init_slots call site is found");
        const std::vector<int> d = decl_lines(a, 0, last);
        for (const Site& x : s) {
            char label[160];
            std::snprintf(label, sizeof label, "generate.cpp:%d init_slots is under an OnDevice selecting eslot_dev",
                          x.line + 1);
            check(under(a, d, x, "eslot_dev"), label);
        }
    }
    {   // persist_slot: its per-card sync is under an OnDevice selecting eslot_dev
        int s0 = 0, s1 = 0;
        check(lambda_region(a, "auto persist_slot = ", s0, s1), "persist_slot found");
        const std::vector<Site> s = calls(a, s0, s1, {"device_sync"});
        check(s.size() >= 1, "persist_slot has its sync call site");
        const std::vector<int> d = decl_lines(a, s0, s1);
        for (const Site& x : s) {
            char label[160];
            std::snprintf(label, sizeof label, "persist_slot:%d its sync is under an OnDevice selecting eslot_dev",
                          x.line + 1);
            check(under(a, d, x, "eslot_dev"), label);
        }
    }
    {   // direct_slot_copy: the sync and the copies are under OnDevices selecting eslot_dev
        int s0 = 0, s1 = 0;
        check(lambda_region(a, "auto direct_slot_copy = ", s0, s1), "direct_slot_copy found");
        const std::vector<Site> s =
            calls(a, s0, s1, {"device_sync", "conversation_checkpoint_copy", "conversation_kv_copy"});
        check(s.size() >= 3, "direct_slot_copy's sync and copy call sites are found");
        const std::vector<int> d = decl_lines(a, s0, s1);
        for (const Site& x : s) {
            char label[160];
            std::snprintf(label, sizeof label, "direct_slot_copy:%d %s is under an OnDevice selecting eslot_dev",
                          x.line + 1, x.name.c_str());
            check(under(a, d, x, "eslot_dev"), label);
        }
    }
    {   // copy_from_slot: the loop's sites select eslot_dev; the drafter's tail selects mtp.device()
        int s0 = 0, s1 = 0;
        check(lambda_region(a, "auto copy_from_slot = ", s0, s1), "copy_from_slot found");
        const std::vector<Site> s = calls(a, s0, s1,
                                          {"device_sync", "conversation_checkpoint_save", "conversation_checkpoint_restore",
                                           "conversation_kv_save", "conversation_kv_restore"});
        check(s.size() >= 10, "copy_from_slot's call sites are found");
        const std::vector<int> d = decl_lines(a, s0, s1);
        size_t n_slot = 0;
        for (const Site& x : s) {
            const bool slot = under(a, d, x, "eslot_dev");
            const bool mtp = under(a, d, x, "mtp.device()");
            char label[200];
            std::snprintf(label, sizeof label,
                          "copy_from_slot:%d %s is under an OnDevice selecting eslot_dev or mtp.device()", x.line + 1,
                          x.name.c_str());
            check(slot || mtp, label);
            if (slot) ++n_slot;
        }
        check(n_slot >= 8, "copy_from_slot's slot-session sites select eslot_dev");
    }
    std::printf("batch_primary_device_test: %d checks OK\n", checks);
    return 0;
}