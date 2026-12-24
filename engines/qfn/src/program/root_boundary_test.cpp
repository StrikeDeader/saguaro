// src/program/root_boundary_test.cpp - Strata #9729: the system-prompt root checkpoint's position, the end
// of the run of leading same-role turns (root_boundary.hpp).  CPU only, no GPU, no tokenizer, no engine:
// the pure function over synthetic prompts.
//
//     g++ -std=c++17 -Iinclude -o root_boundary_test src/program/root_boundary_test.cpp && ./root_boundary_test
//
// The two shapes that matter (Qwen4-35B-A3B's segment encoder serves the split one):
//   folded (serve/chat_golden.json's shape, a template that merges its system messages): ONE leading
//     system turn holding the header + tools + the client's system, so the run's end is that turn's one
//     boundary - the first-boundary scan's answer, unchanged (the root is a no-op for the fold);
//   split  (Qwen4ChatEncoder.encode): the header + tools turn AND the client's system turn are two leading
//     system turns, so the root moves past both, to the boundary that opens the user turn, and the client's
//     system prompt is covered by the root instead of being re-read by every new chat.
#include "saguaro_qfn/program/root_boundary.hpp"

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>

namespace {
constexpr int64_t TURN = 248045;      // <|im_start|>  (the turn token generate.cpp scans for)
constexpr int64_t SYS = 1001;         // role tokens, arbitrary distinct values
constexpr int64_t USER = 1002;
constexpr int64_t ASST = 1003;
constexpr int64_t FILL = 7;           // content filler (never a turn token)
constexpr int CONTENT = 5;            // filler tokens per turn

// A prompt of `roles` turns, each <|im_start|> <role> <CONTENT filler>.  Returns the ids and, per turn, the
// index of its <|im_start|> (turn 0 is token 0).
std::vector<int64_t> prompt(std::initializer_list<int64_t> roles, std::vector<int64_t>* bounds = nullptr) {
    std::vector<int64_t> ids;
    for (int64_t role : roles) {
        if (bounds != nullptr) bounds->push_back((int64_t) ids.size());
        ids.push_back(TURN);
        ids.push_back(role);
        for (int k = 0; k < CONTENT; ++k) ids.push_back(FILL);
    }
    return ids;
}

// The first-boundary scan generate.cpp runs today: the first <|im_start|> at index >= 1, or -1.
int64_t first_boundary(const std::vector<int64_t>& ids, int64_t limit) {
    for (int64_t i = 1; i < limit && i < (int64_t) ids.size(); ++i)
        if (ids[(size_t) i] == TURN) return i;
    return -1;
}

int g_checks = 0;
int g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    using strata::program::leading_run_end;

    // --- the two shapes -------------------------------------------------------------
    {   // folded: one leading system turn (header + tools + client system), then user.
        std::vector<int64_t> b;
        std::vector<int64_t> ids = prompt({SYS, USER}, &b);
        const int64_t user_at = b[1];                       // the user turn's <|im_start|>
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) == user_at,
              "folded: the run's end is the single system turn's boundary");
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) == first_boundary(ids, (int64_t) ids.size()),
              "folded: identical to the first-boundary scan (the root is a no-op for the fold)");
    }
    {   // split: header + tools turn, then the client's system turn, then user.
        std::vector<int64_t> b;
        std::vector<int64_t> ids = prompt({SYS, SYS, USER}, &b);
        const int64_t second_sys_at = b[1];                 // the client system turn's <|im_start|>
        const int64_t user_at = b[2];                       // the user turn's <|im_start|>
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) == user_at,
              "split: the root moves past the client system turn to the user boundary");
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) != second_sys_at,
              "split: the root is NOT the first boundary (the client system would be re-read otherwise)");
    }
    {   // three leading system turns: the run ends at the first different-role turn.
        std::vector<int64_t> b;
        std::vector<int64_t> ids = prompt({SYS, SYS, SYS, ASST}, &b);
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) == b[3],
              "three leading system turns: the root is the boundary after the last one");
    }

    // --- a leading run that is not the system prompt --------------------------------
    {   // no system prompt (thinking off, no client system): one leading user turn, then assistant.
        std::vector<int64_t> b;
        std::vector<int64_t> ids = prompt({USER, ASST}, &b);
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) == b[1],
              "single leading user turn: the root is its boundary (first-boundary scan's answer)");
    }

    // --- invalid / degenerate inputs ------------------------------------------------
    check(leading_run_end(nullptr, 0, TURN, 0) == -1, "empty: -1");
    {   // does not open with a turn
        std::vector<int64_t> ids = prompt({SYS, USER});
        ids.erase(ids.begin());                             // token 0 is no longer <|im_start|>
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) == -1,
              "prompt not opening with a turn: -1");
    }
    {   // n < 2
        std::vector<int64_t> ids = {TURN};
        check(leading_run_end(ids.data(), ids.size(), TURN, 1) == -1, "n < 2: -1");
    }
    {   // invalid turn_token / limit
        std::vector<int64_t> ids = prompt({SYS, USER});
        check(leading_run_end(ids.data(), ids.size(), -1, (int64_t) ids.size()) == -1, "turn_token < 0: -1");
        check(leading_run_end(ids.data(), ids.size(), TURN, 0) == -1, "limit == 0: -1");
        check(leading_run_end(ids.data(), ids.size(), TURN, -5) == -1, "limit < 0: -1");
    }
    {   // the run reaches the limit without a role change: all-system prompt, no other-role turn
        std::vector<int64_t> ids = prompt({SYS, SYS, SYS});
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) == -1,
              "run reaches the limit with no role change: -1");
    }
    {   // a limit that cuts the search before the run's end
        std::vector<int64_t> b;
        std::vector<int64_t> ids = prompt({SYS, SYS, USER}, &b);
        check(leading_run_end(ids.data(), ids.size(), TURN, b[1]) == -1,
              "limit before the run's end: -1 (the search never reaches the role change)");
        check(leading_run_end(ids.data(), ids.size(), TURN, b[2] + 1) == b[2],
              "limit just past the run's end: the run's end is found");
    }

    // --- the role is compared by its first token ------------------------------------
    {   // a two-token role: both system turns share the first token, the user turn does not
        std::vector<int64_t> ids;
        auto add = [&](int64_t r1, int64_t r2) {
            ids.push_back(TURN); ids.push_back(r1); ids.push_back(r2);
            for (int k = 0; k < CONTENT; ++k) ids.push_back(FILL);
        };
        add(SYS, 11); add(SYS, 12); add(USER, 13);          // (SYS twice, different second tokens; then USER)
        const int64_t user_at = (int64_t) (2 * (3 + CONTENT));
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) == user_at,
              "multi-token role: turns sharing the role's first token are one run");
    }

    // --- the threshold is the caller's, not the function's --------------------------
    {   // the function names the position whatever its size; the caller gates it on --prompt-cache-root
        std::vector<int64_t> b;
        std::vector<int64_t> ids = prompt({SYS, SYS, USER}, &b);   // a tiny split prompt
        check(leading_run_end(ids.data(), ids.size(), TURN, (int64_t) ids.size()) == b[2],
              "the function returns the position with no threshold of its own");
    }

    std::printf("root_boundary_test %s (%d checks)\n", g_fail == 0 ? "OK" : "FAILED", g_checks);
    return g_fail == 0 ? 0 : 1;
}