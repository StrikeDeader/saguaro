// tests/ds4_win_shared_test.cpp - the verify window's shared-expert stream rule (src/ds4/ds4_win_shared.hpp, the
// engine's DS4_STREAM_SHARED, off by default) on the CPU: the tokens-per-expert grouping of a window's picks (a token
// twice through one expert counts once), the threshold prefix and its slot cap, and the counter's histogram.  No GPU,
// no engine - as tests/ds4_path_policy_test.cpp.
#include "../src/ds4/ds4_win_shared.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace ws = maya::ds4;

#define CHECK(expr) \
    do { \
        if (!(expr)) { \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
            return 1; \
        } \
    } while (0)

using Ex = std::vector<std::pair<int, int>>;   // (-tokens, expert)

int main() {
    // a verify window of 4 tokens, 3 picks each: expert 7 routed by tokens 0,1,3 (three tokens), 9 by tokens 0 and 0
    // twice (one token through two picks), 2 by token 2, 11 by tokens 1,2,3 and 0.
    const std::vector<std::pair<int, int>> picks = {
        {7, 0 * 8 + 0}, {7, 1 * 8 + 2}, {7, 3 * 8 + 1},   // three tokens
        {9, 0 * 8 + 1}, {9, 0 * 8 + 5},                   // one token, twice: counts once
        {2, 2 * 8 + 3},                                   // single use
        {11, 1 * 8 + 0}, {11, 2 * 8 + 0}, {11, 3 * 8 + 0}, {11, 0 * 8 + 7},
    };
    const Ex ex = ws::win_shared_experts(picks);
    CHECK(ex.size() == 4);
    CHECK(ex[0] == std::make_pair(-4, 11) && ex[1] == std::make_pair(-3, 7));   // (most shared first)
    CHECK(ex[2] == std::make_pair(-1, 2) && ex[3] == std::make_pair(-1, 9));    // (ties: by expert id)

    // N = 2: the shared prefix goes to the GPU, single-use ones stay on the CPU lane
    CHECK(ws::win_shared_count(ex, 2, 16) == 2);
    CHECK(ws::win_shared_count(ex, 4, 16) == 1);
    CHECK(ws::win_shared_count(ex, 5, 16) == 0);
    CHECK(ws::win_shared_count(ex, 1, 16) == 4);   // (N = 1 would stream everything: the switch clamps to 2)
    CHECK(ws::win_shared_count(ex, 2, 1) == 1);    // (one slot: the most-shared expert only)
    CHECK(ws::win_shared_count(ex, 2, 0) == 0);
    CHECK(ws::win_shared_count(Ex{}, 2, 16) == 0);

    // the counter: this window at N = 2, then at N = 3 with one slot (11 streamed, 7 met the threshold past it)
    ws::WinSharedHist h;
    h.add(ex, 2, ws::win_shared_count(ex, 2, 16));
    CHECK(h.wins == 1 && h.experts == 4 && h.streamed == 2 && h.capped == 0);
    CHECK(h.hist[1] == 2 && h.hist[3] == 1 && h.hist[4] == 1 && h.hist[2] == 0);
    h.add(ex, 3, ws::win_shared_count(ex, 3, 1));
    CHECK(h.wins == 2 && h.experts == 8 && h.streamed == 3 && h.capped == 1);   // (7 met 3 tokens with no slot left)
    CHECK(h.hist[4] == 2 && h.hist[1] == 4);
    const std::string t = h.text();
    CHECK(t.find("windows=2") != std::string::npos && t.find("experts=8") != std::string::npos &&
          t.find("streamed=3") != std::string::npos && t.find("capped=1") != std::string::npos);
    CHECK(t.find(" 1:4") != std::string::npos && t.find(" 2:0") != std::string::npos &&
          t.find(" 4:2") != std::string::npos && t.find(" 3:") != std::string::npos);

    // an all-single-use window (no drafts, or drafts that all route elsewhere): the rule streams nothing, sees all
    const Ex single = ws::win_shared_experts({{5, 1}, {6, 9}, {4, 17}});
    CHECK(single.size() == 3 && ws::win_shared_count(single, 2, 16) == 0);
    h.add(single, 2, 0);
    CHECK(h.wins == 3 && h.experts == 11 && h.streamed == 3 && h.capped == 1 && h.hist[1] == 7);

    // a full window: kWinSharedMaxTok tokens x kWinSharedPicks picks of one expert -> the last histogram bucket
    std::vector<std::pair<int, int>> many;
    for (int t = 0; t < ws::kWinSharedMaxTok; ++t) many.push_back({3, t * ws::kWinSharedPicks});
    const Ex mx = ws::win_shared_experts(many);
    CHECK(mx.size() == 1 && mx[0].first == -ws::kWinSharedMaxTok);
    ws::WinSharedHist h2;
    h2.add(mx, 2, 1);
    CHECK(h2.hist[ws::kWinSharedMaxTok] == 1 && h2.hist[0] == 0);

    std::puts("ds4 win shared: token grouping (twice-through counts once), threshold prefix, slot cap and histogram passed");
}
