// models/nemochonk/tests/nc_ep_test.cpp - PLAN-nc-speed-ep part 3: DS4_EP's arithmetic as the family ports
// it (nc_ep.hpp, src/ds4/ds4_ep.hpp's pure functions cited line by line): the share's limit (the bound
// 0.05 .. 0.95, the parse), the pool's greedy pick (the most-routed first, ties stable, every one that
// fits takes its room, one too big does not stop the scan), the owner-side swappable rule - and the
// share-capped pick against DS4's own transcription on a small scenario.  No card, no GPU, no pack: the
// arithmetic is the port's whole body (the wiring's on-card arm is model_place_fake_test's EP share block).
#include "nemochonk/model/nc_ep.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace nemochonk::model;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s", __FILE__, __LINE__, #c); \
            std::fprintf(stderr, " ");                                 \
            std::fprintf(stderr, __VA_ARGS__);                         \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

int main() {
    // ---- the share's limit (ds4_ep.hpp:19-25): a number in 0.05 .. 0.95, nothing else
    CHECK(ep_share_ok("0.05") && ep_share_ok("0.5") && ep_share_ok("0.95") && ep_share_ok("0.25"),
          "the bound's ends and the middle parse");
    CHECK(ep_share("0.5") == 0.5 && ep_share("0.25") == 0.25, "the share reads");
    CHECK(!ep_share_ok("0.04") && !ep_share_ok("0.96") && !ep_share_ok("0") && !ep_share_ok("1"),
          "out of the bound refuses");
    CHECK(!ep_share_ok("") && !ep_share_ok("abc") && !ep_share_ok("0.5x"), "empty / not a number / trailing text refuses");
    CHECK(ep_share_ok("1e-1") && ep_share("1e-1") == 0.1, "the exponent form parses to the bound's own 0.1");

    // ---- the pool's greedy pick (ds4_ep.hpp:66-77), against a transcription of it on a small scenario:
    // six experts of one layer, bytes and shares as written; the cap takes the most-routed first
    {
        std::vector<EpCand> c = {
            {0, 0, 0.5, 100},   // the hottest
            {0, 1, 0.1, 100},
            {0, 2, 0.9, 100},   // hotter than 0
            {0, 3, 0.1, 100},   // ties 1: the candidate order, stable (1 before 3)
            {0, 4, 0.3, 250},   // too big for a 200 cap on its own
            {0, 5, 0.2, 100},
        };
        const std::vector<EpCand> got = ep_select_pool(c, 200);
        // the most-routed first: 2 (0.9), 0 (0.5), 4 (0.3 - 250 > 200 left after 100+100? 200-200=0: no),
        // 5 (0.2 - no room), 1 (0.1 - no room), 3 (0.1 - no room).  2 + 0 fill the 200 cap; 4's 250 does
        // not fit in what is left (0), and neither does anything after.
        CHECK(got.size() == 2, "the cap takes two: %zu", got.size());
        if (got.size() == 2) {
            CHECK(got[0].e == 2 && got[1].e == 0, "the most-routed first: %d then %d", got[0].e, got[1].e);
        }
        // one too big does not stop the scan: a 300 cap takes 2 (0.9), 0 (0.5), then 4 (0.3, 250 > 100
        // left? no - 300-200=100): 4 declines, 5 (0.2, 100) takes the rest
        const std::vector<EpCand> got2 = ep_select_pool(c, 300);
        CHECK(got2.size() == 3, "the 300 cap takes three: %zu", got2.size());
        if (got2.size() == 3)
            CHECK(got2[0].e == 2 && got2[1].e == 0 && got2[2].e == 5, "2, 0, then 5 (4's 250 declined)");
        // the ties hold the candidate order (stable): 1 before 3 at equal share
        std::vector<EpCand> tie = {{0, 1, 0.5, 10}, {0, 3, 0.5, 10}, {0, 7, 0.5, 10}};
        const std::vector<EpCand> gt = ep_select_pool(tie, 20);
        CHECK(gt.size() == 2 && gt[0].e == 1 && gt[1].e == 3, "the ties hold the candidate order");
        // an empty cap takes nothing; a cap past everything takes all, most-routed first
        CHECK(ep_select_pool(c, 0).empty(), "a zero cap takes nothing");
        const std::vector<EpCand> all = ep_select_pool(c, 100000);
        CHECK(all.size() == 6, "a wide cap takes all");
        if (all.size() == 6)
            CHECK(all[0].e == 2 && all[1].e == 0 && all[2].e == 4 && all[3].e == 5 && all[4].e == 1 &&
                      all[5].e == 3,
                  "all six, most-routed first, the ties stable");
        // the input is not mutated past the pick (the copy the pick sorts is the caller's)
        CHECK(c[0].e == 0 && c[5].e == 5, "the caller's vector keeps its order");
    }

    // ---- the owner-side rule (ds4_ep.hpp:79-84): an expert the partner holds has no room on the owner
    CHECK(!ep_swappable(true), "the partner's expert takes no owner room");
    CHECK(ep_swappable(false), "the owner's own expert does");

    std::printf("nemochonk_nc_ep_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}