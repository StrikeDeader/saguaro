// tests/mm3_kv_host_growth_test.cpp - the streamed host K/V's growth rule (mm3_kv_host_growth.hpp):
// a conversation pays for the positions it reached, not for --max-context (QFN's kv_host_growth rule),
// and a trim boundary is always a registration base (cudaHostUnregister only takes one)
#include <algorithm>
#include <cstdio>
#include <vector>

#include "mm3_kv_host_growth.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using mm3::kvh_grow_pos;
    using mm3::kvh_step_up;
    using mm3::kvh_trim_bound;
    using mm3::kvh_trim_pos;
    const int M = 1048576, S = 32768;

    // step_up: whole steps, at least one, capped at the context
    CHECK(kvh_step_up(1, S, M) == S);
    CHECK(kvh_step_up(S, S, M) == S);
    CHECK(kvh_step_up(S + 1, S, M) == 2 * S);
    CHECK(kvh_step_up(M, S, M) == M);
    CHECK(kvh_step_up(M + 5000, S, M) == M);   // (the context is the cap)
    CHECK(kvh_step_up(-3, S, M) == S);         // (nothing asked: the start step)

    // the first grow of a conversation pins ONE step, whatever it asked for - the start --max-context must not buy
    CHECK(kvh_grow_pos(0, 1, M, S) == S);
    CHECK(kvh_grow_pos(0, S, M, S) == S);
    CHECK(kvh_grow_pos(0, 40000, M, S) == 2 * S);   // (but at least what it needs: two steps)

    // already backed: nothing to do; past it: at least doubled, a whole number of steps
    CHECK(kvh_grow_pos(S, S, M, S) == S);
    CHECK(kvh_grow_pos(S, S - 1, M, S) == S);
    CHECK(kvh_grow_pos(S, S + 1, M, S) == 2 * S);   // (doubled: 2S covers S+1)
    CHECK(kvh_grow_pos(S, 3 * S, M, S) == 3 * S);   // (need beats the doubling: 2S < 3S)
    CHECK(kvh_grow_pos(2 * S, 2 * S + 1, M, S) == 4 * S);
    CHECK(kvh_grow_pos(16 * S, 17 * S, M, S) == 32 * S);

    // a grow asked for one step on the way to 1M: log2 steps, each whole, none past the context
    int backed = 0, steps = 0;
    for (int need = 1; need < M; need += S) {
        const int next = kvh_grow_pos(backed, need, M, S);
        if (next != backed) {
            CHECK(next % S == 0);
            CHECK(next <= M);
            CHECK(next >= need);
            backed = next;
            ++steps;
        }
    }
    CHECK(steps <= 16);   // (O(log), not one registration per step)

    // trim: keep the steps `need` asks for, never the last one, never below one step; the whole context given back
    CHECK(kvh_trim_pos(M, M, S) == M);
    CHECK(kvh_trim_pos(M, M - 1, S) == M);      // (between two steps: nothing given back)
    CHECK(kvh_trim_pos(M, M - S, S) == M - S);  // (a whole step to spare: given back)
    CHECK(kvh_trim_pos(M, 50000, S) == 2 * S);
    CHECK(kvh_trim_pos(M, 1, S) == S);
    CHECK(kvh_trim_pos(M, 0, S) == S);
    CHECK(kvh_trim_pos(S, 1, S) == S);   // (one step stays: no churn a token later)
    CHECK(kvh_trim_pos(4 * S, 3 * S + 7, S) == 4 * S);   // (between two steps: nothing given back)

    // a small step: 4096 positions, a 131072 context
    CHECK(kvh_grow_pos(0, 1, 131072, 4096) == 4096);
    CHECK(kvh_grow_pos(4096, 5000, 131072, 4096) == 8192);
    CHECK(kvh_trim_pos(8192, 4097, 4096) == 8192);
    CHECK(kvh_trim_pos(8192, 4096, 4096) == 4096);

    // the trim BOUNDARY: a grow registers [backed, target) as one cudaHostRegister, so a trim can only cut at
    // a run's start (cudaHostUnregister takes the base it was made at) - the run `keep` falls inside stays whole
    std::vector<int> r = {0};
    CHECK(kvh_trim_bound(S, S - 1, r) == S);           // (the only run straddles it: nothing given back)
    r = {0, S};                                        // (grown 0 -> S -> 2S: the runs [0,S) [S,2S))
    CHECK(kvh_trim_bound(2 * S, S, r) == S);           // (keep on a start: the run at it goes back)
    CHECK(kvh_trim_bound(2 * S, S + 1, r) == 2 * S);   // (keep inside the top run: it stays whole)
    r = {0, S, 2 * S, 4 * S};                          // (grown on to 8S by doubling)
    CHECK(kvh_trim_bound(8 * S, 4 * S, r) == 4 * S);
    CHECK(kvh_trim_bound(8 * S, 3 * S, r) == 4 * S);   // (snapped to the next start, never inside a run)
    CHECK(kvh_trim_bound(8 * S, 5 * S, r) == 8 * S);   // ([4S,8S) is ONE run: [5S,8S) cannot be unregistered)

    // a conversation grown deep and trimmed back over and over: every boundary it cuts at IS a registration
    // base (a start it registered, or `backed` = nothing given back), never an interior pointer, and it never
    // drops below the first step
    std::vector<int> hist;
    int bd = 0;
    for (int need = 1; need <= 8 * S; need += S / 3) {
        const int up = kvh_grow_pos(bd, need, 8 * S, S);
        if (up != bd) { hist.push_back(bd); bd = up; }   // (a grow registers [bd, up) at the base bd)
        const int keep = kvh_trim_pos(bd, std::max(0, need - 2 * S), S);
        const int cut = kvh_trim_bound(bd, keep, hist);
        CHECK(cut == bd || std::find(hist.begin(), hist.end(), cut) != hist.end());
        CHECK(cut >= keep && cut <= bd);
        while (!hist.empty() && hist.back() >= cut) hist.pop_back();   // (given back run by run, at the bases)
        bd = cut;
    }
    CHECK(bd >= S);   // (the first run is never given back)

    std::printf("mm3_kv_host_growth_test: ok\n");
    return 0;
}
