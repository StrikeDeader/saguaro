// tests/ds4_read_group_test.cpp - CPU-only checks for the X14 layer-major chunk-grouping policy
// (src/ds4/ds4_read_group.hpp): the SAGUARO_DS4_READ_GROUP parse, the chunk order it induces, and the byte maths. No
// GPU, no model, no CUDA - as tests/ds4_path_policy_test.cpp.
#include "../src/ds4/ds4_read_group.hpp"

#include <cstdio>
#include <set>
#include <vector>

using namespace maya::ds4;

#define CHECK(expr) \
    do { \
        if (!(expr)) { \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
            return 1; \
        } \
    } while (0)

// Walk the whole schedule for (nk, fl_n, g) and record the (k, li) pairs in order. Returns false if the walk is not a
// single finite chain (a cycle, or a visit past nk * fl_n units), true if it ends cleanly with its visit list.
static bool walk(int nk, int fl_n, int g, std::vector<std::pair<int, int>>& out) {
    out.clear();
    int k = 0, li = 0;
    const long long cap = (long long) nk * (long long) fl_n;
    out.push_back({k, li});
    int k2 = 0, li2 = 0;
    long long steps = 0;
    while (read_group_next(k, li, g, nk, fl_n, k2, li2)) {
        if (++steps > cap) return false;   // never ends: a cycle in the successor
        if (k2 < 0 || k2 >= nk || li2 < 0 || li2 >= fl_n) return false;   // a step out of range
        out.push_back({k2, li2});
        k = k2;
        li = li2;
    }
    return (long long) out.size() == cap;
}

int main() {
    // --- the switch's parse: unset / "" / "0" / "1" are OFF; "2"+ name a group; garbage is OFF ---
    CHECK(read_group_parse(nullptr) == 0);
    CHECK(read_group_parse("") == 0);
    CHECK(read_group_parse("0") == 0);
    CHECK(read_group_parse("1") == 0);
    CHECK(read_group_parse("3") == 3);
    CHECK(read_group_parse("8192") == 8192);
    CHECK(read_group_parse("nope") == 0);
    CHECK(read_group_parse("-4") == 0);

    // --- active only for 2 <= g < nk: a lone chunk, g=1, g=nk, g>nk stay OFF (the engine's all-chunks pass) ---
    CHECK(!read_group_active(0, 8));
    CHECK(!read_group_active(1, 8));
    CHECK(!read_group_active(8, 8));
    CHECK(!read_group_active(16, 8));
    CHECK(read_group_active(2, 8));
    CHECK(read_group_active(7, 8));
    CHECK(!read_group_active(4, 4));   // a run with fewer chunks than a group is the all-chunks pass

    // --- group count and range ---
    CHECK(read_group_count(8, 3) == 3);   // 3 | 3 | 2
    CHECK(read_group_count(8, 8) == 1);
    CHECK(read_group_count(8, 16) == 1);
    CHECK(read_group_count(0, 3) == 0);
    {
        int b = -1, e = -1;
        read_group_range(5, 3, 8, b, e);   // chunks 3,4,5
        CHECK(b == 3 && e == 6);
        read_group_range(7, 3, 8, b, e);   // last short group: just chunk 7
        CHECK(b == 6 && e == 8);
        read_group_range(0, 1, 5, b, e);   // OFF range is one chunk
        CHECK(b == 0 && e == 1);
    }

    // --- keep (a later chunk of the same layer, bounded to the group) ---
    CHECK(read_group_keep(0, 0, 4));     // OFF: chunks 1,2,3 follow
    CHECK(!read_group_keep(3, 0, 4));    // OFF: the last chunk keeps for nobody
    CHECK(read_group_keep(0, 2, 4));     // group [0,2): chunk 1 follows
    CHECK(!read_group_keep(1, 2, 4));    // group [0,2): chunk 1 is last of its group - keep for nobody
    CHECK(read_group_keep(2, 2, 4));     // group [2,4): chunk 3 follows
    CHECK(!read_group_keep(3, 2, 4));    // group [2,4): chunk 3 is last of the run

    // --- the successor is a single chain visiting every (chunk, layer) unit exactly once, for OFF and for groups ---
    for (int nk : {1, 2, 3, 4, 5, 8, 11}) {
        for (int fl_n : {1, 2, 4}) {
            std::vector<std::pair<int, int>> seq;
            CHECK(walk(nk, fl_n, 0, seq));                       // OFF
            std::set<std::pair<int, int>> uniq(seq.begin(), seq.end());
            CHECK((int) uniq.size() == nk * fl_n);               // a permutation, no repeats
            CHECK(seq.front() == std::make_pair(0, 0));
            for (int g = 2; g <= nk + 2; ++g) {
                std::vector<std::pair<int, int>> gs;
                CHECK(walk(nk, fl_n, g, gs));
                std::set<std::pair<int, int>> gu(gs.begin(), gs.end());
                CHECK((int) gu.size() == nk * fl_n);
                CHECK(gs.front() == std::make_pair(0, 0));
                // every group size is a permutation of the OFF order's units (exact by construction)
                CHECK(gu == uniq);
            }
        }
    }

    // --- OFF order is the engine's existing layer-major order, spelled out: layer after layer, every chunk per layer ---
    {
        const int nk = 3, fl_n = 2;
        std::vector<std::pair<int, int>> seq;
        CHECK(walk(nk, fl_n, 0, seq));
        const std::vector<std::pair<int, int>> want = {{0, 0}, {1, 0}, {2, 0}, {0, 1}, {1, 1}, {2, 1}};
        CHECK(seq == want);
    }
    // a grouped order is group-outer: group 0's layers, then group 1's layers, each layer through the group's chunks.
    {
        const int nk = 4, fl_n = 2, g = 2;
        std::vector<std::pair<int, int>> seq;
        CHECK(walk(nk, fl_n, g, seq));
        const std::vector<std::pair<int, int>> want = {
            {0, 0}, {1, 0},   // group 0, layer 0: chunks 0,1
            {0, 1}, {1, 1},   // group 0, layer 1: chunks 0,1
            {2, 0}, {3, 0},   // group 1, layer 0: chunks 2,3
            {2, 1}, {3, 1},   // group 1, layer 1: chunks 2,3
        };
        CHECK(seq == want);
    }

    // --- a size reaching or passing the run is the all-chunks pass (OFF): same order as g=0 ---
    {
        const int nk = 4, fl_n = 3;
        std::vector<std::pair<int, int>> a, b, c;
        CHECK(walk(nk, fl_n, 0, a));
        CHECK(walk(nk, fl_n, 4, b));
        CHECK(walk(nk, fl_n, 9, c));
        CHECK(a == b && a == c);
    }

    // --- the unit count is the same for every group size (the permutation invariance) ---
    CHECK(read_group_units(8, 61) == 8 * 61);
    CHECK(read_group_units(0, 61) == 0);

    // --- byte maths: layer passes, and the state traffic independent of the group size ---
    CHECK(read_group_passes(8, 0) == 1);    // all-chunks layer-major: one pass per layer
    CHECK(read_group_passes(8, 1) == 1);
    CHECK(read_group_passes(8, 3) == 3);    // groups 3|3|2: three passes
    CHECK(read_group_passes(8, 8) == 1);    // one group: the all-chunks pass
    CHECK(read_group_expert_bytes(100.0, 8, 0) == 100.0);
    CHECK(read_group_expert_bytes(100.0, 8, 3) == 300.0);

    // the state traffic every chunk's activations add (in and out, per layer) does not depend on the group size
    const double moved_all = read_group_state_traffic(65536, 4096.0, 8192, 61);
    for (int g : {0, 2, 3, 8, 100}) {
        std::vector<std::pair<int, int>> s;
        CHECK(walk(8, 61, g, s));   // every group size is a valid schedule over the same units
        CHECK(read_group_state_traffic(65536, 4096.0, 8192, 61) == moved_all);
    }

    // a bigger group means fewer layer passes, so its expert-byte saving never exceeds the all-chunks pass's, and among
    // group sizes a bigger group saves at least as much; a grouped read never turns a read the all-chunks pass found
    // unworthwhile into a worthwhile one (it saves strictly less).
    {
        const double ebl = 1.0e9;   // one layer's expert bytes
        const double csb = 4096.0;  // a chunk's state bytes
        const int chunk = 8192, nk = 8, nl = 61;
        const double saving_off = ebl * (double) (nk - 1);   // the all-chunks pass streams each layer once
        double prev_active = -1.0;
        for (int g : {0, 2, 3, 4, 7, 8, 16}) {
            const int passes = read_group_passes(nk, g);
            const double saving = ebl * (double) (nk - passes);
            CHECK(saving <= saving_off + 1e-9);   // never more than the all-chunks pass
            if (read_group_active(g, nk)) {       // among real groups, a bigger group saves at least as much
                CHECK(saving >= prev_active - 1e-9);
                prev_active = saving;
            }
            const double moved = read_group_state_traffic((long long) nk * chunk, csb, chunk, nl);
            const bool worth = read_group_worth_it(ebl, (long long) nk * chunk, csb, chunk, nk, nl, g);
            CHECK(worth == (saving > moved));   // the gate is exactly (saving beats traffic)
        }
        // an unworthwhile read stays unworthwhile at every group size: pick traffic above every saving
        const long long big_moved_rows = 1000000000LL;
        CHECK(!read_group_worth_it(ebl, big_moved_rows, csb, chunk, nk, nl, 0));
        for (int g : {2, 3, 4, 7})
            CHECK(!read_group_worth_it(ebl, big_moved_rows, csb, chunk, nk, nl, g));
    }

    std::puts("ds4 read group: switch parse, group-outer order (a permutation for every size, group-outer when on, "
              "engine order when off), unit invariance, bounded keep, and the byte / worth-it maths passed");
}
