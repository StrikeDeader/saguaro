// @rule MEM-7
// runtime/mem/tests/giveway_order_test.cpp - pins MEM-7's give-way order (p3-broker-lib item 4;
// D-002: "a test pins the order"; MEM-7: "The order is pinned by a test; changing it needs Ken").
//
// The test carries its own copy of SPEC MEM-7's nine steps (ref/SPEC-saguaro.md MEM-7) - rank, the
// id the compiled table carries, a characteristic phrase of the step's wording - and compares it
// entry by entry with config::kGiveWayOrder (include/saguaro/config/tuning_table_generated.hpp,
// p2-tuning-gen), so neither the table's order nor its ids can drift from the SPEC without this
// test failing. The broker reads the table from there and never retypes it; this pin is what keeps
// the two in agreement (the generator's own pin, tools/test_gen_tuning_table.py, lives on the
// p2-tuning-gen branch and pins the table against the generator's data).
#include "saguaro/mem/evictable.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// The test's own copy of SPEC MEM-7's nine steps, first to last - written from the SPEC, not from
// the table; that is the pin. Each step: its rank, the id the compiled table carries, and a
// characteristic phrase of the step's wording.
struct ExpectedStep {
    int rank;
    const char* id;
    const char* phrase;
};

constexpr ExpectedStep kExpected[] = {
    // (1) RAM copies of conversations already saved to disk
    {1, "saved_ram_copies", "RAM copies of conversations already saved to disk"},
    // (2) page cache of weight files
    {2, "page_cache", "page cache of weight files"},
    // (3) VRAM of conversations idle longer than recent_s, moved to RAM
    {3, "idle_vram_old", "idle longer than recent_s"},
    // (4) PLE rows
    {4, "ple_rows", "PLE rows"},
    // (5) expert RAM tier, coldest first
    {5, "expert_ram_tier", "expert RAM tier"},
    // (6) VRAM of conversations that finished a turn within recent_s (an agent between tool calls),
    // moved to RAM
    {6, "idle_vram_recent", "finished a turn within"},
    // (7) expert VRAM cache, coldest first, down to the staging ring
    {7, "expert_vram_cache", "down to the staging ring"},
    // (8) running conversations of lower BASE rank are paused (SCHED-9)
    {8, "lower_rank_pause", "lower BASE rank"},
    // (9) the equal-rank deadlock break (SCHED-9a)
    {9, "deadlock_break", "equal-rank deadlock break"},
};

constexpr size_t kExpectedSteps = sizeof(kExpected) / sizeof(kExpected[0]);

bool contains(const char* hay, const char* needle) {
    return std::string(hay).find(needle) != std::string::npos;
}

}  // namespace

int main() {
    {   // the table is MEM-7's table: nine steps, ranks 1..9 in order, the SPEC's ids and wording
        check(kGiveWaySteps == kExpectedSteps, "the table carries MEM-7's nine steps");
        check(kExpectedSteps == 9, "MEM-7 has nine steps");
        for (size_t i = 0; i < kExpectedSteps; ++i) {
            const saguaro::config::GiveWayStep& step = saguaro::config::kGiveWayOrder[i];
            char label[128];
            std::snprintf(label, sizeof(label), "step %zu's rank is %d (MEM-7's order)", i, kExpected[i].rank);
            check(step.rank == kExpected[i].rank, label);
            std::snprintf(label, sizeof(label), "step %zu's id is %s", i, kExpected[i].id);
            check(std::string(step.id) == kExpected[i].id, label);
            std::snprintf(label, sizeof(label), "step %zu's wording carries '%s'", i, kExpected[i].phrase);
            check(contains(step.what, kExpected[i].phrase), label);
        }
    }

    {   // the ids are unique: a duplicated id would give two steps one name
        for (size_t i = 0; i < kExpectedSteps; ++i) {
            for (size_t j = i + 1; j < kExpectedSteps; ++j) {
                check(std::string(saguaro::config::kGiveWayOrder[i].id) != saguaro::config::kGiveWayOrder[j].id,
                      "the table's ids are unique");
            }
        }
    }

    {   // the broker's range (PLAN-p3-broker-lib item 2): it gives through ranks 1..7; ranks 8/9
        // pause rather than give (SCHED-9, SCHED-9a; D-030) - the scheduler's, p3-displace-policy
        check(kBrokerFirstRank == 1 && kBrokerLastRank == 7, "the broker gives through ranks 1..7");
        check(saguaro::config::kGiveWayOrder[7].rank == 8, "the table's eighth step is rank 8");
        check(saguaro::config::kGiveWayOrder[8].rank == 9, "the table's ninth step is rank 9");
        check(std::string(saguaro::config::kGiveWayOrder[7].id) == "lower_rank_pause" &&
                  std::string(saguaro::config::kGiveWayOrder[8].id) == "deadlock_break",
              "the last two steps are the pause steps");
    }

    std::printf("giveway_order_test: %d checks OK\n", checks);
    return 0;
}