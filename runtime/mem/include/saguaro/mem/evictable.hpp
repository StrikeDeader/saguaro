// runtime/mem/evictable.hpp - the Evictable and the give-way ranks (p3-broker-lib,
// ref/ARCH-saguaro.md 5.3; SPEC MEM-7, D-002).
//
// One holder of bytes that can give way: the broker never reaches into an evictable's bytes, it asks
// releasable(), calls release() at a quiet point (ARCH 2.3) and logs what came back (MEM-7: one log
// line per give - the Broker writes it). The give-way order itself is NOT here: it is the compiled
// table config::kGiveWayOrder (include/saguaro/config/tuning_table_generated.hpp, p2-tuning-gen),
// read from there and never retyped (D-002: "a test pins the order"; MEM-7: "changing it needs Ken").
// The order's pin is runtime/mem/tests/giveway_order_test.cpp.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/mem/types.hpp"

#include <cstddef>
#include <cstdint>

namespace saguaro::mem {

// The give-way rank (MEM-7): one step's position in the compiled table - a config::kGiveWayOrder
// entry's `rank` field, read from the table, never retyped here. The table is the one source of the
// order (SPEC MEM-7's nine steps, first to last); giveway_order_test pins it against the SPEC.
using GiveRank = int;

// The compiled table's step count: MEM-7's nine steps.
inline constexpr size_t kGiveWaySteps = sizeof(config::kGiveWayOrder) / sizeof(config::kGiveWayOrder[0]);

// The broker gives through ranks 1..7 (ARCH 5.3's grow: "free -> table ranks 1..7 -> displacement ->
// break"). Ranks 8 and 9 (lower_rank_pause, deadlock_break) pause rather than give (SCHED-9, SCHED-9a;
// D-030): they are the scheduler's (p3-displace-policy), so grow() reports them as needs_pause and
// never gives through them.
inline constexpr GiveRank kBrokerFirstRank = 1;
inline constexpr GiveRank kBrokerLastRank = 7;

// When a give may run (ARCH 2.3): a quiet point is per device and per stream set - the decode set's
// step end, or one reader's next layer boundary; for the vision loan it is the encode's end (ARCH
// 5.8, D-031). The broker names the point a release was asked at; the evictable decides what to wait
// for. Boundary work runs only when something is queued - an idle boundary costs one flag check.
enum class QuietPoint : uint8_t {
    decode_step_end,  // the decode set's step end (ARCH 2.3: <= 1 step, ~10-25 ms)
    layer_boundary,   // a reader's next layer boundary (ARCH 2.3; QFN pauses reads there)
    encode_end,       // the vision encode's end - the vision loan's reclaim point (ARCH 5.8, D-031)
};

// One holder of bytes that can give way (ARCH 5.3). Ranks 3 and 6 split the idle conversations by
// recent_s (config::kRecentS, ARCH 5.3); the cost only breaks ties inside a rank (MEM-7). offer() is
// the regrow hint (D-008: memory back, K/V first then experts).
class Evictable {
public:
    virtual ~Evictable() = default;
    virtual Owner owner() const = 0;
    virtual GiveRank rank() const = 0;                        // MEM-7 table position
    virtual size_t releasable(Where where, int dev) const = 0;
    virtual double cost_per_byte() const = 0;                 // tie-break inside a rank only
    virtual size_t release(Where where, int dev, size_t want, QuietPoint quiet) = 0;
    virtual void offer(Where, int, size_t) {}                 // room is back; grow into it if you can
};

}  // namespace saguaro::mem