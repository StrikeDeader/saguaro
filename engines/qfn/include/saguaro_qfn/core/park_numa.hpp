// include/saguaro_qfn/core/park_numa.hpp - SAGUARO_PARK_NUMA=1: the parked conversations' 16 MiB K/V segments land
// on the NUMA node of the thread that parks them (X3, 12-03).
//
// The restore suspicion: a parked conversation's bytes were first touched long ago, by whoever parked or grew it,
// and the process-wide block pool hands those pages to the next park wherever its thread runs - while the
// RESTORE copies them into the pinned host K/V copy (placed at load by numa_place.hpp) with threads running on
// the serve thread's node.  park_numa_enable() installs the hooks (conversation_buffer.hpp's ParkNumaHooks): a
// fresh segment block's placement is set before its first touch, and pool blocks carry their page's node so a
// take prefers a block already on the taker's node.  No page is ever moved; the pool is just aimed.  Linux and
// multi-node boxes only; off unless the switch is set.  The bytes copied are identical either way.
#pragma once

#include <string>

namespace strata::core {

/// Turns the placement on when SAGUARO_PARK_NUMA is set, the box has 2+ NUMA nodes and the hooks work.
/// `why` says what was decided (only printed when this returns true).
bool park_numa_enable(std::string& why);
/// Whether the hooks are in (the INFO sess_event=parked line's sess_blocks= field is printed only then).
bool park_numa_on();

} // namespace strata::core
