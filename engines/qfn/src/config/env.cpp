// src/config/env.cpp - the map's M1 (config/): the read-once env helpers (R05)'s definitions, moved verbatim out of
// generate.cpp's anonymous namespace (include/saguaro_qfn/config/env.hpp declares them).  The bodies and their doc
// comments are the moved ones; the env reads ride this .cpp (the map's C5).  CPU only: no model, no GPU.
#include "saguaro_qfn/config/env.hpp"

#include "saguaro_qfn/core/conversation_cache.hpp"   // strata::core::spread_max_checkpoints (session_max_ckpt_count)
#include "saguaro_qfn/program/idle_reclaim.hpp"      // strata::program::idle_fast_seconds (elastic_idle_fast_seconds)
#include "saguaro_qfn/program/repeatable.hpp"        // strata::program::repeatable (elastic_give_env, elastic_idle_env, mtp_reserve_plan_env)

#include <algorithm>   // std::max (slot_grid_buckets_env, session_max_ckpt_count)
#include <cstdlib>     // std::getenv / std::atoll / std::atoi / std::atof (the reads)
#include <cstring>     // std::strcmp (elastic_slots_mode)

namespace strata::config {

// SAGUARO_ELASTIC_SLOTS (read once; off by default): the --batch slot sessions keep only their sequence state and borrow
// the stage's RoPE table ("lean"), and with "1" their K/V and indexer arrays are also reserved, not backed, and grow with
// the conversation from a per-card budget (1024 MiB a card by default), in steps of
// SAGUARO_ELASTIC_SLOTS_STEP cells (default 4096), where the card has VMM; 0 = off, 1 = lean, 2 = elastic
// SAGUARO_KV_VRAM_ELASTIC (default on; =0: off): the solo session's VRAM pools and pooled keys grow with its context
// (session_vram_fit) instead of being carved for --max-context
bool host_vram_main_env() {
    static const bool on = [] { const char* v = std::getenv("SAGUARO_KV_VRAM_ELASTIC"); return v == nullptr || v[0] != '0'; }();
    return on;
}

int elastic_slots_mode() {
    static const int m = [] {
        const char* v = std::getenv("SAGUARO_ELASTIC_SLOTS");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
        if (std::strcmp(v, "lean") == 0) return 1;
#if defined(SAGUARO_GPU_METAL)
        return 1;
#else
        return 2;
#endif
    }();
    return m;
}
// SAGUARO_ELASTIC_SLOTS_GIVE=1 (with SAGUARO_ELASTIC_SLOTS=1): when a card's slot budget runs short, that card's expert cache
// gives the slots room from below its prompt loan, and takes it back when the slots let it go
bool elastic_give_env() {
    static const bool on = [] {
        if (strata::program::repeatable()) return false;   // bl33 --repeatable: the cache never lends to the slots (DESIGN.md 4.3)
        const char* v = std::getenv("SAGUARO_ELASTIC_SLOTS_GIVE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}
int64_t elastic_slots_env(const char* name, int64_t dflt) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoll(v) > 0 ? std::atoll(v) : dflt;
}
// SAGUARO_ELASTIC_IDLE=1 (with SAGUARO_ELASTIC_SLOTS=1 and _GIVE=1): the slot budget made at load is only each slot's first
// cell plus SAGUARO_ELASTIC_IDLE_SPARE_MIB (default 64); the rest comes from the expert cache as the slots grow, and a slot
// idle for SAGUARO_ELASTIC_IDLE_S seconds (default 120) parks its conversation and gives its VRAM back to the expert cache.
// qe1 (the k5 survey's idea 1): with SAGUARO_ELASTIC_IDLE_FAST_S (1.3.5: default 0 - off, the timer alone; 1.3.4's
// 2 s default evicted agent slots in their tool-call gaps) the wait follows the pressure - while another conversation
// decodes and the expert cache holds under 90% of its slots, an idle slot gives way after that many seconds instead
// of the timer (idle_reclaim.hpp); the moving conversation never gives way
bool elastic_idle_env() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_ELASTIC_IDLE");
        return !strata::program::repeatable() && v != nullptr && v[0] != '\0' && v[0] != '0' &&
               elastic_give_env() && elastic_slots_mode() == 2;
    }();
    return on;
}
double elastic_idle_seconds() {
    // p3-evict-conversations: this timer stays read and in charge of the elastic-idle parks, but MEM-7 replaces
    // its timing with the compiled give-way table + config::kRecentS (the conversations' evictables' rank split,
    // evict_conversations.hpp) - noted here for the P6 names CSV as replaced; nothing reads this value for the
    // give-way ranks (the table's, not this timer's).
    const char* v = std::getenv("SAGUARO_ELASTIC_IDLE_S");
    const double s = v != nullptr ? std::atof(v) : 0.0;
    return s > 0.0 ? s : 120.0;
}
// qe1: the fast wait under expert-cache pressure (SAGUARO_ELASTIC_IDLE_FAST_S); 0 or below: off, the timer alone.
// 1.3.5 (eidle-nonblocking): the default is 0 (idle_reclaim.hpp's idle_fast_seconds) - unset means the timer alone
double elastic_idle_fast_seconds() {
    return strata::program::idle_fast_seconds(std::getenv("SAGUARO_ELASTIC_IDLE_FAST_S"));
}

// port-strata-mtp-vram (Strata a97fe55c7, mtp_reserve.hpp): SAGUARO_MTP_VRAM_RESERVE=1 - the VRAM reserve of a start
// with the MTP drafter is computed from the chunk, the context and the slots, and a card that cannot hold it beside
// the trunk walks the ladder (fewer slots, then a smaller chunk, then no drafter) instead of failing the start.
// Off by default: the plan changes what a start keeps (the reserve shrinks the expert cache, the chunk and the slots
// change the prompt path, the drafter itself may go), so the run is not bit-identical to the default start.
// --repeatable forces it off: the start stays as given.
bool mtp_reserve_plan_env() {
    static const bool on = [] {
        if (strata::program::repeatable()) return false;   // bl33 --repeatable: the start's reserve/chunk/slots stay as given
        const char* v = std::getenv("SAGUARO_MTP_VRAM_RESERVE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

// SAGUARO_PIPE_BYIELD_NODRAIN=1 (read once; off by default): with the pipelined groups, a BYIELD that reaches the main
// loop is dropped without draining the groups first.  A pipelined read never gives way (batch_read_piece), so the
// BYIELD is for a read that has ended, and the drain (and the refill after it) did nothing for it
bool pipe_byield_nodrain_env() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_PIPE_BYIELD_NODRAIN");
        return v && v[0] != '0';
    }();
    return on;
}
// SAGUARO_CKPT_POOL=1 (read once; off by default): the serve loop keeps the running-state vectors of the conversation
// checkpoints it drops (evicted, pruned, a batch slot's old one) and saves the next checkpoint into them, so a save
// resizes nothing (no zero-fill of ~118 MB of fresh vectors) and a slot's copy reuses their pages.  Every byte is
// overwritten by the copy, so the checkpoints are the same
bool ckpt_pool_env() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_CKPT_POOL");
        return v && v[0] != '0';
    }();
    return on;
}
// SAGUARO_CKPT_THREADS=1 (read once; off by default): a layer split's checkpoint saves every stage's part at once, the
// first on the calling thread and each later stage's on a thread of its own device (kept for the process: the copies'
// private streams are per thread), instead of one stage after the other.  Each part is the same copy of the same state
bool ckpt_threads_env() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_CKPT_THREADS");
        return v && v[0] != '0';
    }();
    return on;
}
// SAGUARO_SLOT_GRID=N: a batch slot's grid checkpoints in N distance buckets (slot_grid.hpp); 0 or unset: off
int slot_grid_buckets_env() {
    static const int v = [] {
        const char* e = std::getenv("SAGUARO_SLOT_GRID");
        return e != nullptr ? std::max(0, std::atoi(e)) : 0;
    }();
    return v;
}
// Q11: the most checkpoints one conversation's session file can hold - the spread set's bound when
// SAGUARO_CKPT_SPREAD is on, else the off rule's pair (the deepest checkpoint and its floor, however few
// --prompt-cache keeps in RAM - a slot's chain carries both), --prompt-cache's cap beside them.  The session read
// limits must accept what the writer writes.
uint64_t session_max_ckpt_count(int64_t prompt_cache, int64_t max_context) {
    return (uint64_t) std::max<int64_t>(prompt_cache,
                                        (int64_t) strata::core::spread_max_checkpoints(
                                            (uint64_t) std::max<int64_t>(0, max_context)));
}
// SAGUARO_SLOT_CKPT_MOVE=1 (read once; off by default): a batch admission MOVES its own turn checkpoint into the slot
// instead of copying it (~112 MB of host vectors).  The main session's chain no longer holds it, so the request path
// looks for it in the slots' checkpoints too: while the main session's cells still hold its tokens it is restored there
// as before (no K/V copy), else an active slot holding it gives it back like an idle one (a second request with the
// same history).  The same bytes are restored from another container, so the tokens are the same.  It keeps the
// dropped checkpoints' storage as SAGUARO_CKPT_POOL does (the slot's old checkpoint is the next save's)
bool slot_ckpt_move_env() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_SLOT_CKPT_MOVE");
        return v && v[0] != '0';
    }();
    return on;
}
// SAGUARO_SLOT_COPY_BATCHSYNC=1 (read once; off by default): the direct slot copy (SAGUARO_SLOT_COPY_DIRECT) only queues
// its copies on each device's private copy stream and synchronizes every device once at the end, instead of waiting
// for each of its ~116 copies.  A streamed K/V state's residency refresh waits for its copies through an event.  The
// same copies in the same order on one stream, so the slot holds the same bytes
bool slot_copy_batchsync_env() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_SLOT_COPY_BATCHSYNC");
        return v && v[0] != '0';
    }();
    return on;
}

}  // namespace strata::config
