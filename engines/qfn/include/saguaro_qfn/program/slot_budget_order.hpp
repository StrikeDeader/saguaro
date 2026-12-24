#pragma once
// PLAN-p40-slot-budget-order step 1: SAGUARO_ELASTIC_IDLE shrinks the slot budget made at load only when the give
// path (SAGUARO_ELASTIC_SLOTS_GIVE) will run to fill it back as the slots grow.  Pure (slot_idle_test): the give
// decision's conditions the load knows before the budget is carved, and the one question built on them.

#include <string>

namespace strata::program::slot_budget_order {

/// The give decision (generate.cpp's give_on) from what the load knows before the slot budget is carved.  The two
/// conditions decided after the carve are not mirrored: the expert source is always in place by the give decision's
/// time in a run that reaches it, and the residency table's device copy is what the flags below mirror together
/// (`no_pool`, `no_capture`, `no_token_graph`, `profile_empty`, `dump_layers`, `dump_halves`, `cache_empty` are the
/// table's own conditions).  `cache_segmented` and `vmm_every_card` are the cache shapes the give path refuses: a
/// --vram-elastic segmented cache, and a card without VMM, whose cache is one cudaMalloc whose room cannot be given.
struct GiveOrder {
    bool give_env = false;            ///< SAGUARO_ELASTIC_SLOTS_GIVE is on
    bool adapt_async = false;         ///< --adapt-async: its job thread refuses the give
    bool prefill_head_alias = false;  ///< --prefill-head-alias refuses it
    bool cache_segmented = false;     ///< the expert cache is --vram-elastic's segmented one
    bool vmm_every_card = true;       ///< every card a cache opens on does VMM
    bool no_pool = false;             ///< --no-pool: no hit path, no residency table
    bool no_capture = false;          ///< --no-capture: no window capture, no residency table
    bool no_token_graph = false;      ///< --no-token-graph: no residency table
    bool dump_layers = false;         ///< --dump-layers / --dump-halves: the oracle dumps run without one
    bool dump_halves = false;
    bool profile_empty = true;        ///< no --expert-profile: nothing ranked, no residency table
    bool cache_empty = false;         ///< --expert-cache 0: the cache holds no slots
};

/// Whether the give path runs; `why` names what refuses it in the give decision's own words (empty when it runs).
inline bool give_runs(const GiveOrder& o, std::string& why) {
    if (!o.give_env) why = "SAGUARO_ELASTIC_SLOTS_GIVE is off";
    else if (o.adapt_async) why = "--adapt-async is on";
    else if (o.prefill_head_alias) why = "--prefill-head-alias is on";
    else if (o.no_pool || o.no_capture || o.no_token_graph || o.profile_empty || o.dump_layers || o.dump_halves ||
             o.cache_empty)
        why = "there is no residency table";
    else if (!o.vmm_every_card || o.cache_segmented) why = "an expert cache is not in VMM";
    else why.clear();
    return why.empty();
}

/// p40-g4-diag: a --vram-elastic segmented cache (one NVIDIA card at parallel 1 with pictures: the setup writes
/// "vram_elastic" for the encoder's loan) refuses the give, yet the give lends the encoder the same room (VLEND) and
/// also backs the slots' K/V.  So where the give would run but for the segments - the cache asked segmented, batch
/// slots in VMM mode (SAGUARO_ELASTIC_SLOTS=1, --batch >= 1) - the segments yield and the cache opens in VMM.
inline bool segments_yield(const GiveOrder& o, bool elastic_batch_slots) {
    if (!o.cache_segmented || !elastic_batch_slots) return false;
    GiveOrder v = o;
    v.cache_segmented = false;
    std::string why;
    return give_runs(v, why);
}

}  // namespace strata::program::slot_budget_order