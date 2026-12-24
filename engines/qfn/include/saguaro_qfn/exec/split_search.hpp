// include/saguaro_qfn/exec/split_search.hpp - the layer split's search that lived in generate.cpp's main() (P4 item 1's
// thirteenth unit: the map's M12 - R30, the split search, the series' largest single move: 628 lines).
//
// Moved from engines/qfn/src/program/generate.cpp (ref/REPORT-p4-split-map-2.md section 7's Unit 13; exec/'s ARCH 6
// unit - "ParallelPlan, Stage, Comm, CPU lane; layer split, stage threads"): run_split_search (the whole search -
// the per-stage rooms, the coverage curve's mass, the startability gate, the enumerations and the #1616/#2644
// re-searches, the split_at write-back and its two failure returns) with the four accessors the rest of the engine
// calls: gdn_snapshot_bytes, carve_bytes, stage_room, stage_of.  generate.cpp includes this and calls through.
//
// The moved lambdas captured main()'s locals by [&]; the explicit state struct below is what the move carries (the
// map's section 4).  Options and GpuStage are generate.cpp's file-local types, so - as strata/sched's GroupPolicy
// does for the same two - the struct carries the fields the bodies read or write by reference, plus the value they
// read once (the stage count) and the three callables the search reaches through: the stage's dev (the GpuStage
// barrier the map's section 10 Q1 names - the type stays in generate.cpp until the map's model/+experts/+exec
// split moves it; the search reads only each stage's dev), add_foreign and probe_pcie_h2d_gbps.  The region's ten
// getenv lines (the split knobs: SAGUARO_SPLIT_OWN_PLACE / _SPEED_SCALE / _LINK_ABS / _UNIFORM / _MISS_MS /
// _COVER_B, SAGUARO_LAYER_SPLIT_GATE, SAGUARO_SPLIT_NEAR_TIE_PCT, SAGUARO_PREFILL_LEND_PCT) moved with the search.
// The bodies' statements, order and arguments are the moved ones; only the capture reads go through the struct
// (REPORT-p4-unit-13.md lists every rewritten line).
//
// Device-coupled, like the code it moved from: stage_room reads cudaMemGetInfo and the speed loop
// cudaDeviceGetAttribute (the map's G1 - the on-card split-plan identity after the move - stays the manager's).
// The header stays device-free: the state carries references and callables, nothing here reads a device, a kernel
// or a clock - the forward declarations keep it library-free, as saguaro_qfn/sched/group_policy.hpp's ExpertPool one
// does.
#pragma once

#include <cstddef>    // size_t (the stage-device seam's index)
#include <cstdint>    // int64_t / uint64_t (the state's figures)
#include <functional> // std::function (the three callables the state carries)
#include <map>        // std::map (carve_bytes's memo)
#include <set>        // std::set (skip_base's type, add_foreign's out parameter)
#include <string>     // std::string (err, the pack's path)
#include <utility>    // std::pair (carve_memo's key, the profile's entries)
#include <vector>     // std::vector (the state's references)

namespace strata::core { struct ModelGeometry; class WeightTable; struct SessionState; }   // (the state carries references to the geometry, the pack's table and a session; the forward declarations keep this header device- and library-free)

namespace strata::exec {

/// The explicit state for the moved split search: the model's geometry and the load's figures, the split's
/// resolved state, the pack's figures, the reserve's figures, the Options fields and the three callables the
/// search reaches through - built in main() from the same locals the [&] captured; the references see every later
/// mutation, as the capture did (none of the flags is written after its declaration but before the search).
struct SplitSearchState {
    // the model's geometry and the load's figures
    const strata::core::ModelGeometry& g;        ///< g: the loaded model's geometry
    const int64_t& K;                            ///< K: the model's experts per layer (g.n_expert_used at its load)

    // the split's resolved state
    const bool& multi_gpu;                       ///< multi_gpu: a layer split is on (cleared by --split-skip-if-fits before the search)
    const bool& split_auto;                      ///< split_auto: --layer-split auto (the search runs under it)
    const bool& split_own_auto;                  ///< split_own_auto: #340 - the split keeps own prompt buffers by its rule
    const bool& late_weights;                    ///< late_weights: --layer-split auto with the trim asked (the stages' weights load after the search)
    const bool& mtp_first;                       ///< mtp_first: the MTP drafter is layer 0 (the cap loop's last-stage rule)
    const std::set<std::string>& skip_base;      ///< skip_base: the pack's skip set the carve prices over
    std::vector<int64_t>& split_at;              ///< split_at: the search's answer - the layer boundaries it writes back

    // the pack's figures
    const bool& native_pack;                     ///< native_pack: the pack is a native one (the cost's stride vs the max blob)
    const int64_t& slot_guard;                   ///< slot_guard: the native pack's slot guard bytes (0 otherwise)
    strata::core::WeightTable& wt;               ///< wt: CUDA0's loaded weight table (the native dense's projection price reads it; weight_bytes_for takes a non-const table)
    std::string& err;                            ///< err: the load's error string (carve_bytes reports through it; the search's failure line says it)
    const std::vector<std::pair<int32_t, int32_t>>& profile;   ///< profile: this card's ranked expert pairs, hottest first

    // the reserve's figures stage_room prices (they stay in main(): kPipeWindowMib/kPipeSnapMib serve the pipeline's window sizing too)
    const int64_t& split_pf_mib;                 ///< split_pf_mib: the prompt path's reserve (0 when it borrows)
    const int64_t& kWindowMib;                   ///< kWindowMib: the verify windows' reserve
    const int64_t& kDrafterMib;                  ///< kDrafterMib: the MTP drafter + the head, on the last stage only
    const int64_t& kPipeWindowMib;               ///< kPipeWindowMib: --pipeline-windows' second verifier
    const int64_t& kPipeSnapMib;                 ///< kPipeSnapMib: --pipeline-windows' GDN state copies
    const int64_t& kPostCacheMib;                ///< kPostCacheMib: the post-cache workspace (upstream-bugs-1211)

    // the Options fields the search reads (Options is generate.cpp's file-local type - the struct carries the fields,
    // as strata/sched's GroupPolicy does)
    const std::string& pack;                     ///< o.pack: the pack directory
    const int64_t& max_context;                  ///< o.max_context: the session's max cells
    const std::vector<std::string>& native_dense_gguf;   ///< o.native_dense_gguf: the native dense projection shards
    const bool& native_ple_key;                  ///< o.native_ple_key: the unchanged Q2_0 key
    const int& vram_reserve_mib;                 ///< o.vram_reserve_mib: the VRAM reserve
    const int& vram_reserve_later_mib;           ///< o.vram_reserve_later_mib: a later card's reserve (-1: the above)
    const int64_t& kv_resident;                  ///< o.kv_resident: the resident KV cells per QSA layer
    const bool& prefill_auto;                    ///< o.prefill_auto: --prefill auto (the gate's chunk bisection)
    const int64_t& prefill_chunk;                ///< o.prefill_chunk: the --prefill chunk

    // the three callables the search reaches through (never reassigned - the copies call the same code the capture called)
    std::function<int(size_t)> stage_dev;        ///< stages[i]->dev: the GpuStage barrier's one field the search reads
    std::function<void(int64_t, int64_t, std::set<std::string>&, bool)> add_foreign;   ///< add_foreign: the pack index's foreign-stage layers over a skip set
    std::function<double(std::string*)> probe_pcie_h2d_gbps;   ///< probe_pcie_h2d_gbps: the card's probed host->device bandwidth

    int stage_count;                             ///< (int) stages.size(): the layer split's stages after CUDA0

    // the carve's memo (the region's own state, moved with it): carve_bytes prices a range once and reports its failures
    bool carve_ok = true;                        ///< carve_ok: every carve priced (the search's failure line when not)
    std::map<std::pair<int64_t, int64_t>, uint64_t> carve_memo{};   ///< carve_memo: [lb, le) -> the priced bytes
};

/// The layer split's search itself: the per-stage rooms (stage_room's cudaMemGetInfo) and speeds, the link
/// scalings, the coverage curve's mass, the startability gate, the enumerations and the #1616/#2644 re-searches,
/// the split_at write-back and its saying.  The moved region's statements verbatim; its two failure returns
/// (the no-valid-split 2, the carve failure's 1) and the fall-through's 0 are this function's return, which
/// main() carries out as its own.
int run_split_search(SplitSearchState& state);

/// The GDN state's device bytes for one session - the pipelined window's GDN copies price it (generate.cpp's
/// kPipeSnapMib line).  The moved lambda's body, verbatim modulo the geometry reads.
size_t gdn_snapshot_bytes(const SplitSearchState& state, const strata::core::SessionState& s0);

/// One candidate range's weight bytes, priced once per range (the state's memo) and flagged through the state's
/// carve_ok.  The moved lambda's body, verbatim modulo the capture reads.
uint64_t carve_bytes(SplitSearchState& state, int64_t lb, int64_t le);

/// What a stage has left for experts: its device's free memory (cudaMemGetInfo) less the reserve.  The moved
/// lambda's body, verbatim modulo the capture reads; the region's SAGUARO_SPLIT_OWN_PLACE static moved in as the
/// function's own (read on the first call - the same value the main()-level static read).
int64_t stage_room(const SplitSearchState& state, int dev, bool later, bool drafter, bool search = false);

/// The stage that runs a layer (0: CUDA0's).  The moved lambda's body, verbatim modulo the split_at reads.
int stage_of(const SplitSearchState& state, int64_t l);

}  // namespace strata::exec