// src/sched/read_run.hpp - the ReadPipeline's read/run that lived in generate.cpp's main() (P4 item 1's
// nineteenth unit: the map's M10 core, R71 - sched/'s centre: sync_stages, the read thread's first-time state,
// run and deeper).  Moved from engines/qfn/src/program/generate.cpp (PLAN-p4-unit-19;
// ref/REPORT-p4-split-map-3.md section 7.2's Unit 19) into strata::sched, the engine-private home beside
// src/conv/checkpoint.hpp - unit 10's precedent, which this unit's map row names: the moved surface is
// CUDA-typed (ConvSyncScope/ConvStreams, cudaStreamSynchronize, the OnDevice wraps, stage_stream's
// cudaStream_t), so the header is compiled only where generate.cpp is - the strata target: the CUDA and HIP
// builds behind the engine's compat guards and the Metal build (metal_compat providing the names), which is
// why the .cpp joins the GPU gate beside strata_prefill and the Metal host list seats it too.
//
// What moved, in the region's order: sync_stages (the ConvSyncScope + device_sync over the stages), read (the
// read thread's first-time state - checkpoint_restore / session_zero + cudaStreamSynchronize / the drafter's
// kv_restore + set_prompt_len / the yarn rows - with its nested run lambda, and the root / message / turn
// checkpoint sections), deeper (the cancelled read's deepest-checkpoint pick) and the region's five read-beat
// statics - adm_multi, br_max, br_fast, br_chunk, br_dec_windows - as first-call accessors (the unit-13
// stage_room pattern: the same value the main()-level static read, read on the first call instead of when
// main()'s flow passed the declaration; nothing protocol-visible runs between the two points).  The region's
// three env reads (SAGUARO_SLOT_ADMIT_MULTI, SAGUARO_BATCH_READS_CHUNK, SAGUARO_BATCH_READS_DECODE_WINDOWS)
// move with the statics into the .cpp under src/ (the map's C5 rule: the tools suite scans src/ only).
//
// The seam (disclosed, REPORT-p4-unit-19.md): the map's R71 line range spans the tail of main()'s adm_read
// lambda.  The admission's own tail - the reader thread, the pump loop, the cancel / refusal handling, the
// slot settle and the AdmEnd returns - stays in generate.cpp: it returns main()'s local AdmEnd enum, writes
// main()'s local BSlot (sl = BSlot{}), and calls the admission-local end_slot / keep_where_stopped /
// pipe_drain / pump lambdas - R51 / R67 / R70's territory, which this unit must not touch.  What moves is
// what the map's ReadRunState names: the four lambdas and the five statics.  generate.cpp builds the state
// where the lambdas were and calls through; the references see every later mutation, as the capture did.
//
// The moved lambdas captured main()'s locals by [&]; the explicit state struct below is what the move carries
// (the unit-5/6/7/12 pattern).  AdmJob, BSlot and GpuStage are generate.cpp's main-local types, so - as
// strata/sched's GroupPolicy does for Options and strata/exec's SplitSearchState for GpuStage's dev - the
// struct carries the job's fields and the slot's checks vector by reference, the stage's dev through one
// callable (the unit-13 stage_dev seam: the type stays in generate.cpp until the map's model/+experts/+exec
// split moves it; the read reads only each stage's dev), and the generate.cpp-local readers the bodies call
// (grid_collect, imgs_below, yarn_move, yarn_trim, stage_stream) as callables.  The bodies' statements, order
// and arguments are the moved ones; only the capture reads go through the struct (REPORT-p4-unit-19.md lists
// every rewritten line).
//
// Device-coupled, like the code it moved from: the map's dev=18 - but every hit is a host-side sync
// (device_sync, cudaStreamSynchronize, the OnDevice wraps, stage_stream's cudaStream_t); zero <<< in the
// region, no kernel launch.  The G0 on CUDA/HIP after the move (placement/behavior identity, the unit-13
// pattern) is the manager's.  The header carries the CUDA type below; everything else stays library-free by
// forward declaration, as saguaro_qfn/sched/group_policy.hpp's ExpertPool one does.
#pragma once

#include <cuda_runtime.h>   // cudaStream_t (the state's stage_stream callable's return - unit 10's precedent)

#include "../conv/checkpoint.hpp"   // strata::conv::ConvStreams / ConvCheckpoint / ConvSyncScope / ImgKey (the ../ shape, as checkpoint.hpp's own; also the SessionState / QsaState / ModelGeometry declarations below ride its include chain)

#include <atomic>     // std::atomic (the state's adm_stop)
#include <cstddef>    // size_t (the state's n_st / stage_count)
#include <cstdint>    // int64_t (the state's job fields)
#include <functional> // std::function (the state's six callables)
#include <memory>     // std::unique_ptr (the state's bslot_ss)
#include <string>     // std::string (read's err)
#include <vector>     // std::vector (the state's references)

namespace strata::core { class MtpDrafter; }   // (the state carries the drafter pointer; the forward declaration keeps this header free of mtp.hpp, as chunk_plan.hpp's ExpertCache one does)
namespace strata::prefill { class Prefill; }   // (the state carries stage 0's prompt path by reference; its methods are called in the .cpp, which includes prefill.hpp)

namespace strata::sched {

/// The explicit state for the moved ReadPipeline: the slot's sessions and the stages it reads through, the job's
/// fields, the drafter, the writers, the read-beat state and the generate.cpp-local readers - built in main()'s
/// adm_read where the region's lambdas were; the references bind the same locals the [&] captures had, seeing
/// every later write, as the capture did.
struct ReadRunState {
    // the slot's sessions and the geometry / prompt path / drafter the read runs over
    const std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss;   ///< the slot sessions, per stage (R31's block: bslot_ss[k][b])
    const int& b;                       ///< adm_read's slot index (j.r.slot)
    const int64_t& n;                   ///< the prompt's token count (j.n)
    const strata::core::ModelGeometry& g;              ///< the loaded shape (the checkpoint save/restore + session_zero's geometry)
    strata::prefill::Prefill& sp;       ///< stage 0's prompt path (run's plan_chunk / force_chunk / run / stopped_at / chunk / stage_count)
    strata::core::MtpDrafter* const& dr;               ///< (--batch-mtp) the slot drafter (null: none); the read restores its K/V below `resume`
    const bool& yarn_rows;              ///< SAGUARO_YARN_ELASTIC: the level adm_prepare decided (the read's yarn arm's gate)
    const std::vector<int64_t>& ids;    ///< the prompt's ids (j.r.ids): the ple_prev rows, run's tokens, deeper's match
    strata::conv::ConvStreams& writers; ///< the slot's writer streams (the ConvSyncScope's; slot_writers() at the seam)
    bool& paused;                       ///< the read's paused flag (a BSTOP or a stopped run; adm_read's tail reads it past the region)
    std::atomic<bool>& adm_stop;        ///< the BSTOP doorbell (run's before_run test)
    std::vector<strata::conv::ConvCheckpoint>& slot_checks;   ///< the slot's kept checkpoints (bs[b].checks: yarn_move scales them)
    int& adm_main_dev;                  ///< CUDA0's device (the OnDevice wraps' k == 0 arm; adm_run re-reads it per admission)
    const size_t& n_st;                 ///< (stages.size() + 1) the sessions the read walks

    // the job's fields (AdmJob is main-local - the struct carries the fields it reads or writes, as GroupPolicy
    // does for the Options ones; every one is the same object the [&] capture reached)
    bool& started;                      ///< j.started: the first-time state has run (the read's gate)
    const strata::conv::ConvCheckpoint*& ck;   ///< j.ck: the slot's checkpoint to restore before the first read (cleared after)
    int64_t& resume;                    ///< j.resume: where the read starts (the drafter's kv_restore point)
    int64_t& at;                        ///< j.at: where the read stands (run's boundary; the checkpoints' lengths)
    int64_t& read_end;                  ///< j.read_end: the prompt path's end (the loan's)
    int64_t& root_at;                   ///< j.root_at: the root checkpoint's position (#26; -1: none)
    int64_t& msg_at;                    ///< j.msg_at: the message boundary's position (-1: none)
    int64_t& turn_at;                   ///< j.turn_at: the turn boundary's position
    int& yarn_to;                       ///< j.yarn_to: the YaRN level the plain arm sets
    bool& yarn_mv;                      ///< j.yarn_mv: reached from plain at `resume` (yarn_move's arm)
    strata::conv::ConvCheckpoint& root_ck;   ///< j.root_ck: the saved root checkpoint
    strata::conv::ConvCheckpoint& msg_ck;    ///< j.msg_ck: the saved message checkpoint
    strata::conv::ConvCheckpoint& turn_ck;   ///< j.turn_ck: the saved turn checkpoint
    bool& have_root;                    ///< j.have_root: root_ck holds
    bool& have_msg;                     ///< j.have_msg: msg_ck holds
    bool& have_ck;                      ///< j.have_ck: turn_ck holds
    const std::vector<strata::conv::ImgKey>& imgs;   ///< j.imgs: the read's picture keys (the checkpoints' imgs picks)
    // kept-read-plan-141: the chunk plans of the read's segments.  keep_plan: the plan the slot kept at the read's
    // stop (adm_prepare's pickup) - run() reads on in its chunks while the read stands in the segment it was
    // planned in, and spends it when that segment is read (a stop inside it keeps it for the next run).  seg_plan:
    // the plan run() makes for the segment it reads - keep_stopped_read keeps it in the slot when a stop keeps the
    // read, so the read's next BGEN goes on with the same chunks.
    strata::conv::ConvCheckpoint::PromptPlan& keep_plan;   ///< j.keep_plan: the plan the slot kept (run's verdict)
    strata::conv::ConvCheckpoint::PromptPlan& seg_plan;    ///< j.seg_plan: the plan run() makes for its segment

    // the value the region reads once and the callables it reaches through (never reassigned - the copies call
    // the same code the captures called)
    size_t stage_count;                 ///< (size_t) stages.size(): deeper's stage-parts test (the GpuStage vector stays in generate.cpp)
    std::function<int(size_t)> stage_dev;                 ///< stages[i]->dev: the GpuStage barrier's one field the read reads (the unit-13 seam)
    std::function<cudaStream_t(size_t)> stage_stream;     ///< stage_stream(k): the stage's stream (session_zero + cudaStreamSynchronize)
    std::function<void()> grid_collect;                   ///< grid_collect(): the SAGUARO_SLOT_GRID parts' assembly (run's after-each step)
    std::function<std::vector<strata::conv::ImgKey>(const std::vector<strata::conv::ImgKey>&, int64_t)> imgs_below;   ///< imgs_below(all, L): the pictures' keys below L
    std::function<bool(const std::vector<strata::core::SessionState*>&, const strata::core::QsaState*, int64_t, std::vector<strata::conv::ConvCheckpoint>*, const char*, std::string&)> yarn_move;   ///< yarn_move: the conversation's K/V to YaRN (the read's yarn arm; the lambda's defaulted seventh parameter stays defaulted at its own seat)
    std::function<void()> yarn_trim;                      ///< yarn_trim(): the YaRN rows back to the budget (the plain arm's tail)
    int64_t turn_chunk = 0;             ///< SAGUARO_READ_TURNS: this leg's chunk while a slot decodes (0: the read's own)
};

/// The stages' device sync over the read's writers (the map's sync_stages): one ConvSyncScope + device_sync per
/// session, CUDA0's device for the first.  The moved lambda's body, verbatim modulo the state reads; false when
/// a sync failed.  On the read's thread, and on adm_read's once it has ended (the cancelled / refused arms call
/// it through).
bool sync_stages(ReadRunState& st);

/// The read thread's read (the map's read): (first time) the slot's state to `resume` - its checkpoint restored
/// as it is, or zeroed - then the drafter's K/V, then the yarn rows; then the prompt from where it stands to the
/// turn boundary through the nested run lambda, saving the root / message / turn checkpoints (the #26 / message-
/// boundary / turn arms) with a sync_stages + ConvSyncScope before each.  The moved lambda's body, verbatim
/// modulo the state reads; false on an error, with `err` the reason.
bool read(ReadRunState& st, std::string& err);

/// The cancelled read's deepest-checkpoint pick (the map's deeper): the deepest checkpoint at or below the read's
/// `at` whose tokens the prompt's ids match goes into `land` (null when none).  The moved lambda's body, verbatim
/// modulo the state reads; adm_read's cancelled-read arm calls it over the slot's, the grid's and the job's own
/// checkpoints.
void deeper(const ReadRunState& st, const strata::conv::ConvCheckpoint*& land, const strata::conv::ConvCheckpoint& c);

// The region's five read-beat statics, as accessors - the first call reads what the main()-level static read
// (the unit-13 stage_room pattern), so the value is the same and the reads land in this .cpp under src/ (the
// map's C5 rule).  generate.cpp's remaining consumers (the read-beat gate and the multi-admission's loan sizing,
// R72/R73's territory) call through.

/// SAGUARO_SLOT_ADMIT_MULTI: the admissions' reads go through the prompt path's queue (the moved static's body,
/// verbatim).
bool adm_multi();

/// SAGUARO_BATCH_READS (with SAGUARO_SLOT_ADMIT_MULTI) / SAGUARO_BATCH_READS_MAX's resolution, the two sayings
/// and the bl33 --repeatable gate (the moved static's body, verbatim; its adm_multi read is the accessor's).
int br_max();

/// The FAST read's token cap (the moved static's body, verbatim; br_max through the accessor).
int64_t br_fast();

/// SAGUARO_BATCH_READS_CHUNK: the reads' loan sized for N-token shared chunks (the moved static's body, verbatim).
int64_t br_chunk();

/// SAGUARO_BATCH_READS_DECODE_WINDOWS: the decode-turns windows beside the reads (the moved static's body,
/// verbatim; br_max through the accessor).
int br_dec_windows();

}  // namespace strata::sched
