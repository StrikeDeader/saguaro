// include/saguaro_qfn/conv/session_identity.hpp - the session identity, the ckpt-usage counters and the park/spill
// preflight that lived in generate.cpp's main() (P4 item 1's fourteenth unit: PLAN-p4-unit-14; the map's R41 -
// conv/'s second slice, M7's): session_identity (the model/config fingerprints - the sdir/model_fp/config_fp pair),
// the CkptUsage counters + ckpt_use (the one-line-per-checkpoint-use stderr + the counters), ParkFrom/park_ss/
// park_draft, disk_checks_of (the spread set + the SAVE preflight, with its nested state_of and admit lambdas) and
// the CK_* kinds.  Moved from engines/qfn/src/program/generate.cpp (ref/REPORT-p4-split-map-3.md section 7.2's
// Unit 14); generate.cpp includes this and calls through.
//
// The moved lambdas captured main()'s locals by [&]; the explicit state struct below is what the move carries (the
// unit-5/6/7/12/13 pattern): Options is a generate.cpp file-local type, so the struct carries the Options fields the
// moved bodies read by reference, and the references see every later mutation, as the capture did.  GpuStage is
// generate.cpp's file-local, cuda-typed struct (the R17 barrier), so the region's two reads of stages ride in the
// struct as the unit-13 seam: the stage_ss callable (stages[i]->ss) and the n_stages value ((size_t) stages.size() -
// the vector is built once, before the state, and never resized after).  The region's own state moved with it - the
// model_fp/config_fp cache (the mutable halves), the CkptUsage counters and live_since are the struct's members, and
// the sites in main() that wrote them reach them through the state.
//
// The header stays device-free (the forward declarations keep it library-free, as saguaro_qfn/mem/chunk_plan.hpp's does).
// The .cpp is NOT CPU-only - disk_checks_of's state_of reads SessionState's qsa_alloc through
// conversation_snapshot.hpp, which reaches <cuda_runtime.h> via session.hpp (the unit-12 coupling) - so strata_conv
// joins the GPU gate beside strata_mem (engines/qfn/CMakeLists.txt) and the Metal build compiles the file under
// metal_compat (metal/CMakeLists.txt's host list).
//
// Behaviour identical by construction: the bodies are the moved ones, verbatim - the only rewrites are the state
// struct's capture reads (o.x -> st.x and the like), the five lambda signatures becoming free functions with the
// state as the first argument, and the one name collision the map's reference list forced: the state's `mtp` is the
// drafter (the map's "mtp"), so the Options --mtp path rides as `o_mtp` (REPORT-p4-unit-14.md lists every rewritten
// line).  The region's one env read (SAGUARO_KV_ROT, the config fingerprint's kv_rot) moved with the code into the
// .cpp under src/, as the map's C5 rule says.
#pragma once

#include "saguaro_qfn/core/conversation_cache.hpp"   // strata::core::ConversationImageKey / ConversationCheckpoint (the ImgKey / ConvCheckpoint aliases' sources; the header is CPU-only)

#include <chrono>      // std::chrono::steady_clock (Clock, CkptUsage's hour_at, live_since)
#include <cstddef>     // size_t (the state's stage_ss, n_stages)
#include <cstdint>     // int64_t / uint64_t (CkptUsage's counters, ckpt_use's parameters)
#include <functional>  // std::function (session_identity's next_file, the state's stage_ss)
#include <memory>      // std::unique_ptr (the state's bslot_ss / slot_mtp references)
#include <optional>    // std::optional (the state's model_fp / config_fp cache)
#include <string>      // std::string (session_identity's error out, the state's Options strings)
#include <vector>      // std::vector (ParkFrom, disk_checks_of's return, the state's references)

namespace strata::core {
struct ModelGeometry;
struct QsaState;
struct SessionFileIdentity;
struct SessionState;
class ExpertSource;
class MtpDrafter;
}   // (the state carries references to the geometry, the session, the expert source and the drafters, and
    // session_identity takes the identity out-param; the forward declarations keep this header device- and
    // library-free, as saguaro_qfn/mem/chunk_plan.hpp's does)

namespace strata::conv {

// generate.cpp keeps its own `using Clock` for the rest of the file; this is the moved type's, so the struct body
// stays verbatim (the saguaro_qfn/obs/batch_stall.hpp pattern).
using Clock = std::chrono::steady_clock;

// The conversation cache's two aliases the moved ParkFrom carries - the same aliases src/conv/checkpoint.hpp (unit
// 10) re-exports declares in this namespace; the same type, so the redeclaration is the same alias.
using ImgKey = strata::core::ConversationImageKey;
using ConvCheckpoint = strata::core::ConversationCheckpoint;

// ckpt-usage (Ken 12-07): WHEN and WHY the conversation checkpoints are used, from real use - cheap
// always-on counters, ONE line per checkpoint use (ckpt_use below) and one summary line per hour (park_tick's
// ckpt_summary).  NO behaviour change: the counters ride the serve thread's existing decisions, and the lines
// say what those decisions already did.  Serve-thread only (the request path, park_tick and the turn captures
// all run on it): plain counters, no atomics, no locks.  Use kinds: ram/disk - a parked conversation or a
// session file taken over, whole at its saved end (sub=live, the "(live)" case) or at one of its checkpoints
// (sub=first its shallowest - a new conversation sharing its start, the shared-first-prompt case; sub=deep a
// deeper one - a fork or a re-rendered tail); slot - a batch slot's state or its checkpoint (SAGUARO_SLOT_GRID
// / SAGUARO_SLOT_CKPT_MOVE); borrow - a checkpoint borrowed from a parked conversation that stays parked
// (two requests sharing its prefix); pin - the request key pin=N's shared-prefix checkpoint; chain - the
// session's own retained checkpoint (SAGUARO_CKPT_SPREAD / SLOT_GRID's) resumed in place; live - the running
// session continued (counted only: the ctx_source=gpu line already says it per request).  Each use says the
// gap from the conversation's end, the checkpoint's age and its source (RAM/VRAM/disk).  Written: park (a RAM
// cache park) and save (a session-file turn save or spill) - the checkpoints that land beyond the session;
// the spread checkpoints taken inside a read ride their park/save's bytes when they land.
struct CkptUsage {
    uint64_t use_live = 0;                          // the running session continued (counted, not lined)
    uint64_t use_ram = 0, use_disk = 0, use_slot = 0, use_borrow = 0, use_pin = 0, use_chain = 0;
    uint64_t use_ram_live = 0, use_ram_first = 0, use_ram_deep = 0;
    uint64_t use_disk_live = 0, use_disk_first = 0, use_disk_deep = 0;
    uint64_t rewind = 0;                            // requests that rewound their own reply (own_rewind)
    uint64_t w_park = 0, w_park_bytes = 0;          // RAM cache parks: count, bytes
    uint64_t w_save = 0, w_save_bytes = 0;          // session-file writes (turn save / spill): count, bytes
    Clock::time_point hour_at{};                    // the summary's hour start (park_tick)
};

enum { CK_RAM, CK_DISK, CK_SLOT, CK_BORROW, CK_PIN, CK_CHAIN };

// what a park or a spill images: the main sessions' conversation (slot -1), or a --batch slot's (its sessions
// on every stage, bslot_ss; --session-dir saves it before the slot is overwritten)
struct ParkFrom {
    const std::vector<int32_t>& ids;
    const std::vector<ImgKey>& imgs;
    std::vector<ConvCheckpoint>& checks;
    bool cvec;
    uint64_t loop_key;   // the looped execution mode this conversation was read/run under (0: stock)
    int slot;
};

/// The explicit state for the moved region: the Options fields the bodies read, the main() locals they read, the
/// GpuStage barrier's two seams and the region's own state.  Built in main() where the region's lambdas were; the
/// references bind the same locals the [&] captures had, seeing every later mutation, as the capture did.
struct SessionIdentityState {
    // the Options fields the moved bodies read (Options is generate.cpp's file-local type - the struct carries the
    // fields, as strata/sched's GroupPolicy and strata/exec's SplitSearchState do)
    const std::vector<std::string>& native_shards;      ///< o.native_shards: the expert shards the fingerprint samples
    const std::vector<std::string>& native_dense_gguf;  ///< o.native_dense_gguf: the native dense projection shards
    const std::vector<std::string>& native_head_shards; ///< o.native_head_shards: the head's shards
    const std::string& embd_gguf;                       ///< o.embd_gguf: the embedding GGUF
    const std::string& ple_gguf;                        ///< o.ple_gguf: the PLE table's GGUF
    const std::string& pack;                            ///< o.pack: the pack directory
    const std::string& o_mtp;                           ///< o.mtp: the --mtp GGUF or directory (o_mtp: the state's `mtp` is the drafter - the map's reference list)
    const int64_t& mtp_window;                          ///< o.mtp_window: the draft layer's window (-1: none)
    const std::string& kv;                              ///< o.kv: the K/V format
    const int64_t& max_context;                         ///< o.max_context: the session's max cells
    const int64_t& kv_resident;                         ///< o.kv_resident: the resident KV cells per QSA layer
    const bool& no_ple;                                 ///< o.no_ple
    const bool& native_bf16;                            ///< o.native_bf16
    const bool& native_bf16_extra;                      ///< o.native_bf16_extra
    const bool& native_ple_key;                         ///< o.native_ple_key
    const bool& native_moe_combine;                     ///< o.native_moe_combine
    const bool& native_gdn;                             ///< o.native_gdn
    const bool& native_flash_attn_short;                ///< o.native_flash_attn_short
    const bool& native_qsa_indexer;                     ///< o.native_qsa_indexer
    const bool& native_qsa;                             ///< o.native_qsa
    const bool& native_rope;                            ///< o.native_rope
    const bool& native_ple_postops;                     ///< o.native_ple_postops
    const bool& native_router;                          ///< o.native_router
    const bool& cpu_oracle_q8_0;                        ///< o.cpu_oracle_q8_0
    const bool& gr_fp32_activations;                    ///< o.gr_fp32_activations
    const bool& gr_native_mmvf;                         ///< o.gr_native_mmvf
    const std::string& native_preset;                   ///< o.native_preset: the preset's name (empty: none)
    const bool& shared_late;                            ///< o.shared_late
    const bool& keep_canonical;                         ///< o.keep_canonical
    const bool& no_fused_gr;                            ///< o.no_fused_gr
    const bool& no_fast_attn;                           ///< o.no_fast_attn
    const bool& no_fused_gdn;                           ///< o.no_fused_gdn
    const bool& no_fast_select;                         ///< o.no_fast_select
    const bool& vision;                                 ///< o.vision
    const int64_t& conversation_cache_min_free_mib;     ///< o.conversation_cache_min_free_mib: the SAVE preflight's floor

    // the main() locals the moved bodies read
    strata::core::ExpertSource* const& srcp;            ///< the expert source (null: none); its model_inputs() join the model fingerprint
    const uint64_t& cvec_digest;                        ///< the loaded control vector's digest (0: none)
    const std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss;   ///< the batch slots' sessions (park_ss's slot read)
    strata::core::SessionState& ss;                     ///< CUDA0's session state (park_ss's k 0)
    const std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp;   ///< the batch slots' drafters (park_draft's slot read)
    strata::core::MtpDrafter& mtp;                      ///< the main drafter (park_draft's no-batch-slot read)
    const bool& batch_mtp;                              ///< the resolved --batch-mtp (park_draft's gate)
    const strata::core::ModelGeometry& g;               ///< the loaded shape (state_of's size prices)

    // the GpuStage barrier's seams (GpuStage is generate.cpp's file-local, cuda-typed struct - the unit-13 pattern):
    // the region reads stages[i]->ss and stages.size(), nothing else
    std::function<strata::core::SessionState&(size_t)> stage_ss;   ///< stages[i]->ss: the stage i's session (i 0-based)
    size_t n_stages;                                    ///< (size_t) stages.size(): the layer split's stages after CUDA0

    // the region's own state, moved with it (the mutable halves): the fingerprint cache, the ckpt-usage counters and
    // the live conversation's stamp - main() reaches them through the state
    // Disk sessions: what a session file is bound to.  The model fingerprint samples every model input this
    // engine loaded, by role (conversation_file.hpp), once; the config fingerprint covers the RESOLVED settings
    // that change what the saved bytes mean - the rope (K is cached post-RoPE), the loaded control vector, the
    // K/V format and the arithmetic switches.  Sampling, seeds, draft tuning and the expert tier are not in it.
    std::optional<uint64_t> model_fp{};                 ///< the model fingerprint's cache (session_identity fills it once)
    std::optional<uint64_t> config_fp{};                ///< the config fingerprint's cache (session_identity fills it once)
    uint64_t retired_fp = 0;                            ///< Metal: the config fingerprint of the saves before the position fix (0: none)
    CkptUsage ckpt_usage{};                             ///< the ckpt-usage counters (ckpt_use lines them, park_tick's ckpt_summary prints + resets them)
    Clock::time_point live_since{};                     ///< when `live` was last written (the chain/pin ages; epoch: unknown)
};

/// The session's model/config fingerprints: filled once each (the state's cache), then the
/// identity's two fields.  `next_file` announces each blocking fingerprint read as it starts.  The moved body,
/// verbatim modulo the capture reads.  The state is mutable here (and for ckpt_use): the region's own state - the
/// fingerprint cache, the ckpt-usage counters - is the struct's, and the writers fill it (the unit-13 pattern:
/// run_split_search takes its state mutable for the same reason).
bool session_identity(SessionIdentityState& st, strata::core::SessionFileIdentity& id, std::string& e,
                      const std::function<void()>& next_file);

// one line per checkpoint use (stderr, like the conversation cache's own lines): the kind, the sub, the
// resume position, the source conversation's end, the gap, the checkpoint's age, the source, the entry's
// serial (the RAM parks) and whether this request rewound its own reply.  The counters ride the line.
void ckpt_use(SessionIdentityState& st, int kind, const char* sub, int64_t tokens, int64_t end, double age_s,
              const char* src, uint64_t serial, bool rewind);

strata::core::SessionState& park_ss(const SessionIdentityState& st, const ParkFrom& f, size_t k);   // k 0: stage 0, else stages[k - 1]

// a slot without its own drafter (no --batch-mtp) saves the main drafter's K/V in its place: drafts only
// propose, and it is what that conversation drafts with after copy_from_slot too
const strata::core::QsaState* park_draft(const SessionIdentityState& st, const ParkFrom& f);

// the checkpoints a session-dir write of `f` carries.  With SAGUARO_CKPT_SPREAD on: the whole SPREAD set
// (core::spread_keep's choice through session_checkpoint_indexes) - a conversation that reaches disk and is
// restored after a restart then re-reads at most ~the spacing wherever its client diverged, instead of the
// whole conversation again (Q11: the default turn-save/spill flow is what a --session-dir box restarts into).
// The spill is the low-RAM path and the set is ~T/spacing checkpoints (~118 MB each), so it is asked for
// through the same RAM preflight a SAVE runs; when the host cannot hold it the file still gets the knob-off
// pair - better than no file at all.  Knob off: the deepest checkpoint and its floor (the next deepest -
// in a slot the previous turn's end-of-prompt point, session_floor_checkpoint), with no preflight: a
// conversation that comes back from disk with an earlier turn's reasoning dropped from its history resumes
// at the floor instead of from 0.  An empty chain (a layer-split park holds its checkpoints in the split
// while it runs) writes none, as before.
std::vector<ConvCheckpoint> disk_checks_of(const SessionIdentityState& st, const ParkFrom& f, const char* who);

}  // namespace strata::conv