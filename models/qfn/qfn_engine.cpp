// models/qfn/qfn_engine.cpp - the QFN engine's library load entry (qfn-host-u1a-143, unit 1a): generate.cpp's
// main() argv -> settings -> env resolution (the old :1868-:3721) moved here verbatim, block for block, in
// the same order - the order of side effects and every read of a setting stay where they were (the M1/M2
// read-once-static lesson: a setting read at another time is a changed behaviour).  main() keeps the seat:
// it calls QfnEngine::load() and rebinds the locals the rest of it reads to the LoadState (the seat is at
// the head of generate.cpp's main()).
//
// WHAT MOVED WITH IT (verbatim, same guards): the three pre-main helpers only the moved span calls
// (hip_stamp_copies, prime_hw_queues, the two fatal-signal handlers) and a SplitDrive stub carrying the one
// constant the span reads (kMax).  The helpers the span calls that generate.cpp still calls after the span
// (usage, the facts probes, the plan helpers) stay defined in generate.cpp, in the named namespace
// strata::program::load - the declarations ride below (the P4 re-export pattern, in reverse: the declaration
// here, the definition there, the re-exports stand where the blocks stood).
//
// CPU-side note: this file is the engine's load entry - it is compiled into the strata (saguaro-qfn) target
// beside generate.cpp, CUDA / HIP / Metal alike (engines/qfn/cmake/qfn_host_sources.cmake's one list).

#include "qfn_engine.hpp"

#include "saguaro_qfn/core/mem_route.hpp"
#include "platform/mac/mac_memory.hpp"
#if defined(SAGUARO_GPU_METAL)
#include <sys/mman.h>
#include <string>
#include "../../engines/qfn/metal/src/engine/ctx_check.h"   // metal-ctx-check-1311: the load-time context check's pure arithmetic
#include "saguaro/mem/mac_pressure_mac.hpp"   // MU-2: the Mac pressure sampler's declaration (MU-3's adapter; __APPLE__-gated inside, empty elsewhere)
#include "saguaro_qfn/core/step.hpp"   // MU-6a: the Step interface (model_step) the rewired seam calls through
namespace strata::metal_engine {
bool window_kv_room(int64_t want, int64_t* room, std::string& why);
bool window_ctx_figures(CtxFigures& f);   // metal-ctx-check-1311: the window's unified-memory figures
// MU-2 (PLAN-mu-2-mac-drain): the arena's seams the unified drain acts through (window.cpp)
uint64_t window_arena_give(uint64_t want);   // the arena gives back (give_way by_size); the bytes freed
uint64_t window_arena_grow(uint64_t room);   // the arena grows back within room (pressure_regrow_fits bounds it)
uint64_t window_unified_used();              // the engine's unified-pool bytes in use (the Mac sampler's pool_used)
uint64_t window_unified_free();              // the room under the footprint cap (the unified Broker's free bytes, D-046)
uint64_t window_arena_given();               // MU-2 (the P3 exit): the arena's bytes given back now
uint64_t window_arena_regrow_room();         // MU-2: the room a regrow may take now (pressure_regrow_fits' bound)
void window_step_facts(double* decode_s, double* prefill_s, uint64_t* stalls);   // the P3 exit: /metrics' step facts
bool window_mem_report(std::string& mem, int64_t* gap, std::string& line, uint64_t* seq);   // MU-1: the ledger vs phys_footprint
}
namespace strata::core { struct SessionState; }
namespace strata::metal_engine {   // 1.3.11: an idle conversation's K/V gives way (window.cpp)
bool window_kv_short(const strata::core::SessionState* ss, int64_t want, std::string& why);
bool window_kv_holds(const strata::core::SessionState* ss);
uint64_t window_kv_give(const strata::core::SessionState* ss);
void window_kv_take(const strata::core::SessionState* ss, int64_t cells);
}
#endif
#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/logit_bias.hpp"
// src/program/generate.cpp - P2.S6: `strata generate`.
//
// THE DRIVER, and the first program in this project that answers a question.  Everything below it is a
// component; this is the thing that composes them into a token:
//
//     embed_row(token)  ->  48 captured layer graphs (the CPU expert pool behind the doorbell)  ->
//     lm_head(R)        ->  sample        ->  embed_row(next)  ->  ...
//
// WHAT IT IS NOT.  There is no tokenizer here.  `pack/full/tokenizer/` and `tools/strata_tokenizer.py` exist,
// and a C++ BPE is Phase 1's deliverable rather than this program's, so the prompt arrives as IDS via
// `--tokens`.  That is not a placeholder: it is exactly what Gate C1 needs, because C1 compares logits against
// llama.cpp on the SAME ids, and a tokenizer on only one side of that comparison is a second variable.
//
// AND IT IS PHASE 2, so hit rate is `h = 0` and the number it prints is slow on purpose
// (`phase-2-correct-engine.md:5-9`).  What it is FOR is the honest tok/s figure and the logit dump.

#include "saguaro_qfn/platform/memory.hpp"
#include "saguaro_qfn/platform/numa.hpp"
#include "saguaro_qfn/platform/protocol_out.hpp"   // (PLAN-p1-stdout-swap: the protocol fd - stdout carries only protocol lines)
#include "saguaro_qfn/program/turbo_skip.hpp"
#include "saguaro_qfn/turbo/registry.hpp"   // (P4 item 1's second unit: the turbo registry - the map's R12 - moved to saguaro_qfn/turbo/)
#include "saguaro_qfn/sched/group_policy.hpp"   // (P4 item 1's third unit: the batch-group policy - the map's R31 pure half - moved to saguaro_qfn/sched/)
#include "saguaro_qfn/platform/host_telemetry.hpp"   // (P4 item 1's eighth unit: the host-memory telemetry + the disk/IO probes - the map's R18 + R19 - moved to saguaro_qfn/platform/)
#include "saguaro_qfn/obs/batch_stall.hpp"   // (P4 item 1's ninth unit: the batch stall detector + the stall report + the adaptive-tier readers - the map's R08 + R21's obs half - moved to saguaro_qfn/obs/)
#include "saguaro_qfn/model/control_vectors.hpp"   // (P4 item 1's eleventh unit: the control vector loader - the map's R24 - moved to saguaro_qfn/model/)
#include "saguaro_qfn/mem/chunk_plan.hpp"   // (P4 item 1's twelfth unit: the chunk plan - the map's R35 - moved to saguaro_qfn/mem/)
#include "saguaro_qfn/exec/split_search.hpp"   // (P4 item 1's thirteenth unit: the layer split's search - the map's R30 - moved to saguaro_qfn/exec/)
#include "saguaro_qfn/conv/session_identity.hpp"   // (P4 item 1's fourteenth unit: the session identity + the ckpt-usage counters + the park/spill preflight - the map's R41 - moved to saguaro_qfn/conv/)
#include "saguaro_qfn/exec/stage_serve.hpp"   // (P4 item 1's seventeenth unit: the stage serve threads - the map's R16 - moved to saguaro_qfn/exec/)
#include "saguaro_qfn/serve/admission_parse.hpp"   // (P4 item 1's fifteenth unit: the admission line parse - the map's R67 - moved to saguaro_qfn/serve/)
#include "saguaro_qfn/core/arch_defaults.hpp"
#include "saguaro_qfn/core/nv_defaults.hpp"
#include "saguaro_qfn/core/pcie_fast_link.hpp"
#include "saguaro_qfn/kernels/rope.hpp"
#include "saguaro_qfn/kernels/gfx_arch.hpp"
#include "saguaro_qfn/core/batch_telemetry.hpp"
#include "saguaro_qfn/core/dma_batch.hpp"
#include "saguaro_qfn/core/device.hpp"
#include "saguaro_qfn/core/device_error.hpp"
#include "saguaro_qfn/core/host_ring.hpp"
#include "saguaro_qfn/core/host_residency.hpp"   // MU-7: the residency declaration's host branches (carve, weight-upload staging)
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/core/devnotes.hpp"
#include "saguaro_qfn/core/vmm.hpp"
#include "saguaro/mem/binding.hpp"          // p3-binding-probe: the K/V binding probe's selection (ARCH 5.5, PERF-7)
#include "saguaro/mem/binding_selftest.hpp"  // p3-binding-probe: the load probe the per-device binding line calls
#include "saguaro_qfn/core/remote_expert_opt.hpp"
#include "saguaro_qfn/core/expert_cache.hpp"
#include "saguaro_qfn/core/residency_report.hpp"   // S3 (a): SAGUARO_QFN_RESIDENCY, the VRAM breakdown in expert slots
#include "saguaro_qfn/core/cold_quant_plan.hpp"    // S3 (c): SAGUARO_QFN_COLD_QUANT, the mixed-precision residency plan
#include "saguaro_qfn/core/conversation_snapshot.hpp"
#include "saguaro_qfn/core/conversation_file.hpp"
#include "saguaro_qfn/core/session_save_reclaim.hpp"
#include "saguaro_qfn/core/session_dir.hpp"
#include "saguaro_qfn/core/conversation_memory.hpp"
#include "saguaro_qfn/core/park_policy.hpp"
#include "saguaro_qfn/core/park_numa.hpp"   // X3: SAGUARO_PARK_NUMA - parked 16 MiB segments land on the parking thread's node
#include "saguaro_qfn/core/ram_giveback_policy.hpp"   // P125y: expert RAM tier first, conversations second, grow back calm
#include "saguaro_qfn/core/ple_auto.hpp"   // PLAN-ple-disk-stalls item 1: --ple-io auto's decision (the pure rule)
#include "saguaro_qfn/core/park_release.hpp"
#include "../../engines/qfn/src/core/conversation_copy.hpp"   // (PLAN-p125k: the narrowed park/restore wait, `narrow_sync`)
#include "saguaro_qfn/core/idle_host_ram.hpp"   // the RAM given back before any other
#include "saguaro_qfn/core/resident_policy.hpp"
#include "saguaro_qfn/core/vram_policy.hpp"
#include "saguaro_qfn/core/vram_giveway.hpp"   // qe4: the VRAM give-way when another process takes the card
#include "saguaro_qfn/core/kv_elastic_vram.hpp"   // PLAN-kv-elastic-vram: the resident K/V as the elastic pool's lowest-priority borrower
#include "saguaro_qfn/core/kv_ctx_guarantee.hpp"  // paul-kv-180k (CTX-3): the configured context's K/V guaranteed at load
#include "saguaro_qfn/core/host_grow_room.hpp"   // paul-oom-140b6: the grow's reserve, the tier registration, the host guarantee
#include "saguaro_qfn/core/settings_file.hpp"   // P3 (p3-engine-settings; CFG-1, CTX-7): --settings-file's reader
#include "saguaro_qfn/core/recorded_facts.hpp"  // gate-plan-precheck (Ken 12-19): --facts / --dump-facts's recorded facts
#include "saguaro_qfn/core/load_plan.hpp"       // p3-plan-at-load (CTX-3, CTX-3a, MEM-4, ERR-12): the plan at load's verdict, lines and constants
#include "saguaro_qfn/core/memory_modes.hpp"    // p3-memory-modes (1.4 P3 item 8; MEM-11, CTX-7, D-008, D-020, D-041): the memory modes' glue - the mode, the dedicated load's byte plan, the pin's verdict (ok -> dedicated; failed -> pin_failed: the load continues shared, D-041), the lines
#include "saguaro/mem/host_arena.hpp"      // p3-memory-modes (MEM-11 / ARCH 5.6): the dedicated step's all-at-load ensure_all (the arena itself is layer.cpp's host_arena())
#include "saguaro/platform/lock.hpp"       // p3-memory-modes (MEM-11, ARCH 5.7 "Host locking per OS"): the platform lock library - the mlock arena, the pin check's figures, the ERR-12 fix line
#include "saguaro_qfn/core/numa_place.hpp"      // p3-plan-at-load (CTX-3a): the card's NUMA node (device_numa_node)
#if defined(SAGUARO_GPU_METAL)
#include "platform/mac_facts.hpp"   // p3-plan-at-load (CTX-3a): the engine's own macOS keep-free (arena_keep), the Metal pool's OS allowance (MU-5: the rule moved here from engine/arena_budget.h)
#endif
#include "../../engines/qfn/src/program/overrides.hpp"   // PLAN-p3-conv-owned-kv item 2: SAGUARO_OVERRIDE's gates (CFG-2/CFG-3) - the one sanctioned read of the name
#include "../../engines/qfn/src/program/slot_binding.hpp"   // PLAN-p3-conv-owned-kv item 2: the K/V binding's verdict (PERF-7) + the binding=copy|remap override
#include "../../engines/qfn/src/program/grow_path.hpp"   // p3-pregrow-wiring: p3-grow-path's glue (GrowPath + the claim book + the broker) - the serve setup attaches the step's gate to the mem worker through it
#include "saguaro/mem/pregrow_wiring.hpp"   // p3-pregrow-wiring: the engine's ONE PregrowWiring's full type (the gate attaches to its worker; the step boundary drains it)
#include "saguaro_qfn/core/coupled_draft.hpp"
#include "saguaro_qfn/core/expert_source.hpp"
#include "saguaro_qfn/core/foresight_swap.hpp"
#include "saguaro_qfn/core/qfn_prefetch.hpp"
#include "saguaro_qfn/core/pinned.hpp"
#include "saguaro_qfn/platform/gpu_numa.hpp"
#include "saguaro_qfn/platform/numa.hpp"
#include "saguaro_qfn/platform/numa_cpus.hpp"
#include "saguaro_qfn/core/pin_budget.hpp"
#include "saguaro_qfn/core/uma_cache.hpp"
#include "saguaro_qfn/core/remote_experts.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/peer_experts.hpp"
#include "saguaro_qfn/core/read_backing.hpp"
#include "saguaro_qfn/core/slot_give_guard.hpp"
#include "../../engines/qfn/src/program/evict_experts.hpp"   // p3-evict-experts (MEM-7 rank 7/5): the expert give-way as saguaro::mem::Evictables - give_body / take_back's mechanism, moved out of main()
#include "saguaro/mem/broker.hpp"    // p3-foreign-pressure (MEM-9): the serve loop's Broker - external_pressure / regrow over the compiled table
#include "saguaro/mem/host_signals.hpp"  // rocm-pressure-swap: pswpout + amdgpu GTT readers for the `pressure` thread
#include "saguaro/mem/pressure.hpp"  // p3-foreign-pressure: the `pressure` thread (ARCH 2.1) - foreign-use samples, posts PressureRequests
#include "saguaro/mem/unified_drain.hpp"  // MU-2 (PLAN-mu-2-mac-drain): the arena as the table's rank-7 Evictable on unified + the gated drain
#include "saguaro_qfn/core/layer.hpp"
#include "saguaro_qfn/core/layout.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/core/slot_sizing.hpp"
#include "saguaro_qfn/core/weights.hpp"
#include "saguaro_qfn/kernels/gfx_arch.hpp"
#include "saguaro_qfn/kernels/rdna_mall.hpp"
#include "saguaro_qfn/kernels/cpu/expert.hpp"
#include "saguaro_qfn/kernels/cpu/pool.hpp"
#include "saguaro_qfn/platform/aux_cpus.hpp"
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"
#include "saguaro_qfn/kernels/cpu/hadamard.hpp"
#include "saguaro_qfn/kernels/ngram.hpp"
#include "saguaro_qfn/kernels/iq_kernels.hpp"
#include "saguaro_qfn/kernels/native_mmvq.hpp"
#include "saguaro_qfn/kernels/grid_pad.hpp"   // SAGUARO_GRID_PAD's startup line (grid_pad_on)
#include "saguaro_qfn/kernels/s2_expert_grouped.hpp"
#include "saguaro_qfn/kernels/sampler.hpp"
#include "saguaro_qfn/kernels/verify_kernels.hpp"
#include "saguaro_qfn/kernels/elementwise.hpp"
#include "saguaro_qfn/kernels/shared_expert.hpp"
#include "saguaro_qfn/kernels/native_moe.hpp"
#include "saguaro_qfn/kernels/native_gdn.hpp"
#include "saguaro_qfn/kernels/native_router.hpp"
#include "saguaro_qfn/kernels/native_qsa.hpp"
#include "saguaro_qfn/kernels/native_qsa_indexer.hpp"
#include "saguaro_qfn/kernels/native_rope.hpp"
#include "saguaro_qfn/kernels/mrope.hpp"
#include "saguaro_qfn/kernels/kv_q4.hpp"
#include "saguaro_qfn/kernels/qsa.hpp"
#include "saguaro_qfn/core/native_head.hpp"
#include "saguaro_qfn/core/route_window.hpp"
#include "saguaro_qfn/core/verify.hpp"
#include "saguaro_qfn/core/mtp.hpp"
#include "saguaro_qfn/core/mtp_pass.hpp"
#include "saguaro_qfn/core/mtp_reserve.hpp"
#if defined(SAGUARO_HAVE_DFLASH2)
#include "saguaro_qfn/core/dflash2.hpp"
#include "saguaro_qfn/core/dmtp.hpp"
#include "saguaro_qfn/core/draft_cap.hpp"
#endif
#include "saguaro_qfn/prefill/prefill.hpp"
#include "saguaro_qfn/prefill/gemm.hpp"
#include "../../engines/qfn/src/prefill/wmma_gemm.h"   // SAGUARO_WMMA_GEMM's startup line (strata_wmma_gemm_status)
#include "saguaro_qfn/prefill/gemm_autotune.hpp"
#include "saguaro_qfn/prefill/tap_split.hpp"   // PLAN-bl36: which stage of a layer split captures which tap row
#if defined(SAGUARO_PREFILL_MMQ)
#include "saguaro_qfn/prefill/moe_mmq.hpp"
#endif
#include "saguaro_qfn/core/native_dense.hpp"
#include "saguaro_qfn/program/batch_read.hpp"
#include "saguaro_qfn/program/read_turns.hpp"  // SAGUARO_READ_TURNS: a read and the answers take turns where the slots wait for reads
#include "saguaro_qfn/program/read_stop.hpp"   // layer-pause-reuse-zero: a stopped slot read keeps every token it read
#include "saguaro_qfn/program/kept_plan.hpp"   // kept-read-plan-141: a read kept in its slot goes on with the same chunk plan
#include "saguaro_qfn/program/batch_gate.hpp"
#include "saguaro_qfn/program/slot_persist.hpp"
#include "saguaro_qfn/program/session_opts.hpp"
#include "saguaro_qfn/program/stage_cores.hpp"
#include "saguaro_qfn/program/logits_selection.hpp"
#include "saguaro_qfn/program/conv_cache.hpp"
#include "saguaro_qfn/program/slot_idle.hpp"
#include "saguaro_qfn/program/slot_budget_order.hpp"   // PLAN-p40-slot-budget-order: the give decision the load-time budget shrink waits on
#include "saguaro_qfn/program/idle_reclaim.hpp"
#include "saguaro_qfn/program/vram_park_pick.hpp"   // q1-rc3-fixes: the admission's own slot gives way (one owner)
#include "saguaro_qfn/program/host_give_wait.hpp"   // hang-2111 follow-up 1: the host K/V give-way waits for a queued request
#include "../../engines/qfn/src/program/evict_conversations.hpp"   // p3-evict-conversations: MEM-7's ranks (1)/(3)/(6) for the conversations' evictables
#include "../../engines/qfn/src/program/evict_ple_cache.hpp"   // p3-evict-ple-pagecache: the PLE rows (rank 4) + the weight page cache (rank 2) as Evictables; evict_registry() hands them to the Broker
#include "../../engines/qfn/src/program/admit_room.hpp"
#include "../../engines/qfn/src/program/slot_fit_card.hpp"   // q1-fix-140b4-pair: one card's slot fit (the floor give) + the admission's device ask
#include "../../engines/qfn/src/program/grow_path.hpp"   // p3-grow-path (PLAN steps 2-4): the glue - ClaimBook + Broker + the slot-fit decision, wired into slot_admit_fit / slot_grow_or_end
#include "../../engines/qfn/src/program/slot_regrow.hpp"   // batch-slots-regrow (PLAN-batch-slots-regrow): the owed-slot book - a --batch that placed fewer slots at load than it asked for places the rest late, as the memory frees (mangonel 12-20: 1 of 16 slots for 47 minutes)
#include "saguaro_qfn/program/grow_wait.hpp"   // a slot held for memory: its pace, the pump's group rule, the stuck clock
#include "saguaro_qfn/program/eidle_park.hpp"
#include "saguaro_qfn/program/split_rules.hpp"
#include "saguaro_qfn/program/vram_live.hpp"
#include "saguaro_qfn/prefill/share_rules.hpp"
#include "saguaro_qfn/platform/host_limits.hpp"
#include "saguaro_qfn/program/split_ring.hpp"
#include "saguaro_qfn/program/short_reads.hpp"
#include "saguaro_qfn/program/prefill_plan.hpp"
#include "saguaro_qfn/program/draft_kv_plan.hpp"
#include "saguaro_qfn/program/message_boundary.hpp"
#include "saguaro_qfn/program/root_boundary.hpp"   // Strata #9729: the system-prompt root's leading-run end
#include "saguaro_qfn/program/read_progress.hpp"
#include "saguaro_qfn/program/tier_stats.hpp"
#include "saguaro_qfn/program/slot_grid.hpp"
#include "saguaro_qfn/spec/draft_glue.hpp"
#include "saguaro_qfn/spec/draft_policy.hpp"
#include "saguaro_qfn/spec/draft_source.hpp"
#include "saguaro_qfn/spec/suffix_copy.hpp"
#include "saguaro_qfn/spec/suffix_drafter.hpp"
#include "saguaro_qfn/spec/spec_start.hpp"
#include "saguaro_qfn/program/batch_groups.hpp"
#include "saguaro_qfn/program/window_plan.hpp"
#include "saguaro_qfn/program/vlen_loan.hpp"
#include "saguaro_qfn/program/vlen_pause.hpp"
#include "saguaro_qfn/program/vlen_preempt.hpp"
#include "saguaro_qfn/program/fast_lane.hpp"
#include "saguaro_qfn/program/stall_watch.hpp"   // PLAN-no-hard-stalls step 2: the batch stall detector's policy
#include "saguaro_qfn/program/admit_reuse.hpp"
#include "saguaro_qfn/program/conv_identity.hpp"   // PLAN-p5-conv-identity item 5: the engine's continuation identity and placement
#include "saguaro_qfn/program/admit_first.hpp"   // PLAN resume-first-1212: a returning turn's small read goes on its own
#include "saguaro_qfn/program/admit_queue.hpp"   // PLAN-solo-loop-removal step 2: the admission queue's marks (a picture's line stays queued)
#include "saguaro_qfn/program/admit_pics.hpp"   // GitHub #36: what a state a slot holds owes a picture request (place and key)
#include "saguaro_qfn/program/br_gate.hpp"
#include "saguaro_qfn/program/repeatable.hpp"
#include "saguaro_qfn/kernels/cvec.hpp"
#include "saguaro_qfn/kernels/loop_adapter.hpp"
#include "saguaro_qfn/core/progress.hpp"
#include "saguaro_qfn/core/async_log.hpp"   // qe2 idea 9: the engine's stderr never holds a step (SAGUARO_LOG_ASYNC)
#include "saguaro_qfn/core/device.hpp"
#include "saguaro_qfn/core/emulate.hpp"
#ifndef NOMINMAX
#define NOMINMAX   // gguf_reader.hpp includes windows.h
#endif
#include "saguaro_qfn/artifact/gguf_reader.hpp"
#include "saguaro_qfn/core/family_layout.hpp"
#include "saguaro_qfn/core/geometry_table.hpp"
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#include <io.h>
#else
#include <unistd.h>
#include <cerrno>
#include <sys/stat.h>
#if !defined(__APPLE__)   // major() / minor(): <sys/types.h> on macOS
#include <sys/sysmacros.h>
#endif
#endif

#include "../../engines/qfn/src/conv/checkpoint.hpp"   // (P4 item 1's tenth unit: the conversation checkpoint machinery - the map's M7 first slice, R22 - moved to src/conv/, the plan's path, beside the ../ includes above; CUDA-typed, so it sits with the <cuda_runtime.h> include, after the _WIN32 block above - its own <windows.h> include is then a no-op and the Windows order is unchanged)
#include "../../engines/qfn/src/conv/yarn.hpp"   // (P4 item 1's eighteenth unit: the YaRN K/V-row machinery - the map's R59, M17 - moved to src/conv/, beside unit 10's header above; same CUDA-typed seat, same reasoning)
#include "../../engines/qfn/src/sched/read_run.hpp"   // (P4 item 1's nineteenth unit: the ReadPipeline's read/run - the map's R71 - moved to src/sched/, unit 10's precedent: CUDA-typed, so it sits with the ../ include above)
#include <cuda_runtime.h>
#include "saguaro_qfn/serve/read_beat.hpp"   // (P4 item 1's sixteenth unit: the fast-lane read + the decode-turn gate - the map's R72 - moved to saguaro_qfn/serve/; the header reaches ../conv/checkpoint.hpp, so this include sits with it - the Windows order above is unchanged)
#include "saguaro_qfn/config/options.hpp"   // (P4 split's M1, PLAN-p4-qfn-host-api step 1: the map's config/ leaf - R85's Options struct + R09's apply_repeatable + R13's parse_i64_list - moved to include/saguaro_qfn/config/; the fill points stay and the re-exports stand where the blocks stood.  CPU-safe, so it sits after the read_beat seat and the Windows order above is unchanged)
#include "saguaro_qfn/config/env.hpp"       // (R05's read-once env helpers, the same move; the env reads ride src/config/env.cpp - the map's C5)
#include "saguaro_qfn/platform/pcie_probe.hpp"      // (P4 split's M2, PLAN-p4-qfn-host-api step 2: the map's R25 - the PCIe/pool probes + PcieAuto + the warm-thread globals - moved to saguaro_qfn/platform/pcie_probe.{hpp,cpp}; the re-exports stand where the region stood.  Not CPU-only - the Metal build compiles the .cpp under metal_compat - so it sits after the M1 seats and the Windows order above is unchanged)
#include "saguaro_qfn/platform/numa_placement.hpp"  // (R86's placement half, the same move; the block's two state stay in main() and the numa_placement call stands where the block stood)
#include "saguaro_qfn/obs/token_phases.hpp"   // (P4 split's M3, PLAN-p4-qfn-obs step 1: the map's R34 obs half - the per-token term accumulators - moved to saguaro_qfn/obs/token_phases.hpp; the instance stands where the declaration stood and every site reads it through `token_phases.`)
#include "saguaro_qfn/obs/vram_report.hpp"    // (P4 split's M3, PLAN-p4-qfn-obs step 2: the map's R90 obs half - the load-time VRAM report - moved to saguaro_qfn/obs/vram_report.hpp; the call stands where the block stood.  Not CPU-only - the block's first statement is a cudaMemGetInfo - so the header sits with the GPU-gated seats; the strata_obs archive itself gains no source)
#include "saguaro_qfn/obs/batch_stats.hpp"    // (P4 split's M3, PLAN-p4-qfn-obs step 3: the map's R52 telemetry half - the BDONE tails + the Monitor's STAT line + the BSTAT window line - moved to saguaro_qfn/obs/batch_stats.hpp; the state is built where the lambdas were and the forwarding lambdas keep every call site verbatim)
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(SAGUARO_GPU_METAL)
namespace strata::metal_engine { void set_model_shard(const char* shard1); void stream_exit(); uint64_t ple_auto_window_bytes(); }   // metal/src/engine/window.cpp
#endif

#include <array>
#include <chrono>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#include <csignal>
#include <algorithm>
#include <memory>
#include <iostream>
#include <functional>
#include <future>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <random>
#include <mutex>
#include <optional>
#include <new>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <exception>
#include <stdexcept>
#include <string>
#include <set>
#include <vector>

#include <saguaro_qfn/core/guarded_waits.hpp>   // last: from here on a whole-device wait is checked (generate.cpp's :1867 seat moved with the code it guards)

using strata::config::host_vram_main_env;
using strata::config::elastic_slots_mode;
using strata::config::elastic_give_env;
using strata::config::elastic_slots_env;
using strata::config::elastic_idle_env;
using strata::config::elastic_idle_seconds;
using strata::config::elastic_idle_fast_seconds;
using strata::config::mtp_reserve_plan_env;
using strata::config::pipe_byield_nodrain_env;
using strata::config::ckpt_pool_env;
using strata::config::ckpt_threads_env;
using strata::config::slot_grid_buckets_env;
using strata::config::session_max_ckpt_count;
using strata::config::slot_ckpt_move_env;
using strata::config::slot_copy_batchsync_env;
using strata::config::Options;
using strata::config::apply_repeatable;
using strata::config::parse_i64_list;
using strata::platform::pcie_auto_split_ok;
using strata::platform::pcie_fast_link_enabled;
using strata::platform::decode_defaults_arch_ok;
using strata::platform::mtp_first_default_on;
using strata::platform::pcie_auto_fork_arch_ok;
using strata::platform::g_last_h2d_gbps;
using strata::platform::probe_pcie_h2d_gbps;
using strata::platform::pcie_frac_for_gbps;
using strata::platform::measure_pool_affinity;
using strata::platform::g_warm_thr;
using strata::platform::PcieAuto;

// The load-seat helpers: defined in generate.cpp under the same namespace (qfn-host-u1a-143 unit 1a moved
// the span that calls them; the helpers the rest of generate.cpp still calls after the span stay there).
// The declarations mirror the definitions' guards exactly.
namespace strata::program::load {
void usage();
#if !defined(SAGUARO_GPU_METAL)
std::vector<saguaro::mem::DeviceFact> probe_card_facts(const std::vector<int>& devices);
#endif
#if defined(__linux__)
uint64_t probe_ttm_pinned_limit();
#endif
void probe_host_facts(saguaro::mem::MachineFacts& facts);
#if defined(SAGUARO_GPU_METAL)
bool probe_metal_facts(saguaro::mem::MachineFacts& facts);
#endif
bool probe_recorded_facts(strata::core::RecordedFacts& rf, std::string& err);
saguaro::mem::PlanConfig plan_config_of(const strata::config::Options& o);
saguaro::mem::ModelDemand plan_demand(const strata::core::ModelGeometry& g, const strata::config::Options& o,
                                      uint64_t weights_must, uint64_t expert_bytes);
}  // namespace strata::program::load
using strata::program::load::usage;
using strata::program::load::plan_config_of;
using strata::program::load::plan_demand;
using strata::program::load::probe_host_facts;
using strata::program::load::probe_recorded_facts;
#if !defined(SAGUARO_GPU_METAL)
using strata::program::load::probe_card_facts;
#endif
#if defined(__linux__)
using strata::program::load::probe_ttm_pinned_limit;
#endif
#if defined(SAGUARO_GPU_METAL)
using strata::program::load::probe_metal_facts;
#endif

#if defined(__linux__)
#include <execinfo.h>
// 1.2.4-pre: a fatal signal prints the stack to stderr (the engine log) before the default action - a QFN engine
// maps 70-100+ GB of pinned host memory, too large for a core to finish before the server restarts it.  Resolve:
// addr2line -f -C -e saguaro-qfn <frame - (the address printed - nm saguaro-qfn saguaro_fatal_trace)>.  Debug aid,
// not a guarantee: backtrace() and snprintf are not formally async-signal-safe (only backtrace_symbols_fd is),
// there is no sigaltstack so a stack-overflow SIGSEGV prints nothing, and a handler that faults on an already
// corrupted stack dies by the kernel's hand - a missing or 3-frame trace means the stack itself was the damage.
static void saguaro_ring_trace(int) {
    // One raw write(2) per line: no stdio lock, no allocation, whole lines (the line formatting itself is
    // a snprintf, which no handler can promise is async-signal-safe - see host_ring.hpp). Engine keeps running.
    strata::core::host_ring::dump(stderr, 128);
}

static void saguaro_fatal_trace(int sig) {
    void* f[64];
    const int n = backtrace(f, 64);
    char head[160];
    const int len = std::snprintf(head, sizeof head, "saguaro: FATAL signal %d - stack (%d frames), saguaro_fatal_trace at %p:\n", sig, n,
                                  (void*) &saguaro_fatal_trace);
    // qe2 idea 9: past the async log's queue - the process is dying and the queue's threads may never run again, so
    // the trace goes to the fd stderr really is (2 unless SAGUARO_LOG_ASYNC put a pipe there).  Same for the frames.
    const int fd = strata::core::async_log_real_fd().load();
    if (len > 0) (void) !write(fd, head, (size_t) len);
    backtrace_symbols_fd(f, n, fd);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}
#endif

namespace saguaro::model::qfn {

namespace detail {
// The span's only read of generate.cpp's SplitDrive is its kMax (the layer split's stage ceiling,
// generate.cpp's SplitDrive::kMax = 8); the stub carries the same figure so the moved line stays verbatim.
// Owner: generate.cpp's SplitDrive (the full type rides there - it needs the file-local Drive).
struct SplitDrive {
    static constexpr int kMax = 8;
};
}  // namespace detail
using detail::SplitDrive;

namespace {
// AMD on Linux: copies carry a timestamp, kernels do not.  ROCm's runtime (7.1, rocvirtual.cpp ActiveSignal) reuses a
// stream's signals only past ones it marked done, and a plain copy that finished before anyone waited on it is never
// marked: from then on every command with a signal adds one for good (about 12 MB of RAM an answer).  A stamped copy
// is marked.  The runtime asks its tracer callback which kinds of command to stamp (0 = yes): copies (operation 1) only.
// SAGUARO_HIP_COPY_STAMP=0 turns it off; a profiler that registers its own callback later replaces this one.
void hip_stamp_copies() {
#if (defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)) && !defined(_WIN32)
    const char* e = std::getenv("SAGUARO_HIP_COPY_STAMP");
    if (e != nullptr && e[0] == '0') return;
    using Callback = int (*)(int domain, uint32_t operation, void* data);
    auto* reg = reinterpret_cast<void (*)(Callback)>(dlsym(RTLD_DEFAULT, "hipRegisterTracerCallback"));
    if (reg == nullptr) {
        std::fprintf(stderr, "saguaro: AMD: this ROCm has no tracer callback: the engine's RAM may grow with every answer\n");
        return;
    }
    reg([](int domain, uint32_t operation, void*) { return domain == 2 && operation == 1 ? 0 : 1; });
    std::fprintf(stderr, "saguaro: AMD: copies carry a timestamp, so ROCm reuses its signals\n");
#endif
}

#if defined(SAGUARO_USE_HIP) && !defined(SAGUARO_HIP_GFX906)
// The R9700 / RX 9000 "bimodal prompt speed" (0.2.0 known limit).  The runtime opens the process's hardware queues
// lazily, as the first stream of each kind is used, and the kernel's scheduler (MES) puts a queue on one of the
// card's compute pipes when the queue first gets work.  The loader threads reach their streams in a different order
// every start, so in about half of the starts the prompt path's two busy queues (the compute stream and the expert
// staging stream) landed on the SAME pipe: every one of the ~30,000 hand-offs of a prompt then waits for the pipe to
// switch queues, and a 4K prompt reads 13% slower (p620, 1,980 vs 2,290 tok/s).  Opening the queues here, one after
// the other on the main thread and before any other thread exists, makes the placement the same in every start (and
// it is the fast one).  Streams are destroyed again; the runtime keeps the queues.
//   Two queues are enough (R9700, "nn": 0 slow of 32 fresh starts, unprimed 10 of 32); five (nnnnh) fixed the starts too but cost
//   decode 2 to 3.6% and two expert slots, four normal ones did not even fix the starts.
//   SAGUARO_HIP_QUEUE_PRIME unset: gfx1200 / gfx1201 on Linux only, "nn" (not when GPU_MAX_HW_QUEUES is 1 or 2, #3480); "0": off; any other string is a spec
//   ('n' = a stream at the default priority, 'h' = at the highest) for experiments on other cards.
static void prime_hw_queues() {
    const char* env = std::getenv("SAGUARO_HIP_QUEUE_PRIME");
    if (env != nullptr && std::strcmp(env, "0") == 0) return;
    const char* pv = std::getenv("SAGUARO_PRIMARY_DEVICE");
    const int dev = pv != nullptr && std::atoi(pv) > 0 ? std::atoi(pv) : 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || dev >= n_dev) { (void) cudaGetLastError(); return; }
    const char* spec = env != nullptr && env[0] != 0 ? env : nullptr;
    if (spec == nullptr) {
#if defined(_WIN32)
        return;
#else
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || !strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName)) {
            (void) cudaGetLastError();
            return;
        }
        // #3480: with the runtime capped to two hardware queues (GPU_MAX_HW_QUEUES=1 or 2, the user's own setting) the two
        // primed queues are all of them: the high-priority draft stream and the side stream share them and a 4K prompt
        // reads 39% slower (RX 9060 XT, 681-753 against 1188-1238 tok/s).  Not primed then; a spec in
        // SAGUARO_HIP_QUEUE_PRIME still is.
        const char* cap = std::getenv("GPU_MAX_HW_QUEUES");
        if (cap != nullptr && std::atoi(cap) >= 1 && std::atoi(cap) <= 2) {
            std::fprintf(stderr, "saguaro generate: GPU queues not primed: GPU_MAX_HW_QUEUES=%s leaves none for the draft stream "
                                 "(SAGUARO_HIP_QUEUE_PRIME=nn primes them anyway)\n", cap);
            return;
        }
        spec = "nn";
#endif
    }
    if (dev != 0 && cudaSetDevice(dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    void* buf = nullptr;
    if (strata::mem_route::routed_cudaMalloc(&buf, 256) != cudaSuccess) { (void) cudaGetLastError(); return; }
    int lo = 0, hi = 0;
    const bool have_prio = hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess;
    std::vector<cudaStream_t> ss;
    for (const char* c = spec; *c != 0; ++c) {
        cudaStream_t s = nullptr;
        const bool ok = (*c == 'h' && have_prio) ? hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi) == hipSuccess
                                                 : cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
        if (!ok) continue;
        cudaMemsetAsync(buf, 0, 256, s);
        cudaStreamSynchronize(s);
        ss.push_back(s);
    }
    for (cudaStream_t s : ss) cudaStreamDestroy(s);
    (void) strata::mem_route::routed_cudaFree(buf);
    (void) cudaGetLastError();
    std::fprintf(stderr, "saguaro generate: opened %zu GPU queues in a fixed order (SAGUARO_HIP_QUEUE_PRIME=0 turns it off)\n", ss.size());
}
#endif
}  // namespace

int QfnEngine::load(int argc, char** argv) {
    if (const int rc = load_args(argc, argv); rc != 0 || !state_.args_done) return rc;
    // <next step>
    state_.loaded = true;
    return 0;
}

int QfnEngine::load_args(int argc, char** argv) {
    // **UNBUFFERED, BECAUSE THE INTERESTING OUTPUT IS THE OUTPUT BEFORE A CRASH.**  `stdout` redirected to a
    // pipe or a file is block-buffered, so a program that dies loses every line it had already printed - which
    // turns "it crashed at step 7" into "it crashed somewhere", and the difference is a debugging session.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // qe2 idea 9 (QEngine's QE_LOG_ASYNC, its issue #32 - a rate-limited journal stalled a tee and the stall
    // ended the process at a slot hand-off): from here the engine's stderr is a pipe into a bounded queue of
    // whole lines, and two threads carry the queue to the real stderr.  A log write copies a line and returns
    // however the reader is doing, so no GPU step ever waits on a stalled log reader; a full queue drops the
    // oldest line and says how many.  SAGUARO_LOG_ASYNC=0 is the synchronous stderr as before.  The protocol
    // is on stdout and never touches the queue; the exit paths flush (atexit, the watchdogs before their
    // abort, the _Exit sites beside their fflush) and a crash's own stack trace is written past the queue.
    strata::core::async_log_install();
#if defined(__linux__)
    for (int sig : {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL}) std::signal(sig, saguaro_fatal_trace);
    // P125z2: SIGUSR1 dumps the host-range ring (last 128 events: reserves, pins, unpins, bound failures) to
    // stderr. Serving with no fault never prints it; this is the on-the-spot match of a dmesg fault address
    // to the elastic range whose unpin sits between a pin and the fault. NOTE (review #16): installing a
    // handler replaces the process-terminating SIGUSR1 default, so an external supervisor that pings the engine
    // with SIGUSR1 as a liveness/death probe no longer sees it die from the signal - it now just prints the
    // ring and keeps running (intended: the ring dump is the point, and the engine's liveness is not SIGUSR1's
    // job). Send SIGTERM/SIGKILL to a supervisor that needs to stop it.
    std::signal(SIGUSR1, saguaro_ring_trace);
#endif
#if defined(SAGUARO_USE_HIP) && defined(_WIN32)
    {   // 0.2.1.2: hipblas / libhipblaslt / rocblas are delay-loaded (CMakeLists.txt) and live in <exe folder>\rocm\bin, which only the
        // launcher puts on PATH; make the folder part of this process's DLL search, so `strata.exe --version` run straight from the
        // package folder works.  The HIP runtime and the C++ runtime sit beside the exe and are found without it.
        wchar_t exe[MAX_PATH * 2] = {};
        const DWORD n = GetModuleFileNameW(nullptr, exe, (DWORD) (sizeof(exe) / sizeof(exe[0])));
        if (n > 0 && n < sizeof(exe) / sizeof(exe[0])) {
            std::wstring dir(exe, n);
            const size_t cut = dir.find_last_of(L"\\/");
            if (cut != std::wstring::npos) {
                dir.resize(cut);
                dir += L"\\rocm\\bin";
                if (GetFileAttributesW(dir.c_str()) != INVALID_FILE_ATTRIBUTES) SetDllDirectoryW(dir.c_str());
            }
        }
    }
#endif
    // `strata --version` / `-V` (also `strata generate --version`): the version and nothing else, before any GPU is touched
    for (int i = 1; i < argc && i < 3; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            strata::platform::protocol_printf("strata %s\n", STRATA_VERSION);
            return 0;
        }
        // `strata --families`: the GGUF architectures this build runs (setup asks before it installs one)
        if (std::strcmp(argv[i], "--families") == 0) {
            strata::platform::protocol_printf("qwen4exp\n");
            return 0;
        }
    }
    // The engine's first load line: the build stamp it was compiled from (PLAN-build-stamp-1310) - the digest
    // saguaro.py's build hashed this tree with, written to build/saguaro-qfn.stamp and shown in /health; --update
    // rebuilds the engine from a clean build dir when the tree's stamp is not this one.  "unknown": a build with no
    // saguaro.py handing it a stamp.
#ifndef SAGUARO_BUILD_STAMP
#define SAGUARO_BUILD_STAMP "unknown"
#endif
    std::fprintf(stderr, "saguaro: build stamp %s\n", SAGUARO_BUILD_STAMP);
    hip_stamp_copies();
#if (defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)) && !defined(_WIN32)
    // AMD, a file-backed arena (SAGUARO_ARENA_MMAP): ROCclr copies a pageable source of 1 MiB or more by locking its
    // pages in place (a GPU userptr), and keeps them - so every expert the VRAM fill copied from the mapped
    // experts.bin stayed resident, the release of the VRAM-held ones was undone by the driver at once, and a
    // 32 GB PC ran with ~0.3 GB free: the kernel swapped, and a turn's checkpoint took 25-80 s.  Above this size
    // ROCclr stages through its own pinned buffers instead; decode is unchanged (49.06 vs 49.16 ms/window).
    if (std::getenv("SAGUARO_ARENA_MMAP") && std::getenv("SAGUARO_ARENA_MMAP")[0] == '1')
        setenv("GPU_PINNED_MIN_XFER_SIZE", "1000000", 0);   // MiB; an explicit setting wins
#endif
    // Load every CUDA kernel when the context is created, before the expert cache takes the free VRAM.  With the
    // default lazy loading, a kernel first used mid-prompt (MMQ for IQ3_XXS at 64K+ on a 12 GB card) found no VRAM
    // left for its code and the engine ended ("out of memory: cudaFuncSetAttribute").  Costs ~30 MB of VRAM.
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
    if (strata::platform::launch_blocking())
        std::fprintf(stderr, "warning: CUDA_LAUNCH_BLOCKING=1: the verify windows cannot run with blocking launches, so "
                             "the first one after a prompt hangs until the watchdog ends the engine (#1341). Unset it; "
                             "SAGUARO_PF_STEP_SYNC=1 narrows down a failing prompt step without it\n");
    // --gpu LIST pins the visible GPUs (nvidia-smi/PCI order) from the command line instead of the caller's
    // environment: CUDA_VISIBLE_DEVICES is read at the first CUDA call, so this has to happen here, before
    // anything else.  The value itself is consumed again by the option loop below.
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) != "--gpu") continue;
        // The caller's own environment is overridden, so say so (a stale CUDA_VISIBLE_DEVICES from a launcher
        // would otherwise silently lose to the flag).
        const char* envname = "CUDA_VISIBLE_DEVICES";
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)
        envname = "HIP_VISIBLE_DEVICES";   // the AMD runtime ignores CUDA_VISIBLE_DEVICES (serve/server.py sets this one)
#endif
        const char* prev = std::getenv(envname);
        if (prev && prev[0] && std::string(prev) != argv[i + 1])
            std::fprintf(stderr, "warning: --gpu %s overrides %s=%s from the environment\n", argv[i + 1], envname, prev);
#if defined(_WIN32)
        _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        _putenv_s(envname, argv[i + 1]);
#else
        setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
        setenv(envname, argv[i + 1], 1);
#endif
        break;
    }
    // one binary for Qwen3.8-Flash-Next and Qwen4-35B-A3B: the model file's shape picks the sizes, before anything reads them
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--native") == 0 || std::strcmp(argv[i], "--print-path") == 0) {
            strata::core::select_geometry_for_file(argv[i + 1]);
            break;
        }
    // `--print-path GGUF`: which engine path runs the file (compiled / runtime / refused + why), headers only
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--print-path") == 0) {
            return strata::core::print_geometry_path(argv[i + 1], false, stdout);
        }
#if defined(SAGUARO_USE_HIP) && !defined(SAGUARO_HIP_GFX906)
    prime_hw_queues();
#endif
    // seam S1 (unit 1a): the state's Options, made here as the local was (its defaults read the environment)
    strata::config::Options& o = state_.options.emplace();
    bool have_tokens = false;
    bool have_logits_stride = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        bool parsed = true;
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--gpu") { (void) next("--gpu"); }   // applied at startup, before any CUDA call
        else if (a == "--pack") o.pack = next("--pack");
        else if (a == "--tokens") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); return 2; }
            std::string e;
            if (!parse_i64_list(next("--tokens"), o.tokens, e)) { std::fprintf(stderr, "%s\n", e.c_str()); return 2; }
            have_tokens = true;
        }
        else if (a == "--tokens-file") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); return 2; }
            std::ifstream input(next("--tokens-file"));
            if (!input) { std::fprintf(stderr, "cannot open token file\n"); return 2; }
            std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            if (input.bad()) { std::fprintf(stderr, "cannot read token file\n"); return 2; }
            std::string error;
            if (text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), o.tokens, error)) {
                std::fprintf(stderr, "malformed token file: %s\n", error.c_str()); return 2;
            }
            have_tokens = true;
        }
        else if (a == "--max-new") o.max_new = std::atoll(next("--max-new"));
        else if (a == "--max-context") o.max_context = std::atoll(next("--max-context"));
        else if (a == "--rope-scaling") o.rope_scaling = next("--rope-scaling");
        else if (a == "--rope-scale") o.rope_scale = std::atof(next("--rope-scale"));
        else if (a == "--rope-freq-base") o.rope_freq_base = std::atof(next("--rope-freq-base"));
        else if (a == "--rope-freq-scale") o.rope_freq_scale = std::atof(next("--rope-freq-scale"));
        else if (a == "--yarn-orig-ctx") o.yarn_orig_ctx = std::atof(next("--yarn-orig-ctx"));
        else if (a == "--yarn-ext-factor") o.yarn_ext_factor = std::atof(next("--yarn-ext-factor"));
        else if (a == "--yarn-attn-factor") o.yarn_attn_factor = std::atof(next("--yarn-attn-factor"));
        else if (a == "--yarn-beta-fast") o.yarn_beta_fast = std::atof(next("--yarn-beta-fast"));
        else if (a == "--yarn-beta-slow") o.yarn_beta_slow = std::atof(next("--yarn-beta-slow"));
        else if (a == "--greedy") o.greedy = true;
        else if (a == "--seed") { o.seed = (uint64_t) std::atoll(next("--seed")); o.greedy = false; }
        else if (a == "--top-k") o.top_k = std::atoi(next("--top-k"));
        else if (a == "--top-p") o.top_p = (float) std::atof(next("--top-p"));
        else if (a == "--temperature") o.temperature = (float) std::atof(next("--temperature"));
        else if (a == "--dump-logits") o.dump_logits = next("--dump-logits");
        else if (a == "--logits-stride") {
            if (have_logits_stride) { std::fprintf(stderr, "--logits-stride must be supplied only once\n"); return 2; }
            if (!strata::program::logits_selection::parse_stride(next("--logits-stride"), o.logits_stride)) {
                std::fprintf(stderr, "--logits-stride requires a positive decimal int64\n"); return 2;
            }
            have_logits_stride = true;
        }
        else if (a == "--dump-residual") o.dump_residual = next("--dump-residual");
        else if (a == "--dump-mixed") o.dump_mixed = next("--dump-mixed");
        else if (a == "--dump-layers") o.dump_layers = next("--dump-layers");
        else if (a == "--dump-halves") o.dump_halves = next("--dump-halves");
        else if (a == "--dump-routing") o.dump_routing = next("--dump-routing");
        else if (a == "--ple-gguf") o.ple_gguf = next("--ple-gguf");
        else if (a == "--no-ple") o.no_ple = true;
        else if (a == "--ple-io") { o.ple_io = next("--ple-io"); o.ple_io_explicit = true; }
        else if (a == "--ple-row-cache") { o.ple_row_cache = std::atoll(next("--ple-row-cache")); o.ple_row_cache_explicit = true; }
        else if (a == "--ple-inflight") o.ple_inflight = std::atoi(next("--ple-inflight"));
        else if (a == "--ple-delay-us") o.ple_delay_us = std::atof(next("--ple-delay-us"));
        else if (a == "--ple-sync-submit") o.ple_sync_submit = true;
        else if (a == "--kv") o.kv = next("--kv");
        else if (a == "--kv-resident") o.kv_resident = std::atoll(next("--kv-resident"));
        else if (a == "--kv-grow") o.kv_grow = true;
        else if (a == "--no-kv-grow") o.kv_grow = false;
        else if (a == "--stream-token") o.stream_token = true;
        else if (a == "--check-logits") o.check_logits = true;
        else if (a == "--gr-fp32-activations") o.gr_fp32_activations = true;
        else if (a == "--gr-native-mmvf") o.gr_native_mmvf = true;
        else if (a == "--native-bf16") o.native_bf16 = true;
        else if (a == "--native-bf16-extra") o.native_bf16_extra = true;
        else if (a == "--native-ple-key") o.native_ple_key = true;
        else if (a == "--native-moe-combine") o.native_moe_combine = true;
        else if (a == "--native-gdn") o.native_gdn = true;
        else if (a == "--native-flash-attn-short") o.native_flash_attn_short = true;
        else if (a == "--native-qsa-indexer") o.native_qsa_indexer = true;
        else if (a == "--native-qsa") o.native_qsa = true;
        else if (a == "--native-rope") o.native_rope = true;
        else if (a == "--native-ple-postops") o.native_ple_postops = true;
        else if (a == "--native-router") o.native_router = true;
        else if (a == "--cpu-oracle-q8-0") o.cpu_oracle_q8_0 = true;
        else if (a == "--native") o.native_preset = next("--native");
        else if (a == "--native-head-gguf") o.native_head_gguf = next("--native-head-gguf");
        else if (a == "--embd-gguf") o.embd_gguf = next("--embd-gguf");
        else if (a == "--native-dense-gguf") o.native_dense_gguf.push_back(next("--native-dense-gguf"));
        else if (a == "--no-capture") o.no_capture = true;
        else if (a == "--no-pool") o.no_pool = true;
        else if (a == "--sync-every-layer") o.sync_every_layer = true;
        else if (a == "--stage-timing") o.stage_timing = true;
        else if (a == "--graph-only") o.graph_only = true;
        else if (a == "--gpu-only-full") o.gpu_only_full = true;
        else if (a == "--pool-workers") o.pool_workers = std::atoi(next("--pool-workers"));
        else if (a == "--pool-tasks") {
            const char* v = next("--pool-tasks");
            char* end = nullptr;
            const long tasks = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || tasks < 0 || tasks > strata::kernels::cpu::ExpertPool::kMaxTasks) {
                std::fprintf(stderr, "saguaro generate: --pool-tasks expects an integer in 0..4096 (0 = automatic)\n");
                return 2;
            }
            o.pool_tasks = (int) tasks;
        }
        else if (a == "--host-core") {
            o.host_core = next("--host-core");
            if (o.host_core != "first" && o.host_core != "last" && o.host_core != "sibling") {
                std::fprintf(stderr, "saguaro generate: unknown --host-core value '%s' (expected first, last or sibling)\n",
                             o.host_core.c_str());
                return 2;
            }
        }
        else if (a == "--pool-cores") o.pool_cores = next("--pool-cores");
        else if (a == "--aux-cpus") {
            o.aux_cpus = next("--aux-cpus");
            std::string aerr;
            strata::aux_cpus::Config acfg;
            if (!strata::aux_cpus::parse_spec(o.aux_cpus, acfg, aerr)) {
                std::fprintf(stderr, "saguaro generate: %s\n", aerr.c_str());
                return 2;
            }
        }
        else if (a == "--pool-affinity") {
            const std::string v = next("--pool-affinity");
            if (v == "auto") o.pool_affinity = strata::kernels::cpu::PoolAffinity::Auto;
            else if (v == "p-cores" || v == "pcores") o.pool_affinity = strata::kernels::cpu::PoolAffinity::PCores;
            else if (v == "all") o.pool_affinity = strata::kernels::cpu::PoolAffinity::All;
            else if (v == "measure") o.pool_measure = true;
            else {
                std::fprintf(stderr, "saguaro generate: unknown --pool-affinity value '%s' (expected auto, p-cores, all or measure)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--no-host-worker") o.no_host_worker = true;
        else if (a == "--no-ple-prefetch") o.no_ple_prefetch = true;
        else if (a == "--coupled-draft") o.coupled_draft = true;
        else if (a == "--no-coupled-draft") o.coupled_draft = false;
        else parsed = false;
        // The chain continues here in a second statement: one chain of 120+ `else if` passed MSVC's limit of 128
        // nested blocks (C1061).  The order of the tests and what each does are unchanged.
        if (!parsed) {
        if (a == "--expert-cache") {
            const std::string v = next("--expert-cache");
            o.expert_cache = (v == "auto") ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--expert-cache-device1" || a == "--expert-cache-device2" || a == "--expert-cache-device3") {
            const size_t r = (size_t) (a.back() - '1');
            const std::string v = next(a.c_str());
            o.expert_cache_remote_auto[r] = v == "auto";
            o.expert_cache_remote[r] = v == "auto" ? std::numeric_limits<int>::max() : std::atoi(v.c_str());
        }
        else if (a == "--remote-expert-opt") o.remote_expert_opt = true;
        else if (a == "--expert-cache-remote-placement")
            o.expert_cache_remote_placement = next("--expert-cache-remote-placement");
        else if (a == "--vram-reserve-mib") { o.vram_reserve_mib = std::atoi(next("--vram-reserve-mib")); o.vram_reserve_given = true; }
        else if (a == "--vram-reserve-later-mib")
            o.vram_reserve_later_mib = std::atoi(next("--vram-reserve-later-mib"));
        else if (a == "--prefill") {
            const std::string v = next("--prefill");
            o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
            // #282: auto:N (N = 16384 or 32768) or SAGUARO_PREFILL_AUTO_MAX lets auto take chunks above 8192
            const char* env_max = std::getenv("SAGUARO_PREFILL_AUTO_MAX");
            const long long want_max = v.rfind("auto:", 0) == 0 ? std::atoll(v.c_str() + 5)
                                     : (o.prefill_auto && env_max != nullptr ? std::atoll(env_max) : 8192);
            o.prefill_auto_max = want_max >= 32768 ? 32768 : want_max >= 16384 ? 16384 : 8192;
            o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : std::atoll(v.c_str());
            o.prefill_chunk_given = !o.prefill_auto;
            {   // #1630: Windows HIP, RX 7900 XTX: a first long prompt at 8192-token chunks charged ~70 GB of commit and
                // killed the engine; 7500 and below were flat.  A bare auto stops at 6144; a chunk the user names stays.
#if defined(SAGUARO_USE_HIP) && defined(_WIN32)
                constexpr bool win_hip = true;
#else
                constexpr bool win_hip = false;
#endif
                const bool bare_auto = v == "auto" && !(o.prefill_auto && env_max != nullptr);
                o.prefill_auto_bare = bare_auto && o.prefill_auto;
                o.prefill_auto_cap = strata::platform::host_limits::auto_chunk_cap(win_hip, bare_auto && o.prefill_auto);
                if (o.prefill_auto_cap > 0) o.prefill_chunk = std::min(o.prefill_chunk, o.prefill_auto_cap);
                if (strata::platform::host_limits::warn_user_chunk(win_hip, bare_auto, o.prefill_chunk))
                    std::fprintf(stderr, "saguaro: WARNING --prefill %s: prompt chunks of 8192 tokens or more crashed the engine "
                                         "on Windows HIP (RX 7900 XTX: the commit charge jumped ~70 GB, exit code 0xC0000409, "
                                         "#1630); 7500 and below were stable. Kept as asked; a bare --prefill auto stops at %lld\n",
                                 v.c_str(), (long long) strata::platform::host_limits::kWinHipAutoChunkCap);
            }
        }
        else if (a == "--prefill-pipe") {
            const char* v = next("--prefill-pipe");
            o.prefill_pipe_auto = strata::prefill::Prefill::pipe_auto_parse(v, o.prefill_pipe_seed);
            o.prefill_pipe = o.prefill_pipe_auto ? -1.0 : std::max(0.0, std::atof(v));
        }
        else if (a == "--no-split-rows") o.no_split_rows = true;
        else if (a == "--no-prefill-borrow") o.no_prefill_borrow = true;
        else if (a == "--vram-elastic") o.vram_elastic = true;
        else if (a == "--vram-segment-mib") o.vram_segment_mib = std::atoll(next("--vram-segment-mib"));
        else if (a == "--prefill-until") o.prefill_until = std::atoll(next("--prefill-until"));
        else if (a == "--dump-final-r") o.dump_final_r = next("--dump-final-r");
        else if (a == "--spec") o.spec = std::atoi(next("--spec"));
        else if (a == "--batch") o.batch = std::atoi(next("--batch"));
        else if (a == "--slots") o.batch = std::atoi(next("--slots"));   // the same as --batch
        else if (a == "--trim-stage-weights") o.trim_stage_weights = true;
        else if (a == "--batch-groups") {
            const char* bgv = next("--batch-groups");
            o.batch_groups_set = true;
            if (std::strcmp(bgv, "auto") == 0) o.batch_groups_auto = true;
            else o.batch_groups = std::atoi(bgv);
        }
        else if (a == "--batch-mtp") o.batch_mtp = true;
        else if (a == "--spec-oracle") o.spec_oracle = next("--spec-oracle");
        else if (a == "--spec-corrupt") o.spec_corrupt = std::atoi(next("--spec-corrupt"));
        else if (a == "--spec-follow") o.spec_follow = next("--spec-follow");
        else if (a == "--window-hashes") o.window_hashes = next("--window-hashes");
        else if (a == "--mtp") o.mtp = next("--mtp");
        else if (a == "--mtp-window") o.mtp_window = std::atoll(next("--mtp-window"));
        else if (a == "--pcie-frac") o.pcie_frac = std::atof(next("--pcie-frac"));
        else if (a == "--adapt-every") { o.adapt_every = std::atoi(next("--adapt-every")); o.adapt_every_given = true; }
        else if (a == "--adapt-decay") o.adapt_decay = (float) std::atof(next("--adapt-decay"));
        else if (a == "--adapt-min-gain") o.adapt_min_gain = (float) std::atof(next("--adapt-min-gain"));
        else if (a == "--adapt-async") o.adapt_async = std::atoi(next("--adapt-async")) != 0 ? 1 : 0;
        else if (a == "--spec-min-p") o.spec_min_p = std::atof(next("--spec-min-p"));
        else if (a == "--stop-eos") o.stop_eos = true;
        else if (a == "--spec-split") o.spec_split = true;
        else if (a == "--layer-split") o.layer_split = next("--layer-split");
        else if (a == "--split-device") o.split_device = next("--split-device");
        else if (a == "--split-skip-if-fits") o.split_skip_if_fits = true;
        else if (a == "--pcie-mode") o.pcie_mode = next("--pcie-mode");
        else if (a == "--serve") o.serve = true;
        else if (a == "--settings-file") o.settings_file = next("--settings-file");
        else if (a == "--plan") o.plan_only = true;   // p3-plan-at-load (CTX-8): print the plan, no weights
        else if (a == "--json") o.plan_json = true;   // p3-plan-at-load: --plan's machine-readable form
        else if (a == "--facts") o.facts_file = next("--facts");           // gate-plan-precheck: --plan's recorded facts
        else if (a == "--dump-facts") o.dump_facts = true;   // gate-plan-precheck: write that JSON from the real probe
        else if (a == "--vision-loan-mib") {   // p3-plan-at-load (MEM-13, D-031): the planned vision loan
            const std::string value = next("--vision-loan-mib");
            int64_t number = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
            if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || number < 0) {
                std::fprintf(stderr, "--vision-loan-mib needs a nonnegative integer\n");
                return 2;
            }
            o.vision_loan_mib = number;
        }
        else if (a == "--repeatable") o.repeatable = true;
        else if (a == "--vision") o.vision = true;
        else if (a == "--session-save-reclaim") o.session_save_reclaim = true;
        else if (a == "--prompt-cache") o.prompt_cache = std::max(0, std::atoi(next("--prompt-cache")));
        else if (a == "--conversation-cache-mib" || a == "--conversation-cache-slots" ||
                 a == "--conversation-cache-min-free-mib" || a == "--conversation-cache-min-tokens" ||
                 a == "--conversation-cache-read-min-free-mib" ||
                 a == "--conversation-cache-park-gain" ||
                 a == "--session-min-free-mib" || a == "--memory-limit-mib") {
            const std::string value = next(a.c_str());
            // auto: the parked conversations share the live K/V's pool (park_policy.hpp); up to 64 of them (the bytes
            // are the limit - the count only bounds the prefix search and matches the session folder's file cap)
            if (value == "auto" && a == "--conversation-cache-mib") { o.conversation_cache_pool = true; o.conversation_cache_mib = 1; continue; }
            if (value == "auto" && a == "--conversation-cache-slots") { o.conversation_cache_slots = 64; continue; }
            int64_t number = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
            const int64_t limit = (a == "--conversation-cache-slots" || a == "--conversation-cache-min-tokens" ||
                                   a == "--conversation-cache-park-gain")
                                      ? INT32_MAX : INT64_MAX / (1024 * 1024);
            if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || number < 0 || number > limit) {
                std::fprintf(stderr, "%s needs a nonnegative integer within range\n", a.c_str());
                return 2;
            }
            if (a == "--conversation-cache-mib") { o.conversation_cache_mib = number; o.conversation_cache_pool = false; }
            else if (a == "--conversation-cache-min-free-mib") o.conversation_cache_min_free_mib = number;
            else if (a == "--conversation-cache-read-min-free-mib") o.conversation_cache_read_min_free_mib = number;
            else if (a == "--conversation-cache-min-tokens") o.conversation_cache_min_tokens = number;
            else if (a == "--conversation-cache-park-gain") o.conversation_cache_park_gain = number;
            else if (a == "--session-min-free-mib") o.session_min_free_mib = number;
            else if (a == "--memory-limit-mib") o.memory_limit_mib = number;
            else o.conversation_cache_slots = (int) number;
        }
        else if (a == "--prompt-cache-tail") o.prompt_cache_tail = true;
        else if (a == "--prompt-cache-spread") o.prompt_cache_spread = true;
        else if (a == "--session-dir") o.session_dir = next("--session-dir");
        else if (a == "--session-dir-files") o.session_dir_files = std::max(1LL, std::atoll(next("--session-dir-files")));
        else if (a == "--session-dir-gib") {
            const std::string v = next("--session-dir-gib");
            o.session_dir_gib = strata::program::session_dir_gib_parse(v);   // auto: its own value; 0: off
        }
        else if (a == "--session-dir-no-reserve") o.session_dir_no_reserve = true;
        else if (a == "--session-dir-days") o.session_dir_days = std::max(1LL, std::atoll(next("--session-dir-days")));
        else if (a == "--session-dir-delay") o.session_dir_delay_s = std::max(0.0, std::atof(next("--session-dir-delay")));
        else if (a == "--session-dir-exit-s") {
            const std::string v = next("--session-dir-exit-s");
            o.session_dir_exit_s = v == "auto" ? -1.0 : std::max(0.0, std::atof(v.c_str()));
        }
        else if (a == "--session-dir-preload") o.session_dir_preload_mib = std::max(0LL, std::atoll(next("--session-dir-preload")));
        else if (a == "--prompt-cache-every") o.prompt_cache_every = std::max(0LL, std::atoll(next("--prompt-cache-every")));
        else if (a == "--prompt-cache-root") o.prompt_cache_root = std::max(0LL, std::atoll(next("--prompt-cache-root")));
        else if (a == "--turn-token") o.turn_token = std::atoll(next("--turn-token"));
        else if (a == "--tail-role-token") o.tail_role_token = std::atoll(next("--tail-role-token"));
        else if (a == "--short-read") o.short_read = std::max(0LL, std::atoll(next("--short-read")));
        else if (a == "--prefill-head-alias") o.prefill_head_alias = true;
        else if (a == "--pipeline-windows") o.pipeline_windows = std::max(0, std::min(2, std::atoi(next("--pipeline-windows"))));
        else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(next("--suffix-draft")));
        else if (a == "--mtp-max-t") o.mtp_max_t = std::max(0, std::atoi(next("--mtp-max-t")));
        else if (a == "--lookup-chain") o.lookup_chain = std::clamp(std::atoi(next("--lookup-chain")), 0, 7);
        else if (a == "--lookup-chain-min") o.lookup_chain_min = std::max(3, std::atoi(next("--lookup-chain-min")));
        else if (a == "--mtp-hnorm") {
            const std::string v = next("--mtp-hnorm");
            if (v != "pooled" && v != "stream") {
                std::fprintf(stderr, "saguaro generate: --mtp-hnorm takes pooled or stream\n");
                return 2;
            }
            o.mtp_hnorm_stream = v == "stream";
        }
        else if (a == "--mtp-q4") {
            o.mtp_q4 = next("--mtp-q4");
            if (o.mtp_q4 != "all" && o.mtp_q4 != "proj" && o.mtp_q4 != "head") {
                std::fprintf(stderr, "saguaro generate: --mtp-q4 takes all, proj or head\n");
                return 2;
            }
        }
        else if (a == "--mtp-draft-vocab") o.mtp_draft_vocab = next("--mtp-draft-vocab");
        else if (a == "--draft") {
            o.draft = next("--draft");
            if (o.draft != "dflash2" && o.draft != "mtp" && o.draft != "dmtp") {
                std::fprintf(stderr, "saguaro generate: --draft takes mtp, dflash2 or dmtp\n");
                std::exit(2);
            }
        }
        else if (a == "--draft-model") o.draft_model = next("--draft-model");
        else if (a == "--draft-conf") o.draft_conf = std::clamp(std::atof(next("--draft-conf")), 0.0, 1.0);
        else if (a == "--draft-cap") o.draft_cap = std::max(0, std::atoi(next("--draft-cap")));
        else if (a == "--control-vector") o.cvec_files.push_back({next("--control-vector"), 1.0f});
        else if (a == "--control-vector-scaled") {
            // FILE:SCALE, comma-separated; the LAST colon splits, so a Windows path (C:\...) keeps its drive
            std::stringstream list(next("--control-vector-scaled"));
            std::string item;
            while (std::getline(list, item, ',')) {
                const size_t colon = item.rfind(':');
                char* end = nullptr;
                const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
                if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                    std::fprintf(stderr, "--control-vector-scaled: expected FILE:SCALE, got '%s'\n", item.c_str());
                    return 2;
                }
                o.cvec_files.push_back({item.substr(0, colon), sc});
            }
        }
        else if (a == "--control-vector-layer-range") {
            o.cvec_first = std::atoi(next("--control-vector-layer-range"));
            o.cvec_last = std::atoi(next("--control-vector-layer-range"));
        }
        else if (a == "--cvec-mode") {
            const std::string m = next("--cvec-mode");
            if (m == "project") o.cvec_mode = 0;
            else if (m == "add") o.cvec_mode = 1;
            else { std::fprintf(stderr, "--cvec-mode: add or project, got '%s'\n", m.c_str()); return 2; }
        }
        else if (a == "--cvec-dir") {
            const std::string d = next("--cvec-dir");
            if (d == "per-layer") o.cvec_single = -1;
            else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
            else { std::fprintf(stderr, "--cvec-dir: per-layer or single:L, got '%s'\n", d.c_str()); return 2; }
        }
        else if (a == "--loop-adapter") o.loop_adapter = next("--loop-adapter");
        else if (a == "--loop-passes") o.loop_passes = std::atoi(next("--loop-passes"));
        else if (a == "--loop-cd-omega") o.loop_cd_omega = std::strtof(next("--loop-cd-omega"), nullptr);
        else if (a == "--loop-cd-thinking") o.loop_cd_thinking = true;
        else if (a == "--loop-cd-think-ids") {
            o.loop_cd_think_start = (int32_t) std::atoi(next("--loop-cd-think-ids"));
            o.loop_cd_think_end = (int32_t) std::atoi(next("--loop-cd-think-ids"));
            o.loop_cd_thinking = true;
        }
        else if (a == "--no-spec-split") o.spec_split = false;
        else if (a == "--eos-ids") {
            std::string e;
            if (!parse_i64_list(next("--eos-ids"), o.eos_ids, e)) { std::fprintf(stderr, "--eos-ids: %s\n", e.c_str()); return 2; }
            o.stop_eos = true;
        }
        else if (a == "--adapt-swaps") o.adapt_swaps = std::atoi(next("--adapt-swaps"));
        else if (a == "--expert-cache-cpu-order") o.expert_cache_cpu_order = true;
        else if (a == "--expert-cache-per-layer") o.expert_cache_per_layer = true;
        else if (a == "--peer-device") o.peer_device = std::atoi(next("--peer-device"));
        else if (a == "--peer-reserve-mib") o.peer_reserve_mib = std::atoi(next("--peer-reserve-mib"));
        else if (a == "--peer-slots") o.peer_slots = std::atoll(next("--peer-slots"));
        else if (a == "--peer-adapt-swaps") o.peer_adapt_swaps = std::atoi(next("--peer-adapt-swaps"));
        else if (a == "--peer-prefill-rows") o.peer_prefill_rows = std::atoll(next("--peer-prefill-rows"));
        else if (a == "--no-hit-poke") o.no_hit_poke = true;
        else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
        else if (a == "--expert-profile-save") o.expert_profile_save = next("--expert-profile-save");
        else if (a == "--expert-profile-save-every")
            o.expert_profile_save_min = std::atof(next("--expert-profile-save-every"));
        else if (a == "--gpu-stages") o.gpu_stages = true;
        else if (a == "--mmap-experts") o.mmap_experts = true;
        else if (a == "--ssd-expert-cache-mib")
            o.ssd_expert_cache_mib = std::max<int64_t>(0, std::atoll(next("--ssd-expert-cache-mib")));
        else if (a == "--ssd-expert-cache-headroom-mib")
            o.ssd_expert_cache_headroom_mib = std::max<int64_t>(0, std::atoll(next("--ssd-expert-cache-headroom-mib")));
        else if (a == "--drop-expert-pages") o.drop_expert_pages = true;
        else if (a == "--shared-expert-arena") o.shared_expert_arena = next("--shared-expert-arena");
        else if (a == "--resident-cpu-experts") o.resident_cpu_experts = o.resident_cpu_explicit = true;
        else if (a == "--resident-experts") {
            o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
            o.resident_headroom = 4ull << 30;
            // A/B arms: SAGUARO_RESIDENT_PIN=0 keeps the copy pageable (the --resident-cpu-experts form);
            // SAGUARO_RESIDENT_HEADROOM_GIB=N leaves N GiB of the available RAM free instead of 4
            if (const char* v = std::getenv("SAGUARO_RESIDENT_PIN"); v != nullptr && std::string(v) == "0")
                o.resident_pin = false;
            if (const char* v = std::getenv("SAGUARO_RESIDENT_HEADROOM_GIB"); v != nullptr && std::atof(v) >= 0.0)
                o.resident_headroom = (uint64_t) (std::atof(v) * 1073741824.0);
        }
        else if (a == "--resident-budget-gib") {
            const double gib = std::atof(next("--resident-budget-gib"));
            if (!(gib > 0.0)) { std::fprintf(stderr, "saguaro generate: --resident-budget-gib needs N > 0\n"); return 2; }
            o.resident_budget = (uint64_t) (gib * 1073741824.0);
            o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
            o.resident_headroom = 4ull << 30;
            if (const char* v = std::getenv("SAGUARO_RESIDENT_PIN"); v != nullptr && std::string(v) == "0")
                o.resident_pin = false;
            if (const char* v = std::getenv("SAGUARO_RESIDENT_HEADROOM_GIB"); v != nullptr && std::atof(v) >= 0.0)
                o.resident_headroom = (uint64_t) (std::atof(v) * 1073741824.0);
        }
        else if (a == "--stats") o.stats = true;
        else if (a == "--shared-late") o.shared_late = true;
        else if (a == "--keep-canonical") o.keep_canonical = true;
        else if (a == "--no-token-graph") o.no_token_graph = true;
        else if (a == "--no-fused-gr") o.no_fused_gr = true;
        else if (a == "--no-fast-attn") o.no_fast_attn = true;
        else if (a == "--no-publish-kernel") o.no_publish_kernel = true;
        else if (a == "--no-fused-gdn") o.no_fused_gdn = true;
        else if (a == "--no-fast-select") o.no_fast_select = true;
        else {
            // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
            // tokens would look like a working run.
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage();
            return 2;
        }
        }
    }
    // gate-plan-precheck (Ken 12-19): --dump-facts - probe this machine and print the JSON --facts reads
    // (tools/gate_plan_precheck.py runs it on each host, so the candidate's planner can answer that host's
    // production configs from the recorded facts).  The probe is driver queries and file reads - no weights,
    // no kernels; a host without cards (or a failed read) exits 2 and the tool falls back to its own probe.
    if (o.dump_facts) {
        strata::core::RecordedFacts rf;
        std::string ferr;
        if (!probe_recorded_facts(rf, ferr)) {
            std::fprintf(stderr, "saguaro generate: --dump-facts: %s\n", ferr.c_str());
            return 2;
        }
        // (PLAN-stdout-lint-141: the protocol writer - a CLI mode's machine-readable line, and pre-init the
        // writer's fd is 1, so the bytes land on stdout exactly as they always did: tools/gate_plan_precheck.py reads them)
        const std::string facts_json = strata::core::recorded_facts_to_json(rf) + "\n";
        strata::platform::protocol_write(facts_json.data(), facts_json.size());
        return 0;
    }
    if (!o.facts_file.empty() && !o.plan_only) {
        // the recorded facts price a PLAN; a load probes its own machine, always (a stale file must not
        // steer the gate at load - PLAT-5)
        std::fprintf(stderr, "saguaro generate: --facts is --plan's recorded facts: pair it with --plan\n");
        return 2;
    }
    // P3 (p3-engine-settings; CFG-1, ERR-12): --settings-file's read - the model config's "settings" block,
    // the server having validated it before it spawned the engine (serve/server.py's qfn_settings_args).  An
    // unknown or invalid key stops the engine here too, so a standalone run refuses what the server refuses.
    // The values are read and held; p3-plan-at-load consumes them (G and the caps price the plan at load and
    // in --plan), and so does p3-force's over-allocation report (UPDATE 1: the plan's verdict and the
    // shortfall are the report), and p3-memory-modes consumes memory_mode (the dedicated load below and the
    // plan block's dedicated step; UPDATE D-041: force_config is not read here - it stays a p3-force hook;
    // CTX-7: the config file's block is the only source - never env, never argv).
    if (!o.settings_file.empty()) {
        std::string settings_error;
        if (!strata::core::load_settings_file(o.settings_file, o.settings, settings_error)) {
            std::fprintf(stderr, "saguaro generate: %s\n", settings_error.c_str());
            return 2;
        }
        // p3-foreign-pressure item B (MEM-9): the engine's OOM posture is a SETTING, not a fixed choice.
        // The config's oom_priority maps to /proc/self/oom_score_adj - which process the OOM killer takes
        // first when the host runs out of memory.  engine_first (+500): the engine yields so the desktop/
        // game survives and the server restarts it (MEM-9's game wins - the shared/gaming PC's answer, the
        // conversations returning from their saved sessions); neutral (0): today's posture; engine_last
        // (-500): a dedicated LLM server protects the engine.  Linux only - elsewhere the key is accepted
        // and logged as not applicable.  Lowering below 0 needs CAP_SYS_RESOURCE: the kernel refuses the
        // write and the log says so (the engine runs at the posture it got).  --plan is a dry run (no engine
        // starts), so the posture is not touched there.
        if (!o.plan_only) {
#if defined(__linux__)
            int adj = 0;
            if (o.settings.oom_priority == "engine_first")
                adj = 500;
            else if (o.settings.oom_priority == "engine_last")
                adj = -500;
            std::FILE* f = std::fopen("/proc/self/oom_score_adj", "w");
            if (f == nullptr) {
                std::fprintf(stderr, "saguaro generate: oom_priority=%s: cannot open /proc/self/oom_score_adj - not applied\n",
                             o.settings.oom_priority.c_str());
            } else {
                const bool wrote = std::fprintf(f, "%d\n", adj) >= 0;
                std::fclose(f);
                if (!wrote) {
                    std::fprintf(stderr, "saguaro generate: oom_priority=%s: cannot write /proc/self/oom_score_adj - not applied\n",
                                 o.settings.oom_priority.c_str());
                } else if (adj < 0) {
                    // lowering below 0 needs CAP_SYS_RESOURCE: read it back to see whether the kernel took it
                    int got = 1 << 30;
                    std::FILE* r = std::fopen("/proc/self/oom_score_adj", "r");
                    if (r != nullptr) {
                        if (std::fscanf(r, "%d", &got) != 1) got = 1 << 30;
                        std::fclose(r);
                    }
                    if (got != adj)
                        std::fprintf(stderr, "saguaro generate: oom_priority=engine_last: asked oom_score_adj=%d, the "
                                             "kernel kept %d - lowering below 0 needs CAP_SYS_RESOURCE (the unit's "
                                             "capability set); running at %d\n",
                                     adj, got, got);
                    else
                        std::fprintf(stderr, "saguaro generate: oom_priority=engine_last: oom_score_adj=%d (the engine is "
                                             "OOM-killed last - a dedicated server's choice)\n",
                                     adj);
                } else {
                    std::fprintf(stderr, "saguaro generate: oom_priority=%s: oom_score_adj=%d\n",
                                 o.settings.oom_priority.c_str(), adj);
                }
            }
#else
            std::fprintf(stderr, "saguaro generate: oom_priority=%s: not applicable on this platform (Linux only) - "
                                 "accepted, the engine runs at the platform's default OOM posture\n",
                         o.settings.oom_priority.c_str());
#endif
        }
    } else {
        // env-reads-1313-settings: without --settings-file the settings hold the schema defaults; the six
        // converted switches' 1.3 env names still apply over them (the same old-form shim the reader
        // applies to a loaded block - settings_file.hpp's legacy_env_settings), with its one notice line.
        strata::core::legacy_env_settings(o.settings, nullptr);
    }
    // settings-1311-env-to-toml: the kernel switches the loaded settings carry go into the store the P40
    // kernels' and the spec-pipe's readers consult (saguaro_qfn/core/kernel_settings.hpp); without
    // --settings-file the store already holds the schema's defaults (= the env-unset behaviour), and
    // publishing keeps one story.
    strata::core::publish_kernel_switches(o.settings.switches);
    // p3-memory-modes (step 2; MEM-11, ARCH 5.6): dedicated mode puts the process-wide HostArena in
    // dedicated mode BEFORE its first use - every chunk registers at load (the plan block's dedicated
    // step's ensure_all) and nothing is ever registered again (ensure_ahead refuses), the elastic pools'
    // adoption registers whole ranges - and dedicated mode rides the arena (host_arena_on's dedicated
    // arm).  The TTM limit (CTX-3a) is probed here: the arena is made at the first pool's make, before
    // the plan's facts exist.
    if (o.settings.memory_mode == "dedicated") {
        uint64_t ttm = 0;
#if defined(__linux__)
        ttm = probe_ttm_pinned_limit();
#endif
        if (!strata::core::host_arena_set_dedicated(ttm)) {
            std::fprintf(stderr, "saguaro generate: WARNING: memory_mode dedicated reached the HostArena after "
                                 "its first use - the arena keeps shared mode's lazy registration\n");
        }
    }
    // p3-plan-at-load (step 3; CTX-8, D-033): `--plan --settings-file <config> [--json]` - the planner on the
    // machine's real facts and the config's demand, without weights and without GPU kernels (the device facts
    // are driver queries, not launches; engines/qfn/src/plan/plan_main.cpp's precedent: "that computation on its
    // own, which is what makes it testable without a GPU").  The JSON is saguaro::mem::to_json's form - what
    // p3-update-check and p3-setup-validity read (REPORT-p3-plan-at-load.md documents the shape).  Exit 0 valid
    // / 1 invalid / 2 usage or read error: the printed verdict, never a refusal (the load's rule is Ken 12-16's:
    // an over-allocated context warns and flags, only the physically impossible stops; --plan reports).
    if (o.plan_only) {
        if (o.settings_file.empty()) {
            std::fprintf(stderr, "saguaro generate: --plan needs --settings-file <config>: the config's args name "
                                 "the model and the context, its settings block the planner's knobs\n");
            return 2;
        }
        // The config's own args (the server passes them to the engine at load; --plan is invoked with only
        // --settings-file, so the model and the context are read from here).  An explicit argv flag wins.
        std::string cfg_text;
        {
            std::ifstream in(o.settings_file, std::ios::binary);
            if (!in) {
                std::fprintf(stderr, "saguaro generate: cannot open the settings file %s\n", o.settings_file.c_str());
                return 2;
            }
            cfg_text.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }
        strata_fmt::JVal root;
        try {
            root = strata_fmt::json_parse(cfg_text);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "saguaro generate: %s: not valid JSON: %s\n", o.settings_file.c_str(), e.what());
            return 2;
        }
        int64_t cfg_ctx = 0, cfg_batch = 0;
        std::string cfg_native, cfg_pack;
        if (const strata_fmt::JVal* args = root.get("args"); args != nullptr && args->t == strata_fmt::JVal::ARR) {
            // A value is never a key, and a value that starts with "--" is not taken as a pair's value either:
            // a value that happens to equal a flag name is not misread as one (the review's F3).
            for (size_t i = 0; i < args->a.size(); ++i) {
                const std::string k = args->a[i].t == strata_fmt::JVal::STR ? args->a[i].s : std::string();
                if (k.rfind("--", 0) != 0) continue;
                const std::string v = (i + 1 < args->a.size() && args->a[i + 1].t == strata_fmt::JVal::STR &&
                                              args->a[i + 1].s.rfind("--", 0) != 0)
                                          ? args->a[i + 1].s
                                          : std::string();
                if (k == "--max-context") cfg_ctx = std::atoll(v.c_str());
                else if (k == "--batch" || k == "--slots") cfg_batch = std::atoll(v.c_str());
                else if (k == "--native") cfg_native = v;
                else if (k == "--pack") cfg_pack = v;
            }
        }
        if (o.max_context == 4096 && cfg_ctx > 0) o.max_context = cfg_ctx;   // (4096: the struct's default)
        if (o.batch == 0 && cfg_batch > 0) o.batch = (int) cfg_batch;
        if (o.native_preset.empty() && !cfg_native.empty()) {
            o.native_preset = cfg_native;
        }
        if (o.pack == "pack/full" && !cfg_pack.empty()) o.pack = cfg_pack;
        if (!o.native_preset.empty() && o.native_shards.empty()) {
            // the load resolves the shards at its native block (below); --plan returns before it, so here
            try {
                o.native_shards = strata::gguf_split_paths(o.native_preset);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "saguaro generate: --plan: %s\n", e.what());
                return 2;
            }
        }
        if (o.max_context <= 0) {
            std::fprintf(stderr, "saguaro generate: --plan: the config names no --max-context\n");
            return 2;
        }
        // The geometry: the model file's (the load reads it the same way); a canonical pack's is the compiled
        // one.  The compiled-geometry mismatch check is the load's (a build error); --plan reports, it refuses.
        strata::core::ModelGeometry g;
        int64_t K = g.n_expert_used;
        if (!o.native_preset.empty()) {
            // The load picks the compiled shape from the model file at startup (the --native/--print-path scan
            // above); --plan is invoked with only --settings-file, so the model file is named in the config, not in
            // argv.  Select it here too, or geometry_from_gguf's guard compares a Qwen4 file (40 layers) against
            // Flash-Next's compiled shape (48) and refuses it: "qwen4exp.block_count = 40, the kernels are
            // compiled for 48".  A Flash-Next file selects back to Flash-Next (select_geometry_for_file reverts a
            // mismatch), so this is a no-op for it.
            strata::core::select_geometry_for_file(o.native_shards.front());
            try {
                strata::GgufFile model_gguf(o.native_shards.front());
                std::string gerr;
                if (!strata::core::geometry_from_gguf(model_gguf, g, K, gerr)) {
                    std::fprintf(stderr, "saguaro generate: --plan: %s\n", gerr.c_str());
                    return 2;
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "saguaro generate: --plan: reading the model's geometry from %s: %s\n",
                             o.native_preset.c_str(), e.what());
                return 2;
            }
        }
        // The device facts (the plan's "per card total VRAM", CTX-3a's nodes and the Metal figures).
        saguaro::mem::MachineFacts facts;
        if (!o.facts_file.empty()) {
            // gate-plan-precheck (Ken 12-19): the RECORDED facts instead of the probe - the JSON
            // --dump-facts wrote on the host that has the cards (tools/gate_plan_precheck.py reads it
            // back): no driver call, no GPU, the planner answers another host's plan on this one.
            strata::core::RecordedFacts rf;
            std::string ferr;
            if (!strata::core::recorded_facts_from_file(o.facts_file, rf, ferr) ||
                !strata::core::machine_from_recorded(rf, facts, ferr)) {
                std::fprintf(stderr, "saguaro generate: --plan: %s\n", ferr.c_str());
                return 2;
            }
        } else {
#if defined(SAGUARO_GPU_METAL)
            if (!probe_metal_facts(facts)) {
                std::fprintf(stderr, "saguaro generate: --plan: the Metal device facts cannot be read\n");
                return 2;
            }
#else
            int n_dev = 0;
            if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
                (void) cudaGetLastError();
                std::fprintf(stderr, "saguaro generate: --plan: no GPU is visible - the plan needs the device facts "
                                 "(the cards' totals and their NUMA nodes)\n");
                return 2;
            }
            std::vector<int> plan_devs;
            for (int d = 0; d < n_dev; ++d) plan_devs.push_back(d);
            facts.devices = probe_card_facts(plan_devs);
            if (facts.devices.empty()) {
                std::fprintf(stderr, "saguaro generate: --plan: no GPU's VRAM can be read - the plan needs the device facts\n");
                return 2;
            }
#endif
            probe_host_facts(facts);
        }
        // The pack manifest's demand (Q16: the real tensor sizes, not qwen4_fit's estimate): the arena's
        // compacted bytes for the tensors it will hold (the skip set the load builds - unless
        // --keep-canonical keeps both forms: the natively served matrices, the native head, the native embed,
        // the unquantized PLE key taken back out of the skip), the natively served matrices' engine-form
        // bytes beside them (the load uploads them either way), the routed experts from the layout (the
        // pack's real expert bytes).  The served set's PLE key follows the load's --native resolution
        // (native_ple_key on, --no-ple off); the load's skip handling beyond this (the SAGUARO_HC_Q8
        // requantization) is env- and split-dependent and stays the load's - B12 (nits-g3):
        // served_weight_bytes counts the hc_q8_env() block's GGUF Q8_0 hc rows too, as at the load gate below.
        std::set<std::string> skip;
        uint64_t native_must = 0;
        if (!o.native_preset.empty()) {
            std::string derr;
            const bool ple_key = !o.no_ple;   // the load's --native block: native_ple_key on, --no-ple off
            if (!o.keep_canonical) {
                if (!strata::core::NativeDense::served_names(o.native_shards, ple_key, skip, derr)) {
                    std::fprintf(stderr, "saguaro generate: --plan: %s\n", derr.c_str());
                    return 2;
                }
                skip.insert("output.weight");      // the native head (the load skips it too)
                skip.insert("token_embd.weight");  // the native embed (mapped host, never VRAM)
                // #326: a native pack's unquantized PLE key stays in the arena (the load takes it out of skip)
                if (!strata::core::NativeDense::keep_unquantized_ple_key(o.pack, skip, derr)) {
                    std::fprintf(stderr, "saguaro generate: --plan: %s\n", derr.c_str());
                    return 2;
                }
            }
            if (!strata::core::NativeDense::served_weight_bytes(o.native_shards, ple_key, native_must, derr)) {
                std::fprintf(stderr, "saguaro generate: --plan: %s\n", derr.c_str());
                return 2;
            }
        }
        uint64_t pool = 0;
        {
            std::string perr;
            if (!strata::core::WeightTable::pool_bytes(o.pack, pool, perr, skip.empty() ? nullptr : &skip)) {
                std::fprintf(stderr, "saguaro generate: --plan: %s\n", perr.c_str());
                return 2;
            }
        }
        uint64_t experts = 0;
        {
            std::string eerr;
            if (!strata::kernels::cpu::expert_layout_load(o.pack, g.n_layers, g.n_expert, eerr)) {
                std::fprintf(stderr, "saguaro generate: --plan: %s\n", eerr.c_str());
                return 2;
            }
            experts = strata::kernels::cpu::expert_layout().total;
        }
        const saguaro::mem::PlanResult r =
            saguaro::mem::plan(facts, plan_demand(g, o, pool + native_must, experts), plan_config_of(o));
        // (PLAN-stdout-lint-141: the protocol writer - --plan's machine-readable answer, a CLI mode that returns
        // before serve: pre-init the writer's fd is 1, so the bytes land on stdout exactly as they always did)
        if (o.plan_json) {
            const std::string plan_out = saguaro::mem::to_json(r) + "\n";
            strata::platform::protocol_write(plan_out.data(), plan_out.size());
        } else {
            const std::string plan_out = saguaro::mem::to_string(r);
            strata::platform::protocol_write(plan_out.data(), plan_out.size());
        }
        return r.valid ? 0 : 1;
    }
    // PLAN-p3-conv-owned-kv item 2 (CFG-2/CFG-3, PERF-7, ARCH 5.5): SAGUARO_OVERRIDE - registered, expiring
    // test overrides, printed at start, refused in production configs.  A --settings-file load IS the
    // production one (the server validates the model config's settings block before it spawns the engine,
    // CFG-1), so a standalone run is the test context the override exists for.  The K/V binding's arm for
    // this load is named beside them: remap where the probe's verdict says so (a conversation's own chunks
    // bound into the row's fixed window at admission and resume, never inside a step), the device copy
    // elsewhere - and `binding=copy|remap` moves it for CB1's A/B in one load.  The bind sites are not wired
    // yet (the plan's amendment, 2-wiring): the line says so, and the device copy moves every byte.
    strata::program::slot_binding::register_binding();
    const strata::program::overrides::Parsed start_overrides =
        strata::program::overrides::load_from_env(STRATA_VERSION, !o.settings_file.empty());
    for (const std::string& line : strata::program::overrides::registry().start_lines(start_overrides))
        std::fprintf(stderr, "saguaro generate: %s\n", line.c_str());
    for (const std::string& line : strata::program::slot_binding::start_lines(start_overrides))
        std::fprintf(stderr, "saguaro generate: %s\n", line.c_str());
    // PLAN-p1-stdout-swap: serve's first act - the protocol fd is the real stdout's dup, and fd 1 goes to stderr,
    // so a stray printf from here on (or from linked code) cannot corrupt a line the server reads.  (--version and
    // --families above return before this: they print to fd 1 as they always did - the writer's pre-init fallback.)
    if (o.serve) strata::platform::protocol_init();
    // Qwen4-35B-A3B: the MTP drafter is its own block (--mtp <GGUF>, or tools/mtp_from_gguf.py's folder).  DFlash2 is
    // Flash-Next's by default; SAGUARO_DF2_QWEN4=1 opts the Qwen4 block drafter in (RadixArk's pack, the block-input taps,
    // the causal block mask - DESIGN-qwen4-dflash2.md), under the same gates the Flash-Next path uses.  A build without
    // the drafter (SAGUARO_HAVE_DFLASH2 undefined: Metal, SYCL) keeps refusing whatever the switch says.
    if (strata::geo::kQwen4 && o.draft == "dflash2") {
#if defined(SAGUARO_HAVE_DFLASH2)
        static const bool df2_qwen4 = [] { const char* e = std::getenv("SAGUARO_DF2_QWEN4"); return e != nullptr && e[0] == '1'; }();
        if (!df2_qwen4) {
            std::fprintf(stderr, "saguaro generate: --draft dflash2 is not available for Qwen4-35B-A3B: "
                                 "the MTP drafts (SAGUARO_DF2_QWEN4=1 opts the block drafter in)\n");
            o.draft.clear();
        }
#else
        std::fprintf(stderr, "saguaro generate: --draft dflash2 is not available for Qwen4-35B-A3B: "
                             "the MTP drafts\n");
        o.draft.clear();
#endif
    }
    if (!strata::geo::kQwen4 && o.draft == "dmtp") {
        std::fprintf(stderr, "saguaro generate: --draft dmtp is Qwen4-35B-A3B's drafter (the saguaro-qfn-qwen4 build): the MTP drafts\n");
        o.draft.clear();
    }
#if defined(SAGUARO_USE_HIP)
    {   // gfx1151 (Strix Halo): the switches that are exact there are on by default (saguaro_qfn/core/arch_defaults.hpp); before
        // any engine code reads its switches (they are read at first use), and the user's own settings are kept
        cudaDeviceProp ad{};
        if (cudaGetDeviceProperties(&ad, 0) == cudaSuccess) {
            // an integrated Radeon (UMA / APU: the device property, not the name): the matrix-core prompt set is on by
            // default.  Only when EVERY visible GPU is integrated and of the same architecture, so a box that also holds a
            // discrete card (whichever the engine ends up using) keeps the old defaults.
            bool all_igpu = ad.integrated != 0;
            int ndev = 0;
            if (all_igpu && cudaGetDeviceCount(&ndev) == cudaSuccess) {
                for (int d = 1; d < ndev && d < 64; ++d) {
                    cudaDeviceProp od{};
                    if (cudaGetDeviceProperties(&od, d) != cudaSuccess || od.integrated == 0 ||
                        std::strncmp(od.gcnArchName, ad.gcnArchName, 7) != 0) { all_igpu = false; (void) cudaGetLastError(); break; }
                }
            }
            strata::core::apply_arch_defaults(ad.gcnArchName, all_igpu);
            // SAGUARO_RDNA_MALL (PLAN-rdna-mall-residency, the idea from scoria): the MALL residency policy - the main
            // weight streams read non-temporal, the drafter / router / norms / K/V-window hot set keeps normal loads.
            // Resolved here, before any engine code reads it; the ACTIVE line is the card test's marker.
            strata::kernels::rdna_mall::init(ad.gcnArchName);
            if (strata::kernels::rdna_mall::env_requested()) {
                if (strata::kernels::rdna_mall::on())
                    std::fprintf(stderr, "saguaro rdna-mall: ACTIVE (%s: SAGUARO_RDNA_MALL=1 - the main weight streams "
                                         "read non-temporal, the hot set keeps normal loads)\n", ad.gcnArchName);
                else
                    std::fprintf(stderr, "saguaro rdna-mall: SAGUARO_RDNA_MALL=1 has no effect here (%s is not a "
                                         "gfx11 / gfx12 card)\n", ad.gcnArchName);
            }
#if defined(_WIN32)
            const bool win_host = true;
#else
            const bool win_host = false;
#endif
            // UMA mode (021-minipc): the Radeon 780M's firmware (gc 11.0.1 MES) resets the GPU when the kernel evicts the queues of a
            // process that has a dispatch in a barrier loop, and a registered host arena is what gets it evicted (notes-021-minipc.md).
            // So its expert arena stays unregistered.  SAGUARO_UMA_REGISTER=1 (or SAGUARO_ARENA_PIN_GIB=0) registers it as before.
            if (strata::core::igpu_uma_arena_default(ad.gcnArchName, all_igpu, win_host))
                strata::core::arena_uma_no_register_flag().store(true);
            // gfx1151 on Windows (#1630 capped a bare `--prefill auto` at 6144 for a 7900 XTX's commit charge): the Strix Halo has its
            // 8192 chunk back.  IQ3_S, 8K prompt: 691 -> 787 tok/s (one chunk streams 1,785 experts instead of 2,782), 64K 713 -> 748;
            // 4K is one chunk already.  SAGUARO_GFX1151_CHUNK=0 (or SAGUARO_GFX1151_DEFAULTS=0) keeps 6144.
            if (win_host && all_igpu && o.prefill_auto_bare && o.prefill_auto_cap > 0 && std::strncmp(ad.gcnArchName, "gfx1151", 7) == 0) {
                const char* c1 = std::getenv("SAGUARO_GFX1151_CHUNK");
                const char* d1 = std::getenv("SAGUARO_GFX1151_DEFAULTS");
                if (!(c1 != nullptr && c1[0] == '0') && !(d1 != nullptr && d1[0] == '0')) {
                    o.prefill_auto_cap = 0;
                    o.prefill_chunk = std::max<int64_t>(o.prefill_chunk, 8192);
                }
            }
        } else (void) cudaGetLastError();
    }
#endif
#if !defined(SAGUARO_USE_HIP) && !defined(SAGUARO_GPU_METAL)
    {   // CUDA sm_86 / sm_60: the switches that are exact AND faster there are on by default (saguaro_qfn/core/nv_defaults.hpp), when every
        // visible card has that one compute capability; before any engine code reads its switches, the user's own settings are kept
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess && nd > 0) {
            int m0 = 0, n0 = 0;
            bool same = cudaDeviceGetAttribute(&m0, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
                        cudaDeviceGetAttribute(&n0, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess;
            for (int d = 1; same && d < nd; ++d) {
                int m = 0, n = 0;
                same = cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && m == m0 && n == n0;
            }
            if (same) { strata::core::apply_nv_defaults(m0, n0); strata::core::apply_spec_adapt_default(m0, n0); }
        }
        (void) cudaGetLastError();
    }
#endif
#if defined(SAGUARO_USE_HIP) && !defined(_WIN32)
    if (o.prefill_auto_bare && o.prefill_auto_cap == 0) {
        // gfx1200 / gfx1201 (RDNA4, Linux): a bare `--prefill auto` may reach 16384 instead of 8192 (R9700, IQ3_S / Q2_0, 16K / 32K /
        // 64K prompts: +0.5 .. +5.8%, residuals identical to 8192).  The fit scan still picks a smaller chunk when the expert cache cannot lend
        // the buffers.  An explicit --prefill N, auto:N or SAGUARO_PREFILL_AUTO_MAX is never touched (prefill_auto_bare is false then).
        // SAGUARO_GFX12_DEFAULTS=0 or SAGUARO_GFX12_CHUNK=0 keeps 8192.
        const char* c0 = std::getenv("SAGUARO_GFX12_CHUNK");
        const char* d0 = std::getenv("SAGUARO_GFX12_DEFAULTS");
        cudaDeviceProp cp{};
        if (!(c0 != nullptr && c0[0] == '0') && !(d0 != nullptr && d0[0] == '0') &&
            cudaGetDeviceProperties(&cp, 0) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(cp.gcnArchName)) {
            o.prefill_auto_max = 16384;
            o.prefill_chunk = 16384;
            o.prefill_gfx12_16k = true;
            std::fprintf(stderr, "saguaro generate: gfx12: --prefill auto may take chunks up to 16384 (SAGUARO_GFX12_CHUNK=0 keeps 8192)\n");
        }
        (void) cudaGetLastError();
    }
#endif
#if defined(SAGUARO_HIP_GFX906)
    {   // #1728: the gfx906 build's kernels assume 64-lane waves; on a wave32 card they would fault or give wrong
        // numbers, so say so before the first launch (the ready-made wave32 engine is the one for those cards)
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) == cudaSuccess) {
            for (int d = 0; d < n_dev; ++d) {
                cudaDeviceProp wp{};
                if (cudaGetDeviceProperties(&wp, d) == cudaSuccess && wp.warpSize != 64) {
                    std::fprintf(stderr, "saguaro generate: this engine was built for gfx906 (wave64, SAGUARO_HIP_GFX906), but GPU %d "
                                         "(%s) has %d-lane waves: use the ready-made engine for that card, or hide it "
                                         "(HIP_VISIBLE_DEVICES)\n", d, wp.name, wp.warpSize);
                    return 2;
                }
            }
        } else (void) cudaGetLastError();
    }
#endif
    strata::core::set_coupled_draft(o.coupled_draft);
    {   // --host-core / SAGUARO_HOST_CORE, before the pool and the session pin any thread
        std::string hc = o.host_core;
        if (hc.empty())
            if (const char* e = std::getenv("SAGUARO_HOST_CORE")) hc = e;
        if (hc == "last") strata::kernels::cpu::set_host_core(strata::kernels::cpu::HostCore::Last);
        if (hc == "sibling") strata::kernels::cpu::set_host_core(strata::kernels::cpu::HostCore::Sibling);
    }
    {   // --pool-cores / SAGUARO_POOL_CORES (experimental, off by default), before the pool is built.  A list that cannot be read is
        // said and left out: the pool keeps its default placement (recommend, never force).
        std::string pc = o.pool_cores;
        if (pc.empty())
            if (const char* e = std::getenv("SAGUARO_POOL_CORES")) pc = e;
        if (!pc.empty()) {
            std::vector<int> cpus;
            std::string perr;
            if (strata::kernels::cpu::parse_pool_cores(pc, cpus, perr)) strata::kernels::cpu::set_pool_cores(cpus);
            else std::fprintf(stderr, "saguaro generate: --pool-cores: %s; the pool uses its default placement\n", perr.c_str());
        }
    }
    {   // --aux-cpus / SAGUARO_AUX_CPUS: read the CPUs this process may use now, before any thread is pinned; the plan
        // follows once the pool exists (it needs the workers' CPUs)
        std::string ac = o.aux_cpus;
        if (ac.empty())
            if (const char* e = std::getenv("SAGUARO_AUX_CPUS")) ac = e;
        std::string aerr;
        if (!strata::aux_cpus::configure(ac, aerr)) {
            std::fprintf(stderr, "saguaro generate: SAGUARO_AUX_CPUS: %s\n", aerr.c_str());
            return 2;
        }
    }
    strata::core::set_peer_portable(o.peer_device >= 1);   // multi-GPU: the Portable flag on mapped host buffers only with a peer device (before any allocation)
    {   // the RAM guard (parking, session save/restore): --memory-limit-mib, else SAGUARO_MEMORY_LIMIT_MIB, else none
        int64_t mib = o.memory_limit_mib;
        if (mib < 0) {
            const char* env = std::getenv("SAGUARO_MEMORY_LIMIT_MIB");
            if (env != nullptr && env[0] != '\0') {
                const size_t len = std::strlen(env);
                const auto parsed = std::from_chars(env, env + len, mib);
                if (parsed.ec != std::errc{} || parsed.ptr != env + len || mib < 0 || mib > INT64_MAX / (1024 * 1024)) {
                    std::fprintf(stderr, "SAGUARO_MEMORY_LIMIT_MIB needs a nonnegative integer within range (got \"%s\")\n", env);
                    return 2;
                }
            } else mib = 0;
        }
        strata::core::set_memory_limit_bytes((uint64_t) mib << 20);
        if (o.serve || mib > 0) {
            constexpr double GiB = 1073741824.0;
            const auto mem = strata::core::sample_host_memory();
            if (!mem) {
                std::fprintf(stderr, "saguaro generate: memory guard: the available RAM cannot be read; parking and session "
                                     "save/restore are refused\n");
            } else {
                std::fprintf(stderr, "saguaro generate: memory guard: limit %.1f GiB (source: %s), current %.1f GiB, "
                                     "reclaimable cache credited %.1f GiB; available %.1f GiB (MemAvailable %.1f GiB%s), "
                                     "floor %lld MiB\n",
                             (double) mem->limit / GiB, strata::core::memory_source_name(mem->source),
                             (double) mem->current / GiB, (double) mem->credit / GiB, (double) mem->available / GiB,
                             (double) mem->mem_available / GiB,
                             mib > 0 ? (", --memory-limit-mib " + std::to_string((long long) mib)).c_str() : "",
                             (long long) o.conversation_cache_min_free_mib);
            }
        }
    }
    if (o.serve && o.conversation_cache_mib > 0 && (o.prompt_cache == 0 || o.conversation_cache_slots == 0))
        std::fprintf(stderr, "saguaro serve: warning: conversation caching is disabled by %s\n",
                     o.prompt_cache == 0 ? "--prompt-cache 0" : "--conversation-cache-slots 0");
    // SAGUARO_PRIMARY_DEVICE: which VISIBLE device the engine's own session runs on.  The Windows HIP runtime
    // enumerates the cards in a fixed order no HIP_VISIBLE_DEVICES list can change (it only filters), so with a
    // slower card first a run could only put the model on it (RX 6600 before RX 6800).  0 (unset) is upstream's
    // behavior; the helper caches and the peer tier follow it, a layer split still assumes device 0 (see below).
    const int primary_device = [] {
        const char* v = std::getenv("SAGUARO_PRIMARY_DEVICE");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n > 0 ? n : 0;
    }();
    strata::core::set_primary_device(primary_device);
    // parking with --layer-split saves every stage (SavedConversation::stage_images)
    // Layer split (multi-GPU): the later stages run layers [K_i, K_i+1) on their own GPUs (--split-device, default
    // the next visible ones); "auto" places the K from each GPU's free VRAM once the weights are in (below).  KV
    // streaming and images (the server's GPU encoder) run across a split, also with parking and --batch.  Across
    // GPUs, not yet: control vectors, the helper caches (--expert-cache-remote), and lending cache slots to the
    // prompt path (each stage's prompt path has its own buffers).
    // --pcie-frac given: that one share is every stage's (the stages' own link probes are skipped), so a split over
    // a fast and a slow link cannot set the two apart from the command line (#485)
    const bool pcie_given = o.pcie_frac >= 0.0;
    std::vector<int64_t> split_at;
    std::vector<int> split_devs;
    bool split_auto = false, split_same = false;
    if (!o.layer_split.empty()) {
        int n_dev = 1;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) n_dev = 1;
        cudaGetLastError();
        auto ints = [](const std::string& str, auto& out) -> bool {
            using V = typename std::decay_t<decltype(out)>::value_type;
            size_t a = 0;
            while (a < str.size()) {
                size_t b = str.find(',', a);
                if (b == std::string::npos) b = str.size();
                const std::string t = str.substr(a, b - a);
                if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos) return false;
                out.push_back((V) std::atoll(t.c_str()));
                a = b + 1;
            }
            return !out.empty();
        };
        split_auto = o.layer_split == "auto";
        bool ok = o.serve && (split_auto || ints(o.layer_split, split_at));
        if (ok && !o.split_device.empty()) ok = ints(o.split_device, split_devs);
        else if (ok)
            for (int d = 1; d < n_dev && (split_auto || split_devs.size() < split_at.size()); ++d) split_devs.push_back(d);
        if (ok && !split_auto && split_devs.empty() && split_at.size() == 1) split_devs.push_back(0);   // one GPU
        split_same = ok && split_devs.size() == 1 && split_devs[0] == 0 && !split_auto;
        if (split_same && o.conversation_cache_mib > 0 && o.conversation_cache_slots > 0 && o.prompt_cache > 0) {
            std::fprintf(stderr, "saguaro serve: conversation parking does not support a layer split on one GPU "
                                 "(--split-device 0); disable parking with --conversation-cache-mib 0\n");
            return 2;
        }
        if (ok && split_auto && split_devs.empty()) {
            std::fprintf(stderr, "saguaro generate: --layer-split auto: one GPU visible, so no split\n");
            o.layer_split.clear();
            split_auto = false;
        } else if (ok) {
            ok = (split_auto || split_at.size() == split_devs.size()) && split_devs.size() < (size_t) SplitDrive::kMax;
            for (size_t i = 0; ok && i < split_at.size(); ++i) ok = split_at[i] >= 2 && (i == 0 || split_at[i] > split_at[i - 1]);
            for (size_t i = 0; ok && !split_same && i < split_devs.size(); ++i) {
                ok = split_devs[i] > 0 && split_devs[i] < n_dev;
                for (size_t j = 0; ok && j < i; ++j) ok = split_devs[i] != split_devs[j];
            }
        }
        if (!ok) {
            std::fprintf(stderr, "saguaro generate: --layer-split K[,K2..]|auto needs --serve, rising K from 2, and one "
                                 "distinct GPU per K in --split-device (1..%d; or 0 with one K: the same GPU). K is the "
                                 "FIRST LAYER of each later GPU, not a count of layers per card: \"24,36,42\" for 4 "
                                 "GPUs, not \"24,12,6,6\" (got \"%s\")\n", n_dev - 1, o.layer_split.c_str());
            return 2;
        }
    }
    bool multi_gpu = !split_devs.empty() && !split_same;   // cleared by --split-skip-if-fits before any stage loads
    // SAGUARO_PRIMARY_DEVICE: a later stage's list (`--split-device` values must be > 0) still assumes the
    // primary is device 0 - refuse the combination rather than mis-place a stage.  The peer tier takes the
    // primary into account (peer_experts.cpp).
    if (primary_device != 0 && !o.layer_split.empty()) {
        std::fprintf(stderr, "saguaro generate: SAGUARO_PRIMARY_DEVICE %d is not supported with a layer split yet\n",
                     primary_device);
        return 2;
    }
    bool split_own_auto = false;   // #340: the split keeps own prompt buffers by its rule (not --no-prefill-borrow)
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        std::fprintf(stderr, "saguaro generate: --shared-expert-arena backs the resident arena and cannot be used with --mmap-experts\n");
        return 2;
    }
    if (o.resident_cpu_experts && (!o.mmap_experts || o.expert_profile.empty())) {
        std::fprintf(stderr, "saguaro generate: --resident-cpu-experts requires --mmap-experts and a static --expert-profile\n");
        return 2;
    }
    const bool remote_caches = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 ||
                               o.expert_cache_remote[2] > 0;
    // A layer split keeps the resident RAM mode: every stage's GPU cache is left out of the RAM copy, and an adaptive
    // swap copies an evicted expert back from the card that owns its layer (resident_stage_swaps).
    // The helper-GPU caches are allowed beside the resident RAM mode too: their experts are left out of the RAM copy
    // like a stage's (below), the helpers' refills read through the source (the RAM copy when it holds the bytes),
    // and the two adaptive tiers already keep each other's experts out (helper_holds in the primary's candidates,
    // RemoteExpertOpt::adapt's resident table).  Measured on RX 6800 + RX 6600, Windows (docs/SECOND_GPU.md).
    // the helper-GPU expert caches (--expert-cache-remote, docs/SECOND_GPU.md): CUDA1..3 on one GPU; with a layer
    // split, the visible GPUs no stage runs on, in order
    int remote_dev[3] = {1, 2, 3};
    if (primary_device != 0) {
        // SAGUARO_PRIMARY_DEVICE: the helpers are the visible devices except the primary, in order
        int n_vis = 1;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || n_vis < 1) n_vis = 1;
        cudaGetLastError();
        int k = 0;
        for (int d = 0; d < n_vis && k < 3; ++d)
            if (d != primary_device) remote_dev[k++] = d;
        for (; k < 3; ++k) remote_dev[k] = -1;
    }
    if (multi_gpu) {
        if (o.expert_profile.empty()) {
            std::fprintf(stderr, "saguaro generate: a layer split across GPUs needs --expert-profile\n");
            return 2;
        }
        // A STAGE'S PROMPT PATH BORROWS FROM THAT STAGE'S OWN EXPERT CACHE.  This used to set
        // `no_prefill_borrow = true` - "each stage's prompt path has its own buffers" - which is true, but it is
        // a reason to give each stage its own LOAN, not a reason to make every stage withhold a chunk-sized
        // reserve from its cache for the whole session.  Forced on, it also collapsed `--prefill auto` to 2048
        // (below) and skipped the lend arm, so a stage paid for its prompt buffers twice over: once in VRAM it
        // never got back, once in the smaller chunk.  At `--prefill 5524` that reserve is 3.8 GiB per stage,
        // more than either 8 GB card had - which is how adding two GPUs to the two 12 GB ones lost 260K.
        // The loan is the tail of the stage's own cache (see `PfPart` in the serve block); outside the prompt
        // that tail is expert cache, so a large chunk costs a stage nothing permanent.
        // #340 - BUT A LOAN IS NOT FREE PER REQUEST: every stage streams the lent experts during the prompt and
        // copies them back after it, so on cards that hold (nearly) every expert of their layers a 2K prompt read
        // 37% slower than 0.1.29's own buffers (2x RX 9070 XT / R9700: 1570 -> 990 tok/s; 2x A5000 in #340: -35%).
        // So a split keeps 0.1.29's own buffers (2048-token chunks, priced into the split search) when they are a
        // small part of every card - at most 12% of its VRAM (16 GB and larger cards) - and borrows on smaller cards,
        // where the reserve would cost the cache (and the context) the paragraph above is about.  Measured with own
        // buffers on the 9070 XT + R9700: 2K 1588 tok/s, 16K 2006 (0.1.29 1568 / 1935, 0.1.31 993 / 1852).
        // OPT-IN (the owner's choice for 0.1.32): own buffers change which experts a full card keeps resident, so the
        // split's output differs from 0.1.31's; the default borrows as 0.1.31 did - with the concurrent refill and the
        // 96-blob split ring that alone gave 2K +27%, 16K +5% over 0.1.31, decode unchanged, output identical.
        // SAGUARO_SPLIT_OWN=auto: the 12% rule above; 1: own buffers on any cards; unset/0: borrow.
        // --split-skip-if-fits keeps the loans (it can fall back to one GPU, which must stay as it is).
        const char* own_env = std::getenv("SAGUARO_SPLIT_OWN");
        if (!o.no_prefill_borrow && !o.split_skip_if_fits && own_env != nullptr && own_env[0] != '0') {
            const char* v = std::string(own_env) == "auto" ? nullptr : own_env;
            bool own = v ? v[0] == '1' : true;
            // the buffers of a 2048-token chunk (or the --prefill one) + a 96-blob ring (as split_pf_mib prices them)
            const int64_t own_chunk = o.prefill_auto || o.prefill_chunk <= 0 ? 2048 : o.prefill_chunk;
            const int64_t reserve_mib = 160 + (own_chunk * 680) / 1024 + 96 * 4;
            std::string why;
            if (!v) {
                std::vector<int> devs = {0};
                for (const int d : split_devs) devs.push_back(d);
                for (const int d : devs) {
                    cudaDeviceProp prop{};
                    if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) { cudaGetLastError(); own = false; break; }
                    const int64_t total_mib = (int64_t) (prop.totalGlobalMem >> 20);
                    if (reserve_mib * 100 > 12 * total_mib) {
                        own = false;
                        why = "CUDA" + std::to_string(d) + " has " + std::to_string(total_mib) + " MiB";
                        break;
                    }
                }
            }
            if (own) {
                o.no_prefill_borrow = true;
                split_own_auto = true;
                std::fprintf(stderr, "saguaro generate: layer split: every stage keeps its own prompt buffers (~%lld MiB "
                                     "each, %lld-token chunks)%s\n", (long long) reserve_mib, (long long) own_chunk,
                             v ? " (SAGUARO_SPLIT_OWN=1)" : "");
            } else if (!why.empty()) {
                std::fprintf(stderr, "saguaro generate: layer split: the prompt paths borrow from the caches (%s)\n",
                             why.c_str());
            }
        }
        int n_vis = 1;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || n_vis < 1) n_vis = 1;
        cudaGetLastError();
        int next_free = 1;
        for (int r = 0; r < 3; ++r) {
            if (o.expert_cache_remote[(size_t) r] <= 0) continue;
            while (next_free < n_vis &&
                   std::find(split_devs.begin(), split_devs.end(), next_free) != split_devs.end()) ++next_free;
            if (next_free >= n_vis) {
                std::fprintf(stderr, "saguaro generate: --expert-cache-remote with a layer split needs a GPU that runs no "
                                     "stage (%d visible, %zu used by the split)\n", n_vis, split_devs.size() + 1);
                return 2;
            }
            remote_dev[r] = next_free++;
        }
        std::string devs;
        for (const int d : split_devs) devs += (devs.empty() ? "" : ",") + std::to_string(d);
        std::fprintf(stderr, "saguaro generate: layer split across %zu GPUs: CUDA0, then CUDA%s (split %s)\n",
                     split_devs.size() + 1, devs.c_str(), o.layer_split.c_str());
    }
#if defined(SAGUARO_USE_HIP)
    {
        // every GPU this run uses must be an architecture the binary has code for (a gfx1100 build on a gfx1201
        // card would otherwise fail later with "invalid device function")
        std::vector<int> used{primary_device};   // SAGUARO_PRIMARY_DEVICE: the primary is not always 0
        if (multi_gpu) used.insert(used.end(), split_devs.begin(), split_devs.end());
        for (int r = 0; r < 3; ++r)
            if (o.expert_cache_remote[(size_t) r] > 0) used.push_back(remote_dev[r]);
        for (const int d : used) {
            if (const std::string why = strata::core::gpu_arch_problem(d); !why.empty()) {
                std::fprintf(stderr, "saguaro generate: %s\n", why.c_str());
                return 1;
            }
        }
    }
#endif
    // bl33 --repeatable (level 1): SAGUARO_REPEATABLE=1 is the same switch as --repeatable (the serve config's
    // "repeatable": true becomes the flag).  Refused settings exit 2 naming the flag, before any of the blocks below
    // read them; otherwise the level-1 overrides are in force from here on (the dflash2 warm-up below is gated on
    // adapt_every > 0, the PCIe default block on pcie_frac < 0 - both see the pinned values).
    if (!o.repeatable && strata::program::repeatable_env(std::getenv("SAGUARO_REPEATABLE"))) o.repeatable = true;
    if (o.repeatable) {
        if (const std::string why = apply_repeatable(o); !why.empty()) {
            std::fprintf(stderr, "saguaro generate: --repeatable refuses %s\n", why.c_str());
            return 2;
        }
        std::fprintf(stderr, "saguaro generate: --repeatable (level 1): chunk %lld%s pcie 0 adapt off elastic-give off "
                             "batch 1 (the one slot)%s; the same prompt gives the same tokens on every start\n",
                     (long long) o.prefill_chunk, o.prefill_chunk > 0 ? "" : " (0: the token path)",
                     o.serve ? ", one request in the slot at a time" : "");
    }
    // PLAN-p3-delete-solo-session: --prefill-head-alias unloads the output head around the main context's request reads; under --serve every
    // read goes into a slot beside the decode windows, which keep reading the head
    if (o.serve && o.prefill_head_alias) {
        o.prefill_head_alias = false;
        std::fprintf(stderr, "saguaro generate: WARNING: --prefill-head-alias is off under --serve: every prompt is read "
                             "into its slot while the other slots decode with the output head\n");
    }
    if (o.prefill_auto && (o.no_prefill_borrow || o.expert_profile.empty())) {
        o.prefill_auto = false;       // nothing to lend from: the buffers are reserved for the session, so keep them small
        o.prefill_chunk = 2048;
    }
    if (!have_tokens && o.serve) {   // plan v0.3 P8: requests bring their own tokens
        o.tokens = {248045};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        std::fprintf(stderr, "saguaro generate: --tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)\n");
        usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "mmap" && o.ple_io != "ram" && o.ple_io != "auto") ||
        o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        std::fprintf(stderr, "saguaro generate: invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us\n");
        return 2;
    }
    if (o.kv == "q4") o.kv = "q4_0";
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "k8v4") {
        std::fprintf(stderr, "saguaro generate: --kv must be fp16, int8, q4_0 or k8v4\n");
        return 2;
    }
    strata::core::qsa_set_kv_int8(o.kv == "int8");
    strata::core::qsa_set_kv_q4(o.kv == "q4_0");   // PR #21: 4-bit codes after a Hadamard rotation (kv_q4.hpp)
    // SAGUARO_KV_ROT=1: INT8 K/V through the Hadamard rotation --kv q4_0 already uses. Opt-in: first-token KL to
    // fp16 K/V improved on an NVFP4 pack (0.0066 -> 0.0051) but not on IQ2_XS (0.0022 -> 0.0054)
    const char* kv_rot = std::getenv("SAGUARO_KV_ROT");
    strata::core::qsa_set_kv_int8_rotate(kv_rot != nullptr && kv_rot[0] == '1');
    if (kv_rot != nullptr && kv_rot[0] == '1' && o.kv == "int8")
        std::fprintf(stderr, "saguaro generate: SAGUARO_KV_ROT=1: INT8 K/V through the Hadamard rotation (opt-in)\n");
    strata::core::qsa_set_kv_hybrid(o.kv == "k8v4");   // K8V4: INT8 K + rotated Q4_0 V, 816 B/cell
    if (o.kv_resident < 0) {
        std::fprintf(stderr, "saguaro generate: --kv-resident must be >= 0\n");
        return 2;
    }
    strata::core::qsa_set_kv_resident(o.kv_resident);
    // SAGUARO_IDX_FP16=1 (opt-in): the QSA indexer's pooled keys as fp16, half their VRAM (qsa.hpp; HIP builds only)
    if (const char* e = std::getenv("SAGUARO_IDX_FP16");
        e != nullptr && e[0] == '1' && !strata::kernels::qsa_set_idx_fp16(true))
        std::fprintf(stderr, "saguaro generate: SAGUARO_IDX_FP16=1 is ignored: only HIP builds have the FP16-key scorers; "
                             "the indexer keys stay FP32\n");
    // --draft dmtp where it cannot run (several conversations, pipelined windows): the MTP drafts with its own
    // window (--spec 3, the setup's), not DMTP's 8 - an MTP chain of 7 accepts little past its third draft.
    // A layer split runs DMTP since bl36 (the taps are gathered to the drafter's card, the last stage's - it
    // holds the head, as the MTP does; mtp_first's first-card drafter is not supported on a split)
    if (o.draft == "dmtp" && (o.batch > 0 || o.pipeline_windows > 0)) {
        std::fprintf(stderr, "saguaro generate: --draft dmtp is for one conversation at a time (not --batch or "
                             "--pipeline-windows): the MTP drafts instead, --spec %d -> %d\n", o.spec, std::min(o.spec, 3));
        o.draft = "mtp";
        o.spec = std::min(o.spec, 3);
    }
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer; the draft policy (saguaro_qfn/spec/draft_policy.hpp) takes one only where it pays. Code
    // edits +6-11%, ordinary text unchanged (bench/results/2026-09-27-spec). --suffix-draft 0 turns it off.
    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);   // kVerifyMaxT
    }
    // --lookup-chain (opt-in): the MTP keeps its windows; a lookup chained after its drafts may lengthen one by up to K.
    // Sized from the cap actually in force: the suffix block above may already have raised --spec to --spec+2, so sizing
    // from mtp_max_t left K=1 and K=2 with a window identical to not passing the flag at all.
    if (o.lookup_chain > 0 && o.spec >= 2) {
        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;
        const int chain_base = o.spec;
        o.spec = std::max(chain_base, std::min(std::max(chain_base, o.mtp_max_t) + o.lookup_chain, 8));  // kVerifyMaxT
    }
    // dflash2-kern: right after the start the resident experts are the profile's, not this text's; a speculative round carries
    // 2-5 tokens, so the adaptive tier (one swap round per adapt_every VERIFY rounds) learned the text 2-5 times slower per
    // token.  For the first SAGUARO_SPEC_ADAPT_WARM rounds it swaps every SAGUARO_SPEC_ADAPT_EVERY rounds (set per card by
    // nv_defaults, where measured); later the normal interval.  An explicit --adapt-every is kept as it is.
    if (!o.adapt_every_given && o.spec >= 2 && o.adapt_every > 0) {
        const char* e = std::getenv("SAGUARO_SPEC_ADAPT_EVERY");
        const char* w = std::getenv("SAGUARO_SPEC_ADAPT_WARM");
        const int n = e ? std::atoi(e) : 0;
        const long long wr = w ? std::atoll(w) : 0;
        if (n > 0 && n < o.adapt_every && wr > 0) { o.adapt_warm_every = n; o.adapt_warm_rounds = wr; }
    }
    strata::core::layer_set_shared_early(!o.shared_late);
    if (!o.native_preset.empty()) {
        try {
            // every shard of the model (<name>-0000N-of-0000M.gguf beside --native).  A missing shard is an error
            // here: it used to be skipped, leaving a model with some tensors absent and a later error, or none.
            o.native_shards = strata::gguf_split_paths(o.native_preset);
            // a model family Strata recognises but has no engine path for yet (Qwen3.6-35B-A3B) is refused here,
            // with a message that says so, before anything else about the file is judged
            {
                const strata::GgufFile meta(o.native_shards.front());
                const std::string why = strata::model_family_not_supported(strata::model_family(meta));
                if (strata::model_family(meta) != strata::ModelFamily::Unknown && !why.empty()) {
                    std::fprintf(stderr, "saguaro generate: --native %s: %s\n", o.native_preset.c_str(), why.c_str());
                    return 2;
                }
            }
            // --ple-gguf defaults to the shard that holds the PLE table, found by name: shard 2 of the ISTA files
            // and of Unsloth's UD-Q4_K_XL, shard 1 of Swift's
            if (o.ple_gguf.empty() && !o.no_ple) {
                const strata::GgufModel model(o.native_shards);
                size_t at = 0;
                if (model.find("per_layer_token_embd.weight", &at) != nullptr) o.ple_gguf = o.native_shards[at];
                // Qwen4 (PR 33626): PLE is optional; a file without the key and the table runs with the PLE layer off
                else if (model.meta().get("qwen4exp.ple.layers") == nullptr) {
                    o.no_ple = o.ple_absent = true;
                    std::fprintf(stderr, "saguaro generate: --native %s carries no PLE n-gram embeddings (Qwen4): the "
                                         "PLE layer is off\n", o.native_preset.c_str());
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "saguaro generate: --native %s: %s\n", o.native_preset.c_str(), e.what());
            return 2;
        }
        if ((o.no_ple && !o.ple_absent) || o.ple_gguf.empty() != o.ple_absent) {
            std::fprintf(stderr, "saguaro generate: --native requires --ple-gguf (the PLE key is native too), and no "
                                 "shard of the model holds per_layer_token_embd.weight\n");
            return 2;
        }
        o.stream_token = true;
        o.gr_native_mmvf = true;
        o.native_bf16 = o.native_bf16_extra = true;
        o.native_ple_key = o.native_moe_combine = o.native_gdn = o.native_router = true;
        o.native_qsa = o.native_qsa_indexer = o.native_rope = o.native_ple_postops = true;
        if (o.no_ple) o.native_ple_key = o.native_ple_postops = false;   // a PLE-less Qwen4 file
        if (o.native_head_gguf.empty()) o.native_head_gguf = o.native_preset;
        if (o.native_dense_gguf.empty()) {
            // every shard of the model (<name>-0000N-of-0000M.gguf beside --native), then the PLE shard: a split
            // may put any layer in any shard (Swift's GGUFs: layers 13-47 in shard 2, the PLE table in shard 1)
            o.native_dense_gguf = o.native_shards;
            // a PLE-only table (tools/ple_fp8_pack.py: architecture strata-ple) holds no projections
            bool ple_only = false;
            try {
                strata::GgufFile pg(o.ple_gguf);
                if (const strata::MetaValue* v = pg.get("general.architecture")) ple_only = v->s == "strata-ple";
            } catch (const std::exception&) {}
            if (!ple_only &&
                std::find(o.native_dense_gguf.begin(), o.native_dense_gguf.end(), o.ple_gguf) == o.native_dense_gguf.end())
                o.native_dense_gguf.push_back(o.ple_gguf);
        }
        // Plan v0.3 (24 Sep): the CPU experts stay on the VNNI kernel.  The llama.cpp-CPU-exact q8_0 contract
        // cost 27.0 vs 17.2 ms/token of pool time and G-C does not need it; `--cpu-oracle-q8-0` still selects it.
    }
    // Set before the first session sizing (the layer split's estimates below): qsa_state_bytes reads them to leave the
    // RoPE table out (SAGUARO_ROPE_TABLE_LAZY)
    strata::kernels::native_qsa_indexer_set_enabled(o.native_qsa_indexer);
    strata::kernels::native_rope_set_enabled(o.native_rope);
    // SAGUARO_ROPE_TABLE_LAZY=1 (opt-in): the session's RoPE table is left out when nothing reads it (layer.hpp); a loaded
    // MTP keeps it, as its drafter's non-native rope path would read it.  (This tree's --draft dflash2 needs --mtp, so a
    // drafter run always loads the MTP layer: no separate dflash2-alone case.)
    if (const char* e = std::getenv("SAGUARO_ROPE_TABLE_LAZY"); e != nullptr && e[0] == '1') {
        const bool mtp_loads = !o.mtp.empty();
        strata::core::qsa_set_rope_table_lazy(!mtp_loads);
        if (mtp_loads)
            std::fprintf(stderr, "saguaro generate: SAGUARO_ROPE_TABLE_LAZY=1 is ignored with --mtp: the RoPE table is built\n");
    }
    if (o.logits_stride > 1 && (o.max_new != 1 || o.dump_logits.empty())) {
        std::fprintf(stderr, "saguaro generate: --logits-stride > 1 requires --max-new 1 and --dump-logits\n");
        return 2;
    }
    if (o.no_ple && !o.ple_gguf.empty()) {
        std::fprintf(stderr, "saguaro generate: --no-ple and --ple-gguf are mutually exclusive\n");
        return 2;
    }
    if (o.native_ple_postops && o.no_ple) {
        std::fprintf(stderr, "saguaro generate: --native-ple-postops requires PLE enabled\n");
        return 2;
    }
    if (!o.no_ple && o.ple_gguf.empty()) {
        std::fprintf(stderr, "saguaro generate: --ple-gguf is required; --no-ple explicitly enables a diagnostic ablation\n");
        return 2;
    }
    // P7 audit: positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        std::fprintf(stderr, "saguaro generate: --max-context must be below 2^31\n");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        std::fprintf(stderr, "saguaro generate: positive --max-new and --max-context must fit the prompt and generation\n");
        return 2;
    }
    // THE ROPE KNOBS (rope_scaling.hpp).  Anything invalid dies here, at second zero, rather than becoming a
    // NaN angle inside one of the twelve QSA layers.  Only the RANGES are checked - the config itself is
    // resolved after the model file has had its say, right before session_init.
    strata::kernels::RopeScaling rope_cfg;   // type filled here; the rest at the resolution below
    // SAGUARO_YARN_ELASTIC (on by default for a YaRN config since PA9; =0 opts out): each conversation runs plain
    // RoPE until it is about to write past the original context (yarn_thr) - a prompt that long, or a reply
    // crossing it - then the configured YaRN (rope_cfg) for the rest of its life
    bool yarn_rows = false;
    int64_t yarn_thr = 0;
    // seam S3 (qfn-host-u1a-143 unit 1a): kSoloPinAhead is the header's constant (the serve loop reads it)
    {
        using RST = strata::kernels::RopeScalingType;
        // an absent --rope-scaling (the empty default) leaves the type to the model file's rope keys,
        // resolved below; anything present must be one of the three names
        if (o.rope_scaling == "none") rope_cfg.type = RST::None;
        else if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
        else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
        else if (!o.rope_scaling.empty()) {
            std::fprintf(stderr, "saguaro generate: --rope-scaling must be none, linear or yarn (got '%s')\n",
                         o.rope_scaling.c_str());
            return 2;
        }
        // every knob FINITE first: `atof("nan")` is NaN, and a NaN passes every range comparison below
        for (const double v : {o.rope_scale, o.rope_freq_base, o.rope_freq_scale, o.yarn_orig_ctx, o.yarn_ext_factor,
                               o.yarn_attn_factor, o.yarn_beta_fast, o.yarn_beta_slow})
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "saguaro generate: a rope scaling knob is not a finite number (%g)\n", v);
                return 2;
            }
        // 0 is the absent default; an explicit factor must extend, not shrink
        if (o.rope_scale != 0 && o.rope_scale < 1.0) {
            std::fprintf(stderr, "saguaro generate: --rope-scale %g must be >= 1 (it extends the context, not shrinks it)\n",
                         o.rope_scale);
            return 2;
        }
        if (o.rope_freq_base != 0 && o.rope_freq_base <= 1.0) {
            std::fprintf(stderr, "saguaro generate: --rope-freq-base must be a base above 1 (0 = the model's)\n");
            return 2;
        }
        if (o.rope_freq_scale < 0 || o.yarn_orig_ctx < 0 || o.yarn_ext_factor < -1.0 || o.yarn_attn_factor <= 0 ||
            o.yarn_beta_fast <= 0 || o.yarn_beta_slow <= 0) {
            std::fprintf(stderr, "saguaro generate: invalid rope scaling knob (see usage: --yarn-ext-factor <0 = auto, "
                                 "--yarn-orig-ctx 0 = default, the rest positive)\n");
            return 2;
        }
    }
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0 || std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                           [](int slots) { return slots < 0; }) ||
        (o.expert_cache_remote[1] > 0 && o.expert_cache_remote[0] == 0) ||
        (o.expert_cache_remote[2] > 0 && o.expert_cache_remote[1] == 0)) {
        std::fprintf(stderr, "saguaro generate: invalid sampling or resource parameter\n");
        return 2;
    }
    if (o.expert_cache_remote_placement != "stripe" && o.expert_cache_remote_placement != "layer") {
        std::fprintf(stderr, "saguaro generate: --expert-cache-remote-placement must be stripe or layer\n");
        return 2;
    }
    if (o.remote_expert_opt && !o.serve) {
        std::fprintf(stderr, "saguaro generate: --remote-expert-opt requires --serve\n");
        return 2;
    }
    // the peer tier is the second card's only user: a layer split or a remote expert cache would put a second engine
    // part (and a second copy of the same experts) on it
    if (o.peer_device >= 1 && (!o.layer_split.empty() || o.expert_cache_remote[0] > 0)) {
        std::fprintf(stderr, "saguaro generate: --peer-device cannot be combined with %s\n",
                     !o.layer_split.empty() ? "--layer-split (use one or the other)"
                                            : "--expert-cache-device1..3 (the peer tier already caches experts there)");
        return 2;
    }

    if (o.native_flash_attn_short && o.max_context > 256) {
        std::fprintf(stderr, "saguaro generate: --native-flash-attn-short requires --max-context <=256\n");
        return 2;
    }
    if (o.native_flash_attn_short && (o.gpu_only_full || o.graph_only || o.gpu_stages)) {
        std::fprintf(stderr, "saguaro generate: --native-flash-attn-short requires the normal decode loop for status validation\n");
        return 2;
    }
    // The whole-model graph measurements replay every layer through CUDA0's session, which a layer split carves to
    // CUDA0's own range - the answer would read another stage's state.  Refused here rather than at the call, so
    // the reason is visible before 55 GB is loaded.
    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        std::fprintf(stderr, "saguaro generate: --gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them without --layer-split\n");
        return 2;
    }
    if (!o.native_head_gguf.empty()) {
        try {
            o.native_head_shards = o.native_head_gguf == o.native_preset ? o.native_shards
                                                                         : strata::gguf_split_paths(o.native_head_gguf);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "saguaro generate: --native-head-gguf %s: %s\n", o.native_head_gguf.c_str(), e.what());
            return 2;
        }
    }
    if (o.native_ple_key && (o.native_dense_gguf.empty() || o.no_ple)) {
        std::fprintf(stderr, "saguaro generate: --native-ple-key requires PLE and --native-dense-gguf\n");
        return 2;
    }
    if (o.cpu_oracle_q8_0 && (o.expert_cache != 0 || !o.expert_profile.empty())) {
        std::fprintf(stderr, "saguaro generate: --cpu-oracle-q8-0 cannot be combined with --expert-cache or --expert-profile until the GPU expert contract matches\n");
        return 2;
    }

    // **BEFORE ANYTHING ELSE.**  The CPU expert kernel is AVX-512 (VNNI + VBMI) and its translation unit is
    // compiled `/arch:AVX512`, so on a CPU without those features it does not fail - it executes an illegal
    // instruction at some unpredictable token.  Refusing at second zero is the whole point of P2.S3's check.
    strata::kernels::cpu::expert_set_oracle_q8_0(o.cpu_oracle_q8_0);
    // ... and nothing runs on a CPU without AVX2: every CPU expert kernel is AVX2 at least (the AVX-512 ones are
    // chosen above it), and so is ggml-cpu in the release build, which the native pack's layout load initializes
    // next.  Refused here, by name, rather than an illegal instruction in the first expert.
    // The experimental older-CPU build (SAGUARO_ISA_FLOOR=avx|none, compiled on that PC; #394 #595 #623) has ggml-cpu
    // for that floor, so a native pack's experts run there on ggml-cpu (every AVX2 kernel is behind cpu_avx2_ok).
    const char* isa_floor = strata::kernels::cpu::isa_floor_build();
#if defined(SAGUARO_GPU_METAL)   // Apple Silicon: every expert is on the GPU; ggml-cpu (NEON) is the only CPU expert code
    strata::core::model_step().set_model_shard(o.native_preset.c_str());   // the decode window reads the model GGUF itself
    o.mmap_experts = true;   // ... experts included: no resident copy of them (the GGUF shards in place)
    // the streamed expert arena ranks its slots by a profile (metal/src/engine/window.cpp, stream_arena), which it
    // looks up itself (SAGUARO_METAL_EXPERT_PROFILE, else Strata's data/expert-profile.bin, which Saguaro does not
    // ship): --expert-profile is that profile here too.  A SAGUARO_METAL_EXPERT_PROFILE already set still wins.
    if (!o.expert_profile.empty()) setenv("SAGUARO_METAL_EXPERT_PROFILE", o.expert_profile.c_str(), 0);
    if (false) {
#else
    if (!strata::kernels::cpu::cpu_avx2_ok() && isa_floor[0] == '\0') {
#endif
        std::fprintf(stderr, "saguaro generate: this CPU (%s) does not support AVX2 with FMA and F16C, which this engine's "
                             "CPU expert kernels need; Saguaro runs on Intel Haswell (2013), AMD Zen (2017) or newer. "
                             "Older CPUs are EXPERIMENTAL and slow: setup compiles an engine for them on this PC "
                             "(SAGUARO_ISA_FLOOR, see \"Older CPUs\" in docs/INSTALL.md)\n",
                     strata::kernels::cpu::cpu_name().c_str());
        return 2;
    }
    if (isa_floor[0] != '\0') {
        const bool avx_floor = std::strcmp(isa_floor, "avx") == 0;
        if (avx_floor ? !strata::kernels::cpu::cpu_avx1_ok() : !strata::kernels::cpu::cpu_sse42_ok()) {
            std::fprintf(stderr, "saguaro generate: this engine is the older-CPU build for %s, which this CPU (%s) does "
                                 "not have%s\n", avx_floor ? "AVX" : "SSE4.2 with POPCNT",
                         strata::kernels::cpu::cpu_name().c_str(),
                         avx_floor ? "; compile it with SAGUARO_ISA_FLOOR=none" : "");
            return 2;
        }
        if (!strata::kernels::cpu::cpu_avx2_ok())
            std::fprintf(stderr, "saguaro generate: EXPERIMENTAL older-CPU build (ggml-cpu for %s): this CPU has no AVX2, "
                                 "so the CPU's experts run on ggml-cpu's kernels - expect it to be slow\n", isa_floor);
        else
            std::fprintf(stderr, "saguaro generate: this is the older-CPU build (ggml-cpu for %s); this CPU has AVX2, "
                                 "and the normal build is faster on it\n", isa_floor);
    }

    std::string err;
    if (!o.native_head_gguf.empty() && !o.stream_token) {
        std::fprintf(stderr, "--native-head-gguf requires --stream-token\n");
        return 2;
    }
    // Plan v0.3 P6: where the experts live.  A native pack (tools/iq_pack.py: the IQ2_XS / IQ3_XXS files) keeps
    // every quantized tensor in its GGUF form, so it needs --native (the dense projections, head and embedding
    // come from the model file) and runs its experts in verify windows only (--spec).
    {
        const strata::core::ModelGeometry g0 = strata::core::kCompiledGeometry;   // (the loaded shape: 48 x 512, or 40 x 256)
        if (!strata::kernels::cpu::expert_layout_load(o.pack, g0.n_layers, g0.n_expert, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        // Every layer's formats must have GPU expert kernels and a prompt-path dequantizer, checked here, before
        // anything is allocated: an unsupported down type used to exit from inside the first verify window, and
        // an unsupported dequant type left the prompt path's fp16 buffer unwritten.
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            if (!strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) {
                std::fprintf(stderr, "saguaro generate: layer %lld's experts are %s/%s (ggml types %d/%d), which this "
                                     "engine has no GPU kernels for\n", (long long) l,
                             strata::ggml_type_name((uint32_t) f.gu_type), strata::ggml_type_name((uint32_t) f.d_type),
                             f.gu_type, f.d_type);
                return 1;
            }
#if defined(SAGUARO_PREFILL_MMQ)
            // MODEL-UPDATE Phase 1: the K-quants' prompt kernels (SAGUARO_MMQ_KQ, on by default since PA9) are a library of their own on CUDA
            // (saguaro_kq): asking for the formats opens it now, before the expert cache takes the free VRAM
            (void) strata::prefill::mmq::supported(f.gu_type);
            (void) strata::prefill::mmq::supported(f.d_type);
#endif
        }
        // APR (prism.hadamard) packs: every expert path rotates its activations (CPU pool: native_quant_act / _h;
        // GPU verify, remote GPUs, prompt FP16 path: hadamard_rows).  Validated end to end on CUDA (sm_86, sm_89 with
        // a two-GPU layer split and peer decode, sm_120) and on HIP gfx1151.  Other HIP architectures run the same
        // kernels but have not been run end to end with such a pack: said here, not refused (the P2P prompt peer
        // says the same in Prefill::set_peer).  The former opt-in STRATA_APR is no longer read.
        if (strata::kernels::cpu::hadamard_spec().any()) {
            std::fprintf(stderr, "saguaro generate: APR pack: Hadamard-folded experts (block %d)\n",
                         strata::kernels::cpu::hadamard_spec().block);
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)
            int dev = 0;
            cudaDeviceProp p{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
                std::string arch(p.gcnArchName);
                if (const size_t colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
                if (arch != "gfx1151")
                    std::fprintf(stderr, "saguaro generate: warning: Hadamard-folded experts are validated end to end "
                                         "on gfx1151 among AMD GPUs, not yet on %s\n", arch.c_str());
            } else {
                (void) cudaGetLastError();
            }
#endif
        }
    }
    const bool native_pack = strata::kernels::cpu::expert_layout().native;
    // SAGUARO_MMQ_DIRECT: the room each sized expert slot keeps after its blob (0 unless it is on: the slot costs and
    // the arena are then today's, byte for byte)
    const int64_t slot_guard = native_pack ? (int64_t) strata::prefill::Prefill::slot_guard_bytes() : 0;
    // SAGUARO_PRIMARY_DEVICE: switch the engine's own thread to the chosen card BEFORE any GPU
    // context or allocation exists below (the helper preflights, the PCIe probe, the weights and the
    // arena all follow it).  Every other device switch in the engine saves and restores the current
    // device, so this single call is where the primary is picked.
    if (primary_device != 0) {
        int n_vis = 0;
        if (cudaGetDeviceCount(&n_vis) != cudaSuccess || primary_device >= n_vis) {
            cudaGetLastError();
            std::fprintf(stderr, "saguaro generate: SAGUARO_PRIMARY_DEVICE=%d: no such visible device (%d visible)\n",
                         primary_device, n_vis);
            return 2;
        }
        if (cudaSetDevice(primary_device) != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: SAGUARO_PRIMARY_DEVICE=%d: cudaSetDevice failed: %s\n",
                         primary_device, cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        std::fprintf(stderr, "saguaro generate: primary device from SAGUARO_PRIMARY_DEVICE: CUDA%d\n", primary_device);
    }
    // SAGUARO_CUDA_STACK_BYTES (Strata PR 9092's port): the primary card's kernel stack limit, before any of the
    // context work below launches a kernel on it.  The helper caches and the peer tier apply it to their own
    // devices where they bind them (remote_experts.cpp's preflight, peer_experts.cpp's open).
    strata::core::apply_stack_limit(primary_device);
    // SAGUARO_EARLY_REMOTE_CONTEXTS=1: create EVERY secondary context here, like CUDA1's.  Under WSL2 the driver's
    // pinned/mapped host budget (dxg gpadl, ~1 GiB) is spent by CUDA0's weights and MTP before the later loop runs,
    // and a new context then fails with cudaErrorMemoryAllocation (CUDA2: "cudaSetDevice(2) failed: out of memory").
    const char* early_env = std::getenv("SAGUARO_EARLY_REMOTE_CONTEXTS");
    const bool early_remote = early_env && early_env[0] == '1';
    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0 && (r == 0 || early_remote)) {
        // Keep CUDA1's proven startup order: initialise its context before
        // allocating GPU0 weights or mapping the large host expert arena.
        double free_gib = 0;
        if (!strata::core::RemoteExperts::preflight(remote_dev[r], free_gib, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "saguaro generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[r], free_gib);
    }
    // plan v0.3 P6: the PCIe share of the missed experts, measured per kind of pack (the paper, finding on PCIe).
    // PR #44: a x8 link carries half of what the native default assumes - the GPU's SMs read that share over the
    // link (the copy kernel, since 0.1.14), so on a slower link it must shrink or the window waits for it.  The
    // real H2D bandwidth is probed once; from 20 GB/s up (x16 PCIe 4/5) the measured default stays.  The canonical
    // pack keeps 0.2 as its start value (0.1.43: PcieAuto refines it on CUDA).  `--calibrate` measures it outright.
    // NVFP4 packs: 0.25. Their 2.76 MB experts cross the link twice as long as the i-quants' the 0.55 was
    // measured on, and that copy sits on the GPU's critical path while the CPU pool runs beside it: decode
    // 103 -> 117 tok/s short, 105 -> 124 at 32K (RTX 5090, PCIe 5 x16, 9950X3D; 0.10 and 0.40 both slower).
    if (o.pcie_frac < 0.0) {
        const auto& lay0 = strata::kernels::cpu::expert_layout();
        const bool nvfp4_pack = native_pack && !lay0.fmt.empty() && lay0.fmt[0].gu_type == 40;
        const double base = nvfp4_pack ? 0.25 : native_pack ? 0.55 : 0.2;
        std::string bursts;
        const char* pfd = std::getenv("SAGUARO_PCIE_FRAC_DEFAULT");
        const bool pf_old = pfd != nullptr && std::strcmp(pfd, "old") == 0;
#if !defined(SAGUARO_USE_HIP) && defined(_WIN32)
        // Windows: opt-in (SAGUARO_PCIE_AUTO_CANON=1); an RTX 5070 decoded a short Q2_0 answer 3% slower with it, code 2.5% faster
        const char* pac = std::getenv("SAGUARO_PCIE_AUTO_CANON");
        const bool pf_old_canon = pf_old || !(pac != nullptr && pac[0] == '1');
#elif !defined(SAGUARO_USE_HIP)
        const bool pf_old_canon = pf_old;
#else
        const bool pf_old_canon = true;   // the canonical pack's PcieAuto is CUDA only
#endif
        // the canonical pack keeps its 0.2 as the START value, but is probed too (CUDA, unless
        // SAGUARO_PCIE_FRAC_DEFAULT=old) so that PcieAuto can refine the share from the CPU pool's speed
        const double bw = (native_pack || !pf_old_canon) ? probe_pcie_h2d_gbps(&bursts) : -1.0;
        if (!native_pack && !(bw > 0.0)) {
            o.pcie_frac = base;
        } else if (!native_pack) {
            o.pcie_frac = base;
            std::fprintf(stderr, "saguaro generate: PCIe probe: %.1f GB/s host->device (best of %s); the canonical pack "
                                 "starts at pcie_frac %.2f and refines it from the CPU pool's speed\n", bw, bursts.c_str(), base);
#if !defined(SAGUARO_USE_HIP)
            o.pcie_frac_auto = o.layer_split.empty();
            o.pcie_probe_gbps = bw;
#endif
        } else if (bw > 0.0) {
            // Strata PR #8859's port (opt-in SAGUARO_PCIE_FAST_LINK=1): a fast measured link on ONE card starts at
            // pcie_frac 1.0 - the GPU reads every miss over the link, the CPU pool is never woken (pcie_fast_link.hpp).
            // Single-GPU only (Strata's gate): an asymmetric split must never apply GPU 0's fast-link 1.0 to a slow
            // secondary card.  --pcie-frac given: this block never runs (o.pcie_frac >= 0), the ask stands.
            const bool fast_link = o.layer_split.empty() && pcie_fast_link_enabled() && bw >= strata::core::kPcieFastLinkMinGbps;
            o.pcie_frac = strata::core::pcie_start_frac_fast(bw, base, fast_link);
            if (fast_link) {
                std::fprintf(stderr, "saguaro generate: PCIe probe: %.1f GB/s host->device (best of %s) -> pcie_frac 1.00 "
                                     "(SAGUARO_PCIE_FAST_LINK=1, link >= %.0f GB/s; pass --pcie-frac to override)\n",
                             bw, bursts.c_str(), strata::core::kPcieFastLinkMinGbps);
                o.pcie_frac_auto = false;
            } else {
                std::fprintf(stderr, "saguaro generate: PCIe probe: %.1f GB/s host->device (best of %s) -> pcie_frac %.2f "
                                     "(default %.2f)\n", bw, bursts.c_str(), o.pcie_frac, base);
                // 0.1.43: split opt-in + gfx12 default-on (decode_defaults_arch_ok).  Other HIP parts: SAGUARO_PCIE_FRAC_DEFAULT=auto
                // turns the refinement on (pcie_auto_fork_arch_ok); the pool timings and miss counts it reads are engine-generic.
                // SAGUARO_PCIE_FRAC_DEFAULT=old keeps the start-up rule everywhere.
                o.pcie_frac_auto = (o.layer_split.empty() || pcie_auto_split_ok()) && !pf_old &&
                                   (decode_defaults_arch_ok() || pcie_auto_fork_arch_ok());
            }
            o.pcie_probe_gbps = bw;
        } else {
            o.pcie_frac = base;
            std::fprintf(stderr, "saguaro generate: PCIe probe failed -> pcie_frac default %.2f\n", base);
        }
    }
    // seam S2 (unit 1a): the pcie_balance lambda stays in main(), whose locals it captures
    // the canonical Q2_0 pack's CPU kernels are AVX-512 only; a native pack runs on AVX2 CPUs as well
    if (!native_pack) {
        // #2347: an NVFP4 / i-quant / Unsloth pack IS a native pack and runs on an AVX2 CPU (its rows have AVX2
        // kernels).  This refusal is the canonical Q2_0 pack's, reached when the --pack folder has no
        // native_experts.txt - a hand-written config pointing --pack at the wrong folder reads as "this CPU is too
        // old".  Say so before the refusal, and where the file is when it sits one level down (a pack/ subfolder).
        if (!strata::kernels::cpu::cpu_features().usable()) {
            std::error_code ec;
            const std::filesystem::path pk(o.pack);
            std::fprintf(stderr, "saguaro generate: %s has no native_experts.txt, so it is read as the canonical Q2_0 "
                                 "pack, whose CPU kernel needs AVX-512.\n"
                                 "        An NVFP4, i-quant or Unsloth pack has that file in the folder given as --pack "
                                 "and runs on an AVX2 CPU as well;\n",
                         o.pack.c_str());
            if (std::filesystem::exists(pk / "pack" / "native_experts.txt", ec))
                std::fprintf(stderr, "        it is in %s: use that folder as --pack.\n", (pk / "pack").generic_string().c_str());
            else
                std::fprintf(stderr, "        if this is one of those packs, the folder is incomplete or the wrong one "
                                     "(setup writes it; run setup again).\n");
        }
        strata::kernels::cpu::cpu_require_expert_support();
    } else if (!strata::kernels::cpu::cpu_avx512_ok())
        std::fprintf(stderr, "saguaro generate: this CPU has no AVX-512: the expert kernels run on %s "
                             "(multi-token for the i-quant gate/up rows)\n",
                     !strata::kernels::cpu::cpu_avx2_ok()
                         ? (strata::kernels::cpu::cpu_avx1_ok() && std::getenv("SAGUARO_NO_IQ128") == nullptr
                            ? "AVX1 128-bit (iq_avx1, the older-CPU build)"
                            : "ggml-cpu vec_dot (no AVX2: the older-CPU build)")
                     : std::getenv("SAGUARO_NO_IQ256") == nullptr ? "AVX-2" : "ggml-cpu vec_dot (SAGUARO_NO_IQ256 set)");
    if (native_pack && !strata::kernels::cpu::cpu_avx2_ok() && strata::kernels::cpu::cpu_avx1_ok())
        std::fprintf(stderr, "saguaro generate: Q4_K/Q5_1/Q8_0 expert rows: %s (SAGUARO_CPU_KERNELS=old|fast)\n",
                     strata::kernels::cpu::kq128_mode() == 2   ? "kq128 fast (AVX1, within float rounding of ggml)"
                     : strata::kernels::cpu::kq128_mode() == 1 ? "kq128 (AVX1, weights decoded once per window, bit-exact)"
                                                               : "ggml-cpu vec_dot per token");

    // ---- the 1a hand-off (new code, not moved): every local the rest of main() reads moves into the state;
    // main()'s seat rebinds each by reference or by value right after the load() call, so the order of side
    // effects and every fill point are exactly load()'s (the M1/M2 lesson: no setting is read at another
    // time than it was).  The locals the span never reads past its end (have_tokens, have_logits_stride,
    // start_overrides, kv_rot, isa_floor, ...) stay load()'s own.
    state_.primary_device = primary_device;
    state_.pcie_given = pcie_given;
    state_.split_at = std::move(split_at);
    state_.split_devs = std::move(split_devs);
    state_.split_auto = split_auto;
    state_.split_same = split_same;
    state_.multi_gpu = multi_gpu;
    state_.split_own_auto = split_own_auto;
    state_.remote_caches = remote_caches;
    for (int i = 0; i < 3; ++i) state_.remote_dev[i] = remote_dev[i];
    state_.rope_cfg = rope_cfg;
    state_.yarn_rows = yarn_rows;
    state_.yarn_thr = yarn_thr;
    state_.err = std::move(err);
    state_.native_pack = native_pack;
    state_.slot_guard = slot_guard;
    state_.early_remote = early_remote;
    state_.args_done = true;   // a CLI mode (--help, --plan, --version ...) returned 0 above without setting it: main() exits
    return 0;
}

}  // namespace saguaro::model::qfn
