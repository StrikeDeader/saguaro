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
bool under_wddm();
std::string vram_free_note();
const char* backend_mem_word();
std::string backend_device_name(int dev);
bool engine_lock_ops(saguaro::platform::LockOps& ops);
void mem_mark(const char* where);
void rss_probe(const char* where);
void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out);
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
using strata::program::load::under_wddm;
using strata::program::load::vram_free_note;
using strata::program::load::backend_mem_word;
using strata::program::load::backend_device_name;
using strata::program::load::engine_lock_ops;
using strata::program::load::mem_mark;
using strata::program::load::rss_probe;
using strata::program::load::drive_pool;
using Clock = std::chrono::steady_clock;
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

// #1425 #1549 #1629: --ple-io direct (what --ple-io auto keeps when the table does not fit the RAM; the default
// before 1.3.5) does unbuffered random reads of the n-gram table; on some drives
// (DRAM-less NVMe, Windows unbuffered I/O) they run at 34 MB/s or 4-8 tok/s and a prompt reads layer 1 for minutes.
// Rows per second of a short cold probe: a few batches of random rows through the same batched reader a prompt chunk
// uses, stopped after ~0.6 s. Returns <= 0 when nothing could be measured.
static double ple_direct_rows_per_s(strata::kernels::PleTable& t) {
    const uint64_t n = t.rows();
    if (n < 4096) return -1.0;
    constexpr size_t kTok = 4;   // 64 rows a batch
    std::vector<uint32_t> rows(kTok * 16);
    std::vector<float> out(kTok * strata::geo::kN);
    uint64_t x = 0x9E3779B97F4A7C15ull ^ n;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t done = 0;
    double el = 0;
    for (int b = 0; b < 64; ++b) {
        for (auto& r : rows) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; r = (uint32_t) (x % n); }
        std::string e;
        if (!t.gather_batch(rows.data(), kTok, out.data(), e)) return -1.0;
        done += rows.size();
        el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > 0.6) break;
    }
    return el > 0 ? (double) done / el : -1.0;
}

// Issue #1 item 5: starting right after another CUDA process exited can find the driver not done freeing the
// card yet: cudaMalloc answers out of memory with the room coming a moment later (the reporter's "layer
// split, CUDA1 weights: the weight arena does not fit (721 MiB needed, 551 MiB of 22905 MiB free on that
// card)" - the previous process had exited, its VRAM had not landed).  Wait that out with a bounded retry:
// every 500 ms, up to ~20 s, and only while the free memory keeps rising - room that has stopped arriving
// is held by a live program, and the caller then says so with its own line and the freshest figures.  Every
// step is logged (the reporter's switch script waits outside the engine today).  Called only after a first
// cudaMalloc failed with out-of-memory; returns cudaSuccess once the allocation made it, else the final
// error (still cudaErrorMemoryAllocation when the wait ran out).
static cudaError_t arena_malloc_wait(void*& ptr, uint64_t bytes, const char* who) {
    size_t last_free = 0;
    bool told = false;
    const auto t0 = std::chrono::steady_clock::now();
    while (true) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) cudaGetLastError();
        const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (waited > 20.0 || (told && free_b <= last_free)) break;   // 20 s spent, or the room stopped coming
        if (!told) {
            std::fprintf(stderr, "saguaro generate: %s: out of memory at the start (%llu MiB needed, %llu "
                                 "MiB free so far): waiting up to 20 s for the driver to finish freeing a "
                                 "just-exited process's memory ...\n", who,
                         (unsigned long long) (bytes >> 20), (unsigned long long) (free_b >> 20));
            told = true;                                       // (said once; from here the break above can fire
                                                               //  and the rising line below is the one that talks)
        } else if (free_b > last_free)
            std::fprintf(stderr, "saguaro generate: %s: free VRAM rising: %llu -> %llu MiB, still waiting "
                                 "(%.0f s so far)\n", who, (unsigned long long) (last_free >> 20),
                         (unsigned long long) (free_b >> 20), waited);
        last_free = free_b;
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        (void) cudaGetLastError();                                  // the failed malloc's status, then retry
        const cudaError_t again = strata::mem_route::routed_cudaMalloc(&ptr, (size_t) bytes);
        if (again == cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: %s: the memory arrived after %.1f s - allocated\n", who,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return cudaSuccess;
        }
        if (again != cudaErrorMemoryAllocation) return again;       // not OOM anymore: the caller names it
    }
    return cudaErrorMemoryAllocation;
}
}  // namespace

int QfnEngine::load(int argc, char** argv) {
    if (const int rc = load_args(argc, argv); rc != 0 || !state_.args_done) return rc;
    if (const int rc = load_weights(); rc != 0) return rc;
    if (const int rc = load_sessions(); rc != 0) return rc;
    if (const int rc = load_tiers(); rc != 0) return rc;
    if (const int rc = load_graphs(); rc != 0 || !state_.graphs_done) return rc;   // (--graph-only and its kin end here with 0)
    state_.loaded = true;
    return 0;
}

int QfnEngine::load_args(int argc, char** argv) {
    // ---- moved: the old :1869-:3721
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
    // ---- end of the moved lines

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

// The steps below bind each local that outlives them to its LoadState member under its old name; many are only read
// in main().
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif

// 1b: the geometry, the pack, the stages' weights, the layer split (the old :3722-:5178)
int QfnEngine::load_weights() {
    // the earlier steps' state this span reads (the names it always used)
    strata::config::Options& o = *state_.options;
    const int& primary_device = state_.primary_device;
    const bool& pcie_given = state_.pcie_given;
    std::vector<int64_t>& split_at = state_.split_at;
    std::vector<int>& split_devs = state_.split_devs;
    bool& split_auto = state_.split_auto;
    bool& split_same = state_.split_same;
    bool& multi_gpu = state_.multi_gpu;
    bool& split_own_auto = state_.split_own_auto;
    int (&remote_dev)[3] = state_.remote_dev;
    strata::kernels::RopeScaling& rope_cfg = state_.rope_cfg;
    bool& yarn_rows = state_.yarn_rows;
    int64_t& yarn_thr = state_.yarn_thr;
    std::string& err = state_.err;
    const bool& native_pack = state_.native_pack;
    const int64_t& slot_guard = state_.slot_guard;

    // ---- moved: the old :3722-:5178
    // the compiled shape; a native model's file replaces it below with its own metadata (read_geometry), which a
    // pruned variant (GSQ-RCO Coder, fewer than 512 experts) differs from
    strata::core::ModelGeometry& g = state_.g.emplace();
    int64_t& K = state_.K = g.n_expert_used;
    // THE ROPE CONFIG RESOLVES HERE, BEFORE ANY WEIGHT MOVES - the CLI and the model file have both spoken,
    // and `session_init` below builds the rope table from it and captures the kernels reading its constants
    // (rope_scaling.hpp); the only hard constraint is "set before that", and dying on a bad rope key beats
    // scanning gigabytes of shards first.  Precedence: an EXPLICIT flag over the model file's rope keys over
    // the struct defaults.  The empty --rope-scaling and the 0 --rope-scale mean the flag is absent, so the
    // model file decides; an explicit value - `none` and `1` included, the opt-outs - wins over the model file.
    {
        // The model file's rope keys (llama.cpp's names under the arch prefix), when it carries any - the
        // artifact today ships none, so this is a no-op defaults channel for future fine-tunes.
        std::string gguf_rope_type;
        double gguf_rope_base = 0, gguf_rope_factor = 0, gguf_rope_orig_ctx = 0;
        if (!o.native_preset.empty()) {
            // The geometry is the model file's (core::geometry_from_gguf: every "<arch>.*" shape key), checked
            // against the shapes this engine's kernels are built for.  The expert count and top-k are run-time
            // sizes: a pruned variant (GSQ-RCO Coder) ships fewer experts than the canonical 512x10.
            try {
                strata::GgufFile model_gguf(o.native_shards.front());   // the metadata shard
                std::string gerr;
                if (!strata::core::geometry_from_gguf(model_gguf, g, K, gerr)) {
                    std::fprintf(stderr, "saguaro generate: %s\n", gerr.c_str());
                    return 1;
                }
                const std::string mismatch = strata::core::compiled_geometry_mismatch(g);
                if (!mismatch.empty()) {
                    std::fprintf(stderr, "saguaro generate: %s: %s\n", o.native_preset.c_str(), mismatch.c_str());
                    return 1;
                }
                const std::string p = std::string(strata::model_family_arch(g.family)) + ".";
                if (const strata::MetaValue* v = model_gguf.get(p + "rope.freq_base")) gguf_rope_base = v->num();
                if (const strata::MetaValue* v = model_gguf.get(p + "rope.scaling.type")) gguf_rope_type = v->s;
                if (const strata::MetaValue* v = model_gguf.get(p + "rope.scaling.factor")) gguf_rope_factor = v->num();
                if (const strata::MetaValue* v = model_gguf.get(p + "rope.scaling.original_context_length"))
                    gguf_rope_orig_ctx = v->num();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "saguaro generate: reading the model's geometry from %s: %s\n",
                             o.native_preset.c_str(), e.what());
                return 1;
            }
        }
        using RST = strata::kernels::RopeScalingType;
        if (!o.rope_scaling.empty()) {
            // the early validation pinned the spelling; `none` here is the CLI opting OUT of the model file's keys
            if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
            else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
            else rope_cfg.type = RST::None;
        } else if (!gguf_rope_type.empty()) {
            if (gguf_rope_type == "linear") rope_cfg.type = RST::Linear;
            else if (gguf_rope_type == "yarn") rope_cfg.type = RST::YaRN;
            else if (gguf_rope_type != "none") {
                std::fprintf(stderr, "saguaro generate: %s carries rope.scaling.type '%s' - none, linear or yarn only\n",
                             o.native_preset.c_str(), gguf_rope_type.c_str());
                return 2;
            }
        }
        if (o.rope_scale > 0) rope_cfg.factor = o.rope_scale;            // an explicit factor, 1 included
        else if (gguf_rope_factor > 1.0) rope_cfg.factor = gguf_rope_factor;
        if (o.rope_freq_base > 0) rope_cfg.freq_base = o.rope_freq_base;
        else if (gguf_rope_base > 1.0) rope_cfg.freq_base = gguf_rope_base;
        if (o.yarn_orig_ctx > 0) rope_cfg.orig_ctx = o.yarn_orig_ctx;
        else if (gguf_rope_orig_ctx >= 1) rope_cfg.orig_ctx = gguf_rope_orig_ctx;
        rope_cfg.freq_scale_in = o.rope_freq_scale;
        rope_cfg.ext_factor = o.yarn_ext_factor >= 0 ? o.yarn_ext_factor
                                                     : (rope_cfg.type == RST::YaRN ? 1.0 : 0.0);
        rope_cfg.attn_factor = o.yarn_attn_factor;
        rope_cfg.beta_fast = o.yarn_beta_fast;
        rope_cfg.beta_slow = o.yarn_beta_slow;
        if (rope_cfg.type == RST::None) {
            // none is the trained rotation, exactly: the scaling knobs are inert (the table builder and
            // `kernel_args` ignore them), and resetting them keeps the logged/queried config honest.  Only the
            // frequency base survives - it is the rotation itself, not a scaling knob.
            const bool knobs = o.rope_scale > 1.0 || o.rope_freq_scale > 0 || o.yarn_ext_factor > 0 ||
                               o.yarn_attn_factor != 1.0;
            const double base = rope_cfg.freq_base;
            rope_cfg = strata::kernels::RopeScaling{};
            rope_cfg.freq_base = base;
            if (knobs)
                std::fprintf(stderr, "saguaro generate: note: no rope scaling is active (none), so --rope-scale, "
                                     "--rope-freq-scale and the --yarn-* knobs have no effect\n");
        }
        // THE RESOLVED CONFIG IS VALIDATED AS A WHOLE, with the one rule every rotation site also applies
        // (rope_scaling.hpp): the CLI ranges above cannot see a model-file value, nor a combination such as a
        // --rope-freq-scale that turns the resolved factor non-finite.
        if (const char* why = strata::kernels::rope_scaling_invalid(rope_cfg)) {
            std::fprintf(stderr, "saguaro generate: invalid rope scaling configuration: %s (type %s, factor %g, "
                                 "freq_scale %g, base %g, original context %g)\n",
                         why, rope_cfg.type == RST::YaRN ? "yarn" : rope_cfg.type == RST::Linear ? "linear" : "none",
                         rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.freq_base, rope_cfg.orig_ctx);
            return 2;
        }
        strata::kernels::rope_scaling_set(rope_cfg);
        // on by default since PA9 for a YaRN config (the setup wrote =1 on every config, so a hand-made one kept
        // the always-YaRN run); =0 opts out, =1 still asks on any config.  A none/linear rope run is not told
        // about a switch it cannot use unless it asks for it.
        if (const char* ye = std::getenv("SAGUARO_YARN_ELASTIC"); ye != nullptr ? ye[0] != '0' : rope_cfg.type == RST::YaRN) {
            if (rope_cfg.type != RST::YaRN || !o.native_rope || !o.native_qsa_indexer ||
                (o.kv != "int8" && o.kv != "k8v4" && o.kv != "f16") ||
                (std::getenv("SAGUARO_KV_INT8_ROT") != nullptr && std::getenv("SAGUARO_KV_INT8_ROT")[0] == '1')) {
                std::fprintf(stderr, "saguaro generate: SAGUARO_YARN_ELASTIC needs --rope-scaling yarn, the native rope and "
                                     "indexer kernels and INT8/K8V4/FP16 K without a rotation: the configured scaling "
                                     "stays in force\n");
            } else {
                // the kernels compute plain RoPE as always; a YaRN conversation's rotary positions (offset by
                // kRopeYarnOff) read the YaRN table each session owner gets (qsa_set_rope_yarn, before any session)
                strata::kernels::RopeScaling plain;
                plain.type = RST::None;
                plain.freq_base = rope_cfg.freq_base;
                strata::kernels::rope_scaling_set(plain);
                strata::core::qsa_set_rope_yarn(&rope_cfg);
                strata::kernels::rope_table_force(true);
                yarn_rows = true;
                yarn_thr = (int64_t) rope_cfg.orig_ctx;
                if (const char* t = std::getenv("SAGUARO_YARN_ELASTIC_THR"); t != nullptr && std::atoll(t) > 0)
                    yarn_thr = std::atoll(t);   // (tests: the move on a short conversation)
                std::fprintf(stderr, "saguaro generate: SAGUARO_YARN_ELASTIC: a conversation runs plain RoPE until a request "
                                     "of it reaches past %lld tokens, then YaRN factor %.6g\n", (long long) yarn_thr,
                             rope_cfg.factor);
            }
        }
        if (rope_cfg.type != RST::None) {
            const char* tn = rope_cfg.type == RST::YaRN ? "yarn" : "linear";
            std::fprintf(stderr,
                         "saguaro generate: rope scaling %s, factor %.6g (freq_scale %.6g, base %.6g, mscale %.6f), "
                         "--max-context %lld against a trained context of %.0f\n",
                         tn, rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.freq_base, rope_cfg.mscale(),
                         (long long) o.max_context, rope_cfg.orig_ctx);
            if ((double) o.max_context <= rope_cfg.orig_ctx)
                std::fprintf(stderr,
                             "saguaro generate: note: the context is within the trained %.0f - no position needs the "
                             "extension, and the resolved scaling still applies to every angle\n",
                             rope_cfg.orig_ctx);
            // only when there IS a magnitude correction: YaRN's log term (ext_factor != 0) or an explicit
            // --yarn-attn-factor; plain linear (mscale 1) has none, and saying otherwise was TODO 22
            if (rope_cfg.mscale() != 1.0)
                std::fprintf(stderr,
                             "saguaro generate: note: the %s magnitude correction scales cos and sin by %.6f "
                             "at every position\n",
                             rope_cfg.type == RST::YaRN ? "YaRN" : "--yarn-attn-factor", rope_cfg.mscale());
        }
    }
    strata::core::NativeEmbed& native_embed = state_.native_embed.emplace();
    if (native_pack) {
        if (o.native_preset.empty() || o.spec < 2 || o.keep_canonical ||
            (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            std::fprintf(stderr, "saguaro generate: %s is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) "
                                 "and --prefill CHUNK\n", o.pack.c_str());
            return 2;
        }
        const auto embed_t0 = std::chrono::steady_clock::now();
        if (!native_embed.load(o.embd_gguf.empty() ? o.native_shards : std::vector<std::string>{o.embd_gguf}, g.n_embd,
                               g.n_vocab, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        strata::core::set_native_embed(&native_embed);
        std::fprintf(stderr, "saguaro generate: native pack: %s experts (largest blob %.2f MB), token embedding "
                             "%s in mapped host memory (%.0f MiB, %.1f s)\n",
                     o.pack.c_str(), (double) strata::kernels::cpu::expert_layout().max_blob / 1e6,
                     strata::ggml_type_name((uint32_t) native_embed.type()), (double) native_embed.bytes() / 1048576.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - embed_t0).count());
    }
    // Plan v0.3 P1: tensors served in native form are not also loaded in canonical form (~2.7 GB of VRAM back
    // to the expert cache with --native).  `--keep-canonical` loads both, as before.
    std::set<std::string>& skip = state_.skip;
    if (!o.keep_canonical) {
        if (!o.native_dense_gguf.empty() &&
            !strata::core::NativeDense::served_names(o.native_dense_gguf, o.native_ple_key, skip, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        if (!o.native_head_gguf.empty()) skip.insert("output.weight");
        // the PLE module validates its canonical key at construction (8 MB); a native pack has none to load
        if (!native_pack) skip.erase("blk.1.ple_key.weight");
        // #326: a --compat-bf16 pack (OrcaRouter IQ3_XXS) keeps its BF16 key in the arena
        if (native_pack && !strata::core::NativeDense::keep_unquantized_ple_key(o.pack, skip, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        if (native_pack) skip.insert("token_embd.weight");
        // SAGUARO_HC_Q8=1 (single GPU): the layers' hyper-connection down / up projections live only as Q8_0 (NativeDense
        // quantizes them from the pack file), so their bf16 copy is not loaded
        if (!o.native_dense_gguf.empty() && !multi_gpu && strata::core::NativeDense::hc_q8_requested())
            (void) (::strata::geo::kQwen4 ? strata::core::NativeDense::add_hc_skip(o.pack, o.native_dense_gguf, skip)
                                          : strata::core::NativeDense::add_hc_skip(o.pack, skip));
    }
    // Layer split: every GPU holds only the dense weights of ITS layers (the PLE tensors stay everywhere).
    // Without this each card keeps a full copy (~3.4 GB for the Coder) that its stage never reads - VRAM the
    // expert cache wants.  Opt-in, SAGUARO_STAGE_TRIM=1, on HIP and CUDA alike: measured on 2x MI50 (PR #639),
    // and the default waits for its author's re-run of the release branch on his cards.
    const std::set<std::string>& skip_base = state_.skip_base = skip;
    // --trim-stage-weights (PR #559) is the same switch as SAGUARO_STAGE_TRIM=1 (PR #639)
    const bool trim_asked = o.trim_stage_weights || [] {
        const char* v = std::getenv("SAGUARO_STAGE_TRIM");
        return v != nullptr && v[0] != 0 && std::string(v) != "0";
    }();
    // CUDA0'S ARENA IS BUILT BEFORE THE SPLIT IS KNOWN.  The prompt path's PLE tables are read out of it, here,
    // and `auto` does not choose its split points until 590 lines below - so CUDA0 can still only trim an
    // explicit --layer-split.  It is also the cheapest card to leave alone: it runs layers 0..split_at[0] on
    // the device with the most room, and on the 4-way IQ3_S rig the trim buys it 4598 -> 4608 slots.  The VRAM
    // is on the later cards (CUDA2 1241 -> 2485, CUDA3 533 -> 1772), and THEIR weights load after the search,
    // so they trim under `auto` too - see the block past it.
    const bool stage_trim = trim_asked && multi_gpu && !split_auto && !split_at.empty();
    if (o.trim_stage_weights && !multi_gpu)
        std::fprintf(stderr, "saguaro generate: --trim-stage-weights needs a layer split across GPUs (ignored)\n");
    // Only `--layer-split auto` WITH the trim asked loads the later stages' weights after the split search (they can
    // only be trimmed once the split is known).  Every other run keeps the 0.1.39 order: weights first, then the
    // search - so without the trim nothing about a split moves.
    const bool& late_weights = state_.late_weights = trim_asked && multi_gpu && split_auto;
    // keep_routers: CUDA0 with --mmap-experts keeps every layer's router (ffn_gate_inp, ~2.5 MiB a layer) - the file
    // tier's routing-aware prefetch (RouterLookahead, below) copies all of them from CUDA0's arena, and would
    // otherwise turn itself off
    auto add_foreign = [&](int64_t lb, int64_t le, std::set<std::string>& out, bool keep_routers) {
        std::FILE* f = std::fopen((o.pack + "/index.txt").c_str(), "rb");
        if (!f) return;
        char line[1024], name[256];
        while (std::fgets(line, sizeof line, f)) {
            if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
            const std::string n = name;
            if (n.rfind("blk.", 0) != 0 || n.find("ple") != std::string::npos) continue;
            if (keep_routers && n.ends_with(".ffn_gate_inp.weight")) continue;
            const int64_t l = std::atoll(name + 4);
            if (l < lb || l >= le) out.insert(n);
        }
        std::fclose(f);
    };
    if (stage_trim) {
        add_foreign(0, split_at[0], skip, o.mmap_experts);
        strata::core::NativeDense::set_layer_range(0, (int) split_at[0]);
        std::fprintf(stderr, "saguaro generate: layer split: CUDA0 loads the dense weights of layers 0-%lld only\n",
                     (long long) split_at[0] - 1);
    }
    // SAGUARO_HC_REQ8=1 (opt-in, changes the output): the hyper-connection projections are not loaded as BF16;
    // load_hc_q8 below requantizes them to int8 + an fp32 scale per 32 values (~0.56x the bytes), and the freed VRAM
    // goes to the expert cache like any other.  (Upstream's SAGUARO_HC_Q8 is a different thing: the GGUF's Q8_0 bytes.)
    const bool hc_req8_env = std::getenv("SAGUARO_HC_REQ8") != nullptr && std::atoi(std::getenv("SAGUARO_HC_REQ8")) != 0;
    if (hc_req8_env && multi_gpu)
        std::fprintf(stderr, "saguaro generate: WARNING: SAGUARO_HC_REQ8 does not support a layer split yet - the BF16 "
                             "projections are used\n");
    const bool hc_q8 = hc_req8_env && !multi_gpu;
    if (hc_q8) strata::core::WeightTable::hc_q8_names(g.n_layers, skip);
    // ---- port-strata-mtp-vram (Strata a97fe55c7's engine/src/q4lite/q4_mtp_reserve.hpp, ported as
    // include/saguaro_qfn/core/mtp_reserve.hpp): the VRAM reserve a start with the MTP drafter needs is computed from the
    // chunk, the context and the slots - the drafter's scratch + KV, its weights and experts, the verify-window
    // graphs and the workspace, 300 MiB per slot beyond the first, a margin - and when the card cannot hold that
    // beside the trunk the ladder walks down: fewer slots, then a smaller chunk (never an explicit --prefill), then
    // no drafter; one log line per step, never a failed start.  SAGUARO_MTP_VRAM_RESERVE=1: on (--repeatable forces
    // it off); default OFF, because the plan changes what a start keeps - the reserve shrinks the expert cache, the
    // chunk and the slots change the prompt path, the drafter itself may go - so the run is not bit-identical to
    // the default start.  Applied here, before the weight arena is the first allocation, as upstream applies it
    // before anything is allocated; three order differences from upstream, disclosed: our slots are --batch (the
    // gate below may still turn them off or lower them further), our pack is a directory whose size is the sum of
    // its files (upstream: one model file), and our tiers (Balanced/Ultra) do not exist here, so the tier rule
    // (slots_small_chunk) stays off.
    if (!o.mtp.empty() && o.spec >= 2 && mtp_reserve_plan_env()) {
        const uint64_t free_b = strata::core::device_free_bytes();
        std::error_code fec;
        uint64_t file_b = 0;
        {   // the pack's size the way upstream reads the model file's: a file's own, a directory's the sum of its files
            const std::filesystem::path p(o.pack);
            std::error_code e;
            if (std::filesystem::is_regular_file(p, e)) {
                file_b = std::filesystem::file_size(p, fec);
            } else if (std::filesystem::is_directory(p, e)) {
                for (std::filesystem::recursive_directory_iterator it(p, std::filesystem::directory_options::skip_permission_denied, fec), end;
                     !fec && it != end; it.increment(fec))
                    if (it->is_regular_file(fec)) file_b += it->file_size(fec);
            }
            if (fec) file_b = 0;
        }
        const int chunk0 = o.prefill_chunk > 0 ? (int) std::min<int64_t>(o.prefill_chunk, 1073741824) : 256;
        const int slots0 = std::max(1, o.batch);
        const strata::core::MtpPlan plan_m = strata::core::mtp_plan(
            free_b >> 20, file_b >> 20, chunk0, o.prefill_chunk_given && o.prefill_chunk > 0, o.max_context, slots0,
            (uint64_t) std::max(0, o.vram_reserve_mib), false);
        for (const std::string& n : plan_m.notes) std::fprintf(stderr, "saguaro generate: note: %s\n", n.c_str());
        if (o.prefill_chunk > 0 && (uint64_t) plan_m.chunk < (uint64_t) o.prefill_chunk) o.prefill_chunk = plan_m.chunk;
        if (o.batch > plan_m.slots) o.batch = plan_m.slots;
        if (plan_m.drop_mtp) o.mtp.clear();
        else o.vram_reserve_mib = (int) std::min<uint64_t>(plan_m.reserve_mib, 2147483647u);
    }
    uint64_t& pool_bytes = state_.pool_bytes = 0;
    if (!strata::core::WeightTable::pool_bytes(o.pack, pool_bytes, err, skip.empty() ? nullptr : &skip)) {
        std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
        return 1;
    }
    // MU-7 (ref/DESIGN-metal-unify.md P4 item 4; ref/PLAN-migration.md P4 item 4): the model's declaration to the
    // shared host.  "weights mapped, own residency" (saguaro_qfn/core/model_spec.hpp) tells the host below to do no slot
    // carve, no pinned host staging and no expert-cache sizing for this backend - the backend's own residency owns
    // those bytes.  CUDA and HIP never set it, so every branch below takes its former path for them; the Metal side
    // sets it where its step declares own residency (REPORT-mu-7-host-no-carve.md lists where, and what the Mac
    // build must still check).  Declared here, before the load, so every site below reads the one declaration.
    strata::core::ModelSpec& spec = state_.spec.emplace();
    // p3-plan-at-load (step 2; ERR-12, PLAT-5; Ken 12-16, ref/DECISIONS-ken-p3.md): the physical gate - the
    // plan over the machine's real facts and the manifest's demand, BEFORE the weights load.  The only refusal
    // at load: the model that physically cannot run - the weights that must stay (the arena's compacted bytes,
    // the first allocation the load makes, PLUS the natively served matrices' device bytes NativeDense::load
    // uploads to the card after this gate - on a native pack the skip set empties the arena of them, so the
    // arena's bytes alone would under-price the must-stay set) past a card's capacity after the named
    // overheads and the user's caps (MEM-10) - with the one ERR-12 config_invalid line carrying the numbers
    // (need/have per device, node and kind, the largest term, the suggestions).  An over-allocated context is
    // NEVER refused here or anywhere: its verdict is the load line's OVER-ALLOCATED warning + the
    // overallocated flag at the guarantee point below (setup offers a fitting value and accepts the user's).
    // There is no force setting to open this gate (force_config is withdrawn - Ken 12-17, UPDATE 1, D-041:
    // over-allocation is reported, never forced); the model that physically cannot run is refused all the
    // same (PLAT-5 - the report walks past the CONTEXT check, never past physics), and the over-allocated
    // verdict is the guarantee point's OVER-ALLOCATED line below.
    {
        saguaro::mem::MachineFacts facts;
#if defined(SAGUARO_GPU_METAL)
        (void) probe_metal_facts(facts);   // one pool, counted once (CTX-3a); a failed read plans against nothing
#else
        std::vector<int> plan_devs;
        plan_devs.push_back(primary_device);
        for (int d : split_devs)
            if (std::find(plan_devs.begin(), plan_devs.end(), d) == plan_devs.end()) plan_devs.push_back(d);
        facts.devices = probe_card_facts(plan_devs);
#endif
        probe_host_facts(facts);
        // The natively served matrices' device bytes the load uploads after this gate (NativeDense::load
        // below, with the load's own shards and PLE key): the same walk and filters, read from the GGUF
        // headers only - no table, no device, no weights loaded.  They are must-stay VRAM beside the arena's
        // (the skip set took them out of it), so the demand carries them (the report's own guarantee point
        // counts them: wt.report().arena_bytes + native_dense.allocated_bytes() below).  B12 (nits-g3):
        // served_weight_bytes now carries the hyper-connection Q8_0 copies the load uploads after this gate
        // too (the hc_q8_env() block's GGUF rows - not in the served suffix set); its bf16 requantization
        // block stays the load's (it needs the canonical table).
        uint64_t native_must = 0;
        if (!o.native_dense_gguf.empty()) {
            if (!strata::core::NativeDense::served_weight_bytes(o.native_dense_gguf, o.native_ple_key, native_must, err)) {
                std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                return 1;
            }
        }
        const saguaro::mem::PlanResult r = saguaro::mem::plan(
            facts, plan_demand(g, o, pool_bytes + native_must, strata::kernels::cpu::expert_layout().total), plan_config_of(o));
        if (strata::core::load_verdict(r) == strata::core::LoadVerdict::kPhysicallyInfeasible) {
            const std::string line = strata::core::config_invalid_line(r);
            std::fprintf(stderr, "saguaro generate: ERROR: %s\n", line.c_str());
            strata::platform::protocol_printf("ERR %s\n", line.c_str());
            return 1;
        }
    }
    void*& arena = state_.arena = nullptr;
    cudaError_t& ce = state_.ce = cudaSuccess;   // MU-7: own residency allocates no device weight arena - nothing here can fail
    // MU-7 (ref/DESIGN-metal-unify.md P4 item 4): "weights mapped, own residency" - the backend maps the weights
    // itself, so the shared host allocates no device weight arena (and the load below uploads no device weight
    // copies through it).  CUDA/HIP never set the declaration, so the arena is allocated exactly as before.
    if (!spec.weights_mapped_own_residency) {   // p2-route-allocs (MEM-1): the weight arena is the weights owner's, from the first byte to the retry
        strata::mem_route::Scope weights_scope{strata::mem_route::Owner::weights};
        ce = strata::mem_route::routed_cudaMalloc(&arena, pool_bytes);
        if (ce == cudaErrorMemoryAllocation)          // #1 item 5: the card may still be handing its memory back
            ce = arena_malloc_wait(arena, pool_bytes, "the weight arena");
    }
    if (ce != cudaSuccess) {
        // #486: the arena is the first large allocation and its size does not depend on the context, so what is
        // missing is held by something else: say how much was free
        cudaGetLastError();
#if (defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)) && !defined(_WIN32)
        // HIP sees no device at all and /dev/kfd exists but this user cannot open it: the missing render / video group,
        // not another program holding the memory (0 MiB of 0 MiB would blame the wrong thing)
        {
            int n_hip = 0;
            if ((cudaGetDeviceCount(&n_hip) != cudaSuccess || n_hip < 1) && ::access("/dev/kfd", F_OK) == 0 &&
                ::access("/dev/kfd", R_OK | W_OK) != 0) {
                cudaGetLastError();
                std::fprintf(stderr, "saguaro generate: no GPU is visible (%s) and this user cannot open /dev/kfd "
                                     "(permission denied): it is not another program holding the GPU. Add your user to "
                                     "the render and video groups - sudo usermod -aG render,video $USER - then log out "
                                     "and in again\n", cudaGetErrorString(ce));
                return 1;
            }
        }
#endif
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "saguaro generate: cudaMalloc(%llu) for the weight arena failed (%s): %llu MiB of %llu "
                             "MiB VRAM free on this GPU. The arena is allocated first, before the KV and expert "
                             "caches: another program (or an engine that is still exiting) holds the rest - "
                             "nvidia-smi / rocm-smi lists them\n",
                     (unsigned long long) pool_bytes, cudaGetErrorString(ce), (unsigned long long) (free_b >> 20),
                     (unsigned long long) (total_b >> 20));
        return 1;
    }
    mem_mark("the CUDA context and the weight arena");
    auto load_t0 = std::chrono::steady_clock::now();
    auto load_s = [&] {
        const auto t = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t - load_t0).count();
        load_t0 = t;
        return s;
    };
    strata::core::WeightTable& wt = state_.wt.emplace();
    if (!wt.load(o.pack, arena, pool_bytes, err, skip.empty() ? nullptr : &skip, spec)) {
        std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
        return 1;
    }
    if (hc_q8) {
        uint64_t qb = 0;
        if (!wt.load_hc_q8(o.pack, qb, err)) { std::fprintf(stderr, "saguaro generate: %s\n", err.c_str()); return 1; }
        std::fprintf(stderr, "saguaro generate: SAGUARO_HC_REQ8: hyper-connection projections as int8 + fp32/32 scales, "
                             "%llu MiB\n", (unsigned long long) (qb >> 20));
    }
    std::fprintf(stderr, "saguaro generate: %llu MiB of weights loaded from %s in %.1f s (%zu canonical tensors "
                         "skipped: served natively)\n",
                 (unsigned long long) (pool_bytes >> 20), o.pack.c_str(), load_s(), skip.size());
    mem_mark("the pack weights");

    strata::core::NativeDense& native_dense = state_.native_dense.emplace();
    if (!o.native_dense_gguf.empty()) {
        if (!native_dense.load(o.native_dense_gguf, wt, err, o.native_ple_key)) {
            std::fprintf(stderr, "saguaro generate: native dense projections: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "saguaro generate: %zu native projection matrices, %.2f MiB of weights, in %.1f s\n",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0), load_s());
    }

    strata::kernels::gr_set_fp32_activations(o.gr_fp32_activations);
    strata::kernels::gr_set_native_mmvf(o.gr_native_mmvf);
    // Plan v0.3 P3: the fused hyper-connection read rides the native (FP32-activation) contract; the per-stage
    // and dump measurements need the unfused layout of R, so they keep the old kernels.
    strata::core::layer_set_fast_attn(!o.no_fast_attn);
    strata::core::layer_set_publish_kernel(!o.no_publish_kernel);
    strata::core::layer_set_fused_gdn(!o.no_fused_gdn);
    strata::core::layer_set_fast_select(!o.no_fast_select);
    strata::core::layer_set_fused_gr(o.gr_native_mmvf && !o.no_fused_gr && !o.gpu_stages && o.dump_layers.empty() &&
                                     o.dump_halves.empty() && !o.stage_timing);
    strata::core::layer_set_native_bf16(o.native_bf16);
    strata::core::layer_set_native_flash_attn_short(o.native_flash_attn_short);
    strata::kernels::ple_set_native_bf16(o.native_bf16_extra);
    strata::kernels::shared_expert_set_native_bf16(o.native_bf16_extra);
    strata::kernels::native_moe_combine_set_enabled(o.native_moe_combine);
    strata::kernels::native_gdn_set_enabled(o.native_gdn);
    strata::kernels::native_router_set_enabled(o.native_router);
    strata::kernels::native_qsa_set_enabled(o.native_qsa);
#if !defined(SAGUARO_GPU_METAL)
    {   // The window router's startup line (the card test's proof it ran - Strata #3476's STRATA_ROUTE_WIN as
        // SAGUARO_ROUTE_WIN, route_window.hpp): ACTIVE when the verify window's routing takes moe_route_window's
        // batched path.  The predicate is route_window.hpp's route_window_status_of - the function
        // route_window_test pins - fed with THIS RUN's inputs: the model's runtime geometry (g, K), the decode
        // batch (SAGUARO_DEC_BATCH, verify.cpp's precondition on both batched window branches), and n = 2, the
        // smallest window the batched path takes (a one-row window falls back to the per-token calls inside
        // moe_route_window).  On without the batched path says why in one line, so a run that never proved the
        // router ran cannot pass for one that did.
        const bool win_on = strata::core::route_window_on();
        const bool dec_batch = [] { const char* v = std::getenv("SAGUARO_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
        const char* per_tok = std::getenv("SAGUARO_ROUTE_PER_TOKEN");
        // The verify router's own predicate (verify.cpp: native_router_enabled() && native_router_geo_fits),
        // on the model's runtime geometry (g, K) - a pruned variant, the GSQ-RCO Coder's fewer experts say,
        // differs from the compiled shape, and the verify router's gate reads the model's.
        const bool fits = strata::kernels::native_router_enabled() &&
                          strata::kernels::native_router_geo_fits(g.n_expert, K);
        const strata::core::route_window_status status = strata::core::route_window_status_of(
            win_on, dec_batch, o.native_bf16, fits, per_tok != nullptr, 2);
        if (status == strata::core::route_window_status::kActive) {
            cudaDeviceProp rp{};
            int dev = 0;   // the engine's current device (SAGUARO_PRIMARY_DEVICE's cudaSetDevice ran above), not a hardcoded 0
            const bool have_dev = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&rp, dev) == cudaSuccess;
            std::string card = have_dev ? std::string(rp.name) : std::string("(the device query failed)");
#if defined(SAGUARO_USE_HIP)
            if (have_dev && rp.gcnArchName[0] != '\0') card += " (" + std::string(rp.gcnArchName) + ")";
#else
            if (have_dev) card += " (sm_" + std::to_string(rp.major) + std::to_string(rp.minor) + ")";
#endif
            const std::string& model = !o.native_preset.empty() ? o.native_preset : o.pack;
            const size_t slash = model.find_last_of("/\\");
            std::fprintf(stderr,
                         "saguaro generate: route window: ACTIVE - SAGUARO_ROUTE_WIN, %s (%lld experts, top-%lld), %s: "
                         "the verify window's rows route in one BF16 projection + one top-k per layer "
                         "(moe_route_window), bitwise the per-token calls (route_window_parity)\n",
                         slash == std::string::npos ? model.c_str() : model.c_str() + slash + 1,
                         (long long) g.n_expert, (long long) K, card.c_str());
        } else if (status != strata::core::route_window_status::kSwitchOff) {
            std::fprintf(stderr, "saguaro generate: route window: SAGUARO_ROUTE_WIN is on but not taken - %s\n",
                         status == strata::core::route_window_status::kDecBatchOff
                             ? "SAGUARO_DEC_BATCH=0 (the verify window's batched branches are off; the rows route per token)"
                         : status == strata::core::route_window_status::kNativeRouterFits
                             ? "the native router takes the model's shape (its multi-row routing runs instead)"
                         : status == strata::core::route_window_status::kNoNativeBf16
                             ? "the native BF16 projections are off (--native / --native-bf16 set them; the window's rows route per token)"
                         : status == strata::core::route_window_status::kPerToken
                             ? "SAGUARO_ROUTE_PER_TOKEN is set (the per-token calls)"
                             : "the verify window is one row (the per-token call)");
        }
    }
#endif
#if !defined(SAGUARO_GPU_METAL)
    {   // The RDNA paths' startup lines (the SAGUARO_ROUTE_WIN pattern above; PLAN-rdna-followup step 1): each
        // path switched on says it is ACTIVE and what it takes, or says on-but-not-taken with the reason - a run
        // that never proved a path ran cannot pass for one that did.  A switch left off stays silent, the window
        // router's line does the same.  The three paths the arch-rdna-kernels card load measures: SAGUARO_KQL
        // (the staged decode family, iq_kernels.cu), SAGUARO_GRID_PAD (the gfx12 launch padding, grid_pad.hpp)
        // and SAGUARO_WMMA_GEMM (the dense WMMA GEMM before hipBLASLt, wmma_gemm.cu).
        int dev0 = 0;
        cudaDeviceProp rp0{};
        const bool have_dev0 = cudaGetDevice(&dev0) == cudaSuccess && cudaGetDeviceProperties(&rp0, dev0) == cudaSuccess;
        if (!have_dev0) (void) cudaGetLastError();
        const auto card0 = [&]() {
            if (!have_dev0) return std::string("(the device query failed)");
            std::string c = rp0.name;
#if defined(SAGUARO_USE_HIP)
            if (rp0.gcnArchName[0] != '\0') c += " (" + std::string(rp0.gcnArchName) + ")";
#else
            c += " (sm_" + std::to_string(rp0.major) + std::to_string(rp0.minor) + ")";
#endif
            return c;
        };
        // SAGUARO_KQL: per quantization type, which kernel decode picks - the staged kql_gu_kernel /
        // kql_down_kernel over the pack's native layers, or the per-entry kernels with the gate that refused.
        const int kql = strata::kernels::native_expert_kql_bits();
        if (kql != 0) {
            const auto& klay = strata::kernels::cpu::expert_layout();
            struct Agg { bool taken = false; int why = 0; };   // per ggml type: staged / the first reason not
            std::map<int, Agg> gu_agg, dn_agg;
            int k_geo_n = 0, k_geo_ff = 0;
            for (int64_t l = 0; l < (int64_t) klay.fmt.size(); ++l) {
                const auto& f = klay.fmt[(size_t) l];
                const strata::kernels::KqlPick pk = strata::kernels::native_expert_kql_pick(
                    f.gu_type, f.d_type, f.n_embd, f.n_ff, f.had_d ? f.had_block : 0);
                if (k_geo_n == 0) { k_geo_n = pk.k_geo_n; k_geo_ff = pk.k_geo_ff; }
                auto& ga = gu_agg[f.gu_type];
                if (pk.gu) ga.taken = true; else if (ga.why == 0) ga.why = pk.why_gu;
                auto& da = dn_agg[f.d_type];
                if (pk.down) da.taken = true; else if (da.why == 0) da.why = pk.why_down;
            }
            const auto why_text = [&](int why, int type, bool gu) -> std::string {
                switch (why) {
                case 1: return std::string("SAGUARO_OLD_IQ_MMVQ=1 (the older kernels run)");
                case 2: return std::string("the layer's shape is not the compiled geometry (") + std::to_string(k_geo_n) + " x " +
                               std::to_string(k_geo_ff) + ")";
                case 3: return "the blob carries an NVFP4 tail";
                case 4: return "the experts are Hadamard-folded";
                case 5: return std::string("the ") + (gu ? "gate/up type " : "down type ") +
                               strata::ggml_type_name((uint32_t) type) +
                               (gu ? " is not one of the family's (Q4_K / Q5_K / Q8_0)"
                                   : " is not one of the family's (Q5_1 / Q8_0, Q5_K on Qwen4)");
                default: return std::string("the staged kernel does not take it");
                }
            };
            std::string gu_staged, dn_staged, rest;
            for (const auto& kv : gu_agg)
                if (kv.second.taken) {
                    if (!gu_staged.empty()) gu_staged += ", ";
                    gu_staged += strata::ggml_type_name((uint32_t) kv.first);
                }
            for (const auto& kv : dn_agg)
                if (kv.second.taken) {
                    if (!dn_staged.empty()) dn_staged += ", ";
                    dn_staged += strata::ggml_type_name((uint32_t) kv.first);
                }
            for (const auto& kv : gu_agg)
                if (!kv.second.taken && kv.second.why != 0) {
                    if (!rest.empty()) rest += "; ";
                    rest += std::string("gate/up ") + strata::ggml_type_name((uint32_t) kv.first) + ": " + why_text(kv.second.why, kv.first, true);
                }
            for (const auto& kv : dn_agg)
                if (!kv.second.taken && kv.second.why != 0) {
                    if (!rest.empty()) rest += "; ";
                    rest += std::string("down ") + strata::ggml_type_name((uint32_t) kv.first) + ": " + why_text(kv.second.why, kv.first, false);
                }
            std::string gu_clause = gu_staged.empty() ? std::string() : ", gate/up " + gu_staged + " on kql_gu_kernel";
            std::string dn_clause = dn_staged.empty() ? std::string() : ", down " + dn_staged + " on kql_down_kernel";
            if (!gu_clause.empty() || !dn_clause.empty()) {
                std::fprintf(stderr, "saguaro generate: staged decode: ACTIVE - SAGUARO_KQL=%d, %s%s%s (the rows "
                             "staged into shared memory; bitwise the per-entry kernels, iq_multi_parity's KQL arms)%s\n",
                             kql, card0().c_str(), gu_clause.c_str(), dn_clause.c_str(),
                             rest.empty() ? "" : ("; the rest on the per-entry kernels - " + rest).c_str());
            } else {
                std::fprintf(stderr, "saguaro generate: staged decode: SAGUARO_KQL=%d is on but not taken - %s\n", kql,
                             klay.fmt.empty()
                                 ? "the pack is the canonical Q2_0 form (no native expert layers); the staged family is the native packs' decode (native_expert_grouped)"
                                 : rest.empty() ? "no layer's gate/up or down is one of the family's"
                                                : rest.c_str());
            }
        }
        // SAGUARO_GRID_PAD: the native MMVQ / bf16 mmvf launches' grid padding (grid_pad.hpp), gfx12 only.
        if (strata::kernels::grid_pad_on()) {
#if defined(SAGUARO_USE_HIP)
            if (have_dev0 && strata::kernels::gfx_arch_is_gfx12(rp0.gcnArchName)) {
                const unsigned slots = strata::kernels::grid_pad_slots(rp0.multiProcessorCount,
                                                                       rp0.maxThreadsPerMultiProcessor, rp0.warpSize);
                const std::string slot_note =
                    slots ? "; " + std::to_string(slots) + " wave slots" : std::string();
                std::fprintf(stderr, "saguaro generate: grid padding: ACTIVE - SAGUARO_GRID_PAD, %s: the native MMVQ / "
                             "bf16 mmvf launches pad their grids past wave-slot multiples (grid_pad_apply%s); the "
                             "padded workgroups retire at the entry guards - the bits cannot move\n",
                             card0().c_str(), slot_note.c_str());
            } else {
                std::fprintf(stderr, "saguaro generate: grid padding: SAGUARO_GRID_PAD is on but not taken - %s\n",
                             have_dev0 ? ("the device is " + card0() + ", the padding is gfx12 (RDNA4) only").c_str()
                                       : "the device query failed");
            }
#else
            std::fprintf(stderr, "saguaro generate: grid padding: SAGUARO_GRID_PAD is on but not taken - the CUDA "
                         "build keeps its launch geometry (the padding is a HIP / gfx12 path)\n");
#endif
        }
#if defined(SAGUARO_USE_HIP)
        // SAGUARO_WMMA_GEMM: the dense WMMA GEMM before hipBLASLt (wmma_gemm.cu), gfx11 / gfx12.  gemm.cu's own
        // reading of the switch (set and non-empty and not '0'); the status is wmma_gemm.cu's device gate.
        {
            const char* wv = std::getenv("SAGUARO_WMMA_GEMM");
            if (wv && wv[0] != 0 && wv[0] != '0') {
                const int st = strata_wmma_gemm_status();
                if (st == 1) {
                    std::fprintf(stderr, "saguaro generate: dense WMMA GEMM: ACTIVE - SAGUARO_WMMA_GEMM, %s: the "
                                 "prompt path's FP16 / BF16 dense GEMMs take wmma_gemm's kernels before hipBLASLt "
                                 "for T >= 16, K a multiple of 16, beta 0 or 1 (the sums round differently than "
                                 "hipBLASLt's - the KL gate, tools/qfn/kl.py, before any default move)\n",
                                 card0().c_str());
                } else {
                    std::fprintf(stderr, "saguaro generate: dense WMMA GEMM: SAGUARO_WMMA_GEMM is on but not taken - %s\n",
                                 st == 0
                                     ? "this build carries no WMMA GEMM kernels (CMAKE_HIP_ARCHITECTURES has no gfx11 / gfx12 target)"
                                     : ("the device is " + card0() + ", the kernels run on the gfx11 / gfx12 cards only").c_str());
                }
            }
        }
#endif
    }
#endif
    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (saguaro_qfn/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any CUDA graph captures a rope kernel.
    int32_t*& d_mrope = state_.d_mrope = nullptr;
    std::vector<int32_t>& mrope_host = state_.mrope_host;
    if (o.vision) {
        const int64_t cells = o.max_context + 64;
        mrope_host.resize((size_t) cells * 3);
        for (int64_t c = 0; c < cells; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) c;
        {   // p2-route-allocs (MEM-1): the image position table is model weights
            strata::mem_route::Scope weights_scope{strata::mem_route::Owner::weights};
            if (strata::mem_route::routed_cudaMalloc(&d_mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                std::fprintf(stderr, "saguaro generate: cannot allocate the image position table\n");
                return 1;
            }
        }
        strata::kernels::mrope_table_set(d_mrope);
    }
    // --batch: each slot decodes at its own conversation's positions (batch windows and slot drafters never read the
    // table above), so a picture conversation runs beside text ones; SAGUARO_PICTURE_SERIAL=1: one table, kept apart
    const bool& picture_serial = state_.picture_serial = [] {
        const char* e = std::getenv("SAGUARO_PICTURE_SERIAL");
        return e != nullptr && e[0] == '1';
    }();
    strata::kernels::slot_rope_enable(o.vision && o.batch > 0 && !picture_serial);
    strata::kernels::ple_set_native_postops(o.native_ple_postops);
    // before session_init: every graph captured from here on has the vector's kernels where it applies
    std::string& cvec_summary = state_.cvec_summary = "0";
    uint64_t& cvec_digest = state_.cvec_digest = 0;   // a session file is bound to the loaded vector (0: none)
    if (!o.cvec_files.empty()) {
        std::string ce;
        // P4 item 1's eleventh unit (PLAN-p4-unit-11; the map's M11's leaf, R24): the control-vector loader moved
        // to saguaro_qfn/model/ - the CvecState struct carries the five Options fields it reads, by reference (the
        // unit-3 GroupPolicy precedent; Options was generate.cpp's file-local type when this landed - strata::config's
        // since the map's M1).  Same call, same position.
        const strata::model::CvecState cvec_state{o.cvec_files, o.cvec_first, o.cvec_last, o.cvec_mode, o.cvec_single};
        if (!strata::model::load_control_vectors(cvec_state, g, cvec_summary, cvec_digest, ce)) {
            std::fprintf(stderr, "saguaro generate: control vector: %s\n", ce.c_str());
            return 2;
        }
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        std::fprintf(stderr, "saguaro generate: --max-context %lld cannot hold %zu prompt + %lld new tokens\n",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    strata::core::SessionState& ss = state_.ss.emplace();
    void*& sbuf = state_.sbuf = nullptr;   // allocated after the layer-split search, sized to CUDA0's own layer range (the carve)
    // **THE ENGINE RAN ON THE LEGACY DEFAULT STREAM, WHICH ON WDDM IS THE SLOW PATH.**  All four session
    // calls - `session_capture`, `session_replay`, `session_token` and `session_loop` - were handed `nullptr`,
    // i.e. stream 0.  `bench/micro/kernel_costs.cu` measures what that costs: EVERY kernel it launches through
    // a wrapper comes back at 28-31 us REGARDLESS OF SIZE, `scale_inplace` on 2,048 floats and `silu_inplace`
    // on 10,240 floats being indistinguishable, which is a fixed per-launch cost and not execution.
    // `bench/micro/graph_node_cost.cu` measures the same kernels on a real stream at 3.63 us ungrapped and
    // 0.805 us inside a graph.  **That is an ~8x penalty on every launch in the engine.**
    cudaStream_t& main_stream = state_.main_stream = nullptr;
    if (cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "saguaro generate: cannot create the main stream\n");
        return 1;
    }
    void* const& main_cs = state_.main_cs = (void*) main_stream;

    // ---- **THE HALF-LEVEL DUMP HAS TO BE ARMED BEFORE `session_capture`, AND THE LADDER MUST NOT BE.**  The
    // half copies are issued from inside `block_layer_pre`/`block_layer_post`, so they are only ever enqueued
    // while a graph is being CAPTURED - arming `ss.block.dump` afterwards would produce a file of zeros that
    // reads exactly like a wrong answer.  The ladder is the opposite: `session_loop` enqueues it per token on
    // the replay stream, so it must be armed after capture to stay out of the graph.
    const uint64_t& half_stride = state_.half_stride = (uint64_t) 2 * g.n_embd + (uint64_t) 2 * g.hc +
                                 (uint64_t) g.n_head * g.head_dim +
                                 (uint64_t) 5 * g.n_head_kv * g.head_dim + 8;
    std::FILE*& half_dump = state_.half_dump = nullptr;
    float*& half_stage = state_.half_stage = nullptr;
    if (!o.dump_halves.empty()) {
        half_dump = std::fopen(o.dump_halves.c_str(), "wb");
        if (half_dump == nullptr) {
            std::fprintf(stderr, "saguaro generate: cannot write %s\n", o.dump_halves.c_str());
            return 1;
        }
        const size_t n = (size_t) g.n_layers * (size_t) half_stride;
        if (strata::mem_route::routed_cudaHostAlloc((void**) &half_stage, n * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: cannot pin the half-dump staging buffer\n");
            return 1;
        }
        ss.block.dump = half_stage;
    }

    strata::core::Doorbell& db = state_.db.emplace();
    if (strata::core::doorbell_init(g, K, db) == 0) {
        std::fprintf(stderr, "saguaro generate: doorbell_init failed\n");
        return 1;
    }
    ss.db = &db;

    // ================================ THE PLE ================================
    //
    // **ITS ABSENCE IS WHY GATE C1 FAILED** (LEDGER L123): layer 1 carries six `blk.1.ple_*` tensors, the whole
    // module was built and parity-tested, and nothing called it.  Everything below is construction - the table
    // is a mapping of the ORIGINAL second GGUF shard, the six weights are already loaded in the arena, and the
    // three buffers are the only allocation.
    strata::kernels::PleTable& ple_table = state_.ple_table.emplace();
    std::vector<float>& ple_emb_host = state_.ple_emb_host = std::vector<float>((size_t) strata::kernels::NG_N_EMBD);
    float*& ple_emb_dev = state_.ple_emb_dev = nullptr;
    float*& ple_scratch = state_.ple_scratch = nullptr;
    if (!o.ple_gguf.empty()) {
        strata::kernels::PleIoOptions pio;
        pio.mode = o.ple_io == "mmap" || o.ple_io == "ram" ? strata::kernels::PleIo::Mmap : strata::kernels::PleIo::Direct;
        pio.lock = o.ple_io == "ram";
        const auto tpl = Clock::now();
        pio.max_inflight = (uint32_t) o.ple_inflight;
        pio.cache_rows = (uint64_t) o.ple_row_cache;
        pio.io_thread = !o.ple_sync_submit;
        // Keep the SSD awake while rows are being asked for (PleReader::set_keepalive): some SSDs stall the first
        // reads 50-150 ms after ~250 ms without a command.  SAGUARO_SSD_KEEPALIVE = ms without a read before one
        // page is read anyway (default 100, 0 = off), SAGUARO_SSD_KEEPALIVE_WINDOW = seconds after the last row
        // request that this goes on (default 60; then the SSD may sleep until the next request).
        {
            const char* ka = std::getenv("SAGUARO_SSD_KEEPALIVE");
            const char* kw = std::getenv("SAGUARO_SSD_KEEPALIVE_WINDOW");
            pio.keepalive_ms = ka != nullptr && *ka ? std::clamp(std::atof(ka), 0.0, 10000.0) : 100.0;
            pio.keepalive_window_s = kw != nullptr && *kw ? std::clamp(std::atof(kw), 1.0, 86400.0) : 60.0;
            if (pio.mode != strata::kernels::PleIo::Direct || !pio.io_thread) pio.keepalive_ms = 0;
        }
        if (!ple_table.open(o.ple_gguf, err, pio)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        // Recommend, never force: when the default direct reads measure slow, switch to the mapped reads (40-100x
        // faster on the reporters' drives); an explicit --ple-io direct is kept and only warned about.
        if (pio.mode == strata::kernels::PleIo::Direct && std::getenv("SAGUARO_PLE_PROBE") == nullptr) {
            constexpr double kSlowRowsPerS = 15000.0;   // ~60 MB/s of 4 KiB pages; a healthy NVMe is >100k
            const double rps = ple_direct_rows_per_s(ple_table);
            if (rps >= kSlowRowsPerS)
                std::fprintf(stderr, "saguaro generate: PLE direct read probe: %.0f rows/s (fine)\n", rps);
            if (rps > 0 && rps < kSlowRowsPerS) {
                // #1984 #1971 #2040: on no platform is the switch made on its own.  Windows: the mapped reads stalled prompts (the first chunk waits for 16 serial page faults
                // a token from a cold table with no progress mark).  Linux SATA SSD: the 15K rows/s bar is NVMe-calibrated, a SATA SSD
                // tops out at 10-14K with direct's 16 reads in flight and mapped reads were 7x slower.  The switch is only made when asked for
                // (SAGUARO_PLE_AUTO_MMAP=1, the 0.1.42 behaviour); otherwise the slow probe warns and direct is kept.
                // (PLAN-ple-disk-stalls: --ple-io auto resolves itself at start - ple_auto.hpp's rule on the
                // machine's facts - so the old knob never switches its provisional open)
                bool auto_mmap = !o.ple_io_explicit && o.ple_io != "auto";
                if (const char* am = std::getenv("SAGUARO_PLE_AUTO_MMAP"); am == nullptr || std::atoi(am) == 0) auto_mmap = false;
                if (auto_mmap) {
                    std::fprintf(stderr, "saguaro generate: --ple-io direct measures slow here (%.0f rows/s, about %.0f MB/s of "
                                         "random 4 KiB reads): using --ple-io mmap instead (the OS file cache holds the pages; "
                                         "--ple-io direct forces the old mode, --ple-io ram keeps the table in RAM)\n",
                                 rps, rps * 4096.0 / 1e6);
                    ple_table.close();
                    pio.mode = strata::kernels::PleIo::Mmap;
                    pio.keepalive_ms = 0;
                    if (!ple_table.open(o.ple_gguf, err, pio)) {
                        std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                        return 1;
                    }
                } else if (o.ple_io != "auto") {
                    // (review N3: under --ple-io auto this WARNING's "kept direct" / "not chosen for you" is
                    //  provisional - the resolution at the expert tier's budget cap may well pick ram - so it
                    //  stays silent and the resolution's one line says the choice and why)
                    std::fprintf(stderr, "saguaro generate: WARNING: --ple-io direct measures slow here (%.0f rows/s, about %.0f "
                                         "MB/s of random 4 KiB reads): a prompt can spend minutes reading layer 1 and trip the "
                                         "stall watchdog (#1425, #1629). --ple-io mmap was 40-100x faster on some DRAM-less NVMe drives but 7x slower on a SATA SSD (#2040), so it is not chosen for you; "
                                         "--ple-io ram needs the RAM for the table%s\n", rps, rps * 4096.0 / 1e6,
                                 o.ple_io_explicit ? "" : " (kept direct: pass --ple-io mmap or --ple-io ram to change it; in a config file's \"args\" they are two entries: \"--ple-io\", \"mmap\")");
                }
            }
            // #4 (2 x P40, Qwen4): a healthy drive still exposes the first chunk's gather.  The rows are read
            // beside layer 0 (a later chunk's are read ahead while the GPU runs this one, prefill.cpp), so the
            // first chunk waits for every row of the chunk on the timing's "ple": chunk x PLE_N_HEADS random
            // 4 KiB reads, ~159 ms of a 2K chunk at the ~200k rows/s a good NVMe does with direct's queue depth.
            // The rows/s bar above is about the drive, not about that wait, so a fast drive passes it in silence.
            // Say the wait here, with the ways out.  Recommend, never force (#1984 #1971 #2040).
            if (rps >= kSlowRowsPerS) {
                const int64_t cref = o.prefill_chunk > 0 ? o.prefill_chunk : 2048;
                const int64_t crows = cref * strata::kernels::PLE_N_HEADS;
                const double chunk_ms = (double) crows / rps * 1e3;
                if (chunk_ms >= 50.0) {
                    const uint64_t tbytes = ple_table.rows() * (uint64_t) ple_table.row_bytes();
                    const strata::platform::MemSample msmp = strata::platform::mem_sample();
                    const std::string ram = msmp.avail_mib ? std::to_string(msmp.avail_mib) + " MiB available"
                                                           : std::string("RAM unknown");
                    std::fprintf(stderr, "saguaro generate: PLE direct reads are healthy (%.0f rows/s), but the first "
                                         "chunk's rows are read beside layer 0: a %lld-token chunk gathers %lld random "
                                         "rows, about %.0f ms of it waits on the SSD (the timing's \"ple\"; a later "
                                         "chunk's gather hides only when the chunk's GPU work outlasts the read). "
                                         "--ple-io ram keeps the table in RAM (the table is %.1f GiB, %s), --ple-io "
                                         "mmap lets the OS cache hold the pages; SAGUARO_READ_GAP_LOG=1 logs the "
                                         "gather's own wall and layer 1's wait%s\n",
                                 rps, (long long) cref, (long long) crows, chunk_ms,
                                 (double) tbytes / (double) (1ull << 30), ram.c_str(),
                                 o.ple_io_explicit ? "" : " (in a config file's \"args\": \"--ple-io\", \"ram\")");
                }
            }
        }
#if !defined(_WIN32)
        // (review N3: same as the slow-probe WARNING above - under --ple-io auto the provisional direct may not
        //  be the mode that runs, so the resolution's one line speaks)
        if (pio.mode == strata::kernels::PleIo::Direct && o.ple_io != "auto") {
            // #605: --ple-io direct's random reads (up to --ple-inflight at once) are for SSDs; a rotational disk
            // can take longer than the stall watchdog's 60 s for one prompt chunk's rows.  Recommended, not forced.
            std::string dev;
            if (!under_wddm() && strata::platform::on_rotational_disk(o.ple_gguf, dev) == 1)   // (WSL's virtual disk says rotational)
                std::fprintf(stderr, "saguaro generate: WARNING: the n-gram table (%s) is on a rotational disk (%s): "
                                     "--ple-io direct reads it at random and can stall a prompt for minutes (#605). "
                                     "--ple-io ram (it then needs RAM for the table) or the model on an SSD is "
                                     "recommended\n", o.ple_gguf.c_str(), dev.c_str());
        }
#endif
        if (pio.lock)
            std::fprintf(stderr, "saguaro generate: PLE table %s (--ple-io ram) in %.1f s\n",
                         ple_table.locked() ? "locked in RAM" : "loaded (not locked)",
                         std::chrono::duration<double>(Clock::now() - tpl).count());
        if (pio.keepalive_ms > 0) {
            // (review N4: under --ple-io auto this line is provisional - the resolution may reopen the table as
            //  ram, where keep-alive is zeroed because no SSD read sits on the path at all; the resolution's
            //  ram line says what runs.  An explicit mode's provisional open is its final one, and the line
            //  stands)
            if (o.ple_io != "auto")
                std::fprintf(stderr, "saguaro generate: the SSD is kept awake while rows are read: one page of the table after "
                                     "%.0f ms without a read, until %.0f s after the last request "
                                     "(SAGUARO_SSD_KEEPALIVE=0 turns it off)\n", pio.keepalive_ms, pio.keepalive_window_s);
        } else if (pio.mode == strata::kernels::PleIo::Direct)
            std::fprintf(stderr, "saguaro generate: SSD keep-alive off: the SSD may fall asleep between reads\n");
        const strata::core::WeightRef* wk = wt.find("blk.1.ple_key.weight");
        const strata::core::WeightRef* wv = wt.find("blk.1.ple_value.weight");
        const strata::core::WeightRef* wnk = wt.find("blk.1.ple_norm_key.weight");
        const strata::core::WeightRef* wnq = wt.find("blk.1.ple_norm_query.weight");
        const strata::core::WeightRef* wnc = wt.find("blk.1.ple_norm_conv.weight");
        const strata::core::WeightRef* wc = wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            std::fprintf(stderr, "saguaro generate: the pack has no blk.1.ple_* tensors, so the PLE cannot be "
                                 "wired - and running without it is a DIFFERENT MODEL (LEDGER L123)\n");
            return 1;
        }
        // `ple_key` is S2 and the loader has already widened its scales to f32, so the two planes are located
        // by the sizes the `WeightRef` records rather than re-derived - the same rule `plane_ptrs` follows.
        if (!wk->quantized()) {
            // plan v0.3 P6: the IQ model files' BF16 key (the pack's extra.bin, raw BF16)
            ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
        } else if (wk->data != nullptr) {
            ss.ple.w.key_codes = (const uint8_t*) wk->data;
            ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
        }
        if (o.native_ple_key && wk->quantized()) {
            if (!wk->native_data || (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 &&
                                     wk->native_type != 8) || !wk->native_q8_1) {
                std::fprintf(stderr, "saguaro generate: native PLE key is absent or incompatible\n");
                return 1;
            }
            ss.ple.w.key_native_data = wk->native_data;
            ss.ple.w.key_native_type = wk->native_type;
            ss.ple.w.key_native_q8_1 = wk->native_q8_1;
        }
        ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
        if (::strata::geo::kQwen4 && wv->hc_q8 != nullptr && o.native_ple_key && wk->quantized() && wk->native_data != nullptr) {
            ss.ple.w.value_native_data = wv->hc_q8;   // the GGUF's Q8_0 value rows (NativeDense), exact
            ss.ple.w.value_native_type = 8;
        }
        ss.ple.w.norm_key = (const float*) wnk->data;
        ss.ple.w.norm_query = (const float*) wnq->data;
        ss.ple.w.norm_conv = (const float*) wnc->data;
        // The conv1d kernel reads F16, so this cast is a claim about the pack's storage.  A checkpoint that keeps
        // the tensor F32 (Q8_0, UD-Q4_K_XL) would hand the kernel the low halves of the f32 words - not an error,
        // a plausible wrong layer-1 routing.  tools/iq_pack.py narrows it (index kind 3); a pack that did not is
        // refused here (#255, gopinath87607).  F16 is index kind 5 or 3 (F16InF32) in a native pack and kind 0
        // (verbatim 2-byte F16) in the canonical Q2_0 pack; BF16 (kind 4) has the same size and is not F16.
        const bool f16 = wc->kind == strata::core::WeightKind::F16InF32 ||
                         (wc->kind == strata::core::WeightKind::Verbatim && wc->code_bits == 0);
        if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
            std::fprintf(stderr, "saguaro generate: blk.1.ple_conv1d.weight is not stored as F16 (pack index kind %d, "
                                 "%llu B for %lld values); the PLE conv1d kernel reads F16 - repack with "
                                 "tools/iq_pack.py\n",
                         (int) wc->kind, (unsigned long long) wc->bytes, (long long) wc->elements);
            return 1;
        }
        ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        ss.ple.consts = strata::kernels::ple_artifact_consts();
        // a Qwen4 file carries its own hash constants (the same structure, checked by compiled_geometry_mismatch): use them
        try {
            const strata::GgufFile pm(o.native_shards.front());
            auto take = [&](const char* key, uint64_t* dst, int n) {
                const strata::MetaValue* v = pm.get(std::string("qwen4exp.") + key);
                if (!v || v->type != strata::MetaType::ARRAY || (int) v->items.size() < n) return false;
                for (int i = 0; i < n; ++i) dst[i] = v->items[(size_t) i].u;
                return true;
            };
            strata::kernels::PleConsts fc = ss.ple.consts;
            if (take("ple.layer_multipliers", fc.mult, strata::kernels::NGRAM_SIZE) &&
                take("ple.head_vocab_sizes", fc.vocab, strata::kernels::PLE_N_HEADS) &&
                take("ple.head_offsets", fc.offset, strata::kernels::PLE_N_HEADS)) {
                if (std::memcmp(&fc, &ss.ple.consts, sizeof fc) != 0)
                    std::fprintf(stderr, "saguaro generate: the model's PLE hash constants differ from Flash-Next's: using the "
                                         "file's\n");
                ss.ple.consts = fc;
            }
        } catch (const std::exception&) {}
        if (o.ple_delay_us > 0) ple_table.set_injected_delay_us(o.ple_delay_us);
        ss.ple.table = &ple_table;
        ss.ple.token = &ss.ple_token;
        ss.ple.prev = ss.ple_prev;
        // `ss.ple.hist` and the ready() check wait for `session_init`, which carves the history - the session is
        // now allocated after the layer-split search (see the carve), and the wiring lands there
        ss.ple.emb_host = ple_emb_host.data();
        if (strata::mem_route::routed_cudaMalloc((void**) &ple_emb_dev, (size_t) strata::kernels::NG_N_EMBD * 4) != cudaSuccess ||
            strata::mem_route::routed_cudaMalloc((void**) &ple_scratch, strata::core::ple_run_scratch_bytes()) != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: the PLE buffers failed\n");
            return 1;
        }
        ss.ple.emb_dev = ple_emb_dev;
        ss.ple.scratch = ple_scratch;
    } else {
        std::fprintf(stderr,
                     "saguaro generate: PLE OFF by explicit --no-ple diagnostic request.\n"
                     "  The tokens below are NOT this model's; this is only useful for A/B measurement.\n");
    }

    float*& d_parts = state_.d_parts = nullptr;
    if (strata::mem_route::routed_cudaMalloc(&d_parts, (size_t) K * g.n_embd * 4) != cudaSuccess ||
        cudaMemset(d_parts, 0, (size_t) K * g.n_embd * 4) != cudaSuccess) {
        std::fprintf(stderr, "saguaro generate: the parts buffer failed\n");
        return 1;
    }

    // ---- --split-skip-if-fits: before any later stage loads, does CUDA0 alone hold every profiled pair?  What it
    // still has to allocate on one GPU is the whole session (the KV of every layer), the drafter and the head
    // (kDrafterMib below), the verify windows and the reserve; the prompt path borrows from the cache.  If the
    // profile's pairs fit in what is left, a split would only add the hand-offs: run on CUDA0 alone.
    if (multi_gpu && split_auto && o.split_skip_if_fits) {
        std::vector<std::pair<int32_t, int32_t>> prof;
        int64_t pslots = 0;
        std::string perr;
        const bool remote = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        if (remote || o.expert_profile.empty() ||
            !strata::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, prof, pslots, perr)) {
            std::fprintf(stderr, "saguaro generate: --split-skip-if-fits: %s; the split stays\n",
                         remote ? "remote expert caches are in use" : perr.empty() ? "no expert profile" : perr.c_str());
        } else {
            const auto& lay = strata::kernels::cpu::expert_layout();
            int64_t pairs_bytes = 0;
            for (const auto& pr : prof)
                pairs_bytes += native_pack ? strata::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(pr.first), slot_guard)
                                           : (int64_t) lay.max_blob;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            const int64_t session = (int64_t) strata::core::session_bytes(g, o.max_context, K, 0, g.n_layers);
            const int64_t held_back = session + (((int64_t) o.vram_reserve_mib + 1000 + 96) << 20);   // + drafter/head, windows
            const int64_t room = (int64_t) fb - held_back;
            cudaDeviceProp dp{};
            cudaGetDeviceProperties(&dp, 0);
            if (pairs_bytes <= room) {
                std::fprintf(stderr, "saguaro generate: layer split skipped (--split-skip-if-fits): CUDA0 (%s) holds all "
                                     "%zu profiled pairs (%.2f GiB) with the session (%.2f GiB, %lld-token context), "
                                     "the drafter and the reserve: %.2f GiB free, %.2f GiB to spare - one GPU\n",
                             dp.name, prof.size(), (double) pairs_bytes / 1073741824.0, (double) session / 1073741824.0,
                             (long long) o.max_context, (double) fb / 1073741824.0,
                             (double) (room - pairs_bytes) / 1073741824.0);
                multi_gpu = false;
                split_auto = false;
                split_devs.clear();
                split_at.clear();
                o.layer_split.clear();
            } else {
                std::fprintf(stderr, "saguaro generate: --split-skip-if-fits: CUDA0 (%s) would hold only %.2f of the "
                                     "profile's %.2f GiB (%.2f GiB free, %.2f GiB for the session, drafter and "
                                     "reserve): the split stays\n", dp.name,
                             (double) std::max<int64_t>(room, 0) / 1073741824.0, (double) pairs_bytes / 1073741824.0,
                             (double) fb / 1073741824.0, (double) held_back / 1073741824.0);
            }
        }
    }
    strata::core::Verifier::set_commit_async(!multi_gpu);   // see Verifier::set_commit_async
    // --pipeline-windows (opt-in): one conversation's windows with the two stages of a layer split overlapped.  Decided
    // here, before any stage sizes its expert cache (the second verifier per stage and the snapshots are allocated
    // after the caches, so their room is kept out of them).  What it does not support turns it off, said once.
    // 0.1.43: not asked for (-1) = on (2) for gfx12 layer splits of three or more stages, where it was measured (4x R9700);
    // with two stages it loses (the drafter's chain shares the last card with its window).  SAGUARO_PIPELINE_AUTO=0 keeps
    // it off, --pipeline-windows N asks for it as before.  Anything it does not support leaves it off, said nothing.
    // 0.1.44: the drafter can sit on the first stage's card (see mtp_first below) when its draft head is the subset file: the main head
    // stays on the last card and only the subset's rows are copied over once
    const bool mtp_first_ok = [&] {
        if (o.mtp.empty() || o.spec < 2) return false;
        if (const char* fh = std::getenv("SAGUARO_MTP_FULL_HEAD"); fh != nullptr && fh[0] == '1') return false;
        std::error_code ec;
        return o.mtp_draft_vocab.empty() ? std::filesystem::exists(std::filesystem::path(o.mtp) / "draft_vocab.bin", ec)
                                         : std::filesystem::exists(o.mtp_draft_vocab, ec);
    }();
    const bool pw_auto = o.pipeline_windows < 0;
    if (pw_auto) {
        static const char* ae = std::getenv("SAGUARO_PIPELINE_AUTO");
        static const char* am = std::getenv("SAGUARO_PIPELINE_AUTO_MIN_STAGES");
        // two stages pay off only with the drafter on the first card (0.1.44, mtp_first): its chain no longer shares the last card with the window
        const size_t min_st = am != nullptr ? (size_t) std::max(2, std::atoi(am))
                                            : (mtp_first_ok && mtp_first_default_on() ? 2 : 3);
        bool on = o.serve && multi_gpu && !split_same && split_devs.size() + 1 >= min_st && !(ae != nullptr && std::atoi(ae) == 0);
#if defined(SAGUARO_USE_HIP)
        on = on && decode_defaults_arch_ok();
#else
        on = false;
#endif
        const bool helpers_a = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        on = on && !o.mtp.empty() && o.spec >= 2 && o.batch == 0 && o.peer_device < 0 && !helpers_a && !o.adapt_async;
        o.pipeline_windows = on ? 2 : 0;
        if (on)
            std::fprintf(stderr, "saguaro generate: --pipeline-windows 2 is on by default for a layer split of %zu stages "
                                 "(--pipeline-windows 0 or SAGUARO_PIPELINE_AUTO=0 turns it off)\n", split_devs.size() + 1);
    }
    if (o.pipeline_windows > 0) {
        const bool helpers = o.expert_cache_remote[0] > 0 || o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
        const char* off = !o.serve ? "it needs --serve"
                        : split_same ? "it needs each stage of the layer split on its own GPU"
                        : !multi_gpu ? "it needs a layer split on two GPUs"
                        : split_devs.empty() ? "it needs a layer split into two or more stages"
                        : split_devs.size() > 1 && o.pipeline_windows == 1 ? "--pipeline-windows 1 needs exactly two stages"
                        : split_devs.size() > 1 && o.adapt_async ? "not with --adapt-async on three or more stages"
                        : o.mtp.empty() || o.spec < 2 ? "it needs the MTP drafter (--mtp, --spec)"
                        : o.batch != 0 ? "not with --batch slots"
                        : o.peer_device >= 1 ? "not with --peer-device"
                        : helpers ? "not with the helper caches (--expert-cache-device1..3, --remote-expert-opt)"
                        : nullptr;
        if (off != nullptr) {
            std::fprintf(stderr, "saguaro generate: --pipeline-windows %d is off: %s\n", o.pipeline_windows, off);
            o.pipeline_windows = 0;
        } else if (!pw_auto && o.pipeline_windows >= 2 && split_devs.size() == 1) {
            // #2637: the default (above) takes two stages only with the draft layer on the first card (mtp_first); asked for by
            // hand it was taken without a word.  Recommend, never force: it stays on as asked, and the line says what it costs.
            const char* e0 = std::getenv("SAGUARO_MTP_STAGE0");
            const bool first_card = mtp_first_ok && (e0 != nullptr ? std::atoi(e0) != 0 : mtp_first_default_on());
            if (!first_card)
                std::fprintf(stderr, "saguaro generate: note: --pipeline-windows %d on a layer split of two stages without the draft layer "
                                     "on the first card (%s): the draft chain then shares the last card with its window and the "
                                     "pipeline lost to the serial loop on 2x R9700 before 0.1.44 (docs/MULTI_GPU.md); kept as asked, "
                                     "--pipeline-windows 0 turns it off\n", o.pipeline_windows,
                             !mtp_first_ok ? "it needs --mtp with --spec 2 or more and the draft head's subset file (draft_vocab.bin)"
                                           : "SAGUARO_MTP_STAGE0=1 asks for it");
        }
    }
    // ---- layer split across GPUs: each later stage's own copy of the dense weights, its session and (the last) the
    // head, made on its device before the host arena is mapped (as the drafter below, for the same WDDM reason)
    std::vector<std::unique_ptr<GpuStage>>& stages = state_.stages;
    // One stage's dense weights on its device (the caller has made it current): `trim` = only layers [lb, le).
    auto load_stage_weights = [&](GpuStage& st, int64_t lb, int64_t le, bool trim) -> bool {
        std::set<std::string> skip_s = skip_base;
        uint64_t pool_s = pool_bytes;
        if (trim) {
            add_foreign(lb, le, skip_s, false);
            strata::core::NativeDense::set_layer_range((int) lb, (int) le);
            if (!strata::core::WeightTable::pool_bytes(o.pack, pool_s, err, &skip_s)) {
                std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                return false;
            }
            std::fprintf(stderr, "saguaro generate: layer split: CUDA%d loads the dense weights of layers %lld-%lld only\n",
                         st.dev, (long long) lb, (long long) le - 1);
        } else {
            skip_s = skip;
        }
        void* arena_s = nullptr;
        cudaError_t ce_s;
        {   // p2-route-allocs (MEM-1): the split-stage weight arena is the weights owner's
            strata::mem_route::Scope weights_scope{strata::mem_route::Owner::weights};
            ce_s = strata::mem_route::routed_cudaMalloc(&arena_s, pool_s);
            if (ce_s == cudaErrorMemoryAllocation)   // #1 item 5: the card may still be handing back the memory of
                ce_s = arena_malloc_wait(arena_s, pool_s,   // a just-exited process (the reporter's very line: this
                                          ("CUDA" + std::to_string(st.dev) + " weights").c_str());   // split stage)
        }
        if (ce_s != cudaSuccess ||
            !st.wt.load(o.pack, arena_s, pool_s, err, skip_s.empty() ? nullptr : &skip_s)) {
            cudaGetLastError();
            size_t free_b = 0, total_b = 0;   // #486: what that card had free
            cudaMemGetInfo(&free_b, &total_b);
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d weights: %s (%llu MiB needed, %llu MiB of %llu "
                                 "MiB free on that card)\n", st.dev,
                         err.empty() ? "the weight arena does not fit" : err.c_str(),
                         (unsigned long long) (pool_s >> 20), (unsigned long long) (free_b >> 20),
                         (unsigned long long) (total_b >> 20));
            return false;
        }
        if (!o.native_dense_gguf.empty() && !st.dense.load(o.native_dense_gguf, st.wt, err, o.native_ple_key)) {
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d native dense projections: %s\n", st.dev,
                         err.c_str());
            return false;
        }
        return true;
    };
    for (size_t i = 0; multi_gpu && i < split_devs.size(); ++i) {
        stages.push_back(std::make_unique<GpuStage>());
        GpuStage& st = *stages.back();
        st.dev = split_devs[i];
        double free_gib = 0;
        if (!strata::core::RemoteExperts::preflight(st.dev, free_gib, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        const strata::core::OnDevice on(st.dev);
        // Later stages' weights load here (0.1.39), except `--layer-split auto` with the trim asked: those load after
        // the split search (see late_weights), so `auto` can trim them too.
        if (!late_weights) {
            const int64_t lb = stage_trim ? split_at[i] : 0;
            const int64_t le = stage_trim ? (i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers) : 0;
            if (!load_stage_weights(st, lb, le, stage_trim)) return 1;
        }
        // THE SESSION AND THE HEAD WAIT FOR THE SPLIT SEARCH.  `session_bytes` prices a stage's session by its
        // LAYER RANGE (the carve - every stage used to hold all 48 layers' state whatever it ran), so the
        // sessions are allocated after the search below has set `st.lb`/`st.le`; the last stage's head follows.
        if (cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st.adapt_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&st.adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: its streams failed\n", st.dev);
            return 1;
        }
        // a control vector (the speed projection): its tables on this device too - the stage's layers apply it here
        if (!strata::kernels::cvec_replicate(err)) {
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: %s\n", st.dev, err.c_str());
            return 1;
        }
        // --vision: this device's image-position table (the identity until a picture request), read by every rope
        // kernel its stage runs - set before any of its graphs is captured
        if (o.vision) {
            if (strata::mem_route::routed_cudaMalloc(&st.mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(st.mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: the image position table failed\n", st.dev);
                return 1;
            }
            strata::kernels::mrope_table_set(st.mrope);
        }
        // its own PCIe share of the missed experts (the same rule as CUDA0's above: its link is probed).  A given
        // --pcie-frac is every stage's share and skips these probes (pcie_given); there is no per-stage setting yet.
        st.pcie_frac = o.pcie_frac;
        if (!pcie_given && native_pack) {
            std::string bursts;
            const double bw = probe_pcie_h2d_gbps(&bursts);
            if (bw > 0.0) st.pcie_frac = pcie_frac_for_gbps(bw, 0.55);
            st.link_gbps = bw;
            std::fprintf(stderr, "saguaro generate: layer split: CUDA%d PCIe probe %.1f GB/s (best of %s) -> pcie_frac "
                                 "%.2f\n", st.dev, bw, bursts.c_str(), st.pcie_frac);
        }
        if (!late_weights) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "saguaro generate: layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                                 "follows the split search)\n", st.dev, (double) fb / 1073741824.0);
        }
    }
    GpuStage* const& last_st = state_.last_st = stages.empty() ? nullptr : stages.back().get();
    // 0.1.44: the drafter on the FIRST stage's card, for a two-stage pipelined decode.  Its chain then runs while that card is idle
    // (stage 0 has finished the window the chain follows), not beside the last stage's window on the last card, where the two
    // streams share the card and each takes ~2x as long (stage-1 window 11 -> 25 ms, chain 7 -> 21 ms, 2x R9700).  The chain's
    // source rows are copied over once per chain (stage_source_R), the draft head's rows once at load.
    const bool& mtp_first = state_.mtp_first = [&] {
        if (!mtp_first_ok || o.pipeline_windows < 2 || stages.empty() || o.batch != 0) return false;
        const char* e = std::getenv("SAGUARO_MTP_STAGE0");
        if (e != nullptr) return std::atoi(e) != 0;   // 0 keeps the drafter on the last card, 1 asks for the first
        return mtp_first_default_on();
    }();

    std::vector<std::pair<int32_t, int32_t>>& profile = state_.profile;
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        if (!strata::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, profile, pslots, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        // An explicit number truncates the ranked list ("what would 2,000 slots give" without rebuilding the
        // file).  `--expert-cache 0` used to take the count the profile was built for; the profile now ranks
        // every pair (issue #46: a card that holds more than the old 8,000 used to stop there), so it means auto.
        if (o.expert_cache == 0) o.expert_cache = -1;
        // Multi-GPU: SAGUARO_PEER_HOT=<f> gives the peer card a share f of the HOT pairs, so both cards
        // compute routed experts every layer (the primary alone did ~25 of ~30 per layer-window).  Of the first
        // SAGUARO_PEER_HOT_AT (default 8700, ~ the primary's slots) ranks, every pair with floor((r+1)f) > floor(rf)
        // moves to just after that point: the primary fills past them, the peer (which takes what the primary does
        // not hold, in order) gets them first.
        if (o.peer_device >= 1) {   // default 0.45 (measured: 0.3-0.6 all better than 0; 0 = off, e.g. for the gate)
            const char* ph = std::getenv("SAGUARO_PEER_HOT");
            const double f = ph ? std::atof(ph) : 0.45;
            const char* pa = std::getenv("SAGUARO_PEER_HOT_AT");
            const size_t at = std::min(profile.size(), (size_t) (pa ? std::atoll(pa) : 8700));
            if (f > 0.0 && f < 1.0 && at > 0) {
                std::vector<std::pair<int32_t, int32_t>> keep, moved;
                for (size_t r = 0; r < at; ++r) {
                    const bool to_peer = (int64_t) ((double) (r + 1) * f) > (int64_t) ((double) r * f);
                    (to_peer ? moved : keep).push_back(profile[r]);
                }
                const size_t n_moved = moved.size();
                // the primary's share continues with the ranks after `at` until it is full; then the moved ones
                std::vector<std::pair<int32_t, int32_t>> out;
                out.reserve(profile.size());
                out.insert(out.end(), keep.begin(), keep.end());
                const size_t fill = std::min(profile.size(), at + n_moved);   // what the primary still takes
                out.insert(out.end(), profile.begin() + (long) at, profile.begin() + (long) fill);
                out.insert(out.end(), moved.begin(), moved.end());
                out.insert(out.end(), profile.begin() + (long) fill, profile.end());
                profile.swap(out);
                std::fprintf(stderr, "saguaro generate: SAGUARO_PEER_HOT %.2f: %zu of the first %zu ranked pairs moved "
                                     "behind rank %zu (the peer's)\n", f, n_moved, at, fill);
            }
        }
        std::fprintf(stderr, "saguaro generate: profile %s: %zu ranked pairs, built for %lld slots\n",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }
    // #477: the whole ranking as loaded, the prior of --expert-profile-save's order (a layer split keeps only
    // CUDA0's pairs in `profile` below).  Empty without --expert-profile-save.
    std::vector<std::pair<int32_t, int32_t>>& profile_loaded = state_.profile_loaded;
    if (!o.expert_profile_save.empty()) profile_loaded = profile;
    // ---- layer split across GPUs: "auto" places the split points by a cost model of one decode window, measured on
    // the 5080 + 3090 rig (bench/results/2026-09-29-layer-split):
    //   - every layer costs its GPU a time inversely proportional to SMs x clock (0.33 ms on an RTX 5080, 0.50 on a
    //     3090: the per-layer round trip and kernels, not the bytes - both cards have ~950 GB/s);
    //   - an expert no cache holds costs ~190 ms per unit of routed mass: the CPU pool in decode and the PCIe stream
    //     in prompts (fitted: the sweep's best K, 26-28, is where one more layer on the faster card stops paying
    //     for the ~0.1% of the mass it pushes out of its cache);
    //     SCALED PER STAGE BY ITS PROBED LINK against the 20 GB/s x16 reference (pcie_frac_for_gbps' rule): the
    //     prompt path fetches a missed expert over ITS stage's link, so a stage on a narrow link pays
    //     proportionally more per missed unit.  Without this the search is blind to asymmetric cards:
    //     2026-10-04, 2x 4090 D with CUDA1 on a physical x1 link (1.6 GB/s), auto chose K=22 and read prompts
    //     at ~350 tok/s; with the scale (x12 on CUDA1) it chooses the fit-in-cache boundary K=38: ~1400 tok/s.
    //     With every scale 1.0 the objective is the formula the 190 ms was fitted with (unchanged).
    //   - which experts a cache holds: its layers' profiled pairs, hottest first, until its free VRAM (less the
    //     reserve, the prompt path's buffers and, on a later GPU, 1 GiB for its windows and the drafter) is used;
    //     the routed mass a cache holds follows the COVERAGE CURVE below, not the (r+1)^-1.2 this used to use.
    // Up to 4 GPUs every placement is tried; beyond, the layers are shared in proportion to speed.
    // A FOUR-WAY PLACEMENT USED TO BE THE PROPORTIONAL GUESS AND NOTHING ELSE.  That formula reads only
    // `layer_ms`, so on four GPUs the free VRAM a placement leaves for expert caches - the whole point of
    // the search - never entered it.  It does now; see the ns == 4 branch below.
    // SAGUARO_SPLIT_MISS_MS tunes the miss cost (a slower CPU: higher).
    // THE PROMPT PATH'S BUFFERS ARE BORROWED FROM THE CACHE, NOT WITHHELD BESIDE IT.  With borrowing the cache
    // is sized first and at full size, and the prompt path is laid out in the tail of it (`Prefill::relayout`),
    // so it withholds no VRAM of its own and this reserve is zero.  Only without borrowing - no profile to fill
    // a cache from, or --no-prefill-borrow - do the buffers take a reserve, and then this estimate stands in
    // for buffers that cannot be priced exactly yet because the sessions do not exist.  `plan_lend` uses the
    // exact `Prefill::bytes_needed` as soon as it can.
    const bool& pf_borrow = state_.pf_borrow = !o.no_prefill_borrow && !o.expert_profile.empty();
    // (#340: the estimate predates the streamed ring: from 1024-token chunks the prompt path also holds a ring of
    // whole expert blobs, which a split without borrowing sizes at 96 (Prefill::set_ring_override below) and books
    // here - without it a `--no-prefill-borrow` split filled the cards and the draft head no longer fit)
    const int64_t split_ring_mib =
        (multi_gpu && !pf_borrow && o.prefill_chunk >= strata::prefill::Prefill::stream_all_min_tokens())
            ? (int64_t) ((96ull * (uint64_t) strata::kernels::cpu::expert_layout().max_blob + (1ull << 20) - 1) >> 20)
            : 0;
    if (split_ring_mib > 0) strata::prefill::Prefill::set_ring_override(96);
    if (o.prefill_pipe >= 0.0) strata::prefill::Prefill::set_pipe(o.prefill_pipe);
    // --prefill-pipe auto's saved value (prefill-pipe.txt beside the expert profile): one row per layout (the pack, the
    // split, its cards) and state (what else moves b/a).  The state string is built where the row loads - once the
    // caches are filled and the VRAM share is known - not here: --resident-budget's host cap and the arena's
    // over-commit fallback move o.resident_budget, and the batch sizing moves o.batch, after this point, so the key
    // built here would record the REQUESTED figures, not the effective ones the run executes with (REVIEW-RESULT N1)
    std::string& pipe_auto_path = state_.pipe_auto_path;
    std::string& pipe_auto_layout = state_.pipe_auto_layout;
    bool& pipe_auto_stateful = state_.pipe_auto_stateful = false;
    if (o.prefill_pipe_auto && multi_gpu) {
        const std::string& prof = !o.expert_profile_save.empty() ? o.expert_profile_save : o.expert_profile;
        const size_t slash = prof.find_last_of("/\\");
        pipe_auto_path = prof.empty() ? std::string() :
                         (slash == std::string::npos ? std::string() : prof.substr(0, slash + 1)) + "prefill-pipe.txt";
        std::string devs;
        for (const int d : split_devs) devs += "," + std::to_string(d);
        pipe_auto_layout = o.pack + " split " + o.layer_split + " on 0" + devs;
        pipe_auto_stateful = true;
        strata::prefill::Prefill::set_pipe_auto(o.prefill_pipe_seed);
    }
    // SAGUARO_GEMM_AUTOTUNE: the table's home is the config's var dir - the one --session-dir's sessions are
    // under - not the expert profile's folder: a test config reusing a production expert profile used to write
    // gemm-autotune.txt into the production var dir (bl38fix step 2).  gemm.cu still loads it at the prefill's
    // init, fingerprint-gated, and a first start measures this card's GEMM winners into it; with no --session-dir
    // the expert profile's folder stands, as before.
    if (const char* autotune = std::getenv("SAGUARO_GEMM_AUTOTUNE"); autotune != nullptr && autotune[0] == '1') {
#ifdef SAGUARO_GPU_METAL   // (the GEMM autotune is the CUDA / HIP prefill's: off on a Mac)
        std::fprintf(stderr, "NOTE saguaro: SAGUARO_GEMM_AUTOTUNE is CUDA / HIP only - off on Metal\n");
#else
        const std::string& prof = !o.expert_profile_save.empty() ? o.expert_profile_save : o.expert_profile;
        strata::prefill::gemm_autotune_set_table_path(
            strata::prefill::gemm_autotune::table_home(o.session_dir, prof, "gemm-autotune.txt"));
#endif
    }
    const int64_t& split_pf_mib = state_.split_pf_mib =
        (o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 + split_ring_mib : 0;
    // the Looped adapter: refused on anything but one compute stage (a layer split's per-stage hand-offs and the
    // batch slots are not wired for it), then loaded before any session, verifier or prompt path is sized
    if (!o.loop_adapter.empty()) {
        if (multi_gpu || !split_devs.empty()) {
            std::fprintf(stderr, "saguaro generate: --loop-adapter currently requires a single compute stage "
                                 "(--layer-split is not supported yet)\n");
            return 2;
        }
        if (o.batch > 0) {
            std::fprintf(stderr, "saguaro generate: --loop-adapter needs the main context's decode loop, which is gone "
                                 "(PLAN-solo-loop-removal step 4): --serve answers in batch slots, so the adapter runs "
                                 "with a one-shot generate, not --serve\n");
            return 2;
        }
        const int passes = o.loop_passes > 0 ? o.loop_passes : 2;
        std::string loop_sum, loop_err;
        if (!strata::kernels::loop_adapter_load(o.loop_adapter, passes, o.loop_cd_omega, g.n_layers, g.n_embd, g.hc,
                                                loop_sum, loop_err, o.loop_cd_thinking, o.loop_cd_think_start,
                                                o.loop_cd_think_end)) {
            std::fprintf(stderr, "saguaro generate: %s\n", loop_err.c_str());
            return 2;
        }
        std::fprintf(stderr, "saguaro generate: loop adapter loaded (%s) from %s\n", loop_sum.c_str(),
                     o.loop_adapter.c_str());
    }
    // ---- WHAT A STAGE RESERVES, AND ON WHICH STAGE.  The flat 1 GiB this used to withhold from EVERY stage
    // after the first was booked "for its windows and the drafter", but the windows measure 75 MiB ("window up
    // to 6 tokens, 74.1 MiB of device buffers", on every boot) and the drafter is loaded on ONE stage - the
    // last one, which is also the only one that holds the head.  On the two identical 8 GB cards that GiB was
    // the entire difference between CUDA0's cache and CUDA1's: 814 slots against 188, 2026-09-30.  Both of
    // those allocations are already made before a stage's cache is sized, so what has to be held back here is
    // the windows and - only on the stage that carries them - the drafter and the head.
    const int64_t& kWindowMib = state_.kWindowMib = 96;       // the verify windows; 75 MiB measured, rounded up
    const int64_t& kDrafterMib = state_.kDrafterMib = 1000;    // the MTP drafter (839 MiB) + the head, on the last stage only
    // --pipeline-windows: a second verifier on every stage (its arena alone is 70-75 MiB and its graphs come on top:
    // 64 MiB left two RTX 5070 Ti under Linux short of it) and, with the decode pipelined, two copies of the first
    // stage's GDN state (sized from its session where the first card's cache is sized; this is the split search's
    // estimate).  Allocated after the caches, so kept out of them.
    const int64_t& kPipeWindowMib = state_.kPipeWindowMib = o.pipeline_windows > 0 ? 160 : 0;
    const int64_t& kPipeSnapMib = state_.kPipeSnapMib = o.pipeline_windows >= 2 ? 96 : 0;   // ~3 MiB per GDN layer, twice, ~15 layers
    // upstream-bugs-1211 (Basalt's StagePostCache, split_budget.hpp - dd152e485/d1ce85075): a later card's
    // POST-CACHE workspace as its own priced line, beside the window buffers above.  What a later card allocates
    // after its cache is sized and the window line does not cover: the first-use window captures' own growth
    // (#2192 measured a batch window's capture taking ~100 MiB from a card that started it at 153 MiB free and
    // falling to 52 - the first window then never finished), the batch windows' graphs and the sampler scratch.
    // SAGUARO_SPLIT_POSTCACHE_MIB changes it; 0 keeps the old shape (the windows' line alone).
    const int64_t& kPostCacheMib = state_.kPostCacheMib = [] {
        const char* v = std::getenv("SAGUARO_SPLIT_POSTCACHE_MIB");
        return v != nullptr ? (int64_t) std::max(0, std::atoi(v)) : (int64_t) 96;
    }();
    // ---- P4 item 1's thirteenth unit (PLAN-p4-unit-13; the map's M12, R30): the layer split's search - the 628
    // lines from gdn_snapshot_bytes to stage_of - moved to saguaro_qfn/exec/split_search.hpp, with the explicit
    // SplitSearchState struct the region's [&] captures became (the GpuStage barrier's seam: the search reads only
    // each stage's dev - REPORT-p4-unit-13.md).  The struct rides as the accessors' first argument; the search's
    // two failure returns come back as run_split_search's, and main() carries them out as its own.
    strata::exec::SplitSearchState& split_search_state = state_.split_search_state.emplace(strata::exec::SplitSearchState{
        .g = g,
        .K = K,
        .multi_gpu = multi_gpu,
        .split_auto = split_auto,
        .split_own_auto = split_own_auto,
        .late_weights = late_weights,
        .mtp_first = mtp_first,
        .skip_base = skip_base,
        .split_at = split_at,
        .native_pack = native_pack,
        .slot_guard = slot_guard,
        .wt = wt,
        .err = err,
        .profile = profile,
        .split_pf_mib = split_pf_mib,
        .kWindowMib = kWindowMib,
        .kDrafterMib = kDrafterMib,
        .kPipeWindowMib = kPipeWindowMib,
        .kPipeSnapMib = kPipeSnapMib,
        .kPostCacheMib = kPostCacheMib,
        .pack = o.pack,
        .max_context = o.max_context,
        .native_dense_gguf = o.native_dense_gguf,
        .native_ple_key = o.native_ple_key,
        .vram_reserve_mib = o.vram_reserve_mib,
        .vram_reserve_later_mib = o.vram_reserve_later_mib,
        .kv_resident = o.kv_resident,
        .prefill_auto = o.prefill_auto,
        .prefill_chunk = o.prefill_chunk,
        .stage_dev = [&](size_t i) -> int { return stages[i]->dev; },
        .add_foreign = add_foreign,
        .probe_pcie_h2d_gbps = probe_pcie_h2d_gbps,
        .stage_count = (int) stages.size(),
    });
    if (const int split_search_rc = strata::exec::run_split_search(split_search_state); split_search_rc != 0)
        return split_search_rc;
    // the whole ranking, hottest first, before each stage takes its own layers' share: the resident RAM copy ranks
    // the experts no GPU holds over ALL the layers (with CUDA0's share alone, a copy that did not fit kept only layers
    // 0..K-1's experts and read every later layer's from the files)
    std::vector<std::pair<int32_t, int32_t>>& profile_all = state_.profile_all;
    if (multi_gpu) {
        profile_all = profile;
        std::vector<std::pair<int32_t, int32_t>> mine;
        for (const auto& pr : profile) {
            const int st = strata::exec::stage_of(split_search_state, pr.first);
            (st == 0 ? mine : stages[(size_t) st - 1]->profile).push_back(pr);
        }
        profile.swap(mine);
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i]->lb = split_at[i];
            stages[i]->le = i + 1 < stages.size() ? split_at[i + 1] : g.n_layers;
        }
    }

    // ---- `--layer-split auto` with the trim asked: THE STAGES' WEIGHTS, NOW THAT THE SPLIT IS KNOWN.  Each later card
    // loads the dense weights of the layers it runs and nothing else (before this they loaded in the loop above, a
    // full copy per card: on the 4-way IQ3_S rig CUDA1 3650 expert slots, CUDA2 1241, CUDA3 533 and a 768-token prompt
    // chunk; carved 4608 / 2485 / 1772 and 6144).  The search priced these arenas from the pack index (`stage_pool`).
    if (late_weights)
        for (size_t i = 0; i < stages.size(); ++i) {
            GpuStage& st = *stages[i];
            const strata::core::OnDevice on(st.dev);
            size_t before = 0, total_b = 0;   // what this stage's load really costs, against what the search priced
            cudaMemGetInfo(&before, &total_b);
            if (!load_stage_weights(st, st.lb, st.le, true)) return 1;
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            {
                // under-pricing is what put layers on a card that could not hold them (#1238); a little over-pricing is
                // by design (a granule per matrix runs ~0.8% high).  Past 5% the pricing has drifted from the loading.
                const uint64_t took = before > fb ? (uint64_t) (before - fb) : 0;
                const uint64_t priced = strata::exec::carve_bytes(split_search_state, st.lb, st.le);
                if (priced < took || priced - took > took / 20)
                    std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: WARNING the split search priced this "
                                         "stage's weights at %llu MiB, it took %llu MiB\n", st.dev,
                                 (unsigned long long) (priced >> 20), (unsigned long long) (took >> 20));
            }
            std::fprintf(stderr, "saguaro generate: layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                                 "follows)\n", st.dev, (double) fb / 1073741824.0);
        }

    // SAGUARO_NUMA_PLACE / SAGUARO_NUMA_CARD / SAGUARO_PARK_NUMA (the map's M2, R86's placement half): the block
    // moved verbatim to saguaro_qfn/platform/numa_placement.cpp; the two state it fills stays (the arena wiring reads
    // numa_layer_nodes, the start-up line reads numa_why).  The block's `stages` is main()'s vector of
    // unique_ptr<GpuStage> - a main()-local type the state cannot name - so it reaches them the way
    // SplitSearchState does (saguaro_qfn/exec/split_search.hpp): stage_dev(i) = stages[i]->dev over stage_count.
    std::string& numa_why = state_.numa_why;
    std::vector<int>& numa_layer_nodes = state_.numa_layer_nodes;
    strata::platform::numa_placement({
        .multi_gpu = multi_gpu,
        .split_same = split_same,
        .primary_device = primary_device,
        .n_layers = g.n_layers,
        .split_at = split_at,
        .stage_dev = [&](size_t i) -> int { return stages[i]->dev; },
        .stage_count = (int) stages.size(),
        .o = o,
        .remote_dev = remote_dev,
        .numa_why = numa_why,
        .numa_layer_nodes = numa_layer_nodes,
    });
    // ---- end of the moved lines
    return 0;
}

// 1c: the sessions, the batch slots, the drafters, the head (the old :5179-:6477)
int QfnEngine::load_sessions() {
    // the earlier steps' state this span reads (the names it always used)
    strata::config::Options& o = *state_.options;
    const int& primary_device = state_.primary_device;
    std::vector<int64_t>& split_at = state_.split_at;
    bool& split_same = state_.split_same;
    bool& multi_gpu = state_.multi_gpu;
    const bool& remote_caches = state_.remote_caches;
    int (&remote_dev)[3] = state_.remote_dev;
    std::string& err = state_.err;
    const bool& native_pack = state_.native_pack;
    const bool& early_remote = state_.early_remote;
    strata::core::ModelGeometry& g = *state_.g;
    int64_t& K = state_.K;
    strata::core::ModelSpec& spec = *state_.spec;
    strata::core::WeightTable& wt = *state_.wt;
    strata::core::NativeDense& native_dense = *state_.native_dense;
    strata::core::SessionState& ss = *state_.ss;
    void*& sbuf = state_.sbuf;
    void* const& main_cs = state_.main_cs;
    strata::kernels::PleTable& ple_table = *state_.ple_table;
    std::vector<std::unique_ptr<GpuStage>>& stages = state_.stages;
    GpuStage* const& last_st = state_.last_st;
    const bool& mtp_first = state_.mtp_first;
    std::vector<std::pair<int32_t, int32_t>>& profile = state_.profile;

    // ---- moved: the old :5179-:6477
    // ---- CUDA0's session, and the stages' sessions: sized to each device's own layer range (the carve).  A
    // stage that runs [lb, le) carves only those layers' GDN rows and QSA pools - before the carve every stage
    // held all 48 layers' state whatever layers it ran, which is the same disease the chunked-QSA-prefill PR
    // fixed in llama.cpp: allocation sized by the whole model instead of the device's own work.
    {
        const strata::core::OnDevice on0(primary_device);   // SAGUARO_PRIMARY_DEVICE (upstream: a literal 0)
        const int64_t hi0 = multi_gpu ? split_at[0] : -1;
        // the elastic K/V (--kv-grow, see kvg_ensure): one GPU, the whole K/V in VRAM (no streaming), a profiled cache
        // that can give slots up, and every expert in RAM for the CPU to compute the ones it gives up
        {
            const char* ev = std::getenv("SAGUARO_KV_GROW");
            bool remote = false;
            for (const int r : o.expert_cache_remote) remote = remote || r > 0;
            const bool asked = ev != nullptr && ev[0] != '\0' ? ev[0] != '0' : o.kv_grow;
            const bool on = asked && !multi_gpu && o.kv_resident <= 0 &&
                            !o.expert_profile.empty() && !o.resident_cpu_experts && o.expert_cache != 0 && !remote &&
                            strata::core::vmm_available() &&
                            // the batch slots carve their own K/V and --vram-elastic's cache is not one VMM range
                            o.batch == 0 && !o.vram_elastic && o.peer_device < 0;
            if (asked && !on)
                std::fprintf(stderr, "saguaro generate: --kv-grow is off (one GPU, a profile, the whole K/V in VRAM, "
                                     "every expert in RAM, no --batch, --vram-elastic or --peer-device)\n");
            const char* iv = std::getenv("SAGUARO_KV_GROW_INIT");
            strata::core::qsa_set_kv_elastic(on, iv != nullptr && std::atoll(iv) > 0 ? std::atoll(iv) : 16384);
            strata::core::ExpertCache::set_vmm(on);
        }
        strata::core::qsa_set_host_elastic_main(o.serve);   // SAGUARO_KV_HOST_ELASTIC: the solo session and the stages' too
        // P124e (round 4, manager card test): and the VRAM half of the same rule (SAGUARO_KV_VRAM_ELASTIC, on unless
        // =0): the states' context-scaled device arrays hold a start step, not --max-context.  Checked per state
        // (streaming + host elastic + VMM card); off on the CLI and on a card that cannot do it - byte-identical.
        strata::core::qsa_set_vram_elastic(o.serve && host_vram_main_env());
        // ... and their VRAM pools and pooled keys grow too, under the elastic slots (they draw on the same budget)
        const bool vram_main = o.serve && o.batch > 0 && elastic_slots_mode() == 2 && host_vram_main_env();
        strata::core::qsa_set_vram_elastic_main(vram_main && strata::core::vmm_available(primary_device));
        // SAGUARO_KV_RESIDENT_ELASTIC (default off; docs/design/kv-vram-elastic.md): the streamed state's resident
        // K/V window grows into free VRAM and gives it back, behind the giveway band.  On requires --kv-resident
        // N > 0 (streaming - with N = 0 the whole K/V is in VRAM and --kv-grow is that machine), serve mode (the
        // solo session and the --batch slot sessions; the CLI single-shot path carves as today, the
        // qsa_set_vram_elastic scoping rule above), and a card that does VMM.  It falls back to today's window
        // with one line saying why (the vmm_reason pattern).  Set before the carves below so session_bytes prices
        // the over-carve; per state, qsa_state_init re-checks VMM on the state's own card.
        {
            const char* ev = std::getenv("SAGUARO_KV_RESIDENT_ELASTIC");
            const bool asked = ev != nullptr && ev[0] != '\0' && ev[0] != '0';
            const char* why = nullptr;
            if (asked) {
                why = o.kv_resident <= 0
                          ? "--kv-resident keeps every cell in VRAM (the window has nothing to grow; --kv-grow is that machine)"
                      : !o.serve
                          ? "not serve mode (the CLI single-shot path carves the window as today)"
                      : !strata::core::vmm_available()
                          ? strata::core::vmm_reason()
                          : nullptr;
            }
            const bool on = asked && why == nullptr;
            strata::core::qsa_set_kv_resident_elastic(on);
            if (asked)
                std::fprintf(stderr, "saguaro generate: SAGUARO_KV_RESIDENT_ELASTIC: %s\n",
                             on ? "ENGAGED - the resident K/V window grows into free VRAM and gives it back"
                                : why);
        }
        // P124e (round 5, manager card): every load-time device allocation of the conversation holders is accounted
        // by name (the load's table before the expert cache sizes itself prints them with the delta the card charged).
        const uint64_t solo_carve = strata::core::session_bytes(g, o.max_context, K, 0, hi0);
        cudaError_t solo_alloc;
        {
            const strata::core::DeviceNote dn("the solo session's device state (one carve: ring, state, tables)", solo_carve);
            // MU-7 (saguaro_qfn/core/host_residency.hpp): the decode window holds its own K/V and state (window.cpp), so
            // under "weights mapped, own residency" - and for today's Metal build, which already owns its residency -
            // the carve is untouched address space, not a device buffer (Qwen4-35B-A3B at 256K: 5.45 GiB of the
            // working set given to nothing); CUDA/HIP take the routed cudaMalloc, byte for byte as before.
            solo_alloc = strata::core::carve_session_state(spec, solo_carve, &sbuf);
        }
        if (solo_alloc != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: session state allocation failed\n");
            return 1;
        }
        if (strata::core::session_init(g, o.max_context, K, sbuf, ss, 0, hi0) == 0) {
            std::fprintf(stderr, "saguaro generate: session_init failed\n");
            return 1;
        }
        if (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {
            // P124e: with an elastic host copy this counts only the backed start (~32768 cells), whatever
            // --max-context says - the copy grows with the conversation, not with the setting.
            const uint64_t pin = strata::core::qsa_kv_host_bytes(), res = strata::core::qsa_kv_host_reserved_bytes();
            char grow_note[160] = "";
            if (pin < res)
                std::snprintf(grow_note, sizeof grow_note,
                              "; it grows with the conversation (%.2f GiB if one filled --max-context)",
                              (double) res / 1073741824.0);
            std::fprintf(stderr, "saguaro generate: KV streaming: %lld of %lld cells per QSA layer in VRAM, the K/V in "
                                 "%.2f GiB of pinned RAM%s\n",
                         (long long) (ss.qsa_states[ss.qsa_primary()].n_slots * 4),
                         (long long) o.max_context, (double) pin / 1073741824.0, grow_note);
        }
        if (g.n_qsa_layers() > 0) {
            const strata::core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
            if (q0.idx_fp16) {
                uint64_t rows = 0;
                for (int64_t j = 0; j < ss.qsa_alloc; ++j) rows += (uint64_t) ss.qsa_states[ss.qsa_ord0 + j].idx_pooled_rows;
                const double mib = (double) (rows * (uint64_t) g.idx_key_dim * 2) / 1048576.0;
                std::fprintf(stderr, "saguaro generate: SAGUARO_IDX_FP16=1: the QSA indexer keys are stored as FP16: %.1f MiB "
                                     "for %lld layers instead of %.1f MiB (%.1f MiB saved)\n",
                             mib, (long long) ss.qsa_alloc, 2.0 * mib, mib);
            }
            if (q0.cos_tab == nullptr)
                std::fprintf(stderr, "saguaro generate: SAGUARO_ROPE_TABLE_LAZY=1: the RoPE cos/sin table is not allocated "
                                     "(%.1f MiB saved): the native rope and QSA indexer kernels compute their angles\n",
                             (double) ((uint64_t) q0.max_cells * (uint64_t) (g.n_rot / 2) * 4 * 2) / 1048576.0);
        }
        // the PLE block above built everything but the history, which session_init has just carved
        ss.ple.hist = ss.ple_hist;
        // (#167) generate mode starts from an empty sequence, and nothing else zeroes this state before the prompt
        // path or the verifier reads it (--serve zeroes it per request when nothing is reused)
        strata::core::session_zero(ss, g, nullptr, main_cs);
        if (strata::core::device_sync() != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: zeroing the session state failed\n");
            return 1;
        }
        if (!o.ple_gguf.empty()) {
            if (!ss.ple.ready()) {
                std::fprintf(stderr, "saguaro generate: the PLE run is not ready after construction\n");
                return 1;
            }
            std::fprintf(stderr, "saguaro generate: PLE on, table %llu rows of %s\n",
                         (unsigned long long) ple_table.rows(), o.ple_gguf.c_str());
        }
    }
    mem_mark("the session (KV, GDN state, PLE history)");
    for (size_t i = 0; i < stages.size(); ++i) {
        GpuStage& st = *stages[i];
        const strata::core::OnDevice on(st.dev);
        strata::core::qsa_set_vram_elastic_main(o.serve && o.batch > 0 && elastic_slots_mode() == 2 && host_vram_main_env() &&
                                                strata::core::vmm_available(st.dev));
        void* sbuf_s = nullptr;
        const uint64_t stage_carve = strata::core::session_bytes(g, o.max_context, K, st.lb, st.le);
        cudaError_t stage_alloc;
        {   // P124e (round 5, manager card): accounted by name (the tight scope: the init's pools note themselves)
            const strata::core::DeviceNote dn("a stage session's device state (one carve)", stage_carve);
            stage_alloc = strata::mem_route::routed_cudaMalloc(&sbuf_s, stage_carve);
        }
        if (stage_alloc != cudaSuccess ||
            strata::core::session_init(g, o.max_context, K, sbuf_s, st.ss, st.lb, st.le) == 0) {
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: the session state failed\n", st.dev);
            return 1;
        }
        const bool last = i + 1 == stages.size();
        const strata::core::WeightRef* wo_s = st.wt.find("output.weight");
        if (wo_s == nullptr ||
            (last && !o.native_head_gguf.empty() && !st.head.load(o.native_head_shards, g.n_embd, wo_s->ne1, err))) {
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d head: %s%s\n", st.dev,
                         wo_s == nullptr ? "output.weight is missing" : err.c_str(),
                         wo_s == nullptr ? "" : vram_free_note().c_str());
            return 1;
        }
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        std::fprintf(stderr, "saguaro generate: layer split: CUDA%d holds its weights, session [%lld, %lld)%s; "
                             "%.2f GiB free\n", st.dev, (long long) st.lb, (long long) st.le,
                     last ? " and the head" : "", (double) fb / 1073741824.0);
    }

    strata::core::qsa_set_host_elastic_main(false);   // (the slots' own rule decides theirs)
    strata::core::qsa_set_vram_elastic_main(false);
    const uint64_t& kv_host_solo = state_.kv_host_solo = strata::core::qsa_kv_host_bytes();   // the solo session's host K/V, every stage
    // paul-oom-140b6 round 2: one conversation's whole-context host K/V (the solo session's reservation - the slots
    // are carved alike): the size of a turn's host image of the live conversation, which the host guarantee counts
    const uint64_t& kv_host_one_conv = state_.kv_host_one_conv = strata::core::qsa_kv_host_reserved_bytes();
    // --batch: every stage carves o.batch more sessions like its own (same layer range and context), one per
    // slot of the batch windows.  Before the expert cache is sized, so `--expert-cache auto` leaves them room.
    // Recommend, never force: a count the engine cannot run is said and adjusted (or batching left off) - the
    // engine still starts and serves one request at a time.
    // --batch-mtp / SAGUARO_BATCH_MTP=1 (opt-in): a slot also verifies one MTP proposal per window.  Recommend, never
    // force: when it cannot run it is said and left off (plain batching still starts); default off = exactly 0.1.39.
    // With a layer split the slots' drafters live on the LAST stage's GPU (where the solo drafter, the head and the final
    // residual rows are); the windows are the ones --batch runs, two rows per slot, through every stage.
    // --batch-groups: given as a number or auto, or (0.1.41) auto by default for a layer split with --batch >= 2.  The
    // pipelined slot groups run neither --batch-mtp's drafts nor the batch adaptive tier (--adapt-async 1), so when one of
    // them is asked for and the groups were not given, the default is one group (batch_groups.hpp).  Evaluated again
    // once the slots that fit are known, and BEFORE the --batch-mtp gate below, which must see the resolved number.
    const bool piped_mtp_env = [] {
        const char* v = std::getenv("SAGUARO_PIPED_MTP");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const int piped_mtp_max = [] {
        const char* v = std::getenv("SAGUARO_PIPED_MTP_MAX");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : 2;
    }();
    const char* batch_mtp_env = std::getenv("SAGUARO_BATCH_MTP");
    bool& batch_mtp = state_.batch_mtp = o.batch_mtp || (batch_mtp_env != nullptr && batch_mtp_env[0] != '\0' && batch_mtp_env[0] != '0');
    // SAGUARO_PIPED_MTP=1: the pipelined slot groups run --batch-mtp's drafts (it implies --batch-mtp on a layer split)
    if (piped_mtp_env && !stages.empty()) batch_mtp = true;
    // PLAN-solo-loop-removal step 3: one slot drafts too - a single-place install's slot answers with the drafts
    // the solo loop's MTP gave it, so the move to --batch 1 does not trade drafting away.  (--serve: the slots are
    // a serve path; a one-shot run with neither asks for nothing and hears nothing.)
    if (o.batch >= 1 && o.serve) batch_mtp = true;   // the slots draft wherever the gate below lets them
    // P4 item 1's third unit (PLAN-p4-unit-3; the map's M10, sched/'s first slice): the batch-group resolution
    // (batch_groups_for, slots_in_windows - R31's pure half) moved to saguaro_qfn/sched/.  The struct is the explicit
    // state the moved lambdas' [&] captures became: Options and the stages were this file's types when the struct
    // landed (Options is strata::config's since the map's M1), so it carries
    // the fields by reference - the same locals, the same order, the same live reads the capture had.
    strata::sched::GroupPolicy group_policy{o.batch_groups_set, o.batch_groups_auto, o.batch_groups, o.batch,
                                             o.adapt_async, (int) stages.size(), piped_mtp_env, batch_mtp};
    if (batch_mtp) {
        // (--pipeline-windows is already off with --batch slots)
        const char* why = o.batch < 1 ? "it needs --batch 1 or more" : o.mtp.empty() ? "it needs --mtp"
                        : o.spec < 2 ? "it needs --spec T (T >= 2)" : split_same
                        ? "it needs each stage of a layer split on its own GPU"
                        : !o.serve ? "it needs --serve" : nullptr;
        // the groups it would run with (the default gives way to it: one group; a number or auto given pipelines)
        if (why == nullptr && !stages.empty() && strata::sched::batch_groups_for(group_policy, true).groups > 1 && !piped_mtp_env)
            why = strata::sched::batch_groups_for(group_policy, true).mtp_dropped
                ? "a layer split with --batch pipelines the slots in groups by default and the pipelined groups run no slot "
                  "drafts (4 streams on 2 GPUs: 25-30% faster than the serial MTP windows); --batch-groups 1 or "
                  "SAGUARO_BATCH_MTP_SERIAL=1 keeps --batch-mtp with serial windows (fewer streams, or when prompts arrive "
                  "rarely, it can be the faster choice)"
                : "it does not combine with --batch-groups (pipelined slot groups) yet";
        // (a layer split with helper-GPU expert caches or --remote-expert-opt has not been run with slot drafters)
        if (why == nullptr && !stages.empty() && (remote_caches || o.remote_expert_opt))
            why = "it is not run with helper expert caches on a layer split";
        if (why != nullptr) {
            std::fprintf(stderr, "saguaro generate: WARNING: --batch-mtp is off: %s\n", why);
            batch_mtp = false;
        }
    }
    std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss = state_.bslot_ss;
    // batch-primary-device: which card stage k's slot session lives on - the one helper every slot path asks.
    // Stage 0's slots back the main session's conversation (the serve answers in slots, PLAN-solo-loop-removal),
    // and the main session is carved on the primary card - SAGUARO_PRIMARY_DEVICE, the engine's own device (the
    // OnDevice on0 at the session's carve above) - so stage 0's slots are carved there too, not on the literal 0
    // every slot path used: with a primary that is not 0 the carve, the per-card budgets, the syncs, the slot
    // copies and init_slots all move to the primary together.  A layer split requires primary 0 (checked above),
    // and every run without SAGUARO_PRIMARY_DEVICE keeps 0, so both are byte-identical to before.  The later
    // stages' slots stay on their stage's card.
    std::function<int(size_t)>& eslot_dev = state_.eslot_dev = [&](size_t k) { return k == 0 ? primary_device : stages[k - 1]->dev; };
    if (o.batch != 0) {
        const int cap = strata::kernels::kVerifyMaxT;
        // the Mac build runs its slots on the decode window's (metal/src/engine/window.cpp), at most kMetalMaxSlots
#if defined(SAGUARO_GPU_METAL)
        const bool on_mac = true;
#else
        const bool on_mac = false;
#endif
        const char* off = strata::program::batch_gate::off_reason(on_mac, o.serve, o.batch, split_same);
        if (off != nullptr && on_mac && o.serve && !split_same &&
            o.batch > strata::program::batch_gate::kMetalMaxSlots) {
            // REVIEW-RESULT cycle 2 finding 3: the Mac build's decode window runs kMetalMaxSlots slots beside the
            // main conversation, so a --batch above that clamps to the cap the way slots_in_windows clamps above
            // kVerifyMaxT - it is not turned off.  Turning it off met the new --serve-needs-batch exit with the
            // engine refusing to start, where rc5's solo loop kept answering one at a time; the server's contract
            // is "the engine warns and adjusts (recommend, never force)".  (split_same keeps the refusal: the
            // review calls exit 2 defensible there, and a negative --batch likewise.)
            std::fprintf(stderr, "saguaro generate: WARNING: --batch %d: the Mac build runs at most %d conversations "
                                 "at once, so %d slots\n", o.batch, (int) strata::program::batch_gate::kMetalMaxSlots,
                         (int) strata::program::batch_gate::kMetalMaxSlots);
            o.batch = strata::program::batch_gate::kMetalMaxSlots;
        } else if (off != nullptr) {
            std::fprintf(stderr, "saguaro generate: WARNING: --batch %d is off: %s\n", o.batch, off);
            o.batch = 0;
        } else if (o.batch > cap && !batch_mtp) {
            const int n = strata::sched::slots_in_windows(group_policy, o.batch);
            if (n < o.batch) {
                std::fprintf(stderr, "saguaro generate: WARNING: --batch %d: a batch window holds at most %d rows, so %d "
                                     "slots\n", o.batch, cap, n);
                o.batch = n;
            }
        }
    }
    // PLAN-solo-loop-removal step 4: the solo decode loop is gone - --serve answers in batch slots.  A serve run
    // without slots (no --batch, or a --batch the gate turned off) has no way to answer a request: say so here
    // rather than answer nothing.  (The server passes --batch 1 by default; a one-shot generate needs no slots.)
    if (o.serve && o.batch == 0) {
        std::fprintf(stderr, "saguaro generate: --serve needs --batch 1 or more: the main context's solo decode loop "
                             "is gone; every request decodes in a batch slot (the server passes --batch 1 by default)\n");
        return 2;
    }
    // --batch-groups auto: the pipeline needs one group per GPU stage to keep every card busy (4 x R9700, 8 clients:
    // 90 tok/s in one group, 136 in 2, 166 in 4).  The most groups, at most one per stage, that divide the slots.
    // The default (0.1.41: a layer split with --batch pipelines one group per stage; --batch-groups 1 opts out) gives
    // way to --batch-mtp and --adapt-async 1, which need the serial windows: one group, said once.
    int groups_said = 0;
    // P4 item 1's fourth unit (PLAN-p4-unit-4; the map's M10, R31's auto-resolution): resolve_groups_auto moved to
    // saguaro_qfn/sched/.  The struct is the explicit state the lambda's [&] captures became, built here - after the
    // groups_said declaration (GroupPolicy is built earlier, before the latch exists, so the auto's state is its
    // own struct); the references bind the same locals the capture had, seeing every later mutation.
    const strata::sched::GroupsAutoState groups_auto{group_policy, batch_mtp, o.batch_groups, o.batch, groups_said};
    if (o.batch > 0) strata::sched::resolve_groups_auto(groups_auto);
    if (o.batch > 0 && o.batch_groups > 1 && (stages.empty() || o.batch % o.batch_groups != 0)) {
        std::fprintf(stderr, "saguaro generate: WARNING: --batch-groups %d needs a layer split and to divide --batch %d; "
                             "one group\n", o.batch_groups, o.batch);
        o.batch_groups = 1;
    }
    // SAGUARO_KV_HOST_ELASTIC (P124e manager card test, 11-26): the slots' host K/V is now the slots' OWN rule,
    // separate from the VRAM one made below - under --serve every batch slot and its drafter pins the small start
    // at load and grows with its conversation, whatever --max-context says and whatever the VRAM ring does.
    // Without --serve the slots keep today's pinned-whole copies (the CLI path is byte-identical).
    strata::core::qsa_set_host_elastic_slots(o.serve && o.batch > 0);
    uint64_t slot_bytes0 = 0, slot_budget0 = 0;   // CUDA0's: each slot session's carve, and the elastic slots' budget
    // batch-slots-regrow (PLAN-batch-slots-regrow): what --batch asked for, and whether the load's
    // shortfall was the memory's (the carves' refusing and the slot budget's running out - OWED, placed
    // late by the book down where the serve loop's state exists) or the window's (slots_in_windows'
    // clamp - the window's rows-per-group limit, NOT the memory's, and NOT owed).  Both are read once
    // there; the book is fed there, not here (the debt outlives this block, the book does not).
    int& batch_wanted0 = state_.batch_wanted0 = 0;
    bool& window_clamped = state_.window_clamped = false;
    if (o.batch > 0) {
        batch_wanted0 = o.batch;
        bslot_ss.resize(1 + stages.size());
        // SAGUARO_BATCH_SLOT_RECLAIM (read once; off by default until the manager card A/B - Strata PR 8765): the
        // slot sessions that are NOT kept - the ones a later stage could not carve, the ones a batch window holds
        // fewer of, the ones a --batch that never got two slots - hand their carve back now, so the expert cache,
        // which opens after this, holds it instead (Strata: a 12 GB card at 256K got the 3 GiB back, 2251 experts
        // in VRAM instead of 502, 65 -> 122 tok/s).  The SessionState does not own its carve (session_init carves
        // a caller's base), so dropping a session without its carve strands the VRAM.  Off, every drop keeps
        // today's behaviour byte for byte.  (Strata's rope-table rebuild after the free has no shape here: a slot
        // session borrows the stage session's RoPE table - session_init's share_rope, owns_rope stays false.)
        const bool batch_slot_reclaim = [] {
            const char* v = std::getenv("SAGUARO_BATCH_SLOT_RECLAIM");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        std::vector<std::vector<void*>> slot_buf(bslot_ss.size());   // each session's VRAM, which the session does not own
        std::vector<uint64_t> slot_buf_bytes(bslot_ss.size(), 0);   // every slot of a stage carves the same bytes
        uint64_t reclaim_bytes = 0;
        size_t reclaim_n = 0;
        auto slot_drop = [&](size_t k, size_t keep) {   // stage k keeps its first `keep` sessions; the rest's carves go
            if (!batch_slot_reclaim) return;
            const strata::core::OnDevice on_k(eslot_dev(k));
            for (size_t b = keep; b < slot_buf[k].size(); ++b) {
                reclaim_bytes += slot_buf_bytes[k];
                ++reclaim_n;
#if defined(SAGUARO_GPU_METAL)
                if (slot_buf[k][b] != nullptr) munmap(slot_buf[k][b], slot_buf_bytes[k]);
#else
                (void) cudaFree(slot_buf[k][b]);
#endif
            }
            slot_buf[k].resize(keep);
        };
        // PLAN-p40-slot-budget-order step 1: SAGUARO_ELASTIC_IDLE's shrink of the slot budget made at load is only
        // sound when the give path (SAGUARO_ELASTIC_SLOTS_GIVE) will run to fill it back as the slots grow.  Without
        // give-back the cache holds the rest forever, and the top-up below (the "SAGUARO_ELASTIC_IDLE needs
        // SAGUARO_ELASTIC_SLOTS_GIVE" WARNING) makes the budget up out of the VRAM the verify windows need - Paul's
        // P40: budget 124 MiB at load, the top-up ate the last free VRAM, the first request's window graph
        // instantiate OOM'd at 2 MiB free.  Decide now, from what the load knows, with the give decision's own
        // conditions (slot_budget_order.hpp): without give-back the budget stays whole and the expert cache is sized
        // around it.  A no-op where the give runs (the shrink stands exactly as it was).
        strata::program::slot_budget_order::GiveOrder give_order;
        std::string give_order_why;
        bool give_order_ok = false;
        {
            // the cache's shape at its open below: --vram-elastic's segments (the same downgrade the cache's open
            // applies: serve, one GPU, no helper caches, a segment of at least 64 MiB, NVIDIA), and the VMM of every
            // card a cache opens on (the primary's - xcache opens on the engine's own thread - and the stages')
            bool segmented = o.vram_elastic && o.serve && !multi_gpu && !remote_caches && o.vram_segment_mib >= 64;
#if defined(SAGUARO_USE_HIP)
            segmented = false;   // a segmented expert cache is NVIDIA-only for now (expert_cache.cpp)
#endif
            bool vmm_every = strata::core::vmm_available(primary_device);
            for (const auto& st : stages) vmm_every = vmm_every && strata::core::vmm_available(st->dev);
            give_order.give_env = elastic_give_env();
            give_order.adapt_async = o.adapt_async != 0;
            give_order.prefill_head_alias = o.prefill_head_alias;
            give_order.cache_segmented = segmented;
            give_order.vmm_every_card = vmm_every;
            give_order.no_pool = o.no_pool;
            give_order.no_capture = o.no_capture;
            give_order.no_token_graph = o.no_token_graph;
            give_order.dump_layers = !o.dump_layers.empty();
            give_order.dump_halves = !o.dump_halves.empty();
            give_order.profile_empty = profile.empty();
            give_order.cache_empty = o.expert_cache == 0;
            // p40-g4-diag: the give path lends the encoder the segments' room (VLEND) and backs the slots' K/V too
            if (strata::program::slot_budget_order::segments_yield(give_order, elastic_slots_mode() == 2)) {
                std::fprintf(stderr, "saguaro generate: --vram-elastic yields to SAGUARO_ELASTIC_SLOTS_GIVE: the expert "
                                     "cache opens in VMM and the give path lends the picture encoder its room "
                                     "(VLEND); the VRAM command is not answered\n");
                o.vram_elastic = false;
                give_order.cache_segmented = false;
            }
            if (elastic_idle_env())
                give_order_ok = strata::program::slot_budget_order::give_runs(give_order, give_order_why);
        }
        int fit = o.batch;   // the slots every stage could carve
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            const int dev = eslot_dev(k);   // batch-primary-device: stage 0's slots carve on the primary's card
            const int64_t lo = k == 0 ? 0 : stages[k - 1]->lb;
            const int64_t hi = k == 0 ? (multi_gpu ? split_at[0] : -1) : stages[k - 1]->le;
            const strata::core::OnDevice on_k(dev);
            // SAGUARO_ELASTIC_SLOTS: 1 = only the sequence state, the stage session's RoPE table; 2 = and elastic arrays
            const strata::core::SessionState& stage_ss = k == 0 ? ss : stages[k - 1]->ss;
            const strata::core::QsaState* rope =
                g.n_qsa_layers() > 0 ? &stage_ss.qsa_states[stage_ss.qsa_primary()] : nullptr;
            const int slot_kind = elastic_slots_mode() == 0 ? 0
                                : elastic_slots_mode() == 2 && strata::core::vmm_available(dev) ? 2 : 1;
            const uint64_t bytes = strata::core::session_bytes(g, o.max_context, K, lo, hi, slot_kind);
            slot_buf_bytes[k] = bytes;
            for (int b = 0; b < fit; ++b) {
                auto u = std::make_unique<strata::core::SessionState>();
                void* buf = nullptr;
                cudaError_t slot_alloc;
                {   // P124e (round 5, manager card): accounted by name, merged across the slots
                    const strata::core::DeviceNote dn("each --batch slot's session state (one carve, merged over the slots)", bytes);
                    // MU-7 (saguaro_qfn/core/host_residency.hpp): the decode window holds each slot's K/V and state, so
                    // under "weights mapped, own residency" - and for today's Metal build - the carve is untouched
                    // address space; CUDA/HIP take the routed cudaMalloc, byte for byte as before.
                    slot_alloc = strata::core::carve_session_state(spec, bytes, &buf);
                }
                if (slot_alloc != cudaSuccess ||
                    strata::core::session_init(g, o.max_context, K, buf, *u, lo, hi, slot_kind, rope) == 0) {
                    (void) cudaGetLastError();
#if defined(SAGUARO_GPU_METAL)
                    if (buf != nullptr) munmap(buf, bytes);
#else
                    if (buf != nullptr) {
                        // MU-7: the declaration's carve is untouched address space, given back as such
                        if (spec.weights_mapped_own_residency) strata::core::release_untouched_carve(buf, bytes);
                        else (void) cudaFree(buf);
                    }
#endif
                    size_t fb = 0, tb = 0;
                    cudaMemGetInfo(&fb, &tb);
                    std::fprintf(stderr, "saguaro generate: WARNING: --batch %d: slot %d's session does not fit on %s "
                                         "(%.2f GiB each, %.2f GiB free); %d slot%s\n", o.batch, b,
                                 backend_device_name(dev).c_str(),
                                 (double) bytes / 1073741824.0, (double) fb / 1073741824.0, b, b == 1 ? "" : "s");
                    fit = b;
                    break;
                }
                if (slot_kind == 0) strata::core::session_zero(*u, g, nullptr, nullptr);
                bslot_ss[k].push_back(std::move(u));
                slot_buf[k].push_back(buf);
            }
            uint64_t budget = 0, reserved = 0;
            const bool elastic = !bslot_ss[k].empty() && bslot_ss[k][0]->slot_cells >= 0;
            if (elastic) {
                // the budget the slots grow into, made now: the expert cache is sized around it
                for (auto& u : bslot_ss[k]) reserved += strata::core::session_slot_reserved(*u);
                const uint64_t full =
                    std::min<uint64_t>((uint64_t) 1024 << 20, reserved);
                uint64_t want = full;
                if (elastic_idle_env()) {   // SAGUARO_ELASTIC_IDLE: the first cells and a spare; the expert cache holds the rest
                    // PLAN-p40-slot-budget-order step 1: only when the give path will run (decided above, from the
                    // load's own knowledge) - without give-back the budget stays whole and the cache is sized around it
                    if (give_order_ok) {
                        uint64_t first = 0;
                        for (auto& u : bslot_ss[k])
                            first += (uint64_t) strata::core::session_slot_need(*u, 1) * strata::core::vmm_granularity(dev);
                        want = std::min<uint64_t>(full, first + ((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_IDLE_SPARE_MIB", 64) << 20));
                        std::fprintf(stderr, "saguaro generate: SAGUARO_ELASTIC_IDLE: CUDA%d's slot budget is %.0f MiB at load "
                                             "instead of %.0f MiB; the expert cache holds the rest until the slots need it\n",
                                     dev, (double) want / 1048576.0, (double) full / 1048576.0);
                    } else {
                        std::fprintf(stderr, "saguaro generate: SAGUARO_ELASTIC_IDLE is not taken at load on CUDA%d: %s; "
                                             "the slot budget stays at %.0f MiB and the expert cache is sized around it "
                                             "(without a give path to fill it back, making the budget up later would eat "
                                             "the VRAM the verify windows need)\n",
                                     dev, give_order_why.c_str(), (double) full / 1048576.0);
                    }
                }
                budget = strata::core::qsa_slot_budget_add(dev, want);
                for (size_t b = 0; b < bslot_ss[k].size(); ++b)
                    if (!strata::core::session_slot_fit(*bslot_ss[k][b], 1, false)) {
                        std::fprintf(stderr, "saguaro generate: WARNING: --batch %d: elastic slot %zu has no budget left "
                                             "on CUDA%d; %zu slot%s\n", o.batch, b, dev, b, b == 1 ? "" : "s");
                        fit = std::min(fit, (int) b);
                        bslot_ss[k].resize(b);
                        slot_drop(k, b);
                        break;
                    }
            }
            if (slot_kind != 0)
                for (auto& u : bslot_ss[k]) strata::core::session_zero(*u, g, nullptr, nullptr);
            strata::core::device_sync();
            if (k == 0) { slot_bytes0 = bytes; slot_budget0 = budget; }
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "saguaro generate: --batch: %d slot sessions on %s (%.2f GiB each); %.2f GiB free\n",
                         (int) bslot_ss[k].size(), backend_device_name(dev).c_str(),
                         (double) bytes / 1073741824.0, (double) fb / 1073741824.0);
            if (elastic) {
                uint64_t backed = 0, bt = 0, bf = 0;
                for (auto& u : bslot_ss[k]) backed += strata::core::session_slot_backed(*u);
                strata::core::qsa_slot_budget(dev, bt, bf);
                const double n = (double) std::max<size_t>(bslot_ss[k].size(), 1);
                std::fprintf(stderr, "saguaro generate: elastic slots on CUDA%d: per slot %.1f MiB carved + %.1f MiB "
                                     "reserved, %.1f MiB backed; budget %.0f MiB, %.0f MiB of it free\n", dev,
                             (double) bytes / 1048576.0, (double) reserved / n / 1048576.0,
                             (double) backed / n / 1048576.0, (double) bt / 1048576.0, (double) bf / 1048576.0);
            } else if (slot_kind != 0) {
                std::fprintf(stderr, "saguaro generate: lean slots on %s (sequence state only, the stage's RoPE "
                                     "table%s)\n", backend_device_name(dev).c_str(),
                             elastic_slots_mode() == 2 ? "; no VMM on this device" : "");
            }
        }
        for (auto& v : bslot_ss) if ((int) v.size() > fit) v.resize((size_t) fit);   // the same count on every stage
        for (size_t k = 0; k < bslot_ss.size(); ++k) if ((int) slot_buf[k].size() > fit) slot_drop(k, (size_t) fit);
        // PLAN-solo-loop-removal step 3: --batch 1 is a mode of its own - one slot answers every request in turn -
        // so the carve is off only when not ONE session fits (the old `fit < 2` kept the pre-step-3 assumption that
        // batch needs two slots and turned the server's default --batch 1 off; the --serve check above runs BEFORE
        // this carve, so the engine then started with zero slots and answered nothing - REVIEW-RESULT cycle 2
        // finding 1).  The serve re-check below closes the ordering hole for the not-one-fits case as well.
        if (fit < 1) {
            std::fprintf(stderr, "saguaro generate: WARNING: --batch is off: not one slot session fits (a smaller "
                                 "--max-context or KV streaming, --kv-resident, makes them smaller)\n");
            for (size_t k = 0; k < bslot_ss.size(); ++k) slot_drop(k, 0);
            bslot_ss.clear();
            o.batch = 0;
            // REVIEW-RESULT cycle 3 finding 1: the --serve check above ran before this carve, so a serve run whose
            // card cannot hold one slot session reached READY with zero slots and answered nothing (a regression
            // against rc5, which answered that config through its solo loop).  Refuse to start instead, with the
            // same message the check above gives.
            if (o.serve) {
                std::fprintf(stderr, "saguaro generate: --serve needs --batch 1 or more: the main context's solo decode loop "
                                     "is gone; every request decodes in a batch slot (the server passes --batch 1 by default)\n");
                return 2;
            }
        } else {
            const int n = strata::sched::slots_in_windows(group_policy, fit);   // (the slots that fit are held to kVerifyMaxT rows per group too)
            if (n < fit) {
                std::fprintf(stderr, "saguaro generate: WARNING: --batch: %d slot sessions fit, and a batch window holds "
                                     "at most %d rows, so %d slots\n", fit, (int) strata::kernels::kVerifyMaxT, n);
                for (auto& v : bslot_ss) v.resize((size_t) n);
                for (size_t k = 0; k < bslot_ss.size(); ++k) if ((int) slot_buf[k].size() > n) slot_drop(k, (size_t) n);
                fit = n;
                window_clamped = true;   // (batch-slots-regrow: the clamp is the window's limit, not the memory's -
                                         //  the clamped slots are not owed, and the book is fed nothing below)
            }
            o.batch = fit;
            strata::sched::resolve_groups_auto(groups_auto);   // (the slots that fit may not be the ones asked for)
            // the caches open after this: in VMM, so each can hand whole chunks to its card's slot budget
            if (elastic_give_env() && elastic_slots_mode() == 2) strata::core::ExpertCache::set_vmm(true);
            if (o.batch_groups > 1 && o.batch % o.batch_groups != 0) o.batch_groups = 1;
            // the sessions' memory is the expert cache's: say what it costs (docs/BATCHING.md has the measured trade)
            std::fprintf(stderr, "saguaro generate: --batch %d: the slot sessions take %.2f GiB of %s on %s that the "
                                 "expert cache would otherwise hold\n", o.batch,
                         (double) (slot_bytes0 * o.batch + slot_budget0) / 1073741824.0,
                         backend_mem_word(), backend_device_name(0).c_str());
        }
        if (reclaim_n > 0)   // (SAGUARO_BATCH_SLOT_RECLAIM: the switch is on and sessions were dropped)
            std::fprintf(stderr, "saguaro generate: SAGUARO_BATCH_SLOT_RECLAIM: %zu slot session%s not kept, %.2f GiB "
                                 "of %s free for the expert cache\n", reclaim_n, reclaim_n == 1 ? "" : "s",
                         (double) reclaim_bytes / 1073741824.0, backend_mem_word());
    }

    // the slots in groups that follow each other through the cards of a layer split; otherwise all of them are one group
    const bool& grouped = state_.grouped = o.batch > 0 && o.batch_groups > 1 && !stages.empty();
    const int& n_groups = state_.n_groups = grouped ? o.batch_groups : 1;
    // the MTP's window of a conversation alone: its token and --mtp-max-t - 1 drafts
    const int solo_s_mtp = std::min(o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec,
                                    strata::kernels::kVerifyMaxT);
    // drafts of each slot that decodes beside others (SAGUARO_PIPED_MTP_DRAFTS; default: --spec - 1 in groups, 1 in one)
    const int pm_drafts = !batch_mtp ? 0 : [&] {
        const char* v = std::getenv("SAGUARO_PIPED_MTP_DRAFTS");
        const int d = v != nullptr && v[0] != '\0' ? std::atoi(v) : grouped ? o.spec - 1 : 1;
        return std::max(1, std::min(d, std::max(o.spec - 1, 1)));
    }();
    // SAGUARO_FAST_LANE (needs --batch-mtp; on by default with one group): a read of at most SAGUARO_FAST_LANE_MAX (96)
    // tokens goes through its group's windows, its prompt tokens as rows that are all kept (fast_lane.hpp); a group's
    // hand-off rows are then a whole window's
    const int64_t& fast_lane_max = state_.fast_lane_max = [&]() -> int64_t {
        const char* v = std::getenv("SAGUARO_FAST_LANE");
        if (v != nullptr ? std::atoi(v) == 0 : grouped) return 0;
        if (!batch_mtp) {
            if (v != nullptr) std::fprintf(stderr, "saguaro generate: SAGUARO_FAST_LANE needs --batch-mtp: off\n");
            return 0;
        }
        const char* m = std::getenv("SAGUARO_FAST_LANE_MAX");
        return m != nullptr ? (int64_t) std::max(0, std::atoi(m)) : (int64_t) 96;
    }();
    // the rows of a group's window
    const int& pm_group_rows = state_.pm_group_rows = !grouped || fast_lane_max > 0 ? (int) strata::kernels::kVerifyMaxT
                              : std::max(strata::program::batch_groups::piped_mtp_group_rows(
                                             o.batch / n_groups, pm_drafts, strata::kernels::kVerifyMaxT),
                                         batch_mtp ? std::min(o.spec, (int) strata::kernels::kVerifyMaxT) : 1);
    // settings.spec_pipe (1.3.11's window ahead, was SAGUARO_SPEC_PIPE): a conversation alone on a layer
    // split over two cards.  While its window runs on the second card the first one runs the next, made of
    // guesses that suppose every row of it right; a wrong guess is taken back.  (settings-1311-env-to-toml:
    // the reads are the config's "settings" block now - o.settings.switches, published into the kernel
    // readers' store at load; the schema's ranges are the clamps' bounds and the engine still clamps.)
    const auto& sw = o.settings.switches;
    const bool spec_pipe_on = sw.spec_pipe;
    const bool& spec_pipe = state_.spec_pipe = spec_pipe_on && grouped && batch_mtp && n_groups == 2 && stages.size() == 1;
    const int& spec_rows = state_.spec_rows = std::clamp((int) sw.spec_pipe_rows, 2, (int) strata::kernels::kVerifyMaxT);
    const int& spec_chain = state_.spec_chain = std::clamp((int) sw.spec_pipe_chain, 1, (int) strata::kernels::kVerifyMaxT - 1);
    const float& spec_gate = state_.spec_gate = (float) sw.spec_pipe_gate;
    const int& spec_copy_rows = state_.spec_copy_rows = std::clamp((int) sw.spec_pipe_copy_rows, 2, (int) strata::kernels::kVerifyMaxT);
    const int& spec_copy = state_.spec_copy = (int) sw.spec_pipe_copy;   // the shortest match whose text is guessed from (0: never)
    // spec_pipe_adapt (0: off): below a draft acceptance of x (its running mean), the window ahead takes
    // spec_pipe_rows_lo rows at spec_pipe_gate_lo - short and often where the drafts are often wrong
    const float& spec_adapt = state_.spec_adapt = (float) sw.spec_pipe_adapt;
    const int& spec_rows_lo = state_.spec_rows_lo = std::clamp((int) sw.spec_pipe_rows_lo, 2, (int) strata::kernels::kVerifyMaxT);
    const float& spec_gate_lo = state_.spec_gate_lo = (float) sw.spec_pipe_gate_lo;
    // The startup line (the card test's proof it ran, the route window's shape): ACTIVE when the window ahead runs,
    // else spec_pipe = true says which gate refuses it - one reason each, in the order the gates run above.
    if (spec_pipe_on) {
        if (spec_pipe)
            std::fprintf(stderr, "saguaro generate: spec_pipe: ACTIVE - a conversation alone on the two-card "
                                 "layer split: the next window starts on the first card from the MTP drafts (or copied "
                                 "text) while the second card finishes the current one; a wrong guess is rolled back "
                                 "(the verdict gates every row, so the tokens are the same)\n");
        else
            std::fprintf(stderr, "saguaro generate: spec_pipe is on but not taken - %s\n",
                         !grouped ? "the batch is not grouped over cards (it needs --batch 2 or more in more than "
                                     "one group: the layer split)"
                         : !batch_mtp ? "--batch-mtp is off (the window ahead is made of MTP drafts)"
                         : n_groups != 2 ? "the split has more than two groups (the patch handles two cards today)"
                         : stages.size() != 1 ? "the split runs over several stage pairs (it needs exactly one)"
                                              : "an unknown gate");
    }
    // what a decode window may carry (window_plan.hpp)
    strata::program::window_plan::Limits& plan_limits = state_.plan_limits.emplace();
    plan_limits.rows = pm_group_rows;
    plan_limits.max_context = o.max_context;
    if (batch_mtp) {
        plan_limits.mtp_alone = solo_s_mtp - 1;
        plan_limits.mtp_shared = pm_drafts;
        plan_limits.mtp_active_max = piped_mtp_max;
        plan_limits.copy_drafts = o.suffix_draft > 0 ? std::min(o.spec, (int) strata::kernels::kVerifyMaxT) - 1 : 0;
        plan_limits.copy_active_max = 1;
        // SAGUARO_SFX_SKIP=1 (default off; Basalt #2403's port): a round whose prompt lookup holds a long reliable
        // match (SuffixDrafter::replaces_launch) skips the slot's next MTP drafter launch, and the lookup carries
        // the window instead (window_plan's sfx_skip).  Verification is exact for any window size, so the greedy
        // tokens are identical on vs off - it moves speed only (the skip's own shape: Basalt measured 87-93% of
        // windows skipped on copy-heavy traffic).  Needs --suffix-draft's copy drafts to carry the window.
        plan_limits.sfx_skip = plan_limits.copy_drafts > 0 &&
                               [] { const char* v = std::getenv("SAGUARO_SFX_SKIP"); return v != nullptr && std::atoi(v) == 1; }()
                                   ? 1
                                   : 0;
        // rank-share-141 (SCHED-6's step-level share; the switch SAGUARO_RANK_SHARE, default off): between answers
        // that are being written, a higher rank gets a larger share of the speed - the decode windows' draft depth
        // follows the rank weight (window_plan's plan's stretch) and the starvation guard bounds the idle-time
        // pause.  Off, the windows' steps are today's, whatever the ranks.
        plan_limits.rank_share =
            [] { const char* v = std::getenv("SAGUARO_RANK_SHARE"); return v != nullptr && std::atoi(v) == 1; }()
                ? 1
                : 0;
    }
    if (plan_limits.rank_share)
        std::fprintf(stderr, "saguaro generate: SAGUARO_RANK_SHARE: the decode windows' draft depth follows the rank "
                             "weight (w(r) = 2^((r-5)/2)) while answers share the card; a slot never sits out past "
                             "8 steps\n");
    if (batch_mtp && o.batch > 0)
        std::fprintf(stderr, "saguaro generate: --batch-mtp: %d group%s of %d slots: up to %d drafts for a conversation alone, %d each "
                             "beside others (SAGUARO_PIPED_MTP_DRAFTS) while at most %d decode (SAGUARO_PIPED_MTP_MAX), windows of "
                             "up to %d rows\n", n_groups, n_groups == 1 ? "" : "s", o.batch / n_groups, plan_limits.mtp_alone,
                     pm_drafts, piped_mtp_max, pm_group_rows);
    if (fast_lane_max > 0)
        std::fprintf(stderr, "saguaro generate: SAGUARO_FAST_LANE: a read of at most %lld tokens goes through "
                             "its group's windows, %d rows a window (SAGUARO_FAST_LANE_MAX)\n", (long long) fast_lane_max,
                     pm_group_rows);
    // Context-aware fast-lane limit (read-stall fallback, 11-19): the prompt path pays a cost per read that grows with
    // the conversation (its K/V staging brings the whole prefix back layer by layer) while the lane reads rows between
    // the windows.  Where the prompt path's measured fixed cost at this context exceeds what the same read would take
    // on the lane (rows x the lane's measured ms per row), the lane is the faster way even past SAGUARO_FAST_LANE_MAX:
    // a per-decision rule, logged, the plain limit never edited.  SAGUARO_FAST_LANE_ADAPTIVE=0: off;
    // SAGUARO_FAST_LANE_MAX_ROWS: the cap of the extension (default 2048 rows).
    static const bool fl_adaptive = [] {
        const char* v = std::getenv("SAGUARO_FAST_LANE_ADAPTIVE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const int64_t fl_adaptive_max = [] {
        const char* v = std::getenv("SAGUARO_FAST_LANE_MAX_ROWS");
        return v != nullptr ? (int64_t) std::max(0, std::atoi(v)) : (int64_t) 2048;
    }();
    double& fl_lane_row_ms = state_.fl_lane_row_ms = 0.0;   // EWMA of a lane read's ms per row (lane ends; serve thread)
    std::map<int64_t, std::pair<double, int64_t>>& fl_fixed_ms = state_.fl_fixed_ms;   // 64K context -> (EWMA prompt-path fixed ms, samples)
    // Secure MTP's CUDA0 allocations before the large host arena is registered with both CUDA contexts.
    // In particular WDDM can refuse the draft weights after mapping tens of GiB of host pages.
    strata::core::MtpDrafter& mtp = state_.mtp.emplace();
#if defined(SAGUARO_HAVE_DFLASH2)
    strata::core::Dflash2Drafter& df2 = state_.df2.emplace();   // --draft dflash2 (CLI spec loop only)
    bool& use_df2 = state_.use_df2 = false;
    strata::core::DmtpDrafter& dm = state_.dm.emplace();       // --draft dmtp (Qwen4; CLI spec loop)
    bool& use_dm = state_.use_dm = false;
#endif
    // the draft layer's geometry (the canonical model's MTP head), `static` because MtpDrafter keeps a reference; the batch
    // slots' draft-KV copies use this one too
    static strata::core::ModelGeometry draft_geometry = strata::core::kCompiledGeometry;   // (Flash-Next: the default)
    draft_geometry.idx_key_dim = g.idx_key_dim;   // the trunk's indexer (Qwen4: 256 wide); the rest canonical
    draft_geometry.idx_q_heads = g.idx_q_heads;
    std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp = state_.slot_mtp;
    // SAGUARO_MTP_DRAFT_PASSES (default off): a batch round's MTP drafts run in passes over the drafting slots
    // (MtpPassRunner - mtp_pass.hpp's rules; the runner's own refusals send a window slot by slot) instead of one
    // weight re-read per slot a round.  The runner is set up beside the slot drafters' graphs; with the switch off
    // it is never touched and the path is byte-for-byte the per-slot one.
    static const bool mtp_passes_on = [] {
        const char* v = std::getenv("SAGUARO_MTP_DRAFT_PASSES");
        return v != nullptr && std::atoi(v) != 0;
    }();
    strata::core::MtpPassRunner& mtp_pass_runner = state_.mtp_pass_runner.emplace();
    bool& mtp_pass_ok = state_.mtp_pass_ok = false;               // the runner is set up (the switch on and its setup succeeded); false: every round goes slot by slot
    bool& mtp_pass_why_logged = state_.mtp_pass_why_logged = false;       // the per-slot fallback's first reason, logged once
    bool& mtp_pass_refused_logged = state_.mtp_pass_refused_logged = false;   // a refused pass launch (the round ended short), logged once
    // The pass runner's idle where the slot drafters' idle is checked before a new round or a K/V save/restore:
    // a round's last K/V writes land on the runner's own stream, which the slot drafters' idle does not cover.
    // Off (or never set up): true without touching the runner.
    std::function<bool(std::string&)>& mtp_pass_idle = state_.mtp_pass_idle = [&](std::string& e) {
        return !mtp_passes_on || mtp_pass_runner.idle(e);
    };
    if (!o.mtp.empty()) {
        if (o.spec < 2) {
            std::fprintf(stderr, "saguaro generate: --mtp is ignored without --spec T (T >= 2)\n");
            o.mtp.clear();
        }
        if (!o.mtp.empty()) mtp.set_prompt_len((int64_t) o.tokens.size());
        mtp.set_hnorm_per_stream(o.mtp_hnorm_stream);   // --mtp-hnorm stream (opt-in), before any capture
        mtp.set_q4(o.mtp_q4 == "all" || o.mtp_q4 == "proj", o.mtp_q4 == "all" || o.mtp_q4 == "head");   // before load
        if (!o.mtp_draft_vocab.empty()) mtp.set_draft_vocab(o.mtp_draft_vocab);
        // the draft layer is the canonical model's MTP head (512 experts) even when the target is pruned,
        // so it always sees the canonical geometry; `static` because MtpDrafter keeps a reference
        // with a layer split across GPUs the drafter reads the last stage's residual: it lives on that device
        const strata::core::OnDevice on_mtp(last_st && !mtp_first ? last_st->dev : -1);
        // --pipeline-windows 2: 8 rows (the chain runs on past the window in flight: its drafts, its bonus token and
        // the next window's drafts), and the round/step graphs carry the forcing kernel
        // burst-b1: the MTP's window never passes kVerifyMaxT whatever --spec says (mtp.load refuses more);
        // the wide window is the lookup's (S below), not the MTP's
        const int mtp_t = o.pipeline_windows >= 2 ? strata::kernels::kVerifyMaxT
                                                  : std::min(o.spec, strata::kernels::kVerifyMaxT);
        if (o.pipeline_windows >= 2) mtp.set_force_capture(true);
        if (!o.mtp.empty() && !mtp.load(o.mtp, draft_geometry, last_st && !mtp_first ? last_st->ss : ss, mtp_t, err, o.mtp_window)) { std::fprintf(stderr, "saguaro generate: %s%s\n", err.c_str(), vram_free_note().c_str()); return 1; }
        mtp.set_ple_session(&ss);
        if (mtp.kv_state().host_elastic >= 0)   // SAGUARO_KV_HOST_ELASTIC: the solo drafter's copy follows its session
            (last_st && !mtp_first ? last_st->ss : ss).host_follow = &mtp.kv_state();
#if defined(SAGUARO_HAVE_DFLASH2)
        if (o.draft == "dflash2") {
            const char* why = o.mtp.empty() ? "it needs --mtp (the fallback) and --spec 2 or more"
                              : !native_pack ? "it needs a native pack"
                              : multi_gpu || o.batch > 0 || o.serve ? "it is for one card and the CLI run (not --serve, --batch or a layer split) in this build"
                              : o.draft_model.empty() ? "it needs --draft-model PACK (tools/dflash2_pack.py)" : nullptr;
            if (why == nullptr) {
                // Strata #9240 (upstream-bugs-1211): the drafter loads where the verifier's taps are - the primary
                // device - not on device 0.  A SAGUARO_PRIMARY_DEVICE != 0 run put the pack and the drafter's
                // buffers on CUDA0 while df2.prepare(ver.tap_dev()) hands it the primary's taps: the drafter read
                // them across devices, an access violation right after the first verify window.  Unset primary = 0,
                // so the default and the one-card path are unchanged; a layer split with a non-zero primary is
                // refused above and DFlash2 is refused on a split, so this is the one-card path.
                if (df2.load(o.draft_model, primary_device, err)) {
                    use_df2 = true;
                    // Per card class, from the measured A/Bs (notes-dflash2-p1.md): on Strix Halo a window of 5 is the agent-safe pick (cap 6 ties on
                    // agent prompts); a 12 GB NVIDIA card is slower with DFlash2 than with the MTP at every cap but code, which only the user can know.
                    // Recommend, never force: the window is capped for the card unless --draft-cap says otherwise, and a small NVIDIA card gets one plain line.
                    // (#9240 too: the card class is the one the drafter runs on - the primary.)
                    cudaDeviceProp dp{};
                    if (cudaGetDeviceProperties(&dp, primary_device) == cudaSuccess) {
#if defined(SAGUARO_USE_HIP)
                        const bool uma = strata::kernels::gfx_arch_is_gfx1151(dp.gcnArchName);
#else
                        const bool uma = false;
#endif
#if defined(SAGUARO_USE_HIP)
                        const int cc_major = 0;
#else
                        const int cc_major = dp.major;
#endif
                        int cap = o.draft_cap > 0 ? o.draft_cap : strata::core::dflash2_auto_cap(uma, cc_major);
#if defined(SAGUARO_USE_HIP)
                        {   // 9169: gfx12 (RDNA4, the RX 9070 / 9060) - a full window is disproportionately costly there,
                            // so cap 4 and prune at 0.10 are the measured bit-exact picks (REPORT-up-strata-1211.md batch 2);
                            // dflash2_auto_cap gives gfx12 no cap today (cc_major is 0 on HIP).  A layer split is refused for
                            // DFlash2 and this is the one-card path.  SAGUARO_GFX12_DEFAULTS=0, or an explicit --draft-cap /
                            // --draft-conf, keeps the given policy.
                            const char* g12off = std::getenv("SAGUARO_GFX12_DEFAULTS");
                            if (strata::kernels::gfx_arch_is_gfx12(dp.gcnArchName) && (g12off == nullptr || g12off[0] != '0')) {
                                if (o.draft_cap == 0 && cap == 0) cap = 4;
                                if (o.draft_conf == 0.0) {
                                    o.draft_conf = 0.10;
                                    std::fprintf(stderr, "saguaro generate: --draft dflash2: gfx12 (RDNA4) prunes the window at a draft "
                                                         "confidence of 0.10 (SAGUARO_GFX12_DEFAULTS=0 or --draft-conf keeps your own)\n");
                                }
                            }
                        }
#endif
                        if (cap > 0 && o.spec > cap) {
                            std::fprintf(stderr, "saguaro generate: --draft dflash2: windows capped at %d tokens (%s; --draft-cap N changes it)\n", cap,
                                         o.draft_cap > 0 ? "as asked" : "the width measured best on this card");
                            o.spec = cap;
                        }
#if !defined(SAGUARO_USE_HIP)
                        if (o.draft_cap == 0 && strata::core::dflash2_small_nvidia(true, dp.totalGlobalMem))
                            std::fprintf(stderr, "saguaro generate: --draft dflash2: on a 12 GB NVIDIA card the MTP drafter was faster in most measurements "
                                                 "(code prompts at a window of 6 gained 3%%); continuing as asked\n");
#endif
                    }
                } else {
                    std::fprintf(stderr, "%s", strata::spec::df2_vram_note(err).c_str());
                }
            } else {
                std::fprintf(stderr, "saguaro generate: --draft dflash2 is off: %s; the MTP drafts instead\n", why);
            }
        }
        if (o.draft == "dmtp") {
            const char* why = o.mtp.empty() ? "it needs --mtp (it continues the MTP's first draft) and --spec 2 or more"
                              : !native_pack ? "it needs a native pack"
                              : o.batch > 0 || o.pipeline_windows > 0 ? "it is for one conversation at a time (not --batch or --pipeline-windows) in this build"
                              : o.draft_model.empty() ? "it needs --draft-model DIR (the DMTP checkpoint's folder)" : nullptr;
            if (why == nullptr) {
                const char* fw = std::getenv("SAGUARO_DMTP_FULL_WINDOW");   // the full-attention layer's window (default the sliding layers')
                // PLAN-bl36: on a layer split the drafter lives on the last stage's card (it holds the head, as
                // the MTP does, and the tap gather staging is allocated there); one card keeps the primary
                // (SAGUARO_PRIMARY_DEVICE - Strata #9240's literal-0 class as in df2.load above: the taps
                // dm.prepare(ver.tap_dev()) reads are the primary's; unset primary = 0, unchanged)
                const int dm_dev = multi_gpu && last_st ? last_st->dev : primary_device;
                if (dm.load(o.draft_model, dm_dev, fw != nullptr ? std::atoi(fw) : 2048, err)) use_dm = true;
                else std::fprintf(stderr, "saguaro generate: --draft dmtp: %s. The MTP drafts instead.\n", err.c_str());
            } else {
                std::fprintf(stderr, "saguaro generate: --draft dmtp is off: %s; the MTP drafts instead\n", why);
            }
        }
#endif
        if (batch_mtp) {
            // Slot b's drafter lives where the solo drafter does (the guard above: the last stage's GPU), carved from the
            // LAST stage's slot-b session (bslot_ss.back(): stage 0's on one GPU): it borrows that session's context
            // length and RoPE table, which are on that device.  Its PLE history is the first stage's slot session: PLE
            // runs on the first stage, as for the solo drafter (`mtp.set_ple_session(&ss)` above).
            for (int b = 0; b < o.batch; ++b) {
                auto d = std::make_unique<strata::core::MtpDrafter>();
                // Strata PR 8765's first range guard: the slot's drafter is loaded for at most the window it
                // verifies in (MtpDrafter::load takes at most kVerifyMaxT rows); a wider --spec would end the
                // start here, at "batch MTP slot N: mtp: max_t out of range" below.
                if (!d->load(o.mtp, draft_geometry, *bslot_ss.back()[(size_t) b],
                             strata::program::batch_groups::slot_drafter_rows(spec_pipe ? (int) strata::kernels::kVerifyMaxT : o.spec, strata::kernels::kVerifyMaxT),
                             err, o.mtp_window, &mtp)) {
                    std::fprintf(stderr, "saguaro generate: batch MTP slot %d: %s%s\n", b, err.c_str(),
                                 vram_free_note().c_str());
                    return 1;
                }
                d->set_max_drafts(std::max({plan_limits.mtp_alone, plan_limits.mtp_shared, spec_pipe ? spec_chain : 0}));
                d->set_ple_session(bslot_ss[0][(size_t) b].get());
                // SAGUARO_KV_HOST_ELASTIC: its host copy follows the slot's (backed now for what the slot already is)
                strata::core::SessionState& owner = *bslot_ss.back()[(size_t) b];
                if (d->kv_state().host_elastic >= 0) {
                    owner.host_follow = &d->kv_state();
                    if (!strata::core::qsa_host_grow(d->kv_state(), std::max<int64_t>(owner.slot_cells, 1))) {
                        std::fprintf(stderr, "saguaro generate: batch MTP slot %d: no RAM to pin for its K/V copy\n", b);
                        return 1;
                    }
                }
                slot_mtp.push_back(std::move(d));
            }
            if (!slot_mtp.empty()) {
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                std::fprintf(stderr, "saguaro generate: --batch-mtp: %d slot drafters on CUDA%d (%.0f MiB of private K/V "
                                     "state and buffers each, sharing the solo drafter's weights); %.2f GiB free there\n",
                             (int) slot_mtp.size(), mtp.device(), (double) slot_mtp.front()->vram_bytes() / 1048576.0,
                             (double) fb / 1073741824.0);
            }
        }
    }
    strata::core::qsa_set_host_elastic_slots(false);   // (later states pin whole again - nothing else builds slots here)
    strata::core::qsa_set_vram_elastic(false);         // P124e round 4: the device half is scoped exactly the same
    // SAGUARO_KV_HOST_ELASTIC: the solo session's host copies (every stage, its drafter) pinned for `cells` before anything
    // writes them: a request's prompt and max_new, a restored conversation.  They only grow (the conversation they hold
    // is parked from them after a new request has started).  P124e: `cells` 1 pins one growth step (about 32768 cells) -
    // the start every conversation pays at load, the same at --max-context 262144 and 1048576 - done BEFORE the line
    // below, which is the manager's load-time number.
    std::function<bool(int64_t)>& solo_host_fit = state_.solo_host_fit = [&](int64_t cells) -> bool {
        if (!strata::core::session_host_fit(ss, cells)) return false;
        for (auto& st : stages)
            if (!strata::core::session_host_fit(st->ss, cells)) return false;
        return true;
    };
    if (!solo_host_fit(1)) {
        std::fprintf(stderr, "saguaro generate: no RAM to pin the first cells of the solo session's K/V copy\n");
        return 1;
    }
    // P124e (manager card test, 11-26): the SAME start step for every conversation holder - each batch slot's own
    // states and, through its `host_follow`, its drafter - before the line below counts it and before the expert
    // tier sizes itself from the free RAM.  A slot with a pinned-whole host copy (no --serve) says false here:
    // it pinned everything at session_init already, as today.
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        const strata::core::OnDevice on_k(eslot_dev(k));
        for (auto& u : bslot_ss[k])
            if (strata::core::session_host_elastic(*u) && !strata::core::session_host_fit(*u, 1)) {
                std::fprintf(stderr, "saguaro generate: no RAM to pin the first cells of a batch slot's K/V copy\n");
                return 1;
            }
    }
    if (const uint64_t all = strata::core::qsa_kv_host_reserved_bytes(); all > 0) {   // (the line after the main session counts its first stage only)
        const uint64_t now = strata::core::qsa_kv_host_bytes();
        uint64_t solo_now = kv_host_solo;
        if (now < all) {   // elastic: the solo line is what it holds BACKED now, not what the whole context would take
            solo_now = strata::core::session_host_backed(ss);
            for (auto& st : stages) solo_now += strata::core::session_host_backed(st->ss);
        }
        std::fprintf(stderr, "saguaro generate: KV streaming: %.2f GiB of pinned RAM for the K/V of every session at "
                             "--max-context %lld (the solo session %.2f GiB, the batch slots and the drafters %.2f GiB)",
                     (double) now / 1073741824.0, (long long) o.max_context, (double) solo_now / 1073741824.0,
                     (double) (now > solo_now ? now - solo_now : 0) / 1073741824.0);
        if (now < all)   // SAGUARO_KV_HOST_ELASTIC
            std::fprintf(stderr, "; the sessions' copies grow with their conversations, %.2f GiB if every one were full",
                         (double) all / 1073741824.0);
        std::fprintf(stderr, "\n");
    }
    // paul-kv-180k (Ken's binding rule, SPEC CTX-1/CTX-3, the RCA-paul-164k correction plan B): the configured
    // context is GUARANTEED AT LOAD.  A streamed conversation's K/V lives in its pinned host copy, which grows with
    // the conversation - the copy's addresses are reserved for the whole --max-context and the RAM is pinned as the
    // cells arrive - so a box whose RAM cannot pin the configured context's whole-context copies would refuse the
    // request mid-conversation ("no RAM is left to pin this request's context"), and the rule forbids it.  Prove it
    // here, before anything serves: the holders' whole-context reserve against the RAM the box can give (MemAvailable
    // under the cgroup limits, the commit capacity beside it, SAGUARO_KV_HOST_MIB's cap when one is set).  Where it
    // does not fit, the CONFIG is rejected at load with the numbers - never a conversation.  The expert tier then
    // takes what the guarantee leaves (the PLE-room rule turned around: K/V first, caches second - the tier's own
    // clamp below yields to the committed K/V as today).
    {
        strata::core::CtxFacts cf;
        cf.max_context = (uint64_t) std::max<int64_t>(o.max_context, 0);
        cf.reserved = strata::core::qsa_kv_host_reserved_bytes();
        cf.backed = strata::core::qsa_kv_host_bytes();
        strata::core::detail::HostMemory hm;
        if (strata::core::detail::host_available_memory(hm)) {
            cf.known = true;
            cf.available = std::min(hm.available, hm.commit);
        }
        if (const char* v = std::getenv("SAGUARO_KV_HOST_MIB"); v != nullptr && std::atoll(v) > 0)
            cf.pin_cap = (uint64_t) std::atoll(v) << 20;
        const strata::core::CtxVerdict gd = strata::core::guarantee_ctx_at_load(cf);
        // 1.3.x (Ken 12-16): a WARNING, not a refusal - the load goes on as in 1.3.9 (the box's RAM gives way to
        // the conversations as they grow); the refusal + a force bypass come with 1.4's memory accounting
        if (gd.checked && !gd.fits)
            std::fprintf(stderr,
                         "saguaro generate: WARNING: the configured --max-context %lld is not guaranteed at load: %s - "
                         "the box may not hold every conversation at the full context at once: it holds %lld or less "
                         "for all of them together; the load goes on (a conversation that grows past what the RAM "
                         "can pin then may be refused); lower --max-context or the conversations at once "
                         "--batch/--parallel allows to make it guaranteed\n",
                         (long long) o.max_context, gd.why.c_str(), (long long) gd.ctx_fits);
        if (gd.checked && gd.fits)
            std::fprintf(stderr, "saguaro generate: the configured --max-context %lld is guaranteed at load: %s - "
                                 "every conversation within it is answered, never refused for memory (RULE: the "
                                 "context wins over the caches)\n",
                         (long long) o.max_context, gd.why.c_str());
    }
    // p3-memory-modes (steps 2-3; MEM-11, ARCH 5.7): the mode the load runs, and the guarantee's
    // locked / backed bytes - the dedicated step inside the plan block below sets them.  Held for
    // the process's lifetime (the guarantee outlives every block - the process Ledger's rule): the
    // device share's reserve and the lock arena are leaked on purpose, like the Ledger.  The serve
    // loop's foreign-pressure responses read dedicated_run (step 3: the qe4 give-way and the
    // host-pressure stage are MEM-9's shared-mode responses - off in dedicated).
    bool& dedicated_run = state_.dedicated_run = false;
    std::vector<void*> dedicated_device_reserve;
    saguaro::platform::LockArena* dedicated_lock_arena = nullptr;
    // p3-plan-at-load (step 2; MEM-4, OBS-4, ERR-12; Ken 12-16, ref/DECISIONS-ken-p3.md): the P2 planner over
    // the machine's real facts and the LOADED pack's real sizes (Q16: the arenas' and the native dense
    // projections' device bytes - the same figures the VRAM lines count; the native head loads after this
    // point and the manifest's estimate never counted it, so neither does the plan).  Valid: the plan table
    // and the guaranteed line (OBS-4).  Over-allocated: the load WARNS with the numbers and FLAGS it - the
    // INFO line's over_allocated is what the server carries to /metrics and /health, and the Monitor page's
    // red unbacked segment and top notice are 1.3.11's - and goes on: an over-allocated context is NEVER
    // refused (the manager's rule: people may make their own poor choices, but they are flagged).  p3-force
    // UPDATE 1 (Ken 12-17, D-041): over-allocation REPORTING only - no force_config, no forcing.  An
    // over-allocated config or a failed dedicated pin LOADS with the one loud line at the plan table's foot
    // (OVER-ALLOCATED: ... / PIN FAILED: ... running shared), the INFO facts the server turns into /metrics'
    // saguaro_overallocated / saguaro_overallocation_shortfall_bytes{where} / saguaro_pin_failed and /health's
    // overallocated / pin_failed, and a failed pin's load runs shared (D-020: runs_shared's rule).  The
    // physical refusal happened at the arena's gate above, before the weights; a cap that fell under the
    // loaded weights cannot stop here (the weights are in), so this point only warns and flags.
    {
        saguaro::mem::MachineFacts facts;
#if defined(SAGUARO_GPU_METAL)
        (void) probe_metal_facts(facts);   // one pool, counted once (CTX-3a)
#else
        std::vector<int> plan_devs;
        plan_devs.push_back(primary_device);
        for (const auto& stp : stages)
            if (std::find(plan_devs.begin(), plan_devs.end(), stp->dev) == plan_devs.end())
                plan_devs.push_back(stp->dev);
        facts.devices = probe_card_facts(plan_devs);
#endif
        probe_host_facts(facts);
        uint64_t must = wt.report().arena_bytes + native_dense.allocated_bytes();
        for (const auto& stp : stages)
            must += stp->wt.report().arena_bytes + stp->dense.allocated_bytes();
        const saguaro::mem::PlanResult r = saguaro::mem::plan(
            facts, plan_demand(g, o, must, strata::kernels::cpu::expert_layout().total), plan_config_of(o));
        if (strata::core::load_verdict(r) == strata::core::LoadVerdict::kValid && !r.pin_failed) {
            std::fprintf(stderr, "saguaro generate: %s", saguaro::mem::to_string(r).c_str());
#if !defined(SAGUARO_GPU_METAL)
            std::fprintf(stderr, "saguaro generate: the configured --max-context %lld is guaranteed at load: %s\n",
                         (long long) o.max_context, strata::core::guaranteed_line(r).c_str());
#else
            // planner-metal-lines: on Metal this line is NOT the plan's.  The load-time context check below
            // (metal-ctx-check-1311; metal_ctx_check, ctx_check.h) is the one source of the "guaranteed at
            // load" sentence on Metal: it judges on the window's unified-memory figures - what macOS can give
            // now less the guard's floor - which do not exist at this point (the window comes up later) and
            // which this plan's static pool cannot back (the Mac's own load said both at once: the plan
            // "guaranteed at load", the check "not guaranteed ... holds N or less").  One source of truth,
            // called where it runs - the host_grow_room.hpp pattern (paul-oom-140b6): the arithmetic lives in
            // one pure header and the callers call it; here the check's line below is the load's.
#endif
            if (o.serve) strata::platform::protocol_printf("INFO over_allocated=0\n");
        } else {
            // p3-force UPDATE 1 (Ken 12-17, D-041; OBS-3, OBS-4): the over-allocated / failed-pin load - the
            // plan table, whose foot carries the ONE loud line (OVER-ALLOCATED: ... / PIN FAILED: ... running
            // shared - to_string appends them; M1/REVIEW-RESULT: the one line, never a second print) and the
            // INFO facts the server turns into /metrics' saguaro_overallocated /
            // saguaro_overallocation_shortfall_bytes{where} / saguaro_pin_failed and /health's overallocated /
            // pin_failed.  The load GOES ON: request time is unchanged, nothing within max_context is refused,
            // and a conversation whose growth outruns the guarantee uses the pause/wait path (it may stall).
            // A failed dedicated pin runs shared whatever the config said (D-020/D-041: the pin did not lock
            // the bytes a dedicated promise locks - runs_shared's rule).
            std::fprintf(stderr, "saguaro generate: %s", saguaro::mem::to_string(r).c_str());
            // N5 (REVIEW-RESULT): the rule CALLED, not retyped - the note fires when the config said
            // dedicated AND runs_shared's rule puts this load on shared anyway (the pin failed).
            if (o.settings.memory_mode == "dedicated" &&
                saguaro::mem::runs_shared(r.pin_failed, o.settings.memory_mode))
                std::fprintf(stderr, "saguaro generate: note: the load runs shared - memory_mode dedicated "
                                     "is downgraded for this load (D-020: the failed pin did not lock the bytes "
                                     "a dedicated promise locks)\n");
            if (o.serve) {
                std::string info = "INFO";
                if (!r.valid) {
                    // the base's over_allocated flag stays the engine's fact name (p3-plan-at-load); the
                    // per-line shortfall facts are UPDATE 1's (the server maps them to
                    // saguaro_overallocation_shortfall_bytes{where})
                    info += " over_allocated=1 plan_shortfall_bytes=" +
                            std::to_string((unsigned long long) r.shortfall);
                    for (const saguaro::mem::ShortBy& sb : r.short_by) {
                        std::string where = sb.where;
                        for (char& ch : where)
                            if (ch == ' ') ch = '_';   // "node 1" -> overallocation_short_node_1_bytes
                        info += " overallocation_short_" + where + "_bytes=" +
                                std::to_string((unsigned long long) sb.bytes);
                    }
                }
                if (r.pin_failed) info += " pin_failed=1";
                strata::platform::protocol_printf("%s\n", info.c_str());
            }
        }
        // p3-memory-modes (step 2; MEM-11, ARCH 5.7's table; D-008; UPDATE D-041, Ken 12-17):
        // dedicated mode - at load the engine backs and locks the guarantee.  The guarantee's host
        // share plus the expert RAM tier are locked and DMA-registered (the lock arena; the
        // HostArena went all-at-load at the settings read - ARCH 5.6); the guarantee's device share
        // is physically allocated into the Ledger's pool (the route's cudaMalloc under the kv scope
        // records it - P2's route records, P3's DeviceArena allocates THROUGH the Ledger).  Then the
        // CHECK (MEM-11): VmLck AND VmPin >= plan (ROCm: VmPin - a lock counts only when VmPin shows
        // it, D-039), VRAM backed == plan.  A failed pin does NOT stop the load (UPDATE D-041: there
        // is no force_config): it continues SHARED with the loud line - the pin's numbers and the
        // fix (ERR-12's shape) - and the INFO line's pin_failed=1 (/metrics' saguaro_pin_failed is
        // p3-force's report).  Shared stays the default - Paul, mortar and mangonel are shared
        // machines and run shared mode (MEM-11).
        if (o.settings.memory_mode == "dedicated") {
            const strata::core::DedicatedLoadPlan dlp = strata::core::dedicated_load_plan(r);
            // 1. the guarantee's host share + the expert RAM tier: locked + DMA-registered at load.
            //    (Metal: no mlock path - ARCH 17.1; the wired-limit check below is the whole of it.)
#if !defined(SAGUARO_GPU_METAL)
            saguaro::platform::LockOps lops;
            if (engine_lock_ops(lops)) {
                dedicated_lock_arena = new saguaro::platform::LockArena(lops);   // (held for the process's lifetime, above)
                strata::mem_route::Scope kv_scope(strata::mem_route::Owner::kv);
                (void) dedicated_lock_arena->lock(dlp.host_lock_bytes);
                // The figures decide, not this call's answer: a refusal shows up as VmLck / VmPin
                // short in the check below (D-020: the numbers, never a silent give).
            }
            // The HostArena's all-at-load (ARCH 5.6): the plan's per-node pinned K/V share
            // pre-registered at load - nothing is registered after (ensure_ahead refuses, N5).
            // Dedicated mode forced the arena on at the settings read, so it stands here.
            for (size_t n = 0; n < r.nodes.size(); ++n)
                strata::core::host_arena().ensure_all((int) n, r.nodes[n].guarantee);
#endif
            // 2. the guarantee's device share: physically allocated into the Ledger's pool - the
            //    route's cudaMalloc under the kv scope records it (the pool's backed bytes).  The
            //    reserve is held for the process's lifetime (above); a card that refuses shows up as
            //    the VRAM-backed arm's shortfall below.
            uint64_t vram_backed = 0;
            for (size_t i = 0; i < dlp.device_share.size(); ++i) {
                const uint64_t want = dlp.device_share[i];
                if (want == 0) continue;
#if defined(SAGUARO_GPU_METAL)
                const int dev = 0;   // (the one unified pool, counted once - CTX-3a)
#else
                const int dev = i < plan_devs.size() ? plan_devs[i] : primary_device;
#endif
                void* p = nullptr;
                (void) cudaSetDevice(dev);
                strata::mem_route::Scope kv_scope(strata::mem_route::Owner::kv, dev);
                if (strata::mem_route::routed_cudaMalloc(&p, want) == cudaSuccess) {
                    vram_backed += want;
                    dedicated_device_reserve.push_back(p);
                } else {
                    (void) cudaGetLastError();
                }
            }
#if !defined(SAGUARO_GPU_METAL)
            // The review's F5 (informational, fixed as cheap): the loop above leaves the CUDA
            // device on the last card it touched - put it back on the primary so the rest of the
            // load sees the device state it would see without the dedicated step (harmless on
            // this base either way: the later load paths set the device per use).
            (void) cudaSetDevice(primary_device);
#endif
            // 3. the CHECK (MEM-11): the process's own figures against the plan, and the VRAM the
            //    pool holds against it.  Linux CUDA: VmLck AND VmPin; ROCm: VmPin (D-039); macOS:
            //    the wired limit (setup offered the raise; the check confirms it took effect).
            bool pin_ok = true;
            std::string pin_line;
            uint64_t pin_short = 0;
            std::string pin_where = "host";
#if defined(SAGUARO_GPU_METAL)
            {
                saguaro::platform::PinFigures fig;
                fig.known = facts.metal.has_value();
                if (fig.known) fig.wired_limit_bytes = facts.metal->wired_limit_bytes;
                const saguaro::platform::PinVerdict pv = saguaro::platform::pin_check(
                    dlp.host_lock_bytes, fig, false, saguaro::platform::LockOs::macos_wired);
                pin_ok = pv.ok;
                if (!pv.ok) {
                    pin_line = saguaro::platform::pin_failure_line(pv, ~(uint64_t) 0);
                    pin_short = pv.want > pv.have ? pv.want - pv.have : 0;
                }
            }
#else
            {
                const saguaro::platform::PinFigures fig = saguaro::platform::read_pin_figures();
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906) || defined(__HIPCC__)
                constexpr bool kRocm = true;   // (MEM-11 / D-039: a lock counts only when VmPin shows it)
#else
                constexpr bool kRocm = false;
#endif
                const saguaro::platform::PinVerdict pv = saguaro::platform::pin_check(
                    dlp.host_lock_bytes, fig, kRocm, saguaro::platform::detect_lock_os());
                pin_ok = pv.ok;
                if (!pv.ok) {
                    pin_line = saguaro::platform::pin_failure_line(
                        pv, saguaro::platform::read_lock_limits().memlock_bytes);
                    pin_short = pv.want > pv.have ? pv.want - pv.have : 0;
                }
            }
#endif
            if (pin_ok && !strata::core::vram_backed_matches(vram_backed, dlp)) {
                pin_ok = false;
                pin_line = "the device share did not allocate whole: VRAM backed " +
                           saguaro::mem::planner_detail::gib(vram_backed) + " of " +
                           saguaro::mem::planner_detail::gib(dlp.device_total);
                pin_short = dlp.device_total - vram_backed;
                pin_where = "device";
            }
            // 4. the verdict (MEM-11; UPDATE D-041): a failed pin continues SHARED, loudly - there
            // is no force_config and no stop here (D-041 supersedes D-020's stop for the pin case);
            // /metrics' saguaro_pin_failed is p3-force's report on the INFO line's pin_failed=1.
            const strata::core::ModeVerdict mv = strata::core::dedicated_verdict(
                pin_ok, pin_short, pin_where);
            if (mv.pin_failed) {
                // The load continues SHARED: the bytes locked and backed so far stand (nothing is
                // silently given back); the guarantee is bookkeeping-only from here (CTX-5), and the
                // foreign-pressure responses stay on (shared mode's, MEM-9).  The loud line carries
                // the pin's numbers and the fix; the INFO line's pin_failed=1 rides the server's
                // generic key=value ingestion (p3-force reports /metrics' saguaro_pin_failed).
                std::fprintf(stderr, "saguaro generate: WARNING: %s\n",
                             strata::core::pin_failed_line(mv, pin_line).c_str());
                if (o.serve)
                    strata::platform::protocol_printf(
                        "INFO memory_mode=shared pin_failed=1 short_by=%llu short_where=%s\n",
                        (unsigned long long) mv.short_by, mv.short_where.c_str());
            } else {
                dedicated_run = true;
                const uint64_t locked =
                    dedicated_lock_arena != nullptr ? dedicated_lock_arena->locked_bytes() : 0;
#if defined(SAGUARO_GPU_METAL)
                const std::string note = saguaro::platform::kMetalHeapLoadNote;
#else
                const std::string note;
#endif
                std::fprintf(stderr, "saguaro generate: %s\n",
                             strata::core::dedicated_load_line(dlp, locked, vram_backed, note).c_str());
                if (o.serve)
                    strata::platform::protocol_printf(
                        "INFO memory_mode=dedicated locked_bytes=%llu vram_backed_bytes=%llu\n",
                        (unsigned long long) locked, (unsigned long long) vram_backed);
            }
        }
    }
    // SAGUARO_KV_VRAM_ELASTIC needs the elastic slots' budget to grow from; when the batch ended up without them (off,
    // or no slot fitted), the solo session's VRAM pools are backed whole now, as when they were carved
    if (![&] { for (const auto& v : bslot_ss) if (!v.empty() && v[0]->slot_cells >= 0) return true; return false; }()) {
        auto back_whole = [&](strata::core::SessionState& u, int dev) {
            const strata::core::OnDevice on(dev);
            for (int64_t j = 0; u.qsa_states != nullptr && j < u.qsa_alloc; ++j)
                if (!strata::core::qsa_slots_grow_fresh(u.qsa_states[u.qsa_ord0 + j], o.max_context)) return false;
            return true;
        };
        bool ok = back_whole(ss, primary_device);
        for (auto& st : stages) ok = ok && back_whole(st->ss, st->dev);
        if (!ok) {
            std::fprintf(stderr, "saguaro generate: the solo session's K/V pools do not fit in VRAM%s\n", vram_free_note().c_str());
            return 1;
        }
    }
    // SAGUARO_KV_VRAM_ELASTIC: the main context's VRAM pools and pooled keys for `cells` (every stage), the expert cache
    // giving the budget room when it is short; set where the elastic slots' give is (null: nothing to grow)
    std::function<bool(int64_t, int64_t)>& main_vram_fit = state_.main_vram_fit;   // (cells, rope cells - the RoPE rows trail the positions in use)
    // no memory left for a conversation's context: one step of admit_room.hpp's give-way (its Give).  `keep`: the slot
    // asking (-1: the solo session).  `adm_self`: an admission asks - its own run flags are not "someone else in flight"
    // then.  Set with the batch slots
    std::function<int(int, bool)>& ram_reclaim = state_.ram_reclaim;
    // paul-kv-180k-2 (Ken's binding, SPEC MEM-7's give-way order, D-002's recency split, CTX-1): no VRAM left for a
    // conversation's context - an IDLE conversation's VRAM gives way before any request is refused.  The slot's ring
    // (its K/V pages), follow pools and backing park to the host tier (the conversation saved first, resuming from
    // the host tier / disk later: no loss), and the fit retries.  0: room was made, try again; 1: nothing left to
    // give; 2: not now (a read or windows in flight).  `k`: the short card;  `keep`: the slot asking (-1: the solo
    // session).  Only a device fault ends the request (the caller's sticky check).  `may_lose`: when no idle
    // conversation is left that can be saved, the one used longest ago goes without a save.  Set with the batch slots
    std::function<int(size_t, int, bool)>& vram_reclaim = state_.vram_reclaim;
#if defined(SAGUARO_GPU_METAL)
    // 1.3.11: on the Mac vram_reclaim gives an idle conversation's K/V back to the unified memory (window.cpp:
    // window_kv_give) when the decode window says memory is short (window_kv_short) - this is why, for its line
    std::string& metal_give_why = state_.metal_give_why;
#endif
    std::function<bool(int64_t)>& solo_host_fit_r = state_.solo_host_fit_r = [&](int64_t cells) -> bool {
        while (!solo_host_fit(cells))
            if (!strata::core::qsa_host_pin_failed() || !ram_reclaim || ram_reclaim(-1, false) != 0) return false;
        return true;
    };
    // P124e (round 8, manager card): the cells a prompt read on the solo conversation may index - where its
    // host copies, device follow state and RoPE rows ALL have memory behind them (every stage's session; the
    // context's own end caps it).  Reads run inside it; the fits grow it ahead of the chunk that needs more.
    std::function<int64_t()>& solo_backed_cells = state_.solo_backed_cells = [&]() -> int64_t {
        int64_t b = strata::core::session_backed_cells(ss);
        for (auto& st : stages) b = std::min(b, strata::core::session_backed_cells(st->ss));
        return b;
    };
    // (the host copies only: the VRAM ring's residency map may name any of its slots, so the solo session's VRAM pools
    // keep what they grew to - a slot trims its own only with its state reset)
    std::function<void(int64_t)>& solo_host_trim = state_.solo_host_trim = [&](int64_t cells) {
        uint64_t n = strata::core::session_host_trim(ss, cells);
        for (auto& st : stages) n += strata::core::session_host_trim(st->ss, cells);
        if (n > 0)
            std::fprintf(stderr, "saguaro serve: the solo session's K/V copy gives back %.0f MiB of pinned RAM\n",
                         (double) n / 1048576.0);
    };
    // THE HEAD BEFORE THE CACHE, AND BEFORE THE ARENA.  The expert cache takes what is free minus the reserve, so
    // everything allocated after it comes out of the reserve.  The native head (~0.5 GB with IQ3_S) was loaded after
    // it and ate most of the 700 MiB: 128K IQ3_S ended with 30 MiB free, the driver paged, and a request stalled for
    // good at its first verify window.  Loaded first, the cache is sized around it.  #620: and before the expert
    // arena registers tens of GiB of host pages, like the drafter above - WDDM then refused the head's cudaMalloc on
    // a 16 GB card with the desktop on the iGPU ("native head upload: out of memory" with GiBs free).
    const strata::core::WeightRef*& wo = state_.wo = wt.find("output.weight");
    if (wo == nullptr) { std::fprintf(stderr, "saguaro generate: output.weight is missing\n"); return 1; }
    const int64_t& n_vocab = state_.n_vocab = wo->ne1;
    strata::core::NativeHead& native_head = state_.native_head.emplace();
    if (!o.native_head_gguf.empty() && !multi_gpu) {   // a layer split's head is on its last stage
        const auto head_t0 = std::chrono::steady_clock::now();
        if (!native_head.load(o.native_head_shards, g.n_embd, n_vocab, err)) {
            std::fprintf(stderr, "saguaro generate: %s%s\n", err.c_str(), vram_free_note().c_str());
            return 1;
        }
        std::fprintf(stderr, "saguaro generate: experimental native Q5_K head, %llu bytes, in %.1f s\n",
                     (unsigned long long) native_head.weight_bytes(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - head_t0).count());
    }
    std::vector<float>& logits = state_.logits = std::vector<float>((size_t) n_vocab);
    mem_mark("the native head");
    float*& d_logits = state_.d_logits = nullptr;
    cudaError_t logits_alloc;
    {   // P124e (round 5, manager card): accounted by name
        const strata::core::DeviceNote dn("the logits buffer (n_vocab fp32)", (uint64_t) n_vocab * 4);
        logits_alloc = strata::mem_route::routed_cudaMalloc(&d_logits, (size_t) n_vocab * 4);
    }
    if (logits_alloc != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "saguaro generate: the logits buffer failed%s\n", vram_free_note().c_str());
        return 1;
    }
    bool& prefill_head_alias_bound = state_.prefill_head_alias_bound = false;
    const void*& prefill_head_alias_at = state_.prefill_head_alias_at = nullptr;   // where the head came back the first time
    if (o.prefill_head_alias) {
        const char* why = !o.serve ? "it needs --serve"
                        : multi_gpu || !stages.empty() ? "it supports one GPU only"
                        : o.batch > 0 ? "it does not support --batch"
                        : o.pipeline_windows > 0 ? "it does not support --pipeline-windows"
                        : o.short_read > 0 ? "it needs --short-read 0"
                        : o.expert_cache != 1 && o.expert_cache >= 0 ? "it needs --expert-cache 1 or auto"
                        : o.mtp.empty() ? "it needs --mtp"
                        : !native_head.loaded() ? "it needs the native output head"
                        : nullptr;
        if (why != nullptr) {
            std::fprintf(stderr, "saguaro generate: --prefill-head-alias is unavailable: %s\n", why);
            return 2;
        }
        if (!mtp.bind(wt, &native_head, nullptr, err)) {
            std::fprintf(stderr, "saguaro generate: --prefill-head-alias: %s\n", err.c_str());
            return 1;
        }
        native_head.unload();
        prefill_head_alias_bound = true;
        std::fprintf(stderr, "saguaro generate: --prefill-head-alias: the %llu-byte output head is prompt workspace\n",
                     (unsigned long long) native_head.weight_bytes());
    }
    // Create the additional contexts after MTP has secured CUDA0 memory, but
    // before the host arena maps its expert pages into their address spaces.
    for (int r = 1; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0 && !early_remote) {
        double free_gib = 0;
        if (!strata::core::RemoteExperts::preflight(remote_dev[r], free_gib, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "saguaro generate: CUDA%d context ready, %.2f GiB free before expert arena registration\n",
                     remote_dev[r], free_gib);
    }

    // ---- end of the moved lines
    // the function-local statics the serve loop reads (their one initialisation stays above)
    state_.fl_adaptive = fl_adaptive;
    state_.fl_adaptive_max = fl_adaptive_max;
    state_.mtp_passes_on = mtp_passes_on;
    state_.draft_geometry = &draft_geometry;
    return 0;
}

// 1d: the expert sources, the CPU pool, the expert cache (the old :6478-:7911)
int QfnEngine::load_tiers() {
    // the earlier steps' state this span reads (the names it always used)
    strata::config::Options& o = *state_.options;
    const int& primary_device = state_.primary_device;
    bool& multi_gpu = state_.multi_gpu;
    const bool& remote_caches = state_.remote_caches;
    std::string& err = state_.err;
    const bool& native_pack = state_.native_pack;
    const int64_t& slot_guard = state_.slot_guard;
    strata::core::ModelGeometry& g = *state_.g;
    int64_t& K = state_.K;
    std::set<std::string>& skip = state_.skip;
    strata::core::ModelSpec& spec = *state_.spec;
    strata::core::NativeDense& native_dense = *state_.native_dense;
    strata::core::SessionState& ss = *state_.ss;
    strata::kernels::PleTable& ple_table = *state_.ple_table;
    std::vector<std::unique_ptr<GpuStage>>& stages = state_.stages;
    GpuStage* const& last_st = state_.last_st;
    const bool& mtp_first = state_.mtp_first;
    std::vector<std::pair<int32_t, int32_t>>& profile = state_.profile;
    const bool& pf_borrow = state_.pf_borrow;
    const int64_t& kPipeWindowMib = state_.kPipeWindowMib;
    strata::exec::SplitSearchState& split_search_state = *state_.split_search_state;
    std::vector<int>& numa_layer_nodes = state_.numa_layer_nodes;
    std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss = state_.bslot_ss;
    strata::core::MtpDrafter& mtp = *state_.mtp;
#if defined(SAGUARO_HAVE_DFLASH2)
    bool& use_df2 = state_.use_df2;
#endif
#if defined(SAGUARO_HAVE_DFLASH2)
    bool& use_dm = state_.use_dm;
#endif
    std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp = state_.slot_mtp;
    const int64_t& n_vocab = state_.n_vocab;
    strata::core::NativeHead& native_head = *state_.native_head;

    // ---- moved: the old :6478-:7911
    // ---- the CPU expert pool
    //
    // R2.1: the experts are loaded into a RESIDENT ARENA by default.  The mmap path is kept behind
    // `--mmap-experts` because it is the A/B arm, not because it is competitive.
    //
    // The reasoning is the review's C1 and it is now measured on both sides.  `FileExpertSource` maps the 34 GB
    // file, and mapped file pages are the first thing the OS reclaims; the engine's rate then depends on whether
    // the standby list happens to hold `experts.bin`, which is why two consecutive runs of the SAME BINARY with
    // the SAME FLAGS measured 71.97 and 34.78 ms/token in the pool (7.54 vs 12.18 tok/s).  The arena is
    // anonymous memory the engine owns, and the pool runs at 19.41 ms/token - 1.79x better than the warm mmap
    // and 3.7x better than the cold one.
    //
    // IT IS NOT PINNED, and that is reported rather than hidden: `cudaHostRegister` on 31.64 GiB fails with
    // "out of memory" (you cannot pin 34 of 63 GB) and the arena falls back to 4 KB anonymous pages.  That is
    // fine for the CPU pool - which is all that exists today - and NOT fine for Phase 3, whose cache fills and
    // CPU/PCIe miss split need the GPU to DMA out of this arena.  Read `note()` when that lands.
    //
    // The earlier "the arena does not fit" conclusion was WRONG and is worth recording: the failure was a stale
    // CUDA error left set by the failed `cudaHostRegister` and read later by `gr_read`'s launch check.  See the
    // note in `pinned.cu`.
    strata::core::FileExpertSource& src = state_.src.emplace();
    {   // the card, and whether this build has code for it (a binary built for other GPUs fails at its first kernel
        // otherwise, after the whole expert arena has loaded) - before the arena starts loading
        int dev = 0;
        cudaDeviceProp p{};
        const bool named = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!named) cudaGetLastError();
        const char* name = named && p.name[0] ? p.name : "(an unnamed GPU)";
#if defined(SAGUARO_USE_HIP)
        std::fprintf(stderr, "saguaro generate: GPU %d: %s (%s)\n", dev, name, named ? p.gcnArchName : "?");
        // the first prompt's one-time hipBLAS library loads (about 2.5 s), done on a thread while the expert arena loads
        if (named) g_warm_thr = std::thread([dev] { strata::prefill::warm_gemm_libraries(dev); });
        // (RDNA4's matrix-core prompt attention is the default since 148-amd: the engine says so once, at its first prompt;
        // SAGUARO_HIP_WMMA=0 turns it off.)
#if defined(_WIN32)
        // #468 #461: which HIP runtime was loaded - the bundled one beside the exe, or an AMD driver's System32 copy
        if (HMODULE h = GetModuleHandleA("amdhip64_7.dll")) {
            char path[MAX_PATH] = {};
            if (GetModuleFileNameA(h, path, MAX_PATH) > 0) {
                std::fprintf(stderr, "saguaro generate: HIP runtime %s\n", path);
                // #1261: the bundled runtime sits beside the exe, but Windows bound the import to another copy (the AMD
                // driver's, in System32, was seen with a different build): kernels of this engine can then fail
                // (hipErrorInvalidDeviceFunction in the prompt GEMMs).  Said, not changed - the import is bound before main.
                char exe[MAX_PATH] = {};
                if (GetModuleFileNameA(nullptr, exe, MAX_PATH) > 0) {
                    std::string beside(exe);
                    const size_t cut = beside.find_last_of("\\/");
                    beside = (cut == std::string::npos ? std::string() : beside.substr(0, cut + 1)) + "amdhip64_7.dll";
                    if (GetFileAttributesA(beside.c_str()) != INVALID_FILE_ATTRIBUTES &&
                        _stricmp(beside.c_str(), path) != 0) {
                        std::fprintf(stderr, "saguaro generate: WARNING: the HIP runtime in use is not the bundled one beside "
                                             "the engine (%s): if prompts fail with hipErrorInvalidDeviceFunction, tell the "
                                             "maintainers with this log (#1261)\n",
                                     beside.c_str());
                        // #461: why the bundled one lost.  Its imports (rocm_kpack.dll and the C++ runtime) must be beside the
                        // exe too; LoadLibraryEx on it with the search limited to its own folder says what is missing (126 =
                        // a dependency).  A diagnostic only: the copy it loads is released at once and nothing is forced.
                        SetLastError(0);
                        HMODULE probe = LoadLibraryExA(beside.c_str(), nullptr,
                                                       LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                        const DWORD le = probe != nullptr ? 0 : GetLastError();
                        if (probe != nullptr) FreeLibrary(probe);
                        std::fprintf(stderr, "saguaro generate: the bundled runtime beside the engine %s (GetLastError %lu)%s\n",
                                     probe != nullptr ? "loads on its own" : "does NOT load", (unsigned long) le,
                                     le == 126 ? ": a DLL it imports is missing from the engine's folder (rocm_kpack.dll, "
                                                 "msvcp140.dll, vcruntime140.dll, vcruntime140_1.dll); run START-HERE.bat "
                                                 "again (0.1.40.3 and later copy them)" : "");
                    }
                }
            }
        }
#endif
#else
        std::fprintf(stderr, "saguaro generate: GPU %d: %s, compute capability %d.%d%s\n", dev, name,
                     strata::cc_major_of(p.major), strata::cc_minor_of(p.minor),
                     strata::emulated_cc() ? " (SAGUARO_EMULATE_CC: a test mode, the card is emulated)" : "");
#if !defined(SAGUARO_HIP_GFX906) && !defined(SAGUARO_GPU_METAL)   // a CUDA toolkit mismatch; the gfx906 HIP build has no CUDART_VERSION
        {   // #542: a build whose libcudart is older than its headers (a CUDA 13 kit with a dangling libcudart.so that
            // CMake resolved to the system's CUDA 12 one) reads cudaDeviceProp shifted - silently, and slowly
            int rt = 0;
            if (cudaRuntimeGetVersion(&rt) == cudaSuccess && rt / 1000 != CUDART_VERSION / 1000)
                std::fprintf(stderr, "saguaro generate: WARNING: this engine was compiled with CUDA %d.%d headers but "
                                     "loaded a CUDA %d.%d runtime (libcudart): GPU properties can read wrong and some "
                                     "kernels go unused. Rebuild it against one toolkit (cmake -DCUDAToolkit_ROOT=<the "
                                     "toolkit>, with its libcudart.so present) (#542)\n",
                             CUDART_VERSION / 1000, CUDART_VERSION % 1000 / 10, rt / 1000, rt % 1000 / 10);
        }
#endif
#endif
        const std::string e = strata::core::device_code_error();
        if (!e.empty()) {
            std::fprintf(stderr, "saguaro generate: this engine has no code for %s (sm_%d%d): %s - rebuild it for this "
                                 "card (setup does: START-HERE.bat --setup)\n", name, p.major, p.minor, e.c_str());
            return 1;
        }
    }
    strata::core::ArenaExpertSource& arena_src = state_.arena_src.emplace();
    strata::core::ExpertSource*& srcp = state_.srcp = nullptr;
    // P124x (a): the resident tier keeps a real margin beside it (resident_policy.hpp).  `--resident-budget-gib`
    // names what the tier may pin; the shared K/V pool (the live streamed K/V and the parked conversations, one
    // budget), the turn-save captures it bounds and the host's own working set - OS, harness, and the page cache
    // the file tier reads through - have to fit in what is left.  On a 96 GB host the asked 68 GiB reached 89 GiB
    // of RSS, 2-5 GiB of swap and 100k+ major faults before the aborts (mortar, 2026-11-24); a budget that keeps
    // the margin is untouched, one that does not is cut to it, said.  SAGUARO_RESIDENT_BUDGET_CAP=0 keeps the
    // asked budget as it is (rule (a)'s knob, review N2 - (b) has SAGUARO_VRAM_RESERVE_FLOOR=0 and (c)
    // SAGUARO_PARK_SWAP_MIB=0; rule (d) has no operator knob, its switch is the recovered note itself): an
    // operator who measured the box wins.  Parsed strictly (re-review L2): only exactly "0" turns the cap
    // off - atoi read "off", "no" and every typo as 0 and silenced the rule that exists to save the box.
    static const bool resident_cap_off = [] { const char* v = std::getenv("SAGUARO_RESIDENT_BUDGET_CAP");
                                              return v != nullptr && std::string(v) == "0"; }();
    if (o.resident_budget > 0 && !resident_cap_off) {
        const uint64_t host_total = strata::platform::total_physical_memory();
        // P124e (round 12, manager card A): the margin counts the K/V the host copies COMMIT - what is
        // BACKED now plus the one growth step the elastic copies run ahead - never --max-context x slots.
        // The elastic starts (every conversation holder pinned its 32768-cell step above, before the
        // "pinned RAM for the K/V of every session" line) are the same at 262144 and 1048576, so the expert
        // tier is sized the same at both: the merged rule counted the ceiling and cut the 68 GiB asked to
        // 30.78 at 1048576 beside a 1.30 GiB start (mortar, 2026-11-27: -37 GiB of experts, +20% read time).
        // Growth past the start takes its room when it arrives (the park / ram_reclaim give-back paths); a
        // pinned-whole layout has already committed the whole context, and is counted whole by the same rule.
        const uint64_t kv_pool = strata::core::resident::committed_kv_bytes(
            strata::core::qsa_kv_host_bytes(), strata::core::qsa_kv_host_step_bytes());
        const uint64_t cap = strata::core::resident::budget_cap(host_total, kv_pool);
        if (host_total > 0 && o.resident_budget > cap) {
            if (cap == 0)
                // the tightest hosts: there is no budget that fits.  Said loudly and the asked figure kept -
                // clamping to zero would silently flip the box out of the resident mode its setup named (N2)
                std::fprintf(stderr, "saguaro generate: resident budget: this %.2f GiB host has no room for any tier beside "
                                     "its K/V pool and captures (%.2f GiB) and the host's own margin (%.2f GiB): "
                                     "--resident-budget-gib %.2f is kept as asked, but a host this full swaps every expert "
                                     "read - shrink --max-context/--batch, or give the box more RAM (P124x)\n",
                             (double) host_total / 1073741824.0,
                             (double) strata::core::resident::runtime_bytes(kv_pool) / 1073741824.0,
                             (double) strata::core::resident::host_margin_bytes(host_total) / 1073741824.0,
                             (double) o.resident_budget / 1073741824.0);
            else {
                std::fprintf(stderr, "saguaro generate: resident budget: %.2f GiB of this host's %.2f GiB are kept for the tier, "
                                     "not the %.2f GiB asked (--resident-budget-gib): the K/V pool and its captures take %.2f "
                                     "GiB beside it and the host keeps %.2f GiB for itself, its other programs and the file "
                                     "tier's page cache - a host with no margin swaps every expert read (P124x; "
                                     "SAGUARO_RESIDENT_BUDGET_CAP=0 keeps the asked budget)\n",
                             (double) cap / 1073741824.0, (double) host_total / 1073741824.0,
                             (double) o.resident_budget / 1073741824.0,
                             (double) strata::core::resident::runtime_bytes(kv_pool) / 1073741824.0,
                             (double) strata::core::resident::host_margin_bytes(host_total) / 1073741824.0);
                o.resident_budget = cap;
            }
        }
    }
    // PLAN-qfn-ram-tier-overcommit: the STOCK config's shape - no --resident-experts, no --resident-budget-gib,
    // no --mmap-experts - puts every expert in one RAM arena, and the arena's whole load IS the expert tier
    // (expert_tier_want's stock arm; the PLE decision below counts it).  The 1.3.6-rc1 gate's Paul box (31 GB
    // RAM, a P40, Qwen4-35B-A3B UD-Q4_K_XL): the 19.92 GiB arena over 20.71 GiB available - the #633 check sees
    // the arena alone fits and loads it, the K/V and the engine's own share push anon RSS to 22.4 GB and the
    // kernel OOM-killed the engine.  The rule the PLE room uses (ple_auto.hpp) is the engine's RAM rule: the
    // tier must fit MemAvailable less the committed K/V and the headroom.  So when the arena's whole load does
    // not fit that room, the engine does not over-commit: the tier shrinks to the room and the experts past it
    // read from the files - the #633 message's own advice, carried out, one line saying so.  With no room at
    // all the tier shrinks to nothing and the run takes the file tier outright (the documented low-RAM mode).
    // A reading that fails, or an arena that fits, keeps the shape as it is.
    // (Not on Metal: the Mac's arena is the streamed one the Mac setup sizes - SAGUARO_METAL_ARENA_GB, the
    // 1.3.5-rc4 Mac gate's fix counting the decode window beside the PLE table - and this fallback's resident
    // file tier is not that shape.)
#if !defined(SAGUARO_GPU_METAL)
    if (!o.mmap_experts && !o.resident_cpu_experts && o.resident_budget == 0 && o.shared_expert_arena.empty()) {
        // the headroom the resident mode the fallback runs as keeps (--resident-budget-gib's parse, above)
        uint64_t headroom = 4ull << 30;
        if (const char* v = std::getenv("SAGUARO_RESIDENT_HEADROOM_GIB"); v != nullptr && std::atof(v) >= 0.0)
            headroom = (uint64_t) (std::atof(v) * 1073741824.0);
        strata::core::detail::HostMemory hm;
        if (strata::core::detail::host_available_memory(hm)) {
            const uint64_t kv = strata::core::resident::committed_kv_bytes(
                strata::core::qsa_kv_host_bytes(), strata::core::qsa_kv_host_step_bytes());
            const uint64_t want = strata::core::detail::expert_tier_want(
                false, 0, false, strata::kernels::cpu::expert_layout().total,
                strata::kernels::cpu::expert_layout().max_blob, hm.available, hm.commit, kv, headroom);
            const uint64_t room = strata::core::detail::tier_room(hm.available, hm.commit, kv, headroom);
            if (want > 0 && want > room) {
                if (room > 0) {
                    o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
                    if (const char* v = std::getenv("SAGUARO_RESIDENT_PIN"); v != nullptr && std::string(v) == "0")
                        o.resident_pin = false;
                    o.resident_headroom = headroom;
                    o.resident_budget = room;
                    std::fprintf(stderr, "saguaro generate: the expert arena's whole load (%.2f GiB) does not fit the "
                                         "RAM this install may use: %.2f GiB available, %.2f GiB of committed K/V and "
                                         "the %.2f GiB headroom leave %.2f GiB of room (the rule the PLE room uses) - "
                                         "the run takes the resident file tier, the hottest %.2f GiB of the experts the "
                                         "GPU cache does not hold kept in RAM (--resident-budget-gib %.2f) and the "
                                         "rest read from the files\n",
                                 (double) want / 1073741824.0,
                                 (double) std::min(hm.available, hm.commit) / 1073741824.0,
                                 (double) kv / 1073741824.0, (double) headroom / 1073741824.0,
                                 (double) room / 1073741824.0, (double) room / 1073741824.0,
                                 (double) room / 1073741824.0);
                } else {
                    o.mmap_experts = true;
                    std::fprintf(stderr, "saguaro generate: the expert arena's whole load (%.2f GiB) does not fit the "
                                         "RAM this install may use and no room is left beside the %.2f GiB of "
                                         "committed K/V and the %.2f GiB headroom (the rule the PLE room uses) - the "
                                         "run takes the file tier, every expert read from the model files through the "
                                         "OS file cache (--mmap-experts), which is slower when the RAM cannot keep "
                                         "them\n",
                                 (double) want / 1073741824.0, (double) kv / 1073741824.0,
                                 (double) headroom / 1073741824.0);
                }
            }
        }
    }
#endif
    // PLAN-ple-disk-stalls item 1: --ple-io auto resolves HERE - after the K/V is pinned (its committed bytes
    // are the reserve) and after the expert tier's budget is capped above (the tier's effective bytes), before
    // the tier pins itself: the table's bytes are known (the provisional Direct open at the PLE block parsed
    // them), and the decision is the pure rule (saguaro_qfn/core/ple_auto.hpp).  ram: the table is closed and
    // reopened mapped and locked (the --ple-io ram path); direct: the row cache is the choice's, unless
    // --ple-row-cache was given (then the options' stand, and the provisional open already carries it).  The
    // one line says the choice and why.  An explicit --ple-io never comes here, and neither does a box the
    // rule cannot read (unknown keeps direct, said).  The same rows come back either way: the mode moves where
    // the bytes are read from, never what they are.
    if (o.ple_io == "auto" && ple_table.is_open()) {
        strata::core::pleauto::Facts pf;
        pf.row_bytes = ple_table.row_bytes();
        pf.table_bytes = ple_table.rows() * (uint64_t) pf.row_bytes;
        strata::core::detail::HostMemory hm;
        // (the same reading the pressure monitor's takes: MemAvailable under the cgroup limits, and on
        // Windows the commit capacity beside it)
        const bool hm_ok = strata::core::detail::host_available_memory(hm);
        if (hm_ok) pf.available = std::min(hm.available, hm.commit);
        // PLAN-ple-auto-oom / PLAN-ple-auto-oom2: the decision counts the host RAM the engine's expert RAM WILL
        // take for this config, not 0 - the tier is sized AFTER this decision, and it takes the RAM the PLE table
        // already holds (the table's pages, unlocked when its lock failed, are reclaimable: MemAvailable still
        // counts them).  ONE function (expert_source.hpp's expert_tier_want) gives the figure for every config
        // shape, the tier's own sizing sharing it, so the log line's "less the X GiB expert tier" is the real
        // number: the named budget (--resident-budget-gib, capped above); the what-fits clamp when the resident
        // mode is on and no budget was given (the rc1 gate's Paul box: counted 0 there, the 10.73 GiB table chose
        // ram on 19.96 GiB available, the tier pinned over it and the kernel OOM-killed the engine); or - the
        // STOCK config's shape, no resident flag and no --mmap-experts (rc2's Paul box, same kill: anon-rss
        // 21.99 GB) - the expert ARENA's whole load, every expert in one RAM arena (the layout's bytes plus one
        // blob of slack, the figure ArenaExpertSource::open's #633 check uses); --mmap-experts with no budget
        // claims nothing up front (the file cache is the tier).  The rule (memory: context-wins-over-caches):
        // K/V first, then the caches; the PLE table in RAM is a cache - it never pushes the process over the
        // machine's RAM.  The auto tier's own bytes are not known here (the GPU cache fills below), so the figure
        // counted is the most it can take; an unreadable RAM keeps the want at 0, as before.
        // PLAN-qfn-ram-tier-overcommit: the K/V is counted first now - the what-fits arm of expert_tier_want
        // yields the tier's room to it (the PLE room rule, turned around), so the figure counted is the size
        // the auto tier really takes.
        pf.kv = strata::core::resident::committed_kv_bytes(strata::core::qsa_kv_host_bytes(),
                                                           strata::core::qsa_kv_host_step_bytes());
        pf.tier = strata::core::detail::expert_tier_want(
            o.resident_cpu_experts, o.resident_budget, o.mmap_experts,
            strata::kernels::cpu::expert_layout().total, strata::kernels::cpu::expert_layout().max_blob,
            hm.available, hm.commit, pf.kv, o.resident_headroom);
#if defined(SAGUARO_GPU_METAL)
        // Metal: the decode window's arena / mapped pack lands after this choice (1.3.5-rc4 Mac gate: ram chosen on 16.9 GiB,
        // then the 14.4 GB arena -> killed); counted with the tier, so the line's "expert tier" shows it.
        pf.tier += strata::core::model_step().ple_auto_window_bytes();
#endif
        const auto ch = strata::core::pleauto::decide(pf);
        std::fprintf(stderr, "saguaro generate: --ple-io auto: %s\n", ch.why.c_str());
        const uint64_t want_cache = o.ple_row_cache_explicit ? (uint64_t) std::max<int64_t>(o.ple_row_cache, 0)
                                                             : ch.row_cache;
        const bool reopen_ram = ch.ram && ple_table.mode() != strata::kernels::PleIo::Mmap;
        const bool reopen_cache = !ch.ram &&
            (ple_table.mode() != strata::kernels::PleIo::Direct ||
             want_cache != (uint64_t) std::max<int64_t>(o.ple_row_cache, 0));
        // the provisional open's own options, rebuilt for a mode and a cache: the choice's now (the downgrade
        // below rebuilds them with the mode flipped - one builder, so the keepalive rule is said once)
        const auto rebuild = [&](bool ram, uint64_t cache_rows) {
            strata::kernels::PleIoOptions pio;
            pio.mode = ram ? strata::kernels::PleIo::Mmap : strata::kernels::PleIo::Direct;
            pio.lock = ram;
            pio.max_inflight = (uint32_t) o.ple_inflight;
            pio.cache_rows = cache_rows;
            pio.io_thread = !o.ple_sync_submit;
            const char* ka = std::getenv("SAGUARO_SSD_KEEPALIVE");
            const char* kw = std::getenv("SAGUARO_SSD_KEEPALIVE_WINDOW");
            pio.keepalive_ms = ka != nullptr && *ka ? std::clamp(std::atof(ka), 0.0, 10000.0) : 100.0;
            pio.keepalive_window_s = kw != nullptr && *kw ? std::clamp(std::atof(kw), 1.0, 86400.0) : 60.0;
            if (pio.mode != strata::kernels::PleIo::Direct || !pio.io_thread) pio.keepalive_ms = 0;
            return pio;
        };
        if (reopen_ram || reopen_cache) {
            const auto pio = rebuild(ch.ram, want_cache);
            const auto tr0 = Clock::now();
            ple_table.close();
            if (!ple_table.open(o.ple_gguf, err, pio)) {
                std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                return 1;
            }
            if (ch.ram)
                std::fprintf(stderr, "saguaro generate: PLE table %s (--ple-io ram) in %.1f s\n",
                             ple_table.locked() ? "locked in RAM" : "loaded (not locked)",
                             std::chrono::duration<double>(Clock::now() - tr0).count());
        }
        // PLAN-ple-auto-oom / PLAN-ple-auto-oom2: the mlock failure also downgrades.  A table that could not be
        // locked and leaves the process without room for what comes NEXT is pushing it over the machine's RAM -
        // the pages are faulted in and the lock failed (mlock's ENOMEM on a full machine; the 1.3.5-rc1 gate's
        // Paul box: the table loaded unlocked, 9 s later the kernel OOM-killed the engine).  The rc2 gate's box
        // showed the old gate's hole: the table's pages are the shard's file-backed ones (reclaimable, so
        // MemAvailable still counts them - the 10.73 GiB table left ~19 GiB "available", over the plan's 4 GiB
        // margin) and `left` alone over the margin did not fire the downgrade; the expert RAM the decision
        // counted - the stock config's arena: every expert in one anonymous, driver-registered load - then took
        // what was left and the kernel killed the engine (anon-rss 21.99 GB) with the table's cache still held.
        // The table's bytes are already faulted in, so what `left` must still hold is the tier the decision
        // counted beside the table, the committed K/V and the margin; under that sum the table gives way.  A PLE
        // table in RAM is a cache (memory: context-wins-over-caches), so downgrade it to direct: reopen it with
        // the rule's own row cache for the RAM left, and say the line.  An explicit --ple-io never comes here -
        // the user's choice stands.
        if (ch.ram && !ple_table.locked()) {
            strata::core::detail::HostMemory hm2;
            if (strata::core::detail::host_available_memory(hm2)) {
                const uint64_t left = std::min(hm2.available, hm2.commit);
                const uint64_t need = strata::core::hostram::detail::sat_add(
                    strata::core::hostram::detail::sat_add(pf.tier, pf.kv), strata::core::hostram::kReserveBytes);
                if (left < need) {
                    pf.available = left;
                    const auto ch2 = strata::core::pleauto::decide(pf);   // the tier's share no longer fits: direct
                    const uint64_t down_cache =
                        o.ple_row_cache_explicit ? (uint64_t) std::max<int64_t>(o.ple_row_cache, 0) : ch2.row_cache;
                    const auto pio2 = rebuild(false, down_cache);
                    ple_table.close();
                    if (!ple_table.open(o.ple_gguf, err, pio2)) {
                        std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                        return 1;
                    }
                    std::fprintf(stderr, "saguaro generate: --ple-io auto: PLE table downgraded to direct: the table "
                                         "could not be locked and %.2f GiB are left, under the %.2f GiB the expert tier "
                                         "and the plan's margin need (%s)\n",
                                 (double) left / 1073741824.0,
                                 (double) need / 1073741824.0, ch2.why.c_str());
                }
            }
        }
    }
    if (o.mmap_experts) {
        // FileExpertSource maps the pack's experts.bin: a canonical pack has it; a native (IQ) pack has it when
        // built with `tools/iq_pack.py --experts-bin` (the per-layer blob sizes of its layout, PR #121).  The low-RAM
        // mode: the experts come from the file through the OS cache instead of a pinned copy in RAM, for a PC whose
        // GPU holds most of them but whose RAM cannot hold them all.
        // CS-T: a native pack without experts.bin maps the model's GGUF shards instead (native_experts.txt's spans,
        // checked against the files first) - no 30-77 GB copy of the experts on the disk
        src.set_gguf(o.native_preset);
        if (const char* v = std::getenv("SAGUARO_FETCH_THREADS"); v != nullptr && std::atoi(v) > 0)
            src.set_fetch_threads(std::atoi(v));
        if (!src.open(o.pack, g.n_layers, g.n_expert, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        // CS-T (basalt PR 1781): the SSD page budget and the give-back flag - the mapped file's pages are capped
        // (least recently used experts give theirs back and are read from the file on their next use) and/or handed
        // back to the file itself when the engine stops using an expert.  Both default to off.
        const int64_t ssd_cache_mib = std::max<int64_t>(0, o.ssd_expert_cache_mib);
        const int64_t ssd_headroom_mib = std::max<int64_t>(0, o.ssd_expert_cache_headroom_mib);
        src.set_ssd_expert_cache((uint64_t) ssd_cache_mib << 20, (uint64_t) ssd_headroom_mib << 20);
        if (ssd_cache_mib > 0 || ssd_headroom_mib > 0)
            std::fprintf(stderr, "saguaro generate: SSD expert cache: budget %lld MiB, headroom %lld MiB\n",
                         (long long) ssd_cache_mib, (long long) ssd_headroom_mib);
        src.set_drop_expert_pages(o.drop_expert_pages);
        if (o.drop_expert_pages)
            std::fprintf(stderr, "saguaro generate: expert file pages are given back on release (--drop-expert-pages)\n");
        std::fprintf(stderr, "saguaro generate: experts via mmap (--mmap-experts; %s)\n",
                     src.gguf_mode() ? "the GGUF shards in place, no experts.bin" : "the A/B arm of R2.1");
        // #286: with a RAM budget the hottest experts live in it, and the rest are read from the drive unbuffered
        // when the file cache could not keep them beside the budget anyway (a 32 GB PC) - the mapped reads' page
        // faults are small requests on the critical path, and their pages take the RAM the budget was sized for
        // #773: without a RAM budget there is no RAM copy and the file cache IS the expert tier (measured on a
        // 32 GB, 2 x 16 GB rig: forcing unbuffered reads there re-read 163-629 GB from the drive and halved the
        // speed), so SAGUARO_UNBUFFERED_LOAD=1 is not honoured in that mode
        if (o.resident_budget > 0) {
            std::string why;
            const bool ub = src.set_unbuffered(o.resident_budget, why);
            std::fprintf(stderr, "saguaro generate: the file tier reads %s (%s)\n",
                         ub ? "unbuffered" : "through the file cache", why.c_str());
        } else if (const char* env = std::getenv("SAGUARO_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0' &&
                   env[0] != '0') {
            std::fprintf(stderr, "saguaro generate: the file tier reads through the file cache (SAGUARO_UNBUFFERED_LOAD=%s "
                                 "ignored: without --resident-budget-gib the file cache holds the experts)\n", env);
        }
#if defined(_WIN32)
        // the GPU cache's fill and the RAM copy read unbuffered even so: through the mapping their pages sat in the
        // working set beside the copy (end_startup_unbuffered below, once the copy is built).  Windows, experts.bin
        if (o.resident_cpu_experts && !src.unbuffered()) {
            std::string why;
            if (src.begin_startup_unbuffered(why))
                std::fprintf(stderr, "saguaro generate: the GPU cache's fill and the RAM copy read unbuffered (%s)\n",
                             why.c_str());
            else if (why.find("SAGUARO_STARTUP_UNBUFFERED") == std::string::npos)
                std::fprintf(stderr, "saguaro generate: the GPU cache's fill and the RAM copy read through the mapping "
                                     "(%s)\n", why.c_str());
        }
#endif
        // Linux I/O path: whole-blob preads instead of page faults, and the predicted experts of the next layers read
        // ahead on I/O threads while the current layer computes (see FileExpertSource::set_io_prefetch).  0.2.0: on by
        // default on Linux, with the decode gate (SAGUARO_IO_PF_GATE) and zero-copy page-cached experts
        // (SAGUARO_COLD_OVERLAP=4); SAGUARO_IO_PREFETCH=0 / SAGUARO_IO_PF_GATE=0 / SAGUARO_COLD_OVERLAP=0 turn them off.
        // io prefetch + the gate: the GGUF read in place and (0.2.1) an experts.bin pack; zero-copy only for the GGUF in place
        const char* io_pf_env = std::getenv("SAGUARO_IO_PREFETCH");
        const bool io_pf_default = (io_pf_env == nullptr || io_pf_env[0] == '\0') && src.linux_io_defaults();
#if defined(__linux__)
        if ((io_pf_env == nullptr || io_pf_env[0] == '\0') && !io_pf_default && !src.linux_file_defaults() && !src.unbuffered())
            std::fprintf(stderr, "saguaro generate: file tier (experts.bin): io prefetch stays off by default here: the page cache has room "
                                 "for %.0f%% of the experts (it helps from 55%%: 32 GB-class RAM, decode +20..34%% measured); "
                                 "SAGUARO_IO_PREFETCH=1 turns it on anyway\n", src.cache_room_ratio() * 100.0);
#endif
        if (io_pf_default || (io_pf_env != nullptr && std::atoi(io_pf_env) != 0)) {
            const char* th = std::getenv("SAGUARO_IO_PF_THREADS");
            src.set_io_prefetch(true, th != nullptr ? std::atoi(th) : 0);
            if (src.io_prefetch() && io_pf_default) {
                const char* cv = std::getenv("SAGUARO_COLD_OVERLAP");
                std::fprintf(stderr, "saguaro generate: file tier (Linux defaults, %s): page-cached experts "
                                     "computed from the mapping (SAGUARO_COLD_OVERLAP=%s), io prefetch with whole-blob preads on %s I/O threads, "
                                     "the decode's read-ahead %s; off: SAGUARO_COLD_OVERLAP=0, SAGUARO_IO_PREFETCH=0, "
                                     "SAGUARO_IO_PF_GATE=0\n",
                             src.linux_file_defaults() ? "the GGUF read in place" : "experts.bin: its pages are read from the mapping as they are",
                             cv != nullptr && cv[0] != '\0' ? cv : (src.linux_file_defaults() ? "4" : "0"), th != nullptr ? th : "8",
                             src.gate_on() ? "only while the page cache has room for it and it pays (SAGUARO_IO_PF_GATE=1)"
                                           : "always (SAGUARO_IO_PF_GATE=0)");
            } else if (src.io_prefetch())
                std::fprintf(stderr, "saguaro generate: file tier io prefetch ON (SAGUARO_IO_PREFETCH=1): whole-blob preads, "
                                     "the layer's uncached experts and the predicted ones read by %s I/O threads (SAGUARO_IO_PF_THREADS, default 8)%s\n",
                             th != nullptr ? th : "8", src.gate_on() ? "; the decode's read-ahead gated (SAGUARO_IO_PF_GATE=0: always)" : "");
            if (src.io_prefetch() && src.io_sched())
                std::fprintf(stderr, "saguaro generate: io prefetch scheduling ON (SAGUARO_IO_PF_SCHED=1): a deadline per read, "
                                     "confidence admission (SAGUARO_IO_PF_MINCONF), a per-window byte budget (SAGUARO_IO_PF_BUDGET_MB / _FRAC)\n");
            if (!src.io_prefetch() && !io_pf_default)
                std::fprintf(stderr, "saguaro generate: SAGUARO_IO_PREFETCH=1 is not available here (Linux mapped file tier "
                                     "only, not with unbuffered reads); the file tier reads as before\n");
            if (src.io_prefetch()) {   // recommend, never force: the engine runs as asked
                const char* st = std::getenv("SAGUARO_IO_PF_STAGE");
                if (st != nullptr && std::atoi(st) != 0)
                    std::fprintf(stderr, "saguaro generate: note: SAGUARO_IO_PF_STAGE=1 (staging) measured faster only on a 32 GB-class "
                                         "box (+25%% on an RTX 3060, 32 GB); it was slower at 16 GB and on an iGPU (docs/DETAILS.md, file tier I/O)\n");
#if defined(SAGUARO_USE_HIP)
                int igpu_dev = 0;
                cudaDeviceProp igpu_p{};
                if (cudaGetDevice(&igpu_dev) == cudaSuccess && cudaGetDeviceProperties(&igpu_p, igpu_dev) == cudaSuccess &&
                    igpu_p.integrated != 0 && o.adapt_every > 0 && o.adapt_swaps > 0)
                    std::fprintf(stderr, "saguaro generate: WARNING: SAGUARO_IO_PREFETCH=1 with the adaptive tier on an AMD iGPU (%s): "
                                         "GPU resets were seen with this combination under memory pressure (Radeon 780M); "
                                         "--adapt-every 100000 avoided them. Continuing as asked.\n", igpu_p.gcnArchName);
                else
                    (void) cudaGetLastError();
#endif
            }
        } else if (const char* sv = std::getenv("SAGUARO_IO_STATS"); sv != nullptr && std::atoi(sv) != 0) {
            src.set_io_stats(true);
        }
        srcp = &src;
    } else {
        arena_src.set_gguf(o.native_preset);   // plan v0.3 P6: a native pack may take its experts from shard 1
        // Under WDDM (Windows, WSL2), a multi-GPU run (a layer split, or remote experts) starts with at most 8 GiB of
        // mapped host pages: pinning all of it into two contexts leaves WDDM refusing every later allocation -
        // measured on the 5080 + 3090 rig: cudaMemGetInfo and the next cudaMalloc fail.  Unregistered layers remain
        // in the resident arena; their streamed experts go through the pinned staging ring.  A Linux driver has no
        // such limit, so there the whole arena is pinned (#253).  SAGUARO_ARENA_PIN_GIB overrides both ways.
        const int pin_env = strata::core::arena_pin_cap_gib();   // -1 unset, -2 "auto" (#243, Windows sliced pin)
        const bool pin_wddm_cap = pin_env < 0 && (o.expert_cache_remote[0] > 0 || multi_gpu) && under_wddm();
        const uint64_t pin_limit = pin_env >= 0 ? (uint64_t) pin_env << 30 : pin_wddm_cap ? (8ull << 30) : 0;
        if (pin_env >= 0)
            std::fprintf(stderr, "saguaro generate: SAGUARO_ARENA_PIN_GIB=%d: %s\n", pin_env,
                         pin_env == 0 ? "the whole expert arena is pinned" : "the expert arena's pinning is capped");
        else if (pin_wddm_cap)
            std::fprintf(stderr, "saguaro generate: multi-GPU under WDDM: at most 8 GiB of the expert arena is pinned "
                                 "(SAGUARO_ARENA_PIN_GIB changes it)\n");
        // ---- SAGUARO_PIN_BY_NEED=1 (default off: the prefix pinning above, byte-identical).  WDDM does not let the
        // pin grow past ~RAM/2, and the prefix spends it on layers 0-31 whatever the GPU holds: layers 32-47 stay 100 %
        // CPU while ~10 GiB of pinned blobs sit in GPU-resident experts no DMA ever reads.  Pinning is registered
        // BEFORE the arena's pages are touched (pinned.cu), so the set must be chosen here, before arena_src.open: the
        // profile is already read, and the GPU cache's size - opened much later - is ESTIMATED from the same free-VRAM
        // reading its auto sizing uses (the weights, session and drafter are loaded by now, host registration takes no
        // VRAM): the first R ranked pairs are taken as GPU-resident, and the rest (then the unranked pairs, in layer
        // order) are what the arena pins, hottest first, until the driver refuses.  R is under-estimated a little
        // (x0.98): a resident pair pinned by mistake costs a few MiB, a hot non-resident one skipped costs DMA.
        // SAGUARO_PIN_BY_NEED_SKIP=<n> forces R.  Single GPU, profile given, no helper caches only.
        std::vector<std::pair<int32_t, int32_t>> pin_cand;   // the non-resident estimate, by decreasing rank, then the resident one
        size_t pin_nonres = 0;                               // (how many of them are the non-resident estimate)
        if (const char* pn = std::getenv("SAGUARO_PIN_BY_NEED"); pn != nullptr && pn[0] != '\0' && pn[0] != '0') {
            const char* off_why = profile.empty() ? "it needs --expert-profile (the ranking)"
                                : multi_gpu || o.peer_device >= 1 ? "not with a layer split or a peer GPU"
                                : std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                              [](int n) { return n > 0; }) ? "not with helper caches on other GPUs"
                                : nullptr;
            if (off_why != nullptr) {
                std::fprintf(stderr, "saguaro generate: pin by need: off (%s); the prefix pinning stays\n", off_why);
            } else {
                const auto& pl = strata::kernels::cpu::expert_layout();
                size_t skip = profile.size();
                if (const char* sk = std::getenv("SAGUARO_PIN_BY_NEED_SKIP"); sk != nullptr && sk[0] != '\0') {
                    skip = std::min<size_t>(profile.size(), (size_t) std::max<long long>(std::atoll(sk), 0));
                } else {
                    // the bytes the GPU cache will hold: --expert-cache N slots of the largest blob, or what auto sizing
                    // finds free (the same reserve terms as "expert cache auto" below, without its small-card rescue,
                    // which only ever grants MORE slots)
                    uint64_t cap_bytes;
                    if (o.expert_cache > 0) {
                        cap_bytes = (uint64_t) o.expert_cache * pl.max_blob;
                    } else {
                        const int64_t pf_mib = (o.prefill_chunk > 0 && !pf_borrow) ? 160 + (o.prefill_chunk * 680) / 1024 : 0;
                        int64_t mtp_b = (!o.mtp.empty() && native_head.loaded())
                                            ? (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab) : 0;
#if defined(SAGUARO_HAVE_DFLASH2)
                        if (use_df2 && native_head.loaded()) mtp_b += (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab) + (48 << 20);   // DFlash2's own draft head and logits
                        if (use_dm) mtp_b += (int64_t) strata::core::DmtpDrafter::kTail * n_vocab * 4 + (8 << 20);   // DMTP's draft logits
#endif
                        if (stages.empty())
                            for (const auto& d : slot_mtp) mtp_b += (int64_t) d->bind_bytes(native_head.row_bytes(), n_vocab);
                        const int64_t pipe_b = o.pipeline_windows <= 0 ? 0
                            : (kPipeWindowMib << 20) + (o.pipeline_windows >= 2 ? 2 * (int64_t) strata::exec::gdn_snapshot_bytes(split_search_state, ss) : 0);
                        const int64_t room = (int64_t) strata::core::device_free_bytes() -
                                             ((((int64_t) o.vram_reserve_mib + pf_mib) << 20) + mtp_b + pipe_b);
                        cap_bytes = room > 0 ? (uint64_t) room : 0;
                    }
                    cap_bytes = cap_bytes / 100 * 98;
                    uint64_t used = 0;
                    skip = 0;
                    for (const auto& pr : profile) {
                        const uint64_t b = pl.native ? (pl.blob_bytes(pr.first) + 255) / 256 * 256 : (uint64_t) pl.max_blob;
                        if (used + b > cap_bytes) break;
                        used += b;
                        ++skip;
                    }
                }
                std::vector<uint8_t> seen((size_t) (g.n_layers * g.n_expert), 0);
                for (const auto& pr : profile)
                    if (pr.first >= 0 && pr.first < g.n_layers && pr.second >= 0 && pr.second < g.n_expert)
                        seen[(size_t) (pr.first * g.n_expert + pr.second)] = 1;
                pin_cand.assign(profile.begin() + (long) skip, profile.end());
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (!seen[(size_t) (l * g.n_expert + e)]) pin_cand.emplace_back((int32_t) l, (int32_t) e);
                pin_nonres = pin_cand.size();   // (the report counts these)
                // what the cap leaves over goes to the pairs taken as GPU-resident (last in line): the adaptive tier
                // swaps them out as the conversation moves, and the prompt read streams whatever is not resident then
                pin_cand.insert(pin_cand.end(), profile.begin(), profile.begin() + (long) skip);
                std::fprintf(stderr, "saguaro generate: pin by need: %zu of the %zu ranked pairs taken as GPU-resident "
                                     "(SAGUARO_PIN_BY_NEED_SKIP=<n> sets it), %zu candidates to pin\n",
                             skip, profile.size(), pin_nonres);
                arena_src.set_pin_priority(pin_cand, pin_nonres);
            }
        }
        // The arena pins until the OS refuses; on Windows that leaves no page-locked memory for the small buffers the
        // engine allocates after it (the verify window's staging: "mapped staging allocation failed", exit 1).  Keep a
        // reserve while the arena pins and hand it back after (pin_budget.hpp).
        strata::core::pin_reserve_take();
        if (!numa_layer_nodes.empty()) arena_src.set_numa_layer_nodes(numa_layer_nodes);
        // SAGUARO_PARALLEL_LOAD: a layer split across NUMA nodes fills each layer's experts from its card's node
        if (strata::core::parallel_load_mode() == 1 && !stages.empty() && strata::platform::numa_node_count() > 1) {
            auto node_of = [](int dev) {
                char bus[32] = {0};
                return cudaDeviceGetPCIBusId(bus, sizeof bus, dev) == cudaSuccess ? strata::platform::numa_node_of_pci(bus) : -1;
            };
            std::vector<int> nodes((size_t) g.n_layers, node_of(0));
            for (const auto& st : stages)
                for (int64_t l = st->lb; l < st->le && l < g.n_layers; ++l) nodes[(size_t) l] = node_of(st->dev);
            if (std::find(nodes.begin(), nodes.end(), -1) == nodes.end()) arena_src.set_load_layer_nodes(std::move(nodes));
        }
        const bool arena_ok = arena_src.open(o.pack, g.n_layers, g.n_expert, /*threads=*/6, err, pin_limit,
                                             o.shared_expert_arena);
        strata::core::pin_note_arena(arena_src.pinned_arena_bytes());
        strata::core::pin_sim_report("after the expert arena");
        strata::core::pin_reserve_release_soft();
        if (!arena_ok) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        if (!pin_cand.empty()) {
            const auto& pl = strata::kernels::cpu::expert_layout();
            uint64_t cand_b = 0, pin_b = 0;
            for (size_t ci = 0; ci < pin_nonres; ++ci) {
                const auto& pr = pin_cand[ci];
                const uint64_t b = pl.blob_bytes(pr.first);
                cand_b += b;
                if (arena_src.pinned(pr.first, pr.second)) pin_b += b;
            }
            int64_t pcie_layers = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) pcie_layers += arena_src.pcie_layer(l) ? 1 : 0;
            std::fprintf(stderr, "saguaro generate: pin by need: %zu ranges, %.2f GiB pinned, %.1f %% of the non-resident "
                                 "experts (%lld of %lld layers have a PCIe share)\n",
                         arena_src.pin_ranges(), (double) pin_b / 1073741824.0,
                         cand_b > 0 ? 100.0 * (double) pin_b / (double) cand_b : 0.0, (long long) pcie_layers,
                         (long long) g.n_layers);
        }
        if (!arena_src.ram_warning().empty())   // #633: said before the load's numbers, which it explains
            std::fprintf(stderr, "saguaro generate: WARNING: %s\n", arena_src.ram_warning().c_str());
        std::fprintf(stderr, "saguaro generate: expert arena: %s\n", arena_src.note().c_str());
        std::fprintf(stderr, "saguaro generate: loaded %.2f GiB at %.2f GiB/s\n",
                     (double) strata::kernels::cpu::expert_layout().total / (1024.0 * 1024 * 1024),
                     arena_src.load_gib_per_second());
        // A rate under ~0.2 GiB/s is not the hardware.  Task Scheduler / service contexts throttle this
        // read+fill about 24x (measured 0.05 vs 1.42 GiB/s for the same binary, args and cache state; the
        // scheduler's defaults - Below normal priority and a least-privilege token - were the only
        // difference between the runs).  Say so instead of letting the user blame the disk; see
        // docs/DETAILS.md, "Running it at startup (Task Scheduler)".
#ifdef _WIN32   // a Windows launch context; elsewhere a load this slow is the disk
        if (arena_src.load_gib_per_second() > 0.0 && arena_src.load_gib_per_second() < 0.2) {
            std::fprintf(stderr,
                         "saguaro generate: hint: ~24x below what this hardware streams from a normal "
                         "launch. If Saguaro is started by Task Scheduler or a service, register the task "
                         "with Priority 4 (Normal) and 'Run with highest privileges' - the scheduler's "
                         "defaults (Below normal + a least-privilege token) throttle the load. See "
                         "docs/DETAILS.md ('Running it at startup').\n");
        }
#endif
        srcp = &arena_src;
        if (o.drop_expert_pages)
            std::fprintf(stderr, "saguaro generate: WARNING: --drop-expert-pages needs --mmap-experts or "
                                 "--resident-experts: the arena path reads each expert once\n");
    }
#if defined(__linux__)
    // 0.1.43.1: on by default (SAGUARO_ADAPT_CALLBACK_WARMUP=0 turns it off).  Linux threads inherit the creator's CPU mask, and
    // the host pins itself to one CPU later; a callback thread the driver creates lazily after that would run on the
    // host's CPU and fight the host's spin-wait (985 us instead of 4 us per callback, #1964 #1975).  Windows CPU Sets are
    // per thread and not inherited.
    if (const char* e = std::getenv("SAGUARO_ADAPT_CALLBACK_WARMUP"); !(e && e[0] == '0')) {
        // The driver creates its host-callback thread lazily. Create it before ExpertPool pins this thread.
        if (cudaLaunchHostFunc(nullptr, [](void*) {}, nullptr) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "saguaro generate: could not warm up the GPU host-callback thread (continuing)\n");
        } else {
            std::fprintf(stderr, "saguaro generate: GPU host-callback thread started before host-core pinning\n");
        }
    }
#endif
    if (o.pool_measure)
        o.pool_affinity = measure_pool_affinity(srcp, o.pool_workers, !o.no_host_worker, o.pool_tasks);
    strata::kernels::cpu::ExpertPool& pool = state_.pool.emplace(o.pool_workers, /*pin=*/true, /*host_works=*/!o.no_host_worker,
                                        o.pool_affinity, o.pool_tasks);
    std::fprintf(stderr, "saguaro generate: CPU pool tasks/phase: %d%s, participating threads: %d\n",
                 o.pool_tasks ? o.pool_tasks : 3 * (pool.workers() + (pool.host_works() ? 1 : 0)),
                 o.pool_tasks ? " (capped by rows)" : " (automatic)",
                 pool.workers() + (pool.host_works() ? 1 : 0));
    if (pool.plan_limit()[0] != '\0' && !pool.explicit_cores())   // the default count: what it was bounded by (a configured count is never changed; --pool-cores has its own line below)
        std::fprintf(stderr, "saguaro generate: CPU pool: %d workers by default (%d physical cores, %d logical processors; bounded by %s)\n",
                     pool.workers(), pool.plan_cores(), pool.plan_logical(), pool.plan_limit());
    if (srcp == &arena_src && strata::kernels::cpu::active_numa_split().on && !strata::kernels::cpu::active_numa_split().test)
        std::fprintf(stderr, "saguaro generate: NUMA split on, but this model's experts come from the arena path: memory is "
                             "not placed per node (known limitation)\n");
    // kv-priority (Ken 12-07, RULE memory: context-wins-over-caches): a K/V host copy that cannot pin for lack of
    // RAM asks HERE first, and it takes from the EVICTABLE consumers in order of cheapest to refetch - never by
    // refusing while a cache could still give way.  The PLE row cache is a pure cache (its rows re-read from the
    // table on demand, no state to keep), so it hands its bytes back first; the resident expert tier then covers the
    // rest from its coldest end (as DS4's take-from-experts does in VRAM), down to its floor.  A conversation is only
    // parked when neither is enough.  The card must be quiet before the tier trims: a trimmed expert must not be
    // mid-DMA out of the complement (the PLE shrink is host-side and needs no quiet).
    strata::core::set_host_relief([srcp, pt = &ple_table](uint64_t bytes) -> uint64_t {
        if (bytes == 0) return 0;
        static std::mutex one;   // (two growths at once: the caches give to one at a time; never held over a wait for a card)
        uint64_t got = 0;
        {   // paul-oom-140b6: first the park pool's idle blocks - freed parks' 16 MiB segments kept mapped for the next
            // park (up to SAGUARO_PARK_POOL_MIB, 8 GiB): RAM nobody holds, which only the pressure tick trimmed before
            // round 2: counted as the RAM `available` really gained across the trim (measured_give) - a claim
            // the host never saw must not stand in for the tier's give
            const auto before = strata::core::available_host_bytes();
            const strata::core::IdleHostGiven idle = strata::core::give_idle_host_ram((size_t) bytes);
            const size_t pooled = idle.total();
            if (pooled > 0) {
                const uint64_t real = strata::core::host_grow::measured_give(
                        before, strata::core::available_host_bytes(), pooled);
                got += real;
                std::fprintf(stderr, "saguaro: KV streaming: the park pool gives %.2f GiB of idle blocks back to a growing "
                                     "conversation's K/V, the held turn captures %.2f, the untaken pre-reads %.2f (%.2f GiB of "
                                     "RAM came back)\n", (double) idle.pool / 1073741824.0,
                             (double) idle.captures / 1073741824.0, (double) idle.pre_reads / 1073741824.0,
                             (double) real / 1073741824.0);
            }
            if (got >= bytes) return got;
        }
        {   // cheapest to refetch first: the PLE row cache (a cache, not the table - the rows it drops are re-read)
            const std::lock_guard<std::mutex> lk(one);
            constexpr uint64_t kPLEFloorRows = 65536;   // the cache keeps serving, small (RAM pressure stage 3's floor)
            const uint64_t cap = pt->row_cache_rows();
            const uint64_t rb = pt->row_bytes();
            if (cap > kPLEFloorRows && rb > 0) {
                const uint64_t want_rows = (bytes - got + rb - 1) / rb;   // the rows that would free the rest
                const uint64_t next = std::max<uint64_t>(kPLEFloorRows, cap > want_rows ? cap - want_rows : 0);
                if (next < cap && pt->shrink_row_cache(next)) {
                    const uint64_t now = pt->row_cache_rows();
                    got += (cap - now) * rb;
                    std::fprintf(stderr, "saguaro: KV streaming: the PLE row cache gives %.2f MiB back to a growing "
                                         "conversation's K/V (%llu -> %llu rows; its rows re-read from the table)\n",
                                 (double) ((cap - now) * rb) / 1048576.0, (unsigned long long) cap,
                                 (unsigned long long) now);
                }
            }
        }
        if (got >= bytes) return got;
        const uint64_t rest = bytes - got;
        if (srcp != nullptr) {
            int ndev = 0;
            if (cudaGetDeviceCount(&ndev) == cudaSuccess)
                for (int d = 0; d < ndev; ++d) {
                    const strata::core::OnDevice on(d);
                    if (strata::core::device_sync() == cudaErrorNotReady) return got;   // (refused: the card may read it)
                    (void) cudaGetLastError();
                }
            const std::lock_guard<std::mutex> lk(one);
            got += srcp->relieve_ram(rest);
        }
        return got;
    });
    state_.host_relief_scope.emplace();   // seam (unit 1d): clears the hook when the engine goes, as main()'s guard did
    if (pool.is_hybrid() && pool.affinity() != strata::kernels::cpu::PoolAffinity::All) {
        const char* aff_str = pool.affinity() == strata::kernels::cpu::PoolAffinity::PCores ? "p-cores" :
                              pool.affinity() == strata::kernels::cpu::PoolAffinity::All ? "all" : "auto";
        std::fprintf(stderr, "saguaro generate: hybrid CPU detected (%d P-cores / %d threads, %d E-cores), pool workers: %d, affinity: %s\n",
                     pool.p_cores(), pool.p_threads(), pool.e_cores(), pool.workers(), aff_str);
    }
    {   // where the threads run (--host-core)
        const strata::kernels::cpu::CpuTopology ht = strata::kernels::cpu::detect_cpu_topology(true, o.pool_affinity);
        // the pool's own order, not a fresh detection's: SAGUARO_NUMA_SPLIT interleaves the sockets
        const std::vector<int>& wc = pool.worker_cores();
        std::string on;
        for (int i = 0; i < pool.workers() && i < (int) wc.size(); ++i)
            on += (i > 0 ? "," : "") + std::to_string(wc[(size_t) i]);
        std::fprintf(stderr, "saguaro generate: %d pool workers on logical processors %s, the host thread on %d%s "
                             "(--host-core %s)\n", pool.workers(), on.c_str(), ht.host_core,
                     pool.host_works() ? " (draining too)" : "",
                     strata::kernels::cpu::host_core_setting() == strata::kernels::cpu::HostCore::Last      ? "last"
                     : strata::kernels::cpu::host_core_setting() == strata::kernels::cpu::HostCore::Sibling ? "sibling"
                                                                                                             : "first");
        // the same facts in plain words, and whether each worker has a physical core of its own
        std::fprintf(stderr, "saguaro generate: %s\n", pool.placement_line().c_str());
        // --aux-cpus: the plan, now the workers' CPUs are known; the threads that exist already (the CUDA driver's) move
        // now when it is on, the ones created later pin themselves (saguaro_qfn/platform/aux_cpus.hpp)
        const size_t nw = std::min<size_t>((size_t) pool.workers(), wc.size());
        std::fprintf(stderr, "%s\n",
                     strata::aux_cpus::set_topology(ht.host_core, std::vector<int>(wc.begin(), wc.begin() + (long) nw)).c_str());
    }
    if (o.no_ple_prefetch) strata::kernels::ple_prefetch_enable(false);
    // ---- R4's slot storage.  Allocated AFTER the weights and the session, so `cudaMemGetInfo` inside `open`
    // sees the memory this process actually has left rather than the card's idle figure - and refuses with both
    // numbers if the slots do not fit, instead of handing back a cache smaller than it was asked for.
    // (decided BEFORE the cache is sized: a fall-back backs the context state whole - 1.2 GiB at 1M context on a
    // single P40 - and the auto size counted that VRAM as free, so the cache overshot and backed off by a quarter)
    // P124e (round 4, manager card test): the VRAM follow rule (qsa_set_vram_elastic) made the sessions' context-scaled
    // device state - page tables, pooled indexer keys, the block-score scratch, the RoPE tables - VMM ranges backed
    // for one start step each.  A conversation that grows past it takes new chunks, and on a card the expert cache
    // has filled, the room can only come from the cache: the serve loop's give path (SAGUARO_ELASTIC_SLOTS_GIVE),
    // which needs the cache in VMM.  Where that cannot run, back the context state whole NOW (the free-VRAM figure
    // the cache then sizes from is today's, and so is every number the card test compares).
    // P124e (round 5, manager card): round 4 also required the RAM-arena expert tier (srcp == &arena_src), and the
    // card's own rig cannot have it: --resident-budget-gib implies --mmap-experts (the argument parse sets it), so
    // on MORTAR - the acceptance rig - the rule ALWAYS fell back to backing --max-context whole: that is the
    // ~3.4 GiB the card measured between 262144 and 1048576 (and the reason 262144 cost more than round 3's carve).
    // The arena was never actually needed: the give evicts the cache's COLDEST resident experts, and an evicted
    // expert answers from wherever the source keeps it - the mapped file tier is exactly the mode where the file
    // answers (blob_stable/prefetch are the same interface), as they do for every cache miss already.  Any expert
    // source can feed the relief; only the OTHER guards (below) genuinely stop the give.
    bool vram_follow_on = strata::core::qsa_vram_follow_active();
    const bool vram_follow_give =
        vram_follow_on && srcp != nullptr && o.adapt_async == 0 && !o.prefill_head_alias && o.peer_device < 0 &&
        !o.vram_elastic && !remote_caches;
    if (vram_follow_on && !vram_follow_give) {
        const char* why = srcp == nullptr ? "there is no expert source to read evicted experts from"
                        : o.adapt_async ? "--adapt-async is on"
                        : o.prefill_head_alias ? "--prefill-head-alias is on"
                        : o.peer_device >= 0 ? "--peer-device is on"
                        : o.vram_elastic ? "--vram-elastic owns the cache's segments"
                                         : "a helper cache is on another GPU";
        std::fprintf(stderr, "saguaro generate: VRAM follows use: FELL BACK on CUDA%d (%s): the expert cache gives no "
                             "room, backing the context's device state whole for --max-context %lld now, as before P124e\n",
                     primary_device, why, (long long) o.max_context);
        auto back_whole = [&](strata::core::SessionState& u, int dev) {
            const strata::core::OnDevice on(dev);
            if (!strata::core::qsa_scores_back_whole(u.scores_elastic, o.max_context)) return false;
            for (int64_t j = 0; u.qsa_states != nullptr && j < u.qsa_alloc; ++j)
                if (!strata::core::qsa_follow_back_whole(u.qsa_states[u.qsa_ord0 + j])) return false;
            return u.host_follow == nullptr || strata::core::qsa_follow_back_whole(*u.host_follow);
        };
        bool ok = back_whole(ss, primary_device);
        for (auto& st : stages) ok = ok && back_whole(st->ss, st->dev);
        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            const int dev = k == 0 ? primary_device : stages[k - 1]->dev;
            for (auto& u : bslot_ss[k]) ok = ok && back_whole(*u, dev);
        }
        if (!ok) {
            std::fprintf(stderr, "saguaro generate: the context's device state does not fit in VRAM%s\n",
                         vram_free_note().c_str());
            return 1;
        }
        vram_follow_on = false;   // (the load's numbers and the fits are today's from here: nothing trails)
        strata::core::qsa_vram_follow_off();
    } else if (vram_follow_on) {
        strata::core::ExpertCache::set_vmm(true);   // the caches (this card and the stages') give chunks through it
        std::fprintf(stderr, "saguaro generate: VRAM follows use: ENGAGED on CUDA%d (%s): the sessions' context device "
                             "state (page tables, the indexer's keys, the selection scratch, the RoPE tables) holds "
                             "%llu MiB at load and grows with each conversation past --max-context's start\n",
                     primary_device, strata::core::vmm_reason(primary_device),
                     (unsigned long long)
                         ((strata::core::qsa_follow_backed_bytes() + strata::core::qsa_scores_backed_bytes(ss.scores_elastic)) >> 20));
    } else {
        // P124e (round 5, manager card): the ONE line saying whether the elastic VRAM path is engaged or fell back
        // is said even when the rule never reached the decision above - with the condition that stopped it.
        const char* why = strata::core::qsa_vram_follow_wanted()
                              ? "no streamed session state exists to follow (nothing was made elastic at build time)"
                              : strata::core::qsa_vram_follow_why();
        std::fprintf(stderr, "saguaro generate: VRAM follows use: OFF on CUDA%d (%s): the sessions' context device "
                             "state is carved whole for --max-context %lld, as before P124e\n",
                     primary_device, why, (long long) o.max_context);
    }
    // p3-binding-probe (PLAN-p3-binding-probe item 6 part 1 step 3; ref/ARCH-saguaro.md 5.5, ref/SPEC-saguaro.md
    // PERF-7, ref/DECISIONS.md D-025, ref/P3-BREAKDOWN.md Q11): the K/V binding probe runs once per device at load and
    // says its one line - which binding (remap / pointer_table / copy) this device's conversation K/V rows will use,
    // and why.  The probe (saguaro::mem::binding_probe) gathers the device's facts, reads the compiled per-backend/OS
    // verdict (P2.5's REPORT-vmm-remap.md - unmeasured until it lands, so nothing remaps yet), runs the 10-iteration
    // self-test only where remap is possible, and chooses.  Nothing consumes the choice yet (p3-conv-owned-kv binds the
    // rows to it); this is the probe the plan asks for, one line per device.
    {
        int n_bind_dev = 1;
        if (cudaGetDeviceCount(&n_bind_dev) != cudaSuccess || n_bind_dev < 1) n_bind_dev = 1;
        (void) cudaGetLastError();
        for (int d = 0; d < n_bind_dev; ++d) {
            const saguaro::mem::BindingProbe bp = saguaro::mem::binding_probe(d);
            std::fprintf(stderr, "saguaro generate: binding CUDA%d: %s (%s)\n", d,
                         saguaro::mem::binding_name(bp.binding), bp.why);
        }
    }
    mem_mark("the weights, the session and the drafter");
    // (the load-time VRAM report - the map's R90 obs half, P4 split's M3 - moved verbatim to
    //  saguaro_qfn/obs/vram_report.hpp: the block's comment + body are the moved text, dedented four columns to
    //  the free function's body, and the call stands where the block stood - after this mem_mark, before
    //  the expert cache sizes itself from the same free figure.)
    strata::obs::vram_report();
    strata::core::ExpertCache& xcache = state_.xcache.emplace();
    // THE HEAD BEFORE THE CACHE: the native head and the logits are allocated above, before the expert arena (#620)
    // MU-7 (ref/DESIGN-metal-unify.md P4 item 4): the backend's own residency owns the experts - the decode window
    // reads them from its own arena - so the shared host does no expert-cache sizing for it.  Setting the count to 0
    // here is exactly the --expert-cache 0 shape (auto_cache false, the cache never opened below), the well-tested
    // "no cache" path.  CUDA/HIP never set the declaration, so their cache sizes exactly as before; the Metal build
    // sets it when its step declares own residency (REPORT-mu-7-host-no-carve.md), and today's Metal build - which
    // does not set it yet - keeps the 1500-slot cap inside the auto sizing, as before.
    if (spec.weights_mapped_own_residency)
        o.expert_cache = 0;
    const bool& auto_cache = state_.auto_cache = o.expert_cache < 0;
    bool& reserve_adapted = state_.reserve_adapted = false;   // #496: the auto sizing lowered the reserve so a small card's cache fits
    int64_t auto_after_b = 0;       // what the auto sizing kept free for after the cache beside the reserve (prompt path, draft head)
    // --pipeline-windows: what it allocates on CUDA0 after the cache (see kPipeWindowMib)
    const int64_t pipe_first = o.pipeline_windows <= 0 ? 0
        : (kPipeWindowMib << 20) + (o.pipeline_windows >= 2 ? 2 * (int64_t) strata::exec::gdn_snapshot_bytes(split_search_state, ss) : 0);
    if (pipe_first > 0)
        std::fprintf(stderr, "saguaro generate: --pipeline-windows %d: %lld MiB of CUDA0 kept out of the expert cache "
                             "(the second verifier%s)\n", o.pipeline_windows, (long long) (pipe_first >> 20),
                     o.pipeline_windows >= 2 ? ", the GDN snapshots" : "");
    // The MiB the prompt path's OWN buffers (no loan) take, which the cache sizing leaves out.  0.1.39's rule is
    // 160 + chunk * 680 / 1024 (~16 GiB at 24576 against ~2.4 GiB really allocated); SAGUARO_OWNED_PRICE=exact prices the
    // real allocation instead (Prefill::bytes_needed_owned: 2 MiB pages, the ring in one piece, as PR #796 measured)
    // and gives that cache the difference.  A recommendation to try, so it is not the default.
    auto owned_prefill_mib = [&]() -> int64_t {
        if (!(o.prefill_chunk > 0 && !pf_borrow)) return 0;
        static const bool exact = [] { const char* v = std::getenv("SAGUARO_OWNED_PRICE"); return v != nullptr && std::string(v) == "exact"; }();
        if (!exact) return 160 + (o.prefill_chunk * 680) / 1024;
        const int64_t mib = ((int64_t) strata::prefill::Prefill::bytes_needed_owned(g, ss, o.prefill_chunk, srcp != nullptr) + (1 << 20) - 1) >> 20;
        std::fprintf(stderr, "saguaro generate: SAGUARO_OWNED_PRICE=exact: the prompt path's own buffers for a %lld-token chunk: %lld MiB (the 0.1.39 rule: %lld MiB)\n",
                     (long long) o.prefill_chunk, (long long) mib, (long long) (160 + (o.prefill_chunk * 680) / 1024));
        return mib + 64;   // a margin for the allocator
    };
    // S3 (a): `prefill_mib` and `mtp_bind` hoisted out of the auto branch, same expressions and order, so the
    // residency report (SAGUARO_QFN_RESIDENCY, below) can price an explicit --expert-cache too.
    const int64_t prefill_mib = owned_prefill_mib();
    // the draft layer's head and logits are allocated when it binds, after this: 0.1.27's CJK subset made them
    // ~110-180 MiB larger, and out of the reserve they left 16 GB cards below the stall line (#199)
    int64_t mtp_bind = (!o.mtp.empty() && native_head.loaded())
                           ? (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab)
                           : (mtp_first && last_st->head.loaded()) ? (int64_t) mtp.bind_bytes(last_st->head.row_bytes(), n_vocab) : 0;
    // (with a layer split the slot drafters bind on the last stage, whose cache is sized from what is free there)
    if (stages.empty())
        for (const auto& d : slot_mtp)
            mtp_bind += (int64_t) d->bind_bytes(native_head.row_bytes(), n_vocab);
#if defined(SAGUARO_HAVE_DFLASH2)
    if (use_df2 && native_head.loaded()) mtp_bind += (int64_t) mtp.bind_bytes(native_head.row_bytes(), n_vocab) + (48 << 20);   // DFlash2's own draft head and logits, bound after this
    if (use_dm) mtp_bind += (int64_t) strata::core::DmtpDrafter::kTail * n_vocab * 4 + (8 << 20);   // DMTP's draft logits
#endif
    if (o.expert_cache < 0) {
        size_t free_b = 0, total_b = 0;
        free_b = strata::core::device_free_bytes(); (void) total_b;
        if (free_b == 0 && o.prefill_head_alias) {
            (void) cudaGetLastError();
            free_b = strata::core::device_free_bytes();
        }
#if defined(SAGUARO_USE_HIP) && !defined(_WIN32)
        {   // An integrated GPU's "free VRAM" is system RAM (the BIOS carve-out plus the GTT pool, nearly all of the RAM when the kernel was told
            // ttm.pages_limit), and the cache copies experts into that same RAM on top of the arena: sized from the pool alone it can ask for
            // more than the OS has left, and the OOM killer takes the engine or the desktop.  So the AUTO size counts that RAM once: the
            // cache gets at most what the OS reports available less a reserve for the desktop (include/saguaro_qfn/core/uma_cache.hpp).
            // A recommendation: --expert-cache N is kept as asked, SAGUARO_UMA_RESERVE_GIB=0 gives the old sizing.
            cudaDeviceProp up{};
            int ud = 0;
            strata::core::detail::HostMemory uh{};
            if (cudaGetDevice(&ud) == cudaSuccess && cudaGetDeviceProperties(&up, ud) == cudaSuccess && up.integrated &&
                strata::core::detail::host_available_memory(uh)) {
                const uint64_t reserve = strata::core::uma_desktop_reserve_bytes(strata::platform::total_physical_memory());
                const uint64_t room = strata::core::uma_cache_room_bytes((uint64_t) uh.available, reserve);
                if (reserve > 0 && room < (uint64_t) free_b) {
                    std::fprintf(stderr, "saguaro generate: expert cache auto: this GPU shares system RAM: %.2f GiB free on the GPU, but the OS has "
                                         "%.2f GiB available; %.2f GiB stay for the desktop, so the cache is sized from %.2f GiB "
                                         "(SAGUARO_UMA_RESERVE_GIB changes the reserve, --expert-cache N sets the cache)\n",
                                 (double) free_b / 1073741824.0, (double) uh.available / 1073741824.0,
                                 (double) reserve / 1073741824.0, (double) room / 1073741824.0);
                    free_b = (size_t) room;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
#endif
        // Plan v0.3 P5: the batched prompt path's chunk buffers are allocated later, so they are reserved here -
        // under WDDM an over-subscribed allocation does not fail, it pages to system memory and crawls.
        // (with borrowing - the default with a profile - the prompt path lends cache slots instead; `pf_borrow` is
        // the predicate a local `borrow` was here, hoisted above so both cache-size branches read the same one)
        // #1376: under WDDM the free figure read here runs high, and what is allocated after the cache (the verify
        // windows, the prompt path) comes out of the reserve.  0.1.40 ended a 20 GB RX 7900 XT with 2,170 MiB free
        // (its write-back check cut the cache); 0.1.40.2 passed that check with the default 700 MiB and ended with
        // 323 MiB, where Windows paged and decode fell from 52 to 21-25 tok/s.  --vram-reserve-mib 2600 fixed it.  So on
        // Windows HIP an auto cache on a card of 16 GB (15 GiB and up, #1709) keeps a floor of kWddmAutoReserveMib.  CUDA on Windows is
        // left as it was: the same 0.1.40 / 0.1.40.2 pair on an RTX 5070 ended with the same slots and free VRAM, and a
        // floor there would only cost 16 GB+ NVIDIA cards ~1.8 GiB of cache.  A reserve given on the command line is
        // kept as it is; a smaller card keeps its own sizing (#496 lowers the reserve further when the cache would not
        // fit); and this is said, never silent.  The cache size changes no output bit.
        constexpr int kWddmAutoReserveMib = 2560;
        if (!o.vram_reserve_given && o.vram_reserve_mib < kWddmAutoReserveMib) {
#if defined(_WIN32) && defined(SAGUARO_USE_HIP)
            size_t fb_now = 0, tb_now = 0;
            // #1709: a 16 GB card (RX 9070 XT, 7800 XT) reports 15.9 GiB, just under 16: the floor is for 15 GiB and up
            if (cudaMemGetInfo(&fb_now, &tb_now) == cudaSuccess && tb_now >= (15ull << 30)) {
                std::fprintf(stderr, "saguaro generate: expert cache auto: Windows keeps %d MiB free after the cache on a card "
                                     "this size (the default %d MiB left 323 MiB on a 20 GB card and Windows paged, #1376); "
                                     "--vram-reserve-mib N sets it\n", kWddmAutoReserveMib, o.vram_reserve_mib);
                o.vram_reserve_mib = kWddmAutoReserveMib;
            }
#endif
        }
        // P124x (b): the same paging shape on Linux/ROCm, and the same lesson as #1376: the reserve the cache is
        // sized against is spent by what the engine allocates after the cache (the window captures, the per-slot
        // MTP heads, the driver's slack), and the engine's own #2065 line - kVramSafeMib, the "LOW:" the stall
        // report prints - was a label with nothing sizing against it.  The mortar box kept the given 700 MiB,
        // reached 416-432 MiB free at request start ten of its eleven aborts, and the driver paged GPU memory into
        // a host RAM the expert tier had already filled.  On auto sizing, a ROCm DISCRETE card of 15 GiB and up
        // (the #1709 figure) keeps at least the floor plus the measured slack (vram_policy.hpp); an integrated
        // APU is left alone - its "total VRAM" is a window into system RAM (GTT), the #1709 threshold was measured
        // on discrete cards, and the UMA block above sizes for that different shape (review N3).  A bigger reserve
        // is kept as it is, a given one included - a reserve this side of the floor is what ended the engine, so
        // this floor, unlike #496's, does not step back for `--vram-reserve-mib` below it.  Its own knob
        // (re-review M1): SAGUARO_VRAM_RESERVE_FLOOR=0 skips the floor and keeps the reserve as it was given
        // (or the default), for an operator who stays on auto sizing but measured a smaller reserve to fit.
        // What it promises is what the CACHE is sized against here: on a card too full for even the smallest
        // working cache at the floored reserve, #496's lowering below may still take the reserve toward
        // kSmallReserveMib - said in its own line, never silently (re-review L1).  The cache size changes no
        // output bit.  Linux/HIP only (re-review L3): the first cut ran the card probe on CUDA builds too,
        // where the floor never raises - it asked the card for two figures and cleared a pending
        // cudaGetLastError() for nothing.  Windows keeps kWddmAutoReserveMib above (the #1376 path), CUDA's
        // free figure measures honest with the same reserve (#1376's A/B arm), and vram_policy_test still
        // drives the header's CUDA/Windows arms directly.
#if defined(SAGUARO_USE_HIP) && !defined(_WIN32)
        {
            const char* floor_env = std::getenv("SAGUARO_VRAM_RESERVE_FLOOR");
            const bool floor_on = floor_env == nullptr || std::string(floor_env) != "0";
            const int asked = o.vram_reserve_mib;
            int floored = asked;
            if (floor_on) {
                size_t fb_now = 0, tb_now = 0;
                const uint64_t total_vram = cudaMemGetInfo(&fb_now, &tb_now) == cudaSuccess ? tb_now : 0;
                cudaDeviceProp rsv_p{};
                int rsv_dev = 0;
                const bool rsv_integrated = cudaGetDevice(&rsv_dev) == cudaSuccess &&
                                            cudaGetDeviceProperties(&rsv_p, rsv_dev) == cudaSuccess && rsv_p.integrated != 0;
                (void) cudaGetLastError();
                floored = strata::core::vram::hip_auto_reserve_mib(true, false, rsv_integrated, total_vram, asked);
            }
            if (floored > asked) {
                std::fprintf(stderr, "saguaro generate: expert cache auto: the reserve stays at least %d MiB on this ROCm "
                                     "card, not the %d MiB %s: the window captures and the drafter's heads take about half "
                                     "of it after the cache, and below the 512 MiB paging line the driver pages GPU memory "
                                     "to a full host RAM and windows never finish (#2065, P124x); --expert-cache N sizes "
                                     "the cache by hand, SAGUARO_VRAM_RESERVE_FLOOR=0 keeps the reserve as asked, and a "
                                     "card too full for any working cache at it may still see the #496 line lower it\n",
                             floored, asked, o.vram_reserve_given ? "it was asked for" : "it is the default");
                o.vram_reserve_mib = floored;
            }
        }
#endif
        // (prefill_mib and mtp_bind: hoisted above, just before this branch - S3 (a))
        const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first;
        const int64_t blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        int64_t slots = ((int64_t) free_b - reserve) / blob;
        // #9449: the cap is unconditional now - one slot per (layer, expert) pair, a loaded profile's
        // pairs when there is one (cap_auto_cache_slots in expert_cache.hpp); it used to apply only with a profile.
        slots = strata::core::cap_auto_cache_slots(slots, profile.size(), g.n_layers, g.n_expert);
        // PR #19's second copies (hc_p40 / qkv_packed, packed by NativeDense::load above): free_b
        // above already lost them, so `slots` below the cap means they shrank this cache under every expert - the
        // experts that fall out are read from elsewhere and the text can change with their rounding.  The default
        // is kept only when the cache still reaches its cap with them; otherwise they are given back and the
        // cache is sized as if they had never been packed ("on" on either setting forces them; an explicit
        // --expert-cache N is the operator's own sizing and keeps them as loaded).
        if (native_dense.second_copy_default() && native_dense.second_copy_bytes() > 0) {
            const int64_t cap = strata::core::cap_auto_cache_slots(std::numeric_limits<int64_t>::max(),
                                                                   profile.size(), g.n_layers, g.n_expert);
            if (slots < cap) {
                const uint64_t freed = native_dense.second_copy_bytes();
                native_dense.release_second_copies();
                size_t free_b2 = 0, total_b2 = 0;
                if (cudaMemGetInfo(&free_b2, &total_b2) == cudaSuccess) free_b = free_b2;
                slots = ((int64_t) free_b - reserve) / blob;
                slots = strata::core::cap_auto_cache_slots(slots, profile.size(), g.n_layers, g.n_expert);
                std::fprintf(stderr, "saguaro generate: hc_p40 / qkv_packed off by default: their %llu MiB "
                                     "of packed second copies would leave the expert cache below every expert (%lld of %lld "
                                     "slots); the experts that fall out of the cache are read elsewhere and the text can "
                                     "change - hc_p40 = \"on\" / qkv_packed = \"on\" forces them on\n",
                             (unsigned long long) (freed >> 20), (long long) slots, (long long) cap);
            }
        }
#if defined(SAGUARO_GPU_METAL)
        // Metal: the decode window reads its experts from its own arena (metal/src/engine/window.cpp), and the device copies the shared host
        // code makes - this cache included - are given back before the arena is sized.  An auto cache of everything that is "free" (14.56 GiB on
        // a 32 GB Mac) only held the memory the arena and the prompt buffers need, left 85 MiB free at the first request, and was touched
        // again after it was given back.  1500 slots is the cache the identity gates run with; --expert-cache N sets another.
        constexpr int64_t kMetalAutoCacheSlots = 1500;
        if (slots > kMetalAutoCacheSlots) {
            std::fprintf(stderr, "saguaro generate: expert cache auto: %d slots, not %lld: on a Mac the engine reads its experts from its own arena and "
                                 "this cache would only hold memory the arena and the prompt buffers need (--expert-cache N sets it)\n",
                         (int) kMetalAutoCacheSlots, (long long) slots);
            slots = kMetalAutoCacheSlots;
        }
#endif
        o.expert_cache = (int) std::max<int64_t>(slots, 0);
        auto_after_b = (prefill_mib << 20) + mtp_bind;
        std::fprintf(stderr, "saguaro generate: expert cache auto: %.2f GiB free, %d MiB reserved (+%lld MiB for the "
                             "draft head) -> %d slots\n",
                     (double) free_b / 1073741824.0, o.vram_reserve_mib, (long long) (mtp_bind >> 20), o.expert_cache);
#if defined(SAGUARO_USE_HIP) && !defined(_WIN32)
        // An APU's "VRAM" is system RAM: the device-free figure above counts the whole GPU-addressable pool and does not
        // subtract ordinary CPU allocations (the host expert arena), so a cache sized from it alone can ask the OOM killer
        // for nearly all RAM (PR #895). A warning, not a cap: the cache stays as asked, and --expert-cache N chooses.
        {
            cudaDeviceProp apu_prop{};
            int apu_dev = 0;
            strata::core::detail::HostMemory hm{};
            if (cudaGetDevice(&apu_dev) == cudaSuccess && cudaGetDeviceProperties(&apu_prop, apu_dev) == cudaSuccess &&
                apu_prop.integrated && strata::core::detail::host_available_memory(hm)) {
                const int64_t host_headroom = (int64_t) strata::core::uma_desktop_reserve_bytes(strata::platform::total_physical_memory());   // the OS, the desktop and request-time CPU work
                const int64_t cache_b = (int64_t) o.expert_cache * blob;
                if (cache_b > (int64_t) hm.available - host_headroom)
                    std::fprintf(stderr, "saguaro generate: WARNING: this GPU shares system RAM, and the cache above (%.2f GiB) is "
                                         "more than the host memory available now (%.2f GiB) less 4 GiB for the OS: the system may "
                                         "run out of memory; --expert-cache N sets the cache by hand\n",
                                 (double) cache_b / 1073741824.0, (double) hm.available / 1073741824.0);
            }
        }
#endif
        // #496: the verify window cannot start without a cache (#174), and a cache too small to lend the prompt path
        // a 256-token chunk's buffers (plus the 128 slots a loan leaves; one slot without --prefill) makes it
        // allocate its own on top - more than the reserve.  When the default reserve leaves less than that (a 6 GB
        // card), the reserve shrinks to what leaves exactly that cache, down to kSmallReserveMib: what is allocated
        // after the cache - the prompt path's own part, the verify buffers, the draft head - comes out of the reserve,
        // and below ~550 MiB a card ends with less than the 256 MiB the serve check calls LOW (IQ3_XXS, 32K, a 300 MiB
        // reserve: 5 MiB left), so the cache gets no more than it needs, and the serve check says so plainly when it
        // ends LOW (`reserve_adapted`).  A reserve given on the command line is kept - except when it leaves the
        // tier no slot at all (reserve-small-card, 12-09's RTX 3070): serve's verify needs the profile-filled VRAM
        // expert tier (verify.cpp's Verifier::init), so the start would exit 1 with the cache empty; then the
        // reserve shrinks to what leaves the working cache (vram_policy.hpp's reserve_fit, the engine's own floor),
        // said in one line naming --vram-reserve-mib and the number that fits - the cache's size changes no output
        // bit, so the tokens do not move.  No slot at all even at the floor: the start stops, saying what is short
        // and what makes room.  A card the default reserve leaves that much is sized as before.
        constexpr int kSmallReserveMib = 300;
        const int64_t min_slots = (o.prefill_chunk > 0 && pf_borrow)
            ? ((int64_t) strata::prefill::Prefill::bytes_needed(g, ss, 256) + blob - 1) / blob + 128 : 1;
        const bool starved = o.expert_cache == 0;   // (the reserve left the tier no slot: serve's verify would end it)
        if (o.expert_cache < min_slots && (starved || !o.vram_reserve_given) && o.vram_reserve_mib > kSmallReserveMib) {
            const auto fit = strata::core::vram::reserve_fit((int64_t) free_b, prefill_mib, mtp_bind + pipe_first,
                                                             min_slots, blob, o.vram_reserve_mib, kSmallReserveMib);
            if (fit.reserve_mib >= 0) {
                int64_t s2 = fit.slots;
                if (!profile.empty()) s2 = std::min<int64_t>(s2, (int64_t) profile.size());
                if (o.vram_reserve_given) {
                    std::fprintf(stderr, "saguaro generate: expert cache auto: --vram-reserve-mib %d leaves no slot "
                                         "for the expert cache on this card (a working cache needs %lld): "
                                         "--vram-reserve-mib %lld instead -> %lld slots\n",
                                 o.vram_reserve_mib, (long long) min_slots, (long long) fit.reserve_mib,
                                 (long long) s2);
                } else {
                    std::fprintf(stderr, "saguaro generate: expert cache auto: the %d MiB reserve leaves too few slots on "
                                         "this card (a working cache needs %lld): a %d MiB reserve instead -> %lld slots\n",
                                 o.vram_reserve_mib, (long long) min_slots, (int) fit.reserve_mib, (long long) s2);
                }
                o.vram_reserve_mib = (int) fit.reserve_mib;
                o.expert_cache = (int) s2;
                reserve_adapted = true;
            }
        }
        if (o.expert_cache == 0) {
            // what is short, and what makes room: the numbers a small card picks from
            const int64_t at_reserve = o.vram_reserve_given ? o.vram_reserve_mib
                                                            : std::min(o.vram_reserve_mib, kSmallReserveMib);
            const int64_t need_b = (((int64_t) at_reserve + prefill_mib) << 20) + mtp_bind + pipe_first + min_slots * blob;
            const int64_t short_mib = std::max<int64_t>(1, (need_b - (int64_t) free_b + (1 << 20) - 1) >> 20);
            const int64_t session_mib =
                (int64_t) (strata::core::session_bytes(g, o.max_context, K, 0, g.n_layers) >> 20);
            const std::string reserve_tip =
                o.vram_reserve_given && o.vram_reserve_mib > kSmallReserveMib
                    ? ", a smaller --vram-reserve-mib (" + std::to_string(o.vram_reserve_mib) + " now; " +
                          std::to_string(kSmallReserveMib) + " is enough on a small card)"
                    : std::string();
            std::fprintf(stderr, "saguaro generate: no VRAM is left for the expert cache: it needs at least %lld slots "
                                 "(%lld MiB), about %lld MiB more than this card has free. To make room: a smaller "
                                 "--max-context (the session, mostly its KV cache, takes %lld MiB at %lld tokens), "
                                 "--kv q4_0, the English draft subset (setup --draft-vocab en; the draft head takes "
                                 "%lld MiB now)%s, images on the CPU, or close other programs that use the GPU\n",
                         (long long) min_slots, (long long) ((min_slots * blob) >> 20), (long long) short_mib,
                         (long long) session_mib, (long long) o.max_context, (long long) (mtp_bind >> 20),
                         reserve_tip.c_str());
        }
    } else if (multi_gpu && o.expert_cache > 0) {
        // an explicit cache size leaves room for the prompt path's buffers and the reserve, or the first prompt
        // fails with "device buffers ... do not fit" (with borrowing - the default with a profile - the path lends
        // slots instead and `prefill_mib` is 0, so only the reserve is checked)
        size_t free_b = 0, total_b = 0;
        free_b = strata::core::device_free_bytes(); (void) total_b;
        const int64_t prefill_mib = owned_prefill_mib();
        const int64_t reserve = (((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + pipe_first;
        const int64_t fit = std::max<int64_t>(((int64_t) free_b - reserve) / (int64_t) strata::kernels::cpu::expert_layout().max_blob, 0);
        if (o.expert_cache > fit) {
            // a WARNING that names the knob: the user asked for this size, and gets fewer slots
            std::fprintf(stderr, "saguaro generate: WARNING: layer split: --expert-cache %d leaves no room for the "
                                 "prompt path's buffers (%lld MiB) and the %d MiB reserve on CUDA0: %lld slots instead "
                                 "(a smaller --vram-reserve-mib leaves more of them)\n", o.expert_cache,
                         (long long) prefill_mib, o.vram_reserve_mib, (long long) fit);
            o.expert_cache = (int) fit;
        }
    }
    // plan v0.3 P6: a native pack's blobs differ per layer, so the same VRAM holds more experts than slots of
    // the largest blob would. The shared cache below sizes slots in profile order.
    // #369: that list does not match --expert-cache-per-layer. A range is layer * quota + n, so a size cut for
    // one layer can land in another layer's slot. Every expert in a layer is one size, so the per-layer list is
    // `quota` copies of that layer's own blob, in layer order. `--expert-cache N` stays the budget of N largest
    // blobs, and the quota is however many copies of every layer fit in it.
    std::vector<int64_t> sized_slots;
    uint64_t per_layer_bytes = 0;
    if (native_pack && o.expert_cache > 0 && o.expert_cache_per_layer) {
        const size_t free_b = strata::core::device_free_bytes();   // the same reading the shared-cache sizing uses
        const auto& lay = strata::kernels::cpu::expert_layout();
        const int asked = o.expert_cache;
        const uint64_t budget = (uint64_t) asked * lay.max_blob;
        // PLAN-p40-slot-budget-order step 2: the same reserve the auto sizing keeps above (vram_reserve + the prompt
        // path's own buffers + the drafter's heads + the pipeline's first window), not the reserve alone - growing
        // past the auto size with less would take the room those need after the cache
        const size_t keep_free = (size_t) ((((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first);
        size_t free_room = free_b > keep_free ? free_b - keep_free : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        uint64_t sum = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            sum += (uint64_t) strata::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l), slot_guard);
        int64_t q = sum > 0 ? (int64_t) (cap / sum) : 0;
        if (q > g.n_expert) q = g.n_expert;
        if (q > 0) {
            per_layer_bytes = sum;
            sized_slots.reserve((size_t) q * (size_t) g.n_layers);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const int64_t b = (int64_t) lay.blob_bytes(l);
                for (int64_t s = 0; s < q; ++s) sized_slots.push_back(b);
            }
            o.expert_cache = (int) sized_slots.size();
            std::fprintf(stderr, "saguaro generate: per-layer slots use each layer's blob: %d uniform slots "
                                 "(%.2f GiB) -> %d slots, %lld per layer (%.2f GiB)\n",
                         asked, (double) budget / 1073741824.0, o.expert_cache, (long long) q,
                         (double) ((uint64_t) q * per_layer_bytes) / 1073741824.0);
        }
    } else if (native_pack && o.expert_cache > 0 && !profile.empty()) {
        size_t free_b = 0, total_b = 0;
        free_b = strata::core::device_free_bytes(); (void) total_b;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // what the uniform sizing granted, in the 256-byte slots the loop below counts: the blob formats of 1280 / 2560
        // rows are whole multiples of 256 already; an NVFP4 blob's 16-byte scale tail is not, and the unrounded budget
        // held one slot fewer than asked (--expert-cache 1: none)
        const uint64_t budget = (uint64_t) o.expert_cache * ((lay.max_blob + 255) / 256 * 256);
        uint64_t used = 0;
        // PLAN-p40-slot-budget-order step 2: the same reserve the auto sizing keeps above (vram_reserve + the prompt
        // path's own buffers + the drafter's heads + the pipeline's first window), not the reserve alone - this is
        // the branch that grew Paul's cache past the auto size (8681 -> 9581 slots), and the room it kept was short
        // by prefill_mib and mtp_bind: what is allocated after the cache - the verify windows' graphs, the drafter's
        // heads - came out of it
        const size_t keep_free = (size_t) ((((int64_t) o.vram_reserve_mib + prefill_mib) << 20) + mtp_bind + pipe_first);
        size_t free_room = free_b > keep_free ? free_b - keep_free : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        for (const auto& pr : profile) {
            const uint64_t b = (uint64_t) strata::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(pr.first), slot_guard);
            if (used + b > cap) break;
            used += b;
            sized_slots.push_back((int64_t) lay.blob_bytes(pr.first));
        }
        // #831: the sized-slots loop walks the profile's pairs, so the profile's length is the ceiling; an explicit
        // --expert-cache above it used to be cut with no word.  A warning only (what is allocated does not change).
        if (!auto_cache && o.expert_cache > 0 && sized_slots.size() == profile.size() && (size_t) o.expert_cache > profile.size())
            std::fprintf(stderr, "saguaro generate: WARNING: --expert-cache %d is more than the %zu pairs of the profile %s: "
                                 "%zu slots (the profile is the ceiling on a native pack; a profile that ranks every "
                                 "(layer, expert) pair lifts it - tools/make_profile.py)\n", o.expert_cache,
                         profile.size(), o.expert_profile.c_str(), profile.size());
        o.expert_cache = (int) sized_slots.size();
    }
    // S3 (a), opt-in (SAGUARO_QFN_RESIDENCY=1, default off): where the card's VRAM went at this sizing, priced
    // IN EXPERT SLOTS - the survey's question (ref/SURVEY-single-card-20261203.md): is the 16 GB spent on
    // anything that could go (scratch, staging, the K/V at short contexts), and what does the slot granularity
    // cost.  The arithmetic lives in residency_report.hpp and is CPU-tested (tests/core/residency_report_test);
    // this only feeds it.  Report lines, never a decision: the sizing above stands exactly as it was.
    if (const char* rz = std::getenv("SAGUARO_QFN_RESIDENCY"); rz != nullptr && std::atoi(rz) != 0) {
        strata::core::ResidencyReport rr;
        rr.free_mib = (long long) (strata::core::device_free_bytes() >> 20);
        rr.reserve_mib = o.vram_reserve_mib;
        rr.prefill_mib = (long long) prefill_mib;
        rr.mtp_mib = (long long) (mtp_bind >> 20);
        rr.pipe_mib = (long long) (pipe_first >> 20);
        rr.session_mib = (long long) (strata::core::session_bytes(g, o.max_context, K, 0, g.n_layers) >> 20);
        const auto& rl = strata::kernels::cpu::expert_layout();
        rr.blob_bytes = (long long) rl.max_blob;
        if (rl.native) {   // a native pack's blobs differ per layer: name the smallest against the uniform slot
            uint64_t mn = rl.max_blob;
            for (int64_t l = 0; l < g.n_layers; ++l) mn = std::min<uint64_t>(mn, rl.blob_bytes(l));
            if (mn < rl.max_blob) rr.blob_min_bytes = (long long) mn;
        }
        if (!sized_slots.empty()) {
            long long rbytes = 0;
            for (const int64_t s : sized_slots) rbytes += strata::core::ExpertCache::slot_stride(s, slot_guard);
            rr.cache_bytes = rbytes;
        }
        rr.n_layers = g.n_layers;
        rr.slots = o.expert_cache;
        for (const auto& s : rr.lines()) std::fprintf(stderr, "saguaro generate: %s\n", s.c_str());
    }
    // S3 (c), opt-in (SAGUARO_QFN_COLD_QUANT = the smaller quant's blob as a fraction of the pack's, e.g.
    // 0.68 for IQ3_S over Q4_K_XL; default off): the mixed-precision residency PLAN - the coldest residents
    // (the profile's tail) held at a smaller quant, the freed bytes buying more residents, bounded by KL
    // (SAGUARO_QFN_COLD_KL = one downgrade's KL, default 0.0007 - QUANT-PLAN's 0.07 step scaled by a
    // bottom-of-table routing share; SAGUARO_QFN_COLD_KL_BUDGET = the total, default 0.01).  The GPU kernels
    // for the second quant are card work (the sized-slot arena could already hold mixed sizes), so until
    // they exist the engine REPORTS the plan and does not apply it.  cold_quant_plan.hpp is CPU-tested
    // (tests/core/cold_quant_plan_test); this only feeds it.
    if (const char* cq = std::getenv("SAGUARO_QFN_COLD_QUANT"); cq != nullptr) {
        const double cq_frac = std::atof(cq);
        if (!(cq_frac > 0.0) || cq_frac >= 1.0) {
            std::fprintf(stderr, "saguaro generate: SAGUARO_QFN_COLD_QUANT wants a fraction in (0,1): the "
                                 "smaller quant's blob over the pack's (0.68 ~ IQ3_S over Q4_K_XL)\n");
        } else if (profile.empty()) {
            std::fprintf(stderr, "saguaro generate: SAGUARO_QFN_COLD_QUANT needs --expert-profile: the plan "
                                 "downgrades the COLDEST residents, and only the profile ranks them\n");
        } else {
            const double cq_kl = [] { const char* v = std::getenv("SAGUARO_QFN_COLD_KL");
                                     return v != nullptr ? std::atof(v) : 0.0007; }();
            const double cq_klb = [] { const char* v = std::getenv("SAGUARO_QFN_COLD_KL_BUDGET");
                                      return v != nullptr ? std::atof(v) : 0.01; }();
            long long cq_budget = 0;
            if (!sized_slots.empty())
                for (const int64_t s : sized_slots) cq_budget += strata::core::ExpertCache::slot_stride(s, slot_guard);
            else
                cq_budget = (long long) o.expert_cache * (long long) strata::kernels::cpu::expert_layout().max_blob;
            std::vector<long long> cq_blobf((size_t) g.n_layers);
            for (int64_t l = 0; l < g.n_layers; ++l)
                cq_blobf[(size_t) l] = (long long) strata::kernels::cpu::expert_layout().blob_bytes(l);
            const auto cqp = strata::core::plan_cold_quant(cq_budget, profile, cq_blobf, cq_frac, cq_kl, cq_klb);
            std::fprintf(stderr, "saguaro generate: cold quant plan: %s\n", cqp.summary().c_str());
            std::fprintf(stderr, "saguaro generate: cold quant: the GPU kernels for the second quant are not "
                                 "built - the plan is reported, not applied (docs/S3-9070-CPU-LANE.md (c))\n");
        }
    }
    // #533: --vram-elastic: the cache in physical segments (the VRAM command resizes it between requests).  One GPU,
    // no helper caches, serve mode: anything else keeps the one cudaMalloc, said once.
    if (o.vram_elastic) {
        const char* why = !o.serve ? "it works between requests of --serve"
                        : multi_gpu ? "a layer split has a cache per GPU"
                        : std::any_of(o.expert_cache_remote.begin(), o.expert_cache_remote.end(),
                                      [](int n) { return n > 0; }) ? "the helper caches on other GPUs"
                        : o.vram_segment_mib < 64 ? "--vram-segment-mib is below 64" : nullptr;
#if defined(SAGUARO_USE_HIP)
        if (why == nullptr) why = "it is NVIDIA-only for now";
#endif
        if (why != nullptr) {
            std::fprintf(stderr, "saguaro generate: --vram-elastic is off: %s\n", why);
            o.vram_elastic = false;
        } else {
            xcache.set_segment_bytes(o.vram_segment_mib << 20);
        }
    }
    // SAGUARO_MMQ_DIRECT: the guard after each sized slot (kept across the retry loop's close/open)
    xcache.set_slot_guard(slot_guard);
    if (slot_guard > 0 && o.expert_cache > 0) {
        if (!sized_slots.empty())
            std::fprintf(stderr, "saguaro generate: +%lld B guard per sized slot (SAGUARO_MMQ_DIRECT)\n", (long long) slot_guard);
        else   // xcache.open below: every slot is the largest blob's size, and no guard is added
            std::fprintf(stderr, "saguaro generate: uniform expert slots, no guard (SAGUARO_MMQ_DIRECT): an expert is read "
                                 "in its slot where the slot's slack covers the over-read\n");
    }
    if (o.expert_cache > 0) {
        // keep the first `keep_bytes` of the cache (the profile's hottest experts first); false when nothing is left
        auto shrink_to = [&](int64_t keep_bytes) -> bool {
            if (keep_bytes <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            if (per_layer_bytes > 0) {
                // Cutting the list short would put one layer's blob in the next layer's range.
                const auto& lay = strata::kernels::cpu::expert_layout();
                int64_t q = keep_bytes / (int64_t) per_layer_bytes;
                if (q > g.n_expert) q = g.n_expert;
                sized_slots.clear();
                if (q <= 0) { o.expert_cache = 0; return false; }
                for (int64_t l = 0; l < g.n_layers; ++l) {
                    const int64_t b = (int64_t) lay.blob_bytes(l);
                    for (int64_t s = 0; s < q; ++s) sized_slots.push_back(b);
                }
                o.expert_cache = (int) sized_slots.size();
                return true;
            }
            if (!sized_slots.empty()) {
                int64_t used = 0;
                size_t keep = 0;
                while (keep < sized_slots.size() &&
                       used + strata::core::ExpertCache::slot_stride(sized_slots[keep], slot_guard) <= keep_bytes)
                    used += strata::core::ExpertCache::slot_stride(sized_slots[keep++], slot_guard);
                sized_slots.resize(keep);
                o.expert_cache = (int) keep;
            } else {
                o.expert_cache = (int) (keep_bytes / (int64_t) strata::kernels::cpu::expert_layout().max_blob);
            }
            if (o.expert_cache <= 0) { o.expert_cache = 0; sized_slots.clear(); return false; }
            return true;
        };
        auto cache_bytes = [&]() -> int64_t {
            if (sized_slots.empty()) return (int64_t) o.expert_cache * (int64_t) strata::kernels::cpu::expert_layout().max_blob;
            int64_t b = 0;
            for (const int64_t s : sized_slots) b += strata::core::ExpertCache::slot_stride(s, slot_guard);
            return b;
        };
        // With `--expert-cache auto` the reserve must still be free once the slots are WRITTEN: under WDDM an
        // allocation is not resident until it is touched, and the free figure read before it can be ~1 GB too
        // high.  A cache sized from it filled the card to 0 MiB, the driver then paged, and a request that needed a
        // page back while the verify graph spun on a host flag never finished.  So the slots are zeroed and the
        // free figure read again; while it is short of the reserve the cache is reopened smaller.
        // SAGUARO_TEST_CACHE_FAIL=N: the first N opens fail as an out-of-commit cudaMalloc does (tests the retry)
        int fake_fails = std::getenv("SAGUARO_TEST_CACHE_FAIL") ? std::atoi(std::getenv("SAGUARO_TEST_CACHE_FAIL")) : 0;
        int failed = 0;
        int zero_reads = 0;
        for (int attempt = 0;; ++attempt) {
            bool ok = false;
            if (fake_fails > 0) {
                --fake_fails;
                err = "ExpertCache: cudaMalloc failed: out of memory (SAGUARO_TEST_CACHE_FAIL)";
            } else {
                ok = sized_slots.empty()
                    ? xcache.open(o.expert_cache, g.n_layers, g.n_expert, (int64_t) strata::kernels::cpu::expert_layout().max_blob, err)
                    : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err);
            }
            if (!ok) {
                // Issue #60: on Windows a device allocation is also charged to the system commit (RAM + page file),
                // so with a small page file the cache's one big cudaMalloc fails while the VRAM is free.  An auto
                // cache then tries three quarters of the size, a few times, instead of stopping the engine.
                char commit[96] = "";
#if defined(_WIN32)
                MEMORYSTATUSEX ms{};
                ms.dwLength = sizeof ms;
                if (GlobalMemoryStatusEx(&ms))
                    std::snprintf(commit, sizeof commit, " (Windows has %.1f GiB of commit left: RAM + page file)",
                                  (double) ms.ullAvailPageFile / 1073741824.0);
#endif
                // VRAM short of the size (less is free than at the sizing): give back the shortfall and the reserve, not a
                // quarter; a failure with the VRAM free (the Windows commit above) still steps down by a quarter
                int64_t keep_bytes = cache_bytes() / 4 * 3;
                const int64_t free_now = (int64_t) strata::core::device_free_bytes();
                const int64_t fit_now = free_now - ((int64_t) o.vram_reserve_mib << 20) - pipe_first - auto_after_b;
                if (free_now > 0 && free_now < cache_bytes() && fit_now > 0) keep_bytes = fit_now;
                if (auto_cache && failed < 8 && shrink_to(keep_bytes)) {
                    ++failed;
                    std::fprintf(stderr, "saguaro generate: %s%s; trying a smaller expert cache: %d slots\n", err.c_str(),
                                 commit, o.expert_cache);
                    continue;
                }
                std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
#if defined(_WIN32)
                std::fprintf(stderr, "saguaro generate: on Windows the graphics card's memory also needs room in the page "
                                     "file: set it to \"System managed\" (System > About > Advanced system settings > "
                                     "Performance > Advanced > Virtual memory), or lower --expert-cache\n");
#endif
                return 1;
            }
            if (!auto_cache || attempt - failed >= 6) break;
            cudaMemset(xcache.device_slot(0), 0, (size_t) xcache.bytes());
            strata::core::device_sync();
            size_t free_b = 0, total_b = 0;
            free_b = strata::core::device_free_bytes(); (void) total_b;
            const int64_t want = ((int64_t) o.vram_reserve_mib << 20) + pipe_first;
            if ((int64_t) free_b >= want - (64ll << 20)) break;
            // short by (want - free); a figure of 0 only says "at least": the first two such reads give back 1 GiB
            // each (under WDDM the free figure read before the allocation runs ~0.7 GiB high), later ones a quarter
            int64_t give = want - (int64_t) free_b + (64ll << 20);
            if (free_b < ((size_t) 16 << 20))
                give = std::max<int64_t>(give, ++zero_reads <= 2 ? 1ll << 30 : xcache.bytes() / 4);
            const int64_t keep_bytes = xcache.bytes() - give;
            std::fprintf(stderr, "saguaro generate: only %lld MiB free once the slots are written (reserve %d MiB); "
                                 "shrinking the expert cache\n", (long long) (free_b >> 20), o.vram_reserve_mib);
            xcache.close();
            if (!shrink_to(keep_bytes)) break;
        }
        if (failed > 0 && o.expert_cache > 0)
            std::fprintf(stderr, "saguaro generate: expert cache: %d slots (%.2f GiB) after %d smaller tries%s\n",
                         o.expert_cache, (double) xcache.bytes() / 1073741824.0, failed,
#if defined(_WIN32)
                         " - a bigger page file lets it use more of the free VRAM"
#else
                         ""
#endif
                         );
    }
    if (o.expert_cache > 0) {
        std::fprintf(stderr, "saguaro generate: expert cache %lld slots, %.2f GiB of VRAM; policy is\n",
                     (long long) xcache.slots(), xcache.gib());
        mem_mark("opening the expert cache");
        xcache.set_per_layer_admission(o.expert_cache_per_layer);
        // Round 328 warned here that the GPU hit path was wrong (tokens diverged from a cache-off run from
        // token 0). That fault was fixed long since (native_expert_parity, expert_parity, the grouped kernels'
        // tests), and the warning outlived it (issue #23). What remains is rounding: a GPU expert and the CPU's
        // compute the same quantized expert with different float order, so a near-tie can flip. Measured teacher-
        // forced on 2,557 tokens (bench/results/2026-09-27-cache-parity): 95-98% same top-1, and perplexity equal
        // (on - off = -0.005 +- 0.005 nats). Neither output is more correct than the other.
        std::fprintf(stderr,
                     "saguaro generate: the GPU computes the experts in the cache; it rounds differently from the CPU,\n"
                     "                 so a reply can differ slightly from a run without the cache (same quality:\n"
                     "                 bench/results/2026-09-27-cache-parity).\n");
        if (o.expert_cache_per_layer) {
            int64_t lo = 0, hi = 0;
            xcache.layer_slot_range(0, lo, hi);
            std::fprintf(stderr, "                 R4.2g PER-LAYER: each layer owns %lld slots (%lld..%lld).\n",
                         (long long) (hi - lo), (long long) lo, (long long) (hi - 1));
        } else if (profile.empty()) {
            std::fprintf(stderr, "                 compulsory-miss (fills with whatever the run routes first).\n");
        } else {
            std::fprintf(stderr, "                 PROFILE, ranked by routing frequency, no eviction.\n");
        }
    }
    // ---- end of the moved lines
    return 0;
}

// 1e, the moved half: the fill, the hit path, the graphs, the token path (the old :7912-:9132)
int QfnEngine::load_graphs() {
    // the earlier steps' state this span reads (the names it always used)
    strata::config::Options& o = *state_.options;
    std::vector<int64_t>& split_at = state_.split_at;
    bool& split_auto = state_.split_auto;
    bool& multi_gpu = state_.multi_gpu;
    int (&remote_dev)[3] = state_.remote_dev;
    std::string& err = state_.err;
    const bool& native_pack = state_.native_pack;
    const int64_t& slot_guard = state_.slot_guard;
    strata::core::ModelGeometry& g = *state_.g;
    int64_t& K = state_.K;
    strata::core::ModelSpec& spec = *state_.spec;
    strata::core::WeightTable& wt = *state_.wt;
    strata::core::SessionState& ss = *state_.ss;
    void* const& main_cs = state_.main_cs;
    std::FILE*& half_dump = state_.half_dump;
    strata::core::Doorbell& db = *state_.db;
    float*& d_parts = state_.d_parts;
    std::vector<std::unique_ptr<GpuStage>>& stages = state_.stages;
    GpuStage* const& last_st = state_.last_st;
    const bool& mtp_first = state_.mtp_first;
    std::vector<std::pair<int32_t, int32_t>>& profile = state_.profile;
    const bool& pf_borrow = state_.pf_borrow;
    const int64_t& kWindowMib = state_.kWindowMib;
    const int64_t& kPostCacheMib = state_.kPostCacheMib;
    strata::exec::SplitSearchState& split_search_state = *state_.split_search_state;
    strata::core::MtpDrafter& mtp = *state_.mtp;
    std::vector<std::unique_ptr<strata::core::MtpDrafter>>& slot_mtp = state_.slot_mtp;
    const int64_t& n_vocab = state_.n_vocab;
    strata::core::NativeHead& native_head = *state_.native_head;
    float*& d_logits = state_.d_logits;
    strata::core::FileExpertSource& src = *state_.src;
    strata::core::ArenaExpertSource& arena_src = *state_.arena_src;
    strata::core::ExpertSource*& srcp = state_.srcp;
    strata::core::ExpertCache& xcache = *state_.xcache;
    strata::kernels::cpu::ExpertPool& pool = *state_.pool;

    // ---- moved: the old :7912-:9132
    // ---- R4.2e: fill the tier from the profile.  This is the only place the plan is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    int64_t prefilled = 0;
    if (!profile.empty() && srcp != nullptr) {
        // #369 (dag08): per layer, a full layer skips only its own pairs - each layer takes its hottest experts until
        // its range is full (one full layer used to end the whole fill, leaving most layers empty)
        const bool per_layer = xcache.per_layer_admission();
        const int64_t want = per_layer ? (int64_t) profile.size()
                                       : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        // #286: an unbuffered file tier reads the pairs in batches of 64, the next batch while this one is copied
        std::future<void> ahead;
        auto read_batch = [&](int64_t at) { src.prefetch_pairs(profile.data() + at, std::min<int64_t>(64, want - at)); };
        // mapped reads: advise the next `fill_ahead` pairs so their reads overlap; SAGUARO_FILL_AHEAD=0 turns it off
        int64_t fill_ahead = 0;
        if (!per_layer && srcp == &src && !src.unbuffered()) {
            const char* v = std::getenv("SAGUARO_FILL_AHEAD");
            fill_ahead = v == nullptr ? 256 : std::max(0, std::atoi(v));
            if (fill_ahead > 0 && !src.advise_pairs(profile.data(), std::min<int64_t>(fill_ahead, want))) fill_ahead = 0;
            std::fprintf(stderr, "saguaro generate: the profile fill asks for %lld pairs ahead (SAGUARO_FILL_AHEAD)\n",
                         (long long) fill_ahead);
        }
        const auto fill_t0 = std::chrono::steady_clock::now();
        uint64_t fill_bytes = 0;
        for (int64_t i = 0; i < want; ++i) {
            if (!per_layer && srcp == &src && src.unbuffered() && i % 64 == 0) {
                if (ahead.valid()) ahead.get();
                else read_batch(i);
                if (i + 64 < want) ahead = std::async(std::launch::async, [&read_batch](int64_t b) { strata::aux_cpus::pin_current_thread(); read_batch(b); }, i + 64);
            }
            if (fill_ahead > 0 && i + fill_ahead < want) (void) src.advise_pairs(profile.data() + i + fill_ahead, 1);
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == strata::core::kNotResident) {
                if (per_layer) continue;
                break;
            }
            const uint8_t* b = srcp->blob_stable(profile[(size_t) i].first, profile[(size_t) i].second);
            if (b == nullptr || !xcache.fill_slot_blocking(slot, b, err,
                    (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first))) {
                std::fprintf(stderr, "saguaro generate: the profile fill failed at pair %lld: %s\n",
                             (long long) i, err.c_str());
                return 1;
            }
            fill_bytes += strata::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
            ++prefilled;
        }
        const double fill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_t0).count();
        // **AND ONE SLOT IS READ BACK AND COMPARED.**  A residency table that is right about indices and wrong
        // about bytes produces a plausible token, which is this project's most expensive failure mode; the
        // cache's own `verify_slot` is the check and it costs one 1.38 MB D2H at startup.
        if (prefilled > 0 && !xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                srcp->blob_stable(profile[0].first, profile[0].second), err,
                                (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(profile[0].first))) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        mem_mark("the profile fill");
        std::fprintf(stderr, "saguaro generate: pre-filled %lld of %lld slots from the profile in %.1f s (%.0f MB/s); "
                             "slot 0 verified\n",
                     (long long) prefilled, (long long) (per_layer ? xcache.slots() : want), fill_s,
                     fill_s > 0 ? (double) fill_bytes / 1e6 / fill_s : 0.0);
        if (std::getenv("SAGUARO_VERIFY_COMPLEMENT") != nullptr) {
            // tests: the filled slots' checksum (each slot's blob read back and hashed, then the hashes in slot order)
            std::vector<std::pair<int32_t, int64_t>> sl;   // (slot, blob bytes)
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (const int32_t s = xcache.slot_of(l, e); s >= 0)
                        sl.emplace_back(s, (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(l));
            std::sort(sl.begin(), sl.end());
            std::vector<uint64_t> sh(sl.size(), 0);
            std::atomic<size_t> next_slot{0};
            std::atomic<bool> copy_ok{true};
            auto hash_work = [&] {
                std::vector<uint8_t> hb;
                for (size_t i; (i = next_slot.fetch_add(1)) < sl.size();) {
                    hb.resize((size_t) sl[i].second);
                    if (cudaMemcpy(hb.data(), xcache.device_slot(sl[i].first), hb.size(), cudaMemcpyDeviceToHost) !=
                        cudaSuccess) copy_ok = false;
                    sh[i] = strata::core::fnv1a64(hb.data(), (uint64_t) hb.size());
                }
            };
            std::vector<std::thread> hth;
            for (int t = 1; t < 8; ++t) hth.emplace_back(hash_work);
            hash_work();
            for (auto& t : hth) t.join();
            uint64_t h = strata::core::fnv1a64(nullptr, 0);
            for (size_t i = 0; i < sl.size(); ++i) {   // field by field: a pair's padding is not part of it
                const int64_t v[2] = {(int64_t) sl[i].first, sl[i].second};
                h = strata::core::fnv1a64((const uint8_t*) v, sizeof v, h);
                h = strata::core::fnv1a64((const uint8_t*) &sh[i], sizeof sh[i], h);
            }
            std::fprintf(stderr, "saguaro generate: expert cache checksum %016llx (%zu slots%s)\n", (unsigned long long) h,
                         sl.size(), copy_ok ? "" : ", A READ-BACK FAILED");
        }
    }

    std::vector<std::function<bool(std::string&)>> stage_fills;
    for (auto& stp : stages) {
        GpuStage& st = *stp;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // the drafter and the head are already allocated by now (they load above, before this), so what is left
        // to hold back is the windows, the post-cache workspace and the reserve - and `free_b` has already lost
        // the drafter.
        int64_t room = strata::exec::stage_room(split_search_state, st.dev, true, false);
        // the last stage: the drafter's head and logits (and the slot drafters') bind there after this cache is sized
        if (&st == last_st && !o.mtp.empty() && !mtp_first && st.head.loaded()) {
            int64_t late = (int64_t) mtp.bind_bytes(st.head.row_bytes(), n_vocab);
            for (const auto& d : slot_mtp)
                late += (int64_t) d->bind_bytes(st.head.row_bytes(), n_vocab) +
                        (int64_t) o.spec * g.hc * g.n_embd * (int64_t) sizeof(float);
            room = std::max<int64_t>(room - late, 0);
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: %lld MiB kept for the drafter's head and logits "
                                 "(bound after the cache)\n", st.dev, (long long) (late >> 20));
        }
        const strata::core::OnDevice on(st.dev);
        {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: %.2f GiB free of %.2f, room for experts %.2f GiB\n",
                         st.dev, (double) fb / 1073741824.0, (double) tb / 1073741824.0, (double) room / 1073741824.0);
        }
        // upstream-bugs-1211 (Basalt's fail-fast, split_budget.hpp): refuse HERE when the reserve, the windows
        // and the priced post-cache workspace leave no room for a single expert slot - naming the card, the free
        // VRAM, what the workspace is and what makes room - instead of sizing an empty cache and failing at the
        // open (the old "no room" line, after the profile fill's bookkeeping).
        if (room <= 0) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            (void) cudaGetLastError();
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: refusing to start - the reserve, the "
                                 "verify window and the post-cache workspace its first-use window captures run on "
                                 "(%lld MiB; SAGUARO_SPLIT_POSTCACHE_MIB) leave no room for a single expert slot "
                                 "(%.2f GiB free of %.2f). To make room: a smaller --max-context (the session, "
                                 "mostly its KV cache, grows with it), images off the GPU (setup: --vision no), a "
                                 "smaller --vram-reserve-later-mib, or close other programs that use the GPU\n",
                         st.dev, (long long) (kWindowMib + kPostCacheMib), (double) fb / 1073741824.0,
                         (double) tb / 1073741824.0);
            return 1;
        }
        std::vector<int64_t> sized;
        int64_t used = 0;
        auto fill_sized = [&](int64_t r) {
            sized.clear();
            used = 0;
            for (const auto& pr : st.profile) {
                const int64_t b = native_pack ? strata::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(pr.first), slot_guard)
                                              : (int64_t) lay.max_blob;
                if (used + b > r) break;
                used += b;
                sized.push_back((int64_t) lay.blob_bytes(pr.first));
            }
        };
        fill_sized(room);
        // PR #19's second copies on this card (st.dense's load above): kept only when the cache still reaches
        // every profiled pair with them - `sized` below the profile means they shrank it (the experts that fall
        // out are read from elsewhere and the text can change with their rounding).  Given back and the cache
        // re-filled otherwise; "on" on either setting forces them.  (No profile: no cache on this card, nothing to
        // shrink - the copies stay as loaded.)
        if (st.dense.second_copy_default() && st.dense.second_copy_bytes() > 0 &&
            (int64_t) sized.size() < (int64_t) st.profile.size()) {
            const uint64_t freed = st.dense.second_copy_bytes();
            st.dense.release_second_copies();
            fill_sized(room + (int64_t) freed);
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: hc_p40 / qkv_packed off by "
                                 "default: their %llu MiB of packed second copies would leave this card's expert cache "
                                 "below every profiled pair (%zu of %zu slots); the experts that fall out of the cache "
                                 "are read elsewhere and the text can change - hc_p40 = \"on\" / qkv_packed = \"on\" "
                                 "forces them on\n",
                         st.dev, (unsigned long long) (freed >> 20), sized.size(), st.profile.size());
        }
        // ---- qfn-prompt-reserve: a cache below the loan floor must not size the prompt path out of its card.
        // With borrowing the stage caches are sized with no room held for the prompt path (split_pf_mib = 0), so a
        // cache can come out below the loan floor - the slots a chunk's buffers need, plus the 128 a loan keeps
        // (serve's `fits_one` rule, and the same floor the single-GPU sizing holds with #496's min_slots at 256
        // tokens, the bottom of the lend scan).  A cache below it cannot lend ANY chunk the scan reaches, so the
        // scan returns 0, every stage falls back to its own buffers - which were never reserved - and the engine
        // dies in prompt-path init ("device buffers ... do not fit", the card left with a few MiB).  So when the
        // cache would come out below the floor, the prompt path's own `bytes_needed` - for 512 tokens, the bottom
        // of kStepChunks, the smallest chunk `own_fits` and init must afford, plus the headroom `own_fits` asks
        // for - are reserved on the card BEFORE the cache is sized: the cache shrinks and the prompt path's
        // buffers fit.  If the card cannot even hold that reservation, refuse at start, naming the card, the free
        // VRAM, what the prompt path needs and what makes room.  A card whose cache can lend keeps its cache
        // exactly as it was (production's shape unchanged): the new path engages only below the floor.
        if (multi_gpu && pf_borrow && !st.profile.empty()) {
            constexpr int64_t kFloorChunk = 256;          // the bottom of the lend scan, as #496's min_slots
            constexpr int64_t kLastResort = 512;          // the bottom of kStepChunks: the chunk the prompt path always runs
            constexpr int64_t kPfHeadroom = 512ll << 20;  // own_fits's headroom (a chunk that fits to the last MiB leaves the GEMMs nothing)
            const int64_t avg = !sized.empty() ? used / (int64_t) sized.size() : (int64_t) lay.max_blob;
            const int64_t cn_floor = (int64_t) strata::prefill::Prefill::bytes_needed(g, st.ss, kFloorChunk, srcp != nullptr);
            const int64_t cn_run = (int64_t) strata::prefill::Prefill::bytes_needed(g, st.ss, kLastResort, srcp != nullptr);
            const int64_t k_est = strata::program::split_rules::loan_slots(cn_floor, avg);
            if (strata::program::split_rules::below_loan_floor((int64_t) sized.size(), cn_floor, avg)) {
                const int64_t reserve = strata::program::split_rules::prompt_reserve_bytes(cn_run, kPfHeadroom);
                size_t fb0 = 0, tb0 = 0;
                cudaMemGetInfo(&fb0, &tb0);
                (void) cudaGetLastError();
                if (room - reserve <= 0) {
                    std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: refusing to start - the prompt path "
                                         "cannot run on this card: a %lld-token chunk needs %lld MiB of its own "
                                         "buffers (+512 MiB headroom), %lld MiB is left for them after the session, "
                                         "the windows and this card's share of the split (%.2f GiB free of %.2f), and "
                                         "the expert cache would come out below the loan floor (a %lld-token chunk's "
                                         "buffers need %lld of the cache's slots, which must keep 128). To make room: "
                                         "a smaller --max-context (the session, mostly its KV cache, grows with it), "
                                         "images off the GPU (setup: --vision no), or close other programs that use "
                                         "the GPU\n",
                                 st.dev, (long long) kLastResort, (long long) (cn_run >> 20), (long long) (room >> 20),
                                 (double) fb0 / 1073741824.0, (double) tb0 / 1073741824.0, (long long) kFloorChunk,
                                 (long long) k_est);
                    return 1;
                }
                std::fprintf(stderr, "saguaro generate: layer split, CUDA%d: the expert cache would come out below "
                                     "the prompt path's loan floor (a %lld-token chunk's buffers need %lld of the "
                                     "cache's %zu slots, which must keep 128): reserving the prompt path's own %lld "
                                     "MiB (its buffers for a %lld-token chunk + 512 MiB headroom) before the cache "
                                     "is sized - the cache shrinks and the prompt path reads in its own buffers\n",
                             st.dev, (long long) kFloorChunk, (long long) k_est, sized.size(),
                             (long long) (reserve >> 20), (long long) kLastResort);
                room -= reserve;
                fill_sized(room);
            }
        }
        // #841: a stage's cache can fail to open with the VRAM free (the card's allocation is also charged to the
        // Windows commit, or the free figure ran high): it is tried again with 90% of the slots, up to 3 times, each
        // try said.  Nothing changes when the first open works.
        bool stage_open = false;
        st.cache.set_slot_guard(slot_guard);   // SAGUARO_MMQ_DIRECT: the stages' prompt MMQ reads their own slots
        for (int attempt = 0; !sized.empty(); ++attempt) {
            stage_open = native_pack ? st.cache.open_sized(sized, g.n_layers, g.n_expert, err)
                                     : st.cache.open((int64_t) sized.size(), g.n_layers, g.n_expert, (int64_t) lay.max_blob, err);
            if (stage_open || attempt >= 3) break;
            (void) cudaGetLastError();
            const size_t keep = sized.size() * 9 / 10;
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d expert cache: %s; trying %zu of %zu slots "
                                 "(try %d of 3)\n", st.dev, err.c_str(), keep, sized.size(), attempt + 1);
            if (keep == 0) break;
            st.cache.close();
            sized.resize(keep);
        }
        if (!stage_open) {
            std::fprintf(stderr, "saguaro generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                         sized.empty() ? "no room" : err.c_str());
            return 1;
        }
        // the profile's experts into the card's cache (SAGUARO_PARALLEL_LOAD: every card at once, after the loop)
        auto fill_stage = [&st, &lay, srcp](std::string& e) -> bool {
            const strata::core::OnDevice on_fill(st.dev);
            int64_t filled = 0;
            for (const auto& pr : st.profile) {
                if (filled >= st.cache.slots()) break;
                const int32_t slot = st.cache.admit(pr.first, pr.second);
                if (slot == strata::core::kNotResident) break;
                const uint8_t* b = srcp->blob_stable(pr.first, pr.second);
                if (b == nullptr || !st.cache.fill_slot_blocking(slot, b, e, (int64_t) lay.blob_bytes(pr.first))) {
                    std::fprintf(stderr, "saguaro generate: layer split, CUDA%d profile fill failed at pair %lld: %s\n",
                                 st.dev, (long long) filled, e.c_str());
                    return false;
                }
                ++filled;
            }
            if (filled == 0 || !st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                                     srcp->blob_stable(st.profile[0].first, st.profile[0].second), e,
                                                     (int64_t) lay.blob_bytes(st.profile[0].first))) {
                std::fprintf(stderr, "saguaro generate: layer split, CUDA%d expert cache: %s\n", st.dev,
                             filled == 0 ? "nothing filled" : e.c_str());
                return false;
            }
            std::fprintf(stderr, "saguaro generate: layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                                 "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified\n",
                         st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                         (long long) filled, st.profile.size());
            return true;
        };
        if (strata::core::parallel_load_mode() == 1 && srcp == &arena_src) {   // (the arena's blobs: plain pointers)
            stage_fills.push_back(fill_stage);
        } else if (!fill_stage(err)) {
            return 1;
        }
    }
    if (!stage_fills.empty()) {
        const auto tf = Clock::now();
        std::vector<std::string> errs(stage_fills.size());
        std::vector<char> ok(stage_fills.size(), 0);
        std::vector<std::thread> fill_threads;
        for (size_t i = 0; i < stage_fills.size(); ++i)
            fill_threads.emplace_back([&, i] { ok[i] = stage_fills[i](errs[i]) ? 1 : 0; });
        for (auto& t : fill_threads) t.join();
        if (std::find(ok.begin(), ok.end(), 0) != ok.end()) return 1;
        std::fprintf(stderr, "saguaro generate: layer split: %zu stage caches filled at once in %.1f s (SAGUARO_PARALLEL_LOAD)\n",
                     stage_fills.size(), std::chrono::duration<double>(Clock::now() - tf).count());
    }
    if (multi_gpu)
        std::fprintf(stderr, "saguaro generate: layer split: CUDA0 runs layers 0-%lld\n", (long long) (split_at[0] - 1));

    // ---- LAYER 2: exact startability probe on the live free figures.  Every session, cache and batch slot is
    // carved by now, so `cudaMemGetInfo` reads what serve's own_fits (5855-5869) will read.  Run serve's own
    // predicates on the chosen split: every participant must lend a 512-token chunk, or afford its own buffers
    // with the 512 MiB headroom.  Serve's live checks stay as the guard; this is the pre-flight confirmation.
    // SAGUARO_LAYER_SPLIT_PROBE=0 skips it.
    static const bool split_probe = [] {
        const char* v = std::getenv("SAGUARO_LAYER_SPLIT_PROBE");
        return v == nullptr || v[0] != '0';
    }();
    if (multi_gpu && split_auto && split_probe && !split_at.empty()) {
        const int ns = (int) stages.size() + 1;
        const int64_t kPct = [] {
            const char* v = std::getenv("SAGUARO_PREFILL_LEND_PCT");
            return v ? (int64_t) std::atoi(v)
                     : (int64_t) (strata::prefill::Prefill::pinned_share() >= 0.9 ? 90 : 85);
        }();
        const int64_t c = 512;
        bool probe_ok = true;
        int probe_dev = 0;
        int64_t probe_need = 0, probe_fb = 0, probe_slots = 0, probe_est = 0;
        for (int i = 0; i < ns; ++i) {
            const int dev = i == 0 ? 0 : stages[(size_t) i - 1]->dev;
            const strata::core::OnDevice on(dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            const strata::core::ExpertCache& xc = i == 0 ? xcache : stages[(size_t) i - 1]->cache;
            const uint64_t cn = strata::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[(size_t) i - 1]->ss, c);
            const int64_t slots = xc.slots();
            const uint64_t avg = slots > 0 ? xc.bytes() / (uint64_t) slots
                                           : (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
            const int64_t slots_est = (int64_t) (((cn + 255) / 256 * 256 + avg - 1) / avg);
            const bool lends = slots > 0 && slots_est > 0 && slots_est + 128 <= slots && slots_est * 100 <= kPct * slots;
            if (lends) continue;
            if ((int64_t) cn + (512ll << 20) > (int64_t) fb) {
                probe_ok = false; probe_dev = dev; probe_need = (int64_t) cn; probe_fb = (int64_t) fb;
                probe_slots = slots; probe_est = slots_est;
                break;
            }
        }
        if (probe_ok) {
            std::fprintf(stderr, "saguaro generate: layer split auto: L2 probe: the split is startable on the live free figures\n");
        } else {
            std::fprintf(stderr, "saguaro generate: layer split auto: L2 probe: CUDA%d cannot start the prompt path: "
                                 "a 512-token chunk needs %lld MiB of its own buffers (+512 MiB headroom) with %lld MiB "
                                 "free, and its %lld-slot cache cannot lend it (needs %lld slots)\n",
                         probe_dev, (long long) (probe_need >> 20), (long long) (probe_fb >> 20),
                         (long long) probe_slots, (long long) probe_est);
            std::fprintf(stderr, "saguaro generate: to make room: a smaller --max-context, --prefill 512, a smaller "
                                 "--vram-reserve-mib, an explicit --layer-split, or close other programs using the GPU\n");
        }
    }

    std::array<strata::core::RemoteExperts, 3>& remote_experts = state_.remote_experts.emplace();
    std::unique_ptr<strata::core::RemoteExpertOpt>& remote_opt = state_.remote_opt;
    if (o.remote_expert_opt && o.expert_cache_remote[0] > 0) remote_opt = std::make_unique<strata::core::RemoteExpertOpt>();
    const bool multi_remote = o.expert_cache_remote[1] > 0 || o.expert_cache_remote[2] > 0;
    if (o.expert_cache_remote[0] > 0) {
        if (o.expert_cache <= 0 || profile.empty() || o.no_pool) {
            std::fprintf(stderr, "saguaro generate: remote experts need --expert-profile, "
                                 "a CUDA0 expert cache and the expert pool\n");
            return 2;
        }
        std::vector<std::pair<int32_t, int32_t>> ranked = profile;
        if (!stages.empty()) {   // a layer split: CUDA0's share of the profile, then the later stages' pairs no cache holds
            for (auto& st : stages)
                for (const auto& pr : st->profile)
                    if (st->cache.slot_of(pr.first, pr.second) < 0) ranked.push_back(pr);
        }
        if (multi_remote || std::any_of(o.expert_cache_remote_auto.begin(), o.expert_cache_remote_auto.end(),
                                        [](bool automatic) { return automatic; })) {
            // The shipped frequency profile names only 8000 of 24576 experts. Once exhausted,
            // fill remaining VRAM from unranked pairs in expert-then-layer order: this spreads
            // the tail across all layers instead of concentrating it on layer zero.
            std::vector<uint8_t> seen((size_t) g.n_layers * (size_t) g.n_expert, 0);
            for (const auto& pair : ranked)
                if (pair.first >= 0 && pair.first < g.n_layers && pair.second >= 0 && pair.second < g.n_expert)
                    seen[(size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second] = 1;
            for (int64_t e = 0; e < g.n_expert; ++e)
                for (int64_t l = 0; l < g.n_layers; ++l)
                    if (!seen[(size_t) l * (size_t) g.n_expert + (size_t) e])
                        ranked.emplace_back((int32_t) l, (int32_t) e);
            std::fprintf(stderr, "saguaro generate: remote ranking: %zu profiled pairs, "
                                 "%zu other pairs to fill CUDA1..3\n", profile.size(), ranked.size() - profile.size());
        }
        std::array<std::vector<std::pair<int32_t, int32_t>>, 3> by_device;
        if (multi_remote) {
            // Either stripe experts for parallel GPU work, or give each layer one
            // secondary GPU to reduce switches and transfers over shared USB4.
            std::vector<uint8_t> assigned((size_t) g.n_layers * (size_t) g.n_expert, 0);
            const int devices = 1 + (o.expert_cache_remote[1] > 0) + (o.expert_cache_remote[2] > 0);
            int next = 0;
            for (const auto& pair : ranked) {
                if (pair.first < 0 || pair.first >= g.n_layers || pair.second < 0 || pair.second >= g.n_expert ||
                    xcache.slot_of(pair.first, pair.second) >= 0) continue;
                const size_t index = (size_t) pair.first * (size_t) g.n_expert + (size_t) pair.second;
                if (assigned[index]) continue;
                int target = -1;
                if (o.expert_cache_remote_placement == "layer") {
                    target = pair.first % devices;
                    // Other layers' owners may still have room: keep scanning ranks.
                    if (by_device[(size_t) target].size() >=
                        (size_t) o.expert_cache_remote[(size_t) target]) continue;
                } else {
                    for (int i = 0; i < devices; ++i) {
                        const int r = (next + i) % devices;
                        if (by_device[(size_t) r].size() < (size_t) o.expert_cache_remote[(size_t) r]) {
                            target = r;
                            break;
                        }
                    }
                    if (target < 0) break;
                }
                assigned[index] = 1;
                by_device[(size_t) target].push_back(pair);
                next = (target + 1) % devices;
            }
            std::fprintf(stderr, "saguaro generate: remote ranks %s across %d CUDA devices\n",
                         o.expert_cache_remote_placement == "layer" ? "grouped by layer" : "striped", devices);
        } else {
            by_device[0] = std::move(ranked);
        }
        std::vector<uint8_t> claimed((size_t) g.n_layers * (size_t) g.n_expert, 0);
        for (auto& st : stages)   // a layer split: what a stage's cache holds is no helper's
            for (const auto& pr : st->profile)
                if (st->cache.slot_of(pr.first, pr.second) >= 0)
                    claimed[(size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second] = 1;
        for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0) {
            if (remote_opt) remote_opt->attach(remote_experts[(size_t) r]);
            if (!remote_experts[(size_t) r].open(remote_dev[r], o.expert_cache_remote[(size_t) r],
                     g.n_layers, g.n_expert, by_device[(size_t) r], xcache, *srcp, claimed, err,
                     o.expert_cache_remote_auto[(size_t) r])) {
                std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "saguaro generate: CUDA%d: %lld additional experts, %.2f GiB; "
                                 "results return through pinned host rows\n", remote_dev[r],
                         (long long) remote_experts[(size_t) r].resident(), remote_experts[(size_t) r].gib());
        }
    }

    // ---- Multi-GPU: the second GPU's expert tier, filled with the ranked pairs the primary does not hold
    strata::core::PeerExperts& peer = state_.peer.emplace();
    if (o.peer_device >= 1) {
        if (profile.empty() || srcp == nullptr || o.expert_cache <= 0) {
            std::fprintf(stderr, "saguaro generate: --peer-device needs --expert-profile and the expert cache\n");
            return 1;
        }
        const auto tp0 = Clock::now();
        if (!peer.open(o.peer_device, profile, xcache, *srcp, g.n_layers, g.n_expert, o.peer_reserve_mib, o.peer_slots,
                       err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "saguaro generate: peer GPU %d: %lld experts, %.2f GiB (filled in %.1f s); with the primary's "
                             "%lld that is %lld of %lld on the GPUs\n", o.peer_device, (long long) peer.resident(), peer.gib(),
                     std::chrono::duration<double>(Clock::now() - tp0).count(), (long long) xcache.slots(),
                     (long long) (peer.resident() + xcache.slots()), (long long) (g.n_layers * g.n_expert));
    }

    if (remote_opt && !remote_opt->init(err)) { std::fprintf(stderr, "saguaro generate: %s\n", err.c_str()); return 1; }
    Drive& drive = state_.drive.emplace();
    // #731 (opt-in, SAGUARO_DISJOINT_ADAPT=1): the adaptive tiers leave an expert a helper GPU holds out of the primary's
    // promotion candidates (it would sit in both caches).  Asked live, from the helper's own cache (RemoteExperts::holds,
    // #854), so an expert the helper's tier swaps in or out later is followed - never a copy taken at load.
    const bool& disjoint_adapt = state_.disjoint_adapt = [] { const char* v = std::getenv("SAGUARO_DISJOINT_ADAPT"); return v != nullptr && std::atoi(v) != 0; }();
    std::function<bool(int64_t, int32_t)>& helper_holds = state_.helper_holds = [&](int64_t l, int32_t e) -> bool {
        if (!disjoint_adapt) return false;
        for (int r = 0; r < drive.d.remote_count; ++r)
            if (drive.d.remote[r]->holds(l, e)) return true;
        return false;
    };
    for (int r = 0; r < 3; ++r) if (o.expert_cache_remote[(size_t) r] > 0)
        drive.d.remote[drive.d.remote_count++] = &remote_experts[(size_t) r];
    drive.d.peer = peer.valid() ? &peer : nullptr;
    drive.d.hit_cpu_order = o.expert_cache_cpu_order;
    drive.d.split_rows = !o.no_split_rows;
    drive.d.pool = &pool;
    drive.d.src = srcp;
    drive.d.n_expert = g.n_expert;
    drive.d.jobs.resize((size_t) K);
    // CS-T: routing-aware prefetch of the file tier (the GGUF in place): the next layer's router on this layer's MoE
    // input predicts its experts and their pages are warmed meanwhile.  It only warms pages; SAGUARO_LOOKAHEAD=0 is
    // the A/B arm, SAGUARO_LOOKAHEAD_K the experts per token (default 10).
    strata::core::RouterLookahead& lookahead = state_.lookahead.emplace();
    // #1348, one prefetch design: with the Foresight swap space on (SAGUARO_FS_SLOTS) the look-ahead also runs on the pinned-RAM
    // tiers, where there are no pages to warm, and feeds its predictions to the swap space (SAGUARO_FS_AHEAD=0: not)
    const bool fs_ahead = srcp != nullptr && [] { const char* v = std::getenv("SAGUARO_FS_SLOTS"); return v != nullptr && std::atoi(v) > 0; }() &&
                          [] { const char* v = std::getenv("SAGUARO_FS_AHEAD"); return v == nullptr || std::atoi(v) != 0; }();
    // SAGUARO_LOOKAHEAD_STATS=1 (measurement only): run the predictor on any tier and score it against the real routing
    const bool la_stats = srcp != nullptr && [] { const char* v = std::getenv("SAGUARO_LOOKAHEAD_STATS"); return v != nullptr && std::atoi(v) != 0; }();
    if (srcp != nullptr && ((srcp == &src && src.warms()) || fs_ahead || la_stats) &&
        [] { const char* v = std::getenv("SAGUARO_LOOKAHEAD"); return v == nullptr || std::atoi(v) != 0; }()) {
        std::vector<std::vector<uint16_t>> routers((size_t) g.n_layers);
        bool ok = true;
        for (int64_t l = 0; l < g.n_layers && ok; ++l) {
            const strata::core::WeightRef* w = wt.find("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
            ok = w != nullptr && w->kind == strata::core::WeightKind::Bf16InF32 &&
                 w->bytes == (uint64_t) (g.n_expert * g.n_embd) * 2;
            if (!ok) break;
            routers[(size_t) l].resize((size_t) (g.n_expert * g.n_embd));
            ok = cudaMemcpy(routers[(size_t) l].data(), w->data, (size_t) w->bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        const char* kv = std::getenv("SAGUARO_LOOKAHEAD_K");
        if (ok && lookahead.start(std::move(routers), g.n_embd, g.n_expert, kv ? std::atoi(kv) : 10, srcp, err, fs_ahead || la_stats)) {
            drive.d.lookahead = &lookahead;
            if (la_stats) lookahead.enable_stats(g.n_layers);
            if (const char* dv = std::getenv("SAGUARO_IO_PREFETCH_DEPTH"); dv != nullptr && std::atoi(dv) > 0)
                lookahead.set_depth(std::atoi(dv));
            else if (srcp == &src && src.io_prefetch())
                lookahead.set_depth(2);
            std::fprintf(stderr, "saguaro generate: routing-aware prefetch on (the next layer's router%s)\n",
                         fs_ahead ? ", feeding the Foresight swap space" : ", file tier");
        } else {
            (void) cudaGetLastError();
            std::fprintf(stderr, "saguaro generate: routing-aware prefetch off (%s)\n",
                         ok ? err.c_str() : "the routers are not BF16 in the arena");
            err.clear();
        }
    }
    // ---- R4.2c: THE HIT PATH.  Every one of these is required for `hits_ready()`, which is all-or-nothing on
    // purpose: a half-configured hit path would compute some experts twice and others not at all, and a token
    // built on that is wrong rather than refused.
    void* hit_scratch = nullptr;
    int32_t* d_hit_slot = nullptr;
    int32_t* d_hit_dst = nullptr;
    uint8_t* d_hit_q8 = nullptr;
    float* d_hit_q8_scale = nullptr;   ///< R4.2h: the fp32 activation scales the CPU path also uses
    float* d_hit_out = nullptr;
    if (o.expert_cache > 0 && !o.no_pool) {
        const uint64_t sb = strata::kernels::moe_hit_grouped_scratch_bytes(K, g.n_embd, strata::kernels::cpu::FF);
        if (strata::mem_route::routed_cudaMalloc(&hit_scratch, (size_t) sb) != cudaSuccess ||
            strata::mem_route::routed_cudaMalloc((void**) &d_hit_slot, (size_t) K * sizeof(int32_t)) != cudaSuccess ||
            strata::mem_route::routed_cudaMalloc((void**) &d_hit_dst, (size_t) K * sizeof(int32_t)) != cudaSuccess ||
            strata::mem_route::routed_cudaMalloc((void**) &d_hit_q8, (size_t) (g.n_embd / 32) * 34) != cudaSuccess ||
            // R4.2h: the fp32 activation scales.  Without this the GPU's hits use the block's fp16 `d`
            // while the CPU's misses use `ActQ::scale`, which is fp32 - a 4.761e-04 relative disagreement on
            // every chunk, and the reason enabling the cache changed the tokens.
            strata::mem_route::routed_cudaMalloc((void**) &d_hit_q8_scale, (size_t) (g.n_embd / 32) * sizeof(float)) != cudaSuccess ||
            strata::mem_route::routed_cudaMalloc((void**) &d_hit_out, (size_t) K * g.n_embd * 4) != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: the R4 hit path could not allocate its device buffers\n");
            return 1;
        }
        drive.d.cache = &xcache;
        drive.d.cache_stream = main_cs;
        drive.d.cache_base = (const uint8_t*) xcache.device_slot(0);
        drive.d.cache_blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        drive.d.cache_slot_off = xcache.slot_offsets();
        drive.d.hit_scratch = hit_scratch;
        drive.d.parts_out = d_parts;
        drive.d.hit_out = d_hit_out;
        drive.d.parts_elems = K * g.n_embd;
        drive.d.mixed = ss.block.mixed;
        drive.d.x_q8_0_hit = d_hit_q8;
        drive.d.x_q8_0_hit_scale = d_hit_q8_scale;
        drive.d.d_slot = d_hit_slot;
        drive.d.d_dst = d_hit_dst;
        drive.d.h_slot.resize((size_t) K);
        cudaEvent_t hit_done = nullptr;
        if (cudaEventCreate(&hit_done) != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: the hit path could not create its probe event\n");
            return 1;
        }
        drive.d.hit_done = (void*) hit_done;
        drive.d.hit_poke = !o.no_hit_poke;
        drive.d.h_dst.resize((size_t) K);
        mem_mark("the R4 hit path");
        std::fprintf(stderr, "saguaro generate: R4 hit path ON - resident experts are computed on the GPU\n");
    }
    // ---- P0.S8: the routing trace.  Only meaningful with the pool running, because the ids arrive through
    // the doorbell that the pool consumes - so `--no-pool` is refused rather than silently producing an empty
    // file that would read as "the router selected nothing".
    // ---- PER-STAGE TIMING.  `--no-capture` only: an event recorded inside a stream capture is silently
    // dropped, so a captured graph cannot carry these events and the numbers would be zeros that read as
    // "every stage is free".  Refusing is the fix.
    if (o.stage_timing) {
        if (!o.no_capture) {
            std::fprintf(stderr, "saguaro generate: --stage-timing records CUDA events inside the layer path, "
                                 "and an event record inside a stream capture is silently dropped. Pass "
                                 "--no-capture as well.\n");
            return 2;
        }
        if (!strata::core::stage_timing_enable()) {
            std::fprintf(stderr, "saguaro generate: stage_timing_enable failed\n");
            return 1;
        }
        strata::core::stage_timing_name(0, "gr_read (attn)");
        strata::core::stage_timing_name(1, "attention block");
        strata::core::stage_timing_name(2, "gr_write (attn)");
        strata::core::stage_timing_name(3, "gr_read (ffn)");
        strata::core::stage_timing_name(4, "moe_route");
        strata::core::stage_timing_name(5, "moe_finish");
        strata::core::stage_timing_name(6, "gr_write (ffn)");
        // The GDN block's internals.  It is 36 of the 48 layers, 0.96 ms each, and its entire weight traffic
        // is ~26 MB - so ~0.11 ms at the measured read rate.  ~13 tiny latency-bound launches live in it and
        // a single "attention block" number cannot say which one costs anything.
        strata::core::stage_timing_name(8, "  gdn: quantize x");
        strata::core::stage_timing_name(9, "  gdn: qkv gemv");
        strata::core::stage_timing_name(10, "  gdn: conv+silu");
        strata::core::stage_timing_name(11, "  gdn: l2 norms");
        strata::core::stage_timing_name(12, "  gdn: alpha/beta/gate");
        strata::core::stage_timing_name(13, "  gdn: gdn_step");
        strata::core::stage_timing_name(14, "  gdn: z + out_norm");
        strata::core::stage_timing_name(15, "  gdn: out gemv");
    }
    std::FILE*& routing = state_.routing = nullptr;
    if (!o.dump_routing.empty()) {
        if (o.no_pool) {
            std::fprintf(stderr, "saguaro generate: --dump-routing needs the expert pool; the routed ids reach "
                                 "the host through the doorbell the pool reads. Drop --no-pool.\n");
            return 2;
        }
        routing = std::fopen(o.dump_routing.c_str(), "wb");
        if (routing == nullptr) {
            std::fprintf(stderr, "saguaro generate: cannot write %s\n", o.dump_routing.c_str());
            return 1;
        }
        drive.routing = routing;
    }
    strata::core::PoolFn& pool_fn = state_.pool_fn = o.no_pool ? nullptr : &drive_pool;
    // The hit hook rides the same switch as the pool: with no pool there is no `parts` staging to
    // write into, and a hit path with nowhere to write is a wrong token rather than an error.
    strata::core::HitFn& hit_fn = state_.hit_fn =
        (o.no_pool || o.expert_cache <= 0) ? nullptr : &strata::core::expert_hit_run;
    void*& pool_user = state_.pool_user = o.no_pool ? nullptr : (void*) &drive;
    std::fprintf(stderr, "saguaro generate: %d expert-pool workers%s%s\n", pool.workers(),
                 pool.host_works() ? " + the host thread" : "",
                 o.no_pool ? " (UNUSED: --no-pool)" : "");

    // **THE MISALIGNMENT WARNING THAT STOOD HERE IS GONE, BECAUSE THE MISALIGNMENT IS FIXED.**
    //
    // It said the tokens were not the model's, and it was true: `session_loop` handed layer `l`'s expert
    // outputs to layer `l+1`, which multiplied them by layer `l+1`'s router weights (LEDGER L100).  The loop
    // now runs a captured PAIR per layer - `pre[l]` ending with the router and the doorbell, then the CPU
    // pool, then `post[l]` which combines those experts with THAT layer's weights - so layer `l`'s experts meet
    // layer `l`'s routing.  The generated ids changed the moment it landed, which is what a correctness fix
    // looks like from the outside.
    //
    // The cost is real and is recorded rather than hidden: the window for the CPU pool is now whatever GPU
    // work follows the ring inside `pre[l]`, which is the shared expert and nothing else - 0.038 ms against
    // 0.514 ms of CPU work per layer.  A per-layer CPU expert pool cannot be hidden behind a strictly serial
    // residual chain; the CPU term is answered by Phase 3's VRAM expert cache, not by this pipeline.

    // ---- the graphs
    strata::core::SessionGraphs& gr = state_.gr.emplace();
    if (!o.no_capture && !native_pack) {   // plan v0.3 P6: a native pack runs verify windows only
        // a layer split's CUDA0 session owns only [0, split_at[0]), so its graphs cover that range; the
        // whole-model replay paths (`session_loop`, the plain generate loop) refuse rather than read another
        // stage's state - a split runs its layers on the stages' verifiers (serve) or prefill stage chain
        if (!strata::core::session_capture(wt, g, ss, d_parts, gr, err, /*split=*/o.gpu_stages, 0,
                                           multi_gpu ? split_at[0] : -1)) {
            std::fprintf(stderr, "saguaro generate: session_capture: %s\n", err.c_str());
            return 1;
        }
    }
    // P125z2: re-capture if the elastic host copies moved while the graphs were not running (the captured
    // graphs bake the host bases; a give-back's epoch bump says they are stale - refuse to replay them).
    // Review #11 F6: a FAILED re-capture no longer ends the engine. A capture failure is transient company
    // (a hiccup that the gated capture now keeps a give-back's device sync out of, a VRAM/pin moment), so
    // try once more after a short pause; if that fails too, keep serving: the token graph does not use gr,
    // and the NEXT token retries the capture (the uncaptured gr is re-captured here on sight, so a hiccup
    // costs a detour, not a restart - the shape token_graphs_stale already gives the token graph). Only
    // when neither graph can serve the token at all does the caller's `return 1` remain reachable.
    std::function<bool()>& graphs_stale = state_.graphs_stale = [&ss, &gr, &wt, &g, &d_parts, &o, multi_gpu, &split_at]() {
        if (gr.captured && gr.host_epoch != 0 &&
            !strata::core::host_graph_stale(gr.host_epoch, strata::core::session_host_epoch(ss)))
            return false;   // current
        if (gr.captured) strata::core::session_graphs_free(gr);
        std::string e2;
        if (strata::core::session_capture(wt, g, ss, d_parts, gr, e2, /*split=*/o.gpu_stages, 0,
                                          multi_gpu ? split_at[0] : -1))
            return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));   // the one retry (a transient hiccup)
        if (strata::core::session_capture(wt, g, ss, d_parts, gr, e2, /*split=*/o.gpu_stages, 0,
                                          multi_gpu ? split_at[0] : -1))
            return false;
        std::fprintf(stderr, "saguaro generate: the layer graphs re-capture failed (%s); retrying next token\n",
                     e2.c_str());
        return true;
    };

    // **`--no-capture` AND THE EXPERTS ARE MUTUALLY EXCLUSIVE, AND SILENTLY SO.**
    //
    // The CPU expert pool is wired into `session_loop` - the host loop around the captured graphs - and
    // `session_token` has no pool hook at all.  So `--no-capture` did not merely change HOW the layers were
    // launched: it ran the whole model with `parts` left at whatever the buffer held, which is ZERO, and the
    // only symptom was `expert blobs 0` in a stats line nobody had to read.  A run that silently omits the
    // routed experts is not a slow measurement of this model, it is a measurement of a different model.
    //
    // Refusing is the fix.  `--no-pool` is the explicit way to say "I want the GPU-only floor".
    if (o.no_capture && !o.no_pool) {
        std::fprintf(stderr,
                     "saguaro generate: --no-capture runs `session_token`, which has NO CPU expert pool hook, so "
                     "the routed experts would silently contribute nothing. Pass --no-pool as well if the "
                     "GPU-only floor is what you want.\n");
        return 2;
    }
    // The ladder is written by `session_loop`, and `session_token` does not touch the staging buffer at all - so
    // accepting the flag there would produce a file of uninitialised memory, which reads as a wrong answer rather
    // than as a mistake.  `--no-capture` without `--no-pool` is already refused above, so this catches the pair.
    if (o.no_capture && !o.dump_layers.empty()) {
        std::fprintf(stderr,
                     "saguaro generate: --dump-layers is written by `session_loop`; `--no-capture` runs "
                     "`session_token` instead, which never fills the staging buffer. Drop one of the two.\n");
        return 2;
    }
    if (o.no_capture && !o.dump_halves.empty()) {
        std::fprintf(stderr,
                     "saguaro generate: --dump-halves is CAPTURED into the layer graphs, so it needs the "
                     "captured path; `--no-capture` never records it. Drop one of the two.\n");
        return 2;
    }

    mem_mark("the expert cache and the graphs");
    std::fprintf(stderr, "saguaro generate: session is up (engine %s)\n", STRATA_VERSION);
    std::function<bool(void*)>& run_head = state_.run_head = [&](void* stream) -> bool {
        if (!native_head.loaded())
            return strata::core::lm_head(wt, g, ss.block, d_logits, stream, err);
        return strata::core::lm_head_mix(wt, g, ss.block, stream, err) &&
               native_head.run(ss.block.mixed, d_logits, stream, err);
    };
    float*& d_emb = state_.d_emb = nullptr;
    if (strata::mem_route::routed_cudaMalloc(&d_emb, (size_t) g.n_embd * 4) != cudaSuccess) {
        std::fprintf(stderr, "saguaro generate: the embedding buffer failed\n");
        return 1;
    }
    // **`sample_tokens` TAKES DEVICE POINTERS.**  It is a kernel launch; `logits` and `out` are both read and
    // written on the device.  Passing `logits.data()` - the host vector - faults inside the kernel and the
    // error surfaces at the NEXT synchronising call, which here was the next token's `embed_row`, reporting an
    // illegal access on a weight plane.  Nothing in the parameter names said device.
    int*& d_next = state_.d_next = nullptr;
    if (strata::mem_route::routed_cudaMalloc(&d_next, sizeof(int)) != cudaSuccess) {
        std::fprintf(stderr, "saguaro generate: the sampler output buffer failed\n");
        return 1;
    }

    // **`R` IS BOTH THE INPUT AND THE OUTPUT, SO THE NEW TOKEN'S EMBEDDING HAS TO REPLACE THE OLD RESIDUAL.**
    // At `pos == 0` that is `session_zero`, which is the reference's own initial condition - the embedding
    // broadcast to all `hc` streams.  After that `session_zero` would also wipe the recurrence, so the
    // broadcast is done directly.  Getting this wrong is invisible for exactly one token.
    void*& token_stream = state_.token_stream = o.stream_token ? main_cs : nullptr;
    std::function<bool(int64_t, int64_t)>& put_input = state_.put_input = [&](int64_t tok, int64_t pos) -> bool {
        if (!strata::core::embed_row(wt, g, tok, d_emb, token_stream, err)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return false;
        }
        if (pos == 0) {
            strata::core::session_zero(ss, g, d_emb, token_stream);
        } else {
            for (int64_t c = 0; c < g.hc; ++c)
                if (cudaMemcpyAsync(ss.R + (size_t) c * g.n_embd, d_emb, (size_t) g.n_embd * 4,
                                    cudaMemcpyDeviceToDevice, (cudaStream_t) token_stream) != cudaSuccess) {
                    std::fprintf(stderr, "saguaro generate: the residual broadcast failed\n");
                    return false;
                }
        }
        return o.stream_token || strata::core::device_sync() == cudaSuccess;
    };

    strata::kernels::SamplerParams& sp = state_.sp.emplace();
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    // what this run actually samples with (the speculative loop below gets the same parameters); serve samples
    // per request instead
    if (!o.serve) {
        if (strata::kernels::sampler_greedy_request(sp))
            std::fprintf(stderr, "saguaro generate: sampling greedy\n");
        else
            std::fprintf(stderr, "saguaro generate: sampling temperature=%g top_k=%d top_p=%g seed=%llu\n",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }

    std::FILE*& dump = state_.dump = nullptr;
    // The logits header is written WITH THE FIRST ROW, not at open: a native pack never reaches the
    // per-token dump site, and a header promising rows that were never written is worse than no file.
    int32_t (&hdr)[2] = state_.hdr;
    bool& hdr_written = state_.hdr_written = false;
    const int64_t& dump_positions = state_.dump_positions = (int64_t) o.tokens.size() - 1 + o.max_new;
    if (!o.dump_logits.empty()) {
        if (dump_positions > INT32_MAX || n_vocab > INT32_MAX) {
            std::fprintf(stderr, "saguaro generate: logits dump dimensions exceed int32\n");
            return 2;
        }
        dump = std::fopen(o.dump_logits.c_str(), "wb");
        if (dump == nullptr) {
            std::fprintf(stderr, "saguaro generate: cannot write %s\n", o.dump_logits.c_str());
            return 1;
        }
        // **THE COUNT IS `n_prompt - 1 + max_new`, NOT `n_prompt + max_new`.**  The loop writes one row per
        // position from 0, and it stops once `produced` holds `max_new` tokens - and `produced` only starts
        // receiving at position `n_prompt - 1`.  So a 5-token prompt with `--max-new 6` writes 10 rows, and the
        // header used to claim 11.  A header that describes a different file from the one written is the same
        // class of defect as a self-check that verifies the wrong invariant: anything reading the count instead
        // of the size gets a wrong answer that looks authoritative.  `tools/logits_identical.py` caught it by
        // parsing the header and refusing the file.
        const int32_t n_rows = (int32_t) strata::program::logits_selection::row_count(dump_positions, o.logits_stride);
        hdr[0] = n_vocab; hdr[1] = n_rows;
    }

    // ---- THE C1 ORACLE: ONE RESIDUAL SNAPSHOT PER LAYER PER POSITION, so the engine can be bisected against
    // `llama-debug`'s `l_last-<il>` node instead of against a single end-to-end perplexity.  The buffer is
    // PINNED because `session_loop` enqueues a device-to-host copy into it after every layer and the transfer
    // would otherwise be staged through a pageable bounce buffer on the critical path.
    std::FILE*& layer_dump = state_.layer_dump = nullptr;
    float*& layer_stage = state_.layer_stage = nullptr;
    const size_t& layer_floats = state_.layer_floats = (size_t) (g.n_layers + 1) * (size_t) g.hc * (size_t) g.n_embd;
    if (!o.dump_layers.empty()) {
        layer_dump = std::fopen(o.dump_layers.c_str(), "wb");
        if (layer_dump == nullptr) {
            std::fprintf(stderr, "saguaro generate: cannot write %s\n", o.dump_layers.c_str());
            return 1;
        }
        if (strata::mem_route::routed_cudaHostAlloc((void**) &layer_stage, layer_floats * sizeof(float), cudaHostAllocDefault) !=
            cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: cannot pin the layer-dump staging buffer\n");
            return 1;
        }
    }

    // ---- prefill is the DECODE PATH ONE TOKEN AT A TIME, which `phase-2-correct-engine.md:12-13` says is
    // fine here: "process the prompt through the decode-style graphs in small batches; a 19K-token prompt will
    // take minutes".  A real batched prefill is P2.S6's other half and is not this.
    //
    // **THE LOOP IS `feed -> 48 layers -> head -> sample -> feed`, AND THE FIRST GENERATED TOKEN COMES FROM THE
    // LAST *PROMPT* POSITION.**  The first version sampled only on the decode positions, so `produced` was
    // still empty when the first generated position asked for `produced.back()` - an out-of-bounds read on an
    // empty vector.  Teacher forcing below is what makes the distinction unnecessary to special-case: for every
    // position before the last prompt one, the next input is the PROMPT's next token, and after that it is the
    // sampled one.
    std::vector<int64_t>& produced = state_.produced;
    double& total_ms = state_.total_ms = 0;
    double& prefill_ms = state_.prefill_ms = 0;   // positions 0 .. n_prompt-2: prompt tokens that only condition
    const Clock::time_point& t_start = state_.t_start = Clock::now();
    double& ttft_ms = state_.ttft_ms = 0;
    const int64_t& n_prompt = state_.n_prompt = (int64_t) o.tokens.size();
    int64_t& tok = state_.tok = o.tokens[0];

    // ---- THE PURE-GPU MEASUREMENT.  `session_replay` launches all 48 `pre` graphs back to back on one stream
    // with NO host work between them - no doorbell poll, no pool, no parts copy - so what it times is the GPU
    // executing the layer sequence and nothing else.  It had been declared, defined and never called since the
    // day it was written.
    //
    // **THIS IS THE MEASUREMENT THAT SAYS WHETHER THE ENGINE IS HOST-BOUND OR GPU-BOUND**, and the stage table
    // cannot answer it: those events measure the interval between two marks on a stream, which includes every
    // gap where the GPU sat idle waiting for the host to enqueue the next kernel.  In `--no-capture` those gaps
    // are the host's launch latency and they are proportional to the KERNEL COUNT rather than to any work, so
    // the no-capture stage shares are shares of kernel count - which is why the attention block, with the most
    // kernels, looks like 55% of the token there.
    // ---- R0.9: THE PER-STAGE TABLE ON THE CAPTURED GRAPH.
    if (o.gpu_stages) {
        strata::core::doorbell_reset(db);
        double mix = 0, ffn = 0, post = 0;
        if (!strata::core::session_replay_stages(g, 0, 0, ss, gr, main_cs, mix, ffn, post, err)) {
            // #610: a native (IQ) pack captures no per-layer graphs; the serve path times its window's stages
            std::fprintf(stderr, "saguaro generate: %s%s\n", err.c_str(),
                         native_pack ? " - a native (IQ) pack has no per-layer graphs to replay. Its decode window's GPU "
                                       "stages are printed per request by the serve path instead: SAGUARO_VERIFY_PROFILE=1 "
                                       "SAGUARO_DECODE_TIMING=1 with --serve (docs/DETAILS.md, \"Where a decode window's "
                                       "time goes\")" : "");
            return 1;
        }
        const int reps = 20;
        double t_mix = 0, t_ffn = 0, t_post = 0;
        for (int r = 0; r < reps; ++r) {
            if (!strata::core::session_replay_stages(g, 0, 0, ss, gr, main_cs, mix, ffn, post, err)) {
                std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                return 1;
            }
            t_mix += mix;
            t_ffn += ffn;
            t_post += post;
        }
        const double tot = t_mix + t_ffn + t_post;
        strata::platform::protocol_printf("\nper-stage GPU time on the CAPTURED graph, one token over %lld layers\n",
                    (long long) g.n_layers);
        strata::platform::protocol_printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "mixer (gr_read+attn+gr_write)",
                    t_mix / reps, t_mix / reps / (double) g.n_layers, 100.0 * t_mix / tot);
        strata::platform::protocol_printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "ffn front + router",
                    t_ffn / reps, t_ffn / reps / (double) g.n_layers, 100.0 * t_ffn / tot);
        strata::platform::protocol_printf("  %-22s %9.3f ms/token  %8.3f ms/layer  %6.1f%%\n", "post (moe_finish+gr_write)",
                    t_post / reps, t_post / reps / (double) g.n_layers, 100.0 * t_post / tot);
        strata::platform::protocol_printf("  %-22s %9.3f ms/token\n", "sum of the three", tot / reps);

        // ---- AND THE MIXER BY LAYER KIND, because 36 of the 48 are GDN and 12 are QSA and a total cannot
        // separate them.  Round 309's uncaptured table put GDN at 10.88 ms for 36 layers against QSA's 4.56 for
        // 12, which would make the recurrence the largest single R3 target - and that table had `moe_finish`
        // wrong by 4x, so the ratio is re-derived here from the captured graph rather than inherited.
        {
            // **ACCUMULATED OVER `reps`, NOT MEASURED ONCE AND THEN DIVIDED.**  The first version called the
            // per-layer replay a single time and printed `gdn / reps`, which reported GDN at 0.480 ms/token
            // against a mixer total of 14.039 - a factor of exactly `reps`, and the tell was that
            // 0.480 + 0.220 = 0.700 = 14.039 / 20.
            std::vector<double> acc((size_t) g.n_layers, 0.0), per;
            double f2 = 0, p2 = 0;
            for (int r = 0; r < reps; ++r) {
                if (!strata::core::session_replay_stages_per_layer(g, 0, 0, ss, gr, main_cs, per, f2, p2, err)) {
                    std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                    return 1;
                }
                for (int64_t l = 0; l < g.n_layers; ++l) acc[(size_t) l] += per[(size_t) l];
            }
            double gdn = 0, qsa = 0, worst = 0;
            int64_t ng = 0, nq = 0, worst_l = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) {
                const double v = acc[(size_t) l] / reps;
                if (strata::core::is_qsa_layer(g, l)) { qsa += v; ++nq; }
                else { gdn += v; ++ng; }
                if (v > worst) { worst = v; worst_l = l; }
            }
            strata::platform::protocol_printf("\n  the mixer by layer kind, averaged over %d runs\n", reps);
            strata::platform::protocol_printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "GDN layers",
                        gdn, ng ? gdn / (double) ng : 0.0, (long long) ng);
            strata::platform::protocol_printf("  %-22s %9.3f ms/token  %8.3f ms/layer  (%lld layers)\n", "QSA layers",
                        qsa, nq ? qsa / (double) nq : 0.0, (long long) nq);
            strata::platform::protocol_printf("  %-22s layer %lld at %.3f ms\n", "worst mixer layer", (long long) worst_l, worst);
            strata::platform::protocol_printf("  %-22s %9.3f ms/token (must equal the mixer above)\n", "GDN + QSA", gdn + qsa);
        }

        // ================================ R0.11: THE FIVE STAGES SEPARATELY ================================
        //
        // Prefixes 1..5 are replayed per layer with the residual restored between them, and consecutive
        // differences are the per-stage times.  **THE CHECK IS THAT THE FIVE SUM TO THE THREE-GRAPH TOTAL** -
        // the same independent-restatement test that caught round 320's divide-by-reps bug, and it is the only
        // reason to believe a table built out of differences.
        {
            std::vector<double> acc5(5, 0.0), per, s5;
            for (int r = 0; r < reps; ++r) {
                if (!strata::core::session_replay_stage_prefixes(g, 0, 0, ss, gr, main_cs, s5, per, err)) {
                    std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                    return 1;
                }
                for (int k = 0; k < 5; ++k) acc5[(size_t) k] += s5[(size_t) k];
            }
            static const char* sn[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                        "3 gr_read (ffn)", "4 moe_route (router)"};
            const char* kind[5] = {"GR", "ATTN", "GR", "GR", "ROUTER"};
            double tot5 = 0, gr_ms = 0;
            strata::platform::protocol_printf("\n  the five stages separately, by differencing prefixes\n");
            strata::platform::protocol_printf("  %-24s %-8s %10s %10s %8s\n", "stage", "kind", "ms/token", "ms/layer", "share");
            for (int k = 0; k < 5; ++k) {
                const double v = acc5[(size_t) k] / reps;
                tot5 += v;
                if (k != 1 && k != 4) gr_ms += v;
                strata::platform::protocol_printf("  %-24s %-8s %10.3f %10.4f %7.1f%%\n", sn[k], kind[k], v,
                            v / (double) g.n_layers, 0.0);
            }
            for (int k = 0; k < 5; ++k) {
                const double v = acc5[(size_t) k] / reps;
                (void) v;
            }
            strata::platform::protocol_printf("  %-24s %-8s %10.3f\n", "sum of the five", "", tot5);
            strata::platform::protocol_printf("  %-24s %-8s %10.3f   <- R3.3's target is <= 3 ms for all four passes\n",
                        "GR passes (0,2,3)", "GR", gr_ms);
            strata::platform::protocol_printf("\n  the three-graph total above was %.3f ms/token; the five must account for it.\n",
                        tot / reps);

            // ================================ R3.5c: THE SAME TABLE, A DIFFERENT WAY ================================
            //
            // The differencing table above mixes five graphs per layer, so stage 4's interval carries the launch
            // of the FULL five-stage graph while stage 3's carries a four-stage one.  This sweep launches ONE
            // graph type per layer and nothing else, so that bias cannot exist.  **If the two disagree, the
            // difference IS the bias and this one is right** - and stage 4 is the router, so it is exactly the
            // number that must not be wrong.
            {
                double sweep[6] = {0, 0, 0, 0, 0, 0};
                for (int k = 1; k <= 5; ++k) {
                    double acc = 0, one = 0;
                    for (int r = 0; r < reps; ++r) {
                        if (!strata::core::session_replay_stage_sweep(g, 0, 0, ss, gr, main_cs, k, one, err)) {
                            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
                            return 1;
                        }
                        acc += one;
                    }
                    sweep[k] = acc / reps;
                }
                strata::platform::protocol_printf("\n  the same five stages, by SWEEPING each prefix back to back (no graph switching)\n");
                strata::platform::protocol_printf("  %-24s %10s %10s %12s\n", "stage", "prefix sweep", "difference", "bias");
                static const char* sn2[5] = {"0 gr_read (attn)", "1 attention", "2 gr_write (attn)",
                                             "3 gr_read (ffn)", "4 moe_route (router)"};
                for (int k = 0; k < 5; ++k) {
                    const double sw = sweep[k + 1] - sweep[k];
                    const double df = acc5[(size_t) k] / reps;
                    strata::platform::protocol_printf("  %-24s %10.3f %10.3f %11.1f%%\n", sn2[k], sw, df,
                                sw != 0.0 ? 100.0 * (df / sw - 1.0) : 0.0);
                }
                strata::platform::protocol_printf("  %-24s %10.3f   (full pre, 48 layers)\n", "prefix 5 total", sweep[5]);
            }
        }
        strata::platform::protocol_printf("\n  compare `--gpu-only-full`, which replays the same work as TWO graphs per layer.  The\n");
        strata::platform::protocol_printf("  three sum slightly above it because each launch carries the driver's gap.\n");
        strata::core::session_graphs_free(gr);
        strata::core::doorbell_free(db);
        (void) cudaFree(d_next);
        return 0;
    }

    if (o.graph_only) {
        strata::core::doorbell_reset(db);
        // one warm pass so the first launch does not pay for page mapping
        if (!strata::core::session_replay(g, 0, 0, ss, gr, main_cs, err)) {
            std::fprintf(stderr, "saguaro generate: session_replay warm: %s\n", err.c_str());
            return 1;
        }
        if (strata::core::device_sync() != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: session_replay warm faulted\n");
            return 1;
        }
        const int reps = 20;
        const Clock::time_point t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
            if (!strata::core::session_replay(g, 0, 0, ss, gr, main_cs, err)) {
                std::fprintf(stderr, "saguaro generate: session_replay: %s\n", err.c_str());
                return 1;
            }
        }
        if (strata::core::device_sync() != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: session_replay faulted: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / (double) reps;
        strata::platform::protocol_printf("pre graphs only   %8.2f ms per token over %lld layers  ->  %.2f tok/s of GPU work\n", ms,
                    (long long) g.n_layers, ms > 0 ? 1000.0 / ms : 0.0);
        strata::platform::protocol_printf("                  %8.3f ms per layer\n", ms / (double) g.n_layers);
        return 0;
    }

    // ---- R0.3: THE TRUE PER-TOKEN GPU FLOOR.
    //
    // `--graph-only` above launches ONLY `gr.execs[l]`, the `pre` graphs.  It omits the 48 `post` graphs - the
    // shared expert, the combine and the second `gr_write` - and the LM head.  Everything this project published
    // as "39.8 ms pure GPU" came from that loop while being described as the whole GPU, which also made the
    // "host's share = 49.4 - 39.8 = 9.6 ms" figure wrong by however much the missing work costs.  See
    // Memory/ERRORS.md A4/A5.
    //
    // This flag is what "pure GPU" has to mean, and it replaces that number everywhere.  No pool runs, so
    // `parts` keeps whatever the buffer holds and the timing is GPU work alone.
    if (o.gpu_only_full) {
        strata::core::doorbell_reset(db);
        const int reps = 20;
        double ms_layers = 0, ms_head = 0;
        for (int r = -1; r < reps; ++r) {          // r == -1 is the warm pass, not counted
            const Clock::time_point t0 = Clock::now();
            if (!strata::core::session_replay_full(g, 0, 0, ss, gr, main_cs, err)) {
                std::fprintf(stderr, "saguaro generate: session_replay_full: %s\n", err.c_str());
                return 1;
            }
            // The sync is INSIDE the interval on purpose: it is the wait for the GPU, so t1 - t0 is GPU time.
            if (cudaStreamSynchronize((cudaStream_t) main_cs) != cudaSuccess) {
                std::fprintf(stderr, "saguaro generate: gpu-only-full layers faulted: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            const Clock::time_point t1 = Clock::now();
            if (!run_head(main_cs)) {
                std::fprintf(stderr, "saguaro generate: gpu-only-full lm_head: %s\n", err.c_str());
                return 1;
            }
            if (cudaStreamSynchronize((cudaStream_t) main_cs) != cudaSuccess) {
                std::fprintf(stderr, "saguaro generate: gpu-only-full head faulted: %s\n",
                             cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            const Clock::time_point t2 = Clock::now();
            if (r < 0) continue;
            ms_layers += std::chrono::duration<double, std::milli>(t1 - t0).count();
            ms_head += std::chrono::duration<double, std::milli>(t2 - t1).count();
        }
        ms_layers /= (double) reps;
        ms_head /= (double) reps;
        const double ms = ms_layers + ms_head;
        strata::platform::protocol_printf("GPU floor pre+post+head %7.2f ms per token  ->  %.2f tok/s of GPU work\n", ms,
                    ms > 0 ? 1000.0 / ms : 0.0);
        strata::platform::protocol_printf("                  %8.3f ms layers (%lld x pre+post)\n", ms_layers, (long long) g.n_layers);
        strata::platform::protocol_printf("                  %8.3f ms per layer\n", ms_layers / (double) g.n_layers);
        strata::platform::protocol_printf("                  %8.3f ms LM head\n", ms_head);
        return 0;
    }

    // ---- **THE TOKEN PATH ALLOCATES NOTHING (P2.T10, review finding H3).**
    //
    // `session_loop` used to allocate its pinned staging buffer, its probe event and its host pin ON EVERY
    // TOKEN, and `cudaFreeHost` at the end of each call implicitly synchronises the device - so every token
    // finished with a device-wide sync nobody asked for.  The scratch is created once here and reused; it also
    // owns the host pin for the whole session rather than taking and releasing it per token.
    strata::core::SessionLoopScratch& loop_scratch = state_.loop_scratch.emplace();
    state_.scratch_free.p = &loop_scratch;   // seam (unit 1e): the guard lives in the state
    // Initialised unconditionally, including under --no-pool: the loop validates the scratch it is handed, so
    // passing a default-constructed one is an error rather than a fallback.  (It was, and the guard caught it -
    // which is the point of the guard.)  One allocation at setup either way.
    if (!loop_scratch.init((size_t) K * g.n_embd * 4, err)) {
        std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
        return 1;
    }
    // Plan v0.3 P3: the whole token as ONE graph whenever nothing needs a host step between the ring and post[l]
    // (the VRAM expert tier and the per-layer dumps do).  `--no-token-graph` keeps two graphs per layer.
    strata::core::TokenGraph& tgraph = state_.tgraph.emplace();
    state_.tgraph_free.p = &tgraph;   // seam (unit 1e): the guard lives in the state
    // Plan v0.3 P4: with a PROFILE-filled cache the residency is static, so the hit decision moves onto the
    // device and the token graph keeps it.  (A cache filled on demand still needs the per-layer host path.)
    std::vector<int32_t>& host_res = state_.host_res;
    // The residency table is read by kernels on non-blocking streams, which do not wait for the legacy stream a plain
    // cudaMemcpy runs on, and a pageable copy can return before its DMA has landed: each upload waits for its own copy
    // (the current device's legacy stream, stream 0 - nothing else; HIP has no cudaStreamLegacy name, #550).
    std::function<cudaError_t(int32_t*)>& res_put = state_.res_put = [&host_res](int32_t* dst) -> cudaError_t {
        const cudaError_t e = cudaMemcpy(dst, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
    };
    int32_t*& d_res = state_.d_res = nullptr;
    int32_t* d_hit_count = nullptr;
    strata::core::TokenHits& thits = state_.thits.emplace();
    const bool& graph_hits = state_.graph_hits = hit_fn != nullptr && !profile.empty() && !o.no_pool;
    if (graph_hits && !o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr) {
        host_res.assign((size_t) (g.n_layers * g.n_expert), strata::core::kNotResident);
        int64_t resident = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const int st = multi_gpu ? strata::exec::stage_of(split_search_state, l) : 0;
                const int32_t slot = st > 0 ? stages[(size_t) st - 1]->cache.slot_of(l, e) : xcache.slot_of(l, e);
                host_res[(size_t) (l * g.n_expert + e)] = slot;
                if (slot != strata::core::kNotResident) ++resident;
            }
        if (strata::mem_route::routed_cudaMalloc((void**) &d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess ||
            strata::mem_route::routed_cudaMalloc((void**) &d_hit_count, sizeof(int32_t)) != cudaSuccess ||
            res_put(d_res) != cudaSuccess) {
            std::fprintf(stderr, "saguaro generate: the device residency table could not be staged\n");
            return 1;
        }
        thits.d_res = d_res;
        thits.n_expert = g.n_expert;
        // a file-backed arena (SAGUARO_ARENA_MMAP): the experts no GPU holds are the ones the CPU pool and the
        // prompt path will read - start reading them now instead of faulting them in 4 KB at a time mid-request
        // ... and the ones a GPU holds are handed back first (SAGUARO_ARENA_RELEASE=0 keeps them): the fill read the
        // whole arena, and left mapped and referenced it crowds every other allocation into swap
        {
            static const bool keep = std::getenv("SAGUARO_ARENA_RELEASE") && std::getenv("SAGUARO_ARENA_RELEASE")[0] == '0';
            rss_probe("before the release");
            uint64_t released = 0;
            if (!keep)
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] != strata::core::kNotResident)
                        released += srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            if (released > 0)
                std::fprintf(stderr, "saguaro generate: expert arena: %.2f GiB of VRAM-held experts handed back to the OS\n",
                             (double) released / (1024.0 * 1024.0 * 1024.0));
            rss_probe("after the release");
            int64_t pf = 0;
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] == strata::core::kNotResident) {
                    srcp->prefetch((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
                    ++pf;
                }
            (void) pf;
            rss_probe("after the prefetch hints");
        }
        for (auto& st : stages) {   // layer split across GPUs: the same table on every device
            const strata::core::OnDevice on(st->dev);
            if (strata::mem_route::routed_cudaMalloc((void**) &st->d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess ||
                res_put(st->d_res) !=
                    cudaSuccess) {
                std::fprintf(stderr, "saguaro generate: layer split: CUDA%d residency table failed\n", st->dev);
                return 1;
            }
        }
        thits.cache_base = drive.d.cache_base;
        thits.blob = drive.d.cache_blob;
        thits.d_slot = drive.d.d_slot;
        thits.d_dst = drive.d.d_dst;
        thits.d_count = d_hit_count;
        thits.x_q8 = drive.d.x_q8_0_hit;
        thits.x_scale = drive.d.x_q8_0_hit_scale;
        thits.scratch = drive.d.hit_scratch;
        thits.hit_out = drive.d.hit_out;
        drive.d.host_res = host_res.data();
        std::fprintf(stderr, "saguaro generate: token graph hit path: %lld resident experts, decided on the device\n",
                     (long long) resident);
    }
    // P125z2 FIX-FIRST 4: whether this run wants a token graph at all - the initial capture below and the
    // per-token re-capture in `token_graphs_stale` share one predicate, so a graph dropped by a fallback is
    // rebuilt (not left uncaptured for the rest of the conversation).
    const bool& want_token_graph = state_.want_token_graph = !o.no_capture && !o.no_token_graph && layer_dump == nullptr && half_dump == nullptr &&
        (hit_fn == nullptr || thits.on()) && !native_pack && !multi_gpu;   // a split's token graph cannot span stages
    if (want_token_graph) {
        if (!strata::core::session_capture_token(wt, g, ss, d_parts, loop_scratch.y_miss, loop_scratch.parts_bytes,
                                                 tgraph, err, thits.on() ? &thits : nullptr)) {
            std::fprintf(stderr, "saguaro generate: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "saguaro generate: token graph captured (48 layers, one launch per token)\n");
    }
    // P125z2 FIX-FIRST 4: the token graph is captured ONCE (unlike `gr`, whose re-capture the `graphs_stale`
    // lambda above does). Prefix-mode grows bump whenever the alias moves and trims always bump, so an ordinary
    // grow/trim during a served conversation would otherwise make session_run_token refuse at the next token and
    // the decode loop would `return 1` - killing and restarting the engine. Re-capture the token graph at the
    // current bases here (the same way `gr` is re-captured), so a give-back costs a re-capture and not a restart;
    // if the re-capture itself fails the graph is left uncaptured and this token runs the layer-graph loop.
    std::function<void()>& token_graphs_stale = state_.token_graphs_stale = [&]() {
        if (!want_token_graph) return;
        // Re-capture when the run wants a token graph but does not currently hold a current one: never captured
        // (or freed by a staleness fallback), or captured but the pools' epoch moved since. Re-capturing keeps
        // serve on the token graph across grow/trim rounds instead of restarting the engine or losing it.
        const bool stale = tgraph.captured &&
                           strata::core::host_graph_stale(tgraph.host_epoch, strata::core::session_host_epoch(ss));
        if (tgraph.captured && !stale) return;
        if (tgraph.captured) strata::core::token_graph_free(tgraph);
        std::string e2;
        if (!strata::core::session_capture_token(wt, g, ss, d_parts, loop_scratch.y_miss, loop_scratch.parts_bytes,
                                                 tgraph, e2, thits.on() ? &thits : nullptr))
            std::fprintf(stderr, "saguaro generate: token graph re-capture: %s\n", e2.c_str());
    };

    // (the per-token term accumulators - the map's R34 obs half, P4 split's M3 - moved verbatim to
    //  saguaro_qfn/obs/token_phases.hpp: the comment block + the two declaration lines are the moved text, and the
    //  instance stands where the declaration stood, so the zero-init is the same instruction.  The eight
    //  accumulation sites and the --stats report read it through `token_phases.` - every rewritten line is
    //  listed in REPORT-p4-qfn-obs.md.)
    strata::obs::TokenPhases& token_phases = state_.token_phases.emplace();
    // ---- end of the moved lines
    state_.graphs_done = true;
    return 0;
}

}  // namespace saguaro::model::qfn
