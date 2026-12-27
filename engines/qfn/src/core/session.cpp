// src/core/session.cpp - one token through all 48 layers.  See the header for why the graphs are per-layer.
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/session.hpp"
#include "saguaro_qfn/core/pin_budget.hpp"
#include "saguaro_qfn/kernels/mrope.hpp"
#include "saguaro_qfn/core/progress.hpp"

#include "saguaro_qfn/kernels/qsa.hpp"
#include "saguaro_qfn/kernels/loop_adapter.hpp"
#include "saguaro_qfn/kernels/elementwise.hpp"
#include "saguaro_qfn/kernels/quantize_act.hpp"
#include "saguaro_qfn/kernels/s2_expert_grouped.hpp"
#include "saguaro_qfn/kernels/cpu/pool.hpp"
#include "saguaro_qfn/platform/aux_cpus.hpp"
#include "saguaro_qfn/kernels/ngram.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// `_mm_pause` for the doorbell spin.  Guarded because it is x86-only; a target without it still builds, the
// spin is just less polite to the pipeline.
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define STRATA_SPIN_PAUSE() _mm_pause()
#else
#define STRATA_SPIN_PAUSE() ((void) 0)
#endif
#include <saguaro_qfn/core/guarded_waits.hpp>   // last: from here on a whole-device wait is checked

#if defined(SAGUARO_GPU_METAL)
#include "saguaro_qfn/core/step.hpp"   // MU-6a: the Step interface (model_step) the rewired seam calls through
#endif

namespace strata::core {
namespace {

constexpr uint64_t SESSION_STATE_ALIGN = 256;

uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

/// The floats one GDN layer's recurrent + conv state needs.  `gdn_buffers_bytes` carves them for ONE layer and
/// `GdnBuffers::state`/`conv_state` point INTO that carve, so a session with 36 GDN layers has to give each one
/// its own - they cannot share, because the recurrence is the whole point.
uint64_t gdn_state_floats(const ModelGeometry& g) {
    return (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
           (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
}

}  // namespace

/// `NG_HIST` rows of `hc_dim` floats: the PLE conv's history, which is the ONLY PLE state that lives in the
/// session arena.  The table and the weights are model-level and the caller owns them.
static uint64_t ple_hist_bytes() {
    return (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * sizeof(float);
}

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi,
                       int slot) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    // QSA layers are `l % interval == interval-1`, so exactly `bound / interval` of them live below `bound`
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I, q_hi = layer_hi / I;
    // the Looped adapter's extra passes own isolated GDN / QSA state slots of their own (passes 1..T-1 over the
    // core layers); unloaded: both are 0 and the counts below are the stock ones
    const int64_t extra_q = strata::kernels::loop_extra_qsa_slots(layer_lo, layer_hi, I);
    const int64_t extra_g = strata::kernels::loop_extra_gdn_slots(layer_lo, layer_hi, I);
    const int64_t q_n = std::max<int64_t>(q_hi - q_lo, g.n_qsa_layers() > 0 ? 1 : 0) + extra_q;
    const int64_t gdn_n = std::max<int64_t>((layer_hi - layer_lo) - std::max<int64_t>(q_hi - q_lo, 0), 0) + extra_g;
    uint64_t n = 0;
    if (slot == 3) {   // ... held elsewhere: the per-session arrays only
        qsa_set_state_external(true);
        n = (uint64_t) q_n * (qsa_state_bytes(g, max_cells, false) + SESSION_STATE_ALIGN);
        qsa_set_state_external(false);
        return align_up(n, SESSION_STATE_ALIGN) + 4096;
    }
    if (slot > 0) {   // a batch slot: its sequence state only (session_init)
        n += (uint64_t) gdn_n * gdn_state_floats(g) * 4 + SESSION_STATE_ALIGN;
        if (g.n_qsa_layers() > 0)
            n += (uint64_t) q_n * (qsa_state_bytes(g, max_cells, false, 0, slot == 2) + SESSION_STATE_ALIGN);
        n += ple_hist_bytes() + SESSION_STATE_ALIGN;
        return align_up(n, SESSION_STATE_ALIGN) + 4096;
    }
    n += gdn_buffers_bytes(g);
    n += (uint64_t) gdn_n * gdn_state_floats(g) * 4;
    // One QSA state carries the RoPE table; the others borrow it (P7: 64 MiB per layer at 262K).
    if (g.n_qsa_layers() > 0)
        n += qsa_state_bytes(g, max_cells, true) + (uint64_t) (q_n - 1) * qsa_state_bytes(g, max_cells, false);
    n += qsa_buffers_bytes(g, max_cells);
    n += moe_buffers_bytes(g, k);
    n += block_buffers_bytes(g);
    n += ple_hist_bytes();                       // the PLE's NG_HIST normalized history rows
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo, int64_t layer_hi, int slot, const QsaState* share_rope) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    uint8_t* p = (uint8_t*) base;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = p + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };

    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_n_range = layer_hi / I - layer_lo / I;
    // the Looped adapter's extra passes: their isolated GDN / QSA state slots follow this range's base ones
    // (build_loop_schedule hands out exactly these ordinals); unloaded: 0 + 0, the stock carve
    const int64_t extra_q = strata::kernels::loop_extra_qsa_slots(layer_lo, layer_hi, I);
    const int64_t extra_g = strata::kernels::loop_extra_gdn_slots(layer_lo, layer_hi, I);
    s.qsa_ord0 = layer_lo / I;
    s.qsa_alloc = std::max<int64_t>(q_n_range, g.n_qsa_layers() > 0 ? 1 : 0) + extra_q;
    s.gdn_ord0 = layer_lo - layer_lo / I;
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0) + extra_g;
    if (slot > 0) {
        if (g.n_qsa_layers() > 0 && share_rope == nullptr) return 0;
        // a batch slot: the windows use the stage session's scratch and RoPE table, the slot's sequence state only
        struct External {
            explicit External(bool on) { qsa_set_state_external(on); }
            ~External() { qsa_set_state_external(false); }
        } external(slot == 3);
        s.gdn_state = slot == 3 ? nullptr : (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);
        const uint64_t one = qsa_state_bytes(g, max_cells, false, 0, slot == 2);
        s.qsa_state_arena = take(g.n_qsa_layers() > 0 ? (uint64_t) s.qsa_alloc * one : 0);
        // the array carries the range's ordinals plus the loop adapter's extra-pass QSA states (qsa_alloc above)
        const int64_t qsa_arr_n = std::max<int64_t>(g.n_qsa_layers() + extra_q, s.qsa_ord0 + s.qsa_alloc);
        s.qsa_states = new QsaState[(size_t) qsa_arr_n]();
        for (int64_t j = 0; j < s.qsa_alloc; ++j)
            if (qsa_state_init(g, max_cells, (uint8_t*) s.qsa_state_arena + (uint64_t) j * one,
                               s.qsa_states[s.qsa_ord0 + j], share_rope, 0, slot == 2) == 0)
                return 0;
        s.ple_hist = slot == 3 ? nullptr : (float*) take(ple_hist_bytes());
        s.slot_cells = 0;
        for (int64_t j = 0; s.slot_cells == 0 && j < s.qsa_alloc; ++j)
            if (s.qsa_states[s.qsa_ord0 + j].slot_elastic < 0) s.slot_cells = -1;
        if (s.qsa_alloc == 0) s.slot_cells = -1;
        return used;
    }

    gdn_buffers_init(g, take(gdn_buffers_bytes(g)), s.gdn);
    s.gdn_state = (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);

    // the QSA states are separate allocations carved from one arena, because `QsaState` is a struct of
    // pointers and `qsa_state_init` writes them - a contiguous array would need the arena to be laid out the
    // same way, which is a coupling with nothing to gain.  Only the range's ordinals are initialized; the
    // rest stay value-initialized nulls.  The FIRST ALLOCATED one (the session's primary, ordinal qsa_ord0)
    // owns the RoPE table that the others - and the prefill staging identity, and the MTP drafter - borrow.
    const uint64_t first = qsa_state_bytes(g, max_cells, true), rest = qsa_state_bytes(g, max_cells, false);
    s.qsa_state_arena = take(g.n_qsa_layers() > 0 ? first + (uint64_t) (s.qsa_alloc - 1) * rest : 0);
    // the array carries the range's ordinals plus the loop adapter's extra-pass QSA states (qsa_alloc above):
    // build_loop_schedule hands the extra passes' QSA slots the ordinals right after the base range's
    const int64_t qsa_arr_n = std::max<int64_t>(g.n_qsa_layers() + extra_q, s.qsa_ord0 + s.qsa_alloc);
    s.qsa_states = new QsaState[(size_t) qsa_arr_n]();
    // P124e (round 4): the block-score scratch (one fp32 per cell of the selection) is part of the context, not of
    // the session's fixed shape: with the VRAM-follow rule on it gets addresses + the start step here, and
    // qsa_buffers_bytes left its bytes out of the arena.  (It grows with the host copies: session_host_fit.)
    if (qsa_vram_follow_wanted() && g.n_qsa_layers() > 0) {
        s.scores_elastic = qsa_scores_make(max_cells);
        if (s.scores_elastic < 0) {
            std::fprintf(stderr, "saguaro: the block-score scratch's device addresses failed\n");
            return 0;
        }
    }
    s.qsa_buf_arena = take(qsa_buffers_bytes(g, max_cells));

    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    // a layer whose pinned RAM could not be had (KV streaming's host copy) is half-built: going on would have the
    // attention read null host pointers at the first request ("illegal memory access"), so the session fails here
    for (int64_t j = 0; j < s.qsa_alloc; ++j)
        if (qsa_state_init(g, max_cells, qp + (j == 0 ? 0 : first + (uint64_t) (j - 1) * rest),
                           s.qsa_states[s.qsa_ord0 + j], j == 0 ? nullptr : &s.qsa_states[s.qsa_ord0]) == 0)
            return 0;
    qsa_buffers_init(g, max_cells, s.qsa_buf_arena, s.qsa_bufs,
                     s.scores_elastic >= 0 ? qsa_scores_base(s.scores_elastic) : nullptr);

    s.moe_arena = take(moe_buffers_bytes(g, k));
    moe_buffers_init(g, k, s.moe_arena, s.moe);
    s.block_arena = take(block_buffers_bytes(g));
    block_buffers_init(g, s.block_arena, s.block);
    // THE PLE HISTORY: NG_HIST rows of hc_dim floats, row-fastest.  Sequence state, carved here and zeroed by
    // `session_zero`; it survives every token, which is the whole point of a conv history.
    s.ple_hist = (float*) take(ple_hist_bytes());
    s.R = s.block.R;
    return used;
}

bool session_host_elastic(const SessionState& s) {
    if (s.scores_elastic >= 0) return true;   // P124e round 4: the scratch follows too (it lives in a follow range)
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (s.qsa_states[s.qsa_ord0 + j].host_elastic >= 0 || s.qsa_states[s.qsa_ord0 + j].follow_elastic >= 0)
            return true;
    return s.host_follow != nullptr &&
           (s.host_follow->host_elastic >= 0 || s.host_follow->follow_elastic >= 0);
}

int64_t session_host_backed_cells(const SessionState& s) {
    if (!session_host_elastic(s)) return -1;   // every copy pinned whole: always backed
    int64_t n = std::numeric_limits<int64_t>::max();
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        const int64_t c = qsa_host_backed_cells(st);
        if (c >= 0) n = std::min(n, c);
        // P124e (round 4): a window must not touch cells the DEVICE state has not mapped either (same fit grows
        // both halves, so this min is the same number in practice - the guard is for a failed half-grow).
        n = std::min(n, qsa_follow_backed_cells(st));
    }
    if (s.host_follow != nullptr) {
        const int64_t c = qsa_host_backed_cells(*s.host_follow);
        if (c >= 0) n = std::min(n, c);
        n = std::min(n, qsa_follow_backed_cells(*s.host_follow));
    }
    return n;
}

void session_host_arena_ensure(const SessionState& s, int64_t cells) {
    // p3-host-arena item 2 (SAGUARO_KV_HOST_ARENA): the same states session_host_fit grows, walked the same
    // way - the arena's off-step registration for every host copy the session owns (each state checks its own
    // elastic flag and the feature gate; a pinned-whole state is a no-op).
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        qsa_host_arena_ensure(s.qsa_states[s.qsa_ord0 + j], cells);
    if (s.host_follow != nullptr) qsa_host_arena_ensure(*s.host_follow, cells);
}

int64_t session_backed_cells(const SessionState& s) {
    // P124e (round 8, manager card): every array a prompt read indexes by cell, in ONE number: the pinned host
    // copy and the device follow state (session_host_backed_cells) AND the RoPE rows the read rotates positions
    // through - the tables are registered for the whole context while only their backed prefix is mapped.
    int64_t n = session_host_backed_cells(s);
    n = n < 0 ? std::numeric_limits<int64_t>::max() : n;
    if (s.qsa_states != nullptr && s.qsa_alloc > 0) {
        const QsaState& p0 = s.qsa_states[s.qsa_ord0];   // (the stage's tables, shared: the first state's)
        n = std::min(n, qsa_rope_backed_cells(p0, false));
        if (s.rope_level) n = std::min(n, qsa_rope_backed_cells(p0, true));
    }
    return std::min(n, s.max_cells);
}

// SAGUARO_KV_RESIDENT_ELASTIC: the resident window's fit - SOFT, and called AFTER the correctness arrays are
// backed (design 3.6's priority rule): a refused window grow leaves the conversation decoding with the window it
// has, exactly as today.  The settle's round (generate.cpp's kv_window_step) is the backstop for a conversation
// the fits did not reach.  The drafter's ring (host_follow, mode 2) is not the window's - out of scope.
static void session_window_fit(const SessionState& s, int64_t cells) {
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        (void) qsa_window_grow(s.qsa_states[s.qsa_ord0 + j], cells);
}

// SAGUARO_KV_RESIDENT_ELASTIC: design 3.6's priority rule - a budget shortfall for the correctness arrays
// takes the window's chunks FIRST.  Give the session's window states' chunks back (the budget's chunks to the
// budget's free list first, design 3.5 step 4) until the budget can meet the slots' need, so qsa_slots_grow
// can retry.  Best effort - the caller retries and answers false if the budget is still short.  A no-op when
// no state has a window (the switch off): byte-identical to today.
// The design 3.6 freeze (the window FROZEN while a prompt chunk is being read on its card, and a shrink
// waiting for it) is NOT applied here, on purpose: this give IS the budget-shortfall emergency the freeze
// yields to - 3.6's priority rule says the window's chunks go first so the correctness arrays get backed,
// and a quiet-card gate would refuse the very fit that needs the memory.  It is safe mid-read all the same:
// kv_window_shrink_slots device_syncs before the evict and before the unmap, the serve thread is the only
// kernel launcher, and the host copy is authoritative (a re-staged miss is always correct).  The design is
// internally tensioned here (3.6's freeze vs 3.5 trigger 3's emergency give); this implementation sides
// with the emergency give, and card-check 7c (the prompt-loan freeze) is where the trade is watched.
static void session_window_give_for_budget(const SessionState& s, int64_t cells) {
    std::vector<const QsaState*> sts;
    int dev = -1;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        sts.push_back(&s.qsa_states[s.qsa_ord0 + j]);
        const int d = qsa_window_device(s.qsa_states[s.qsa_ord0 + j]);
        if (d >= 0 && dev < 0) dev = d;
    }
    if (dev < 0 || sts.empty()) return;   // no window state: nothing the window can give
    const int64_t need = qsa_slots_need(sts, cells);
    int64_t fr = 0, made = 0;
    qsa_slot_budget_chunks(dev, &fr, &made);
    if (need <= fr) return;   // the budget already meets the need
    uint64_t shortfall = (uint64_t) (need - fr) * vmm_granularity(dev);
    for (const QsaState* st : sts) {
        if (shortfall == 0) break;
        const uint64_t gave = qsa_window_give(*st, shortfall, shortfall);
        shortfall = shortfall > gave ? shortfall - gave : 0;
    }
}

bool session_slot_fit(SessionState& s, int64_t cells, bool trim) {
    if (s.slot_cells < 0) {
        // P124e (manager card test, 11-26): not an elastic-VRAM slot (SAGUARO_ELASTIC_SLOTS off, or no VMM on the
        // card) - but its HOST copies can still grow with the conversation (qsa_set_host_elastic_slots): the same
        // helper and the same step as the solo session's, given back on trim.  P124e round 4: session_host_fit is
        // both halves now - it grows/trims the follow pools, the scratch and the RoPE rows too; `slot_cells` stays
        // -1 - it counts the budget's ring, which does not move here.
        if (!session_host_elastic(s)) return true;
        cells = std::min<int64_t>(std::max<int64_t>(cells, 1), s.max_cells);
        if (trim) {
            for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
                qsa_host_trim(s.qsa_states[s.qsa_ord0 + j], cells);
                qsa_follow_trim(s.qsa_states[s.qsa_ord0 + j], cells);   // P124e round 4: the device half too
                qsa_window_trim(s.qsa_states[s.qsa_ord0 + j], cells);   // SAGUARO_KV_RESIDENT_ELASTIC: the window trims too (design 3.5 trigger 4)
            }
            if (s.host_follow != nullptr) {
                qsa_host_trim(*s.host_follow, cells);
                qsa_follow_trim(*s.host_follow, cells);
            }
            qsa_scores_trim(s.scores_elastic, cells);
        }
        return session_host_fit(s, cells);
    }
    cells = std::min<int64_t>(std::max<int64_t>(cells, 1), s.max_cells);
    // 1.2.4-pre (mangonel: "the K/V staging and the backed context hold 196608 cells, the chunk reaches 197079"): the
    // VRAM ring covering `cells` is not enough - the host copy grows in its own steps and can trail it; returning here
    // left it unbacked and the next read was refused (then the engine exited or hung).  Done only when both halves cover.
    if (!trim && cells <= s.slot_cells) {
        const int64_t hc = session_host_backed_cells(s);   // (-1: the host copy is pinned whole)
        if (hc < 0 || hc >= cells) return true;
    }
    std::vector<const QsaState*> sts;
    for (int64_t j = 0; j < s.qsa_alloc; ++j) sts.push_back(&s.qsa_states[s.qsa_ord0 + j]);
    if (trim) {
        for (const QsaState* st : sts) {
            qsa_window_trim(*st, cells); // SAGUARO_KV_RESIDENT_ELASTIC: a parked slot's window trims to the floor first (design 3.5 trigger 4, 3.6)
            qsa_slot_trim(*st, cells);
            qsa_host_trim(*st, cells);   // SAGUARO_KV_HOST_ELASTIC: the host copy too
            qsa_follow_trim(*st, cells); // P124e round 4: ... and the context's device state
        }
        if (s.host_follow != nullptr) {
            qsa_host_trim(*s.host_follow, cells);
            qsa_follow_trim(*s.host_follow, cells);
        }
        qsa_scores_trim(s.scores_elastic, cells);
        s.slot_cells = std::min(s.slot_cells, cells);
    }
    if (!sts.empty() && !qsa_rope_grow(*sts[0], cells)) return false;   // (the stage's table, shared)
    if (!sts.empty() && s.rope_level && !qsa_rope_yarn_fit(*sts[0], cells)) return false;   // its YaRN rows too
    if (!qsa_slots_grow(sts, cells)) {
        // SAGUARO_KV_RESIDENT_ELASTIC: a budget shortfall for the correctness arrays takes the window's chunks
        // FIRST (design 3.6): give them back to the budget and retry once.  Off (the default): exactly today's
        // behaviour - one grow, no retry.  (No quiet-card gate here, on purpose - see session_window_give_for_budget.)
        if (!qsa_kv_resident_elastic()) return false;
        session_window_give_for_budget(s, cells);
        if (!qsa_slots_grow(sts, cells)) return false;
    }
    if (!qsa_scores_grow(s.scores_elastic, cells)) return false;   // P124e round 4: the scratch follows the same fit
    for (const QsaState* st : sts) {   // the cells past the VRAM ring live in the host copy only
        if (!qsa_follow_grow(*st, cells)) return false;   // P124e round 4: page table and pooled keys on the card
        if (!qsa_host_grow(*st, cells)) return false;
    }
    if (s.host_follow != nullptr &&
        (!qsa_follow_grow(*s.host_follow, cells) || !qsa_host_grow(*s.host_follow, cells))) return false;
    s.slot_cells = std::max(s.slot_cells, cells);
    session_window_fit(s, cells);   // SAGUARO_KV_RESIDENT_ELASTIC: soft, after the correctness arrays (design 3.6)
    return true;
}

bool session_host_fit(SessionState& s, int64_t cells) {
    cells = std::min<int64_t>(std::max<int64_t>(cells, 1), s.max_cells);
    // P124e (round 4): ONE conversation, TWO halves - the device state (page table, pooled indexer keys, the
    // block-score scratch, the RoPE rows) and the pinned host copy - grown by the same call at the same sites
    // (the admit, the read, the slot fit): the device half from new chunks, the card's expert cache giving way
    // (vram_relief) when the card has nothing free; the host half with its RAM give-way.  Either refusing means
    // the conversation is not backed, and the caller answers "no memory" as a failed host grow always did.
    if (!qsa_scores_grow(s.scores_elastic, cells)) return false;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (!qsa_follow_grow(st, cells) || !qsa_host_grow(st, cells)) return false;
    }
    if (s.host_follow != nullptr &&
        (!qsa_follow_grow(*s.host_follow, cells) || !qsa_host_grow(*s.host_follow, cells))) return false;
    if (s.qsa_states != nullptr && s.qsa_alloc > 0) {
        const QsaState& p0 = s.qsa_states[s.qsa_ord0];
        if (!qsa_rope_grow(p0, cells) || (s.rope_level && !qsa_rope_yarn_fit(p0, cells))) return false;
    }
    session_window_fit(s, cells);   // SAGUARO_KV_RESIDENT_ELASTIC: soft, after the correctness arrays (design 3.6)
    return true;
}

uint64_t session_host_trim(SessionState& s, int64_t cells) {
    uint64_t n = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        n += qsa_host_trim(s.qsa_states[s.qsa_ord0 + j], cells);
    // 1.2.4-pre crash (mortar, the fatal-signal stack: qsa_follow_trim <- session_host_trim <- solo_host_trim): the HOST
    // copies only - the solo session's device follow state may still be named by the VRAM ring's residency map
    // (generate.cpp solo_host_trim's own rule); its device pools are trimmed with a state reset (session.cpp ~227-249).
    }
    if (s.host_follow != nullptr) n += qsa_host_trim(*s.host_follow, cells);
    qsa_scores_trim(s.scores_elastic, cells);
    return n;
}

namespace {
std::vector<const QsaState*> session_states(const SessionState& s) {
    std::vector<const QsaState*> sts;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) sts.push_back(&s.qsa_states[s.qsa_ord0 + j]);
    return sts;
}
}  // namespace

bool session_vram_fit(SessionState& s, int64_t cells, int64_t rope_cells) {
    const std::vector<const QsaState*> sts = session_states(s);
    cells = std::min<int64_t>(std::max<int64_t>(cells, 1), s.max_cells);
    // P124e (round 7, manager card): the RoPE rows are sized by the positions in use, not by this fit's
    // worst-case end: a 546K request whose max_new runs to the end of a 1M context must not back the whole
    // table at the YaRN switch (0.75 GiB at load's accounting) - the rows past `rope_cells` arrive as the
    // conversation reaches them, chunk by chunk, from the fits that track its position.
    rope_cells = rope_cells <= 0 ? cells : std::min(std::max(rope_cells, (int64_t) 1), cells);
    const bool ok = (sts.empty() || (qsa_rope_grow(*sts[0], rope_cells) &&
                            (!s.rope_level || qsa_rope_yarn_fit(*sts[0], rope_cells)))) &&
           qsa_slots_grow(sts, cells);
    if (ok) session_window_fit(s, cells);   // SAGUARO_KV_RESIDENT_ELASTIC: soft, after the correctness arrays (design 3.6)
    return ok;
}

int64_t session_vram_need(const SessionState& s, int64_t cells, int64_t rope_cells) {
    const std::vector<const QsaState*> sts = session_states(s);
    cells = std::min<int64_t>(std::max<int64_t>(cells, 1), s.max_cells);
    rope_cells = rope_cells <= 0 ? cells : std::min(std::max(rope_cells, (int64_t) 1), cells);
    return (sts.empty() ? 0
                        : qsa_rope_need(*sts[0], rope_cells) + (s.rope_level ? qsa_rope_yarn_need(*sts[0], rope_cells) : 0)) +
           qsa_slots_need(sts, cells);
}


uint64_t session_host_backed(const SessionState& s) {
    uint64_t n = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) n += qsa_host_backed_bytes(s.qsa_states[s.qsa_ord0 + j]);
    return n + (s.host_follow != nullptr ? qsa_host_backed_bytes(*s.host_follow) : 0);
}

int64_t session_slot_rest(SessionState& s) {
    if (s.slot_cells < 0) return -1;
    int64_t n = 0;
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        if (s.qsa_states[s.qsa_ord0 + j].kv_mode == 0) return -1;
        n += qsa_slot_rest(s.qsa_states[s.qsa_ord0 + j]);
    }
    s.slot_cells = std::min<int64_t>(s.slot_cells, 1);
    s.resting = true;
    return n;
}

int64_t session_slot_need(const SessionState& s, int64_t cells) {
    if (s.slot_cells < 0) return 0;
    std::vector<const QsaState*> sts;
    for (int64_t j = 0; j < s.qsa_alloc; ++j) sts.push_back(&s.qsa_states[s.qsa_ord0 + j]);
    cells = std::min<int64_t>(std::max<int64_t>(cells, 1), s.max_cells);
    return (sts.empty() ? 0 : qsa_rope_need(*sts[0], cells) + (s.rope_level ? qsa_rope_yarn_need(*sts[0], cells) : 0)) +
           qsa_slots_need(sts, cells);
}

uint64_t session_slot_backed(const SessionState& s) {
    uint64_t n = 0;
    for (int64_t j = 0; s.slot_cells >= 0 && j < s.qsa_alloc; ++j) n += qsa_slot_backed_bytes(s.qsa_states[s.qsa_ord0 + j]);
    return n;
}

uint64_t session_slot_reserved(const SessionState& s) {
    uint64_t n = 0;
    for (int64_t j = 0; s.slot_cells >= 0 && j < s.qsa_alloc; ++j) n += qsa_slot_reserved_bytes(s.qsa_states[s.qsa_ord0 + j]);
    return n;
}

void session_release(SessionState& s) {
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (s.qsa_states[j].owns_rope) {
            strata::kernels::rope_table_release(s.qsa_states[j].cos_tab);
            qsa_rope_release(s.qsa_states[j].cos_tab);
            s.qsa_states[j].owns_rope = false;
        }
}

#if defined(SAGUARO_GPU_METAL)
}  // namespace strata::core
namespace strata::metal_engine {
// metal/src/engine/window.cpp: the running state of the window slot holding `ss` back to a new sequence's
void window_reset(const strata::core::SessionState* ss);
}  // namespace strata::metal_engine
namespace strata::core {
#endif

void session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream) {
    s.rope_level = 0;   // a fresh conversation starts plain (SAGUARO_YARN_ELASTIC)
    s.resting = false;
#if defined(SAGUARO_GPU_METAL)
    // the running state lives in the Metal decode window; the session's own device buffers are not read there
    (void) g; (void) R_init; (void) stream;
    strata::core::model_step().window_reset(&s);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
    return;
#endif
    cudaStream_t cs = (cudaStream_t) stream;
    // the residual: `hc` copies of the one vector a caller hands in.  A real sequence's first token is the
    // embedding broadcast to every stream, which is the reference's own initial condition.
    if (R_init != nullptr && s.block.R != nullptr) {
        for (int64_t c = 0; c < g.hc; ++c)
            cudaMemcpyAsync(s.block.R + (size_t) c * g.n_embd, R_init, (size_t) g.n_embd * 4,
                            cudaMemcpyDeviceToDevice, cs);
    } else if (s.block.R != nullptr) {   // (a batch slot has no residual of its own)
        cudaMemsetAsync(s.block.R, 0, (size_t) g.hc * g.n_embd * 4, cs);
    }
    // every owned GDN layer's recurrence and conv history
    cudaMemsetAsync(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs);
    // and every owned QSA layer's cache and indexer
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], g, stream);
    // **AND THE PLE'S CONV HISTORY AND TOKEN WINDOW.**  A sequence that started with a warm history would
    // convolve over rows belonging to a different sequence - the conv reads NG_HIST previous NORMALIZED rows,
    // so a stale one is a real contribution and not a zero.  The token window resets to `NG_HIST`-many nulls
    // for the same reason: `ngram_rows` treats a missing predecessor as the EOS cut, which is what a sequence
    // boundary IS.
    cudaMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(), cs);
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

/// Sets `s.gdn.state`/`conv_state` for `layer`, which is what makes one layer's GDN state its own.  Shared by
/// the direct and captured paths so the two cannot disagree about which slice a layer owns.
void gdn_point_at(const ModelGeometry& g, int64_t layer, SessionState& s) {
    if (is_qsa_layer(g, layer)) return;
    int64_t gdn_index = 0;
    for (int64_t l = 0; l < layer; ++l) if (!is_qsa_layer(g, l)) ++gdn_index;
    s.gdn.state = s.gdn_state + (size_t) (gdn_index - s.gdn_ord0) * gdn_state_floats(g);
    s.gdn.conv_state = s.gdn.state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
}

/// The per-token staging every QSA layer's captured H2D reads FROM.  Must run before each replay: the graphs
/// captured the SOURCE POINTER, not the value, and that is exactly why the buffers are pinned and fixed.
void stage_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s) {
    const strata::kernels::QsaShapes sh = qsa_shapes(g);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        QsaState& q = s.qsa_states[s.qsa_ord0 + j];
        qsa_step_fill(q.host_step, pos, sh);
        for (int64_t h = 0; h < g.n_head; ++h) q.host_pos[h] = (int32_t) (pos_base + pos);
    }
}

// P125z2: the fold over the session's streamed states' elastic-pool epochs. Review #11 nit 7: the fold
// streams the states one step at a time (qsa_host_epoch_fold_step, the array fold's own formula in ordinal
// order) - the fixed 256-entry buffer silently dropped every state past 256 from the fold.
uint64_t session_host_epoch(const SessionState& s) {
    uint64_t f = strata::core::kHostEpochFoldSeed;
    if (s.qsa_states != nullptr)
        for (int64_t i = s.qsa_ord0; i < s.qsa_ord0 + s.qsa_alloc; ++i)
            f = strata::core::qsa_host_epoch_fold_step(&s.qsa_states[i], f);
    return f;
}

// P125z2 FIX-FIRST 3: the stale-epoch check only closes the replay race when it runs INSIDE the pools' reader
// gates (enter -> check -> launch), so a give-back cannot complete between the epoch a replay reads and the
// graph launches that bake those very host bases. A captured graph with a dead base is refused; a graph whose
// bases are current is launched while every pool it could read is fenced off - and the give-back's exclusive
// hold then drains the queued kernels with its device sync before it unregisters anything. The guards are held
// across the ENQUEUE only, never across a synchronize: the caller leaves them (this guard destructs) before any
// stream sync in the replay. The fold is read as of entry (under the read hold), so a bump that lands after
// entry cannot slip past a "current" answer. Re-entrant per thread (host_gate.hpp), so a session replay that
// nests another guarded enqueue is safe. With the feature OFF every host_gate is null: zero gates entered, the
// fold is the constant, and every check below is inert exactly as before.
class SessionHostReadGuards {
    // Review #11 nit 7: no cap. The fixed sts_[256]/entered_[256] silently left every state past 256 out of
    // the fold AND out of the gate set - the same silent mistake HostGateSet's vector replaced in round #10,
    // one array away. The vectors match HostGateSet's shape (the vector was that fix's accepted cost; the
    // gate list itself is uncapped since FIX-FIRST 4, so a 96-gate hold stays re-entrant).
    std::vector<const QsaState*> fold_;     // every streamed state with an elastic gate (the gates to enter)
    std::vector<const QsaState*> entered_;  // one per DISTINCT pool gate (states can share a pool), enter order

public:
    uint64_t epoch = 0;
    explicit SessionHostReadGuards(const SessionState& s) {
        if (s.qsa_states != nullptr)
            for (int64_t i = s.qsa_ord0; i < s.qsa_ord0 + s.qsa_alloc; ++i)
                if (s.qsa_states[i].host_gate != nullptr) fold_.push_back(&s.qsa_states[i]);
        for (const QsaState* st : fold_) {   // one enter per DISTINCT pool gate
            bool dup = false;
            for (const QsaState* q : entered_)
                if (q->host_gate == st->host_gate) { dup = true; break; }
            if (!dup) { strata::core::host_gate_enter(*st->host_gate); entered_.push_back(st); }
        }
        // the fold as of entry, under the read hold. Review #12 nit 6: it IS session_host_epoch (one function,
        // so the stamp taken here and the check generate.cpp recomputes cannot disagree - cfbb7272c was two
        // hand-kept copies with different seeds).
        epoch = session_host_epoch(s);
    }
    ~SessionHostReadGuards() { release(); }
    /// Leaves every gate entered (idempotent, so the destructor is a no-op after an explicit release). Used by
    /// the loops that enqueue across several launches and then synchronise once: they release right before that
    /// final sync so no guard is held across it.
    void release() {
        for (size_t i = entered_.size(); i-- > 0; )
            strata::core::host_gate_leave(*entered_[i]->host_gate);
        entered_.clear();
    }
    SessionHostReadGuards(const SessionHostReadGuards&) = delete;
    SessionHostReadGuards& operator=(const SessionHostReadGuards&) = delete;
};

bool session_capture(const WeightTable& tables, const ModelGeometry& g, SessionState& s, const float* parts,
                     SessionGraphs& gr, std::string& err, bool split, int64_t layer_lo, int64_t layer_hi) {
    if (gr.captured) return true;
    // P125z2 review #11 F3: a capture bakes the host bases LAYER BY LAYER, so it holds the pools' reader
    // gates across itself and stamps the epoch AT ENTRY (the stamp used to be taken after the body: a
    // grow/trim between layer l's base read and that stamp produced a graph stamped NEWER than the bases
    // it baked - a replay whose check passes while it writes through an alias that was unregistered under
    // it; the drafter/verifier captures stamped before their bodies, which is the safe order). Under the
    // read hold no give-back can start at all: its exclusive waits for the capture, and so does its
    // cudaDeviceSynchronize - which used to be able to land mid-capture (now mid-serve, not just at
    // startup), both baking a base being unregistered and invalidating the capture outright. Capture
    // RECORDS only (a synchronize inside a capture is illegal), and cudaGraphInstantiate waits on no
    // stream, so no guard here crosses a synchronize the way the verify recaptures used to.
    strata::core::SessionHostReadGuards host_read(s);
    gr.host_epoch = host_read.epoch;   // the fold as of entry == the bases every layer of the body reads
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    gr.execs = new cudaGraphExec_t[(size_t) g.n_layers]();
    gr.posts = new cudaGraphExec_t[(size_t) g.n_layers]();
    for (int64_t i = 0; i < g.n_layers; ++i) gr.posts[i] = nullptr;
    if (split) {
        gr.preA = new cudaGraphExec_t[(size_t) g.n_layers]();
        gr.preB = new cudaGraphExec_t[(size_t) g.n_layers]();
        for (int64_t i = 0; i < g.n_layers; ++i) { gr.preA[i] = nullptr; gr.preB[i] = nullptr; }
        for (int k = 0; k < 5; ++k) {
            gr.preP[k] = new cudaGraphExec_t[(size_t) g.n_layers]();
            for (int64_t i = 0; i < g.n_layers; ++i) gr.preP[k][i] = nullptr;
        }
    }
    gr.split_captured = split;
    gr.n = 0;

    int64_t qsa_index = s.qsa_ord0;
    for (int64_t l = layer_lo; l < layer_hi; ++l) {
        gdn_point_at(g, l, s);
        const bool qsa = is_qsa_layer(g, l);
        QsaState& qst = qsa ? s.qsa_states[qsa_index] : s.qsa_states[s.qsa_primary()];

        // **TWO GRAPHS PER LAYER, SPLIT AT THE ROUTER.**  `pre` ends with the doorbell rung; the host then runs
        // the CPU pool on what it published; `post` combines those experts with THIS layer's weights.  Capturing
        // them together is what the old single graph could not do, and the reason it could not is that
        // `moe_combine` needs the pool's answer and the pool needs the router's.
        auto capture = [&](bool post, cudaGraphExec_t* out, const char* what, int half = 0,
                           int stage_prefix = 0) -> bool {
            cudaStream_t cs = nullptr;
            if (cudaStreamCreate(&cs) != cudaSuccess) {
                err = std::string("session_capture: stream create failed");
                return false;
            }
            if (strata::core::begin_capture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                err = "session_capture: begin failed at layer " + std::to_string(l);
                return false;
            }
            err.clear();
            // R0.9: `half` is 0 for every mode except the split capture, where it selects a prefix of the
            // stages so the mixer and the FFN-front-plus-router can be timed separately.
            const bool ok = post
                                ? block_layer_post(tables, g, l, s.k, s.moe, s.block, parts, (void*) cs, err)
                                : block_layer_pre(tables, g, l, 0, 0, s.gdn, qst, s.qsa_bufs, s.moe, s.k,
                                                  s.block, (void*) cs, err, s.db, s.ple.ready() ? &s.ple : nullptr,
                                                  half, stage_prefix);
            if (!ok) {
                err = "session_capture: " + std::string(what) + " layer " + std::to_string(l) + ": " + err;
                return false;
            }
            cudaGraph_t graph = nullptr;
            const cudaError_t ce = strata::core::end_capture(cs, &graph);
            cudaStreamDestroy(cs);
            if (ce != cudaSuccess) {
                err = "session_capture: " + std::string(what) + " layer " + std::to_string(l) + ": " +
                      cudaGetErrorString(ce) + " (a synchronous call in the layer?)";
                return false;
            }
            if (cudaGraphInstantiate(out, graph, 0) != cudaSuccess) {
                err = "session_capture: instantiate failed at layer " + std::to_string(l);
                return false;
            }
            cudaGraphDestroy(graph);
            return true;
        };
        if (!capture(/*post=*/false, &gr.execs[l], "pre")) return false;
        if (!capture(/*post=*/true, &gr.posts[l], "post")) return false;
        if (split) {
            if (!capture(/*post=*/false, &gr.preA[l], "preA", /*half=*/1)) return false;
            if (!capture(/*post=*/false, &gr.preB[l], "preB", /*half=*/2)) return false;
            // Prefixes 1..5, ALL through the new parameter - including the fifth, so that it and the fourth
            // differ only in the one stage between them and not in how many nodes their graphs carry.
            for (int k = 1; k <= 5; ++k)
                if (!capture(/*post=*/false, &gr.preP[k - 1][l], "preP", /*half=*/0, /*stage_prefix=*/k))
                    return false;
        }
        ++gr.n;
        if (qsa) ++qsa_index;
    }
    gr.captured = true;
    // (P125z2 review #11 F3: gr.host_epoch was stamped here - AFTER the body. It is stamped at entry now,
    // under the same read hold, where the epoch cannot move between the layer base reads and the stamp.)
    gr.parts_dev = const_cast<float*>(parts);   // the address the graphs baked in; the loop copies here
    return true;
}

bool session_replay(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                    void* stream, std::string& err) {
    strata::core::SessionHostReadGuards host_read(s);   // P125z2 FIX-FIRST 3: enter -> check -> launch, gated
    if (strata::core::host_graph_stale(gr.host_epoch, host_read.epoch)) {
        err = "session_replay: the host copies were re-registered since capture";   // P125z2
        return false;
    }
    if (!gr.captured || gr.n != g.n_layers) { err = "session_replay: not captured"; return false; }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const cudaError_t e = cudaGraphLaunch(gr.execs[l], cs);
        if (e != cudaSuccess) {
            err = "session_replay: layer " + std::to_string(l) + ": " + cudaGetErrorString(e);
            return false;
        }
    }
    return true;   // the read guards leave here (the enqueues are done; the caller's sync is outside them)
}

bool session_replay_full(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                         SessionGraphs& gr, void* stream, std::string& err) {
    strata::core::SessionHostReadGuards host_read(s);   // P125z2 FIX-FIRST 3: enter -> check -> launch, gated
    if (strata::core::host_graph_stale(gr.host_epoch, host_read.epoch)) {
        err = "session_replay_full: the host copies were re-registered since capture";   // P125z2
        return false;
    }
    if (!gr.captured || gr.n != g.n_layers || gr.posts == nullptr) {
        err = "session_replay_full: not captured with post graphs";
        return false;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        // `pre[l]` then `post[l]`, in the order `session_loop` uses.  The two are ordered on one stream, and
        // `post[l]` reads what `pre[l]` wrote, so they cannot be reordered or run concurrently.
        cudaError_t e = cudaGraphLaunch(gr.execs[l], cs);
        if (e != cudaSuccess) {
            err = "session_replay_full: pre[" + std::to_string(l) + "]: " + cudaGetErrorString(e);
            return false;
        }
        e = cudaGraphLaunch(gr.posts[l], cs);
        if (e != cudaSuccess) {
            err = "session_replay_full: post[" + std::to_string(l) + "]: " + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool session_replay_stages_per_layer(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                     SessionGraphs& gr, void* stream, std::vector<double>& mixer_per_layer,
                                     double& ms_ffn, double& ms_post, std::string& err) {
    if (!gr.split_captured || gr.preA == nullptr || gr.preB == nullptr) {
        err = "session_replay_stages: not captured with the split";
        return false;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);

    // Four events PER LAYER rather than four reused ones: reusing them would need a synchronisation after
    // every layer to read them before the next launch overwrote them, and a per-layer sync would report the
    // serialised time rather than the graph's.
    const int64_t n = g.n_layers;
    std::vector<cudaEvent_t> ev((size_t) (n * 4));
    for (auto& e : ev) {
        if (cudaEventCreate(&e) != cudaSuccess) { err = "session_replay_stages: event create"; return false; }
    }
    struct Free {
        std::vector<cudaEvent_t>* v;
        ~Free() { for (auto& e : *v) cudaEventDestroy(e); }
    } frees{&ev};

    {   // P125z2 FIX-FIRST 3: the epoch check and the split launches are gated together (enter -> check -> launch);
        // the guards leave before the sync below, so none is held across it.
        strata::core::SessionHostReadGuards host_read(s);
        if (strata::core::host_graph_stale(gr.host_epoch, host_read.epoch)) {
            err = "stages: the host copies were re-registered since capture";   // P125z2
            return false;
        }
        for (int64_t l = 0; l < n; ++l) {
            cudaEventRecord(ev[(size_t) (l * 4 + 0)], cs);
            if (cudaGraphLaunch(gr.preA[l], cs) != cudaSuccess) { err = "stages: preA"; return false; }
            cudaEventRecord(ev[(size_t) (l * 4 + 1)], cs);
            if (cudaGraphLaunch(gr.preB[l], cs) != cudaSuccess) { err = "stages: preB"; return false; }
            cudaEventRecord(ev[(size_t) (l * 4 + 2)], cs);
            if (cudaGraphLaunch(gr.posts[l], cs) != cudaSuccess) { err = "stages: post"; return false; }
            cudaEventRecord(ev[(size_t) (l * 4 + 3)], cs);
        }
    }
    if (cudaStreamSynchronize(cs) != cudaSuccess) { err = "stages: final sync"; return false; }

    mixer_per_layer.assign((size_t) n, 0.0);
    ms_ffn = 0; ms_post = 0;
    for (int64_t l = 0; l < n; ++l) {
        float a = 0, b = 0, c = 0;
        cudaEventElapsedTime(&a, ev[(size_t) (l * 4 + 0)], ev[(size_t) (l * 4 + 1)]);
        cudaEventElapsedTime(&b, ev[(size_t) (l * 4 + 1)], ev[(size_t) (l * 4 + 2)]);
        cudaEventElapsedTime(&c, ev[(size_t) (l * 4 + 2)], ev[(size_t) (l * 4 + 3)]);
        mixer_per_layer[(size_t) l] = (double) a;
        ms_ffn += b; ms_post += c;
    }
    return true;
}

bool session_replay_stages(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                           SessionGraphs& gr, void* stream, double& ms_mixer, double& ms_ffn, double& ms_post,
                           std::string& err) {
    // P125z2 FIX-FIRST 3: the epoch check moved into session_replay_stages_per_layer, where it runs inside the
    // pools' reader gates together with the split launches (a check outside the gate still races a give-back).
    std::vector<double> per;
    if (!session_replay_stages_per_layer(g, pos, pos_base, s, gr, stream, per, ms_ffn, ms_post, err)) return false;
    ms_mixer = 0;
    for (double v : per) ms_mixer += v;
    return true;
}

bool session_replay_stage_sweep(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                SessionGraphs& gr, void* stream, int k, double& ms, std::string& err) {
    if (!gr.split_captured || gr.preP[0] == nullptr) {
        err = "session_replay_stage_sweep: not captured with the split";
        return false;
    }
    if (k < 1 || k > 5) { err = "session_replay_stage_sweep: k must be 1..5"; return false; }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);

    cudaEvent_t a, b;
    if (cudaEventCreate(&a) != cudaSuccess || cudaEventCreate(&b) != cudaSuccess) {
        err = "session_replay_stage_sweep: event create";
        return false;
    }
    {   // P125z2 FIX-FIRST 3: the check and the sweep's launches run gated; the guards leave before the sync.
        strata::core::SessionHostReadGuards host_read(s);
        if (strata::core::host_graph_stale(gr.host_epoch, host_read.epoch)) {
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            err = "session_replay_stage_sweep: the host copies were re-registered since capture";   // P125z2
            return false;
        }
        cudaEventRecord(a, cs);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const cudaError_t e = cudaGraphLaunch(gr.preP[k - 1][l], cs);
            if (e != cudaSuccess) {
                cudaEventDestroy(a);
                cudaEventDestroy(b);
                err = std::string("session_replay_stage_sweep: launch: ") + cudaGetErrorString(e);
                return false;
            }
        }
        cudaEventRecord(b, cs);
    }
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        err = "session_replay_stage_sweep: sync";
        return false;
    }
    float v = 0;
    cudaEventElapsedTime(&v, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    ms = (double) v;
    return true;
}

bool session_replay_stage_prefixes(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                   SessionGraphs& gr, void* stream, std::vector<double>& stage_ms,
                                   std::vector<double>& mixer_per_layer, std::string& err) {
    if (!gr.split_captured || gr.preP[0] == nullptr) {
        err = "session_replay_stage_prefixes: not captured with the split";
        return false;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);
    const int64_t n = g.n_layers;
    const size_t r_floats = (size_t) g.hc * (size_t) g.n_embd;

    float* saved = nullptr;
    {   // p2-route-allocs (MEM-1): the replay's saved residual is step scratch
        strata::mem_route::Scope scratch_scope{strata::mem_route::Owner::scratch};
        if (strata::mem_route::routed_cudaMalloc((void**) &saved, r_floats * sizeof(float)) != cudaSuccess) {
            err = "session_replay_stage_prefixes: could not save the residual";
            return false;
        }
    }
    std::vector<cudaEvent_t> ev((size_t) (n * 6));
    bool ev_ok = true;
    for (auto& e : ev) if (cudaEventCreate(&e) != cudaSuccess) { ev_ok = false; break; }
    if (!ev_ok) {
        for (auto& e : ev) cudaEventDestroy(e);
        cudaFree(saved);
        err = "session_replay_stage_prefixes: event create";
        return false;
    }
    struct Cleanup {
        std::vector<cudaEvent_t>* v;
        float* p;
        ~Cleanup() { for (auto& e : *v) cudaEventDestroy(e); cudaFree(p); }
    } cleanup{&ev, saved};

    double t[5] = {0, 0, 0, 0, 0};
    mixer_per_layer.assign((size_t) n, 0.0);
    {   // P125z2 FIX-FIRST 3: the check and the prefix launches run gated; the guards leave before the sync.
        strata::core::SessionHostReadGuards host_read(s);
        if (strata::core::host_graph_stale(gr.host_epoch, host_read.epoch)) {
            err = "session_replay_stage_prefixes: the host copies were re-registered since capture";   // P125z2
            return false;
        }
        for (int64_t l = 0; l < n; ++l) {
            // The residual as this layer receives it, before any prefix has advanced it.
            cudaMemcpyAsync(saved, s.block.R, r_floats * sizeof(float), cudaMemcpyDeviceToDevice, cs);
            for (int k = 1; k <= 5; ++k) {
                if (k > 1) cudaMemcpyAsync(s.block.R, saved, r_floats * sizeof(float), cudaMemcpyDeviceToDevice, cs);
                cudaEventRecord(ev[(size_t) (l * 6 + k - 1)], cs);
                const cudaGraphExec_t ge = (k == 5) ? gr.execs[l] : gr.preP[k - 1][l];
                const cudaError_t e = cudaGraphLaunch(ge, cs);
                if (e != cudaSuccess) {
                    err = std::string("session_replay_stage_prefixes: launch prefix ") + std::to_string(k) + ": " +
                          cudaGetErrorString(e);
                    return false;
                }
            }
            cudaEventRecord(ev[(size_t) (l * 6 + 5)], cs);
        }
    }
    if (cudaStreamSynchronize(cs) != cudaSuccess) { err = "prefixes: final sync"; return false; }

    float t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0;
    for (int64_t l = 0; l < n; ++l) {
        float a = 0, b = 0, c = 0, d = 0, e = 0;
        cudaEventElapsedTime(&a, ev[(size_t) (l * 6 + 0)], ev[(size_t) (l * 6 + 1)]);
        cudaEventElapsedTime(&b, ev[(size_t) (l * 6 + 1)], ev[(size_t) (l * 6 + 2)]);
        cudaEventElapsedTime(&c, ev[(size_t) (l * 6 + 2)], ev[(size_t) (l * 6 + 3)]);
        cudaEventElapsedTime(&d, ev[(size_t) (l * 6 + 3)], ev[(size_t) (l * 6 + 4)]);
        cudaEventElapsedTime(&e, ev[(size_t) (l * 6 + 4)], ev[(size_t) (l * 6 + 5)]);
        t1 += a; t2 += b; t3 += c; t4 += d; t5 += e;
        mixer_per_layer[(size_t) l] = (double) c;   // prefix 3 IS the mixer: stages 0..2
    }
    t[0] = t1;
    t[1] = t2 - t1;
    t[2] = t3 - t2;
    t[3] = t4 - t3;
    t[4] = t5 - t4;
    stage_ms.assign(t, t + 5);
    return true;
}

// (P125z2 nit: the former free `graphs_stale(SessionState&, SessionGraphs&)` was dead - no header declaration,
// no caller - and every replay entry now makes the gated epoch comparison itself, so it is removed.)

void session_graphs_free(SessionGraphs& gr) {
    if (gr.execs) {
        for (int64_t i = 0; i < gr.n; ++i) cudaGraphExecDestroy(gr.execs[i]);
        delete[] gr.execs;
    }
    if (gr.posts) {
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.posts[i] != nullptr) cudaGraphExecDestroy(gr.posts[i]);
        delete[] gr.posts;
    }
    if (gr.preA) {
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.preA[i] != nullptr) cudaGraphExecDestroy(gr.preA[i]);
        delete[] gr.preA;
    }
    if (gr.preB) {
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.preB[i] != nullptr) cudaGraphExecDestroy(gr.preB[i]);
        delete[] gr.preB;
    }
    for (int k = 0; k < 5; ++k) {
        if (gr.preP[k] == nullptr) continue;
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.preP[k][i] != nullptr) cudaGraphExecDestroy(gr.preP[k][i]);
        delete[] gr.preP[k];
        gr.preP[k] = nullptr;
    }
    gr.preA = nullptr;
    gr.preB = nullptr;
    gr.split_captured = false;
    gr.posts = nullptr;
    gr.execs = nullptr;
    gr.parts_dev = nullptr;
    gr.n = 0;
    gr.captured = false;
}

bool SessionLoopScratch::init(size_t parts_bytes_in, std::string& err) {
    if (y_miss != nullptr || probe != nullptr) {
        err = "SessionLoopScratch::init: already initialised";
        return false;
    }
    parts_bytes = parts_bytes_in;
    // MAPPED as well as pinned: the token graph's handoff kernel reads it through its device pointer.
    if (strata::core::host_alloc_guarded((void**) &y_miss, parts_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        err = "SessionLoopScratch: cudaHostAlloc for the pool's staging failed";
        return false;
    }
    std::memset(y_miss, 0, parts_bytes);
    if (cudaEventCreate(&probe) != cudaSuccess) {
        err = "SessionLoopScratch: cudaEventCreate failed";
        free();
        return false;
    }
    // **PIN THE HOST ONCE, NOT ONCE PER TOKEN.**  `ExpertPool` builds its workers from `physical_cores(true)`,
    // which drops the first physical core so the host loop can spin without taking a worker's cycles - and
    // nothing in the pool can pin the host, so if this does not happen the spin is free to land on a worker's
    // core or its SMT sibling.  The symptom is not an error: it is a CPU path at 26.9 GB/s where the same pool
    // runs at 36.32.  It was being done and undone on EVERY token, which is a syscall pair on the critical path
    // for a property that wants to hold for the whole session.
    // The host's core is the pool's reserved one: the first physical core, or the last with --host-core last (F12),
    // or the first core's SMT sibling with --host-core sibling.
    const int host_core = strata::kernels::cpu::planned_host_core();
    if (host_core >= 0) {
        pinned_core = strata::kernels::cpu::pin_current_thread(host_core);
        pinned = pinned_core.valid;
    } else {
        const std::vector<int> cores = strata::kernels::cpu::physical_cores(false);
        if (!cores.empty()) {
            pinned_core = strata::kernels::cpu::pin_current_thread(cores[0]);
            pinned = pinned_core.valid;
        }
    }
    strata::platform::name_this_thread("saguaro-host");
    strata::aux_cpus::note_owned_thread();   // the host: --aux-cpus leaves it where it is
    return true;
}

void SessionLoopScratch::free() {
    // Restores the caller's affinity on every path, including teardown: a library that silently leaves its
    // caller's thread nailed to one core is worse than one that never pinned at all.
    if (pinned) {
        strata::kernels::cpu::restore_thread_affinity(pinned_core);
        pinned = false;
        pinned_core = {};
    }
    if (probe != nullptr) { cudaEventDestroy(probe); probe = nullptr; }
    if (y_miss != nullptr) { strata::core::host_free_guarded(y_miss); y_miss = nullptr; }
    parts_bytes = 0;
}

bool session_loop(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                  PoolFn pool, HitFn hits, void* user, bool overlap, void* stream, std::string& err,
                   float* dump_layers, SessionLoopScratch* scratch) {
    if (!gr.captured || gr.n != g.n_layers) { err = "session_loop: not captured"; return false; }
    if (gr.parts_dev == nullptr) { err = "session_loop: the graphs were captured without a parts buffer"; return false; }
    if (s.db == nullptr) { err = "session_loop: no doorbell; the loop has nothing to poll"; return false; }
    // P125z2 FIX-FIRST 3: enter the pools' reader gates, THEN read the epoch, THEN launch (held across the
    // per-layer graph launches below, so no give-back can unregister a base between the epoch a layer reads and
    // the launch that baked it). It is released right before the final sync, so it spans no synchronisation on
    // the overlap (serving) path - only the `!overlap` comparison arm's per-layer sync, which is a benchmark
    // arm and cannot deadlock (the queued work completes while the exclusive holder waits to drain us).
    strata::core::SessionHostReadGuards host_read(s);
    if (strata::core::host_graph_stale(gr.host_epoch, host_read.epoch)) {
        err = "session_loop: the host copies were re-registered since capture";   // P125z2
        return false;
    }


    cudaStream_t cs = (cudaStream_t) stream;
    const int64_t k = s.k;
    const size_t parts_bytes = (size_t) k * g.n_embd * 4;
    ++gr.calls_total;

    // ================================ THE POSITION, WHICH THIS LOOP NEVER STAGED ================================
    //
    // **EVERY TOKEN AFTER THE FIRST USED TO REPLAY POSITION 0.**  The QSA layers read their per-token counts from
    // `st.step` and `st.pos_dev`, which are DEVICE buffers filled by an H2D copy captured INTO each graph.  A
    // graph bakes the SOURCE POINTER, not the value - so the copy re-reads the pinned host buffers on every
    // replay, and those hold whatever was last written there.  `session_capture` left them at position 0.
    //
    // `layer.hpp` documents the requirement this loop was missing: "The per-token staging every QSA layer's
    // captured H2D reads FROM.  Must run before each replay: the graphs captured the SOURCE POINTER, not the
    // value, and that is exactly why the buffers are pinned and fixed."  `session_replay` calls `stage_token`;
    // `session_loop` did not.  **A single-token test cannot see a position that never advances** - which is why
    // the whole suite passed while a 20-token prompt rotated every token at position 0.
    stage_token(g, pos, pos_base, s);

    // ---- **THE TOKEN PATH ALLOCATES NOTHING (P2.T10, review finding H3).**
    //
    // Everything this loop needs on the host - the pinned staging for the pool's answer, the doorbell probe
    // event, and the host pin - lives in a `SessionLoopScratch` owned by the SESSION and passed in.  It used to
    // be created here, once per token, and `cudaFreeHost` at the end of the call IMPLICITLY SYNCHRONISES THE
    // DEVICE, so every token finished with a device-wide sync that nothing had asked for.  A comment here said
    // "allocated once"; once per token is not once.
    //
    // Passing `nullptr` keeps the old behaviour so existing callers and tests are unaffected: the loop builds a
    // local scratch and frees it on every exit path below, including the error returns.
    SessionLoopScratch local;
    if (scratch == nullptr) {
        if (!local.init(parts_bytes, err)) return false;
        scratch = &local;
    }
    struct LocalFree {
        SessionLoopScratch* p;
        ~LocalFree() { if (p != nullptr) p->free(); }
    } local_free{scratch == &local ? &local : nullptr};
    if (scratch->parts_bytes != parts_bytes) {
        err = "session_loop: the scratch was sized for a different k or n_embd";
        return false;
    }

    // HOST-side staging for the pool's answer.  It is copied to `gr.parts_dev` before the next launch, on the
    // same stream, so the ordering is the stream's and no captured node is needed for it.
    //
    // ---- **PINNED, BECAUSE A COPY FROM PAGEABLE MEMORY IS NOT ASYNCHRONOUS AT ALL.**
    //
    // `cudaMemcpyAsync` with a pageable source cannot DMA: the driver first memcpys the bytes into an internal
    // pinned bounce buffer, SYNCHRONOUSLY, on this thread, and only then enqueues the transfer.  So the "async"
    // copy would be a blocking memcpy plus a driver round trip, on the critical path of all 48 layers.  The
    // doorbell's `h_x_f` is `cudaHostAlloc(Mapped)` for exactly this reason and this buffer is the same kind of
    // object.
    float* y_miss = scratch->y_miss;
    cudaEvent_t probe = scratch->probe;

    // the first layer has no previous layer's experts: `y_miss` starts at zero, which is what "hits are empty
    // in this phase" means once every miss has been computed
    cudaMemcpyAsync(gr.parts_dev, y_miss, parts_bytes, cudaMemcpyHostToDevice, cs);
    doorbell_reset(*s.db);
    uint32_t expected = 0;

    // **`pre[0]` IS LAUNCHED BEFORE THE LOOP SO EVERY ITERATION HAS THE SAME SHAPE**: poll the ring that
    // `pre[l]` published, run the pool on it, combine, then start layer `l+1`'s `pre`.
    //
    // SLOT 0 OF THE DUMP IS THE INPUT, not a layer output.  `s.R` holds the embedding broadcast to every stream
    // when this function is entered, which is the reference's `hc_init` node - so dumping it here is what splits
    // "the input to layer 0 is already wrong" from "layer 0 is wrong".
    if (dump_layers != nullptr) {
        const size_t n = (size_t) g.hc * (size_t) g.n_embd;
        const cudaError_t de = cudaMemcpyAsync(dump_layers, s.R, n * sizeof(float), cudaMemcpyDeviceToHost, cs);
        if (de != cudaSuccess) {
            err = "session_loop: dump the input residual: " + std::string(cudaGetErrorString(de));
            return false;
        }
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        const cudaError_t le = cudaGraphLaunch(gr.execs[0], cs);
        if (le != cudaSuccess) {
            err = "session_loop: launch pre[0]: " + std::string(cudaGetErrorString(le));
            return false;
        }
        cudaEventRecord(probe, cs);
        (void) t0;
    }

    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto t_launch = std::chrono::steady_clock::now();

        // ---- poll for the ring.  **THE DRIVER CALL IS NOW A FALLBACK, NOT THE MECHANISM.**
        const uint32_t want = ++expected;
        bool rang = false;
        bool mid_graph = false;
        // VOLATILE, because the device writes this through mapped pinned memory and a cached host line would
        // never see it.  Read through a volatile pointer so the compiler re-issues the load every iteration -
        // otherwise this whole spin collapses into `while (true) { }`.
        volatile uint32_t* const seq = s.db->h_seq;
        for (;;) {
            // **THE PER-ITERATION DRIVER CALL IS REQUIRED, AND THREE EXPERIMENTS NOW SAY SO.**  Round 287
            // throttled this to one call in 64 and broke tests 51 and 56; adding `__threadfence_system()` to
            // `doorbell_ring_kernel` and a volatile read here, then throttling, broke them again.  So the call
            // is not merely flushing submission (round 195's reading) and it is not a missing fence either: on
            // this driver, the device's write to mapped pinned memory becomes host-visible only when the driver
            // is entered.  The fence and the volatile read are kept because they are correct and cost nothing -
            // without them the ring's ordering against `x_f`/`ids`/`weights` is unstated - but they do not
            // remove the need for the call, and nothing here should be read as claiming they do.
            const cudaError_t q = cudaEventQuery(probe);
            if (!rang && *seq >= want) {
                rang = true;
                mid_graph = (q != cudaSuccess);
            }
            if (q == cudaSuccess) break;                 // the graph has ended
            if (q != cudaErrorNotReady) {
                err = "session_loop: query at layer " + std::to_string(l) + ": " + cudaGetErrorString(q);
                return false;
            }
            if (rang) break;                             // rung, and the graph is still running: the overlap
            STRATA_SPIN_PAUSE();
        }
        if (mid_graph) ++gr.rings_mid_graph;
        // the window, from just before the launch to the instant the ring was seen
        const auto t_ring = std::chrono::steady_clock::now();
        gr.ms_to_ring += std::chrono::duration<double, std::milli>(t_ring - t_launch).count();
        if (!rang) {
            // The graph finished without the ring being observed.  `h_seq` is monotonic, so this is not a race
            // - it means the ring never happened, which is the failure round 199 found in a captured event.
            err = "session_loop: layer " + std::to_string(l) + " ended without ringing";
            return false;
        }

        // ---- **THE GPU'S HALF GOES FIRST, SO IT RUNS WHILE THE CPU DOES ITS HALF.**  `Launch` only enqueues:
        // the quantize and the grouped expert kernel land on `main_cs` and the GPU starts on them immediately,
        // while the host is still inside `pool` below.  Nothing here waits.
        if (hits != nullptr) hits(user, cs, HitPhase::Launch, s.db->h_ids, k);

        // ---- the pool, on the bytes the doorbell published.  **THESE ARE LAYER `l`'s EXPERTS.**
        if (pool != nullptr) pool(user, s.db->h_x_f, s.db->h_ids, s.db->h_weights, g.n_embd, k, y_miss);

        // ---- **AND THEY ARE COMBINED BY LAYER `l`, NOT BY LAYER `l+1`.**
        //
        // This copy and the launch below are the whole of the L100 fix.  `moe_combine` multiplies `parts` by
        // THIS layer's `b.weights`, so `parts` must be THIS layer's expert outputs; the previous form copied
        // the pool's answer into `parts_dev` for the NEXT layer, which computed
        // `sum_j w_{l+1}[j] * expert_{ids_l,j}(x_l)` - both the selection and the input one layer stale while
        // the weights were current.  It produced finite, fluent, deterministic tokens that were not the
        // model's, and no timing test could see it.
        cudaMemcpyAsync(gr.parts_dev, y_miss, parts_bytes, cudaMemcpyHostToDevice, cs);
        // ---- **AND THEN THE COMBINE.**  Stream-ordered after the copy above, so `hit_out` is added to misses
        // that are already in `parts`, and before `post[l]`, whose `moe_combine` reads the sum.  A no-op when
        // there is no VRAM tier or nothing is resident, which is every layer until the cache warms.
        if (hits != nullptr) hits(user, cs, HitPhase::Combine, nullptr, 0);
        {
            const cudaError_t pe = cudaGraphLaunch(gr.posts[l], cs);
            if (pe != cudaSuccess) {
                err = "session_loop: launch post[" + std::to_string(l) + "]: " + cudaGetErrorString(pe);
                return false;
            }
        }
        // ---- the C1 oracle.  `s.R` now holds layer `l`'s residual and keeps it until `post[l+1]` writes it, so
        // a copy enqueued HERE - after `post[l]`, before `pre[l+1]` - is ordered correctly by the stream alone.
        // Nothing is synchronised: the loop's existing final sync is what completes these.  See the note on
        // `dump_layers` in session.hpp for why this is an enqueue and not a read.
        if (dump_layers != nullptr) {
            const size_t n = (size_t) g.hc * (size_t) g.n_embd;
            const cudaError_t de = cudaMemcpyAsync(dump_layers + (size_t) (l + 1) * n, s.R, n * sizeof(float),
                                                   cudaMemcpyDeviceToHost, cs);
            if (de != cudaSuccess) {
                err = "session_loop: dump layer " + std::to_string(l) + ": " + cudaGetErrorString(de);
                return false;
            }
        }
        if (!overlap) {
            // THE COMPARISON ARM.  The same sequence with the pipeline removed: the CPU does not start until the
            // layer is over, so nothing overlaps and the difference is attributable to the doorbell alone.
            if (cudaStreamSynchronize(cs) != cudaSuccess) {
                err = "session_loop: sync at layer " + std::to_string(l);
                return false;
            }
        }
        // ---- and layer l+1's routing starts.  `pre[l+1]` touches none of the buffers `post[l]` reads, because
        // the two are ordered on one stream and `pre[l+1]`'s first use of `bb.mixed`/`bb.inject` is its own
        // `gr_read`, which comes after `post[l]` has consumed them.
        if (l + 1 < g.n_layers) {
            const cudaError_t ne = cudaGraphLaunch(gr.execs[l + 1], cs);
            if (ne != cudaSuccess) {
                err = "session_loop: launch pre[" + std::to_string(l + 1) + "]: " + cudaGetErrorString(ne);
                return false;
            }
            cudaEventRecord(probe, cs);
        }
        // ---- **THE SECOND HALF OF THE ROUND TRIP, AND THE HALF NOTHING WAS MEASURING.**
        //
        // From seeing the ring to having queued the next `pre`.  Everything in here is a driver call, and on
        // the token path the GPU has nothing left to run for most of it - `pre[l]` has already rung, and
        // `post[l]` cannot start until this code launches it.  So this interval is GPU-idle time, and it is
        // the number that decides whether the fix is R2.4 (fewer launches per layer) or a faster kernel.
        //
        // It INCLUDES the `!overlap` synchronisation when that arm is selected, which is deliberate: that arm
        // exists to show what the pipeline is worth, and hiding its cost here would defeat the comparison.
        gr.ms_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ring).count();
    }
    host_read.release();   // P125z2 FIX-FIRST 3: every launch is queued; drop the read hold before the sync.
    if (cudaStreamSynchronize(cs) != cudaSuccess) { err = "session_loop: final sync"; return false; }
    return true;
}

bool session_token(const WeightTable& tables, const ModelGeometry& g, int64_t pos, int32_t pos_base,
                   SessionState& s, const float* parts, void* stream, bool sync_every_layer,
                   std::string& err) {
    cudaStream_t cs = (cudaStream_t) stream;
    int64_t qsa_index = 0;
    int64_t gdn_index = 0;

    for (int64_t l = 0; l < g.n_layers; ++l) {
        // THE GDN LAYERS EACH GET THEIR OWN STATE, and `GdnBuffers` carries it - so the session points the
        // shared scratch at the right slice before each call.  Sharing one state across 36 layers would make
        // every layer start from the previous layer's recurrence, which produces a perfectly finite answer.
        if (!is_qsa_layer(g, l)) {
            s.gdn.state = s.gdn_state + (size_t) gdn_index * gdn_state_floats(g);
            s.gdn.conv_state = s.gdn.state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            ++gdn_index;
        }

        err.clear();
        const bool ok = is_qsa_layer(g, l)
            ? block_layer(tables, g, l, pos, pos_base, s.gdn, s.qsa_states[qsa_index], s.qsa_bufs, s.moe, s.k,
                          s.block, parts, stream, err, nullptr, s.ple.ready() ? &s.ple : nullptr)
            : block_layer(tables, g, l, pos, pos_base, s.gdn, s.qsa_states[0], s.qsa_bufs, s.moe, s.k,
                          s.block, parts, stream, err, nullptr, s.ple.ready() ? &s.ple : nullptr);
        if (!ok) {
            err = "layer " + std::to_string(l) + ": " + err;
            return false;
        }
        if (is_qsa_layer(g, l)) ++qsa_index;

        if (sync_every_layer) {
            // THE DEBUG MODE, and its cost is the point: it is a real synchronisation after every layer, which
            // P2.X3 forbids in the fast path.  It exists to turn an ASYNCHRONOUS error - a kernel reading a
            // buffer a later layer wrote, or an out-of-range launch - into a failure AT THE LAYER THAT CAUSED
            // IT, instead of a wrong number 40 layers later or at the end of the token.
            const cudaError_t e = cudaStreamSynchronize(cs);
            if (e != cudaSuccess) {
                err = "layer " + std::to_string(l) + ": " + cudaGetErrorString(e);
                return false;
            }
        }
    }
    return true;
}

}  // namespace strata::core

namespace strata::core {

bool session_capture_token(const WeightTable& tables, const ModelGeometry& g, SessionState& s, float* parts_dev,
                           const float* y_miss_host, size_t parts_bytes, TokenGraph& tg, std::string& err,
                           const TokenHits* hits) {
    if (hits != nullptr && !hits->on()) { err = "session_capture_token: incomplete hit configuration"; return false; }
    if (tg.captured) return true;
    if (s.db == nullptr || s.db->d_flag == nullptr || s.db->d_seq == nullptr) {
        err = "session_capture_token: the doorbell has no flag";
        return false;
    }
    if (parts_dev == nullptr || y_miss_host == nullptr || parts_bytes == 0) {
        err = "session_capture_token: parts buffers are required";
        return false;
    }
    float* y_dev = nullptr;
    if (cudaHostGetDevicePointer((void**) &y_dev, const_cast<float*>(y_miss_host), 0) != cudaSuccess || !y_dev) {
        err = "session_capture_token: the parts staging is not mapped pinned memory";
        return false;
    }
    // P125z2 review #11 F3: as in session_capture - the reader gates span the capture and the epoch is
    // stamped AT ENTRY (this capture bakes every layer's host base into the one token graph, and the stamp
    // used to be taken after the instantiate: a give-back between a layer's base read and the stamp left a
    // graph stamped newer than its bases; and an ungated give-back's device sync could hit the capture).
    strata::core::SessionHostReadGuards host_read(s);
    tg.host_epoch = host_read.epoch;
    cudaStream_t cs = nullptr;
    if (cudaStreamCreate(&cs) != cudaSuccess) { err = "session_capture_token: stream create failed"; return false; }
    if (strata::core::begin_capture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaStreamDestroy(cs);
        err = "session_capture_token: begin capture failed";
        return false;
    }
    int64_t qsa_index = 0;
    bool ok = true;
    for (int64_t l = 0; l < g.n_layers && ok; ++l) {
        gdn_point_at(g, l, s);
        const bool qsa = is_qsa_layer(g, l);
        QsaState& qst = qsa ? s.qsa_states[qsa_index] : s.qsa_states[0];
        err.clear();
        ok = block_layer_pre(tables, g, l, 0, 0, s.gdn, qst, s.qsa_bufs, s.moe, s.k, s.block, (void*) cs, err, s.db,
                             s.ple.ready() ? &s.ple : nullptr);
        if (!ok) { err = "session_capture_token: pre layer " + std::to_string(l) + ": " + err; break; }
        if (hits != nullptr) {
            // After the ring (and the shared expert): the GPU's experts run while the CPU computes the misses.
            strata::kernels::moe_hit_select(s.moe.ids, hits->d_res + l * hits->n_expert, (int) s.k,
                                            (int) hits->n_expert, hits->d_slot, hits->d_dst, hits->d_count, (void*) cs);
            strata::kernels::quantize_q8_0_scaled(s.block.mixed, hits->x_q8, hits->x_scale, g.n_embd, (void*) cs);
            strata::kernels::moe_hit_grouped_s2_dev(hits->cache_base, hits->d_slot, hits->d_dst, hits->d_count, s.k,
                                                    hits->blob, hits->x_q8, hits->scratch, hits->hit_out, (void*) cs,
                                                    hits->x_scale);
        }
        strata::kernels::doorbell_wait(s.db->d_flag, s.db->d_seq, (void*) cs);
        // A kernel, not a memcpy node: a copy-engine node splits the WDDM submission (measured 67 flushes/token).
        strata::kernels::copy_from_mapped(parts_dev, y_dev, (int64_t) (parts_bytes / sizeof(float)), (void*) cs);
        if (hits != nullptr)
            strata::kernels::moe_hit_add(parts_dev, hits->hit_out, hits->d_dst, hits->d_count, s.k, g.n_embd, (void*) cs);
        ok = block_layer_post(tables, g, l, s.k, s.moe, s.block, parts_dev, (void*) cs, err);
        if (!ok) { err = "session_capture_token: post layer " + std::to_string(l) + ": " + err; break; }
        if (qsa) ++qsa_index;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = strata::core::end_capture(cs, &graph);
    cudaStreamDestroy(cs);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess) {
        err = std::string("session_capture_token: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const cudaError_t ie = cudaGraphInstantiate(&tg.exec, graph, 0);
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        err = std::string("session_capture_token: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    tg.captured = true;
    // (P125z2 review #11 F3: tg.host_epoch is stamped at entry now, under the capture's read hold.)
    tg.n_layers = g.n_layers;
    tg.y_src = y_miss_host;
    tg.parts_bytes = parts_bytes;
    return true;
}

bool session_run_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, TokenGraph& tg,
                       PoolFn pool, void* user, float* y_miss_host, void* stream, std::string& err) {
    if (!tg.captured) { err = "session_run_token: not captured"; return false; }
    if (y_miss_host != tg.y_src) { err = "session_run_token: the staging buffer is not the captured one"; return false; }
    cudaStream_t cs = (cudaStream_t) stream;
    ++tg.calls;
    {   // P125z2 FIX-FIRST 3: enter -> check -> launch, gated. The read hold drops as soon as the whole token
        // graph is ENQUEUED (it is one launch): a give-back that then takes it exclusive drains the queued
        // kernels with its device sync before it unregisters, and the host drives the doorbell below (which
        // completes that queued graph) WITHOUT the gate, so a give-back never waits on the host and vice versa.
        strata::core::SessionHostReadGuards host_read(s);
        if (strata::core::host_graph_stale(tg.host_epoch, host_read.epoch)) {
            err = "session_run_token: the host copies were re-registered since capture";   // P125z2
            return false;
        }
        stage_token(g, pos, pos_base, s);
        doorbell_reset(*s.db);
        const cudaError_t le = cudaGraphLaunch(tg.exec, cs);
        if (le != cudaSuccess) { err = std::string("session_run_token: launch: ") + cudaGetErrorString(le); return false; }
    }
    (void) cudaStreamQuery(cs);                     // one flush, so WDDM submits the graph now
    static const int flush_us = [] {
        const char* e = std::getenv("SAGUARO_TG_FLUSH_US");
        return e ? std::atoi(e) : 2000;   // 24 Sep: 0 flushes run as fast as 5 us ones; this only notices faults
    }();
    volatile uint32_t* const seq = s.db->h_seq;
    volatile uint32_t* const flag = s.db->h_flag;
    using Clock = std::chrono::steady_clock;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint32_t want = (uint32_t) (l + 1);
        const auto t0 = Clock::now();
        auto last_flush = t0;
        uint32_t spins = 0;
        progress_at("token: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            STRATA_SPIN_PAUSE();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(flush_us)) {
                // A slow ring: flush the submission queue once more, and notice a fault or a finished graph.
                last_flush = now;
                ++tg.flushes;
                const cudaError_t q = cudaStreamQuery(cs);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "session_run_token: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - t0 > std::chrono::seconds(20)) {
                err = "session_run_token: timed out waiting for layer " + std::to_string(l);
                return false;
            }
        }
        const auto t1 = Clock::now();
        progress_at("token: the CPU experts of layer", l);
        if (pool != nullptr) pool(user, s.db->h_x_f, s.db->h_ids, s.db->h_weights, g.n_embd, s.k, y_miss_host);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        *flag = want;
        const auto t2 = Clock::now();
        tg.ms_wait += std::chrono::duration<double, std::milli>(t1 - t0).count();
        tg.ms_pool += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    progress_at("token: waiting for the GPU to finish the token");
    const cudaError_t se = cudaStreamSynchronize(cs);
    if (se != cudaSuccess) { err = std::string("session_run_token: ") + cudaGetErrorString(se); return false; }
    progress_at("decode");
    progress_beat();
    return true;
}

void token_graph_free(TokenGraph& tg) {
    if (tg.exec) cudaGraphExecDestroy(tg.exec);
    tg = TokenGraph{};
}

}  // namespace strata::core
