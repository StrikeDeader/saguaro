#pragma once
// kv_host_growth.hpp - P124e: the pure arithmetic of the streamed host K/V's elastic growth
// (SAGUARO_KV_HOST_ELASTIC, layer.cpp).  The host copy of a streamed state reserves address
// space for the whole --max-context and holds RAM only for the steps its conversation has grown
// through; these helpers answer "how many pages, how many pieces, how many bytes" for one such
// copy without a GPU, so a conversation's cost follows its use and NOT --max-context.
//
// A copy's arrays (K codes, V codes, scales - `kv_per_slot`'s order) each cover `pages` logical
// pages of `per[i]` bytes; growth and pin steps are `unit` pages (SAGUARO_KV_HOST_STEP cells);
// in piece mode every array is pinned in `piece`-byte pieces (the bulk copies split at the same
// boundaries), in prefix mode (P124e: a card that cannot use a registered page's host address)
// every array is ONE registered prefix and growing re-registers it - the page count answers
// below are the same arithmetic for both.
#include <algorithm>
#include <cstdint>

namespace strata::core {

/// Logical pages the first `cells` cells need, at least one (`page_size` cells per page).
inline int64_t kv_host_pages_for(int64_t cells, int64_t page_size) {
    return std::max<int64_t>((cells + page_size - 1) / page_size, 1);
}

/// Growth steps of `unit` pages that cover `pages` pages, capped at `max_pages` pages.
inline int64_t kv_host_step_up(int64_t pages, int64_t unit, int64_t max_pages) {
    const int64_t p = std::max<int64_t>(pages, 1);
    const int64_t u = std::max<int64_t>(unit, 1);
    return std::min(max_pages, (p + u - 1) / u * u);
}

/// Pieces of `piece` bytes an array needs pinned for its first `pages` pages (a whole number of
/// growth steps, capped at `max_pages`, so the pieces end on a step boundary).
inline int64_t kv_host_pieces(int64_t pages, int64_t unit, int64_t max_pages, uint64_t bytes_per_page,
                              uint64_t piece_bytes) {
    const uint64_t pg = (uint64_t) kv_host_step_up(pages, unit, max_pages);
    return (int64_t) ((pg * bytes_per_page + piece_bytes - 1) / piece_bytes);
}

/// A grow asked for `need` pages backs at least that many, and doubles the pages it holds when it
/// has to act at all - so a conversation crossing many steps pays O(log) registrations, not one
/// per step, and a conversation that stays put pays nothing.  Always a whole number of steps and
/// at most `max_pages`; a state arriving with nothing backed asks for one (a prompt read is backed
/// whole, ahead of need) and lands on one step - the conversation's start, about 32768 cells.
inline int64_t kv_host_grow_pages(int64_t backed_pages, int64_t need_pages, int64_t max_pages, int64_t unit) {
    const int64_t u = std::max<int64_t>(unit, 1);
    // the first grow of a state pins the whole ask (a prompt read is backed ahead of need, never token by token)
    // but a conversation arriving with nothing asked pins one step: the start --max-context must not buy.
    if (backed_pages <= 0) return kv_host_step_up(std::max(need_pages, u), u, max_pages);
    if (need_pages <= backed_pages) return backed_pages;   // already backed: nothing to do
    return kv_host_step_up(std::max(need_pages, 2 * backed_pages), u, max_pages);
}

/// A trim keeps the steps `need` pages ask for, never the last one (`min_pages`, the start), and
/// only gives back a whole step's worth - the pages between two steps stay (no churn a step later).
inline int64_t kv_host_trim_pages(int64_t backed_pages, int64_t need_pages, int64_t min_pages, int64_t unit) {
    const int64_t keep = std::max(kv_host_step_up(need_pages, unit, backed_pages), std::min(min_pages, backed_pages));
    return std::min(backed_pages, keep);
}

/// hang-2111 follow-up 2: a grow that pins at most `step_pages` NEW pages in one call.  The decision
/// is kv_host_grow_pages's, capped so one long call never pins a whole conversation's worth of pages
/// at once (the 12-19 21:10 re-pin registered ~2.5 GiB in one call and stopped the card for 42 s):
/// the target is a whole number of growth steps, never below one step's progress (`backed + unit` -
/// a call that pins nothing would stall the conversation it serves), and never above `max_pages`.
/// The remainder is backed by the next call - the scheduler's own refit (the read's per-chunk fit,
/// the slot fit's coverage check) - so running answers keep streaming between the steps.
/// `step_pages <= 0` means unbounded: kv_host_grow_pages's answer, byte for byte (the pre-fix path).
inline int64_t kv_host_bounded_grow_pages(int64_t backed_pages, int64_t need_pages, int64_t max_pages,
                                          int64_t unit, int64_t step_pages) {
    const int64_t u = std::max<int64_t>(unit, 1);
    const int64_t t = kv_host_grow_pages(backed_pages, need_pages, max_pages, u);
    if (step_pages <= 0 || t - backed_pages <= step_pages) return t;   // the cap does not bind
    // the cap binds: the largest whole-step target at most `backed + step_pages`, never below one
    // step's progress, never above max_pages.
    const int64_t cap = backed_pages + step_pages;
    int64_t bounded = cap / u * u;                                   // round down to a whole step
    const int64_t floor = std::min(max_pages, backed_pages + u);     // one step of progress
    if (bounded < floor) bounded = floor;
    return std::min(bounded, max_pages);
}

/// grow-524k: is a grow asked for `need_pages` backed (the context's end caps the ask)?
inline bool kv_host_grow_covers(int64_t backed_pages, int64_t need_pages, int64_t max_pages) {
    return backed_pages >= std::min(std::max<int64_t>(need_pages, 1), max_pages);
}

/// grow-524k (v1.4.0-beta.15, mortar's grow-ctx refusal at 524288): what ONE qsa_host_grow backs - its bounded
/// steps (kv_host_bounded_grow_pages) repeated until the ask is covered.  Every caller reads a true grow as
/// "backed for `cells`" (the request-start and admission fits back the whole prompt and lay the read's loan
/// out from that backing, generate.cpp's "the fits at the request's start backed the whole prompt"); a single
/// bounded step left a conversation backed short of its read and prefill refused the chunk past it.  Each
/// step is still one bounded pin with the locks dropped between steps.  `calls`: the steps taken.
inline int64_t kv_host_covering_grow_pages(int64_t backed_pages, int64_t need_pages, int64_t max_pages,
                                           int64_t unit, int64_t step_pages, int64_t* calls = nullptr) {
    int64_t b = backed_pages, n = 0;
    while (!kv_host_grow_covers(b, need_pages, max_pages)) {
        const int64_t t = kv_host_bounded_grow_pages(b, need_pages, max_pages, unit, step_pages);
        ++n;
        if (t <= b) break;   // no progress: the step's own answer stands
        b = t;
    }
    if (calls != nullptr) *calls = n;
    return b;
}

/// hang-2111 follow-up 2: a trim that gives back at most `step_pages` pages in one call - the
/// release half of the same bounded step (the give-back re-registers the prefix / unpins the pieces,
/// and a whole conversation's worth at once stopped the card just the same).  The decision is
/// kv_host_trim_pages's, capped so the pages given back are a whole number of growth steps and at
/// most one step's worth per call - a step's worth even when the step is smaller than `step_pages`
/// (progress: a trim that gives nothing back re-does the same re-registration for nothing).  The
/// keep is never below the ask's keep and never above `backed_pages`; the remainder goes at the
/// next trim.  `step_pages <= 0` means unbounded.
inline int64_t kv_host_bounded_trim_pages(int64_t backed_pages, int64_t need_pages, int64_t min_pages,
                                          int64_t unit, int64_t step_pages) {
    const int64_t u = std::max<int64_t>(unit, 1);
    const int64_t keep = kv_host_trim_pages(backed_pages, need_pages, min_pages, u);
    const int64_t ask = backed_pages - keep;                         // the pages the ask gives back
    if (step_pages <= 0 || ask <= step_pages) return keep;           // the cap does not bind
    int64_t give = std::min(ask, std::max(step_pages, u));
    give = give / u * u;                                             // whole steps (give back less)
    return backed_pages - give;
}

/// Bytes one array's registered prefix / pinned run covers for `pages` pages (page-aligned for a
/// registration; `piece_bytes` rounding is left to the caller's pieces).
inline uint64_t kv_host_prefix_bytes(int64_t pages, uint64_t bytes_per_page, uint64_t page_align) {
    const uint64_t b = (uint64_t) std::max<int64_t>(pages, 0) * bytes_per_page;
    return (b + page_align - 1) / page_align * page_align;
}

}  // namespace strata::core
