#pragma once

// X14 (1.2.9/1.2.10): keep a long read's chunk activations in host RAM and let one layer's expert upload serve several
// chunks at a time. The DeepSeek engine already has a single-GPU layer-major path (run_dev_layers / lm_begin): it runs
// layer after layer through every chunk of the run at once, so each layer's experts are read from the files once for
// the whole run (the layer cache keeps what a chunk read for the chunks after it), where the chunk-major default reads
// them once per chunk. The all-or-nothing path holds every chunk's state and every layer's experts for the whole run;
// when host RAM or the layer cache is short that fails, and the read falls back to chunk-major (experts streamed once
// per chunk). SAGUARO_DS4_READ_GROUP=<chunks> splits the run into groups of at most <chunks> consecutive chunks: each
// group runs layer-major on its own (one expert upload serves the chunks inside it), and the run moves on to the next
// group. One group of <chunks> chunks is a smaller layer-major pass - less host RAM held and a smaller layer-cache
// working set - at the cost of re-entering every layer once per group instead of once for the run.
//
// This header is the whole policy: the parse of the switch, the chunk order it induces, and the byte accounting the
// design needs. It is pure integer / floating point (no CUDA, no model, no GPU) so the order and the byte maths are
// testable on any box (tests/ds4_read_group_test.cpp), and ds4_model.cu only calls into it. The order it produces is a
// permutation of the run's (chunk, layer) units for every group size, so the per-unit work - and the answer - is the
// same whichever way the units are ordered: grouping is exact by construction, it only moves when an expert is resident
// and how far a layer cache entry is reused. The OFF path (switch unset, or a value that names a single group) leaves
// every decision here on the layer-major branch the engine already took before the switch existed.
//
// Default OFF: unset, empty, "0" or "1" mean no grouping (today's all-or-nothing layer-major). A value >= the run's
// chunk count also names a single group (the whole run is one layer-major pass, as today), so the caller treats that as
// OFF too - grouping only bites for 2 <= g < chunks.
//
// Where it can engage (X14b): only in the single-GPU layer-major read. lm_begin (ds4_model.cu) turns layer-major - and
// with it the grouping - on only for a run on ONE device (devs.size() == 1) of >= 2 chunks, on the flow, not
// DS4_LAYER_MAJOR=0, that passes the worth-it gate and whose host RAM can hold at least one layer's experts in the
// layer cache. The first read of a process prints one plain INFO line (rg_note) saying on with its groups, or off with
// the first reason why - so a card trial always knows whether the switch ran. The multi-card layout - the DS4 pipeline
// (layers split across 2-4+ cards, chunks flowing card to card in lockstep with hand-offs, each card running its layer
// slice chunk-major: layer after layer for chunk k, then chunk k + 1, experts streamed once a chunk; the read helper
// DS4_READ_HELP / DS4_FLOW_HELPER reading those experts ahead into a pool) - fails lm_begin's very first check, so the
// grouping cannot engage there today; the INFO line says exactly that on a 4-card box.
//
// Could the pipeline use the same grouping? The policy here is layout-agnostic - a pure (chunk, layer) unit order and
// byte maths - and the idea transfers: each card runs its own layer slice layer-major over one group of consecutive
// chunks (a pipeline micro-batch: one upload of the card's layer serving the group's chunks, while the other cards
// work their slices of the same or other groups). But the engine as it stands cannot: the layer cache (Chunk::lc,
// it_lc) exists only in the layer-major path, and the multi-card flow items and hand-offs (flow_spec/flow_next1's
// chunk-major walk, the read-ahead Streamer, chunk_put/chunk_rec) are laid out chunk by chunk per device - grouping
// would reorder each card's units inside a group. That is a new engine path, not a switch on this one; the numbers
// and what a re-trial should prove are in FUTURE-IMPROVEMENTS.md.

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace maya::ds4 {

// The effective group size from the SAGUARO_DS4_READ_GROUP value (the getenv result, or nullptr when unset): 0 for no
// grouping, otherwise the requested chunks per group (>= 2). Clamps garbage and "1" to 0; a negative or huge value is
// not clamped here (the run's chunk count is not known to this function) - the caller drops a size that is not below it.
inline int read_group_parse(const char* env) {
    if (env == nullptr || env[0] == '\0') return 0;
    const int g = std::atoi(env);
    return g > 1 ? g : 0;
}

// Whether grouping changes the order beyond the engine's existing all-chunks layer-major pass: 2 <= g < nk. A size of
// 1 (or 0) or one that reaches / passes the whole run is the all-chunks pass unchanged, so the caller keeps it OFF.
inline bool read_group_active(int g, int nk) { return g > 1 && g < nk; }

// The number of consecutive-chunk groups for a run of nk chunks at size g (g >= 1): ceil(nk / g).
inline int read_group_count(int nk, int g) {
    if (g < 1) g = 1;
    return nk <= 0 ? 0 : (nk + g - 1) / g;
}

// The consecutive-chunk range [begin, end) of the group that holds chunk k (0 <= k < nk) at size g.
inline void read_group_range(int k, int g, int nk, int& begin, int& end) {
    if (g < 1) g = 1;
    const int b = (k / g) * g;
    int e = b + g;
    if (e > nk) e = nk;
    begin = b;
    end = e;
}

// Whether an expert read for chunk k at a layer is worth keeping (in the layer cache) for a chunk after it at the SAME
// layer: only while another chunk of k's group still has that layer to run. Off the grouping this is the engine's
// "a later chunk exists" test (k + 1 < nk); on it, only a later chunk of the same group.
inline bool read_group_keep(int k, int g, int nk) {
    int end = nk;
    if (read_group_active(g, nk)) {
        int b = 0;
        read_group_range(k, g, nk, b, end);
    }
    return k + 1 < end;
}

// The run's (chunk, layer) order, as a successor walk the engine drives both its run loop and its flow stream from
// (so the streamed experts and the compute stay in step). State is the fl-layer index `li` (0 .. fl_n-1) and the chunk
// `k` (0 .. nk-1); the walk starts at (li = 0, k = 0). OFF (read_group_active false) is the engine's existing order:
// layer after layer, each through every chunk. ON it is group after group, each group layer after layer, each layer
// through the group's chunks - so a layer's experts stay resident across the group's chunks and are re-entered next
// group. Returns false at the run's end. The pair (k, li) it visits, and the count nk * fl_n it visits, are the same
// for every group size: a permutation, hence the run's answer is identical (exact by construction).
inline bool read_group_next(int k, int li, int g, int nk, int fl_n, int& k2, int& li2) {
    if (nk <= 0 || fl_n <= 0) return false;
    if (!read_group_active(g, nk)) {   // layer-major over all chunks (the engine's order before this switch)
        if (k + 1 < nk) { k2 = k + 1; li2 = li; return true; }
        if (li + 1 < fl_n) { k2 = 0; li2 = li + 1; return true; }
        return false;
    }
    int begin = 0, end = 0;
    read_group_range(k, g, nk, begin, end);
    if (k + 1 < end) { k2 = k + 1; li2 = li; return true; }            // the group's next chunk, same layer
    if (li + 1 < fl_n) { k2 = begin; li2 = li + 1; return true; }      // the group's next layer, its first chunk
    if (begin + g < nk) { k2 = begin + g; li2 = 0; return true; }      // the next group, its first layer
    return false;
}

// The count of (chunk, layer) units a run visits: nk * fl_n. Identical for every group size - the invariance that makes
// grouping exact by construction (the schedule is a permutation of the same units).
inline long long read_group_units(int nk, int fl_n) { return (long long) nk * (long long) fl_n; }

// The layer passes a read enters: the number of times every layer's experts are streamed from the files. Chunk-major
// is once per chunk (nk passes); the all-chunks layer-major pass is once (1); a grouped read is once per group.
inline int read_group_passes(int nk, int g) {
    if (nk <= 0) return 0;
    return read_group_active(g, nk) ? read_group_count(nk, g) : 1;
}

// The expert bytes streamed for one layer over a whole read, per model byte read once: `expert_bytes_per_layer` times
// the number of layer passes. The chunk-major baseline streams them nk times, the grouped read `passes` times.
inline double read_group_expert_bytes(double expert_bytes_per_layer, int nk, int g) {
    return expert_bytes_per_layer * (double) read_group_passes(nk, g);
}

// The host / device state traffic a layer-major read adds moving every chunk's activations in and out around each of
// the nl layers: a chunk's `chunk_state_bytes` for `chunk` rows held and moved twice per layer per token row. `rows`
// sums every chunk's token count. Same for every group size (every chunk still crosses every layer once).
inline double read_group_state_traffic(long long rows, double chunk_state_bytes, int chunk, int nl) {
    if (chunk <= 0) return 0.0;
    return 2.0 * (double) rows * (chunk_state_bytes / (double) chunk) * (double) nl;
}

// Whether a read is worth running layer-major at all: the expert bytes it saves over the chunk-major baseline
// ((nk - passes) layers re-streamed once fewer each) must exceed the state traffic it adds. A grouped read saves fewer
// than the all-chunks pass (more layer passes), so a group size never makes an unworthwhile read worthwhile.
inline bool read_group_worth_it(double expert_bytes_per_layer, long long rows, double chunk_state_bytes, int chunk,
                                int nk, int nl, int g) {
    const int passes = read_group_passes(nk, g);
    const double saved = expert_bytes_per_layer * (double) (nk - passes);
    const double moved = read_group_state_traffic(rows, chunk_state_bytes, chunk, nl);
    return saved > moved;
}

}  // namespace maya::ds4
