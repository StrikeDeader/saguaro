// runtime/mem/include/saguaro/mem/planner.hpp - the pure mem::Planner (PLAN-migration P2 item 8, CTX-3, CTX-3a,
// MEM-4).  Moved here from src/mem/planner.hpp and renamed maya::mem -> saguaro::mem by the P2 integration
// (PLAN-int-14b step 3, ref/P3-BREAKDOWN.md Q3): the planner now lives with the rest of the runtime/mem
// libraries (ledger, reconcile, load_overheads) under ARCH's own namespace, out of the test-only guard.
// A library and nothing else: inputs are machine facts (VRAM per card, RAM, NUMA nodes, the memory kinds - TTM
// on ROCm, the Metal limit on Apple) plus a config; the output is valid/invalid with the numbers per pool
// (weights, experts, K/V at full context x conversations, the named overheads as constants until P2 item 2
// measures them).  Nothing is refused here and nothing is allocated: the verdict is a number, the caller
// decides (P3 makes an invalid config stop the load; today's `--plan` only prints it).
//
// The arithmetic is ARCH 5.2's, with CTX-3's and CTX-3a's capacity rules and D-019's figures:
//
//   capacity(d)       = vram(d) - named overheads(d) - vram_cap cut(d)
//   capacity(h)       = min(MemTotal, cgroup) - max(4 GiB, 10 %) - ram_cap_mib - host overheads (swap never counts)
//   capacity(h, node) = the node's share of that, per NUMA node (CTX-3a: each card's pinned K/V and staging on
//                       its own node; TOPOLOGY 2+2)
//   capacity_pinned   = capacity(h), and on ROCm min(capacity(h), TTM pages_limit) (CTX-3a; 49 GB on mortar)
//   unified (Apple)   = min(pool - OS allowance, recommendedMaxWorkingSetSize, the raised iogpu.wired_limit_mb,
//                       the engine's footprint cap - planner-metal-lines, D-046)
//   valid <=>         every d: must(d) + guar(d) <= capacity(d);  every node: its pinned share <= its capacity;
//                     pinned total <= capacity_pinned;   (unified: the one pool holds must + the whole K/V)
//
// The guarantee (CTX-3): G x guaranteed context of K/V - with --kv int8 the whole K/V sits in pinned RAM as it
// fills and the newest kv_resident_cells of each layer also sit on the cards (qfn_fit.py's KV_RESIDENT), so the
// K/V pool is counted once against the pinned host capacity and its VRAM window against each card - plus the
// weights that must stay, plus the fixed overheads, plus the vision tower's peak loan (D-031, counted at 0 until
// vision-memory.json measures it).  Disk does not count; the expert tiers are a cache (the give-way table's
// ranks), so they are SIZED into what is left, never a validity term - an expert that does not fit is computed
// from RAM or read from the SSD (slow), which is why every production host still runs.
//
// Invalid output (CTX-3, ARCH 5.2): need vs have per device, per node and per kind, the largest term, and the
// suggestions - the largest G at this context, the largest context at this G, and the pair closest to the
// request (the product bounded by the request's).  P3 turns these into the CTX-8 offer text; this item only
// computes and prints them.
//
// p3-force UPDATE 1 (Ken 12-17, D-041; CTX-7 now = report, never refuse): OVER-ALLOCATION REPORTING only -
// no force_config setting, no `forced` field.  An invalid plan LOADS (the caller's warn-and-go path): the
// result carries `configured` (the G x context the config asked for), `guaranteed` (the largest G x context
// the machine CAN guarantee - the suggestions' pair, the largest product under the request's) and `short_by`
// - the shortfall per device, per node and per kind - plus `pin_failed` (a failed dedicated pin continues on
// SHARED, never dedicated - runs_shared's rule; that half arrives with p3-memory-modes, the pin check is not
// this tree's yet, so today nothing sets it).  The load line (OVER-ALLOCATED: / PIN FAILED: ... running
// shared), /metrics (saguaro_overallocated, saguaro_overallocation_shortfall_bytes{where}, saguaro_pin_failed)
// and /health (overallocated, pin_failed) carry the facts - the caller's job (the engine's INFO line and the
// server).  Request time is unchanged: nothing within max_context is refused, the shortfall uses the
// pause/wait path.  The gate refuses an unguaranteed engine over /health (VER-4, UPDATE 1 item 4).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <istream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace saguaro::mem {

inline constexpr uint64_t kKiB = 1024ull;
inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kReserveFloorBytes = 4ull * kGiB;  // D-019: the host reserve is max(4 GiB, 10 %)

inline uint64_t sub_sat(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

// ---- the inputs ------------------------------------------------------------------------

/// One card.  `node` is the NUMA node the card sits on (CTX-3a: its pinned K/V share and staging are checked on
/// that node; -1 or an index past the node list means "not placed" and the share is charged to node 0).
struct DeviceFact {
    uint64_t vram_bytes = 0;
    long node = -1;
};

/// The Apple unified-memory facts, read at load (CTX-3a): the pool, the OS working set beside it, the device's
/// recommendedMaxWorkingSetSize and the raised iogpu.wired_limit_mb (0 = not raised, the term does not bind).
/// planner-metal-lines (the arena footprint cap, D-046): footprint_cap_bytes is the engine's own cap on its
/// whole anonymous footprint (mac_facts.hpp's footprint_cap - the same function window.cpp's kv_room caps the
/// K/V by): the K/V lives in that footprint, so the plan's pool takes it beside the working set and the wired
/// limit - the plan cannot promise past what the engine itself holds under.  0 = not read, the term does not
/// bind (the pre-planner-metal-lines facts).
struct MetalFacts {
    uint64_t pool_bytes = 0;
    uint64_t os_allowance_bytes = 0;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t wired_limit_bytes = 0;
    uint64_t footprint_cap_bytes = 0;
};

/// The machine the planner computes against.  Pure data: the probe that fills it (platform/'s host probe, the
/// driver's per-card figures, the Metal device) is not this library's - P2 hands it facts, P3's load reads them.
struct MachineFacts {
    std::vector<DeviceFact> devices;           // empty on a unified (Apple) host
    uint64_t ram_bytes = 0;                    // MemTotal
    uint64_t cgroup_limit_bytes = 0;           // 0 = no limit visible
    std::vector<uint64_t> node_bytes;          // per-node MemTotal share; empty = one node of ram_bytes
    uint64_t ttm_pinned_limit_bytes = 0;       // ROCm's pages_limit (CTX-3a); 0 = not ROCm / unknown
    // rocm-pressure-swap: the margin kept free under the TTM limit (pressure.hpp's ttm_margin_bytes: the
    // desktop's own GTT growth lands in it without a swap); 0 = none (the plain limit, as before)
    uint64_t ttm_margin_bytes = 0;
    std::optional<MetalFacts> metal;           // present = Apple unified: the one pool, counted once
};

/// The model's declared demand (today the config carries it; P3's Model::describe reads it from the artifact).
/// The pools the plan names: the weights that must stay, the routed experts, the K/V per token, and the named
/// overheads - constants until P2 item 2 measures them at load (D-007, MEM-3).
struct ModelDemand {
    uint64_t weights_must_bytes = 0;    // dense/shared weights that must stay resident (the layer split shares them)
    uint64_t expert_bytes = 0;          // the routed experts: a cache - VRAM, then pinned RAM, then SSD
    uint64_t kv_bytes_per_token = 0;    // int8 K/V on CUDA/HIP; q8_0 + the indexer's key on Metal (METAL.md)
    uint64_t kv_resident_cells = 0;     // the newest cells of each layer kept in VRAM per conversation (KV_RESIDENT)
    uint64_t kv_slot_slack = 0;         // the engine's session slots BESIDE the guaranteed conversations (QFN: 1,
                                        // the main one - generate.cpp carves o.batch more sessions like the solo)
    uint64_t kv_cell_slack = 0;         // the engine's per-slot cell rounding past the context (the Metal window's
                                        // MAXC_ = (ctx+64)/4*4+64: 128 cells at 512K and at 1M); 0: the context itself
    uint64_t overhead_device_bytes = 0; // named overheads per card (constants: activations + reserve today)
    uint64_t overhead_host_bytes = 0;   // named overheads on the host (the server and its buffers)
    uint64_t expert_ram_bytes = 0;      // a RAM store of the experts, at most (0: none is named, the rest counts as RAM)
    bool expert_ram_whole = false;      // ... and it holds the experts on the cards too (else only what no card holds)
    bool expert_ram_pinned = false;     // ... and it is pinned: within host_pinned_capacity
    bool expert_ram_always = false;     // ... and it is wanted with every expert on a card too (the cards may give them up)
    bool expert_ram_must = false;       // ... and it cannot do with less once an expert is off the cards
    uint64_t expert_file_bytes = 0;     // the drive's read cache of the experts: host RAM, taken like an overhead
    uint64_t vision_loan_bytes = 0;     // D-031: the tower's peak loan, counted inside the guarantee (0 until MEM-13)
    // A family's own placement (include/saguaro/model/model.hpp's Placement), one entry per card in
    // MachineFacts::devices' order. Empty: the even split above (a placement P2 does not model). Set, each card's
    // line is its own: must = device_must_bytes[d] (its weights, its buffers, its fixed state for the guaranteed
    // conversations), guarantee = slots x cells x device_kv_bytes_per_token[d] (its per-cell state, all of it in
    // VRAM); kv_bytes_per_token then counts only the host tier's per-cell bytes (the pinned total).
    std::vector<uint64_t> device_must_bytes;
    std::vector<uint64_t> device_kv_bytes_per_token;
    // The windowed parts on each card (the host's StoreConfig::window_cells - QFN's --kv-resident): their VRAM
    // is slots x min(kv_resident_cells, cells) x this (the resident window, as kv_window above); their whole
    // K/V is in the host tier - in kv_bytes_per_token (the pinned total) and, per card, in
    // device_pinned_bytes_per_token (the card's node line, CTX-3a). Empty: none.
    std::vector<uint64_t> device_window_bytes_per_token;
    std::vector<uint64_t> device_pinned_bytes_per_token;
    // The routed experts each card's cache may hold (a family's DevicePlace::cache_slots x cache_slot_bytes):
    // sized into the card's own room after its need (DeviceLine::expert_vram), never a validity term. Set, they
    // replace expert_bytes' even sizing. Empty: none.
    std::vector<uint64_t> device_expert_bytes;
};

/// The config (ARCH 4's settings keys the planner reads; P2a's settings.toml validates them before this).
struct PlanConfig {
    uint64_t max_context = 0;
    uint64_t parallel = 1;                        // the rows (decode batch places)
    uint64_t full_context_conversations = 0;      // G; 0 = parallel (SPEC's Guarantee)
    std::vector<uint64_t> vram_cap_mib;           // per card, in order; missing entries are no cap (MEM-10)
    uint64_t ram_cap_mib = 0;                     // the user's host cap (MEM-10)
};

// ---- the output ------------------------------------------------------------------------

/// One card's line: need = must + guarantee, have = the card's capacity after the cuts.
struct DeviceLine {
    int id = 0;
    uint64_t capacity = 0, must = 0, guarantee = 0, need = 0, have = 0;
    uint64_t expert_vram = 0;   // the card's expert cache: its room past the need, up to its experts (device_expert_bytes)
    bool ok = false;
};

/// One NUMA node's line (CTX-3a): the pinned K/V share of the cards on it against the node's capacity.
struct NodeLine {
    int id = 0;
    uint64_t capacity = 0, must = 0, guarantee = 0, need = 0, have = 0;
    bool ok = false;
};

/// CTX-3's suggestion: lower G, lower context, or both.  0 on an axis = nothing valid there.
struct Suggestions {
    uint64_t max_g = 0;             // the largest G at this context
    uint64_t max_context = 0;       // the largest context at this G
    uint64_t pair_g = 0;            // the pair closest to the request: the product <= the request's, the largest
    uint64_t pair_context = 0;
};

/// p3-force UPDATE 1 (CTX-7, ARCH 5.2a): a G x context pair - the configured request, or what the machine can
/// guarantee under it.
struct Guarantee {
    uint64_t g = 0;
    uint64_t context = 0;
};

/// p3-force UPDATE 1 (CTX-7, ARCH 5.2a): one line's shortfall in an over-allocated plan - `where` is the line's
/// name in the plan's own vocabulary ("device 0", "node 1", "host" for the pinned total, "unified pool" on
/// Apple), and the server turns it into the /metrics label of saguaro_overallocation_shortfall_bytes{where}.
struct ShortBy {
    std::string where;
    uint64_t bytes = 0;
};

/// The plan: the verdict, the numbers per pool, and - when invalid - the shortfall and the suggestions.
struct PlanResult {
    bool valid = false;
    uint64_t g = 0;                          // the conversations the guarantee covers
    uint64_t parallel = 0;
    uint64_t max_context = 0;
    // the pools:
    uint64_t kv_slots = 0;                   // the session slots the engine's load reserves K/V for (G + kv_slot_slack)
    uint64_t kv_cells = 0;                   // the per-slot cell count (max_context + kv_cell_slack)
    uint64_t kv_total = 0;                   // slots x cells x bytes/token - the K/V the engine reserves at load
    uint64_t kv_window = 0;                  // its VRAM-resident window (slots x min(cells, resident cells))
    uint64_t kv_pinned = 0;                  // the whole K/V against the pinned host capacity (= kv_total)
    uint64_t weights_must = 0;               // the weights that must stay, as charged
    uint64_t expert_bytes = 0;               // the routed experts' total
    uint64_t overheads = 0;                  // the named overheads as charged (devices x per-device + host)
    uint64_t vision_loan = 0;
    // where they are checked:
    std::vector<DeviceLine> devices;
    std::vector<NodeLine> nodes;
    uint64_t host_capacity = 0;              // capacity(h) after the reserve, the cap and the host overheads
    uint64_t host_pinned_capacity = 0;       // capacity_pinned: min with TTM on ROCm
    uint64_t pinned_need = 0;                // the pinned total (the whole K/V)
    bool unified = false;                    // Apple: one pool
    uint64_t unified_capacity = 0;
    // the experts, sized into what is left (a cache, not a guarantee):
    uint64_t expert_vram = 0;
    uint64_t expert_ram = 0;
    uint64_t expert_ssd = 0;
    uint64_t expert_ram_short = 0;           // what a store that must be whole lacks (settle_expert_ram: the plan is invalid)
    uint64_t expert_ram_cut = 0;             // what the store wants and does not get
    uint64_t expert_ram_asked = 0;           // the demand's named RAM store (0: none) - expert_ram is what it gets
    uint64_t expert_file = 0;                // the drive's read cache
    // invalid detail:
    uint64_t shortfall = 0;                  // the largest single deficit, bytes
    std::string largest_term;                // which line holds it ("device 2", "node 1", "pinned total", ...)
    Suggestions suggestions;
    // p3-force UPDATE 1 (CTX-7, ARCH 5.2a, D-041): the over-allocation report - what the config asked, what the
    // machine CAN guarantee under it, and the shortfall per line.  The first three stay at their defaults on
    // every plan that is valid and unpinned-failed (a valid plan has nothing to report); plan() fills them on
    // an over-allocated plan.
    Guarantee configured;                    // the G x context the config asked for
    Guarantee guaranteed;                    // the largest G x context the machine CAN guarantee (the pair)
    std::vector<ShortBy> short_by;           // the shortfall per device / node / kind, in the plan's order
    bool pin_failed = false;                 // a failed dedicated pin (MEM-11, D-020): the load continues on
                                             // SHARED (runs_shared).  The pin check arrives with
                                             // p3-memory-modes - nothing sets this in this tree yet
};

/// The grant of the demand's named RAM store (expert_ram_bytes), given the experts on the cards (`vram` bytes): none while
/// the cards hold them all, else what the conversations' K/V leaves, room to park them all included. Whoever knows the
/// cards' slots better (the host: whole slots, the stream stage) asks again with its own figure.
inline void grant_expert_ram(PlanResult& r, const ModelDemand& demand, uint64_t vram) {
    if (!demand.expert_ram_bytes) return;
    uint64_t kv = r.kv_pinned;
    for (const DeviceLine& dl : r.devices) kv += dl.guarantee;
    uint64_t room = sub_sat(r.host_capacity, kv);
    if (demand.expert_ram_pinned) room = std::min(room, sub_sat(r.host_pinned_capacity, r.kv_pinned));
    const uint64_t out = sub_sat(demand.expert_bytes, vram);
    // (what is asked past the experts' own bytes is the store's overhead - spare slots, whole pages - taken with the first)
    const uint64_t over = sub_sat(demand.expert_ram_bytes, demand.expert_bytes);
    const uint64_t want = demand.expert_ram_always ? demand.expert_ram_bytes : !out ? 0 : demand.expert_ram_whole ? demand.expert_ram_bytes : std::min(out + over, demand.expert_ram_bytes);
    r.expert_ram_asked = demand.expert_ram_bytes;
    r.expert_ram = std::min(want, room);
    r.expert_ram_cut = want - r.expert_ram;
    // (a whole store cut short: in the worst case the part cut is all experts no card holds)
    r.expert_ssd = demand.expert_ram_whole ? std::min(out, want - r.expert_ram) : sub_sat(out, r.expert_ram);
    r.expert_ram_short = demand.expert_ram_must ? want - r.expert_ram : 0;
}

/// After the last grant: a store that must be whole and is not makes the plan invalid.
inline void settle_expert_ram(PlanResult& r) {
    if (!r.valid || !r.expert_ram_short) return;
    r.valid = false;
    r.shortfall = r.expert_ram_short;
    r.largest_term = "experts' RAM";
}

namespace planner_detail {

/// floor(a * b / m) exactly, with no 128-bit type (the tree has none portable: MSVC lacks __int128 and the
/// engines build with it).  The product goes through four 32-bit limbs into (hi, lo); the quotient is the
/// classic bit-by-bit long division.  Saturates at UINT64_MAX when the quotient would not fit 64 bits - the
/// callers are CTX-3a's node-share proportional split, whose operands are byte counts of memory.
inline uint64_t mul_div(uint64_t a, uint64_t b, uint64_t m) {
    if (m == 0 || m > (1ull << 62)) return ~0ull;
    const uint64_t a0 = a & 0xffffffffull, a1 = a >> 32;
    const uint64_t b0 = b & 0xffffffffull, b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    // product = p00 + (p01 + p10) << 32 + p11 << 64, gathered as (hi, lo)
    const uint64_t mid = p01 + p10;                      // may carry out of its 64 bits
    const uint64_t mid_wrap = (mid < p01) ? 1ull : 0ull; // that carry belongs 32 places up
    const uint64_t lo = p00 + (mid << 32);
    const uint64_t lo_carry = (lo < p00) ? 1ull : 0ull;
    const uint64_t hi = p11 + (mid >> 32) + lo_carry + (mid_wrap << 32);
    if (hi < p11 || hi >= m) return ~0ull;               // the product wrapped, or the quotient would not fit
    uint64_t rem = hi;                                   // < m: the invariant of the loop below
    uint64_t quot = 0;
    for (int bit = 63; bit >= 0; --bit) {
        const uint64_t cur = (rem << 1) | ((lo >> bit) & 1ull);  // rem < m <= 2^62: no overflow
        quot <<= 1;
        if (cur >= m) {
            rem = cur - m;
            quot |= 1;
        } else {
            rem = cur;
        }
    }
    return quot;
}

/// Split `total` into `parts` whole bytes, the first `total % parts` parts carrying the extra byte (the sum is
/// exact either way; the split is even because P2 does not model the layer split's exact stage sizes - a
/// placement detail P5's engine-side placement owns).
inline std::vector<uint64_t> even_split(uint64_t total, size_t parts) {
    std::vector<uint64_t> out(parts, total / static_cast<uint64_t>(parts));
    for (size_t i = 0; i < total % static_cast<uint64_t>(parts); ++i) out[i] += 1;
    return out;
}

}  // namespace planner_detail

/// The core: every number and the verdict, without the suggestions (CTX-3).  The suggestions search over this
/// same function, so they live one level up (plan()) - a suggestion computed inside the core would recurse on
/// its own arguments forever.
namespace planner_detail {

inline PlanResult core(const MachineFacts& facts, const ModelDemand& demand, const PlanConfig& config) {
    PlanResult r;
    r.g = config.full_context_conversations ? config.full_context_conversations : (config.parallel ? config.parallel : 1);
    r.parallel = config.parallel;
    r.max_context = config.max_context;
    r.configured.g = r.g;                      // p3-force UPDATE 1 (CTX-7): what the config asked for
    r.configured.context = r.max_context;
    r.weights_must = demand.weights_must_bytes;
    r.expert_bytes = demand.expert_bytes;
    r.vision_loan = demand.vision_loan_bytes;

    // ---- the K/V pool (CTX-3: G x guaranteed context; --kv int8: the whole K/V pinned, the window on the
    // cards).  What the engine reserves at LOAD is the whole-context K/V for every session slot it carves -
    // the main one beside the batch slots (kv_slot_slack) - and a slot's copy can round the context up to the
    // engine's cell count (kv_cell_slack, the Metal window's MAXC_).  Counting that reservation is what makes
    // the verdict match the engine's own load line; the plain G x context count is the slack-0 default.
    r.kv_slots = r.g + demand.kv_slot_slack;
    r.kv_cells = config.max_context + demand.kv_cell_slack;
    r.kv_total = r.kv_slots * r.kv_cells * demand.kv_bytes_per_token;
    const uint64_t window_cells =
        demand.kv_resident_cells < r.kv_cells ? demand.kv_resident_cells : r.kv_cells;
    r.kv_window = r.kv_slots * window_cells * demand.kv_bytes_per_token;
    r.kv_pinned = r.kv_total;

    const size_t n_devices = facts.devices.size();

    // ---- the Apple unified pool (CTX-3a): one pool, counted once
    if (facts.metal) {
        const MetalFacts& m = *facts.metal;
        r.unified = true;
        uint64_t cap = sub_sat(m.pool_bytes, m.os_allowance_bytes);
        if (m.recommended_max_working_set_bytes) cap = std::min(cap, m.recommended_max_working_set_bytes);
        if (m.wired_limit_bytes) cap = std::min(cap, m.wired_limit_bytes);
        // planner-metal-lines (D-046): the engine's own anonymous-footprint cap - the K/V grows into it
        // (window.cpp's kv_room hard_room), so the plan's pool is at most it (0: not read, the term does not bind)
        if (m.footprint_cap_bytes) cap = std::min(cap, m.footprint_cap_bytes);
        r.unified_capacity = cap;
        r.overheads = demand.overhead_device_bytes;  // the one pool is the one device
        const uint64_t must = demand.weights_must_bytes + demand.vision_loan_bytes + demand.overhead_device_bytes;
        const uint64_t need = must + r.kv_total;     // the whole K/V lives in the pool; there is no second host
        DeviceLine dl;
        dl.id = 0;
        dl.capacity = cap;
        dl.must = must;
        dl.guarantee = r.kv_total;
        dl.need = need;
        dl.have = cap;
        dl.ok = need <= cap;
        r.devices.push_back(dl);
        r.valid = dl.ok;
        r.expert_vram = sub_sat(cap, need);          // the arena: what the pool leaves (streamed from the SSD past it)
        r.expert_ssd = sub_sat(demand.expert_bytes, r.expert_vram);
        if (!r.valid) {
            r.shortfall = need > cap ? need - cap : 0;
            r.largest_term = r.kv_total >= must ? "unified K/V" : "unified weights+overheads";
        }
        return r;
    }

    if (n_devices == 0) return r;  // nothing to plan against: invalid by absence (the caller's facts are wrong)

    // ---- the host capacity (CTX-3, D-019): min(MemTotal, cgroup) - max(4 GiB, 10 %) - ram_cap - host overheads
    const uint64_t host_room =
        facts.cgroup_limit_bytes && facts.cgroup_limit_bytes < facts.ram_bytes ? facts.cgroup_limit_bytes
                                                                               : facts.ram_bytes;
    const uint64_t reserve = std::max(kReserveFloorBytes, host_room / 10);
    const uint64_t ram_cap = config.ram_cap_mib * kMiB;
    r.host_capacity = sub_sat(sub_sat(sub_sat(host_room, reserve), ram_cap), demand.overhead_host_bytes + demand.expert_file_bytes);

    // ---- the per-node capacities (CTX-3a): each node's share of the room, its share of the reserve and the cap
    std::vector<uint64_t> node_bytes = facts.node_bytes;
    if (node_bytes.empty()) node_bytes.assign(1, facts.ram_bytes);
    const uint64_t node_total = [&] {
        uint64_t s = 0;
        for (uint64_t b : node_bytes) s += b;
        return s ? s : facts.ram_bytes;
    }();
    r.nodes.resize(node_bytes.size());
    uint64_t allocated = 0;
    for (size_t i = 0; i < node_bytes.size(); ++i) {
        r.nodes[i].id = static_cast<int>(i);
        uint64_t share;
        if (i + 1 == node_bytes.size())
            share = sub_sat(r.host_capacity, allocated);  // the last node takes what is left: the sum is exact
        else {
            // the node's share of the room (CTX-3a), exactly: the product needs more than 64 bits.
            // node_total 0 - ram and every node share 0 - has no proportional split to make, so the
            // node gets nothing rather than mul_div's ~0ull overflow sentinel posing as a capacity
            // (p2-planner L1: a hand-written fixture with ram 0 used to report a node of UINT64_MAX)
            share = node_total ? planner_detail::mul_div(r.host_capacity, node_bytes[i], node_total) : 0;
            allocated += share;
        }
        r.nodes[i].capacity = share;
        r.nodes[i].have = share;
    }

    // ---- the pinned capacity (CTX-3a): on ROCm at most the TTM pages_limit
    //      (less the margin shared mode keeps for the other programs' GTT - rocm-pressure-swap)
    {
        const uint64_t ttm_line = facts.ttm_pinned_limit_bytes > facts.ttm_margin_bytes
                                      ? facts.ttm_pinned_limit_bytes - facts.ttm_margin_bytes
                                      : 0;
        r.host_pinned_capacity =
            facts.ttm_pinned_limit_bytes ? std::min(r.host_capacity, ttm_line) : r.host_capacity;
    }

    // ---- the per-card lines: must = the weights' share (+ the vision loan on card 0, D-031), guar = the window
    auto must_split = planner_detail::even_split(demand.weights_must_bytes, n_devices);
    auto window_split = planner_detail::even_split(r.kv_window, n_devices);
    if (demand.device_must_bytes.size() == n_devices) must_split = demand.device_must_bytes;
    if (demand.device_kv_bytes_per_token.size() == n_devices)
        for (size_t d = 0; d < n_devices; ++d)
            window_split[d] = r.kv_slots * r.kv_cells * demand.device_kv_bytes_per_token[d];
    if (demand.device_window_bytes_per_token.size() == n_devices) {
        // the resident window of the windowed parts (0 resident cells: the window is the whole context)
        const uint64_t wc = demand.kv_resident_cells > 0 ? window_cells : r.kv_cells;
        uint64_t win = 0;
        for (size_t d = 0; d < n_devices; ++d) {
            const uint64_t w = r.kv_slots * wc * demand.device_window_bytes_per_token[d];
            window_split[d] = (demand.device_kv_bytes_per_token.size() == n_devices ? window_split[d] : 0) + w;
            win += w;
        }
        r.kv_window = win;
    }
    auto pinned_split = planner_detail::even_split(r.kv_pinned, n_devices);
    if (demand.device_pinned_bytes_per_token.size() == n_devices) {
        uint64_t named = 0;
        for (size_t d = 0; d < n_devices; ++d) {
            pinned_split[d] = r.kv_slots * r.kv_cells * demand.device_pinned_bytes_per_token[d];
            named += pinned_split[d];
        }
        if (n_devices) pinned_split[0] += sub_sat(r.kv_pinned, named);   // a host part on no card: the first's node
    }
    r.devices.resize(n_devices);
    bool ok = true;
    uint64_t vram_room = 0;
    for (size_t d = 0; d < n_devices; ++d) {
        const DeviceFact& df = facts.devices[d];
        const uint64_t cap_cut =
            d < config.vram_cap_mib.size() ? config.vram_cap_mib[d] * kMiB : 0;  // MEM-10: the user's cap
        DeviceLine& dl = r.devices[d];
        dl.id = static_cast<int>(d);
        dl.capacity = sub_sat(sub_sat(df.vram_bytes, demand.overhead_device_bytes), cap_cut);
        dl.must = must_split[d] + (d == 0 ? demand.vision_loan_bytes : 0);
        dl.guarantee = window_split[d];
        dl.need = dl.must + dl.guarantee;
        dl.have = dl.capacity;
        dl.ok = dl.need <= dl.capacity;
        ok &= dl.ok;
        vram_room += sub_sat(dl.capacity, dl.need);
        // the card's pinned K/V share lands on the node the card sits on (CTX-3a)
        const long node = df.node >= 0 && static_cast<size_t>(df.node) < r.nodes.size() ? df.node : 0;
        r.nodes[static_cast<size_t>(node)].guarantee += pinned_split[d];
    }
    r.overheads = demand.overhead_device_bytes * static_cast<uint64_t>(n_devices) + demand.overhead_host_bytes + demand.expert_file_bytes;

    // ---- the node lines: the pinned share against the node's capacity
    for (NodeLine& nl : r.nodes) {
        nl.need = nl.must + nl.guarantee;
        nl.ok = nl.need <= nl.capacity;
        ok &= nl.ok;
    }

    // ---- the pinned total against the pinned capacity (the ROCm TTM check, CTX-3a)
    r.pinned_need = r.kv_pinned;
    const bool pinned_ok = r.kv_pinned <= r.host_pinned_capacity;
    ok &= pinned_ok;
    r.valid = ok;

    // ---- the experts, sized into what is left (a cache, never a validity term)
    r.expert_vram = std::min(demand.expert_bytes, vram_room);
    if (!demand.device_expert_bytes.empty()) {   // each card's own experts into its own room
        r.expert_vram = 0;
        for (size_t d = 0; d < n_devices; ++d) {
            DeviceLine& dl = r.devices[d];
            const uint64_t want = d < demand.device_expert_bytes.size() ? demand.device_expert_bytes[d] : 0;
            dl.expert_vram = std::min(want, sub_sat(dl.capacity, dl.need));
            r.expert_vram += dl.expert_vram;
        }
    }
    const uint64_t pinned_left = sub_sat(r.host_pinned_capacity, r.kv_pinned);
    r.expert_ram = std::min(sub_sat(demand.expert_bytes, r.expert_vram), pinned_left);
    r.expert_file = demand.expert_file_bytes;
    r.expert_ssd = sub_sat(sub_sat(demand.expert_bytes, r.expert_vram), r.expert_ram);
    grant_expert_ram(r, demand, r.expert_vram);

    // ---- the invalid detail: the largest deficit (CTX-3); the suggestions are plan()'s, one level up
    if (!r.valid) {
        uint64_t worst = 0;
        for (const DeviceLine& dl : r.devices)
            if (dl.need > dl.have && dl.need - dl.have > worst) {
                worst = dl.need - dl.have;
                r.largest_term = "device " + std::to_string(dl.id);
            }
        for (const NodeLine& nl : r.nodes)
            if (nl.need > nl.have && nl.need - nl.have > worst) {
                worst = nl.need - nl.have;
                r.largest_term = "node " + std::to_string(nl.id);
            }
        if (!pinned_ok && r.kv_pinned - r.host_pinned_capacity > worst) {
            worst = r.kv_pinned - r.host_pinned_capacity;
            r.largest_term = "pinned total";
        }
        r.shortfall = worst;
    }
    return r;
}

}  // namespace planner_detail

/// The plan.  Pure arithmetic over the facts: no allocation beyond the result, no I/O, no device.  Invalid is
/// a number, never a refusal: the caller decides (P3's load stops on it; today's `--plan` prints it).
inline PlanResult plan(const MachineFacts& facts, const ModelDemand& demand, const PlanConfig& config) {
    PlanResult r = planner_detail::core(facts, demand, config);
    if (!r.valid) {
        // the suggestions (CTX-3: lower G, lower context, or both).  Validity is monotone in G and in the
        // context (more is never easier), so each axis is a binary search over the same pure core().
        const auto fits = [&](uint64_t g, uint64_t ctx) {
            PlanConfig c = config;
            c.max_context = ctx;
            c.full_context_conversations = g;
            return planner_detail::core(facts, demand, c).valid;
        };
        if (fits(1, config.max_context)) {
            uint64_t lo = 1, hi = r.g;
            while (lo < hi) {
                const uint64_t mid = lo + (hi - lo + 1) / 2;
                if (fits(mid, config.max_context))
                    lo = mid;
                else
                    hi = mid - 1;
            }
            r.suggestions.max_g = lo;
        }
        if (fits(r.g, 1)) {
            uint64_t lo = 1, hi = config.max_context;
            while (lo < hi) {
                const uint64_t mid = lo + (hi - lo + 1) / 2;
                if (fits(r.g, mid))
                    lo = mid;
                else
                    hi = mid - 1;
            }
            r.suggestions.max_context = lo;
        }
        // the pair closest to the request: the product bounded by the request's, the largest product wins,
        // the larger G breaking ties.  At each G the best context is the largest valid one under the
        // budget - not the budget itself, which may be past validity.
        const uint64_t want = r.g * config.max_context;
        uint64_t best_product = 0;
        for (uint64_t g = 1; g <= r.g; ++g) {
            const uint64_t budget = std::min(config.max_context, want / g);
            if (!budget || !fits(g, 1)) continue;  // nothing valid at this G at any context
            uint64_t lo = 1, hi = budget;
            while (lo < hi) {
                const uint64_t mid = lo + (hi - lo + 1) / 2;
                if (fits(g, mid))
                    lo = mid;
                else
                    hi = mid - 1;
            }
            const uint64_t product = g * lo;
            if (product > best_product || (product == best_product && g > r.suggestions.pair_g)) {
                best_product = product;
                r.suggestions.pair_g = g;
                r.suggestions.pair_context = lo;
            }
        }
    }
    // p3-force UPDATE 1 (CTX-7, ARCH 5.2a, D-041): the over-allocation report - an over-allocated plan (no
    // setting, no forcing: the load WARNS and GOES ON, the caller's warn-and-go path) carries the report.
    // `guaranteed` is the suggestions' pair - the largest G x context the machine CAN guarantee under the
    // request's product - and `short_by` carries the shortfall per device, per node and per kind, in the
    // plan's own vocabulary (the load line, /metrics' saguaro_overallocation_shortfall_bytes{where} and
    // /health say them - the caller's job).  `pin_failed` stays at its default: the pin check arrives with
    // p3-memory-modes (the pin check is not this tree's yet); the field and the load path are ready for it.
    // Everything stays at its defaults when the plan is valid and no pin failed.
    if (!r.valid || r.pin_failed) {
        if (r.valid) {
            // valid but the pin failed: the guarantee exists, it just is not locked - the report still states
            // it (the PIN FAILED line names it), configured == guaranteed
            r.guaranteed.g = r.g;
            r.guaranteed.context = r.max_context;
        } else {
            r.guaranteed.g = r.suggestions.pair_g;
            r.guaranteed.context = r.suggestions.pair_context;
            if (r.unified) {
                // N4 (REVIEW-RESULT): one pool, one entry - the failing lines' deficits SUMMED, so a strict
                // parser never meets two identical {where="unified pool"} series in one scrape (/metrics emits
                // one sample per entry; a duplicate label set is a scrape error).  The pool is one thing and its
                // shortfall is one number.  (core() gives the unified branch one device line today, so the sum
                // equals that line's deficit - the pin below is unchanged; the shape no longer CAN duplicate.)
                uint64_t pool_short = 0;
                for (const DeviceLine& dl : r.devices)
                    if (!dl.ok) pool_short += dl.need - dl.have;
                if (pool_short) r.short_by.push_back(ShortBy{"unified pool", pool_short});
            } else {
                for (const DeviceLine& dl : r.devices)
                    if (!dl.ok) r.short_by.push_back(ShortBy{"device " + std::to_string(dl.id), dl.need - dl.have});
                for (const NodeLine& nl : r.nodes)
                    if (!nl.ok) r.short_by.push_back(ShortBy{"node " + std::to_string(nl.id), nl.need - nl.have});
                if (r.pinned_need > r.host_pinned_capacity)
                    r.short_by.push_back(ShortBy{"host", r.pinned_need - r.host_pinned_capacity});
            }
        }
    }
    return r;
}

// ---- the fixture file format -----------------------------------------------------------
//
// One fact or setting per line, `key value...`, `#` comments and blank lines skipped - the same shape the
// engine's own config notes use, with no JSON parser in the tree to take.  The four production fixtures live
// in tests/fixtures/mem_planner/; `mem-plan --plan FILE` and the table test both read this format.

/// Parse a facts+config fixture.  false + err on an unknown key, a bad value or an unusable set (no device and
/// no Metal pool, a zero context).  Pure: the stream is all it touches.
inline bool parse(std::istream& in, MachineFacts& facts, ModelDemand& demand, PlanConfig& config,
                  std::string& err) {
    auto need = [&err](std::istringstream& fields, const char* key, uint64_t& out) -> bool {
        if (!(fields >> out)) {
            err = std::string(key) + " needs a value";
            return false;
        }
        return true;
    };
    std::string line;
    size_t lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        std::istringstream fields(line);
        std::string key;
        if (!(fields >> key)) continue;
        if (key == "device") {
            DeviceFact d;
            if (!need(fields, "device vram_bytes", d.vram_bytes)) return false;
            uint64_t node = 0;
            if (fields >> node) d.node = static_cast<long>(node);
            facts.devices.push_back(d);
        } else if (key == "ram") {
            if (!need(fields, "ram", facts.ram_bytes)) return false;
        } else if (key == "node") {
            uint64_t b = 0;
            if (!need(fields, "node", b)) return false;
            facts.node_bytes.push_back(b);
        } else if (key == "cgroup") {
            if (!need(fields, "cgroup", facts.cgroup_limit_bytes)) return false;
        } else if (key == "ttm") {
            if (!need(fields, "ttm", facts.ttm_pinned_limit_bytes)) return false;
        } else if (key == "metal") {
            MetalFacts m;
            if (!need(fields, "metal pool_bytes", m.pool_bytes)) return false;
            if (!need(fields, "metal os_allowance_bytes", m.os_allowance_bytes)) return false;
            if (!need(fields, "metal recommended_max_working_set_bytes", m.recommended_max_working_set_bytes)) return false;
            uint64_t wired = 0;
            if (fields >> wired) m.wired_limit_bytes = wired;
            // planner-metal-lines (D-046): the optional fifth figure - the engine's footprint cap
            // (mac_facts.hpp's footprint_cap); absent, the term does not bind (the pre-planner-metal-lines fixtures)
            uint64_t fcap = 0;
            if (fields >> fcap) m.footprint_cap_bytes = fcap;
            facts.metal = m;
        } else if (key == "max_context") {
            if (!need(fields, "max_context", config.max_context)) return false;
        } else if (key == "parallel") {
            if (!need(fields, "parallel", config.parallel)) return false;
        } else if (key == "conversations") {
            if (!need(fields, "conversations", config.full_context_conversations)) return false;
        } else if (key == "vram_cap_mib") {
            uint64_t v = 0;
            if (!need(fields, "vram_cap_mib", v)) return false;
            config.vram_cap_mib.push_back(v);
        } else if (key == "ram_cap_mib") {
            if (!need(fields, "ram_cap_mib", config.ram_cap_mib)) return false;
        } else if (key == "weights_must") {
            if (!need(fields, "weights_must", demand.weights_must_bytes)) return false;
        } else if (key == "experts") {
            if (!need(fields, "experts", demand.expert_bytes)) return false;
        } else if (key == "kv_bytes_per_token") {
            if (!need(fields, "kv_bytes_per_token", demand.kv_bytes_per_token)) return false;
        } else if (key == "kv_resident_cells") {
            if (!need(fields, "kv_resident_cells", demand.kv_resident_cells)) return false;
        } else if (key == "kv_slot_slack") {
            if (!need(fields, "kv_slot_slack", demand.kv_slot_slack)) return false;
        } else if (key == "kv_cell_slack") {
            if (!need(fields, "kv_cell_slack", demand.kv_cell_slack)) return false;
        } else if (key == "overhead_device") {
            if (!need(fields, "overhead_device", demand.overhead_device_bytes)) return false;
        } else if (key == "overhead_host") {
            if (!need(fields, "overhead_host", demand.overhead_host_bytes)) return false;
        } else if (key == "vision_loan") {
            if (!need(fields, "vision_loan", demand.vision_loan_bytes)) return false;
        } else {
            err = "line " + std::to_string(lineno) + ": unknown key '" + key + "'";
            return false;
        }
    }
    if (!facts.metal && facts.devices.empty()) {
        err = "no device lines and no metal line: nothing to plan against";
        return false;
    }
    if (!config.max_context) {
        err = "max_context is missing or zero";
        return false;
    }
    uint64_t node_sum = 0;
    for (uint64_t b : facts.node_bytes) node_sum += b;
    if (node_sum > facts.ram_bytes) {
        err = "the node shares exceed ram (MemTotal)";
        return false;
    }
    for (const DeviceFact& d : facts.devices)
        if (d.node >= 0 && !facts.node_bytes.empty() && static_cast<size_t>(d.node) >= facts.node_bytes.size()) {
            err = "a device names a NUMA node past the node list";
            return false;
        }
    return true;
}

// ---- the report ------------------------------------------------------------------------

namespace planner_detail {

inline std::string gib(uint64_t bytes) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / static_cast<double>(kGiB));
    return buf;
}

inline std::string num(uint64_t v) { return std::to_string(v); }

}  // namespace planner_detail

/// p3-force UPDATE 1 (D-020, D-041): a failed dedicated pin ALWAYS continues on SHARED - the dedicated promise
/// locks bytes the failed pin did not lock.  The rule in one function so the load (and its test) states it
/// once: shared unless the machine mode says otherwise AND nothing failed.
inline bool runs_shared(bool pin_failed, const std::string& memory_mode) {
    return pin_failed || memory_mode != "dedicated";
}

/// The one OVER-ALLOCATED load line (UPDATE 1 item 2, OBS-4, ARCH 5.2a): what the machine guarantees, what the
/// config asked for, and the shortfall per line - `OVER-ALLOCATED: guaranteed 2 x 262144, configured 4 x
/// 1048576, short 41.2 GiB host / 3.1 GiB device 1`.  /metrics (saguaro_overallocated,
/// saguaro_overallocation_shortfall_bytes{where}) and /health (overallocated) carry the same facts from the
/// engine's INFO line; the web UI shows nothing extra (OBS-1).
inline std::string over_allocated_line(const PlanResult& r) {
    using planner_detail::gib;
    using planner_detail::num;
    std::string s = "OVER-ALLOCATED: guaranteed " + num(r.guaranteed.g) + " x " + num(r.guaranteed.context) +
                    ", configured " + num(r.configured.g) + " x " + num(r.configured.context);
    if (!r.short_by.empty()) {
        s += ", short";
        for (size_t i = 0; i < r.short_by.size(); ++i)
            s += (i ? " / " : " ") + gib(r.short_by[i].bytes) + " " + r.short_by[i].where;
    }
    return s;
}

/// The one PIN FAILED load line (UPDATE 1 item 2, D-020): a failed dedicated pin - the load continues on
/// SHARED, never dedicated (runs_shared's rule), flagged pin_failed in /metrics and /health.
inline std::string pin_failed_line(const PlanResult& r) {
    using planner_detail::num;
    return "PIN FAILED: guaranteed " + num(r.guaranteed.g) + " x " + num(r.guaranteed.context) +
           ", configured " + num(r.configured.g) + " x " + num(r.configured.context) + " - running shared";
}

/// The table `--plan` prints: the verdict first, then the pools, then the line per card and per node with
/// need vs have, then - when invalid - the shortfall, the largest term and the suggestions (CTX-3).
inline std::string to_string(const PlanResult& r) {
    using planner_detail::gib;
    using planner_detail::num;
    std::ostringstream s;
    s << "saguaro mem plan (the pure planner; nothing is refused - this is the report)\n";
    s << "  guarantee            " << num(r.g) << " conversations x " << num(r.max_context) << " context"
      << (r.parallel != r.g ? "  (parallel " + num(r.parallel) + ")" : "") << "\n";
    // planner-metal-lines item 2: the memory word comes from the backend - the unified (Apple) table says
    // "unified memory", the card tables keep "VRAM" byte for byte (the same r.unified the pool line below
    // branches on; the JSON's keys are the machine-readable form's and stay)
    s << "  K/V pool             " << gib(r.kv_total) << " reserved at load"
      << "  (" << num(r.kv_slots) << " slots x " << num(r.kv_cells) << " cells"
      << "; pinned host: " << gib(r.kv_pinned) << ", " << (r.unified ? "unified memory window " : "VRAM window ")
      << gib(r.kv_window) << ")\n";
    s << "  weights must-stay    " << gib(r.weights_must) << "\n";
    s << "  experts              " << gib(r.expert_bytes) << "  ->  " << (r.unified ? "unified memory " : "VRAM ")
      << gib(r.expert_vram) << " / pinned RAM " << gib(r.expert_ram) << " / SSD " << gib(r.expert_ssd) << "\n";
    if (r.expert_file || (r.expert_ram_asked && r.expert_ram + r.expert_ssd > 0))
        s << "  experts' RAM store   " << gib(r.expert_ram) << " of " << gib(r.expert_ram_asked)
          << " asked for (gives way); read cache of the drive " << gib(r.expert_file) << "\n";
    s << "  overheads            " << gib(r.overheads) << "  (named constants until item 2 measures them)\n";
    if (r.vision_loan) s << "  vision loan          " << gib(r.vision_loan) << "  (D-031)\n";
    if (r.unified) {
        s << "  unified pool         need " << gib(r.devices.empty() ? 0 : r.devices[0].need) << ", have "
          << gib(r.unified_capacity) << "  (min of pool - OS allowance, the working-set size, the wired limit, the "
          << "engine's footprint cap)\n";
    } else {
        for (const DeviceLine& dl : r.devices)
            s << "  device " << dl.id << "             need " << gib(dl.need) << ", have " << gib(dl.have)
              << (dl.ok ? "  ok" : "  SHORT " + gib(dl.need - dl.have)) << "\n";
        for (const NodeLine& nl : r.nodes)
            s << "  node " << nl.id << "             pinned K/V " << gib(nl.guarantee) << ", have " << gib(nl.capacity)
              << (nl.ok ? "  ok" : "  SHORT " + gib(nl.need - nl.have)) << "\n";
        s << "  pinned total         " << gib(r.pinned_need) << " vs " << gib(r.host_pinned_capacity)
          << (r.pinned_need <= r.host_pinned_capacity ? "  ok" : "  SHORT")
          << "  (ROCm: at most the TTM limit less its margin)\n";
    }
    s << "  VERDICT: " << (r.valid ? "valid" : "invalid");
    if (!r.valid) {
        s << " - short " << gib(r.shortfall) << (r.largest_term.empty() ? "" : " (largest term: " + r.largest_term + ")");
        s << "\n  suggestions        (CTX-3: lower G, lower context, or both)";
        s << "\n    largest G at this context:   "
          << (r.suggestions.max_g ? num(r.suggestions.max_g) : std::string("none"));
        s << "\n    largest context at this G:   "
          << (r.suggestions.max_context ? num(r.suggestions.max_context) : std::string("none"));
    s << "\n    nearest pair (product <= " << num(r.g * r.max_context) << "):  "
      << (r.suggestions.pair_g ? num(r.suggestions.pair_g) + " x " + num(r.suggestions.pair_context)
                               : std::string("none"));
    }
    if (!r.valid) s << "\n  " << over_allocated_line(r);   // UPDATE 1: the table says OVER-ALLOCATED too (the final "\n" below closes it)
    if (r.pin_failed) s << "\n  " << pin_failed_line(r);   // UPDATE 1: a failed dedicated pin - running shared
    s << "\n";
    return s.str();
}

/// The machine-readable form (P3's `--update` check reads it per config, CTX-8 / D-033; today's `--plan --json`).
inline std::string to_json(const PlanResult& r) {
    using J = std::ostringstream;
    J s;
    s << "{\"valid\":" << (r.valid ? "true" : "false")
      << ",\"guarantee\":{\"conversations\":" << r.g << ",\"context\":" << r.max_context << "}"
      << ",\"pools\":{\"kv_slots\":" << r.kv_slots << ",\"kv_cells\":" << r.kv_cells
      << ",\"kv_total_bytes\":" << r.kv_total << ",\"kv_window_bytes\":" << r.kv_window
      << ",\"kv_pinned_bytes\":" << r.kv_pinned << ",\"weights_must_bytes\":" << r.weights_must
      << ",\"expert_bytes\":" << r.expert_bytes << ",\"overheads_bytes\":" << r.overheads
      << ",\"vision_loan_bytes\":" << r.vision_loan << "}"
      << ",\"experts\":{\"vram_bytes\":" << r.expert_vram << ",\"ram_bytes\":" << r.expert_ram
      << ",\"ssd_bytes\":" << r.expert_ssd;
    if (r.expert_file || (r.expert_ram_asked && r.expert_ram + r.expert_ssd > 0))
        s << ",\"ram_asked_bytes\":" << r.expert_ram_asked << ",\"file_cache_bytes\":" << r.expert_file;
    if (r.expert_ram_short) s << ",\"ram_short_bytes\":" << r.expert_ram_short;
    s << "}"
      << ",\"unified\":" << (r.unified ? "true" : "false") << ",\"unified_capacity_bytes\":" << r.unified_capacity
      << ",\"host_capacity_bytes\":" << r.host_capacity
      << ",\"host_pinned_capacity_bytes\":" << r.host_pinned_capacity
      << ",\"devices\":[";
    for (size_t i = 0; i < r.devices.size(); ++i) {
        const DeviceLine& d = r.devices[i];
        // must_bytes is additive (serve/server.py's card-room wait reads it): the part of the card's line that
        // must stay in VRAM whatever the room - the weights' share and, on card 0, the vision loan.  need_bytes is
        // must + the resident K/V window and expert_vram_bytes is what the room left over for the experts, so
        // neither is a figure a healthy machine can be waited on (MEM-9 / D-038, PLAN-wait-for-card-real step 2).
        s << (i ? "," : "") << "{\"id\":" << d.id << ",\"need_bytes\":" << d.need << ",\"have_bytes\":" << d.have
          << ",\"must_bytes\":" << d.must << ",\"expert_vram_bytes\":" << d.expert_vram
          << ",\"ok\":" << (d.ok ? "true" : "false") << "}";
    }
    s << "],\"nodes\":[";
    for (size_t i = 0; i < r.nodes.size(); ++i) {
        const NodeLine& n = r.nodes[i];
        s << (i ? "," : "") << "{\"id\":" << n.id << ",\"need_bytes\":" << n.need << ",\"have_bytes\":" << n.have
          << ",\"ok\":" << (n.ok ? "true" : "false") << "}";
    }
    s << "],\"pinned\":{\"need_bytes\":" << r.pinned_need << ",\"have_bytes\":" << r.host_pinned_capacity << "}"
      << ",\"shortfall_bytes\":" << r.shortfall << ",\"largest_term\":\"" << r.largest_term << "\""
      << ",\"suggestions\":{\"max_g\":" << r.suggestions.max_g << ",\"max_context\":" << r.suggestions.max_context
      << ",\"pair_g\":" << r.suggestions.pair_g << ",\"pair_context\":" << r.suggestions.pair_context << "}";
    if (!r.valid || r.pin_failed) {
        // p3-force UPDATE 1 (CTX-7, ARCH 5.2a, D-041): the over-allocation report - the verdict's companion,
        // what the config asked, what the machine can guarantee under it, the shortfall per line and a failed
        // pin (the load line and --update read these).  A valid, unpinned-failed plan carries NONE of them
        // (N3/REVIEW-RESULT: the feature-off rule - UPDATE 1 has no setting, so "off" is a valid plan); the one
        // field a valid plan gained since is devices[].must_bytes, additive and read by no over-allocation path.
        if (!r.valid) s << ",\"overallocated\":true";
        if (r.pin_failed) s << ",\"pin_failed\":true";
        s << ",\"configured\":{\"g\":" << r.configured.g << ",\"context\":" << r.configured.context << "}"
          << ",\"guaranteed\":{\"g\":" << r.guaranteed.g << ",\"context\":" << r.guaranteed.context << "}"
          << ",\"short_by\":[";
        for (size_t i = 0; i < r.short_by.size(); ++i) {
            const ShortBy& sb = r.short_by[i];
            s << (i ? "," : "") << "{\"where\":\"" << sb.where << "\",\"bytes\":" << sb.bytes << "}";
        }
        s << "]";
    }
    s << "}";
    return s.str();
}

}  // namespace saguaro::mem