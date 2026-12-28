// app/model_host/host_plan.hpp - the model host's device set: the topology facts the families place against, each
// state part's card, and the per-card memory plan from the family's placement report (include/saguaro/model/
// model.hpp's Placement) checked by runtime/mem's planner, card by card.
//
// QFN's shape (engines/qfn: the layer split's stages priced from the pack before load - src/exec/split_search.cpp -
// and the load refused by the card that does not hold its stage, the K/V of a stage's layers on the stage's card):
// the family places, the host checks every card's line before anything is allocated - the weights and buffers the
// family reports for the card, the fixed state of the guaranteed conversations whose parts live there, the per-cell
// state at the full context on that card, the logits window on the head's card.  Pure: no allocation, no device.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/exec/facts.hpp"
#include "saguaro/mem/evictable.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/mem/planner.hpp"
#include "saguaro/mem/pressure.hpp"
#include "saguaro/model/model.hpp"
#include "saguaro/sched/img1.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__linux__)   // (probe_ttm_pinned_limit's sysconf - the TTM probe is Linux's own)
#include <unistd.h>
#endif

namespace saguaro::app {

// Per card, beside what the family reports: the CUDA/HIP context's allocator slack and the kernel libraries'
// workspaces the families do not count (a named overhead, the planner's overhead_device).
inline constexpr uint64_t kCardMarginBytes = 256ull << 20;

// The P2P figure a flag or the probe's yes stands for (GB/s): exec's pick reads only "> 0" (the pair has P2P);
// run_main's value, a PCIe 3.0 x16 peer copy.
inline constexpr double kPeerGbs = 10.0;

// The facts for `devices` (in their order): VRAM and the compute capability from the memory seat, the NUMA node and the P2P pairs from
// the flags when given (`numa`: one node per device; `p2p`: device-id pairs), else the seat's probe.
inline exec::TopologyFacts topology_of(const std::vector<int>& devices, const std::vector<int>& numa,
                                       const std::vector<std::pair<int, int>>& p2p, bool p2p_given,
                                       mem::PartMemory& memory) {
    exec::TopologyFacts t;
    int maxd = 0;
    for (int d : devices) maxd = std::max(maxd, d);
    t.links.p2p_gbs.assign((size_t) maxd + 1, std::vector<double>((size_t) maxd + 1, 0.0));
    for (size_t i = 0; i < devices.size(); ++i) {
        exec::DeviceFact f;
        f.id = devices[i];
        size_t fr = 0, tot = 0;
        memory.mem_info(devices[i], &fr, &tot);
        f.vram_bytes = tot;
        f.numa_node = i < numa.size() ? numa[i] : memory.numa_node(devices[i]);
        memory.compute_capability(devices[i], &f.cc_major, &f.cc_minor);   // (not known: 0)
        t.devices.push_back(f);
    }
    if (p2p_given) {
        for (auto [a, b] : p2p)
            if (a >= 0 && b >= 0 && a <= maxd && b <= maxd && a != b)
                t.links.p2p_gbs[(size_t) a][(size_t) b] = t.links.p2p_gbs[(size_t) b][(size_t) a] = kPeerGbs;
    } else {
        for (int a : devices)
            for (int b : devices)
                if (a != b && memory.can_access_peer(a, b)) t.links.p2p_gbs[(size_t) a][(size_t) b] = kPeerGbs;
    }
    return t;
}

// Each state part's card on the host's set: -1 a host part, the family's card, or the set's first card for a family
// that places nothing (model::kAnyDevice).
inline std::vector<int> part_devices(const model::ModelSpec& s, const std::vector<int>& devices) {
    std::vector<int> d;
    for (const model::StatePart& p : s.state)
        d.push_back(p.tiers == model::Tier::host ? -1 : p.dev == model::kAnyDevice ? devices.at(0) : p.dev);
    return d;
}

// The card's index in `devices` (-1: not in the set).
inline int index_of(const std::vector<int>& devices, int dev) {
    for (size_t i = 0; i < devices.size(); ++i)
        if (devices[i] == dev) return (int) i;
    return -1;
}

// The device allocator's rounding of one allocation (cudaMalloc / hipMalloc: a large one takes whole 2 MiB pages,
// a small one shares a pooled page - counted at its 512 B alignment).  An estimate of the driver's behaviour.
inline uint64_t alloc_slack(uint64_t bytes) {
    const uint64_t g = bytes >= (1ull << 20) ? (2ull << 20) : 512;
    return (bytes + g - 1) / g * g - bytes;
}

// The planner's demand from a placement, one line per card of `devices` (MachineFacts' order).  `rows` x `width`:
// the step's shape (the logits window: rows x width x vocab f32 on the head's card).  `ctx` the context,
// `window` the Store's VRAM window of the per-cell Tier::both parts (StoreConfig::window_cells; 0 or >= ctx: all
// in VRAM): a windowed part's VRAM is rows x window cells on its card, its whole K/V in the host tier (QFN's
// --kv-resident planning, engines/qfn/src/program/generate.cpp plan_demand: kv_resident_cells + the pinned total).
// Per card beside the family's report: each state allocation's rounding, and the growth's transient (the Store
// grows a part by a new region, the copy, then the old one freed: the largest part's half at the context).
// Empty string, or why the placement does not fit the set (a card outside it, a part on no card of it, no card).
inline std::string card_demand(const model::ModelSpec& s, const std::vector<int>& devices, int rows, int width,
                               mem::ModelDemand* out, int64_t ctx = 0, int64_t window = 0) {
    mem::ModelDemand d;
    if (!s.placement) return "the family reports no placement";
    const model::Placement& pl = *s.placement;
    if (pl.devices.empty())
        return pl.notes.empty() ? std::string("the family placed nothing on these cards") : pl.notes.front();
    d.device_must_bytes.assign(devices.size(), 0);
    d.device_kv_bytes_per_token.assign(devices.size(), 0);
    for (const model::DevicePlace& dp : pl.devices) {
        const int i = index_of(devices, dp.dev);
        if (i < 0) return "the placement names card " + std::to_string(dp.dev) + ", not one of --devices";
        d.device_must_bytes[(size_t) i] += dp.weight_bytes + dp.work_bytes + dp.slack_bytes + dp.scratch_bytes;
        d.weights_must_bytes += dp.weight_bytes;
        d.overhead_host_bytes += dp.host_bytes;
        if (dp.cache_slots > 0 && dp.cache_slot_bytes > 0) {   // the card's expert cache: sized into what is left
            if (d.device_expert_bytes.empty()) d.device_expert_bytes.assign(devices.size(), 0);
            d.device_expert_bytes[(size_t) i] += (uint64_t) dp.cache_slots * dp.cache_slot_bytes;
            d.expert_bytes += (uint64_t) dp.cache_slots * dp.cache_slot_bytes;
        }
    }
    d.expert_ram_bytes = pl.expert_ram_bytes;
    d.expert_ram_whole = pl.expert_ram_whole;
    d.expert_ram_pinned = pl.expert_ram_pinned;
    d.expert_ram_must = pl.expert_ram_must;
    d.expert_ram_always = pl.expert_ram_always;
    d.expert_file_bytes = pl.expert_file_bytes;
    const bool windowing = window > 0 && (ctx <= 0 || window < ctx);
    const uint64_t R = (uint64_t) std::max(1, rows);
    const uint64_t cells = (uint64_t) std::max<int64_t>(1, ctx);
    if (windowing) {
        d.kv_resident_cells = (uint64_t) window;
        d.device_window_bytes_per_token.assign(devices.size(), 0);
        d.device_pinned_bytes_per_token.assign(devices.size(), 0);
    }
    std::vector<uint64_t> transient(devices.size(), 0);
    const std::vector<int> pdev = part_devices(s, devices);
    for (size_t k = 0; k < s.state.size(); ++k) {
        const model::StatePart& p = s.state[k];
        if (pdev[k] < 0) {   // the host tier: per cell in the pinned total, fixed in the host's overhead
            d.kv_bytes_per_token += p.bytes_per_cell;
            d.overhead_host_bytes += p.fixed_bytes * R;
            if (windowing && p.pinned) {   // (its card's node: the one that runs its layers; past them - a drafter - the last)
                const model::DevicePlace* at = &pl.devices.back();
                for (const model::DevicePlace& dp : pl.devices)
                    if (p.layers.begin >= dp.layers.begin && p.layers.begin < dp.layers.end) at = &dp;
                d.device_pinned_bytes_per_token[(size_t) index_of(devices, at->dev)] += p.bytes_per_cell;
            }
            continue;
        }
        const int i = index_of(devices, pdev[k]);
        if (i < 0)
            return "state part " + p.name + " is placed on card " + std::to_string(pdev[k]) + ", not one of --devices";
        const bool win = windowing && p.bytes_per_cell > 0 && p.tiers == model::Tier::both;
        uint64_t full = p.fixed_bytes;   // the region's size at the context (the window's for a windowed part)
        if (win) {
            d.device_window_bytes_per_token[(size_t) i] += p.bytes_per_cell;
            d.device_pinned_bytes_per_token[(size_t) i] += p.bytes_per_cell;
            d.kv_bytes_per_token += p.bytes_per_cell;
            full = (uint64_t) window * p.bytes_per_cell;
        } else if (p.bytes_per_cell > 0) {
            d.device_kv_bytes_per_token[(size_t) i] += p.bytes_per_cell;
            full = cells * p.bytes_per_cell;
        }
        d.device_must_bytes[(size_t) i] += p.fixed_bytes * R + alloc_slack(full) * R;
        if (p.bytes_per_cell > 0) transient[(size_t) i] = std::max(transient[(size_t) i], (full + 1) / 2);
    }
    for (size_t i = 0; i < devices.size(); ++i) d.device_must_bytes[i] += transient[i];
    if (pl.logits_dev >= 0) {
        const int i = index_of(devices, pl.logits_dev);
        if (i < 0)
            return "the logits window is placed on card " + std::to_string(pl.logits_dev) + ", not one of --devices";
        // (and a prompt read's own cell)
        d.device_must_bytes[(size_t) i] += ((uint64_t) std::max({1, rows, pl.window_rows}) * (uint64_t) std::max(1, width) + 1) *
                                           (uint64_t) std::max<int64_t>(1, s.info.vocab) * 4;
    }
    d.overhead_device_bytes = kCardMarginBytes;
    // host-pictures-141 step 3: the tower's loan is booked in the plan (D-031) - the planner counts it into
    // the first card's must and the K/V guarantee yields to it (Q9: the weights stay in the tower's RAM and
    // go to the card per encode; only the activations are a loan)
    if (s.vision) d.vision_loan_bytes = s.vision->peak_bytes, d.overhead_host_bytes += sched::kPicCacheBytes;
    *out = std::move(d);
    return {};
}

// ROCm's TTM pages_limit in bytes (DMA-pinned host memory is at most it: /sys/module/ttm's parameter, else
// amdgpu's; 0 = unknown, the term does not bind) - QFN's probe_ttm_pinned_limit, engines/qfn/src/program/generate.cpp.
inline uint64_t probe_ttm_pinned_limit() {
#if defined(__linux__)
    for (const char* path : {"/sys/module/ttm/parameters/pages_limit", "/sys/module/amdgpu/parameters/pages_limit"}) {
        std::FILE* f = std::fopen(path, "r");
        if (!f) continue;
        unsigned long long pages = 0;
        const bool ok = std::fscanf(f, "%llu", &pages) == 1;
        std::fclose(f);
        if (!ok || pages == 0) continue;
        const long page = sysconf(_SC_PAGE_SIZE);
        return (uint64_t) pages * (uint64_t) (page > 0 ? page : 4096);
    }
#endif
    return 0;
}

// The TTM term of the facts on a ROCm seat (F11): the limit, and the margin QFN's probe_host_facts keeps under it
// for the desktop's own GTT (mem::ttm_margin_bytes, rocm-pressure-swap); the planner's capacity_pinned is then
// min(host capacity, limit - margin) and a pinned total past it refuses (CTX-3a).
inline void ttm_facts(mem::MachineFacts& f, uint64_t limit) {
    f.ttm_pinned_limit_bytes = limit;
    f.ttm_margin_bytes = limit ? mem::ttm_margin_bytes(limit) : 0;
}

// The machine's facts for the per-card check: each card's FREE bytes (what this process can still take - another
// program's allocations included), the host's RAM.  `whole` (--plan): the card itself, as QFN's planner reads it -
// an update asks while the model it is about still runs, and must not count that model's own memory as taken.
inline constexpr uint64_t kPlanCardKeep = 512ull << 20;   // the driver's and the process's own share of a card
inline mem::MachineFacts card_facts(const std::vector<int>& devices, mem::PartMemory& memory, uint64_t ram_bytes,
                                    uint64_t ttm_limit = 0, bool whole = false) {
    mem::MachineFacts f;
    for (int d : devices) {
        size_t fr = 0, tot = 0;
        memory.mem_info(d, &fr, &tot);
        mem::DeviceFact df;
        df.vram_bytes = fr;
        if (whole && !memory.unified() && tot > kPlanCardKeep)
            df.vram_bytes = std::max<uint64_t>(fr, tot - kPlanCardKeep);
        f.devices.push_back(df);
    }
    f.ram_bytes = ram_bytes;
    ttm_facts(f, ttm_limit);
    return f;
}

// What the host serves of a family's tower: pictures only where the config names the mmproj and the family's Model
// encodes them (a file beside the pack is not enough), and a loan of VRAM only for a tower that computes on a card.
inline void picture_facts(model::ModelSpec& s, bool mmproj) {
    if (!s.vision) return;
    if (!mmproj || !s.vision->served) s.vision.reset();
    else if (!s.vision->on_card) s.vision->peak_bytes = 0;
}

// The words for the cards of `devices` this process cannot see (empty when every card is visible).  On a device
// seat a card that is not there - a number past the machine's cards, or hidden by CUDA_VISIBLE_DEVICES /
// HIP_VISIBLE_DEVICES, which the server's child_env writes from the config's "gpu" (serve/server.py) - answers
// mem_info with nothing at all: cudaSetDevice fails and 0, 0 stands (runtime/mem/src/part_memory_device.cpp).
// The card's room then reads 0.00 GiB and the plan says SHORT by the whole need - the card is not short, it is
// not there (src/core/remote_experts.cpp's preflight says "device is not visible" for the same case).  The host
// stops before the plan and names the number and the setting that hides it.  The host seat knows no card's
// memory (mem_info says 0 for every card): never checked there.
inline std::string invisible_cards(const std::vector<int>& devices, mem::PartMemory& memory) {
    if (!memory.device_backed()) return {};
    std::string why;
    for (int d : devices) {
        size_t fr = 0, tot = 0;
        memory.mem_info(d, &fr, &tot);
        if (tot) continue;
        if (!why.empty()) why += "; ";
        why += "card " + std::to_string(d) + " is not visible to this process";
        const char* envs[] = {"CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"};
        bool named = false;
        for (const char* env : envs) {
            if (const char* v = std::getenv(env)) {
                why += ": " + std::string(env) + "=" + v + " hides it";
                named = true;
                break;
            }
        }
        if (!named) why += ": the machine has no such card";
    }
    return why;
}

inline std::string gib(uint64_t b) {
    char s[32];
    std::snprintf(s, sizeof s, "%.2f GiB", (double) b / (double) (1ull << 30));
    return s;
}

// The per-card lines, one a card.
inline std::string card_lines(const mem::PlanResult& r, const std::vector<int>& devices) {
    std::string o;
    for (size_t i = 0; i < r.devices.size() && i < devices.size(); ++i) {
        const mem::DeviceLine& l = r.devices[i];
        o += "card " + std::to_string(devices[i]) + ": must " + gib(l.must) + " + per-cell state at the context " +
             gib(l.guarantee) + " = " + gib(l.need) + " of " + gib(l.have) + " room" +
             (l.ok ? "" : " - SHORT by " + gib(l.need - l.have)) + "\n";
    }
    return o;
}

// The largest window under ctx that still `fits`, in steps of 4096 cells from `least` (known to fit); a wider one
// never needs less.
template <class Fits>
int64_t widest_window(int64_t least, int64_t ctx, Fits&& fits) {
    constexpr int64_t kStep = 4096;
    int64_t lo = 0, hi = std::max<int64_t>(0, (ctx - 1 - least) / kStep);
    while (lo < hi) {
        const int64_t mid = (lo + hi + 1) / 2;
        if (fits(least + mid * kStep)) lo = mid;
        else hi = mid - 1;
    }
    return least + lo * kStep;
}

// The expert cache per card (DevicePlace::cache_*): the slots the plan's room past each card's need holds (QFN's
// --expert-cache auto: the cache is what the card has left), against the family's floor. One entry per `devices`
// entry (0 where the card reports no cache); `why` names the cards below their floor (the plan otherwise valid).
inline constexpr int64_t kStreamMinWidth = 8;   // the narrowest stream stage the host books (CacheFit)

struct CacheFit {
    // slots: at load (the conversations' state at its first size - book as used); full: with every conversation at
    // the context (what the floor is checked against; slots - full experts give way by then)
    std::vector<int64_t> slots, all, floor, full;
    std::vector<uint64_t> slot_bytes, stream;   // stream: the stage a short card holds beside its slots (0: none)
    std::vector<int64_t> width;                 // the stage's width booked (0: none, -1: the family's whole stage)
    bool any = false;
    std::string why;
    std::string name = "expert cache", one = "expert";
};

// The state the conversations hold at load per card (book as used): `rows` conversations at `cells` positions
// (the Store's initial_cells), each per-cell part on its card, with its allocation's rounding.
inline std::vector<uint64_t> load_state_bytes(const model::ModelSpec& s, const std::vector<int>& devices, int rows,
                                              int64_t cells) {
    std::vector<uint64_t> b(devices.size(), 0);
    const std::vector<int> pdev = part_devices(s, devices);
    for (size_t k = 0; k < s.state.size(); ++k) {
        const int i = pdev[k] < 0 ? -1 : index_of(devices, pdev[k]);
        if (i < 0 || !s.state[k].bytes_per_cell) continue;
        const uint64_t one = (uint64_t) std::max<int64_t>(1, cells) * s.state[k].bytes_per_cell;
        b[(size_t) i] += (one + alloc_slack(one)) * (uint64_t) std::max(1, rows);
    }
    return b;
}

// `load_state` (load_state_bytes; empty: the cache at load is the one at full length): the conversations' state at
// load per card - the slots at load are sized past the must and that, the ones at full past the whole need.
inline CacheFit cache_fit(const model::ModelSpec& s, const std::vector<int>& devices, const mem::PlanResult& r,
                          const std::vector<uint64_t>& load_state = {}) {
    CacheFit f;
    f.slots.assign(devices.size(), 0);
    f.full.assign(devices.size(), 0);
    f.all.assign(devices.size(), 0);
    f.floor.assign(devices.size(), 0);
    f.slot_bytes.assign(devices.size(), 0);
    f.stream.assign(devices.size(), 0);
    f.width.assign(devices.size(), 0);
    std::vector<uint64_t> stream(devices.size(), 0), st_fixed(devices.size(), 0), st_expert(devices.size(), 0);
    std::vector<int64_t> st_width(devices.size(), 0), st_turns(devices.size(), 0);
    if (!s.placement) return f;
    for (const model::DevicePlace& dp : s.placement->devices) {
        const int i = index_of(devices, dp.dev);
        if (i < 0 || dp.cache_slots <= 0 || dp.cache_slot_bytes == 0) continue;
        f.any = true;
        f.all[(size_t) i] += dp.cache_slots;
        f.floor[(size_t) i] += dp.cache_min_slots;
        f.slot_bytes[(size_t) i] = std::max<uint64_t>(f.slot_bytes[(size_t) i], dp.cache_slot_bytes);
        stream[(size_t) i] += dp.cache_stream_bytes;
        st_fixed[(size_t) i] += dp.cache_stream_fixed_bytes;
        st_expert[(size_t) i] = std::max(st_expert[(size_t) i], dp.cache_stream_expert_bytes);
        st_width[(size_t) i] = std::max(st_width[(size_t) i], dp.cache_stream_width);
        st_turns[(size_t) i] = std::max<int64_t>(st_turns[(size_t) i], dp.cache_stream_turns);
    }
    for (size_t i = 0; i < devices.size() && i < r.devices.size(); ++i) {
        if (!f.slot_bytes[i]) continue;
        const mem::DeviceLine& l = r.devices[i];
        auto slots_in = [&](uint64_t need, uint64_t st) {
            const uint64_t room = l.capacity > need + st ? l.capacity - need - st : 0;
            return std::min<int64_t>(f.all[i], (int64_t) (room / f.slot_bytes[i]));
        };
        // a card short of its experts at the full context books the stream stage first (from load: it streams once
        // its cache gives way), the slots in what is left - the stage only as wide as the card's shortfall (the
        // most misses one layer can have; at least kStreamMinWidth, at most the family's width): a layer's misses
        // past it run on the CPU lane, so the width costs speed, never an answer
        f.full[i] = slots_in(l.need, 0);
        if (f.full[i] < f.all[i]) {
            if (st_expert[i] && st_width[i] > 0) {
                f.width[i] = std::min<int64_t>(st_width[i], std::max<int64_t>(kStreamMinWidth, f.all[i] - f.full[i]));
                const uint64_t turn = (uint64_t) f.width[i] * st_expert[i];
                f.stream[i] = st_fixed[i] + (uint64_t) std::max<int64_t>(1, st_turns[i]) * (turn + alloc_slack(turn));
            } else {
                f.width[i] = -1;
                f.stream[i] = stream[i];
            }
            f.full[i] = slots_in(l.need, f.stream[i]);
        }
        const uint64_t at_load = i < load_state.size() ? std::min(l.need, l.must + load_state[i]) : l.need;
        f.slots[i] = std::max(f.full[i], slots_in(at_load, f.stream[i]));
        if (r.valid && f.full[i] < f.floor[i])
            f.why += std::string(f.why.empty() ? "" : "; ") + "card " + std::to_string(devices[i]) + " holds " +
                     std::to_string(f.full[i]) + " expert slots past its need, its floor is " +
                     std::to_string(f.floor[i]) + " (" + gib((uint64_t) (f.floor[i] - f.full[i]) * f.slot_bytes[i]) +
                     " short)";
    }
    return f;
}

// The bytes of the experts the cards hold with every conversation at the context (what the RAM store's grant is taken
// against: an expert that gives way later is served from RAM too).
inline uint64_t cards_experts(const CacheFit& f) {
    uint64_t b = 0;
    for (size_t i = 0; i < f.full.size(); ++i) b += (uint64_t) std::max<int64_t>(0, f.full[i]) * f.slot_bytes[i];
    return b;
}

// The host RAM the conversations may take (parked chats and host tiers, F8): the host's room less what the experts were
// granted, or what they hold after the load where the family says it (Model::expert_ram_held). At least 1: 0 means no limit.
inline uint64_t chats_room(const mem::PlanResult& r, int64_t held = -1) {
    const uint64_t experts = held >= 0 ? (uint64_t) held : r.expert_ram_asked ? r.expert_ram : 0;
    return r.host_capacity > experts ? r.host_capacity - experts : 1;
}

inline std::string cache_lines(const CacheFit& f, const std::vector<int>& devices) {
    std::string o;
    for (size_t i = 0; i < devices.size() && i < f.slots.size(); ++i)
        if (f.slot_bytes[i])
            o += "card " + std::to_string(devices[i]) + ": " + f.name + " " + std::to_string(f.slots[i]) + " of " +
                 std::to_string(f.all[i]) + " slots at load (" + gib((uint64_t) f.slots[i] * f.slot_bytes[i]) +
                 ", floor " + std::to_string(f.floor[i]) + ")" +
                 (f.slots[i] < f.all[i] ? "; the rest from host RAM" : "; every " + f.one + " on the card") +
                 (f.full[i] < f.slots[i] ? "; at the full context " + std::to_string(f.slots[i] - f.full[i]) +
                                               " give way (" + std::to_string(f.full[i]) + " left)"
                  : f.full[i] == f.all[i] ? std::string() : "; the same at the full context") +
                 (f.stream[i] ? ", a stream stage of " + gib(f.stream[i]) +
                                    (f.width[i] > 0 ? " (" + std::to_string(f.width[i]) + " wide)" : std::string())
                              : std::string()) + "\n";
    return o;
}

// Why this family does not keep its K/V in the format asked for (empty: it does, or none was named).
inline std::string kv_refusal(const model::ModelSpec& s, const std::string& kv) {
    if (kv.empty() || s.info.vocab <= 0) return {};   // (a pack that did not read: bind names that)
    std::string known;
    for (const std::string& f : s.caps.kv_formats) {
        if (f == kv) return {};
        known += (known.empty() ? "" : ", ") + f;
    }
    return "family '" + s.info.family + "' has no K/V format '" + kv + "' (" + (known.empty() ? "it offers no choice" : known) + ")";
}

// What each card holds now against what the plan booked for it (the device seat): `base` its bytes in use before the
// load; at bind (no conversation yet) the family's allocation against the card's must, later against must + the
// per-cell state at the context. A card past its booking says so: the plan missed an allocation.
inline std::vector<uint64_t> cards_in_use(const std::vector<int>& devices, mem::PartMemory& memory) {
    std::vector<uint64_t> u;
    for (int d : devices) {
        size_t fr = 0, tot = 0;
        memory.mem_info(d, &fr, &tot);
        u.push_back(tot > fr ? (uint64_t) (tot - fr) : 0);
    }
    return u;
}

inline std::vector<uint64_t> cache_bytes(const CacheFit& f) {
    std::vector<uint64_t> b(f.slots.size(), 0);
    for (size_t i = 0; i < b.size(); ++i) b[i] = (uint64_t) f.slots[i] * f.slot_bytes[i] + f.stream[i];
    return b;
}

// The compiled give-way table's rank for a step id, or -1 (a wiring error: the id is not in the table).  The
// ids are the table's own wording (config::kGiveWayOrder's `id`), read from there and never retyped (D-002);
// QFN's give_way_rank, engines/qfn/src/program/evict_conversations.hpp:58-62, the host's copy of it.
inline int give_way_rank(std::string_view id) {
    for (const config::GiveWayStep& s : config::kGiveWayOrder)
        if (id == s.id) return s.rank;
    return -1;
}

// Book as used, per card (QFN's give-way against its resident budget): `state` is what the plan left the
// conversations past the card's must and its cache at load; a growth past it makes the family's cache give way
// (the budget grows by what it gave), a quiet point takes back what the conversations no longer fill. The cache
// never gives way below its floor (G3: `room` = (slots at load - floor) x slot bytes): past it the allocation is
// refused (the store parks or the request fails), logged once a card. A quiet point right after a give-way takes
// nothing back (G5: a read that grows chunk by chunk would give way and take back once a chunk); the next quiet
// point with no give-way between takes it.
struct CardBudget {
    std::vector<int> devs;
    std::vector<uint64_t> state, room, given;
    std::vector<char> gave;   // a give-way since the last quiet point
    std::vector<uint64_t> lent;   // of `given`, what the picture encoder has: no conversation's budget meanwhile
    std::vector<char> floor_said;
    std::function<uint64_t(int dev, uint64_t bytes)> give_way, take_back;   // the family's (Model::give_way/take_back)
    // SAGUARO_HOST_GIVEWAY_TABLE (ref/ELASTIC-HOST-PLAN.md 5.1): the compiled give-way table's sources.  Each
    // answers one of config::kGiveWayOrder's ranks (`rank`, read by give_way_rank from the table's ids); the walk
    // asks them in the table's order, not the single give_way at one floor.  `cache`: this source is the card's own
    // cache - its give is at most down to the floor in whole slots (G3) and is booked into state/given; the other
    // ranks give host RAM (saved copies, the expert RAM tier), which frees no card byte: logged with their rank,
    // not booked.  Empty (the switch off): make_room is the single give_way path below, byte for byte.
    struct Source {
        int rank = 0;
        std::string owner;
        bool cache = false;
        std::function<uint64_t(int dev, uint64_t want)> release;
    };
    std::vector<Source> sources;
    bool table = false;
    uint64_t floor_hits = 0;
    std::string name = "expert cache";

    void init(const std::vector<int>& d, const std::vector<uint64_t>& st, const CacheFit& f) {
        devs = d;
        name = f.name;
        state = st;
        state.resize(d.size(), 0);
        room.assign(d.size(), 0);
        lent.assign(d.size(), 0);
        given.assign(d.size(), 0);
        gave.assign(d.size(), 0);
        floor_said.assign(d.size(), 0);
        for (size_t i = 0; i < d.size() && i < f.slots.size(); ++i)
            room[i] = f.slots[i] > f.floor[i] ? (uint64_t) (f.slots[i] - f.floor[i]) * f.slot_bytes[i] : 0;
        slot.assign(d.size(), 0);
        for (size_t i = 0; i < d.size() && i < f.slot_bytes.size(); ++i) slot[i] = f.slot_bytes[i];
    }
    int index(int dev) const {
        for (size_t i = 0; i < devs.size(); ++i)
            if (devs[i] == dev) return (int) i;
        return -1;
    }
    uint64_t shortfall(int dev, uint64_t used, uint64_t bytes) const {
        const int i = index(dev);
        if (i < 0) return 0;
        const uint64_t b = state[(size_t) i];
        return used + bytes > b ? used + bytes - b : 0;
    }
    // `bytes` more on `dev` beside `used`: the cache gives way what the budget is short (failed: the card refused
    // it, `bytes` itself), at most down to its floor; the bytes it gave.  `conv` is the conversation the
    // allocation is for (0: none - the give still logs, with for_conv=0).  `least`: what the family wants given for it
    // (Model::short_of).
    uint64_t make_room(int dev, uint64_t used, uint64_t bytes, bool failed, uint64_t conv = 0, uint64_t least = 0) {
        if (table && !sources.empty()) return make_room_table(dev, used, bytes, failed, conv);
        const int i = index(dev);
        if (i < 0 || !give_way) return 0;
        const size_t k = (size_t) i;
        uint64_t want = failed ? bytes : shortfall(dev, used, bytes);
        if (!want && !least) return 0;
        const uint64_t left = room[k] > given[k] ? room[k] - given[k] : 0;
        const uint64_t cap = slot[k] ? left / slot[k] * slot[k] : left;   // (whole slots: the family rounds up)
        if (want > cap) {
            ++floor_hits;
            if (!floor_said[k])
                std::fprintf(stderr, "[host] card %d: the %s is at its floor - a conversation's %.2f MiB is "
                             "refused past it (it parks, or the request fails)\n", dev, name.c_str(), (double) bytes / (1 << 20));
            floor_said[k] = 1;
            want = cap;
        }
        want = std::max(want, std::min(least, cap));
        if (!want) return 0;
        const uint64_t got = give_way(dev, want);
        state[k] += got;
        given[k] += got;
        if (got) gave[k] = 1;
        if (got || failed)
            std::fprintf(stderr, "[host] card %d: mem.give owner=%s bytes=%llu (%.2f MiB) for_conv=%llu for a "
                                 "conversation's %.2f MiB%s\n",
                         dev, name.c_str(), (unsigned long long) got, (double) got / (1 << 20),
                         (unsigned long long) conv, (double) bytes / (1 << 20), failed ? " (the card refused it)" : "");
        return got;
    }
    // The picture encoder's room: the cache gives way for it down to its floor.
    uint64_t lend(int dev, uint64_t bytes) {
        const int i = index(dev);
        if (i < 0 || !give_way) return 0;
        const size_t k = (size_t) i;
        const uint64_t left = room[k] > given[k] ? room[k] - given[k] : 0;
        const uint64_t want = slot[k] ? std::min((bytes + slot[k] - 1) / slot[k] * slot[k], left / slot[k] * slot[k]) : std::min(bytes, left);
        if (want == 0) return 0;
        const uint64_t got = give_way(dev, want);
        given[k] += got;
        lent[k] += got;
        std::fprintf(stderr, "[host] card %d: mem.give owner=%s bytes=%llu (%.2f MiB) for the picture encoder\n", dev, name.c_str(),
                     (unsigned long long) got, (double) got / (1 << 20));
        return got;
    }
    void lend_back(int dev) {   // (the next quiet point gives it to the cache)
        const int i = index(dev);
        if (i < 0) return;
        state[(size_t) i] += lent[(size_t) i];
        lent[(size_t) i] = 0;
    }
    // a quiet point: the budget the conversations no longer fill back to the cache; the bytes it took
    // `settled`: no chat is opening or being read, so a give-way just before is no growth under way; `least`: less than
    // that is not worth landing the steps for.
    uint64_t quiet(int dev, uint64_t used, bool settled = false, uint64_t least = 0) {
        const int i = index(dev);
        if (i < 0 || !take_back) return 0;
        const size_t k = (size_t) i;
        if (std::exchange(gave[k], 0) && !settled) return 0;   // (a growth under way: the next quiet point)
        if (state[k] <= used || state[k] - used < least) return 0;
        const uint64_t got = take_back(dev, state[k] - used);
        state[k] -= std::min(state[k], got);
        room[k] += got > given[k] ? got - given[k] : 0;   // (past the load's size: it can give that way too)
        given[k] -= std::min(given[k], got);
        if (got) {
            floor_said[k] = 0;
            std::fprintf(stderr, "[host] card %d: mem.take_back owner=%s bytes=%llu (%.2f MiB) for_conv=none\n",
                         dev, name.c_str(), (unsigned long long) got, (double) got / (1 << 20));
        }
        return got;
    }

private:
    std::vector<uint64_t> slot;

    // The table walk (SAGUARO_HOST_GIVEWAY_TABLE): the compiled give-way order (config::kGiveWayOrder) through its
    // ranks 1..7, each rank's source asked for what is still wanted - the Broker's walk
    // (runtime/mem/broker.hpp:368-393, give_through_table) over the host's sources, with the card's own floor (G3)
    // on the cache rank.  Ranks with no source here (page cache, PLE rows, and the idle-VRAM split of ranks 3/6,
    // which is the Store's idle pass's job) are passed over; ranks 8/9 pause rather than give (SCHED-9), so the
    // walk ends and the request waits as it does today - a running answer never ends because of the walk.  The
    // cache rank's give is booked into state/given as the single give_way's is; the RAM ranks' (saved copies, the
    // expert RAM tier) free host RAM, not card bytes: logged with their rank, not booked.  The bytes given, every
    // rank.  One mem.give line per rank that gave, with its owner and rank (the gap table's per-give logging).
    uint64_t make_room_table(int dev, uint64_t used, uint64_t bytes, bool failed, uint64_t conv) {
        const int i = index(dev);
        if (i < 0) return 0;
        const size_t k = (size_t) i;
        uint64_t want = failed ? bytes : shortfall(dev, used, bytes);
        if (!want) return 0;
        uint64_t got = 0;
        for (const config::GiveWayStep& step : config::kGiveWayOrder) {
            if (!want) break;
            if (step.rank < mem::kBrokerFirstRank) continue;   // (rank 0: idle time only)
            if (step.rank > mem::kBrokerLastRank) break;       // (ranks 8/9 pause rather than give)
            for (const Source& s : sources) {
                if (s.rank != step.rank || !s.release) continue;
                uint64_t ask = want;
                if (s.cache) {
                    const uint64_t left = room[k] > given[k] ? room[k] - given[k] : 0;
                    const uint64_t cap = slot[k] ? left / slot[k] * slot[k] : left;   // (whole slots: the family rounds up)
                    if (ask > cap) {
                        ++floor_hits;
                        if (!floor_said[k])
                            std::fprintf(stderr, "[host] card %d: the %s is at its floor - a conversation's %.2f MiB is "
                                         "refused past it (it parks, or the request fails)\n", dev, name.c_str(), (double) bytes / (1 << 20));
                        floor_said[k] = 1;
                        ask = cap;
                    }
                    if (!ask) continue;   // (the cache is at its floor: nothing more from it)
                }
                const uint64_t n = s.release(dev, ask);
                if (!n) continue;
                want -= n < want ? n : want;
                got += n;
                if (s.cache) {
                    state[k] += n;
                    given[k] += n;
                }
                std::fprintf(stderr, "[host] card %d: mem.give owner=%s bytes=%llu (%.2f MiB) for_conv=%llu rank=%d "
                             "for a conversation's %.2f MiB\n",
                             dev, s.owner.c_str(), (unsigned long long) n, (double) n / (1 << 20),
                             (unsigned long long) conv, step.rank, (double) bytes / (1 << 20));
            }
        }
        if (got) gave[k] = 1;
        if (failed && !got)   // (the card refused it and nothing gave: said once, as the single path's line is)
            std::fprintf(stderr, "[host] card %d: mem.give owner=%s bytes=0 (0.00 MiB) for_conv=%llu for a "
                                 "conversation's %.2f MiB (the card refused it)\n",
                         dev, name.c_str(), (unsigned long long) conv, (double) bytes / (1 << 20));
        return got;
    }
};

// ---- SAGUARO_HOST_WINDOW_GROWS (ref/ELASTIC-HOST-PLAN.md step 7; OFF until measured): the K/V window is
// elastic - at a quiet point it takes free card memory (Store::resize_window), and under a card's need it gives
// back first (Store::give_window, asked by the Store's dev_alloc before the idle parking and before the family's
// cache gives way again) and takes last (its quiet step runs after CardBudget::quiet has taken the cache's bytes
// back). QFN is the reference and its numbers are used, named (the plan's "use its numbers, name them"):
//   trigger 512 MiB - engines/qfn/include/saguaro_qfn/core/vram_giveway.hpp:37 (below_bytes,
//                     SAGUARO_VRAM_GIVEWAY_MIB): free bytes under it are the card being taken; the window gives
//                     back BEFORE the cache gives (engines/qfn/src/program/generate.cpp's kv_window_step shrink
//                     trigger: "the window gives back BEFORE the cache gives to the driver ... the window is the
//                     FIRST to give (design 3.6's priority rule)").
//   band    512 MiB - vram_giveway.hpp:41 (band_bytes): the band IS the hysteresis - a grow runs only above
//                     trigger + band (band_top, vram_giveway.hpp:48), so a give-way that left the card AT the
//                     band top is never grown back by the sample that sees it there (vram_giveway.hpp:60-67):
//                     no swinging around one line.
//   step    256 MiB - vram_giveway.hpp:44 (step_bytes): the most one round moves, either way.
//   cell step 8192  - engines/qfn/src/core/layer.cpp:720 (g_kv_win_step, SAGUARO_KV_RESIDENT_ELASTIC_STEP): the
//                     window's target moves in whole steps; the settle asks at most one step a round
//                     (kvw_settle_target, engines/qfn/include/saguaro_qfn/core/kv_resident_elastic.hpp:88-92).
// A running answer never waits for it: the grow runs only at the loop's quiet point (no row in flight -
// runtime/sched/src/host_loop.cpp's run()), the give is one soft pass inside the allocating answer's own path.
struct WindowGrow {
    uint64_t trigger_bytes = 512ull << 20;
    uint64_t band_bytes = 512ull << 20;
    uint64_t step_bytes = 256ull << 20;
    int64_t step_cells = 8192;

    uint64_t band_top() const { return trigger_bytes + band_bytes; }
    // The bytes the window may take at a quiet point with `free` bytes free on the card: 0 at or under the band
    // top (the hysteresis), else the excess over it, at most `step_bytes` and at most `room` - the bytes the
    // window can still take (Store::WindowFacts::room).
    uint64_t grow_ask(uint64_t free_bytes, uint64_t room) const {
        if (free_bytes <= band_top() || !room) return 0;
        return std::min(std::min(free_bytes - band_top(), step_bytes), room);
    }
    // The bytes the window gives back with `free` bytes free on the card: 0 at or above the trigger (the card is
    // not being taken), else the ask tops the card up to the band top, at most `step_bytes` and `shrinkable`.
    uint64_t shrink_ask(uint64_t free_bytes, uint64_t shrinkable) const {
        if (free_bytes >= trigger_bytes || !shrinkable) return 0;
        return std::min(std::min(band_top() - free_bytes, step_bytes), shrinkable);
    }
};

// The host's wiring of the window's elasticity (host_main.cpp: the switch's load line, StoreConfig's window_give
// and the quiet hook). `on` is SAGUARO_HOST_WINDOW_GROWS - off until measured, and then nothing runs: the window
// stays exactly the load's resolve_window decision. `gave` per card records a give since the last quiet point: a
// quiet point right after a give takes nothing back - the host's own rule for the cache (CardBudget::quiet's G5)
// and QFN's "a round that gives does not also grow" (generate.cpp's kv_window_step: the shrink half runs and
// returns before the grow half). The quiet point's order is the plan's: the cache takes back first (CardBudget::
// quiet ran before this), the window takes last - and only what is still free above the band top.
struct WindowElastic {
    WindowGrow grow;
    bool on = false;
    std::vector<int> devs;
    std::vector<char> gave;

    void init(const std::vector<int>& d) {
        devs = d;
        gave.assign(d.size(), 0);
    }
    int index(int dev) const {
        for (size_t i = 0; i < devs.size(); ++i)
            if (devs[i] == dev) return (int) i;
        return -1;
    }
    // The allocation path (the Store's dev_alloc asks it): the window gives `bytes` back on `dev` first. A give
    // arms the no-swing rule: the next quiet point takes nothing back.
    uint64_t give(conv::Store& store, int dev, uint64_t bytes, uint64_t conv = 0) {
        if (!on) return 0;
        const uint64_t got = store.give_window(dev, bytes, conv);
        if (got) {
            const int i = index(dev);
            if (i >= 0) gave[(size_t) i] = 1;
        }
        return got;
    }
    // The quiet point, per card - after CardBudget::quiet (the cache takes its bytes back first: the window is
    // the last to take). Two halves in QFN's kv_window_step order: the SHRINK first (under the trigger - the card
    // is being taken - the window gives back; a give proceeds even after a give since the last quiet point,
    // because it is a give and not a take-back, and a round that gives does not also grow), then the GROW (above
    // the band top the window grows into the free bytes, at most one step of whole cells - WindowGrow's numbers -
    // bounded by what the card's records can use). No swinging: a give since the last quiet point takes NOTHING
    // BACK - the grow half is skipped (the host's G5 rule for the cache, CardBudget::quiet, and QFN's round
    // rule); the next quiet point with no give between takes. One log line per move (mem.grow / mem.give).
    void quiet(conv::Store& store, mem::PartMemory& memory) {
        if (!on) return;
        for (size_t k = 0; k < devs.size(); ++k) {
            const int dev = devs[k];
            const bool gave_since = gave[k];
            gave[k] = 0;
            size_t fr = 0, tot = 0;
            memory.mem_info(dev, &fr, &tot);
            const conv::Store::WindowFacts f = store.window_facts(dev);
            const uint64_t shrink = grow.shrink_ask(fr, f.bytes);
            if (shrink) {
                const uint64_t got = give(store, dev, shrink);
                if (got) continue;   // (a round that gives does not also grow)
            }
            if (gave_since) continue;   // (memory given back since the last quiet point is not taken again now)
            const uint64_t ask = grow.grow_ask(fr, f.room);
            if (!ask) continue;
            int64_t cells = std::max<int64_t>(1, grow.step_cells);
            cells = std::min(cells, std::max<int64_t>(0, store.config().max_cells - 1 - f.cap));
            if (f.records && f.cell_bytes)
                cells = std::min<int64_t>(cells, std::max<int64_t>(0, (int64_t) (ask / (f.cell_bytes * (uint64_t) f.records))));
            if (cells <= 0) continue;
            std::string err;
            const int64_t from = f.cap;
            if (store.resize_window(f.cap + cells, err))
                std::fprintf(stderr, "[host] card %d: mem.grow owner=kv-window cells %lld -> %lld for_conv=none - "
                                     "the window took free card memory at a quiet point\n",
                             dev, (long long) from, (long long) store.config().window_cells);
        }
    }
};

inline std::string card_use_lines(const mem::PlanResult& r, const std::vector<int>& devices, mem::PartMemory& memory,
                                  const std::vector<uint64_t>& base, bool at_bind,
                                  const std::vector<uint64_t>& cache = {}, bool* over = nullptr,
                                  const model::Placement* pl = nullptr) {
    const std::vector<uint64_t> now = cards_in_use(devices, memory);
    auto mib = [](uint64_t b) {
        char t[32];
        std::snprintf(t, sizeof t, "%.1f MiB", (double) b / (1 << 20));
        return std::string(t);
    };
    std::string o;
    for (size_t i = 0; i < r.devices.size() && i < devices.size() && i < base.size(); ++i) {
        const uint64_t used = now[i] > base[i] ? now[i] - base[i] : 0;
        const uint64_t booked = (at_bind ? r.devices[i].must : r.devices[i].need) + (i < cache.size() ? cache[i] : 0);
        o += "[host] card " + std::to_string(devices[i]) + ": allocated " + mib(used) + (at_bind ? " at bind" : "") +
             " of " + mib(booked) + " booked" + (at_bind ? " (must + expert cache)" : " (must + per-cell state at the context + expert cache)");
        if (used > booked) {
            o += " - PAST THE PLAN by " + mib(used - booked);
            if (over) *over = true;
        }
        if (at_bind && pl) {   // (must holds the conversations' first state and the logits window too: not there yet)
            uint64_t load = i < cache.size() ? cache[i] : 0;
            for (const model::DevicePlace& d : pl->devices)
                if (d.dev == devices[i]) load += d.weight_bytes + d.work_bytes + d.slack_bytes + d.scratch_bytes;
            o += "; the load itself " + mib(load) + " booked";
        }
        o += "\n";
    }
    return o;
}

// The refusal's words for an invalid plan: the card that does not fit, by how much, and the planner's suggestions.
inline std::string refusal(const mem::PlanResult& r, const std::vector<int>& devices) {
    std::string why;
    for (size_t i = 0; i < r.devices.size() && i < devices.size(); ++i) {
        const mem::DeviceLine& l = r.devices[i];
        if (l.ok) continue;
        why += std::string(why.empty() ? "" : "; ") + "card " + std::to_string(devices[i]) + " needs " + gib(l.need) +
               " (weights + buffers + fixed state + slack " + gib(l.must) + ", per-cell state at the context " +
               gib(l.guarantee) + "), it has " + gib(l.have);
    }
    if (r.pinned_need > r.host_pinned_capacity)   // (F11: on ROCm the pinned total is at most TTM's limit)
        why += std::string(why.empty() ? "" : "; ") + "the conversations' host tier needs " + gib(r.pinned_need) +
               " of pinned host memory, the pinned room is " + gib(r.host_pinned_capacity) +
               (r.host_pinned_capacity < r.host_capacity ? " (ROCm's TTM pages_limit, less its margin)" : "") +
               " - a smaller --max-context or --parallel, or a larger TTM pages_limit";
    if (r.expert_ram_short) {   // (settle_expert_ram: the cards hold their part)
        return "the experts off the cards need " + gib(r.expert_ram + r.expert_ram_short) + " of RAM, " + gib(r.expert_ram) +
               " are left beside the conversations - a smaller --max-context or --parallel, a card that holds every expert, or more RAM";
    }
    if (why.empty()) why = "the plan is short on " + r.largest_term + " by " + gib(r.shortfall);
    if (r.suggestions.max_context > 0)
        why += "; at --parallel " + std::to_string(r.g) + " a --max-context up to " +
               std::to_string(r.suggestions.max_context) + " fits";
    if (r.suggestions.max_g > 0 && r.suggestions.max_g < r.g)
        why += "; at this context --parallel " + std::to_string(r.suggestions.max_g) + " fits";
    if (r.suggestions.max_context == 0 && r.suggestions.max_g == 0 && r.pinned_need <= r.host_pinned_capacity)
        why += "; no context fits: the weights alone are past a card - more cards, or a smaller quant";
    return why;
}

}  // namespace saguaro::app
