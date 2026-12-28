// engines/qfn/src/program/load_helpers.cpp - moved word for word out of generate.cpp (tools/qfn_host_move_proof.py).
#include "load_helpers.hpp"

#include "../../../../models/qfn/qfn_engine.hpp"   // Drive

#include "saguaro/mem/pressure.hpp"   // ttm_margin_bytes
#include "saguaro_qfn/core/capture_lock.hpp"
#include "saguaro_qfn/core/device.hpp"
#include "saguaro_qfn/core/device_error.hpp"
#include "saguaro_qfn/core/expert_source.hpp"
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/numa_place.hpp"
#include "saguaro_qfn/platform/memory.hpp"
#include "saguaro_qfn/platform/numa.hpp"
#if defined(SAGUARO_GPU_METAL)
#include "platform/mac/mac_memory.hpp"
#include "platform/mac_facts.hpp"
#endif
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

using strata::config::Options;
using saguaro::model::qfn::Drive;
using Clock = std::chrono::steady_clock;

namespace strata::program::load {
// Windows' WDDM driver model: native Windows, or WSL2 (its GPU goes through /dev/dxg to the Windows driver).  There,
// pinning a large arena into two CUDA contexts leaves WDDM refusing every later allocation (the 5080 + 3090 rig);
// a Linux driver has no such limit (#253: the 8 GiB cap cost a 4090 + 3060 split 3x of its prompt speed).
bool under_wddm() {
#ifdef _WIN32
    return true;
#else
    static const bool dxg = std::filesystem::exists("/dev/dxg");
    return dxg;
#endif
}

// #620 #486: " (N MiB of M MiB VRAM free on this GPU)" for an allocation's failure message (clears the error first)
std::string vram_free_note() {
    (void) cudaGetLastError();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, " (%llu MiB of %llu MiB VRAM free on this GPU)", (unsigned long long) (free_b >> 20),
                  (unsigned long long) (total_b >> 20));
    return buf;
}

// planner-metal-lines item 2: the backend's own words for its device and its memory - the load report's lines
// take both from here, so no line can name a device the backend does not have.  Metal: one GPU, one unified
// memory (no card index, no VRAM - the Mac's load said "2 slot sessions on CUDA0" and "GiB of VRAM" for a
// machine with no cards and no VRAM).  CUDA/HIP: the card index and "VRAM", byte for byte as before.
#if defined(SAGUARO_GPU_METAL)
const char* backend_mem_word() { return "unified memory"; }
std::string backend_device_name(int dev) { (void) dev; return "GPU"; }
#else
const char* backend_mem_word() { return "VRAM"; }
std::string backend_device_name(int dev) { return "CUDA" + std::to_string(dev); }
#endif

// SAGUARO_RSS_TRACE=1: the process's mapped file pages (the arena) at a startup step - who reads the arena back
void rss_probe(const char* where) {
    static const bool on = std::getenv("SAGUARO_RSS_TRACE") != nullptr;
    if (!on) return;
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "RssFile:", 8) == 0) { kb = std::atoll(line + 8); break; }
    std::fclose(f);
    std::fprintf(stderr, "saguaro rss: %s: RssFile %.2f GiB\n", where, (double) kb / (1024.0 * 1024.0));
    std::fflush(stderr);
}

void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out) {
    Drive* t = (Drive*) user;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch(&t->d, x_f, ids, weights, n_embd, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // THE ROUTING TRACE.  Written AFTER the dispatch so the layer index is still this layer's: `d.layers` is
    // advanced by the adapter as it consumes the blob, and reading it after the call is the same value the
    // dispatch used.  Record = int32 layer, int32 k, k int32 ids, k float weights.
    if (t->routing != nullptr) {
        // **`d.layers` HAS ALREADY BEEN ADVANCED BY THE TIME THIS RUNS, AND THE FIRST TRACE WAS OFF BY ONE
        // BECAUSE OF IT.**  The adapter walks the blob by incrementing `d.layers` as it consumes each layer's
        // experts, so after the dispatch it holds the NEXT layer's index.  `tools/make_profile.py` caught it
        // with a bounds check when the trace turned out to span 1..48 instead of 0..47.  The hit-rate CURVE was
        // unaffected - it is a per-layer split, and shifting every layer by one preserves both metrics - but
        // anything keyed on the layer index, which is exactly what a cache profile is, would have been wrong.
        const int32_t layer_idx = (int32_t) (t->d.layers - 1);
        if (layer_idx < 0 || layer_idx >= strata::geo::kLayers) {
            std::fprintf(stderr, "saguaro generate: the routing trace saw layer %d, outside 0..%d\n", layer_idx, strata::geo::kLayers - 1);
            return;
        }
        const int32_t rec[2] = {layer_idx, (int32_t) k};
        std::fwrite(rec, sizeof rec, 1, t->routing);
        std::fwrite(ids, sizeof(int32_t), (size_t) k, t->routing);
        std::fwrite(weights, sizeof(float), (size_t) k, t->routing);
    }
}

/// SAGUARO_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized)
void mem_mark(const char* where) {
    static const char* const env = std::getenv("SAGUARO_TRACE");
    if (env == nullptr) return;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "saguaro trace: %lld MiB free after %s\n", (long long) (free_b >> 20), where);
    // SAGUARO_TRACE=2: also wait for the device here and name the first step after which it reports an error.  A
    // "sticky" failure (#2013: unspecified launch failure surfacing in a later, unrelated call) is then pinned to
    // the step that ran the faulting work.  Only a diagnostic: it adds a synchronisation per mark.
    if (env[0] == '2') {
        const cudaError_t sync_e = strata::core::device_sync();
        const cudaError_t last_e = cudaGetLastError();
        std::fprintf(stderr, "saguaro trace: device %s after %s (sync: %s, last error: %s)\n",
                     sync_e == cudaSuccess && last_e == cudaSuccess ? "ok" : "ERROR", where, cudaGetErrorString(sync_e),
                     cudaGetErrorString(last_e));
    }
}

#if defined(__linux__)
/// A small sysfs/procfs file's content ("" when it cannot be read).
std::string read_small_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::string text;
    char buf[512];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
    std::fclose(f);
    return text;
}
#endif

#if !defined(SAGUARO_GPU_METAL)
/// The per-card facts: each card's TOTAL VRAM (cudaMemGetInfo's total - the driver's own figure, the plan's
/// "per card total VRAM") and its NUMA node (numa_place.hpp's device_numa_node, -1 unknown; the card's
/// pinned K/V share is checked on that node, CTX-3a).  The current device is restored: the probe reads the
/// cards, it does not move the load.  A card the driver cannot read is skipped - the plan runs on what it
/// can read; no cards at all is the planner's invalid-by-absence, which the glue never refuses on
/// (load_plan.hpp's load_verdict: the warn-and-go side).
std::vector<saguaro::mem::DeviceFact> probe_card_facts(const std::vector<int>& devices) {
    std::vector<saguaro::mem::DeviceFact> out;
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) { (void) cudaGetLastError(); cur = 0; }
    for (int d : devices) {
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(d) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        saguaro::mem::DeviceFact df;
        df.vram_bytes = total_b;
        df.node = strata::core::device_numa_node(d);
        out.push_back(df);
    }
    (void) cudaSetDevice(cur);
    (void) cudaGetLastError();
    return out;
}
#endif

/// The host facts: MemTotal (the platform reader - /proc/meminfo's MemTotal's sense), the cgroup limit
/// (expert_source.hpp's reader: the tightest limit of the group and its ancestors; ~0 = none), the per-node
/// MemTotal shares (the node meminfo files; empty = one node, or the tree unreadable - the planner then
/// checks the total on one node) and the ROCm TTM pages_limit (CTX-3a: DMA-pinned host memory is at most
/// it; /sys/module/ttm's parameter, else amdgpu's; pages x the page size, 0 = unknown - the term does not
/// bind).  Linux reads the node and TTM figures; elsewhere they stay 0/empty (the planner's defaults).
#if defined(__linux__)
/// The ROCm TTM pages_limit (CTX-3a: DMA-pinned host memory is at most it; /sys/module/ttm's
/// parameter, else amdgpu's; pages x the page size, 0 = unknown - the term does not bind).  The
/// plan's facts and p3-memory-modes' dedicated arena (host_arena_set_dedicated, called at the
/// settings read - before the plan's facts exist) read the same figure through this one probe.
uint64_t probe_ttm_pinned_limit() {
    for (const char* path : {"/sys/module/ttm/parameters/pages_limit", "/sys/module/amdgpu/parameters/pages_limit"}) {
        const uint64_t pages = strata::core::parse_ttm_pages_limit(read_small_file(path));
        if (pages == 0) continue;
        const long page = sysconf(_SC_PAGE_SIZE);
        return pages * (uint64_t) (page > 0 ? page : 4096);
    }
    return 0;
}
#endif

void probe_host_facts(saguaro::mem::MachineFacts& facts) {
    facts.ram_bytes = strata::platform::total_physical_memory();
    strata::core::detail::HostMemory hm;
    if (strata::core::detail::host_available_memory(hm) && hm.cgroup_limit != ~uint64_t{0})
        facts.cgroup_limit_bytes = hm.cgroup_limit;
#if defined(__linux__)
    const int nn = strata::platform::numa_node_count();
    if (nn > 1) {
        for (int n = 0; n < nn; ++n) {
            const uint64_t b = strata::core::parse_meminfo_total(
                read_small_file("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo"));
            if (b == 0) { facts.node_bytes.clear(); break; }   // the tree unreadable: one node of ram_bytes
            facts.node_bytes.push_back(b);
        }
    }
    facts.ttm_pinned_limit_bytes = probe_ttm_pinned_limit();
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906) || defined(__HIPCC__)
    // rocm-pressure-swap: the plan's pinned line keeps the margin shared mode leaves the other programs' GTT
    if (facts.ttm_pinned_limit_bytes > 0) facts.ttm_margin_bytes = saguaro::mem::ttm_margin_bytes(facts.ttm_pinned_limit_bytes);
#endif
#endif
}

// p3-memory-modes (step 2; MEM-11, ARCH 5.7 "Host locking per OS"): the lock arena's ops - the
// guarantee's host share + the expert RAM tier, locked and DMA-registered at load.  Linux CUDA:
// the platform's 2 MiB-aligned arena, mlock'd (the VmLck arm counts it) and registered through the
// route (routed_cudaHostRegister records what it registers - the Ledger's recording path, MEM-1;
// the VmPin arm counts it).  ROCm (ARCH 5.6 + CTX-3a): the memory arrives pinned - the route's
// cudaMallocHost IS hipHostMalloc, within the TTM limit (the driver refuses past it); no mlock and
// no registration (hipHostRegister does not pin), and VmPin is the only figure that counts (D-039:
// pin_check's rocm arm).  Metal: no mlock path (ARCH 17.1) - false; the wired-limit check is the
// whole of dedicated there and the load line says the Metal heaps lock at P10.
bool engine_lock_ops(saguaro::platform::LockOps& ops) {
#if defined(SAGUARO_GPU_METAL)
    (void) ops;
    return false;
#elif (defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906) || defined(__HIPCC__))
    ops.alloc = [](size_t bytes) -> void* {
        void* p = nullptr;
        return strata::mem_route::routed_cudaMallocHost(&p, bytes) == cudaSuccess ? p : nullptr;
    };
    ops.free = [](void* p, size_t) { (void) strata::mem_route::routed_cudaFreeHost(p); };
    ops.lock = [](void*, size_t) { return true; };   // the memory arrives pinned (hipHostMalloc)
    ops.unlock = [](void*, size_t) { return true; };
    ops.reg = [](void*, size_t) { return true; };    // hipHostRegister does not pin - there is nothing to register
    ops.unreg = [](void*) { return true; };
    return true;
#else
    if (!saguaro::platform::platform_lock_ops(ops)) return false;
    ops.reg = [](void* p, size_t bytes) {
        return strata::mem_route::routed_cudaHostRegister(
                   p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess;
    };
    ops.unreg = [](void* p) { return strata::mem_route::routed_cudaHostUnregister(p) == cudaSuccess; };
    return true;
#endif
}

#if defined(SAGUARO_GPU_METAL)
/// The Metal facts (CTX-3a's three figures, read at load): the pool (hw.memsize - the RAM IS the pool,
/// counted once), the OS allowance (the engine's own macOS keep-free, mac_facts.hpp's arena_keep - the one
/// place that formula lives, so the plan cannot drift from what the engine keeps beside macOS), the
/// recommended working set (the Metal runtime's mem_get_info total IS recommendedMaxWorkingSetSize) and
/// the raised iogpu.wired_limit_mb (0 = not raised, the term does not bind).  planner-metal-lines (D-046):
/// and the arena footprint cap - mac_facts.hpp's footprint_cap, the SAME function window.cpp's kv_room caps
/// the K/V by (called, not duplicated; its inputs read the way the window reads them: the file-cache floor
/// from vm.vm_page_filecache_min, SAGUARO_METAL_LEAVE_SHARE when set) - so the plan's one pool cannot promise
/// past what the engine itself holds under.
bool probe_metal_facts(saguaro::mem::MachineFacts& facts) {
    saguaro::mem::MacHostMemory hm;
    if (!saguaro::mem::mac_host_memory(hm)) return false;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    saguaro::mem::ArenaMem am;
    am.phys = (double) hm.total;
    am.working_set = (double) total_b;
    const char* keep = std::getenv("SAGUARO_METAL_KEEP_FREE_GB");
    am.keep_gb = keep != nullptr && keep[0] != '\0' ? std::atof(keep) : -1.0;
    if (const char* e = std::getenv("SAGUARO_METAL_LEAVE_SHARE")) am.leave_share = std::atof(e);
    am.filecache_min = (double) saguaro::mem::mac_filecache_min_bytes();   // the file cache macOS keeps before it compresses (window.cpp's reader)
    saguaro::mem::MetalFacts m;
    m.pool_bytes = hm.total;
    m.os_allowance_bytes = (uint64_t) saguaro::mem::arena_keep(am);
    m.recommended_max_working_set_bytes = total_b;
    m.wired_limit_bytes = saguaro::mem::mac_wired_limit_bytes();
    m.footprint_cap_bytes = (uint64_t) saguaro::mem::footprint_cap(am);
    facts.metal = m;
    return true;
}
#endif

// gate-plan-precheck (Ken 12-19): the RECORDED facts - --dump-facts fills this from the real probe (the
// same probes --plan runs: probe_card_facts / probe_host_facts / probe_metal_facts, so the recorded
// figures are the probed ones exactly) and --facts reads the JSON back in another engine's place.  The
// driver's own figures beside the plan's (each card's usable bytes and arch, the host's MemAvailable)
// ride along for the record: the manager reads the file when a verdict surprises.
bool probe_recorded_facts(strata::core::RecordedFacts& rf, std::string& err) {
    saguaro::mem::MachineFacts facts;
#if defined(SAGUARO_GPU_METAL)
    if (!probe_metal_facts(facts)) {
        err = "the Metal device facts cannot be read";
        return false;
    }
#else
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        (void) cudaGetLastError();
        err = "no GPU is visible - the facts need the cards";
        return false;
    }
    std::vector<int> plan_devs;
    for (int d = 0; d < n_dev; ++d) plan_devs.push_back(d);
    facts.devices = probe_card_facts(plan_devs);
    if (facts.devices.empty()) {
        err = "no GPU's VRAM can be read - the facts need the cards' totals";
        return false;
    }
#endif
    probe_host_facts(facts);
    rf = strata::core::RecordedFacts{};
    for (const saguaro::mem::DeviceFact& df : facts.devices) {
        strata::core::RecordedCard c;
        c.vram_bytes = df.vram_bytes;
        c.numa_node = df.node;
        rf.cards.push_back(c);
    }
    rf.ram_bytes = facts.ram_bytes;
    rf.cgroup_limit_bytes = facts.cgroup_limit_bytes;
    rf.node_bytes = facts.node_bytes;
    rf.ttm_pinned_limit_bytes = facts.ttm_pinned_limit_bytes;
    rf.ttm_margin_bytes = facts.ttm_margin_bytes;
    if (facts.metal) {
        rf.unified = true;
        rf.metal = *facts.metal;
    }
#if !defined(SAGUARO_GPU_METAL)
    // The driver's own figures for the record, best-effort: a card the driver cannot describe records
    // without them (the planner reads vram_bytes and the node only, and those came from the probe above).
    for (size_t i = 0; i < rf.cards.size(); ++i) {
        strata::core::RecordedCard& c = rf.cards[i];
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice((int) i) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            c.usable_bytes = free_b;
        (void) cudaGetLastError();
        try {
            const strata::core::DeviceInfo di = strata::core::device_info((int) i);
            c.arch = di.arch.empty() ? "sm_" + std::to_string(di.cc_major) + std::to_string(di.cc_minor)
                                     : di.arch;
        } catch (const std::exception&) {
            // a card this binary cannot run: the record keeps the planner's figures only
        }
    }
#endif
#if defined(__linux__)
    {   // MemAvailable for the record (the planner reads MemTotal; this is what the box can give NOW)
        const std::string meminfo = read_small_file("/proc/meminfo");
        const size_t at = meminfo.find("MemAvailable:");
        uint64_t kb = 0;
        if (at != std::string::npos && strata::core::first_uint(meminfo.substr(at + 14), kb) &&
            kb <= (uint64_t(1) << 36))
            rf.mem_available_bytes = kb * 1024;
    }
#endif
    return true;
}

/// The planner's config from the engine's options and the settings block (p3-engine-settings): the context,
/// the rows, G (full_context_conversations - the sentinel the settings reader resolved against the config's
/// "parallel") and the user's caps (MEM-10: per-card vram_cap_mib, ram_cap_mib; a negative reads as none,
/// the schema's floor is 0).  No force setting rides along: force_config is withdrawn (Ken 12-17, UPDATE 1,
/// D-041) - over-allocation is reported, never forced.
saguaro::mem::PlanConfig plan_config_of(const Options& o) {
    saguaro::mem::PlanConfig c;
    c.max_context = (uint64_t) std::max<int64_t>(o.max_context, 0);
    c.parallel = (uint64_t) std::max(o.batch, 0);
    c.full_context_conversations = (uint64_t) std::max<int64_t>(o.settings.full_context_conversations, 0);
    for (int64_t mib : o.settings.vram_cap_mib)
        c.vram_cap_mib.push_back(mib > 0 ? (uint64_t) mib : 0);
    c.ram_cap_mib = o.settings.ram_cap_mib > 0 ? (uint64_t) o.settings.ram_cap_mib : 0;
    return c;
}

/// The model's demand for the planner: the must-stay weights and the expert total the caller passes (the
/// manifest's before the weights move, the loaded tensors' after - Q16), the K/V's real figures (the
/// engine's own per-token bytes over the QSA layers, the resident window), the named overheads (the
/// constants until P2 item 4 wires load_overheads.hpp's meter), and the vision loan (--vision-loan-mib,
/// D-031: counted inside the guarantee; 0 = none measured, the term does not bind).
saguaro::mem::ModelDemand plan_demand(const strata::core::ModelGeometry& g, const Options& o,
                                      uint64_t weights_must, uint64_t expert_bytes) {
    saguaro::mem::ModelDemand d;
    d.weights_must_bytes = weights_must;
    d.expert_bytes = expert_bytes;
    d.kv_bytes_per_token =
        strata::core::qsa_kv_bytes_per_cell(g) * (uint64_t) std::max<int64_t>(0, g.n_qsa_layers());
    d.kv_resident_cells = (uint64_t) std::max<int64_t>(o.kv_resident, 0);
    d.overhead_device_bytes =
        strata::core::named_overhead_device_bytes((uint64_t) std::max<int64_t>(o.vram_reserve_mib, 0));
    d.vision_loan_bytes = (uint64_t) std::max<int64_t>(o.vision_loan_mib, 0) * saguaro::mem::kMiB;
    return d;
}

void usage() {
    std::fprintf(stderr,
                 "strata generate --pack DIR --tokens \"1,2,3\" [options]\n"
                 "\n"
                 "  --pack DIR           the pack directory (default pack/full)\n"
                 "  --tokens LIST        the prompt as comma-separated token IDS (required)\n"
                 "  --tokens-file PATH   pretokenized prompt, commas or whitespace (alternative to --tokens)\n"
                 "  --gpu LIST           run on these GPUs, comma-separated nvidia-smi/PCI indices (default: every\n"
                 "                       visible one); sets CUDA_VISIBLE_DEVICES/CUDA_DEVICE_ORDER inside the engine,\n"
                 "                       so a caller never has to export environment variables\n"
                 "  --ple-gguf PATH      required PLE table (original second GGUF shard); with --native, the model's\n"
                 "                       shard that holds per_layer_token_embd.weight when not given\n"
                 "  --no-ple             explicit diagnostic ablation of the PLE layer\n"
                 "  --ple-io direct|mmap|ram|auto  n-gram table reads (plan v0.3 P2). auto (default):\n"
                 "                       the engine chooses at start - 'ram' when the table fits the RAM the\n"
                 "                       install may use, else 'direct' with a row cache sized from the spare\n"
                 "                       RAM (one line says the choice and why); direct: unbuffered SSD reads,\n"
                 "                       the table never enters RAM or the file cache; mmap: A/B arm; ram: the\n"
                 "                       whole table locked in RAM at start (VirtualLock on Windows, mlock\n"
                 "                       elsewhere), so no SSD read sits on the prompt or token path\n"
                 "  --ple-row-cache N    bounded cache of fetched rows, 90 B each (default 1048576; 0 = off;\n"
                 "                       a given value is never resized by --ple-io auto)\n"
                 "  --ple-inflight N     outstanding SSD reads (default 256)\n"
                 "  --ple-delay-us U     fault injection: each row read completes no earlier than U us\n"
                 "  --ple-sync-submit    A/B arm: submit table reads on the token thread (default: an I/O thread)\n"
                 "  --kv fp16|int8       KV storage (plan v0.3 P7): int8 codes + fp16 scale per 64 values, half the\n"
                 "                       VRAM; default fp16 until gate G-C accepts int8\n"
                 "  --kv q4_0            4-bit K/V after a Hadamard rotation (PR #21): half of int8's memory,\n"
                 "                       slightly lower precision (see bench/results/2026-09-27-kv-q4)\n"
                 "  --kv k8v4            hybrid: INT8 K (exact attention scores) + rotated Q4_0 V, 816 B/cell\n"
                 "                       (vs int8's 1,056); streams with --kv-resident too\n"
                 "  --kv-resident N      KV streaming: keep N cells of each QSA layer in VRAM (min 20480) and the\n"
                 "                       whole K/V in pinned RAM; the freed VRAM goes to expert slots. 0 (default):\n"
                 "                       all of it in VRAM. A context of N cells or fewer is not streamed\n"
                 "  --kv-grow            the K/V takes VRAM only for the cells the requests reach and the expert\n"
                 "                       cache holds the rest, giving slots back as the context grows (one GPU, with\n"
                 "                       --expert-profile; SAGUARO_KV_GROW=1/0 also). Default: the whole --max-context\n"
                 "                       allocated at start\n"
                 "  --stream-token       enqueue token work on the session stream (experimental)\n"
                 "  --check-logits       copy and check all logits in the stream-token path\n"
                 "  --gr-fp32-activations  experimental CUDA-oracle GR activation precision\n"
                 "  --gr-native-mmvf      experimental pinned GR norm/projections; implies FP32 activations\n"
                 "  --native-bf16         experimental CUDA-oracle SSM/router/indexer BF16 projections\n"
                 "  --native-bf16-extra   experimental CUDA-oracle PLE/shared gate BF16 projections\n"
                 "  --native-ple-key      experimental native PLE key; requires --native-dense-gguf\n"
                 "  --native-moe-combine  experimental pinned CUDA routed/shared combination\n"
                 "  --native-gdn          experimental pinned CUDA GDN norms/gates/recurrence\n"
                 "  --native-flash-attn-short  diagnostic pinned vector attention; --max-context <=256\n"
                 "  --native-qsa-indexer  experimental pinned indexer key cache and pooling\n"
                 "  --native-qsa          experimental pinned QSA normalization and output gate\n"
                 "  --native-rope         experimental pinned text-only CUDA rotary arithmetic\n"
                 "  --native-ple-postops  experimental pinned PLE postprojection arithmetic\n"
                 "  --native-router       experimental pinned CUDA 512-expert top-10 routing\n"
                 "  --cpu-oracle-q8-0     experimental pinned CPU expert quantization and dot reduction\n"
                 "  --native SHARD1      every full-context native path at once (plan v0.3 P1): stream-token,\n"
                 "                       GR MMVF, BF16, head, dense + PLE key, MoE combine, GDN, router, QSA,\n"
                 "                       indexer, RoPE, PLE postops, and the CPU q8_0 contract unless the\n"
                 "                       expert cache is on. Individual --native-* flags stay for A/B.\n"
                 "  --native-head-gguf PATH  native Q5_K head from model shard 1; requires --stream-token\n"
                 "  --embd-gguf PATH     the token embedding from this GGUF instead of --native's (tools/embd_bf16_pack.py:\n"
                 "                       BF16 as the checkpoint ships it; mapped host memory, no VRAM)\n"
                 "  --native-dense-gguf PATH native GDN/QSA/shared projections; repeat for each source model shard\n"
                 "  --expert-cache-cpu-order  experimental GPU expert reduction matching CPU order\n"
                 "  --max-new N          tokens to generate (default 16)\n"
                 "  --max-context N      KV/state capacity (default 4096)\n"
                 "  --rope-scaling T     extend the context past the trained one: none, linear\n"
                 "                       (position interpolation) or yarn - llama.cpp's types and names.\n"
                 "                       Default: the model file's rope keys, else none. Fixed at startup:\n"
                 "                       K in the cache is post-RoPE, so one run one scaling\n"
                 "  --rope-scale F       the extension factor for linear/yarn (default: the model file's\n"
                 "                       factor, else 1 = off)\n"
                 "  --rope-freq-base N   the raw ggml knobs: the frequency base (0 = the model's 1e7) and\n"
                 "  --rope-freq-scale F  the angle shrink (0 = 1/--rope-scale)\n"
                 "  --yarn-orig-ctx N    the trained context the correction targets (0 = 262144)\n"
                 "  --yarn-ext-factor F --yarn-attn-factor F --yarn-beta-fast F --yarn-beta-slow F\n"
                 "                       YaRN's knobs; defaults: -1 (auto: 1 for yarn), 1, 32, 1\n"
                 "  --greedy             argmax (the default)\n"
                 "  --seed S             enable sampling with this Philox seed\n"
                 "  --top-k N --top-p F --temperature F\n"
                 "  --dump-logits PATH   write one line of raw logits per position\n"
                 "  --logits-stride N    store every Nth row plus final input (default 1); N>1 requires --max-new 1\n"
                 "  --dump-residual PATH write the final R (hc x n_embd, f32) for head bisection\n"
                 "  --dump-layers PATH   write R after EVERY layer, per position: the C1 bisection ladder\n"
                 "  --dump-halves PATH   write both halves' block_out and inject per layer: the half bisection\n"
                 "  --dump-routing PATH  write the routed expert ids and weights per layer per position (P0.S8)\n"
                 "  --no-capture         run the layers directly instead of replaying graphs\n"
                 "  --shared-late        A/B: shared expert after the CPU pool (default: overlapped with it)\n"
                 "  --keep-canonical     A/B: also load canonical copies of natively served tensors (more VRAM)\n"
                 "  --vision             --serve takes images too (GENI requests; embeddings from strata-vision)\n"
                 "  --prompt-cache N     --serve: keep N conversation checkpoints between requests (default 6, ~118 MB\n"
                 "                       of RAM each; 0 = read every prompt from the start).  SAGUARO_CKPT_SPREAD (on\n"
                 "                       by default, 32768 tokens) keeps them SPREAD instead - the newest two message\n"
                 "                       starts and one every N tokens back to the start - so a prompt that diverges\n"
                 "                       anywhere re-reads ~N tokens; 0 restores the newest-N rule\n"
                 "  --conversation-cache-mib N  --serve: RAM budget for parked conversations (default: sized from the free RAM, up to 8192; 0 = off)\n"
                 "                       auto (also SAGUARO_PARK_MIB=auto, which wins): they share the live K/V's pool of\n"
                 "                       --max-context x batch slots positions - what the live conversations do not hold -\n"
                 "                       and leave when the host's available RAM falls under SAGUARO_PARK_FREE_MIB (16384, at most RAM/8)\n"
                 "                       or memory stalls pass SAGUARO_PARK_PSI (10.0), entries on disk first; one not yet\n"
                 "                       on disk is written at once and freed after.  SAGUARO_PARK_IDLE_S=N also releases\n"
                 "                       entries idle for N seconds (default 0: never).  --conversation-cache-slots auto: 64\n"
                 "  --session-dir DIR    --serve: keep the parked conversations on disk too (without\n"
                 "                       --conversation-cache-mib, or when parking refuses one for RAM, the outgoing\n"
                 "                       conversation is written straight from the GPU instead - low-RAM machines),\n"
                 "                       one session file each, written in the background --session-dir-delay S after\n"
                 "                       parking (default 2; a conversation taken back sooner is not written); the\n"
                 "                       file grows with its conversation: a later save appends what changed\n"
                 "                       (SAGUARO_SESSION_APPEND=0: the background parks write whole v1/v2 files again,\n"
                 "                       delay 30 - turn saves keep appending to their files unless\n"
                 "                       SAGUARO_TURN_SAVE=0); the active one is parked and written at QUIT.  After a\n"
                 "                       start the files are read\n"
                 "                       back when a request continues one (only the headers and token ids are read\n"
                 "                       at the start); --session-dir-preload MIB also reads files in the background\n"
                 "                       after the start, newest first, up to MIB (default 0 = lazy only).\n"
                 "                       The least recently used files (written or resumed) go first - before a write\n"
                 "                       that would cross it - when the folder (its size on disk, every file in it) is\n"
                 "                       over its cap: --session-dir-gib G (64; auto: no set size; 0: off - no saves\n"
                 "                       to disk, the conversations live in RAM only), held under the folder + the\n"
                 "                       disk's free space less 16 GB kept free (--session-dir-no-reserve: none, for\n"
                 "                       a disk given over to saves), re-read at each write; or over\n"
                 "                       --session-dir-files N (64).  A conversation being read or written, or one a\n"
                 "                       place still holds, never goes: a write that does not fit without it is skipped.\n"
                 "                       A file unused\n"
                  "                       for --session-dir-days D (7) goes in any case.  The exit-time save gets\n"
                  "                       --session-dir-exit-s S (auto: what is left to write over this folder's\n"
                  "                       measured write rate, 10-600 s): past it the rest is skipped and the queued\n"
                  "                       writes dropped - what is on disk stays what the last turn left, and the\n"
                  "                       exit is never blocked by the save.\n"
                 "  --conversation-cache-slots N  --serve: at most N parked conversations (default 4)\n"
                 "  --conversation-cache-min-free-mib N  --serve: RAM floor (under MemAvailable, the cgroup limits and\n"
                 "                       --memory-limit-mib) when parking, saving or restoring a session (default 2560)\n"
                 "  --conversation-cache-read-min-free-mib N  --serve: the same floor for a request's own read of a\n"
                 "                       session file (.session, .sessionlog: K/V mapped, straight to the GPU; default 512)\n"
                 "  --memory-limit-mib N  --serve: the total RAM (MiB) this engine's container or cgroup may use, when\n"
                 "                       the container cannot see its real limit (also SAGUARO_MEMORY_LIMIT_MIB; the flag\n"
                 "                       wins; 0 = none). Parking and session save/restore keep their floor under it\n"
                 "  --settings-file PATH  the model config's path: the engine reads only its \"settings\" block\n"
                 "                       (saguaro_qfn/core/settings_file.hpp). The server validates the block and passes the\n"
                 "                       path, never the values (CTX-7); an unknown or invalid key stops the engine\n"
                 "  --plan              print the memory plan and exit (p3-plan-at-load; CTX-8, D-033): the machine's\n"
                 "                       real facts against the config's demand - no weights, no GPU kernels (the device\n"
                 "                       facts are driver queries). Needs --settings-file (the config's args name the\n"
                 "                       model and the context, its settings block the planner's knobs); --json prints\n"
                 "                       the machine-readable form p3-update-check and p3-setup-validity read.\n"
                 "                       Exit 0 valid, 1 invalid, 2 usage or read error - the printed verdict, never a\n"
                 "                       refusal. At load the same plan warns and flags an over-allocated context and\n"
                 "                       stops only the model that physically cannot run (Ken 12-16)\n"
                 "  --facts PATH        --plan's RECORDED device + host facts: the JSON --dump-facts writes from the\n"
                 "                       real probe - a candidate's planner answers another host's plan from that host's\n"
                 "                       recorded facts (no probe, no driver, no GPU; gate-plan-precheck, Ken 12-19).\n"
                 "                       Needs --plan (a load probes its own machine, always)\n"
                 "  --dump-facts        probe this machine's facts and print the JSON --facts reads, then exit: the\n"
                 "                       host's own engine records its facts for tools/gate_plan_precheck.py. Exit 0,\n"
                 "                       or 2 when no facts can be read (no cards, no driver)\n"
                 "  --vision-loan-mib N  the vision tower's planned peak loan (MEM-13, D-031): the stored measurement\n"
                 "                       at the tower's maximum input, which the plan counts inside the guarantee\n"
                 "                       (the server rides it from configs/vision-memory.json; 0 = none measured)\n"
                 "  --conversation-cache-min-tokens N  --serve: park only conversations of at least N tokens, so\n"
                 "                       short side requests do not take the slots a long one needs (default 0 = park any)\n"
                 "  --conversation-cache-park-gain N  --serve: park only after the conversation advanced N tokens past\n"
                 "                       the copy it would supersede, so a turn that grew by a few hundred tokens does not\n"
                 "                       write a whole snapshot that the next turn drops (default 0 = park every turn)\n"
                 "  --session-min-free-mib N  --serve: disk space a SAVE must leave free (default 4096; 0 = no check)\n"
                 "  --session-save-reclaim  --serve: reclaim unpinned host caches if SAVE needs RAM (opt-in)\n"
                 "  --vram-elastic       --serve (#533, opt-in, NVIDIA): the expert cache in segments (--vram-segment-mib,\n"
                 "                       default 512), so the command `VRAM <reserve_mib>` (the server's POST /v1/vram) can\n"
                 "                       give VRAM back to other programs between requests and take it back later\n"
                 "  --batch N / --slots N  --serve: up to N requests decode together in batch slots (1..8\n"
                 "                       normally; --batch-mtp waves more through eight-row windows; 1 = the one slot\n"
                 "                       every request answers in turn, the path a single-place install runs),\n"
                 "                       each slot with its own session (VRAM like the main one); docs/BATCHING.md\n"
                 "  --batch-mtp          --batch (opt-in, needs --mtp and --spec): each slot also verifies one MTP proposal per\n"
                 "                       window (SAGUARO_BATCH_MTP=1 does the same); works on one GPU and on a layer split (the\n"
                 "                       slot drafters sit on the last stage's GPU; not with --batch-groups); needs VRAM per slot\n"
                  "  --batch-groups G     --batch with a layer split: the slots in G groups pipelined through the GPUs\n"
                 "  --repeatable         opt-in TESTING mode (SAGUARO_REPEATABLE=1, the config's \"repeatable\": true):\n"
                 "                       pins the knobs a greedy answer would otherwise depend on (static residency, no\n"
                 "                       adaptive tier, no PCIe reads, a fixed prompt chunk/pipe, the one batch slot) so the\n"
                 "                       same prompt gives the same tokens on every start; refuses --adapt-every,\n"
                 "                       --adapt-async, --expert-profile-save, --pcie-frac, --prefill auto,\n"
                 "                       --prefill-pipe auto and --batch 2 or more (naming the one it refuses);\n"
                  "                       docs/TUNING.md's \"Repeatable mode (testing)\"\n"
                 "  --pipeline-windows N --serve with a layer split on two GPUs (on by default for 2+ stages on AMD gfx12;\n"
                 "                       SAGUARO_PIPELINE_AUTO=0 or N=0 turns it off): one conversation's verify windows\n"
                 "                       with the GPUs overlapped - 1 = the prompt's short reads, 2 = decode as well\n"
                 "                       (stage 0 runs the next window while stage 1 verifies this one); docs/MULTI_GPU.md\n"
                 "  --trim-stage-weights an explicit --layer-split: each GPU loads only its own layers' dense weights\n"
                 "  --prompt-cache-every N  --serve: also checkpoint every N fresh prompt tokens (default 16384, 0 = off)\n"
                 "  --prompt-cache-tail  --serve, single GPU: one extra checkpoint near the prompt's end, at an existing\n"
                 "                       chunk boundary (default off; requires --prompt-cache and --prompt-cache-every > 0)\n"
                 "  --prompt-cache-spread  --serve: keep the checkpoints spread back from the conversation's end (dense\n"
                 "                       near it, thinner further back) instead of the most recently used: a client that\n"
                 "                       rewrites its history N tokens back reads about N again, not the whole conversation\n"
                 "  --turn-token ID      --serve: the token that opens a chat turn (default 248045, <|im_start|>)\n"
                 "  --tail-role-token ID --serve: a turn of this role right before the last turn is left out of\n"
                 "                       the conversation checkpoint (a trailing effort turn; default -1 = off)\n"
                 "  --short-read N       --serve: read at most N fresh text tokens through the decode windows instead\n"
                 "                       of the batched prompt path (default 64, 0 = off)\n"
                 "  --prefill-head-alias --serve: unload the native output head while each fresh prompt is read,\n"
                 "                       then release prompt buffers and reload it before decode\n"
                 "  --suffix-draft N     prompt lookup: draft from an earlier repeat of the last N+ tokens of context\n"
                 "                       when it pays (default 3; 0 = MTP only)\n"
                 "  --mtp-max-t M        cap the MTP's windows at M tokens (0 = --spec; longer ones come from suffixes)\n"
                 "  --spec N             the MTP drafter's verify window: how many tokens it proposes per check (setup\n"
                 "                       writes 4; --suffix-draft lets it grow by 2, up to 8, where a repeat is likely)\n"
                 "  --spec-min-p P       how sure the draft layer must be to extend a verify window by another guess\n"
                 "                       (setup writes 0.5; --calibrate measures it on this PC, see docs/DETAILS.md)\n"
                 "  --lookup-chain K     opt-in: after the MTP's drafts, add up to K prompt-lookup drafts that continue\n"
                 "                       them (the window grows to at most 8; default 0 = off)\n"
                 "  --lookup-chain-min M  the shortest context match --lookup-chain extends on (default 3)\n"
                 "  --mtp-hnorm pooled|stream  the draft layer's hidden-input norm: one RMS over all four streams\n"
                 "                       (default) or one per stream (llama.cpp's MTP graph)\n"
                 "  --mtp-q4 all|proj|head  opt-in: the draft layer's projections and/or draft head as 4-bit copies\n"
                 "  --mtp-draft-vocab FILE  opt-in: the draft head's token subset (default <mtp>/draft_vocab.bin)\n"
                 "  --draft mtp|dflash2  the draft source (default mtp); dflash2 needs --draft-model PACK (tools/dflash2_pack.py)\n"
                 "                       and keeps the MTP layer loaded as the fallback (opt-in, Flash-Next, CUDA / HIP)\n"
                 "  --draft dmtp         Qwen4 build: the DMTP block drafter (--draft-model DIR: Piggy12/Qwen4-35B-A3B-dmtp's config.json +\n"
                 "                       model.safetensors) continues the MTP's first draft (opt-in, CUDA / HIP)\n"
                 "  --draft-conf P       with --draft dflash2: end the window where the product of the selector's probabilities falls below P (default 0 = --spec-min-p)\n"
                 "  --draft-cap N        the widest verify window with --draft dflash2 (default by card: 5 on Strix Halo / iGPU, --spec as given elsewhere)\n"
                 "  --control-vector-scaled FILE:SCALE[,...]  a control vector GGUF on the residual stream (llama.cpp's\n"
                 "                       format; --control-vector FILE = scale 1).  --serve: requests switch it (cvec=0|1)\n"
                 "  --control-vector-layer-range A B  the layers it follows (inclusive; default 1 .. the last)\n"
                 "  --cvec-mode add|project  h += s v (default) or h -= s (h.v) v with v unit\n"
                 "  --cvec-dir per-layer|single:L  each layer's own direction (default) or layer L's everywhere (project)\n"
                 "  --loop-adapter FILE  Looped Qwen3.8-Flash-Next recurrent adapter (.safetensors + optional sibling .json)\n"
                 "  --loop-passes N      recurrent core passes T when --loop-adapter is set (default 2; supports 2..8)\n"
                 "  --loop-cd-omega F    optional ratio-preserving LoopCD-Hidden weight after final pass (default 0.0)\n"
                 "  --loop-cd-thinking   opt-in: gate LoopCD-Hidden to active <think>...</think> spans only\n"
                 "  --loop-cd-think-ids START END  <think> and </think> token IDs (default 248068 248069; implies --loop-cd-thinking)\n"
                 "  --no-token-graph     A/B: two graphs per layer (the host launches each) instead of one per token\n"
                 "  --no-fused-gr        A/B: the six-kernel hyper-connection read and a separate write (native)\n"
                 "  --prefill CHUNK      batched prompt processing in chunks of CHUNK tokens (needs --native); auto =\n"
                 "                       the largest chunk up to 8192 whose buffers the expert cache can lend;\n"
                 "                       auto:16384 / auto:32768 (or SAGUARO_PREFILL_AUTO_MAX) allow bigger ones.\n"
                 "                       A long prompt reads in EQUAL chunks, never above this one and with no short\n"
                 "                       tail (SAGUARO_QFN_EVEN_CHUNKS=0 keeps fixed chunks and the tail)\n"
                 "  --prefill-pipe R     opt-in, a layer split: prompt chunks sized so the stages read at once - R is\n"
                 "                       this PC's b/a in tokens (setup's --calibrate measures it); 1 only evens out\n"
                 "                       the buffers' chunk count (SAGUARO_QFN_EVEN_CHUNKS' rule); 0 off (default; or\n"
                 "                       SAGUARO_PREFILL_PIPE).  auto[:SEED]: b/a measured from the prompts this run\n"
                 "                       reads (each stage's chunk times), saved beside --expert-profile; SEED (or\n"
                 "                       the saved value) until it is (setup's default on a split)\n"
                 "  --no-pool            skip the CPU expert pool (the GPU-only floor)\n"
                 "  --sync-every-layer   debug: synchronise after every layer\n"
                 "  --ple-gguf PATH      the n-gram/PLE shard.  WITHOUT IT LAYER 1's PLE IS SILENTLY SKIPPED,\n"
                 "                       which changes every number downstream - pass it for any real run\n"
                 "  --dump-mixed PATH    write the post-attention residual (n_embd, f32)\n"
                 "  --stage-timing       per-stage KERNEL-COUNT shares.  NOT a time profile: an uncaptured\n"
                 "                       event interval includes host gaps, so run with --gpu-only-full first\n"
                 "  --graph-only         MEASURE: replay the 48 `pre` graphs only.  OMITS the 48 `post` graphs\n"
                 "                       and the LM head, so it is NOT the GPU floor (R0.3, Memory/ERRORS.md A4)\n"
                 "  --gpu-only-full      MEASURE: replay pre+post for all 48 layers plus the LM head, no pool.\n"
                 "                       THE TRUE PER-TOKEN GPU FLOOR.  Quote this one, not --graph-only.\n"
                 "  --stats              print the per-stage breakdown\n"
                 "  --spec-follow PATH   benchmarks: emit this continuation (token ids) instead of the argmax and\n"
                 "                       accept the drafts that match it, so speculation settings compare on the\n"
                 "                       same text (with --spec; not --serve)\n"
                 "  --window-hashes PATH per verify window, a line with its index, position, size, a 64-bit hash of\n"
                 "                       its final residual rows and its argmaxes: two builds that do the same\n"
                 "                       arithmetic write the same file (use with --spec-follow, --adapt-every 0)\n"
                 "  --gpu-stages         R0.9: capture the layer as three graphs (mixer / ffn+router / post)\n"
                 "                       and time them from OUTSIDE the capture.  The per-stage table on the\n"
                 "                       real graph that --stage-timing cannot give.  Prints and exits.\n"
                 "  --expert-profile P   R4.2e: pre-load the VRAM tier from a `profile.bin` (see\n"
                 "                       tools/make_profile.py) instead of admitting on first use.\n"
                 "  --expert-profile-save P  --serve, #477: save what the adaptive tier learned (the experts in\n"
                 "                       VRAM, then the routing counted since the start) as a profile at P, on\n"
                 "                       QUIT and every --expert-profile-save-every MIN minutes (default 10;\n"
                 "                       0 = on QUIT only) between requests; start from it with --expert-profile P\n"
                 "  --no-hit-poke        R4.2d's A/B arm.  The hit path pokes the driver once right after its\n"
                 "                       launch so the GPU starts while the CPU pool runs; without it the work\n"
                 "                       waits for the next driver entry and does not overlap at all.\n"
                 "  --no-ple-prefetch     A/B arm: read the PLE table's sixteen rows one at a time, instead of\n"
                 "                       issuing them in one PrefetchVirtualMemory call.\n"
                 "  --expert-cache N     R4: keep N expert blobs resident in VRAM and compute their rows on the\n"
                 "                       GPU via `moe_hit_grouped_s2`.  DEFAULT 0.  Measured at 4096 slots\n"
                 "                       with --expert-cache-per-layer: 54.4%% hits, CPU pool drain 19.1 -> 10.3\n"
                 "                       ms/token, -2.7 ms/token end to end.\n"
                 "  --expert-cache-device1 N|auto  fill CUDA1 with N experts or as many as fit\n"
                 "  --expert-cache-device2 N|auto  fill CUDA2 with more experts\n"
                 "  --expert-cache-device3 N|auto  fill CUDA3 with more experts\n"
                 "  --remote-expert-opt   enable remote-expert decode optimizations (serve mode)\n"
                 "  --expert-cache-remote-placement stripe|layer  distribute expert ranks or whole\n"
                 "                       layers across CUDA1..3 (default: stripe)\n"
                 "  --peer-device N      a second GPU as an adaptive expert-cache tier (rows over P2P; it also\n"
                 "                       computes its experts' prompt rows).  Not with --layer-split or\n"
                 "                       --expert-cache-device1..3.  Default output unchanged without it.\n"
                 "  --peer-reserve-mib N  VRAM the peer tier leaves free on its card (default 600)\n"
                 "  --peer-slots N       expert slots on the peer (default: what fits)\n"
                 "  --peer-adapt-swaps N  peer cache swaps per adaptation step (default: --adapt-swaps)\n"
                 "  --peer-prefill-rows N  prompt rows per layer the peer computes (default half of chunk x top-k;\n"
                 "                       0 = the prompt path stays on the primary)\n"
                 "  --expert-cache-per-layer  R4.2g: give each layer its OWN slots instead of letting the first\n"
                 "                       position take all of them.  The default policy fills in arrival order\n"
                 "                       from one shared counter, so 256 slots went to ~26 layers of position 0\n"
                 "                       and measured **2.97%%**.  Per-layer, the same routing gives 21.4%% at 8\n"
                 "                       slots/layer and 70.4%% at 64.  On a native pack, N is still the budget of N\n"
                 "                       largest blobs; each layer's slots are that layer's own blob.\n"
                 "  --no-host-worker     R2.2: the A/B arm.  By default the HOST THREAD joins the drain, so the\n"
                 "                       pool is six threads on six cores instead of five plus an idle core;\n"
                 "                       this flag restores the five-worker form for comparison on `pool phases`.\n"
                 "  --pool-workers N     R2.2: CPU expert pool worker count.  Default 0 = every physical core\n"
                 "                       except the one the host loop spins on (with --pool-affinity auto or\n"
                 "                       p-cores on a hybrid CPU: P-cores minus 1).  A sweep is how the pool's\n"
                 "                       deviation from `cpu_s2` is attributed.\n"
                 "  --pool-tasks N       Batched CPU expert tasks per GU/Down phase (0..4096). Default 0 =\n"
                 "                       3 per participating thread; positive counts are capped by row count.\n"
                 "  --host-core WHERE    The host thread's core: first (the default: the first physical core, as always) or\n"
                 "                       last (the last physical core, the workers on the others).  Windows sends a GPU's\n"
                 "                       interrupts to one logical processor, usually the first, and every copy that lands\n"
                 "                       raises one: a spinning host there waits for them.  Moves threads only, never a\n"
                 "                       result.  Not on hybrid CPUs.  sibling: the first core's other hardware thread\n"
                 "                       (SMT), so the interrupts keep the first logical processor and the workers keep\n"
                 "                       every core; hybrid CPUs too, first without SMT (SAGUARO_HOST_CORE sets it too).\n"
                 "  --pool-cores LIST    Experimental, off by default: pin the CPU workers to exactly these logical\n"
                 "                       processors (0,2,4,6 or 2-14:2; the numbers Task Manager and lscpu show).  The\n"
                 "                       default is one worker per physical core, which the start-up line names.  Two\n"
                 "                       entries on one core, or the host's own, are kept with a warning; processors the\n"
                 "                       process may not use are left out.  The worker count is the list's length unless\n"
                 "                       --pool-workers says otherwise.  Moves threads only, never a result.\n"
                 "                       SAGUARO_POOL_CORES sets it too.\n"
                 "  --aux-cpus SET       Where the threads that are neither pool workers nor the host thread run (the\n"
                 "                       adaptive tier's job thread, the prefill helpers, the CUDA driver's threads, ...):\n"
                 "                       off (the default: wherever they were created), auto (the SMT siblings of the host's\n"
                 "                       core, then physical cores with no worker; never a CPU that shares a core with a\n"
                 "                       worker; nothing is done when none is spare) or a CPU list such as 24,26 (Linux; the\n"
                 "                       host's and the workers' CPUs are dropped from it).  Moves threads only, never a\n"
                 "                       result.  SAGUARO_AUX_CPUS sets it too; a request's strata_tune aux_cpus=0|1 beats it.\n"
                 "  --pool-affinity MODE Worker CPU affinity: all (default: one worker per physical core, as\n"
                 "                       always), auto (hybrid CPUs: P-cores first, then their SMT siblings,\n"
                 "                       then E-cores) or p-cores (P-cores and their siblings only).  measure (opt-in,\n"
                 "                       hybrid CPUs, native packs): all and p-cores are timed on the pack's own experts\n"
                 "                       at start (about a second) and the faster one is taken\n"
                 "  --coupled-draft      enable coupled draft sampling for MTP drafter under sampling (SAGUARO_SPEC_COUPLED)\n"
                 "  --no-coupled-draft   disable coupled draft sampling (propose argmax drafts)\n"
                 "  --mmap-experts       R2.1: opt OUT of the resident expert arena, back to MapViewOfFile.\n"
                 "                       The A/B arm: the mmap's rate depends on the OS page cache holding\n"
                 "                       34 GB, and measured 71.97 vs 34.78 ms/token cold vs warm.\n"
                 "  --ssd-expert-cache-mib N   cap mapped file pages kept for SSD (non-resident) experts at N MiB (0 = off)\n"
                 "  --ssd-expert-cache-headroom-mib N  drop cached SSD experts to keep N MiB free besides the cache (0 = off)\n"
                 "  --drop-expert-pages      give an SSD expert's file pages back to the file once the engine stops using\n"
                 "                       them, so the OS file cache cannot crowd the rest of the system;\n"
                 "                       the next use re-reads them from the SSD.\n"
                 "  --shared-expert-arena FILE  Linux: back the resident arena with one MAP_SHARED file.\n"
                 "                       Put this file on /dev/shm, not ordinary SSD storage.\n"
                 "                       A small header binds an existing backing file to the same pack.\n"
                 "  --resident-cpu-experts  with mmap and a static profile, keep the experts the GPU cache does not\n"
                 "                       hold resident in ordinary RAM (and the prompt path's lend region as far as\n"
                 "                       RAM allows); adaptive swaps exchange them, so none is read from the file again.\n"
                 "  --resident-experts   the low-RAM PC's resident mode (setup): --mmap-experts --resident-cpu-experts\n"
                 "                       with the copy page-locked when possible, 4 GiB headroom, plain mmap if it\n"
                 "                       does not fit.  Same answers as --mmap-experts for the same placement.\n"
                 "  --adapt-min-gain F   the adaptive tier swaps an expert in only when its decayed routing count beats\n"
                 "                       the one it replaces by more than F (default 1.5; higher = fewer, surer swaps)\n"
                 "  --adapt-async 1      --serve with the resident RAM mode or the arena (one GPU; opt-in): the adaptive\n"
                 "                       tier's swaps advance between verify windows instead of a window waiting for a\n"
                 "                       whole round (the arena: copy-in only).  Not bit-exact run to run.  0 (default)\n"
                 "                       = the blocking tier.\n");
}
}  // namespace strata::program::load
