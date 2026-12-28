// app/model_host/host_ram.hpp - the host's own book of RAM for the family (runtime/mem's HostBook): its ledger, and the
// RAM the machine has free now under the cgroup limits.
#pragma once

#include "saguaro/mem/host_book.hpp"
#include "saguaro/mem/planner.hpp"
#include "saguaro/platform/host_ram.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace saguaro::app {

class HostRam {
public:
    explicit HostRam(const mem::PlanResult& plan, maya::platform::RamProbePaths paths = {}) : paths_(std::move(paths)) {
        promised_ = plan.kv_pinned;   // (grant_expert_ram's figure: room to park every conversation)
        for (const mem::DeviceLine& d : plan.devices) promised_ += d.guarantee;
        book.ledger = &ledger_;
        book.free = [this] { return free_now(); };
        book.promised = [this] { const uint64_t h = chats_; return promised_ > h ? promised_ - h : 0; };
    }
    HostRam(const HostRam&) = delete;
    HostRam& operator=(const HostRam&) = delete;

    /// MemAvailable within the cgroup limits, less the planner's reserve (D-019).  Unknown (not Linux): no limit, the
    /// plan's grant alone holds.  `arc`: with what ZFS's cache gives back under pressure (MemAvailable leaves it out, #89).
    uint64_t free_now(bool arc = false) const {
        auto a = maya::platform::meminfo_available_bytes(paths_.meminfo);
        const auto t = maya::platform::meminfo_total_bytes(paths_.meminfo);
        if (!a || !t) return ~uint64_t{0};
        if (arc) *a = std::min(*a + zfs_arc_spare(arcstats), *t);
        const auto c = maya::platform::cgroup_headroom_bytes(paths_, true);
        const uint64_t room = c ? std::min(*a, *c) : *a, reserve = std::max(mem::kReserveFloorBytes, *t / 10);
        return room > reserve ? room - reserve : 0;
    }
    /// The heap's freed pages back to the system, on a thread of its own: at most once a minute, from 256 MiB (QFN's
    /// heap_trim_beside).
    static void trim_heap() {
#if defined(__GLIBC__)
        static std::atomic<bool> busy{false};
        static std::chrono::steady_clock::time_point last{};
        const auto now = std::chrono::steady_clock::now();
        if (busy.load() || now - last < std::chrono::seconds(60) || heap_free() < (256ull << 20)) return;
        last = now;
        busy = true;
        try {
            std::thread([] {
                (void) malloc_trim(0);
                trimmed() = heap_all();
                busy = false;
            }).detach();
        } catch (...) {
            busy = false;
        }
#endif
    }
    /// What the conversations hold in host RAM now (at a quiet point).
    void chats(uint64_t held) { chats_ = held; }
    /// What a family that keeps its own store of experts says it holds (Model::expert_ram_held; -1: it says nothing, or
    /// its store is in the ledger already); asked after the load and at a quiet point.
    void family_holds(int64_t bytes, bool pinned) {
        const uint64_t now = bytes > 0 ? (uint64_t) bytes : 0;
        if (now == family_) return;
        mem::Tag t;
        t.owner = mem::Owner::experts;
        const mem::Where w = pinned ? mem::Where::host_pinned : mem::Where::host_pageable;
        ledger_.note_free(w, mem::kNoDevice, 0, (size_t) family_, t);
        (void) ledger_.note_alloc(w, mem::kNoDevice, 0, (size_t) now, t);
        family_ = now;
    }
    /// QFN's ledger line (batch_stats.hpp): what the process holds in RAM of its own against the holders the host can
    /// name; "other" is what none of them explains.  Empty: not Linux.
    std::string line(uint64_t chats, uint64_t drive_cache, uint64_t let_go = 0) const {
        const uint64_t anon = status_kib("RssAnon:") << 10, swap = status_kib("VmSwap:") << 10, all = anon + swap;
        if (anon == 0) return {};
        const uint64_t heap = heap_free(), named = chats + let_go + experts() + drive_cache + heap;
        const uint64_t room = free_now(true);
        const auto g = [](uint64_t b) { return (double) b / 1073741824.0; };
        char t[480];
        std::snprintf(t, sizeof t, "%.2f GiB anonymous: the conversations %.2f, what they let go beside a step %.2f, the expert RAM tier %.2f, the drive's expert "
                      "cache %.2f, the freed heap %.2f, other %.2f GiB; %.2f GiB free past the reserve; VmSwap %.2f GiB (in the total)",
                      g(all), g(chats), g(let_go), g(experts()), g(drive_cache), g(heap), g(all > named ? all - named : 0),
                      room == ~uint64_t{0} ? -1.0 : g(room), g(swap));
        return t;
    }
    uint64_t experts() const { return mem::host_bytes(ledger_, mem::Owner::experts); }

    static uint64_t zfs_arc_spare(const std::string& file) {
        std::ifstream f(file);
        uint64_t size = 0, least = 0, v = 0;
        std::string w, type;
        for (std::string l; std::getline(f, l);)
            if (std::istringstream in(l); in >> w >> type >> v) (w == "size" ? size : w == "c_min" ? least : v) = v;
        return size > least ? size - least : 0;
    }

    std::string arcstats = "/proc/spl/kstat/zfs/arcstats";   // (a test's own file)
    mem::HostBook book;

private:
    struct NoCards final : mem::Backend {   // the ledger only notes what others allocated
        mem::BackendError alloc_device(int, size_t, void**) override { return mem::BackendError::unsupported; }
        mem::BackendError free_device(void*) override { return mem::BackendError::unsupported; }
        mem::BackendError alloc_host(size_t, bool, void**) override { return mem::BackendError::unsupported; }
        mem::BackendError free_host(void*) override { return mem::BackendError::unsupported; }
        mem::BackendError register_host(void*, size_t) override { return mem::BackendError::unsupported; }
        mem::BackendError unregister_host(void*) override { return mem::BackendError::unsupported; }
        mem::BackendError mem_get_info(int, size_t*, size_t*) override { return mem::BackendError::unsupported; }
        const char* name() const override { return "notes"; }
    };
    static uint64_t heap_all() {
#if defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 33)
        return (uint64_t) mallinfo2().fordblks;
#endif
#endif
        return 0;
    }
    static std::atomic<uint64_t>& trimmed() {   // (glibc goes on counting what a trim gave back as free)
        static std::atomic<uint64_t> n{0};
        return n;
    }
    static uint64_t heap_free() {   // (what glibc has free and keeps)
        const uint64_t all = heap_all();
        uint64_t back = trimmed().load();
        while (back > all && !trimmed().compare_exchange_weak(back, all)) {}
        return all - std::min(back, all);
    }
    static uint64_t status_kib(const char* key) {
        std::ifstream f("/proc/self/status");
        for (std::string w; f >> w;)
            if (uint64_t n = 0; w == key && f >> n) return n;
        return 0;
    }
    NoCards none_;
    mem::Ledger ledger_{none_};
    maya::platform::RamProbePaths paths_;
    uint64_t promised_ = 0;
    uint64_t family_ = 0;   // family_holds()'s; the serve thread's
    std::atomic<uint64_t> chats_{0};
};

}  // namespace saguaro::app
