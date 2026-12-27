// app/model_host/host_ram.hpp - the host's own book of RAM for the family (runtime/mem's HostBook): its ledger, and the
// RAM the machine has free now under the cgroup limits.
#pragma once

#include "saguaro/mem/host_book.hpp"
#include "saguaro/mem/planner.hpp"
#include "saguaro/platform/host_ram.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>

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
    /// plan's grant alone holds.
    uint64_t free_now() const {
        const auto a = maya::platform::meminfo_available_bytes(paths_.meminfo);
        const auto t = maya::platform::meminfo_total_bytes(paths_.meminfo);
        if (!a || !t) return ~uint64_t{0};
        const auto c = maya::platform::cgroup_headroom_bytes(paths_, true);
        const uint64_t room = c ? std::min(*a, *c) : *a, reserve = std::max(mem::kReserveFloorBytes, *t / 10);
        return room > reserve ? room - reserve : 0;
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
    uint64_t experts() const { return mem::host_bytes(ledger_, mem::Owner::experts); }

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
    NoCards none_;
    mem::Ledger ledger_{none_};
    maya::platform::RamProbePaths paths_;
    uint64_t promised_ = 0;
    uint64_t family_ = 0;   // family_holds()'s; the serve thread's
    std::atomic<uint64_t> chats_{0};
};

}  // namespace saguaro::app
