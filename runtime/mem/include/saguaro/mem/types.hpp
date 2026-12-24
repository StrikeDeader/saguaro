// runtime/mem/types.hpp - the Ledger's vocabulary (p2-ledger-lib, ref/ARCH-saguaro.md 5.1; SPEC MEM-1, MEM-2).
//
// One component - the Ledger - makes every device, pinned-host, VMM and engine-owned host allocation, each with an
// owner tag and a conversation id where one applies (MEM-1). The owner set is fixed, so the per-owner byte counters
// are fixed arrays of atomics that `stat` reads lock-free (ARCH 2.1); the mutex is taken only for
// alloc/free/retag. Observe-only in P2: nothing in the engines calls the Ledger yet (PLAN-migration P2 item 4
// routes the QFN allocations through it).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace saguaro::mem {

// Where the bytes live (ARCH 5.1). `unified` is one pool counted once (Metal, AMD APUs - CTX-3).
enum class Where : uint8_t { device, host_pageable, host_pinned, unified };

inline constexpr int kNoDevice = -1;
inline constexpr int kNoNode = -1;

using ConvId = uint64_t;
inline constexpr ConvId kNoConv = 0;

// The owner tags (MEM-1): who holds the bytes. Fixed set - the per-owner counters are indexed by it.
enum class Owner : uint16_t {
    weights = 0,     // model weights resident on this device/host
    kv,              // conversation K/V (charged once, to the conversation - MEM-6)
    experts,         // expert VRAM cache / RAM tier rows
    vision,          // the vision tower's loan (MEM-12, D-012)
    scratch,         // step / read scratch buffers
    blas_ws,         // cuBLAS / hipBLASLt workspaces (named overheads at load - MEM-3)
    graph_pool,      // CUDA / HIP graph memory pools
    comm,            // NCCL / RCCL buffers
    driver,          // driver deltas around context creation (MEM-3 named overheads)
    pinned_staging,  // pinned staging + host shadows (MEM-4's must(h, node))
    ple,             // PLE rows (MEM-7 rank 4; P3-BREAKDOWN Q17)
    drafter,         // drafter state as a claimed part (DRAFT-3; P3-BREAKDOWN Q17)
    other,
    kOwnerCount
};

const char* owner_name(Owner owner);
bool owner_valid(Owner owner);

// A chunk's tag: the owner, the conversation where one applies, the device / NUMA node it sits on.
struct Tag {
    Owner owner = Owner::other;
    ConvId conv = kNoConv;
    int dev = kNoDevice;   // device index for Where::device / Where::unified
    int node = kNoNode;    // NUMA node for the host kinds
};

using ReservationId = uint64_t;
using ChunkId = uint64_t;
inline constexpr ReservationId kNoReservation = 0;
inline constexpr ChunkId kNoChunk = 0;

// A reserve()d range: `bytes` of address space (or planned room) tagged for one owner. commit() backs a
// [lo, hi) window of it physically; unback() gives a window back; release() gives the whole reservation back.
struct Reservation {
    ReservationId id = kNoReservation;
    Where where = Where::device;
    int dev = kNoDevice;
    int node = kNoNode;
    Tag tag;
    size_t bytes = 0;
    bool live = false;
};

// One physically backed window of a reservation: the chunk the ledger owns after commit().
struct Chunk {
    ChunkId id = kNoChunk;
    ReservationId res = kNoReservation;
    Where where = Where::device;
    int dev = kNoDevice;
    int node = kNoNode;
    Tag tag;
    size_t lo = 0;    // offset inside the reservation
    size_t bytes = 0;
    void* ptr = nullptr;
};

// One-shot allocation (ARCH 5.1's `Block alloc(Where, size_t, Tag)`): a reservation with exactly one
// committed chunk. free_block() gives it back whole.
struct Block {
    void* ptr = nullptr;
    size_t bytes = 0;
    Where where = Where::device;
    int dev = kNoDevice;
    Tag tag;
    ReservationId res = kNoReservation;
    ChunkId chunk = kNoChunk;
    bool live = false;
};

// One (owner, conversation, device) row of a table: current and peak bytes (MEM-2).
struct OwnerRow {
    Owner owner = Owner::other;
    ConvId conv = kNoConv;
    int dev = kNoDevice;
    uint64_t current = 0;
    uint64_t peak = 0;
};

// One device or host view (MEM-2: capacity, named fixed overheads, reserved, backed, per owner).
struct DeviceTable {
    Where where = Where::device;
    int dev = kNoDevice;
    int node = kNoNode;
    uint64_t capacity = 0;    // registered at load (MEM-2); 0 = not registered
    uint64_t overheads = 0;   // sum of the named overheads (MEM-3, D-007)
    uint64_t reserved = 0;    // reserved (VA / planned) bytes
    uint64_t backed = 0;      // physically backed bytes
    std::vector<std::pair<std::string, uint64_t>> overhead_rows;   // named, D-007
    std::vector<OwnerRow> owners;                                   // non-zero rows, current + peak
};

// The whole ledger at one instant: one view per registered (where, dev/node), plus the totals.
struct Table {
    std::vector<DeviceTable> views;
    uint64_t total_reserved = 0;
    uint64_t total_backed = 0;
};

}  // namespace saguaro::mem