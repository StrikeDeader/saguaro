// runtime/experts/include/saguaro/experts/host_mem.hpp - the host memory the expert tier takes, all of it through one
// place, so that every byte is in the ledger (MEM-1) under the owner that holds it.  An interface, because the CPU tests
// must make memory run out, a pin be refused and a page be given back, and see what the store then does.
//
// From QFN: the arena on the card's NUMA node (platform/numa.cpp numa_map), the registered prefix and the pages given
// back behind it (expert_source.cpp relieve_ram_floor, platform/address_range.hpp discard_range).
#pragma once

#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/ledger.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>

namespace saguaro::experts {

#if defined(__APPLE__)
inline constexpr uint64_t kPage = 16384;
#else
inline constexpr uint64_t kPage = 4096;
#endif

class HostMem {
public:
    virtual ~HostMem() = default;
    /// `bytes` of page-aligned, untouched host memory on NUMA node `node` (-1: any), or nullptr when there is none.
    virtual uint8_t* map(uint64_t bytes, int node, mem::Owner owner) = 0;
    /// Gives a map() block back whole, unpinned first if it is pinned.
    virtual void unmap(uint8_t* p) = 0;
    /// Registers the first `bytes` of a map() block with the cards' driver, so that a copy to a card reads it directly.
    /// False: refused, the block is pageable as before.
    virtual bool pin(uint8_t* p, uint64_t bytes) = 0;
    virtual void unpin(uint8_t* p) = 0;
    /// Gives the pages of [p, p + bytes) back to the system; the addresses stay reserved.  `p` and `bytes` are whole
    /// pages outside the pinned part.  False: the system kept them, they still count as held.
    virtual bool discard(uint8_t* p, uint64_t bytes) = 0;
    /// Takes a discarded range back before it is written again.  False: refused.
    virtual bool commit(uint8_t* p, uint64_t bytes) = 0;
    /// The RAM that can still be taken (the caller's own reading, cgroup limits included).
    virtual uint64_t available() const = 0;
};

/// The real one: anonymous mappings bound to a node, pins through the ledger's backend, every byte noted in the ledger.
class OsHostMem final : public HostMem {
public:
    /// `backend` null: nothing can be pinned.  `ledger` null: nothing is noted.  `available`: see HostMem::available.
    OsHostMem(mem::Backend* backend, mem::Ledger* ledger, std::function<uint64_t()> available)
        : backend_(backend), ledger_(ledger), available_(std::move(available)) {}
    ~OsHostMem() override;
    OsHostMem(const OsHostMem&) = delete;
    OsHostMem& operator=(const OsHostMem&) = delete;

    uint8_t* map(uint64_t bytes, int node, mem::Owner owner) override;
    void unmap(uint8_t* p) override;
    bool pin(uint8_t* p, uint64_t bytes) override;
    void unpin(uint8_t* p) override;
    bool discard(uint8_t* p, uint64_t bytes) override;
    bool commit(uint8_t* p, uint64_t bytes) override;
    uint64_t available() const override { return available_ ? available_() : ~uint64_t{0}; }

private:
    struct Block {
        uint64_t bytes = 0, pinned = 0, given = 0;   // mapped; its registered prefix; given back and not taken again
        int node = -1;
        mem::Owner owner = mem::Owner::experts;
        bool bound = false;   // from numa_map (else a plain mapping)
    };
    Block* block_of(const uint8_t* p, uint64_t bytes);   // the block that holds the whole range; mu_ held
    void note(bool add, mem::Where where, const Block& b, uint64_t bytes);
    void unpin_locked(uint8_t* p, Block& b);

    mem::Backend* backend_;
    mem::Ledger* ledger_;
    std::function<uint64_t()> available_;
    std::mutex mu_;
    std::map<uint8_t*, Block> blocks_;
};

}  // namespace saguaro::experts
