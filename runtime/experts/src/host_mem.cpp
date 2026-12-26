// runtime/experts/src/host_mem.cpp - see saguaro/experts/host_mem.hpp.
#include "saguaro/experts/host_mem.hpp"

#include "saguaro_qfn/platform/address_range.hpp"   // discard_range / commit_range
#include "saguaro_qfn/platform/numa.hpp"            // numa_map

#include <iterator>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace saguaro::experts {

namespace {
uint64_t whole_pages(uint64_t n) { return (n + kPage - 1) / kPage * kPage; }

uint8_t* plain_map(uint64_t n) {
#if defined(_WIN32)
    return (uint8_t*) VirtualAlloc(nullptr, (SIZE_T) n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void* p = mmap(nullptr, (size_t) n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : (uint8_t*) p;
#endif
}

void plain_unmap(uint8_t* p, uint64_t n) {
#if defined(_WIN32)
    (void) n;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, (size_t) n);
#endif
}
}  // namespace

OsHostMem::~OsHostMem() {
    while (!blocks_.empty()) unmap(blocks_.begin()->first);
}

void OsHostMem::note(bool add, mem::Where where, const Block& b, uint64_t bytes) {
    if (ledger_ == nullptr || bytes == 0) return;
    mem::Tag tag;
    tag.owner = b.owner;
    if (add) (void) ledger_->note_alloc(where, mem::kNoDevice, b.node, (size_t) bytes, tag);
    else ledger_->note_free(where, mem::kNoDevice, b.node, (size_t) bytes, tag);
}

uint8_t* OsHostMem::map(uint64_t bytes, int node, mem::Owner owner) {
    if (bytes == 0) return nullptr;
    const uint64_t n = whole_pages(bytes);
    // an anonymous mapping always succeeds and the process is killed later: ask first whether the RAM is there
    if (n < bytes || n > available()) return nullptr;
    Block b;
    b.bytes = n;
    b.owner = owner;
    uint8_t* p = nullptr;
    if (node >= 0) p = (uint8_t*) strata::platform::numa_map(n, node, false);
    if (p != nullptr) { b.bound = true; b.node = node; }
    else p = plain_map(n);
    if (p == nullptr) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    blocks_[p] = b;
    note(true, mem::Where::host_pageable, b, n);
    return p;
}

OsHostMem::Block* OsHostMem::block_of(const uint8_t* p, uint64_t bytes) {
    auto it = blocks_.upper_bound(const_cast<uint8_t*>(p));
    if (it == blocks_.begin()) return nullptr;
    --it;
    const uint64_t off = (uint64_t) (p - it->first);
    return off <= it->second.bytes && bytes <= it->second.bytes - off ? &it->second : nullptr;
}

void OsHostMem::unpin_locked(uint8_t* p, Block& b) {
    if (b.pinned == 0) return;
    (void) backend_->unregister_host(p);
    note(false, mem::Where::host_pinned, b, b.pinned);
    note(true, mem::Where::host_pageable, b, b.pinned);
    b.pinned = 0;
}

void OsHostMem::unmap(uint8_t* p) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = blocks_.find(p);
    if (it == blocks_.end()) return;
    Block b = it->second;
    unpin_locked(p, b);
    note(false, mem::Where::host_pageable, b, b.bytes - b.given);
    if (b.bound) (void) strata::platform::numa_unmap(p);
    else plain_unmap(p, b.bytes);
    blocks_.erase(it);
}

bool OsHostMem::pin(uint8_t* p, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = blocks_.find(p);
    if (backend_ == nullptr || it == blocks_.end() || bytes == 0) return false;
    Block& b = it->second;
    const uint64_t n = whole_pages(bytes);
    if (b.pinned != 0 || n > b.bytes) return false;
    if (backend_->register_host(p, (size_t) n) != mem::BackendError::ok) return false;
    b.pinned = n;
    note(false, mem::Where::host_pageable, b, n);
    note(true, mem::Where::host_pinned, b, n);
    return true;
}

void OsHostMem::unpin(uint8_t* p) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = blocks_.find(p);
    if (it != blocks_.end()) unpin_locked(p, it->second);
}

bool OsHostMem::discard(uint8_t* p, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    Block* b = block_of(p, bytes);
    if (b == nullptr || bytes == 0 || ((uintptr_t) p | bytes) % kPage != 0) return false;
    if (strata::platform::discard_range(p, bytes) != 0) return false;
    b->given += bytes;
    note(false, mem::Where::host_pageable, *b, bytes);
    return true;
}

bool OsHostMem::commit(uint8_t* p, uint64_t bytes) {
    if (bytes > available()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    Block* b = block_of(p, bytes);
    if (b == nullptr || bytes > b->given || !strata::platform::commit_range(p, bytes)) return false;
    b->given -= bytes;
    note(true, mem::Where::host_pageable, *b, bytes);
    return true;
}

}  // namespace saguaro::experts
