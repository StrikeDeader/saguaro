// src/ds4/ds4_elastic.hpp - elastic KV (PLAN-ds4-elastic; on by default where the cards can take, DS4_ELASTIC_CONV
// forces either way): every conversation's compressed KV and index keys are virtual reservations of their whole
// context, backed from their start a granule at a time as the conversation writes it, out of a pool of granules made
// at load (before the experts take the rest of VRAM) and grown with the tail slots the cards give back
// (DS4_ELASTIC_TAKE).
//
// The driver's virtual-memory calls are the runtime's, not the pool's (MANAGER RULING 12-21 Q3; DESIGN-p7-ds4
// piece 1: "the mem backend owns the VMM calls ... not a second implementation"): the pool holds a
// saguaro::mem::Backend* (the engine seats make_cuda_backend() at el_open) and calls its VMM family -
// vmm_granularity / vmm_reserve / vmm_create / vmm_map / vmm_set_access / vmm_unmap / vmm_release /
// vmm_addr_free.  CudaBackend's implementation (runtime/mem/src/backend_cuda.cpp, the one source of the CUDA
// and HIP builds through hip_compat) carries the shapes this file used to: the CUDA driver-entry form
// (cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess & co. through the runtime's entry-point
// query, no link to libcuda) and HIP's own hipMem* API with hy4's G12/G15/G16 rules (the granule floor over
// hip_alloc_step, the whole-backed-prefix grant, the per-process remembered grant form - runtime/mem's
// vmm_step.hpp's pure arithmetic beside it).  The pool keeps the policy - the granule pool, the per-conversation
// reservations, the tail give-back - and the zeroing (cudaMemset through the compat shim, one source for CUDA
// and HIP, as every raw call here is).  Where the backend refuses the family or a card's driver does not manage
// virtual memory, vmm_granularity answers 0, init refuses, and every conversation's KV is allocated whole, as it
// always was (el_open's NOTE is the one message) - on HIP too, whether or not this ROCm ships hipMem* (the
// configure-time probe behind SAGUARO_MEM_HIP_VMM decides which implementation CudaBackend carries; the pool is
// the same source either way).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "saguaro/mem/backend.hpp"   // the VMM family (MANAGER RULING 12-21 Q3; runtime/mem)
#include "saguaro/mem/ledger.hpp"    // conversation-owned K/V: the per-conversation kv rows (fix pass 3, item 9)

namespace maya::ds4::elastic {

struct Pool {
    struct Buf {   // one conversation's rows of one source on one device: rows [0, rows(tokens)) backed
        int di = 0;
        uintptr_t va = 0;
        size_t cap = 0, rb = 0;   // its reservation's bytes; a row's
        int64_t ratio = 1, max_rows = 0;
        std::vector<uint64_t> h;   // granule i -> its handle
        // The Ledger's reservation of this buffer's whole-context VA (item 9: the conversation owns its K/V's
        // address space as well as its backed granules).  Reserved in add() under the conversation's kv tag,
        // released in the destructor when the address space goes; it stands while the buffer does (release()
        // gives the granules back, not the reservation).  Live only when the pool holds a Ledger.
        saguaro::mem::Reservation res;
        size_t bytes_for(int64_t tokens) const {
            const int64_t rows = std::min<int64_t>(max_rows, tokens / ratio + 1);
            return (size_t) rows * rb;
        }
    };
    struct Seq {
        std::vector<Buf> b;
        int64_t tokens = 0;   // what every buffer backs
    };
    std::vector<int> ids;                                        // [device index] the GPU
    std::vector<std::vector<uint64_t>> idle;  // [device index] granules no buffer holds
    std::vector<size_t> made;                                    // [device index] granules made at load
    std::vector<size_t> taken_in;                                // [device index] tail granules given to it (DS4_ELASTIC_TAKE)
    std::vector<Seq> seqs;                                       // [conversation] (0: none - its own memory)
    size_t gran = 0;
    saguaro::mem::Backend* be = nullptr;   // the runtime's backend: the VMM family (init refuses without one)
    // The Ledger the conversations' K/V is charged to (fix pass 3, item 9: conversation-owned K/V - DESIGN
    // piece 2, "conv-owned K/V with kv/conv ledger tags").  Null: no tagging (the pool's own books stand, as
    // before item 9).  The engine seats mem_route::ledger() at init; the CPU test seats a fresh Ledger and
    // reads the per-conversation rows back.  Observe-only, as the route is: the pool makes the VMM calls
    // through `be` and records them here, nothing is admitted on the Ledger (the claim book and the Broker's
    // growth are the governance layer, unit 2's remainder).
    saguaro::mem::Ledger* ledger = nullptr;

    // The tag a conversation's K/V is charged under: Owner::kv (MEM-6: "charged once, to the conversation")
    // and the conversation's id.  The pool's slot s IS the conversation (slot 0 is conversation 0, a real
    // backed conversation - el_open's "conversation 0's too"), and kNoConv is 0, so the id is s + 1: slot 0's
    // K/V would otherwise carry kNoConv and get no per-conversation row of its own.  (If the claim book is
    // wired with the engine's request key rather than the slot, this mapping is reconciled with it - unit 2's
    // remainder; until then the slot is the engine's conversation identity for the K/V books.)
    saguaro::mem::Tag kv_tag(int s) const {
        saguaro::mem::Tag t;
        t.owner = saguaro::mem::Owner::kv;
        t.conv = (saguaro::mem::ConvId)s + 1;
        return t;
    }

    // the devices' common granule (0: no virtual memory on one of them - the caller allocates as before).
    // `ledger` (null: no tagging) is where the conversations' K/V is charged - item 9's conversation-owned
    // K/V; the engine seats mem_route::ledger(), the CPU test a fresh Ledger.
    bool init(const std::vector<int>& dev_ids, int n_seqs, saguaro::mem::Backend* backend,
              saguaro::mem::Ledger* ledger_param = nullptr) {
        if (backend == nullptr) return false;
        be = backend;
        ledger = ledger_param;
        ids = dev_ids;
        for (int id : ids) {
            size_t g = 0;
            if (be->vmm_granularity(id, &g) != saguaro::mem::BackendError::ok || g == 0) return false;
            gran = std::max(gran, g);
        }
        idle.assign(ids.size(), {});
        made.assign(ids.size(), 0);
        taken_in.assign(ids.size(), 0);
        seqs.assign((size_t) n_seqs, Seq{});
        return gran > 0;
    }
    size_t up(size_t b) const { return (b + gran - 1) / gran * gran; }
    // conversation s's buffer for `max_rows` rows of rb bytes (one row every `ratio` positions) on device di: its
    // address, nothing backed yet (0: no address space).  The reservation asks the granule as its alignment - the
    // shape this pool's CUDA branch ran before, which CudaBackend passes to cuMemAddressReserve; the HIP
    // implementation reserves at alignment 0 whatever it is asked (the proven shape - backend_cuda.cpp).
    uint8_t* add(int s, int di, size_t rb, int64_t ratio, int64_t max_rows) {
        Buf b;
        b.di = di;
        b.rb = rb;
        b.ratio = std::max<int64_t>(1, ratio);
        b.max_rows = max_rows;
        b.cap = up((size_t) max_rows * rb);
        void* va = nullptr;
        if (be->vmm_reserve(ids[(size_t) di], b.cap, gran, &va) != saguaro::mem::BackendError::ok || va == nullptr)
            return nullptr;
        b.va = (uintptr_t) va;
        // (item 9: the conversation owns its K/V's whole-context address space - the Ledger reserves it under
        // the conversation's kv tag, accounting only; the VMM reservation above is the real one.  A refused
        // reserve (a device slot the Ledger cannot hold) leaves the buffer standing, untagged)
        if (ledger != nullptr) (void) ledger->reserve(saguaro::mem::Where::device, ids[(size_t) di], b.cap, kv_tag(s), &b.res);
        seqs[(size_t) s].b.push_back(std::move(b));
        return (uint8_t*) seqs[(size_t) s].b.back().va;
    }
    // device di's pool: `bytes` more, in granules (false: the device has no more memory)
    bool fill(int di, size_t bytes) {
        for (size_t n = up(bytes) / gran; n > 0; --n) {
            uint64_t h = 0;
            if (be->vmm_create(ids[(size_t) di], gran, &h) != saguaro::mem::BackendError::ok || h == 0) return false;
            idle[(size_t) di].push_back(h);
            ++made[(size_t) di];
        }
        return true;
    }
    // granules device di still lacks for conversation s to back `tokens`
    size_t lack(int s, int di, int64_t tokens) const {
        size_t n = 0;
        for (const Buf& b : seqs[(size_t) s].b)
            if (b.di == di) {
                const size_t want = std::min(b.cap, up(b.bytes_for(tokens))) / gran;
                if (want > b.h.size()) n += want - b.h.size();
            }
        return n;
    }
    bool can(int s, int64_t tokens) const {
        for (size_t di = 0; di < ids.size(); ++di)
            if (lack(s, (int) di, tokens) > idle[di].size()) return false;
        return true;
    }
    // conversation s backed to `tokens` positions, its new granules zeroed (false: a device's pool is short or a
    // call failed - a buffer's run of this grow is all or nothing, its fresh granules back in the free list, so no
    // mapped-but-ungranted row is left for a kernel to fault on; an earlier buffer's growth stays, as on the CUDA
    // branch before).  ONE grant per freshly mapped run over the reservation's whole backed prefix - the backend's
    // vmm_set_access carries each platform's form (CUDA the run's own span, HIP hy4's G16 prefix-first with the
    // run's own span as the retry and the form a driver takes remembered per process) - then the run's fresh bytes
    // zeroed with the blocking kind (every engine stream here is non-blocking, so the wait is what guarantees the
    // bytes are zero when a kernel first names them).
    bool grow(int s, int64_t tokens, size_t& added) {
        added = 0;
        Seq& q = seqs[(size_t) s];
        if (tokens <= q.tokens) return true;
        if (!can(s, tokens)) return false;
        for (Buf& b : q.b) {
            const size_t want = std::min(b.cap, up(b.bytes_for(tokens))) / gran;
            if (b.h.size() >= want) continue;
            auto& pool = idle[(size_t) b.di];
            const size_t first = b.h.size();
            const size_t run = (want - first) * gran;
            if (cudaSetDevice(ids[(size_t) b.di]) != cudaSuccess) return false;
            while (b.h.size() < want) {
                const uint64_t h = pool.back();
                if (be->vmm_map(ids[(size_t) b.di], (void*) (b.va + b.h.size() * gran), gran, h) !=
                    saguaro::mem::BackendError::ok)
                    break;
                pool.pop_back();
                b.h.push_back(h);
            }
            if (b.h.size() != want ||
                be->vmm_set_access(ids[(size_t) b.di], (void*) b.va, first * gran, run) !=
                    saguaro::mem::BackendError::ok ||
                cudaMemset((void*) (b.va + first * gran), 0, run) != cudaSuccess) {
                while (b.h.size() > first) {
                    be->vmm_unmap(ids[(size_t) b.di], (void*) (b.va + (b.h.size() - 1) * gran), gran);
                    pool.push_back(b.h.back());
                    b.h.pop_back();
                }
                return false;
            }
            // (item 9: the run is backed and granted - charge it to the conversation's kv row.  Only a run
            // that stands: a rolled-back one above returns its granules to the pool unrecorded, so the Ledger's
            // backed bytes follow what is really mapped, granule for granule)
            if (ledger != nullptr)
                (void) ledger->note_alloc(saguaro::mem::Where::device, ids[(size_t) b.di], saguaro::mem::kNoNode,
                                          run, kv_tag(s));
            added += run;
        }
        q.tokens = tokens;
        return true;
    }
    // every granule of conversation s back to its pool (the caller has nothing in flight that reads it)
    size_t release(int s) {
        Seq& q = seqs[(size_t) s];
        size_t freed = 0;
        for (Buf& b : q.b) {
            while (!b.h.empty()) {
                be->vmm_unmap(ids[(size_t) b.di], (void*) (b.va + (b.h.size() - 1) * gran), gran);
                idle[(size_t) b.di].push_back(b.h.back());
                b.h.pop_back();
                // (item 9: the granule is unbacked - un-charge the conversation's kv row, pairing the grow's
                // note_alloc granule for granule.  The reservation stands: release() gives the granules back,
                // not the address space, which the destructor frees)
                if (ledger != nullptr)
                    ledger->note_free(saguaro::mem::Where::device, ids[(size_t) b.di], saguaro::mem::kNoNode,
                                      gran, kv_tag(s));
                freed += gran;
            }
        }
        q.tokens = 0;
        return freed;
    }
    size_t held(int s) const {
        size_t n = 0;
        for (const Buf& b : seqs[(size_t) s].b) n += b.h.size() * gran;
        return n;
    }
    size_t idle_bytes() const {
        size_t n = 0;
        for (const auto& p : idle) n += p.size() * gran;
        return n;
    }
    size_t made_bytes() const {
        size_t n = 0;
        for (size_t m : made) n += m * gran;
        return n;
    }
    // what the pool owns now: its own granules and the tails' given to it; what the conversations hold of it
    size_t total_bytes() const {
        size_t n = made_bytes();
        for (size_t m : taken_in) n += m * gran;
        return n;
    }
    size_t held_dev(int di) const {
        size_t n = 0;
        for (const Seq& q : seqs)
            for (const Buf& b : q.b)
                if (b.di == di) n += b.h.size();
        return n;
    }
    // the books against the granules (empty: they agree): per device, owned = idle + held by the conversations; and
    // every handle in one place only - a tail's mapped granules, a conversation's, the free list
    std::string audit() const {
        std::string err;
        std::vector<uint64_t> all;
        for (size_t di = 0; di < ids.size(); ++di) {
            const size_t own = made[di] + taken_in[di], held = held_dev((int) di);
            if (idle[di].size() + held != own)
                err += " dev " + std::to_string(ids[di]) + ": owns " + std::to_string(own) + " granules, " +
                       std::to_string(idle[di].size()) + " free + " + std::to_string(held) + " held;";
            all.insert(all.end(), idle[di].begin(), idle[di].end());
        }
        for (const Seq& q : seqs)
            for (const Buf& b : q.b) all.insert(all.end(), b.h.begin(), b.h.end());
        for (const Tail& t : tails)
            for (uint64_t h : t.h)
                if (h != 0) all.push_back(h);
        std::sort(all.begin(), all.end());
        for (size_t i = 1; i < all.size(); ++i)
            if (all[i] == all[i - 1]) {
                err += " a granule in two places;";
                break;
            }
        return err;
    }
    // DS4_ELASTIC_TAKE: a card's expert tail in granules of its own (Tail::h[i]: 0 while given to the conversations)
    struct Tail {
        uintptr_t va = 0;
        size_t bytes = 0;
        std::vector<uint64_t> h;
    };
    std::vector<Tail> tails;   // [device index] (va 0: a plain allocation, nothing taken)
    // device di's tail: `bytes` of address space, every granule backed and zeroed (null: no memory / no address
    // space).  ONE grant over the whole tail - every granule stands mapped and the run starts at the reservation's
    // own base (the backend's vmm_set_access: CUDA the whole span, HIP hy4's G16 from the base) - then the whole
    // tail zeroed with the blocking kind, as the CUDA branch's cudaMemset did (its own wait is what the
    // cudaDeviceSynchronize added).
    uint8_t* tail_alloc(int di, size_t bytes) {
        if (tails.size() < ids.size()) tails.resize(ids.size());
        Tail& t = tails[(size_t) di];
        t.bytes = up(bytes);
        void* va = nullptr;
        if (be->vmm_reserve(ids[(size_t) di], t.bytes, gran, &va) != saguaro::mem::BackendError::ok || va == nullptr) {
            t.va = 0;
            return nullptr;
        }
        t.va = (uintptr_t) va;
        t.h.assign(t.bytes / gran, 0);
        for (size_t i = 0; i < t.h.size(); ++i) {
            uint64_t h = 0;
            if (be->vmm_create(ids[(size_t) di], gran, &h) != saguaro::mem::BackendError::ok || h == 0 ||
                be->vmm_map(ids[(size_t) di], (void*) (t.va + i * gran), gran, h) != saguaro::mem::BackendError::ok) {
                if (h != 0) be->vmm_release(h);
                return nullptr;   // (the destructor frees what was made)
            }
            t.h[i] = h;
        }
        if (be->vmm_set_access(ids[(size_t) di], (void*) t.va, 0, t.bytes) != saguaro::mem::BackendError::ok ||
            cudaSetDevice(ids[(size_t) di]) != cudaSuccess || cudaMemset((void*) t.va, 0, t.bytes) != cudaSuccess) {
            for (size_t i = 0; i < t.h.size(); ++i)
                if (t.h[i] != 0) {
                    be->vmm_unmap(ids[(size_t) di], (void*) (t.va + i * gran), gran);
                    be->vmm_release(t.h[i]);
                    t.h[i] = 0;
                }
            return nullptr;   // (the reservation stays for the destructor's addr_free)
        }
        return (uint8_t*) t.va;
    }
    // tail granule i of device di to the conversations' pool (the caller: nothing in flight reads it)
    bool tail_give(int di, size_t i) {
        Tail& t = tails[(size_t) di];
        if (t.h[i] == 0 ||
            be->vmm_unmap(ids[(size_t) di], (void*) (t.va + i * gran), gran) != saguaro::mem::BackendError::ok)
            return false;
        idle[(size_t) di].push_back(t.h[i]);
        t.h[i] = 0;
        ++taken_in[(size_t) di];
        return true;
    }
    // a free granule of the pool back into tail granule i (its bytes as they were left: the caller copies them in)
    bool tail_take_back(int di, size_t i) {
        Tail& t = tails[(size_t) di];
        auto& pool = idle[(size_t) di];
        if (t.h[i] != 0 || pool.empty()) return false;
        const uint64_t h = pool.back();
        if (be->vmm_map(ids[(size_t) di], (void*) (t.va + i * gran), gran, h) != saguaro::mem::BackendError::ok)
            return false;   // (the handle stays the pool's)
        // (the G16 grant over the reservation's whole backed prefix [0, (i + 1) granules) - the granule's own span
        // as the retry on HIP; the backend's vmm_set_access carries each platform's form.  No zeroing: the caller
        // copies the given granule's bytes in whole, as on CUDA)
        if (be->vmm_set_access(ids[(size_t) di], (void*) t.va, i * gran, gran) != saguaro::mem::BackendError::ok) {
            be->vmm_unmap(ids[(size_t) di], (void*) (t.va + i * gran), gran);
            return false;
        }
        t.h[i] = h;
        pool.pop_back();
        --taken_in[(size_t) di];
        return true;
    }
    ~Pool() {
        if (be == nullptr) return;
        for (size_t di = 0; di < tails.size(); ++di) {
            Tail& t = tails[di];
            for (size_t i = 0; i < t.h.size(); ++i)
                if (t.h[i] != 0) {
                    be->vmm_unmap(ids[di], (void*) (t.va + i * gran), gran);
                    be->vmm_release(t.h[i]);
                }
            if (t.va != 0) be->vmm_addr_free((void*) t.va, t.bytes);
        }
        for (size_t s = 0; s < seqs.size(); ++s) release((int) s);
        for (Seq& q : seqs)
            for (Buf& b : q.b)
                if (b.va != 0) {
                    be->vmm_addr_free((void*) b.va, b.cap);
                    // (item 9: the conversation's whole-context address space goes - give the Ledger's
                    // reservation back too, so its reserved view does not outlive the pool.  release() above
                    // already un-charged the backed granules; a reservation that was never taken (a refused
                    // reserve) is a no-op here)
                    if (ledger != nullptr) ledger->release(b.res);
                }
        for (auto& p : idle)
            for (uint64_t h : p) be->vmm_release(h);
    }
};

}  // namespace maya::ds4::elastic