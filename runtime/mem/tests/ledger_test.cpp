// runtime/mem/tests/ledger_test.cpp - the p2-ledger-lib CPU unit test (MEM-1, MEM-2, MEM-3, MEM-11,
// ref/ARCH-saguaro.md 5.1): the whole Ledger runs against a fake device backend - no GPU, no CUDA, no
// engine (the kv_ctx_guarantee_test pattern). The backend fakes track every live allocation, so the
// test proves the ledger's accounting and the backend's bookkeeping agree to the byte.
#include "saguaro/mem/ledger.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <thread>
#include <vector>

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// The fake device backend: every alloc is tracked, every free must match a live one, and the test can
// make the device kind fail on demand (the commit failure path).
class FakeBackend : public Backend {
public:
    BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        if (fail_device_) return BackendError::out_of_memory;
        *ptr = make(dev, bytes, 'D');
        return *ptr != nullptr ? BackendError::ok : BackendError::out_of_memory;
    }
    BackendError free_device(void* ptr) override { return release(ptr, 'D'); }
    BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        *ptr = make(-1, bytes, pinned ? 'P' : 'H');
        return *ptr != nullptr ? BackendError::ok : BackendError::out_of_memory;
    }
    BackendError free_host(void* ptr) override { return release(ptr, 0); }
    BackendError register_host(void* ptr, size_t bytes) override {
        (void)bytes;
        auto it = live_.find(ptr);
        if (it == live_.end()) return BackendError::invalid_argument;
        it->second.registered = true;
        return BackendError::ok;
    }
    BackendError unregister_host(void* ptr) override {
        auto it = live_.find(ptr);
        if (it == live_.end()) return BackendError::invalid_argument;
        it->second.registered = false;
        return BackendError::ok;
    }
    BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) override {
        (void)dev;
        *free_bytes = 8ull << 30;
        *total_bytes = 16ull << 30;
        return BackendError::ok;
    }
    const char* name() const override { return "fake"; }

    // Test hooks.
    void fail_device(bool on) { fail_device_ = on; }
    size_t live_count() const { return live_.size(); }
    size_t live_bytes() const {
        size_t n = 0;
        for (const auto& [p, e] : live_) n += e.bytes;
        return n;
    }
    bool registered(void* p) const {
        auto it = live_.find(p);
        return it != live_.end() && it->second.registered;
    }

private:
    struct Entry {
        size_t bytes = 0;
        char kind = 0;
        bool registered = false;
    };
    void* make(int dev, size_t bytes, char kind) {
        // The pointer encodes dev + kind so a test can tell which path allocated it.
        void* p = std::malloc(bytes == 0 ? 1 : bytes);
        if (p != nullptr) live_.emplace(p, Entry{bytes, kind, false});
        (void)dev;
        return p;
    }
    BackendError release(void* ptr, char kind) {
        auto it = live_.find(ptr);
        if (it == live_.end()) return BackendError::invalid_argument;
        if (kind != 0 && it->second.kind != kind) return BackendError::invalid_argument;
        live_.erase(it);
        std::free(ptr);
        return BackendError::ok;
    }
    bool fail_device_ = false;
    std::map<void*, Entry> live_;
};

Tag tag(Owner owner, int dev = 0, ConvId conv = kNoConv) {
    Tag t;
    t.owner = owner;
    t.dev = dev;
    t.conv = conv;
    return t;
}

}  // namespace

int main() {
    {   // owner_name / owner_valid (MEM-1's tag vocabulary)
        check(owner_valid(Owner::weights) && !owner_valid(static_cast<Owner>(999)), "owner_valid");
        std::string n = owner_name(Owner::kv);
        check(n == "kv", "owner_name");
        check(std::string(backend_error_name(BackendError::out_of_memory)) == "out_of_memory", "backend_error_name");
        // the P3 owners (P3-BREAKDOWN Q17): MEM-7 rank 4's PLE rows, DRAFT-3's drafter state
        check(owner_valid(Owner::ple) && owner_valid(Owner::drafter), "the P3 owners are valid");
        check(std::string(owner_name(Owner::ple)) == "ple", "owner_name(ple)");
        check(std::string(owner_name(Owner::drafter)) == "drafter", "owner_name(drafter)");
    }

    FakeBackend fake;
    Ledger led(fake);

    {   // the P3 owners charge and uncharge through the fixed per-owner arrays like any other (Q17)
        Reservation r;
        check(led.reserve(Where::device, 0, 4096, tag(Owner::ple), &r), "reserve ple");
        void* p = nullptr;
        check(led.commit(r, 0, 1024, &p), "commit ple");
        check(led.bytes(Owner::ple, 0) == 1024, "ple holds its bytes");
        led.unback(r, 0, 1024);
        check(led.bytes(Owner::ple, 0) == 0, "ple gave them back");
        Reservation r2;
        check(led.reserve(Where::device, 0, 2048, tag(Owner::drafter), &r2), "reserve drafter");
        check(led.commit(r2, 0, 512, &p), "commit drafter");
        check(led.bytes(Owner::drafter, 0) == 512, "drafter holds its bytes");
        led.release(r);
        led.release(r2);
        check(fake.live_count() == 0, "both P3 owners gave their bytes back");
    }

    {   // reserve / commit / release accounting on one device (MEM-2: reserved, backed, per owner)
        led.register_capacity(Where::device, 0, kNoNode, 16ull << 30);
        Reservation r;
        check(led.reserve(Where::device, 0, 1024 * 1024, tag(Owner::kv), &r), "reserve succeeds");
        check(r.live && r.bytes == 1024 * 1024 && r.where == Where::device && r.dev == 0, "the reservation carries its tag");
        check(led.reserved(Where::device, 0) == 1024 * 1024, "reserved counts the reservation");
        check(led.backed(Where::device, 0) == 0, "nothing is backed before commit");
        void* p = nullptr;
        check(led.commit(r, 0, 4096, &p), "commit backs the window");
        check(p != nullptr && fake.live_count() == 1, "the backend holds exactly one allocation");
        check(led.backed(Where::device, 0) == 4096, "backed counts the committed bytes");
        check(led.bytes(Owner::kv, 0) == 4096, "the owner holds the committed bytes");
        check(led.peak(Owner::kv, 0) == 4096, "the peak follows");
        check(fake.registered(p) == false, "a device allocation is not host-registered");
        led.unback(r, 0, 4096);
        check(led.backed(Where::device, 0) == 0 && fake.live_count() == 0, "unback frees the window");
        check(led.bytes(Owner::kv, 0) == 0, "the owner's bytes went back");
        check(led.peak(Owner::kv, 0) == 4096, "the peak stays");
        led.release(r);
        check(led.reserved(Where::device, 0) == 0 && led.reservation_count() == 0, "release gives the reservation back");
    }

    {   // per-conversation rows and per-owner totals across conversations (MEM-2, MEM-6's charge)
        Reservation r;
        led.reserve(Where::device, 0, 8192, tag(Owner::kv, 0, 7), &r);
        void* p = nullptr;
        check(led.commit(r, 0, 2048, &p), "commit conv 7");
        check(led.commit(r, 2048, 4096, &p), "commit conv 7 again");
        check(led.bytes(Owner::kv, 0) == 4096, "the owner total is the sum");
        check(led.peak(Owner::kv, 0) == 4096, "the peak is the high-water");
        void* p2 = nullptr;
        check(led.commit(r, 4096, 8192, &p2), "commit the rest");
        check(led.bytes(Owner::kv, 0) == 8192, "three windows, one owner");
        // a second conversation on the same device
        Reservation r2;
        led.reserve(Where::device, 0, 4096, tag(Owner::kv, 0, 9), &r2);
        check(led.commit(r2, 0, 1024, &p2), "commit conv 9");
        check(led.bytes(Owner::kv, 0) == 9216, "the owner total spans conversations");
        // the per-conversation rows in the table
        Table t = led.table();
        size_t conv_rows = 0;
        uint64_t conv7 = 0, conv9 = 0;
        for (const auto& v : t.views) {
            for (const auto& row : v.owners) {
                if (row.conv == 7) { ++conv_rows; conv7 = row.current; }
                if (row.conv == 9) { ++conv_rows; conv9 = row.current; }
            }
        }
        check(conv_rows == 2 && conv7 == 8192 && conv9 == 1024, "the table carries per-conversation rows");
        led.release(r);
        led.release(r2);
        check(fake.live_count() == 0 && led.bytes(Owner::kv, 0) == 0, "both conversations released");
    }

    {   // per device and per host views are independent (MEM-2: per device AND host)
        Reservation rd;
        led.reserve(Where::device, 1, 4096, tag(Owner::weights, 1), &rd);
        void* p = nullptr;
        check(led.commit(rd, 0, 4096, &p), "commit on device 1");
        check(led.bytes(Owner::weights, 1) == 4096 && led.bytes(Owner::weights, 0) == 0, "devices are separate");
        Tag ht;
        ht.owner = Owner::pinned_staging;
        ht.node = 0;
        Reservation rh;
        check(led.reserve(Where::host_pinned, kNoDevice, 2048, ht, &rh), "reserve pinned host");
        check(led.commit(rh, 0, 2048, &p), "commit pinned host");
        check(led.bytes(Owner::pinned_staging, Where::host_pinned, 0) == 2048, "the host view is its own");
        check(led.backed(Where::host_pinned, 0) == 2048 && led.backed(Where::device, 1) == 4096, "backed per view");
        check(fake.live_count() == 2, "the backend holds both");
        led.release(rd);
        led.release(rh);
        check(fake.live_count() == 0, "both given back");
    }

    {   // named fixed overheads at load (MEM-3, D-007): names kept, summed into the view
        led.note_overhead(Where::device, 0, "driver", 256ull << 20);
        led.note_overhead(Where::device, 0, "blas_ws", 64ull << 20);
        led.note_overhead(Where::device, 0, "cublas_ws", 64ull << 20);   // same bytes, another name
        Table t = led.table();
        const DeviceTable* v0 = nullptr;
        for (const auto& v : t.views) {
            if (v.where == Where::device && v.dev == 0) v0 = &v;
        }
        check(v0 != nullptr, "the device-0 view is in the table");
        check(v0->overheads == (256ull + 64ull + 64ull) << 20, "the overheads sum");
        check(v0->overhead_rows.size() == 3, "the names are kept");
        check(v0->capacity == (16ull << 30), "the capacity is registered");
    }

    {   // commit's edges: overlap, out of range, unknown reservation, dead reservation
        Reservation r;
        led.reserve(Where::device, 0, 4096, tag(Owner::scratch), &r);
        void* p = nullptr;
        check(led.commit(r, 1024, 2048, &p), "commit a window");
        check(led.commit(r, 2048, 3072, &p), "a disjoint window commits");
        check(!led.commit(r, 0, 1536, &p), "an overlapping window is refused");
        check(!led.commit(r, 0, 8192, &p), "a window past the reservation is refused");
        check(!led.commit(r, 2048, 1024, &p), "an inverted window is refused");
        Reservation ghost;
        ghost.id = 999999;
        ghost.live = true;
        check(!led.commit(ghost, 0, 16, &p), "an unknown reservation is refused");
        led.release(r);
        check(!led.commit(r, 0, 16, &p), "a released reservation is refused");
        check(fake.live_count() == 0, "the refused commits allocated nothing");
    }

    {   // the backend's failure path: commit fails, the accounting does not move, nothing leaks
        Reservation r;
        led.reserve(Where::device, 0, 4096, tag(Owner::experts), &r);
        fake.fail_device(true);
        void* p = nullptr;
        check(!led.commit(r, 0, 4096, &p), "commit fails when the backend is full");
        check(led.bytes(Owner::experts, 0) == 0 && led.backed(Where::device, 0) == 0, "no accounting moved");
        check(p == nullptr, "no pointer came back");
        fake.fail_device(false);
        check(led.commit(r, 0, 4096, &p), "the retry succeeds");
        check(led.bytes(Owner::experts, 0) == 4096, "the retry is charged");
        led.release(r);
        check(fake.live_count() == 0, "nothing leaked");
    }

    {   // retag (MEM-11): a committed chunk moves between owners without unpinning
        check(fake.live_count() == 0, "the blocks before this one left nothing live");
        Block b;
        Tag kv_tag;
        kv_tag.owner = Owner::kv;
        kv_tag.conv = 3;
        check(led.alloc(Where::host_pinned, kNoDevice, 4096, kv_tag, &b), "alloc the pinned chunk");
        check(b.chunk != kNoChunk && b.ptr != nullptr, "the block carries its chunk");
        check(led.bytes(Owner::kv, Where::host_pinned, 0) == 4096, "kv holds it");
        size_t live_before = fake.live_count();
        Tag to;
        to.owner = Owner::experts;
        check(led.retag(b.chunk, to), "retag moves the pinned chunk between owners");
        check(led.bytes(Owner::experts, Where::host_pinned, 0) == 4096, "experts holds it now");
        check(led.bytes(Owner::kv, Where::host_pinned, 0) == 0, "kv let it go");
        check(fake.live_count() == live_before, "retag never touches the backend (MEM-11: never by unpinning)");
        // the chunk moved to the experts aggregate with no conversation (the retag's tag carries none)
        Table t = led.table();
        bool saw_moved = false;
        for (const auto& v : t.views) {
            for (const auto& row : v.owners) {
                if (row.owner == Owner::experts && row.conv == kNoConv && row.current == 4096) saw_moved = true;
                if (row.owner == Owner::kv && row.conv == 3) check(row.current == 0, "the old conversation's row went to zero");
            }
        }
        check(saw_moved, "the experts aggregate holds the retagged chunk");
        led.free_block(b);
        check(fake.live_count() == 0, "the retagged chunk released");
    }

    {   // retag refuses a move to another device (a retag never moves memory between devices)
        Reservation r;
        led.reserve(Where::device, 0, 1024, tag(Owner::scratch), &r);
        void* p = nullptr;
        check(led.commit(r, 0, 1024, &p), "commit");
        Block b;
        check(led.alloc(Where::device, 0, 1024, tag(Owner::scratch), &b), "alloc for a chunk id");
        Tag wrong;
        wrong.owner = Owner::weights;
        wrong.dev = 3;
        check(!led.retag(b.chunk, wrong), "retag to another device is refused");
        Tag ok;
        ok.owner = Owner::weights;
        check(led.retag(b.chunk, ok), "retag to another owner on the same device works");
        check(led.bytes(Owner::weights, 0) == 1024 && led.bytes(Owner::scratch, 0) == 1024, "both owners counted");
        led.free_block(b);
        led.release(r);
    }

    {   // the one-shot shape (ARCH 5.1's Block alloc): alloc / free_block, and host register/unregister
        Block b;
        check(led.alloc(Where::device, 0, 65536, tag(Owner::weights, 0), &b), "alloc device block");
        check(b.live && b.bytes == 65536 && b.ptr != nullptr, "the block carries its bytes");
        check(led.bytes(Owner::weights, 0) == 65536, "the owner holds the block");
        led.free_block(b);
        check(!b.live && b.ptr == nullptr, "free_block zeroes the block");
        check(led.bytes(Owner::weights, 0) == 0, "the bytes went back");

        Block h;
        check(led.alloc(Where::host_pageable, kNoDevice, 4096, tag(Owner::other), &h), "alloc pageable host block");
        check(fake.registered(h.ptr) == false, "pageable is not registered");
        led.free_block(h);

        Block hp;
        check(led.alloc(Where::host_pinned, kNoDevice, 4096, tag(Owner::other), &hp), "alloc pinned host block");
        led.free_block(hp);
        check(fake.live_count() == 0, "every block of this shape gave its bytes back");
    }

    {   // the fake backend's register path (MEM-1's engine-owned host buffers are registered, not re-allocated)
        Block b;
        check(led.alloc(Where::host_pageable, kNoDevice, 4096, tag(Owner::other), &b), "alloc");
        // the ledger's alloc allocates; register_host is the backend's own primitive, checked directly
        check(fake.register_host(b.ptr, 4096) == BackendError::ok, "register_host pins it");
        check(fake.registered(b.ptr), "the flag is set");
        check(fake.unregister_host(b.ptr) == BackendError::ok, "unregister_host unpins it");
        check(!fake.registered(b.ptr), "the flag is cleared");
        check(fake.register_host(nullptr, 16) == BackendError::invalid_argument, "register refuses null");
        led.free_block(b);
    }

    {   // mem_get_info through the ledger's backend (MEM-3's approximate source shape)
        size_t free_b = 0, total_b = 0;
        check(fake.mem_get_info(0, &free_b, &total_b) == BackendError::ok, "mem_get_info");
        check(total_b == (16ull << 30) && free_b == (8ull << 30), "the figures come back");
    }

    {   // the table's totals and views (MEM-2)
        Reservation r;
        led.reserve(Where::device, 0, 4096, tag(Owner::kv, 0, 11), &r);
        void* p = nullptr;
        check(led.commit(r, 0, 1024, &p), "commit");
        Table t = led.table();
        check(t.total_reserved >= 4096 && t.total_backed >= 1024, "the totals cover the views");
        bool saw_kv = false;
        for (const auto& v : t.views) {
            for (const auto& row : v.owners) {
                if (row.owner == Owner::kv && row.current == 1024) saw_kv = true;
            }
        }
        check(saw_kv, "the table shows the owner's row");
        led.release(r);
    }

    {   // lock-free reads under concurrent mutation (ARCH 2.1: `stat` reads the atomics while the mem
        // thread commits): two threads alloc/free, a reader sums bytes() the whole time
        Ledger led2(fake);
        std::atomic<bool> stop{false};
        std::thread writer_a([&] {
            for (int i = 0; i < 2000; ++i) {
                Block b;
                if (led2.alloc(Where::device, 0, 1024, tag(Owner::scratch), &b)) led2.free_block(b);
            }
        });
        std::thread writer_b([&] {
            for (int i = 0; i < 2000; ++i) {
                Block b;
                if (led2.alloc(Where::device, 0, 2048, tag(Owner::scratch), &b)) led2.free_block(b);
            }
        });
        std::thread reader([&] {
            while (!stop.load()) {
                uint64_t n = led2.bytes(Owner::scratch, 0);
                (void)n;
            }
        });
        writer_a.join();
        writer_b.join();
        stop.store(true);
        reader.join();
        check(led2.bytes(Owner::scratch, 0) == 0 && fake.live_count() == 0, "the concurrent run ended clean");
        check(led2.chunk_count() == 0 && led2.reservation_count() == 0, "no chunk or reservation leaked");
    }

    {   // the invalid arguments: bad slots, zero bytes, bad owners
        Reservation r;
        check(!led.reserve(Where::device, 99, 16, tag(Owner::kv), &r), "a device past the slots is refused");
        check(!led.reserve(Where::device, 0, 0, tag(Owner::kv), &r), "zero bytes is refused");
        check(!led.reserve(Where::device, 0, 16, tag(static_cast<Owner>(999)), &r), "an invalid owner is refused");
        check(!led.reserve(Where::device, 0, 16, tag(Owner::kv), nullptr), "a null output is refused");
        check(led.bytes(static_cast<Owner>(999), 0) == 0, "bytes() of an invalid owner is 0");
        check(led.bytes(Owner::kv, 99) == 0, "bytes() of a bad device is 0");
    }

    {   // the unified kind (Metal / APU): one pool counted once (CTX-3), its own slot space
        Reservation r;
        check(led.reserve(Where::unified, 0, 4096, tag(Owner::kv), &r), "reserve unified");
        void* p = nullptr;
        check(led.commit(r, 0, 4096, &p), "commit unified");
        check(led.bytes(Owner::kv, Where::unified, 0) == 4096, "the unified view is its own");
        check(led.backed(Where::unified, 0) == 4096, "backed counts it");
        led.release(r);
        check(fake.live_count() == 0, "given back");
    }

    {   // table() labels every kind's view (review F1): the slot bands are device/unified/host_pageable/
        // host_pinned, which is NOT the Where enum order - one committed window per kind, and each view
        // must carry its own where / dev / node and its own owner row
        Tag tu;
        tu.owner = Owner::weights;
        Reservation ru;
        check(led.reserve(Where::unified, 1, 4096, tu, &ru), "reserve unified dev 1");
        Tag tp;
        tp.owner = Owner::kv;
        tp.node = 0;
        Reservation rp;
        check(led.reserve(Where::host_pageable, kNoDevice, 4096, tp, &rp), "reserve pageable host node 0");
        Tag tn;
        tn.owner = Owner::experts;
        tn.node = 3;
        Reservation rn;
        check(led.reserve(Where::host_pinned, kNoDevice, 4096, tn, &rn), "reserve pinned host node 3");
        Tag td;
        td.owner = Owner::scratch;
        td.dev = 2;
        Reservation rd;
        check(led.reserve(Where::device, 2, 4096, td, &rd), "reserve device 2");
        void* p = nullptr;
        check(led.commit(ru, 0, 4096, &p), "commit unified");
        check(led.commit(rp, 0, 4096, &p), "commit pageable host");
        check(led.commit(rn, 0, 4096, &p), "commit pinned host");
        check(led.commit(rd, 0, 4096, &p), "commit device 2");
        Table t = led.table();
        auto view_of = [&t](Where w, int dev, int node) -> const DeviceTable* {
            for (const auto& v : t.views) {
                if (v.where != w) continue;
                bool device_like = (w == Where::device || w == Where::unified);
                if (device_like ? v.dev == dev : v.node == node) return &v;
            }
            return nullptr;
        };
        const DeviceTable* vu = view_of(Where::unified, 1, kNoNode);
        check(vu != nullptr && vu->dev == 1 && vu->node == kNoNode && vu->backed == 4096,
              "the unified slot is labelled unified, dev 1");
        const DeviceTable* vhp = view_of(Where::host_pageable, kNoDevice, 0);
        check(vhp != nullptr && vhp->dev == kNoDevice && vhp->node == 0 && vhp->backed == 4096,
              "the host_pageable slot is labelled host_pageable, node 0");
        const DeviceTable* vp = view_of(Where::host_pinned, kNoDevice, 3);
        check(vp != nullptr && vp->dev == kNoDevice && vp->node == 3 && vp->backed == 4096,
              "the host_pinned slot is labelled host_pinned, node 3");
        const DeviceTable* vd = view_of(Where::device, 2, kNoNode);
        check(vd != nullptr && vd->dev == 2 && vd->node == kNoNode && vd->backed == 4096,
              "the device slot is labelled device 2");
        auto carries = [](const DeviceTable* v, Owner o, uint64_t cur) {
            if (v == nullptr) return false;
            for (const auto& row : v->owners) {
                if (row.owner == o && row.conv == kNoConv && row.current == cur) return true;
            }
            return false;
        };
        check(carries(vu, Owner::weights, 4096), "the unified view carries the weights row");
        check(carries(vhp, Owner::kv, 4096), "the host_pageable view carries the kv row");
        check(carries(vp, Owner::experts, 4096), "the host_pinned view carries the experts row");
        check(carries(vd, Owner::scratch, 4096), "the device-2 view carries the scratch row");
        led.release(ru);
        led.release(rp);
        led.release(rn);
        led.release(rd);
        check(fake.live_count() == 0, "the four views gave their bytes back");
    }

    {   // observe-only accounting (p2-route-allocs): note_alloc / note_free count allocations the caller
        // already made - the routed wrappers in engines/qfn record through these, the backend is not called.
        // Fresh owner + slots (blas_ws dev 5, graph_pool conv 21, vision pinned node 1) so the checks are
        // absolute whatever the earlier blocks left behind.
        Tag tw;
        tw.owner = Owner::blas_ws;
        tw.dev = 5;
        check(led.note_alloc(Where::device, 5, kNoNode, 8192, tw), "note_alloc on device 5");
        check(led.bytes(Owner::blas_ws, 5) == 8192, "the noted bytes are the owner's");
        check(led.peak(Owner::blas_ws, 5) == 8192, "the noted bytes raise the peak");
        check(led.backed(Where::device, 5) == 8192, "the noted bytes count as backed");
        check(led.reserved(Where::device, 5) == 0, "reserved stays the planner's room - a note never reserves");
        check(fake.live_count() == 0, "the note never touches the backend");

        Tag tk;
        tk.owner = Owner::graph_pool;
        tk.conv = 21;
        tk.dev = 5;
        check(led.note_alloc(Where::device, 5, kNoNode, 4096, tk), "note_alloc with a conversation");
        Table tn = led.table();
        bool conv_row = false;
        for (const auto& v : tn.views) {
            if (v.where != Where::device || v.dev != 5) continue;
            for (const auto& row : v.owners) {
                if (row.owner == Owner::graph_pool && row.conv == 21 && row.current == 4096) conv_row = true;
            }
        }
        check(conv_row, "the per-conversation row carries the noted bytes");

        led.note_free(Where::device, 5, kNoNode, 8192, tw);
        check(led.bytes(Owner::blas_ws, 5) == 0, "note_free gives the owner's bytes back");
        check(led.peak(Owner::blas_ws, 5) == 8192, "the peak stays after the free");
        led.note_free(Where::device, 5, kNoNode, 4096, tk);
        check(led.bytes(Owner::graph_pool, 5) == 0, "the conversation's bytes went back too");

        // the refusals: an invalid owner, zero bytes and a slot out of the space count nothing
        Tag bad;
        bad.owner = static_cast<Owner>(999);
        check(!led.note_alloc(Where::device, 5, kNoNode, 1024, bad), "an invalid owner is refused");
        check(!led.note_alloc(Where::device, 5, kNoNode, 0, tw), "zero bytes are refused");
        check(!led.note_alloc(Where::device, 99, kNoNode, 1024, tw), "a slot outside the space is refused");
        check(led.bytes(Owner::blas_ws, 5) == 0, "the refusals counted nothing");

        // a note_free without its note_alloc cannot drive the view's backed bytes - or the owner row -
        // below zero (review F3: uncharge clamps every row it touches, not just backed)
        uint64_t before = led.backed(Where::device, 5);
        uint64_t owner_before = led.bytes(Owner::blas_ws, 5);
        led.note_free(Where::device, 5, kNoNode, 1ull << 20, tw);
        check(led.backed(Where::device, 5) == before, "an unpaired note_free is clamped, not underflowed");
        check(led.bytes(Owner::blas_ws, 5) == owner_before, "the owner row is clamped too");

        // the host kinds take their slot from the node (the route passes node 0 for a pinned buffer)
        Tag tp2;
        tp2.owner = Owner::vision;
        check(led.note_alloc(Where::host_pinned, kNoDevice, 1, 2048, tp2), "note_alloc on the pinned host view");
        check(led.bytes(Owner::vision, Where::host_pinned, 1) == 2048, "the pinned host slot is node 1");
        led.note_free(Where::host_pinned, kNoDevice, 1, 2048, tp2);
        check(led.bytes(Owner::vision, Where::host_pinned, 1) == 0, "the pinned host bytes went back");
    }

    std::printf("mem_ledger_test: %d checks OK\n", checks);
    return 0;
}