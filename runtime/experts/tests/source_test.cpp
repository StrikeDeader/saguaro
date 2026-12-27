// runtime/experts/tests/source_test.cpp - the RAM store and the drive behind one ExpertSource, on made-up experts in two
// small files: the bytes from every tier, what the ledger says, and what happens when a file is short, the memory is not
// there, a pin is refused, a reader is slow or the model stops in the middle.  No GPU.
#include "saguaro/experts/ram_evictable.hpp"
#include "saguaro/experts/ram_refill.hpp"
#include "saguaro/experts/tier_need.hpp"
#include "saguaro/experts/tiered_source.hpp"
#include "saguaro/experts/upload_ring.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <thread>

using namespace saguaro::experts;
namespace mem = saguaro::mem;

static std::atomic<int> g_bad{0}, g_checks{0};
#define CHECK(x) do { ++g_checks; if (!(x)) { ++g_bad; std::printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)

static constexpr int64_t kLayers = 4, kExperts = 24;

static uint8_t byte_of(int64_t l, int64_t e, size_t part, uint64_t i) {
    return (uint8_t) (1 + (l * 31 + e * 7 + (int64_t) part * 101 + (int64_t) (i * 13 + i / 251)) % 255);   // never zero
}

// Layer l's experts: two parts in file 0, one in file 1; odd layers are smaller.  Offsets on no particular boundary.
static ExpertLayout make(const std::string& dir) {
    std::filesystem::create_directories(dir);
    ExpertLayout x;
    x.files = {dir + "/a.bin", dir + "/b.bin"};
    x.n_expert = kExperts;
    x.align = 64;
    std::vector<uint8_t> f[2] = {std::vector<uint8_t>(777, 0), std::vector<uint8_t>(33, 0)};
    for (int64_t l = 0; l < kLayers; ++l) {
        const uint64_t base = l % 2 == 0 ? 9001 : 5003;
        std::vector<ExpertPart> ps;
        for (size_t p = 0; p < 3; ++p) {
            std::vector<uint8_t>& o = f[p == 2 ? 1 : 0];
            ExpertPart ep{p == 2 ? 1 : 0, o.size(), base + p * 100, base + p * 100};
            for (int64_t e = 0; e < kExperts; ++e)
                for (uint64_t i = 0; i < ep.bytes; ++i) o.push_back(byte_of(l, e, p, i));
            ps.push_back(ep);
        }
        x.layers.push_back(ps);
    }
    for (int i = 0; i < 2; ++i) std::ofstream(x.files[(size_t) i], std::ios::binary).write((const char*) f[i].data(), (std::streamsize) f[i].size());
    return x;
}

static bool right(const ExpertLayout& x, int64_t l, int64_t e, const uint8_t* b) {
    for (size_t p = 0; p < 3; ++p) {
        const uint8_t* q = b + x.part_at(l, p);
        for (uint64_t i = 0; i < x.layers[(size_t) l][p].bytes; ++i)
            if (q[i] != byte_of(l, e, p, i)) return false;
    }
    return true;
}

// a driver that pins, or refuses to
class FakeBackend final : public mem::Backend {
public:
    bool refuse = false;
    std::atomic<int> pins{0};
    mem::BackendError alloc_device(int, size_t, void**) override { return mem::BackendError::unsupported; }
    mem::BackendError free_device(void*) override { return mem::BackendError::unsupported; }
    mem::BackendError alloc_host(size_t, bool, void**) override { return mem::BackendError::unsupported; }
    mem::BackendError free_host(void*) override { return mem::BackendError::unsupported; }
    mem::BackendError register_host(void*, size_t) override {
        if (refuse) return mem::BackendError::unsupported;
        ++pins;
        return mem::BackendError::ok;
    }
    mem::BackendError unregister_host(void*) override { --pins; return mem::BackendError::ok; }
    mem::BackendError mem_get_info(int, size_t*, size_t*) override { return mem::BackendError::unsupported; }
    const char* name() const override { return "fake"; }
};

struct Rig {
    FakeBackend be;
    mem::Ledger books{be};
    std::atomic<uint64_t> free{1ull << 30};
    OsHostMem hm{&be, &books, [this] { return free.load(); }};
    uint64_t noted(mem::Owner o) const {
        return books.bytes(o, mem::Where::host_pageable, mem::kNoDevice) + books.bytes(o, mem::Where::host_pinned, mem::kNoDevice);
    }
    uint64_t noted_pinned(mem::Owner o) const { return books.bytes(o, mem::Where::host_pinned, mem::kNoDevice); }
};

static std::vector<RamStore::Pair> all_ranked() {   // expert 0 of every layer first, and so on
    std::vector<RamStore::Pair> r;
    for (int32_t e = 0; e < kExperts; ++e)
        for (int32_t l = 0; l < kLayers; ++l) r.push_back({l, e});
    return r;
}

static uint64_t span(const ExpertLayout& x, int64_t l) { return (x.blob_bytes(l) + kPage - 1) / kPage * kPage; }

static void layout_checks(const ExpertLayout& x) {
    std::string err;
    std::vector<uint64_t> sizes;
    for (const std::string& f : x.files) sizes.push_back(std::filesystem::file_size(f));
    CHECK(x.check(sizes, err));
    CHECK(x.geometry().valid() && x.geometry().bytes(1) == x.blob_bytes(1));
    CHECK(x.part_at(0, 1) % 64 == 0 && x.part_at(0, 1) >= 9001);
    std::vector<uint64_t> cut = sizes;
    cut[0] -= 1;
    CHECK(!x.check(cut, err) && err.find("past the end") != std::string::npos);
    ExpertLayout y = x;
    y.layers[1][0].file = 7;
    CHECK(!y.check(sizes, err));
    y = x;
    y.layers[2][1].stride = ~uint64_t{0} / 3;   // must not wrap around
    CHECK(!y.check(sizes, err));
}

static void every_tier(const ExpertLayout& x, bool direct, bool keep = false) {
    Rig g;
    {
        TieredSource s(x, g.hm);
        std::string err;
        FileOptions f;
        f.cache_bytes = 8 * x.max_blob() + 8 * kPage;
        f.direct = direct;
        f.keep_pages = keep;
        f.pin = true;
        RamOptions r;
        r.budget = x.total_bytes() / 2;
        r.pin_bytes = r.budget / 2;
        CHECK(s.open(all_ranked(), f, r, err));
        std::printf("every_tier: reads %s\n", s.files().direct() ? "past the page cache" : "through the page cache");
        CHECK(s.ram().bytes() <= r.budget && s.ram().bytes() > r.budget * 9 / 10);
        CHECK(s.ram().pinned_bytes() > 0 && s.ram().pinned_bytes() <= r.pin_bytes);
        // every byte is in the ledger, under its owner, and it is what the plan was told
        const TierNeed need = tier_need(x, f, r, {}, 0);
        CHECK(need.host_must == s.files().bytes() && need.host_experts >= s.ram().bytes() && need.host_experts <= r.budget);
        CHECK(g.noted(mem::Owner::experts) == s.ram().bytes());
        CHECK(g.noted_pinned(mem::Owner::experts) == s.ram().pinned_bytes());
        CHECK(g.noted(mem::Owner::pinned_staging) == s.files().bytes());
        CHECK(g.noted_pinned(mem::Owner::pinned_staging) == s.files().bytes());
        for (int64_t l = 0; l < kLayers; ++l)
            for (int32_t e = 0; e + 4 <= kExperts; e += 4) {
                const int32_t ids[5] = {e, e + 1, e + 2, e + 3, e};   // one asked for twice
                Batch b;
                CHECK(s.acquire(l, ids, 5, b, err));
                for (size_t i = 0; i < b.size(); ++i) {
                    CHECK(b.ready(i) && right(x, l, ids[i], b.blobs[i].p));
                    CHECK(b.blobs[i].from == s.tier(l, ids[i]));
                }
            }
        Batch b;
        int32_t hot = 0;
        CHECK(s.acquire(0, &hot, 1, b, err) && b.blobs[0].pinned && b.blobs[0].from == Tier::Ram);
        const SourceStats st = s.stats();
        CHECK(st.ram_hits > 0 && st.reads > 0 && st.failed == 0);
        // the read path: a whole layer into the caller's memory
        std::vector<std::vector<uint8_t>> own((size_t) kExperts, std::vector<uint8_t>(x.blob_bytes(3)));
        std::vector<int32_t> l3((size_t) kExperts, 3), es;
        std::vector<uint8_t*> dst;
        for (int32_t e = 0; e < kExperts; ++e) es.push_back(e), dst.push_back(own[(size_t) e].data());
        CHECK(s.copy_many(l3.data(), es.data(), dst.data(), dst.size(), err));
        for (int32_t e = 0; e < kExperts; ++e) CHECK(right(x, 3, e, dst[(size_t) e]));
        int32_t none = (int32_t) kExperts;
        CHECK(!s.acquire(0, &none, 1, b, err));
        b.release();
    }
    CHECK(g.noted(mem::Owner::experts) == 0 && g.noted(mem::Owner::pinned_staging) == 0);
    CHECK(g.be.pins == 0);
}

static void cache_rules(const ExpertLayout& x) {
    Rig g;
    TieredSource s(x, g.hm);
    std::string err;
    FileOptions f;
    f.cache_bytes = 4 * ((x.max_blob() + kPage - 1) / kPage * kPage);
    f.wait_ms = 30;
    CHECK(s.open({}, f, {}, err));
    CHECK(s.files().slots() == 4);
    const int32_t five[5] = {0, 1, 2, 3, 4};
    Batch a, b;
    CHECK(!s.acquire(0, five, 5, a, err) && err.find("holds 4") != std::string::npos);
    CHECK(s.acquire(0, five, 4, a, err));
    CHECK(!s.acquire(1, five, 1, b, err) && err.find("stayed in use") != std::string::npos);   // held: never overwritten
    for (size_t i = 0; i < 4; ++i) CHECK(right(x, 0, five[i], a.blobs[i].p));
    a.release();
    CHECK(s.acquire(1, five, 1, b, err) && right(x, 1, 0, b.blobs[0].p));
    b.release();
    // read ahead, then used: one read, not two
    const uint64_t before = s.stats().reads;
    const int32_t next = 9;
    s.prefetch(2, &next, 1);
    for (int i = 0; i < 2000 && s.stats().reads == before; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(s.acquire(2, &next, 1, b, err) && right(x, 2, 9, b.blobs[0].p));
    CHECK(s.stats().reads == before + 1 && s.stats().ahead_used == 1);
    // guesses leave the cache to the requests
    const int32_t many[6] = {10, 11, 12, 13, 14, 15};
    s.prefetch(3, many, 6);
    CHECK(s.stats().ahead <= 2);
}

static void short_file(const std::string& dir) {
    ExpertLayout x = make(dir);
    Rig g;
    std::string err;
    {
        TieredSource s(x, g.hm);
        FileOptions f;
        f.cache_bytes = 4 * x.max_blob() + 4 * kPage;
        CHECK(s.open({}, f, {}, err));
        // the file shrinks under the running model: the last experts' bytes are gone
        std::filesystem::resize_file(x.files[1], std::filesystem::file_size(x.files[1]) - 20000);
        const int32_t ids[2] = {0, (int32_t) kExperts - 1};
        Batch b;
        CHECK(!s.acquire(kLayers - 1, ids, 2, b, err));
        CHECK(err.find("expert 23 of layer 3") != std::string::npos && err.find("too early") != std::string::npos);
        CHECK(s.acquire(kLayers - 1, ids, 1, b, err) && right(x, kLayers - 1, 0, b.blobs[0].p));   // the others are served
        CHECK(s.stats().failed > 0);
    }
    TieredSource s(x, g.hm);
    FileOptions f;
    f.cache_bytes = x.max_blob() * 4;
    CHECK(!s.open({}, f, {}, err) && err.find("past the end") != std::string::npos);
    CHECK(g.noted(mem::Owner::experts) == 0 && g.noted(mem::Owner::pinned_staging) == 0);
}

static void needs(const ExpertLayout& x) {
    FileOptions f;
    f.cache_bytes = 5 * file_slot_bytes(x) + 1;
    RamOptions r;
    r.budget = ~uint64_t{0};
    UploadOptions u;
    u.slots = 3, u.slot_bytes = 100;
    const TierNeed n = tier_need(x, f, r, u, 16);
    CHECK(n.host_must == (5 + 16) * file_slot_bytes(x) && n.card_ring == 300);
    uint64_t all = 0;
    for (int64_t l = 0; l < kLayers; ++l) all += (uint64_t) kExperts * span(x, l);
    CHECK(n.host_experts == all);
    // the experts take what the conversations and the tier's own staging leave, never more
    const uint64_t gib = 1ull << 30;
    CHECK(expert_ram_budget(100 * gib, 64 * gib, 20 * gib, 4 * gib, n) == 40 * gib - n.host_must - (256ull << 20));
    CHECK(expert_ram_budget(10 * gib, 64 * gib, 20 * gib, 4 * gib, n) == 10 * gib);
    CHECK(expert_ram_budget(10 * gib, 20 * gib, 20 * gib, 4 * gib, n) == 0);
}

static void no_memory(const ExpertLayout& x) {
    std::string err;
    FileOptions f;
    f.cache_bytes = 4 * x.max_blob() + 4 * kPage;
    RamOptions r;
    r.budget = 1ull << 30;
    r.pin_bytes = 1ull << 30;
    {
        Rig g;
        g.free = x.total_bytes() / 2;   // half of the experts at most
        TieredSource s(x, g.hm);
        CHECK(s.open(all_ranked(), f, r, err));
        CHECK(s.ram().count() > 0 && s.ram().bytes() <= x.total_bytes() / 2 && !s.ram().note().empty());
        CHECK(s.tier(0, 0) == Tier::Ram && s.tier(0, kExperts - 1) == Tier::File);   // the hottest are the ones kept
    }
    {
        Rig g;
        g.free = f.cache_bytes / 2;
        TieredSource s(x, g.hm);
        CHECK(!s.open(all_ranked(), f, r, err) && err.find("no RAM") != std::string::npos);
        CHECK(g.noted(mem::Owner::pinned_staging) == 0);
    }
    {
        Rig g;
        g.be.refuse = true;
        TieredSource s(x, g.hm);
        CHECK(s.open(all_ranked(), f, r, err));
        CHECK(s.ram().pinned_bytes() == 0 && s.ram().note().find("refused") != std::string::npos);
        Batch b;
        const int32_t e = 1;
        CHECK(s.acquire(1, &e, 1, b, err) && !b.blobs[0].pinned && right(x, 1, 1, b.blobs[0].p));
    }
}

static void stops(const ExpertLayout& x) {
    Rig g;
    std::string err;
    {   // a load that is stopped keeps nothing
        RamStore store(x, g.hm);
        std::atomic<bool> stop{false};
        std::atomic<int> reads{0};
        RamOptions r;
        r.budget = 1ull << 30;
        const bool ok = store.load(all_ranked(), r, [&](const int32_t*, const int32_t*, uint8_t* const*, size_t, std::string&) {
            if (++reads == 3) stop = true;
            return true;
        }, stop, err);
        CHECK(!ok && err == "stopped" && store.count() == 0 && store.find(0, 0) == nullptr);
        CHECK(g.noted(mem::Owner::experts) == 0);
        stop = false;   // and so does one whose read fails
        CHECK(!store.load(all_ranked(), r, [](const int32_t*, const int32_t*, uint8_t* const*, size_t, std::string& e) {
            e = "bad sector";
            return false;
        }, stop, err) && err == "bad sector");
        CHECK(g.noted(mem::Owner::experts) == 0);
    }
    TieredSource s(x, g.hm);
    FileOptions f;
    f.cache_bytes = 2 * x.max_blob() + 2 * kPage;
    CHECK(s.open({}, f, {}, err));
    const int32_t two[2] = {0, 1};
    Batch held;
    CHECK(s.acquire(0, two, 2, held, err));
    std::string werr;
    std::atomic<bool> back{false};
    std::thread t([&] {   // waits for a slot; the stop ends the wait
        Batch b;
        CHECK(!s.acquire(1, two, 1, b, werr));
        back = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!back);
    s.stop();
    t.join();
    CHECK(werr == "stopped");
    CHECK(right(x, 0, 1, held.blobs[1].p));   // what a reader holds stays good
    held.release();
    CHECK(!s.acquire(0, two, 1, held, err) && err == "stopped");
}

static void give_and_take(const ExpertLayout& x) {
    Rig g;
    TieredSource s(x, g.hm);
    std::string err;
    FileOptions f;
    f.cache_bytes = 8 * x.max_blob() + 8 * kPage;
    RamOptions r;
    r.budget = 1ull << 30;
    r.pin_bytes = 10 * span(x, 0);
    r.quiet_ms = 60;
    CHECK(s.open(all_ranked(), f, r, err));
    const uint64_t full = s.ram().bytes(), staging = g.noted(mem::Owner::pinned_staging);
    CHECK(s.ram().count() == kLayers * kExperts);
    // the coldest go first, the pinned never
    const uint64_t gave = s.give_way(3 * span(x, 0));
    CHECK(gave >= 3 * span(x, 0) && s.ram().bytes() == full - gave);
    CHECK(g.noted(mem::Owner::experts) == full - gave);
    CHECK(s.tier(kLayers - 1, kExperts - 1) == Tier::File && s.tier(0, 0) == Tier::Ram);
    Batch b;
    int32_t cold = (int32_t) kExperts - 1;
    CHECK(s.acquire(kLayers - 1, &cold, 1, b, err) && b.blobs[0].from == Tier::File && right(x, kLayers - 1, cold, b.blobs[0].p));
    b.release();
    // a reader in the way: nothing goes back and its bytes stay; the next call gives them
    int32_t e = 15;
    CHECK(s.acquire(2, &e, 1, b, err) && b.blobs[0].from == Tier::Ram);
    CHECK(s.give_way(s.can_give()) == 0);
    CHECK(right(x, 2, e, b.blobs[0].p) && g.noted(mem::Owner::experts) == full - gave);
    b.release();
    const uint64_t can = s.can_give(), more = s.give_way(1);
    CHECK(more == can && s.can_give() == 0);
    CHECK(s.ram().bytes() == s.ram().pinned_bytes() && g.noted(mem::Owner::experts) == s.ram().bytes());
    // and all of it comes back, the hottest first
    CHECK(s.take_back(2 * span(x, 0), err) > 0 && s.tier(kLayers - 1, kExperts - 1) == Tier::File);
    g.free = 0;
    CHECK(s.take_back(~uint64_t{0} / 2, err) == 0 && err.find("not there") != std::string::npos);
    g.free = 1ull << 30;
    (void) s.take_back(~uint64_t{0} / 2, err);
    CHECK(s.ram().bytes() == full && g.noted(mem::Owner::experts) == full && g.noted(mem::Owner::pinned_staging) == staging);
    for (int64_t l = 0; l < kLayers; ++l)
        for (int32_t q = 0; q < kExperts; ++q) {
            CHECK(s.acquire(l, &q, 1, b, err) && b.blobs[0].from == Tier::Ram && right(x, l, q, b.blobs[0].p));
            b.release();
        }
}

// a give-way that a reader outlasted: its pages are not forgotten (QFN's a2cbe24f10)
static void left_behind(const ExpertLayout& x) {
    Rig g;
    TieredSource s(x, g.hm);
    std::string err;
    FileOptions f;
    f.cache_bytes = 8 * x.max_blob() + 8 * kPage;
    RamOptions r;
    r.budget = 1ull << 30;
    r.quiet_ms = 150;
    CHECK(s.open(all_ranked(), f, r, err));
    const uint64_t full = s.ram().bytes();
    const int64_t l = kLayers - 1;
    const int32_t last = (int32_t) kExperts - 1, first = 0;
    Batch a, b, c;
    // the memory is free again before the next give-way: served from RAM again, without a read or room for one
    CHECK(s.acquire(l, &last, 1, a, err) && s.give_way(1) == 0 && s.tier(l, last) == Tier::File);
    CHECK(s.ram().bytes() < full && g.noted(mem::Owner::experts) == full);
    CHECK(s.take_back(0, err) == 0 && s.ram().bytes() == full && s.tier(l, last) == Tier::Ram);
    CHECK(right(x, l, last, a.blobs[0].p));
    // a later reader elsewhere does not keep back what the earlier one has left
    CHECK(s.give_way(1) == 0);
    CHECK(s.acquire(0, &first, 1, b, err));
    a.release();
    const uint64_t one = s.give_way(1);
    CHECK(one == span(x, l) && g.noted(mem::Owner::experts) == full - one);
    CHECK(s.give_way(1) == 0);   // the next expert has the later reader's epoch before it
    b.release();
    CHECK(s.take_back(~uint64_t{0} / 2, err) == one && s.ram().bytes() == full);
    // a swap while the pages wait: the place then belongs to the other expert and must not be served as it is
    CHECK(s.acquire(l, &last, 1, a, err) && s.give_way(1) == 0);
    std::thread t([&] { std::this_thread::sleep_for(std::chrono::milliseconds(5)); a.release(); });
    const bool swapped = s.ram().replace({(int32_t) l, 0}, {(int32_t) l, last}, nullptr, err);
    t.join();
    CHECK(swapped && s.tier(l, last) == Tier::Ram && s.tier(l, 0) == Tier::File);
    CHECK(s.take_back(0, err) == 0 && s.ram().bytes() == full);
    for (int32_t e : {first, last}) {
        CHECK(s.acquire(l, &e, 1, c, err) && c.blobs[0].from == Tier::Ram && right(x, l, e, c.blobs[0].p));
        c.release();
    }
}

// a take-back whose read fails holds pages with nothing in them: the next give-way frees them
static void failed_take_back(const ExpertLayout& x) {
    Rig g;
    RamStore s(x, g.hm);
    std::string err;
    std::atomic<bool> stop{false}, broken{false};
    RamOptions r;
    r.budget = 1ull << 30;
    CHECK(s.load(all_ranked(), r, [&](const int32_t*, const int32_t*, uint8_t* const*, size_t, std::string& e) {
        if (broken) e = "broken";
        return !broken;
    }, stop, err));
    const uint64_t full = s.bytes(), can = s.can_give();
    const uint64_t one = s.give_way(1);
    CHECK(one > 0 && can == full && s.can_give() == full - one);
    broken = true;
    (void) s.take_back(one, err);
    CHECK(err == "broken" && s.bytes() == full - one && g.noted(mem::Owner::experts) == full && s.can_give() == full);
    CHECK(s.give_way(1) == one && s.bytes() == full - one && g.noted(mem::Owner::experts) == full - one);
    broken = false;
    CHECK(s.take_back(one, err) == one && s.bytes() == full);
}

// A store's fence leaves the global one alone: threads that marked it end, and every slot of the global table is still
// one thread's alone.  A nested mark on it holds a give-way until both are gone.
static void own_fence() {
    using reader_fence::Mark;
    using reader_fence::ReaderFence;
    {
        ReaderFence own;
        for (int i = 0; i < 4; ++i) std::thread([&] { Mark m = own.enter(); CHECK(m.held()); }).join();
        CHECK(own.wait_quiet(own.open_epoch(), 0));
        Mark a = own.enter(), b = own.enter();
        const uint64_t e = own.open_epoch();
        CHECK(a.held() && b.held() && !own.wait_quiet(e, 0));
        a = Mark();
        CHECK(!own.wait_quiet(e, 0));
        std::thread([m = std::move(b)]() mutable { m = Mark(); }).join();   // released on another thread
        CHECK(own.wait_quiet(e, 0));
        std::vector<Mark> many;   // past the table: the overflow counter
        for (int i = 0; i < ReaderFence::kSlots + 3; ++i) many.push_back(own.enter());
        CHECK(!own.wait_quiet(own.open_epoch(), 0));
        many.clear();
        CHECK(own.wait_quiet(own.open_epoch(), 0));
    }
    {   // a thread that outlives a store's fence
        auto own = std::make_unique<ReaderFence>();
        std::atomic<int> at{0};
        std::thread t([&] {
            { Mark m = own->enter(); }
            at = 1;
            while (at != 2) std::this_thread::yield();
            Mark m = reader_fence::global().enter();
            CHECK(m.held());
        });
        while (at != 1) std::this_thread::yield();
        own.reset();
        at = 2;
        t.join();
    }
    // readers of the global fence side by side, one leaving at a time: the rest are still waited for
    ReaderFence& g = reader_fence::global();
    constexpr int kReaders = 8;
    std::atomic<int> in{0}, leave{0};
    std::vector<std::thread> th;
    for (int i = 0; i < kReaders; ++i)
        th.emplace_back([&, i] {
            Mark m = g.enter();
            ++in;
            while (leave <= i) std::this_thread::yield();
            m = Mark();
            --in;
            while (leave <= kReaders) std::this_thread::yield();   // (its slot is not free yet)
        });
    while (in != kReaders) std::this_thread::yield();
    const uint64_t e = g.open_epoch();
    for (int i = 0; i < kReaders; ++i) {
        CHECK(!g.wait_quiet(e, 0));
        leave = i + 1;
        while (in != kReaders - 1 - i) std::this_thread::yield();
    }
    CHECK(g.wait_quiet(e, 0));
    leave = kReaders + 1;
    for (std::thread& t : th) t.join();
}

// A take_back() that runs in the middle of a swap (`late` false: over before the swap has read its expert; true: still
// reading when the swap ends): every expert keeps one place, with its own bytes in it.
static void take_back_in_a_swap(const ExpertLayout& x) {
    for (const bool late : {false, true}) {
        Rig g;
        FileTier files(x, g.hm);
        RamStore s(x, g.hm);
        std::string err;
        FileOptions f;
        f.cache_bytes = 4 * x.max_blob() + 4 * kPage;
        CHECK(files.open(f, err));
        const uint64_t all = ~uint64_t{0} / 2;
        const std::thread::id me = std::this_thread::get_id();
        std::atomic<bool> stop{false}, hook{false}, armed{false}, reading{false}, over{false}, done{false};
        std::thread taker;
        RamOptions r;
        r.budget = 1ull << 30;
        r.threads = 1;
        r.quiet_ms = 5;
        CHECK(s.load(all_ranked(), r, [&](const int32_t* l, const int32_t* e, uint8_t* const* d, size_t n, std::string& w) {
            if (hook.exchange(false)) {   // the swap's own read
                taker = std::thread([&] { std::string te; (void) s.take_back(all, te); done = true; });
                while (!done && !(late && reading)) std::this_thread::yield();
            } else if (armed && late && std::this_thread::get_id() != me) {
                reading = true;
                while (!over) std::this_thread::yield();
            }
            return files.read(l, e, d, n, w);
        }, stop, err));
        const RamStore::Pair cold = all_ranked().back(), hot = {cold.first, 0};
        CHECK(s.give_way(1) > 0 && s.find(cold.first, cold.second) == nullptr);
        hook = armed = true;
        CHECK(s.replace(hot, cold, nullptr, err));
        over = true;
        taker.join();
        armed = false;
        auto whole = [&] {
            CHECK(s.count() == kLayers * kExperts && g.noted(mem::Owner::experts) == s.bytes());
            for (int32_t l = 0; l < kLayers; ++l)
                for (int32_t e = 0; e < kExperts; ++e) {
                    const uint8_t* p = s.find(l, e);
                    CHECK(p != nullptr && right(x, l, e, p));
                }
        };
        (void) s.take_back(all, err);
        whole();
        {   // a give-way that a reader outlasts: the hidden bytes are served again as they are
            const reader_fence::AsyncHold h = s.fence().hold_async();
            (void) s.give_way(3 * span(x, 0));
        }
        (void) s.take_back(all, err);
        whole();
    }
}

// What a give-way took comes back on the refill's own thread: after the calm, within the room, not past the load's size,
// and a new give-way stops it.
static void refills(const ExpertLayout& x) {
    Rig g;
    TieredSource s(x, g.hm);
    std::string err;
    FileOptions f;
    f.cache_bytes = 4 * x.max_blob() + 4 * kPage;
    RamOptions r;
    r.budget = 1ull << 30;
    CHECK(s.open(all_ranked(), f, r, err));
    const uint64_t full = s.ram().bytes(), one = span(x, 0);
    std::atomic<uint64_t> said{0};
    RefillPace pace;
    pace.calm = std::chrono::milliseconds(40);
    pace.step = 1;
    auto until = [](const std::function<bool()>& ok) {
        for (int i = 0; i < 2000 && !ok(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return ok();
    };
    RamRefill q(s, full, pace, [&](uint64_t n, const std::string&) { said += n; });
    CHECK(!q.quiet(full, full));   // nothing was given back
    q.giving();
    const uint64_t gave = s.give_way(8 * one);
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(gave > 0 && q.quiet(s.ram().bytes(), 3 * one) && !q.quiet(s.ram().bytes(), 3 * one));   // one at a time
    CHECK(until([&] { return !q.busy(); }));
    CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(35));
    const uint64_t back = s.ram().bytes() - (full - gave);
    CHECK(back > 0 && back <= 3 * one && until([&] { return said == back; }));
    CHECK(q.quiet(s.ram().bytes(), ~uint64_t{0}) && until([&] { return !q.busy(); }) && s.ram().bytes() == full);
    CHECK(g.noted(mem::Owner::experts) == full && !q.quiet(s.ram().bytes(), full));
    // given again while it waits for the calm: it does not start until the next quiet point asks
    q.giving();
    (void) s.give_way(2 * one);
    CHECK(q.quiet(s.ram().bytes(), full));
    q.giving();
    const uint64_t low = s.ram().bytes();
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    CHECK(!q.busy() && s.ram().bytes() == low);
    // the RAM is not there after all: it ends, and the store is as it was
    g.free = 0;
    CHECK(q.quiet(s.ram().bytes(), full) && until([&] { return !q.busy(); }) && s.ram().bytes() == low);
    g.free = 1ull << 30;
    CHECK(q.quiet(s.ram().bytes(), full) && until([&] { return s.ram().bytes() == full; }));
    // many gives and asks from two threads
    std::atomic<bool> end{false};
    std::thread asker([&] { while (!end) { (void) q.quiet(s.ram().bytes(), full); std::this_thread::yield(); } });
    for (int i = 0; i < 20; ++i) {
        q.giving();
        (void) s.give_way(4 * one);
        std::this_thread::sleep_for(std::chrono::milliseconds(i % 4 == 0 ? 45 : 3));
    }
    CHECK(until([&] { return s.ram().bytes() == full; }));
    end = true;
    asker.join();
    CHECK(g.noted(mem::Owner::experts) == full);
}

static void swaps(const ExpertLayout& x) {
    Rig g;
    TieredSource s(x, g.hm);
    std::string err;
    FileOptions f;
    f.cache_bytes = 4 * x.max_blob() + 4 * kPage;
    RamOptions r;
    r.budget = 20 * span(x, 0);
    r.quiet_ms = 40;
    CHECK(s.open(all_ranked(), f, r, err));
    CHECK(s.tier(0, 1) == Tier::Ram && s.tier(2, 20) == Tier::File);
    CHECK(!s.ram().replace({0, 1}, {1, 20}, nullptr, err));   // another size
    CHECK(!s.ram().replace({0, 1}, {0, 0}, nullptr, err));    // there already
    Batch b;
    int32_t one = 1;
    CHECK(s.acquire(0, &one, 1, b, err));
    CHECK(!s.ram().replace({0, 1}, {2, 20}, nullptr, err) && s.tier(0, 1) == Tier::Ram);   // a reader is in it
    CHECK(right(x, 0, 1, b.blobs[0].p));
    b.release();
    CHECK(s.ram().replace({0, 1}, {2, 20}, nullptr, err));
    int32_t e = 20;
    CHECK(s.tier(0, 1) == Tier::File && s.acquire(2, &e, 1, b, err) && b.blobs[0].from == Tier::Ram && right(x, 2, 20, b.blobs[0].p));
    b.release();
    // an expert that was given back comes in by a swap: its old place is then the other one's
    const uint64_t full = s.ram().bytes();
    (void) s.give_way(1);
    int32_t lost_l = -1, lost_e = -1;
    for (const RamStore::Pair& p : all_ranked())
        if (p.first % 2 == 0 && p != RamStore::Pair{0, 1} && s.tier(p.first, p.second) == Tier::File) { lost_l = p.first; lost_e = p.second; break; }
    if (span(x, lost_l) == span(x, 0) && s.ram().bytes() < full) {
        CHECK(s.ram().replace({0, 0}, {lost_l, lost_e}, nullptr, err));
        (void) s.take_back(~uint64_t{0} / 2, err);
        CHECK(s.ram().bytes() == full && s.tier(lost_l, lost_e) == Tier::Ram);
        int32_t zero = 0;
        for (const RamStore::Pair& p : all_ranked()) {
            CHECK(s.acquire(p.first, &p.second, 1, b, err) && right(x, p.first, p.second, b.blobs[0].p));
            b.release();
        }
        CHECK(s.acquire(0, &zero, 1, b, err));
    }
}

// a copy to a card keeps its source until it has landed: the broker's give-way waits for it
static void copy_beside_give(const ExpertLayout& x) {
    Rig g;
    TieredSource s(x, g.hm);
    std::string err;
    FileOptions f;
    f.cache_bytes = 4 * x.max_blob() + 4 * kPage;
    RamOptions r;
    r.budget = 1ull << 30;
    r.quiet_ms = 30;
    CHECK(s.open(all_ranked(), f, r, err));
    RamEvictable ram(s);
    CHECK(ram.rank() == 5 && ram.owner() == mem::Owner::experts);
    CHECK(ram.releasable(mem::Where::host_pageable, -1) == s.ram().bytes() && ram.releasable(mem::Where::device, 0) == 0);
    bool there = false;
    const CopyDone done = [&](CopyToken) { return there; };
    UploadOptions o;
    o.slots = 2, o.slot_bytes = x.max_blob();
    UploadRing ring(x.geometry(), o);
    const int32_t e = (int32_t) kExperts - 1;
    const int v = ring.request(1, e, true, done);
    Batch b;
    CHECK(v >= 0 && s.acquire(1, &e, 1, b, err));
    const uint8_t* p = b.blobs[0].p;
    ring.issued(v, std::move(b), 1);
    CHECK(ram.release(mem::Where::host_pageable, -1, 1, mem::QuietPoint::decode_step_end) == 0);
    CHECK(right(x, 1, e, p));   // the card still reads it
    there = true;
    ring.settle(done);
    CHECK(ram.release(mem::Where::host_pageable, -1, 1, mem::QuietPoint::decode_step_end) > 0);
    CHECK(ring.take(1, e, done) == v);   // and the card's own copy is served
    ram.offer(mem::Where::host_pageable, -1, 1u << 30);
    CHECK(s.ram().count() == kLayers * kExperts);
}

// readers beside give-ways, take-backs and swaps: no reader ever sees another expert's bytes or an empty page
static void busy(const ExpertLayout& x) {
    Rig g;
    TieredSource s(x, g.hm);
    std::string err;
    FileOptions f;
    f.cache_bytes = 24 * x.max_blob() + 24 * kPage;
    RamOptions r;
    r.budget = x.total_bytes() * 3 / 4;
    r.pin_bytes = 4 * span(x, 0);
    CHECK(s.open(all_ranked(), f, r, err));
    std::atomic<bool> end{false};
    std::atomic<int> wrong{0}, done{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 4; ++t)
        th.emplace_back([&, t] {
            uint32_t z = 77u + (uint32_t) t;
            while (!end) {
                int32_t ids[4];
                for (int32_t& i : ids) { z = z * 1664525u + 1013904223u; i = (int32_t) ((z >> 16) % kExperts); }
                const int64_t l = (int64_t) ((z >> 8) % kLayers);
                Batch b;
                std::string e;
                if (!s.acquire(l, ids, 4, b, e)) { ++wrong; continue; }
                for (int i = 0; i < 4; ++i) wrong += !right(x, l, ids[i], b.blobs[(size_t) i].p);
                ++done;
            }
        });
    uint64_t gave = 0;
    int swapped = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1500); ++i) {
        gave += s.give_way(8 * span(x, 0));
        std::string e;
        for (int32_t q = 0; q < kExperts; ++q)
            if (s.tier(2, q) == Tier::File && s.tier(0, (i + 3) % kExperts) == Tier::Ram) {
                swapped += s.ram().replace({0, (int32_t) ((i + 3) % kExperts)}, {2, q}, nullptr, e);
                break;
            }
        (void) s.take_back(6 * span(x, 0), e);
    }
    end = true;
    for (std::thread& t : th) t.join();
    CHECK(wrong == 0 && done > 0 && gave > 0 && swapped > 0);
    (void) s.take_back(~uint64_t{0} / 2, err);
    CHECK(g.noted(mem::Owner::experts) == s.ram().bytes());
}

int main() {
    // Each run gets its own folder below EXPERTS_TEST_DIR and removes it at the end: two runs at once from one
    // build no longer destroy each other's files (PLAN-experts-tier-review-143 step 6).  The clock's nanoseconds
    // plus this process's counter name the folder; a collision would need two runs in the same nanosecond.
    static std::atomic<uint64_t> runs{0};
    const std::string dir = std::string(EXPERTS_TEST_DIR) + "/run-" +
                            std::to_string((uint64_t) std::chrono::steady_clock::now().time_since_epoch().count()) +
                            "-" + std::to_string(++runs);
    const ExpertLayout x = make(dir);
    layout_checks(x);
    needs(x);
    every_tier(x, true);
    every_tier(x, false);
    every_tier(x, true, true);
    cache_rules(x);
    short_file(dir + "/short");
    no_memory(x);
    stops(x);
    give_and_take(x);
    left_behind(x);
    failed_take_back(x);
    own_fence();
    refills(x);
    take_back_in_a_swap(x);
    swaps(x);
    copy_beside_give(x);
    busy(x);
    std::filesystem::remove_all(dir);
    std::printf("experts_source_test: %d checks, %d failed\n", g_checks.load(), g_bad.load());
    return g_bad == 0 ? 0 : 1;
}
