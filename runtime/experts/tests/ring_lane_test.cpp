// runtime/experts/tests/ring_lane_test.cpp - the upload ring's and the stream ring's bookkeeping, the CPU lane's plan and
// its row split, against a made-up card whose copies land when the test says so.  No GPU.
#include "saguaro/experts/cpu_lane.hpp"
#include "saguaro/experts/ram_evictable.hpp"
#include "saguaro/experts/upload_ring.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <thread>

using namespace saguaro::experts;

static std::atomic<int> g_bad{0}, g_checks{0};
#define CHECK(x) do { ++g_checks; if (!(x)) { ++g_bad; std::printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)

static Geometry geo(int64_t l, int64_t e) { return Geometry{l, e, std::vector<uint64_t>((size_t) l, 1000)}; }

static void upload_ring() {
    std::set<CopyToken> landed;
    const CopyDone done = [&](CopyToken t) { return landed.count(t) != 0; };
    UploadOptions o;
    o.slots = 2, o.slot_bytes = 1000, o.depth = 2, o.budget = 2;
    UploadRing r(geo(3, 8), o);
    CHECK(r.bytes() == 2000);
    const int a = r.request(0, 1, false, done);
    CHECK(a >= 0 && r.request(0, 1, false, done) == -1);        // on its way: not twice
    CHECK(r.take(0, 1, done) == -1);                            // booked only
    r.issued(a, Batch{}, 11);
    CHECK(r.take(0, 1, done) == -1 && r.stats().late == 2);
    landed.insert(11);
    CHECK(r.take(0, 1, done) == a && r.stats().hits == 1);
    const int b = r.request(1, 2, true, done);
    CHECK(b >= 0 && b != a);
    CHECK(r.request(1, 3, true, done) == -1 && r.stats().over_budget == 1);
    r.issued(b, Batch{}, 12);
    r.step_done();
    CHECK(r.request(1, 3, true, done) == -1 && r.stats().full == 1);   // a step may still read the one, the other flies
    r.step_done();
    // both slots are old enough, only a's copy has landed
    const int c = r.request(1, 3, true, done);
    CHECK(c == a && r.take(0, 1, done) == -1);
    r.failed(c);
    CHECK(r.request(1, 3, true, done) == c);                    // free again at once
    r.issued(c, Batch{}, 13);
    landed.insert(12);
    CHECK(r.take(1, 2, done) == b && r.stats().guess_hits == 1);
    // the residency takes an expert over: not served, not copied, its slot not reused under a reader
    r.hold(1, 2);
    CHECK(r.take(1, 2, done) == -1 && r.request(1, 2, false, done) == -1);
    r.step_done();
    CHECK(r.request(2, 0, false, done) == -1);
    r.unhold(1, 2);
    r.step_done();
    CHECK(r.request(1, 2, false, done) == b);
    r.issued(b, Batch{}, 14);
    landed.insert(13);
    r.step_done(); r.step_done(); r.step_done();
    CHECK(r.request(2, 5, false, done) == c && r.stats().wasted == 1);   // 13 was never used
    CHECK(r.request(9, 0, false, done) == -1 && r.request(0, 8, false, done) == -1);
    // copied only once it is missed again
    o.admit = 2;
    UploadRing q(geo(1, 4), o);
    CHECK(q.request(0, 0, false, done) == -1 && q.request(0, 0, false, done) >= 0);
    CHECK(q.request(0, 1, true, done) >= 0);
    // an expert larger than a slot is refused, not cut
    o.slot_bytes = 999;
    UploadRing small(geo(1, 4), o);
    CHECK(small.request(0, 0, true, done) == -1);
}

// readers fill, one thread issues, the card copies with a delay: every job's bytes arrive, no buffer is written early
static void stream_ring() {
    StreamRing r(4);
    std::vector<std::atomic<int>> buf(4);
    std::atomic<uint64_t> landed{0};
    std::atomic<int> early{0};
    std::atomic<uint32_t> open{0};
    std::atomic<bool> end{false};
    std::vector<std::thread> th;
    for (int t = 0; t < 3; ++t)
        th.emplace_back([&] {
            uint32_t seen = 0;
            while (!end) {
                const uint32_t g = open.load();
                if (g == seen) { std::this_thread::yield(); continue; }
                int got = 0;
                for (int j; (j = r.claim(g, 2, got)) >= 0;)
                    for (int i = j; i < j + got; ++i) {
                        CopyToken before = 0;
                        if (!r.wait_buffer(i, before)) return;
                        while (landed.load() < before) std::this_thread::yield();
                        buf[(size_t) r.buffer(i)] = (int) g * 1000 + i;
                        r.filled(i);
                    }
                seen = g;
            }
        });
    std::vector<int> got;
    uint64_t token = 0;
    std::vector<std::pair<uint64_t, int>> flying;   // token, buffer: read when it lands
    for (int layer = 0; layer < 20; ++layer) {
        const int n = layer % 3 == 0 ? 3 : 30;
        const uint32_t g = r.start(n);
        CHECK(g != 0);
        open = g;
        for (int j = 0; j < n; ++j) {
            CHECK(r.wait_filled(j));
            flying.push_back({++token, r.buffer(j)});
            const int want = (int) g * 1000 + j;
            if (j % 2 == 0 || j == n - 1)   // the card is behind by a copy now and then
                for (const auto& f : flying) {
                    const int have = buf[(size_t) f.second];
                    early += f.first == token && have != want;
                    landed = f.first;
                }
            if (landed == token) flying.clear();
            r.issued(j, token);
        }
    }
    CHECK(early == 0);
    CHECK(r.start(5) != 0);
    CHECK(r.start(5) == 0);   // the last layer is not issued yet
    std::atomic<bool> woke{false};
    std::thread w([&] { woke = !r.wait_filled(4); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    r.stop();
    w.join();
    CHECK(woke);
    end = true;
    for (std::thread& t : th) t.join();
}

static void queue() {
    WorkQueue q;
    CHECK(q.open(70000) == 0 && q.open(-1) == 0);
    std::atomic<int> taken{0};
    for (int round = 0; round < 200; ++round) {
        std::vector<std::atomic<int>> hit(50);
        const uint32_t e = q.open(50);
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t)
            th.emplace_back([&] {
                int n = 0;
                for (int j; (j = q.claim(e, 3, n)) >= 0;)
                    for (int i = j; i < j + n; ++i) ++hit[(size_t) i], ++taken;
                CHECK(q.claim(e - 1, 1, n) == -1);   // a thread late from the last batch
            });
        for (std::thread& t : th) t.join();
        for (auto& h : hit) if (h != 1) ++g_bad;
    }
    CHECK(taken == 200 * 50);
}

static void lane_plan() {
    // two tokens of four picks; token 0 repeats a pick
    const int32_t ids[8] = {3, 5, 3, 7, 5, 6, 1, 7};
    LaneShare share;
    share.fixed_256 = 128, share.max_upload = 8;
    LayerPlan p;
    const auto slot = [](int32_t e) { return e == 7 ? 2 : -1; };
    CHECK(plan_layer(ids, 2, 4, 8, slot, [](int32_t) { return true; }, share, p));
    CHECK(p.zero == std::vector<int32_t>{2});
    CHECK(p.hits.size() == 1 && p.hits[0].slot == 2 && p.hits[0].entries == (std::vector<int32_t>{3, 7}));
    CHECK(p.upload.size() == 2 && p.upload[0].expert == 6 && p.upload[1].expert == 1);
    CHECK(p.cpu.size() == 2 && p.cpu[1].expert == 5 && p.cpu[1].entries == (std::vector<int32_t>{1, 4}));
    CHECK(plan_layer(ids, 2, 4, 8, slot, [](int32_t e) { return e != 6; }, share, p) && p.upload.size() == 1 && p.cpu.size() == 3);
    share.max_upload = 0;
    CHECK(plan_layer(ids, 2, 4, 8, slot, [](int32_t) { return true; }, share, p) && p.upload.empty() && p.cpu.size() == 4);
    CHECK(!plan_layer(ids, 2, 4, 7, slot, [](int32_t) { return true; }, share, p) && p.cpu.empty());
    // every entry in one place, whatever the routing
    uint32_t z = 5;
    for (int round = 0; round < 500; ++round) {
        int32_t r[40];
        for (int32_t& i : r) { z = z * 1664525u + 1013904223u; i = (int32_t) ((z >> 16) % 24); }
        share.max_upload = round % 5, share.fixed_256 = round % 257;
        CHECK(plan_layer(r, 4, 10, 24, [](int32_t e) { return e % 3 == 0 ? e : -1; }, [](int32_t e) { return e % 2 == 0; }, share, p));
        std::vector<int> seen(40, 0);
        for (int32_t i : p.zero) ++seen[(size_t) i];
        for (const auto* v : {&p.hits, &p.upload, &p.cpu})
            for (const RoutedExpert& e : *v)
                for (int32_t i : e.entries) seen[(size_t) i] += r[i] == e.expert ? 1 : 100;
        CHECK(seen == std::vector<int>(40, 1));
    }
}

static void rows() {
    for (int jobs : {0, 1, 3, 17})
        for (int n : {1, 7, 640, 2561})
            for (int unit : {1, 4, 16})
                for (const std::vector<int>& th : {std::vector<int>{1}, {20}, {10, 9}, {10, 0}, {}}) {
                    const RowSplit s(jobs, n, unit, th);
                    std::vector<int> hit((size_t) (jobs * n), 0);
                    bool ok = true;
                    for (int k = 0; k < s.nodes(); ++k)
                        for (int t = 0; t < s.tasks(k); ++t) {
                            int pieces = 0;
                            s.run(k, t, [&](int j, int a, int b) {
                                ++pieces;
                                ok = ok && a < b && a % unit == 0 && a >= s.row_begin(k) && b <= s.row_end(k);
                                for (int i = a; i < b; ++i) ++hit[(size_t) (j * n + i)];
                            });
                            ok = ok && pieces > 0;
                        }
                    for (int h : hit) ok = ok && h == 1;
                    CHECK(ok);
                }
    const RowSplit s(8, 640, 1, {10, 10});
    CHECK(s.tasks(0) == 30 && s.row_end(0) == 320 && s.row_begin(1) == 320);
}

int main() {
    upload_ring();
    stream_ring();
    queue();
    lane_plan();
    rows();
    std::printf("experts_ring_lane_test: %d checks, %d failed\n", g_checks.load(), g_bad.load());
    return g_bad == 0 ? 0 : 1;
}
