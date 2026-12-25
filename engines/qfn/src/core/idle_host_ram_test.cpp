// The host RAM that grew with every answer (1.4.0-rc2's ledger, "other"), reproduced on the CPU with RssAnon:
// the turn captures each slot kept after their save, and a layer split's checkpoint parts kept by glibc's heaps.
// Each part runs the old way beside the engine's own classes.
#include "saguaro_qfn/core/idle_host_ram.hpp"
#include "saguaro_qfn/core/session_dir.hpp"
#include "saguaro_qfn/program/slot_grid.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
void check(bool ok, const char* label) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr size_t MI = 1u << 20;
size_t grown(size_t from) { const size_t r = anon_resident_bytes(); return r > from ? (r - from) / MI : 0; }

// a finished answer's whole capture: 32 MiB of K/V and a 2 MiB running state, through the engine's own capture
constexpr size_t kTokens = 4096, kPart = 16 * MI;
std::shared_ptr<SessionLogTurn> capture(int conv) {
    SavedConversation meta;
    meta.live.ids.assign(kTokens, 100 + conv);
    meta.live.gdn.assign(2 * MI, (uint8_t) (conv + 1));
    for (size_t i = 0; i < meta.geometry.size(); ++i) meta.geometry[i] = int64_t(3 + i);
    meta.layer_hi = 48;
    SessionKvSource s;
    s.format = 2; s.cells = kTokens; s.heads = 1; s.head_dim = 8; s.page_size = 4;
    s.sizes = {kPart, kPart, 0, 0, 0};
    s.read = [conv](size_t part, size_t at, void* dst, size_t n) {
        std::memset(dst, (int) (conv * 7 + (int) part + (int) (at / MI)), n);
        return true;
    };
    auto t = std::make_shared<SessionLogTurn>();
    std::string e;
    check(session_log_capture(*t, std::move(meta), {s}, {}, nullptr, false, e), "captured");
    return t;
}

// `answers` whole saves over `slots` slots; `keep` is what the slot does with the capture beside its save
void turn_saves(const fs::path& dir, int slots, int answers,
                const std::function<void(int, const std::shared_ptr<SessionLogTurn>&)>& keep) {
    SessionDir::Options so;
    so.dir = dir.string();
    so.id = SessionFileIdentity{0x11, 0x22};
    so.min_free_bytes = 0;
    so.keep_free_bytes = 0;
    so.log = [](const std::string&) {};
    SessionDir sd(so);
    sd.open();
    for (int a = 0; a < answers; ++a) {
        SessionTurnJob j;
        j.turn = capture(a);
        j.track = std::make_shared<SessionTurnTrack>();
        j.seq = 1;
        j.label = "slot";
        keep(a % slots, j.turn);
        const auto track = j.track;
        sd.write_turn(std::move(j));
        sd.flush();
        check(track->saved_tokens.load() == (int64_t) kTokens, "the save landed");
    }
    check(sd.pending_bytes() == 0, "nothing is queued: the ledger's turn saves say 0");
}

// slots whose conversations grow, their checkpoints cut into 4 parts each made on a thread of its own, retained by
// the engine's grid rule; returns (resident MiB past the live ones, live MiB)
template<class Bytes> std::pair<size_t, size_t> checkpoint_cycle(int answers,
                                                                          const std::function<void()>& before_end = {}) {
    struct Ck { int64_t len = 0; std::vector<int32_t> ids; Bytes part[4]; };
    struct Slot { int64_t end = 0; std::vector<Ck> checks; };
    std::vector<Slot> slots(4);
    const size_t r0 = anon_resident_bytes();
    unsigned rnd = 7;
    for (int a = 0; a < answers; ++a) {
        rnd = rnd * 1103515245u + 12345u;
        Slot& s = slots[(rnd >> 16) % slots.size()];
        if (s.end > 200000) s = Slot{};
        const int64_t from = s.end;
        s.end += 9000 + (rnd >> 8) % 30000;
        std::vector<int64_t> held;
        for (const Ck& c : s.checks) held.push_back(c.len);
        std::vector<int64_t> add = strata::program::slot_grid_new(from, s.end, 16384, 6, held);
        add.push_back(s.end - 3);
        for (const int64_t len : add) {
            Ck c;
            c.len = len;
            c.ids.assign((size_t) len, 5);
            std::vector<std::thread> th;
            for (int p = 0; p < 4; ++p) th.emplace_back([&c, p] { c.part[p].resize((size_t) (17 + p % 2 * 2) * MI, 1); });
            for (std::thread& t : th) t.join();
            s.checks.push_back(std::move(c));
        }
        held.clear();
        for (const Ck& c : s.checks) held.push_back(c.len);
        std::vector<Ck> kept;
        for (const size_t i : strata::program::slot_grid_keep(held, s.end, 16384, 6)) kept.push_back(std::move(s.checks[i]));
        s.checks = std::move(kept);
    }
    size_t live = 0;
    for (const Slot& s : slots)
        for (const Ck& c : s.checks) {
            live += c.ids.capacity() * sizeof(int32_t);
            for (const Bytes& b : c.part) live += b.capacity();
        }
    const size_t rss = grown(r0);
    if (before_end) before_end();
    return {rss > live / MI ? rss - live / MI : 0, live / MI};
}
}  // namespace

int main() {
    if (anon_resident_bytes() == 0) { std::printf("idle_host_ram_test: no RssAnon here - skipped\n"); return 0; }
    const fs::path dir = fs::temp_directory_path() / ("saguaro-idle-ram-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    constexpr int kSlots = 8, kAnswers = 16;
    const size_t one = capture(0)->bytes();
    check(one >= 34 * MI, "a capture holds the whole K/V and the running state");
    (void) parked_block_pool_trim(0);

    {   // before: every slot kept its last whole capture until its next request
        const size_t r0 = anon_resident_bytes();
        std::vector<std::shared_ptr<const SessionLogTurn>> hold(kSlots);
        turn_saves(dir / "a", kSlots, kAnswers, [&](int b, const auto& t) { hold[(size_t) b] = t; });
        (void) parked_block_pool_trim(0);
        const size_t mib = grown(r0);
        std::printf("captures, a hold a slot: %zu MiB stay after every save landed\n", mib);
        check(mib + 16 >= (kSlots * one) / MI, "the old holds keep a whole conversation a slot, named nowhere");
    }
    (void) parked_block_pool_trim(0);
    {   // now: bounded in count and bytes, and gone at once when RAM is short
        TurnCaptures& tc = turn_captures();
        const size_t r0 = anon_resident_bytes();
        std::vector<uint64_t> hold(kSlots, 0);
        turn_saves(dir / "b", kSlots, kAnswers, [&](int b, const auto& t) {
            tc.drop(hold[(size_t) b]);
            hold[(size_t) b] = tc.put(t, t->bytes());
        });
        check(tc.count() <= TurnCaptures::kMaxCount && tc.bytes() <= TurnCaptures::kMaxCount * one, "bounded in count");
        (void) parked_block_pool_trim(0);
        const size_t mib = grown(r0);
        std::printf("captures, turn_captures(): %zu MiB stay, %zu MiB of them named\n", mib, tc.bytes() / MI);
        check(mib <= tc.bytes() / MI + 24, "what stays is what the ledger names");
        check(drop_landed_captures(1) >= one && tc.count() == 1 && parked_block_pool_held() == 0,
              "the hook frees what is asked, past the park pool");
        const IdleHostGiven g = give_idle_host_ram();
        check(g.captures > 0 && tc.count() == 0 && tc.bytes() == 0 && parked_block_pool_held() == 0, "all given back");
        check(grown(r0) <= 24, "and the OS has it");
        check(tc.take(hold[(kAnswers - 1) % kSlots]) == nullptr, "a park after it finds none and copies as usual");
    }
    {   // (rc2c-nits-141 A1: the budget - a small ask gives only what is needed, the rest stays)
        TurnCaptures& tc = turn_captures();
        auto p = [] { return std::shared_ptr<const void>(std::make_shared<int>(1)); };
        (void) tc.put(p(), 100);
        (void) tc.put(p(), 100);
        check(tc.count() == 2, "two landed captures");
        const IdleHostGiven g = give_idle_host_ram(100);
        check(g.captures == 100 && tc.count() == 1, "the ask is met with one capture, the other stays");
        check(g.pool == 0 && g.pre_reads == 0, "the pool and the pre-reads are not touched");
        check(give_idle_host_ram().total() == 100 && tc.count() == 0, "the rest goes on the full give");
    }
    {   // the bounds and the id rules
        TurnCaptures tc(100, 2);
        auto p = [] { return std::shared_ptr<const void>(std::make_shared<int>(1)); };
        check(tc.put(p(), 101) == 0 && tc.count() == 0, "one over the byte cap is not held");
        const uint64_t a = tc.put(p(), 60), b = tc.put(p(), 60);
        check(tc.take(a) == nullptr && tc.count() == 1 && tc.bytes() == 60, "the byte cap drops the oldest");
        const uint64_t c = tc.put(p(), 10), d = tc.put(p(), 10);
        check(tc.take(b) == nullptr && tc.count() == 2, "the count cap drops the oldest");
        check(tc.take(c) != nullptr && tc.take(c) == nullptr && tc.count() == 1, "taken once");
        tc.drop(0);
        auto writer = p();
        const uint64_t w = tc.put(writer, 30);
        check(tc.bytes() == 10, "one its writer still holds is counted there, not here");
        check(tc.drop_landed() == 10 && tc.take(d) == nullptr && tc.count() == 1, "a landed one goes, a pending one stays");
        writer.reset();   // (its save landed)
        const uint64_t x = tc.put(p(), 20);
        check(tc.drop_landed(1) == 30 && tc.take(w) == nullptr && tc.take(x) != nullptr, "the oldest first, only what is asked");
    }
    {   // the session files read ahead: a request that never takes its pre-read left it, up to 32 of them
        SessionDir::Options so;
        so.dir = (dir / "c").string();
        so.id = SessionFileIdentity{0x11, 0x22};
        so.min_free_bytes = 0;
        so.keep_free_bytes = 0;
        so.fetch_threads = 2;
        so.log = [](const std::string&) {};
        SessionDir sd(so);
        sd.open();
        auto conv = [](int c) {
            auto s = std::make_shared<SavedConversation>();
            s->live.ids.assign(4096, 1000 + c);
            s->live.gdn.assign(24 * MI, (uint8_t) c);
            s->checkpoints.assign(1, s->live);
            s->checkpoints[0].ids.resize(4000);
            for (size_t i = 0; i < s->geometry.size(); ++i) s->geometry[i] = int64_t(3 + i);
            s->layer_hi = 48;
            s->cvec = false;
            return s;
        };
        sd.write(conv(1));
        sd.flush();
        auto ask = [](int turn) { std::vector<int32_t> v(4096, 1001); v.push_back(turn); return v; };
        (void) parked_block_pool_trim(0);
        const size_t r0 = anon_resident_bytes();
        for (int i = 0; i < 12; ++i) {
            const auto j = sd.submit_fetch(ask(i), false);
            check(j != nullptr, "queued");
            j->wait();
            check(j->image && j->image->live.gdn.size() == 24 * MI, "read ahead");
        }
        while (sd.fetch_jobs() < 12) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const size_t old_mib = grown(r0);
        std::printf("pre-reads nobody took: 12 of one file, %zu MiB stay, %zu named\n", old_mib, (size_t) sd.pre_read_bytes() / MI);
        check(old_mib >= 12 * 48 - 32 && sd.pre_read_bytes() >= 12 * 48 * MI, "each keeps its states");
        for (int i = 0; i < 11; ++i) sd.request_passed(ask(i), false);
        check(sd.fetch_jobs() == 1 && grown(r0) <= 48 + 32, "a request that went by lets its pre-read go");
        sd.request_passed(ask(50), false);   // the request was quicker than the reader's submit
        check(sd.submit_pre_read(ask(50), false) == nullptr, "a pre-read for a request gone by is not started");
        const auto again = sd.submit_pre_read(ask(50), false);
        check(again != nullptr, "asked again: read again");
        again->wait();
        while (sd.fetch_jobs() < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        {   // (rc2c-nits-141 A1: the pre-reads go LAST - a budget the captures meet keeps them)
            TurnCaptures& tcg = turn_captures();
            auto dummy = [] { return std::shared_ptr<const void>(std::make_shared<int>(1)); };
            (void) tcg.put(dummy(), 64 * MI);   // (a landed capture worth 64 MiB: the ask below is met by it alone)
            check(sd.pre_read_bytes() >= 48 * MI, "a pre-read is held");
            const IdleHostGiven bg = give_idle_host_ram(64 * MI);
            check(bg.captures == 64 * MI && bg.pre_reads == 0, "the budget is met with the capture");
            check(sd.pre_read_bytes() >= 48 * MI, "the pre-read is still held: pre-reads go last");
        }
        check(give_idle_host_ram().pre_reads >= 48 * MI, "RAM short: they go");
    }
    {   // the split's checkpoints: glibc's threshold has risen, as in a running engine
        { void* big = std::malloc(24 * MI); std::memset(big, 1, 24 * MI); std::free(big); }
        const auto now = checkpoint_cycle<decltype(ConversationCheckpoint::gdn)>(40);
        std::printf("checkpoints, StateBytes: %zu MiB live, %zu MiB past them\n", now.second, now.first);
        const auto old = checkpoint_cycle<std::vector<uint8_t>>(40, [] {
#if defined(__GLIBC__)
            const size_t r1 = anon_resident_bytes();
            auto t0 = std::chrono::steady_clock::now();
            bool started = heap_trim_beside(0);
            for (int i = 0; i < 1000 && !started; ++i) {   // (the walk of an earlier give may still run)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                t0 = std::chrono::steady_clock::now();
                started = heap_trim_beside(0);
            }
            check(started, "the heap's walk starts");
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            for (int i = 0; i < 2000 && anon_resident_bytes() + 200 * MI > r1; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(anon_resident_bytes() + 200 * MI <= r1, "the freed pages go back beside the caller");
            std::printf("the heap's walk: the caller goes on after %.1f ms\n", ms);
#endif
        });
        std::printf("checkpoints, std::vector: %zu MiB live, %zu MiB past them\n", old.second, old.first);
#if defined(__GLIBC__)
        check(old.first >= 200, "the old vectors leave freed RAM in the heaps");
#endif
        check(now.first <= 64, "the checkpoints' freed bytes go back");
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("idle_host_ram_test: OK\n");
    return 0;
}
