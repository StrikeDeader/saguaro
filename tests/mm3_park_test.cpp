// tests/mm3_park_test.cpp - the park pool and its worker (src/mm3/mm3_park.hpp), no GPU: the pool is the staging RAM
// a parked conversation's state is copied into, the worker is the thread that copies it and writes its file while
// the serve loop decodes the others.  The copies are faked here, so the rules the park path leans on are checked
// without a model: a block is reused rather than reallocated, the cap is the cap, and a block a copy may still
// write is never freed - so never handed to the next park - until that copy says it landed (P125z's rule).
// The .meta staged behind a park's state image (src/mm3/mm3_meta.hpp) is pinned here too: its bytes, and where its
// tokens begin inside them, which is how a still-parking conversation is asked which tokens it holds (mm3_main.cpp's
// Park::toks) - the review's H1 was that offset 8 bytes too far into the token array.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "mm3_meta.hpp"
#include "mm3_park.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

constexpr size_t kMiB = 1024 * 1024;

/// a copy's fake GPU: it lands when the test says so, not before
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    bool open = false;
    void release() {
        {
            std::lock_guard<std::mutex> lk(m);
            open = true;
        }
        cv.notify_all();
    }
    void wait_open() {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return open; });
    }
};

struct Log {
    mutable std::mutex m;
    std::vector<std::string> what;
    void add(const std::string& s) {
        std::lock_guard<std::mutex> lk(m);
        what.push_back(s);
    }
    bool one_of(const std::vector<std::vector<std::string>>& w) const {
        std::lock_guard<std::mutex> lk(m);
        for (const auto& x : w)
            if (what == x) return true;
        return false;
    }
    size_t size() const {
        std::lock_guard<std::mutex> lk(m);
        return what.size();
    }
};

int pool_rules() {
    mm3::ParkPool p;
    CHECK(p.lease(1024) == -1);           // not opened: nothing to lease
    CHECK(!p.open(0));                    // a 0 cap: the parks stay inline, as before this existed
    CHECK(p.open(1024 * kMiB));
    CHECK(p.cap() == 1024 * kMiB);
    CHECK(p.room() == 1024 * kMiB);
    CHECK(p.empty());
    const uint8_t* base = p.base();
    CHECK(base != nullptr);

    // a block, a second after it, and the first's bytes come back to the next park at the same address: the arena is
    // opened once and its blocks are reused, so a park allocates nothing on the hot path
    const long a = p.lease(4 * kMiB);
    CHECK(a >= 0);
    CHECK(p.at(a) == base);
    CHECK(p.bytes(a) == 4 * kMiB);
    CHECK(p.held() == 4 * kMiB);
    CHECK(p.room() == 1020 * kMiB);
    const long b = p.lease(8 * kMiB);
    CHECK(b >= 0 && b != a);
    CHECK(p.at(b) == base + 4 * kMiB);
    CHECK(p.release(a));
    CHECK(p.release(b));
    CHECK(p.room() == 1024 * kMiB);
    const long a2 = p.lease(4 * kMiB);
    CHECK(a2 >= 0);
    CHECK(p.at(a2) == base);   // (the same block again, and the arena never moved)
    CHECK(p.base() == base);

    // the cap is the cap: a park bigger than the arena is refused, and so is one bigger than what the parks in
    // flight left
    const long e1 = p.lease(2 * kMiB);
    CHECK(e1 >= 0);
    CHECK(p.lease(1025 * kMiB) == -1);
    CHECK(p.held() == 6 * kMiB);
    const long e2 = p.lease(1018 * kMiB);
    CHECK(e2 >= 0);   // exactly the rest fits ...
    CHECK(p.lease(64) == -1);   // ... and nothing more does
    CHECK(p.room() == 0);

    // blocks start on a cache line (the copies and the file's rows alike)
    CHECK(p.release(a2) && p.release(e1) && p.release(e2));
    const long c1 = p.lease(mm3::ParkPool::kAlign - 1);
    const long c2 = p.lease(mm3::ParkPool::kAlign + 1);
    CHECK(c1 >= 0 && c2 >= 0);
    CHECK((size_t) (p.at(c1) - base) % mm3::ParkPool::kAlign == 0);
    CHECK((size_t) (p.at(c2) - base) % mm3::ParkPool::kAlign == 0);
    CHECK(p.at(c2) == base + mm3::ParkPool::kAlign);   // (the first's 63 bytes plus the alignment's slack)
    CHECK(p.release(c1) && p.release(c2));

    // free runs merge: three neighbours given back hand the whole arena to the next park
    const long m1 = p.lease(100 * kMiB), m2 = p.lease(100 * kMiB), m3 = p.lease(100 * kMiB);
    CHECK(m1 >= 0 && m2 >= 0 && m3 >= 0);
    CHECK(p.release(m1) && p.release(m3) && p.release(m2));
    CHECK(p.room() == 1024 * kMiB);
    const long whole = p.lease(1024 * kMiB);
    CHECK(whole >= 0 && p.at(whole) == base);
    CHECK(p.release(whole));

    // a block a queued copy may still write is not freed, and its bytes are not leased to anyone until it landed
    const long g1 = p.lease(512 * kMiB);
    CHECK(g1 >= 0);
    p.copy_pending(g1);
    CHECK(p.pending(g1));
    CHECK(!p.release(g1));   // (the copy is still running: the bytes stay held ...)
    CHECK(p.held() == 512 * kMiB);
    const long g2 = p.lease(512 * kMiB);
    CHECK(g2 >= 0 && p.at(g2) != p.at(g1));   // (... the next park gets the other half, never the pending one)
    CHECK(!p.release(g1));
    p.copy_done(g1);
    CHECK(!p.pending(g1));
    CHECK(p.release(g1));
    CHECK(p.release(g2));
    CHECK(p.empty() && p.room() == 1024 * kMiB);

    // the arena goes back only when no park holds a block of it
    const long z = p.lease(kMiB);
    CHECK(z >= 0);
    CHECK(!p.close());
    CHECK(p.cap() == 1024 * kMiB);
    CHECK(p.release(z));
    CHECK(p.close());
    CHECK(p.cap() == 0 && p.base() == nullptr);
    return 0;
}

int worker_rules() {
    mm3::ParkPool pool;
    CHECK(pool.open(64 * kMiB));
    mm3::ParkQueue q;
    Gate g1, g2;
    Log log;

    // two conversations parked one after the other: each copy waits for its own gate, and each file is written only
    // after its own copy landed
    auto job = [&](long long key, long long cache, Gate& g, std::string name, bool write_ok) {
        const long lease = pool.lease(8 * kMiB);
        mm3::ParkQueue::Job j;
        j.key = key;
        j.cache = cache;
        j.lease = lease;
        j.copy = [&, name, lease](std::string&) {
            g.wait_open();
            pool.copy_done(lease);   // (a park clears its pending flag only once its copies are waited for)
            log.add("copy" + name);
            return true;
        };
        j.write = [&, name, write_ok](std::string& err) {
            log.add("write" + name);
            if (!write_ok) err = "the file did not write";
            return write_ok;
        };
        return j;
    };
    q.post(job(1, 7, g1, "1", true));
    q.post(job(2, 8, g2, "2", false));
    CHECK(q.cache_pending_copy(7) && q.cache_pending_copy(8));   // both copies held up
    CHECK(q.pending_copy(2) && !q.pending_copy(99));
    g1.release();
    q.wait_copy(1);                 // that copy only, ...
    CHECK(!q.cache_pending_copy(7));
    CHECK(q.cache_pending_copy(8));   // ... and not the other conversation's, which is still held
    q.wait(1);                      // that park wholly done (its file needed no gate)
    CHECK(!q.busy(1));
    CHECK(q.busy(2) && q.cache_busy(8));
    g2.release();
    q.flush();
    CHECK(log.size() == 4);
    // every park's own copy before its own write, the files in the order they were queued
    CHECK(log.one_of({{"copy1", "write1", "copy2", "write2"}, {"copy1", "copy2", "write1", "write2"}}));

    const std::vector<mm3::ParkQueue::Done> done = q.reap();
    CHECK(done.size() == 2);
    CHECK(done[0].key == 1 && done[0].ok && done[0].cache == 7);
    CHECK(done[1].key == 2 && !done[1].ok && done[1].err == "the file did not write");
    CHECK(q.reap().empty());
    q.wait_copy(1);                 // a park already finished: no wait at all
    CHECK(!q.busy(1));

    // their blocks come back when the caller frees what the reap handed it
    for (const auto& d : done) CHECK(pool.release(d.lease));
    CHECK(pool.empty() && pool.room() == 64 * kMiB);
    CHECK(pool.close());
    q.stop();
    return 0;
}

/// the write-behind delay (delay_s, SAGUARO_TURN_SAVE_DELAY_S): a posted park's COPY lands at once - the staging
/// is never held - but its file WRITE waits out the delay from the post; wait() urges a park's write now (the read
/// of a returning conversation wants the file), and the exit's flush and stop write every queued park past the
/// delay (a server's QUIT has a budget the delay must not eat).
int delay_rules() {
    mm3::ParkQueue q;
    q.delay_s = 60.0;   // (a minute: the scenarios are measured in ms)
    Log log;
    std::atomic<bool> wrote{false};
    auto job = [&](long long key) {
        mm3::ParkQueue::Job j;
        j.key = key;
        j.cache = key;
        j.lease = -1;
        j.copy = [](std::string&) { return true; };
        j.write = [&log, &wrote, key](std::string&) {
            log.add("write" + std::to_string(key));
            wrote = true;
            return true;
        };
        return j;
    };

    // (1: the copy lands, the write waits out the delay - the file is not there yet)
    q.post(job(1));
    q.wait_copy(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    CHECK(q.busy(1));
    CHECK(q.queued() == 1);
    CHECK(log.size() == 0);

    // (2: wait() urges - the write starts now, well under the delay)
    const auto t0 = std::chrono::steady_clock::now();
    q.wait(1);
    CHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 5.0);
    CHECK(wrote.load());
    CHECK(log.one_of({{"write1"}}));
    CHECK(q.reap().size() == 1);

    // (3: the exit does not wait out a delay: flush writes every queued park now)
    q.post(job(2));
    q.post(job(3));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto t1 = std::chrono::steady_clock::now();
    q.flush();
    CHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() < 5.0);
    CHECK(log.size() == 3);
    CHECK(q.reap().size() == 2);

    // (4: the destructor with it - stop() writes what is queued and the join is not held by the delay)
    q.post(job(4));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    q.stop();
    CHECK(log.size() == 4);
    return 0;
}

/// the .meta staged behind a park's state image (mm3_meta.hpp, the same bytes the inline save writes): the folder's
/// layout, and the offset a still-parking conversation's tokens are read from - mm3_main.cpp's Park::toks is
/// `block + img + toks_off`, so an offset 8 bytes too far skips the conversation's first two tokens and reads its
/// trailing magic as the last two (the review's H1), and every later comparison of that park's tokens is wrong.
int meta_rules() {
    const std::string id = "minimax-m3 ident pack=";
    const mm3::MetaFmt fmt(id);
    std::vector<int> toks;
    for (int i = 0; i < 5000; ++i) toks.push_back(1000 + i);
    const size_t n = toks.size();

    // the size, and the bytes as the folder has always held them: magic, il, ident, nt, the tokens, magic
    CHECK(fmt.bytes(n) == 32 + id.size() + n * 4);
    const size_t img = 4096;   // (a park's state image comes first in its pooled block)
    std::vector<uint8_t> block(img + fmt.bytes(n), 0);
    fmt.image(block.data() + img, toks);
    const uint8_t* m = block.data() + img;
    uint64_t m0 = 0, il = 0, nt = 0, m1 = 0;
    std::memcpy(&m0, m, 8);
    std::memcpy(&il, m + 8, 8);
    std::memcpy(&nt, m + 16 + id.size(), 8);
    std::memcpy(&m1, m + fmt.bytes(n) - 8, 8);
    CHECK(m0 == mm3::MetaFmt::kMagic && m1 == mm3::MetaFmt::kMagic);
    CHECK(il == id.size() && nt == n);
    CHECK(std::memcmp(m + 16, id.data(), id.size()) == 0);

    // the tokens begin after magic + il + ident + nt - 8 + 8 + ident + 8 = 24 bytes in, not 32 - and the whole run of
    // them is the conversation's, first token to last, with nothing of the trailing magic read as a token
    CHECK(fmt.toks_off() == 24 + id.size());
    const int* t = (const int*) (block.data() + img + fmt.toks_off());
    CHECK(t[0] == toks[0] && t[n - 1] == toks[n - 1]);
    for (size_t i = 0; i < n; ++i) CHECK(t[i] == toks[i]);

    // the same bytes read back are the same tokens, which is what opening the folder does with every .meta at start
    std::istringstream in(std::string((const char*) m, fmt.bytes(n)), std::ios::binary);
    std::vector<int> back;
    CHECK(fmt.read(in, back));
    CHECK(back == toks);
    // another model's identity, or a file cut short: refused, and its tokens are never taken for this model's
    std::istringstream other(std::string((const char*) m, fmt.bytes(n)), std::ios::binary);
    CHECK(!mm3::MetaFmt("some other model's identity").read(other, back));
    std::istringstream cut(std::string((const char*) m, fmt.bytes(n) - 4), std::ios::binary);
    CHECK(!fmt.read(cut, back));
    return 0;
}

}  // namespace

int main() {
    if (pool_rules() != 0) return 1;
    if (worker_rules() != 0) return 1;
    if (delay_rules() != 0) return 1;
    if (meta_rules() != 0) return 1;
    std::printf("mm3_park_test: ok\n");
    return 0;
}
