// @rule PERS-1
// tests/restore_test.cpp - include/saguaro/program/restore.hpp, the one restore helper every engine uses: the disk read
// of a saved conversation on the worker's thread, the request waiting for its own read and nothing else.  Every case
// runs once per engine's use of it (the table below: its reader, its notify, whether it defers requests, how it
// parses the bytes).  No GPU, no model: the reads are file reads, and a gated reader pins which thread reads.
#include "saguaro/program/restore.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <thread>

using maya::restore::Deferred;
using maya::restore::Fetch;
using maya::restore::Pool;
using maya::restore::read_file;
using maya::restore::Restores;

static int g_fail = 0;
static const char* g_engine = "";
#define EXPECT(cond, msg, ...)                                                                                  \
    do {                                                                                                        \
        if (!(cond)) {                                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d] (%s): " msg "\n", __FILE__, __LINE__, g_engine, ##__VA_ARGS__);  \
            ++g_fail;                                                                                           \
        }                                                                                                       \
    } while (0)

namespace fs = std::filesystem;
static fs::path g_dir;
static int g_seq = 0;

static std::string write_file(const std::string& name, const std::vector<uint8_t>& bytes) {
    const fs::path p = g_dir / (std::to_string(++g_seq) + "-" + name);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!bytes.empty()) f.write((const char*) bytes.data(), (std::streamsize) bytes.size());
    return p.string();
}

static long long tid() { return (long long) std::hash<std::thread::id>{}(std::this_thread::get_id()); }

/// a gate the reader waits on: the test decides when a read lands
struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool open = false;
    void release() {
        {
            std::lock_guard<std::mutex> lk(mu);
            open = true;
        }
        cv.notify_all();
    }
    void await() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return open; });
    }
};

/// How an engine uses the helper.
struct Engine {
    const char* name;
    bool pre_wait;     // its reader waits for something first (GLM: the slot's background save)
    bool notify;       // the landing is posted to its serve thread from the worker (DS4's event rig)
    bool defers;       // --parallel requests set aside while their read runs (GLM, DS4, MM3)
    bool mem_stream;   // the bytes parsed through a FILE* (MM3, IK2)
};
static const Engine kEngines[] = {
    {"glm", true, false, true, false},
    {"ds4", false, true, true, false},
    {"mm3", false, false, true, true},
    {"ik2", false, false, false, true},
};

/// the engine's reader around `inner` (GLM's waits on a pre-step first, counted)
static void set_reader(Pool& p, const Engine& e, maya::restore::Reader inner, std::atomic<int>* pre = nullptr) {
    if (!e.pre_wait) {
        p.set_reader(std::move(inner));
        return;
    }
    p.set_reader([inner = std::move(inner), pre](const std::string& path, std::vector<uint8_t>& out, std::string& err) {
        if (pre) ++*pre;
        return inner(path, out, err);
    });
}

/// the engine's parse of the bytes it took: the bytes themselves, or what a FILE* over them reads
static std::vector<uint8_t> parse(const Engine& e, std::vector<uint8_t> bytes) {
    if (!e.mem_stream || !maya::restore::kMemStream) return bytes;
    std::FILE* f = maya::restore::open_bytes(bytes);
    std::vector<uint8_t> out;
    if (!f) return out;
    int c;
    while ((c = std::fgetc(f)) != EOF) out.push_back((uint8_t) c);
    std::fclose(f);
    return out;
}

static void test_read_file() {
    const std::vector<uint8_t> bytes = {7, 8, 9, 1, 2, 3};
    std::vector<uint8_t> out;
    std::string err;
    EXPECT(read_file(write_file("plain", bytes), out, err) && out == bytes && err.empty(), "a file reads whole");
    EXPECT(!read_file((g_dir / "missing").string(), out, err) && err.rfind("cannot read ", 0) == 0, "missing: %s",
           err.c_str());
    err.clear();
    EXPECT(!read_file(write_file("empty", {}), out, err) && err.find(" is empty") != std::string::npos, "empty: %s",
           err.c_str());
}

static void test_read_runs_on_the_worker(const Engine& e) {
    Gate g;
    std::atomic<long long> reader{0};
    std::atomic<int> pre{0};
    Pool p;
    set_reader(p, e, [&](const std::string&, std::vector<uint8_t>& out, std::string&) {
        reader = tid();
        g.await();
        out = {9, 9};
        return true;
    }, &pre);
    const auto f = p.post(write_file("gated", {1}));
    long long work = 0;
    for (int i = 0; i < 100000; ++i) ++work;   // (the serve thread's other work, the read in flight)
    EXPECT(work == 100000 && !Pool::done(f), "the caller goes on while its read is in flight");
    g.release();
    p.wait(f);
    EXPECT(f->ok && f->bytes == std::vector<uint8_t>({9, 9}), "the read landed with the reader's bytes");
    EXPECT(reader.load() != 0 && reader.load() != tid(), "the read ran on the worker's thread");
    EXPECT(!e.pre_wait || pre.load() == 1, "the engine's pre-step ran once, inside the worker's read");
}

static void test_wait_names_one_read(const Engine& e) {
    Gate g;
    Pool p;
    set_reader(p, e, [&](const std::string& path, std::vector<uint8_t>& out, std::string&) {
        if (path.find("gate") != std::string::npos) g.await();
        out = {2};
        return true;
    });
    const auto fa = p.post(write_file("plain", {1}));
    const auto fb = p.post(write_file("gate", {1}));
    p.wait(fa);
    EXPECT(Pool::done(fa) && !Pool::done(fb), "a wait names one read, not the one behind it");
    g.release();
    p.wait(fb);
    EXPECT(Pool::done(fb), "the gated read lands once opened");
}

static void test_reap_order_find_forget(const Engine& e) {
    Pool p;
    set_reader(p, e, read_file);
    std::vector<std::shared_ptr<Fetch>> fs;
    for (int i = 0; i < 3; ++i) fs.push_back(p.post(write_file("order", {(uint8_t) (10 + i)})));
    EXPECT(p.find(fs[1]->path) == fs[1] && p.in_flight(fs[1]->path), "find names the read in flight for a path");
    p.flush();
    EXPECT(p.in_flight(fs[0]->path), "landed but not reaped is still in flight (no second read of it)");
    p.forget(fs[1]);
    EXPECT(!p.in_flight(fs[1]->path), "a forgotten read is no one's");
    const auto r = p.reap();
    EXPECT(r.size() == 2 && r[0] == fs[0] && r[1] == fs[2], "reap: the rest, in posted order");
    EXPECT(p.queued() == 0 && p.reap().empty(), "nothing left");
}

static void test_notify_and_flush(const Engine& e) {
    Pool p;
    std::atomic<int> notes{0};
    std::atomic<long long> where{0};
    if (e.notify)
        p.set_notify([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));   // (a slow note: flush must cover it)
            where = tid();
            ++notes;
        });
    p.post(write_file("n1", {1}));
    p.post(write_file("n2", {2}));
    p.flush();
    if (e.notify) {
        EXPECT(notes.load() == 2, "flush returns only after every note ran (%d)", notes.load());
        EXPECT(where.load() != tid(), "the note runs on the worker's thread");
        p.set_notify(nullptr);
    }
    EXPECT(p.reap().size() == 2, "both landed");
}

static void test_wait_any(const Engine& e) {
    Gate g;
    Pool p;
    set_reader(p, e, [&](const std::string&, std::vector<uint8_t>& out, std::string&) {
        g.await();
        out = {5};
        return true;
    });
    p.post(write_file("any", {1}));
    EXPECT(!p.wait_any(30), "a gated read: wait_any times out (the loop re-polls its input)");
    g.release();
    EXPECT(p.wait_any(10000), "... and returns once it lands");
}

static void test_destructor_drains(const Engine& e) {
    std::shared_ptr<Fetch> f;
    {
        Pool p;
        set_reader(p, e, read_file);
        f = p.post(write_file("drain", {1}));
    }
    EXPECT(Pool::done(f) && f->ok, "the engine's end lets a posted read land");
}

/// The engine's flow end to end: requests for kept conversations, the reads beside the serve thread's other work,
/// the landing, the requests back, the bytes taken and parsed - and a slot whose file cannot be read dropped.
static void test_engine_flow(const Engine& e) {
    Gate g;
    Restores r;
    std::atomic<int> notes{0};
    set_reader(r.pool, e, [&](const std::string& path, std::vector<uint8_t>& out, std::string& err) {
        g.await();
        return read_file(path, out, err);
    });
    if (e.notify) r.pool.set_notify([&] { ++notes; });
    std::vector<uint8_t> a_bytes(4096), b_bytes(777);
    for (size_t i = 0; i < a_bytes.size(); ++i) a_bytes[i] = (uint8_t) (i * 7);
    for (size_t i = 0; i < b_bytes.size(); ++i) b_bytes[i] = (uint8_t) (i * 13 + 1);
    const std::string a = write_file("a.bin", a_bytes), b = write_file("b.bin", b_bytes),
                      gone = (g_dir / "gone.bin").string();
    std::set<std::string> slots = {a, b, gone};
    std::vector<std::string> said, dropped;
    const auto land = [&] {
        return r.land([&](const std::string& p) { return slots.count(p) != 0; },
                      [&](const std::string& p) {
                          dropped.push_back(p);
                          slots.erase(p);
                      },
                      [&](const std::string& m) { said.push_back(m); });
    };
    std::vector<uint8_t> got;
    std::string err;
    if (e.defers) {
        Deferred<std::string> deferred;
        std::vector<std::string> waiting;
        for (const char* line : {"GEN a", "GEN b", "GEN gone"}) {
            const std::string path = line == std::string("GEN a") ? a : line == std::string("GEN b") ? b : gone;
            if (r.want(path)) deferred.add(path, line);
        }
        EXPECT(deferred.size() == 3 && r.in_flight(a) && r.in_flight(b), "the three set aside, their reads posted");
        const auto fa = r.pool.find(a);
        EXPECT(r.want(a) && r.pool.find(a) == fa, "a second want of a file in flight posts no second read");
        EXPECT(land() == 0, "the serve thread goes on: nothing lands while the reads are held");
        deferred.release(r, [&](std::string l) { waiting.push_back(l); });
        EXPECT(waiting.empty(), "nothing released while its read is in flight");
        g.release();
        r.pool.flush();
        EXPECT(land() == 3, "the three reads land in one pass");
        deferred.release(r, [&](std::string l) { waiting.push_back(l); });
        EXPECT(waiting.size() == 3 && deferred.empty(), "all three requests back in line, in order");
        EXPECT(waiting.size() == 3 && waiting[0] == "GEN a" && waiting[2] == "GEN gone", "in arrival order");
        EXPECT(r.landed(a) && r.landed(b) && !r.landed(gone), "the bytes kept by file");
        EXPECT(dropped.size() == 1 && dropped[0] == gone, "the unreadable slot dropped");
        EXPECT(said.size() == 3 && said[2].find("failed") != std::string::npos, "each landing said");
        EXPECT(!r.want(a), "landed bytes: no new read");
        EXPECT(r.take(a, got, err) && parse(e, got) == a_bytes, "a's request takes a's bytes");
        EXPECT(!r.landed(a), "taken once");
        r.forget(b);   // (b's slot goes before its request runs)
        EXPECT(!r.landed(b), "a dropped slot's bytes go with it");
    } else {
        g.release();   // (one conversation at a time: the request posts and waits for its own)
    }
    // the request that finds nothing landed waits for its own read (posted for it, or the one in flight)
    got.clear();
    EXPECT(r.take(b, got, err) && parse(e, got) == b_bytes, "b's bytes read and taken (%s)", err.c_str());
    EXPECT(!r.in_flight(b) && land() == 0, "a taken read leaves nothing for land() (no empty husk)");
    EXPECT(!r.take(gone, got, err) && err.rfind("cannot read ", 0) == 0, "a missing file: the take fails: %s",
           err.c_str());
    r.pool.flush();
    if (e.notify) {
        EXPECT(notes.load() == (e.defers ? 5 : 2), "one note per landing (%d)", notes.load());
        r.pool.set_notify(nullptr);
    }
}

/// The read-ahead byte cap (Restores::set_cap): past it `want` posts no new read (the path is cap-blocked),
/// the landed bytes stay under the cap, a refused read is posted again once a taken one frees room, and a
/// cap-blocked request stays set aside (Deferred::release does not release it) until the cap posts its read.
static void test_read_ahead_cap(const Engine& e) {
    Restores r;
    set_reader(r.pool, e, read_file);
    const std::vector<uint8_t> big(2048, 7);
    const std::string f1 = write_file("cap1.bin", big), f2 = write_file("cap2.bin", big),
                      f3 = write_file("cap3.bin", big);
    const uint64_t fsz = big.size();
    r.set_cap(fsz * 2);   // (two files fit; a third would not)
    std::set<std::string> slots = {f1, f2, f3};
    const auto land = [&] {
        return r.land([&](const std::string& p) { return slots.count(p) != 0; },
                      [&](const std::string& p) {
                          slots.erase(p);
                      },
                      [&](const std::string&) {});
    };
    Deferred<std::string> deferred;
    std::vector<std::string> waiting;
    EXPECT(r.want(f1) && r.in_flight(f1), "f1's read posted under the cap");
    EXPECT(r.want(f2) && r.in_flight(f2), "f2's read posted, read-ahead still under the cap");
    EXPECT(r.held() == 0, "nothing landed yet");
    EXPECT(r.want(f3) && r.cap_blocked(f3) && !r.in_flight(f3), "f3 refused: read-ahead at the cap, the read not posted");
    EXPECT(!r.cap_blocked(f1) && !r.cap_blocked(f2), "the posted reads are not blocked");
    deferred.add(f1, "GEN a");
    deferred.add(f2, "GEN b");
    deferred.add(f3, "GEN c");
    r.pool.flush();
    EXPECT(land() == 2, "the two posted reads land");
    EXPECT(r.landed(f1) && r.landed(f2) && !r.landed(f3), "f1, f2 kept; f3 never read");
    EXPECT(r.held() == fsz * 2, "the landed read-ahead is at the cap, not past it");
    EXPECT(r.cap_blocked(f3), "f3 still blocked: the landed read-ahead fills the cap");
    deferred.release(r, [&](std::string l) { waiting.push_back(l); });
    EXPECT(waiting.size() == 2 && deferred.size() == 1, "a and b released; c stays set aside (its read was refused)");
    EXPECT(waiting[0] == "GEN a" && waiting[1] == "GEN b", "the released ones in order");
    std::vector<uint8_t> got;
    std::string err;
    EXPECT(r.take(f1, got, err) && got == big, "f1's bytes taken");
    EXPECT(r.held() == fsz, "taking f1 freed its landed bytes");
    EXPECT(r.in_flight(f3) && !r.cap_blocked(f3), "the freed room posted f3's read again (serialized)");
    deferred.release(r, [&](std::string l) { waiting.push_back(l); });
    EXPECT(waiting.size() == 2, "c not released yet: its read is in flight, not landed");
    r.pool.flush();
    EXPECT(land() == 1 && r.landed(f3), "f3 lands once its read is posted and done");
    deferred.release(r, [&](std::string l) { waiting.push_back(l); });
    EXPECT(waiting.size() == 3 && deferred.empty(), "c released once its read landed");
}

/// the cap's other ways room frees (review int-133 nit 4): a slot gone (forget) and a failed read each post a refused
/// read again, and take's own read for a request is never capped
static void test_read_ahead_cap_reposts(const Engine& e) {
    Restores r;
    std::string fail_path;   // (the reader fails this one file, as a damaged disk would)
    set_reader(r.pool, e, [&](const std::string& p, std::vector<uint8_t>& out, std::string& err) {
        if (p == fail_path) {
            err = "it did not read";
            return false;
        }
        return read_file(p, out, err);
    });
    const std::vector<uint8_t> big(2048, 9);
    const std::string f1 = write_file("rp1.bin", big), f2 = write_file("rp2.bin", big),
                      f3 = write_file("rp3.bin", big), f4 = write_file("rp4.bin", big),
                      f5 = write_file("rp5.bin", big);
    const uint64_t fsz = big.size();
    r.set_cap(fsz * 2);
    std::set<std::string> slots = {f1, f2, f3, f4, f5};
    const auto land = [&] {
        return r.land([&](const std::string& p) { return slots.count(p) != 0; },
                      [&](const std::string& p) { slots.erase(p); }, [&](const std::string&) {});
    };
    EXPECT(r.want(f1) && r.want(f2), "f1, f2 posted");
    r.pool.flush();
    EXPECT(land() == 2 && r.held() == fsz * 2, "f1, f2 landed: at the cap");
    EXPECT(r.want(f3) && r.cap_blocked(f3), "f3 refused at the cap");
    // a slot gone: its landed bytes go, and the refused read is posted
    slots.erase(f1);
    r.forget(f1);
    EXPECT(r.held() == fsz && r.in_flight(f3) && !r.cap_blocked(f3), "forget freed room: f3 posted again");
    r.pool.flush();
    EXPECT(land() == 1 && r.landed(f3) && r.held() == fsz * 2, "f3 landed: at the cap again");
    // a failed read: refused f4 waits; f5's read is posted over a take, fails, and its room goes to f4
    EXPECT(r.want(f4) && r.cap_blocked(f4), "f4 refused at the cap");
    std::vector<uint8_t> got;
    std::string err;
    EXPECT(r.take(f2, got, err) && got == big, "f2 taken");
    EXPECT(r.in_flight(f4) && !r.cap_blocked(f4), "taking f2 posted f4");
    r.pool.flush();
    EXPECT(land() == 1 && r.landed(f4), "f4 landed");
    fail_path = f5;
    EXPECT(r.want(f5) && r.cap_blocked(f5), "f5 refused at the cap");
    slots.erase(f3);
    r.forget(f3);
    EXPECT(r.in_flight(f5), "f5 posted once f3 went");
    r.pool.flush();
    EXPECT(land() == 1 && !r.landed(f5) && slots.count(f5) == 0, "f5's read failed: its slot dropped");
    // take reads a request's own file even with the read-ahead at the cap: it is not read-ahead
    const std::string f6 = write_file("rp6.bin", big);
    EXPECT(r.held() == fsz, "f4 alone is held");
    r.set_cap(fsz);   // (the read-ahead at the cap: a want of f6 would be refused)
    got.clear();
    EXPECT(r.take(f6, got, err) && got == big, "take read f6 whatever the cap");
    EXPECT(!r.cap_blocked(f6) && r.held() == fsz, "take's own read is not read-ahead: nothing blocked, nothing held");
}

int main() {
    std::error_code ec;
    g_dir = fs::current_path() / "restore_test-tmp";
    fs::remove_all(g_dir, ec);
    fs::create_directories(g_dir, ec);
    if (!fs::is_directory(g_dir)) {
        std::fprintf(stderr, "FAIL: cannot create %s\n", g_dir.string().c_str());
        return 1;
    }
    test_read_file();
    for (const Engine& e : kEngines) {
        g_engine = e.name;
        test_read_runs_on_the_worker(e);
        test_wait_names_one_read(e);
        test_reap_order_find_forget(e);
        test_notify_and_flush(e);
        test_wait_any(e);
        test_destructor_drains(e);
        test_engine_flow(e);
        test_read_ahead_cap(e);
        test_read_ahead_cap_reposts(e);
    }
    fs::remove_all(g_dir, ec);
    if (g_fail == 0) std::printf("restore_test: ok (%zu engines)\n", sizeof kEngines / sizeof kEngines[0]);
    else std::fprintf(stderr, "restore_test: %d failure(s)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
