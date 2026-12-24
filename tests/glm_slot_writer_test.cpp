// tests/glm_slot_writer_test.cpp - the GLM slot writer's queue (src/core/glm_slot_writer.hpp): the engine's
// SAGUARO_GLM_SLOT_FAST writes a slot's file with one background thread, one job at a time, in order - a save's
// image is admitted under SAGUARO_GLM_SLOT_FAST_QUEUE_MB, a job is pending by its final path until it is renamed
// there (+ its after() run) or abandoned (cancelled, or the write failed: the temporary file removed).  The queue
// logic is the header's, host-only: this drives it (push / wait(path) / cancel / flush order, the failed-write
// list, the queue cap, the buffer's hand-back) without CUDA and without the engine - the engine's writer is its
// SlotWriterQ<HostBuf, hostbuf_put> instantiation (glm_fast_path.cu).  The write step is replaced per scenario to
// hold a job in flight; the default (open, write, close) is exercised by the plain scenarios.
//
// Run with TMPDIR under the worktree (the house way): the files go to temp_directory_path().
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "glm_slot_writer.hpp"

// (a failing check ends the run at once: a writer thread held by a gate would otherwise hang the destructors)
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::_Exit(1); } } while (0)

namespace {

// the engine's HostBuf's shape (p, cap, pinned); the test's buffers are malloc'd and freed by the release below
struct TestBuf {
    uint8_t* p = nullptr;
    size_t cap = 0;
    bool pinned = false;
};
std::atomic<int> g_released = 0;
void release_test_buf(const TestBuf& b) {
    std::free(b.p);
    ++g_released;
}
using TestWriter = maya::core::SlotWriterQ<TestBuf, &release_test_buf>;
using Job = std::shared_ptr<TestWriter::Job>;

// a gate a write step waits at: it says when it started, and holds the job until the test lets it go
struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool started = false, open = false;
    void wait_started() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return started; });
    }
    void wait_open() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return open; });
    }
    void set_started() {
        std::lock_guard<std::mutex> lk(mu);
        started = true;
        cv.notify_all();
    }
    void open_now() {
        std::lock_guard<std::mutex> lk(mu);
        open = true;
        cv.notify_all();
    }
};

std::filesystem::path g_dir;

Job make_job(const std::string& name, const std::vector<uint8_t>& bytes) {
    auto j = std::make_shared<TestWriter::Job>();
    j->tmp = (g_dir / (name + ".tmp")).string();
    j->path = (g_dir / name).string();
    j->buf.p = (uint8_t*) std::malloc(bytes.size() ? bytes.size() : 1);
    j->buf.cap = bytes.size();
    if (!bytes.empty()) std::memcpy(j->buf.p, bytes.data(), bytes.size());
    j->bytes = bytes.size();
    return j;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    std::error_code tec;
    const fs::path tmp = fs::temp_directory_path(tec);   // (a TMPDIR that does not exist from here: say so, bl3 nit 5)
    if (tec) {
        std::fprintf(stderr, "glm_slot_writer_test: no usable temp folder (TMPDIR=%s): %s - give an absolute, existing "
                             "one\n", getenv("TMPDIR") ? getenv("TMPDIR") : "", tec.message().c_str());
        return 2;
    }
    g_dir = tmp / "glm_slot_writer_test";
    fs::remove_all(g_dir);
    fs::create_directories(g_dir);

    // the queue cap's env is read once per instantiation: set it before the first admit (scenario 7)
#if defined(_WIN32)
    _putenv_s("SAGUARO_GLM_SLOT_FAST_QUEUE_MB", "1");
#else
    setenv("SAGUARO_GLM_SLOT_FAST_QUEUE_MB", "1", 1);
#endif

    // 1. push / flush: the jobs are written in order, whole, and renamed to their final paths; after() runs on the
    //    writer's thread in that order; every buffer is given back once; flush says (jobs, bytes) it waited for
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w;
        std::vector<std::string> order;
        const std::vector<std::pair<std::string, std::vector<uint8_t>>> jobs = {
            {"slot-a", {1, 2, 3, 4}}, {"slot-b", {9, 8}}, {"slot-c", {7, 7, 7}}};
        size_t total = 0;
        for (const auto& [name, bytes] : jobs) {
            auto j = make_job(name, bytes);
            total += bytes.size();
            j->after = [&](uint64_t) { order.push_back(name); return true; };
            w.push(j);
        }
        const auto [n, queued] = w.flush();
        CHECK(n == 3 && queued == total);
        CHECK((order == std::vector<std::string>{"slot-a", "slot-b", "slot-c"}));
        for (const auto& [name, bytes] : jobs) {
            CHECK(fs::exists(g_dir / name));
            CHECK(read_file((g_dir / name).string()) == bytes);
            CHECK(!fs::exists(g_dir / (name + ".tmp")));   // (renamed, not copied)
        }
        CHECK(g_released.load() == 3);
        CHECK(w.failures().empty());
        CHECK(w.is_pending((g_dir / "slot-a").string()) == false);
    }

    // 2. wait(path): a reader of a slot still being written waits for it - after wait(), the file is whole and the
    //    job is no longer pending (slot_load waits for the write before it reads; generate.cpp for the .meta)
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w;
        auto j = make_job("waited", {5, 6, 7, 8});
        w.push(j);
        w.wait((g_dir / "waited").string());
        CHECK(!w.is_pending((g_dir / "waited").string()));
        CHECK(read_file((g_dir / "waited").string()) == std::vector<uint8_t>({5, 6, 7, 8}));
        w.flush();
    }

    // 3. cancel of a queued job (the writer is inside another): gone at once - its buffer given back, its file
    //    never written, not a failure (slot_drop drops a slot whose write has not started)
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w;
        Gate gate;
        w.write = [&gate](const Job& j) {
            gate.set_started();
            gate.wait_open();
            if (FILE* f = std::fopen(j->tmp.c_str(), "wb")) {
                const bool ok = std::fwrite(j->buf.p, 1, j->bytes, f) == j->bytes;
                return std::fclose(f) == 0 && ok;
            }
            return false;
        };
        w.push(make_job("in-flight", {1}));
        gate.wait_started();
        auto b = make_job("dropped", {2});
        bool after_ran = false;
        b->after = [&](uint64_t) { after_ran = true; return true; };
        w.push(b);
        w.cancel((g_dir / "dropped").string());
        CHECK(!w.is_pending((g_dir / "dropped").string()));
        CHECK(g_released.load() == 1);   // (the dropped job's buffer, at once)
        gate.open_now();
        w.flush();
        CHECK(fs::exists(g_dir / "in-flight"));
        CHECK(!fs::exists(g_dir / "dropped"));
        CHECK(!fs::exists(g_dir / "dropped.tmp"));
        CHECK(!after_ran);
        CHECK(w.failures().empty());
        CHECK(g_released.load() == 2);
    }

    // 4. cancel of a job being written: marked, and when the write ends its temporary file is removed, its final
    //    path never appears, after() does not run - and it is not a failure (the drop asked for it)
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w;
        Gate gate;
        w.write = [&gate](const Job& j) {
            gate.set_started();
            gate.wait_open();
            if (FILE* f = std::fopen(j->tmp.c_str(), "wb")) {
                const bool ok = std::fwrite(j->buf.p, 1, j->bytes, f) == j->bytes;
                return std::fclose(f) == 0 && ok;
            }
            return false;
        };
        auto j = make_job("cancelled", {3});
        bool after_ran = false;
        j->after = [&](uint64_t) { after_ran = true; return true; };
        w.push(j);
        gate.wait_started();
        w.cancel((g_dir / "cancelled").string());
        CHECK(w.is_pending((g_dir / "cancelled").string()));   // (being written: removed when the write ends)
        gate.open_now();
        w.flush();
        CHECK(!fs::exists(g_dir / "cancelled"));
        CHECK(!fs::exists(g_dir / "cancelled.tmp"));   // (removed when the write ended)
        CHECK(!after_ran);
        CHECK(w.failures().empty());
        CHECK(g_released.load() == 1);
    }

    // 5. a write that fails (disk full and the like): the final path leaves the list once (failures()), the
    //    temporary file is removed, after() does not run (generate.cpp's slot_reap drops the slot)
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w;
        w.write = [](const Job&) { return false; };
        auto j = make_job("failed", {4});
        bool after_ran = false;
        j->after = [&](uint64_t) { after_ran = true; return true; };
        w.push(j);
        w.flush();
        const auto failed = w.failures();
        CHECK(failed.size() == 1 && failed[0] == (g_dir / "failed").string());
        CHECK(w.failures().empty());   // (taken: said once)
        CHECK(!fs::exists(g_dir / "failed"));
        CHECK(!fs::exists(g_dir / "failed.tmp"));
        CHECK(!after_ran);
        CHECK(g_released.load() == 1);
    }

    // 6. a commit that fails (after() false - the .meta could not be written): the renamed file is removed too,
    //    and the path is a failure like a failed write's
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w;
        auto j = make_job("no-meta", {5});
        j->after = [](uint64_t) { return false; };
        w.push(j);
        w.flush();
        const auto failed = w.failures();
        CHECK(failed.size() == 1 && failed[0] == (g_dir / "no-meta").string());
        CHECK(!fs::exists(g_dir / "no-meta"));
        CHECK(!fs::exists(g_dir / "no-meta.tmp"));
        CHECK(g_released.load() == 1);
    }

    // 7. admit: while the pending images and the ask exceed SAGUARO_GLM_SLOT_FAST_QUEUE_MB (1 MB here), a save's
    //    turn to take an image waits for the writer; an empty queue always admits one (however big the ask)
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w;
        Gate gate;
        w.write = [&gate](const Job& j) {
            gate.set_started();
            gate.wait_open();
            if (FILE* f = std::fopen(j->tmp.c_str(), "wb")) {
                const bool ok = std::fwrite(j->buf.p, 1, j->bytes, f) == j->bytes;
                return std::fclose(f) == 0 && ok;
            }
            return false;
        };
        w.push(make_job("big", std::vector<uint8_t>(2 << 20, 7)));   // (2 MB: past the 1 MB cap on its own)
        gate.wait_started();
        std::atomic<bool> admitted = false;
        double waited = -1;
        std::thread t([&] {
            waited = w.admit(1 << 20);
            admitted = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(!admitted.load());   // (the writer is inside a pending job: the ask waits)
        gate.open_now();
        w.flush();
        t.join();
        CHECK(admitted.load());
        CHECK(waited >= 0.0);
        CHECK(w.admit((size_t) 64 << 20) >= 0.0);   // (the queue is empty: an empty queue always admits one)
        CHECK(g_released.load() == 1);
    }

    // 8. the write-behind delay (SAGUARO_TURN_SAVE_DELAY_S, set through the constructor): a job waits out its
    //    delay before it runs - the file is not there while the job is queued; wait(path) urges it (the read of a
    //    returning conversation wants the file now), so the write starts at once, well under the delay
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w(2.0);   // (2 s: the scenario is measured in ms, the delay in s)
        w.push(make_job("delayed", {1, 2}));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(w.is_pending((g_dir / "delayed").string()));
        CHECK(!fs::exists(g_dir / "delayed"));
        CHECK(!fs::exists(g_dir / "delayed.tmp"));
        const auto t0 = std::chrono::steady_clock::now();
        w.wait((g_dir / "delayed").string());
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(s < 1.0);   // (urged: written now, not at the 2 s due)
        CHECK(read_file((g_dir / "delayed").string()) == std::vector<uint8_t>({1, 2}));
        CHECK(g_released.load() == 1);
        w.flush();
    }

    // 9. a delayed job cancelled inside the delay is never written (the conversation superseded or dropped inside
    //    the delay: its buffer is given back at once, no file, no failure - the drop-on-go-on of the delay)
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w(60.0);
        auto j = make_job("dropped", {3});
        bool after_ran = false;
        j->after = [&](uint64_t) { after_ran = true; return true; };
        w.push(j);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        w.cancel((g_dir / "dropped").string());
        CHECK(!w.is_pending((g_dir / "dropped").string()));
        CHECK(g_released.load() == 1);
        w.flush();
        CHECK(!fs::exists(g_dir / "dropped"));
        CHECK(!after_ran);
        CHECK(w.failures().empty());
    }

    // 10. the exit does not wait out a delay: flush() writes every queued job now, and the destructor with it (a
    //     server's QUIT has a budget - SAGUARO_ENGINE_QUIT_S - the delay must not eat it)
    {
        g_released = 0;   // (each scenario counts its own hand-backs)
        TestWriter w(60.0);
        w.push(make_job("flushed", {4}));
        const auto t0 = std::chrono::steady_clock::now();
        const auto [n, queued] = w.flush();
        CHECK(n == 1 && queued == 1);
        CHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 5.0);
        CHECK(fs::exists(g_dir / "flushed"));
        w.push(make_job("destroyed", {5}));   // (queued under the 60 s delay: the destructor writes it now)
        CHECK(g_released.load() == 1);
    }
    CHECK(fs::exists(g_dir / "destroyed"));
    CHECK(g_released.load() == 2);

    fs::remove_all(g_dir);
    std::printf("glm_slot_writer_test: ok\n");
    return 0;
}
