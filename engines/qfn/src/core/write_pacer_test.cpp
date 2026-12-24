// issue #16 (PLAN-disk-stall-writes) item 3: the session folder's save writes are paced so the page cache's
// unwritten (dirty) pile cannot grow past what the disk takes - a slow disk's stalled writeback then blocks the
// small synchronous writes the server makes to the same filesystem (its log mid-answer, the savings count before
// a `done` event).  The folder's writer thread (never a request's) acts after each save write: a kick starts
// writeback without waiting, and past the dirty cap the writer blocks until the files written since the last wait are on the disk.
// CPU only, no engine: the pacer's decisions on a FAKE CLOCK, and the wiring through SessionDir with a fake
// clock and a fake sync (the real sync_file_range/fsync never runs here).  Fails on: a decision the rules do
// not say, a save the pacing dropped or left unlanded, or a blocking sync where a kick was due.
//
//     c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -pthread -Iengines/qfn/include
//         engines/qfn/src/core/write_pacer_test.cpp engines/qfn/src/core/session_dir.cpp
//         engines/qfn/src/core/session_log.cpp engines/qfn/src/core/conversation_file.cpp
//         -o scratch/write_pacer_test        (-Wno-missing-field-initializers: conversation_file.cpp's own)
//     TMPDIR=scratch scratch/write_pacer_test
#include "saguaro_qfn/core/session_dir.hpp"
#include "saguaro_qfn/core/write_pacer.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// the pacer's sync, recorded instead of run: (path, bytes, blocking) per call
struct Recorder {
    struct Call { std::string path; uint64_t bytes; bool blocking; };
    std::vector<Call> calls;
    double now = 0.0;
    std::function<bool(const std::string&, uint64_t, bool)> fn() {
        return [this](const std::string& p, uint64_t b, bool blocking) {
            calls.push_back(Call{p, b, blocking});
            return true;
        };
    }
    std::function<double()> clock() { return [this] { return now; }; }
};

constexpr size_t kPerToken = 64;   // K bytes a token; V half of it (as stop_save_backlog_test's)

// A small conversation to save: tokens and one K/V layer, as the engine captures a turn.
struct Live {
    SavedConversation s;
    void turn(size_t n, uint32_t seed) {
        s.live.ids.resize(n);
        for (size_t i = 0; i < n; ++i) s.live.ids[i] = int32_t(100 + i + seed * 65536u);
        if (s.kv.empty()) s.kv.emplace_back();
        ConversationKv& k = s.kv[0];
        k.format = 2; k.cells = int64_t(n); k.heads = 1; k.head_dim = 8; k.page_size = 4;
        auto fill = [&](ConversationBuffer& b, size_t per) {
            b.resize(n * per);
            b.visit(0, n * per, [&](uint8_t* p, size_t c, size_t) {
                for (size_t i = 0; i < c; ++i) p[i] = uint8_t(i * 31u + seed);
                return true;
            });
        };
        fill(k.k, kPerToken); fill(k.v, kPerToken / 2);
        s.live.gdn.assign(2000, uint8_t(seed)); s.live.tails.assign(300, uint8_t(seed + 1));
        s.checkpoints.assign(1, s.live);
        s.checkpoints[0].ids.resize(n - 2);
        for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(3 + i);
        s.layer_hi = 48;
        s.cvec = false;
    }
    std::vector<SessionKvSource> sources() const {
        std::vector<SessionKvSource> out;
        for (const ConversationKv& k : s.kv) {
            SessionKvSource src;
            src.format = k.format; src.cells = k.cells; src.heads = k.heads; src.head_dim = k.head_dim; src.page_size = k.page_size;
            src.sizes = {k.k.size(), k.v.size(), 0, 0, 0};
            const ConversationKv* kp = &k;
            src.read = [kp](size_t part, size_t at, void* dst, size_t n) { return (part == 0 ? kp->k : kp->v).read(dst, at, n); };
            out.push_back(std::move(src));
        }
        return out;
    }
    std::shared_ptr<SessionLogTurn> capture() const {
        SavedConversation meta = s;
        meta.kv.clear();
        const std::vector<std::vector<std::array<uint64_t, 5>>> keep{{{0, 0, 0, 0, 0}}};
        auto t = std::make_shared<SessionLogTurn>();
        t->chunk_bytes = 4096;
        std::string e;
        check(session_log_capture(*t, std::move(meta), sources(), {}, &keep, false, e), "captured");
        return t;
    }
};

SessionDir::Options base_options(const fs::path& dir) {
    SessionDir::Options so;
    so.dir = dir.string();
    so.id = SessionFileIdentity{0x77, 0x88};
    so.min_free_bytes = 0;
    so.keep_free_bytes = 0;
    so.max_files = 64;
    so.write_delay = std::chrono::milliseconds(0);
    so.log_format.chunk_bytes = 4096;
    return so;
}

// a queued save landed on its track (the writer took it as it would in a run - not under a flush, which is not
// paced: the stop's flush is the engine's own budget)
bool landed(const std::shared_ptr<SessionTurnTrack>& track, uint64_t seq) {
    for (int i = 0; i < 500; ++i) {
        if (track->broken.load()) return false;
        if (track->written_seq.load() == seq) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

// ---- the decisions, on a fake clock (the rules of write_pacer.hpp) ----

void test_decisions() {
    {   // (off: cap 0 - nothing ever happens, nothing is counted)
        Recorder r;
        WritePacer p(WritePacer::Options{0, 1.0, r.clock(), r.fn()});
        for (int i = 0; i < 5; ++i) check(p.decide("/x/f", 1ull << 30) == PaceAction::none, "cap 0: never any action");
        check(p.dirty() == 0, "cap 0: nothing counted");
    }
    {   // (the shape of a run: kicks between waits, the pile resetting at every wait)
        Recorder r;
        WritePacer p(WritePacer::Options{1000, 1.0, r.clock(), r.fn()});
        check(p.decide("/x/f", 100) == PaceAction::kick, "under the cap, the first write kicks (writeback starts now)");
        check(p.dirty() == 100, "a kick leaves the pile standing (it starts writeback; the disk finishes)");
        check(p.decide("/x/f", 100) == PaceAction::none, "the next write is too soon for another kick");
        r.now = 1.0;
        check(p.decide("/x/f", 100) == PaceAction::kick, "a second later, the kick is due again");
        check(p.decide("/x/f", 800) == PaceAction::wait, "the pile reaches the cap: the writer waits it out");
        check(p.dirty() == 0, "the wait's sync covers everything written so far: the pile resets");
        check(p.decide("/x/f", 50) == PaceAction::none, "after the wait, a kick is not due yet");
        r.now = 2.0;
        check(p.decide("/x/f", 949) == PaceAction::kick, "a second after the wait, the kick is due (the pile under the cap)");
        check(p.dirty() == 999, "the kick leaves the pile standing");
        check(p.decide("/x/f", 51) == PaceAction::wait, "the cap reached: wait");
    }
    {   // (a small cap and a steady write: every save waits - the ceiling holds, nothing is dropped)
        Recorder r;
        WritePacer p(WritePacer::Options{100, 1.0, r.clock(), r.fn()});
        for (int i = 0; i < 10; ++i) check(p.decide("/x/f", 100) == PaceAction::wait, "every save over the cap waits");
        check(p.dirty() == 0, "the pile never stands past the cap");
    }
    {   // (after_write performs: the sync the action says, on the file that was written)
        Recorder r;
        WritePacer p(WritePacer::Options{1000, 1.0, r.clock(), r.fn()});
        check(p.after_write("/x/a", 100) == PaceAction::kick, "after_write: the first kicks");
        r.now = 5.0;
        check(p.after_write("/x/b", 2000) == PaceAction::wait, "after_write: over the cap waits");
        check(r.calls.size() == 3, "a kick, then the wait's sync of both files written since the last wait");
        check(!r.calls[0].blocking && r.calls[0].path == "/x/a" && r.calls[0].bytes == 100, "the kick: a non-blocking sync of the file");
        check(r.calls[1].blocking && r.calls[1].path == "/x/a", "the wait: the earlier file's pile is synced too");
        check(r.calls[2].blocking && r.calls[2].path == "/x/b" && r.calls[2].bytes == 2000, "the wait: a blocking sync of the file");
        check(p.files_since_wait() == 0, "the wait leaves no file pending");
    }
    {   // (the default pace: a kick after every write, one entry per file however often it is extended)
        Recorder r;
        WritePacer p(WritePacer::Options{1000, 0.0, r.clock(), r.fn()});
        for (int i = 0; i < 4; ++i) check(p.after_write(i % 2 ? "/x/a" : "/x/b", 100) == PaceAction::kick, "min_kick 0: every write kicks");
        check(p.files_since_wait() == 2, "two files since the last wait");
        check(p.after_write("/x/a", 600) == PaceAction::wait, "the cap reached: wait");
        size_t blocking = 0;
        for (const Recorder::Call& c : r.calls) blocking += c.blocking ? 1 : 0;
        check(r.calls.size() == 6 && blocking == 2, "four kicks, then one blocking sync per file");
    }
}

// ---- the wiring: SessionDir's writer paces the save writes through the seams ----

void test_folder_wiring(const fs::path& dir) {
    const std::string tag = dir.string();
    {   // (cap 0 - off: the saves land exactly as before, no sync at all)
        Recorder r;
        SessionDir::Options so = base_options(dir / "off");
        so.dirty_cap_bytes = 0;
        so.pace_now = r.clock();
        so.pace_sync = r.fn();
        std::vector<std::string> said;
        so.log = [&](const std::string& m) { said.push_back(m); };
        Live live;
        live.turn(50, 7);
        {
            SessionDir sd(so);
            sd.open();
            auto track = std::make_shared<SessionTurnTrack>();
            SessionTurnJob j;
            j.turn = live.capture();
            j.track = track;
            j.seq = 1; j.base_seq = 0; j.label = "main";
            sd.write_turn(std::move(j));
            sd.flush();
            check(sd.files() == 1, "off: the save lands as before");
            check(!track->broken.load() && track->commit.load() > 0, "off: the track landed");
        }
        check(r.calls.empty(), "off: no sync at all");
    }
    {   // (a cap no save stays under: every save's writer waits it out on the file - and every save lands)
        Recorder r;
        SessionDir::Options so = base_options(dir / "wait");
        so.dirty_cap_bytes = 100;   // (under every save's written bytes, the later ones included: each waits)
        so.pace_now = r.clock();
        so.pace_sync = r.fn();
        Live live;
        live.turn(50, 7);
        {
            SessionDir sd(so);
            sd.open();
            auto track = std::make_shared<SessionTurnTrack>();
            for (int i = 0; i < 3; ++i) {
                SessionTurnJob j;
                j.turn = live.capture();
                j.track = track;
                j.seq = uint64_t(i + 1); j.base_seq = uint64_t(i); j.label = "main";
                sd.write_turn(std::move(j));
                check(landed(track, uint64_t(i + 1)), "wait: every save lands, in order");
            }
            sd.flush();
            check(sd.files() == 1, "wait: the saves are in its one file");
            check(!track->broken.load() && track->saved_tokens.load() == 50, "wait: the track is whole");
        }
        check(r.calls.size() == 3, "wait: one sync per save");
        for (const Recorder::Call& c : r.calls)
            check(c.blocking, "wait: every sync is the blocking kind (the cap was reached every time)");
    }
    {   // (a cap no save reaches: the writer kicks writeback now and then, never waits)
        Recorder r;
        SessionDir::Options so = base_options(dir / "kick");
        so.dirty_cap_bytes = 1ull << 40;
        so.pace_now = r.clock();
        so.pace_sync = r.fn();
        Live live;
        live.turn(50, 7);
        {
            SessionDir sd(so);
            sd.open();
            auto track = std::make_shared<SessionTurnTrack>();
            for (int i = 0; i < 3; ++i) {
                SessionTurnJob j;
                j.turn = live.capture();
                j.track = track;
                j.seq = uint64_t(i + 1); j.base_seq = uint64_t(i); j.label = "main";
                sd.write_turn(std::move(j));
                check(landed(track, uint64_t(i + 1)), "kick: the saves land");
                r.now += 0.1;
            }
            sd.flush();
            check(sd.files() == 1, "kick: the saves are in its one file");
        }
        check(!r.calls.empty(), "kick: writeback is started");
        for (const Recorder::Call& c : r.calls) check(!c.blocking, "kick: never a blocking sync under the cap");
        check(r.calls.size() == 3, "kick: the folder's writer kicks writeback after every save");
    }
    (void) tag;
}

}  // namespace

int main() {
#ifdef _WIN32
    _putenv_s("SAGUARO_CKPT_SPREAD", "0");
#else
    setenv("SAGUARO_CKPT_SPREAD", "0", 1);
#endif
    // env-reads-1313-settings: the dirty cap is the setting dirty_cap_mb now - the options name it and the
    // SessionDir constructor reads no env, so no ambient value can override it (the unsetenv this replaced
    // guarded the constructor's SAGUARO_DIRTY_CAP_MB read, which is gone)
    test_decisions();
    const fs::path dir = fs::temp_directory_path() / ("saguaro-write-pacer-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    test_folder_wiring(dir);
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("write_pacer_test: %d checks, all passed\n", checks);
    return 0;
}