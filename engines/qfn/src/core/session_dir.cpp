// --session-dir: a folder of session files, one per conversation (session_dir.hpp).
#include "saguaro/program/session_cap.hpp"
#include "saguaro_qfn/core/session_dir.hpp"
#include "saguaro_qfn/core/idle_host_ram.hpp"
#include "saguaro_qfn/core/progress.hpp"
#include "saguaro_qfn/platform/io_prio.hpp"
#include "saguaro_qfn/platform/thread_name.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <random>
#include <system_error>
#include <unordered_map>
#include <utility>

#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace fs = std::filesystem;

namespace strata::core {
namespace {

// PLAN-ple-disk-stalls item 2: the folder's threads - the writer, the preloader and the reader pool - move
// conversation files over the drive decode's PLE row reads live on, so they run at idle I/O priority: their
// requests go only when the drive has nothing else pending, and a 2-3 GB session save or a 5 GB conversation
// pre-read cannot hold a decoding slot's row reads in D (__iomap_dio_rw) behind it (the 12-07 captures'
// finding E).  SAGUARO_SESSION_IO_PRIO: "idle" (the default), "be" (the lowest best-effort) or "normal" (the
// old behaviour - the card script's A/B arm).  The PLE reader's own threads keep their normal priority: the
// session I/O gives way, decode does not.
strata::platform::IoPrio session_io_prio() {
    // (review N5: read once per run - the writer, the fetch pool and the preloader all take the run's one arm,
    //  unambiguous by construction even if the environment were to change underfoot; a function-local static's
    //  init is thread-safe, and open() reads it before the threads are spawned anyway)
    static const strata::platform::IoPrio prio = [] {
        const char* v = std::getenv("SAGUARO_SESSION_IO_PRIO");
        if (v != nullptr) {
            if (std::strcmp(v, "normal") == 0) return strata::platform::IoPrio::Normal;
            if (std::strcmp(v, "be") == 0) return strata::platform::IoPrio::BeLow;
        }
        return strata::platform::IoPrio::Idle;
    }();
    return prio;
}

bool same_head(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.ids == b.ids && a.imgs == b.imgs;
}

// a's tokens and images are the start of b's
bool head_prefix(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    if (a.ids.empty() || a.ids.size() > b.ids.size() || a.imgs.size() > b.imgs.size()) return false;
    return std::equal(a.ids.begin(), a.ids.end(), b.ids.begin()) &&
           std::equal(a.imgs.begin(), a.imgs.end(), b.imgs.begin());
}

// what a file written from `image` (its kept checkpoints: the spread set, or the deepest one alone) holds, for the
// index - without reading it back
SessionPeek peek_of(const SavedConversation& image, uint64_t bytes) {
    SessionPeek p;
    p.live.ids = image.live.ids;
    p.live.imgs = image.live.imgs;
    p.cvec = image.cvec;
    p.bytes = bytes;
    p.version = image.stage_images.empty() ? 1 : 2;
    bool aligned = !image.checkpoints.empty();
    for (const auto& st : image.stage_images) aligned = aligned && st.checkpoints.size() == image.checkpoints.size();
    if (aligned) {
        const ConversationCheckpoint* deepest = session_deepest_checkpoint(image.checkpoints);   // the file's one
        p.deepest.ids = deepest->ids;
        p.deepest.imgs = deepest->imgs;
        // its floor: the deepest other one the file carries (session_checkpoint_indexes), as the readers find it
        const ConversationCheckpoint* floor = nullptr;
        for (const size_t i : session_checkpoint_indexes(image.checkpoints)) {
            const ConversationCheckpoint& c = image.checkpoints[i];
            if (c.ids.size() < deepest->ids.size() && (!floor || c.ids.size() > floor->ids.size())) floor = &c;
        }
        if (floor != nullptr) {
            p.floor.ids = floor->ids;
            p.floor.imgs = floor->imgs;
        }
        for (const size_t i : session_checkpoint_indexes(image.checkpoints)) {
            const ConversationCheckpoint& c = image.checkpoints[i];
            if (&c != deepest && &c != floor) session_peek_start(p, c);
        }
    }
    return p;
}

// what a file takes on the disk: its allocated blocks (a sparse or preallocated file counts as it is)
uint64_t on_disk_bytes(const fs::path& p) {
#ifndef _WIN32
    struct stat st {};
    if (::stat(p.c_str(), &st) == 0) return (uint64_t) st.st_blocks * 512u;
#endif
    std::error_code ec;
    const uint64_t n = (uint64_t) fs::file_size(p, ec);
    return ec ? 0 : n;
}

// the removed q36 runtime's saves (1.2.x Qwen4-35B-A3B, "q36-<hex>.q36log") in the same folder: nothing reads them
constexpr const char* kQ36LogExt = ".q36log";

std::string random_name(const char* ext = ".session") {
    std::random_device rd;
    const uint64_t v = (uint64_t) rd() << 32 ^ rd();
    char b[40];
    std::snprintf(b, sizeof b, "%016" PRIx64, v);
    return std::string(b) + ext;
}

} // namespace

std::string SessionDirCap::why() const {
    char b[360];
    const double G = 1e9;
    if (!disk)
        std::snprintf(b, sizeof b, "%.1f GB (%s; the disk's free space unknown)", (double) bytes / G,
                      fixed ? "--session-dir-gib" : "the default");
    else
        std::snprintf(b, sizeof b, "%.1f GB = %s%.1f GB free on disk + %.1f GB in the folder - %.1f GB kept free "
                      "(%s; %.1f GB disk)%s", (double) bytes / G, fixed && bytes == fixed ? "--session-dir-gib; disk: " : "",
                      (double) free / G, (double) folder / G, (double) keep / G,
                      keep ? "the reserve" : "--session-dir-no-reserve", (double) total / G,
                      fixed && bytes < fixed ? " (under --session-dir-gib)" : "");
    return b;
}

SessionDirCap session_dir_cap(uint64_t fixed_bytes, bool have_disk, uint64_t free_bytes, uint64_t total_bytes,
                              uint64_t folder_bytes, uint64_t keep_bytes) {
    SessionDirCap c;
    c.fixed = fixed_bytes;
    c.disk = have_disk;
    c.free = free_bytes;
    c.total = total_bytes;
    c.folder = folder_bytes;
    if (!have_disk) {
        c.bytes = fixed_bytes ? fixed_bytes : 64ull << 30;
        return c;
    }
    c.keep = keep_bytes;
    const uint64_t room = free_bytes + folder_bytes;
    const uint64_t disk = room > c.keep ? room - c.keep : 0;   // (keep 0: the whole disk may fill)
    c.bytes = fixed_bytes ? std::min(fixed_bytes, disk) : disk;
    return c;
}

SessionDir::SessionDir(Options o) : o_(std::move(o)), preload_limits_(o_.limits) {
    preload_limits_.admit_mapped = nullptr;
    idle_ram_givers().add(this, [this] { return drop_pre_reads(); });
    // SAGUARO_CKPT_LIVE_REUSE (session_log.hpp): a checkpoint state the file already holds as its previous live
    // state is reused instead of written again - off by default (save-write-volume: ~118 MB of state per turn)
    if (const char* v = std::getenv("SAGUARO_CKPT_LIVE_REUSE")) o_.log_format.checkpoint_live_reuse = std::atoi(v) != 0;
    // save-tuning (PLAN-save-tuning): the write-behind delay, the minimum length for a turn save and the day's
    // write budget - all off (today's behaviour) unless set; a negative or garbage value is off too
    if (const char* v = std::getenv("SAGUARO_TURN_SAVE_DELAY_S")) {
        const long long s = std::atoll(v);
        o_.turn_save_delay = std::chrono::seconds(s > 0 ? s : 0);
    }
    if (const char* v = std::getenv("SAGUARO_TURN_SAVE_MIN_TOKENS")) {
        const long long n = std::atoll(v);
        o_.turn_save_min_tokens = n > 0 ? (uint64_t) n : 0;
    }
    if (const char* v = std::getenv("SAGUARO_WRITE_BUDGET_GIB")) {
        const double g = std::atof(v);
        o_.write_budget_bytes = g > 0.0 ? (uint64_t) (g * double(1ull << 30)) : 0;
    }
    // PLAN-disk-stall-writes (issue #16) item 3: the save writes' dirty cap - the pile of unwritten bytes the
    // folder's writer lets stand before it blocks on a full sync of what it wrote (0: pacing off).
    // env-reads-1313-settings: the cap is the setting dirty_cap_mb now (was SAGUARO_DIRTY_CAP_MB; the old
    // env name still applies through the settings reader's legacy_env_settings shim) - the options carry
    // it (generate.cpp: o.settings.switches.dirty_cap_mb), so nothing is read here.
    pacer_.configure(WritePacer::Options{o_.dirty_cap_bytes, 0.0, o_.pace_now, o_.pace_sync});
}

SessionDir::~SessionDir() {
    idle_ram_givers().remove(this);
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        flushing_ = true;   // the writer writes what is queued before it stops
        // F10: no request is coming to take a queued job now - settle every pending one (a request still waiting
        // on a job that will never be read is let go, to read inline), drop them, and wake the readers so they
        // see stop_.  The settled-and-untaken jobs go with the folder.
        for (auto& j : fetch_jobs_) j->settle(std::nullopt, 0, false);
        fetch_jobs_.clear();
        fetch_ready_.clear();
    }
    cv_.notify_all();
    fetch_cv_.notify_all();
    if (preloader_.joinable()) preloader_.join();
    if (writer_.joinable()) writer_.join();
    for (std::thread& t : fetchers_)
        if (t.joinable()) t.join();
}

void SessionDir::say(const std::string& m) const {
    if (o_.log) o_.log(m);
}

bool SessionDir::supersedes(const ConversationCheckpoint& newer_live, const std::vector<ConversationCheckpoint>& newer_chain,
                            const SessionPeek& older) {
    // the same conversation further on: its live tokens continue the older file's
    if (head_prefix(older.live, newer_live)) return true;
    // or the older file's deepest checkpoint is held by the newer chain (#342's rule: a client that rewrote the tail)
    if (older.deepest.ids.empty()) return false;
    if (same_head(older.deepest, newer_live)) return true;
    for (const auto& c : newer_chain)
        if (same_head(older.deepest, c)) return true;
    return false;
}

void SessionDir::open() {
    std::error_code ec;
    fs::create_directories(o_.dir, ec);
    std::vector<std::pair<fs::file_time_type, Entry>> found;
    uint64_t retired_bytes = 0;
    size_t retired_n = 0;
    // a temporary file an interrupted write left (conversation_file.cpp / session_log.cpp: ".<name>.<hex>.tmp") is from
    // an earlier run - this engine has written nothing yet: it counted toward the cap and was never cleaned
    const fs::file_time_type started = fs::file_time_type::clock::now();
    for (const auto& de : fs::directory_iterator(o_.dir, ec)) {
        std::error_code tc;
        if (!de.is_regular_file(tc) || de.path().extension() != ".tmp") continue;
        if (de.last_write_time(tc) >= started || tc) continue;
        const uint64_t sz = disk_bytes_of(de.path().string());
        if (!fs::remove(de.path(), tc) || tc) continue;
        say("drop " + de.path().string() + " (a write an earlier run did not finish)");
        std::lock_guard<std::mutex> lk(mu_);
        note_locked("deleted", 0, sz, 0, "stray");
    }
    for (const auto& de : fs::directory_iterator(o_.dir, ec)) {
        if (de.is_regular_file() && de.path().extension() == kQ36LogExt) {
            const uint64_t sz = disk_bytes_of(de.path().string());
            std::error_code rc;
            fs::remove(de.path(), rc);
            say("drop " + de.path().string() + " (a save of the removed q36 runtime: nothing reads it)");
            std::lock_guard<std::mutex> lk(mu_);
            note_locked("deleted", 0, rc ? 0 : sz, 0, "foreign");
            continue;
        }
        const bool log = de.path().extension() == kSessionLogExt;
        if (!de.is_regular_file() || (de.path().extension() != ".session" && !log)) continue;
        if (log && !session_log_supported()) continue;   // (not this build's to judge)
        Entry e;
        e.path = de.path().string();
        e.log = log;
        // a Mac save from before the position fix (its K/V holds wrong rotations): never continued - a cache, so it
        // goes like any save of another identity, counted in one line instead of one per file
        if (session_file_retired(e.path, o_.id) || session_file_retired(e.path, o_.id_yarn)) {
            const uint64_t sz = disk_bytes_of(e.path);
            std::error_code rc;
            if (fs::remove(de.path(), rc) && !rc) {
                ++retired_n;
                retired_bytes += sz;
                std::lock_guard<std::mutex> lk(mu_);
                note_locked("deleted", 0, sz, 0, "foreign");
            }
            continue;
        }
        std::string err;
        auto peek = [&](const SessionFileIdentity& id) {
            return log ? session_log_peek(e.path, id, e.peek, err) : session_file_peek(e.path, id, e.peek, err);
        };
        if (!peek(o_.id) && (o_.id_yarn.config == 0 || !peek(o_.id_yarn))) {
            say("drop " + e.path + " (" + err + ")");
            const uint64_t sz = (uint64_t) fs::file_size(de.path(), ec);
            fs::remove(de.path(), ec);
            std::lock_guard<std::mutex> lk(mu_);
            note_locked("deleted", 0, ec ? 0 : sz, 0, "foreign");
            continue;
        }
        const auto ft = de.last_write_time(ec);
#if defined(_MSC_VER)   // (MSVC's file_clock has no to_sys: C++20's clock_cast)
        e.used = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
            std::chrono::clock_cast<std::chrono::system_clock>(ft));
#else
        e.used = std::chrono::time_point_cast<std::chrono::system_clock::duration>(std::chrono::file_clock::to_sys(ft));
#endif
        found.emplace_back(ft, std::move(e));
    }
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& f : found) {
        f.second.seq = ++seq_;
        entries_.push_back(std::move(f.second));
    }
    if (retired_n)
        say("removed " + std::to_string(retired_n) + " conversation file(s), " + std::to_string(retired_bytes >> 20) +
            " MiB, saved by an earlier build with wrong token positions (not continued)");
    enforce_caps_locked();
    const Usage u = usage_locked();
    uint64_t total = 0;
    for (uint64_t b : u.entry) total += b;
    say(std::to_string(entries_.size()) + " conversation file(s), " + std::to_string(total >> 20) + " MiB in " + o_.dir);
    if (u.total > total)
        say(std::to_string((u.total - total) >> 20) + " MiB of other files in the folder count toward its cap");
    state_locked();   // first: the server's "opened" line names the count from it
    note_locked("opened", 0, total, 0, "start");
    // (PLAN-ple-disk-stalls item 2: the folder's own threads give way to decode's I/O - one line says so, the
    //  "normal" arm of the card script's A/B is silent, and where the platform has no per-thread block-I/O knob
    //  (Windows, macOS: set_thread_io_prio is a no-op there) the line is silent too - the class was never set,
    //  and docs/SETTINGS.md's row says the knob is Linux's)
    if (session_io_prio() != strata::platform::IoPrio::Normal &&
        strata::platform::thread_io_prio_available())
        say(std::string("the folder's writer, preloader and reader pool run at ") +
            (session_io_prio() == strata::platform::IoPrio::Idle ? "idle" : "lowest best-effort") +
            " I/O priority: decode's PLE reads go first (SAGUARO_SESSION_IO_PRIO=normal keeps the old behaviour)");
    writer_ = std::thread([this] { strata::platform::set_thread_io_prio(session_io_prio()); writer_loop(); });
    // F10: the reader pool (fetch_threads > 0): threads waiting on submit_fetch's queue, reading returning
    // conversations' files while the serve loop is elsewhere.  Started here, next to the writer.
    for (size_t i = 0; i < o_.fetch_threads; ++i) {
        fetchers_.emplace_back([this, i] {
#if !defined(_WIN32)
            strata::platform::name_this_thread("saguaro-sessrd", (int) i);
#endif
            strata::platform::set_thread_io_prio(session_io_prio());
            fetch_loop();
        });
    }
}

void SessionDir::start_preload() {
    if (o_.preload_bytes == 0 || o_.preload_files == 0) return;
    preloader_ = std::thread([this] { strata::platform::set_thread_io_prio(session_io_prio()); preload_loop(); });
}

void SessionDir::write(std::shared_ptr<const SavedConversation> image) {
    if (!image || image->live.ids.empty()) return;
    // P125x: a conversation parked WITH a paused prompt read has no file (the format carries no pause: the rows
    // would go and the cells above the pause would read back as complete).  The park path never queues one
    // (generate.cpp's `!parked_paused`) and neither does a release (park_release.hpp); refusing here keeps any
    // future caller from breaking the invariant that reloads never see half-written cells as live.
    if (image->paused()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // a queued image of the same conversation, older: this one replaces it (never written twice)
        jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(), [&](const Job& j) {
            return SessionDir::supersedes(image->live, image->checkpoints, peek_of(*j.image, 0));
        }), jobs_.end());
        jobs_.push_back({std::move(image), std::chrono::steady_clock::now() + o_.write_delay});
    }
    cv_.notify_all();
}

void SessionDir::claim(const SavedConversation* image) {
    std::unique_lock<std::mutex> lk(mu_);
    jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(), [&](const Job& j) { return j.image.get() == image; }),
                jobs_.end());
    if (writing_ != image) return;
    // The running write is cancelled: it stops before its next block (or before its flush) and removes its temporary
    // file.  It used to be waited for to the end - 81 s for a 611K conversation (9 GB) - while the request that took
    // the conversation back sat here.  What is left to wait for is one block, or a flush or publish already started.
    // It beats only when the write moved, so a write that hangs still ends in the watchdog; a step that blocks in one
    // call (the file's flush) gets its allowance, as in the SAVE command.
    wait_write_locked(lk, image, "request: waiting for its session file write to stop");
}

// claim / fetch: the running write of `image` cancelled and waited for until it has stopped (see claim)
void SessionDir::wait_write_locked(std::unique_lock<std::mutex>& lk, const SavedConversation* image, const char* what) {
    write_cancel_.store(image, std::memory_order_relaxed);
    progress_at(what);
    uint64_t seen = UINT64_MAX;
    while (writing_ == image) {
        const uint64_t moved = write_moved_.load(std::memory_order_relaxed);
        if (moved != seen) {
            seen = moved;
            const uint64_t blocking = write_blocking_.load(std::memory_order_relaxed);
            progress_allow(blocking != 0 ? session_phase_limit_s(blocking) : 0);
        }
        cv_.wait_for(lk, std::chrono::seconds(1));
    }
    write_cancel_.store(nullptr, std::memory_order_relaxed);
    progress_allow(0);
    progress_at("request");
}

SessionDir::Saved SessionDir::saved(const std::shared_ptr<const SavedConversation>& image) const {
    if (!image) return Saved::no;
    std::lock_guard<std::mutex> lk(mu_);
    if (writing_ == image.get()) return Saved::writing;
    for (const Job& j : jobs_)
        if (j.image == image) return Saved::queued;
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(image->checkpoints);
    for (const Entry& e : entries_) {
        if (e.state == State::writing || e.peek.cvec != image->cvec) continue;
        // its own file, or a file of this conversation further on (supersedes()'s rules, the file being the newer)
        if (e.image.lock() == image || head_prefix(image->live, e.peek.live) ||
            (deepest != nullptr && !deepest->ids.empty() &&
             (same_head(*deepest, e.peek.live) || same_head(*deepest, e.peek.deepest))))
            return Saved::yes;
    }
    return Saved::no;
}

size_t SessionDir::expedite(const SavedConversation* image) {
    size_t n = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = std::chrono::steady_clock::now();
        for (Job& j : jobs_)
            if ((image != nullptr ? j.image.get() == image : j.image.use_count() == 1) && j.due > now) {
                j.due = now;
                ++n;
            }
        // the writer takes the front job when it is due: the ones moved up go first, in their order
        std::stable_sort(jobs_.begin(), jobs_.end(), [](const Job& a, const Job& b) { return a.due < b.due; });
    }
    if (n) cv_.notify_all();
    return n;
}

uint64_t SessionDir::orphan_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t n = 0;
    for (const Job& j : jobs_)
        if (j.image.use_count() == 1) n += j.image->bytes();
    // (the running write: the writer's job and writing_img_)
    if (writing_img_ && writing_img_.use_count() == 2) n += writing_img_->bytes();
    return n;
}

void SessionDir::flush() {
    std::unique_lock<std::mutex> lk(mu_);
    flushing_ = true;
    cv_.notify_all();
    cv_.wait(lk, [&] { return jobs_.empty() && writing_ == nullptr && turn_jobs_.empty() && !turn_busy_ && !turn_waiting_; });
    flushing_ = stop_;
}

bool SessionDir::flush_until(std::chrono::steady_clock::time_point deadline, const char* what) {
    std::unique_lock<std::mutex> lk(mu_);
    const auto queued = [&] { return jobs_.size() + turn_jobs_.size() + (writing_ != nullptr ? 1 : 0) + (turn_waiting_ ? 1 : 0); };
    if (what != nullptr)
        say(std::string("flushing ") + std::to_string(queued()) + " session write(s) at " + what);
    const auto t0 = std::chrono::steady_clock::now();
    flushing_ = true;
    cv_.notify_all();
    const auto done = [&] { return jobs_.empty() && writing_ == nullptr && turn_jobs_.empty() && !turn_busy_ && !turn_waiting_; };
    bool ok = done();
    if (!ok) {
        const auto left = deadline - std::chrono::steady_clock::now();
        if (left > std::chrono::steady_clock::duration::zero()) ok = cv_.wait_for(lk, left, done);
    }
    flushing_ = stop_;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (what != nullptr)
        say(ok ? "flush done after " + std::to_string((long long) (s * 1000.0)) + " ms"
               : "flush TIMED OUT after " + std::to_string((long long) s) + " s: " + std::to_string(queued()) +
                     " write(s) still queued");
    return ok;
}

void SessionDir::drop_queued() {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t n = jobs_.size() + turn_jobs_.size();
    jobs_.clear();
    for (SessionTurnJob& j : turn_jobs_) j.track->broken = true;   // its turn did not land: the next one goes whole
    turn_jobs_.clear();
    if (writing_ != nullptr) write_cancel_.store(writing_, std::memory_order_relaxed);   // stops at its next block
    // (a running turn save, too: the deadline its cancel test reads is now)
    exit_deadline_.store(std::max<int64_t>(1, std::chrono::steady_clock::now().time_since_epoch().count()),
                         std::memory_order_relaxed);
    cv_.notify_all();
    say("dropped " + std::to_string(n) + " queued write(s) at exit: what is on disk is what the last turn left");
}

size_t SessionDir::files() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

uint64_t SessionDir::bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return usage_locked().total;
}

uint64_t SessionDir::cap_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cap_bytes_;
}

SessionWriteOptions SessionDir::write_options() {
    SessionWriteOptions wo;
    wo.min_free_bytes = o_.min_free_bytes;
    // the folder makes room under its cap before anything is written (the write's own file is in use: it stays)
    wo.room = [this](uint64_t bytes, std::string& why) {
        std::lock_guard<std::mutex> lk(mu_);
        return make_room_locked(bytes, &why);
    };
    return wo;
}

void SessionDir::writer_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (!turn_jobs_.empty()) {
            // save-tuning (SAGUARO_WRITE_BUDGET_GIB): the day's budget is spent - the oldest queued turn save
            // goes first (the conversation least likely to return: an active one's next turn queues a new
            // save), its track gapped so the conversation's next one re-bases on the file.  (flushing_: at
            // exit and in the destructor every queued save is written, budget or not.)
            if (!flushing_ && over_budget_locked()) {
                SessionTurnJob j = std::move(turn_jobs_.front());
                turn_jobs_.pop_front();
                j.track->gap(j.seq);
                char b[240];
                std::snprintf(b, sizeof b, "turn save (%s) dropped: the day's write budget (%.1f GiB) is spent; "
                                 "the conversation's next save re-bases on its file", j.label.c_str(),
                              double(o_.write_budget_bytes) / double(1ull << 30));
                say(b);
                note_locked("turn_dropped", j.turn->meta.live.ids.size(), 0, 0, "budget");
                cv_.notify_all();
                continue;
            }
            // save-tuning (SAGUARO_TURN_SAVE_DELAY_S): a write-behind save waits out its delay - a not-yet-due
            // one does not hold the writer (a background write whose own delay ran goes first) and the writer
            // waits for the delay instead of spinning.  (delay 0 - today: due at once, written as before.)
            if (flushing_ || turn_jobs_.front().due <= now) {
                turn_write(lk);
                continue;
            }
        }
        if (jobs_.empty()) {
            if (turn_jobs_.empty()) {
                if (stop_) return;
                cv_.wait(lk);
            } else {
                cv_.wait_until(lk, turn_jobs_.front().due);   // the write-behind save's due (a notify wakes it too)
            }
            continue;
        }
        if (!flushing_ && jobs_.front().due > now) {
            auto until = jobs_.front().due;
            if (!turn_jobs_.empty() && turn_jobs_.front().due < until) until = turn_jobs_.front().due;
            cv_.wait_until(lk, until);   // (a turn job's due or notify wakes it too)
            continue;
        }
        Job job = std::move(jobs_.front());
        jobs_.pop_front();
        writing_ = job.image.get();
        writing_img_ = job.image;

        // an appending file of this conversation is extended (the newest one, when a rewritten tail left several)
        const bool use_log = o_.append && session_log_supported();
        std::string path;
        bool extend = false;
        if (use_log) {
            size_t best = entries_.size();
            for (size_t i = 0; i < entries_.size(); ++i)
                if (entries_[i].log && entries_[i].state == State::idle && entries_[i].peek.cvec == job.image->cvec &&
                    supersedes(job.image->live, job.image->checkpoints, entries_[i].peek) &&
                    (best == entries_.size() || entries_[i].seq > entries_[best].seq))
                    best = i;
            if (best != entries_.size()) {
                entries_[best].state = State::writing;
                path = entries_[best].path;
                extend = true;
            }
        }
        if (path.empty()) path = (fs::path(o_.dir) / random_name(use_log ? kSessionLogExt : ".session")).string();
        const bool paced = !flushing_;   // (the stop's flush is not paced: read under the lock, used after the write)
        lk.unlock();

        SessionWriteOptions wo = write_options();
        wo.deepest_checkpoint_only = true;
        wo.progress = [this](uint64_t, uint64_t) {
            write_blocking_.store(0, std::memory_order_relaxed);
            write_moved_.fetch_add(1, std::memory_order_relaxed);
            if (o_.write_block) o_.write_block();
        };
        wo.phase = [this](const char*, uint64_t bytes) {
            write_blocking_.store(bytes, std::memory_order_relaxed);
            write_moved_.fetch_add(1, std::memory_order_relaxed);
        };
        const SavedConversation* const img = job.image.get();
        wo.cancelled = [this, img] { return write_cancel_.load(std::memory_order_relaxed) == img || past_exit_deadline(); };
        size_t written = 0;
        std::string err;
        SessionStatus st;
        const auto t0 = std::chrono::steady_clock::now();
        SessionLogStats ls;
        const bool ok = use_log ? session_log_save(path, *job.image, id_of(*job.image), ls, err, wo, &st, o_.log_format)
                                : session_file_write(path, *job.image, id_of(*job.image), written, err, wo, &st);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // PLAN-disk-stall-writes (issue #16) item 3: as the turn save's pace above - the writer thread's own
        if (ok && paced) pacer_.after_write(path, use_log ? ls.written_bytes : (uint64_t) written);

        lk.lock();
        writing_ = nullptr;
        writing_img_.reset();
        if (extend && !ok)   // (its file is as its last commit left it)
            for (Entry& e : entries_)
                if (e.path == path && e.state == State::writing) e.state = State::idle;
        if (ok) {
            note_rate_locked(use_log ? ls.written_bytes : (uint64_t) written, s);
            if (use_log) note_tracks_moved_locked(path, ls.commit, (int64_t) job.image->live.ids.size());
            add_written_locked(path, *job.image, use_log ? (size_t) ls.file_bytes : written, s, "wrote", nullptr,
                               job.image, use_log ? &ls : nullptr);
        } else if (write_cancel_.load(std::memory_order_relaxed) == job.image.get()) {
            say("write of " + std::to_string(job.image->live.ids.size()) + " tokens stopped after " +
                std::to_string((long long) (s * 1000.0)) + " ms: the conversation was taken back");
            note_locked("write_cancelled", job.image->live.ids.size(), 0, s * 1000.0, "claim");
        } else {
            say("write failed: " + err);
            note_locked("write_failed", job.image->live.ids.size(), 0, s * 1000.0, "error");
        }
        job.image.reset();   // an image evicted from the cache meanwhile is freed here, outside the cache's budget
        cv_.notify_all();
    }
}

void SessionDir::write_turn(SessionTurnJob job) {
    if (!job.turn || !job.track || job.turn->meta.live.ids.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // (its place's file stays while the place holds the conversation: the caller drops the track when it changes)
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [](const auto& w) { return w.expired(); }), tracks_.end());
        if (std::none_of(tracks_.begin(), tracks_.end(), [&](const auto& w) { return w.lock() == job.track; }))
            tracks_.push_back(job.track);
        // save-tuning: a save the policy refuses leaves the track gapped - the conversation's next capture
        // re-bases on the file's last landed save instead of continuing a chain that never landed
        if (o_.turn_save_min_tokens > 0 && job.turn->meta.live.ids.size() < o_.turn_save_min_tokens) {
            job.track->gap(job.seq);
            say("turn save (" + job.label + ") dropped: shorter than " + std::to_string(o_.turn_save_min_tokens) +
                " tokens (SAGUARO_TURN_SAVE_MIN_TOKENS); its next turn is saved when it is longer");
            note_locked("turn_dropped", job.turn->meta.live.ids.size(), 0, 0, "min tokens");
            cv_.notify_all();
            return;
        }
        if (over_budget_locked()) {
            job.track->gap(job.seq);
            char b[240];
            std::snprintf(b, sizeof b, "turn save (%s) dropped: the day's write budget (%.1f GiB) is spent; "
                             "the conversation's next save re-bases on its file", job.label.c_str(),
                          double(o_.write_budget_bytes) / double(1ull << 30));
            say(b);
            note_locked("turn_dropped", job.turn->meta.live.ids.size(), 0, 0, "budget");
            cv_.notify_all();
            return;
        }
        job.due = std::chrono::steady_clock::now() + o_.turn_save_delay;   // (delay 0 - today: due at once)
        turn_jobs_.push_back(std::move(job));
    }
    cv_.notify_all();
}

void SessionDir::cancel_turn(SessionTurnTrack* track, const char* why, bool only_deltas) {
    if (!track) return;
    std::lock_guard<std::mutex> lk(mu_);
    const auto now = std::chrono::steady_clock::now();
    bool dropped = false;
    for (auto it = turn_jobs_.begin(); it != turn_jobs_.end();) {
        // a due save is left to the writer (it is about to land, or lands now); only the write-behind ones go
        if (it->track.get() == track && it->due > now && (!only_deltas || it->turn->delta())) {
            note_locked("turn_dropped", it->turn->meta.live.ids.size(), 0, 0, why);
            track->gap(it->seq);   // the file holds only what landed: the next capture re-bases on it
            it = turn_jobs_.erase(it);
            dropped = true;
        } else {
            ++it;
        }
    }
    if (dropped) cv_.notify_all();
}

uint64_t SessionDir::whole_on_its_way(const SessionTurnTrack* track) const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t seq = turn_taken_ && turn_taken_track_.get() == track && !turn_taken_->delta() ? turn_taken_seq_ : 0;
    for (const SessionTurnJob& j : turn_jobs_)
        if (j.track.get() == track && !j.turn->delta()) seq = std::max(seq, j.seq);
    return seq;
}

void SessionDir::turn_write(std::unique_lock<std::mutex>& lk) {
    SessionTurnJob j = std::move(turn_jobs_.front());
    turn_jobs_.pop_front();
    turn_taken_ = j.turn;
    turn_taken_track_ = j.track;
    turn_taken_seq_ = j.seq;
    const SavedConversation& meta = j.turn->meta;
    const bool delta = j.turn->delta();
    std::string path, why;
    auto take = [&](size_t i) { entries_[i].state = State::writing; path = entries_[i].path; };
    if (delta) {
        // save-tuning: a rebased capture (its track was gapped - a write-behind save was dropped) re-based its
        // keep mask on the file's last landed save, so the written_seq check does not apply: save_core verifies
        // the chunks the delta leaves out are in the file (chunk hashes are content-addressed per position, and
        // K/V cells below the landed save are the same bytes in any later commit of the same conversation)
        if (j.track->broken.load() || (!j.rebased && j.track->written_seq.load() != j.base_seq) || j.track->path.empty())
            why = "the turn save before it did not land";
        else {
            for (size_t i = 0; i < entries_.size() && path.empty(); ++i)
                if (entries_[i].path == j.track->path && entries_[i].log && entries_[i].state == State::idle) take(i);
            // save-race-followups (b): the file is being read (a request's pre-read or the preload -
            // its entry is loading): the delta waits for the read to finish and lands on it, instead
            // of being dropped ("its file is gone or in use", the track broken, the request's wait
            // ending "it did not land").  The read is bounded (the file's own read), the writer is
            // the only thread that writes, and a request's thread never waits here - the queue waits.
            // (turn_waiting_: the drains - flush, flush_until - count the wait, the job being out of
            // turn_jobs_ and turn_busy_ not set yet; stop_ ends it at the shutdown's worst case)
            if (path.empty()) {
                turn_waiting_ = true;
                cv_.wait(lk, [&] {
                    if (stop_) return true;
                    for (const Entry& e : entries_)
                        if (e.path == j.track->path && e.log && e.state == State::loading) return false;
                    return true;
                });
                turn_waiting_ = false;
                cv_.notify_all();
                for (size_t i = 0; i < entries_.size() && path.empty(); ++i)
                    if (entries_[i].path == j.track->path && entries_[i].log && entries_[i].state == State::idle) take(i);
            }
            if (path.empty()) why = "its file is gone or in use";
        }
    } else {
        // its own file first (the same place's conversation, perhaps rewound far back), else one it supersedes
        size_t best = entries_.size();
        for (size_t i = 0; i < entries_.size() && !j.track->path.empty(); ++i)
            if (entries_[i].path == j.track->path && entries_[i].log && entries_[i].state == State::idle) best = i;
        for (size_t i = 0; i < entries_.size() && j.track->path.empty(); ++i)
            if (entries_[i].log && entries_[i].state == State::idle && entries_[i].peek.cvec == meta.cvec &&
                // (also a file whose deepest checkpoint starts this conversation: the same one after a rewind, when the
                // chain's copy of that checkpoint is gone - a turn save names only the newest, a restore keeps what it reused)
                (supersedes(meta.live, meta.checkpoints, entries_[i].peek) || head_prefix(entries_[i].peek.deepest, meta.live)) &&
                (best == entries_.size() || entries_[i].seq > entries_[best].seq))
                best = i;
        if (best != entries_.size()) take(best);
    }
    if (!why.empty()) {
        turn_taken_.reset();
        turn_taken_track_.reset();
        j.track->broken = true;
        say("turn save (" + j.label + ") skipped: " + why + "; the next one is written whole");
        note_locked("turn_skipped", meta.live.ids.size(), 0, 0, j.label.c_str());
        cv_.notify_all();
        return;
    }
    const bool extend = !path.empty();
    if (!extend) path = (fs::path(o_.dir) / random_name(kSessionLogExt)).string();
    turn_busy_ = true;
    turn_writing_ = j.turn;
    const bool paced = !flushing_;   // (the stop's flush is not paced: read under the lock, used after the write)
    lk.unlock();
    SessionWriteOptions wo = write_options();
    wo.deepest_checkpoint_only = true;
    wo.progress = [this](uint64_t, uint64_t) { if (o_.write_block) o_.write_block(); };
    wo.cancelled = [this] { return past_exit_deadline(); };   // (drop_queued at exit: it stops at its next block)
    SessionLogStats ls;
    std::string err;
    SessionStatus st;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = session_log_save_turn(path, *j.turn, j.track->commit.load(), id_of(meta), ls, err, wo, &st, o_.log_format);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // PLAN-disk-stall-writes (issue #16) item 3: the writer thread's own pace of the save writes - start
    // writeback, or wait the dirty cap out on this file - never on a request's thread, and not at the stop's
    // flush (its budget is the engine's to grant)
    if (ok && paced) pacer_.after_write(path, ls.written_bytes);
    lk.lock();
    turn_busy_ = false;
    turn_writing_.reset();
    turn_taken_.reset();
    turn_taken_track_.reset();
    if (ok) {
        note_rate_locked(ls.written_bytes, ms / 1000.0);
        j.track->followed = false;
        // (the file moved on: every track naming it - this job's own and any other place's - takes its commit;
        // the job's own track gets its seq bookkeeping below)
        note_tracks_moved_locked(path, ls.commit, (int64_t) meta.live.ids.size());
        j.track->path = path;   // (first: the caps that run as it is indexed keep a live conversation's file)
        add_written_locked(path, meta, (size_t) ls.file_bytes, ms / 1000.0, nullptr, nullptr, nullptr, &ls);
        j.track->commit = ls.commit;
        j.track->written_seq = j.seq;
        j.track->saved_tokens = (int64_t) meta.live.ids.size();
        j.track->broken = false;
        j.track->gapped = j.track->dropped_seq.load() > j.seq;   // save-tuning: closed, but for a capture after this one
        char b[400];
        std::snprintf(b, sizeof b, "turn save (%s): %zu tokens, %llu MiB written, %llu MiB already in its file, %llu MiB "
                      "hashed, %llu MiB compared with its file, %.0f ms in the background; the capture took the "
                      "serve thread %.0f ms%s", j.label.c_str(),
                      meta.live.ids.size(), (unsigned long long) (ls.written_bytes >> 20),
                      (unsigned long long) (ls.reused_bytes >> 20), (unsigned long long) (ls.hashed_bytes >> 20),
                      (unsigned long long) (ls.compared_bytes >> 20), ms,
                      j.capture_ms, delta ? "" : " (whole capture)");
        say(b);
        if (ls.verify_bad)
            say("turn save VERIFY: " + std::to_string(ls.verify_bad) + " chunk(s) a delta would have left out differ from the file's");
        note_locked("turn_saved", meta.live.ids.size(), ls.written_bytes, ms, j.label.c_str());
        state_locked();
    } else {
        for (Entry& e : entries_)
            if (e.path == path && e.state == State::writing) e.state = State::idle;
        j.track->broken = true;
        say("turn save (" + j.label + ") failed: " + err + "; the next one is written whole");
        note_locked("write_failed", meta.live.ids.size(), 0, ms, "turn");
    }
    cv_.notify_all();
}

void SessionDir::note_tracks_moved_locked(const std::string& path, uint64_t commit, int64_t tokens) {
    for (const auto& w : tracks_)
        if (const auto t = w.lock(); t && t->path == path) {
            if (t->followed.load()) {   // what it read back is not the file's end any more
                t->broken = true;
                continue;
            }
            t->commit.store(commit);
            t->saved_tokens.store(tokens);
        }
}

void SessionDir::add_written_locked(const std::string& path, const SavedConversation& image, size_t written, double s,
                                    const char* what, const std::vector<ConversationCheckpoint>* chain,
                                    const std::shared_ptr<const SavedConversation>& from, const SessionLogStats* log) {
    Entry e;
    e.path = path;
    e.peek = peek_of(image, written);
    e.seq = ++seq_;
    e.used = std::chrono::system_clock::now();
    e.log = log != nullptr;
    e.image = from;
    if (log != nullptr) e.peek.version = 3;
    // (a file that was extended in place: its old index entry goes, the file stays)
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& x) { return x.path == path; }),
                   entries_.end());
    size_t dropped = 0;
    for (size_t i = 0; i < entries_.size();) {
        // (a file the writer is extending stays: its own write decides what it holds next)
        if (entries_[i].state != State::loading && entries_[i].state != State::writing &&
            supersedes(image.live, chain ? *chain : image.checkpoints, entries_[i].peek)) {
            drop_entry_locked(i, "superseded");
            ++dropped;
        } else {
            ++i;
        }
    }
    if (what == nullptr) {   // (a turn save says its own line)
        entries_.push_back(std::move(e));
        enforce_caps_locked();
        return;
    }
    char b[280];
    if (log != nullptr && log->appended)
        std::snprintf(b, sizeof b, "appended %zu tokens: %llu MiB written, %llu MiB already in its file (%zu MiB) in "
                      "%.1f s (%zu older file(s) of it dropped)", image.live.ids.size(),
                      (unsigned long long) (log->written_bytes >> 20), (unsigned long long) (log->reused_bytes >> 20),
                      written >> 20, s, dropped);
    else
        std::snprintf(b, sizeof b, "%s %zu tokens, %zu MiB in %.1f s (%zu older file(s) of it dropped)%s", what,
                      image.live.ids.size(), written >> 20, s, dropped,
                      log != nullptr && log->compacted ? "; its file was rewritten whole to drop replaced chunks" : "");
    say(b);
    // (sess_bytes: what this save put on the disk - an append's is its new chunks only)
    note_locked("wrote", image.live.ids.size(), log != nullptr ? (uint64_t) log->written_bytes : written, s * 1000.0,
                exiting_ ? "exit" : log != nullptr && log->appended ? "appended"
                         : std::strcmp(what, "wrote") == 0 ? "background" : "direct");
    entries_.push_back(std::move(e));
    enforce_caps_locked();
    state_locked();
}

bool SessionDir::write_now(const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                           const std::vector<std::vector<SessionKvSource>>& stage_kv, size_t& bytes, std::string& error,
                           const std::vector<ConversationCheckpoint>* chain) {
    const std::string path = (fs::path(o_.dir) / random_name()).string();
    SessionWriteOptions wo = write_options();
    SessionStatus st;
    const auto t0 = std::chrono::steady_clock::now();
    wo.cancelled = [this] { return past_exit_deadline(); };
    const bool ok = meta.stage_images.empty() ? session_file_write(path, meta, kv, id_of(meta), bytes, error, wo, &st)
                                              : session_file_write(path, meta, kv, stage_kv, id_of(meta), bytes, error, wo, &st);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lk(mu_);
    if (!ok) {
        say("write failed: " + error);
        note_locked("write_failed", meta.live.ids.size(), 0, s * 1000.0, "error");
        return false;
    }
    note_rate_locked(bytes, s);
    add_written_locked(path, meta, bytes, s, exiting_ ? "wrote (straight to disk, at exit)" : "wrote (directly, low RAM)",
                       chain);
    return true;
}

void SessionDir::preload_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return stop_ || fetch_active_.load() == 0; });   // a request's own read goes first
        if (stop_) return;
        Entry* pick = nullptr;
        for (auto& e : entries_)
            if (e.state == State::idle && preloaded_files_ < o_.preload_files &&
                preloaded_bytes_ + e.peek.bytes <= o_.preload_bytes && (!pick || e.seq > pick->seq))
                pick = &e;
        if (!pick) return;
        pick->state = State::loading;
        const std::string path = pick->path;
        lk.unlock();
        SavedConversation image;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        bool transient = false;
        const bool ok = read_file(path, image, err, false, &transient);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        lk.lock();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].path != path) continue;
            if (ok) {
                entries_[i].state = State::preloaded;
                preloaded_bytes_ += entries_[i].peek.bytes;
                ++preloaded_files_;
                char b[200];
                std::snprintf(b, sizeof b, "preloaded %zu tokens in %.1f s", image.live.ids.size(), s);
                say(b);
                ready_.push_back({path, std::move(image)});
                state_locked();
            } else if (transient) {   // kept: no RAM to preload it now (and no retrying in a loop: preloading stops)
                entries_[i].state = State::idle;
                say("preload stopped: " + err + " (the file is kept)");
                cv_.notify_all();
                return;
            } else {
                say("preload failed: " + err);
                drop_entry_locked(i, "unreadable");
            }
            break;
        }
        cv_.notify_all();
    }
}

std::vector<SavedConversation> SessionDir::take_preloaded() {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<SavedConversation> out;
    for (auto& r : ready_) {
        for (auto& e : entries_)
            if (e.path == r.path) e.state = State::idle;   // the caller's cache holds it now; the file stays
        out.push_back(std::move(r.image));
    }
    ready_.clear();
    return out;
}

int64_t SessionDir::match(const Entry& e, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                          bool cvec) const {
    if (e.peek.cvec != cvec) return 0;
    const int64_t t = conversation_prefix(e.peek.live, ids, imgs);
    if (t > 0) return t;
    const int64_t d = conversation_prefix(e.peek.deepest, ids, imgs);
    if (d > 0) return d;
    int64_t best = conversation_prefix(e.peek.floor, ids, imgs);
    for (const int64_t n : e.peek.starts) {   // (lengths only: each is a start of the live conversation)
        if (n <= best || n >= (int64_t) ids.size() || !std::equal(ids.begin(), ids.begin() + n, e.peek.live.ids.begin())) continue;
        const auto below = [&](const std::vector<ConversationImageKey>& v) {
            return std::vector<ConversationImageKey>(v.begin(), std::find_if(v.begin(), v.end(), [&](const auto& k) { return k.start >= n; }));
        };
        if (below(imgs) == below(e.peek.live.imgs)) best = n;
    }
    return best;
}

int64_t SessionDir::match_image(const SavedConversation& s, const std::vector<int32_t>& ids,
                                const std::vector<ConversationImageKey>& imgs, bool cvec) const {
    if (s.cvec != cvec) return 0;
    int64_t t = conversation_prefix(s.live, ids, imgs);
    for (const auto& c : s.checkpoints) t = std::max(t, conversation_prefix(c, ids, imgs));
    return t;
}

int64_t SessionDir::best_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                bool cvec) const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t t = 0;
    for (const auto& e : entries_) t = std::max(t, match(e, ids, imgs, cvec));
    for (const Job& j : jobs_) t = std::max(t, match_image(*j.image, ids, imgs, cvec));
    if (writing_img_) t = std::max(t, match_image(*writing_img_, ids, imgs, cvec));
    return t;
}

std::shared_ptr<SessionTurnTrack> SessionDir::follow(const std::string& path, uint64_t commit, int64_t tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    if (path.empty() || commit == 0 ||
        std::none_of(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.log && e.path == path; }))
        return nullptr;
    auto t = std::make_shared<SessionTurnTrack>();
    t->path = path;
    t->commit = commit;
    t->written_seq = 1;
    t->saved_tokens = tokens;
    t->followed = true;
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [](const auto& w) { return w.expired(); }), tracks_.end());
    tracks_.push_back(t);
    return t;
}

bool SessionDir::already_saved(const std::shared_ptr<SessionTurnTrack>& track, const std::vector<int32_t>& ids,
                               const std::vector<ConversationImageKey>& imgs, bool cvec) const {
    if (ids.empty()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    const std::string path = track ? track->path : std::string();
    for (const auto& e : entries_) {
        if (!path.empty() && e.path != path) continue;
        if (e.peek.cvec != cvec) continue;
        if (e.peek.live.ids != ids) continue;
        if (e.peek.live.imgs != imgs) continue;
        return true;
    }
    return false;
}

size_t SessionDir::land_large_turns(size_t min_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto now = std::chrono::steady_clock::now();
    std::vector<const SessionTurnTrack*> large;
    for (const SessionTurnJob& j : turn_jobs_)
        if (j.due > now && j.turn->bytes() >= min_bytes) large.push_back(j.track.get());
    if (large.empty()) return 0;
    const auto mid = std::stable_partition(turn_jobs_.begin(), turn_jobs_.end(), [&](const SessionTurnJob& j) {
        return j.due <= now || std::find(large.begin(), large.end(), j.track.get()) != large.end();
    });
    size_t moved = 0;
    for (auto it = turn_jobs_.begin(); it != mid; ++it)
        if (it->due > now) { it->due = now; ++moved; }
    cv_.notify_all();
    say("memory is short: " + std::to_string(moved) + " waiting turn save(s) are written now, before their delay");
    return moved;
}

bool SessionDir::land_turn(const std::shared_ptr<SessionTurnTrack>& track, const std::vector<int32_t>* ids) {
    if (!track) return false;
    std::lock_guard<std::mutex> lk(mu_);
    // the track's saves go to the front, in their order, due now; the other places' saves keep their delay
    // (the writer takes the front only: a save left behind a not-yet-due one would wait out that one's delay)
    const auto now = std::chrono::steady_clock::now();
    const auto mid = std::stable_partition(turn_jobs_.begin(), turn_jobs_.end(),
                                           [&](const SessionTurnJob& j) { return j.track == track; });
    if (mid == turn_jobs_.begin())
        return ids != nullptr && turn_taken_ && turn_taken_track_ == track && turn_taken_->meta.live.ids == *ids;
    double early_s = 0.0;
    size_t moved = 0;
    for (auto it = turn_jobs_.begin(); it != mid; ++it) {
        if (it->due <= now) continue;
        early_s = std::max(early_s, std::chrono::duration<double>(it->due - now).count());
        it->due = now;
        ++moved;
    }
    cv_.notify_all();
    if (moved == 0) return true;   // (landed already: persist_slot's call, then the handover's reset)
    char b[200];
    std::snprintf(b, sizeof b, "turn save (%s) lands now: its place is taken (%zu queued, %.0f s before its delay)",
                  turn_jobs_.front().label.c_str(), moved, early_s);
    say(b);
    return true;
}

int64_t SessionDir::turn_save_ahead(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                    bool cvec, int64_t beat) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto now = std::chrono::steady_clock::now();
    // (the save first, then the folder: one that lands between the two looks is seen in the folder)
    int64_t t = turn_writing_ ? match_image(turn_writing_->meta, ids, imgs, cvec) : 0;
    for (const SessionTurnJob& j : turn_jobs_)
        if (j.due <= now) t = std::max(t, match_image(j.turn->meta, ids, imgs, cvec));
    if (t <= beat) return 0;
    // (the folder's whole view - files and the writer's queued and running images, as best_tokens is)
    int64_t held = 0;
    for (const auto& e : entries_) held = std::max(held, match(e, ids, imgs, cvec));
    for (const Job& j : jobs_) held = std::max(held, match_image(*j.image, ids, imgs, cvec));
    if (writing_img_) held = std::max(held, match_image(*writing_img_, ids, imgs, cvec));
    return t > held ? t : 0;
}

SessionDir::TurnWait SessionDir::wait_turn_save(const std::vector<int32_t>& ids,
                                                const std::vector<ConversationImageKey>& imgs, bool cvec, int64_t beat,
                                                std::chrono::milliseconds limit, const std::function<bool()>& step) {
    const auto ahead = [&] { return turn_save_ahead(ids, imgs, cvec, beat); };
    int64_t tokens = ahead();
    if (tokens == 0) return TurnWait::none;
    const auto t0 = std::chrono::steady_clock::now();
    const ProgressWait pw("a turn save this request continues");
    progress_allow(std::chrono::ceil<std::chrono::seconds>(limit).count());
    bool over = false;
    while (!over && std::chrono::steady_clock::now() - t0 < limit && step()) {
        const int64_t t = ahead();
        over = t == 0;
        tokens = std::max(tokens, t);
    }
    progress_allow(0);
    char b[200];
    std::snprintf(b, sizeof b, "a request waited %.0f ms for the turn save it continues (%lld tokens): %s",
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                  (long long) tokens, !over ? "given up, its prompt is read"
                                      : best_tokens(ids, imgs, cvec) >= tokens ? "it landed" : "it did not land");
    say(b);
    return over ? TurnWait::over : TurnWait::gave_up;
}

// F10: the reader pool (submit_fetch / take_fetch_job / fetch_loop).  A returning conversation's file is read on a
// pool thread while the serve loop is still on another request, so several returning files read together on the
// NVMe instead of one behind the serve loop's work.  The bytes are the ones fetch() would read: fetch_run is
// fetch()'s own body, with the same match, the same entry states, the same read_file.
namespace {
constexpr size_t kFetchQueueCap = 32;   // pending restores beyond this: the oldest unclaimed one is dropped
constexpr size_t kFetchReadyCap = 32;   // settled restores kept for a later request: the oldest is dropped
constexpr size_t kFetchReadyBytes = (size_t) 2 << 30;   // and their RAM (at most RAM/16)

std::pair<size_t, uint64_t> pre_read_key(const std::vector<int32_t>& ids, bool cvec) {
    uint64_t h = cvec ? 1469598103934665603ull : 1099511628211ull;
    for (const int32_t t : ids) h = (h ^ (uint32_t) t) * 1099511628211ull;
    return {ids.size(), h};
}
}

FetchJobPtr SessionDir::submit_fetch(const std::vector<int32_t>& ids, bool cvec, int64_t beat, bool landed_only) {
    if (ids.empty() || o_.fetch_threads == 0) return nullptr;
    auto job = std::make_shared<FetchJob>();
    job->ids = ids;
    job->cvec = cvec;
    job->beat = beat;
    job->landed_only = landed_only;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return nullptr;
        // bounded: past the cap the oldest job no request has claimed goes (its request never came).  A claimed
        // job stays - its request is waiting on it - so the queue may briefly exceed the cap rather than starve one.
        while (fetch_jobs_.size() >= kFetchQueueCap) {
            auto it = std::find_if(fetch_jobs_.begin(), fetch_jobs_.end(),
                                   [](const FetchJobPtr& j) { return !j->claimed.load(); });
            if (it == fetch_jobs_.end()) break;
            fetch_jobs_.erase(it);
        }
        job->seq = ++fetch_seq_;
        fetch_jobs_.push_back(job);
    }
    fetch_cv_.notify_one();
    return job;
}

FetchJobPtr SessionDir::take_fetch_job(const std::vector<int32_t>& ids, bool cvec) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto matches = [&](const FetchJobPtr& j) { return j->ids == ids && j->cvec == cvec; };
    // (rc2c-nits-141 A3) note the request took a pre-read: request_passed then knows it is not a request that went
    // by with none, and does not record a passed_ key that would suppress the next pre-read of these ids
    const auto note_taken = [&] {
        taken_.push_back(pre_read_key(ids, cvec));
        if (taken_.size() > kFetchQueueCap) taken_.pop_front();
    };
    // 1. a settled job for these ids: a pool thread has already read it.  Take it - its wait() returns at once.
    for (size_t i = 0; i < fetch_ready_.size(); ++i) {
        if (matches(fetch_ready_[i])) {
            FetchJobPtr job = fetch_ready_[i];
            fetch_ready_.erase(fetch_ready_.begin() + (std::ptrdiff_t) i);
            note_taken();
            return job;
        }
    }
    // 2. a pending job for these ids: the oldest match.  It stays in the queue for a pool thread to read (the
    //    request waits on it) and is claimed, so the queue cap and a later take leave it be.  Unclaimed jobs
    //    queued before it are dropped - their requests have gone by (refused, or read beside the slots); a claimed
    //    one stays, its request still waiting on it.
    auto match_it = std::find_if(fetch_jobs_.begin(), fetch_jobs_.end(), matches);
    if (match_it == fetch_jobs_.end()) {
        // 3. a job a pool thread is reading right now: claim it and wait on its read rather than read the file again
        for (auto& j : fetch_inflight_)
            if (matches(j) && !j->claimed.load()) { j->claimed.store(true); note_taken(); return j; }
        return nullptr;
    }
    FetchJobPtr job = *match_it;
    std::deque<FetchJobPtr> kept;
    bool seen_match = false;
    for (auto& j : fetch_jobs_) {
        if (!seen_match && j == job) { seen_match = true; kept.push_back(j); continue; }
        if (!seen_match && !j->claimed.load()) continue;               // stale, queued before the match: drop
        kept.push_back(j);
    }
    fetch_jobs_.swap(kept);
    job->claimed.store(true);
    note_taken();
    return job;
}

FetchJobPtr SessionDir::submit_pre_read(const std::vector<int32_t>& ids, bool cvec) {
    const auto key = pre_read_key(ids, cvec);
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = std::find(passed_.begin(), passed_.end(), key);
        if (it != passed_.end()) { passed_.erase(it); return nullptr; }
    }
    return submit_fetch(ids, cvec);
}

void SessionDir::request_passed(const std::vector<int32_t>& ids, bool cvec) {
    if (o_.fetch_threads == 0) return;
    const auto key = pre_read_key(ids, cvec);
    std::vector<FetchJobPtr> out;   // freed after the lock
    std::lock_guard<std::mutex> lk(mu_);
    // (rc2c-nits-141 A3) the request took its pre-read job (take_fetch_job noted it): its job is no longer here
    // to find - settled and taken, or claimed in the queue - so this is NOT a request that went by with none.
    // Consume the note and record nothing: a passed_ key here would suppress the next pre-read of these ids.
    bool took = false;
    const auto taken_it = std::find(taken_.begin(), taken_.end(), key);
    if (taken_it != taken_.end()) { taken_.erase(taken_it); took = true; }
    const auto matches = [&](const FetchJobPtr& j) { return j->cvec == cvec && j->ids == ids; };
    bool found = false;
    for (auto* q : {&fetch_ready_, &fetch_jobs_})
        for (auto it = q->begin(); it != q->end();) {
            if (!matches(*it) || (q == &fetch_jobs_ && (*it)->claimed.load())) { ++it; continue; }
            found = true;
            out.push_back(std::move(*it));
            it = q->erase(it);
        }
    for (const FetchJobPtr& j : fetch_inflight_)
        if (matches(j)) { found = true; j->claimed.store(true); }   // (not kept once read)
    if (found || took) return;
    // the reader may submit it only after this (its line was handed over first)
    passed_.push_back(key);
    if (passed_.size() > kFetchQueueCap) passed_.pop_front();
}

uint64_t SessionDir::pre_read_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t n = 0;
    for (const FetchJobPtr& j : fetch_ready_) n += j->image ? j->image->bytes() : 0;
    return n;
}

size_t SessionDir::drop_pre_reads() {
    std::deque<FetchJobPtr> out;
    {
        std::lock_guard<std::mutex> lk(mu_);
        out.swap(fetch_ready_);
    }
    size_t n = 0;
    for (const FetchJobPtr& j : out) n += j->image ? j->image->bytes() : 0;
    return n;
}

size_t SessionDir::fetch_jobs() const {
    std::lock_guard<std::mutex> lk(mu_);
    return fetch_jobs_.size() + fetch_ready_.size();   // queued for a reader, or settled and not yet taken
}

void SessionDir::fetch_loop() {
    for (;;) {
        FetchJobPtr job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            fetch_cv_.wait(lk, [&] { return stop_ || !fetch_jobs_.empty(); });
            if (stop_) return;
            if (fetch_jobs_.empty()) continue;
            job = fetch_jobs_.front();
            fetch_jobs_.pop_front();
            fetch_inflight_.push_back(job);   // a request arriving mid-read claims it here (take_fetch_job)
        }
        // the read runs off the folder's lock (fetch_run takes it again for the match and the entry states); the
        // request waiting on job->wait() is let go only once the result is in
        SavedConversation out;
        int64_t tokens = 0;
        bool in_ram = false;
        const bool ok = fetch_run(job->ids, {}, job->cvec, job->beat, out, tokens, in_ram, "prefetch", false,
                                  job->landed_only);
        {
            std::lock_guard<std::mutex> lk(mu_);
            // settled under the lock, so a take sees the job either in flight (claims it, waits) or settled below
            job->settle(ok ? std::optional<SavedConversation>(std::move(out)) : std::nullopt, ok ? tokens : 0, in_ram);
            fetch_inflight_.erase(std::remove(fetch_inflight_.begin(), fetch_inflight_.end(), job), fetch_inflight_.end());
            // no request has claimed this one: keep the result so a request for these ids that comes later does
            // not read the file again.  Bounded - the oldest settled job goes.  A claimed job's request holds it
            // (settle() let it go); the pool thread drops its reference.
            if (!job->claimed.load()) {
                fetch_ready_.push_back(job);
                size_t held = 0;
                for (const FetchJobPtr& j : fetch_ready_) held += j->image ? j->image->bytes() : 0;
                while (fetch_ready_.size() > kFetchReadyCap ||
                       (fetch_ready_.size() > 1 && held > host_ram_share(kFetchReadyBytes))) {
                    held -= fetch_ready_.front()->image ? fetch_ready_.front()->image->bytes() : 0;
                    fetch_ready_.pop_front();
                }
            }
        }
    }
}

// A text request line's tokens and steering mode (prefetch_ids).  Mirrors the serve loop's own parsing:
//   GEN  <max_new> [key=value ...] <ids>
//   BGEN <slot> <max_new> [key=value ...] <ids>
// the ids comma- or space-separated, the keys (token with '=') between max_new and the ids.  cvec defaults to 1
// (on), as the engine's req_cvec does.  A picture request (GENI / BGENI) is not pre-read - its embeddings' file is
// not on the line - and neither is any other line.  Returns false for those, and for a malformed id list.
bool SessionDir::prefetch_ids(const std::string& line, std::vector<int32_t>& ids, int& cvec) {
    ids.clear();
    cvec = 1;
    // a leading slot-admit mark (\x01 / \x02) is the serve loop's, not part of the request
    size_t p = 0;
    while (p < line.size() && (line[p] == '\x01' || line[p] == '\x02')) ++p;
    const auto starts_with = [&](const char* s, size_t n) { return line.compare(p, n, s) == 0; };
    const bool bgen = starts_with("BGEN ", 5);
    const bool gen = starts_with("GEN ", 4);
    if (!bgen && !gen) return false;                       // GENI / BGENI / anything else: not pre-read
    p += bgen ? 5 : 4;
    // skip a token (a run of non-space): the slot and max_new for BGEN, max_new for GEN.  Their values do not
    // matter here (the file is found by ids and cvec alone); a line missing one is malformed.
    const auto skip_tok = [&](size_t& q) -> bool {
        while (q < line.size() && line[q] == ' ') ++q;
        const size_t s = q;
        while (q < line.size() && line[q] != ' ') ++q;
        return q > s;
    };
    if (bgen && !skip_tok(p)) return false;                // the slot
    if (!skip_tok(p)) return false;                        // max_new
    // the keys: each token with '='; cvec=0|1 is the one that matters here.  The ids start at the first token
    // without '=' (the serve loop's own rule), so rewind to it and stop.
    for (;;) {
        while (p < line.size() && line[p] == ' ') ++p;
        if (p >= line.size()) return false;                // no ids
        const size_t start = p;
        while (p < line.size() && line[p] != ' ') ++p;
        const std::string tok = line.substr(start, p - start);
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) { p = start; break; }   // this token is the ids: rewind to it
        if (tok.compare(0, eq, "cvec") == 0) cvec = std::atoi(tok.c_str() + eq + 1);
        // every other key is irrelevant to the match (the file is found by ids and cvec alone)
    }
    // the ids: comma- or space-separated int32, as parse_i64_list reads them
    std::string rest = line.substr(p);
    for (char& c : rest)
        if (c == ',') c = ' ';
    size_t i = 0;
    while (i < rest.size()) {
        while (i < rest.size() && rest[i] == ' ') ++i;
        if (i >= rest.size()) break;
        const size_t s = i;
        while (i < rest.size() && rest[i] != ' ') ++i;
        const std::string tok = rest.substr(s, i - s);
        char* e = nullptr;
        const long long v = std::strtoll(tok.c_str(), &e, 10);
        if (e == tok.c_str() || *e != '\0') return false;   // not a number
        if (v < 0 || v > 2147483647LL) return false;        // out of the int32 range the files hold
        ids.push_back((int32_t) v);
    }
    return !ids.empty();
}

std::optional<SavedConversation> SessionDir::fetch(const std::vector<int32_t>& ids,
                                                   const std::vector<ConversationImageKey>& imgs, bool cvec,
                                                   int64_t beat, int64_t& tokens, bool* in_ram, bool landed_only) {
    if (in_ram) *in_ram = false;
    SavedConversation out;
    int64_t t = 0;
    bool ram = false;
    if (!fetch_run(ids, imgs, cvec, beat, out, t, ram, "request", true, landed_only)) return std::nullopt;
    tokens = t;
    if (in_ram) *in_ram = ram;
    return out;
}

// F10: fetch()'s body, for fetch() (the serve thread) and fetch_loop (a pool thread) alike.  `why` names the
// caller in the log line and the server's note; everything else - the match, the entry states, the wait for a
// preload or a running write, the RAM deferral - is exactly what the inline read did.
bool SessionDir::fetch_run(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
                           int64_t beat, SavedConversation& out, int64_t& tokens, bool& in_ram, const char* why,
                           bool take_back, bool landed_only) {
    in_ram = false;
    std::unique_lock<std::mutex> lk(mu_);
    std::vector<std::string> refused;   // files this request's RAM admission turned down (kept, not taken again)
    for (;;) {
        size_t best = entries_.size();
        int64_t best_t = beat;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (std::find(refused.begin(), refused.end(), entries_[i].path) != refused.end()) continue;
            if (landed_only && entries_[i].state == State::writing) continue;
            const int64_t t = match(entries_[i], ids, imgs, cvec);
            if (t > best_t) { best = i; best_t = t; }
        }
        // A conversation the cache evicted while its write was still queued (write_delay) or running: only the
        // writer holds it (measured 11-08: parked, evicted by the cache's count cap 24 s later, asked for 5 s after
        // that, its file done 11 s later still - the request read 425K tokens from 0 in 397 s).  Taken only when
        // nothing else holds it (the job's reference, writing_img_'s, this one): an image still in the cache is the
        // cache's to give, and its write goes on.
        std::shared_ptr<const SavedConversation> mem;
        int64_t mem_t = best_t;
        bool mem_running = false;
        for (const Job& j : jobs_) {
            const int64_t t = match_image(*j.image, ids, imgs, cvec);
            if (t > mem_t && j.image.use_count() == 1) { mem = j.image; mem_t = t; mem_running = false; }
        }
        if (writing_img_ && writing_img_.get() == writing_) {
            const int64_t t = match_image(*writing_img_, ids, imgs, cvec);
            // (the writer's job + writing_img_)
            if (t > mem_t && writing_img_.use_count() == 2) { mem = writing_img_; mem_t = t; mem_running = true; }
        }
        if (mem && !take_back) return false;   // the writer's only copy: the request's inline fetch takes it back
        if (mem) {
            const auto t0 = std::chrono::steady_clock::now();
            if (mem_running) {
                const std::string what = std::string(why) + ": stopping the write of the conversation it takes back";
                wait_write_locked(lk, mem.get(), what.c_str());
            } else {
                jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(), [&](const Job& j) { return j.image == mem; }),
                            jobs_.end());
            }
            // (the writer let go of it under this lock: the only reference left is `mem`)
            if (mem.use_count() == 1) {
                out = std::move(const_cast<SavedConversation&>(*mem));
                mem.reset();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                char b[200];
                std::snprintf(b, sizeof b, "took %zu tokens back from the %s (it had left the cache before its file was "
                              "written; %.0f ms)", out.live.ids.size(), mem_running ? "running write" : "write queue", ms);
                say(b);
                note_locked("taken_back", out.live.ids.size(), 0, ms, mem_running ? "running" : "queued");
                tokens = mem_t;
                in_ram = true;
                return true;
            }
            continue;   // (someone took a reference meanwhile: look again)
        }
        if (best == entries_.size()) return false;
        Entry& e = entries_[best];
        const std::string path = e.path;
        if (e.state == State::loading || e.state == State::writing) {   // being read by the preload, or extended
            cv_.wait(lk, [&] {
                for (const auto& x : entries_)
                    if (x.path == path) return x.state != State::loading && x.state != State::writing;
                return true;
            });
            continue;
        }
        if (e.state == State::preloaded) {
            for (size_t r = 0; r < ready_.size(); ++r) {
                if (ready_[r].path != path) continue;
                out = std::move(ready_[r].image);
                ready_.erase(ready_.begin() + (std::ptrdiff_t) r);
                e.state = State::idle;
                touch_locked(e);
                tokens = best_t;
                return true;
            }
            e.state = State::idle;
            continue;
        }
        e.state = State::loading;
        fetch_active_.fetch_add(1);
        lk.unlock();
        if (o_.read_block) o_.read_block(path, true);
        SavedConversation image;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        bool transient = false;
        const bool ok = read_file(path, image, err, true, &transient);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (o_.read_block) o_.read_block(path, false);
        lk.lock();
        fetch_active_.fetch_sub(1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].path != path) continue;
            if (ok) {
                entries_[i].state = State::idle;
                touch_locked(entries_[i]);
            } else if (transient) {   // kept for a later turn: the RAM was short, not the file
                entries_[i].state = State::idle;
                say("read deferred: " + err + " (the file is kept)");
                cv_.notify_all();
                // the next match may fit: Qwen4-35B-A3B's older 11,933-token log wanted 290 MiB, while the same
                // conversation written straight from the GPU minutes later reads mapped (measured 12-04, F5)
                refused.push_back(path);
            } else {
                say("read failed: " + err);
                drop_entry_locked(i, "unreadable");
            }
            break;
        }
        cv_.notify_all();
        if (ok) {
            char b[160];
            std::snprintf(b, sizeof b, std::strcmp(why, "prefetch") == 0 ? "pre-read %zu tokens on the reader pool in %.1f s"
                                                                         : "read %zu tokens for this request in %.1f s",
                          image.live.ids.size(), s);
            say(b);
            {   // (the folder's lock is held again here)
                uint64_t sz = 0;
                for (const auto& x : entries_) if (x.path == path) sz = x.peek.bytes;
                note_locked("read", image.live.ids.size(), sz, s * 1000.0, why);
                state_locked();
            }
            out = std::move(image);
            tokens = best_t;
            return true;
        }
    }
}

bool SessionDir::read_file(const std::string& path, SavedConversation& image, std::string& error, bool request,
                           bool* transient) const {
    size_t bytes = 0;
    SessionStatus st;
    if (transient) *transient = false;
    const bool log = fs::path(path).extension() == kSessionLogExt;
    auto read = [&](const SessionFileIdentity& id) {
        // (K/V as views into a mapping of the file, no RAM copy; a preload reads an appending file into owned buffers)
        const SessionReadLimits& limits = request ? o_.limits : preload_limits_;
        return log ? session_log_read(path, id, image, bytes, error, limits, &st, o_.log_format)
                   : session_file_map(path, id, image, bytes, error, limits, &st);
    };
    // ckpt-usage (Ken 12-07): the file's mtime is what the restore log's age_s reports - when the conversation was
    // last written.  The filesystem time is moved onto the system clock's epoch with a now-against-now difference
    // (the portable conversion; clock_cast would need <chrono>'s C++20 extra).  Unreadable mtime: saved_at stays 0.
    auto stamp = [&] {
        std::error_code ec;
        const auto mt = fs::last_write_time(path, ec);
        if (ec) return;
        const auto delta = std::chrono::duration_cast<std::chrono::milliseconds>(mt - fs::file_time_type::clock::now());
        image.saved_at = (double) std::chrono::duration_cast<std::chrono::milliseconds>(
                             delta + std::chrono::system_clock::now().time_since_epoch()).count() / 1000.0;
    };
    if (read(o_.id)) { stamp(); return true; }
    if (st.error == SessionError::memory) {   // the RAM admission refused it: the file is fine, try again later
        if (transient) *transient = true;
        return false;
    }
    // (here the first read failed for a NON-memory reason - usually a YaRN conversation's file refusing the plain
    // identity (config fingerprint differs), which is why it is retried under the yarn one).  st now describes that
    // retry, and a memory refusal on it is just as transient as one on the first attempt: the file may be fine, the
    // RAM is just short.
    if (o_.id_yarn.config == 0 || !read(o_.id_yarn)) {
        if (transient && st.error == SessionError::memory) *transient = true;
        return false;
    }
    // a YaRN conversation's file: the level rides on every state it restores
    image.live.rope_level = 1;
    for (auto& p : image.live.stage_parts) p.rope_level = 1;
    for (auto& c : image.checkpoints) {
        c.rope_level = 1;
        for (auto& p : c.stage_parts) p.rope_level = 1;
    }
    for (auto& si : image.stage_images) {
        si.live.rope_level = 1;
        for (auto& c : si.checkpoints) c.rope_level = 1;
    }
    stamp();
    return true;
}

void SessionDir::drop_entry_locked(size_t i, const char* why) {
    std::error_code ec;
    fs::remove(entries_[i].path, ec);
    const char* key = std::strstr(why, "superseded") ? "superseded" : std::strstr(why, "age") ? "age"
                    : std::strstr(why, "file limit") ? "count"
                    : std::strstr(why, "least recently") ? "lru" : std::strstr(why, "unreadable") ? "unreadable" : "other";
    note_locked("deleted", entries_[i].peek.live.ids.size(), entries_[i].peek.bytes, 0, key);
    say(std::string("deleted ") + fs::path(entries_[i].path).filename().string() + " (" + why + ")");
    entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
}

void SessionDir::note_locked(const char* what, uint64_t tokens, uint64_t bytes, double ms, const char* why) {
    if (!o_.event) return;
    char b[256];
    std::snprintf(b, sizeof b, "sess_event=%s sess_tokens=%llu sess_bytes=%llu sess_ms=%.0f sess_why=%s", what,
                  (unsigned long long) tokens, (unsigned long long) bytes, ms, why);
    o_.event(b);
}

void SessionDir::state_locked() {
    if (!o_.event) return;
    std::vector<const Entry*> order;
    for (const auto& e : entries_) order.push_back(&e);
    std::sort(order.begin(), order.end(), [](const Entry* a, const Entry* b) { return a->seq > b->seq; });
    const uint64_t total = usage_locked().total;   // (the folder on disk)
    std::string j = "sess_json={\"files\":" + std::to_string(entries_.size()) + ",\"bytes\":" + std::to_string(total) +
                    ",\"max_bytes\":" + std::to_string(cap_bytes_ ? cap_bytes_ : o_.max_bytes) + ",\"max_files\":" + std::to_string(o_.max_files) +
                    ",\"max_age_days\":" + std::to_string(o_.max_age.count() / 24) + ",\"conversations\":[";
    for (size_t i = 0; i < order.size(); ++i) {
        const Entry& e = *order[i];
        const long long used = (long long) std::chrono::duration_cast<std::chrono::seconds>(e.used.time_since_epoch()).count();
        j += (i ? "," : "");
        j += "{\"tokens\":" + std::to_string(e.peek.live.ids.size()) + ",\"bytes\":" + std::to_string(e.peek.bytes) +
             ",\"last_used\":" + std::to_string(used) + ",\"state\":\"" +
             (e.state == State::loading ? "reading" : e.state == State::preloaded ? "in_ram" : "on_disk") + "\"}";
    }
    j += "]}";
    o_.event(j);
}

void SessionDir::set_exit_deadline(std::chrono::steady_clock::time_point deadline) {
    exit_deadline_.store(std::max<int64_t>(1, deadline.time_since_epoch().count()), std::memory_order_relaxed);
}

bool SessionDir::past_exit_deadline() const {
    const int64_t d = exit_deadline_.load(std::memory_order_relaxed);
    return d != 0 && std::chrono::steady_clock::now().time_since_epoch().count() >= d;
}

uint64_t SessionDir::pending_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t n = turn_writing_ ? turn_writing_->bytes() : 0;
    for (const Job& j : jobs_) n += j.image->bytes();
    for (const SessionTurnJob& j : turn_jobs_) n += j.turn->bytes();
    if (writing_img_) n += writing_img_->bytes();
    return n;
}

void SessionDir::note_rate_locked(uint64_t bytes, double s) {
    if (bytes == 0 || !(s > 0.0)) return;
    rate_bytes_ += bytes;
    rate_s_ += s;
    // save-tuning (SAGUARO_WRITE_BUDGET_GIB): every landed write counts against the local day's budget.
    // (The day rolls over on the first write after midnight - a run that writes nothing never needs the
    // roll, and then it owes no budget either.)
    if (o_.write_budget_bytes > 0) {
        const std::time_t tt = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        std::tm tm{};
#ifndef _WIN32
        localtime_r(&tt, &tm);
#else
        localtime_s(&tm, &tt);   // (the MSVC CRT has no localtime_r; localtime_s takes the buffer first)
#endif
        char day[40];   // (-Wformat-truncation: the %d fields are ints, however wide a year gets)
        std::snprintf(day, sizeof day, "%04d-%02d-%02d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
        if (budget_day_ != day) {
            budget_day_ = day;
            budget_written_ = 0;
        }
        budget_written_ += bytes;
    }
}

bool SessionDir::over_budget_locked() const {
    return o_.write_budget_bytes > 0 && budget_written_ >= o_.write_budget_bytes;
}

double SessionDir::write_rate() const {
    std::lock_guard<std::mutex> lk(mu_);
    return rate_bytes_ >= (64ull << 20) && rate_s_ > 0.0 ? (double) rate_bytes_ / rate_s_ : 0.0;
}

void SessionDir::begin_exit() {
    std::lock_guard<std::mutex> lk(mu_);
    exiting_ = true;
}

void SessionDir::touch_locked(Entry& e) {
    e.seq = ++seq_;
    e.used = std::chrono::system_clock::now();
    std::error_code ec;
    fs::last_write_time(e.path, fs::file_time_type::clock::now(), ec);   // recency survives a restart
}

uint64_t SessionDir::disk_bytes_of(const std::string& path) const {
    return o_.stat_bytes ? o_.stat_bytes(path) : on_disk_bytes(path);
}

SessionDir::Usage SessionDir::usage_locked() const {
    Usage u;
    std::unordered_map<std::string, uint64_t> by_name;
    std::error_code ec;
    for (const auto& de : fs::directory_iterator(o_.dir, ec)) {
        std::error_code fc;
        if (!de.is_regular_file(fc)) continue;
        const std::string name = de.path().filename().string();
        const uint64_t n = disk_bytes_of(de.path().string());
        u.total += n;
        by_name[name] = n;
    }
    u.entry.reserve(entries_.size());
    for (const Entry& e : entries_) {
        const auto it = by_name.find(fs::path(e.path).filename().string());
        u.entry.push_back(it != by_name.end() ? it->second : 0);
    }
    return u;
}

uint64_t SessionDir::cap_locked(uint64_t folder) {
    uint64_t free = 0, total = 0;
    bool have = false;
    if (o_.disk_space) {
        have = o_.disk_space(free, total);
    } else {
        std::error_code ec;
        const fs::space_info si = fs::space(o_.dir, ec);
        have = !ec && si.capacity != (uintmax_t) -1 && si.available != (uintmax_t) -1;
        free = (uint64_t) si.available;
        total = (uint64_t) si.capacity;
    }
    const SessionDirCap c = session_dir_cap(o_.max_bytes, have, free, total, folder, o_.keep_free_bytes);
    // said at the start, and when it moves by more than 1 GB
    if (!cap_said_ || (cap_bytes_ > c.bytes ? cap_bytes_ - c.bytes : c.bytes - cap_bytes_) > 1000000000ull) {
        say("cap " + c.why());
        cap_said_ = true;
    }
    cap_bytes_ = c.bytes;
    return cap_bytes_;
}

bool SessionDir::evictable_locked(size_t i) const {
    const Entry& e = entries_[i];
    if (e.state != State::idle) return false;   // being read, preloaded for the cache, or written
    for (const auto& w : tracks_)               // a live conversation's own file (its turn saves extend it)
        if (const auto t = w.lock(); t && !t->path.empty() && t->path == e.path) return false;
    return true;
}

bool SessionDir::make_room_locked(uint64_t need, std::string* why) {
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [](const auto& w) { return w.expired(); }), tracks_.end());
    Usage u = usage_locked();
    const uint64_t cap = cap_locked(u.total);
    uint64_t used = u.total;
    size_t dropped = 0;
    const auto over = [&] { return need > cap || used > cap - need; };
    // a write that would not fit even with every file that may go gone evicts nothing: it is refused
    uint64_t kept = used;
    for (size_t i = 0; i < entries_.size(); ++i)
        if (evictable_locked(i)) kept -= std::min(kept, u.entry[i]);
    const bool fits = need <= cap && kept <= cap - need;
    // name the limit this drop hit, with its value and the folder's present figure: the folder's SIZE cap
    // (bytes), not the file-count one (the count loop in enforce_caps_locked below).  "least recently" stays
    // the drop_entry_locked key's match ("lru").
    char size_b[192];
    std::snprintf(size_b, sizeof size_b, "least recently used, over the folder's size cap (%.1f GB at most, %.1f GB in the folder, %.1f GB to write)",
                  (double) cap / 1e9, (double) used / 1e9, (double) need / 1e9);
    const std::string size_why = size_b;
    while (fits && over()) {
        size_t oldest = entries_.size();
        for (size_t i = 0; i < entries_.size(); ++i)
            if (evictable_locked(i) && (oldest == entries_.size() || entries_[i].seq < entries_[oldest].seq)) oldest = i;
        if (oldest == entries_.size()) break;   // the rest is in use (or not ours)
        used -= std::min(used, u.entry[oldest]);
        u.entry.erase(u.entry.begin() + (std::ptrdiff_t) oldest);
        drop_entry_locked(oldest, size_why.c_str());
        ++dropped;
    }
    if (dropped) state_locked();
    if (!over()) return true;
    if (why != nullptr)
        *why = "the session folder's size cap (" + std::to_string(cap >> 20) + " MiB) would be crossed: " +
               std::to_string(need >> 20) + " MiB to write, " + std::to_string(kept >> 20) +
               " MiB in the folder that cannot go now (in use, or not conversation files)";
    return false;
}

void SessionDir::enforce_caps_locked() {
    const auto now = std::chrono::system_clock::now();
    const auto cutoff = now - o_.max_age;
    const double limit_days = std::chrono::duration<double>(o_.max_age).count() / 86400.0;
    for (size_t i = 0; i < entries_.size();) {
        if (evictable_locked(i) && entries_[i].used < cutoff) {
            // name the limit, with its value and this file's present age
            char age_b[160];
            std::snprintf(age_b, sizeof age_b, "not used for the folder's age limit (%.1f days at most, %.1f days since last use)",
                          limit_days, std::chrono::duration<double>(now - entries_[i].used).count() / 86400.0);
            drop_entry_locked(i, age_b);   // (drop erases the entry: do not advance i)
        } else ++i;
    }
    // the count cap (a safety net), then the size cap on what the folder really takes on the disk
    if (entries_.size() > o_.max_files) {
        // name the limit this drop hit, with its value and the present figure (the count at the pass's start)
        // ("file limit" is the drop_entry_locked key's match, "count")
        const std::string file_why = "least recently used, over the folder's file limit (" +
                                     maya::session_cap::count_limit_line(o_.max_files, entries_.size(),
                                                                         entries_.size() - o_.max_files, "files") + ")";
        for (;;) {
            size_t oldest = entries_.size();
            for (size_t i = 0; i < entries_.size(); ++i)
                if (evictable_locked(i) && (oldest == entries_.size() || entries_[i].seq < entries_[oldest].seq)) oldest = i;
            if (entries_.size() <= o_.max_files || oldest == entries_.size()) break;
            drop_entry_locked(oldest, file_why.c_str());
        }
    }
    make_room_locked(0, nullptr);
}

} // namespace strata::core
