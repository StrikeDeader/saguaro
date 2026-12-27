#pragma once
// src/ik2/ik2_convs.hpp - the serve loop's parked conversations and their folder (bl12), lifted out of
// ik2_main.cu's serve block so a CPU-only test can run it (tests/ik2_convs_test.cpp).  Host-only: no CUDA,
// no engine headers.
//
// The shape today (bl12 before this): struct Conv held its payload - the snapshots and the rows of the
// visits without a window - in vectors of its own, and conv_write wrote it to conv-<hash>.ik2c on the
// serve thread.  Now the payload lives in a shared ConvPayload the write job can own without copying it,
// and conv_write is split into the pure write_conv_file (usable off-thread: it polls a cancel flag
// between blocks) and the serve-thread commit (cv.file, dirty = false).  Above them sits the table
// itself: the parked conversations, the folder's scan and trim, and - where SAGUARO_IK2_SLOT_BG is on -
// the background writer (include/saguaro/program/bg_writer.hpp, bl10) that takes a conversation out of host
// memory: trim_parked() submits the LRU one to it (the entry becomes 'writing', no longer counted against
// SAGUARO_IK2_KEEP / SAGUARO_IK2_KEEP_GB, so the trim moves on) and drain() applies the result when the
// serve thread gets to it - the success path as today (points, the payload cleared, loaded = false, "went
// to the folder") or the failure path (dropped).  The writer's held-bytes cap is SAGUARO_IK2_KEEP_GB
// (at most twice the keep budget in RAM during writes); a submit that would pass it is refused and the
// caller writes synchronously, as today.
//
// The folder file (kConvMagic, the head then the snapshots and the rows) is byte for byte what ik2_main.cu
// wrote before: the same fields in the same order, the same temporary name and rename.

#include "saguaro/program/bg_writer.hpp"
#include "saguaro/program/exit_save.hpp"
#include "saguaro/program/restore.hpp"
#include "saguaro/program/session_cap.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ik2 {
namespace convs {

constexpr uint64_t kConvMagic = 0x31564e4f43324b49ull;   // "IK2CONV1"

// A snapshot of every short conv's history (plus sliding-layer KV windows in host RAM) at a position:
// what a request that agrees with the conversation up to there goes back to instead of the start.
struct Snap {
    int pos = -1;
    int slot = 0;              // (--parallel: the conversation's)
    std::vector<float> h;      // every visit's four conv histories, one after the other
    std::vector<float> last;   // the logits after its last token (a snapshot at a prompt's end: the same prompt again)
    std::vector<std::vector<uint8_t>> kv_k, kv_v;   // a windowed visit's last `window` rows
    std::vector<std::vector<uint8_t>> kv_ks, kv_vs; // (SAGUARO_IK2_KV=q4: their scales)
    std::vector<uint8_t> dr;   // (SAGUARO_IK2_DRAFT_SNAP_RINGS: the drafter's windowed context rings)
};

// What a kept conversation holds besides its head: the snapshots and the rows of the visits without a
// window.  One shared object per conversation (bl12 step 1): a write job owns it without copying it, and
// the conversation keeps using it in RAM until the write's result is drained.
struct ConvPayload {
    std::vector<Snap> snaps;                     // (one at hist.size(): where it was left)
    std::vector<std::vector<uint8_t>> fk, fv;    // a visit without a window: its rows [0, hist.size())
    size_t bytes() const {
        size_t b = 0;
        for (const auto& v : fk) b += 2 * v.size();
        for (const auto& sn : snaps) {
            b += sn.h.size() * 4 + sn.last.size() * 4;
            for (const auto& v : sn.kv_k) b += 2 * v.size();
        }
        return b;
    }
};

// A conversation set aside: its tokens and their picture hashes, its payload (null once it has gone to
// the folder - only the file's head is read then), where it stands in the folder, and whether a background
// write of it is in flight (bl12: 'writing' - no longer counted against the keep budget until its result
// is drained).
struct Conv {
    std::vector<int> hist;
    std::vector<uint64_t> sig;
    std::shared_ptr<ConvPayload> payload;
    uint64_t used = 0;
    bool dirty = true;                           // (not in the folder as it is)
    std::string file;                            // (its file there, if any)
    bool loaded = true;                          // (false: only the file's head is read - hist, sig, the snapshots' places)
    bool writing = false;                        // (bl12: a background write of it is queued or running)
    std::vector<std::pair<int, bool>> points;    // (a file's snapshots: position, with logits)
    size_t bytes() const { return payload ? payload->bytes() : 0; }
};

// The folder's settings and the engine's own (what a conversation is worth, what is kept, where).
struct ConvOpts {
    std::string dir;        // the folder (empty: conversations are not saved)
    std::string ident;      // what a saved conversation is good for: this file, this cache format, these shapes
    size_t snap_h = 0;      // a snapshot's h size (a full read checks it)
    size_t n_visits = 0;    // the visits without a window (a full read's rows count)
    size_t slot_min = 1024;   // (SAGUARO_IK2_SLOT_MIN: tokens a conversation has to be worth saving)
    uint64_t slot_cap = 0;   // (SAGUARO_IK2_SLOT_GB through session_cap::cap_setting: 0 auto - the disk decides,
                             //  a number caps, session_cap::kNone: nothing is written)
    uint64_t keep_free = maya::session_cap::kKeepFree;   // (the disk's floor, SAGUARO_SESSION_KEEP_FREE_GB)
    std::function<uint64_t(const std::string&)> stat_bytes;   // (tests: a file's bytes as the folder counts them;
                                                               //  unset: its allocated blocks, session_cap.hpp)
    double days = 7.0;       // (SAGUARO_IK2_SLOT_DAYS: older files are removed at start)
    int keep_n = 4;          // (SAGUARO_IK2_KEEP: conversations kept in host memory)
    double keep_gb = 8.0;    // (SAGUARO_IK2_KEEP_GB: their host memory at most)
    bool bg = true;          // (SAGUARO_IK2_SLOT_BG: the write goes on a writer's queue; 0: synchronous)
    double delay_s = 0.0;    // (SAGUARO_TURN_SAVE_DELAY_S via maya::program::turn_save_delay_s(): how long a
                             //  submitted write waits before it runs - a conversation taken back inside the delay
                             //  is claimed (claim_writing), the queued write dropped.  The engine sets it from
                             //  the switch; the tests keep 0 (written as soon as the writer gets to it))
};

// The file's name: the tokens' FNV-1a, as before (ik2_main.cu's conv_write).
inline uint64_t conv_hash(const std::vector<int>& hist) {
    uint64_t hsh = 1469598103934665603ull;
    for (int x : hist) hsh = (hsh ^ (uint32_t) x) * 1099511628211ull;
    return hsh;
}

inline std::string conv_path(const std::string& dir, const std::vector<int>& hist) {
    char nm[64];
    std::snprintf(nm, sizeof nm, "conv-%016llx.ik2c", (unsigned long long) conv_hash(hist));
    return (std::filesystem::path(dir) / nm).string();
}

// The pure write (bl12 step 1): (hist, sig, payload) to dir's conv-<hash>.ik2c under a temporary name
// first, then the rename; old_file - the conversation's previous file, if any - is removed after the
// rename (its shorter self).  Usable off-thread: it polls `cancel` between blocks and stops there - the
// temporary file is removed, nothing is renamed - when it is set (a cancelled write returns false and
// reports nothing, bg_writer.hpp).  False: the file is not complete.
inline bool write_conv_file(const ConvOpts& o, const std::vector<int>& hist, const std::vector<uint64_t>& sig,
                            const ConvPayload& pl, const std::string& old_file, const std::atomic<bool>& cancel) {
    namespace fs = std::filesystem;
    const std::string path = conv_path(o.dir, hist), tmp = path + ".tmp";
    const maya::exit_save::Timed timed;
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = true;
    auto w = [&](const void* p, size_t n) { ok = ok && (n == 0 || std::fwrite(p, 1, n, f) == n); };
    auto w64 = [&](uint64_t v) { w(&v, 8); };
    const auto stopped = [&]() { return cancel.load(std::memory_order_relaxed); };
    w64(kConvMagic), w64(o.ident.size()), w(o.ident.data(), o.ident.size());
    w64(hist.size()), w(hist.data(), hist.size() * 4);
    w64(sig.size()), w(sig.data(), sig.size() * 8);
    w64(pl.snaps.size());
    for (const auto& sn : pl.snaps) w64((uint64_t) sn.pos), w64(sn.last.empty() ? 0 : 1);
    for (const auto& sn : pl.snaps) {
        w64(sn.h.size()), w(sn.h.data(), sn.h.size() * 4);
        w64(sn.last.size()), w(sn.last.data(), sn.last.size() * 4);
        w64(sn.kv_k.size());
        for (size_t l = 0; l < sn.kv_k.size(); ++l) {
            w64(sn.kv_k[l].size()), w(sn.kv_k[l].data(), sn.kv_k[l].size());
            w(sn.kv_v[l].data(), sn.kv_v[l].size());
        }
        if (stopped()) { ok = false; break; }
    }
    w64(pl.fk.size());
    for (size_t l = 0; ok && l < pl.fk.size(); ++l) {
        w64(pl.fk[l].size()), w(pl.fk[l].data(), pl.fk[l].size());
        w(pl.fv[l].data(), pl.fv[l].size());
        if (stopped()) { ok = false; break; }
    }
    if (ok) w64(kConvMagic);
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (!ok) {
        fs::remove(tmp, ec);
        return false;
    }
    fs::rename(tmp, path, ec);
    if (ec) return false;
    timed.done(pl.bytes());   // (this run's write rate: the exit save's estimate, exit_save.hpp)
    if (!old_file.empty() && old_file != path) fs::remove(old_file, ec);   // (its shorter self)
    return true;
}

// The read: the head alone (identity, tokens, pictures' hashes, the snapshots' places - what a request is
// matched against) or the whole of it (the snapshots and the rows land in a fresh payload).  False: the
// file would not read (another model's or format's, truncated) - the caller drops it.  `bytes`: the file
// already in RAM (restore.hpp's read, moved from), parsed through a memory stream; null: the file opened here.
inline bool read_conv(const ConvOpts& o, const std::string& path, Conv& cv, bool head,
                      std::vector<uint8_t>* bytes = nullptr) {
    std::vector<uint8_t> image;   // (the memory stream's buffer: it must outlive f)
    if (bytes != nullptr) image = std::move(*bytes);
    FILE* f = bytes != nullptr ? maya::restore::open_bytes(image) : std::fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = true;
    auto r = [&](void* p, size_t n) { ok = ok && (n == 0 || std::fread(p, 1, n, f) == n); };
    auto r64 = [&]() {
        uint64_t v = 0;
        r(&v, 8);
        return v;
    };
    const uint64_t lim = 1ull << 34;
    auto vec = [&](auto& v, uint64_t n) {
        if (n > lim) ok = false;
        if (ok) v.resize(n), r(v.data(), n * sizeof(v[0]));
    };
    if (r64() != kConvMagic) ok = false;
    std::string id;
    vec(id, r64());
    ok = ok && id == o.ident;
    if (ok) vec(cv.hist, r64());
    if (ok) vec(cv.sig, r64());
    const uint64_t ns = ok ? r64() : 0;
    ok = ok && ns <= 4096 && !cv.hist.empty();
    cv.points.clear();
    for (uint64_t i = 0; ok && i < ns; ++i) {
        const uint64_t pos = r64(), hl = r64();
        cv.points.push_back({(int) pos, hl != 0});
    }
    if (ok && !head) {
        cv.payload = std::make_shared<ConvPayload>();
        ConvPayload& pl = *cv.payload;
        pl.snaps.assign(ns, Snap{});
        for (uint64_t i = 0; ok && i < ns; ++i) {
            Snap& sn = pl.snaps[i];
            sn.pos = cv.points[i].first;
            vec(sn.h, r64());
            vec(sn.last, r64());
            const uint64_t nl = r64();
            ok = ok && nl <= 65536;
            if (ok) sn.kv_k.resize(nl), sn.kv_v.resize(nl);
            for (uint64_t l = 0; ok && l < nl; ++l) {
                const uint64_t n = r64();
                vec(sn.kv_k[l], n), vec(sn.kv_v[l], n);
            }
            ok = ok && sn.h.size() == o.snap_h;
        }
        const uint64_t nf = ok ? r64() : 0;
        ok = ok && nf == o.n_visits;
        if (ok) pl.fk.resize(o.n_visits), pl.fv.resize(o.n_visits);
        for (uint64_t l = 0; ok && l < o.n_visits; ++l) {
            const uint64_t n = r64();
            vec(pl.fk[l], n), vec(pl.fv[l], n);
        }
        ok = ok && r64() == kConvMagic;
    }
    std::fclose(f);
    cv.file = path, cv.dirty = false, cv.loaded = ok && !head;
    return ok;
}

// The parked conversations and their folder: the table the serve loop keeps, the folder's scan and trim,
// and - where SAGUARO_IK2_SLOT_BG is on - the background writer that takes a conversation out of host
// memory (bl12 step 2).  The table is serve-thread-only: the writer's thread runs the write fns and never
// touches it; finished writes' outcomes are applied by drain(), which the serve thread calls at the top of
// each request and inside trim_parked().
class Table {
public:
    Table(ConvOpts o, std::function<void(const std::string&)> say)
        : say_(std::move(say)), o_(std::move(o)) {
        on_ = !o_.dir.empty();
        maya::session_cap::Folder::Options fo;
        fo.dir = o_.dir;
        fo.max_bytes = o_.slot_cap;
        fo.keep_free = o_.keep_free;
        fo.setting = "SAGUARO_IK2_SLOT_GB";
        fo.stat_bytes = o_.stat_bytes;
        fo.log = [this](const std::string& m) {
            if (say_) say_(m);
        };
        folder_ = maya::session_cap::Folder(fo);
        if (on_ && o_.bg)
            bgw_ = std::make_unique<maya::program::BgWriter>(maya::program::BgWriter::Options{
                .delay_s = o_.delay_s,   // (the write-behind delay, SAGUARO_TURN_SAVE_DELAY_S through ConvOpts: a
                                         //  conversation taken back inside it is claimed - the queued write
                                         //  dropped, the payload serves (claim_writing); 0: written as soon as
                                         //  the writer gets to it)
                // (at most twice SAGUARO_IK2_KEEP_GB in RAM during the writes: over that a submit is
                //  refused and the caller writes synchronously, as today)
                .max_held_bytes = (uint64_t) (o_.keep_gb * 1073741824.0),
                .say = [this](const std::string& m) {
                    if (say_) say_(m);   // (may fire on the writer's thread: the engine's say is stdio)
                },
            });
    }
    // (the destructor: BgWriter's flushes what is queued and joins - declared last, destroyed first, while
    //  o_ and say_ are still alive for a job's write fn)
    ~Table() = default;
    Table(const Table&) = delete;
    Table& operator=(const Table&) = delete;

    bool on() const { return on_; }              // (the folder is usable: conversations are read back)
    bool writes() const { return on_ && !folder_.off(); }   // (SAGUARO_IK2_SLOT_GB=0: nothing is written)
    // A file the engine holds (the cache's conversation came from it, or restore.hpp's reader holds it): the
    // folder's room planning never removes it.  Set by the engine; unset: none
    std::function<bool(const std::string&)> in_use;
    uint64_t tick() { return ++clock_; }         // (the conversations' order: the least recent leaves first)
    const ConvOpts& opts() const { return o_; }

    // The start's folder scan: the .tmp files go, files older than SAGUARO_IK2_SLOT_DAYS or of another
    // model's or format's go, the rest are read for their heads; then the folder is trimmed to its size.
    void load_folder() {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::create_directories(o_.dir, ec);
        if (!fs::is_directory(o_.dir, ec)) {
            say_("folder " + o_.dir + " not usable: conversations are not saved");
            on_ = false;
            return;
        }
        on_ = true;
        int n = 0;
        size_t aged = 0, bad = 0;
        double oldest_aged = 0;
        for (const auto& de : fs::directory_iterator(o_.dir, ec)) {
            if (de.path().extension() == ".tmp") {
                fs::remove(de.path(), ec);
                continue;
            }
            if (de.path().extension() != ".ik2c") continue;
            const double age = std::chrono::duration<double>(fs::file_time_type::clock::now() -
                                                             fs::last_write_time(de.path(), ec)).count() / 86400.0;
            if (age > o_.days) {   // (the age limit, named separately from another model's or format's below)
                ++aged;
                oldest_aged = std::max(oldest_aged, age);
                fs::remove(de.path(), ec);
                continue;
            }
            Conv cv;
            if (!read_conv(o_, de.path().string(), cv, true)) {   // (another model's or format's)
                ++bad;
                fs::remove(de.path(), ec);
                continue;
            }
            parked.push_back(std::move(cv));
            ++n;
        }
        folder_trim();
        std::string msg = "folder " + o_.dir + ": " + std::to_string(n) + " saved conversation(s)";
        if (aged) {
            char age_b[128];
            std::snprintf(age_b, sizeof age_b, ", %zu older than the age limit (%.1f days at most, %.1f days since last use) - removed",
                          aged, o_.days, oldest_aged);
            msg += age_b;
        }
        if (bad) msg += ", " + std::to_string(bad) + " not this model's or format's - removed";
        say_(msg);
    }

    // Room for `need` bytes in the folder (session_cap.hpp: its real use under SAGUARO_IK2_SLOT_GB and the disk's
    // 16 GB floor): its files not touched longest go, never one in use nor `keep`; false (+ why): it does not
    // fit and nothing went.  The bytes of the writes in flight count as needed too (their files are not on disk
    // yet).  A 'writing' entry whose old file goes has its write claimed first (bl12 step 3); a kept conversation
    // whose file went: in host memory, written again when it leaves; only in the folder, its entry loses the file
    // (reap_gone drops it - not here, a caller may hold a reference into `parked`)
    bool folder_room(uint64_t need, const std::string& keep, std::string* why,
                     maya::session_cap::Plan* out = nullptr) {
        namespace fs = std::filesystem;
        std::error_code ec;
        for (const Conv& cv : parked)   // (a write in flight: only what is not on disk yet - its .tmp so far, or its
            if (cv.writing) need += in_flight_rest(cv);   //  finished file, the folder already counts; int-134 card)
        std::vector<std::vector<std::string>> files;
        std::vector<uint64_t> rec;
        std::vector<bool> busy;
        for (const auto& de : fs::directory_iterator(o_.dir, ec)) {
            if (de.path().extension() != ".ik2c") continue;
            const std::string p = de.path().string();
            std::error_code tc;
            files.push_back({p});
            rec.push_back((uint64_t) fs::last_write_time(de.path(), tc).time_since_epoch().count());
            busy.push_back(p == keep || (in_use && in_use(p)));
        }
        const maya::session_cap::Plan plan = folder_.plan(need, files, rec, busy);
        if (out != nullptr) *out = plan;
        if (!plan.fits) {
            if (why != nullptr) *why = plan.why;
            return false;
        }
        for (size_t i : plan.drop) {
            const std::string& gone = files[i][0];
            for (Conv& cv : parked)   // (a write still replacing this file, or writing it - its new name -
                                      //  is claimed before the file goes, so a just-renamed file is not lost unclaimed)
                if (cv.writing && (cv.file == gone || conv_path(o_.dir, cv.hist) == gone)) claim_writing(cv);
            fs::remove(gone, ec);
            for (Conv& cv : parked)
                if (cv.file == gone) {
                    cv.file.clear();
                    if (cv.loaded) cv.dirty = true;
                }
        }
        if (!plan.drop.empty() && say_)   // (int-134 card: an eviction says so, as GLM's)
            say_(maya::session_cap::size_limit_line(plan, plan.drop.size()));
        return true;
    }
    void reap_gone() {   // (kept only in the folder, and its file went)
        for (size_t j = parked.size(); j-- > 0;)
            if (!parked[j].loaded && parked[j].file.empty()) parked.erase(parked.begin() + (ptrdiff_t) j);
    }
    // The folder under its cap (session_cap.hpp); entries left without a file go
    void folder_trim() {
        if (!on_) return;
        (void) folder_room(0, "", nullptr);
        reap_gone();
    }

    // The finished background writes, applied (bl12 step 2): a conversation whose write finished ok keeps
    // its head and leaves host memory ("went to the folder"); a failed one is dropped.  The serve thread
    // calls this at the top of each request and inside trim_parked(); announce false (the engine's end)
    // leaves the tally to the caller.  Returns {written, dropped}.
    std::pair<int, int> drain(bool announce = true) {
        int wrote = 0, dropped = 0;
        if (!bgw_) return {0, 0};
        std::vector<maya::program::BgWriter::Result> rs;
        bgw_->drain_done(rs);
        for (const auto& r : rs) {
            bgw_->forget(r.key);   // (drained: its "finished ok" mark is not kept for the engine's life)
            int j = -1;
            for (int q = 0; q < (int) parked.size(); ++q)
                if (parked[q].writing && conv_hash(parked[q].hist) == r.key) { j = q; break; }
            if (j < 0) continue;   // (the entry moved on - a claim took its write back; its report is nobody's)
            Conv& cv = parked[j];
            cv.writing = false;
            if (r.ok) {
                cv.file = conv_path(o_.dir, cv.hist), cv.dirty = false;
                went_to_folder(cv, announce);
                ++wrote;
            } else {
                if (announce)
                    say_("a conversation of " + std::to_string(cv.hist.size()) + " tokens was dropped");
                parked.erase(parked.begin() + j);
                ++dropped;
            }
        }
        return {wrote, dropped};
    }

    // evict-skip-saved (QFN's SessionDir::already_saved at this engine's seam): the folder already holds
    // exactly this conversation - its file, this identity and format, these tokens and these picture hashes
    // and no more.  The write is skipped and the entry stands as saved.  `head` (when given): the file's
    // head, its snapshots' places included - what a read-back matches against, for a caller that must put
    // the file back into the table.  True also when a write of exactly it is queued or running in the
    // writer (QFN's land_turn: this write is skipped and the in-flight one lands).  False: no file,
    // a foreign or damaged one, or a file of another conversation that carries the same name (its head's
    // tokens or picture hashes say so - the name is the tokens' hash only).
    bool already_saved(const std::vector<int>& hist, const std::vector<uint64_t>& sig, Conv* head = nullptr) {
        if (!on_ || folder_.off()) return false;
        const uint64_t key = conv_hash(hist);
        if (bgw_) {
            const maya::program::BgWriter::State st = bgw_->state(key);
            if (st == maya::program::BgWriter::State::queued || st == maya::program::BgWriter::State::writing)
                return true;   // (a write of exactly this conversation is in flight: it lands)
        }
        Conv back;
        if (!read_conv(o_, conv_path(o_.dir, hist), back, true)) return false;
        if (back.hist != hist || back.sig != sig) return false;
        if (head != nullptr) *head = std::move(back);
        return true;
    }

    // The kept conversations within their count and memory: the least recent leave (bl12 step 2).  Where
    // the writer is on, a conversation worth saving is submitted to it - the entry becomes 'writing', is
    // no longer counted, and the trim moves on; its result is applied by drain().  Where the writer is off
    // - SAGUARO_IK2_SLOT_BG=0, or the submit would pass the held cap - the write is synchronous, as today.
    // A conversation the folder already holds as it is (already_saved) is not written: it goes to the
    // folder's heads without one.
    void trim_parked() {
        drain();
        for (;;) {
            reap_gone();
            int n = 0, lru = -1;
            size_t b = 0;
            for (int j = 0; j < (int) parked.size(); ++j) {
                if (!parked[j].loaded || parked[j].writing) continue;   // (a write in flight: on its way, not host memory)
                ++n, b += parked[j].bytes();
                if (lru < 0 || parked[j].used < parked[lru].used) lru = j;
            }
            if (lru < 0 || (n <= o_.keep_n && (double) b <= o_.keep_gb * 1073741824.0)) return;
            Conv& cv = parked[lru];
            bool kept = false;
            if (writes() && cv.hist.size() >= o_.slot_min) {
                if (!cv.dirty) {
                    went_to_folder(cv);   // (its file is already it: no write, the head stays)
                    kept = true;
                } else if (already_saved(cv.hist, cv.sig)) {
                    // (evict-skip-saved: the folder holds exactly this conversation - no write, the head stays)
                    say_("a conversation of " + std::to_string(cv.hist.size()) +
                         " tokens is already saved at its length: no write");
                    cv.file = conv_path(o_.dir, cv.hist);
                    cv.dirty = false;
                    went_to_folder(cv, false);
                    kept = true;
                } else if (!room_for(cv)) {
                    // (no room even after the folder's oldest went: dropped below)
                } else if (bgw_ && submit(cv)) {
                    kept = true;          // (on its way; the payload stays in RAM until the result is drained)
                } else if (write_conv(cv)) {
                    went_to_folder(cv);
                    kept = true;
                }
            }
            if (!kept) {
                say_("a conversation of " + std::to_string(cv.hist.size()) + " tokens was dropped");
                parked.erase(parked.begin() + lru);
            }
        }
    }

    // kv-priority (Ken 12-07, RULE memory: context-wins-over-caches): the host RAM a growing conversation's
    // K/V asks of the parked conversations - ik2_main.cu's kv_relief, the relief walk's step 3.  The least
    // recent payload leaves first, and a parked conversation is the first RAM to give under pressure
    // because it is on disk: a conversation whose file is whole keeps its head and loses only its payload
    // (a later request re-reads the file), one worth saving but not yet written is written to the folder
    // first (trim_parked's own policy - written synchronously here: the RAM must be free when this returns,
    // and a submitted write's payload stays in RAM until its result is drained), and one that cannot be
    // kept goes as trim_parked drops it.  The floor: no payload stays in RAM.  The pool is never grown -
    // keep_n / keep_gb are trim_parked's to hold; this only empties what they hold, so a pinned park is
    // never above its pool.  The live conversation is never touched (it is not in `parked`), and neither is
    // the one being restored: ik2_main.cu's unpark lifts its entry out of the table for the read-back's own
    // grow (the review's H1), so a grow's ask never reaches the very conversation it is making room for.
    // The bytes a drain() above already freed are the RAM's to keep - the returned figure is this call's
    // own.  The review's N3, documented not changed: the drain runs once at the entry, so a background
    // write finishing DURING this call stays 'writing' - its payload in RAM, the scan skips it - until
    // the next drain (the next request's top, trim_parked): the floor can be reached short of `need` on
    // this call alone, self-healing on the next grow.  Draining per iteration would free that RAM
    // uncounted (the figure above is this call's evictions') and could over-evict - not worth it for a
    // bounded, self-healing gap.
    uint64_t evict_for(uint64_t need) {
        if (need == 0 || !on_) return 0;
        drain();
        uint64_t freed = 0;
        for (;;) {
            reap_gone();
            if (freed >= need) break;
            int lru = -1;
            for (int j = 0; j < (int) parked.size(); ++j) {
                if (!parked[j].loaded || !parked[j].payload || parked[j].writing) continue;
                if (lru < 0 || parked[j].used < parked[lru].used) lru = j;
            }
            if (lru < 0) break;   // (the floor: no payload left in RAM)
            Conv& cv = parked[lru];
            const uint64_t b = cv.bytes();
            if (!cv.dirty && !cv.file.empty()) {
                went_to_folder(cv);   // (the file is the conversation: the payload leaves RAM, the head stays)
            } else if (writes() && cv.hist.size() >= o_.slot_min && room_for(cv) && write_conv(cv)) {
                went_to_folder(cv);   // (written to the folder, then out of RAM)
            } else {
                // (cannot be kept on disk - no folder, too small to be worth saving, no room, or the write
                //  failed: the entry goes as trim_parked drops it.  A stale file, if one stands, stays on
                //  disk for the folder's own trim)
                say_("a conversation of " + std::to_string(cv.hist.size()) + " tokens was dropped");
                parked.erase(parked.begin() + lru);
            }
            freed += b;
        }
        return freed;
    }

    // A 'writing' entry the caller takes back - its conversation comes back (unpark), a park supersedes
    // it, or folder_trim removes its file (bl12 step 3): its write is dropped or cancelled and waited
    // for, the entry stops being 'writing', and its payload stays in RAM either way.  True: the file is
    // complete (the write had finished ok before the claim) - the entry's file then names it.
    bool claim_writing(Conv& cv) {
        if (!cv.writing) return false;
        cv.writing = false;
        if (!bgw_) return false;
        const bool complete = bgw_->claim(conv_hash(cv.hist));
        if (complete) cv.file = conv_path(o_.dir, cv.hist), cv.dirty = false;
        return complete;
    }

    // The engine ends (bl12 step 4): every conversation worth saving goes to the folder - submitted like
    // trim_parked's - and the writer gets until `deadline` to finish them (BgWriter::flush_until); what
    // is left when the deadline passes is dropped (drop_queued), so the exit is never blocked by a slow
    // write.  Silent per conversation (the caller says the tally).  Returns {written, dropped}.
    std::pair<int, int> save_all(std::chrono::steady_clock::time_point deadline) {
        int wrote = 0, dropped = 0;
        if (!writes()) return {0, 0};
        std::vector<uint64_t> counted;   // (the conversations already counted as dropped: the tally below skips them)
        const auto d0 = drain(false);   // (whatever finished already is saved)
        wrote += d0.first, dropped += d0.second;
        int queued = 0;
        for (auto& cv : parked) {
            if (!cv.loaded || !cv.dirty || cv.hist.size() < o_.slot_min || cv.writing) continue;
            if (already_saved(cv.hist, cv.sig)) {   // (evict-skip-saved: the folder holds it as it is)
                cv.file = conv_path(o_.dir, cv.hist);
                cv.dirty = false;   // (saved: the deadline's left-behind tally below passes it by)
                continue;
            }
            if (!writes() || std::chrono::steady_clock::now() >= deadline) continue;   // (counted below as left)
            if (!room_for(cv)) {
                ++dropped;
                counted.push_back(conv_hash(cv.hist));
                continue;
            }
            if (bgw_ && submit(cv)) {
                ++queued;
                continue;
            }
            if (write_conv(cv)) {
                went_to_folder(cv, false);
                ++wrote;
            } else {
                ++dropped;
                counted.push_back(conv_hash(cv.hist));   // (review bl12 Low 1: counted once, not again below)
            }
        }
        if (bgw_) {
            if (!bgw_->flush_until(deadline, "exit")) bgw_->drop_queued();
            const auto d = drain(false);
            wrote += d.first, dropped += d.second;
        }
        for (const auto& cv : parked)   // (what the deadline left: still in RAM, not in the folder)
            if (cv.loaded && cv.dirty && cv.hist.size() >= o_.slot_min &&
                std::find(counted.begin(), counted.end(), conv_hash(cv.hist)) == counted.end())
                ++dropped;
        return {wrote, dropped};
    }

    // A conversation that is not kept (bl15: a --parallel slot's, saved before its slot is overwritten and at
    // QUIT): room made, then written on the caller's thread.  False: not written (no room, writes off, the
    // write failed)
    // The written conversation's head joins `parked` (int-134 review: so a --parallel read-back finds it in the
    // same run) - in the place of a head of the same file, else at the end: no row is erased, so a caller's
    // index into `parked` stays valid.
    bool save_now(Conv& cv) {
        if (!writes()) return false;
        // (evict-skip-saved: the folder already holds exactly this conversation - no room made, no write;
        //  the head below joins the table as any saved one's)
        if (!already_saved(cv.hist, cv.sig) && (!room_for(cv) || !write_conv(cv))) return false;
        Conv head;
        head.hist = cv.hist, head.sig = cv.sig, head.used = cv.used,
        head.file = conv_path(o_.dir, cv.hist);   // (the write's name, or the file that is already there)
        head.dirty = false, head.loaded = false;
        if (cv.payload)
            for (const auto& sn : cv.payload->snaps) head.points.push_back({sn.pos, !sn.last.empty()});
        for (Conv& p : parked)
            if (!p.loaded && !p.writing && p.file == head.file) {
                p = std::move(head);
                return true;
            }
        parked.push_back(std::move(head));
        return true;
    }

    std::vector<Conv> parked;

private:
    // Room for one conversation's file before its write (folder_room); false: a note, nothing written
    bool room_for(const Conv& cv) {
        std::string why;
        const uint64_t need = (uint64_t) cv.bytes() + cv.hist.size() * 4 + cv.sig.size() * 8 +
                              (cv.payload ? cv.payload->snaps.size() * 64 : 0) + o_.ident.size() + 4096;
        maya::session_cap::Plan p;
        if (folder_room(need, "", &why, &p)) return true;
        // (int-134 card: writes still in flight hold room no plan can free - their files are not there to evict.  Let
        //  them land (a file, then the oldest the plan may remove), then plan again - only when that can make this
        //  save fit: once landed, their .tmp bytes (now unremovable, in the plan's `kept`) become removable files and
        //  their rest is no longer asked; this save's own need must then fit under the cap beside what still stays.
        //  No drain here: a caller may hold a reference into `parked`)
        //  A write may land between the plan and this look: its .tmp is gone and measures 0 here, while the plan
        //  counted its bytes as unremovable - `landed`: that plan is out of date, so plan again whatever it said
        uint64_t tmp_on = 0;
        bool any = false, landed = false;
        for (const Conv& w : parked)
            if (w.writing && &w != &cv) {
                any = true;
                const std::string path = conv_path(o_.dir, w.hist);
                std::error_code ec;
                if (std::filesystem::exists(path + ".tmp", ec)) tmp_on += folder_.bytes_of(path + ".tmp");
                else if (std::filesystem::exists(path, ec)) landed = true;
            }
        const uint64_t kept_after = p.kept >= tmp_on ? p.kept - tmp_on : 0;
        const bool can_help = any && need <= p.cap && (landed || kept_after <= p.cap - need);
        bool waited = false;
        if (bgw_ && can_help)
            for (const Conv& w : parked)
                if (w.writing && &w != &cv) {
                    bgw_->wait(conv_hash(w.hist));
                    waited = true;
                }
        if (waited && folder_room(need, "", &why)) return true;
        say_("a conversation not saved: " + why);
        return false;
    }

    // A write in flight's bytes not on disk yet: its payload less what its .tmp (or its finished file) holds
    uint64_t in_flight_rest(const Conv& cv) const {
        // (measured as the folder's `used` measures it - session_cap's bytes_of: the allocated blocks, or the test's
        //  seam - so on ZFS (blocks reported late, compressed) the part not counted there is counted here)
        namespace fs = std::filesystem;
        std::error_code ec;
        // (finished - its file is whole, the folder counts it - though not drained yet: nothing left to write)
        if (bgw_ && bgw_->state(conv_hash(cv.hist)) == maya::program::BgWriter::State::yes) return 0;
        const std::string path = conv_path(o_.dir, cv.hist);
        uint64_t on = 0;
        if (fs::exists(path + ".tmp", ec)) on = folder_.bytes_of(path + ".tmp");
        else if (fs::exists(path, ec)) on = folder_.bytes_of(path);
        const uint64_t b = (uint64_t) cv.bytes();
        return on >= b ? 0 : b - on;
    }

    // The synchronous write, as before bl12: the serve thread holds it (the writer off, or the held cap
    // refused the submit).  The commit - the file's name, the clean mark - is the serve thread's, as the
    // background write's is in drain().
    bool write_conv(Conv& cv) {
        if (!cv.payload) return false;
        std::atomic<bool> none{false};
        const bool ok = write_conv_file(o_, cv.hist, cv.sig, *cv.payload, cv.file, none);
        if (ok) cv.file = conv_path(o_.dir, cv.hist), cv.dirty = false;
        return ok;
    }

    // The submit (bl12 step 2): the payload's shared object goes to the writer's queue without a copy;
    // the job's key is the conversation's file hash, so a resubmit of the same conversation replaces the
    // queued one ("never written twice") and a claim reaches exactly this conversation's write.
    bool submit(Conv& cv) {
        if (!bgw_ || !cv.payload) return false;
        const uint64_t bytes = cv.payload->bytes();
        ConvOpts oc = o_;
        const auto hist = cv.hist;
        const auto sig = cv.sig;
        auto pl = cv.payload;
        const std::string old = cv.file;
        maya::program::BgWriter::Job j;
        j.key = conv_hash(hist);
        j.bytes = bytes;
        j.write = [oc, hist, sig, pl, old](const std::atomic<bool>& cancel) {
            return write_conv_file(oc, hist, sig, *pl, old, cancel);
        };
        if (!bgw_->submit(std::move(j))) return false;
        cv.writing = true;
        return true;
    }

    // The success path as today (ik2_main.cu's trim_parked): the snapshots' places become the points,
    // the payload leaves host memory, only the file's head stays.
    void went_to_folder(Conv& cv, bool announce = true) {
        cv.points.clear();
        if (cv.payload)
            for (const auto& sn : cv.payload->snaps) cv.points.push_back({sn.pos, !sn.last.empty()});
        cv.payload.reset();
        cv.loaded = false;
        cv.writing = false;
        if (announce)
            say_("a conversation of " + std::to_string(cv.hist.size()) + " tokens went to the folder");
    }

    std::function<void(const std::string&)> say_;
    ConvOpts o_;
    maya::session_cap::Folder folder_;
    bool on_ = false;
    uint64_t clock_ = 0;
    std::unique_ptr<maya::program::BgWriter> bgw_;   // (declared last: destroyed first, while o_ / say_ live)
};

}  // namespace convs
}  // namespace ik2