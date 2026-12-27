// A folder of session files, one per conversation (--session-dir): the conversations the engine parks are written
// to it behind the engine's back (a writer thread, after a short delay so a conversation taken back at once is never
// written), and its files come back into the conversation cache - in the background after the start, newest first,
// or at once when a request continues one.  Every file is a session file (conversation_file.hpp) bound to this
// runtime's identity; a file this runtime refuses is deleted.  Pure host code: no CUDA.
//
// F10 (parallel restores): a returning conversation's file is read on the folder's own reader pool
// (submit_fetch / FetchJob) while the serve loop is still on another request, so several returning
// conversations' files read together on the NVMe instead of one behind the serve loop's work; the
// request takes its job's result at its fetch site (take_fetch_job).  The bytes are the ones fetch()
// would read: the same read_file, the same entry states, the same match.
#pragma once

#include "saguaro_qfn/core/conversation_file.hpp"
#include "saguaro_qfn/core/session_log.hpp"
#include "saguaro_qfn/core/write_pacer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

// The file lineage of one place a live conversation sits in (the main session, a batch slot): what its last turn
// save left, so the next one may write only what changed.  Written by the folder's writer, read by the serve loop.
struct SessionTurnTrack {
    std::atomic<uint64_t> commit{0}, written_seq{0};
    std::atomic<bool> broken{false};        // a turn save did not land (or its file wants a rewrite): capture whole next
    // save-tuning (SAGUARO_TURN_SAVE_DELAY_S and friends): a queued save of this place was dropped - the
    // write-behind delay (the conversation went on or away before it was due), the day's write budget, or
    // the minimum length - so the file holds only what landed.  The next capture re-bases its keep mask on
    // the landed save (the cells since are recaptured) instead of continuing a chain that never landed.
    std::atomic<bool> gapped{false};
    std::atomic<uint64_t> dropped_seq{0};   // the newest capture dropped (a save before it that lands leaves the gap)
    void gap(uint64_t seq) {
        if (dropped_seq.load() < seq) dropped_seq = seq;
        gapped = true;
    }
    std::atomic<int64_t> saved_tokens{-1};
    std::atomic<bool> followed{false};      // starts from a file read back (follow()); nothing of its own landed yet
    std::string path;                       // (the writer's)
};
struct SessionTurnJob {
    std::shared_ptr<SessionLogTurn> turn;
    std::shared_ptr<SessionTurnTrack> track;
    uint64_t seq = 0, base_seq = 0;         // this capture, and the one a delta continues
    double capture_ms = 0.0;                // what the capture cost the serve thread (for the log line)
    std::string label;                      // "main", "slot 3"
    // save-tuning: written no earlier than this (write-behind, SAGUARO_TURN_SAVE_DELAY_S; write_turn sets
    // it to now + the delay, so 0 - today - is due at once).  `rebased`: the capture re-based its keep
    // mask on the file's last landed save (the track was gapped), so the written_seq check does not apply:
    // the delta is valid onto the file's current commit either way (save_core verifies the chunks it leaves
    // out are there, and chunk hashes are content-addressed per position).
    std::chrono::steady_clock::time_point due;
    bool rebased = false;
};

// The folder's size cap as it stands now: the cap set (--session-dir-gib; 0: none) held under what the disk can give -
// the folder's own bytes plus the disk's free space, less `keep` bytes kept free (kDirKeepFree; --session-dir-no-reserve:
// 0): a disk with less free than that keeps nothing in the folder.  Without the disk's figures: the cap set, or 64 GiB.
struct SessionDirCap {
    uint64_t bytes = 0, fixed = 0, free = 0, total = 0, folder = 0, keep = 0;
    bool disk = false;
    std::string why() const;   // the log's "cap" line
};
constexpr uint64_t kDirKeepFree = 16000000000ull;   // what the disk keeps free by default (16 GB)
SessionDirCap session_dir_cap(uint64_t fixed_bytes, bool have_disk, uint64_t free_bytes, uint64_t total_bytes,
                              uint64_t folder_bytes, uint64_t keep_bytes = kDirKeepFree);
// F10: one pending restore - the session file a request's prompt continues, queued for the folder's reader pool
// while the serve loop is still on another request.  The stdin reader submits it when the request's line arrives
// (submit_fetch); the request takes it at its fetch site (take_fetch_job) and waits for the read to land.  The
// result is what SessionDir::fetch would return for the same ids: the same read_file, the same match, the same
// bytes - a pre-read changes when the disk work happens, never what comes back.
struct FetchJob {
    std::vector<int32_t> ids;               // the request's tokens (32-bit, as the files hold them)
    bool cvec = true;                       // the request's steering mode
    int64_t beat = 0;                       // only a file deeper than this is read (0: the deepest there is)
    bool landed_only = false;               // a file a save is being written to is passed over, not waited for
    uint64_t seq = 0;                       // the queue order it was submitted in
    // the pool thread's result, written before the promise is set (a reader that sees `ready()` sees these)
    std::optional<SavedConversation> image;
    int64_t tokens = 0;
    bool in_ram = false;                    // true: taken back from the writer's queue, no file behind it
    // a request has taken this job (take_fetch_job) and is waiting on it: the pool thread drops it after settling
    // instead of keeping the result for a later request.  Set under the folder's lock.
    std::atomic<bool> claimed{false};

    // the pool thread's one way to end the job: the result lands, then the request waiting on wait() is let
    // go (everything above is readable once ready() says so).  Once only - a job dropped before a pool thread
    // reached it is settled with no image, and the request falls back to reading inline.
    void settle(std::optional<SavedConversation> image_, int64_t tokens_, bool in_ram_) {
        bool expect = false;
        if (!settled_.compare_exchange_strong(expect, true)) return;
        image = std::move(image_);
        tokens = tokens_;
        in_ram = in_ram_;
        prom_.set_value();
    }
    void wait() { done_.wait(); }
    bool ready() const { return done_.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }

private:
    std::promise<void> prom_;
    std::future<void> done_ = prom_.get_future();
    std::atomic<bool> settled_{false};
};
using FetchJobPtr = std::shared_ptr<FetchJob>;

// How long a request waits for the turn save it would continue from (wait_turn_save) before it reads its prompt
// instead: a save lands far faster than its tokens are read again, and this stays under the watchdog's 60 s.
constexpr std::chrono::seconds kTurnSaveWait{30};

// The exit save's time budget for `bytes` at `rate` bytes/s (0: none measured - kExitSaveAssumedRate, a slow SATA
// disk's): half again the plain write time plus 5 s, in [kExitSaveMinS, kExitSaveMaxS].
constexpr double kExitSaveAssumedRate = 100e6, kExitSaveMinS = 10.0, kExitSaveMaxS = 600.0;
inline double exit_save_budget_s(uint64_t bytes, double rate) {
    const double r = rate > 0.0 ? rate : kExitSaveAssumedRate;
    const double s = (double) bytes / r * 1.5 + 5.0;
    return s < kExitSaveMinS ? kExitSaveMinS : s > kExitSaveMaxS ? kExitSaveMaxS : s;
}

class SessionDir {
public:
    struct Options {
        std::string dir;
        SessionFileIdentity id;
        // SAGUARO_YARN_ELASTIC: the identity of a conversation at the YaRN level (config 0: none); its files read as such
        SessionFileIdentity id_yarn;
        SessionReadLimits limits;              // this runtime's bounds (its stages included); admit = RAM preflight
                                               // (admit_mapped: a request's own mapped read only, never the preload)
        // the least recently used files go first when the folder is over its cap (or, a safety net, max_files) - and
        // before a write that would cross it; a file not written or resumed for max_age goes in any case.  The cap is
        // on the folder's real size on disk (every file in it, allocated blocks): session_dir_cap(max_bytes, the disk's
        // free space, keep_free_bytes), re-read at each write.  Never a file being read or written, nor one a live
        // conversation's turn saves go to (a SessionTurnTrack still held): a write that would not fit without them
        // is refused.
        size_t max_files = 64;
        uint64_t max_bytes = 64ull << 30;      // 0: the disk alone decides
        uint64_t keep_free_bytes = kDirKeepFree;
        // the disk's free and total bytes (tests); unset: the folder's file system
        std::function<bool(uint64_t& free, uint64_t& total)> disk_space;
        // one file's on-disk bytes (tests); unset: the file's stat (its allocated blocks).  The cap counts real disk
        // use; a file system whose block report lags or compresses (ZFS) is measured through this seam instead
        std::function<uint64_t(const std::string&)> stat_bytes;
        std::chrono::hours max_age{24 * 7};
        uint64_t preload_bytes = 0;            // the background preload stops before this many bytes (0: no preload)
        size_t preload_files = 0;
        std::chrono::milliseconds write_delay{30000};   // a parked image is written this long after it was parked
        uint64_t min_free_bytes = 4ull << 30;  // a write is refused when the disk would keep less than this free
        // save-tuning (PLAN-save-tuning), all off - today's behaviour - unless set:
        // SAGUARO_TURN_SAVE_DELAY_S: a turn's save is written this long after it was queued (write-behind);
        // a save still queued when the conversation goes on in place (a delta only - a whole capture lands,
        // it births the file) or away (the place is taken) is dropped, and the next save re-bases on the file.
        std::chrono::seconds turn_save_delay{0};
        // SAGUARO_TURN_SAVE_MIN_TOKENS: a conversation shorter than this is not saved at its turns (its file
        // stays what the last longer turn - or a park or the exit - left).
        uint64_t turn_save_min_tokens = 0;
        // SAGUARO_WRITE_BUDGET_GIB: the run's writes (every kind, per local day) stop past this many bytes:
        // the oldest queued turn save goes first, then new turn saves are refused.  0: no budget.
        uint64_t write_budget_bytes = 0;
        // PLAN-disk-stall-writes (issue #16) item 3: the save writes are paced so the page cache's unwritten
        // (dirty) pile cannot grow past what the disk takes (the setting dirty_cap_mb, in MiB - was
        // SAGUARO_DIRTY_CAP_MB; 0: off).  After each save
        // write the folder's writer starts writeback (sync_file_range, without waiting); every this many bytes
        // written it waits until the files written since the last wait are on the disk before its next job - the
        // writer thread waits, a request's path never does, and no save is dropped.  The stop's flush is not paced.
        uint64_t dirty_cap_bytes = 512ull << 20;
        // the pacer's seams (write_pacer_test): its clock, in seconds, and its sync (path, bytes, blocking)
        std::function<double()> pace_now;
        std::function<bool(const std::string&, uint64_t, bool)> pace_sync;
        // background writes go to appending files (session_log.hpp): a conversation's next save extends its own file
        // by what changed instead of writing it whole again.  Off (or unsupported): v1/v2 files, as before.
        bool append = true;
        SessionLogOptions log_format;
        // F10: reader threads for the pending restores' files (submit_fetch); 0: no pool, fetch reads on the
        // caller's thread as before.  The serve loop sets it to min(4, the batch's slots).
        size_t fetch_threads = 0;
        std::function<void(const std::string&)> log;
        std::function<void(const std::string&, bool)> read_block;  // tests (F10): on the reading thread, before (true) and
                                                                    // after (false) each file read, with the file's path
        // machine-readable notes for the server, one line each (no newline): an event
        // ("sess_event=<what> sess_tokens=N sess_bytes=B sess_ms=T sess_why=<why>") and, after every change, the
        // folder's state as JSON ("sess_json={...}", no spaces).  Called with the folder's lock held.
        std::function<void(const std::string&)> event;
        std::function<void()> write_block;     // tests: called on the writer thread after each block of a background write
    };
    explicit SessionDir(Options o);
    ~SessionDir();                             // stops the preload, writes every queued image, then stops
    SessionDir(const SessionDir&) = delete;
    SessionDir& operator=(const SessionDir&) = delete;

    // Index the folder (peek): the files this runtime reads; any other *.session file is deleted.  Starts the writer.
    void open();
    // The background preload: newest file first, until preload_bytes / preload_files.
    void start_preload();
    // A parked image, written after write_delay (or at flush).  Files it supersedes (the same conversation, older)
    // are deleted once it is on disk.
    void write(std::shared_ptr<const SavedConversation> image);
    // Low RAM: write a conversation NOW from streamed sources (no host copy of its K/V: conversation_snapshot_sources;
    // one list per stage image in stage_kv), on the caller's thread; indexed and superseding like a parked image.
    // `chain`: the conversation's whole checkpoint chain (token ids and images are used), for deciding which older
    // files it supersedes - the file itself holds what meta.checkpoints carries (SAGUARO_CKPT_SPREAD's spread set,
    // the deepest checkpoint alone with the knob off).
    bool write_now(const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                   const std::vector<std::vector<SessionKvSource>>& stage_kv, size_t& bytes, std::string& error,
                   const std::vector<ConversationCheckpoint>* chain = nullptr);
    // Before the caller moves `image` out (take): a queued write of it is dropped; a running one is cancelled - it stops
    // at its next block and its temporary file is removed (the conversation is in RAM again, its file is not needed) -
    // and waited for until it has stopped, with a watchdog beat each time it moves.  A write already in its flush or
    // publish is waited for to the end (it still reads the image to index the file).
    void claim(const SavedConversation* image);
    // A turn of a conversation that stays where it is, captured by the caller: written at once, in order, to that
    // conversation's appending file.  A delta lands only on the file its track names at the commit it continues.
    // (save-tuning: with turn_save_delay a job waits out the delay first - see cancel_turn.)
    void write_turn(SessionTurnJob job);
    // save-tuning (SAGUARO_TURN_SAVE_DELAY_S): drop the track's write-behind saves that are not due yet - the
    // conversation went on (begin: `only_deltas`, a whole capture still lands - it births the file, and dropping
    // it would force a whole recapture on the serve thread next turn), was parked (its park's own image is
    // written behind), or a newer whole capture of the same conversation replaces it.  A conversation that goes
    // away unparked lands its saves instead (land_turn): they are its only copy.
    // A due or running save is never touched (what is queued lands).  Each dropped save marks the track gapped:
    // the conversation's next capture re-bases its keep mask on the file's last landed save.
    void cancel_turn(SessionTurnTrack* track, const char* why, bool only_deltas = false);
    // The track's whole capture that is queued or being written: its seq (0: none).  Until it lands the next captures
    // can continue it: it is written before them.
    uint64_t whole_on_its_way(const SessionTurnTrack* track) const;
    // Whether `image` is safe on disk: written (its file, or a newer file of the same conversation, is in the folder),
    // or still on its way there.
    enum class Saved { no, queued, writing, yes };
    Saved saved(const std::shared_ptr<const SavedConversation>& image) const;
    // RAM is wanted: `image`'s queued write starts now instead of after write_delay (nullptr: every queued write of an
    // image only the queue still holds - what the cache already let go of is freed when its write ends).
    // Returns how many writes were moved up.
    size_t expedite(const SavedConversation* image = nullptr);
    // The RAM of images only the writer still holds (queued or being written): it comes back as their writes end.
    uint64_t orphan_bytes() const;
    // The images the preload has read, for the caller's cache (each file's image once).
    std::vector<SavedConversation> take_preloaded();
    // The on-disk conversation that continues `ids` furthest when it beats `beat` tokens, read now (or waited for
    // while the preload reads it).  nullopt when none beats it, or the read failed (logged; the file is deleted).
    // A file the RAM admission refuses is kept for a later turn, and the next file that beats `beat` is tried.
    // A conversation the caller's cache let go of before its file was written (queued behind write_delay, or being
    // written) is not lost: it lives on in the writer's queue, and is taken from there when it beats the files - a
    // queued write is dropped, a running one cancelled (claim) - and returned whole (every checkpoint, no read).
    // *in_ram says which: true for such an image (it has no file: a caller that cannot use it should keep it).
    // `landed_only`: a file a save is being written to is passed over instead of waited for without a limit (the caller
    // gave up on that save, wait_turn_save); any other file the prompt continues is still read.
    std::optional<SavedConversation> fetch(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                           bool cvec, int64_t beat, int64_t& tokens, bool* in_ram = nullptr,
                                           bool landed_only = false);
    // A track for a place that took the whole conversation of `path` as read at `commit`: its first turn save is then
    // a delta onto that file, as its next ones are.  Only for all of it - a chat that only starts like the file's must
    // not write there.  Another save that moves the file first breaks the track (the next capture is whole).
    // nullptr: no such file.
    std::shared_ptr<SessionTurnTrack> follow(const std::string& path, uint64_t commit, int64_t tokens);
    // How far the folder - its files, and the writer's queued and running images - continues `ids`, without reading
    // anything (the index and the images' tokens only): for a caller deciding where a request goes (a batch slot's
    // admission takes the path that fetches only when this beats what the slots hold).
    int64_t best_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) const;
    // Whether the conversation `ids` is already saved at exactly this state: the folder's file that `track` names
    // (or, when the track has no path yet, any file of the folder) holds these ids, this steering mode, and no more.
    // A park of a conversation this returns true for writes nothing - its file is already there, turn save or not.
    bool already_saved(const std::shared_ptr<SessionTurnTrack>& track, const std::vector<int32_t>& ids,
                       const std::vector<ConversationImageKey>& imgs, bool cvec) const;
    // A turn save for `track` still queued for the writer is the conversation's only copy once its place is
    // overwritten (a batch slot or the main session taken by another conversation): its queued saves move to the
    // front of the writer's queue, in their order, due now (the other places' saves keep their delay), and a
    // cancel_turn after that leaves them (it drops only saves not yet due).  Returns whether one was queued (the
    // caller then writes nothing itself).  With `ids`, the writer's running save of exactly these tokens counts too.
    // Either may still fail (the track's `broken`): the place goes once already_saved says so.
    bool land_turn(const std::shared_ptr<SessionTurnTrack>& track, const std::vector<int32_t>* ids = nullptr);
    // RAM is short: the queued saves of every place with a capture of at least `min_bytes` waiting out its delay are
    // written now, each place's in their order, so the captures can be let go of.  Any thread; the count moved up.
    size_t land_large_turns(size_t min_bytes);
    // A turn save on its way to its file - running, or queued and due - is in no index yet, and (a delta holds only
    // what changed) cannot be taken back from the writer as a parked image can: a request that continues it further
    // than `beat` and than anything the folder has waits here until it is over (landed, failed or dropped), for at
    // most `limit`.  Off the folder's lock `step` runs between two looks: the caller's own work (the batch's windows)
    // or a short sleep; false from it gives up.  A save still waiting out its delay is not waited for: its place still
    // holds the conversation.
    enum class TurnWait { none, over, gave_up };   // nothing to wait for / look in the folder again / fetch landed_only
    TurnWait wait_turn_save(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
                            int64_t beat, std::chrono::milliseconds limit, const std::function<bool()>& step);
    // save-race-followups (a): wait_turn_save's look WITHOUT the waiting: how far a turn save on its
    // way to its file (running, or queued and due) continues `ids`, when that is deeper than `beat`
    // and than anything the folder holds; 0: nothing to wait for.  A request's wait for its save is
    // its own state, checked once per loop turn through this (the serve loop goes on admitting,
    // decoding and stopping for everyone else meanwhile); wait_turn_save is the same look plus the
    // waiting, for a caller with no loop to check back (the main context's GEN path).
    int64_t turn_save_ahead(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                            bool cvec, int64_t beat) const;
    // F10: queue the file a request's prompt continues for the reader pool (the stdin reader calls this when a
    // text GEN/BGEN line arrives, so several returning conversations' files read together while the serve loop is
    // still on another request).  nullptr when the folder has no reader pool (fetch_threads 0) or the ids are
    // empty; the queue is bounded - past its cap the oldest queued job is dropped (its request never came).
    // The job's result is what fetch() would return for these ids: the same read, the same bytes.
    FetchJobPtr submit_fetch(const std::vector<int32_t>& ids, bool cvec, int64_t beat = 0, bool landed_only = false);
    // F10: the request whose tokens are `ids` takes its job.  A settled one (a pool thread already read it) comes
    // back ready; a pending one is claimed and stays for a pool thread to read, and the request waits on it.  Jobs
    // queued before a pending one and not claimed are dropped (their requests have gone by: refused, or read beside
    // the slots).  nullptr when none matches: the caller reads inline with fetch(), as before.
    FetchJobPtr take_fetch_job(const std::vector<int32_t>& ids, bool cvec);
    // The stdin reader's submit_fetch: does nothing when the request already went by (request_passed ran first).
    FetchJobPtr submit_pre_read(const std::vector<int32_t>& ids, bool cvec);
    // The request for `ids` has its state: a pre-read of it still queued, running or settled is of no use and its
    // image (a running state and its checkpoints, about 190 MiB of a Qwen4-35B conversation) goes now.
    void request_passed(const std::vector<int32_t>& ids, bool cvec);
    // The RAM of the settled pre-reads no request took, and letting them all go (RAM short: read again if asked for).
    uint64_t pre_read_bytes() const;
    size_t drop_pre_reads();
    // F10: jobs queued, reading, or settled and untaken (the log line, and the tests)
    size_t fetch_jobs() const;
    // F10: a text request line's tokens and steering mode - "GEN <max_new> [key=value ...] <ids>" or
    // "BGEN <slot> <max_new> [key=value ...] <ids>", the ids comma- or space-separated (the serve loop's own
    // parsing).  A picture request (GENI / BGENI) is not pre-read: its embeddings' file is not on the line.
    // False for any other line or a malformed id list.  Static: the stdin reader and the tests use it.
    static bool prefetch_ids(const std::string& line, std::vector<int32_t>& ids, int& cvec);
    // The engine is quitting: writes from here on are labelled as the shutdown's.
    void begin_exit();
    // Write every queued image now and wait until they are on disk.
    void flush();
    // The same, but waited for only until `deadline`, logged at start and at its end or timeout (`what` names the
    // phase: "exit").  false: writes were still queued or running when the deadline passed - drop_queued() gives up
    // on them so the exit is never blocked by them.
    bool flush_until(std::chrono::steady_clock::time_point deadline, const char* what);
    // The save ran out of time: forget the queued writes and cancel the running one (it stops at its next block).
    // What is on disk stays what the last turn left; the next turn save of a dropped one is written whole.
    void drop_queued();
    // The exit save's deadline: every write running or started from here on stops at its next block once it has
    // passed (a cancelled write leaves its file as its last commit, a new file not at all).
    void set_exit_deadline(std::chrono::steady_clock::time_point deadline);
    // The bytes still to write: the queued images and turns and the running write's whole image (an upper bound).
    uint64_t pending_bytes() const;
    // This folder's measured write rate (bytes/s, over the writes of this run that moved 64 MiB or more in all);
    // 0: nothing measured yet.
    double write_rate() const;
    size_t files() const;
    uint64_t bytes() const;                    // the folder's size on disk, every file in it
    uint64_t cap_bytes() const;                // its cap as last evaluated

    // Exposed for tests: does `newer` supersede `older` (the same conversation, further on)?
    static bool supersedes(const ConversationCheckpoint& newer_live, const std::vector<ConversationCheckpoint>& newer_chain,
                           const SessionPeek& older);

private:
    const SessionFileIdentity& id_of(const SavedConversation& s) const {
        return o_.id_yarn.config != 0 && s.live.rope_level == 1 ? o_.id_yarn : o_.id;
    }

    enum class State { idle, loading, preloaded, writing };   // writing: the writer is extending this file
    struct Entry {
        std::string path;
        SessionPeek peek;
        bool log = false;                      // an appending file (session_log.hpp)
        std::weak_ptr<const SavedConversation> image;   // the parked image it was last written from (saved())
        uint64_t seq = 0;                      // recency: higher is newer
        std::chrono::system_clock::time_point used;   // last written or resumed (the file's mtime across restarts)
        State state = State::idle;
    };
    struct Job {
        std::shared_ptr<const SavedConversation> image;
        std::chrono::steady_clock::time_point due;
    };
    struct Ready {
        std::string path;
        SavedConversation image;
    };

    void say(const std::string& m) const;
    void add_written_locked(const std::string& path, const SavedConversation& image, size_t written, double s,
                            const char* what, const std::vector<ConversationCheckpoint>* chain = nullptr,
                            const std::shared_ptr<const SavedConversation>& from = nullptr,
                            const SessionLogStats* log = nullptr);
    // turn-save-commit-miss: a whole write moved the conversation's appending file on (a parked image extending
    // it, a turn save's own file): the tracks naming it take the file's new commit and the tokens it now holds,
    // so the conversation's next delta turn save continues from where the file stands instead of being refused
    // "the file is not at the commit this turn continues".  Under mu_.
    void note_tracks_moved_locked(const std::string& path, uint64_t commit, int64_t tokens);
    void writer_loop();
    void preload_loop();
    // F10: one reader-pool thread: takes the oldest queued FetchJob and runs fetch_run on it, settling the job
    void fetch_loop();
    // fetch()'s body, for both callers: fetch() (the serve thread, as before) and fetch_loop (a pool thread,
    // F10).  `why` names the caller in the log's and the server's note (request / prefetch).  True when an
    // image came back; false when nothing matched, the read was deferred (RAM) or failed - the file kept or
    // dropped exactly as fetch() always did.  `take_back` false (a pool pre-read): a conversation only the writer
    // holds is never taken back from it - the run comes back empty and the request's inline fetch takes it, so an
    // image whose request never arrives is never lost (its write goes on).
    bool fetch_run(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
                   int64_t beat, SavedConversation& out, int64_t& tokens, bool& in_ram, const char* why,
                   bool take_back = true, bool landed_only = false);
    // `transient`: the read failed for a reason that is not the file's (not enough RAM right now): keep the file
    bool read_file(const std::string& path, SavedConversation& image, std::string& error, bool request,
                   bool* transient = nullptr) const;
    void drop_entry_locked(size_t i, const char* why);
    void touch_locked(Entry& e);
    void note_locked(const char* what, uint64_t tokens, uint64_t bytes, double ms, const char* why);
    void state_locked();
    // the folder's size on disk: every regular file in it (temporary and foreign files too), and each entry's part
    struct Usage {
        uint64_t total = 0;
        std::vector<uint64_t> entry;           // entries_[i]'s file
    };
    Usage usage_locked() const;
    uint64_t disk_bytes_of(const std::string& path) const;   // one file's on-disk bytes: the stat seam when set, else its stat
    uint64_t cap_locked(uint64_t folder);
    bool evictable_locked(size_t i) const;
    // evict the least recently used files until the folder plus `need` bytes fits its cap: false when it does not
    bool make_room_locked(uint64_t need, std::string* why);
    void enforce_caps_locked();
    SessionWriteOptions write_options();       // the writes' common options (the free-space floor, make_room)
    int64_t match_image(const SavedConversation& s, const std::vector<int32_t>& ids,
                        const std::vector<ConversationImageKey>& imgs, bool cvec) const;
    void wait_write_locked(std::unique_lock<std::mutex>& lk, const SavedConversation* image, const char* what);
    int64_t match(const Entry& e, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                  bool cvec) const;

    Options o_;
    SessionReadLimits preload_limits_;   // o_.limits without admit_mapped: a preload keeps what it reads in RAM
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> write_moved_{0};      // the background write's blocks and blocking steps so far
    std::atomic<uint64_t> write_blocking_{0};   // the bytes of the blocking step it is in, 0: streaming
    // claim: the image whose running write is to stop at its next block (its file is not needed: it was taken back)
    std::atomic<const SavedConversation*> write_cancel_{nullptr};
    std::vector<Entry> entries_;
    std::deque<Job> jobs_;
    std::deque<SessionTurnJob> turn_jobs_;
    std::vector<std::weak_ptr<SessionTurnTrack>> tracks_;   // the live conversations' tracks: their files stay
    uint64_t cap_bytes_ = 0;
    bool cap_said_ = false;
    bool turn_busy_ = false;
    std::shared_ptr<const SessionLogTurn> turn_taken_;    // the turn save the writer has in hand, from taking it to its end ...
    std::shared_ptr<SessionTurnTrack> turn_taken_track_;  // ... and its place (land_turn)
    // save-race-followups (b): a turn save waiting for a pre-read of its file to finish (turn_write's
    // wait): the job is out of turn_jobs_ and turn_busy_ is not set yet, so the drains (flush,
    // flush_until) count it here
    bool turn_waiting_ = false;
    uint64_t turn_taken_seq_ = 0;                         // ... and its seq (whole_on_its_way)
    std::shared_ptr<const SessionLogTurn> turn_writing_;   // the running turn save's capture (pending_bytes, wait_turn_save)
    uint64_t rate_bytes_ = 0;                   // write_rate: bytes written and seconds spent by this run's writes
    double rate_s_ = 0.0;
    // save-tuning (SAGUARO_WRITE_BUDGET_GIB): the local day the budget counter stands on, and its written bytes
    std::string budget_day_;
    uint64_t budget_written_ = 0;
    std::atomic<int64_t> exit_deadline_{0};     // set_exit_deadline (steady ticks; 0: none)
    bool past_exit_deadline() const;
    void note_rate_locked(uint64_t bytes, double s);
    bool over_budget_locked() const;   // save-tuning: the day's write budget (SAGUARO_WRITE_BUDGET_GIB) is spent
    void turn_write(std::unique_lock<std::mutex>& lk);
    std::vector<Ready> ready_;
    const SavedConversation* writing_ = nullptr;
    std::shared_ptr<const SavedConversation> writing_img_;   // the running write's image (fetch can take it back)
    uint64_t seq_ = 0, preloaded_bytes_ = 0;
    size_t preloaded_files_ = 0;
    bool stop_ = false, flushing_ = false, exiting_ = false;
    // F10: how many reads are in flight (fetch's own and the pool's): the preload waits it out, as the old
    // single `fetching_` did - a counter, because the pool reads several files at once now
    std::atomic<int> fetch_active_{0};
    // F10: the pending restores' queue and its readers (submit_fetch / take_fetch_job / fetch_loop)
    std::deque<FetchJobPtr> fetch_jobs_;                 // submitted, not yet read by a pool thread
    std::deque<FetchJobPtr> fetch_ready_;                // read, settled, waiting for their request to take them
    std::vector<FetchJobPtr> fetch_inflight_;            // popped by a pool thread, being read (a take claims it)
    std::deque<std::pair<size_t, uint64_t>> passed_;     // requests that went by with no job yet (length, hash)
    std::deque<std::pair<size_t, uint64_t>> taken_;      // (rc2c-nits-141 A3) requests that took their pre-read job: request_passed consumes these instead of recording a passed_ key, so a request that HAD a pre-read is not mistaken for one that went by with none
    std::condition_variable fetch_cv_;
    uint64_t fetch_seq_ = 0;
    std::vector<std::thread> fetchers_;
    std::thread writer_, preloader_;
    WritePacer pacer_;   // PLAN-disk-stall-writes: the writer thread's pace of the save writes (the dirty cap)
};

} // namespace strata::core
