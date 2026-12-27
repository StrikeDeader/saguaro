// runtime/conv/include/saguaro/conv/store.hpp - conv::Store: the conversations a model host holds, their state
// parts, and their tiers (ref/ARCH-saguaro.md 3, 5.5 and 10; SPEC LIFE-I5, LIFE-I6; D-003).
//
// A conversation owns its state (ARCH 5.5: "conversation-owned K/V, rows as views"): the Store allocates every
// StatePart the model's ModelSpec declared, hands the regions to the model as a KvView per call, and moves them
// as bytes - the model never writes sessions (ARCH 3). The tiers, newest first:
//   device  the regions are allocated (VRAM for the vram parts, host memory for the host parts);
//   host    parked: every part's bytes in host memory, the device regions given back;
//   file    saved under the session dir (the header + the parts' bytes), nothing in memory.
//
// The identity is QFN's continuation rule (engines/qfn/include/saguaro_qfn/program/conv_identity.hpp:99-145,
// Table::find - a request continues a conversation iff its prompt starts with exactly that conversation's
// history; the longest match wins, a tie goes to the request's hint, then the newest; the hint is never the
// match), over two histories per record, since the host keeps no per-position state of its own:
//   fed     every token the state holds, in position order (the prompt, then each decoded token the model fed);
//           a prompt that starts with all of it continues at pos = fed.size();
//   ckpt    the reply-start checkpoint: the fixed parts' bytes at one point of the last read - before the prompt's
//           last turn start (HostConfig::turn_token), as QFN's held_prefix (conv_identity.hpp:189-202): a next
//           turn re-renders the history up to there but not the reply's header or the reply, so it still reuses
//           all of it (thinking templates that add or strip <think>); with no turn token, one token before the
//           prompt's end, so a regenerate (the same prompt again) reuses all but its last token. A per-cell part
//           needs no checkpoint: the cells below the checkpoint are not rewritten by the reads and steps past it
//           (model.hpp's SeqView contract; a family's own slot at pos - 1 is rewritten from its token each call).
//           QFN's edited_prefix (an edit deep in the history going on from the slot's own state) is NOT ported:
//           a recurrent state cannot roll back to an arbitrary position, so such an edit reads from 0.
// Anything else reads from position 0 (the model's "pos 0 starts over") - or from a ROOT: the shared opening of an
// earlier chat (root.hpp: its system prompt and tools), kept as a parked copy of the whole state at that position
// (QFN's root checkpoint and its borrow, generate.cpp's slot_restore; there it lives inside the donor conversation,
// here it is a record of its own, so it outlives the donor and is saved like one). A new chat copies it and reads on.
//
// THE LAYOUT RULE the Store relies on (model.hpp's PartView): a per-cell region is position-major - position p's
// bytes_per_cell bytes at (p - region start) * bytes_per_cell - so the Store grows a region and parks it by its
// [0, used) prefix (run by run for a part of several runs, StatePart::blocks). A fixed part is moved whole.
//
// THE WINDOW (StoreConfig::window_cells; QFN's KV streaming - --kv-resident's newest cells on the card, the
// rest on the host, engines/qfn/src/program/generate.cpp plan_demand + include/saguaro_qfn/core/kv_host_growth.hpp):
// a per-cell Tier::both part keeps at most window_cells positions in its VRAM region; past them the oldest
// cells move to its host region ([0, split)), which grows in host_step_cells steps by doubling - context not
// in use costs nothing. The slide keeps [need - window / 2, need) on the card (the family's PartArena::ensure
// rule, models/nemochonk/model/nc_state.cpp). The other per-cell parts (VRAM-only) grow to the context.
//
// One owner: the sched thread (ARCH 2.1). No locks: the session folder's threads (session_io.hpp) work on jobs, and
// service() takes over what they finished. A record whose file is being written lends its host memory to the writer;
// everything here that changes or frees that memory stops the write first (claim).
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/mem/quiet_memory.hpp"
#include "saguaro/conv/session_io.hpp"
#include "saguaro/model/model.hpp"

#include <chrono>
#include <cstdint>
#include <span>
#include <utility>
#include <functional>
#include <list>
#include <memory>
#include <string>
#include <vector>

namespace saguaro::conv {

enum class Tier : uint8_t { device, host, file };
const char* tier_name(Tier t);

struct StoreConfig {
    // Restore points of a state that cannot be cut at any position (fixed parts: QFN's recurrence), beside the
    // reply-start checkpoint: one every `point_every` tokens of a read, thinned by their distance from the end
    // (slot_grid.hpp), so an edited or compacted history goes on from the deepest one. 0: the reply start alone.
    int64_t point_every = 0;
    int point_buckets = 6;
    int64_t initial_cells = 4096;  // a new conversation's per-cell capacity (grown by doubling, ARCH 5.6's elastic)
    int64_t max_cells = 0;         // the context: no part grows past it (0: initial_cells)
    int resident = 4;              // conversations kept on the device tier; an idle one past it parks (LRU, or
                                   // the recent split when recent_split is on)
    int keep = 64;                 // conversations kept at all (conv_identity.hpp's kMaxRecords); past it the
                                   // LRU idle one is saved (with a session dir) or dropped
    std::string dir;               // the session dir (empty: no files)
    uint64_t dir_keep_free = 16000000000ull;   // what a save leaves free on the session dir's disk (QFN's kDirKeepFree;
                                   // 0: no floor): the oldest files that are nothing else leave for it, or the save is refused
    uint64_t dir_cap = 0;          // the session folder's size limit (0: the disk alone decides); past it the oldest leave
    // The files an older program (saguaro-qfn: .session, .sessionlog) keeps in this folder: nothing here reads them, but they
    // count to the limit, leave first for room, and at once when not used for `old_days`.
    std::string old_dir;
    double old_days = 7;
    std::function<uint64_t()> disk_free;       // tests: the disk's free bytes
    std::function<void(bool write)> io_tap;    // tests: SessionIo's
    std::function<void()> io_start;            // SessionIo's `start`
    int readers = 4;               // files read at once
    std::string identity;          // the model's identity (family + pack + state layout): a file of another drops
    std::vector<int> part_dev;     // each part's device (the plan's; -1 for a host part)
    // The VRAM window of the per-cell Tier::both parts (QFN's --kv-resident: the newest cells on the card, the
    // older ones in a host region that grows with the conversation - kv_host_growth.hpp's start + doubling).
    // 0 (or >= max_cells): every cell in VRAM. A call's span (a read chunk + the draft width) must stay within
    // window / 2: a slide keeps [need - window / 2, need) on the card.
    int64_t window_cells = 0;
    int64_t host_step_cells = 32768;   // the host region's first size and its growth unit (kv_host_growth's step)
    // Book as used (the host's give-way, model::Model::give_way): called before every card allocation of `bytes`
    // on `dev` (failed false), and once more when one fails, before its retry (failed true) - the host makes the
    // room (the family's expert cache gives way).  `conv` is the allocating record's id (0: none). Empty: none.
    std::function<void(int dev, size_t bytes, bool failed, uint64_t conv)> make_room;
    // The host's state budget per card (F5): how far `bytes` more on `dev` would run past what the plan left the
    // conversations there (0: within it). Past it the idle device conversations park first (idle_device_pick's
    // order), then make_room. Empty: no budget (only a refused allocation parks).
    std::function<uint64_t(int dev, size_t bytes)> shortfall;
    size_t card_floor = 0;         // bytes a card keeps free past the conversations: the kernels' own allocations
    int booked_rows = 0;           // the conversations whose fixed parts the plan booked with the load; more of them
                                   // count against the budget (0: a fixed part is asked for in full, held ones uncounted)
    // The host RAM the conversations held in memory may take (F8: parked bytes + host tiers); past it the LRU idle
    // one goes to its file or leaves, as past `keep`. 0: no bound.
    uint64_t keep_bytes = 0;
    // The RAM the machine has free now, its reserve kept (~0: unknown), and what else gives RAM up first (the experts'
    // copies): with a keep_bytes the conversations then never grow past the RAM that is really there.
    std::function<uint64_t()> host_free;
    std::function<uint64_t(uint64_t bytes)> host_give;
    uint64_t write_budget = 0;     // a day's file writes past this end the turn saves until midnight (SAGUARO_WRITE_BUDGET_GIB); 0: none
    bool take_over = false;        // Store::take_over, for a state that grows in place
    // A chat's file grows by what is new since its last save (session_log.hpp; QFN's SAGUARO_SESSION_APPEND) and is written
    // whole again once more than `append_spare` and more than it holds is unused. Off: a whole file at each save.
    bool append = true;
    uint64_t append_spare = 512u << 20;
    bool append_verify = false;    // what a save would leave out is read and compared all the same (SAGUARO_TURN_SAVE_VERIFY)
    int savers = 1;                // engines that may write their exit saves to this disk at the same time: each allows
                                   // itself the time of all of them
    // SAGUARO_HOST_RECENT_S (host_main reads it; off by default): the idle pass parks a conversation whose
    // turn ended more than `recent_s` ago (rank 3, idle_vram_old) before one whose turn ended within it
    // (rank 6, idle_vram_recent - an agent between tool calls), least recently used (`stamp`) inside each
    // group. Off: the plain LRU by `stamp`, as before. The bar is strict - a turn ended exactly `recent_s`
    // ago is still recent - and a record with no turn-end stamp is recent: no turn has ended for it yet.
    bool recent_split = false;
    double recent_s = config::kRecentS;   // the compiled value (tuning_table_generated.hpp); the host may set it
    std::function<std::chrono::steady_clock::time_point()> clock;   // tests: the "now" the recent split reads
                                                                     // (empty: steady_clock::now())
    // SAGUARO_HOST_WINDOW_GROWS (app/model_host/host_main.cpp reads it; OFF until measured; ref/ELASTIC-HOST-PLAN.md
    // step 7): the window is elastic. The cap never shrinks below `window_floor` (the host sets it to what keeps a
    // read's span within the window's half: 2 x (read chunk + draft + 2); 0: the floor is 1 cell). `window_give`:
    // the host's give - dev_alloc asks it when the budget is short (the shortfall, before the idle parking) and
    // when the card refused (the refused bytes, before the family's cache gives way again): the window is the
    // FIRST to give memory back. Empty: the window does not give (the cache gives way and the idle park as today).
    int64_t window_floor = 0;
    std::function<uint64_t(int dev, size_t bytes, uint64_t conv)> window_give;
};

// An earlier point of a conversation it can go on from: the fixed parts' bytes there, its tokens fed[0, pos).
struct Point {
    int64_t pos = 0;
    std::vector<std::vector<uint8_t>> fixed;   // (as Record::ckpt_fixed; empty on the file tier)
};

struct Record {
    uint64_t id = 0;
    bool root = false;               // a shared opening (see above): never a conversation, only copied from
    int64_t hint = 0;                // the server's conversation id (a display key only, LIFE-I5)
    std::vector<int32_t> fed;        // the tokens the state holds, position order
    // (host-pictures-141 step 4) the pictures the state was read from, in prompt order: each one's key from
    // the server (the hash of the picture's prepared pixels - QFN #2228's img_keys).  A record matches a
    // request only while its keys are a prefix of the request's: a changed picture is another chat (the
    // state after it was read from the old picture's rows, and the server re-sends every turn's pictures,
    // so a true continuation always carries them).  Empty: a record from before the keys, or a text-only
    // state - it matches as before (the token match alone).
    std::vector<uint64_t> img_keys;
    std::vector<int32_t> ckpt_tokens;   // the reply-start checkpoint's prompt (empty: none)
    std::vector<std::vector<uint8_t>> ckpt_fixed;   // its fixed parts' bytes (spec order; empty for per-cell)
    int32_t mark = 0;                // SeqView::mark
    std::vector<Point> points;       // earlier ones, ascending; every one a prefix of `fed`
    Tier tier = Tier::device;
    bool busy = false;               // a row holds it
    bool tainted = false;            // drop_unsafe() met it at work: it goes when its reply ends
    int place = -1;                  // its in-place parts' addresses (Store::places_)
    uint64_t stamp = 0;              // the last use (LRU)
    int64_t cells = 0;               // the per-cell regions' capacity (device tier)
    std::vector<model::PartView> views;            // device tier
    std::vector<std::vector<uint8_t>> parked;      // host tier: each part's bytes (a kept part's: its cells past split)
    // host tier (F8): a windowed part's host region kept through the park - already in RAM, never copied; its
    // split. Empty / base null: none
    std::vector<model::PartRegion> kept;
    std::vector<int64_t> kept_split;
    std::string file;                // file tier (and the last save's path)
    std::shared_ptr<Save> save;      // its file being written (null: none)
    bool leaving = false;            // ... and then its memory goes: it is past `keep`
    int64_t out = 0;                 // ... and then it is another engine's: send_out's id (0: no)
    std::shared_ptr<Fetch> fetch;    // file tier: its file being read
    std::shared_ptr<std::pair<Record, std::vector<std::vector<uint8_t>>>> fetched;   // ... into here
    std::string fetch_err;           // file tier: why the last read failed
    // `file` is a growing one: its last commit, its size, and what of the chat still is as saved there - the cells before
    // `same`, the points of `same_points` up to it (whatever takes the chat back lowers `same`)
    uint64_t commit = 0, file_end = 0;
    int64_t same = 0;
    int32_t same_mark = 0;           // (another SeqView::mark: the cells were computed anew)
    std::vector<int64_t> same_points;
    bool older = false;              // its file's last save was damaged: the one before it came back, `fed` is that one's
    bool dirty = false;              // the state changed since `file` was written (a save writes it anew)
    std::chrono::steady_clock::time_point kept_at{};   // its rest was last tried and did not go (idle_at stays: the turn save waits by it)
    std::chrono::steady_clock::time_point unsaved_at{};   // its save last failed (tried again a delay later; idle_at stays)
    std::chrono::steady_clock::time_point idle_at{};   // its last turn's end (the turn save's clock; the epoch
                                                        // until a turn first ends: no turn-end stamp yet)
};

struct Match {
    Record* rec = nullptr;    // null: a new conversation
    int64_t reuse = 0;        // the positions the state serves
    bool from_ckpt = false;   // the reuse is the reply-start checkpoint's
    const char* mode = "new"; // conv_identity's Mode names: new / continue
};

// send_out's answer: the file the conversation is in, no longer this store's.
struct Sent {
    int64_t id = 0;
    bool ok = false;
    std::string file;
    int64_t held = 0;
};

struct StoreStats {
    uint64_t parks = 0, restores = 0, saves = 0, loads = 0, drops = 0, grows = 0, unslides = 0;
    uint64_t roots = 0, root_uses = 0;   // shared openings kept / copied into a new chat
    uint64_t take_overs = 0;
    uint64_t short_parks = 0;   // idle conversations parked because a card refused an allocation (dev_alloc)
    uint64_t park_bytes = 0, restore_bytes = 0;
    double park_ms = 0, restore_ms = 0;
    uint64_t save_bytes = 0, save_bad = 0;   // written to the disk; append_verify's differing chunks
    uint64_t window_grows = 0, window_gives = 0;   // SAGUARO_HOST_WINDOW_GROWS: the quiet point's grows / a need's
    uint64_t window_grow_bytes = 0, window_give_bytes = 0;   // gives, and the bytes each moved
};

class Store {
public:
    Store(const model::ModelSpec& spec, mem::PartMemory& memory, StoreConfig cfg);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    // The record an admission continues (idle records only), or none. Pure: nothing moves.
    // `img_keys`: the request's picture keys (host-pictures-141 step 4; empty: a text request, or a client
    // that sends none).  A record whose own keys are not a prefix of them does not match - its state was
    // read from different pictures, so the request is another chat.
    Match match(std::span<const int32_t> prompt, int64_t hint, std::span<const uint64_t> img_keys = {}) const;
    // A new conversation on the device tier at the initial capacity; null with `err` when the memory is not there.
    // A new conversation in the memory of a short idle one, whose state goes to RAM (QFN's slots: what was captured over
    // the addresses goes on). Null: cfg.take_over is off, the cards hold fewer than `resident`, or none is short enough.
    Record* take_over(int64_t hint);
    Record* create(int64_t hint, std::string& err);
    // Back onto the device tier (from host or file). False with `err`: a file that does not read is dropped; a
    // memory shortage leaves the record on its tier.
    bool make_resident(Record& r, std::string& err);
    // Every per-cell part able to hold positions [0, need). False when need > max_cells or the memory is short.
    bool ensure_cells(Record& r, int64_t need, std::string& err);
    // The reply-start checkpoint: the fixed parts' bytes now, for pos = prompt.size(): the state stands there, or at
    // most rewind() positions past it.
    bool checkpoint(Record& r, std::span<const int32_t> prompt, std::string& err);
    int64_t rewind() const { return spec_.rewind; }
    // The state at r's position (a read standing at its prompt's root) kept as a root; the LRU one past kMaxRoots leaves.
    bool save_root(const Record& r, std::string& err);
    // The longest root `prompt` starts with (and goes on past), or null.
    Record* find_root(std::span<const int32_t> prompt) const;
    // The root's state into `r`, a record at position 0. False with `err`: r is at position 0 again.
    bool mount_root(Record& r, Record& root, std::string& err);
    // Roll the fixed parts back to the checkpoint - or to the earlier point at `pos`, which becomes it, the later ones
    // gone (the caller then reads from ckpt_tokens.size()).
    bool restore_checkpoint(Record& r, std::string& err, int64_t pos = -1);
    // The state now, at fed.size(), kept as an earlier point (StoreConfig::point_every).
    bool keep_point(Record& r, std::string& err);
    // ... card by card while a read goes on: `dev`'s fixed parts into q (-1: the host's, from `host`), from any thread;
    // then the whole ones join r's points.  points_fit(): how many more of them the RAM takes.
    int64_t points_fit(const Record& r) const;
    void point_part(const Record& r, int dev, std::span<const uint8_t> host, Point& q);
    void add_points(Record& r, std::list<Point>& points);
    // A new conversation that starts as r's first `pos` tokens (its checkpoint or a point; r on the device tier and
    // unchanged): another chat's history stays its own. Null with `err`.
    Record* fork(Record& r, int64_t pos, int64_t hint, std::string& err);
    // The next write at `pos` (a reuse that rolled back: a checkpoint restore, a shorter match): every windowed
    // part that slid past it brings [max(0, pos - window / 2), pos) back onto the card from its host tier, so
    // the write lands in VRAM again (QFN keeps the host copy authoritative and re-stages a page that left the
    // resident window as a miss: engines/qfn/src/kernels/cuda/kv_stream.cu's resolve). In place: the window's
    // cells at or past `pos` are stale anyway.
    bool unslide(Record& r, int64_t pos, std::string& err);
    // The record starts over at position 0 (G4: a read anew after a failed checkpoint restore or unslide): no
    // tokens, no checkpoint, every windowed part's window back over cell 0 (nothing to copy back: no cell is kept).
    void restart(Record& r);
    // Whether the last create / make_resident / ensure_cells / mount_root failed for want of memory (else: a copy, a file).
    bool short_of_memory() const { return short_; }
    bool park(Record& r, std::string& err);   // device -> host
    // The model found no card memory for a read or a step: the longest idle chat leaves the cards for RAM (or its current file).
    // False: none is left that can.
    bool give_card();
    // A chat at rest gives its card memory back: its copy stays in RAM - or, past keep_bytes, in its current file.
    // False: it stays on the card.
    bool rest(Record& r, std::string& err);
    std::chrono::steady_clock::time_point now() const { return cfg_.clock ? cfg_.clock() : std::chrono::steady_clock::now(); }
    // Whether r's card bytes fit in host RAM within keep_bytes (a pause in the middle of an answer).
    bool can_park(const Record& r) const;
    uint64_t keep_limit() const;   // keep_bytes, or less: what they hold and the RAM free now
    uint64_t host_bytes() const;   // what the conversations hold in host RAM now, those being read in included
    // file -> host on a reader thread: the state now (asked again after service()). stopped: r is not a file.
    IoState fetch(Record& r);
    // Its file written in the background (true: under way, or the file is current; it stays on its tier).
    bool begin_save(Record& r, std::string& err);
    // The local day's file writes are past write_budget: no turn save now; a chat that leaves the RAM and the exit write as usual.
    bool over_write_budget();
    // The record is about to be used: a write of it stops (it stays dirty and is written after its next turn).
    void claim(Record& r);
    // The threads' finished work taken over, up to `budget` card bytes handed to the writer; true: something moved.
    bool service(size_t budget);
    bool io_pending() const;   // a save or a fetch is under way
    SessionIo* io() const { return io_.get(); }
    // begin_save, and its end waited for
    bool save(Record& r, std::string& err);
    void wait_io();   // every save and fetch under way ended
    // Out of the store, its file too.  keep_file: the last save's stays (from before what went wrong), but not a whole
    // file that ended while it did.
    void drop(Record& r, bool keep_file = false);
    // The give-way table's rank 1 (saved_ram_copies, MEM-7 / LIFE-11): the RAM copies of conversations whose disk
    // copy is clean - parked, file current - leave for the file tier, coldest (least recently used) first; the
    // conversation reads back from its file.  The bytes freed.  A record being saved (its memory is lent to the
    // writer), a busy, a root, a leaving or a dirty record never gives: a copy leaves only once its file is
    // complete.  0: no session dir, or nothing clean to give.
    size_t give_saved_copies(size_t want);
    // The conversation `prompt` continues leaves for another engine on this machine: its file written unless current,
    // the record forgotten, the file left in place. The answer is in take_sent() (at once, or after a service()).
    void send_out(std::span<const int32_t> prompt, int64_t id);
    std::vector<Sent> take_sent() { return std::exchange(sent_, {}); }
    // Another engine's file becomes this store's: renamed into its folder - the one step that changes the owner.
    // Null with `err`: gone, or of another model or layout (left alone).
    Record* adopt(const std::string& file, std::string& err);
    // After a turn: the LRU idle records past `resident` park, past `keep` are saved (with a dir) or dropped.
    void settle();
    // At exit: the records saved (with a dir), the latest used first, within exit_save_s(). At start: the dir's
    // files indexed as file-tier records.
    void save_all(bool under_way_only = false);
    double exit_save_s() const;
    int load_dir();

    model::KvView kv(const Record& r) const { return model::KvView{std::span<const model::PartView>(r.views)}; }
    std::vector<Record*> records();
    const StoreStats& stats() const { return stats_; }
    uint64_t device_bytes(const Record& r) const;   // its regions' bytes (device tier)
    uint64_t device_bytes(const Record& r, int dev) const;   // ... on card `dev`
    uint64_t card_bytes(int dev) const;   // every device-tier record's per-cell regions on card `dev`, and the
                                          // fixed parts past the plan's one set a row (StoreConfig::booked_rows)
    // The window's shape on `dev` for the host's quiet-point step (SAGUARO_HOST_WINDOW_GROWS; host_plan.hpp's
    // WindowElastic reads it).
    struct WindowFacts {
        int64_t cap = 0;          // the cap now (StoreConfig::window_cells)
        int records = 0;          // the idle device-tier records with a windowed part on the card
        uint64_t cell_bytes = 0;  // one record's windowed bytes a cell of the cap adds
        uint64_t bytes = 0;       // the windowed VRAM bytes on the card now (every device-tier record's)
        uint64_t room = 0;        // the bytes the window can still take: the idle records' regions grown to the
                                  // context's cap (min of the record's cells and max_cells - 1)
    };
    WindowFacts window_facts(int dev) const;
    // The windowed parts' VRAM bytes on `dev`: every device-tier record's windowed region there.
    uint64_t window_bytes(int dev) const;
    // The window moves to `window` cells (the host's quiet point; clamped to [window_floor, max_cells - 1]): the
    // cap (StoreConfig::window_cells) and every idle device-tier record's windowed regions move with it - a grow
    // pulls cells back from the host tier into a larger VRAM region, a shrink gives the oldest cells to the host
    // tier and the VRAM back. The record's held positions (split + vram.cells) are conserved. A busy record (a row
    // holds it: a step under way may point into its regions) keeps the window it has; a record's save under way is
    // stopped first (claim - the record stays dirty and is saved after its next turn). Soft per record: one that
    // cannot move (no memory for the new region or the host reserve) stays as it is. false + err only when a
    // record's move failed halfway (the record keeps the window it has; `why` the caller may say).
    bool resize_window(int64_t window, std::string& err);
    // The window gives `want` bytes back on `dev` (dev_alloc, under a need: before the idle parking and before
    // the family's cache gives way again - the window is performance-only, the cache's slots are experts a decode is
    // waiting for): the cap moves to the widest cap that frees at least `want` on `dev` AND whose new regions fit
    // the card's free (the shrink's transient: a new region is taken while the old is still held) - never past
    // window_floor - and the idle records' windowed regions move with it. The bytes freed (<= want; soft - a busy
    // record holds what it has, and a move the card refuses leaves the record as it is). 0: the window cannot give
    // (at its floor, nothing on `dev` can, or the seat says nothing about the card). `conv` is the allocating
    // record's id for the give's log line (0: none).
    uint64_t give_window(int dev, uint64_t want, uint64_t conv = 0);
    // Non-finite logits in one chat (QFN #879): nothing that may hold the poison is continued - every idle conversation
    // and shared opening leaves memory (for its clean file, or for good), one at work when its reply ends.
    void drop_unsafe();
    // Called with a record's id before the memory of a chat that decodes is moved (Model::settle).
    std::function<void(uint64_t)> before_move;
    // Its memory (quiet_memory.hpp): the loop says when a step or a read is under way, and lands them for a need.
    mem::QuietMemory& memory() { return mem_; }
    model::SeqView view(Record& r) const {   // the row as a call sees it
        model::SeqView v;
        v.conv = r.id;
        v.pos = (int64_t) r.fed.size();
        v.kv = kv(r);
        v.mark = &r.mark;
        return v;
    }
    const model::ModelSpec& spec() const { return spec_; }
    const StoreConfig& config() const { return cfg_; }
    void touch(Record& r) { r.stamp = ++tick_; }

private:
    bool alloc_views(Record& r, int64_t cells, std::string& err);
    using Take = std::function<void*()>;   // (empty: a new allocation)
    void* dev_alloc(int dev, size_t bytes, const Record* self, bool fixed = false, const Take& take = {});
    void* card_take(int dev, size_t bytes, const Take& take);
    bool in_place(size_t i) const { return spec_.state[i].in_place && !windowed(i); }
    // Part i of the record, `cells` positions (a fixed part: all of it), at its place; null: no memory, or (none) this
    // seat has no such regions.
    void* place_part(Record& r, size_t i, int64_t cells, bool& none);
    int place_of(Record& r);
    uint64_t fixed_past(int dev, uint64_t more) const;
    // The next idle device record to park (never `self`, never busy): with recent_split on, old (turn ended
    // more than recent_s ago) before recent, least recently used inside a group, and never saving or fetching;
    // off, the least recently used (smallest stamp), as before - the save/fetch exclusion is part of the split.
    Record* idle_device_pick(const Record* self) const;
    bool park_for_room(const Record* self);
    bool windowed(size_t i) const;
    bool windowed_at(size_t i, int64_t window) const;
    uint64_t window_bytes_all() const;
    uint64_t window_bytes_at(int dev, int64_t window) const;   // window_bytes if the cap moved to `window` (idle
                                                               // records' regions with it; busy records keep theirs)
    bool move_record_window(Record& r, int64_t window, std::string& err);   // one record's windowed regions toward a
                                             // cap; a busy record keeps its window (a step under way stays valid)
    bool host_room(size_t bytes);   // false: the machine has no RAM for them, whatever else gave way
    bool host_reserve(Record& r, size_t i, int64_t cells, std::string& err);
    bool slide(Record& r, int64_t need, std::string& err);
    int each_fixed(Record& r, const std::function<bool(size_t, const model::PartRegion&)>& copy) const;
    void recount(Record& r);
    void free_views(Record& r);
    std::vector<std::vector<uint8_t>> bytes_of(const Record& r, std::string& err) const;
    // part i's cells [from, used) (or its fixed bytes) into `out`, run-major
    bool part_to_host(const Record& r, size_t i, int64_t from, std::vector<uint8_t>& out, std::string& err) const;
    // the file's pieces, run by run where they lie (F8: a 1M conversation's host tier is tens of GB, never copied)
    std::vector<Piece> pieces_of(const Record& r) const;
    struct Run {   // a part's bytes that lie one after another in a file: a run of cells, or all of it
        std::vector<Piece> at;
        uint64_t bytes = 0;
    };
    std::vector<Run> runs_of(const Record& r, size_t i) const;
    int64_t file_runs(size_t i) const;
    // the point that stands for the checkpoint in a growing file, close before it (QFN's files hold the deepest one alone); or null
    const Point* file_ckpt(const Record& r) const;
    bool plan_log(const Record& r, Save& s, std::string& err) const;
    bool read_commit(const LogFile& f, const LogCommit& c, const std::string& path, Record& r, bool index_only,
                     std::vector<std::vector<uint8_t>>* bytes, std::string& err) const;
    bool read_log(const std::string& path, Record& r, bool index_only, std::vector<std::vector<uint8_t>>* bytes, std::string& err) const;
    bool dir_room(uint64_t need, uint64_t replaces, std::string& err);   // `replaces`: the file this save takes the place of   // QFN's make_room_locked
    void leave(Record& r);      // its memory goes: to its file, or for good
    void to_file(Record& r);
    void lose(Record& r);       // its memory goes and could not be saved: it stays as its file has it, without one it is dropped
    void saved(Record& r, bool again = true);      // r.save has ended: its result taken over - again: a file that is not at its base is written whole at once
    uint64_t host_held(const Record& r) const;   // its bytes in host RAM (parked, kept, its views' host tiers)
    void release_kept(Record& r);
    bool fill_views(Record& r, const std::vector<std::vector<uint8_t>>& bytes, std::string& err);
    size_t part_bytes(size_t i, int64_t used) const;
    bool pinned(size_t i) const;   // StatePart::pinned
    void* host_alloc(size_t bytes);
    uint64_t over_ = 0;   // host_room: what went into the reserve since there last was room
    void release_region(size_t i, model::PartRegion& reg);
    int64_t cells_for(int64_t need) const;   // the capacity a conversation of `need` positions gets
    const std::vector<std::vector<uint8_t>>* point(const Record& r, int64_t pos) const;   // (null: none there)
    void thin_points(Record& r, int64_t end);
    int64_t cap() const { return cap_cells_; }   // what a region is grown to at most: the context, and the units past it
    // index_only: what load_dir / adopt ask - the header, every length and the trailer's form, no part read; else all of
    // it, and its hash over the bytes as they are read.
    bool read_file(const std::string& path, Record& r, bool index_only, std::vector<std::vector<uint8_t>>* bytes,
                   std::string& err) const;
    void forget(Record& r);

    model::ModelSpec spec_;
    mutable mem::QuietMemory mem_;
    StoreConfig cfg_;
    std::vector<Record*> recs_;
    uint64_t next_id_ = 1, tick_ = 0;
    StoreStats stats_;
    std::string write_day_;          // over_write_budget's local day and its landed bytes
    uint64_t day_written_ = 0;
    void roll_write_day();
    bool short_ = false;
    struct Place { std::vector<void*> base; };   // a part each (a card's fixed ones: the first holds them all)
    std::vector<Place> places_;
    std::vector<char> moves_;                    // [part] opened once and refused: its regions move
    bool placed_ = false;                        // some part grows in place: a chat grows in steps, not by doubling
    int64_t cap_cells_ = 0, pad_ = 0;   // (pad_: the cells kept past the last position, StatePart::unit)
    std::vector<Sent> sent_;
    std::unique_ptr<SessionIo> io_;   // (with a dir; last: its threads end first)
};

// The identity a session file carries: the family, the pack's name and content sample (each file's size, first
// and last MiB - QFN's session fingerprint), every part's name and shape.
std::string spec_identity(const model::ModelSpec& spec, const std::string& pack);
// ... as the 16 hex digits the server compares files and engines by (serve/host_copies.py).
std::string identity_key(const std::string& identity);

}  // namespace saguaro::conv
