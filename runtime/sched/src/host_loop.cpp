// runtime/sched/src/host_loop.cpp - the model host's step loop (host_loop.hpp has the design).
#include "saguaro/sched/host_loop.hpp"
#include "saguaro/sched/watchdog.hpp"
#include "saguaro/conv/root.hpp"
#include "saguaro/conv/slot_grid.hpp"
#include "saguaro/sched/displace.hpp"

#include "saguaro/platform/fatal_trace.hpp"
#include "saguaro/platform/host_ram.hpp"   // (gl-pictures-141 step 5) the host's available RAM: the park's room

#include <algorithm>
#include <limits>
#include <thread>
#include <tuple>
#include <cstdio>
#include <filesystem>

#if defined(_WIN32)
#include <process.h>   // _getpid: the answer files' unique names (the CRT's own)
#else
#include <unistd.h>    // getpid
#endif

namespace saguaro::sched {

namespace {
double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// The engine's done line for one request - QFN's per-answer completion line's counterpart here
// (engines/qfn/src/program/generate.cpp's bdone_say: one line where the slot's BDONE goes out, the BDONE
// frame itself unchanged - the server reads it positionally).  The acceptance per position is llama.cpp's
// n_acc_tokens_per_pos instrumentation (common/speculative.cpp:195, the report at :3798-3804): position
// i's rate is the rounds that accepted at least i + 1 drafts over the rounds a draft was offered, and the
// mean accepted length is 1 + accepted / rounds.  No drafts were offered: no drafting figures.
std::string done_line(int slot, const char* why, int64_t produced, int64_t accepted, int64_t offered,
                      const std::vector<int64_t>& acc_pos, int64_t rounds) {
    char buf[1024];
    if (offered <= 0) {
        std::snprintf(buf, sizeof buf, "[host] slot %d done (%s): %lld tokens", slot, why, (long long) produced);
        return buf;
    }
    std::string rates;
    for (size_t i = 0; i < acc_pos.size(); ++i) {
        if (i) rates += ", ";
        char one[32];
        std::snprintf(one, sizeof one, "%.3f", (double) acc_pos[i] / (double) rounds);
        rates += one;
    }
    std::snprintf(buf, sizeof buf,
                  "[host] slot %d done (%s): %lld tokens, drafts accepted %lld of %lld, acc/pos (%s), "
                  "mean acc len %.3f",
                  slot, why, (long long) produced, (long long) accepted, (long long) offered, rates.c_str(),
                  1.0 + (double) accepted / (double) rounds);
    return buf;
}
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- the picture cache's file helpers (mmproj-reserve-142 step 2) ----------------------------------------------
// One IMG1 picture: its header and its pixels (the host reads them to hash the picture; the tower reads
// the blob itself).
struct Img1Picture {
    Img1Header head;
    std::vector<uint8_t> rgb;
};

// A blob's pictures, headers and pixels.  False with `err`: not IMG1 (img1_headers' words) or the pixels short.
bool read_img1_pictures(const std::string& path, std::vector<Img1Picture>& out, std::string& err) {
    std::vector<Img1Header> heads;
    if (!img1_headers(path, heads, err)) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "the picture file cannot be opened: " + path;
        return false;
    }
    struct Close {
        FILE* f;
        ~Close() { std::fclose(f); }
    } close{f};
    long off = 8;   // magic + count
    out.clear();
    for (const Img1Header& h : heads) {
        off += 16;
        Img1Picture p;
        p.head = h;
        p.rgb.resize((size_t) h.width * (size_t) h.height * 3);
        if (!p.rgb.empty() && (std::fseek(f, off, SEEK_SET) != 0 || std::fread(p.rgb.data(), 1, p.rgb.size(), f) != p.rgb.size())) {
            err = "not an IMG1 picture file (pixels)";
            return false;
        }
        off += (long) p.rgb.size();
        out.push_back(std::move(p));
    }
    return true;
}

// The FNV-1a fold (runtime/conv/src/store.cpp's fnv, runtime/artifact's fnv1a64): the picture's content
// hash.  Two folds (one forward, one over the bytes reversed, different seeds) make a 128-bit key - the
// C++ tree has no sha256, QFN's Vision (serve/qfn_engine.py:4168) uses sha256(data)[:32] the same way:
// a picture is identified by its pixels, and the encoder file (cfg_.vision_file) is folded in first, so
// another mmproj never reuses this one's rows.
std::string pic_key(const std::string& encoder, const Img1Picture& p) {
    uint64_t a = 1469598103934665603ull, b = 0xcbf29ce484222325ull ^ 0x9e3779b97f4a7c15ull;
    auto fold = [](uint64_t h, const void* data, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t) ((const uint8_t*) data)[i]) * 1099511628211ull;
        return h;
    };
    a = fold(a, encoder.data(), encoder.size());
    b = fold(b, encoder.data(), encoder.size());
    const int32_t wh[2] = {p.head.width, p.head.height};
    a = fold(a, wh, sizeof wh);
    b = fold(b, wh, sizeof wh);
    a = fold(a, p.rgb.data(), p.rgb.size());
    for (size_t i = p.rgb.size(); i-- > 0;) b = (b ^ p.rgb[i]) * 1099511628211ull;
    char buf[33];
    std::snprintf(buf, sizeof buf, "%016llx%016llx", (unsigned long long) a, (unsigned long long) b);
    return buf;
}

// A written file's end: false when a write or the close (its last bytes) failed - a full disk - and then no part stays.
bool written(FILE* f, bool ok, const std::string& path) {
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;
    if (!ok) std::filesystem::remove(path, ec);
    return ok;
}

// An IMG1 blob from its pictures (the misses' filtered blob: their `start`s kept as written).
bool write_img1_file(const std::string& path, const std::vector<Img1Picture>& pics, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "the picture file cannot be written: " + path;
        return false;
    }
    const int32_t magic = 0x31474d49, count = (int32_t) pics.size();   // "IMG1"
    bool ok = std::fwrite(&magic, 4, 1, f) == 1 && std::fwrite(&count, 4, 1, f) == 1;
    for (const Img1Picture& p : pics) {
        const int64_t start = p.head.start;
        const int32_t wh[2] = {p.head.width, p.head.height};
        ok = ok && std::fwrite(&start, 8, 1, f) == 1 && std::fwrite(wh, 4, 2, f) == 2 &&
             (p.rgb.empty() || std::fwrite(p.rgb.data(), 1, p.rgb.size(), f) == p.rgb.size());
    }
    return written(f, ok, path) ? true : (err = "the picture file could not be written: " + path, false);
}

// A SVE1 answer from its records (the merged answer pic_build reads).
bool write_sve1_file(const std::string& path, const std::vector<Sve1Record>& recs, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "the tower's embeddings file cannot be opened: " + path;
        return false;
    }
    bool ok = true;
    for (const Sve1Record& r : recs) {
        const int32_t head[5] = {kSve1Magic, r.n_tokens, r.nx, r.ny, r.n_embd};
        ok = ok && std::fwrite(head, 4, 5, f) == 5 &&
             (r.rows.empty() || std::fwrite(r.rows.data(), 4, r.rows.size(), f) == r.rows.size());
    }
    return written(f, ok, path) ? true : (err = "the tower's embeddings file's write failed", false);
}
}  // namespace

HostLoop::HostLoop(model::Model& m, const model::ModelSpec& spec, conv::Store& store, mem::PartMemory& memory,
                   HostConfig cfg, Events& ev)
    : m_(m), spec_(spec), store_(store), mem_(memory), cfg_(cfg), ev_(ev) {
    m_.set_stop_flag(&stop_);
    vocab_ = (int) spec_.info.vocab;
    cfg_.rows = std::max(1, cfg_.rows);
    cfg_.chunk = std::max(1, cfg_.chunk);
    if (cfg_.keep_lanes) cfg_.group_min = 1;
    drafter_ = cfg_.max_draft > 0 ? m_.drafter() : nullptr;
    if (drafter_) cfg_.max_draft = std::min(cfg_.max_draft, drafter_->max_drafts());
    else cfg_.max_draft = 0;
    // the picture step (host-pictures-141 step 1): the family's tower, when it has one.  A picture
    // request to a family without one is refused at admission (admit()); the loan the planner counts is
    // the spec's (ModelSpec::vision), booked by the host's plan (host_main.cpp's demand_of).
    tower_ = m_.tower();
    if (tower_ && cfg_.vision_dev >= 0) tower_->set_device(cfg_.vision_dev);
    max_width_ = 1 + cfg_.max_draft;
    store_.before_move = [this](uint64_t conv) { m_.settle(conv); };
    store_.memory().under_way = [this] { return !under_way_.empty() || !reading_.empty(); };
    store_.memory().land = [this] { return m_.land(); };
    widths_ = DraftWidth(cfg_.rows, max_width_);
    rows_.resize((size_t) cfg_.rows);
    for (Row& r : rows_) {   // the per-position draft counters (nc-gl-draft-measure), one slot per draft width
        r.pos_ok.assign((size_t) cfg_.max_draft, 0);
        r.pos_tested.assign((size_t) cfg_.max_draft, 0);
    }
    const int lanes = std::clamp(cfg_.lanes > 0 ? std::min(cfg_.lanes, m_.lanes()) : m_.lanes(), 1, cfg_.rows);
    const std::vector<model::StepShape> usual = step_shapes(cfg_, lanes, max_width_);
    const int lane_rows = usual.back().rows;
    if (const model::Status st = m_.reserve(usual.back()); !st.ok) {
        std::fprintf(stderr, "[host] the model has no room for its steps: %s\n", st.message.c_str());
        return;   // (not ready)
    }
    m_.warm(usual);
    // the logits window: rows x (1 + max draft) x vocab, on the head's device (ARCH 3.1's planned owner "logits")
    const size_t lane_floats = (size_t) lane_rows * (size_t) max_width_ * (size_t) std::max(1, vocab_);
    window_floats_ = (size_t) lanes * lane_floats + (size_t) std::max(1, m_.reads_together()) * (size_t) std::max(1, vocab_);
    reading_.reserve((size_t) std::max(1, m_.reads_together()));
    parts_.reserve(reading_.capacity());   // (the model holds their addresses, and rows join a call)
    window_ = static_cast<float*>(mem_.alloc(cfg_.head_dev, window_floats_ * sizeof(float)));
    if (!window_) return;
    groups_.resize((size_t) lanes);
    for (int l = 0; l < lanes; ++l) groups_[(size_t) l].window = window_ + (size_t) l * lane_floats;
    read_cell_ = window_ + (size_t) lanes * lane_floats;
    if (cfg_.picker) cfg_.picker->reserve(window_, lane_rows, max_width_, vocab_);
    if (store_.io())
        store_.io()->on_change([this] {
            {
                std::lock_guard lk(mu_);
                io_ = true;
            }
            cv_.notify_one();
        });
}

std::vector<model::StepShape> HostLoop::step_shapes(const HostConfig& cfg, int lanes, int width) {
    int lane_rows = 1;
    for (size_t chats = 1; chats <= (size_t) std::max(1, cfg.rows); ++chats) {
        const size_t groups = group_count(chats, cfg.group_min, (size_t) lanes);
        lane_rows = std::max(lane_rows, (int) ((chats + groups - 1) / groups));
    }
    std::vector<model::StepShape> out;
    for (const auto& [rows, w] : DraftWidth::shapes(lane_rows, width)) out.push_back(model::StepShape{rows, w});
    return out;
}

HostLoop::~HostLoop() {
    if (!reading_.empty()) m_.read_finish();
    store_.before_move = {};
    store_.memory().under_way = {}, store_.memory().land = {};
    if (store_.io()) store_.io()->on_change({});
    {
        std::lock_guard lk(enc_mu_);
        enc_quit_ = true;
    }
    if (pic_running_) pic_running_->abandoned.store(true);   // (an encode under way ends now)
    enc_cv_.notify_all();
    if (enc_th_.joinable()) enc_th_.join();
    pic_cache_.clear();   // (mmproj-reserve-142: the picture cache is host RAM for this loop only - freed on unload)
    if (window_) mem_.release(window_, cfg_.head_dev);
}

// ---- the io-in side

void HostLoop::submit(Submit s) {
    {
        std::lock_guard lk(mu_);
        s.seq = ++seq_;
        if (!read_slots_.empty() && !open_call_) yield_.store(true);   // (a next turn has little left to read, whatever its length: read_rows)
        in_submit_.push_back(std::move(s));
        news_.store(true, std::memory_order_release);
    }
    cv_.notify_one();
}

void HostLoop::cancel(int slot) {
    {
        std::lock_guard lk(mu_);
        in_cancel_.emplace_back(slot, ++seq_);
        if (std::find(read_slots_.begin(), read_slots_.end(), slot) != read_slots_.end())   // (its read under way ends at the family's next piece)
            (read_slots_.size() == 1 ? stop_ : yield_).store(true);
    }
    cv_.notify_one();
}

void HostLoop::send_out(int64_t id, std::vector<int32_t> tokens) {
    {
        std::lock_guard lk(mu_);
        in_moves_.push_back(Move{id, std::move(tokens), {}});
        if (lone_call_) yield_.store(true);
    }
    cv_.notify_one();
}

void HostLoop::take_in(std::string file) {
    {
        std::lock_guard lk(mu_);
        in_moves_.push_back(Move{0, {}, std::move(file)});
    }
    cv_.notify_one();
}

void HostLoop::quit() {
    {
        std::lock_guard lk(mu_);
        stop_.store(true);   // (a read piece under way sees it at its end; drain() cancels every row at the next step)
        quit_ = true;
    }
    cv_.notify_one();
}

bool HostLoop::idle() const {
    std::lock_guard lk(mu_);
    if (!in_submit_.empty() || taking_ || !in_cancel_.empty() || !queue_.empty()) return false;
    for (const Row& r : rows_)
        if (r.used) return false;
    return true;
}

// On the watchdog's thread, the loop's own stands somewhere: only atomics are read here.
void HostLoop::stalled() {
    std::fprintf(stderr, "saguaro host: no progress for %lld s during a request (in %s) - stopping the engine so the server "
                         "starts it again (issue #29)\n", (long long) (cfg_.watchdog_ms / 1000), at_.load());
    std::fflush(stderr);
#if defined(__linux__)
    maya::platform::print_stack_of(thread_, "saguaro: the host thread's stack:\n");   // (before the waits are let go: then it moves on)
#endif
    m_.stalled();
    std::fflush(stderr);
    std::abort();
}

void HostLoop::run() {
    // (gl-pictures-141 step 5) the one line at load (ref/RULES.md): the picture step's place order is on.
    // Inert unless the loan does not fit beside the model (today's failing case): the free VRAM covering
    // the loan is the GPU with nothing parked, exactly as before this step.
    if (tower_) {
        std::fprintf(stderr, "[host] the picture step runs by R1's order (gl-pictures-141 step 5): the loan "
                     "%llu MiB at each encode's moment - the free VRAM now, else the K/V park, else the CPU\n",
                     (unsigned long long) (tower_->peak_bytes() >> 20));
    }
    std::unique_ptr<Watchdog> dog;
#if defined(__linux__)
    thread_ = pthread_self();
#endif
    if (cfg_.watchdog_ms > 0)
        dog = std::make_unique<Watchdog>(Watchdog::Config{
            cfg_.watchdog_ms, cfg_.watchdog_io_ms,
            [this] { return beats_.load() + (uint64_t) std::max<int64_t>(0, m_.progress()); }, [this] { return busy_.load(); },
            [this] { return allow_until_ms_.load(); }, [this] { cfg_.on_stall ? cfg_.on_stall() : stalled(); }});
    bool quiet_due = false;   // work ran since the family's last quiet point
    for (;;) {
        if (under_way_.empty() && reading_.empty()) beats_.fetch_add(1);   // (else only what finishes counts)
        busy_.store(true);
        const bool worked = step();
        busy_.store(!under_way_.empty() || !reading_.empty());
        quiet_due = quiet_due || worked;
        std::unique_lock lk(mu_);
        if (quit_) {
            bool any = !queue_.empty();
            for (const Row& r : rows_) any = any || r.used;
            if (!any && in_submit_.empty()) break;
        }
        if (!worked && in_submit_.empty() && in_cancel_.empty() && in_moves_.empty() && !quit_) {
            lk.unlock();
            if (quiet_due && !any_row()) {   // the loop went idle: the family's quiet point (Model::quiet - a cache settles)
                quiet_due = false;
                if (cfg_.on_quiet) cfg_.on_quiet();
                m_.quiet();
            }
            double due = save_due();
            for (const double h : {hold_due(), idle_due()})
                if (h >= 0) due = due < 0 ? h : std::min(due, h);
            if (tower_busy_ || tower_lent_ >= 0 || (tower_ && tower_->resident())) due = due < 0 ? 1 : std::min(due, 1.0);
            lk.lock();
            auto ready = [&] { return !in_submit_.empty() || !in_cancel_.empty() || !in_moves_.empty() || quit_ || io_ || pics_ready(); };
            if (due >= 0) cv_.wait_for(lk, std::chrono::duration<double>(due), ready);
            else cv_.wait(lk, ready);
        }
    }
}

// ---- the loop's turn (ARCH 2.2)

bool HostLoop::step() {
    if (!window_) return false;   // (not ready: the load failed - host_main says so and ends)
    const auto t0 = Clock::now();
    if (under_way_.empty() && reading_.empty()) store_.memory().let_go();
    else store_.memory().bound(cfg_.keep_freed);
    drain();
    // the session folder beside the model: finished files taken over, card bytes to the writer (little while rows run)
    bool worked = store_.service(any_row() ? (size_t) 16 << 20 : (size_t) 128 << 20);
    for (const conv::Sent& s : store_.take_sent()) ev_.sent(s);
    if (any_row()) {
        if (!cfg_.save_quiet) save_due();
    } else if (rest_idle()) {
        worked = true;
    }
    if (tower_room()) worked = true;
    admit();
    for (Row& r : rows_)
        if (r.used && r.phase == Phase::opening && !r.cancel && !r.hold.sits_out(now_ms())) worked |= open(r);
    worked |= pic_turn();
    double model_ms = 0;
    read_rows(model_ms, worked);
    {
        const auto a = Clock::now();
        worked |= decode_turn();
        // the finished chats go on beside the next turn's reads; where begin() is the whole step the reads come first
        if (m_.lanes() > 1) start_groups();
        const double ms = ms_between(a, Clock::now());
        model_ms += ms;
        decode_due_ms_ -= ms;
    }
    for (Row& r : rows_)
        if (r.used && r.cancel && r.lane < 0 && !reads(&r)) finish(r, "cancel"), worked = true;
    if (ended_ && cfg_.on_ended && decoding() && ms_between(t_ended_, t0) >= cfg_.ended_every_s * 1000 &&
        std::none_of(rows_.begin(), rows_.end(), [](const Row& r) { return r.used && (r.phase == Phase::opening || r.phase == Phase::reading); })) {
        ended_ = false, t_ended_ = t0;
        cfg_.on_ended();
    }
    stats_.host_us += std::max(0.0, ms_between(t0, Clock::now()) - model_ms) * 1000.0;
    if (!reading_.empty() && !worked) {   // (nothing decodes any more: the read alone, and news still come in)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        worked = true;
    }
    return worked;
}

bool HostLoop::decoding() const {
    return std::any_of(rows_.begin(), rows_.end(), [](const Row& r) { return r.used && r.phase == Phase::decoding && !r.cancel && !r.hold.waiting; });
}

// Alone, every reading row a whole chunk a turn.  Beside decoding rows QFN's two rules: a read on threads of its own while
// the steps go on (its admissions beside the slot groups), or - a model that cannot - batch_read.hpp's beside_chunk, one
// row's, then decode steps for a share of its time (generate.cpp's SAGUARO_BATCH_DECODE_SHARE).
void HostLoop::read_rows(double& model_ms, bool& worked) {
    if (!reading_.empty()) {
        const bool landed = m_.read_landed();
        if (part_over()) parts_ended(), worked = true;
        if (!landed) return join_reads(worked);
        const auto a = Clock::now();
        reads_ended(m_.read_finish());
        model_ms += ms_between(a, Clock::now());
        worked = true;
    }
    read_order_.clear();
    starved_part_ = 0;
    for (Row& r : rows_)
        if (r.used && r.phase == Phase::reading && !r.cancel) read_order_.push_back(&r);
    if (decoding() || m_.reads_yield()) {
        const auto now = Clock::now();
        // (one under way that ends within a piece ends first: its answer would wait for all the starved)
        const auto key = [&](const Row* r) {
            const int64_t fed = (int64_t) r->rec->fed.size(), left = (int64_t) r->req.prompt.size() - fed;
            const bool s = starved(*r, now), ends = m_.reads_together() > 1 && fed > r->reused && left <= cfg_.read_turn / 4;
            return std::tuple(ends ? 0 : s ? 1 : 2, s && !ends ? (int64_t) 0 : left, r->t_read);
        };
        std::sort(read_order_.begin(), read_order_.end(), [&](const Row* a, const Row* b) { return key(a) < key(b); });
        // a starved read goes first with one piece, not a whole call (QFN's br_feed): two groups whose calls outlast the
        // limit would take turns, and neither end before both do
        const auto s = std::count_if(read_order_.begin(), read_order_.end(), [&](const Row* r) { return starved(*r, now); });
        if (m_.reads_together() > 1 && s > 0 && (size_t) s < read_order_.size()) starved_part_ = cfg_.read_turn;
    }
    if (read_order_.size() > 1 && !decoding() && m_.reads_yield() && starved_part_ == 0) {   // one alone first (lone_seq_): it answers while the others are read
        const auto left = [](const Row* r) { return r->req.prompt.size() - r->rec->fed.size(); };
        auto lone = std::find_if(read_order_.begin(), read_order_.end(), [&](const Row* r) { return r->req.seq == lone_seq_; });
        if (lone == read_order_.end() || std::any_of(read_order_.begin(), read_order_.end(), [&](const Row* r) {
                return r != *lone && goes_before(left(r), (*lone)->req.prompt.size());
            }))
            lone = read_order_.begin();
        const auto t = Clock::now();
        if (((*lone)->req.seq == lone_seq_ || (int64_t) left(*lone) > cfg_.read_alone_over) && !(*lone)->hold.sits_out(now_ms()) && read_one(**lone)) {
            model_ms += ms_between(t, Clock::now()), decode_due_ms_ = 0, worked = true;
            return;
        }   // (it waits, for another row's opening, its picture or memory: the others go on)
    }
    if (const uint64_t seq = std::exchange(pic_next_, 0); seq != 0)   // the pictures' chat a call of others ended for
        for (Row* const r : read_order_)
            if (r->req.seq == seq && !r->hold.sits_out(now_ms()) && read_one(*r)) {
                worked = true;
                for (const int l : under_way_) groups_[(size_t) l].beside_read = true;
                return;
            }
    if (reads_beside() && m_.reads_together() > 1 && read_order_.size() > (m_.reads_join() && decoding() ? 0 : 1) && read_group(worked)) {
        for (const int l : under_way_) groups_[(size_t) l].beside_read = true;
        return;
    }
    for (Row* const row : read_order_) {
        Row& r = *row;
        if (!r.used || r.phase != Phase::reading || r.cancel || r.hold.sits_out(now_ms())) continue;
        const bool beside = decoding();
        if (beside && decode_due_ms_ > 0) return;
        const auto a = Clock::now();
        if (!read_one(r)) continue;   // (it waits: for another row's shared opening, or for memory)
        worked = true;
        for (const int l : under_way_) groups_[(size_t) l].beside_read = true;
        const double ms = ms_between(a, Clock::now());
        model_ms += ms;
        decode_due_ms_ = beside && reading_.empty() ? cfg_.decode_share * ms : 0;
        // (the order anew after every part: else a short prompt's last tokens wait for a long read's whole call)
        if (beside || (m_.reads_yield() && read_order_.size() > 1)) return;
    }
}

int64_t HostLoop::read_chunk() const {
    const int64_t kFloor = cfg_.beside_least;
    constexpr int64_t kPass = 256;   // (a wide read's pass: a part of one costs as much)
    if (!decoding()) return cfg_.chunk;
    if (reads_beside()) {
        const auto n = std::count_if(rows_.begin(), rows_.end(), [](const Row& r) { return r.used && r.phase == Phase::reading && !r.cancel; });
        return n > 1 && m_.reads_together() < 2 ? std::min<int64_t>(cfg_.chunk, cfg_.read_turn) : cfg_.chunk;
    }
    const int64_t by_time = read_rate_ > 0 ? (int64_t) (read_rate_ * cfg_.beside_ms) / kPass * kPass : kFloor;
    return std::min<int64_t>(cfg_.chunk, std::max(kFloor, by_time));
}

bool HostLoop::lone_read(const Row& r) const {
    return cfg_.lone_chunk > 0 && m_.reads_yield() && !decoding() && starved_part_ == 0 && reading_.empty() &&
           std::none_of(rows_.begin(), rows_.end(), [&](const Row& o) { return o.used && &o != &r; });
}

void HostLoop::drain() {
    std::vector<Submit> subs;
    std::vector<std::pair<int, uint64_t>> cancels;
    std::vector<Move> moves;
    bool quitting;
    {
        std::lock_guard lk(mu_);
        taking_ = !in_submit_.empty();
        subs.swap(in_submit_);
        cancels.swap(in_cancel_);
        moves.swap(in_moves_);
        quitting = quit_;
        io_ = false;
        news_.store(false, std::memory_order_release);
    }
    for (const Move& m : moves) {   // (before the requests: a conversation handed over is found by the one that follows it)
        std::string err;
        if (m.file.empty()) store_.send_out(m.tokens, m.id);
        else if (!store_.adopt(m.file, err)) std::fprintf(stderr, "[host] take in: %s\n", err.c_str());
    }
    while (!subs.empty()) {
        for (Submit& s : subs) {
            // the placement answer at intake (LIFE-I6): the continuation match as it stands now
            const conv::Match mt = store_.match(s.prompt, s.hint, s.img_keys);
            ev_.placed(s.slot, mt.mode, mt.rec ? conv::tier_name(mt.rec->tier) : "none", s.hint);
            queue_.push_back(Pending{std::move(s), Clock::now()});
        }
        subs.clear();
        if (cfg_.gather_ms <= 0 || quitting) break;
        std::unique_lock lk(mu_);   // (chats that start together are read together)
        if (cv_.wait_for(lk, std::chrono::duration<double, std::milli>(cfg_.gather_ms), [&] { return !in_submit_.empty() || quit_; }) && in_moves_.empty()) {
            subs.swap(in_submit_);
            news_.store(false, std::memory_order_release);
        }
    }
    if (std::lock_guard lk(mu_); taking_) taking_ = false;
    // a bstop ends the slot's request that arrived BEFORE it: a late bstop for a finished request must not end the
    // next request the same handle carries (the wire reuses a handle once its bdone is out)
    for (auto [slot, seq] : cancels) {
        bool hit = false;
        for (Row& r : rows_)
            if (r.used && r.req.slot == slot && r.req.seq < seq) r.cancel = hit = true;
        for (auto it = queue_.begin(); it != queue_.end(); ++it)
            if (it->req.slot == slot && it->req.seq < seq) {
                ev_.done(slot, 0, "cancel", 0.0, 0, 0);
                ++stats_.cancelled;
                queue_.erase(it);
                hit = true;
                break;
            }
        (void) hit;   // a cancel of a slot already done is late, not wrong
    }
    if (quitting) {
        for (const Pending& p : queue_) ev_.done(p.req.slot, 0, "cancel", 0.0, 0, 0);
        queue_.clear();
        for (Row& r : rows_)
            if (r.used) r.cancel = true;
    }
}

int HostLoop::effective_rank(const Pending& p, Clock::time_point now) const {
    // ARCH 7: min(9, base + 3, base + floor(wait / age_step_s)); rank 0 never ages (D-018)
    if (p.req.rank <= 0) return 0;
    const double wait = std::chrono::duration<double>(now - p.t).count();
    const int lift = std::min(3, (int) (wait / std::max(1.0, cfg_.age_step_s)));
    return std::min(9, p.req.rank + lift);
}

void HostLoop::admit() {
    const auto now = Clock::now();
    for (;;) {
        Row* free_row = nullptr;
        for (Row& r : rows_)
            if (!r.used) {
                free_row = &r;
                break;
            }
        if (!free_row || queue_.empty()) break;
        // highest effective rank first, FIFO inside a rank (ARCH 7; SCHED-4/5)
        auto best = queue_.begin();
        for (auto it = queue_.begin(); it != queue_.end(); ++it)
            if (effective_rank(*it, now) > effective_rank(*best, now)) best = it;
        Pending p = std::move(*best);
        queue_.erase(best);
        Row& r = *free_row;
        r = Row{};
        r.pos_ok.assign((size_t) cfg_.max_draft, 0);   // the row is fresh: its per-position draft counters
        r.pos_tested.assign((size_t) cfg_.max_draft, 0);   // (nc-gl-draft-measure) start empty with it
        r.req = std::move(p.req);
        r.t_submit = p.t;
        r.t_admit = now;
        const int slot = r.req.slot;
        if ((int64_t) r.req.prompt.size() == 0) {
            ev_.failed(slot, "the request has no prompt tokens");
            ev_.done(slot, 0, "error", 0.0, 0, 0);
            continue;
        }
        bool bad = false;
        for (int32_t t : r.req.prompt) bad |= t < 0 || t >= vocab_;
        if (bad || (int64_t) r.req.prompt.size() + 1 > store_.config().max_cells) {
            ev_.failed(slot, bad ? "a prompt token is outside the model's vocabulary (" + std::to_string(vocab_) + ")"
                                 : "the prompt (" + std::to_string(r.req.prompt.size()) +
                                       " tokens) does not fit the context (" +
                                       std::to_string(store_.config().max_cells) + ")");
            ev_.done(slot, 0, "error", 0.0, 0, 0);
            continue;
        }
        // (host-pictures-141 step 1: a picture request's blob is read here - not IMG1, or a family
        //  without a tower: the request ends and the engine goes on, as every admission refusal does)
        std::vector<Img1Header> pic_heads;
        if (!r.req.pictures.empty()) {
            if (!tower_) {
                ev_.failed(slot, "the model host serves no pictures for family '" + spec_.info.family +
                                 "' (its pack carries no vision tower)");
                ev_.done(slot, 0, "error", 0.0, 0, 0);
                continue;
            }
            std::string perr;
            if (!img1_headers(r.req.pictures, pic_heads, perr)) {
                ev_.failed(slot, perr);
                ev_.done(slot, 0, "error", 0.0, 0, 0);
                continue;
            }
        }
        find_state(r);
        // (host-pictures-141 step 1: the picture's blob is read here - not IMG1, or a family without a tower:
        //  the request ended above.  The encode is asked for in open(), once the row's conversation exists)
        r.pic_heads = std::move(pic_heads);
        r.used = true;
        ++stats_.admitted;
        ev_.queued(slot, true);
    }
    for (Pending& p : queue_)   // the rest wait for a row (SCHED-3): told once (bq 0 + bwait)
        if (!p.told) ev_.queued(p.req.slot, false), p.told = true;
}

// The conversation the request goes on from: r.match, taken (or none).
void HostLoop::find_state(Row& r) {
    r.match = store_.match(r.req.prompt, r.req.hint, r.req.img_keys);
    if (const conv::Record* root = cfg_.root_min > 0 ? store_.find_root(r.req.prompt) : nullptr;
        root && (int64_t) root->fed.size() > r.match.reuse)
        r.match = conv::Match{};   // (a new chat over the root serves more)
    if (r.match.rec) {
        r.match.rec->busy = true;
        store_.claim(*r.match.rec);
    }
}

bool HostLoop::open(Row& r) {
    const int slot = r.req.slot;
    std::string err;
    conv::Match& mt = r.match;
    conv::Record* rec = mt.rec;
    if (rec && rec->tier == conv::Tier::file) {   // (the others go on while its file is read)
        const conv::IoState st = store_.fetch(*rec);
        if (st == conv::IoState::running) return false;
        std::fprintf(stderr, "[host] slot %d: the conversation could not come back (%s) - read anew\n", slot,
                     rec->fetch_err.c_str());
        rec->busy = false;
        store_.drop(*rec);   // (a file that does not read is gone for good, D-013)
        rec = nullptr;
        mt = conv::Match{};
    }
    // a file's picture keys are known only now: another picture is another chat, and this one stays for its own
    // (and tokens, when only an older save of it read)
    if (rec && (std::exchange(rec->older, false) || !std::equal(rec->img_keys.begin(), rec->img_keys.end(), r.req.img_keys.begin(),
                           r.req.img_keys.begin() + (std::ptrdiff_t) std::min(rec->img_keys.size(), r.req.img_keys.size())))) {
        rec->busy = false;
        find_state(r);
        return true;
    }
    if (rec && rec->tier != conv::Tier::device) {
        store_.settle();       // room first: an idle conversation past the resident count parks
        if (!store_.make_resident(*rec, err)) {
            if (store_.short_of_memory()) return hold(r, err), false;
            std::fprintf(stderr, "[host] slot %d: the conversation could not come back (%s) - read anew\n",
                         slot, err.c_str());
            rec->busy = false;   // (it stays parked)
            rec = nullptr;
            mt = conv::Match{};
        }
    }
    if (!rec) {
        rec = store_.take_over(r.req.hint);
        if (!rec) store_.settle(), rec = store_.create(r.req.hint, err);
        if (!rec) return hold(r, err), false;
        rec->busy = true;
        mt.rec = rec;
    }
    // a point of another chat's history that goes on past it (an agent's helper, a second chat over one opening): this
    // chat takes a copy, as QFN's slots do; no room for one: the history gives way
    if (mt.from_ckpt && r.req.hint && rec->hint && rec->hint != r.req.hint && store_.config().point_every > 0 &&
        (int64_t) rec->fed.size() > mt.reuse) {
        if (conv::Record* copy = store_.fork(*rec, mt.reuse, r.req.hint, err)) {
            rec->busy = false;
            rec = copy;
            rec->busy = true;
            mt.rec = rec;
            mt.from_ckpt = false;
        }
        err.clear();
    }
    if (mt.from_ckpt && !store_.restore_checkpoint(*rec, err, mt.reuse)) {
        std::fprintf(stderr, "[host] slot %d: %s - read anew\n", slot, err.c_str());
        mt.reuse = 0;
    }
    // a reuse that rolled back below the K/V window's slide: the window comes back over the next write
    if (mt.reuse > 0 && !store_.unslide(*rec, (int64_t) rec->fed.size(), err)) {
        std::fprintf(stderr, "[host] slot %d: %s - read anew\n", slot, err.c_str());
        mt.reuse = 0;
    }
    rec->busy = true;
    rec->hint = r.req.hint ? r.req.hint : rec->hint;
    store_.touch(*rec);
    // pos 0: the model starts over (model.hpp's SeqView contract); the read from 0 rewrites the cells the
    // checkpoint stood on (it goes), and a slid window comes back over cell 0 (G4: after a failed restore or
    // unslide the record kept its split, and the write at 0 fell below it)
    if (mt.reuse == 0) store_.restart(*rec);
    r.rec = rec;
    r.hold.clear();
    r.reused = (int64_t) rec->fed.size();
    // (host-pictures-141 step 1) the encode is asked for here and runs on its own thread, beside every other row's
    // reads and steps (pic_turn); the read runs once the tower's rows have landed.  Pictures inside the state the
    // record already holds need none.
    if (!r.req.pictures.empty() && first_picture(r, r.reused) >= 0) pic_start(r);
    r.phase = Phase::reading;
    r.t_read = Clock::now();
    if (r.reused == 0) {
        const int32_t tok = cfg_.root_token >= 0 ? cfg_.root_token : cfg_.turn_token;
        r.root_at = cfg_.root_doc && r.req.root_doc >= 0 ? conv::root_cut(r.req.prompt, tok, cfg_.root_min, r.req.root_doc) : -1;
        if (r.root_at < 0)   // (no named cut, or it fails root_cut: today's scan stands)
            r.root_at = conv::root_scan(r.req.prompt, tok, cfg_.root_min);
    }
    if (!r.pic_heads.empty() && r.root_at > r.pic_heads.front().start) r.root_at = -1;   // (a shared opening holds no picture)
    // the reply-start checkpoint: before the prompt's last turn start (QFN's held_prefix,
    // conv_identity.hpp:189-202 - the next turn re-renders the history up to there, but not the reply's
    // header or the reply), else one token before the end (a regenerate, the same prompt again, reuses all
    // but its last token); none when the state already serves past it or holds that checkpoint
    {
        const auto& pr = r.req.prompt;
        const int64_t total = (int64_t) pr.size();
        int64_t k = -1;
        if (cfg_.turn_token >= 0)
            for (int64_t i = total - 1; i >= 1; --i)
                if (pr[(size_t) i] == cfg_.turn_token) {
                    k = i;
                    break;
                }
        if (k < r.reused) k = total - 1;
        const bool held = (int64_t) rec->ckpt_tokens.size() == k &&
                          std::equal(rec->ckpt_tokens.begin(), rec->ckpt_tokens.end(), pr.begin());
        r.ckpt_at = k >= 1 && k >= r.reused && !held ? k : -1;
        r.msg_at = -1, r.point_at = -1;
        if (const int64_t every = store_.config().point_every; every > 0) {
            r.msg_at = conv::message_point(pr, r.reused, k, cfg_.turn_token);
            r.point_at = r.reused + every;
        }
    }
    if (!r.req.bias.empty() && r.req.bias_row.empty()) {
        r.req.bias_row.assign((size_t) vocab_, 0.0f);
        for (const auto& [id, b] : r.req.bias)
            if (id >= 0 && id < vocab_) r.req.bias_row[(size_t) id] = b <= -100.0f ? -std::numeric_limits<float>::infinity() : b;
        r.req.params.logit_bias = r.req.bias_row.data();   // (the row keeps its request until it ends)
    }
    if (r.req.params.seed == 0 && !sample::greedy_request(r.req.params))
        r.req.params.seed = 0x9E3779B97F4A7C15ull ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    return true;
}

// ---- memory is short (grow_wait.hpp)

bool HostLoop::any_row() const {
    return std::any_of(rows_.begin(), rows_.end(), [](const Row& r) { return r.used; });
}

double HostLoop::hold_due() const {
    double due = -1;
    const int64_t now = now_ms();
    for (const Row& r : rows_) {
        if (!r.used || !r.hold.waiting) continue;
        const double left = (double) std::max<int64_t>(0, r.hold.next - now) / 1000.0;
        due = due < 0 ? left : std::min(due, left);
    }
    return due;
}

void HostLoop::hold(Row& r, const std::string& what) {
    using Say = grow_wait::Hold::Say;
    const Say say = r.hold.hold(now_ms(), cfg_.retry_ms);
    if (say == Say::first) {
        ++stats_.held;
        ev_.waiting(r.req.slot, "memory");
    }
    if (say != Say::nothing)
        std::fprintf(stderr, "[host] slot %d %s at %lld tokens: %s; it goes on when there is room\n", r.req.slot,
                     say == Say::first ? "waits" : "still waits", (long long) (r.rec ? r.rec->fed.size() : 0), what.c_str());
    bool runs = false;
    std::vector<grow_wait::Held> held;
    for (size_t i = 0; i < rows_.size(); ++i) {
        const Row& o = rows_[i];
        if (!o.used || o.cancel) continue;
        if (o.hold.waiting) held.push_back({(int) i, o.t_admit.time_since_epoch().count()});
        else if (!pic_waiting(o) && !o.hold.trying()) runs = true;   // waiting for its encode: not running for the give-way
    }
    if (runs) return stuck_.reset();
    pause_newest();
    if (cfg_.wait_on_shortfall) return;   // (no stuck-clock end behind the switch: the row holds and retries)
    uint64_t avail = 0;
    std::vector<int> devs(store_.config().part_dev);
    std::sort(devs.begin(), devs.end());
    devs.erase(std::unique(devs.begin(), devs.end()), devs.end());
    for (int d : devs) {
        size_t f = 0, t = 0;
        mem_.mem_info(d, &f, &t);
        avail += f;
    }
    if (!stuck_.stuck(store_.io_pending(), false, avail, now_ms(), cfg_.stuck_ms)) return;
    stuck_.reset();
    // (an end helps the others only where it gives card memory back)
    auto on_card = [&](const grow_wait::Held& h) {
        const Row& o = rows_[(size_t) h.row];
        return o.rec && o.phase != Phase::opening && o.rec->tier == conv::Tier::device;
    };
    if (std::any_of(held.begin(), held.end(), on_card)) std::erase_if(held, [&](const auto& h) { return !on_card(h); });
    Row& v = rows_[(size_t) grow_wait::stuck_victim(held)];
    ++stats_.memory_ends;
    std::fprintf(stderr, "[host] slot %d ends at %lld tokens: no memory for %lld s, nothing left to give and no other "
                 "answer running; its conversation is kept\n", v.req.slot, (long long) (v.rec ? v.rec->fed.size() : 0),
                 (long long) (cfg_.stuck_ms / 1000));
    if (v.phase == Phase::decoding) finish(v, "memory");   // (its text is out: a normal end)
    else fail(v, what, false);
}

// SCHED-9a (displace.hpp): the most recently admitted of the blocked answers pauses, its state in host RAM, and goes on
// where it stood once the others have finished.  A lone one never pauses: that would free nothing for anyone.
void HostLoop::pause_newest() {
    std::vector<ConvState> c;
    for (size_t i = 0; i < rows_.size(); ++i) {
        const Row& r = rows_[i];
        if (!r.used || r.cancel || !r.hold.waiting || !r.rec || r.phase == Phase::opening || r.rec->tier != conv::Tier::device) continue;
        ConvState x;
        x.id = (int) i;
        x.admitted_at = std::chrono::duration<double>(r.t_admit.time_since_epoch()).count();
        x.growing = x.blocked = true;
        c.push_back(x);
    }
    DisplaceInput in;
    in.convs = c;
    in.table_exhausted = true;
    const auto e = deadlock_break(in);
    if (!e) return;
    Row &p = rows_[(size_t) e->paused], &w = rows_[(size_t) e->waiting];
    const uint64_t bytes = store_.device_bytes(*p.rec);
    std::string err;
    if (!store_.can_park(*p.rec) || !store_.park(*p.rec, err)) return;   // (no RAM for it: the clock decides)
    ++stats_.paused;
    std::fprintf(stderr, "[host] slot %d pauses at %lld tokens (%.2f GB to host RAM) so that slot %d can go on\n", p.req.slot,
                 (long long) p.rec->fed.size(), (double) bytes / 1e9, w.req.slot);
    for (Row& r : rows_)
        if (r.used && r.hold.waiting && &r != &p) r.hold.next = 0;
}

bool HostLoop::resume(Row& r) {
    if (r.rec->tier == conv::Tier::device) return true;
    // (paused for an older one: not while that is still short, or the next step would pause it again)
    for (const Row& o : rows_)
        if (o.used && !o.cancel && o.hold.waiting && (o.t_admit < r.t_admit || (o.t_admit == r.t_admit && &o < &r)))
            return hold(r, "paused for an older answer"), false;
    std::string err;
    if (store_.make_resident(*r.rec, err)) return true;
    if (store_.short_of_memory()) hold(r, err);
    else fail(r, err, false);
    return false;
}

bool HostLoop::open_with_root(Row& r) {
    const std::span<const int32_t> pr(r.req.prompt);
    std::string err;
    conv::Record* root = r.root_tried ? nullptr : store_.find_root(pr);
    if (root) {
        if (const conv::IoState st = store_.fetch(*root); st == conv::IoState::running) return true;
        else if (st == conv::IoState::failed) {
            std::fprintf(stderr, "[host] a shared opening's file does not read (%s) - dropped\n", root->fetch_err.c_str());
            store_.drop(*root);
            return open_with_root(r);
        }
        const auto t0 = Clock::now();
        if (store_.mount_root(*r.rec, *root, err)) {
            r.reused = (int64_t) r.rec->fed.size();
            if (r.root_at <= r.reused) r.root_at = -1;
            std::fprintf(stderr, "[host] slot %d: a new chat takes %lld tokens of a shared opening (%.1f ms)\n", r.req.slot,
                         (long long) r.reused, ms_between(t0, Clock::now()));
            return false;
        }
        // (a copy that cannot be used - too little memory for it, or a failed copy - is not waited on:
        //  the read goes on as if there were no root, and is not tried again; its own growth waits on
        //  memory in read_one() if that is short too)
        r.root_tried = true;
        r.root_at = -1;
        std::fprintf(stderr, "[host] slot %d: the shared opening could not be used (%s) - read anew\n", r.req.slot, err.c_str());
    }
    if (r.root_at < 0) return false;
    // chats that start together (an agent's helpers) read their opening once: the row furthest in, else the first
    for (const Row& o : rows_) {
        if (&o == &r || !o.used || o.cancel || o.hold.waiting || o.phase != Phase::reading || o.root_at != r.root_at) continue;
        if (o.rec->fed.empty() && &o > &r) continue;
        if (std::equal(pr.begin(), pr.begin() + r.root_at, o.req.prompt.begin())) return true;
    }
    return false;
}

bool HostLoop::read_ready(Row& r, bool& worked) {
    // (gl-pictures-141 step 5) the place parked this row's own record to make the encode's room: it stays
    // parked while the encode runs - the read waits for the rows anyway - and goes back when it lands (pic_turn)
    if (r.pic && !r.pic->done.load() &&
        std::find(r.pic->parked.begin(), r.pic->parked.end(), r.rec->id) != r.pic->parked.end())
        return false;
    if (!resume(r)) return false;
    if (r.rec->fed.empty() && cfg_.root_min > 0 && open_with_root(r)) return false;
    const int64_t total = (int64_t) r.req.prompt.size();
    const int64_t pos = (int64_t) r.rec->fed.size();
    std::string err;
    // the text before the first unread picture is read while the tower works; past that the row waits (the others go on)
    int64_t upto = total;
    if (const int64_t start = first_picture(r, pos); start >= 0) {
        if (!r.pic) pic_start(r);   // (the state serves less than its match said)
        if (!r.pic->done.load()) upto = std::max(pos, std::min(total, start));
        else {
            if (r.pic->failed.load()) return fail(r, "the picture could not be encoded: " + r.pic->err, false), worked = true, false;
            if (!r.pic_built && !pic_build(r, total, err)) return fail(r, err, false), worked = true, false;
        }
        if (upto == pos) return false;
    }
    if (pos == r.root_at) {
        if (!store_.save_root(*r.rec, err))
            std::fprintf(stderr, "[host] slot %d: %s (its opening is not kept for other chats)\n", r.req.slot, err.c_str());
        r.root_at = -1;
    }
    if (pos == r.msg_at || (r.point_at > 0 && pos >= r.point_at)) {
        if (!store_.keep_point(*r.rec, err)) std::fprintf(stderr, "[host] slot %d: %s\n", r.req.slot, err.c_str());
        if (pos == r.msg_at) r.msg_at = -1;
        else r.point_at = pos + store_.config().point_every;
    }
    if (pos == r.ckpt_at) keep_checkpoint(r);   // the read stands at it
    const bool lone = lone_read(r);
    int64_t n = std::min<int64_t>(lone ? std::max<int64_t>(read_chunk(), cfg_.lone_chunk) : read_chunk(), upto - pos);
    if (starved_part_ > 0 && starved(r, Clock::now())) n = std::min(n, starved_part_);
    if (r.root_at > pos) n = std::min(n, r.root_at - pos);
    if (r.msg_at > pos) n = std::min(n, r.msg_at - pos);
    // a chunk ends at the checkpoint - unless the state at the prompt's end still serves it: then emit() takes it
    if (r.ckpt_at > pos && total - 1 <= m_.short_read()) r.ckpt_at = -1;   // (a short prompt in one go: its next turn may read it anew)
    if (r.ckpt_at > pos && total - r.ckpt_at > store_.rewind()) n = std::min(n, r.ckpt_at - pos);
    if (n <= 0) return false;
    // (the decode's room past the prompt, clamped to the context: admission let the prompt in, so its read fits)
    const int64_t room = m_.backs_whole_read() ? total : pos + n;
    if (!store_.ensure_cells(*r.rec, std::min(room + max_width_, store_.config().max_cells), err)) {
        if (store_.short_of_memory()) return hold(r, err), false;
        fail(r, err, false);
        worked = true;
        return false;
    }
    r.hold.clear();
    // (in a call others join: the place of one that is over)
    const auto free = std::find_if(reading_.begin(), reading_.end(), [](const Reading& x) { return x.over; });
    Reading& c = free != reading_.end() ? *free : reading_.emplace_back();
    c.row = &r, c.pos = pos, c.n = n, c.over = false;
    c.view = store_.view(*r.rec);
    c.logits = {};
    c.logits.rows = read_cell_ + (size_t) (&c - reading_.data()) * (size_t) vocab_;
    c.logits.n_rows = 1;
    c.logits.width = 1;
    c.logits.vocab = vocab_;
    c.logits.where = mem_.device_backed() && cfg_.head_dev >= 0 ? sample::Where::kDevice : sample::Where::kHost;
    c.ctx = {};
    c.ctx.logits = pos + n == total ? &c.logits : nullptr;
    c.ctx.total = total;
    c.ctx.yield = m_.reads_yield() ? &yield_ : nullptr;
    c.ctx.lone = lone;
    if (lone || (m_.reads_join() && decoding()))
        c.ctx.read_to = [this, row = &r, pos, n, total](int64_t done) {   // (the call's end tells the rest)
            const int64_t at = pos + done;
            if (done < n) ev_.read_progress(row->req.slot, at, total, ms_between(row->t_admit, Clock::now()), at - row->reused);
        };
    ahead_.points.clear(), ahead_.last.clear();
    if (lone && store_.config().point_every > 0 && (ahead_.most = store_.points_fit(*r.rec)) > 0)
        c.ctx.card_at = [this, rec = r.rec, pos, every = std::max<int64_t>(store_.config().point_every, cfg_.chunk)](int dev, int64_t done, std::span<const uint8_t> host) {
            const int64_t at = pos + done;
            conv::Point* q = nullptr;
            {
                std::lock_guard lk(ahead_.mu);
                int64_t& last = ahead_.last.try_emplace(dev, pos).first->second;
                if (at - last < every) return;
                last = at;
                for (conv::Point& x : ahead_.points)
                    if (x.pos == at) q = &x;
                if (!q && (int64_t) ahead_.points.size() >= ahead_.most) return;
                if (!q) q = &ahead_.points.emplace_back(), q->pos = at, q->fixed.resize(store_.spec().state.size());
            }
            store_.point_part(*rec, dev, host, *q);
        };
    c.ctx.pictures = r.pic_rows;   // (the rows that take the place of the image tokens' embeddings)
    return true;
}

// From here on the stop flag is the reads': a quit, or the one chat's cancel (one may be waiting already).
void HostLoop::reads_begin() {
    std::lock_guard lk(mu_);
    read_slots_.clear();
    bool gone = false;
    for (const Reading& c : reading_) {
        read_slots_.push_back(c.row->req.slot);
        gone |= std::any_of(in_cancel_.begin(), in_cancel_.end(), [&](const auto& x) { return x.first == c.row->req.slot && x.second > c.row->req.seq; });
    }
    const bool lone = reading_.size() == 1 && !decoding() && m_.reads_yield();
    lone_seq_ = lone ? reading_.front().row->req.seq : 0;
    lone_call_ = reading_.front().ctx.lone;
    open_call_ = m_.reads_join() && parts_.size() == reading_.size() && parts_[0].ctx->decode_share >= 0;
    yield_.store((!in_submit_.empty() && !open_call_) || (lone_call_ && !in_moves_.empty()) || (gone && reading_.size() > 1));
    stop_.store(quit_ || (gone && reading_.size() == 1));
}

// The first rows of the order that take text only, together; false: fewer than two are ready (each goes its usual way).
bool HostLoop::read_group(bool& worked) {
    reading_.clear();
    for (Row* const r : read_order_) {
        if ((int) reading_.size() == m_.reads_together()) break;
        if (!r->used || r->phase != Phase::reading || r->cancel || r->hold.sits_out(now_ms())) continue;
        if (!r->req.pictures.empty() || !r->req.img_keys.empty() || !r->rec->img_keys.empty()) continue;
        read_ready(*r, worked);
    }
    // (memory for a later one may have paused or ended one before it)
    std::erase_if(reading_, [](const Reading& c) { return !c.row->used || c.row->hold.waiting || c.row->rec->tier != conv::Tier::device; });
    if (reading_.size() < (m_.reads_join() && decoding() ? 1u : 2u)) return reading_.clear(), false;
    parts_.clear();
    const double share = decoding() ? cfg_.decode_share : -1;
    for (Reading& c : reading_) {
        c.ctx.logits = c.ctx.logits ? &c.logits : nullptr;
        c.ctx.decode_share = share;
        parts_.push_back({c.view, std::span<const int32_t>(c.row->req.prompt.data() + c.pos, (size_t) c.n), &c.ctx, {}});
    }
    reads_begin();
    worked = true;
    if (const model::Status st = m_.read_begin(std::span(parts_)); !st.ok) reads_ended(st);
    return true;
}

bool HostLoop::read_one(Row& r) {
    bool worked = false;
    reading_.clear();
    if (!read_ready(r, worked)) return worked;
    Reading& c = reading_.front();
    const int64_t n = c.n;
    const std::span<const int32_t> chunk(r.req.prompt.data() + c.pos, (size_t) n);
    parts_.clear();
    reads_begin();
    at_.store("a prompt read");
    // a family that says nothing from inside its calls: a whole chunk may take longer than the limit (40 tokens/s)
    if (m_.progress() < 0) allow_until_ms_.store(steady_ms() + n * 25);
    if (reads_beside() && decoding()) {
        c.ctx.decode_share = cfg_.decode_share;
        if (const model::Status st = m_.read_begin(c.view, chunk, c.ctx); !st.ok) reads_ended(st);
        return true;
    }
    const auto t_read = Clock::now();
    const model::Status st = m_.prefill(c.view, chunk, c.ctx);
    if (st.ok && n >= 512) {   // (a short one's fixed cost says little)
        const double rate = (double) n / std::max(1e-3, ms_between(t_read, Clock::now()));
        read_rate_ = read_rate_ > 0 ? 0.5 * (read_rate_ + rate) : rate;
    }
    reads_ended(st);
    return true;
}

// A call that began beside steps goes on for the rows that come (Model::read_join): a short prompt does not wait for the
// long ones' next pieces to end, nor they for it.  What cannot join ends the call, as a request does another call.
void HostLoop::join_reads(bool& worked) {
    if (!open_call_ || yield_.load() || stop_.load()) return;
    const auto on = std::count_if(reading_.begin(), reading_.end(), [](const Reading& c) { return !c.over; });
    if (on == 1 && !decoding() && m_.reads_yield()) {   // a long read all alone is read faster by a call of its own
        const Reading& c = *std::find_if(reading_.begin(), reading_.end(), [](const Reading& x) { return !x.over; });
        if (c.n > 4 * cfg_.read_alone_over && std::none_of(rows_.begin(), rows_.end(), [&](const Row& o) { return o.used && &o != c.row; })) return yield_.store(true);
    }
    for (Row& r : rows_) {
        if (!r.used || r.phase != Phase::reading || r.cancel || reads(&r) || r.hold.sits_out(now_ms())) continue;
        if (!r.req.pictures.empty() || !r.req.img_keys.empty() || !r.rec->img_keys.empty()) {   // (read by itself, once its pictures are ready)
            if (pic_waiting(r)) continue;
            pic_next_ = r.req.seq;
            return yield_.store(true);
        }
        if ((int) std::count_if(reading_.begin(), reading_.end(), [](const Reading& c) { return !c.over; }) >= m_.reads_together()) {
            // no place: it waits for one, unless it is far shorter than a read under way or has waited too long
            const auto left = [](const Row& x) { return x.req.prompt.size() - x.rec->fed.size(); };
            if (starved(r, Clock::now()) || std::any_of(reading_.begin(), reading_.end(), [&](const Reading& c) { return !c.over && goes_before(left(r), left(*c.row)); }))
                return yield_.store(true);
            continue;
        }
        const auto was = reading_.size();
        if (!read_ready(r, worked)) continue;
        const auto at = std::find_if(reading_.begin(), reading_.end(), [&](const Reading& c) { return c.row == &r && !c.over; });
        const size_t i = (size_t) (at - reading_.begin());
        at->ctx.decode_share = cfg_.decode_share;
        model::Model::ReadPart part{at->view, std::span<const int32_t>(r.req.prompt.data() + at->pos, (size_t) at->n), &at->ctx, {}};
        if (reading_.size() > was) parts_.push_back(part);
        else parts_[i] = part;
        if (!r.used || r.hold.waiting || r.rec->tier != conv::Tier::device || !m_.read_join(parts_[i])) {
            at->over = true;
            return yield_.store(true);
        }
        worked = true;
        std::lock_guard lk(mu_);
        read_slots_.push_back(r.req.slot);
        if (std::any_of(in_cancel_.begin(), in_cancel_.end(), [&](const auto& x) { return x.first == r.req.slot && x.second > r.req.seq; })) yield_.store(true);
    }
}

bool HostLoop::part_over() {
    if (reading_.size() != parts_.size()) return false;   // (a call of one row)
    for (size_t i = 0; i < reading_.size(); ++i)
        if (!reading_[i].over && m_.read_part_over(parts_[i])) return true;
    return false;
}

// A short prompt read with others answers as soon as its own tokens are through.
void HostLoop::parts_ended() {
    for (size_t i = 0; i < reading_.size(); ++i) {
        Reading& c = reading_[i];
        if (c.over || !m_.read_part_over(parts_[i])) continue;
        c.over = true;
        beats_.fetch_add(1);
        {
            std::lock_guard lk(mu_);
            std::erase(read_slots_, c.row->req.slot);
        }
        read_ended(c, parts_[i].st, false);
    }
}

void HostLoop::reads_ended(model::Status st) {
    beats_.fetch_add(1);
    allow_until_ms_.store(0);
    at_.store("the loop");
    bool ended = false;   // (by the stop flag; else the read gave way and goes on)
    {
        std::lock_guard lk(mu_);
        ended = stop_.load();
        lone_call_ = open_call_ = false;
        read_slots_.clear();
        if (!quit_) stop_.store(false);
    }
    std::vector<Reading> over;
    over.swap(reading_);
    reading_.reserve(over.capacity());
    for (size_t i = 0; i < over.size(); ++i) {   // (a failed call: a part's own refusal, or that it was left out, counts first)
        const bool own = i < parts_.size() && (st.ok || !parts_[i].st.ok || parts_[i].st.stopped);
        if (!over[i].over && over[i].row->used) read_ended(over[i], own ? parts_[i].st : st, ended);
    }
}

bool HostLoop::read_ended(Reading& c, model::Status st, bool ended) {
    Row& r = *c.row;
    const int64_t pos = c.pos, total = (int64_t) r.req.prompt.size();
    if (!st.ok && st.waits && !device_lost()) {   // no memory, nothing ran: it waits as for its cells
        if (ended) r.cancel = true;
        if (r.cancel) return true;
        if (store_.give_card()) return r.hold.clear(), true;   // (tried again at once)
        r.hold.refused();
        return hold(r, "prefill: " + st.message), true;
    }
    const int64_t n = st.stopped ? std::clamp<int64_t>(st.done, 0, c.n) : c.n;
    if (st.ok && n > 0) r.hold.done();
    const bool last = pos + n == total;
    r.t_read = Clock::now();
    ++stats_.prefill_calls;
    stats_.prefill_tokens += (uint64_t) n;
    if (!st.ok) {
        ahead_.points.clear();
        const bool lost = device_lost();
        fail(r, (lost ? "the device failed: prefill: " : "prefill: ") + st.message, true);
        if (lost) end_lost("prefill: " + st.message);
        return true;
    }
    r.rec->fed.insert(r.rec->fed.end(), r.req.prompt.begin() + pos, r.req.prompt.begin() + pos + n);
    note_pictures(r, pos + n);
    if (!ahead_.points.empty()) store_.add_points(*r.rec, ahead_.points);
    if (st.stopped && (ended || (st.done <= 0 && parts_.empty()))) r.cancel = true;   // (the stop flag ended the read between pieces: what was read stands, as a cancel)
    if (r.cancel) return true;   // (stopped meanwhile: step() ends it)
    const auto now = Clock::now();
    ev_.read_progress(r.req.slot, pos + n, total, ms_between(r.t_admit, now), pos + n - r.reused);
    if (!last) return true;
    // the read's end: the first token from the read's last logits
    ev_.read_done(r.req.slot, total, r.reused, ms_between(r.t_admit, now), ms_between(r.t_submit, r.t_admit));
    const int h = r.req.params.penalty_last_n;
    int32_t tok = 0;
    if (h > 0) {
        hist_.resize((size_t) h);
        sample::penalty_rows(r.rec->fed.data(), (int64_t) r.rec->fed.size() - 1, &r.rec->fed.back(), 1, h, hist_.data());
    }
    sample::PickRow pick;
    pick.logits = c.logits.rows;
    pick.n = 1;
    pick.logprobs = r.req.lp_top >= 0;   // (host-logprobs-142: a row whose logprobs are reported is picked here)
    if (h > 0) pick.hist = hist_.data(), pick.hist_len = h;
    pick.p = r.req.params;
    pick.p.counter = 0;
    pick.out = &tok;
    if (!pick_rows({&pick, 1})) {
        fail(r, "the first token's logits could not be read", true);
        if (device_lost()) end_lost("the first token's logits could not be read");
        return true;
    }
    r.phase = Phase::decoding;
    r.t_first = Clock::now();
    sample::LogprobRow lp_row;   // (the request asked: the row before the token, as every written token's)
    if (r.req.lp_top >= 0 &&
        !lp_row_for(r, c.logits.rows, h > 0 ? hist_.data() : nullptr, tok, lp_row)) {
        fail(r, "the first token's logprobs could not be read", true);
        if (device_lost()) end_lost("the first token's logprobs could not be read");
        return true;
    }
    if (!emit(r, tok, r.req.lp_top >= 0 ? &lp_row : nullptr)) r.pending = tok;
    return true;
}

bool HostLoop::pick_on_host(const sample::PickRow& r, int32_t* out) {
    sample::LogitsWindow lw;   // the row's cells as a verify window
    lw.rows = r.logits;
    lw.n_rows = r.n;
    lw.vocab = vocab_;
    if (mem_.device_backed()) {
        const size_t n = (size_t) r.n * (size_t) vocab_;
        if (window_host_.size() < n) window_host_.resize(n);
        if (!mem_.copy(window_host_.data(), -1, r.logits, cfg_.head_dev, n * sizeof(float))) return false;
        lw.rows = window_host_.data();
    }
    sampler_.verify(lw, nullptr, 0, std::span<const int32_t>(r.drafts, (size_t) (r.n - 1)), r.p, r.hist, r.hist_len, out,
                    nullptr, r.mask);
    return true;
}

bool HostLoop::lp_row_for(const Row& r, const float* logits, const int32_t* hist, int32_t tok,
                          sample::LogprobRow& out) {
    const float* row = logits;
    if (mem_.device_backed()) {   // (the cell's logits to the host, as pick_on_host brings a row's)
        if (lp_host_.size() < (size_t) vocab_) lp_host_.resize((size_t) vocab_);
        if (!mem_.copy(lp_host_.data(), -1, logits, cfg_.head_dev, (size_t) vocab_ * sizeof(float))) return false;
        row = lp_host_.data();
    }
    const int h = hist ? std::max(0, r.req.params.penalty_last_n) : 0;
    sample::logprob_row(row, vocab_, r.req.params, hist, h, tok, r.req.lp_top, out);
    return true;
}

bool HostLoop::pick_rows(std::span<sample::PickRow> rows) {
    if (cfg_.picker) cfg_.picker->pick(rows, vocab_);
    for (sample::PickRow& r : rows) {
        ++(r.done ? stats_.picks_card : stats_.picks_host);
        if (!r.done) {
            if (!pick_on_host(r, r.out)) return false;
        } else if (cfg_.check_picks) {
            std::vector<int32_t> ref((size_t) r.n);
            if (!pick_on_host(r, ref.data())) return false;
            for (int t = 0; t < r.n; ++t)
                if (ref[(size_t) t] != r.out[t]) {
                    ++stats_.picks_differ;
                    std::fprintf(stderr, "[host] pick check: position %llu, the card %d, the host %d\n",
                                 (unsigned long long) r.p.counter + (unsigned long long) t, r.out[t], ref[(size_t) t]);
                }
        }
        r.done = true;
    }
    return true;
}

// ---- the picture step (host-pictures-141 step 1) ----------------------------------------------------------------
//
// request -> IMG1 -> encode -> the rows at the image tokens' places.  The admission (admit()) read the
// blob's headers and booked the encode; the encoder thread (encode_loop, one at a time, started at the
// first picture request) runs the family's tower over it - the weights stay in the tower's own RAM and go
// to the card per encode (Q9; the family's side), the loan the plan counted (host_main.cpp's demand_of).
// The read (read_one) waits for the encode by skipping the row, never by blocking the loop - a text
// answer keeps running beside it - then the rows are built once (pic_build: the tower's SVE1 answer
// against the blob's `start` positions) and handed to every prefill chunk through ReadCtx::pictures.
// The answer file is the host's temp folder's, and goes with the row (pic_drop); the rows themselves
// are kept in host RAM (encode_cached, mmproj-reserve-142 step 2), so a later turn reuses them.

// The start of the first picture with a row at or past `pos` (-1: the state at `pos` holds them all).  A picture's rows
// stand on a run of one image token, which ends at the next picture at the latest.
int64_t HostLoop::first_picture(const Row& r, int64_t pos) const {
    const auto& pr = r.req.prompt;
    for (size_t i = 0; i < r.pic_heads.size(); ++i) {
        const int64_t start = r.pic_heads[i].start, total = (int64_t) pr.size();
        if (start < 0 || start >= total) return std::max<int64_t>(start, 0);   // (pic_build names the fault)
        const int64_t stop = i + 1 < r.pic_heads.size() ? std::min(total, r.pic_heads[i + 1].start) : total;
        int64_t end = start + 1;
        while (end < stop && pr[(size_t) end] == pr[(size_t) start]) ++end;
        if (end > pos) return start;
    }
    return -1;
}

// The picture cache (mmproj-reserve-142 step 2, QFN's Vision ported: serve/qfn_engine.py's encode keeps
// each image's embeddings by its sha256, most-recently-used last, cap 64, oldest out - here per picture,
// in host RAM, keyed by the picture's pixels and the encoder file, and freed with the loop).  A blob
// whose pictures are all kept needs no encode at all; a blob with one new picture encodes that one only
// (the misses travel to the tower together, in a filtered blob), and the answer is merged back in prompt
// order.  The row still reads job->out, so pic_build and the abandon path are untouched.
bool HostLoop::encode_cached(const std::shared_ptr<PicJob>& job, std::string& err) {
    std::vector<Img1Picture> pics;
    if (!read_img1_pictures(job->blob, pics, err)) return false;
    std::vector<std::string> keys(pics.size());
    for (size_t i = 0; i < pics.size(); ++i) keys[i] = pic_key(cfg_.vision_file, pics[i]);
    auto find = [&](const std::string& key) -> std::deque<std::pair<std::string, Sve1Record>>::iterator {
        for (auto it = pic_cache_.begin(); it != pic_cache_.end(); ++it)
            if (it->first == key) return it;
        return pic_cache_.end();
    };
    // the misses, once each (a picture twice in one blob encodes once)
    std::vector<Img1Picture> misses;
    std::vector<size_t> miss_of;   // per miss: the first picture carrying it
    for (size_t i = 0; i < pics.size(); ++i) {
        if (find(keys[i]) != pic_cache_.end()) continue;
        if (std::any_of(miss_of.begin(), miss_of.end(), [&](size_t j) { return keys[j] == keys[i]; })) continue;
        miss_of.push_back(i);
        misses.push_back(pics[i]);
    }
    std::vector<Sve1Record> fresh;
    const std::string part = job->out + ".part";
    if (!misses.empty()) {
        if (!tower_) {
            err = "the model host serves no pictures for family '" + spec_.info.family + "'";
            return false;
        }
        const std::string miss_blob = part + ".img1";
        if (!write_img1_file(miss_blob, misses, err)) return false;
        const bool ok = run_tower(*job, miss_blob, part, err);
        std::error_code ec;
        std::filesystem::remove(miss_blob, ec);
        if (!ok) {
            std::filesystem::remove(part, ec);
            return false;
        }
        if (job->abandoned.load()) {   // the row ended mid-encode: nobody reads the answer (as before)
            std::filesystem::remove(part, ec);
            return true;
        }
        if (!sve1_read(part, fresh, err) || fresh.size() != misses.size()) {
            std::filesystem::remove(part, ec);
            err = err.empty() ? "the tower answered " + std::to_string(fresh.size()) + " records for " +
                                   std::to_string(misses.size()) + " pictures"
                              : err;
            return false;
        }
        std::filesystem::remove(part, ec);
    }
    // the merged answer, in prompt order: kept pictures from the cache, misses from the encode
    std::vector<Sve1Record> merged(pics.size());
    for (size_t i = 0; i < pics.size(); ++i) {
        auto it = find(keys[i]);
        if (it != pic_cache_.end()) {
            Sve1Record kept = std::move(it->second);
            pic_cache_.erase(it);
            merged[i] = kept;   // and the cache keeps its own copy, newest last
            pic_cache_.push_back({keys[i], std::move(kept)});
        } else {
            for (size_t m = 0; m < miss_of.size(); ++m)
                if (miss_of[m] == i || keys[miss_of[m]] == keys[i]) {
                    merged[i] = fresh[m];
                    break;
                }
        }
    }
    if (!write_sve1_file(job->out, merged, err)) return false;
    // keep the misses (the answer is nobody's if the row ended meanwhile, as before)
    if (job->abandoned.load()) {
        std::error_code ec;
        std::filesystem::remove(job->out, ec);
        return true;
    }
    for (size_t m = 0; m < misses.size(); ++m) {
        const auto bytes = [](const Sve1Record& r) { return (uint64_t) r.rows.size() * sizeof(float); };
        if (bytes(fresh[m]) > cfg_.pic_cache_bytes) continue;
        pic_cache_held_ += bytes(fresh[m]);
        pic_cache_.push_back({keys[miss_of[m]], std::move(fresh[m])});
        while ((int) pic_cache_.size() > cfg_.pic_cache_cap || pic_cache_held_ > cfg_.pic_cache_bytes) {   // oldest out
            pic_cache_held_ -= bytes(pic_cache_.front().second);
            pic_cache_.pop_front();
        }
    }
    return true;
}

// One picture encode on the backend its place chose.  One that fails on the card runs again on the CPU: the room was
// measured, not reserved.
bool HostLoop::run_tower(const PicJob& job, const std::string& blob, const std::string& out, std::string& err) {
    tower_->set_gpu(job.gpu);
    if (tower_->encode(blob, out, err, &job.abandoned)) return true;
    if (!job.gpu || job.abandoned.load()) return false;
    std::fprintf(stderr, "[host] slot %d: the picture's encode failed on the card (%s) - it runs on the CPU\n", job.slot,
                 err.c_str());
    err.clear();
    tower_->set_gpu(false);
    return tower_->encode(blob, out, err, &job.abandoned);
}

void HostLoop::pic_start(Row& r) {
    auto job = std::make_shared<PicJob>();
    job->slot = r.req.slot;
    job->blob = r.req.pictures;
    static const std::string tag = [] {
#if defined(_WIN32)
        return "-pid" + std::to_string((long long) ::_getpid()) + "-";
#else
        return "-pid" + std::to_string((long long) ::getpid()) + "-";
#endif
    }();
    job->out = (std::filesystem::temp_directory_path() / ("saguaro-host-vision" + tag + std::to_string(++enc_n_) + ".sve"))
                   .string();
    pic_queue_.push_back(job);
    r.pic = job;
}

// The encodes, one at a time: the room of one that has landed goes back, then the next one's place is chosen - with the
// memory as it is now, not as it was when the request came - and it goes to the encoder thread.
bool HostLoop::pic_turn() {
    bool worked = false;
    if (pic_running_ && pic_running_->done.load()) {
        restore_pics(*pic_running_);
        pic_running_.reset();
        worked = true;
    }
    while (!pic_running_ && !pic_queue_.empty()) {
        const std::shared_ptr<PicJob> job = pic_queue_.front();
        pic_queue_.pop_front();
        const auto row = std::find_if(rows_.begin(), rows_.end(), [&](const Row& r) { return r.used && r.pic == job; });
        if (row == rows_.end()) continue;   // (its request ended)
        pic_place(*row);
        pic_running_ = job;
        {
            std::lock_guard lk(enc_mu_);
            enc_queue_.push_back(job);
            if (!enc_th_.joinable()) enc_th_ = std::thread([this] { encode_loop(); });
        }
        enc_cv_.notify_one();
        worked = true;
    }
    return worked;
}

void HostLoop::encode_loop() {
    bool loaded = false;   // an encode ran since the encoder's memory went back
    for (;;) {
        std::shared_ptr<PicJob> job;
        {
            std::unique_lock lk(enc_mu_);
            const auto due = [this] { return enc_quit_ || !enc_queue_.empty(); };
            if (!loaded) enc_cv_.wait(lk, due);
            else if (!enc_cv_.wait_for(lk, std::chrono::duration<double>(cfg_.pic_idle_s), due)) {
                lk.unlock();
                tower_->release();
                loaded = false;
                continue;
            }
            if (enc_quit_) return;
            job = enc_queue_.front();
            enc_queue_.pop_front();
        }
        const auto landed = [&] {   // run()'s wait carries pics_ready(): a landed encode wakes the loop
            job->done.store(true);
            std::lock_guard lk(mu_);
            cv_.notify_one();
        };
        if (job->abandoned.load()) {   // the row ended before the encode: nobody reads the answer
            landed();
            continue;
        }
        std::string err;
        const bool ok = cfg_.pic_cache_cap > 0
                            ? encode_cached(job, err)
                            : tower_ && run_tower(*job, job->blob, job->out, err);
        const bool parked = !job->parked.empty();
        if (tower_ && parked) tower_->release();   // the parked chats come back next: the encoder's memory goes first
        loaded = tower_ && !parked && !tower_->resident();   // (a resident one goes by its own idle time: release_idle)
        if (job->abandoned.load()) {   // the row ended mid-encode: its file goes, its answer is nobody's
            std::error_code ec;
            std::filesystem::remove(std::filesystem::path(job->out), ec);
            landed();
            continue;
        }
        job->err = err;
        job->failed.store(!ok);
        landed();
    }
}

// The tower's answer against the blob's headers: one record per picture, its rows inside the prompt at
// its `start`, the spans not overlapping.  The rows move into the row's own buffers (they outlive the
// records); PictureRows' positions are absolute - the IMG1 records' `start`, the prompt's own positions -
// so a chunk at any position intersects them without arithmetic of its own.
bool HostLoop::pic_build(Row& r, int64_t total, std::string& err) {
    std::vector<Sve1Record> recs;
    if (!sve1_read(r.pic->out, recs, err)) return false;
    if (recs.size() != r.pic_heads.size()) {
        err = "the tower answered " + std::to_string(recs.size()) + " records for " +
              std::to_string(r.pic_heads.size()) + " pictures";
        return false;
    }
    r.pic_bufs.clear();
    r.pic_rows.clear();
    r.pic_bufs.reserve(recs.size());
    r.pic_rows.reserve(recs.size());
    int64_t prev_end = -1;
    for (size_t i = 0; i < recs.size(); ++i) {
        const int64_t start = r.pic_heads[i].start;
        const int64_t n = recs[i].n_tokens;
        if (start < 0) {
            err = "the picture blob places no embeddings (its record's start is -1)";
            return false;
        }
        if (n <= 0 || start + n > total) {
            err = "the picture's " + std::to_string(n) + " rows at position " + std::to_string(start) +
                  " run past the prompt (" + std::to_string(total) + " tokens)";
            return false;
        }
        if (start < prev_end) {
            err = "the picture at position " + std::to_string(start) + " overlaps the one before it";
            return false;
        }
        prev_end = start + n;
        r.pic_bufs.push_back(std::move(recs[i].rows));
        r.pic_rows.push_back(model::PictureRows{start, n, recs[i].n_embd, r.pic_bufs.back().data(), recs[i].nx, recs[i].ny});
    }
    r.pic_built = true;
    return true;
}

bool HostLoop::tower_room() {
    const auto now = Clock::now();
    if (!tower_ || now - tower_seen_ < std::chrono::seconds(1)) return false;
    tower_seen_ = now;
    const bool encodes = pic_running_ && pic_running_->gpu && !pic_running_->done.load();
    tower_busy_ = encodes || tower_->resident();
    if (!encodes && (tower_busy_ || tower_lent_ >= 0) && tower_->release_idle()) {   // the encoder is gone: its room goes back at the quiet point
        if (tower_lent_ >= 0 && cfg_.card_back) cfg_.card_back(tower_lent_);
        tower_lent_ = -1;
        tower_busy_ = false;
        return true;
    }
    const int dev = tower_->device();   // (one that computes in this process takes its loan at once: nothing to hold)
    if (!tower_busy_ || dev < 0 || !cfg_.card_lend || !mem_.device_backed()) return false;
    size_t free_b = 0, total_b = 0;
    mem_.mem_info(dev, &free_b, &total_b);
    if (total_b > 0 && free_b < tower_->peak_bytes() && cfg_.card_lend(dev, tower_->peak_bytes() - free_b) > 0) tower_lent_ = dev;
    return false;
}

bool HostLoop::pics_ready() const {
    if (pic_running_ && pic_running_->done.load()) return true;
    for (const Row& r : rows_)
        if (r.used && r.phase == Phase::reading && !r.hold.waiting && r.pic && !r.pic_built && r.pic->done.load()) return true;
    return false;
}

void HostLoop::pic_drop(Row& r) {
    if (!r.pic) return;
    r.pic->abandoned.store(true);
    std::error_code ec;
    std::filesystem::remove(std::filesystem::path(r.pic->out), ec);
    r.pic.reset();
    r.pic_built = false;
    r.pic_rows.clear();
    r.pic_bufs.clear();
}

// The keys of the pictures the state holds any row of, up to `end`: also a read that stops half way keeps them, so
// another picture in the same words never goes on from it.
void HostLoop::note_pictures(Row& r, int64_t end) {
    const auto& keys = r.req.img_keys;
    size_t n = keys.size();
    if (n == r.pic_heads.size())
        for (n = 0; n < keys.size() && r.pic_heads[n].start < end; ++n) {
        }
    if (n > r.rec->img_keys.size()) r.rec->img_keys.assign(keys.begin(), keys.begin() + (std::ptrdiff_t) n);
}

void HostLoop::keep_checkpoint(Row& r) {
    std::string err;
    if (!store_.checkpoint(*r.rec, std::span<const int32_t>(r.req.prompt.data(), (size_t) r.ckpt_at), err))
        std::fprintf(stderr, "[host] slot %d: %s (no reply-start checkpoint this turn)\n", r.req.slot, err.c_str());
    r.ckpt_at = -1;
}

// (gl-pictures-141 step 5) R1's order for this picture request's encode, from the facts at this moment
// (Q9: reported, not planned - nothing is reserved at load): the tower answers where the encode should run
// and how much room the park must make; the room is parked here - the idle device-tier records oldest
// first, then the asking conversation's own (its read waits for the rows anyway) - and the job carries the
// backend.  A park that falls short of the plan's room runs the encode on the CPU (the plan's room was not
// there at this moment), and the partial park goes back best-effort.
void HostLoop::pic_place(Row& r) {
    conv::Record* rec = r.rec;
    PicJob& job = *r.pic;
    if (!tower_ || !rec) return;   // (a picture request without a tower is refused at admission - never here)

    if (tower_->resident()) {   // (it stands on the card already: no room to make)
        job.gpu = true;
        return;
    }
    model::vision::PlaceFacts facts;
    facts.loan = tower_->peak_bytes();
    const int dev = tower_->device() >= 0 ? tower_->device() : cfg_.vision_dev;
    if (dev >= 0 && mem_.device_backed()) {
        size_t free_b = 0, total_b = 0;
        mem_.mem_info(dev, &free_b, &total_b);
        if (free_b < facts.loan && facts.loan > 0 && cfg_.card_lend) {
            const uint64_t got = cfg_.card_lend(dev, facts.loan - free_b);
            if (got > 0) {
                tower_lent_ = dev;
                mem_.mem_info(dev, &free_b, &total_b);
            }
        }
        facts.free_vram = free_b;
    }
    if (const auto ram = maya::platform::host_ram_available_bytes()) facts.host_ram = *ram;

    // the parkable room: the idle device-tier records' bytes on the encoder's card (oldest first - the LRU's own order) plus the
    // asking one's own.  The asking one's bytes are counted here and parked last, only if the idle ones
    // fall short (less disruption to the read that is waiting on them).
    std::vector<conv::Record*> idle;
    const bool own = !reads(&r);   // (its text before the picture is being read: its state stays)
    uint64_t parkable = own ? store_.device_bytes(*rec, dev) : 0;
    for (conv::Record* p : store_.records()) {
        if (p == rec || p->tier != conv::Tier::device || p->busy) continue;
        idle.push_back(p);
        parkable += store_.device_bytes(*p, dev);
    }
    std::sort(idle.begin(), idle.end(),
              [](const conv::Record* a, const conv::Record* b) { return a->stamp < b->stamp; });
    facts.parkable = parkable;

    const model::vision::PlacePlan plan = tower_->place(facts);
    if (!plan.gpu) {
        std::fprintf(stderr,
                     "[host] slot %d: the picture's encode runs on the CPU (R1's order: the loan %llu MiB, "
                     "free %llu MiB, parkable %llu MiB)\n",
                     r.req.slot, (unsigned long long) (facts.loan >> 20),
                     (unsigned long long) (facts.free_vram >> 20), (unsigned long long) (facts.parkable >> 20));
        return;
    }

    uint64_t parked = 0;
    std::vector<conv::Record*> parked_recs;
    std::string perr;
    for (conv::Record* p : idle) {
        if (parked >= plan.park_bytes) break;
        const uint64_t bytes = store_.device_bytes(*p, dev);
        if (!bytes) continue;
        if (!store_.park(*p, perr)) {
            std::fprintf(stderr, "[host] slot %d: the room's park could not move a record (%s) - the encode "
                                 "runs at what the park reached\n", r.req.slot, perr.c_str());
            continue;
        }
        parked += bytes;
        parked_recs.push_back(p);
    }
    if (parked < plan.park_bytes && own && rec->tier == conv::Tier::device) {
        const uint64_t bytes = store_.device_bytes(*rec, dev);
        if (bytes && store_.park(*rec, perr)) {
            parked += bytes;
            parked_recs.push_back(rec);
        }
    }
    if (parked > 0 && dev >= 0)
        (void) store_.memory().reclaim(dev);   // (the encoder is another owner: it needs the room itself)
    if (parked < plan.park_bytes) {
        // the plan's room was not there at this moment: the CPU, and the partial park goes back best-effort
        for (conv::Record* p : parked_recs) {
            std::string rerr;
            if (!store_.make_resident(*p, rerr))
                std::fprintf(stderr, "[host] slot %d: the picture's room went back nowhere (%s) - the "
                                     "conversation reads anew next turn\n", r.req.slot, rerr.c_str());
        }
        std::fprintf(stderr,
                     "[host] slot %d: the picture's encode runs on the CPU (R1's order: the loan %llu MiB, "
                     "the park reached %llu of %llu MiB)\n",
                     r.req.slot, (unsigned long long) (facts.loan >> 20), (unsigned long long) (parked >> 20),
                     (unsigned long long) (plan.park_bytes >> 20));
        return;
    }

    job.gpu = true;
    for (const conv::Record* p : parked_recs) job.parked.push_back(p->id);
    std::fprintf(stderr,
                 "[host] slot %d: the picture's encode runs on a card (R1's order: the loan %llu MiB, free "
                 "%llu MiB, the park made %llu MiB of %zu record(s))\n",
                 r.req.slot, (unsigned long long) (facts.loan >> 20), (unsigned long long) (facts.free_vram >> 20),
                 (unsigned long long) (parked >> 20), parked_recs.size());
}

// (gl-pictures-141 step 5) the parked room goes back when the encode lands (pic_turn - ok or refused), in the
// reverse of the park's order.  By id: while the encode ran a parked chat may have been dropped, gone to its file,
// left for another engine or been taken by another row - those stay as they are.  One that cannot come back stays parked, and is there for its next request.
void HostLoop::restore_pics(const PicJob& job) {
    const conv::Record* own = nullptr;
    for (const Row& r : rows_)
        if (r.used && r.pic.get() == &job) own = r.rec;
    std::string rerr;
    for (auto it = job.parked.rbegin(); it != job.parked.rend(); ++it) {
        conv::Record* p = nullptr;   // (looked up each time: bringing one back may drop another)
        for (conv::Record* x : store_.records())
            if (x->id == *it) p = x;
        if (!p || p->tier != conv::Tier::host || p->leaving || p->out || (p->busy && p != own)) continue;
        if (!store_.make_resident(*p, rerr))
            std::fprintf(stderr, "[host] slot %d: the picture's room did not come back (%s) - the "
                                 "conversation stays in host memory\n", job.slot, rerr.c_str());
    }
}

bool HostLoop::emit(Row& r, int32_t tok, const sample::LogprobRow* lp) {
    ++r.produced;
    ++stats_.tokens;
    if (lp) ev_.token_lp(r.req.slot, tok, *lp);   // (the blp before the batch_token: EngineServer's token_lp)
    else ev_.token(r.req.slot, tok);
    if (r.ckpt_at >= 0) keep_checkpoint(r);   // the read's first token is out, no step has written past the prompt yet
    const bool stop = std::find(r.req.stop.begin(), r.req.stop.end(), tok) != r.req.stop.end();
    if (stop || r.produced >= r.req.max_new || (int64_t) r.rec->fed.size() + 1 >= store_.config().max_cells) {
        finish(r, stop ? "stop" : "length");
        return true;
    }
    return false;
}

bool HostLoop::decode_turn() {
    bool worked = start_groups();
    // a request that comes meanwhile is taken in at once (the server sends the next one after its placement), and a read
    // that has ended makes room for the next
    if (!under_way_.empty() && cfg_.keep_lanes)
        while (!m_.landed(under_way_.front()))
            if (news_.load(std::memory_order_acquire) || (!reading_.empty() && (m_.read_landed() || part_over()))) return true;
    for (bool first = true; !under_way_.empty() && (first || m_.landed(under_way_.front())); first = false) {
        finish_group(under_way_.front());
        worked = true;
    }
    return worked;
}

// keep_lanes: every lane steps its own chats; a new chat joins the lane with the fewest, and a lane two ahead of another
// hands one over between its steps.
bool HostLoop::start_homes() {
    std::vector<int> n(groups_.size(), 0);
    for (Row& r : rows_) {
        if (!r.used || r.phase != Phase::decoding || r.cancel) r.home = -1;
        if (r.home >= 0) ++n[(size_t) r.home];
    }
    const auto least = [&] { return (int) (std::min_element(n.begin(), n.end()) - n.begin()); };
    for (Row& r : rows_)
        if (r.used && r.phase == Phase::decoding && !r.cancel && r.home < 0) ++n[(size_t) (r.home = least())];
    for (Row& r : rows_)
        if (const int to = least(); r.home >= 0 && r.lane < 0 && n[(size_t) r.home] > n[(size_t) to] + 1)
            --n[(size_t) r.home], ++n[(size_t) (r.home = to)];
    std::vector<std::pair<uint64_t, int>> next;   // the lane that waited longest first
    std::vector<std::vector<Row*>> ready(groups_.size());
    for (Row& r : rows_)
        if (r.home >= 0 && r.lane < 0 && !r.hold.sits_out(now_ms())) ready[(size_t) r.home].push_back(&r);
    for (int l = 0; l < (int) groups_.size(); ++l) {
        if (ready[(size_t) l].empty() || std::find(under_way_.begin(), under_way_.end(), l) != under_way_.end()) continue;
        uint64_t turn = UINT64_MAX;
        for (const Row* r : ready[(size_t) l]) turn = std::min(turn, r->turn);
        next.emplace_back(turn, l);
    }
    std::sort(next.begin(), next.end());
    for (const auto& [turn, l] : next) begin_group(l, std::move(ready[(size_t) l]));
    return !next.empty();
}

bool HostLoop::start_groups() {
    if (cfg_.keep_lanes) return start_homes();
    bool worked = false;
    for (;;) {
        std::vector<Row*> ready;
        size_t all = 0;
        for (Row& r : rows_) {
            if (!r.used || r.phase != Phase::decoding || r.cancel || r.hold.sits_out(now_ms())) continue;
            ++all;
            if (r.lane < 0) ready.push_back(&r);
        }
        const size_t groups = group_count(all, cfg_.group_min, groups_.size());
        if (ready.empty() || under_way_.size() >= groups) break;
        std::stable_sort(ready.begin(), ready.end(), [](const Row* a, const Row* b) { return a->turn < b->turn; });
        ready.resize(std::min(ready.size(), (all + groups - 1) / groups));
        int lane = 0;
        while (std::find(under_way_.begin(), under_way_.end(), lane) != under_way_.end()) ++lane;
        begin_group(lane, std::move(ready));
        worked = true;
    }
    return worked;
}

void HostLoop::begin_group(int lane, std::vector<Row*> live) {
    // every row's cells first: room for all the drafts, else for its next token (its room then narrows the step's
    // width), else it holds and the others step
    const int64_t max_cells = store_.config().max_cells;
    int64_t room = max_cells;
    std::string err;
    std::vector<Row*> held;
    for (Row* r : live) {
        if (!r->used) continue;   // (another row's hold ended it)
        const int64_t at = (int64_t) r->rec->fed.size(), wide = std::min(at + max_width_ + 1, max_cells);
        if (!resume(*r)) {
            held.push_back(r);
            continue;
        }
        if (r->wide_next > now_ms() || !store_.ensure_cells(*r->rec, wide, err)) {
            if (r->wide_next <= now_ms()) r->wide_next = now_ms() + cfg_.retry_ms;
            if (!store_.ensure_cells(*r->rec, std::min(at + 2, max_cells), err)) {
                if (store_.short_of_memory()) hold(*r, err);
                else fail(*r, err, false);
                held.push_back(r);
                continue;
            }
        }
        r->hold.clear();
        room = std::min(room, r->rec->cells >= wide ? max_cells - at : std::max<int64_t>(1, r->rec->cells - at - 1));
    }
    std::erase_if(live, [&](Row* r) { return !r->used || std::find(held.begin(), held.end(), r) != held.end(); });
    if (live.empty()) return;
    Group& g = groups_[(size_t) lane];
    const int R = (int) live.size();
    g.t0 = Clock::now();
    g.draft_ms = 0;
    g.beside_read = !reading_.empty();
    g.alone = R == 1 && under_way_.empty();
    // the drafts (DRAFT-1: every row's proposals, then ONE verify step over all rows - SCHED-1)
    std::vector<int>&nd = g.nd, &want = g.want;
    nd.assign((size_t) R, 0);
    want.assign((size_t) R, 0);
    g.first.assign((size_t) R, -1);
    g.asked = 0;
    std::vector<int32_t> dtok((size_t) R * (size_t) std::max(1, cfg_.max_draft), 0);
    std::vector<float>& dq = g.dq;
    dq.assign(dtok.size(), 1.0f);
    int64_t& depth = g.depth = 0;
    for (Row* r : live) depth = std::max(depth, (int64_t) r->rec->fed.size());
    // the step's width fits every row's room to the context (one W for all rows): near one row's end the step
    // drafts less, and that row ends with "length" (emit), never an error. KNOWN COST: one row near its end
    // trims (or turns off) drafting for EVERY row of that step; a per-row width is the follow-up if it matters
    if (drafter_) {
        std::vector<model::spec::DraftReq> reqs;
        std::vector<int> idx;
        const int widest = R > 1 ? std::min(cfg_.max_draft, drafter_->max_drafts_beside()) : cfg_.max_draft;
        const auto left_of = [&](const Row& r) {
            return (int) std::min<int64_t>({(int64_t) widest, r.req.max_new - r.produced - 1, room - 1});
        };
        std::vector<DraftRates*> could;
        for (Row* r : live)
            if (left_of(*r) > 0) could.push_back(&r->rates);
        const bool given = cfg_.fixed_draft || (g.alone && drafter_->sizes_alone());
        const bool drafting = given || widths_.propose(could, R, depth);
        const int most = given ? cfg_.max_draft : widths_.ask(could);
        for (int i = 0; drafting && i < R; ++i) {
            Row& r = *live[(size_t) i];
            const int left = std::min(left_of(r), most);
            if (left <= 0) continue;
            model::spec::DraftReq q;
            q.row = store_.view(*r.rec);
            q.anchor = r.pending;
            q.max_drafts = left;
            q.text = r.rec->fed;
            q.request = r.req.seq;
            reqs.push_back(q);
            idx.push_back(i);
            want[(size_t) i] = left;
        }
        if (!reqs.empty()) {
            const int stride = cfg_.max_draft;
            std::vector<int32_t> t(reqs.size() * (size_t) stride, 0);
            std::vector<float> q(reqs.size() * (size_t) stride, 1.0f);
            std::vector<int> n(reqs.size(), 0);
            model::spec::DraftOut out{t, q, n, stride, nullptr};
            // The draft step's time (nc-gl-draft-measure): booked to the row when it ran alone on this step -
            // a step shared with other rows is not split, so those rows see 0 and say so through solo_steps.
            const auto td = Clock::now();
            const model::Status st = drafter_->propose(reqs, out);
            g.asked = (int) reqs.size();
            g.draft_ms = ms_between(td, Clock::now());
            if (g.alone) live[0]->draft_us += (int64_t) (g.draft_ms * 1000.0);
            if (st.ok) {
                for (size_t k = 0; k < reqs.size(); ++k) {
                    const int i = idx[k];
                    nd[(size_t) i] = std::clamp(n[k], 0, want[(size_t) i]);
                    for (int c = 0; c < nd[(size_t) i]; ++c) {
                        dtok[(size_t) i * (size_t) stride + (size_t) c] = t[k * (size_t) stride + (size_t) c];
                        dq[(size_t) i * (size_t) stride + (size_t) c] = q[k * (size_t) stride + (size_t) c];
                    }
                    if (nd[(size_t) i] > 0) g.first[(size_t) i] = t[k * (size_t) stride];
                }
                if (!given) {
                    std::vector<DraftWidth::RowDrafts> rd;
                    for (const int i : idx)
                        rd.push_back({std::span<const float>(dq).subspan((size_t) i * (size_t) stride, (size_t) nd[(size_t) i]),
                                      &live[(size_t) i]->rates});
                    const int width = widths_.choose(rd, R, depth);
                    for (int& n_row : nd) n_row = std::min(n_row, width - 1);
                }
            } else {
                std::fprintf(stderr, "[host] the drafter refused this step (%s) - decoding without drafts\n",
                             st.message.c_str());
            }
        }
    }
    int W = 1;
    for (int i = 0; i < R; ++i) W = std::max(W, 1 + nd[(size_t) i]);
    // the step: R rows x W cells; a row with fewer drafts repeats its last cell (its extra cells are past what it
    // can accept, so the next call's pos overwrites them - model.hpp's SeqView contract)
    std::vector<model::SeqView>& views = g.views;
    std::vector<int32_t>& tokens = g.tokens;
    views.assign((size_t) R, {});
    tokens.assign((size_t) R * (size_t) W, 0);
    for (int i = 0; i < R; ++i) {
        Row& r = *live[(size_t) i];
        views[(size_t) i] = store_.view(*r.rec);
        views[(size_t) i].turbo_drop = r.req.turbo_drop;
        views[(size_t) i].turbo_skip = r.req.turbo_skip;
        views[(size_t) i].turbo = r.req.turbo_drop != 0 || r.req.turbo_skip != 0;
        int32_t* row = tokens.data() + (size_t) i * (size_t) W;
        row[0] = r.pending;
        for (int c = 1; c < W; ++c)
            row[c] = c <= nd[(size_t) i] ? dtok[(size_t) i * (size_t) std::max(1, cfg_.max_draft) + (size_t) (c - 1)]
                                         : row[c - 1];
    }
    model::Step s{views, tokens, model::StepShape{R, W}, model::ScratchView{}, g.handles};
    g.out.logits = {};
    g.out.logits.rows = g.window;
    g.out.logits.n_rows = R;
    g.out.logits.width = W;
    g.out.logits.vocab = vocab_;
    g.out.logits.where = mem_.device_backed() && cfg_.head_dev >= 0 ? sample::Where::kDevice : sample::Where::kHost;
    g.width = W;
    g.t_model = Clock::now();
    g.out.refused = -1, g.out.lost = false;
    at_.store("a decode step's start");
    const model::Status st = m_.begin(lane, s, g.out);
    at_.store("the loop");
    if (const int x = g.out.refused; !st.ok && x >= 0 && x < R && !device_lost()) {   // nothing ran: that chat waits for memory or ends, the others step next turn
        Row& r = *live[(size_t) x];
        if (!st.waits) return fail(r, "decode: " + st.message, g.out.lost);
        if (store_.give_card()) return r.hold.clear();
        r.hold.refused();
        return hold(r, "decode: " + st.message);
    }
    if (!st.ok) {
        // D-054: the step's requests end with the reason; the engine and every other request go on. Their
        // conversations' state is unknown past this step, so they leave the Store.
        for (Row* r : live) fail(*r, "decode: " + st.message, true);
        if (device_lost()) end_lost("decode: " + st.message);
        return;
    }
    ++turn_;
    for (Row* r : live) r->lane = lane, r->turn = turn_, r->hold.done();
    g.rows = std::move(live);
    under_way_.push_back(lane);
}

void HostLoop::finish_group(int lane) {
    Group& g = groups_[(size_t) lane];
    at_.store("a decode step's end");
    const model::Status st = m_.finish(lane);
    beats_.fetch_add(1);
    at_.store("the loop");
    const double decode_ms = ms_between(g.t_model, Clock::now());
    std::erase(under_way_, lane);
    std::vector<Row*> live;
    std::vector<int> at;   // the row's place in the step; a chat stopped meanwhile takes no part in the picks
    for (size_t i = 0; i < g.rows.size(); ++i) {
        Row* r = g.rows[i];
        r->lane = -1;
        if (st.ok && std::find(g.out.bad.begin(), g.out.bad.end(), (int) i) != g.out.bad.end()) continue;   // (ended below)
        if (!r->cancel || !st.ok) live.push_back(r), at.push_back((int) i);
    }
    const int R = (int) g.rows.size(), W = g.width, L = (int) live.size();
    if (!st.ok) {   // (as a failed begin)
        for (Row* r : live) fail(*r, "decode: " + st.message, true);
        if (device_lost()) end_lost("decode: " + st.message);
        return;
    }
    if (stats_.by_rows.size() < (size_t) R) stats_.by_rows.resize((size_t) R);
    LoopStats::StepTime& times = stats_.by_rows[(size_t) R - 1];
    ++stats_.steps;
    stats_.step_rows += (uint64_t) R;
    stats_.max_rows_seen = std::max(stats_.max_rows_seen, R);
    for (Row* r : live) ++r->steps;
    if (g.alone && under_way_.empty() && L == 1) {
        live[0]->decode_us += (int64_t) (decode_ms * 1000.0);
        ++live[0]->solo_steps;
    }
    ++times.steps;
    times.width += (uint64_t) W;
    times.draft_ms += g.draft_ms;
    times.verify_ms += decode_ms;
    const auto t_pick = Clock::now();
    std::vector<int32_t> picked((size_t) L * (size_t) W);
    std::vector<sample::PickRow> picks((size_t) L);
    std::vector<size_t> hist_at((size_t) L);
    size_t slots = 0;
    for (int i = 0; i < L; ++i) {
        hist_at[(size_t) i] = slots;
        slots += (size_t) (g.nd[(size_t) at[(size_t) i]] + 1) * (size_t) std::max(0, live[(size_t) i]->req.params.penalty_last_n);
    }
    if (hist_.size() < slots) hist_.resize(slots);
    for (int i = 0; i < L; ++i) {
        const Row& r = *live[(size_t) i];
        sample::PickRow& k = picks[(size_t) i];
        const size_t p = (size_t) at[(size_t) i];
        const int32_t* cells = g.tokens.data() + p * (size_t) W;
        k.logits = g.window + p * (size_t) W * (size_t) vocab_;
        k.n = g.nd[p] + 1;
        k.drafts = cells + 1;
        k.logprobs = r.req.lp_top >= 0;   // (host-logprobs-142: a row whose logprobs are reported is picked here)
        k.p = r.req.params;
        k.p.counter = (uint64_t) r.produced;   // the draw keyed by the reply's position: drafting changes no pick
        k.out = picked.data() + (size_t) i * (size_t) W;
        if (const int h = k.p.penalty_last_n; h > 0) {
            int32_t* hist = hist_.data() + hist_at[(size_t) i];
            sample::penalty_rows(r.rec->fed.data(), (int64_t) r.rec->fed.size(), cells, k.n, h, hist);
            k.hist = hist;
            k.hist_len = h;
        }
    }
    // what each row keeps: a chat stopped meanwhile its first cell - the user has that token
    std::vector<int> kept((size_t) R, 1);
    if (!pick_rows(picks)) {
        (void) m_.keep(lane, kept);
        for (Row* r : live) fail(*r, "the step's logits could not be read", true);
        if (device_lost()) end_lost("the step's logits could not be read");
        return;
    }
    times.pick_ms += ms_between(t_pick, Clock::now());
    for (int i = 0; i < L; ++i) {   // (as emit() will end it)
        const Row& r = *live[(size_t) i];
        const int32_t* out = picks[(size_t) i].out;
        const int a = sample::accepted_prefix(picks[(size_t) i]);
        int n = 1;
        while (n <= a && std::find(r.req.stop.begin(), r.req.stop.end(), out[n - 1]) == r.req.stop.end() && r.produced + n < r.req.max_new &&
               (int64_t) r.rec->fed.size() + n + 1 < store_.config().max_cells)
            ++n;
        kept[(size_t) at[(size_t) i]] = n;
    }
    for (size_t i = 0; i < g.rows.size(); ++i)
        if (g.rows[i]->cancel && std::find(at.begin(), at.end(), (int) i) == at.end()) g.rows[i]->rec->fed.push_back(g.tokens[i * (size_t) W]);
    if (const model::Status ks = m_.keep(lane, kept); !ks.ok) {
        for (Row* r : g.rows) fail(*r, "decode: " + ks.message, true);
        if (device_lost()) end_lost("decode: " + ks.message);
        return;
    }
    for (const int i : g.out.bad) fail(*g.rows[(size_t) i], "non-finite logits: none of this step's tokens is sent", true);
    if (!g.out.bad.empty()) store_.drop_unsafe();
    for (int i = 0; i < L; ++i) {
        Row& r = *live[(size_t) i];
        const size_t p = (size_t) at[(size_t) i];
        const int n = g.nd[p];
        const int32_t* cells = g.tokens.data() + p * (size_t) W;
        const int32_t* out = picks[(size_t) i].out;
        const int a = sample::accepted_prefix(picks[(size_t) i]);
        r.offered += n;
        r.accepted += a;
        if (g.want[p] > 0) {   // at width 1 the picked token still tells whether the first draft would have held
            const std::span<const float> q = std::span<const float>(g.dq).subspan(p * (size_t) cfg_.max_draft);
            if (n > 0) widths_.observe_row(r.rates, q.first((size_t) n), a);
            else if (g.first[p] >= 0) widths_.observe_row(r.rates, q.first(1), out[0] == g.first[p]);
            widths_.observe_proposal(r.rates, a, g.asked, R, W, g.depth);
        }
        for (int d = 0; d < n; ++d) {   // the acceptance by draft position (nc-gl-draft-measure): position d is
            ++r.pos_tested[(size_t) d];   // tested when a draft at it was offered, ok when it was accepted
            r.pos_ok[(size_t) d] += (d < a) ? 1 : 0;
        }
        stats_.drafts_offered += (uint64_t) n;
        stats_.drafts_accepted += (uint64_t) a;
        // the acceptance per position (llama.cpp's n_acc_tokens_per_pos, speculative.cpp:195,2739-2775:
        // a round that accepted a drafts credits position i for every i < a; the rounds a draft was
        // offered are the rate's denominator, n_call_accept's role) - the row's and the engine's
        if (n > 0) {
            ++r.rounds;
            ++stats_.draft_rounds;
            if ((size_t) a > r.acc_pos.size()) r.acc_pos.resize((size_t) a, 0);
            if ((size_t) a > stats_.drafts_acc_per_pos.size()) stats_.drafts_acc_per_pos.resize((size_t) a, 0);
            for (int i = 0; i < a; ++i) {
                ++r.acc_pos[(size_t) i];
                ++stats_.drafts_acc_per_pos[(size_t) i];
            }
        }
        // cells 0..t are in the state once out[t] is emitted; the reply may end at any of them.  A request
        // that asked for logprobs (host-logprobs-142) gets every written token's row before its token: the
        // rows are computed first, so a copy that fails ends the request before any of its tokens go out -
        // never a token without its row
        bool ended = false;
        const bool want_lp = r.req.lp_top >= 0;
        if (want_lp) {
            if (lp_rows_.size() < (size_t) (a + 1)) lp_rows_.resize((size_t) (a + 1));
            const int h = r.req.params.penalty_last_n;
            for (int t = 0; t <= a; ++t) {
                const int32_t* hist = h > 0 ? picks[(size_t) i].hist + (size_t) t * (size_t) h : nullptr;
                if (!lp_row_for(r, picks[(size_t) i].logits + (size_t) t * (size_t) vocab_, hist, out[t],
                                lp_rows_[(size_t) t])) {
                    fail(r, "the step's logprobs could not be read", true);
                    if (device_lost()) {
                        end_lost("the step's logprobs could not be read");
                        return;   // (end_lost ended every row and the queue; the step's figures are moot)
                    }
                    ended = true;
                    break;
                }
            }
        }
        for (int t = 0; t <= a && !ended; ++t) {
            r.rec->fed.push_back(cells[t]);
            ended = emit(r, out[t], want_lp ? &lp_rows_[(size_t) t] : nullptr);
        }
        if (!ended) r.pending = out[a];
    }
    // steps overlap: a step's cost is what it adds to the clock
    const auto now = Clock::now();
    const bool overlapped = last_done_ > g.t0;
    const double every_ms = ms_between(std::max(g.t0, last_done_), now);
    last_done_ = now;
    times.every_ms += every_ms;
    if (drafter_ && !g.beside_read) {
        if (g.draft_ms > 0) widths_.observe_cost(R, W, g.depth, every_ms, overlapped ? 0 : g.draft_ms);
        else widths_.observe_undrafted(R, g.depth, every_ms);
    }
}

bool HostLoop::device_lost() {
    // a sticky device error (an illegal address) fails every later call: one small copy from the logits window
    // tells it from a step the family refused (D-054: those requests end, the engine goes on)
    float probe;
    return !window_ || !mem_.copy(&probe, -1, window_, cfg_.head_dev, sizeof probe);
}

void HostLoop::end_lost(const std::string& msg) {
    std::fprintf(stderr, "[host] the device does not answer after a failed step (%s) - the session ends\n", msg.c_str());
    ev_.lost("the device failed: " + msg);
    under_way_.clear();
    if (!reading_.empty()) m_.read_finish(), reading_.clear();
    for (Row& r : rows_) {
        r.lane = -1;
        if (r.used) fail(r, "the device failed: " + msg, false);
    }
    for (Pending& p : queue_) {
        ev_.failed(p.req.slot, "the device failed: " + msg);
        ev_.done(p.req.slot, 0, "error", 0.0, 0, 0);
    }
    queue_.clear();
    quit();
}

double HostLoop::rest_after(const conv::Record& rec) const {
    const auto now = store_.now();
    const auto left = [&](double limit, Clock::time_point since) { return std::max(0.0, limit - std::chrono::duration<double>(now - since).count()); };
    const double due = left(cfg_.idle_give_s, std::max(rec.idle_at, rec.kept_at));
    if (!cfg_.cache_short || any_row()) return due;
    Clock::time_point last{};
    for (const conv::Record* x : store_.records())
        if (!x->root) last = std::max(last, x->idle_at);
    return rec.idle_at != last && cfg_.cache_short() ? std::min(due, left(cfg_.short_rest_s, std::max(last, rec.kept_at))) : due;
}

double HostLoop::idle_due() const {
    if (cfg_.idle_give_s <= 0) return -1;
    double next = -1;
    for (const conv::Record* rec : store_.records()) {
        if (rec->busy || rec->root || rec->tier != conv::Tier::device || rec->idle_at == Clock::time_point{}) continue;
        double left = rest_after(*rec);
        if (rec->save) left = std::max(left, 0.5);   // (its file first)
        next = next < 0 ? left : std::min(next, left);
    }
    return next;
}

bool HostLoop::rest_idle() {
    if (cfg_.idle_give_s <= 0) return false;
    {
        std::lock_guard lk(mu_);
        if (!in_submit_.empty() || !queue_.empty()) return false;   // (a chat that comes back now finds its cells)
    }
    int n = 0;
    uint64_t bytes = 0;
    const auto t0 = Clock::now();
    std::vector<conv::Record*> due;
    for (conv::Record* rec : store_.records())
        if (!rec->busy && !rec->root && !rec->save && rec->tier == conv::Tier::device && rec->idle_at != Clock::time_point{} && rest_after(*rec) == 0)
            due.push_back(rec);
    std::sort(due.begin(), due.end(), [](const conv::Record* a, const conv::Record* b) { return a->idle_at < b->idle_at; });
    for (conv::Record* rec : due) {
        if (n > 0) break;   // (one a turn: a request that comes meanwhile waits for one copy)
        const uint64_t held = store_.device_bytes(*rec);
        std::string err;
        if (store_.rest(*rec, err)) {
            ++n, bytes += held;
        } else {
            if (rec->kept_at < rec->idle_at)   // (said once a rest)
                std::fprintf(stderr, "[host] conv: a chat at rest keeps its card memory: %s\n",
                             err.empty() ? "the RAM for chats is full and its file is not current" : err.c_str());
            rec->kept_at = store_.now();   // (stays; tried again after another rest)
        }
    }
    if (n) std::fprintf(stderr, "[host] conv: an idle chat rests: %.0f MiB of the cards given back (%.0f ms), kept in RAM\n",
                        (double) bytes / (1 << 20), ms_between(t0, Clock::now()));
    return n > 0;
}

double HostLoop::save_due() {
    if (store_.config().dir.empty() || cfg_.save_delay_s < 0 || store_.over_write_budget()) return -1;
    const auto now = store_.now();
    double next = -1;
    for (conv::Record* rec : store_.records()) {
        if (rec->busy || rec->save || !rec->dirty || rec->tier == conv::Tier::file || rec->fed.empty() ||
            (int64_t) rec->fed.size() < cfg_.save_min_tokens)
            continue;
        const double left = cfg_.save_delay_s - std::chrono::duration<double>(now - std::max(rec->idle_at, rec->unsaved_at)).count();
        if (left <= 0) {
            std::string err;
            if (!store_.begin_save(*rec, err)) {
                std::fprintf(stderr, "[host] turn save: %s\n", err.c_str());
                rec->unsaved_at = now;   // (tried again after another delay; the exit save tries too)
            }
            return 0;   // (one a call: beginning it may have dropped another record)
        }
        next = next < 0 ? left : std::min(next, left);
    }
    return next;
}

void HostLoop::finish(Row& r, const char* why) {
    if (!r.used) return;
    pic_drop(r);   // (host-pictures-141: the row's encode's answer file goes with the row)
    const int64_t tokens = r.rec ? (int64_t) r.rec->fed.size() : 0;
    const double ms = r.t_first.time_since_epoch().count() ? ms_between(r.t_first, Clock::now()) : 0.0;
    if (r.phase == Phase::opening && r.match.rec) r.match.rec->busy = false;   // (untouched: nothing to save)
    if (r.rec) {
        m_.settle(r.rec->id);   // (its last step's writes: from here on the store may copy or free it)
        r.rec->busy = false;
        r.rec->dirty = true;
        r.rec->idle_at = store_.now();
        store_.touch(*r.rec);
        if (r.rec->tainted) store_.drop(*r.rec), r.rec = nullptr;
    }
    r.used = false;
    ++stats_.finished;
    if (std::string(why) == "cancel") ++stats_.cancelled;
    // The per-request draft line (nc-gl-draft-measure), always on and cheap - one line per finished request,
    // the engine's own figures for the card measurement tool (tools/card_tests/draft_measure.py reads them
    // out of this log): the request's tokens and decode wall time, its verify steps, the drafts offered and
    // accepted with the acceptance by draft position, and the drafter's / verify step's time per step - the
    // latter two only over the steps this row ran alone on (solo_steps; a shared step's time is never split).
    std::string pos;
    for (size_t d = 0; d < r.pos_tested.size(); ++d) {
        if (!r.pos_tested[d]) continue;
        if (!pos.empty()) pos += " ";
        pos += std::to_string(d + 1) + ":" + std::to_string(r.pos_ok[d]) + "/" + std::to_string(r.pos_tested[d]);
    }
    if (pos.empty()) pos = "none";
    std::fprintf(stderr,
                 "[host] slot %d done (%s): %lld tokens in %.1f ms, %lld steps; drafts %lld of %lld accepted "
                 "(%.2f per step); accepted by position %s; %lld solo steps: verify %.2f ms/step, draft %.2f ms/step\n",
                 r.req.slot, why, (long long) r.produced, ms, (long long) r.steps,
                 (long long) r.accepted, (long long) r.offered,
                 r.steps > 0 ? (double) r.accepted / (double) r.steps : 0.0, pos.c_str(),
                 (long long) r.solo_steps,
                 r.solo_steps > 0 ? r.decode_us / 1000.0 / (double) r.solo_steps : 0.0,
                 r.solo_steps > 0 ? r.draft_us / 1000.0 / (double) r.solo_steps : 0.0);
    ev_.done(r.req.slot, r.produced, why, ms, r.accepted, r.offered);
    ended_ = true;
    store_.settle();
    if (cfg_.on_done) cfg_.on_done(r.req.slot, tokens);
}

void HostLoop::fail(Row& r, const std::string& msg, bool drop_conv) {
    if (!r.used) return;
    pic_drop(r);   // (host-pictures-141: the row's encode's answer file goes with the row)
    ev_.failed(r.req.slot, msg);
    conv::Record* rec = r.rec;
    r.rec = nullptr;
    if (r.phase == Phase::opening && r.match.rec) r.match.rec->busy = false;
    if (rec) {
        m_.settle(rec->id);
        rec->busy = false;
        rec->dirty = true;
        rec->idle_at = store_.now();
        if (drop_conv) store_.drop(*rec, device_lost());   // (a lost device ends the session: the chat comes back from its last save)
    }
    r.used = false;
    if (r.produced > 0 || r.offered > 0)
        std::fprintf(stderr, "%s\n",
                     done_line(r.req.slot, "error", r.produced, r.accepted, r.offered, r.acc_pos, r.rounds)
                         .c_str());
    ev_.done(r.req.slot, r.produced, "error", 0.0, r.accepted, r.offered);
}

}  // namespace saguaro::sched
