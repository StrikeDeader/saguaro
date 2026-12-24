// issue #17 (PLAN-stop-save-backlog): a stop after 620 short requests spent 5+ minutes writing the sessions
// those requests left queued, and systemd killed the server.  A fake engine replays that shape on the session
// folder alone (CPU only, no engine): 620 short single-turn conversations through 8 batch slots (--parallel 8),
// with the serve loop's own save decisions modelled from the code -
//   - the turn save where a conversation sits when its turn ends (turn_tick -> persist_slot(turn=true),
//     generate.cpp's turn_tick; the main session's site beside it),
//   - the slot's reuse running persist_slot's evict-skip-saved pair first (already_saved / land_turn,
//     generate.cpp's persist_slot): a conversation whose turn save landed or is still queued is NOT written
//     again by the park; only one whose track is gone or broken falls through to the park's own image write
//     (sdir->write after the conversation cache's put),
//   - write_turn queueing every job (session_dir.cpp's write_turn: no coalescing) and write() replacing an
//     older queued image of the same conversation (session_dir.cpp's write).
// The folder's writer never runs during the replay - the shape of a loaded box whose idle-priority writer fell
// behind: at the stop the whole backlog is queued.  Then the stop is measured: what the queue holds (saves,
// bytes) against what is needed (one latest copy per conversation), the flush's wall time, and the stop's
// figures at given disk rates (the folder's measured rate, the engine's assumed 100 MB/s, a fast 500 MB/s,
// and the engine's own exit-save budget formula).  Fails on waste: more saves issued than conversations,
// more bytes queued than one latest copy per conversation, more written than that copy plus commit overhead,
// or a conversation not readable back after the flush.
//
// A second conversation that goes on across turns pins what happens to a superseded queued save (issue #17's
// question 2): write_turn does not coalesce, so every queued save of a conversation is written - three turns
// whose saves are all queued write their state three times where one latest copy would do.  The pins here say
// what the code does today (all three land, the file is the last turn's state); the waste the ratio shows is
// the report's, not this suite's failure.
//
//     c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -pthread -Iengines/qfn/include
//         engines/qfn/src/core/stop_save_backlog_test.cpp engines/qfn/src/core/session_dir.cpp
//         engines/qfn/src/core/session_log.cpp engines/qfn/src/core/conversation_file.cpp
//         -o scratch/stop_save_backlog_test        (-Wno-missing-field-initializers: conversation_file.cpp's own)
//     TMPDIR=scratch scratch/stop_save_backlog_test
#include "saguaro_qfn/core/session_dir.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

constexpr size_t kPerToken = 64;   // K bytes a token; V half of it
// the conversation's index folded into every byte: two conversations never share a token or a state byte, so
// a read-back match is one conversation's file and nothing else's
uint8_t byte_at(size_t i, uint32_t seed) { return uint8_t((i * 2654435761u >> 9) + seed * 37u); }

// The memory a conversation sits in: tokens and one K/V layer, rewritten from a token on by each "request".
struct Live {
    SavedConversation s;
    void turn(size_t resume, size_t n, uint32_t seed) {   // tokens [resume, n) are (re)written
        s.live.ids.resize(n);
        for (size_t i = resume; i < n; ++i) s.live.ids[i] = int32_t(100 + i + seed * 65536u);
        if (s.kv.empty()) s.kv.emplace_back();
        ConversationKv& k = s.kv[0];
        k.format = 2; k.cells = int64_t(n); k.heads = 1; k.head_dim = 8; k.page_size = 4;
        auto fill = [&](ConversationBuffer& b, size_t per) {
            b.resize(n * per);
            b.visit(resume * per, (n - resume) * per, [&](uint8_t* p, size_t c, size_t at) {
                for (size_t i = 0; i < c; ++i) p[i] = byte_at(at + i, seed);
                return true;
            });
        };
        fill(k.k, kPerToken); fill(k.v, kPerToken / 2);
        // the running state: the recurrence moves every byte (the save-write-volume finding - ~118 MB of it per
        // turn at the Qwen4 geometry, written whole unless SAGUARO_CKPT_LIVE_REUSE finds the file holds it)
        s.live.gdn.assign(20000, uint8_t(seed)); s.live.tails.assign(3000, uint8_t(seed + 1));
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
    // as the engine captures a turn: `unchanged` tokens are known not rewritten since the last capture
    std::shared_ptr<SessionLogTurn> capture(size_t unchanged, bool verify = false) const {
        SavedConversation meta = s;
        meta.kv.clear();
        const std::vector<std::vector<std::array<uint64_t, 5>>> keep{{{unchanged * kPerToken, unchanged * kPerToken / 2, 0, 0, 0}}};
        auto t = std::make_shared<SessionLogTurn>();
        t->chunk_bytes = 4096;
        std::string e;
        check(session_log_capture(*t, std::move(meta), sources(), {}, &keep, verify, e), "captured");
        return t;
    }
};

bool same(const SavedConversation& a, const SavedConversation& b) {
    return a.live.ids == b.live.ids && a.live.gdn == b.live.gdn && a.live.tails == b.live.tails && b.checkpoints.size() == 1 &&
           a.checkpoints[0].ids == b.checkpoints[0].ids && b.kv.size() == 1 && a.kv[0].k == b.kv[0].k && a.kv[0].v == b.kv[0].v &&
           a.kv[0].cells == b.kv[0].cells;
}

// one batch slot's place-hold, as the serve loop's TurnHold (generate.cpp): the track its last capture made and
// what was captured, so "saved as it stands" and the evict-skip-saved pair have their inputs
struct Place {
    std::shared_ptr<SessionTurnTrack> track;
    std::vector<int32_t> ids;
    int64_t tokens = -1;
    void forget() { track.reset(); ids.clear(); tokens = -1; }
};

}  // namespace

int main() {
#ifdef _WIN32
    _putenv_s("SAGUARO_CKPT_SPREAD", "0");
#else
    setenv("SAGUARO_CKPT_SPREAD", "0", 1);
#endif
    const fs::path dir = fs::temp_directory_path() / ("saguaro-stop-save-backlog-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const SessionFileIdentity id{0x77, 0x88};
    std::vector<std::string> said;
    auto heard = [&](const char* w) {
        for (const auto& m : said) if (m.find(w) != std::string::npos) return true;
        return false;
    };
    SessionDir::Options so;
    so.dir = dir.string();
    so.id = id;
    so.min_free_bytes = 0;
    so.keep_free_bytes = 0;   // (any test box's disk)
    so.max_files = 4096;      // 620 conversations: the folder must hold them all (the engine's default is 64)
    so.write_delay = std::chrono::milliseconds(0);
    so.log_format.chunk_bytes = 4096;
    so.log = [&](const std::string& m) { said.push_back(m); };

    // ---- issue #17's shape: 620 short single-turn conversations through 8 batch slots.  The writer never runs
    // during the replay (a loaded box's idle-priority writer fell behind: at the stop the backlog is queued).
    constexpr int kConvs = 620, kSlots = 8;
    std::vector<Live> lives(kConvs);
    std::vector<uint64_t> needed(kConvs);   // one latest copy per conversation: its whole snapshot's bytes
    std::array<Place, kSlots> places;
    int issued_turns = 0, issued_writes = 0, skip_saved = 0, skip_inflight = 0;
    uint64_t seq = 0;
    {
        SessionDir sd(so);
        // (not opened yet: the queue is the backlog; the folder starts at the stop, as the engine's exit sees it)
        for (int i = 0; i < kConvs; ++i) {
            const int b = i % kSlots;
            // the admission takes the slot: the conversation it held is saved or skipped (persist_slot's
            // evict-skip-saved pair runs before any park write)
            if (i >= kSlots) {
                Place& old = places[(size_t) b];
                bool handled = false;
                if (old.track && !old.track->broken.load()) {
                    if (sd.already_saved(old.track, old.ids, {}, false)) { ++skip_saved; handled = true; }
                    else if (sd.land_turn(old.track)) { ++skip_inflight; handled = true; }
                    else sd.cancel_turn(old.track.get(), "parked");   // (reset_parked: the park's image goes instead)
                }
                if (!handled) {
                    sd.write(std::make_shared<SavedConversation>(lives[(size_t) (i - kSlots)].s));
                    ++issued_writes;
                }
                old.forget();
            }
            // the conversation runs and its turn ends: the turn save where it sits (turn_tick's own site).
            // Every 64th conversation's slot is taken before its turn's save is queued (a fast harness beats
            // the beat): that one has no track and no queued save - the park's image write is its only save.
            const size_t n = (i % 4 == 3) ? 2000 + size_t(i % 97) : 450 + size_t(i % 53);
            lives[(size_t) i].turn(0, n, uint32_t(1 + i));
            needed[(size_t) i] = lives[(size_t) i].s.bytes();
            if ((i % 64) != 7) {
                Place& h = places[(size_t) b];
                if (!h.track) h.track = std::make_shared<SessionTurnTrack>();
                SessionTurnJob j;
                j.turn = lives[(size_t) i].capture(0);
                j.track = h.track;
                j.seq = ++seq; j.base_seq = j.seq - 1;
                j.capture_ms = 0.1;
                j.label = "slot" + std::to_string(b);
                sd.write_turn(std::move(j));
                ++issued_turns;
                h.ids = lives[(size_t) i].s.live.ids;
                h.tokens = (int64_t) n;
            }
        }
        int no_tick = 0;
        for (int i = 0; i < kConvs; ++i) if ((i % 64) == 7) ++no_tick;
        check(issued_turns == kConvs - no_tick && issued_writes == no_tick && issued_turns + issued_writes == kConvs,
              "one save per conversation: the evict-skip-saved pair holds (no conversation saved twice, none lost)");
        check(skip_inflight == (kConvs - kSlots) - no_tick && skip_saved == 0,
              "(the skips are the queued turn saves landing in place of a park write)");
        uint64_t need_total = 0;
        for (uint64_t n : needed) need_total += n;
        const uint64_t queued = sd.pending_bytes();
        std::printf("backlog at the stop: %d turn saves + %d park writes queued (%d skipped as already saved or "
                    "in flight), %.1f MiB queued vs %.1f MiB needed (one latest copy per conversation, ratio %.3f)\n",
                    issued_turns, issued_writes, skip_saved + skip_inflight, double(queued) / 1048576.0,
                    double(need_total) / 1048576.0, double(queued) / double(need_total));
        // the waste gate: the queue holds no more bytes than one latest copy per conversation
        check(queued * 100 <= need_total * 110, "the queue holds no more than one latest copy per conversation");
        // ---- the stop: open (the writer starts here - it never ran during the replay), begin_exit, then flush
        // what is queued (the engine's exit block's flush_until)
        sd.open();
        sd.begin_exit();
        const auto t0 = std::chrono::steady_clock::now();
        const bool done = sd.flush_until(t0 + std::chrono::seconds(600), "exit");
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        check(done, "the stop's flush drains the whole backlog");
        check(sd.files() == (size_t) kConvs, "every conversation has its file");
        // (the data volume the stop wrote: the session files' logical size.  sd.bytes() reports allocated disk
        // blocks (st_blocks*512), which undercounted the data here - 8.5 MiB of the 81.5 MiB the files hold - so
        // the logical size, which the read-back below confirms byte for byte, is the volume to gate on)
        uint64_t landed = 0;
        for (const auto& de : fs::directory_iterator(dir)) if (de.is_regular_file()) landed += fs::file_size(de);
        std::printf("the stop's flush: %.1f MiB on disk in %.2f s (%.0f MB/s measured); at 100 MB/s the backlog is "
                    "%.1f s, at 500 MB/s %.1f s; the engine's exit budget for it: %.1f s\n",
                    double(landed) / 1048576.0, s, landed / 1e6 / std::max(s, 1e-9), double(queued) / 100e6,
                    double(queued) / 500e6, exit_save_budget_s(queued, 0));
        // the waste gate: what the writer put on disk is the needed volume plus commit and chunk overhead
        check(landed * 100 <= need_total * 130, "the stop wrote no more than one latest copy per conversation plus overhead");
        // nothing dropped: every conversation reads back whole from its file
        int bad = 0;
        for (int i = 0; i < kConvs; ++i) {
            std::vector<int32_t> ask = lives[(size_t) i].s.live.ids;
            ask.push_back(7);   // (a request one token past the file: the match a continuing request makes)
            int64_t tokens = 0;
            auto got = sd.fetch(ask, {}, false, 0, tokens);
            if (!got || !same(lives[(size_t) i].s, *got) || tokens != (int64_t) lives[(size_t) i].s.live.ids.size()) ++bad;
        }
        check(bad == 0, "all 620 conversations read back exactly - nothing the stop dropped or corrupted");
        check(heard("exit save done") || heard("flush done"), "the flush says it is done");
    }
    fs::remove_all(dir);

    // ---- issue #17's question 2, pinned: a conversation that goes on across turns.  Its older queued saves
    // are still written (write_turn does not coalesce): three turns' saves all queued write their state three
    // times where one latest copy would do - the delta chain is why (a delta lands only on the commit before
    // it), and the write-behind delay (SAGUARO_TURN_SAVE_DELAY_S, off by default) is the switch that drops a
    // not-yet-due save when the conversation goes on.  What must hold today: all three land, the file is the
    // last turn's state, one file.
    {
        const fs::path dir2 = dir.parent_path() / (dir.filename().string() + "-multi");
        fs::create_directories(dir2);
        SessionDir::Options o2 = so;
        o2.dir = dir2.string();
        Live live;
        auto track = std::make_shared<SessionTurnTrack>();
        uint64_t qseq = 0;
        uint64_t queued_bytes = 0;
        {
            SessionDir sd(o2);
            live.turn(0, 500, 1);
            SessionTurnJob j1;
            j1.turn = live.capture(0); j1.track = track; j1.seq = ++qseq; j1.base_seq = 0; j1.label = "main";
            queued_bytes += j1.turn->bytes();
            sd.write_turn(std::move(j1));
            live.turn(500, 700, 2);
            SessionTurnJob j2;
            j2.turn = live.capture(500); j2.track = track; j2.seq = ++qseq; j2.base_seq = j2.seq - 1; j2.label = "main";
            check(j2.turn->delta(), "the second turn's save is a delta");
            queued_bytes += j2.turn->bytes();
            sd.write_turn(std::move(j2));
            live.turn(700, 900, 3);
            SessionTurnJob j3;
            j3.turn = live.capture(700); j3.track = track; j3.seq = ++qseq; j3.base_seq = j3.seq - 1; j3.label = "main";
            queued_bytes += j3.turn->bytes();
            sd.write_turn(std::move(j3));
            std::printf("a conversation that went on across 3 turns with the writer behind: %.1f MiB queued "
                        "(state written per save, no coalescing) vs %.1f MiB for one latest copy (ratio %.2f)\n",
                        double(queued_bytes) / 1048576.0, double(live.s.bytes()) / 1048576.0,
                        double(queued_bytes) / double(live.s.bytes()));
            sd.open();
            sd.begin_exit();
            check(sd.flush_until(std::chrono::steady_clock::now() + std::chrono::seconds(60), "exit"), "it drains");
            check(sd.files() == 1, "one file for the conversation");
            check(!track->broken.load() && track->saved_tokens.load() == 900, "all three saves landed in order");
            std::vector<int32_t> ask = live.s.live.ids;
            ask.push_back(7);
            int64_t tokens = 0;
            auto got = sd.fetch(ask, {}, false, 0, tokens);
            check(got && same(live.s, *got), "the file is the last turn's state");
        }
        fs::remove_all(dir2);
    }

    std::printf("stop_save_backlog_test: %d checks, all passed\n", checks);
    return 0;
}