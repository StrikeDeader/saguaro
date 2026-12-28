// Per-turn saves of a conversation that stays where it is (SessionDir::write_turn, session_log_capture): the state
// is captured from its sources, written in the background, and later turns write only what changed.  CPU only.
#include "saguaro_qfn/core/progress.hpp"
#include "saguaro_qfn/core/session_dir.hpp"
#include "saguaro_qfn/program/turn_bases.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#endif

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr size_t kPerToken = 64;   // K bytes a token; V half of it
uint8_t byte_at(size_t i, uint8_t seed) { return uint8_t((i * 2654435761u >> 9) + seed * 37u); }

// The memory a live conversation sits in: tokens and one K/V layer, rewritten from a token on by each "request".
struct Live {
    SavedConversation s;
    void turn(size_t resume, size_t n, uint8_t seed) {   // tokens [resume, n) are (re)written
        s.live.ids.resize(n);
        for (size_t i = resume; i < n; ++i) s.live.ids[i] = int32_t(100 + i + seed);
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
        s.live.gdn.assign(20000, seed); s.live.tails.assign(3000, uint8_t(seed + 1));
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
}  // namespace

int main() {
#ifdef _WIN32
    _putenv_s("SAGUARO_CKPT_SPREAD", "0");
#else
    setenv("SAGUARO_CKPT_SPREAD", "0", 1);
#endif
    // Q11: with the spread rule on (the default) a file carries the spread set; this suite pins the OFF rule
    const fs::path dir = fs::temp_directory_path() / ("saguaro-turnsave-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const SessionFileIdentity id{0x77, 0x88};
    std::atomic<bool> stall{false};
    std::atomic<int> stalled{0};
    std::vector<std::string> said;
    std::mutex said_mu;
    auto heard = [&](const char* w) {
        std::lock_guard<std::mutex> g(said_mu);
        for (const auto& m : said) if (m.find(w) != std::string::npos) return true;
        return false;
    };
    SessionDir::Options so;
    so.dir = dir.string();
    so.id = id;
    so.min_free_bytes = 0;
    so.keep_free_bytes = 0;   // (any test box's disk)
    so.write_delay = std::chrono::milliseconds(600000);
    so.log_format.chunk_bytes = 4096;
    so.log = [&](const std::string& m) { std::lock_guard<std::mutex> g(said_mu); said.push_back(m); };
    so.write_block = [&] { while (stall.load()) { stalled = 1; std::this_thread::sleep_for(std::chrono::milliseconds(2)); } };
    auto file_is = [&](const std::string& path, const SavedConversation& want) {
        SavedConversation got;
        size_t n = 0;
        std::string e;
        SessionLogOptions lo;
        return session_log_read(path, id, got, n, e, {}, nullptr, lo) && same(want, got);
    };
    Live live;
    auto track = std::make_shared<SessionTurnTrack>();
    uint64_t seq = 0;
    auto job = [&](std::shared_ptr<SessionLogTurn> t, const char* label = "main") {
        SessionTurnJob j;
        j.turn = std::move(t); j.track = track; j.seq = ++seq; j.base_seq = seq - 1; j.capture_ms = 1.5; j.label = label;
        return j;
    };
    {
        SessionDir sd(so);
        sd.open();
        // turn 1: a whole capture; the next request rewrites the memory while the save is still running
        live.turn(0, 3000, 1);
        const SavedConversation turn1 = live.s;
        stall = true;
        sd.write_turn(job(live.capture(0)));
        for (int i = 0; i < 2000 && !stalled.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        check(stalled.load() == 1, "the save runs in the background, without the write delay");
        live.turn(2900, 3400, 2);   // (the request that arrived mid-save: reply re-rendered from 2900, then 400 more)
        const SavedConversation turn2 = live.s;
        stall = false;
        sd.flush();
        check(sd.files() == 1 && track->saved_tokens.load() == 3000 && !track->broken.load(), "turn 1 is on disk");
        check(file_is(track->path, turn1), "the file holds the state as captured, not what the next request wrote meanwhile");
        check(heard("turn save (main): 3000 tokens") && heard("(whole capture)"), "said in one line");
        // turn 2: only what changed since the capture (tokens from 2900 on) is captured and hashed
        auto t2 = live.capture(2900);
        check(t2->delta() && t2->bytes() < turn2.bytes() / 2, "a delta holds the tail only");
        sd.write_turn(job(t2));
        sd.flush();
        check(sd.files() == 1 && track->saved_tokens.load() == 3400 && file_is(track->path, turn2), "turn 2 lands on the same file, whole when read back");
        check(heard("turn save (main): 3400 tokens"), "its line");
        // turn 3 is a rewind far back, then a turn whose save is skipped: the chain is broken, the next is whole
        live.turn(1000, 2000, 3);
        sd.write_turn(job(live.capture(1000)));
        sd.flush();
        check(file_is(track->path, live.s), "a rewind inside the conversation: the file is the new state");
        live.turn(1990, 2600, 4);
        ++seq;   // (a capture that never reached the folder)
        sd.write_turn(job(live.capture(1990)));
        sd.flush();
        check(track->broken.load() && heard("skipped") && track->saved_tokens.load() == 2000, "a delta whose base did not land is refused, the file untouched");
        const SavedConversation before = live.s;
        sd.write_turn(job(live.capture(0)));
        sd.flush();
        check(!track->broken.load() && sd.files() == 1 && file_is(track->path, before), "the whole capture after it lands on the same file");
        // SAGUARO_TURN_SAVE_VERIFY: a claim that is wrong shows up
        live.turn(2590, 2700, 5);
        sd.write_turn(job(live.capture(2590, true)));
        sd.flush();
        check(!heard("VERIFY"), "verify: a right claim is silent");
        live.s.kv[0].k.visit(100, 1, [](uint8_t* p, size_t, size_t) { *p ^= 1; return true; });   // a cell the tracking missed
        live.turn(2690, 2800, 6);
        sd.write_turn(job(live.capture(2690, true)));
        sd.flush();
        check(heard("VERIFY") && file_is(track->path, live.s), "verify: a stale claim is reported (and the whole capture fixed the file)");
        // a second conversation in a slot has its own file
        Live other;
        other.turn(0, 1500, 9);
        auto strack = std::make_shared<SessionTurnTrack>();
        SessionTurnJob j;
        j.turn = other.capture(0); j.track = strack; j.seq = 1; j.label = "slot3";
        sd.write_turn(std::move(j));
        sd.flush();
        check(sd.files() == 2 && strack->path != track->path && file_is(strack->path, other.s) && heard("turn save (slot3)"), "a slot's conversation is saved to its own file");
    }
    {   // killed between turns: a new engine finds the last committed turn
        SessionDir sd(so);
        sd.open();
        auto prompt = live.s.live.ids; prompt.push_back(7);
        int64_t t = 0;
        auto got = sd.fetch(prompt, {}, false, 0, t);
        check(sd.files() == 2 && got && same(live.s, *got) && t == (int64_t) live.s.live.ids.size(), "after a restart the last turn is resumed from disk");
    }
    {   // killed mid-save: the commit before it is what is read
        const std::string path = track->path;
        const SavedConversation last = live.s;
        live.turn(2790, 3300, 7);
        SessionWriteOptions die;
        die.deepest_checkpoint_only = true;
        die.fault = [](const char* step) { return std::string(step) == "commit" ? 5 : 0; };
        SessionLogStats st;
        std::string e;
        check(!session_log_save_turn(path, *live.capture(2790), track->commit.load(), id, st, e, die), "a save that dies before its commit");
        check(file_is(path, last), "leaves the last committed turn readable");
        SessionWriteOptions wo;
        wo.deepest_checkpoint_only = true;
        SessionStatus ss;
        check(!session_log_save_turn(path, *live.capture(2790), 0x1234, id, st, e, wo, &ss) && ss.error == SessionError::invalid &&
                  file_is(path, last), "a delta for another commit is refused and changes nothing");
        check(session_log_save_turn(path, *live.capture(2790), track->commit.load(), id, st, e, wo) && file_is(path, live.s) &&
                  st.hashed_bytes < st.reused_bytes, "the same delta on its own commit lands; most of the file was never read or hashed");
    }
    {   // a delta that pushes the file past its limit rewrites it, copying what it did not capture from the old file
        const std::string path = track->path;
        SessionLogOptions opt;
        opt.garbage_min = 1;
        SessionWriteOptions wo;
        wo.deepest_checkpoint_only = true;
        SessionLogStats st;
        std::string e;
        bool compacted = false;
        uint64_t base = 0;
        {   // (a whole save to know the commit)
            check(session_log_save_turn(path, *live.capture(0), 0, id, st, e, wo, nullptr, opt), "whole");
            base = st.commit;
        }
        for (int i = 0; i < 40 && !compacted; ++i) {
            const size_t n = live.s.live.ids.size();
            live.turn(n - 10, n + 50, uint8_t(20 + i));
            auto t = live.capture(n - 10, i % 2 == 1);   // (every other one as a verify claim)
            check(session_log_save_turn(path, *t, base, id, st, e, wo, nullptr, opt) && file_is(path, live.s), "a turn lands");
            check(st.verify_bad == 0, "a right claim stays silent, through a rewrite too");
            base = st.commit;
            compacted = st.compacted && t->delta();
        }
        check(compacted && st.garbage_bytes == 0, "a delta rewrote the file whole and it reads back");
    }
    {   // a reply with a thinking continuation (pm-v2): the slot is saved between the continuation's requests.  Its
        // file must hold a checkpoint at or before the reply's start: the client's next turn renders that reply again
        // without its thinking.  The engine now keeps the turn's checkpoint through a fast-lane continuation read and
        // makes none inside the reply (cont=1); before, the file held no checkpoint (the lane dropped the slot's) or
        // one inside the reply (the continuation's own turn cut, at the server's note turn).
        constexpr int32_t kTurn = 7;   // <|im_start|>
        constexpr size_t kReply = 1990, kThink = 2300, kLive = 2400;
        Live c;
        c.turn(0, kLive, 11);
        for (size_t i = 0; i < kLive; ++i) c.s.live.ids[i] = int32_t(i < kReply ? 1000 + i : 50000 + i);
        c.s.live.ids[kReply] = kTurn;
        c.s.live.ids[kThink] = kTurn;   // (the server's note turn inside the reply)
        auto ck = [&](size_t n) { ConversationCheckpoint k = c.s.live; k.ids.resize(n); k.gdn.assign(20000, uint8_t(n)); return k; };
        // the next turn's prompt: the history, the reply without its thinking, a new user turn
        std::vector<int32_t> next(c.s.live.ids.begin(), c.s.live.ids.begin() + kReply + 1);
        for (int i = 0; i < 40; ++i) next.push_back(70000 + i);
        next.push_back(kTurn);
        for (int i = 0; i < 30; ++i) next.push_back(80000 + i);
        auto save_with = [&](const fs::path& d, const ConversationCheckpoint* pick, int64_t& resumed, size_t& files) {
            fs::create_directories(d);
            SessionDir::Options o2 = so;
            o2.dir = d.string();
            {
                SessionDir sd(o2);
                sd.open();
                auto tr = std::make_shared<SessionTurnTrack>();
                for (size_t live_n : {kThink - 50, kThink + 10, kLive}) {   // the continuation's saves, the last at the end
                    Live at = c;
                    at.s.live.ids.resize(live_n);
                    at.s.checkpoints.clear();
                    if (pick) at.s.checkpoints.assign(1, *pick);
                    SessionTurnJob j;
                    j.turn = at.capture(0); j.track = tr; j.seq = ++seq; j.base_seq = j.seq - 1; j.label = "slot2";
                    sd.write_turn(std::move(j));
                    sd.flush();
                }
            }
            SessionDir sd(o2);   // killed and started again
            sd.open();
            resumed = 0;
            auto got = sd.fetch(next, {}, false, 0, resumed);
            if (!got) resumed = 0;
            files = sd.files();
        };
        int64_t resumed = 0;
        size_t files = 0;
        save_with(dir / "none", nullptr, resumed, files);
        check(resumed == 0, "(before: the lane left no checkpoint - the next turn reads it all)");
        const ConversationCheckpoint inside = ck(kThink);
        save_with(dir / "inside", &inside, resumed, files);
        check(resumed == 0, "(before: a checkpoint inside the reply - the same)");
        const ConversationCheckpoint at_reply = ck(kReply);
        save_with(dir / "turn", &at_reply, resumed, files);
        check(files == 1 && resumed == (int64_t) kReply, "the turn's checkpoint resumes the next turn at the reply's start, one file");
        {   // the turn after that resume (a new place's track) lands on the same file
            SessionDir::Options o2 = so;
            o2.dir = (dir / "turn").string();
            SessionDir sd(o2);
            sd.open();
            Live after = c;
            after.s.live.ids = next;
            for (int i = 0; i < 60; ++i) after.s.live.ids.push_back(90000 + i);
            ConversationCheckpoint k = c.s.live;
            k.ids = next;
            k.ids.resize(next.size() - 31);
            after.s.checkpoints.assign(1, k);
            auto tr = std::make_shared<SessionTurnTrack>();
            SessionTurnJob j;
            j.turn = after.capture(0); j.track = tr; j.seq = 1; j.label = "main";
            sd.write_turn(std::move(j));
            sd.flush();
            check(sd.files() == 1, "the resumed conversation's next turn save extends its file (no second file)");
        }
    }
    {   // save-tuning (PLAN-save-tuning): the write-behind delay (SAGUARO_TURN_SAVE_DELAY_S), the cancels on
        // go-on / go-away, the re-based delta after a cancel, the minimum length (SAGUARO_TURN_SAVE_MIN_TOKENS)
        // and the day's write budget (SAGUARO_WRITE_BUDGET_GIB) - every one off by default (today's behaviour,
        // pinned by the suite above)
        std::vector<std::string> events;
        std::mutex ev_mu;
        SessionDir::Options o2 = so;
        o2.dir = (dir / "tuning").string();
        o2.turn_save_delay = std::chrono::seconds(60);   // (nothing is due within the test)
        o2.event = [&](const std::string& e) { std::lock_guard<std::mutex> g(ev_mu); events.push_back(e); };
        auto event_has = [&](const std::string& w) {
            std::lock_guard<std::mutex> g(ev_mu);
            for (const auto& e : events) if (e.find(w) != std::string::npos) return true;
            return false;
        };
        // turns that follow each other within the delay: the first save, whole, still waits when the second turn's
        // delta is dropped - the third turn's continues the waiting one instead of a second whole capture
        {
            SessionDir::Options o5 = o2;
            o5.dir = (fs::path(o2.dir) / "waiting").string();
            fs::create_directories(o5.dir);
            SessionDir sd(o5);
            sd.open();
            Live live5;
            live5.turn(0, 3000, 6);
            auto tr5 = std::make_shared<SessionTurnTrack>();
            SessionTurnJob w, d, e;
            w.turn = live5.capture(0); w.track = tr5; w.seq = 1; w.label = "slot1";
            sd.write_turn(std::move(w));
            check(sd.whole_on_its_way(tr5.get()) == 1, "a queued whole capture is on its way");
            live5.turn(3000, 3300, 7);
            d.turn = live5.capture(3000); d.track = tr5; d.seq = 2; d.base_seq = 1; d.label = "slot1";
            sd.write_turn(std::move(d));
            sd.cancel_turn(tr5.get(), "went on", true);
            check(tr5->gapped.load() && sd.whole_on_its_way(tr5.get()) == 1, "the dropped delta leaves it there");
            live5.turn(3300, 3700, 8);
            e.turn = live5.capture(3000); e.track = tr5; e.seq = 3; e.base_seq = 2; e.rebased = true; e.label = "slot1";
            sd.write_turn(std::move(e));
            sd.flush();
            check(sd.files() == 1 && tr5->saved_tokens.load() == 3700 && !tr5->gapped.load() &&
                  !tr5->broken.load() && file_is(tr5->path, live5.s), "both land, the delta onto the whole one's file");
            check(sd.whole_on_its_way(tr5.get()) == 0, "nothing is on its way any more");
            // a whole capture the writer is actually writing (not just queued) is on its way too
            {
                SessionDir::Options ow = o2;
                ow.dir = (fs::path(o2.dir) / "writing").string();
                ow.turn_save_delay = std::chrono::seconds(0);
                fs::create_directories(ow.dir);
                SessionDir sw(ow);
                sw.open();
                Live lw;
                lw.turn(0, 3000, 10);
                auto tw = std::make_shared<SessionTurnTrack>();
                SessionTurnJob jw;
                jw.turn = lw.capture(0); jw.track = tw; jw.seq = 6; jw.label = "slot1";
                stall = true; stalled = 0;
                sw.write_turn(std::move(jw));
                for (int i = 0; i < 2000 && !stalled.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
                check(stalled.load() == 1, "whole capture: the writer is in it");
                check(sw.whole_on_its_way(tw.get()) == 6, "whole capture: on its way while the writer writes it");
                stall = false;
                sw.flush();
                check(tw->saved_tokens.load() == 3000 && sw.whole_on_its_way(tw.get()) == 0, "whole capture: landed, no longer on its way");
                fs::remove_all(ow.dir);
            }
            // a whole capture that lands after a later delta was dropped does not close the gap
            w = {}; d = {};
            w.turn = live5.capture(0); w.track = tr5; w.seq = 4; w.label = "slot1";
            sd.write_turn(std::move(w));
            live5.turn(3700, 3900, 9);
            d.turn = live5.capture(3700); d.track = tr5; d.seq = 5; d.base_seq = 4; d.label = "slot1";
            sd.write_turn(std::move(d));
            sd.cancel_turn(tr5.get(), "went on", true);
            sd.flush();
            check(tr5->saved_tokens.load() == 3700 && tr5->gapped.load(), "a later dropped capture keeps the gap open");
            fs::remove_all(o5.dir);
        }
        // a turn that rewrites part of what the file holds (the client sent the reply back in other words) is dropped, and
        // the next one only adds.  `keep`: what its capture leaves out - the file's length leaves the old reply's K/V in
        // it, TurnBases' answer does not
        for (const bool counted : {false, true}) {
            SessionDir::Options o6 = o2;
            o6.dir = (fs::path(o2.dir) / (counted ? "counted" : "length")).string();
            fs::create_directories(o6.dir);
            SessionDir sd(o6);
            sd.open();
            Live live6;
            auto tr6 = std::make_shared<SessionTurnTrack>();
            strata::program::TurnBases bases;
            const auto save = [&](uint64_t n, size_t unchanged, bool rebased) {
                SessionTurnJob j;
                j.turn = live6.capture(unchanged); j.track = tr6; j.seq = n; j.base_seq = n - 1; j.rebased = rebased; j.label = "slot2";
                sd.write_turn(std::move(j));
                bases.captured(n, (int64_t) live6.s.live.ids.size());
            };
            live6.turn(0, 3000, 11);
            save(1, 0, false);
            sd.flush();
            bases.wrote(2000);
            live6.turn(2000, 3400, 12);
            save(2, 2000, false);
            sd.cancel_turn(tr6.get(), "went on", true);
            bases.wrote(3400);
            live6.turn(3400, 3800, 13);
            const int64_t keep = counted ? bases.same_as(tr6->written_seq.load()) : tr6->saved_tokens.load();
            save(3, (size_t) keep, true);
            sd.flush();
            check(tr6->saved_tokens.load() == 3800 && file_is(tr6->path, live6.s) == counted,
                  "a dropped turn's rewrite is in the next save when it is counted, and only then");
            fs::remove_all(o6.dir);
        }
        {
            Live live2;
            live2.turn(0, 3000, 1);
            auto tr = std::make_shared<SessionTurnTrack>();
            SessionDir sd(o2);
            sd.open();
            // a whole capture waits out its delay - and the exit's flush lands it (durability at exit)
            SessionTurnJob j1;
            j1.turn = live2.capture(0); j1.track = tr; j1.seq = 1; j1.base_seq = 0; j1.label = "main";
            sd.write_turn(std::move(j1));
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            check(sd.files() == 0, "delay: a write-behind save is not written at once");
            sd.flush();
            check(sd.files() == 1 && tr->saved_tokens.load() == 3000, "delay: the exit's flush lands it");
            // a delta waits too; the conversation going on in place drops it (a whole capture would not be -
            // it births the file), the track is gapped, and the next capture re-bases on the file
            live2.turn(2900, 3400, 2);
            const SavedConversation turn2 = live2.s;
            SessionTurnJob j2;
            j2.turn = live2.capture(2900); j2.track = tr; j2.seq = 2; j2.base_seq = 1; j2.label = "main";
            sd.write_turn(std::move(j2));
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            check(sd.files() == 1 && tr->saved_tokens.load() == 3000, "delay: the delta is not written at once");
            sd.cancel_turn(tr.get(), "went on", true);
            check(tr->gapped.load(), "delay: the dropped save gaps the track");
            check(event_has("sess_event=turn_dropped") && event_has("sess_why=went on"), "the drop is noted");
            sd.flush();
            check(sd.files() == 1 && tr->saved_tokens.load() == 3000, "delay: the dropped save never lands");
            // the engine's re-base: the keep mask capped at min(what the capture knows unchanged, what the
            // file holds) - here the ids diverge at 2900 (the rewrite), so the cap does not bind and the mask
            // is the 2900 one; what lands is the delta onto the file's current commit, the written_seq check
            // not applying (base_seq 2 never landed - the dropped j2)
            SessionTurnJob j3;
            j3.turn = live2.capture(2900);
            j3.track = tr; j3.seq = 3; j3.base_seq = 2; j3.rebased = true; j3.label = "main";
            sd.write_turn(std::move(j3));
            sd.flush();
            check(sd.files() == 1 && tr->saved_tokens.load() == 3400 && !tr->gapped.load() &&
                  file_is(tr->path, turn2), "the re-based delta lands on the same file and closes the gap");
            // go-on does not drop a whole capture (it would force a whole recapture on the serve thread)
            SessionTurnJob j4;
            j4.turn = live2.capture(0); j4.track = tr; j4.seq = 4; j4.base_seq = 3; j4.label = "main";
            sd.write_turn(std::move(j4));
            sd.cancel_turn(tr.get(), "went on", true);
            sd.flush();
            check(tr->saved_tokens.load() == 3400 && !tr->gapped.load(), "go-on does not drop a whole capture");
            // a park drops every queued save of the track, whole included: the parked image is written behind
            // (TurnHold::reset_parked; a conversation that goes away UNparked lands its saves - land_turn, below)
            Live live3;
            live3.turn(0, 2000, 3);
            auto tr3 = std::make_shared<SessionTurnTrack>();
            SessionTurnJob j5;
            j5.turn = live3.capture(0); j5.track = tr3; j5.seq = 1; j5.base_seq = 0; j5.label = "slot3";
            sd.write_turn(std::move(j5));
            sd.cancel_turn(tr3.get(), "parked");
            sd.flush();
            check(sd.files() == 1 && tr3->gapped.load() && tr3->saved_tokens.load() == -1,
                  "a park drops the turn save's whole capture: its park's image stands for it");
            check(event_has("sess_why=parked"), "the park's drop is noted");
            // a slot taken by another conversation: persist_slot lands the queued save (land_turn) instead of
            // writing, so the handover's go-away that follows must leave it - the conversation's only copy (the
            // 0-reused next turns of the 1.3.7-rc8 Mac load: the save was skipped for it, then dropped)
            Live live4;
            live4.turn(0, 2500, 4);
            auto tr4 = std::make_shared<SessionTurnTrack>();
            SessionTurnJob j6;
            j6.turn = live4.capture(0); j6.track = tr4; j6.seq = 1; j6.base_seq = 0; j6.label = "slot0";
            sd.write_turn(std::move(j6));
            check(sd.land_turn(tr4), "land_turn: a queued save of the track -> true (no write of its own)");
            sd.cancel_turn(tr4.get(), "went away");
            for (int i = 0; i < 100 && tr4->saved_tokens.load() != 2500; ++i)   // (lands without the 60 s delay)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            check(!tr4->gapped.load() && tr4->saved_tokens.load() == 2500 && sd.files() == 2,
                  "land_turn: the handover's go-away leaves the landed save, written before its delay");
            // 1.3.7 handover (the rc8 rotation, 1,485 drops in 3 h on mangonel): conversation A's turn 1 landed,
            // its turn 2 a delta waiting out the delay, conversation B's save queued AHEAD of it.  Another
            // conversation takes A's slot: persist_slot sees the queued save, TurnHold::reset lands it (land_turn;
            // the old reset cancelled it as "went away" - nothing parked, nothing on disk, the next turn read from
            // 0).  A's delta lands at once onto its file; B keeps its delay (the write-behind's purpose).
            Live la, lb;
            la.turn(0, 4000, 5);
            auto ta = std::make_shared<SessionTurnTrack>();
            SessionTurnJob a1;
            a1.turn = la.capture(0); a1.track = ta; a1.seq = 1; a1.base_seq = 0; a1.label = "slot5";
            sd.write_turn(std::move(a1));
            sd.flush();
            check(ta->saved_tokens.load() == 4000, "handover: A's first turn is on disk");
            lb.turn(0, 1500, 6);
            auto tb = std::make_shared<SessionTurnTrack>();
            SessionTurnJob b1;
            b1.turn = lb.capture(0); b1.track = tb; b1.seq = 1; b1.base_seq = 0; b1.label = "slot6";
            sd.write_turn(std::move(b1));
            la.turn(4000, 5200, 5);   // A's second turn: its prompt and reply appended
            const SavedConversation a_turn2 = la.s;
            SessionTurnJob a2;
            a2.turn = la.capture(4000); a2.track = ta; a2.seq = 2; a2.base_seq = 1; a2.label = "slot5";
            check(a2.turn->delta(), "handover: A's second turn save is a delta");
            sd.write_turn(std::move(a2));
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            check(ta->saved_tokens.load() == 4000 && tb->saved_tokens.load() == -1, "handover: both saves wait out the delay");
            check(sd.land_turn(ta), "handover: A's queued save is found (persist_slot writes nothing of its own)");
            bool again = sd.land_turn(ta);   // (false while the writer has it in hand: then it lands)
            for (int i = 0; i < 500 && !again && ta->saved_tokens.load() != 5200; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(again || ta->saved_tokens.load() == 5200, "handover: the reset's second land_turn");
            sd.cancel_turn(ta.get(), "went away");   // (a later cancel - the old reset's - leaves a landed save)
            for (int i = 0; i < 200 && ta->saved_tokens.load() != 5200; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(ta->saved_tokens.load() == 5200 && !ta->gapped.load() && !ta->broken.load(),
                  "handover: A's delta lands now, before its delay, onto its file");
            check(file_is(ta->path, a_turn2), "handover: A's file holds its whole second turn");
            std::vector<int32_t> a_next = a_turn2.live.ids;   // (its third prompt: the conversation and more)
            for (int32_t i = 0; i < 300; ++i) a_next.push_back(9000 + i);
            check(sd.best_tokens(a_next, {}, false) == 5200,
                  "handover: A's next turn reuses all 5,200 tokens from the folder (not 0)");
            check(tb->saved_tokens.load() == -1, "handover: B, queued ahead of A, keeps its delay");
            check(heard("turn save (slot5) lands now: its place is taken"), "handover: the landing is logged");
            {
                std::lock_guard<std::mutex> g(said_mu);
                size_t n = 0;
                for (const auto& m : said) n += m.find("turn save (slot5) lands now") != std::string::npos;
                check(n == 1, "handover: logged once, though land_turn may run twice (persist_slot, then reset)");
            }
            check(!sd.land_turn(ta), "handover: nothing of A is queued any more");
            sd.flush();
            check(tb->saved_tokens.load() == 1500, "handover: B lands at its own time (here: the flush)");
            // RAM short (land_large_turns): the places with a large capture are written at once, in their order; a small one waits
            Live big, lesser;
            lesser.turn(0, 1500, 7);
            big.turn(0, 6000, 8);
            auto ts = std::make_shared<SessionTurnTrack>(), tl = std::make_shared<SessionTurnTrack>();
            SessionTurnJob s1, l1, l2;
            s1.turn = lesser.capture(0); s1.track = ts; s1.seq = 1; s1.base_seq = 0; s1.label = "slot7";
            l1.turn = big.capture(0); l1.track = tl; l1.seq = 1; l1.base_seq = 0; l1.label = "slot8";
            const size_t least = l1.turn->bytes();
            check(s1.turn->bytes() < least, "RAM short: the two captures differ in size");
            const std::weak_ptr<const strata::core::SessionLogTurn> cap = l1.turn;
            big.turn(6000, 6400, 8);
            const SavedConversation big2 = big.s;
            l2.turn = big.capture(6000); l2.track = tl; l2.seq = 2; l2.base_seq = 1; l2.label = "slot8";
            check(l2.turn->bytes() < least, "RAM short: the large one's next save is a small delta");
            sd.write_turn(std::move(s1));
            sd.write_turn(std::move(l1));
            sd.write_turn(std::move(l2));
            check(sd.land_large_turns(least + 1) == 0, "RAM short: none that large, nothing moves");
            check(sd.land_large_turns(least) == 2, "RAM short: the large capture and the delta behind it move up");
            for (int i = 0; i < 500 && tl->saved_tokens.load() != 6400; ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            check(tl->saved_tokens.load() == 6400 && !tl->gapped.load() && !tl->broken.load() && file_is(tl->path, big2),
                  "RAM short: both landed in order, before their delay");
            check(cap.expired(), "RAM short: the writer has let the capture go");
            check(ts->saved_tokens.load() == -1 && sd.land_large_turns(least) == 0, "RAM short: the small one still waits; a second call moves nothing");
            sd.flush();
            check(ts->saved_tokens.load() == 1500, "RAM short: the small one lands too, none is dropped");
        }
        {   // RAM short, then the place is taken: the save the writer has in hand is the conversation's copy already
            std::mutex m;
            std::condition_variable cv;
            bool in = false, go = false;
            SessionDir::Options ow = o2;
            ow.dir = (dir / "inhand").string();
            ow.turn_save_delay = std::chrono::seconds(100);
            ow.write_block = [&] { std::unique_lock<std::mutex> l(m); in = true; cv.notify_all(); cv.wait(l, [&] { return go; }); };
            SessionDir sw(ow);
            sw.open();
            Live a;
            a.turn(0, 6000, 9);
            const auto ids = a.s.live.ids;
            auto longer = ids;
            longer.push_back(1);
            auto ta = std::make_shared<SessionTurnTrack>();
            SessionTurnJob ja;
            ja.turn = a.capture(0); ja.track = ta; ja.seq = 1; ja.base_seq = 0; ja.label = "slot9";
            sw.write_turn(std::move(ja));
            check(sw.land_large_turns(1) == 1, "in hand: its save starts before its delay");
            {
                std::unique_lock<std::mutex> l(m);
                check(cv.wait_for(l, std::chrono::seconds(10), [&] { return in; }), "in hand: the writer is in it");
            }
            check(!sw.already_saved(ta, ids, {}, false), "in hand: it is no file yet");
            check(!sw.land_turn(ta), "in hand: nothing is queued");
            check(sw.land_turn(ta, &ids), "in hand: the running save holds these tokens: no second write");
            check(!sw.land_turn(ta, &longer), "in hand: it does not hold a longer conversation");
            check(!sw.land_turn(std::make_shared<SessionTurnTrack>(), &ids), "in hand: another place's save");
            { std::lock_guard<std::mutex> l(m); go = true; }
            cv.notify_all();
            sw.flush();
            check(!sw.land_turn(ta, &ids) && sw.already_saved(ta, ids, {}, false), "in hand: landed, it is the file");
        }
#ifndef _WIN32
        {   // ... and that save fails: its place asks again, hears "write it", and the conversation is not lost
            std::mutex m;
            std::condition_variable cv;
            bool in = false, go = false;
            SessionDir::Options ow = o2;
            ow.dir = (dir / "inhandfail").string();
            ow.turn_save_delay = std::chrono::seconds(100);
            ow.write_block = [&] { std::unique_lock<std::mutex> l(m); in = true; cv.notify_all(); cv.wait(l, [&] { return go; }); };
            SessionDir sw(ow);
            sw.open();
            Live a;
            a.turn(0, 6000, 9);
            const auto ids = a.s.live.ids;
            auto ta = std::make_shared<SessionTurnTrack>();
            SessionTurnJob ja;
            ja.turn = a.capture(0); ja.track = ta; ja.seq = 1; ja.base_seq = 0; ja.label = "slot9";
            sw.write_turn(std::move(ja));
            sw.land_large_turns(1);
            {
                std::unique_lock<std::mutex> l(m);
                check(cv.wait_for(l, std::chrono::seconds(10), [&] { return in; }), "in hand, fails: the writer is in it");
            }
            check(sw.land_turn(ta, &ids) && !sw.already_saved(ta, ids, {}, false), "in hand, fails: on its way, not saved");
            const auto was_sig = std::signal(SIGXFSZ, SIG_IGN);
            struct rlimit was;
            getrlimit(RLIMIT_FSIZE, &was);
            struct rlimit none = was;
            none.rlim_cur = 1;
            setrlimit(RLIMIT_FSIZE, &none);        // (as a full disk: the write fails)
            { std::lock_guard<std::mutex> l(m); go = true; }
            cv.notify_all();
            sw.flush();
            setrlimit(RLIMIT_FSIZE, &was);
            std::signal(SIGXFSZ, was_sig);
            check(ta->broken.load() && !sw.land_turn(ta, &ids) && !sw.already_saved(ta, ids, {}, false),
                  "in hand, fails: the next question is answered with \"write it\"");
        }
#endif
        {   // the minimum length: a shorter conversation is not saved at its turns
            SessionDir::Options o3 = o2;
            o3.dir = (dir / "mintok").string();
            o3.turn_save_delay = std::chrono::seconds(0);
            o3.turn_save_min_tokens = 3200;
            {
                std::lock_guard<std::mutex> g(ev_mu);
                events.clear();
            }
            SessionDir sd(o3);
            sd.open();
            Live l;
            l.turn(0, 3000, 4);
            auto tr = std::make_shared<SessionTurnTrack>();
            SessionTurnJob j;
            j.turn = l.capture(0); j.track = tr; j.seq = 1; j.base_seq = 0; j.label = "main";
            sd.write_turn(std::move(j));
            sd.flush();
            check(sd.files() == 0 && tr->gapped.load() && event_has("sess_why=min tokens"),
                  "min tokens: the shorter conversation is not saved, the track gapped");
            l.turn(0, 3400, 4);
            SessionTurnJob j2;
            j2.turn = l.capture(0); j2.track = tr; j2.seq = 2; j2.base_seq = 1; j2.label = "main";
            sd.write_turn(std::move(j2));
            sd.flush();
            check(sd.files() == 1 && tr->saved_tokens.load() == 3400, "min tokens: the longer turn is saved");
        }
        {   // the day's write budget: the oldest queued save dropped first when it is spent, then refusals
            SessionDir::Options o4 = o2;
            o4.dir = (dir / "budget").string();
            o4.turn_save_delay = std::chrono::seconds(0);
            o4.write_budget_bytes = 1;   // (any landed write spends it)
            {
                std::lock_guard<std::mutex> g(ev_mu);
                events.clear();
            }
            SessionDir sd(o4);
            sd.open();
            Live l;
            l.turn(0, 3000, 5);
            auto tr = std::make_shared<SessionTurnTrack>();
            SessionTurnJob j1;
            j1.turn = l.capture(0); j1.track = tr; j1.seq = 1; j1.base_seq = 0; j1.label = "main";
            sd.write_turn(std::move(j1));
            // (the next one is queued before the first lands: the writer drops the oldest when the budget runs out)
            l.turn(2900, 3400, 6);
            SessionTurnJob j2;
            j2.turn = l.capture(2900); j2.track = tr; j2.seq = 2; j2.base_seq = 1; j2.label = "main";
            sd.write_turn(std::move(j2));
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            check(sd.files() == 1 && tr->saved_tokens.load() == 3000 && tr->gapped.load(),
                  "budget: the first save lands, the queued one is dropped and the track gapped");
            check(event_has("sess_why=budget"), "the drop is noted");
            SessionTurnJob j3;
            j3.turn = l.capture(0); j3.track = tr; j3.seq = 3; j3.base_seq = 2; j3.label = "main";
            sd.write_turn(std::move(j3));
            sd.flush();
            check(sd.files() == 1 && tr->saved_tokens.load() == 3000, "budget: the next save is refused");
        }
        {   // the switches read from the environment (the manager sets them, not the code)
            setenv("SAGUARO_TURN_SAVE_MIN_TOKENS", "3200", 1);
            setenv("SAGUARO_TURN_SAVE_DELAY_S", "60", 1);
            setenv("SAGUARO_WRITE_BUDGET_GIB", "0", 1);
            SessionDir::Options o5 = so;
            o5.dir = (dir / "env").string();
            o5.event = [&](const std::string& e) { std::lock_guard<std::mutex> g(ev_mu); events.push_back(e); };
            {
                std::lock_guard<std::mutex> g(ev_mu);
                events.clear();
            }
            SessionDir sd(o5);
            sd.open();
            Live l;
            l.turn(0, 3000, 7);
            auto tr = std::make_shared<SessionTurnTrack>();
            SessionTurnJob j;
            j.turn = l.capture(0); j.track = tr; j.seq = 1; j.base_seq = 0; j.label = "main";
            sd.write_turn(std::move(j));
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            check(sd.files() == 0, "env: SAGUARO_TURN_SAVE_DELAY_S=60 delays the save");
            sd.cancel_turn(tr.get(), "went away");
            l.turn(0, 1000, 8);
            SessionTurnJob j2;
            j2.turn = l.capture(0); j2.track = tr; j2.seq = 2; j2.base_seq = 1; j2.label = "main";
            sd.write_turn(std::move(j2));   // (1000 < 3200: refused at queue time)
            sd.flush();
            check(sd.files() == 0 && tr->gapped.load() && event_has("sess_why=min tokens"),
                  "env: SAGUARO_TURN_SAVE_MIN_TOKENS=3200 refuses the shorter turn");
        }
    }
    {   // #49 reproduction (pre-merge, on the code as it stands): a turn that rewrites part of what the file
        // holds is dropped, the next turn only adds.  The keep mask is computed exactly as turn_capture does
        // (generate.cpp: `lim` from the last capture's tokens, `dirty` since it, and the landed save when
        // gapped; then ids equality against the last CAPTURE, not against the file).  After the dropped
        // capture, dirty and the ids describe that capture, so a rewrite below the landed save is not
        // captured again and the file keeps the old reply's K/V under the new tokens.
        unsetenv("SAGUARO_TURN_SAVE_MIN_TOKENS"); unsetenv("SAGUARO_TURN_SAVE_DELAY_S"); unsetenv("SAGUARO_WRITE_BUDGET_GIB");
        SessionDir::Options o49 = so;
        o49.dir = (dir / "pr49-repro").string();
        o49.turn_save_delay = std::chrono::seconds(60);
        fs::create_directories(o49.dir);
        SessionDir sd(o49);
        sd.open();
        Live live49;
        auto tr49 = std::make_shared<SessionTurnTrack>();
        std::vector<int32_t> cap_ids;   // TurnHold::ids: the last capture's tokens
        int64_t cap_tokens = -1, dirty = INT64_MAX;   // TurnHold::tokens, ::dirty
        strata::program::TurnBases bases49;   // TurnHold::bases (PR-49): what still stands of each capture
        auto begin49 = [&](int64_t at) { dirty = std::min(dirty, at); bases49.wrote(at); };
        auto keep49 = [&](const std::vector<int32_t>& next) {
            int64_t lim = std::min<int64_t>({cap_tokens, dirty, (int64_t) cap_ids.size(), (int64_t) next.size()});
            bool rebase49 = false;
            if (tr49->gapped.load()) {   // turn_capture's merged rule
                const int64_t landed = tr49->saved_tokens.load();
                const uint64_t base = landed >= 0 ? tr49->written_seq.load() : sd.whole_on_its_way(tr49.get());
                const int64_t stands = base > 0 ? bases49.same_as(base) : -1;
                if (stands < 0) return (int64_t) 0;   // whole again
                lim = std::min(lim, landed >= 0 ? std::min(landed, stands) : stands);
                rebase49 = true;
                bases49.settle(base);
            }
            int64_t same = 0;
            while (same < lim && cap_ids[(size_t) same] == next[(size_t) same]) ++same;
            return same;
        };
        auto queue49 = [&](size_t unchanged, uint64_t n, bool rebase) {
            SessionTurnJob j;
            j.turn = live49.capture(unchanged); j.track = tr49; j.seq = n; j.base_seq = n - 1;
            j.rebased = rebase; j.label = "main";
            sd.write_turn(std::move(j));
            cap_ids = live49.s.live.ids; cap_tokens = (int64_t) cap_ids.size(); dirty = INT64_MAX;
            bases49.settle(tr49->written_seq.load());
            bases49.captured(n, cap_tokens);
        };
        live49.turn(0, 3000, 11);
        queue49(0, 1, false);
        sd.flush();
        check(sd.files() == 1 && tr49->saved_tokens.load() == 3000, "pr49 repro: first turn landed");
        begin49(2000);   // the client sent the reply back in other words
        live49.turn(2000, 3400, 12);
        queue49((size_t) keep49(live49.s.live.ids), 2, false);
        sd.cancel_turn(tr49.get(), "went on", true);   // the write-behind delta is dropped
        check(tr49->gapped.load() && tr49->saved_tokens.load() == 3000, "pr49 repro: dropped turn gaps the track at 3000");
        begin49(3400);   // the next turn only adds
        live49.turn(3400, 3800, 13);
        const int64_t keep = keep49(live49.s.live.ids);
        check(keep == 2000, "pr49 repro: the merged rule keeps 2000 (what the landed capture still stands at)");
        queue49((size_t) keep, 3, true);
        sd.flush();
        check(tr49->saved_tokens.load() == 3800 && file_is(tr49->path, live49.s),
              "pr49 repro: the file holds the rewritten turn's K/V, not the dropped reply's");
        fs::remove_all(o49.dir);
    }
    {   // PLAN-slot-picture-saves: a batch slot's picture conversation is saved with its pictures' keys (the exit
        // save writes it as it writes any other), and after a restart it comes back only through the hash-checked
        // restore: the same picture's follow-up reuses it, another picture with the same placeholder tokens does
        // not, and neither does a token-only lookup (two different pictures share those tokens).  The env block
        // above leaks MIN_TOKENS/DELAY_S and the SessionDir ctor re-reads env at construction, so this block puts
        // them back to their defaults (the production path a slot's picture conversation takes)
        setenv("SAGUARO_TURN_SAVE_MIN_TOKENS", "0", 1);
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "0", 1);
        const fs::path d = dir / "picture";
        fs::create_directories(d);
        SessionDir::Options o2 = so;
        o2.dir = d.string();
        Live pic;
        pic.turn(0, 2000, 21);
        const int64_t pad_at = 1500;
        // the placeholder tokens ride the live state AND its checkpoint (the checkpoint is the same conversation going
        // on), so a different picture's lookup is refused by its key alone - tokens and all matching - not by a token
        // mismatch; that is the case the fix turns on (two pictures share these tokens, only the hash tells them apart)
        for (int64_t i = pad_at; i < pad_at + 64; ++i) {
            pic.s.live.ids[(size_t) i] = 151655;             // <|image_pad|>
            pic.s.checkpoints[0].ids[(size_t) i] = 151655;
        }
        const ConversationImageKey key{pad_at, 0x9e3779b97f4a7c15ull};   // the picture: its grid and its embeddings' hash
        pic.s.live.imgs = {key};
        for (ConversationCheckpoint& c : pic.s.checkpoints) c.imgs = pic.s.live.imgs;
        {
            SessionDir sd(o2);
            sd.open();
            auto tr = std::make_shared<SessionTurnTrack>();
            SessionTurnJob j;
            j.turn = pic.capture(0); j.track = tr; j.seq = 1; j.base_seq = 0; j.label = "slot1";
            sd.write_turn(std::move(j));
            sd.flush();
            check(sd.files() == 1 && tr->saved_tokens.load() == 2000,
                  "the slot's picture conversation is saved at its turn, its pictures' keys with it");
        }
        {   // the restart: the follow-ups of the same picture and of another one
            SessionDir sd(o2);
            sd.open();
            std::vector<int32_t> next = pic.s.live.ids;
            next.push_back(7);   // the follow-up's first new token
            int64_t t = 0;
            auto same = sd.fetch(next, {key}, false, 0, t);
            check(same && t == 2000 && same->live.ids == pic.s.live.ids && same->live.imgs == pic.s.live.imgs,
                  "the same picture's conversation is restored after the restart, its keys matching");
            const ConversationImageKey other{pad_at, 0xd6e8f8b9a4c2e91dull};   // the same tokens, another picture
            t = 0;
            check(!sd.fetch(next, {other}, false, 0, t),
                  "another picture with the same placeholder tokens is NOT reused");
            t = 0;
            check(!sd.fetch(next, {}, false, 0, t),
                  "a token-only lookup does not match the picture conversation either");
        }
    }
    {   // turn-save-commit-miss: a park's image is written behind the place's track (the serve loop's
        // elastic-idle handoff - park_body's RAM-floor path - hands a live conversation's whole image to the
        // writer while the place's track lives on).  The whole write extends the conversation's appending
        // file, so the commit the track names is no longer the file's: the track takes the file's new commit
        // (session_dir.cpp's writer), and the conversation's next delta turn save lands on it instead of
        // being refused "the file is not at the commit this turn continues".  The fake sequence, no engine:
        // turn 1's save, the handoff's image write, a continuing turn's delta.
        Live hand;
        hand.turn(0, 3000, 1);
        auto htrack = std::make_shared<SessionTurnTrack>();
        SessionDir::Options o2 = so;
        o2.dir = (dir / "handoff").string();
        {
            SessionDir sd(o2);
            sd.open();
            SessionTurnJob j1;
            j1.turn = hand.capture(0); j1.track = htrack; j1.seq = 1; j1.base_seq = 0; j1.label = "main";
            sd.write_turn(std::move(j1));
            sd.flush();
            check(sd.files() == 1 && htrack->saved_tokens.load() == 3000 && !htrack->broken.load(),
                  "handoff: the conversation's first turn is on disk");
            const uint64_t commit1 = htrack->commit.load();
            // the conversation goes on (its turn save never queued - the handoff's persist_slot lands queued
            // ones first, land_turn), and its whole image is handed to the writer instead
            hand.turn(3000, 3400, 2);
            const SavedConversation turn2 = hand.s;
            sd.write(std::make_shared<SavedConversation>(turn2));
            sd.flush();
            check(sd.files() == 1 && file_is(htrack->path, turn2), "handoff: the image extends the same file");
            check(htrack->commit.load() != commit1 && htrack->saved_tokens.load() == 3400,
                  "handoff: the track took the file's new commit");
            // the conversation comes back and turns on: its save is a delta onto the file's current commit
            hand.turn(3300, 3600, 3);
            const SavedConversation turn3 = hand.s;
            SessionTurnJob j2;
            j2.turn = hand.capture(3300); j2.track = htrack; j2.seq = 2; j2.base_seq = 1; j2.label = "main";
            check(j2.turn->delta(), "handoff: the continuing turn's save is a delta");
            sd.write_turn(std::move(j2));
            sd.flush();
            check(!htrack->broken.load() && sd.files() == 1 && file_is(htrack->path, turn3),
                  "handoff: the delta lands on the extended file - no miss, no second file");
            check(!heard("the file is not at the commit this turn continues"), "handoff: no turn save failed");
        }
    }
    {   // a conversation read back from its file goes on saving onto it: a delta, not a whole capture
        Live l;
        l.turn(0, 3000, 81);
        SessionDir::Options o2 = so;
        o2.dir = (dir / "follow").string();
        {
            SessionDir sd(o2);
            sd.open();
            SessionTurnJob j1;
            j1.turn = l.capture(0); j1.track = std::make_shared<SessionTurnTrack>(); j1.seq = 1; j1.base_seq = 0; j1.label = "slot0";
            sd.write_turn(std::move(j1));
            sd.flush();
        }
        SessionDir sd(o2);   // (another run: nothing but the file is left)
        sd.open();
        std::vector<int32_t> next = l.s.live.ids;
        next.push_back(7);
        int64_t got = 0;
        auto im = sd.fetch(next, {}, l.s.cvec, 0, got);
        check(im && got == 3000 && !im->file.empty() && im->file_commit != 0, "follow: the read names its file and commit");
        if (im) {
            check(!sd.follow(im->file + "x", im->file_commit, got) && !sd.follow(im->file, 0, got), "follow: no such file, no track");
            auto a = sd.follow(im->file, im->file_commit, got);
            auto b = sd.follow(im->file, im->file_commit, got);   // (two places took the same conversation)
            Live other = l;
            l.turn(3000, 3400, 82);
            other.turn(3000, 3600, 83);
            auto save = [&](Live& x, const std::shared_ptr<SessionTurnTrack>& tr, int64_t unchanged, uint64_t seq, const char* label) {
                SessionTurnJob j;
                j.turn = x.capture(unchanged); j.track = tr; j.seq = seq; j.base_seq = seq - 1; j.label = label;
                const bool delta = j.turn->delta();
                sd.write_turn(std::move(j));
                sd.flush();
                return delta;
            };
            check(save(l, a, 3000, 2, "slot1"), "follow: the first save after the read is a delta");
            check(sd.files() == 1 && !a->broken.load() && !a->followed.load() && a->path == im->file &&
                  a->saved_tokens.load() == 3400 && file_is(a->path, l.s), "follow: it lands on the file, whole when read back");
            check(b->broken.load(), "follow: the file moved on, the other place's track is broken");
            save(other, b, 3000, 2, "slot2");
            check(sd.files() == 1 && file_is(a->path, l.s), "follow: its delta is refused, the file untouched");
            auto b2 = std::make_shared<SessionTurnTrack>();
            save(other, b2, 0, 1, "slot2");
            check(sd.files() == 2 && file_is(b2->path, other.s) && file_is(a->path, l.s), "follow: its whole save gets a file of its own");
            l.turn(3400, 3500, 84);
            check(save(l, a, 3400, 3, "slot1") && !a->broken.load() && file_is(a->path, l.s), "follow: the next turn is a delta too");
        }
    }
    {   // a resume that arrives while its turn save is still on its way to the file (the P40, 12-22: a prompt read
        // paused at 26,624 tokens was asked for 64 ms before its save landed, found nothing and read from 0)
        using TurnWait = SessionDir::TurnWait;
        using std::chrono::milliseconds;
        SessionDir::Options o2 = so;
        o2.dir = (dir / "resume-race").string();
        auto queue = [](SessionDir& sd, const Live& l, std::shared_ptr<SessionTurnTrack> tr, uint64_t n, size_t unchanged) {
            SessionTurnJob j;
            j.turn = l.capture(unchanged); j.track = std::move(tr); j.seq = n; j.base_seq = n - 1; j.label = "slot0";
            sd.write_turn(std::move(j));
        };
        auto longer = [](const Live& l) {   // the whole prompt whose read was cut: what was read and more
            std::vector<int32_t> ids = l.s.live.ids;
            for (int32_t i = 0; i < 500; ++i) ids.push_back(700000 + i);
            return ids;
        };
        auto until_stalled = [&] { while (!stalled.load()) std::this_thread::sleep_for(milliseconds(1)); };
        auto nap = [] { std::this_thread::sleep_for(milliseconds(1)); return true; };
        Live cut;
        cut.turn(0, 3000, 31);
        const std::vector<int32_t> whole = longer(cut);
        auto tr = std::make_shared<SessionTurnTrack>();
        SessionDir sd(o2);
        sd.open();
        stalled = 0; stall = true;
        queue(sd, cut, tr, 1, 0);
        until_stalled();
        check(sd.best_tokens(whole, {}, false) == 0, "resume race: a save being written is in no index");
        int steps = 0;
        bool allowed = false;
        const TurnWait landed = sd.wait_turn_save(whole, {}, false, 0, milliseconds(20000), [&] {
            allowed = allowed || progress().allow_until_ms.load() > 0;
            (void) sd.files();   // (the folder's lock is free: the caller's windows go on, whatever they ask of it)
            if (++steps == 5) stall = false;
            return nap();
        });
        check(landed == TurnWait::over && steps >= 5, "resume race: the request waits for the save, its own work going on");
        check(allowed && progress().allow_until_ms.load() == 0, "resume race: the watchdog's allowance, for the wait only");
        int64_t t = 0;
        auto got = sd.fetch(whole, {}, false, 0, t);
        check(got && t == 3000 && same(cut.s, *got), "resume race: it continues from every token that was read");
        check(heard("it landed"), "resume race: the wait is logged");
        auto never = [&] { check(false, "resume race: nothing to wait for"); return false; };
        check(sd.wait_turn_save(whole, {}, false, 0, milliseconds(20000), never) == TurnWait::none,
              "resume race: a landed save is not waited for");

        // two saves of it, the newer (a delta onto the same file) queued behind the running one: the deepest is waited for
        cut.turn(3000, 3600, 31);
        stalled = 0; stall = true;
        queue(sd, cut, tr, 2, 3000);
        until_stalled();
        cut.turn(3600, 4000, 31);
        queue(sd, cut, tr, 3, 3600);
        const std::vector<int32_t> more = longer(cut);
        Live other;
        other.turn(0, 2000, 77);
        check(sd.wait_turn_save(longer(other), {}, false, 0, milliseconds(20000), never) == TurnWait::none &&
                  sd.wait_turn_save(more, {}, false, 4000, milliseconds(20000), never) == TurnWait::none,
              "resume race: another conversation, or one a slot holds as deep, does not wait");
        const auto t0 = std::chrono::steady_clock::now();
        check(sd.wait_turn_save(more, {}, false, 0, milliseconds(60), nap) == TurnWait::gave_up &&
                  std::chrono::steady_clock::now() - t0 < milliseconds(5000),
              "resume race: a save that does not land is given up at the limit");
        steps = 0;
        check(sd.wait_turn_save(more, {}, false, 0, milliseconds(20000), [&] { return ++steps < 3; }) == TurnWait::gave_up &&
                  steps == 3, "resume race: the client left (or the engine quits): the wait ends at once");
        check(sd.wait_turn_save(more, {}, false, 0, milliseconds(20000), [&] { stall = false; return nap(); }) == TurnWait::over,
              "resume race: the superseded save and the newer one are waited out");
        got = sd.fetch(more, {}, false, 0, t);
        check(got && t == 4000 && same(cut.s, *got) && sd.files() == 1, "resume race: the newer save is what it continues");

        // given up while its newer save is queued behind another conversation's write: the file it has is still read
        cut.turn(4000, 4200, 31);
        Live big;
        big.turn(0, 2500, 91);
        stalled = 0; stall = true;
        queue(sd, big, std::make_shared<SessionTurnTrack>(), 1, 0);
        until_stalled();
        queue(sd, cut, tr, 4, 4000);
        const std::vector<int32_t> late_ids = longer(cut);
        check(sd.wait_turn_save(late_ids, {}, false, 0, milliseconds(60), nap) == TurnWait::gave_up,
              "resume race: a save queued behind another conversation's is given up at the limit");
        got = sd.fetch(late_ids, {}, false, 0, t, nullptr, true);
        check(got && t == 4000, "resume race: given up, it continues from the file that is there");
        stall = false;
        sd.flush();
        got = sd.fetch(late_ids, {}, false, 0, t);
        check(got && t == 4200 && same(cut.s, *got), "resume race: the save given up on still lands");

        // given up while its own file is being written to: that file is passed over at once, not waited for
        cut.turn(4200, 4300, 31);
        stalled = 0; stall = true;
        queue(sd, cut, tr, 5, 4200);
        until_stalled();
        {
            std::atomic<bool> back{false};
            std::thread free_it([&] {   // (without landed_only the fetch would wait for ever: the test fails, not hangs)
                for (int i = 0; i < 5000 && !back.load(); ++i) std::this_thread::sleep_for(milliseconds(1));
                stall = false;
            });
            got = sd.fetch(longer(cut), {}, false, 0, t, nullptr, true);
            check(!got && stall.load(), "resume race: given up, a file being written to is not waited for");
            back = true;
            free_it.join();
        }
        sd.flush();

        // the save is lost on the way (the exit's drop: the queued one goes, the running one stops at its next block)
        cut.turn(4300, 4400, 31);
        stalled = 0; stall = true;
        queue(sd, cut, tr, 6, 4300);
        until_stalled();
        cut.turn(4400, 4800, 31);
        queue(sd, cut, tr, 7, 4400);
        check(sd.wait_turn_save(longer(cut), {}, false, 0, milliseconds(20000), [&] {
                  if (stall.exchange(false)) sd.drop_queued();
                  return nap();
              }) == TurnWait::over && heard("it did not land"), "resume race: a dropped save ends the wait");
        check(sd.best_tokens(longer(cut), {}, false) == 4300, "resume race: ... at what the file still holds");
    }
    {   // the same with a save the disk refuses, and with one still waiting out its delay
        using TurnWait = SessionDir::TurnWait;
        Live l;
        l.turn(0, 3000, 41);
        std::vector<int32_t> next = l.s.live.ids;
        next.push_back(7);
        SessionDir::Options full = so;
        full.dir = (dir / "resume-fails").string();
        full.min_free_bytes = 1ull << 62;   // (no disk has it: every write fails)
        Live first;
        first.turn(0, 1000, 42);
        auto put = [](SessionDir& sd, const Live& x) {
            SessionTurnJob j;
            j.turn = x.capture(0); j.track = std::make_shared<SessionTurnTrack>(); j.seq = 1; j.label = "slot0";
            sd.write_turn(std::move(j));
        };
        {
            SessionDir sd(full);
            sd.open();
            put(sd, first);
            put(sd, l);
            const TurnWait w = sd.wait_turn_save(next, {}, false, 0, std::chrono::milliseconds(20000), [] {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                return true;
            });
            int64_t t = 0;
            check(w != TurnWait::gave_up && !sd.fetch(next, {}, false, 0, t), "resume race: a failed save ends the wait; the prompt is read");
        }
        SessionDir::Options late = so;
        late.dir = (dir / "resume-delay").string();
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "60", 1);   // (the folder's constructor reads it over the option)
        SessionDir sd(late);
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "0", 1);
        sd.open();
        put(sd, l);
        check(sd.wait_turn_save(next, {}, false, 0, std::chrono::milliseconds(20000), [] { return false; }) == TurnWait::none,
              "resume race: a save waiting out its delay is not waited for (its place still holds the conversation)");
    }
    {   // save-race-followups (a): turn_save_ahead - wait_turn_save's look WITHOUT the waiting: the
        // serve loop checks it per request per turn (the wait for the save is the request's state, not
        // a block of the loop), and the admission's wait ends when this says nothing is on its way
        Live l;
        l.turn(0, 3000, 51);
        std::vector<int32_t> next = l.s.live.ids;
        next.push_back(7);
        SessionDir::Options o2 = so;
        o2.dir = (dir / "ahead").string();
        SessionDir sd(o2);
        sd.open();
        auto tr = std::make_shared<SessionTurnTrack>();
        check(sd.turn_save_ahead(next, {}, false, 0) == 0, "ahead: nothing in flight, nothing to wait for");
        // a save on its way (the writer stalled inside it): its depth is what a continuing request waits for
        stalled = 0;
        stall = true;
        SessionTurnJob j;
        j.turn = l.capture(0); j.track = tr; j.seq = 1; j.base_seq = 0; j.label = "main";
        sd.write_turn(std::move(j));
        for (int i = 0; i < 2000 && !stalled.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(stalled.load() == 1, "ahead: the save runs in the background");
        check(sd.turn_save_ahead(next, {}, false, 0) == 3000, "ahead: a save being written is what the request waits for");
        check(sd.turn_save_ahead(next, {}, false, 3000) == 0, "ahead: a save no deeper than what is held is not waited for");
        std::vector<int32_t> other = l.s.live.ids;
        other[0] ^= 1;   // (a conversation this save does not continue)
        check(sd.turn_save_ahead(other, {}, false, 0) == 0, "ahead: ids the save does not continue are not waited for");
        stall = false;   // (the save above lands; the block below's folder must not stall in its destructor)
        // a save still waiting out its delay is not waited for either (its place still holds the
        // conversation).  (the folder's constructor reads the env over the option, as the
        // resume-delay block above: the delay comes from the env)
        SessionDir::Options o3 = so;
        o3.dir = (dir / "ahead-delay").string();
        o3.turn_save_delay = std::chrono::seconds(60);
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "60", 1);
        {
            SessionDir sd3(o3);
            sd3.open();
            auto tr3 = std::make_shared<SessionTurnTrack>();
            SessionTurnJob j3;
            j3.turn = l.capture(0); j3.track = tr3; j3.seq = 1; j3.base_seq = 0; j3.label = "main";
            sd3.write_turn(std::move(j3));
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            check(sd3.turn_save_ahead(next, {}, false, 0) == 0, "ahead: a save waiting out its delay is not waited for");
        }
        setenv("SAGUARO_TURN_SAVE_DELAY_S", "0", 1);
        // the save lands: the folder holds it, nothing to wait for any more
        stall = false;
        sd.flush();
        check(sd.turn_save_ahead(next, {}, false, 0) == 0, "ahead: a landed save is in the folder, not waited for");
        check(sd.best_tokens(next, {}, false) == 3000, "ahead: ... and the folder continues the prompt");
    }
    {   // save-race-followups (b): a pre-read (the reader pool's fetch_run) must not make the writer
        // drop a queued delta (REPORT-save-race-read finding 4): the delta's file is being read (its
        // entry is loading) when the writer reaches the delta - the writer waits for the read and the
        // delta lands on it, instead of "its file is gone or in use", the track broken and the
        // request's wait ending "it did not land"
        Live l;
        l.turn(0, 3000, 61);
        auto tr = std::make_shared<SessionTurnTrack>();
        SessionDir::Options o2 = so;
        o2.dir = (dir / "preread-delta").string();
        o2.fetch_threads = 1;
        std::atomic<bool> reading{false}, gate{false};
        o2.read_block = [&](const std::string&, bool begin) {
            if (begin) {
                reading = true;
                for (int i = 0; i < 10000 && !gate.load(); ++i)   // the read holds the file (its entry stays loading)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        };
        SessionDir sd(o2);
        sd.open();
        // turn 1 lands: the file exists
        SessionTurnJob j1;
        j1.turn = l.capture(0); j1.track = tr; j1.seq = 1; j1.base_seq = 0; j1.label = "slot0";
        sd.write_turn(std::move(j1));
        sd.flush();
        check(sd.files() == 1 && tr->saved_tokens.load() == 3000, "preread delta: the first turn is on disk");
        // the conversation goes on; its delta is queued (due) while the writer is stalled inside
        // another conversation's parked write
        l.turn(2900, 3400, 61);
        const SavedConversation turn2 = l.s;
        Live other;
        other.turn(0, 1500, 62);
        sd.write(std::make_shared<SavedConversation>(other.s));   // queued behind write_delay
        stalled = 0;
        stall = true;
        sd.expedite();   // the parked write starts now: the writer stalls inside it
        for (int i = 0; i < 2000 && !stalled.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(stalled.load() == 1, "preread delta: the writer is stalled inside the parked write");
        SessionTurnJob j2;
        j2.turn = l.capture(2900); j2.track = tr; j2.seq = 2; j2.base_seq = 1; j2.label = "slot0";
        check(j2.turn->delta(), "preread delta: the second turn's save is a delta");
        sd.write_turn(std::move(j2));   // due (no delay), queued behind the stalled write
        // the request's pre-read of the conversation's file starts: the reader pool marks it loading
        std::vector<int32_t> next = turn2.live.ids;
        auto jf = sd.submit_fetch(next, false);
        for (int i = 0; i < 2000 && !reading.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(reading.load(), "preread delta: the pre-read holds the file");
        // the writer reaches the delta while the file is read: it must wait for the read, not drop it
        stall = false;   // the parked write finishes; the writer takes the delta
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        check(!tr->broken.load() && tr->saved_tokens.load() == 3000,
              "preread delta: the delta is not dropped while its file is read");
        check(!heard("skipped: its file is gone or in use"), "preread delta: no drop is said");
        gate = true;     // the read finishes: the delta lands on the file
        jf->wait();
        sd.flush();
        check(!tr->broken.load() && tr->saved_tokens.load() == 3400 && sd.files() == 2 && file_is(tr->path, turn2),
              "preread delta: the delta waits for the read and lands on the same file");
        check(jf->image && jf->image->live.ids.size() == 3000,
              "preread delta: the pre-read carries what the file held when it was read");
    }
    {   // save-race-followups (c): the main context's GEN path's wait, at the shape it now runs -
        // a new conversation's first save on its way (no file exists yet: best_tokens is 0, the
        // prompt would read from 0 while its own save lands behind it).  The request waits for the
        // save and continues from it; given up (the limit passes with the save still on its way),
        // nothing is on disk yet and the prompt is read - the save still lands behind it.
        Live l;
        l.turn(0, 2000, 71);
        std::vector<int32_t> next = l.s.live.ids;
        next.push_back(7);
        SessionDir::Options o2 = so;
        o2.dir = (dir / "gen-first-save").string();
        SessionDir sd(o2);
        sd.open();
        auto tr = std::make_shared<SessionTurnTrack>();
        stalled = 0;
        stall = true;
        SessionTurnJob j;
        j.turn = l.capture(0); j.track = tr; j.seq = 1; j.base_seq = 0; j.label = "main";
        sd.write_turn(std::move(j));
        for (int i = 0; i < 2000 && !stalled.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(sd.files() == 0, "gen first save: the first save's file does not exist yet");
        int64_t t = 0;
        check(!sd.fetch(next, {}, false, 0, t), "gen first save: a fetch before it lands finds nothing");
        check(sd.wait_turn_save(next, {}, false, 0, std::chrono::milliseconds(20000), [&] {
                  if (stall.exchange(false)) return true;   // (the save lands on the first step)
                  std::this_thread::sleep_for(std::chrono::milliseconds(1));
                  return true;
              }) == SessionDir::TurnWait::over, "gen first save: the request waits for the save");
        stall = false;
        sd.flush();
        auto got = sd.fetch(next, {}, false, 0, t);
        check(got && t == 2000 && same(l.s, *got), "gen first save: it continues from every token the save holds");
        // given up: the limit passes with the save still on its way
        Live l2;
        l2.turn(0, 2500, 72);
        std::vector<int32_t> next2 = l2.s.live.ids;
        next2.push_back(7);
        stalled = 0;
        stall = true;
        SessionTurnJob j2;
        j2.turn = l2.capture(0); j2.track = std::make_shared<SessionTurnTrack>(); j2.seq = 1; j2.base_seq = 0;
        j2.label = "main";
        sd.write_turn(std::move(j2));
        for (int i = 0; i < 2000 && !stalled.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(sd.wait_turn_save(next2, {}, false, 0, std::chrono::milliseconds(60), [] {
                  std::this_thread::sleep_for(std::chrono::milliseconds(1));
                  return true;
              }) == SessionDir::TurnWait::gave_up, "gen first save: the limit passes, the request gives up");
        t = 0;
        check(!sd.fetch(next2, {}, false, 0, t, nullptr, true),
              "gen first save: given up, nothing is on disk yet - the prompt is read");
        stall = false;
        sd.flush();
        got = sd.fetch(next2, {}, false, 0, t);
        check(got && t == 2500, "gen first save: the save given up on still lands");
    }
    fs::remove_all(dir);
    std::printf("turn_save_test: %d checks passed\n", checks);
    return 0;
}
