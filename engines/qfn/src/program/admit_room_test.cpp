// admit_room.hpp: a request within the context is refused for memory only when nothing can make room.  The machine is
// the one of the 12-25 refusals: 32 GB RAM (4 GiB kept free for the system), two slots, one K/V copy of 10,560 bytes a
// cell that grows in steps of 32,768 cells, turn saves that hold their RAM until they are written.
// The server's side is qfn_engine.py's _leave_slot: a refusal is tried again 2 s later, the third in a row that says
// nothing can give ends the request.
#include "admit_room.hpp"
#include "slot_saves.hpp"
#include "slot_fit_card.hpp"
#include "saguaro_qfn/program/host_give_wait.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ar = strata::program::admit_room;

static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

constexpr double kGiB = 1073741824.0;
constexpr int64_t kStep = 32768;
constexpr double kReserve = 4.0;
double gib(int64_t cells) { return (double) cells * 10560.0 / kGiB; }
int64_t steps(int64_t cells) { return (cells + kStep - 1) / kStep * kStep; }

struct Slot {
    int64_t tokens = 0, pinned = kStep;   // what it holds, the cells its host copy backs
    double vram_mib = 0;                  // what it holds of the card's slot budget
    bool active = false, queued = false, saved = false;
    double t0 = 0;
    bool unsavable = false;               // its save fails (a full disk, no room for a copy)
    bool disk_only = false;               // no room for its copy: only a direct write saves it
    double asks_for_s = 0;                // its own refused request asks again: kept that long
};
struct Save { double bytes; double due_s; int slot; bool in_hand = false, fails = false; };   // a turn save: due_s from now

struct Machine {
    double avail = 0;                     // MemAvailable, GiB
    double budget_mib = 1e9;              // the card's free slot budget (the expert cache at its minimum)
    double write_gib_s = 0.5;
    std::vector<Slot> slot;
    std::vector<Save> saves;
    double kept_in_ram = 0;               // the conversation cache's one entry
    bool kept_on_disk = true, kept_is_own = false;   // its file is written; the prompt restores from it
    bool folder = true;                   // a session folder
    strata::program::SlotSaves rec;
    strata::program::SavesPending pending;
    double now = 1000;
    int full_parks = 0, blocked = 0;      // parks that copied the conversation; ones that wrote it on the serve thread
    bool share_live = false;
    int source = -1;                      // the slot the prompt starts from
    std::vector<int> parked;
    bool host_refused = false, lost = false;
    int gives = 0;

    // the host copy first grows, then the card's part; a refusal keeps what was backed so far
    bool fit(int b, int64_t cells) {
        Slot& s = slot[(size_t) b];
        host_refused = false;
        const double lack = gib(std::max<int64_t>(steps(cells) - s.pinned, 0));
        if (lack > 0) {
            if (avail < lack + kReserve) { host_refused = true; return false; }
            avail -= lack;
            s.pinned = steps(cells);
        }
        const double want = (double) cells * 0.0045 - s.vram_mib;   // MiB
        if (want > budget_mib) return false;
        if (want > 0) { budget_mib -= want; s.vram_mib += want; }
        return true;
    }
    int give(int b) {
        ++gives;
        ar::GiveHooks h;
        h.busy = [&] { return share_live; };
        h.host_short = [&] { return host_refused; };
        h.land_saves = [&] {   // (the writer takes the first one at once)
            for (Save& s : saves) s.due_s = std::min(s.due_s, 0.0);
            if (!saves.empty()) saves.front().in_hand = true;
        };
        h.idle_ram = [&] { return false; };
        std::vector<char> failed(slot.size(), 0);
        bool soon = false;
        bool landing = false;
        h.soon = [&] { return soon || landing; };
        h.unsaved_later = [&](int j) { return !rec.may_go(j, slot[(size_t) j].t0, now); };
        h.pick = [&](bool own, bool unsaved) {
            std::vector<strata::program::HostGiveCand> cc;
            soon = false;
            for (size_t i = 0; i < slot.size(); ++i) {
                cc.push_back({(int) i, slot[i].active || (!own && (int) i == source) || (!unsaved && failed[i]),
                              slot[i].pinned > kStep || slot[i].vram_mib > 1, slot[i].queued || slot[i].asks_for_s > 0, slot[i].t0});
                soon = soon || (slot[i].asks_for_s > 0 && (int) i != b && !cc.back().busy && cc.back().holds_host);
            }
            return strata::program::host_give_pick(cc, b);
        };
        h.park = [&](int j, bool unsaved) -> int {
            Slot& s = slot[(size_t) j];
            bool on_way = false;
            for (Save& v : saves)
                if (v.slot == j && !s.saved) { v.due_s = 0; on_way = true; }
            if (on_way && !unsaved) { rec.on_way(j, s.t0, now); landing = landing || !rec.hangs(j, s.t0, now); failed[(size_t) j] = 1; return ar::kUnsaved; }
            if (!s.saved && !unsaved) {
                bool direct = true;
                for (size_t i = 0; i < slot.size(); ++i) direct = direct && ((int) i == b || !slot[i].active);
                direct = direct || rec.try_direct(j, s.t0, now);
                if (s.unsavable || (s.disk_only && !direct)) {
                    rec.failed(j, s.t0, 0, now, direct);
                    failed[(size_t) j] = 1;
                    return ar::kUnsaved;
                }
                ++full_parks;                              // a copy in RAM, or no RAM for one: written while all wait
                if (avail < gib(s.tokens) + kReserve) ++blocked;
            }
            lost = lost || (unsaved && !s.saved);
            avail += gib(s.pinned - kStep);
            budget_mib += s.vram_mib;
            s = Slot{};
            parked.push_back(j);
            return ar::kParked;
        };
        h.evict = [&](bool own, bool unsaved) {
            if (kept_in_ram <= 0 || (kept_is_own && !own) || (!kept_on_disk && folder && !unsaved)) return false;
            if (!kept_on_disk) lost = true;
            avail += kept_in_ram;
            kept_in_ram = 0;
            return true;
        };
        h.saves_pending = [&] {
            double b = 0;
            for (const Save& s : saves) b += s.bytes * 1e9;
            return pending.worth_waiting((uint64_t) b, now);
        };
        return ar::give_one(h);
    }
    ar::Room admit(int b, int64_t cells) {
        return ar::make_room([&] { return fit(b, cells); }, [&] { return give(b); });
    }
    void pass(double s) {
        now += s;
        for (Slot& x : slot) x.asks_for_s = std::max(x.asks_for_s - s, 0.0);
        write(s);
    }
    void write(double s) {   // the writer lands what is due, one save at a time
        while (s > 0 && !saves.empty()) {
            Save& v = saves.front();
            if (v.due_s > 0) { const double w = std::min(s, v.due_s); for (Save& x : saves) x.due_s -= w; s -= w; continue; }
            if (write_gib_s <= 0) return;
            const double w = std::min(s, v.bytes / write_gib_s);
            v.bytes -= w * write_gib_s;
            landed += w * write_gib_s;
            s -= w;
            if (v.bytes <= 1e-9) { avail += landed; landed = 0; slot[(size_t) v.slot].saved = !v.fails; saves.erase(saves.begin()); }
        }
    }
    double landed = 0;
};

struct Answer { bool ok = false; int refusals = 0; double waited_s = 0; };
Answer request(Machine& m, int b, int64_t cells) {
    Answer a;
    int in_a_row = 0;
    for (; a.waited_s < 600; a.waited_s += 2) {
        const ar::Room r = m.admit(b, cells);
        if (r == ar::Room::backed) { a.ok = true; return a; }
        ++a.refusals;
        if (r == ar::Room::none && ++in_a_row == 3) return a;
        m.pass(2);
    }
    return a;
}

}  // namespace

int main() {
    {   // a running answer's grow on several cards: only the idle conversations of the short card give
        std::vector<int> free = {9, 0, 1}, idle = {5, 2, 1}, asked;   // each needs 2; an idle one gives 1
        const auto stop = [&] { for (int k = 0; k < 3; ++k) if (free[(size_t) k] < 2) return k; return -1; };
        const auto grow = [&](int r) {
            asked.clear();
            return strata::program::slot_fit::room_from_idle(r, [&] { return stop() < 0 ? 0 : 1; }, stop, [&](int k) {
                asked.push_back(k);
                if (idle[(size_t) k] == 0) return 1;
                --idle[(size_t) k];
                ++free[(size_t) k];
                return 0;
            });
        };
        CHECK(grow(1) == 0 && asked == (std::vector<int>{1, 1, 2}) && idle[0] == 5);
        CHECK(grow(0) == 0 && asked.empty());
        CHECK(grow(2) == 2 && asked.empty());          // the card is busy: nobody is asked
        free = {9, 0, 0};
        idle = {5, 0, 3};
        CHECK(grow(1) == 1 && asked == std::vector<int>{1} && idle[2] == 3);   // card 1 has none left: card 2 keeps its own
    }
    {   // 12-25 10:03: 98,895 tokens beside an idle conversation of 162,824, 3.14 GiB available, 2.63 GiB of saves
        Machine m;
        m.avail = 3.14;
        m.slot = {{162824, steps(162824), 512, false, false, true, 1}, {0, 98304, 0, false, false, false, 2}};
        m.saves = {{1.60, 110, 0}, {1.03, 118, 1}};
        const Answer a = request(m, 1, 98896);
        CHECK(a.ok);
        CHECK(a.waited_s == 0);                    // the idle conversation's room is enough at once
        CHECK(m.parked == std::vector<int>{0});
        CHECK(!m.lost);
    }
    {   // 12-25 10:17: 141,152 tokens beside an idle 197,401, short by 0.01-0.19 GiB only
        Machine m;
        m.avail = 4.13;
        m.slot = {{197401, steps(197401), 512, false, false, true, 1}, {0, 131072, 0, false, false, false, 2}};
        const Answer a = request(m, 1, 141153);
        CHECK(a.ok && a.refusals == 0);
        CHECK(m.parked == std::vector<int>{0});
    }
    {   // parking is not enough until the neighbour's save, still in flight, has landed (10:16:57's shape)
        Machine m;
        m.avail = 2.80;
        m.slot = {{98000, 98304, 300, false, false, false, 1}, {0, kStep, 0, false, false, false, 2}};
        m.saves = {{2.00, 115, 0}};
        const Answer a = request(m, 1, 141153);
        CHECK(a.ok);
        CHECK(a.refusals > 0 && a.waited_s < 20);  // written now, not after its 120 s delay
        CHECK(!m.lost);
    }
    {   // a slow disk: the save needs longer than three tries
        Machine m;
        m.avail = 3.0;
        m.write_gib_s = 0.1;
        m.slot = {{0, kStep, 0, false, false, false, 1}, {0, kStep, 0, false, false, false, 2}};
        m.saves = {{2.6, 60, 0}};
        const Answer a = request(m, 1, 98896);
        CHECK(a.ok && a.refusals > 3 && a.waited_s < 40);
    }
    {   // the card's budget a few MiB short with RAM to spare: the idle neighbour gives there too
        Machine m;
        m.avail = 12;
        m.budget_mib = 441;                        // 98,896 cells ask 445
        m.slot = {{60000, 65536, 270, false, false, true, 1}, {0, kStep, 0, false, false, false, 2}};
        const Answer a = request(m, 1, 98896);
        CHECK(a.ok && a.refusals == 0);
        CHECK(m.parked == std::vector<int>{0});
    }
    {   // two requests wait: neither takes the other's slot, both are answered once the running one ends
        Machine m;
        m.avail = 4.5;
        m.slot = {{150000, 163840, 600, true, false, true, 1}, {0, kStep, 0, false, true, false, 2},
                  {0, kStep, 0, false, true, false, 3}, {90000, 98304, 400, false, false, true, 4}};
        CHECK(m.admit(1, 98896) == ar::Room::backed);      // the idle slot 3 gave
        CHECK(m.parked == std::vector<int>{3});
        m.slot[1].active = true;
        CHECK(m.admit(2, 98896) == ar::Room::none);        // everything left is running or waiting itself
        CHECK(m.parked.size() == 1);
        m.slot[0].active = false;                          // the running one ends: idle now
        CHECK(request(m, 2, 98896).ok);
        CHECK(m.parked == (std::vector<int>{3, 0}));
    }
    {   // the slot the prompt starts from goes last - but it does go before a refusal
        Machine m;
        m.avail = 4.1;
        m.source = 0;
        m.slot = {{90000, 98304, 400, false, false, true, 1}, {0, kStep, 0, false, false, false, 2},
                  {90000, 98304, 400, false, false, true, 3}};
        CHECK(request(m, 1, 60000).ok);
        CHECK(m.parked == std::vector<int>{2});
        CHECK(request(m, 1, 160000).ok);
        CHECK(m.parked == (std::vector<int>{2, 0}));
    }
    {   // the idle neighbour's save starts the moment RAM is short: its park must not become a second, whole one
        for (const double budget : {1e9, 50.0}) {      // short of RAM; of the card's budget too
            Machine m;
            m.avail = 3.14;
            m.budget_mib = budget;
            m.slot = {{162824, steps(162824), 512, false, false, false, 1}, {0, 98304, 0, false, false, false, 2}};
            m.saves = {{1.60, 110, 0}, {1.03, 118, 1}};
            CHECK(request(m, 1, 98896).ok);
            CHECK(m.full_parks == 0 && m.blocked == 0 && !m.lost);
        }
        Machine m;   // two neighbours: the second one's save is in the writer's hand by the time it is parked
        m.avail = 3.2;
        m.slot = {{60000, 65536, 200, false, false, false, 1}, {60000, 65536, 200, false, false, false, 2},
                  {0, kStep, 0, false, false, false, 3}};
        m.saves = {{0.6, 110, 1}, {0.6, 118, 0}};
        CHECK(request(m, 2, 98896).ok);
        CHECK(m.full_parks == 0 && !m.lost);
    }
    {   // the save on its way fails: the conversation is still in its slot, and is written before that goes
        for (const double avail : {3.14, 12.0}) {
            Machine m;
            m.avail = avail;
            m.budget_mib = 50;
            m.slot = {{162824, steps(162824), 512, false, false, false, 1}, {0, 98304, 0, false, false, false, 2}};
            m.saves = {{1.60, 110, 0, false, true}};
            const Answer a = request(m, 1, 98896);
            CHECK(a.ok && a.refusals > 0 && a.waited_s < 10);
            CHECK(m.parked == std::vector<int>{0} && m.full_parks == 1 && !m.lost);
        }
    }
    {   // a conversation whose save fails is passed over; it goes, without a save, only before a refusal
        Machine m;
        m.avail = 4.1;
        m.slot = {{90000, 98304, 400, false, false, false, 1, true}, {0, kStep, 0, false, false, false, 2},
                  {90000, 98304, 400, false, false, true, 3}};
        CHECK(request(m, 1, 60000).ok);
        CHECK(m.parked == std::vector<int>{2} && !m.lost);
        const Answer a = request(m, 1, 160000);
        CHECK(a.ok && a.waited_s == 4);            // "not now" until its second failed try
        CHECK(m.parked == (std::vector<int>{2, 0}) && m.lost);
    }
    {   // beside a running answer: no room for a copy, but the disk takes it - one direct write before it would be dropped
        for (const double avail : {4.5, 12.0}) {
            Machine m;
            m.avail = avail;
            m.budget_mib = 300;
            m.slot = {{90000, 98304, 400, false, false, false, 1}, {0, kStep, 0, false, false, false, 2},
                      {5000, kStep, 0, true, false, false, 3}};
            m.slot[0].disk_only = true;
            const Answer a = request(m, 1, 98896);
            CHECK(a.ok && a.waited_s == 4);
            CHECK(m.parked == std::vector<int>{0} && m.full_parks == 1 && !m.lost);
        }
    }
    {   // a hung disk: its save never ends - after a minute the conversation goes, no request is refused for it
        for (const double avail : {4.5, 12.0}) {
            Machine m;
            m.avail = avail;
            m.budget_mib = 300;
            m.write_gib_s = 0;
            m.slot = {{90000, 98304, 400, false, false, false, 1}, {0, kStep, 0, false, false, false, 2}};
            m.saves = {{0.9, 0, 0, true}};
            const Answer a = request(m, 1, 98896);
            CHECK(a.ok && a.waited_s >= 60 && a.waited_s <= 64);
            CHECK(m.parked == std::vector<int>{0} && m.lost);
        }
    }
    {   // a slot kept only because its own request asks again is "not now": the other one waits until it may give
        for (const double avail : {4.5, 12.0}) {   // short of RAM; short of the card's budget only
            Machine m;
            m.avail = avail;
            m.budget_mib = 300;
            m.slot = {{90000, 98304, 400, false, false, true, 1}, {0, kStep, 0, false, false, false, 2}};
            m.slot[0].asks_for_s = 7;              // (its request was cancelled: nobody takes the stamp back)
            const Answer a = request(m, 1, 98896);
            CHECK(a.ok && a.refusals == 4 && a.waited_s == 8);
            CHECK(m.parked == std::vector<int>{0} && !m.lost);
        }
    }
    {   // without a session folder another conversation's RAM copy goes before the prompt's own slot
        Machine m;
        m.avail = 4.1;
        m.folder = m.kept_on_disk = false;
        m.kept_in_ram = 1.5;
        m.source = 0;
        m.slot = {{90000, 98304, 400, false, false, true, 1}, {0, kStep, 0, false, false, false, 2}};
        CHECK(m.admit(1, 98896) == ar::Room::backed);
        CHECK(m.kept_in_ram == 0 && m.parked.empty());
    }
    {   // the RAM copy the prompt itself restores from outlives every other way out; one on disk goes before a wait
        Machine m;
        m.avail = 4.1;
        m.kept_in_ram = 1.0;
        m.kept_is_own = true;
        m.slot = {{90000, 98304, 400, false, false, true, 1}, {0, kStep, 0, false, false, false, 2}};
        CHECK(request(m, 1, 60000).ok && m.kept_in_ram > 0);
        CHECK(request(m, 1, 160000).ok && m.kept_in_ram == 0 && !m.lost);
        Machine d;
        d.avail = 4.1;
        d.kept_in_ram = 1.5;
        d.slot = {{0, kStep, 0, false, false, false, 1}, {0, kStep, 0, false, false, false, 2}};
        d.saves = {{0.5, 100, 0}};
        const Answer a = request(d, 1, 98896);
        CHECK(a.ok && a.refusals == 0);
    }
    {   // something in flight is "not now", never "nothing"
        Machine m;
        m.avail = 3.9;
        m.share_live = true;
        m.slot = {{90000, 98304, 400, false, false, true, 1}, {0, kStep, 0, false, false, false, 2}};
        CHECK(m.admit(1, 98896) == ar::Room::later);
        CHECK(m.parked.empty());
    }
    {   // the last resort: alone, no saves, nothing kept, and it does not fit - refused, after three tries
        Machine m;
        m.avail = 4.5;
        m.slot = {{0, kStep, 0, false, false, false, 1}, {0, kStep, 0, false, false, false, 2}};
        const Answer a = request(m, 1, 200000);
        CHECK(!a.ok && a.refusals == 3);
        CHECK(m.gives < 10);
    }
    // a grow to the next step that RAM refuses still takes what the host copy backs already, so the next token does not
    // ask again
    CHECK(ar::grow_fallback(1000, 5096, 4000) == 4000);
    CHECK(ar::grow_fallback(1000, 5096, 32768) == 5096);
    CHECK(ar::grow_fallback(1000, 5096, 900) == 1000);
    CHECK(ar::grow_fallback(1000, 5096, -1) == 1000);

    std::printf("admit_room_test: %d of %d checks failed\n", fails, checks);
    return fails ? 1 : 0;
}
