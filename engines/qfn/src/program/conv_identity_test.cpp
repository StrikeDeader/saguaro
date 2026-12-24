// @rule LIFE-I5
// @rule LIFE-I6
// @rule SCHED-3
// engines/qfn/src/program/conv_identity_test.cpp - the engine's continuation identity and placement
// (include/saguaro_qfn/program/conv_identity.hpp; PLAN-migration P5 item 5; ref/SPEC-saguaro.md LIFE-I5,
// LIFE-I6, SCHED-3; ref/DECISIONS.md D-003; ref/PLAN-conversation-identity.md).
//
// The fixtures the plan names, walked by hand over the same token shapes the server's own identity tests
// use (serve/test_conversations.py): an agent's turns (its next turn's prompt starts with the recorded
// history - the answer between them re-renders however it likes), a branch (an edited chat: it shares a
// deep start with a known conversation's state and diverges within it), a new chat with the same system
// prompt (the live 11-20 bug: three agents merged into one row - an opening is no identity), three
// interleaved agents, a fork (the first branch advances the conversation, the second takes its own), a
// resumed turn after a tool call.  The placement's own properties from ref/ARCH-saguaro.md 1.1: best
// prefix wins, the id survives a restart (the hint is stable; the table is the engine process's), a
// shared system-prompt prefix is no identity.
//
// CPU only: no GPU, no engine, no device - the decisions are pure (the header is token arithmetic and a
// table), and the slot views are the engine's bs[] projected by hand.
#include "saguaro_qfn/program/conv_identity.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::program::conv_identity;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

std::vector<int32_t> seq(int first, int count) {   // distinct tokens, so no two prefixes match by accident
    std::vector<int32_t> v((size_t) count);
    for (int i = 0; i < count; ++i) v[(size_t) i] = (int32_t) (first + i);
    return v;
}
std::vector<int32_t> joined(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<int32_t> v = a;
    v.insert(v.end(), b.begin(), b.end());
    return v;
}

/// One turn's history key: the prompt minus the open reply's generation tail (the gt= the server sends),
/// hashed - what Table::note records and Table::find checks (LIFE-I5).
void note_turn(Table& t, const std::vector<int32_t>& prompt, int64_t gen_tail, int64_t hint, int slot,
               bool turbo, uint64_t stamp) {
    const int64_t n = (int64_t) prompt.size() - gen_tail;
    t.note(hint, n, hist_hash(prompt.data(), n), slot, turbo, stamp);
}

SlotView view(int slot, bool busy, const std::vector<int32_t>* held, int group = 0, uint64_t used = 0) {
    SlotView v;
    v.slot = slot;
    v.busy = busy;
    v.held = held;
    v.group = group;
    v.used = used;
    return v;
}
}  // namespace

int main() {
    // ---- the identity: an agent's turns are one conversation (LIFE-I5) ------------------------------
    {
        // turn 1: a chat's prompt (system + first user turn) plus the generation prompt's tail.
        Table t;
        const std::vector<int32_t> sys = seq(1000, 60);
        const std::vector<int32_t> u1 = seq(2000, 40);
        const std::vector<int32_t> genp = seq(3000, 4);           // the generation prompt's tokens
        const std::vector<int32_t> p1 = joined(joined(sys, u1), genp);
        note_turn(t, p1, 4, 7, 0, false, 1);                       // hint 7, slot 0, exact mode
        check(t.records.size() == 1, "turn 1 records one conversation");
        check(t.records[0].hist_len == (int64_t) (sys.size() + u1.size()), "the key is the prompt minus the tail");

        // turn 2: the client re-renders the history, the answer comes back (spliced: the engine's own
        // tokens), a new user turn follows - the prompt still starts with the recorded key.
        const std::vector<int32_t> a1 = seq(4000, 50);
        const std::vector<int32_t> u2 = seq(5000, 30);
        const std::vector<int32_t> p2 = joined(joined(sys, u1), joined(a1, u2));
        check(t.find(p2.data(), (int64_t) p2.size(), 0, 7, false) == 0, "an agent's next turn continues its conversation");
        check(t.find(p1.data(), (int64_t) p1.size(), 4, 7, false) == 0, "the same turn's prompt matches too");
        check(t.find(p2.data(), (int64_t) p2.size(), 0, 7, true) == -1, "the other mode never matches (D-034)");
        check(t.find(p2.data(), (int64_t) p2.size(), 0, 8, false) == 0, "a new hint still matches by prompt");
        note_turn(t, p2, 0, 7, 0, false, 2);
        check(t.records.size() == 1 && t.records[0].hist_len == (int64_t) p2.size(), "the key grows with the turn");
    }

    // ---- a resumed turn after a tool call continues the row it started -------------------------------
    {
        Table t;
        const std::vector<int32_t> p1 = seq(10, 3);
        note_turn(t, p1, 1, 3, 2, false, 1);                       // (the gen tail left out: the key is [10, 11])
        check(t.records[0].hist_len == 2, "the key leaves the generation tail out");
        // the client re-sends the prompt, the tool call the model wrote and the tool's result.
        const std::vector<int32_t> p2 = seq(10, 8);
        check(t.find(p2.data(), (int64_t) p2.size(), 1, 3, false) == 0, "a tool call's round-trip is no new conversation");
    }

    // ---- a new chat with the same system prompt is a new conversation (the 11-20 fix) ---------------
    {
        Table t;
        const std::vector<int32_t> sys = seq(1000, 60);            // the shared system prompt
        const std::vector<int32_t> u_a = seq(2000, 40);
        const std::vector<int32_t> u_b = seq(2500, 40);
        const std::vector<int32_t> pa = joined(sys, u_a);
        note_turn(t, pa, 0, 1, 0, false, 1);
        const std::vector<int32_t> pb = joined(sys, u_b);
        check(t.find(pb.data(), (int64_t) pb.size(), 0, 2, false) == -1,
              "a shared system prompt is no identity (three agents were one row)");
        // the same opening with the same first message: indistinguishable until a turn differs (the
        // server's own semantics - serve/test_conversations.py's same-opening case): the second chat's
        // identical prompt matches the first's key, and the two part at the second turn.
        note_turn(t, pb, 0, 2, 1, false, 2);                       // (chat b, identical prompt: its own record)
        check(t.records.size() == 2, "two chats, two records");
        const std::vector<int32_t> pa2 = joined(pa, seq(4000, 50));
        const std::vector<int32_t> pb2 = joined(pb, seq(6000, 50));
        check(t.find(pa2.data(), (int64_t) pa2.size(), 0, 1, false) == 0, "chat a's turn continues a");
        check(t.find(pb2.data(), (int64_t) pb2.size(), 0, 2, false) == 1, "chat b's turn continues b");
    }

    // ---- a fork: the first branch advances the conversation, the second takes its own ----------------
    {
        Table t;
        const std::vector<int32_t> msgs = seq(100, 100);
        note_turn(t, msgs, 0, 5, 0, false, 1);                     // (turn 1: the conversation's key is msgs)
        const std::vector<int32_t> left = joined(msgs, seq(7000, 50));
        check(t.find(left.data(), (int64_t) left.size(), 0, 5, false) == 0, "the first branch continues it");
        note_turn(t, left, 0, 5, 0, false, 2);                     // (the branch that ran first advanced it)
        const std::vector<int32_t> right = joined(msgs, seq(8000, 50));
        check(t.find(right.data(), (int64_t) right.size(), 0, 5, false) == -1,
              "the second branch no longer starts with it: a conversation of its own");
    }

    // ---- three interleaved agents are three conversations -------------------------------------------
    {
        Table t;
        const std::vector<int32_t> sys = seq(1000, 60);
        std::vector<int32_t> keys[3];
        for (int k = 0; k < 3; ++k) {
            const std::vector<int32_t> uk = seq(2000 + 100 * k, 40);
            const std::vector<int32_t> pk = joined(sys, uk);
            keys[k] = pk;
            note_turn(t, pk, 0, (int64_t) (k + 1), k, false, (uint64_t) (k + 1));
        }
        check(t.records.size() == 3, "three agents, three records");
        for (int k = 0; k < 3; ++k) {
            const std::vector<int32_t> ak = seq(4000 + 100 * k, 50);   // each agent's own answer + next turn
            const std::vector<int32_t> pk2 = joined(keys[k], ak);
            check(t.find(pk2.data(), (int64_t) pk2.size(), 0, (int64_t) (k + 1), false) == k,
                  "each agent's next turn finds its own conversation, not a neighbour's");
        }
        const std::vector<int32_t> other = joined(sys, seq(9000, 40));
        check(t.find(other.data(), (int64_t) other.size(), 0, 9, false) == -1, "an unrelated request matches nothing");
    }

    // ---- the hint breaks a tie between two records of the same history ------------------------------
    {
        Table t;
        const std::vector<int32_t> p = seq(100, 500);
        note_turn(t, p, 0, 11, 0, false, 1);
        note_turn(t, p, 0, 22, 1, false, 2);                       // an identical history, another hint
        check(t.find(p.data(), (int64_t) p.size(), 0, 22, false) == 1, "the request's hint wins the tie");
        check(t.find(p.data(), (int64_t) p.size(), 0, 11, false) == 0, "and the other hint finds its own");
        check(t.find(p.data(), (int64_t) p.size(), 0, 33, false) == 1, "an unknown hint: the newest of the ties");
    }

    // ---- the id survives a restart ------------------------------------------------------------------
    {
        Table t;
        const std::vector<int32_t> p1 = seq(100, 300);
        note_turn(t, p1, 0, 42, 3, false, 1);
        Table restarted;                                            // (a new engine process holds nothing)
        check(restarted.find(p1.data(), (int64_t) p1.size(), 0, 42, false) == -1,
              "a restarted engine knows no conversation yet");
        note_turn(restarted, p1, 0, 42, 3, false, 2);               // (the server reissues the id: the prompt finds it)
        check(restarted.records.size() == 1 && restarted.records[0].hint == 42,
              "the conversation id rides the new record - the id survives the restart");
        const std::vector<int32_t> p2 = joined(p1, seq(700, 20));
        check(restarted.find(p2.data(), (int64_t) p2.size(), 0, 42, false) == 0,
              "and the conversation continues under the same id");
    }

    // ---- the table is an LRU of 64 ------------------------------------------------------------------
    {
        Table t;
        for (int i = 0; i < 70; ++i) {
            const std::vector<int32_t> p = seq(100000 + 1000 * i, 10);
            note_turn(t, p, 0, (int64_t) (i + 1), 0, false, (uint64_t) (i + 1));
        }
        check((int64_t) t.records.size() == kMaxRecords, "the table holds at most 64 conversations");
        check(t.records.front().hint == 7 && t.records.back().hint == 70, "the least recently used left first");
        const std::vector<int32_t> p0 = seq(100000, 10);
        check(t.find(p0.data(), (int64_t) p0.size(), 0, 1, false) == -1, "an evicted conversation matches nothing");
    }

    // ---- a slot given back takes its conversations with it ------------------------------------------
    {
        Table t;
        note_turn(t, seq(100, 200), 0, 5, 4, false, 1);
        note_turn(t, seq(900, 200), 0, 6, 4, false, 2);
        note_turn(t, seq(1700, 200), 0, 7, 5, false, 3);
        t.forget_slot(4);
        check(t.records.size() == 1 && t.records[0].hint == 7, "the given-back slot's conversations went with it");
    }

    // ---- held_prefix: the engine's turn-checkpoint rule (#2518) -------------------------------------
    {
        std::vector<int32_t> hist = joined(seq(100, 10), seq(300, 5));
        hist[9] = kTurnToken;                                      // (the turn checkpoint sits at the last one)
        const std::vector<int32_t> full = joined(hist, seq(800, 5));
        check(held_prefix(hist, full) == (int64_t) hist.size(), "the whole held stream when the prompt continues it");
        std::vector<int32_t> next = joined(seq(100, 10), seq(250, 5));
        next[9] = kTurnToken;
        check(held_prefix(hist, next) == 9, "the turn checkpoint when the reply re-renders (#2518)");
        const std::vector<int32_t> other = seq(600, 20);
        check(held_prefix(hist, other) == 0, "an unrelated prompt is served nothing");
        check(held_prefix({}, other) == 0, "an empty held stream serves nothing");
    }

    // ---- edited_prefix: an edited chat shares at least kEditKeeps of what the slot holds ------------
    {
        const std::vector<int32_t> chat = seq(1000, 10000);
        std::vector<int32_t> edited = joined(chat, seq(9000, 100));
        edited[8000] = 7;                                           // (edited at 8000 of 10000: 80% shared)
        check(edited_prefix(chat, edited) == 8000, "the edited chat's shared depth");
        const std::vector<int32_t> short_shared = joined(seq(1000, 3000), seq(5000, 100));
        check(edited_prefix(chat, short_shared) == 0, "a short share is below the edit bar");
        check(edited_prefix(seq(1000, 400), joined(seq(1000, 390), seq(9, 20))) == 0,
              "a short chat is not worth it (kPrefixMin)");
        // a new chat whose prompt is under three quarters of the held stream is no edit of it.
        const std::vector<int32_t> long_held = joined(chat, seq(20000, 5000));
        const std::vector<int32_t> new_chat = joined(seq(1000, 5000), seq(30000, 5000));
        check(edited_prefix(long_held, new_chat) == 0, "a new chat sharing the system prompt is no edit");
    }

    // ---- decide: best prefix wins (ARCH 1.1's placement property) -----------------------------------
    {
        Table t;
        const std::vector<int32_t> shallow = seq(100, 600);
        const std::vector<int32_t> deep = joined(shallow, seq(700, 400));
        std::vector<int32_t> held_shallow = shallow, held_deep = deep;
        std::vector<SlotView> slots = {view(0, false, &held_shallow, 0, 5), view(1, false, &held_deep, 0, 9)};
        const std::vector<int32_t> prompt = joined(deep, seq(2000, 50));
        const Decision d = decide(prompt, 1, false, t, slots, 1, 0, false, false);
        check(d.slot == 1, "the deepest start of the prompt wins");
        check(d.reused == (int64_t) deep.size(), "and it serves the whole of it");
        check(d.mode == kNew, "a prompt no record knows is new");
    }

    // ---- decide: the conversation's own slot, and the mode ------------------------------------------
    {
        Table t;
        const std::vector<int32_t> p1 = joined(seq(100, 600), seq(3000, 4));
        note_turn(t, p1, 4, 7, 0, false, 1);
        std::vector<int32_t> held0 = joined(p1, seq(4000, 20));      // (the slot holds the prompt + its answer)
        std::vector<int32_t> held1 = seq(9000, 100);
        std::vector<SlotView> slots = {view(0, false, &held0, 0, 1), view(1, false, &held1, 0, 2)};
        const std::vector<int32_t> p2 = joined(held0, seq(5000, 30));   // (turn 2: it runs through the held stream)
        const Decision d = decide(p2, 7, false, t, slots, 1, 0, false, false);
        check(d.mode == kContinue && d.record == 0, "the table's match is the conversation continued");
        check(d.slot == 0, "and it goes on in the slot that holds it");
        check(d.reused == (int64_t) held0.size(), "the held stream serves the whole of it");
    }

    // ---- decide: a branch - an edited chat goes on in the slot that holds it ------------------------
    {
        Table t2;
        const std::vector<int32_t> chat = seq(1000, 10000);
        note_turn(t2, chat, 0, 1, 0, false, 1);
        std::vector<int32_t> held1 = joined(chat, seq(20000, 50));
        std::vector<SlotView> slots1 = {view(0, false, &held1, 0, 1)};
        std::vector<int32_t> edited = joined(chat, seq(9000, 100));
        edited[8000] = 7;
        const Decision e = decide(edited, 1, false, t2, slots1, 1, 0, false, false);
        check(e.mode == kBranch && e.branch_at == 8000, "an edited chat is a branch at its edit point");
        check(e.slot == 0, "and goes on in the slot that holds it");
        check(e.reused == 8000, "the state serves the shared part");
    }

    // ---- decide: a new chat with the same system prompt is new (the 11-20 fix) ----------------------
    {
        Table t;
        const std::vector<int32_t> sys = seq(1000, 5000);
        const std::vector<int32_t> p1 = joined(sys, seq(2000, 5000));   // (a long conversation: sys + a long turn)
        note_turn(t, p1, 0, 1, 0, false, 1);
        std::vector<int32_t> held0 = joined(p1, seq(4000, 50));
        std::vector<int32_t> held1 = seq(9000, 100);
        std::vector<SlotView> slots = {view(0, false, &held0, 0, 1), view(1, false, nullptr, 0, 2)};
        const std::vector<int32_t> p2 = joined(sys, seq(6000, 500));   // (the same system prompt, a new chat)
        const Decision d = decide(p2, 2, false, t, slots, 1, 0, false, false);
        check(d.mode == kNew, "a new chat with the same system prompt is a new conversation");
        check(d.record == -1, "and it continues no record");
        check(d.slot == 1, "and it takes a free slot, not the conversation's");
        // every slot busy: the request waits, it is never refused into a wrong place (SCHED-3).
        std::vector<SlotView> busy = {view(0, true, &held0, 0, 1), view(1, true, &held1, 0, 2)};
        const Decision w = decide(p2, 2, false, t, busy, 1, 0, false, false);
        check(w.slot == -1, "every slot busy: the request waits");
    }

    // ---- decide: the pipelined groups spread, and held tokens are no pull (#793) -------------------
    {
        Table t;
        std::vector<int32_t> held5 = seq(100, 100);
        std::vector<SlotView> slots;
        for (int b = 0; b < 6; ++b) slots.push_back(view(b, false, b == 5 ? &held5 : nullptr, b / 2, 0));
        // (6 slots, 3 groups of 2: the spreading order 0, 2, 4, 1, 3, 5)
        const std::vector<int32_t> prompt = seq(7000, 10);
        std::vector<int> got;
        for (int i = 0; i < 6; ++i) {
            const Decision d = decide(prompt, 1, false, t, slots, 3, 2, false, false);
            check(d.slot >= 0, "a free slot is found");
            got.push_back(d.slot);
            slots[(size_t) d.slot].busy = true;
        }
        const std::vector<int> want = {0, 2, 4, 1, 3, 5};
        bool spread = true;
        for (int i = 0; i < 6; ++i) spread = spread && got[(size_t) i] == want[(size_t) i];
        check(spread, "the requests spread over the groups first");
        // a held prefix must not pull a request into a hole-making slot: slot 3 holds tokens, but the
        // groups' spreading ignores the held streams (the engine keeps no pipelined slot as a cache).
        Table t2;
        std::vector<int32_t> held = seq(100, 700);
        std::vector<SlotView> s2 = {view(0, false, nullptr, 0, 1), view(1, true, nullptr, 0, 0),
                                    view(2, false, nullptr, 1, 0), view(3, false, &held, 1, 0)};
        const Decision d2 = decide(seq(100, 700), 1, false, t2, s2, 2, 2, false, false);
        check(d2.slot == 0, "the hole below the busy slot of the group is filled first, held tokens ignored");
    }

    // ---- decide: an edited chat's own slot, and empty before held, then the least recently used -----
    {
        Table t;
        const std::vector<int32_t> chat = seq(1000, 10000);
        std::vector<int32_t> held1 = joined(chat, seq(20000, 50));
        std::vector<int32_t> held2 = seq(30000, 100);
        std::vector<SlotView> slots = {view(0, false, &held2, 0, 5), view(1, false, &held1, 0, 9)};
        std::vector<int32_t> edited = joined(chat, seq(9000, 100));
        edited[8000] = 7;
        const Decision d = decide(edited, 1, false, t, slots, 1, 0, false, false);
        check(d.slot == 1, "the edited chat goes on in the slot that holds it");
        // no held start worth taking: an empty slot before evicting a held one, then the least recent.
        Table t2;
        std::vector<int32_t> heldA = seq(40000, 100), heldB = seq(50000, 100), heldC = seq(55000, 100);
        std::vector<SlotView> s2 = {view(0, false, &heldA, 0, 9), view(1, false, nullptr, 0, 5),
                                    view(2, false, &heldB, 0, 1)};
        const Decision e = decide(seq(60000, 10), 1, false, t2, s2, 1, 0, false, false);
        check(e.slot == 1, "an empty slot before evicting a held one");
        std::vector<SlotView> s3 = {view(0, false, &heldA, 0, 9), view(1, false, &heldB, 0, 5),
                                    view(2, false, &heldC, 0, 1)};
        const Decision f = decide(seq(60000, 10), 1, false, t2, s3, 1, 0, false, false);
        check(f.slot == 2, "every slot held: the least recently used");
    }

    // ---- decide: with slot admission a group takes a slot above the busy ones, not the hole ----------
    {
        Table t;
        std::vector<SlotView> slots = {view(0, false, nullptr, 0, 0), view(1, true, nullptr, 0, 0),
                                       view(2, false, nullptr, 1, 0), view(3, false, nullptr, 1, 0)};
        // (4 slots, 2 groups of 2; slot 1 is busy, so the free slot 0 is the hole below it)
        const std::vector<int32_t> prompt = seq(7000, 10);
        const Decision hole = decide(prompt, 1, false, t, slots, 2, 2, false, false);
        check(hole.slot == 0, "without slot admission the hole below the busy slot is filled");
        const Decision above = decide(prompt, 1, false, t, slots, 2, 2, false, true);
        check(above.slot == 2, "with slot admission a slot above the busy ones is taken, not the hole");
    }

    std::printf("conv_identity_test: %d checks passed\n", checks);
    return 0;
}