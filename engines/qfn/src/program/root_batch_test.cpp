// src/program/root_batch_test.cpp - the 1.3.11 fix for #26: a batch admission's prompt read saves the
// system-prompt root checkpoint, the position the solo path's read-side scan names (root_scan,
// root_boundary.hpp) and the conversation cache's retention pins (root_length, conv_cache.hpp).  CPU only,
// no GPU, no tokenizer, no engine: the pure functions over synthetic prompts, with the batch admission's
// position arithmetic exactly as adm_prepare computes it (admit_turn_cut for the turn cut,
// message_checkpoint_boundary for the message boundary - the same calls, the same arguments).
//
//     g++ -std=c++20 -Iinclude -o root_batch_test src/program/root_batch_test.cpp && ./root_batch_test
//
// The reported shape (ref/issue-26.md, Qwen4-35B-A3B's segment encoder, serve/qwen4_encoding.py): the
// encoder writes the header + tools turn and the client's system turn as two LEADING system turns, and ends
// the request with its generation-prompt assistant turn, so the batch turn cut lands AFTER the user
// question - a turn checkpoint is not a prefix of the next new chat ("0 reused" on every chat).  A system
// prompt under the message boundary's 8,192-token floor had no other checkpoint covering it.  The fix: the
// root at the end of the run of leading system turns, which IS a prefix of the next new chat.
#include "saguaro_qfn/program/admit_reuse.hpp"
#include "saguaro_qfn/program/batch_read.hpp"
#include "saguaro_qfn/program/conv_cache.hpp"
#include "saguaro_qfn/program/message_boundary.hpp"
#include "saguaro_qfn/program/root_boundary.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr int64_t TURN = 248045;      // <|im_start|>  (the turn token generate.cpp scans for)
constexpr int64_t SYS = 1001;         // role tokens, arbitrary distinct values
constexpr int64_t USER = 1002;
constexpr int64_t ASST = 1003;
constexpr int64_t FILL = 7;           // content filler (never a turn token)
constexpr int64_t FILL2 = 8;          // a different question's filler (never a turn token)

// The batch admission's arguments for the reporter's model (adm_prepare, generate.cpp): the turn cut is the
// prompt's last <|im_start|> after resume (no --tail-role-token: effort_position "end" is opt-in), the
// message boundary's floor is the default 8,192, --prompt-cache-root's default is 2,048.
constexpr int64_t TAIL_ROLE = -1;
constexpr int64_t MIN_ROOT = 2048;    // --prompt-cache-root's default (generate.cpp's o.prompt_cache_root)
constexpr int64_t MIN_PREFIX = 8192;  // message_checkpoint_boundary's default floor

// One turn: <|im_start|> <role> + `fill` filler tokens.  Returns the boundary's index (the turn's position).
int64_t add_turn(std::vector<int64_t>& ids, int64_t role, size_t fill, int64_t fill_token = FILL) {
    const int64_t at = (int64_t) ids.size();
    ids.push_back(TURN);
    ids.push_back(role);
    for (size_t k = 2; k < fill; ++k) ids.push_back(fill_token);
    return at;
}

// The reporter's chat, at scale: header + tools turn, the client's system turn, the question, and the
// generation-prompt assistant turn the segment encoder appends.  `sys1` / `sys2` are the two leading system
// turns' lengths; returns the turn cut's position.
int64_t chat(std::vector<int64_t>& ids, size_t sys1, size_t sys2, size_t question = 20, size_t gen = 10) {
    ids.clear();
    add_turn(ids, SYS, sys1);          // the header + tools turn
    add_turn(ids, SYS, sys2);          // the client's system turn (the segment encoder's split shape)
    add_turn(ids, USER, question);
    add_turn(ids, ASST, gen);          // the generation-prompt turn the segment encoder appends
    return strata::program::admit_turn_cut(ids, 0, TURN, TAIL_ROLE);
}

// A slot's checkpoint ids as the 32-bit views admit_reuse::pick compares (a slot holds int32 ids).
std::vector<int32_t> first(const std::vector<int64_t>& p, size_t k) {
    std::vector<int32_t> v(k < p.size() ? k : p.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) p[i];
    return v;
}

int g_checks = 0;
int g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-88s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    using strata::program::admit_reuse::pick;
    using strata::program::admit_reuse::Slot;
    using strata::program::admit_reuse::Checkpoint;
    using strata::program::admit_turn_cut;
    using strata::program::leading_run_end;
    using strata::program::message_checkpoint_boundary;
    using strata::program::root_scan;
    using strata::program::conv_cache::root_length;
    using strata::program::conv_cache::root_index;

    // --- the reporter's 6.3K chat: the root lands where today there is no checkpoint at all -----
    std::vector<int64_t> a;
    const int64_t turn_at = chat(a, 600, 5700);            // 6,300 system tokens + 20 + 10 = 6,330
    const int64_t n1 = (int64_t) a.size();
    const int64_t user_at = leading_run_end(a.data(), a.size(), TURN, turn_at);
    check(turn_at == 6320, "the batch turn cut is the generation-prompt turn's boundary, AFTER the question");
    check(user_at == 6300, "the run of leading system turns ends at the user boundary (6,300 tokens)");
    check(message_checkpoint_boundary(a, 0, turn_at, TURN) == -1,
          "today: no message-boundary checkpoint - the 6,300-token system prompt is under the 8,192 floor");
    const int64_t root_at = root_scan(a.data(), n1, TURN, MIN_ROOT, turn_at, true);
    check(root_at == 6300 && root_at == user_at,
          "the fix: root_scan names the end of the run - the system prompt's end, past the 2,048 floor");
    check(root_length(a.data(), n1, TURN, MIN_ROOT, true) == root_at,
          "the retention pin names the SAME position the admission saves (root_length == root_scan)");

    // --- the caller's gates: no read from 0, no turn cut, no --prompt-cache-root -> no root -------
    check(root_scan(a.data(), n1, TURN, 0, turn_at, true) == -1, "--prompt-cache-root 0: no root");
    check(root_scan(a.data(), n1, TURN, MIN_ROOT, -1, true) == -1, "no turn cut (turn_at <= 0): no root");
    check(root_scan(a.data(), n1, -1, MIN_ROOT, turn_at, true) == -1, "invalid turn token: no root");

    // --- the second new chat reuses the root; today's chain (turn checkpoint only) reuses nothing --
    std::vector<int64_t> b;
    {   // chat 2: the same system prompt, a DIFFERENT question (FILL2), the same generation prompt.
        b.clear();
        add_turn(b, SYS, 600);
        add_turn(b, SYS, 5700);
        add_turn(b, USER, 20, FILL2);
        add_turn(b, ASST, 10);
        admit_turn_cut(b, 0, TURN, TAIL_ROLE);
        const std::vector<int32_t> whole1 = first(a, (size_t) n1);   // the slot's whole conversation
        const std::vector<int32_t> ck_root = first(a, (size_t) root_at);
        const std::vector<int32_t> ck_turn = first(a, (size_t) turn_at);
        // (the chain the fixed admission leaves: the root, then the turn checkpoint - path A's push order)
        Slot fixed;
        fixed.slot = 0;
        fixed.usable = true;
        fixed.ids = &whole1;
        Checkpoint cr; cr.ids = &ck_root; cr.complete = true;
        Checkpoint ct; ct.ids = &ck_turn; ct.complete = true;
        fixed.checks.push_back(cr);
        fixed.checks.push_back(ct);
        const auto got = pick(b, false, false, {fixed});
        check(got.tokens == root_at && got.checkpoint == 0,
              "chat 2 continues from the root: the whole 6,300-token system prompt is reused");
        // (today's chain: no root checkpoint - the turn checkpoint only, which holds chat 1's question)
        Slot today;
        today.slot = 0;
        today.usable = true;
        today.ids = &whole1;
        today.checks.push_back(ct);
        const auto none = pick(b, false, false, {today});
        check(none.tokens == 0,
              "today's chain reuses nothing on chat 2 - the reported \"0 reused\" (the turn cut is past the question)");
        const int64_t lens[2] = {root_at, turn_at};
        check(root_index(lens, 2, root_at) == 0, "the retention pin names the root's chain item");
    }

    // --- SAGUARO_CACHE_ROOT_RUN=0 keeps today's behaviour ----------------------------------------
    check(root_scan(a.data(), n1, TURN, MIN_ROOT, turn_at, false) == -1,
          "ROOT_RUN=0 on the 6.3K chat: the first boundary (600) is below the 2,048 floor -> nothing saved, "
          "exactly today's batch path");
    {   // the switch's solo semantics where the first boundary IS past the floor: =0 names the first
        // boundary, =1 (default) the end of the run.
        std::vector<int64_t> c;
        add_turn(c, SYS, 2100);         // a header + tools turn past the floor
        add_turn(c, SYS, 500);          // the client's system turn
        add_turn(c, USER, 20);
        add_turn(c, ASST, 10);          // the generation prompt (the run's end is BELOW the turn cut)
        const int64_t cut = admit_turn_cut(c, 0, TURN, TAIL_ROLE);
        check(root_scan(c.data(), c.size(), TURN, MIN_ROOT, cut, false) == 2100,
              "ROOT_RUN=0 past the floor: the first boundary (the pre-#9729 scan)");
        check(root_scan(c.data(), c.size(), TURN, MIN_ROOT, cut, true) == 2600,
              "ROOT_RUN=1 past the floor: the end of the run (the client system is covered)");
    }

    // --- a prompt past the 8,192 floor still gets its message-boundary checkpoint ----------------
    {   // the reporter's 10K row: the system run ends at 10,000 - the root and the message boundary are the
        // SAME position, so the row's reuse is unchanged (the checkpoint is now the root's, which retention
        // pins instead of evicting first).
        std::vector<int64_t> d;
        const int64_t cut10 = chat(d, 600, 9400);
        const int64_t msg = message_checkpoint_boundary(d, 0, cut10, TURN);
        check(cut10 == 10020 && msg == 10000,
              "10K chat: the message-boundary scan still names the 10,000 boundary (the floor is untouched)");
        check(root_scan(d.data(), d.size(), TURN, MIN_ROOT, cut10, true) == msg,
              "the root is the same position: the 10K row's reuse is kept, now pinned as the root");
        check(root_length(d.data(), d.size(), TURN, MIN_ROOT, true) == msg,
              "the retention pin agrees on the 10K chat too");
    }
    {   // and where the two are DIFFERENT positions - a returning conversation re-read from 0 (its slot was
        // evicted): the root is the system prompt's end, the message boundary the LAST user turn's start
        // (within max_tail of the turn cut, past the floor).  Both exist, the root first - the read saves
        // the root, then the message boundary, then the turn cut.
        std::vector<int64_t> e;
        add_turn(e, SYS, 600);          // header + tools
        add_turn(e, SYS, 7700);         // the client's system: the run ends at 8,300, past both floors
        add_turn(e, USER, 100);         // the first question
        add_turn(e, ASST, 50);          // its reply
        add_turn(e, USER, 20);          // the returning question (the message boundary's position)
        add_turn(e, ASST, 10);          // the generation prompt
        const int64_t cut2 = admit_turn_cut(e, 0, TURN, TAIL_ROLE);
        const int64_t msg = message_checkpoint_boundary(e, 0, cut2, TURN);
        const int64_t rt = root_scan(e.data(), e.size(), TURN, MIN_ROOT, cut2, true);
        check(rt == 8300 && msg == 8450 && rt != msg,
              "a returning conversation: the root (8,300) and the message boundary (8,450) are both named, apart");
        check(root_length(e.data(), e.size(), TURN, MIN_ROOT, true) == rt,
              "the retention pin names the root, not the message boundary");
    }

    // --- the folded shape is unaffected ----------------------------------------------------------
    {   // one leading system turn (a template that folds its system messages): the run's end IS the first
        // boundary - the root is the same position the first-boundary scan names.
        std::vector<int64_t> f;
        add_turn(f, SYS, 6300);         // header + tools + the client's system, folded into one turn
        add_turn(f, USER, 20);
        add_turn(f, ASST, 10);
        const int64_t cut = admit_turn_cut(f, 0, TURN, TAIL_ROLE);
        const int64_t rt = root_scan(f.data(), f.size(), TURN, MIN_ROOT, cut, true);
        check(rt == 6300 && rt == leading_run_end(f.data(), f.size(), TURN, cut),
              "folded shape: the root is the single system turn's boundary, unchanged");
    }

    std::printf("root_batch_test %s (%d checks)\n", g_fail == 0 ? "OK" : "FAILED", g_checks);
    return g_fail == 0 ? 0 : 1;
}