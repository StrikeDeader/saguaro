// @rule LIFE-I5
// P125v: which idle batch slot an admission beside the decoding slots takes its prefix from
// (include/saguaro_qfn/program/admit_reuse.hpp): the deepest state a prompt continues from, the guards that make a
// slot's state unusable, and what a checkpoint of a slot counts for.  The case it was written for (mangonel,
// 11-28): turn 1 ended in slot 0 (66 tokens and its reply), its follow-up was sent to an empty slot 4 while
// slot 2 decoded another conversation, and the read beside the slots took nothing from slot 0 - 210 prompt
// tokens, 0 reused.  The views hold pointers (a slot's conversation can be 300K tokens long), so every token
// vector here outlives the picks that read it.
#include "saguaro_qfn/program/admit_reuse.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::program::admit_reuse::pick;
using strata::program::admit_reuse::Slot;
using strata::program::admit_reuse::Checkpoint;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

std::vector<int64_t> prompt(size_t n) {   // distinct tokens, so no two prefixes match by accident
    std::vector<int64_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = (int64_t) (1000 + i);
    return p;
}
std::vector<int32_t> first(const std::vector<int64_t>& p, size_t k) {
    std::vector<int32_t> v(k < p.size() ? k : p.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t) p[i];
    return v;
}
std::vector<int32_t> rewrote(const std::vector<int64_t>& p, size_t k) {   // the same start, last token other
    std::vector<int32_t> v = first(p, k);
    if (!v.empty()) v.back() = 7777;
    return v;
}

Slot kept(int slot, const std::vector<int32_t>& ids) {   // an idle slot whose sessions hold `ids`
    Slot s;
    s.slot = slot;
    s.usable = true;
    s.ids = &ids;
    return s;
}
void add(Slot& s, const std::vector<int32_t>& ids, bool images = false, bool complete = true, int rope = 0) {
    Checkpoint c;
    c.ids = &ids;
    c.images = images;
    c.complete = complete;
    c.rope_level = rope;
    s.checks.push_back(c);
}
}  // namespace

int main() {
    setenv("SAGUARO_YARN_PLAIN_REUSE", "1000", 1);   // pinned before the first yarn_plain_skips (its static)
    const std::vector<int64_t> p = prompt(210);      // the follow-up: 210 tokens, starting with all of turn 1
    const std::vector<int32_t> none;
    const std::vector<int32_t> turn1 = first(p, 191);
    const std::vector<int32_t> older = first(p, 120);
    const std::vector<int32_t> cut60 = first(p, 60);
    const std::vector<int32_t> whole = first(p, 210);
    const std::vector<int32_t> wrong = rewrote(p, 190);
    const std::vector<int32_t> ck180 = first(p, 180);
    const std::vector<int64_t> p520 = prompt(520), p6100 = prompt(6100);
    const std::vector<int32_t> ya500 = first(p6100, 500), ya6000 = first(p6100, 6000);

    // the reported case: slot 0 holds turn 1 (a prefix of the prompt), the read went to the empty slot 4
    {
        const auto got = pick(p, false, false, {kept(0, turn1), kept(1, none)});
        check(got.slot == 0 && got.tokens == 191 && got.checkpoint == SIZE_MAX,
              "an idle slot holding the prompt's start is taken whole");
    }
    {   // nothing holds any of it: read the prompt from token 0
        const auto got = pick(p, false, false, {kept(0, none)});
        check(got.slot == -1 && got.tokens == 0, "nothing held: no source");
    }
    {   // as long as the prompt, but one token rewritten
        const auto got = pick(p, false, false, {kept(0, wrong)});
        check(got.slot == -1, "a slot whose tokens are not this prompt's start is not a source");
    }
    {   // of two slots holding just as much, the lower index (a deterministic choice; the requested slot is
        // never on the list - the caller's `usable` excludes it, what it holds is its read's own resume)
        const auto got = pick(p, false, false, {kept(4, turn1), kept(0, turn1)});
        check(got.slot == 0, "two slots of the same depth: the lower slot index");
    }
    {   // a checkpoint deeper than what a slot holds whole (its conversation moved on past a rewritten tail)
        Slot s1 = kept(1, cut60);
        add(s1, ck180);
        const auto got = pick(p, false, false, {kept(0, cut60), s1});
        check(got.slot == 1 && got.tokens == 180 && got.checkpoint == 0,
              "a checkpoint deeper than the slot's whole conversation, with its index");
    }
    {   // and a checkpoint shallower than it is not the source
        Slot s = kept(0, turn1);
        add(s, older);
        const auto got = pick(p, false, false, {s});
        check(got.tokens == 191 && got.checkpoint == SIZE_MAX, "the deeper of a slot's two states");
    }
    {   // the guards, told to the view as `usable`: a slot that is decoding, being read, holding a read that gave
        // way there, tainted by #879, holding pictures, or read with another control vector
        Slot s = kept(0, turn1);
        s.usable = false;
        const auto got = pick(p, false, false, {s});
        check(got.slot == -1, "an unusable slot is no source, however deep it holds the prompt");
    }
    {
        const auto got = pick(p, true, false, {kept(0, turn1)});
        check(got.slot == -1, "a prompt with pictures takes no slot's cells");
    }
    {
        const auto got = pick(p, false, false, {kept(0, whole)});
        check(got.slot == -1, "a source is at most n-1 tokens (the last one is the slot's first row)");
    }
    {   // a checkpoint inside a picture conversation, or one whose stage parts are not all there
        Slot a = kept(1, none);
        add(a, ck180, true);
        Slot b = kept(2, none);
        add(b, ck180, false, false);
        Slot c = kept(3, none);
        add(c, ck180, false, true);
        const auto got = pick(p, false, false, {a, b, c});
        check(got.slot == 3 && got.tokens == 180, "a picture checkpoint or an incomplete one is not taken");
    }
    {   // SAGUARO_YARN_ELASTIC: a prompt that stays plain goes on with its own conversation at YaRN (its deepest
        // checkpoint) but passes over a shallower one under SAGUARO_YARN_PLAIN_REUSE (1000 here)
        Slot s = kept(0, cut60);
        add(s, ya500, false, true, 1);
        add(s, ya6000, false, true, 1);
        check(pick(p6100, false, true, {s}).tokens == 6000,
              "a plain prompt takes its conversation's deepest checkpoint at YaRN");
        const auto over = pick(p520, false, true, {s});
        check(over.tokens == 60, "a plain prompt passes over a shallower YaRN checkpoint, and its slot's whole state stands");
        check(pick(p520, false, false, {s}).tokens == 500, "a prompt that reads at YaRN takes it");
    }
    std::printf("admit_reuse_test: %d checks\n", checks);
    return 0;
}
