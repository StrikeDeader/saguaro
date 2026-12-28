// models/qfn/tests/qfn_lookup_test.cpp - the drafts copied from the conversation's text (qfn_lookup.hpp). No GPU.
#include "../qfn_lookup.hpp"

#include <cstdio>

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) ++failures, std::printf("FAIL: %s\n", what);
    };
    std::vector<int32_t> text;
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 40; ++i) text.push_back(100 + i);
    const std::span<const int32_t> seen(text.data(), text.size() - 20);   // ... 119, and 120 comes next

    saguaro::model::qfn::TextDrafts t(2, 3, 5);
    check(t.most() == 4, "a window of 5 holds 4 drafts");
    auto pick = [&](int32_t first, int room, int sure = 2) {
        std::vector<int32_t> d = {first, 7, 0, 0, 0};
        std::vector<float> q(5, 0.5f);
        const int n = t.pick(0, seen, 120, 1, room, d.data(), q.data(), 2, sure);
        d.resize((size_t) n);
        return d;
    };
    check(pick(121, 4) == std::vector<int32_t>({121, 122, 123, 124}), "repeated text is copied, longer than the MTP's drafts");
    t.learn(5, 40);
    check(t.windows() == 1 && t.taken() == 4 && t.offered() == 4, "a copied window is counted");
    check(pick(121, 3) == std::vector<int32_t>({121, 122, 123}), "never more than the row has room for");
    t.forget();
    check(pick(55, 4) == std::vector<int32_t>({55, 7}), "the MTP's first draft disagrees: its drafts stay");
    check(pick(55, 4, 1) == std::vector<int32_t>({55}), "only the sure ones");
    t.learn(1, 30);
    check(t.windows() == 1, "a window without a copy is not counted");
    std::vector<int32_t> d(5, 0);
    check(t.pick(1, seen, 120, 2, 4, d.data(), nullptr, 0, 0) == 0, "no MTP draft: none copied");
    // the window ahead: what followed the window's own tokens before
    int32_t next[8] = {};
    int match = 0;
    const std::vector<int32_t> window = {121, 122, 123};
    t.follow(0, seen, 120, 1);
    check(t.after(0, window, 4, next, match) == 4 && next[0] == 124 && next[3] == 127 && match >= 3, "the text after the window's tokens");
    check(pick(121, 4) == std::vector<int32_t>({121, 122, 123, 124}), "asking ahead changes nothing for the window itself");
    const std::vector<int32_t> other = {121, 9, 9};
    check(t.after(0, other, 4, next, match) == 0 && match == 0, "a window that left the earlier text: nothing");
    std::printf(failures == 0 ? "qfn_lookup_test: OK\n" : "qfn_lookup_test: %d FAILED\n", failures);
    return failures != 0;
}
