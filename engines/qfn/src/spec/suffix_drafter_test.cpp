// src/spec/suffix_drafter_test.cpp - plan v0.3 P6: suffix-lookup drafter tests and an offline simulation.
//
//   suffix_drafter_test                      unit tests
//   suffix_drafter_test --simulate [--k K] FILE.ids ...
//
// The simulation replays text as if a model had produced it: each step drafts up to K tokens, accepts the
// prefix that matches the true next tokens, and commits that prefix plus one model token (the verify pass's
// bonus). tokens/step is the lookup drafter's ceiling speedup on that text when a K+1-token verify costs the same
// as a 1-token step. Two regimes per file:
//   continue  history = first half of the prompt; generate its second half (natural continuation)
//   copy      history = the whole prompt; generate its middle third again (output quoting input: edits)
// No model runs; this measures the drafter on text, not on the model's own outputs.
#include "saguaro_qfn/spec/suffix_drafter.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using strata::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

struct Sim { long steps = 0, tokens = 0, proposals = 0, accepted = 0; };

Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& target, int K) {
    SuffixDrafter d(3, 32, history.size() + target.size() + 16);
    d.append(history.data(), history.size());
    Sim s;
    std::vector<int32_t> draft(K);
    size_t i = 0;
    while (i < target.size()) {
        const int n = d.propose(K, draft.data());
        int a = 0;
        while (a < n && i + a < target.size() && draft[a] == target[i + a]) ++a;
        if (n > 0) { ++s.proposals; s.accepted += a; }
        const size_t commit = std::min(target.size() - i, (size_t) a + 1);
        d.append(&target[i], commit);
        i += commit;
        s.tokens += (long) commit;
        ++s.steps;
    }
    return s;
}

void unit_tests() {
    {   // a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // periodic text: the continuation may run into the current suffix
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6];
        const int n = d.propose(6, out);
        check(n >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
    }
    {   // bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {
        // --lookup-chain: the match continues from the drafts appended to the history, which stays unchanged
        SuffixDrafter d(3, 32, 256);
        const int32_t hist[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2};
        d.append(hist, sizeof(hist) / sizeof(hist[0]));
        const int32_t drafts[] = {3, 4};
        int32_t out[8] = {};
        const int k = d.propose_after(drafts, 2, 3, out);
        check(k == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7, "propose_after continues after the drafts");
        check(d.last_match() >= 4, "propose_after match length counts the drafts");
        check(d.size() == sizeof(hist) / sizeof(hist[0]), "propose_after leaves the history unchanged");
        const int32_t miss[] = {99, 98, 97};
        check(d.propose_after(miss, 3, 3, out) == 0, "propose_after without a match proposes nothing");
        // the plain proposal is unaffected: the history's own suffix (52, 1, 2) has no earlier occurrence
        check(d.propose(3, out) == 0, "propose after propose_after");
        check(d.propose_after(nullptr, 0, 3, out) == d.propose(3, out), "propose_after with no drafts == propose");
    }
    {   // Basalt #2403: the shortcut's token test is the window's own room - a window of 8 needs 7 proposals,
        // which it can carry; a fixed LONG_ORDER test could never pass in a window of 8
        check(SuffixDrafter::fill_tokens(8) == 7, "a window of 8 asks for 7 proposals");
        check(SuffixDrafter::fill_tokens(9) == 8 && SuffixDrafter::fill_tokens(16) == SuffixDrafter::LONG_ORDER,
              "a wider window asks for at most LONG_ORDER");
        check(SuffixDrafter::fill_tokens(4) == 3 && SuffixDrafter::fill_tokens(2) == 1, "a narrow window asks for its own room");
        std::vector<int32_t> doc;   // a 16-token stretch quoted once more: a 16-token match behind the tail
        for (int i = 0; i < 32; ++i) doc.push_back(7000 + i);
        for (int i = 0; i < 16; ++i) doc.push_back(7000 + i);
        SuffixDrafter d;
        d.append(doc.data(), doc.size());
        int32_t out[16] = {};
        const int k = d.propose(SuffixDrafter::fill_tokens(8), out);
        check(d.last_match() == 16 && k == 7, "a window of 8 carries 7 proposals behind a 16-token match");
        check(k < SuffixDrafter::LONG_ORDER, "the fixed LONG_ORDER test could not pass in a window of 8");
        check(out[0] == 7016 && out[6] == 7022, "the proposals are the quoted stretch's continuation");
    }
    {   // Basalt #2403: the shortcut's own test - a long match, proposals that fill the window, a trusting policy,
        // and no grammar
        using S = SuffixDrafter;
        check(S::replaces_launch(16, 7, 8, true, false), "a window of 8 with 7 proposals skips the launch");
        check(S::replaces_launch(16, 8, 9, true, false), "a window of 9 with 8 proposals also skips: the old fixed test passed here");
        check(!S::replaces_launch(16, 6, 8, true, false), "one proposal short of the window's fill does not skip");
        check(!S::replaces_launch(16, 7, 16, true, false), "a wider window asks for LONG_ORDER proposals, not its own room");
        check(S::replaces_launch(16, 8, 16, true, false), "a wider window with LONG_ORDER proposals skips");
        check(!S::replaces_launch(15, 7, 8, true, false), "a match under twice LONG_ORDER does not skip");
        check(!S::replaces_launch(16, 7, 8, false, false), "a policy that distrusts the lookup does not skip");
        check(!S::replaces_launch(16, 7, 8, true, true), "a grammar request never skips: its prune needs the neural drafts");
        check(!S::replaces_launch(16, 0, 1, true, false) && !S::replaces_launch(16, 0, 0, true, false),
              "a window of one or none never skips: it carries no proposal");
    }
    {   // randomized soundness (run under ASan/UBSan in CI-like builds): small vocabularies repeat a lot, tiny tables fill up,
        // propose_after is interleaved; every proposal must be a real earlier continuation of the matched suffix
        uint64_t rng = 0x243F6A8885A308D3ull;
        auto next = [&rng] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        long proposals = 0, bad = 0;
        for (int round = 0; round < 300; ++round) {
            const int vocab = 2 + (int) (next() % 6), min_m = 3 + (int) (next() % 3);
            const size_t cap = 8 + (size_t) (next() % 200);   // often far below the history: the table fills
            SuffixDrafter d(min_m, 4 + (int) (next() % 40), cap);
            std::vector<int32_t> hist;
            for (int step = 0; step < 400; ++step) {
                const int burst = 1 + (int) (next() % 3);
                for (int b = 0; b < burst; ++b) {
                    const int32_t t = hist.size() > 8 && (next() % 3) == 0 ? hist[hist.size() - 1 - (size_t) (next() % 8)]
                                                                           : (int32_t) (next() % (uint64_t) vocab);
                    hist.push_back(t);
                    d.append(t);
                }
                const int max_k = 1 + (int) (next() % 8);
                int32_t out[16] = {};
                int32_t extra[3] = {};
                const int n_extra = (int) (next() % 4);
                for (int e = 0; e < n_extra; ++e) extra[e] = (int32_t) (next() % (uint64_t) vocab);
                const int k = n_extra > 0 && (next() % 2) ? d.propose_after(extra, n_extra, max_k, out) : d.propose(max_k, out);
                if (k < 0 || k > max_k) { ++bad; continue; }
                if (d.size() != hist.size()) { ++bad; continue; }
                if (k == 0) continue;
                ++proposals;
                const int m = d.last_match();
                if (m < min_m) { ++bad; continue; }
                // the same query through propose() on the history (no extra tokens) must agree with the invariant too
                bool found = false;
                for (size_t p = 0; p + 1 < hist.size() + (size_t) n_extra && !found; ++p) {
                    // candidate continuation hist[p+1 ..] after a suffix of length m that ends at p
                    bool match = true;
                    for (int t = 0; t < k && match; ++t) {
                        const size_t at = p + 1 + (size_t) t;
                        const int32_t v = at < hist.size() ? hist[at] : (at - hist.size() < (size_t) n_extra ? extra[at - hist.size()] : -1);
                        match = v == out[t];
                    }
                    found = match;
                }
                if (!found) ++bad;
            }
        }
        check(bad == 0, "randomized proposals are real continuations within bounds");
        check(proposals > 1000, "randomized test exercised proposals");
    }
    {   // burst-a: the forward cursor's re-lock.  The history holds an older occurrence of the current
        // suffix's tail (5 tokens shared, at p1 = 5) and a newer one (4 shared, at p2), the cursor locked on
        // p1 in a first proposal; with the streak gate up the newer candidate's +16 re-lock bonus re-locks
        // the lookup onto it (the unchanged text past an edit), with the gate down or the switch off the
        // older, longer match still wins - exactly as before.
        auto build = [](int filler) {
            std::vector<int32_t> v;
            for (int32_t t : {99, 11, 12, 13, 14, 15}) v.push_back(t);   // the older occurrence, p1 = 5
            for (int i = 0; i < filler; ++i) v.push_back(200 + i);       // unique filler: no other candidates
            for (int32_t t : {98, 12, 13, 14, 15}) v.push_back(t);       // the newer occurrence
            return v;
        };
        auto run = [&](int filler, bool on, bool gate, int32_t* out, int max_k) {
            std::memset(out, 0, 16 * sizeof(int32_t));
            SuffixDrafter d(3, 64, 4096);
            if (on) { d.set_burst_edit(true); d.set_burst_active(gate); }
            const std::vector<int32_t> v = build(filler);
            d.append(v.data(), v.size());
            d.propose(8, out);                       // phase 1: lock the cursor on the older occurrence
            const int32_t hunk[] = {97};             // phase 2: the edit - novel tokens, then the text resumes
            d.append(hunk, 1);
            const int32_t tail[] = {11, 12, 13, 14, 15};
            d.append(tail, 5);
            d.propose(max_k, out);
            return d.cursor();
        };
        {   // the gate up: the re-lock takes the newer, shorter match (out[0] is the edit's first token)
            int32_t on_out[16] = {};
            run(10, true, true, on_out, 8);
            check(on_out[0] == 97, "burst: the re-lock bonus takes the unchanged text past the edit");
        }
        {   // the gate down: the older, longer match wins, as it always did
            int32_t off_out[16] = {};
            run(10, true, false, off_out, 8);
            check(off_out[0] == 200, "burst: with the streak gate down the older match still wins");
            int32_t sw_out[16] = {};
            run(10, false, false, sw_out, 8);
            check(std::memcmp(off_out, sw_out, sizeof(off_out)) == 0,
                  "burst: the switch off is byte-identical to the gate down");
        }
        {   // the cursor follows the lock, and the window's far edge: filler+5 tokens past the cursor
            // (512: inside, the bonus; 513: outside, no bonus)
            int32_t in_out[16] = {}, out_out[16] = {};
            const long long c1 = run(507, true, true, in_out, 8);
            const long long c2 = run(508, true, true, out_out, 8);
            check(c1 > 0 && in_out[0] == 97, "burst: a candidate kRelockWindow past the cursor re-locks");
            check(c2 > 0 && out_out[0] == 200, "burst: one past the window the bonus is not given");
        }
        {   // a much longer older match outranks the bonus (21 shared tokens vs 4 + 16)
            SuffixDrafter d(3, 64, 4096);
            d.set_burst_edit(true);
            d.set_burst_active(true);
            std::vector<int32_t> v;
            v.push_back(99);
            v.push_back(96);
            for (int i = 20; i <= 35; ++i) v.push_back(i);
            for (int32_t t : {11, 12, 13, 14, 15}) v.push_back(t);   // the older occurrence ends here
            for (int i = 0; i < 10; ++i) v.push_back(200 + i);
            for (int32_t t : {98, 12, 13, 14, 15}) v.push_back(t);   // the newer one, len 4
            d.append(v.data(), v.size());
            int32_t out[32] = {};
            d.propose(8, out);                       // phase 1: the cursor locks on the older occurrence
            const int32_t hunk[] = {97};
            d.append(hunk, 1);
            for (int i = 20; i <= 35; ++i) d.append(i);
            const int32_t tail[] = {11, 12, 13, 14, 15};
            d.append(tail, 5);
            const int k = d.propose(8, out);
            check(d.last_match() == 21 && k > 0 && out[0] == 200,
                  "burst: a match 16+ longer than the newer one still wins");
        }
        {   // reset() disarms the cursor; turning the switch off disarms it too
            SuffixDrafter d(3, 32, 256);
            d.set_burst_edit(true);
            d.set_burst_active(true);
            const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 10, 11, 12};
            d.append(doc.data(), doc.size());
            int32_t out[4];
            check(d.propose(3, out) > 0 && d.cursor() >= 0, "burst: the cursor locks on the first proposal");
            d.reset();
            check(d.cursor() == -1, "burst: reset() disarms the cursor");
            d.append(doc.data(), doc.size());
            d.propose(3, out);
            d.set_burst_edit(false);
            check(d.cursor() == -1 && !d.burst_edit(), "burst: the switch off disarms the cursor");
        }
        {   // randomized: with the gate down the switch changes nothing; with it up every proposal is still
            // a real earlier continuation (the soundness invariant, edited histories included)
            uint64_t rng = 0x9E3779B97F4A7C15ull;
            auto next = [&rng] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
            long bad = 0, compared = 0, edits = 0;
            for (int round = 0; round < 100; ++round) {
                const int vocab = 3 + (int) (next() % 8);
                SuffixDrafter off(3, 24, 4096), on(3, 24, 4096);
                on.set_burst_edit(true);
                std::vector<int32_t> hist;
                for (int step = 0; step < 200; ++step) {
                    int32_t t;
                    if (hist.size() > 8 && (next() % 4) == 0) {   // an edit: novel tokens, then a resume
                        ++edits;
                        t = (int32_t) (vocab + 100 + (int) (next() % 50));
                        hist.push_back(t);
                        off.append(t);
                        on.append(t);
                        const int32_t resume[3] = {hist[hist.size() - 4 - (size_t) (next() % 3)],
                                                   hist[hist.size() - 3], hist[hist.size() - 2]};
                        // the resume repeats a recent stretch, so the re-lock has candidates to find
                        for (int32_t r : resume) { hist.push_back(r); off.append(r); on.append(r); }
                        continue;
                    }
                    t = hist.size() > 8 && (next() % 3) == 0 ? hist[hist.size() - 1 - (size_t) (next() % 8)]
                                                             : (int32_t) (next() % (uint64_t) vocab);
                    hist.push_back(t);
                    off.append(t);
                    on.append(t);
                    on.set_burst_active((next() % 3) == 0);
                    int32_t o1[8] = {}, o2[8] = {};
                    const int k1 = off.propose(5, o1);
                    const int k2 = on.propose(5, o2);
                    if (!on.burst_active()) {   // the gate down: byte-identical to the switch off
                        ++compared;
                        if (k1 != k2 || std::memcmp(o1, o2, sizeof(o1)) != 0
                            || off.last_match() != on.last_match()) ++bad;
                    } else if (k2 > 0) {
                        const int m = on.last_match();
                        if (m < 3) ++bad;
                        bool found = false;
                        for (size_t p = 0; p + 1 < hist.size() && !found; ++p) {
                            bool match = true;
                            for (int x = 0; x < k2 && match; ++x) {
                                const size_t at = p + 1 + (size_t) x;
                                match = at < hist.size() && hist[at] == o2[x];
                            }
                            found = match;
                        }
                        if (!found) ++bad;
                    }
                }
            }
            check(bad == 0 && compared > 500 && edits > 50, "burst: randomized gate-down identity and re-lock soundness");
        }
    }
    {   // set_hold: a passage followed by more than WAYS places that share its trigram
        std::vector<int32_t> h;
        for (int i = 0; i < 40; ++i) h.push_back(i == 20 ? 7 : i == 21 ? 8 : i == 22 ? 9 : 100 + i);
        for (int r = 0; r < SuffixDrafter::WAYS + 2; ++r) for (int32_t t : {7, 8, 9, 500 + r}) h.push_back(t);
        for (bool hold : {false, true}) {
            SuffixDrafter d(3, 32, 256);
            d.set_hold(hold);
            d.append(h.data(), h.size());
            int32_t out[8];
            d.append(&h[0], 20);          // the copy, up to the repeated trigram
            check(d.propose(3, out) == 3 && out[0] == 7 && out[2] == 9, "hold: the copy is found");
            d.append(&h[20], 3);
            const int n = d.propose(4, out);
            check(n > 0 && (out[0] == h[23]) == hold, "hold: the passage is kept through a repeated trigram");
            check(!hold || d.last_match() == 23, "hold: the passage's match length");
            const int32_t other[] = {900, 901, 902};
            d.append(other, 3);
            check(d.propose(4, out) == 0, "hold: text that left the passage proposes nothing");
            d.reset();
            d.append(&h[0], 4);
            check(d.propose(4, out) == 0, "hold: a reset forgets the passage");
        }
    }
    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--simulate") == 0) {
        int K = 8, first = 2;
        if (argc > 3 && std::strcmp(argv[2], "--k") == 0) { K = std::atoi(argv[3]); first = 4; }
        std::printf("%-28s %8s | %-44s | %-44s\n", "prompt", "tokens", "continue: tok/step  proposals  acc/proposal",
                    "copy: tok/step  proposals  acc/proposal");
        for (int f = first; f < argc; ++f) {
            const std::vector<int32_t> ids = read_ids(argv[f]);
            if (ids.size() < 64) continue;
            const size_t half = ids.size() / 2;
            const Sim c = simulate({ids.begin(), ids.begin() + half}, {ids.begin() + half, ids.end()}, K);
            const size_t a = ids.size() / 3, b = 2 * ids.size() / 3;
            const Sim p = simulate(ids, {ids.begin() + a, ids.begin() + b}, K);
            const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
            std::printf("%-28s %8zu | %8.2f %10.1f%% %10.2f              | %8.2f %10.1f%% %10.2f\n", name, ids.size(),
                        (double) c.tokens / c.steps, 100.0 * c.proposals / c.steps,
                        c.proposals ? (double) c.accepted / c.proposals : 0.0, (double) p.tokens / p.steps,
                        100.0 * p.proposals / p.steps, p.proposals ? (double) p.accepted / p.proposals : 0.0);
        }
        return 0;
    }
    unit_tests();
    return g_fail ? 1 : 0;
}
