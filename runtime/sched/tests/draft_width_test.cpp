// The step's draft width follows the measured acceptance and step times.
#include "saguaro/sched/draft_width.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

using namespace saguaro::sched;

static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d: %s\n", __LINE__, #c); ++bad; } } while (0)

// `rounds` steps of `rows` chats; every draft holds while its index is below `holds`.  The last width chosen.
static int drive(DraftWidth& w, std::vector<DraftRates>& rates, int rows, int holds, double base, double cell,
                 int rounds) {
    const std::vector<float> p = {0.95f, 0.8f, 0.6f, 0.45f, 0.3f, 0.2f, 0.2f};
    int width = 0;
    for (int i = 0; i < rounds; ++i) {
        std::vector<DraftWidth::RowDrafts> d;
        for (int r = 0; r < rows; ++r) d.push_back({p, &rates[(size_t) r]});
        width = w.choose(d, rows, 1000);
        w.observe_cost(rows, width, 1000, base + cell * rows * width);
        for (int r = 0; r < rows; ++r)   // (width 1: the first draft against the token picked)
            w.observe_row(rates[(size_t) r], std::span<const float>(p).first((size_t) std::max(1, width - 1)),
                          std::min(holds, std::max(1, width - 1)));
    }
    return width;
}

// Recorded on Glimmer 30B (default sampling, every draft verified): a step is the count that held ('a' = 0) and the
// drafts' probabilities in eighths, to four past the last that held.
const char kThinking[] =
    "h77577354646p465777777777777p777777777777777p777777777777777l777777776773344p777777777774476k77777777743773c"
    "743437a2217a2371d5473757a6142a1235a5567b34761c736262c772772a5232c472617c736272a7427b72474c573775a2737c717374"
    "a3337b76777h77677775777m777777777717714c724225c743222a2722b76143b32222a1651b74714c474714a2367b75277e77724325"
    "b54245a5775b77772c747373b73515b75233a4754b45417b72152a2111b73253a2747f776745565d7174772a5772a4777d7772321b73"
    "235a4471b74716c714267a5177a6447a4763a3776d1776222a5112c734336a3726c572513c762567a4775d4763232d5562242a5261b7"
    "3461d5377473b73453a6776c771434b74243a2244b44377a2245a2763d7753252a6124c772257a5217c651473c572323a7522b73374b"
    "77336a6272c737257c675312a3312a2326b33127a4474a4731b74212b74423a4725a6446a2622b34267a1375c562574c475222b76347"
    "b22731a5741c772223a5324b73152b56257b74223b71424c753562b55715c743337d4752342a3225b65337a5775a1715b77375a6725b"
    "67337c446533a4732a2734a7474a5715b74436b42643b63632c671625a7446a5363a6726b73726a6752b55262a7773b76242a2222d56"
    "41626";
const char kProse[] =
    "k77577777732755b63777a2775i776777774636a7754c221644a5574a6417b71765d3772333b72722b72234a5537c747213a1173b743"
    "53a2733a2435b72622b62422a1767b74473b72251b72441b77442a2445a1653a1342a5343a5344f774543462a7164a2456a6643b6477"
    "4e67724231a2443c422215b33732a4733b76222c754471a3242b71362a2333a7633d5765574b75723a3236a3577d7775565a7771a572"
    "7a4466c773344b74616a1765b75576c714133b45425b74771c775364b73774a6673b77735b75177d7673635b64565c766537b43772c7"
    "71364b27226a4374a4635d7771645b76273d7452773a3371b73577e77775721d7711464b57724b73372b77342b62723a6342b73323a5"
    "241a3433a2422a2464b73422a4236a3237a3453b42626b45452a2473b47367a2411b74441b55331d5354342a3574d3777473b65536b4"
    "6337c725457b73332c643645a2353a4535e73536243b63743b76441c345333b23322a6722a7246a3441";
const char kCode[] =
    "g7777773777a5777p777777777777777d7466436c754777f676432543a4376a4764d7555375d5672252c563324d5754123b76526e377"
    "76335e77773746d7745757c776777a3774d7776772a4767d4472544b77341d7675675e77777343a4346a5522c662635d5735337p7777"
    "77777777767c737767c775477a5767c777747m777777774747774k77777777776674o777777777777777n777777777777567p7777777"
    "77777777p777777777777567p777777777777777l777777777776567e57777577p777777777777777m777777777777777g7777776677"
    "l777777777775773p777777777777777p777777777777777p777777777777777p777767777777577p777777777777775j77777777747"
    "77j7777777776777j7777777775754p777777777777777p777777777777777p777777777777777p777777777777777j7777777777375"
    "b76557b73577b56777n2777777777777";
const char kToolCall[] =
    "b74775f777775747p777777777777777p777777777777777p777777777777777l777777777777733f757577454b76675a5777f777774"
    "232b44333a2124b72536c773321c435577b77777e77733574p777777777757657e77776637d7774545a5772a7675g7772766777b7676"
    "6a5737e77777777b77777b77777p777777777777777p777777777777777b74375b77777f677775377e77577777d7555273c777677a27"
    "46a7776b74774e77747777e77774277a3222d7777777b71576b74677a7764b67777e77777777e77777777a3777c677673b77755p7375"
    "77777777777a6777f777777777l777777777763475k77777777774777p777777777777777g5777777777i77777777";

struct Machine { double draft, bare, cell, brief = 0.8; };   // ms: the draft pass, a step without it, each further cell of a chat; a short pass's share of a full one

struct Replay {
    std::vector<int> asked;   // per step: the drafts, 0: none
    int unused = 0;           // draft passes of which the step took none
    double ms = 0;
    int tokens = 0;
};

/// The policy over chats of recorded text side by side, until the first ends; mode 0: as written, 1: always drafting,
/// 2: never.  full: every proposal at its full length.
Replay replay(const std::vector<std::string>& chats, const Machine& m, int mode = 0, bool full = false) {
    struct Chat {
        const char* s;
        std::vector<float> p;   // the recorded step's proposal,
        int holds = -1, at = 0; // how much of it holds, and the place in it
        DraftRates rates;
        bool next() {
            if (at <= holds) return true;
            if (*s == 0) return false;
            holds = *s++ - 'a';
            at = 0;
            p.clear();
            for (; *s >= '0' && *s <= '7'; ++s) p.push_back(((float) (*s - '0') + 0.5f) / 8.0f);
            return true;
        }
    };
    const int rows = (int) chats.size();
    DraftWidth w(rows, 16);
    std::vector<Chat> c;
    for (const std::string& s : chats) c.push_back({s.c_str(), {}, -1, 0, {}});
    Replay out;
    for (;;) {
        for (Chat& x : c)
            if (!x.next()) return out;
        std::vector<DraftRates*> rates;
        for (Chat& x : c) rates.push_back(&x.rates);
        const bool ask = mode == 0 ? w.propose(rates, rows, 0) : mode == 1;
        const int most = full ? 15 : w.ask(rates);
        const double draft = m.draft * (most < 15 ? m.brief : 1.0);
        int width = 1;
        double ms = m.bare;
        std::vector<int> ok((size_t) rows, 0);
        if (ask) {
            std::vector<DraftWidth::RowDrafts> d;
            for (Chat& x : c) {
                const auto p = std::span<const float>(x.p).subspan(std::min((size_t) x.at, x.p.size()));
                d.push_back({p.first(std::min(p.size(), (size_t) most)), &x.rates});
            }
            width = w.choose(d, rows, 0);
            ms += draft + m.cell * (width - 1);
            for (size_t i = 0; i < c.size(); ++i) {
                const int offered = std::min((int) d[i].p.size(), width - 1), holds = c[i].holds - c[i].at;
                ok[i] = std::min(holds, offered);
                if (const size_t seen = std::min(d[i].p.size(), (size_t) std::max(1, offered)); seen > 0)
                    w.observe_row(c[i].rates, d[i].p.first(seen), std::min(holds, (int) seen));
                w.observe_proposal(c[i].rates, ok[i], rows, rows, width, 0);
            }
            w.observe_cost(rows, width, 0, ms, draft);
        } else w.observe_undrafted(rows, 0, ms);
        out.asked.push_back(ask ? most : 0);
        out.unused += ask && width == 1;
        out.ms += ms;
        for (size_t i = 0; i < c.size(); ++i) {
            out.tokens += ok[i] + 1;
            c[i].at += ok[i] + 1;
        }
    }
}

int main() {
    {   // cells almost free and every draft holds: the full window; the same drafts failing: a short one
        DraftWidth w(4, 8);
        std::vector<DraftRates> r(4);
        CHECK(drive(w, r, 1, 7, 50, 0.5, 200) == 8);
        CHECK(drive(w, r, 1, 1, 50, 5, 200) <= 3);
    }
    {   // dear cells, nothing holds: no drafts
        DraftWidth w(4, 8);
        std::vector<DraftRates> r(4);
        CHECK(drive(w, r, 4, 0, 40, 6, 200) == 1);
        CHECK(drive(w, r, 4, 7, 40, 1, 800) >= 6);   // they hold again: it drafts again
    }
    {   // more chats, the same acceptance: never wider than alone
        DraftWidth a(4, 8), b(4, 8);
        std::vector<DraftRates> ra(4), rb(4);
        const int one = drive(a, ra, 1, 3, 40, 5, 250), four = drive(b, rb, 4, 3, 40, 5, 250);
        CHECK(four <= one);
    }
    {   // bounds: the longest proposal, no proposal, a single row at the table's edge
        DraftWidth w(2, 8);
        DraftRates r;
        const std::vector<float> two = {0.99f, 0.99f};
        const DraftWidth::RowDrafts d{two, &r}, none{{}, &r};
        CHECK(w.choose({&d, 1}, 2, 0) <= 3);
        CHECK(w.choose({&none, 1}, 1, 0) == 1);
        CHECK(w.choose({}, 1, 50000) == 1);
        w.observe_cost(3, 9, 0, 1.0);   // out of the table: ignored
    }
    {   // a proposal between two widths takes the narrower one, whatever its length or streak
        for (const int most : {6, 8, 11}) {
            DraftWidth w(1, most);
            DraftRates r;
            for (int i = 0; i < 200; ++i) {
                const std::vector<float> p((size_t) (i % most), 0.99f);
                const DraftWidth::RowDrafts d{p, &r};
                const int c = w.choose({&d, 1}, 1, 0);
                CHECK(c == 1 || c == 2 || c == 3 || c == 4 || c == 6 || c == 8 || c == most);
                CHECK(c <= 1 + (int) p.size());
                w.observe_cost(1, c, 0, 50 + 0.1 * c);
                w.observe_row(r, std::span<const float>(p).first((size_t) (c - 1)), c - 1);
            }
        }
    }
    {   // one slow step does not price a width out
        DraftWidth w(1, 8);
        for (int i = 0; i < 20; ++i) w.observe_cost(1, 8, 0, 60);
        w.observe_cost(1, 8, 0, 6000);
        CHECK(w.cost_ms(1, 8, 0) < 70);
    }
    {   // drafts that never hold: the drafter rests but for one step in 6; when they hold again it is back
        DraftWidth w(1, 8);
        DraftRates r;
        const std::vector<float> p(7, 0.5f);
        auto steps = [&](int n, int hold) {
            int asked = 0;
            for (int i = 0; i < n; ++i) {
                if (!w.propose(std::vector<DraftRates*>{&r}, 1, 0)) {
                    w.observe_undrafted(1, 0, 45);
                    continue;
                }
                ++asked;
                const DraftWidth::RowDrafts d{p, &r};
                const int width = w.choose({&d, 1}, 1, 0), n_ok = std::min(hold, width - 1);
                w.observe_row(r, std::span<const float>(p).first((size_t) std::max(1, width - 1)), std::min(hold, std::max(1, width - 1)));
                w.observe_proposal(r, n_ok, 1, 1, width, 0);
                w.observe_cost(1, width, 0, 60 + 3 * width, 13);
            }
            return asked;
        };
        steps(200, 0);
        CHECK(steps(320, 0) <= 320 / 6 + 2);
        steps(60, 7);
        CHECK(steps(100, 7) == 100);
    }
    // recorded text on a T4 pair, a Mac, and a machine with a dear draft pass: within 7 % of the better of always and
    // never drafting
    for (const Machine& m : {Machine{13, 46, 1.1}, Machine{51, 117, 8}, Machine{80, 95, 14}})
        for (const char* text : {kThinking, kProse, kCode, kToolCall}) {
            const auto rate = [&](int mode) { const Replay x = replay({text}, m, mode); return x.tokens / x.ms; };
            const double best = std::max(rate(1), rate(2));
            std::printf("  draft %.0f, bare %.0f, cell %.1f ms: %.1f tok/s, best %.1f\n", m.draft, m.bare, m.cell, 1e3 * rate(0), 1e3 * best);
            CHECK(rate(0) > 0.93 * best);
        }
    {   // eight chats of mixed text (a T4's 8-row steps): the step drafts for all of them where that pays
        const std::vector<std::string> mixed = {kThinking, kProse, kCode, kToolCall, kProse, kThinking, kThinking, kProse};
        const Machine m{27, 66, 12};
        const auto rate = [&](int mode) { const Replay x = replay(mixed, m, mode); return x.tokens / x.ms; };
        std::printf("  8 chats: %.1f tok/s, always drafting %.1f, never %.1f\n", 1e3 * rate(0), 1e3 * rate(1), 1e3 * rate(2));
        CHECK(rate(0) > 0.95 * std::max(rate(1), rate(2)));
    }
    {   // text whose drafts never hold, then a tool call: the drafter rests, and is back at once when it begins
        std::string hopeless;
        for (int i = 0; i < 300; ++i) hopeless += i % 3 ? "a321" : "a5431";
        const Machine mac{51, 117, 8};
        const Replay before = replay({hopeless}, mac), all = replay({hopeless + kToolCall}, mac);
        const auto asked = before.asked.size() - std::count(before.asked.begin(), before.asked.end(), 0);
        CHECK(asked < 300 / 8 + 20);
        CHECK(before.unused <= (int) asked);
        const auto from = all.asked.begin() + 300;
        CHECK(std::count(from, from + 12, 0) <= 8);
        CHECK(std::count(from + 12, all.asked.end(), 0) <= 2);
    }
    // the length asked for, on the T4s and on a Mac with one and two chats: against always asking for all it wins on prose
    // and loses nowhere (the mean over like machines: a replay's widths hang on small differences)
    struct Text { std::vector<std::string> chats; double least; };
    const Text texts[] = {{{kThinking}, 1.0}, {{kProse}, 1.0}, {{kCode}, 0.995}, {{kToolCall}, 0.995}, {{kProse, kThinking}, 1.0},
                          {{kProse, kCode}, 0.995}, {{kCode, kToolCall}, 0.995}, {{std::string(kProse) + kCode + kProse + kToolCall}, 1.0}};
    for (const Machine& like : {Machine{13, 46, 1.1, 0.95}, Machine{30, 105, 4}, Machine{57, 135, 14, 0.79}})
        for (const Text& t : texts) {
            double gain = 0, brief = 0;
            int n = 0;
            for (const double bare : {0.8, 1.0, 1.2})
                for (const double cell : {0.6, 0.8, 1.0, 1.25, 1.5}) {
                    const Machine m{like.draft, like.bare * bare, like.cell * cell, like.brief};
                    const Replay x = replay(t.chats, m), all = replay(t.chats, m, 0, true);
                    gain += x.tokens / x.ms / (all.tokens / all.ms);
                    brief += (double) std::count(x.asked.begin(), x.asked.end(), 7) / (double) x.asked.size();
                    ++n;
                }
            std::printf("  ask, draft %.0f x %.2f: gain %.3f, %.0f %% of the steps short\n", like.draft, like.brief, gain / n, 100 * brief / n);
            CHECK(gain / n > t.least);
        }
    {   // prose is asked for short; when code follows, one short proposal that holds brings the full ones back
        const Machine mac{30, 105, 4};
        const Replay prose = replay({kProse}, mac), both = replay({std::string(kProse) + kCode}, mac);
        const size_t from = prose.asked.size();
        CHECK(std::count(prose.asked.begin() + 40, prose.asked.end(), 7) > (long) (from - 40) * 3 / 4);
        const auto code = both.asked.begin() + (long) from;
        CHECK(std::count(code, code + 6, 15) >= 1);
        CHECK(std::count(code + 40, both.asked.end(), 7) == 0);   // (its first 30 steps hold 0 to 4 drafts but for two)
    }
    {   // one chat that needs them all: all; a narrow drafter: never more than it has
        DraftRates calm, wide;
        calm.longer = 0;
        DraftRates* const c[] = {&calm, &wide};
        CHECK(DraftWidth(2, 16).ask(std::span(c, 1)) == 7);
        CHECK(DraftWidth(2, 16).ask(c) == 15);
        CHECK(DraftWidth(2, 4).ask(std::span(c, 1)) == 3);
        calm.resting = true;
        CHECK(DraftWidth(2, 16).ask(std::span(c, 1)) == 15);
    }
    {   // the steps to expect: one chat's first, up to the full width, each once and in range
        auto s = DraftWidth::shapes(2, 16);
        CHECK(s.front() == std::pair(1, 1));
        CHECK(std::count(s.begin(), s.end(), std::pair(1, 16)) == 1 && std::count(s.begin(), s.end(), std::pair(2, 16)) == 1);
        CHECK(std::all_of(s.begin(), s.end(), [](auto x) { return x.first >= 1 && x.first <= 2 && x.second >= 1 && x.second <= 16; }));
        std::sort(s.begin(), s.end());
        CHECK(std::adjacent_find(s.begin(), s.end()) == s.end());
    }
    std::printf(bad ? "draft_width_test: %d failed\n" : "draft_width_test: ok\n", bad);
    return bad != 0;
}
