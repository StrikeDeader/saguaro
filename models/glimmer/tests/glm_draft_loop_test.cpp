// Glimmer's DFlash-2 draft/verify loop driven END TO END through the sm::DraftKind spec machinery
// (PLAN-gl-dflash2-e2e): the model host's HostLoop (runtime/sched) over the family's tiny synthetic
// Glimmer + its DFlash-2 drafter (the fixture's tiny-glimmer.gguf + the dflash pack beside it) - the
// loop the served engine runs, on the CPU backend's host seat.  What the plan asks of the test:
//
//   A. GREEDY: the drafted text == the undrafted text, on a fixed prompt set (the fixture golden's own
//      40 tokens + synthetic prompts of three lengths) - one row, --draft 0 against --draft 15.  The
//      verify is the target's own (the sampler's point-mass greedy), so the equality holds by
//      construction; what the test pins is the WIRING the equality runs through: the trunk's taps into
//      the drafter's ring (the walk's tap copy + feed_drafter, chunked reads included), propose()'s
//      block + select over the conversation's drafter_kv part, the one verify step over the drafted
//      rows, and the append-only-accepted (a rejected cell's taps are never read before the next feed
//      overwrites them - df2_attention's j < s).  The tiny drafter's acceptance is the fixture's own
//      (its random weights do not agree with the tiny trunk - the probe's 0 / 15 at both alignments;
//      printed, not barred): the acceptance figure is the card run's (the trained drafter's, the
//      REPORT lists what it must show).
//   B. THE LOOP DRAFTS: drafts were offered (the width > 1 steps ran) and the acceptance per position
//      is booked (llama.cpp's n_acc_tokens_per_pos's shape): the engine-wide counters sum to the
//      accepted drafts, the per-position counts are monotone and bounded by the rounds, and the row's
//      done event carries the totals.
//   C. TWO ROWS IN ONE STEP (SCHED-1): both rows' drafted texts equal their alone runs'.
//   D. A SECOND TURN (the continuation): the ring survives the conversation's reuse - turn 2 (the
//      prompt carries turn 1's reply) drafts to the same text the plain loop's second turn does.
//   E. THE ACCEPT PATH on Glimmer, forced: a test fake over the real loop (the toy family's
//      ToyDrafter's pattern) drafts the trunk's own greedy continuation - every draft the target would
//      pick - with one deliberate error per round (the draft at pos % 7), so the rounds mix accepted
//      and rejected positions: the multi-cell append, the pending resample, the ring across mixed
//      rounds and the per-position booking with a > 0 are all exercised, and the equality still holds.
//
// CPU build only (the host seat); the served run on a card is owed and listed in the REPORT.
#include "glimmer/ref/fixture.hpp"

#include "glimmer/glm_mem.hpp"
#include "glimmer/glm_model.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sched/host_loop.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace glimmer::ref;
namespace sm = saguaro::model;
namespace sg = saguaro::model::glimmer;
namespace ss = saguaro::sched;
namespace mm = saguaro::mem;
namespace cc = saguaro::conv;
namespace sp = saguaro::sample;
namespace gm = glimmer::model;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

static const int64_t V = 256;

// ---- the events' recorder (host_loop_test's Rec's shape)
struct Rec final : ss::Events {
    struct S {
        std::vector<int32_t> toks;
        std::string finish, error;
        int64_t reused = -1, accepted = 0, offered = 0;
        bool waited = false;
    };
    std::map<int, S> s;
    void placed(int, const char*, const char*, int64_t) override {}
    void queued(int, bool admitted) override { if (!admitted) s[0].waited = true; }
    void read_progress(int, int64_t, int64_t, double, int64_t) override {}
    void read_done(int slot, int64_t, int64_t reused, double, double) override { s[slot].reused = reused; }
    void token(int slot, int32_t tok) override { s[slot].toks.push_back(tok); }
    void done(int slot, int64_t, const char* finish, double, int64_t a, int64_t o) override {
        s[slot].finish = finish;
        s[slot].accepted = a;
        s[slot].offered = o;
    }
    void failed(int slot, const std::string& m) override { s[slot].error = m; }
    void lost(const std::string&) override {}
};

// ---- the rig: the served engine's shape on the host seat - the family's model, the Store, the loop
#if defined(DRAFT_LOOP_DEVICE)
constexpr int kHead = 0;
std::unique_ptr<mm::PartMemory> seat_memory() { return mm::make_device_part_memory(); }
#else
constexpr int kHead = -1;   // the host seat: the window is host memory
std::unique_ptr<mm::PartMemory> seat_memory() { return mm::make_host_part_memory(); }
#endif

struct Rig {
    std::unique_ptr<mm::PartMemory> mem;
    sm::ModelSpec spec;
    std::unique_ptr<sg::GlimmerModel> model;
    std::unique_ptr<cc::Store> store;
    Rec ev;
    std::unique_ptr<ss::HostLoop> loop;

    explicit Rig(int rows, int draft, int chunk = 512, bool fixed = false, int32_t turn = -1) {
        mem = seat_memory();
        sm::ModelConfig cfg;
        cfg.pack = fixture("tiny-glimmer.gguf");
        cfg.drafter = true;
        model = std::make_unique<sg::GlimmerModel>(cfg);
        const sm::Status bs = model->bind(sm::Model::BindInput{});
        if (!bs.ok) {
            std::fprintf(stderr, "FAIL: bind: %s\n", bs.message.c_str());
            ++g_fail;
            return;
        }
        spec = model->spec();
        CHECK(model->drafter() != nullptr, "the pack carries a drafter and the config wants it");
        cc::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = spec.info.trained_context;
        sc.resident = 8;
        sc.keep = 64;
        sc.identity = cc::spec_identity(spec, "tiny-glimmer");
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        store = std::make_unique<cc::Store>(spec, *mem, sc);
        ss::HostConfig hc;
        hc.rows = rows;
        hc.max_draft = draft;
        hc.fixed_draft = fixed;
        hc.chunk = chunk;
        hc.head_dev = kHead;
        hc.turn_token = turn;
        loop = std::make_unique<ss::HostLoop>(*model, spec, *store, *mem, hc, ev);
        CHECK(loop->ready(), "the logits window allocated");
    }

    void submit(int slot, std::vector<int32_t> prompt, int max_new) {
        ss::Submit q;
        q.slot = slot;
        q.prompt = std::move(prompt);
        q.max_new = max_new;
        q.params.greedy = true;
        q.params.temperature = 0.0f;
        loop->submit(std::move(q));
    }
    void run(int max_steps = 1000000) {
        for (int i = 0; i < max_steps && !loop->idle(); ++i) loop->step();
    }
};

// ---- the accept path's fake (case E): a Model wrapping the family's one whose drafter() is a perfect
// chain - it drafts the trunk's own greedy continuation (the toy family's ToyDrafter's pattern: the
// drafter runs the target's math), with one deliberate error per round so the rounds mix accepted and
// rejected positions.  The wrapper delegates every call; only the drafter seat is the test's.
struct PerfectDrafter final : sm::spec::ModelDrafter {
    sg::GlimmerModel* m = nullptr;
    sm::DraftKind kind() const override { return sm::DraftKind::dflash; }
    int max_drafts() const override { return 15; }

    sm::Status propose(std::span<const sm::spec::DraftReq> reqs, sm::spec::DraftOut& out) override {
        std::vector<float> win((size_t) V);
        void* dw = gm::dev_alloc((size_t) V * sizeof(float));
        if (!dw) return sm::Status::fail("the perfect drafter's window refused");
        auto argmax = [](const float* row) {
            int64_t b = 0;
            for (int64_t i = 1; i < V; ++i)
                if (row[i] > row[b]) b = i;
            return (int32_t) b;
        };
        for (size_t i = 0; i < reqs.size(); ++i) {
            const sm::spec::DraftReq& r = reqs[i];
            const int want = std::min<int>(r.max_drafts, max_drafts());
            out.n[i] = 0;
            if (want <= 0) continue;
            // the trunk's greedy continuation from the anchor: width-1 steps at pos, pos + 1, ... -
            // the trunk's own math (the toy family's ToyDrafter's pattern), so every draft is the
            // token the target's verify step picks ... except the round's one deliberate error
            int32_t cur = r.anchor;   // the token at the step's position (the true chain throughout)
            for (int c = 0; c < want; ++c) {
                const sm::SeqView at{r.row.conv, r.row.pos + c, r.row.kv, r.row.res, r.row.turbo};
                const int32_t tok = cur;
                gm::dev_zero(dw, (size_t) V * sizeof(float));
                sp::LogitsWindow lw{(const float*) dw, 1, 1, (int) V,
                                    gm::device_backend() ? sp::Where::kDevice : sp::Where::kHost};
                sm::HandleSet handles;
                sm::StepOut so;
                so.logits = lw;
                const sm::Step step{std::span<const sm::SeqView>(&at, 1), std::span<const int32_t>(&tok, 1),
                                    sm::StepShape{1, 1}, sm::ScratchView{}, handles};
                const sm::Status st = m->decode(step, so);
                if (!st.ok) {
                    gm::dev_free(dw);
                    return sm::Status::fail("the perfect drafter's trunk run: " + st.message);
                }
                // the head wrote the window; the copy is a no-op on the CPU backend (host memory both
                // sides) and the card's on a GPU build
                gm::d2h(win.data(), dw, (size_t) V * sizeof(float));
                cur = argmax(win.data());   // the target's pick at the next position (the true chain)
                // the round's one deliberate error: the draft at c == pos % 7 is wrong, so the round
                // accepts pos % 7 drafts and then the target resamples (the mixed path)
                int32_t draft = cur;
                if (c == (int) (r.row.pos % 7)) draft = (draft + 1) % (int32_t) V;
                out.tokens[i * (size_t) out.stride + (size_t) c] = draft;
                if (!out.q.empty()) out.q[i * (size_t) out.stride + (size_t) c] = 1.0f;
            }
            out.n[i] = want;
        }
        gm::dev_free(dw);
        return {};
    }
};

struct WrappedModel final : sm::Model {
    sg::GlimmerModel inner;
    PerfectDrafter pd;
    explicit WrappedModel(const sm::ModelConfig& cfg) : inner(cfg), pd() { pd.m = &inner; }
    sm::Status bind(const BindInput& in) override { return inner.bind(in); }
    sm::Status prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) override {
        return inner.prefill(row, chunk, ctx);
    }
    sm::Status decode(const sm::Step& step, sm::StepOut& out) override { return inner.decode(step, out); }
    sm::spec::ModelDrafter* drafter() override { return &pd; }
};

std::vector<int32_t> prompt_of(int seed, int n) {
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i) p.push_back((seed * 31 + i * 7) % (int)V);
    return p;
}

std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// The acceptance booking's consistency (llama.cpp's n_acc_tokens_per_pos's shape): the per-position
// counts sum to the accepted drafts (a round that accepted a drafts credits each position below a),
// every position's count is at most the rounds, and the counts are monotone (a round that reached
// position i + 1 reached position i).
void check_booking(const ss::LoopStats& st, int64_t accepted_ev, int64_t offered_ev, const char* who) {
    uint64_t sum = 0;
    for (uint64_t c : st.drafts_acc_per_pos) sum += c;
    CHECK(sum == st.drafts_accepted, "%s: the per-position counts sum to the accepted drafts (%llu vs %llu)", who,
          (unsigned long long) sum, (unsigned long long) st.drafts_accepted);
    CHECK(st.drafts_accepted == (uint64_t) accepted_ev, "%s: the engine's accepted == the row's (%llu vs %lld)", who,
          (unsigned long long) st.drafts_accepted, (long long) accepted_ev);
    CHECK(st.drafts_offered == (uint64_t) offered_ev, "%s: the engine's offered == the row's", who);
    for (size_t i = 0; i < st.drafts_acc_per_pos.size(); ++i) {
        CHECK(st.drafts_acc_per_pos[i] <= st.draft_rounds, "%s: position %zu's count past the rounds", who, i);
        if (i + 1 < st.drafts_acc_per_pos.size())
            CHECK(st.drafts_acc_per_pos[i] >= st.drafts_acc_per_pos[i + 1],
                  "%s: position %zu's count under position %zu's (not a prefix)", who, i, i + 1);
    }
}

int main() {
    // the fixed prompt set: the fixture golden's own 40 tokens (the sequence tiny-dflash.llama.gld's
    // round stands on) + three synthetic lengths
    const Golden g(fixture("tiny-glimmer.full.gld"));
    const std::vector<int32_t> golden_toks = g.tokens();
    CHECK((int64_t) golden_toks.size() == 40, "the golden carries 40 tokens");
    const std::vector<std::pair<std::string, std::vector<int32_t>>> set = {
        {"the golden's 40", golden_toks},
        {"a 23-token prompt", prompt_of(1, 23)},
        {"a 40-token prompt", prompt_of(2, 40)},
        {"a 9-token prompt", prompt_of(3, 9)},
    };
    const int gen = 30;

    // ---- A + B. greedy: drafted == undrafted, on the fixed set; the loop drafts; the booking holds.
    // The tiny drafter's acceptance is printed, not barred (its random weights do not agree with the
    // tiny trunk - the accept path's own coverage is case E's fake).
    for (const auto& [name, prompt] : set) {
        Rig plain(1, 0), drafted(1, 15);
        plain.submit(0, prompt, gen);
        drafted.submit(0, prompt, gen);
        plain.run();
        drafted.run();
        CHECK(drafted.ev.s[0].error.empty(), "%s: the drafted run failed: %s", name.c_str(),
              drafted.ev.s[0].error.c_str());
        CHECK((int) drafted.ev.s[0].toks.size() == (int) plain.ev.s[0].toks.size(),
              "%s: %zu tokens drafted, %zu plain", name.c_str(), drafted.ev.s[0].toks.size(),
              plain.ev.s[0].toks.size());
        CHECK(drafted.ev.s[0].toks == plain.ev.s[0].toks, "%s: the drafted text differs from the undrafted",
              name.c_str());
        CHECK(drafted.ev.s[0].finish == plain.ev.s[0].finish && drafted.ev.s[0].finish == "length",
              "%s: both runs ended at the length", name.c_str());
        // the loop drafted: drafts were offered (the width > 1 steps ran)
        CHECK(drafted.ev.s[0].offered > 0, "%s: no drafts were offered", name.c_str());
        CHECK(drafted.ev.s[0].accepted >= 0 && drafted.ev.s[0].accepted <= drafted.ev.s[0].offered,
              "%s: the accepted / offered figures are inconsistent", name.c_str());
        check_booking(drafted.loop->stats(), drafted.ev.s[0].accepted, drafted.ev.s[0].offered, name.c_str());
        std::printf("A. %-18s: %zu tokens, drafted == plain, %llu steps (plain %llu), drafts %lld / %lld, "
                    "acc/pos booked\n",
                    name.c_str(), drafted.ev.s[0].toks.size(),
                    (unsigned long long) drafted.loop->stats().steps,
                    (unsigned long long) plain.loop->stats().steps, (long long) drafted.ev.s[0].accepted,
                    (long long) drafted.ev.s[0].offered);
    }

    // ---- A2. the chunked read: the ring fed in chunks (the read's sub-batches), the same equality
    {
        Rig plain(1, 0, 7), drafted(1, 15, 7);
        plain.submit(0, golden_toks, gen);
        drafted.submit(0, golden_toks, gen);
        plain.run();
        drafted.run();
        CHECK(drafted.ev.s[0].toks == plain.ev.s[0].toks, "the chunked read: the drafted text differs");
        CHECK(drafted.ev.s[0].offered > 0, "the chunked read: no drafts were offered");
        std::printf("A2. chunked read (chunk 7): drafted == plain, drafts %lld / %lld\n",
                    (long long) drafted.ev.s[0].accepted, (long long) drafted.ev.s[0].offered);
    }

    // ---- C. two rows in one step: each row's drafted text equals its alone run's
    {
        const auto p1 = prompt_of(1, 23), p2 = prompt_of(2, 40);
        Rig solo1(1, 15), solo2(1, 15), two(2, 15);
        solo1.submit(0, p1, gen);
        solo2.submit(0, p2, gen);
        two.submit(0, p1, gen);
        two.submit(1, p2, gen);
        solo1.run();
        solo2.run();
        two.run();
        CHECK(two.ev.s[0].toks == solo1.ev.s[0].toks, "two rows: row 0's text differs from its alone run");
        CHECK(two.ev.s[1].toks == solo2.ev.s[0].toks, "two rows: row 1's text differs from its alone run");
        CHECK(two.loop->stats().max_rows_seen == 2, "two rows: the step never held two rows");
        CHECK(two.ev.s[0].offered > 0 && two.ev.s[1].offered > 0, "two rows: a row offered no drafts");
        std::printf("C. two rows in one step: both texts equal their alone runs'\n");
    }

    // ---- D. the second turn: the ring survives the reuse (turn 2's read stands on turn 1's state)
    {
        const auto p1 = prompt_of(1, 23);
        Rig plain(1, 0), drafted(1, 15, 512, true);   // every step drafts, whether it pays or not
        for (auto* r : {&plain, &drafted}) {
            r->submit(0, p1, 12);
            r->run();
            const auto reply = r->ev.s[0].toks;
            r->submit(1, cat(cat(p1, reply), prompt_of(4, 5)), 12);
            r->run();
        }
        CHECK(drafted.ev.s[1].reused == (int64_t) (p1.size() + 11),
              "the continuation reuses turn 1's history but its last token (%lld)", (long long) drafted.ev.s[1].reused);
        CHECK(drafted.ev.s[1].toks == plain.ev.s[1].toks,
              "the continuation: the drafted text differs from the undrafted");
        CHECK(drafted.ev.s[1].offered > 0, "the continuation: no drafts were offered");
        std::printf("D. the second turn (the ring across the reuse): drafted == plain\n");
    }

    // ---- D2. a next turn without the reply (a template drops the thinking): it goes on from the reply-start checkpoint.
    // A header within the rings' slack needs no read of its own, a longer one still gets it; the text is a new chat's
    {
        const int32_t turn = 250;
        for (const int header : {4, 16, 17}) {
            const auto body = prompt_of(1, 200), head = cat({turn}, prompt_of(6, header - 1));
            const auto next = cat(cat(body, cat({turn}, prompt_of(5, 30))), head);
            Rig chat(1, 15, 512, true, turn), fresh(1, 15, 512, true, turn);
            chat.submit(0, cat(body, head), 40);
            chat.run();
            const auto calls = chat.loop->stats().prefill_calls;
            chat.submit(1, next, 20);
            chat.run();
            fresh.submit(1, next, 20);
            fresh.run();
            CHECK(calls == (header <= 16 ? 1u : 2u), "a %d-token header: the first turn read in %llu calls", header,
                  (unsigned long long) calls);
            CHECK(chat.ev.s[1].reused == (int64_t) body.size(), "a %d-token header: %lld positions reused", header,
                  (long long) chat.ev.s[1].reused);
            CHECK(!fresh.ev.s[1].toks.empty() && chat.ev.s[1].toks == fresh.ev.s[1].toks,
                  "a %d-token header: the text from the checkpoint differs from a new chat's", header);
        }
        std::printf("D2. a turn from the reply-start checkpoint: a new chat's text, headers of 4, 16 and 17 tokens\n");
    }

    // ---- E. the accept path, forced: the perfect chain's drafts are the target's own picks but one,
    // so the rounds mix accepted and rejected positions - the multi-cell append, the resample, the
    // ring across mixed rounds and the booking with a > 0 are exercised, and the equality holds
    {
        auto memx = seat_memory();
        sm::ModelConfig cfg;
        cfg.pack = fixture("tiny-glimmer.gguf");
        cfg.drafter = true;
        WrappedModel wm(cfg);
        const sm::Status bs = wm.bind(sm::Model::BindInput{});
        CHECK(bs.ok, "the wrapped model binds: %s", bs.message.c_str());
        CHECK(wm.drafter() != nullptr && wm.drafter()->kind() == sm::DraftKind::dflash,
              "the wrapper's drafter is the DFlash-2 kind");
        const sm::ModelSpec& spec = wm.inner.spec();
        cc::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = spec.info.trained_context;
        sc.resident = 8;
        sc.keep = 64;
        sc.identity = cc::spec_identity(spec, "tiny-glimmer");
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        cc::Store store(spec, *memx, sc);
        Rec ev2;
        ss::HostConfig hc;
        hc.rows = 1;
        hc.max_draft = 15;
        hc.chunk = 512;
        hc.head_dev = kHead;
        ss::HostLoop loop(wm, spec, store, *memx, hc, ev2);
        CHECK(loop.ready(), "the perfect drafter's loop allocated its window");
        const auto prompt = golden_toks;
        ss::Submit q;
        q.slot = 0;
        q.prompt = prompt;
        q.max_new = gen;
        q.params.greedy = true;
        q.params.temperature = 0.0f;
        loop.submit(std::move(q));
        for (int i = 0; i < 1000000 && !loop.idle(); ++i) loop.step();

        // the plain run's text (the same loop with the real drafter off)
        Rig plain(1, 0);
        plain.submit(0, prompt, gen);
        plain.run();

        CHECK(ev2.s[0].error.empty(), "the perfect run failed: %s", ev2.s[0].error.c_str());
        CHECK(ev2.s[0].toks == plain.ev.s[0].toks, "the perfect run: the drafted text differs from the undrafted");
        CHECK(ev2.s[0].accepted > 0, "the perfect run accepted nothing - the accept path went untested");
        CHECK(ev2.s[0].accepted < ev2.s[0].offered,
              "the perfect run accepted everything - the mixed path went untested (%lld / %lld)",
              (long long) ev2.s[0].accepted, (long long) ev2.s[0].offered);
        CHECK(loop.stats().steps < plain.loop->stats().steps,
              "the perfect run's %llu steps are not below the plain %llu",
              (unsigned long long) loop.stats().steps, (unsigned long long) plain.loop->stats().steps);
        CHECK(!loop.stats().drafts_acc_per_pos.empty(), "the perfect run booked no per-position acceptance");
        check_booking(loop.stats(), ev2.s[0].accepted, ev2.s[0].offered, "the perfect run");
        std::printf("E. the accept path (the perfect chain): drafted == plain, %llu steps (plain %llu), "
                    "drafts %lld / %lld, acc/pos booked\n",
                    (unsigned long long) loop.stats().steps, (unsigned long long) plain.loop->stats().steps,
                    (long long) ev2.s[0].accepted, (long long) ev2.s[0].offered);
    }

    if (g_fail) {
        std::fprintf(stderr, "glm_draft_loop_test: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("glm_draft_loop_test: OK (%d checks)\n", g_checks);
    return 0;
}