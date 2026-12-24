// saguaro_qfn/program/repeatable.hpp: --repeatable (level 1)'s overrides and refusals - a pure function of the view, no GPU
// (bl33, DESIGN.md 2/4.2-4.4; PLAN-bl33-qfn-repeatable-l1.md step 1).
#include "saguaro_qfn/program/repeatable.hpp"

#include <cstdio>

using strata::program::RepeatableView;
using strata::program::apply;
using strata::program::repeatable;
using strata::program::repeatable_env;
using strata::program::set_repeatable;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// the refusal names the setting it refuses (so the operator knows what to drop from the command line)
static bool names(const std::string& why, const char* flag) { return why.find(flag) != std::string::npos; }

// two views hold the same settings (field by field: the struct's padding is not part of its value)
static bool same(const RepeatableView& a, const RepeatableView& b) {
    return a.adapt_every_given == b.adapt_every_given && a.adapt_every == b.adapt_every &&
           a.adapt_warm_every == b.adapt_warm_every && a.adapt_warm_rounds == b.adapt_warm_rounds &&
           a.adapt_async == b.adapt_async && a.expert_profile_save == b.expert_profile_save &&
           a.pcie_frac == b.pcie_frac && a.pcie_frac_auto == b.pcie_frac_auto && a.prefill_auto == b.prefill_auto &&
           a.prefill_chunk == b.prefill_chunk && a.prefill_pipe_auto == b.prefill_pipe_auto &&
           a.prefill_pipe == b.prefill_pipe && a.batch == b.batch && a.batch_groups == b.batch_groups &&
           a.batch_groups_auto == b.batch_groups_auto && a.batch_mtp == b.batch_mtp;
}

int main() {
    // a default run: nothing conflicts, the level-1 overrides pin every knob
    {
        RepeatableView v;
        CHECK(apply(v).empty());
        CHECK(v.adapt_every == 0);          // static residency
        CHECK(v.adapt_warm_every == 0);
        CHECK(v.adapt_warm_rounds == 0);
        CHECK(v.adapt_async == 0);          // no background tier
        CHECK(v.expert_profile_save.empty());
        CHECK(v.pcie_frac == 0.0);          // the GPU reads nothing over PCIe
        CHECK(!v.pcie_frac_auto);
        CHECK(!v.prefill_auto);
        CHECK(!v.prefill_pipe_auto);
        CHECK(v.batch == 1);                // the one slot every request answers in turn (PLAN-solo-loop-removal)
        CHECK(v.batch_groups == 1);
        CHECK(!v.batch_groups_auto);
        CHECK(!v.batch_mtp);                // left to the engine: the slots draft wherever --mtp is given
    }
    // an explicit --batch 1 is what the mode pins, so it is no conflict; 2 or more mix requests in a window
    {
        RepeatableView v;
        v.batch = 1;
        CHECK(apply(v).empty());
        CHECK(v.batch == 1);
        RepeatableView w;
        w.batch = 2;
        CHECK(!apply(w).empty());
        CHECK(names(apply(w), "--batch"));
        CHECK(w.batch == 2);                // refused: nothing was overridden
    }
    // a fixed chunk / pipe stays as the run set it (only the AUTO forms are pinned off)
    {
        RepeatableView v;
        v.prefill_chunk = 2048;
        v.prefill_pipe = 2.0;
        CHECK(apply(v).empty());
        CHECK(v.prefill_chunk == 2048);
        CHECK(v.prefill_pipe == 2.0);
    }
    // every explicitly conflicting setting is refused, naming the flag, and leaves the view untouched
    struct Case { const char* what; void (*set)(RepeatableView&); const char* flag; };
    const Case cases[] = {
        {"--adapt-every given",        [](RepeatableView& v) { v.adapt_every_given = true; },                "--adapt-every"},
        {"--adapt-async",              [](RepeatableView& v) { v.adapt_async = 1; },                          "--adapt-async"},
        {"--expert-profile-save",      [](RepeatableView& v) { v.expert_profile_save = "profile.json"; },     "--expert-profile-save"},
        {"--pcie-frac 0",              [](RepeatableView& v) { v.pcie_frac = 0.0; },                          "--pcie-frac"},
        {"--pcie-frac 0.25",           [](RepeatableView& v) { v.pcie_frac = 0.25; },                         "--pcie-frac"},
        {"--prefill auto",             [](RepeatableView& v) { v.prefill_auto = true; },                      "--prefill auto"},
        {"--prefill-pipe auto",        [](RepeatableView& v) { v.prefill_pipe_auto = true; },                 "--prefill-pipe auto"},
        {"--batch 4",                  [](RepeatableView& v) { v.batch = 4; },                                "--batch"},
    };
    for (const Case& c : cases) {
        RepeatableView v;
        c.set(v);
        const RepeatableView before = v;
        const std::string why = apply(v);
        CHECK(!why.empty());
        CHECK(names(why, c.flag));
        CHECK(same(v, before));   // refused: nothing was overridden
    }
    // a refusal wins over every override: with --batch 4 AND --adapt-async the message names --batch's conflict first
    // (fixed order), and the async setting is still untouched
    {
        RepeatableView v;
        v.adapt_async = 1;
        v.batch = 4;
        const std::string why = apply(v);
        CHECK(names(why, "--adapt-async"));   // the fixed order: async is checked before batch
        CHECK(v.batch == 4 && v.adapt_async == 1);
    }
    // the mode's flag: off by default, set and read back, and the env switch's rule (set and non-zero)
    {
        set_repeatable(false);
        CHECK(!repeatable());
        set_repeatable(true);
        CHECK(repeatable());
        CHECK(!repeatable_env(nullptr));
        CHECK(!repeatable_env(""));
        CHECK(!repeatable_env("0"));
        CHECK(!repeatable_env("abc"));        // not a number: off, as the engine's other switches read it
        CHECK(repeatable_env("1"));
        CHECK(repeatable_env("2"));
        set_repeatable(false);
    }

    if (fails == 0) std::printf("repeatable_test: ok\n");
    return fails == 0 ? 0 : 1;
}