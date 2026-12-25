// src/config/options.cpp - the map's M1 (config/): apply_repeatable (R09) and parse_i64_list (R13)'s definitions,
// moved verbatim out of generate.cpp's anonymous namespace (include/saguaro_qfn/config/options.hpp declares them).  The
// bodies and their doc comment are the moved ones.  CPU only: no model, no GPU - the repeatable mapping (the pure
// decision of saguaro_qfn/program/repeatable.hpp) and the id-list parse are the whole of it.
#include "saguaro_qfn/config/options.hpp"

#include "saguaro_qfn/program/repeatable.hpp"   // strata::program::set_repeatable / RepeatableView / apply (apply_repeatable)

#include <charconv>      // std::from_chars (parse_i64_list)
#include <sstream>       // std::istringstream (parse_i64_list)
#include <string>        // std::string (the two)
#include <system_error>  // std::errc (parse_i64_list)
#include <vector>        // std::vector (parse_i64_list)

namespace strata::config {

// bl33 --repeatable (level 1): the mode's one function (DESIGN.md 2/4.2-4.4, PLAN-bl33-qfn-repeatable-l1.md step 1).
// Maps Options to the pure decision's view (saguaro_qfn/program/repeatable.hpp), sets the mode's flag - which the engine's
// env-switch lambdas (elastic give/idle, adapt overlap/lag, route priors, the batch-reads-beside-slots path) read to
// force themselves off, since those are `static const` lambdas Options alone cannot reach - applies the level-1
// overrides, and returns the refusal message naming the first explicitly conflicting setting ("" when nothing does).
// A refusal leaves Options untouched: --repeatable never silently overrides a setting the run asked for.  A no-op
// (returns "") when the mode was not asked for.  The chunk and pipe VALUES are left as the run set them (a fixed
// --prefill N / --prefill-pipe R stays; the defaults 0 / -1 are the token path / off, also fixed) - only the AUTO
// forms are pinned off (and an explicit auto is refused above).
std::string apply_repeatable(Options& o) {
    if (!o.repeatable) return "";
    strata::program::set_repeatable(true);
    strata::program::RepeatableView v;
    v.adapt_every_given = o.adapt_every_given;
    v.adapt_every = o.adapt_every;
    v.adapt_warm_every = o.adapt_warm_every;
    v.adapt_warm_rounds = o.adapt_warm_rounds;
    v.adapt_async = o.adapt_async;
    v.expert_profile_save = o.expert_profile_save;
    v.pcie_frac = o.pcie_frac;
    v.pcie_frac_auto = o.pcie_frac_auto;
    v.prefill_auto = o.prefill_auto;
    v.prefill_chunk = o.prefill_chunk;
    v.prefill_pipe_auto = o.prefill_pipe_auto;
    v.prefill_pipe = o.prefill_pipe;
    v.batch = o.batch;
    v.batch_groups = o.batch_groups;
    v.batch_groups_auto = o.batch_groups_auto;
    v.batch_mtp = o.batch_mtp;
    const std::string why = strata::program::apply(v);
    if (!why.empty()) return why;   // refused: Options stays as the run set it, and main exits naming the setting
    o.adapt_every = v.adapt_every;
    o.adapt_warm_every = v.adapt_warm_every;
    o.adapt_warm_rounds = v.adapt_warm_rounds;
    o.adapt_async = v.adapt_async;
    o.expert_profile_save = v.expert_profile_save;
    o.pcie_frac = v.pcie_frac;
    o.pcie_frac_auto = v.pcie_frac_auto;
    o.prefill_auto = v.prefill_auto;
    o.prefill_pipe_auto = v.prefill_pipe_auto;
    // PLAN-int-137b N-3: --repeatable pins the slots to 1, but --batch is a --serve path - skip the pin off-serve so a
    // one-shot run does not trip the gate's "--batch 1 is off: it needs --serve" WARNING for a setting it never asked
    // for.  The gate would set batch to 0 anyway; every downstream read sees 0 either way.
    o.batch = o.serve ? v.batch : 0;
    o.batch_groups = v.batch_groups;
    o.batch_groups_auto = v.batch_groups_auto;
    o.batch_mtp = v.batch_mtp;
    return "";
}

bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    std::string text(s);
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream input(text);
    std::string token;
    while (input >> token) {
        int32_t id = 0;
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

}  // namespace strata::config
