// paul-kv-180k (CTX-3): the configured context is guaranteed at load - the pure arithmetic of
// include/saguaro_qfn/core/kv_ctx_guarantee.hpp: the room a box can pin the sessions' whole-context K/V
// copies in, the verdict on the configured --max-context, and the largest context the room holds.
// Pure arithmetic - no GPU, no allocation (the kv_host_growth_test pattern).
#include "saguaro_qfn/core/kv_ctx_guarantee.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
const uint64_t GI = 1073741824ull;
const uint64_t MI = 1048576ull;

// Paul's shape (ref/RCA-paul-164k + the 1.3.6-rc1 gate's box): Qwen4-35B-A3B int8 K/V is 10560 B
// a token over its 10 QSA layers; the box reads ~20.71 GiB available; the holders are the solo
// session and the batch slot(s).
const uint64_t PER_TOK = 10560;

CtxFacts paul(uint64_t max_context, uint64_t holders, uint64_t available = 20ull * GI + 730ull * MI) {
    CtxFacts f;
    f.max_context = max_context;
    f.reserved = PER_TOK * max_context * holders;
    f.backed = PER_TOK * 32768 * holders;   // the start step every conversation holds at load
    f.available = available;
    f.known = true;
    return f;
}
}  // namespace

int main() {
    {   // the guarantee's room: MemAvailable less the 4 GiB headroom
        CtxFacts f = paul(1048576, 1);
        const CtxVerdict v = guarantee_ctx_at_load(f);
        check(v.checked && v.elastic, "one streamed holder at 1M: checked and elastic");
        check(v.room == f.available - kCtxHeadroomBytes, "the room is the available less the headroom");
    }
    {   // Paul's 1M with ONE holder: 10.31 GiB of K/V against ~16.7 GiB of room - it fits, and the
        // verdict says so (the conversation is answered, never refused mid-answer)
        CtxFacts f = paul(1048576, 1);
        const CtxVerdict v = guarantee_ctx_at_load(f);
        check(v.fits, "one holder at 1M fits the room");
        check(v.ctx_fits >= f.max_context, "the context that fits is at least the configured one");
    }
    {   // the pair gate's shape: TWO holders (the solo session and the slot) at 1M - 20.62 GiB of
        // K/V over ~16.7 GiB of room: the box cannot hold its configured context.  CTX-3: the LOAD
        // rejects the config - the verdict says so, with the context the room does hold
        CtxFacts f = paul(1048576, 2);
        const CtxVerdict v = guarantee_ctx_at_load(f);
        check(!v.fits, "two holders at 1M do not fit the room");
        check(v.need == f.reserved, "the need is the holders' whole-context reserve");
        const uint64_t per_cell = (f.reserved + f.max_context - 1) / f.max_context;
        check(v.ctx_fits == (f.available - kCtxHeadroomBytes) / per_cell,
              "the context that fits is the room over the per-cell figure");
        check(v.ctx_fits > 0 && v.ctx_fits < f.max_context, "the figure is a real, smaller context");
        // and the figure is honest: that many cells' K/V for the same holders fits the room
        check(PER_TOK * v.ctx_fits * 2 <= f.available - kCtxHeadroomBytes,
              "the context that fits really fits (the room holds its K/V)");
        check(PER_TOK * (v.ctx_fits + 1) * 2 > f.available - kCtxHeadroomBytes ||
                  v.ctx_fits == f.max_context,
              "one more cell does not (the figure is the largest, not a floor)");
    }
    {   // the room a 400K pair asks is there: the manager's card check (200K + 400K, restore) must
        // pass the load on a box that holds them
        CtxFacts f400 = paul(400000, 2);
        check(guarantee_ctx_at_load(f400).fits, "a 400K pair fits (the card check's context)");
        CtxFacts f200 = paul(200000, 2);
        check(guarantee_ctx_at_load(f200).fits, "a 200K pair fits");
    }
    {   // a copy pinned whole (reserved == backed: no --serve elastic growth) has committed its RAM
        // at load - the load itself proved the box holds it: nothing to refuse
        CtxFacts f = paul(1048576, 2);
        f.backed = f.reserved;
        const CtxVerdict v = guarantee_ctx_at_load(f);
        check(v.checked && !v.elastic && v.fits, "pinned whole: committed at load, always fits");
    }
    {   // SAGUARO_KV_HOST_MIB's cap counts: a cap under the reserve refuses the same config, and
        // the room takes the cap
        CtxFacts f = paul(262144, 1);
        f.pin_cap = 512 * MI;
        const CtxVerdict v = guarantee_ctx_at_load(f);
        check(v.room == 512 * MI, "the room takes the pin cap");
        check(!v.fits, "a cap under the reserve does not fit");
        f.pin_cap = 0;
        check(guarantee_ctx_at_load(f).fits, "without the cap the same figures fit");
    }
    {   // no reading, no context or no streamed session: nothing is checked, nothing is refused
        CtxFacts f = paul(1048576, 1);
        f.known = false;
        check(!guarantee_ctx_at_load(f).checked, "no RAM reading: not checked");
        f = paul(1048576, 1);
        f.known = true;
        f.reserved = 0;
        check(!guarantee_ctx_at_load(f).checked, "no streamed session: not checked");
        f = paul(0, 1);
        check(!guarantee_ctx_at_load(f).checked, "no configured context: not checked");
    }
    {   // the available at or under the headroom: no room, and the context that fits is none
        CtxFacts f = paul(262144, 1, kCtxHeadroomBytes);
        const CtxVerdict v = guarantee_ctx_at_load(f);
        check(v.room == 0 && !v.fits && v.ctx_fits == 0, "a full box holds no context");
    }
    {   // the one line carries the numbers (the refusal says them; the verdict never hides one)
        CtxFacts f = paul(1048576, 2);
        const CtxVerdict v = guarantee_ctx_at_load(f);
        check(v.why.find("pinned K/V") != std::string::npos, "the line names what it priced");
        check(v.why.find("GiB") != std::string::npos, "the line carries GiB figures");
        check(v.why.find("headroom") != std::string::npos, "the line names the room's source");
    }
    std::printf("kv_ctx_guarantee_test: %d checks OK\n", checks);
    return 0;
}