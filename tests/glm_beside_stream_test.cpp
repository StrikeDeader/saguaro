// tests/glm_beside_stream_test.cpp - bl1 (GLM: a long prompt read BESIDE running answers also under
// --kv-streaming): the beside-read gate's decision core (include/saguaro/core/glm_beside_stream.hpp) - no GPU.
//
// The gate (Glm5Model::prefill_beside_ok) asks whether a prompt arriving while others decode may be read on a
// thread of its own.  Without --kv-streaming every part is beside-ok; with it the read takes the sequence's own
// host copy and residency maps into its View, so SAGUARO_GLM_BESIDE_STREAM decides - on (the default since bl2,
// read once at the gate in glm_model.hpp), it is beside as it is without streaming; 0 (the opt-out), a streamed
// model's read stops the others.  A split's parts are walked in order: the model is beside-ok when every part is.
// The rule takes the switch's value as a parameter, so the truth table below is the same whatever the default;
// the default itself (true at the gate) is the engine's, not this file's.
#include <cstdio>

#include "saguaro/core/glm_beside_stream.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using maya::core::beside_part_ok;
    using maya::core::beside_model_ok;

    // the part's truth table: no stream - always beside-ok; a stream - only with the switch
    CHECK(beside_part_ok(false, false));
    CHECK(beside_part_ok(false, true));
    CHECK(!beside_part_ok(true, false));
    CHECK(beside_part_ok(true, true));

    // the walk over a model's parts: every part beside-ok, and the first refusal is the model's
    const bool none[1] = {false};   // no --kv-streaming (or no DSA layer on the part): the switch is not asked
    CHECK(beside_model_ok(none, 1, false));
    CHECK(beside_model_ok(none, 1, true));
    const bool some[1] = {true};    // --kv-streaming: the switch decides
    CHECK(!beside_model_ok(some, 1, false));
    CHECK(beside_model_ok(some, 1, true));
    // a split: one streamed part refuses the switch-off model; the switch lets the whole split through, and a
    // part without a stream never refuses on its own
    const bool split[3] = {true, false, true};
    CHECK(!beside_model_ok(split, 3, false));
    CHECK(beside_model_ok(split, 3, true));
    const bool head_only[2] = {false, true};
    CHECK(!beside_model_ok(head_only, 2, false));
    CHECK(beside_model_ok(head_only, 2, true));

    // bl2: the switch's default is on (a flip back to off would pass every truth-table check above)
    CHECK(maya::core::kBesideStreamDefault);

    std::printf("glm_beside_stream_test: ok\n");
    return 0;
}
