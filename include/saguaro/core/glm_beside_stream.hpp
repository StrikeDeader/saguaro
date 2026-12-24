// include/saguaro/core/glm_beside_stream.hpp - bl1 (GLM: a long prompt read BESIDE running answers also under
// --kv-streaming): the beside-read gate's decision core, pure - no CUDA, no engine, no environment - so a host
// test checks it without a card (tests/glm_beside_stream_test.cpp).
//
// The gate (Glm5Model::prefill_beside_ok, include/saguaro/core/glm_model.hpp) asks whether a prompt that arrives
// while others decode may be read on a thread of its own (prefill_begin's background: the read's own stream, its
// own copy of the sequence's layout).  Without --kv-streaming a prompt is always beside-ok.  With it the host
// copy and the residency maps live in kv_ for the BOUND sequence only (seq_bind swaps them), and the prompt path
// read kv_ directly - so the read was refused: it would have written into whichever stream the decode bound
// meanwhile.  bl1 gave the read the sequence's own stream (PrefillState::View's kv, captured in prefill_begin
// while the sequence is bound) and kept nothing from giving it back under it (seq_release refuses the sequence a
// read holds), so SAGUARO_GLM_BESIDE_STREAM decides: on (the default since bl2), the read is beside as it is
// without streaming; 0 (the opt-out), the read stops the others as before.
//
// Host-only on purpose: the switch's reading (maya::glmenv::env_flag) stays at the gate; this is the rule alone.
#pragma once

namespace maya::core {

/// SAGUARO_GLM_BESIDE_STREAM's default (bl2: on) - the gate reads the switch with it, the host test pins it.
constexpr bool kBesideStreamDefault = true;

/// One part's answer: a part without a streamed K/V (no --kv-streaming, or no DSA layer on it) is always
/// beside-ok; a streamed part only with the switch on - its read takes the sequence's own stream into its View.
inline bool beside_part_ok(bool streamed, bool beside_stream) { return !streamed || beside_stream; }

/// The whole model's (the split's parts, one entry each - the gate walks them in order): every part beside-ok.
/// `part_streamed[i]`: part i has a bound KvStream; `beside_stream`: SAGUARO_GLM_BESIDE_STREAM.
inline bool beside_model_ok(const bool* part_streamed, int n_parts, bool beside_stream) {
    for (int i = 0; i < n_parts; ++i)
        if (!beside_part_ok(part_streamed[i], beside_stream)) return false;
    return true;
}

}  // namespace maya::core
