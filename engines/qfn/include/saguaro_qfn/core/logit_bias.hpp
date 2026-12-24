#pragma once
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace strata::core {
// Native protocol: logit_bias=id:value,id:value. -100 is a hard exclusion, not a finite penalty.
inline bool parse_logit_bias(const std::string& text, int vocab, std::vector<float>& out, std::string& error) {
    out.clear();
    if (text.empty() || vocab <= 0) { error = "empty logit_bias or invalid vocabulary"; return false; }
    std::vector<float> bias((size_t) vocab, 0.0f);
    std::vector<bool> seen((size_t) vocab, false);
    const char* p = text.c_str();
    int banned = 0;
    for (;;) {
        if (*p < '0' || *p > '9') { error = "invalid logit_bias token ID"; return false; }
        char* end = nullptr;
        const unsigned long id = std::strtoul(p, &end, 10);
        if (*end != ':' || id >= (unsigned long) vocab || seen[id]) {
            error = "logit_bias ID outside vocabulary, duplicated, or missing ':'"; return false;
        }
        p = end + 1;
        const float value = std::strtof(p, &end);
        if (end == p || !std::isfinite(value) || value < -100 || value > 100 || (*end && *end != ',')) {
            error = "invalid logit_bias value (expected -100..100)"; return false;
        }
        seen[id] = true;
        bias[id] = value == -100 ? -std::numeric_limits<float>::infinity() : value;
        banned += value == -100;
        if (!*end) break;
        p = end + 1;
    }
    if (banned == vocab) { error = "logit_bias bans the entire vocabulary"; return false; }
    out = std::move(bias);
    return true;
}

// batch-logit-bias: the verifier stage that keeps a slot's bias - the one whose head samples.  `le` is the stage's
// layer end, -1 meaning "to the last layer": the Metal window's verifier never sets it (its init returns before the
// CUDA path fills it in), so it is the sampling stage too.  Live test 1 (12-19): Verifier::last_stage() read le -1 as
// "not the last", set_slot_logit_bias kept nothing on Metal, and every biased slot answered unbiased.
inline bool slot_bias_stage(long long le, long long n_layers) { return le < 0 || le == n_layers; }

// batch-logit-bias: a batch slot's logit_bias key.  The slot keeps the bias dense (vocab floats), so the count costs
// nothing at sampling time: a slot takes up to one entry per vocabulary id (a standing ban of a whole script - 100K
// ids and more - included).  Only a list LONGER than the vocabulary is refused by its count, before anything is
// allocated (it must repeat an id or name one outside the vocabulary); everything else is parse_logit_bias's rules -
// ids inside the vocabulary, no duplicates, -100..100, -100 a ban as -inf, not every id banned.  The server refuses
// the same count against its vocabulary (serve/logit_bias.py slot_bias_error) - the two move together.
// `out` is dense (vocab floats); false with `error` set (out empty) on any refusal - never truncated.
inline bool parse_slot_logit_bias(const std::string& text, int vocab, std::vector<float>& out, std::string& error) {
    out.clear();
    size_t entries = text.empty() ? 0 : 1;
    for (char c : text) entries += c == ',';
    if (vocab > 0 && entries > (size_t) vocab) {
        error = std::to_string(entries) + " entries for a vocabulary of " + std::to_string(vocab) +
                " - at most one per token id (the request is refused, not truncated)";
        return false;
    }
    if (!parse_logit_bias(text, vocab, out, error)) {
        if (error.empty()) error = "invalid logit_bias";
        out.clear();
        return false;
    }
    return true;
}
} // namespace strata::core
