// include/saguaro_qfn/spec/dflash2_vocab_band.hpp - the DFlash2 drafter's dynamic restricted vocabulary band
// ([0, N) U [248044, vocab)) and the per-stream mid-vocab fallback state machine (Strata's 2824b77, PR #9326).
//
// Algorithm and Qwen4 vocabulary band geometry adapted from GPTware TensorFold
// (Copyright 2026 GPTware / TensorFold contributors, Apache-2.0):
//   - Restricts the DFlash2 LM head to [0, N) (default N = 131072) plus the special/added token tail
//     [248044, 248320) (276 tokens: <think>, tool-call markers, FIM, EOS/pad) when no static vocab
//     file is loaded, cutting draft LM-head memory traffic by ~47% with zero external vocab file and
//     zero extra head weight VRAM copy.
//   - Per-stream mid-vocab fallback counter (`midvocab`): if a verified/anchor token falls in the
//     unscored middle band [N, 248044), bump midvocab = min(8, midvocab + 2); otherwise decay by 1.
//     While midvocab > 0, the drafter scores the full 248,320 vocabulary (its own graph table).
//   - 100% lossless: target verification is unchanged; greedy output is identical by construction.
//
// The engine's one switch is SAGUARO_DF2_FASTDRAFT (default off): the band is built in
// Dflash2Drafter::bind_raw from from_env_str() with the default prefix when the switch is on, the head
// is Qwen4's (248320 rows) and no static draft vocabulary file is loaded.  Pure: no device types, no
// environment read here - the unit test pins the geometry, the mapping and the state machine.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

struct Df2VocabBand {
    static constexpr int32_t kQwen4Vocab = 248320;
    static constexpr int32_t kQwen4TailStart = 248044;  ///< 276 special/added tail tokens [248044, 248320)
    static constexpr int32_t kDefaultPrefix = 131072;
    static constexpr int32_t kMinPrefix = 256;

    int32_t prefix = 0;       ///< Scored prefix [0, prefix); 0 when the band is inactive.
    int32_t tail_start = 0;   ///< Scored special tail [tail_start, total_vocab).
    int32_t total_vocab = 0;  ///< Full target vocabulary size.

    bool active() const {
        return prefix > 0 && tail_start > prefix && total_vocab > tail_start;
    }

    int32_t tail_len() const {
        return active() ? (total_vocab - tail_start) : 0;
    }

    int32_t scored_rows() const {
        return active() ? (prefix + tail_len()) : total_vocab;
    }

    /// True if token ID falls in the unscored middle band [prefix, tail_start).
    bool is_mid_vocab(int32_t tok) const {
        return active() && tok >= prefix && tok < tail_start;
    }

    /// True if token ID is inside the active scored bands [0, prefix) U [tail_start, total_vocab).
    bool is_scored(int32_t tok) const {
        if (tok < 0 || tok >= total_vocab) return false;
        if (!active()) return true;
        return tok < prefix || tok >= tail_start;
    }

    /// Map compact band index [0, scored_rows()) -> true vocabulary token ID.
    int32_t map_index(int32_t idx) const {
        if (!active()) return idx;
        return idx < prefix ? idx : (tail_start + (idx - prefix));
    }

    /// Parse the band's prefix string (pure for the unit testing): a null or empty `raw` is the default
    /// band; "0" is the explicit kill switch (the full vocabulary); a number outside
    /// [kMinPrefix, kQwen4TailStart) or an unparsable string falls back to the safe default.  The band
    /// stays inactive on any other vocabulary than Qwen4's, or with a static draft vocabulary file.
    static Df2VocabBand from_env_str(int32_t vocab, bool has_static_vocab_file, const char* raw) {
        Df2VocabBand b{};
        b.total_vocab = vocab > 0 ? vocab : 0;
        if (has_static_vocab_file || vocab != kQwen4Vocab) return b;
        if (raw == nullptr || raw[0] == '\0') {
            b.prefix = kDefaultPrefix;
            b.tail_start = kQwen4TailStart;
            return b;
        }
        const char* p = raw;
        while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (*p == '\0') {
            b.prefix = kDefaultPrefix;
            b.tail_start = kQwen4TailStart;
            return b;
        }
        char* end = nullptr;
        const long parsed = std::strtol(p, &end, 10);
        if (end == p) {
            // Unparsable: fall back to the safe default.
            b.prefix = kDefaultPrefix;
            b.tail_start = kQwen4TailStart;
            return b;
        }
        while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (*end != '\0') {
            b.prefix = kDefaultPrefix;
            b.tail_start = kQwen4TailStart;
            return b;
        }
        if (parsed == 0) {
            return b;  // explicit kill switch: the full vocabulary
        }
        if (parsed < kMinPrefix || parsed >= kQwen4TailStart) {
            b.prefix = kDefaultPrefix;
            b.tail_start = kQwen4TailStart;
            return b;
        }
        b.prefix = static_cast<int32_t>(parsed);
        b.tail_start = kQwen4TailStart;
        return b;
    }
};

struct Df2MidVocabState {
    static constexpr uint8_t kCap = 8;
    uint8_t midvocab = 0;

    void reset() { midvocab = 0; }

    /// Observe the newly verified anchor token for a draft round.
    /// Returns true if this round should score the full vocabulary (fallback active or band inactive).
    bool observe_token(int32_t tok, const Df2VocabBand& band) {
        if (!band.active()) return true;
        if (band.is_mid_vocab(tok)) {
            midvocab = static_cast<uint8_t>(std::min<int>(kCap, static_cast<int>(midvocab) + 2));
        } else if (midvocab > 0) {
            --midvocab;
        }
        return midvocab > 0;
    }

    /// Observe a span of newly verified tokens (e.g., all accepted tokens in a verify window).
    /// Any mid-vocab token in the span bumps midvocab by +2 (capped at 8); otherwise decays by 1.
    /// (The solo CLI loop observes one anchor per round; a span is the serve-side phase's shape.)
    bool observe_span(const int32_t* toks, int n, const Df2VocabBand& band) {
        if (!band.active()) return true;
        bool hit_mid = false;
        for (int i = 0; i < n; ++i) {
            if (band.is_mid_vocab(toks[i])) {
                hit_mid = true;
                break;
            }
        }
        if (hit_mid) {
            midvocab = static_cast<uint8_t>(std::min<int>(kCap, static_cast<int>(midvocab) + 2));
        } else if (n > 0 && midvocab > 0) {
            --midvocab;
        }
        return midvocab > 0;
    }

    bool use_full_vocab(const Df2VocabBand& band) const {
        return !band.active() || midvocab > 0;
    }
};

}  // namespace strata::spec