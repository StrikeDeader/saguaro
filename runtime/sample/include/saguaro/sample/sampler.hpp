// runtime/sample/include/saguaro/sample/sampler.hpp - the one sampler's entry points (PLAN-migration P8
// item 1; ref/ARCH-saguaro.md 8):
//
//     class Sampler { sample(LogitsWindow, params, out); verify(target, q, drafts, params, rng); }
//
// ONE sampler for every engine: the runtime owns the call, the engine owns the device.  A window that lives
// on the host (the CPU-lane head, ref/ARCH-saguaro.md 3.1) runs the host reference in chain.hpp /
// accept.hpp; a device or unified window runs the engine's registered `Backend` - QFN's kernel launches from
// engines/qfn/src/kernels/cuda/sampler.cu, whose math chain.hpp transcribes line for line.  Both answer with
// the same token: `runtime/sample/tests/` pins the host reference against the recorded picks of the
// reference engine's math, and the engine's own parity tests (sampler_parity, spec_verify_parity) pin its
// kernels against that same math on the card.
//
// Deviations from ARCH 8's sketch, all forced by what exists today: `verify` takes the drafter's
// (id, probability) list buffer (spec_prob.hpp's kQStride rows) rather than a second logits window - the
// drafter's chain runs on the device and hands the list over, which is QFN's shape; `sample` and `verify`
// carry the penalty history, the mask hook and the stream, which the chain needs and the sketch predates.
// The `Rng&` is Params' (seed, counter): the counter RNG is keyed (seed, request, position), so there is no
// separate state to thread.
//
// DEVICE-PATH LAYOUT: both device entry points take the window's cell-0 rows CONTIGUOUS (`rows`), which is
// QFN's shape today (verify.cpp's head_logits_ is T x n_vocab_, the drafts in their own buffers).  ARCH 3.1's
// [rows x (1 + max_draft)] x vocab stride form is the runtime's future window; when P7 brings it, the stride
// mapping happens here or in the backend registration - the host path already reads cell_at(t, 0).
#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "saguaro/sample/accept.hpp"
#include "saguaro/sample/chain.hpp"
#include "saguaro/sample/mask.hpp"
#include "saguaro/sample/types.hpp"

namespace saguaro::sample {

class Sampler {
public:
    // The engine's device-side entry points - device pointers throughout, `stream` carries the ordering, so
    // the calls are capturable (QFN's contract, its sampler.hpp's device-pointer warning applies verbatim:
    // passing host memory for `logits` faults on the device and is reported by whatever synchronises NEXT).
    // A null member is an entry point this backend does not have.
    struct Backend {
        // (n_tokens, n_vocab) logits -> one token id per row.  QFN: strata::kernels::sample_tokens.
        void (*sample_tokens)(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                              const Params& p, int* out, void* stream) = nullptr;
        // The verify window's head under rejection sampling; false when the split sampler cannot run and the
        // caller must fall back to `sample_tokens` (exact match) - QFN's sample_tokens_spec, same contract.
        bool (*sample_tokens_spec)(const float* logits, int n_tokens, int n_vocab, const int* history,
                                   int history_len, const Params& p, const int32_t* dtok, const int32_t* qbuf,
                                   int n_q, int* out, void* stream) = nullptr;
    };

    void set_backend(const Backend* backend) { backend_ = backend; }
    const Backend* backend() const { return backend_; }

    // One launch over the window's cell-0 rows: row t samples `window.cell_at(t, 0)`.  `params` is one entry
    // per row, or a SINGLE entry broadcast to every row - one request per window, QFN's shape, which is what
    // the device path's one launch takes (params[0]) whatever the span's size.  `out` is one int32 per row.
    // The host path runs row by row; the device path is the engine's one launch.
    void sample(const LogitsWindow& window, std::span<const Params> params, const int* history, int history_len,
                std::span<int32_t> out, const MaskHook* mask = nullptr, void* stream = nullptr) {
        if (window.n_rows <= 0 || window.vocab <= 0) return;
        if (params.empty()) die("sample: no params");
        if (params.size() != 1 && params.size() < (size_t) window.n_rows)
            die("sample: params span is neither one request nor one per row");
        if (out.size() < (size_t) window.n_rows) die("sample: out smaller than the window");
        if (window.where != Where::kHost) {
            if (backend_ == nullptr || backend_->sample_tokens == nullptr)
                die("sample: a device or unified window needs a backend with sample_tokens");
            backend_->sample_tokens(window.rows, window.n_rows, window.vocab, history, history_len, params[0],
                                    reinterpret_cast<int*>(out.data()), stream);
            return;
        }
        for (int t = 0; t < window.n_rows; ++t) {
            const Params& rowp = params.size() == 1 ? params[0] : params[(size_t) t];
            out[(size_t) t] = sample_row(window.cell_at(t, 0), window.vocab, rowp,
                                         history != nullptr ? history + (size_t) t * (size_t) history_len
                                                            : nullptr,
                                         history_len, (uint64_t) t, mask);
        }
    }

    // The verify window: row t judges `drafts[t]` (token t + 1 of the window), the last row is the bonus
    // token's plain sample; `qbuf` holds the first `n_q` rows' kQStride-slot (id, probability) lists (null:
    // every row a point mass); `history` is (n_rows, history_len), built by `penalty_rows` so drafting cannot
    // change which tokens are penalised.  `out_tokens` gets one token id per row (device-compatible layout);
    // `out_rows` (optional) the per-row token + accept flag.  Returns the accepted prefix length - the
    // engine's `while (a < T-1 && window[a+1] == out[a]) ++a`, which is exactly the leading rows whose
    // output equals the draft they judged: a rejection's residual is never the draft, and an exact match's
    // token equals it iff the draft was accepted.
    //
    // The device path runs the engine's rejection kernel when it has one and it launches, else falls back to
    // exact match - QFN's caller rule, verbatim (verify.cpp's judged / sample_tokens pair).  The mask hook
    // applies on the host path only until the engines' device samplers carry one (P7).
    int verify(const LogitsWindow& target, const int32_t* qbuf, int n_q, std::span<const int32_t> drafts,
               const Params& p, const int* history, int history_len, int32_t* out_tokens,
               VerifyRowOut* out_rows = nullptr, const MaskHook* mask = nullptr, void* stream = nullptr) {
        const int n_rows = target.n_rows;
        if (n_rows <= 0 || target.vocab <= 0) return 0;
        if (drafts.size() + 1 < (size_t) n_rows) die("verify: fewer drafts than window rows minus one");
        if (out_tokens == nullptr) die("verify: out_tokens is required (the device path writes it)");
        if (target.where != Where::kHost) {
            if (backend_ == nullptr) die("verify: a device or unified window needs a backend");
            int* toks = reinterpret_cast<int*>(out_tokens);
            if (backend_->sample_tokens_spec != nullptr &&
                backend_->sample_tokens_spec(target.rows, n_rows, target.vocab, history, history_len, p,
                                             drafts.data(), qbuf, n_q, toks, stream)) {
                fill_flags(out_rows, out_tokens, drafts, n_rows);
                return prefix(out_tokens, drafts, n_rows);
            }
            if (backend_->sample_tokens == nullptr) die("verify: a device window needs sample_tokens or sample_tokens_spec");
            backend_->sample_tokens(target.rows, n_rows, target.vocab, history, history_len, p, toks, stream);
            fill_flags(out_rows, out_tokens, drafts, n_rows);
            return prefix(out_tokens, drafts, n_rows);
        }
        std::vector<VerifyRowOut> rows;
        if (out_rows == nullptr) {
            rows.resize((size_t) n_rows);
            out_rows = rows.data();
        }
        verify_rows(target.rows, n_rows, target.vocab, history, history_len, p, drafts.data(), qbuf, n_q, mask,
                    out_rows);
        for (int t = 0; t < n_rows; ++t) out_tokens[t] = out_rows[t].token;
        return prefix(out_tokens, drafts, n_rows);
    }

private:
    // The accepted prefix: the leading rows t < n_rows - 1 whose output equals the draft they judged.
    static int prefix(const int32_t* toks, std::span<const int32_t> drafts, int n_rows) {
        int a = 0;
        while (a < n_rows - 1 && toks[a] == drafts[(size_t) a]) ++a;
        return a;
    }
    // The device path's flags: the equality rule above, derived rather than computed (the device writes the
    // tokens only, as QFN's kernels do).
    static void fill_flags(VerifyRowOut* rows, const int32_t* toks, std::span<const int32_t> drafts,
                           int n_rows) {
        if (rows == nullptr) return;
        for (int t = 0; t < n_rows; ++t) {
            rows[t].token = toks[t];
            rows[t].accepted = t < n_rows - 1 && toks[t] == drafts[(size_t) t] ? 1 : 0;
        }
    }
    // (p8-one-sampler O4: caller misuse throws instead of ending the process - a serving caller answers a bad
    //  request, the runtime's convention is a throw (runtime/wire's wire_error), and an uncaught one still
    //  names the misuse through what())
    [[noreturn]] static void die(const char* what) {
        throw std::invalid_argument(std::string("saguaro::sample::Sampler: ") + what);
    }
    const Backend* backend_ = nullptr;
};

}  // namespace saguaro::sample