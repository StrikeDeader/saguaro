// models/nemochonk/mtp/mtp.cpp - the NemoChonk MTP head's host backend (PLAN-nemochonk N0.10): ref.py's
// Model.mtp() (tools/nemochonk) step for step, on the family's own libraries - moe.hpp's dense_mm / rms_norm /
// moe_forward for the matmuls, norms and the MoE layer, kernels/dsa.hpp's index_scores_f32 / index_picks for
// the indexer, and this header's mtp_attn_head for the attention over the picked rows.  The device backend
// (mtp.cu) runs the same inline core; the projections, indexer and MoE reach a card through their own
// libraries' kernels, so this file is the correctness reference the tiny goldens judge.
//
// Host code: it allocates (the step's scratch and the state's buffers) and is never compiled for the device.
#include "nemochonk/mtp/mtp.hpp"

#include <cmath>
#include <cstring>

namespace nemochonk::mtp {

using nemochonk::dsa::index_picks;
using nemochonk::dsa::index_scores_f32;
using nemochonk::dsa::layer_norm;
using nemochonk::moe::dense_mm;
using nemochonk::moe::moe_forward;
using nemochonk::moe::rms_norm;

// ---- the state: the layer's own DSA K/V + indexer rows, grown by the draft chain and rolled back by it
void State::reserve(int64_t rows, int64_t head_dim, int64_t idim) {
    if (rows <= cap) return;
    k.resize((size_t) rows * (size_t) head_dim);
    v.resize((size_t) rows * (size_t) head_dim);
    ik.resize((size_t) rows * (size_t) idim);
    cap = rows;
}

void State::append(const float* k_, const float* v_, const float* ik_, int64_t rows, int64_t head_dim,
                   int64_t idim) {
    if (rows <= 0) return;
    reserve(n + rows, head_dim, idim);
    std::memcpy(k.data() + (size_t) n * (size_t) head_dim, k_, (size_t) rows * (size_t) head_dim * sizeof(float));
    std::memcpy(v.data() + (size_t) n * (size_t) head_dim, v_, (size_t) rows * (size_t) head_dim * sizeof(float));
    std::memcpy(ik.data() + (size_t) n * (size_t) idim, ik_, (size_t) rows * (size_t) idim * sizeof(float));
    n += rows;
}

void State::rollback(int64_t rows) {
    if (rows <= 0) return;
    n = rows >= n ? 0 : n - rows;
}

// ---- the step
void mtp_step(const Shapes& s, const Weights& w, const float* emb, const float* h, int64_t T, State& state,
              Result& R, void* stream) {
    (void) stream;   // the host backend runs inline; the parameter is the device backends'
    const int64_t dim = s.dim, nh = s.heads, hd = s.head_dim;
    const int64_t ih = s.indexer.heads, idim = s.indexer.dim, topk = s.indexer.topk;
    const float eps = s.eps, deps = s.dsa_eps;
    if (T <= 0 || dim <= 0 || nh <= 0 || hd <= 0 || ih <= 0 || idim <= 0) return;

    const int64_t n0 = state.n;
    const int64_t n = n0 + T;

    // e + h norms, then eh_proj on concat(e, h)
    std::vector<float> e((size_t) T * dim), hh((size_t) T * dim), cat((size_t) T * 2 * dim), x((size_t) T * dim);
    for (int64_t t = 0; t < T; ++t) {
        mtp_rms_norm(emb + t * dim, e.data() + t * dim, w.enorm_w, dim, eps);
        mtp_rms_norm(h + t * dim, hh.data() + t * dim, w.hnorm_w, dim, eps);
        std::memcpy(cat.data() + t * 2 * dim, e.data() + t * dim, (size_t) dim * sizeof(float));
        std::memcpy(cat.data() + t * 2 * dim + dim, hh.data() + t * dim, (size_t) dim * sizeof(float));
    }
    dense_mm(w.t_eh_proj, w.eh_proj_w, (size_t) 2 * dim, (size_t) dim, cat.data(), x.data(), (size_t) T);
    R.x.assign(x.begin(), x.end());

    // the DSA layer's projections, all on the attention input (the eh_proj output, normed)
    std::vector<float> cur((size_t) T * dim);
    for (int64_t t = 0; t < T; ++t) mtp_rms_norm(x.data() + t * dim, cur.data() + t * dim, w.attn_norm_w, dim, eps);

    std::vector<float> q((size_t) T * nh * hd), k((size_t) T * hd), v((size_t) T * hd);
    dense_mm(w.t_q, w.q_w, (size_t) dim, (size_t) nh * hd, cur.data(), q.data(), (size_t) T);
    dense_mm(w.t_k, w.k_w, (size_t) dim, (size_t) hd, cur.data(), k.data(), (size_t) T);
    dense_mm(w.t_v, w.v_w, (size_t) dim, (size_t) hd, cur.data(), v.data(), (size_t) T);

    // the indexer's inputs: q is LayerNorm(x) then projected, k is projected then LayerNorm'd, w is the
    // head projection over sqrt(heads * dim)
    std::vector<float> qn((size_t) T * dim), ik0((size_t) T * idim), iw0((size_t) T * ih);
    std::vector<float> iq((size_t) T * ih * idim), ik((size_t) T * idim), iw((size_t) T * ih);
    for (int64_t t = 0; t < T; ++t) layer_norm(cur.data() + t * dim, w.q_norm_w, w.q_norm_b, (int) dim, deps,
                                                qn.data() + t * dim);
    dense_mm(w.t_iq, w.iq_w, (size_t) dim, (size_t) ih * idim, qn.data(), iq.data(), (size_t) T);
    dense_mm(w.t_ik, w.ik_w, (size_t) dim, (size_t) idim, cur.data(), ik0.data(), (size_t) T);
    for (int64_t t = 0; t < T; ++t)
        layer_norm(ik0.data() + t * idim, w.k_norm_w, w.k_norm_b, (int) idim, deps, ik.data() + t * idim);
    dense_mm(w.t_iw, w.iw_w, (size_t) dim, (size_t) ih, cur.data(), iw0.data(), (size_t) T);
    const float ws = (float) (1.0 / std::sqrt((double) (idim * ih)));
    for (size_t i = 0; i < iw.size(); ++i) iw[i] = iw0[i] * ws;

    // the layer's own state grows by this step's rows before the scores (the causal end is n0 + t + 1)
    state.append(k.data(), v.data(), ik.data(), T, hd, idim);

    // the indexer's scores and the picks they make
    std::vector<float> score((size_t) T * n);
    index_scores_f32(iq.data(), state.ik.data(), iw.data(), (int) n0, (int) T, (int) n, (int) ih, (int) idim,
                     score.data());
    std::vector<int32_t> picks((size_t) T * topk, -1);
    std::vector<float> margin((size_t) T), scratch((size_t) n);
    index_picks(score.data(), (long long) n, (int) n0, (int) T, (int) topk, scratch.data(), picks.data(),
                margin.data());

    // the attention over the picked rows: one K/V head (MQA), the picks shared across the query heads
    std::vector<float> kqv((size_t) T * nh * hd);
    const double sqrt_hd = std::sqrt((double) hd);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t hh2 = 0; hh2 < nh; ++hh2)
            mtp_attn_head(q.data() + ((size_t) t * nh + hh2) * hd, state.k.data(), state.v.data(),
                          picks.data() + (size_t) t * topk, topk, hd, sqrt_hd,
                          kqv.data() + ((size_t) t * nh + hh2) * hd);

    // the output projection, the first residual, the FFN input and the shortcut MoE read
    std::vector<float> mixer((size_t) T * dim), resid((size_t) T * dim), cur2((size_t) T * dim),
        routed((size_t) T * dim);
    dense_mm(w.t_o, w.o_w, (size_t) nh * hd, (size_t) dim, kqv.data(), mixer.data(), (size_t) T);
    for (size_t i = 0; i < resid.size(); ++i) resid[i] = x[i] + mixer[i];
    for (int64_t t = 0; t < T; ++t) mtp_rms_norm(resid.data() + t * dim, cur2.data() + t * dim, w.ffn_norm_w, dim,
                                                 eps);
    if (w.pre_exp_norm_w != nullptr)
        for (int64_t t = 0; t < T; ++t)
            mtp_rms_norm(x.data() + t * dim, routed.data() + t * dim, w.pre_exp_norm_w, dim, eps);
    else
        std::memcpy(routed.data(), cur2.data(), (size_t) T * dim * sizeof(float));

    // the MoE layer (N0.7), the second residual, the shared head norm, the head
    moe_forward(w.moe, cur2.data(), routed.data(), (size_t) T, R.moe);
    std::vector<float> y((size_t) T * dim);
    for (size_t i = 0; i < y.size(); ++i) y[i] = resid[i] + R.moe.y[i];
    std::vector<float> mh((size_t) T * dim);
    for (int64_t t = 0; t < T; ++t)
        mtp_rms_norm(y.data() + t * dim, mh.data() + t * dim, w.shared_head_norm_w, dim, eps);

    if (w.head_w != nullptr && w.vocab > 0) {
        R.logits.assign((size_t) T * (size_t) w.vocab, 0.0f);
        dense_mm(w.t_head, w.head_w, (size_t) dim, (size_t) w.vocab, mh.data(), R.logits.data(), (size_t) T);
    }

    // the seams the goldens carry
    R.q = std::move(q);
    R.k = std::move(k);
    R.v = std::move(v);
    R.iq = std::move(iq);
    R.ik = std::move(ik);
    R.iw = std::move(iw);
    R.score = std::move(score);
    R.picks = std::move(picks);
    R.margin = std::move(margin);
    R.kqv = std::move(kqv);
    R.mixer = std::move(mixer);
    R.resid = std::move(resid);
    R.y = std::move(y);
    R.mh = std::move(mh);
}

// ---- the draft head over a likely-vocabulary subset (the QFN MtpDrafter's --mtp-draft-vocab precedent)
bool validate_draft_vocab(const int32_t* ids, int64_t n_ids, int64_t vocab, std::string& err) {
    if (ids == nullptr && n_ids > 0) {
        err = "nemochonk mtp: the draft-vocab subset is null";
        return false;
    }
    if (n_ids < 0) {
        err = "nemochonk mtp: the draft-vocab subset count is negative";
        return false;
    }
    std::vector<bool> seen((size_t) vocab, false);
    for (int64_t i = 0; i < n_ids; ++i) {
        const int64_t id = ids[i];
        if (id < 0 || id >= vocab) {
            err = "nemochonk mtp: the draft-vocab subset has token id " + std::to_string(id) +
                  " outside 0.." + std::to_string(vocab - 1);
            return false;
        }
        if (seen[(size_t) id]) {
            err = "nemochonk mtp: the draft-vocab subset repeats token id " + std::to_string(id);
            return false;
        }
        seen[(size_t) id] = true;
    }
    return true;
}

void draft_head_logits(const Shapes& s, const Weights& w, const float* mh, const int32_t* ids, int64_t T,
                       int64_t n_ids, std::vector<float>& out, void* stream) {
    (void) stream;
    out.assign((size_t) T * (size_t) n_ids, 0.0f);
    if (T <= 0 || n_ids <= 0 || w.head_w == nullptr || w.vocab <= 0 || s.dim <= 0) return;
    // gather the subset's head rows, then the shared head's own dense_mm over them: the subset's logits are
    // the full head's on those ids, bit for bit
    const size_t rb = moe::row_bytes(w.t_head, (size_t) s.dim);
    std::vector<uint8_t> gathered((size_t) n_ids * rb);
    for (int64_t i = 0; i < n_ids; ++i)
        std::memcpy(gathered.data() + (size_t) i * rb, w.head_w + (size_t) ids[i] * rb, rb);
    dense_mm(w.t_head, gathered.data(), (size_t) s.dim, (size_t) n_ids, mh, out.data(), (size_t) T);
}

}  // namespace nemochonk::mtp