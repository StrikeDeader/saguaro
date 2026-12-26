// models/nemochonk/kernels/step_tab.hpp - a decode step's conversation-bound kernels with every address and position
// that changes from step to step read from a table in device memory (step_tab.cu), so a step's launches are the same
// call after call and record as one graph.  Tokens are row major: conversation r's cell j is token r * w + j.
#pragma once

#include "nemochonk/kernels/gdp.hpp"

#include <cstdint>

namespace nemochonk::kernels::step {

struct GdpRow {   // one conversation's recurrent state in one layer
    float* state;            // the state after the step
    const float* src;        // the state it starts from (state itself, or a slot of the last step's window)
    float* conv;             // the conv history, the same two
    const float* conv_src;
    float* win;              // the window's slots (null: a step of one token)
};
struct AttnRow {   // one conversation's stores in one attention layer
    std::int8_t* kv;         // int8 K then V then their scales, a row a position
    std::int8_t* keys;       // the indexer's keys
    float* scales;
    int n0;                  // the positions held before the step
    int pad;
};

// this card and shape have the kernels (tensor cores; d 128, conv 4, 16 heads of 256, a 4 x 128 indexer)
bool supported(const GdpShapes& s, int heads, int head_dim, int ih, int idim);

// the conv, silu, l2 norms, the beta gate and the decays of a step in one launch: qkv (T, C) -> q, k, v, beta (in
// place), gg; the conv history moves on, the window's slots written.  slot: a window slot's floats, the state first
void gdp_prep(const GdpRow* tab, const float* qkv, const float* conv_w, float* q, float* k, float* v, float* beta,
              const float* alpha, const float* dt_bias, const float* a_log, float* gg, const GdpShapes& s, int R, int w,
              float lo, bool has_floor, std::int64_t slot, void* stream);
// the recurrence (gdp_scan.cu's) and its readout o (T, h, v)
void gdp_scan(const GdpRow* tab, const float* q, const float* k, const float* v, const float* decay, const float* beta,
              float* o, const GdpShapes& s, int R, int w, std::int64_t slot, void* stream);

// the tokens' indexer keys (normed here) and K/V into the stores
void attn_store(const AttnRow* tab, const float* ik0, const float* kn_w, const float* kn_b, float eps, const float* kk,
                const float* vv, int R, int w, void* stream);
// each token's topk positions, where a conversation is longer than topk (else nothing: every position is picked)
void attn_picks(const AttnRow* tab, const float* iq, const float* iw, float iw_scale, int R, int w, int topk, float* score,
                std::int64_t stride, int* picks, float* margin, void* stream);
// the attention of q (T, heads, 256) over them; parts: kSplits x heads x 258 floats a token
inline constexpr int kSplits = 16;
void attn(const AttnRow* tab, const float* q, const int* picks, int R, int w, int topk, int heads, float scl, float* parts,
          float* out, void* stream);

}  // namespace nemochonk::kernels::step
