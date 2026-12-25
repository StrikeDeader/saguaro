// models/nemochonk/loader/layer_shapes.hpp - the loader's Geometry -> the kernel libraries' shapes (F3 / F4,
// PLAN-nemochonk-flash 4F rows N0.3-N0.6).  This is the one place a loaded file's hparams become the GDP,
// indexer and MQA configs the kernels take, so no caller has to know which model it is holding: the GDP
// layer's conv channels, head count and decay floor, the indexer's heads x dim, scale and top-k and the MQA
// layer's query-head count all come off the file's own metadata keys.
//
//     ssm.state_size            -> GdpShapes::d          ssm.group_count   -> GdpShapes::h
//     ssm.inner_size /
//       ssm.time_step_rank      -> GdpShapes::v          ssm.conv_kernel   -> GdpShapes::conv
//     params.json's num_householder (the one value the GGUF does not carry) -> GdpShapes::r
//     ssm.decay_min             -> gdp_decay_prep's lo / has_floor
//     attention.indexer.head_count / .key_length / .top_k / layer_norm_epsilon -> dsa::Config
//     attention.head_count / .key_length / attention.indexer.top_k             -> mqa::Config
//
// Header-only and dependency-free on the link side: it reads the Geometry's fields and builds value types,
// so a translation unit that includes it needs no kernel library linked in (the structs and the scale
// helpers are inline).  The kernels' entry points stay exactly as N0 left them - no interface changed here.
#pragma once

#include "nemochonk/kernels/dsa.hpp"
#include "nemochonk/kernels/gdp.hpp"
#include "nemochonk/kernels/mqa.hpp"
#include "nemochonk/loader/gguf_loader.hpp"

#include <utility>

namespace nemochonk::loader {

/// The GDP layer's shape (N0.3): d, h, v, r, conv from the file's hparams.  gdp_channels() over the result
/// is the conv's width - 16,896 at Nano, 28,160 at Flash (q + k + v: h*d + r*h*(d + v)).
inline kernels::GdpShapes gdp_shapes(const Geometry& g) {
    return {g.gdp_qk_dim, g.gdp_qk_heads, g.gdp_v_dim, g.num_householder, g.conv_kernel};
}

/// The decay's clip: the file's ssm.decay_min when it carries one, otherwise no clip (Nano's files carry
/// none and clip nothing; Flash's carries -20.0).  Returns (lo, has_floor) for gdp_decay_prep.
inline std::pair<double, bool> decay_floor(const Geometry& g) {
    return {g.decay_min, g.has_decay_min && g.decay_min < 0.0};
}

/// The lightning indexer's geometry (N0.5): heads x dim, top-k and the DSA norms' epsilon.  The head
/// weights' scale is dsa::Config::scale() - 1 / sqrt(heads * dim), 1 / sqrt(512) at Nano, 1 / sqrt(1024)
/// at Flash - computed from these two fields, never a literal.
inline nemochonk::dsa::Config dsa_config(const Geometry& g) {
    return {(int) g.idx_heads, (int) g.idx_dim, (int) g.idx_topk, (float) g.idx_norm_eps};
}

/// The sparse MQA layer's geometry (N0.6): the query heads, the one K/V head's width, the picks per row and
/// the 1 / sqrt(dim) score scale.
inline nemochonk::mqa::Config mqa_config(const Geometry& g) {
    return {(int) g.n_heads, (int) g.head_dim, nemochonk::mqa::mqa_scale((int) g.head_dim), (int) g.idx_topk};
}

}  // namespace nemochonk::loader
