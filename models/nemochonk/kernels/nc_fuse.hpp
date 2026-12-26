// models/nemochonk/kernels/nc_fuse.hpp - launches of a decode step folded into the launch that reads their result.
// Off until measured; settable at run time so one load can compare both.
#pragma once

#include <cstddef>
#include <cstdlib>

namespace nemochonk::kernels {

inline bool fuse_env(const char* n) {
    const char* v = std::getenv(n);
    return v && v[0] && v[0] != '0';
}
// NEMOCHONK_FUSE_QUANT: a decode GEMV rounds its own Q8_0 activations (mm_q8_multi keeps its one pass for the group)
inline bool& fuse_quant() {
    static bool on = fuse_env("NEMOCHONK_FUSE_QUANT");
    return on;
}
// NEMOCHONK_FUSE_NORM: the indexer's k norm inside the key store, the MTP entries' two norms inside their concat
inline bool& fuse_norm() {
    static bool on = fuse_env("NEMOCHONK_FUSE_NORM");
    return on;
}
inline bool fuse_quant_on() { return fuse_quant(); }
inline bool fuse_norm_on() { return fuse_norm(); }

// a fused launch's shared memory: under every card's 48 KiB; a wider shape keeps the separate launch
constexpr size_t kFuseShmMax = 40 * 1024;

}  // namespace nemochonk::kernels
