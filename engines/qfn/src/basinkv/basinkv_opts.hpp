// src/basinkv/basinkv_opts.hpp - the house switch surface for BasinKV: the SAGUARO_BASINKV* environment
// this tree's engine reads in place of upstream's strata-poly CLI flags (--basinkv, --basinkv-resident,
// --basinkv-cap, --basinkv-index, --basinkv-kv-quant, --basinkv-alpha, --basinkv-beta), and the pool
// config those flags built.  Default OFF: the mode changes numerics (sparse block selection changes
// attention), so it never turns on by itself (docs/SETTINGS.md carries the rows).
//
// The pool has no production caller yet - the QSA layer's wiring is the follow-up this port's REPORT
// maps - so nothing reads these in a running engine today; the gate is here, classified and documented,
// ready for that wiring to call.  Upstream took the same knobs as flags on its engine's options struct
// (qwen4.cpp's BasinKvConfig block); the names, defaults and validation are upstream's, read from the
// environment the house way (std::getenv of the SAGUARO_* name, as the rest of engines/qfn does).
#pragma once

#include "basinkv.hpp"

#include <cstdlib>
#include <string>

namespace strata::poly {

/// The mode's knobs as the environment carries them (upstream's flag defaults).
struct BasinKvEnvOptions {
    bool on = false;                ///< SAGUARO_BASINKV=1 (default off)
    int32_t resident = 2048;        ///< SAGUARO_BASINKV_RESIDENT: the hot slab's tokens (a multiple of 256)
    int32_t cap = 8;                ///< SAGUARO_BASINKV_CAP: cold blocks admitted per KV head per step (1..64)
    std::string index = "quest";    ///< SAGUARO_BASINKV_INDEX: quest | sphere
    std::string kv_quant = "int8";  ///< SAGUARO_BASINKV_KV_QUANT: int8 | wht_int4
    float alpha = -1.0f;            ///< SAGUARO_BASINKV_ALPHA: the Shrunk-Box radius weight (< 0: auto)
    float beta = 0.10f;             ///< SAGUARO_BASINKV_BETA: the SphereIndex subspace radius weight
};

inline bool basinkv_env_on() {
    const char* v = std::getenv("SAGUARO_BASINKV");
    return v != nullptr && v[0] == '1';
}

inline int32_t basinkv_env_int(const char* name, int32_t dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return static_cast<int32_t>(std::strtol(v, nullptr, 10));
}

inline float basinkv_env_float(const char* name, float dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return std::strtof(v, nullptr);
}

inline std::string basinkv_env_string(const char* name, const char* dflt) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::string(v) : std::string(dflt);
}

/// The knobs from the environment, with upstream's defaults where a name is absent.
inline BasinKvEnvOptions basinkv_env_options() {
    BasinKvEnvOptions o;
    o.on = basinkv_env_on();
    o.resident = basinkv_env_int("SAGUARO_BASINKV_RESIDENT", o.resident);
    o.cap = basinkv_env_int("SAGUARO_BASINKV_CAP", o.cap);
    o.index = basinkv_env_string("SAGUARO_BASINKV_INDEX", o.index.c_str());
    o.kv_quant = basinkv_env_string("SAGUARO_BASINKV_KV_QUANT", o.kv_quant.c_str());
    o.alpha = basinkv_env_float("SAGUARO_BASINKV_ALPHA", o.alpha);
    o.beta = basinkv_env_float("SAGUARO_BASINKV_BETA", o.beta);
    return o;
}

/// The pool's config from the environment's knobs and the model's geometry - the wiring's call: geometry
/// from the model, max_seq_len from the context, device_id from the session.  Throws
/// std::invalid_argument with the reason on a bad knob (the parsers and basinkv_partition_window);
/// BasinKvPool::init() validates the geometry itself.
inline BasinKvConfig basinkv_config_from_env(int32_t n_layers, int32_t n_head_q, int32_t n_head_kv,
                                             int32_t head_dim, int32_t rope_dim, int32_t max_seq_len,
                                             int32_t device_id) {
    const BasinKvEnvOptions o = basinkv_env_options();
    BasinKvConfig cfg;
    cfg.n_layers = n_layers;
    cfg.n_head_q = n_head_q;
    cfg.n_head_kv = n_head_kv;
    cfg.head_dim = head_dim;
    cfg.rope_dim = rope_dim;
    cfg.block_size = 16;
    basinkv_partition_window(o.resident, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
    cfg.max_seq_len = max_seq_len;
    cfg.transfer_cap = o.cap;
    cfg.quest_alpha = o.alpha;
    cfg.sphere_beta = o.beta;
    cfg.index_mode = basinkv_parse_index_mode(o.index);
    cfg.host_quant = basinkv_parse_host_quant(o.kv_quant);
    cfg.device_id = device_id;
    return cfg;
}

}  // namespace strata::poly