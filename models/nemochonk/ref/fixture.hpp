// NemoChonk reference fixtures for the N0 kernel tests: the tiny GGUFs and the NCG1 goldens that
// tools/nemochonk/goldens.py check writes into the build's fixture dir (ctest fixture `nemochonk_fixtures`).
// llama.* records are llama.cpp 3ea58b12 on the CPU; ref.* are tools/nemochonk/ref.py's intermediates,
// held to llama.cpp at every seam (manifest.json "rel"). Record names and shapes: tools/nemochonk/goldens.py.
#pragma once

#include "saguaro/artifact/gguf_reader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef NEMOCHONK_FIXTURE_DIR
#define NEMOCHONK_FIXTURE_DIR ""
#endif

namespace nemochonk::ref {

inline std::string fixture_dir() { return NEMOCHONK_FIXTURE_DIR; }   // set by the nemochonk_ref target
inline std::string fixture(const std::string& file) { return fixture_dir() + "/" + file; }

// ---- encodings, bit-exact with ggml's CPU rows
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f32_to_bf16(float f) {   // ggml_compute_fp32_to_bf16: round to nearest even, NaN kept quiet
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 64);
    return (uint16_t)((u + (0x7fff + ((u >> 16) & 1))) >> 16);
}
inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; --e; }
            u = s | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000 | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f32_to_f16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000;
    int32_t e = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffff;
    if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(s | 0x7c00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t)(s | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000;
        uint32_t sh = (uint32_t)(14 - e), hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return (uint16_t)(s | hm);
    }
    uint32_t hm = m >> 13, rem = m & 0x1fff;
    uint32_t out = s | ((uint32_t)e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) ++out;
    return (uint16_t)out;
}
inline float e8m0_half(uint8_t x) {       // GGML_E8M0_TO_FP32_HALF: the scale of the doubled kvalues
    uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline const int8_t* kvalues_mxfp4() {
    static const int8_t k[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return k;
}
// quantize_row_q8_0 as ggml-cpu runs it (x86 AVX: id = 127/amax, ties to even; ARM NEON computes
// 1/(amax/127), a possible 1-ulp difference), then dequantize:
// the activation every MXFP4 / Q8_0 matmul sees on ggml's CPU path (_ref's roundf differs on exact .5 ties)
inline void round_q8_0(const float* x, float* y, size_t n) {
    for (size_t b = 0; b < n; b += 32) {
        float amax = 0;
        for (size_t j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b + j]));
        const float dh = f16_to_f32(f32_to_f16(amax / 127.0f)), id = amax != 0 ? 127.0f / amax : 0.0f;
        for (size_t j = 0; j < 32; ++j) y[b + j] = dh != 0 ? std::nearbyint(x[b + j] * id) * dh : 0.0f;
    }
}

// raw rows -> float, n elements (a multiple of the block size)
inline void decode(uint32_t type, const uint8_t* raw, size_t n, float* out) {
    switch (type) {
    case 0: std::memcpy(out, raw, n * 4); return;
    case 1:
        for (size_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, raw + 2 * i, 2); out[i] = f16_to_f32(h); }
        return;
    case 30:
        for (size_t i = 0; i < n; ++i) { uint16_t h; std::memcpy(&h, raw + 2 * i, 2); out[i] = bf16_to_f32(h); }
        return;
    case 8:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = raw + 34 * b;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            for (int j = 0; j < 32; ++j) out[32 * b + j] = (float)(int8_t)blk[2 + j] * d;
        }
        return;
    case 39:
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = raw + 17 * b;
            const float d = e8m0_half(blk[0]);
            for (int j = 0; j < 16; ++j) {
                out[32 * b + j] = kvalues_mxfp4()[blk[1 + j] & 15] * d;
                out[32 * b + j + 16] = kvalues_mxfp4()[blk[1 + j] >> 4] * d;
            }
        }
        return;
    default: throw std::runtime_error("nemochonk::ref::decode: unsupported ggml type " + std::to_string(type));
    }
}
inline size_t row_bytes(uint32_t type, size_t n) {
    switch (type) {
    case 0: return n * 4;
    case 1: case 30: return n * 2;
    case 8: return n / 32 * 34;
    case 39: return n / 32 * 17;
    case 10: return n / 256 * 84;    // Q2_K
    case 16: return n / 256 * 66;    // IQ2_XXS
    case 17: return n / 256 * 74;    // IQ2_XS
    case 18: return n / 256 * 98;    // IQ3_XXS
    case 19: return n / 256 * 50;    // IQ1_S
    case 22: return n / 256 * 82;    // IQ2_S
    default: throw std::runtime_error("nemochonk::ref::row_bytes: unsupported ggml type " + std::to_string(type));
    }
}

// ---- NCG1 goldens
struct Array {
    bool is_int = false;
    std::vector<uint64_t> dims;   // numpy order, row-major
    std::vector<float> f;
    std::vector<int32_t> i;
    size_t size() const { return is_int ? i.size() : f.size(); }
    uint64_t dim(size_t k) const { return dims.at(k); }
};

class Golden {
public:
    explicit Golden(const std::string& path) : path_(path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open golden " + path);
        std::vector<char> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        size_t pos = 0;
        auto rd = [&](void* dst, size_t n) {
            if (pos + n > b.size()) throw std::runtime_error("truncated golden " + path);
            std::memcpy(dst, b.data() + pos, n);
            pos += n;
        };
        char magic[4];
        rd(magic, 4);
        if (std::memcmp(magic, "NCG1", 4) != 0) throw std::runtime_error(path + ": not an NCG1 file");
        uint32_t count;
        rd(&count, 4);
        for (uint32_t r = 0; r < count; ++r) {
            uint32_t ln, dt, nd;
            rd(&ln, 4);
            std::string name(ln, '\0');
            rd(name.data(), ln);
            rd(&dt, 4);
            rd(&nd, 4);
            Array a;
            a.is_int = dt == 1;
            a.dims.resize(nd);
            rd(a.dims.data(), 8 * nd);
            size_t n = 1;
            for (auto d : a.dims) n *= d;
            if (a.is_int) { a.i.resize(n); rd(a.i.data(), 4 * n); }
            else { a.f.resize(n); rd(a.f.data(), 4 * n); }
            recs_.emplace(std::move(name), std::move(a));
        }
    }
    bool has(const std::string& n) const { return recs_.count(n) != 0; }
    const Array& at(const std::string& n) const {
        auto it = recs_.find(n);
        if (it == recs_.end()) throw std::runtime_error(path_ + ": no record " + n);
        return it->second;
    }
    std::vector<std::string> names() const {
        std::vector<std::string> v;
        for (auto& kv : recs_) v.push_back(kv.first);
        return v;
    }
    std::vector<int32_t> tokens() const { return at("tokens").i; }

private:
    std::string path_;
    std::map<std::string, Array> recs_;
};

// ---- a tiny (or sliced) GGUF, either name map
class Model {
public:
    explicit Model(const std::string& path) : g_(path) {}
    const maya::GgufFile& gguf() const { return g_; }
    const maya::TensorInfo& info(const std::string& name) const {
        const maya::TensorInfo* t = g_.find(name);
        if (!t) throw std::runtime_error("no tensor " + name);
        return *t;
    }
    bool has(const std::string& name) const { return g_.find(name) != nullptr; }
    uint32_t type(const std::string& name) const { return info(name).type; }
    std::vector<uint64_t> shape(const std::string& name) const { return info(name).shape; }   // GGUF order
    const uint8_t* raw(const std::string& name) const { return g_.tensor_data(info(name)); }
    size_t raw_bytes(const std::string& name) const {
        const auto& t = info(name);
        return row_bytes(t.type, (size_t)t.elements());
    }
    // the whole tensor (or expert e of a 3-D one) as float, numpy order: rows of shape[0]
    std::vector<float> f32(const std::string& name, int64_t expert = -1) const {
        const auto& t = info(name);
        size_t n = (size_t)t.elements(), off = 0;
        if (expert >= 0) {
            n /= t.shape.back();
            off = row_bytes(t.type, n) * (size_t)expert;
        }
        std::vector<float> out(n);
        decode(t.type, g_.tensor_data(t) + off, n, out.data());
        return out;
    }
    uint64_t u(const std::string& key) const {
        const auto* v = g_.get(key);
        if (!v) throw std::runtime_error("no key " + key);
        return v->u;
    }
    double f(const std::string& key) const {
        const auto* v = g_.get(key);
        if (!v) throw std::runtime_error("no key " + key);
        return v->f;
    }
    std::vector<uint64_t> u_array(const std::string& key) const {
        maya::MetaValue v;
        if (!g_.get_full(key, v)) throw std::runtime_error("no key " + key);
        std::vector<uint64_t> out;
        for (auto& e : v.items) out.push_back(e.u);
        return out;
    }

private:
    maya::GgufFile g_;
};

// ---- comparison
struct Diff {
    double max_abs = 0, max_want = 0;
    size_t at = 0, n = 0;
    bool finite_mismatch = false;
    double rel() const { return finite_mismatch ? INFINITY : (max_want > 0 ? max_abs / max_want : max_abs); }
};
// rel = max |got - want| / max |want| over want's finite entries (the goldens' rule); non-finite must match
inline Diff diff(const float* got, const float* want, size_t n) {
    Diff d;
    d.n = n;
    for (size_t k = 0; k < n; ++k) {
        if (!std::isfinite(want[k])) {
            if (std::isfinite(got[k])) d.finite_mismatch = true;
            continue;
        }
        const double e = std::fabs((double)got[k] - want[k]);
        if (e > d.max_abs) { d.max_abs = e; d.at = k; }
        d.max_want = std::fmax(d.max_want, std::fabs((double)want[k]));
    }
    return d;
}
inline Diff diff(const std::vector<float>& got, const Array& want) {
    if (got.size() != want.size()) throw std::runtime_error("diff: size mismatch");
    return diff(got.data(), want.f.data(), got.size());
}

}  // namespace nemochonk::ref
