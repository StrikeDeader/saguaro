// Muse Glimmer reference fixtures for the GL0 kernel tests: the tiny GGUFs and the GLD1 goldens that
// tools/glimmer/goldens.py check writes into the build's fixture dir (ctest fixture `glimmer_fixtures`).
// llama.* records are llama.cpp 3cf03257 on the CPU; ref.* are tools/glimmer/ref.py's intermediates,
// held to llama.cpp at every seam (manifest.json "rel", bar 1e-5). Record names and shapes:
// tools/glimmer/goldens.py. The tiny fixtures are F32; a real Q4_K slice is llama-only until a Q4_K
// dequantizer lands (GL0.1's REPORT says so), so decode() reads F32 and refuses the rest.
#pragma once

#include "saguaro/artifact/gguf_reader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef GLIMMER_FIXTURE_DIR
#define GLIMMER_FIXTURE_DIR ""
#endif

namespace glimmer::ref {

inline std::string fixture_dir() { return GLIMMER_FIXTURE_DIR; }   // set by the glimmer_ref target
inline std::string fixture(const std::string& file) { return fixture_dir() + "/" + file; }

// raw rows -> float, n elements. The tiny GGUFs are all F32.
inline void decode(uint32_t type, const uint8_t* raw, size_t n, float* out) {
    if (type == 0) {
        std::memcpy(out, raw, n * 4);
        return;
    }
    throw std::runtime_error("glimmer::ref::decode: unsupported ggml type " + std::to_string(type));
}
inline size_t row_bytes(uint32_t type, size_t n) {
    if (type == 0) return n * 4;
    throw std::runtime_error("glimmer::ref::row_bytes: unsupported ggml type " + std::to_string(type));
}

// ---- GLD1 goldens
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
        if (std::memcmp(magic, "GLD1", 4) != 0) throw std::runtime_error(path + ": not a GLD1 file");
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

// ---- a tiny (or sliced) GGUF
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
    // the whole tensor as float, numpy order (the reversal of the GGUF shape)
    std::vector<float> f32(const std::string& name) const {
        const auto& t = info(name);
        std::vector<float> out((size_t)t.elements());
        decode(t.type, g_.tensor_data(t), out.size(), out.data());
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

}  // namespace glimmer::ref