// tests/gguf_synth.hpp - a tiny GGUF writer for the engine's tests: metadata (numbers, strings, arrays) and
// quantized / plain tensors with data, laid out exactly like llama.cpp writes them (32-byte aligned data section).
#pragma once

#include "ref/gguf_ik2.hpp"
#include "../src/ik2/metal/ik2_metal_ref.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace gguf_synth {

using ik2::gguf::Value;

struct KV {
    std::string key;
    int type = 9;                       // array unless set
    double num = 0;
    std::string str;
    std::vector<Value> items;
};

struct Tensor {
    std::string name;
    std::vector<uint64_t> ne;
    int type = 0;
    std::vector<uint8_t> data;
    uint64_t off = 0;
};

class Writer {
public:
    void kv_num(const std::string& k, double v) {
        KV e;
        e.key = k;
        e.type = 6;                     // (F32: the config's eps / alpha / caps are fractional)
        e.num = v;
        kvs.push_back(std::move(e));
    }
    void kv_u32(const std::string& k, uint32_t v) {
        KV e;
        e.key = k;
        e.type = 4;
        e.num = v;
        kvs.push_back(std::move(e));
    }
    void kv_str(const std::string& k, const std::string& v) {
        KV e;
        e.key = k;
        e.type = 8;
        e.str = v;
        kvs.push_back(std::move(e));
    }
    void kv_i32_arr(const std::string& k, const std::vector<int>& v) {
        KV e;
        e.key = k;
        e.type = 9;
        e.items.reserve(v.size());
        for (int x : v) {
            Value a;
            a.type = 5;
            a.num = x;
            e.items.push_back(std::move(a));
        }
        kvs.push_back(std::move(e));
    }
    void tensor(const std::string& name, std::vector<uint64_t> ne, int type, std::vector<uint8_t> data) {
        Tensor t;
        t.name = name;
        t.ne = std::move(ne);
        t.type = type;
        t.data = std::move(data);
        tensors.push_back(std::move(t));
    }
    std::vector<uint8_t> f32s(const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    }

    bool build(std::vector<uint8_t>& out, std::string& err) {
        auto put = [&](const void* p, size_t n) {
            const uint8_t* q = (const uint8_t*) p;
            out.insert(out.end(), q, q + n);
        };
        auto put_str = [&](const std::string& s) {
            uint64_t n = s.size();
            put(&n, 8);
            put(s.data(), n);
        };
        uint32_t magic = 0x46554747u, ver = 3;
        put(&magic, 4);
        put(&ver, 4);
        uint64_t nt = tensors.size(), nk = kvs.size();
        put(&nt, 8);
        put(&nk, 8);
        for (const KV& e : kvs) {
            put_str(e.key);
            uint32_t t = (uint32_t) e.type;
            put(&t, 4);
            if (e.type == 9) {
                uint32_t et = 5;
                uint64_t n = e.items.size();
                put(&et, 4);
                put(&n, 8);
                for (const Value& a : e.items) {
                    int32_t v = (int32_t) a.num;
                    put(&v, 4);
                }
            } else if (e.type == 8) {
                put_str(e.str);
            } else if (e.type == 5) {
                int32_t v = (int32_t) e.num;
                put(&v, 4);
            } else if (e.type == 4) {
                uint32_t v = (uint32_t) e.num;
                put(&v, 4);
            } else if (e.type == 6) {
                float v = (float) e.num;
                put(&v, 4);
            }
        }
        uint64_t off = 0;
        for (const Tensor& t : tensors) {
            put_str(t.name);
            uint32_t nd = (uint32_t) t.ne.size();
            put(&nd, 4);
            for (uint64_t d : t.ne) put(&d, 8);
            uint32_t ty = (uint32_t) t.type;
            put(&ty, 4);
            put(&off, 8);
            int nval = 0, nbytes = 0;
            if (!ik2::gguf::block_geom(t.type, nval, nbytes)) { err = "synth: unknown type " + t.name; return false; }
            uint64_t els = 1;
            for (uint64_t d : t.ne) els *= d;
            if (els % (uint64_t) nval) { err = "synth: not whole blocks: " + t.name; return false; }
            off += els / (uint64_t) nval * (uint64_t) nbytes;
        }
        while (out.size() % 32) out.push_back(0);
        for (const Tensor& t : tensors) put(t.data.data(), t.data.size());
        return true;
    }
    bool write(const std::string& path, std::string& err) {
        std::vector<uint8_t> out;
        if (!build(out, err)) return false;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) { err = "cannot write " + path; return false; }
        fwrite(out.data(), 1, out.size(), f);
        fclose(f);
        return true;
    }

private:
    std::vector<KV> kvs;
    std::vector<Tensor> tensors;
};

// deterministic pseudo-random F32 / block bytes
struct Rng {
    uint64_t s = 88172645463325252ull;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 16);
    }
    float f() { return ((float) (next() & 0xFFFFFF) / 8388608.0f) - 1.0f; }
};

// a run of `n` values of a ggml type, filled from the rng (the pattern never hits a 0x7F UE4M3 scale)
inline std::vector<uint8_t> blocks(int type, size_t n, Rng& r) {
    int nval = 0, nbytes = 0;
    ik2::gguf::block_geom(type, nval, nbytes);
    std::vector<uint8_t> b(n / nval * nbytes);
    for (size_t blk = 0; blk * (size_t) nval < n; ++blk) {
        uint8_t* p = b.data() + blk * (size_t) nbytes;
        if (type == ik2::gguf::kNVFP4) {
            for (int s = 0; s < 4; ++s) p[s] = (uint8_t) (0x30 + (r.next() % 0x10));   // (scales ~0.5..2, never 0x7F)
            for (int i = 0; i < 32; ++i) p[4 + i] = (uint8_t) r.next();
        } else if (type == ik2::gguf::kQ8_0) {
            const uint16_t d = 0x2C00 | (uint16_t) (r.next() % 0x100);                 // (F16 scale, moderate)
            std::memcpy(p, &d, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (r.next() % 64);
        } else if (type == ik2::gguf::kF32) {
            const float v = r.f();
            std::memcpy(p, &v, 4);
        } else if (type == ik2::gguf::kF16) {
            const uint16_t h = ik2::mref::f2h(r.f());
            std::memcpy(p, &h, 2);
        }
    }
    return b;
}

}  // namespace gguf_synth
