// tests/ref/gguf_ik2.hpp - FROZEN REFERENCE (PLAN-p8 item 5).  This was src/ik2/metal/gguf_ik2.hpp, the Metal
// engine's own GGUF reader.  In P8 item 5 the engine, the drafter and main moved onto the shared artifact reader
// (saguaro::artifact::GgufSource) through the engine's model container src/ik2/metal/model_file.hpp; this copy is
// kept UNMODIFIED, and is part of no production build - nothing under engines/ or src/ includes it any more.  Its
// consumers are all tests: tests/ik2_gguf_parity_test.cpp, which compiles it beside the new reader to prove, field
// for field, that the switch changed no tensor, offset, type or metadata value; tests/ik2_gguf_ik2_test.cpp, the
// parser's own behaviour; and tests/gguf_synth.hpp (the synthetic-model writer, for the ik2::gguf type constants
// and Value), which feeds the engine's CPU test and the Metal kernels test.  Do not edit: the proof is only
// meaningful against the parser as it was.
//
// src/ik2/metal/gguf_ik2.hpp - the small GGUF reader the Metal engine needs: every metadata kind INCLUDING arrays
// (engines/qfn/metal's gguf_lite reads strings and numbers only, and inkling2_loop's sliding_window_pattern is an
// array), the tensor table, and the file mmapped read-only so the quantized weights are wrapped as MTLBuffers
// without a copy (the port plan's "one MTLBuffer + byte offsets").  Plain C++, no Metal: the reader and its test
// build on Linux too (tests/ik2_gguf_ik2_test.cpp).
//
// GGUF v2 / v3 as llama.cpp writes them.  A tensor's bytes are computed from its ggml type's block geometry;
// types the engine does not decode are refused at open with the tensor's name.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ik2 {
namespace gguf {

constexpr uint32_t kMagic = 0x46554747u;   // "GGUF"

// ggml type ids (ggml.h) for the types this engine reads
constexpr int kF32 = 0, kF16 = 1, kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kBF16 = 30, kNVFP4 = 40;

// values per block / block bytes for the types the engine decodes; false = not readable here
inline bool block_geom(int type, int& nval, int& nbytes) {
    switch (type) {
        case kF32: nval = 1; nbytes = 4; return true;
        case kF16: nval = 1; nbytes = 2; return true;
        case kBF16: nval = 1; nbytes = 2; return true;
        case kQ8_0: nval = 32; nbytes = 34; return true;
        case kQ4_K: nval = 256; nbytes = 144; return true;
        case kQ5_K: nval = 256; nbytes = 176; return true;
        case kQ6_K: nval = 256; nbytes = 210; return true;
        case kNVFP4: nval = 64; nbytes = 36; return true;
        default: return false;
    }
}

struct Value {
    int type = -1;                       // ggml_type: 0 u8 .. 6 f32, 7 bool, 8 string, 9 array
    double num = 0.0;                    // scalars (bools as 0 / 1)
    std::string str;                     // strings
    std::vector<Value> items;            // arrays (of scalars or strings)
    bool is_array() const { return type == 9; }
    double as_num() const { return num; }
    uint64_t as_u64() const { return (uint64_t) num; }
};

struct Tensor {
    std::string name;
    std::vector<uint64_t> ne;            // ggml order: ne[0] is the contiguous dimension
    int type = -1;
    uint64_t off = 0;                    // from the start of the data section
    uint64_t bytes = 0;
    uint64_t elements() const {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        return n;
    }
};

class File {
public:
    File() = default;
    ~File() { close(); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    bool open(const std::string& path, std::string& err) {
        close();
#ifndef _WIN32
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + path; return false; }
        struct stat st {};
        if (fstat(fd, &st) != 0) { ::close(fd); err = "cannot stat " + path; return false; }
        file_bytes = (size_t) st.st_size;
        map = mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) { map = nullptr; err = "cannot mmap " + path; return false; }
#else
        err = "gguf_ik2: mmap is POSIX only";
        return false;
#endif
        const uint8_t* p = (const uint8_t*) map;
        const uint8_t* const end = p + file_bytes;
        uint32_t magic = 0, version = 0;
        if (!rd(p, end, magic) || magic != kMagic) { err = "not a GGUF file"; return false; }
        if (!rd(p, end, version) || (version != 2 && version != 3)) { err = "GGUF version not 2 or 3"; return false; }
        uint64_t n_tensors = 0, n_kv = 0;
        if (!rd(p, end, n_tensors) || !rd(p, end, n_kv)) { err = "truncated GGUF header"; return false; }
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            if (!rd_str(p, end, key)) { err = "truncated GGUF metadata"; return false; }
            uint32_t t = 0;
            if (!rd(p, end, t)) { err = "truncated GGUF metadata"; return false; }
            Value v;
            if (!rd_val(p, end, (int) t, v)) { err = "truncated GGUF metadata value"; return false; }
            meta[key] = std::move(v);
        }
        for (uint64_t i = 0; i < n_tensors; ++i) {
            Tensor ti;
            if (!rd_str(p, end, ti.name)) { err = "truncated tensor info"; return false; }
            uint32_t n_dims = 0;
            if (!rd(p, end, n_dims) || n_dims == 0 || n_dims > 4) { err = "tensor n_dims"; return false; }
            ti.ne.resize(n_dims);
            for (uint32_t d = 0; d < n_dims; ++d)
                if (!rd(p, end, ti.ne[d])) { err = "truncated tensor shape"; return false; }
            uint32_t ty = 0;
            if (!rd(p, end, ty)) { err = "truncated tensor type"; return false; }
            ti.type = (int) ty;
            int nval = 0, nbytes = 0;
            if (!block_geom(ti.type, nval, nbytes)) {
                err = "tensor " + ti.name + ": type " + std::to_string(ti.type) + " is not decoded by this engine";
                return false;
            }
            const uint64_t els = ti.elements();
            if (els % (uint64_t) nval) {
                err = "tensor " + ti.name + ": " + std::to_string(els) + " values are not whole blocks of " +
                      std::to_string(nval);
                return false;
            }
            ti.bytes = els / (uint64_t) nval * (uint64_t) nbytes;
            if (!rd(p, end, ti.off)) { err = "truncated tensor offset"; return false; }
            tensors[ti.name] = std::move(ti);
        }
        // the data section starts at the header's end rounded up to general.alignment (llama.cpp's writer; default 32);
        // tensor offsets are relative to that point
        uint64_t align = 32;
        if (const Value* al = get("general.alignment")) align = al->as_u64();
        if (align == 0 || align > (1u << 20)) { err = "general.alignment is not sane"; return false; }
        const uint64_t base = ((uint64_t) (p - (const uint8_t*) map) + align - 1) / align * align;
        uint64_t last = 0;
        for (const auto& kv : tensors) last = std::max(last, kv.second.off + kv.second.bytes);
        if (base + last > file_bytes) { err = "tensor data runs past the file"; return false; }
        data = (const uint8_t*) map + base;
        data_off = base;
        return true;
    }

    const Value* get(const std::string& key) const {
        auto it = meta.find(key);
        return it == meta.end() ? nullptr : &it->second;
    }
    const Tensor* info(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    // a tensor's bytes in the mapping (null if absent)
    const uint8_t* data_of(const Tensor& ti) const { return data + ti.off; }
    const void* mapped() const { return map; }
    size_t mapped_bytes() const { return file_bytes; }
    size_t mapped_offset(const Tensor& ti) const { return data_off + ti.off; }

    std::string path;
    std::map<std::string, Value> meta;
    std::map<std::string, Tensor> tensors;
    void close() {
#ifndef _WIN32
        if (map) munmap(map, file_bytes);
#endif
        map = nullptr;
        data = nullptr;
        map = nullptr;
        file_bytes = data_off = 0;
        meta.clear();
        tensors.clear();
    }

private:
    template <class T> static bool rd(const uint8_t*& p, const uint8_t* end, T& v) {
        if (p + sizeof(T) > end) return false;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return true;
    }
    static bool rd_str(const uint8_t*& p, const uint8_t* end, std::string& s) {
        uint64_t n = 0;
        if (!rd(p, end, n) || n > (uint64_t) (end - p)) return false;
        s.assign((const char*) p, (size_t) n);
        p += n;
        return true;
    }
    static bool rd_val(const uint8_t*& p, const uint8_t* end, int t, Value& v) {
        v.type = t;
        uint32_t u32 = 0;
        int32_t i32 = 0;
        float f32 = 0.0f;
        uint8_t u8 = 0;
        int8_t i8 = 0;
        uint16_t u16 = 0;
        int16_t i16 = 0;
        switch (t) {
            case 0: if (!rd(p, end, u8)) return false; v.num = u8; return true;
            case 1: if (!rd(p, end, i8)) return false; v.num = i8; return true;
            case 2: if (!rd(p, end, u16)) return false; v.num = u16; return true;
            case 3: if (!rd(p, end, i16)) return false; v.num = i16; return true;
            case 4: if (!rd(p, end, u32)) return false; v.num = u32; return true;
            case 5: if (!rd(p, end, i32)) return false; v.num = i32; return true;
            case 6: if (!rd(p, end, f32)) return false; v.num = f32; return true;
            case 7: if (!rd(p, end, u8)) return false; v.num = u8 ? 1 : 0; return true;
            case 8: return rd_str(p, end, v.str);
            case 9: {
                uint32_t et = 0;
                uint64_t n = 0;
                if (!rd(p, end, et) || !rd(p, end, n) || n > 1u << 20) return false;
                v.items.resize((size_t) n);
                for (uint64_t i = 0; i < n; ++i)
                    if (!rd_val(p, end, (int) et, v.items[(size_t) i])) return false;
                return true;
            }
            default: return false;
        }
    }
    void* map = nullptr;
    const uint8_t* data = nullptr;
    size_t file_bytes = 0, data_off = 0;
};

}  // namespace gguf
}  // namespace ik2
