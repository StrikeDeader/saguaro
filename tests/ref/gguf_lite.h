// tests/ref/gguf_lite.h - FROZEN REFERENCE (PLAN-p8 item 5).  This was engines/qfn/metal/src/gguf_lite.h, the
// Metal tree's own minimal GGUF v3 reader.  In P8 item 5 the engine moved onto the shared artifact reader
// (saguaro::artifact::GgufSource); this copy is kept UNMODIFIED, and is part of no production build - nothing
// under engines/ or src/ includes it any more.  Its only consumer is tests/metal_gguf_lite_parity_test.cpp,
// which compiles it beside the new reader to prove, field for field, that the switch changed no tensor,
// offset, type or metadata value.  Do not edit: the proof is only meaningful against the parser as it was.
//
// metal/src/gguf_lite.h - a minimal GGUF v3 reader for the Metal test programs: tensor names, shapes, types and
// file offsets, the file mmapped read-only (no copy; wrapped as one MTLBuffer by the caller).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gguf {

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;   // ggml order: shape[0] is the contiguous (row) dimension
    int type = -1;
    uint64_t offset = 0;           // from the start of the FILE (data start + tensor offset)
    uint64_t bytes = 0;
};

struct File {
    std::string path;
    void* map = nullptr;           // page-aligned mapping of the whole file
    size_t map_bytes = 0;          // rounded up to the page size
    size_t file_bytes = 0;
    std::map<std::string, Tensor> tensors;
    std::map<std::string, std::string> meta_str;
    std::map<std::string, double> meta_num;
    bool open(const std::string& path, std::string& err);
    const Tensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    ~File();
};

}  // namespace gguf
