// tests/chain_load_test.cpp - PLAN-mac-chain-tools step 3: the engine's model-loading rules shared with
// the timing tools (engines/qfn/metal/src/engine/chain_load.hpp) pinned on Linux - no GPU, no Metal, no
// model files.  The three things the plan names:
//
//   * tensor lookup by name: ModelFile (the engine's container, model_file.hpp) over a synthetic single
//     GGUF and over a synthetic SPLIT one (the UD-Q4_K_XL shape: shard 1 metadata-only, tensors in shard
//     2) - find() by name, file-relative offsets, the reader's disclosed bytes = 0 for a tensor whose row
//     is not whole blocks, and read() refusing such a tensor with a message instead of guessing a bound;
//   * buffer splitting: chain_span (window.cpp's init span loop, verbatim - the n-gram table out, a
//     layer's routed experts in as one range), chain_moe_rebase (window.cpp's moe_rebase) and
//     chain_chunk_of (mtl_rt.mm's BO) - with the fit property the chunked wrap promises: every range of
//     up to span bytes that starts in a chunk fits that chunk;
//   * the empty tensor: the HC read's Q8_0 rule (window.cpp's load-time loop and gr_read) - which matrices
//     get a load-time copy, the copy's bytes, the buffer's page guard (the zero-byte buffer token_chain
//     died on: a file whose HC matrices are Q8_0 in the file has NO copies and the old formula allocated
//     zero bytes), and where each matrix is read from (the copy, the file's own tensor, or Unusable).
//
// Failing before, passing after: against the pre-fix tree this test does not build at all (chain_load.hpp
// did not exist - the tools carried their own copies inline); against the pre-fix RULES its assertions
// fail - the job's run replays them (scratch/old_rules_check.cpp: the BF16-only copy filter, the
// page-less alloc, the stale dq unit) and prints the failures.  The check() style is the suite's.
#include "engine/chain_load.hpp"
#include "engine/model_file.hpp"
#include "ref_quant.h"

#include "saguaro/artifact/gguf_source.hpp"

#include <unistd.h>   // getpagesize: the page-rounded map_bytes check

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using saguaro::artifact::GgufSource;
using strata::metal_engine::ChainHcSrc;
using strata::metal_engine::ModelFile;
using strata::metal_engine::ModelTensor;

namespace {

int g_checks = 0;
int g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "  FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

struct TempDir {
    fs::path path;
    TempDir() {
        // The house temp root is $TMPDIR (the suite runs with TMPDIR=scratch, so the fixture stays inside
        // the worktree); resolved against the cwd when relative, never the system /tmp.
        fs::path root;
        for (const char* var : {"TMPDIR", "TEMP", "TMP"}) {
            const char* v = std::getenv(var);
            if (v != nullptr && *v != '\0') {
                root = fs::path(v);
                break;
            }
        }
        if (root.empty()) root = fs::current_path();
        if (root.is_relative()) root = fs::current_path() / root;
        std::error_code ignored;
        fs::create_directories(root, ignored);
        path = root / ("chain-load-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// ---- the synthetic GGUF v3 writer (the metal_gguf_lite_parity_test.cpp pattern, self-contained).
// Tensor payloads are sized with the REAL ref:: block geometry, so the data section is exactly what the
// readers expect for the fixture's types.

struct FKV {
    std::string key;
    uint32_t type = 8;          // GGUF value type number
    std::string s;              // string payload
    uint64_t u = 0;             // integer payload (u16 / u32 / i32 by type)
};

struct FTensor {
    std::string name;
    std::vector<uint64_t> shape;   // ggml order: shape[0] is the contiguous dimension
    int type = 0;
    uint8_t seed = 1;
};

inline uint64_t fpayload_bytes(const FTensor& t) {
    uint64_t n = 1;
    for (uint64_t d : t.shape) n *= d;
    return ref::row_bytes(t.type, (int) n);   // n / block_elems * block_bytes
}

inline uint8_t pattern(uint8_t seed, uint64_t i) {
    return (uint8_t) ((seed * 131u + i * 7u + i / 4093u) & 0xffu);
}

inline void append_value(std::vector<uint8_t>& b, const FKV& k) {
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    b.insert(b.end(), (const uint8_t*) &k.type, (const uint8_t*) &k.type + 4);
    switch (k.type) {
        case 8: { uint64_t n = k.s.size(); put(&n, 8); put(k.s.data(), k.s.size()); break; }
        case 2: { uint16_t v = (uint16_t) k.u; put(&v, 2); break; }
        case 4: { uint32_t v = (uint32_t) k.u; put(&v, 4); break; }
        case 5: { uint32_t v = (uint32_t) k.u; put(&v, 4); break; }
        case 6: { float v = (float) k.u; put(&v, 4); break; }
        default: throw std::runtime_error("chain_load fixture: unsupported metadata type");
    }
}

struct Written {
    uint64_t data_start = 0;
    uint64_t size = 0;
    std::vector<uint64_t> offsets;   // per tensor, from data_start
};

inline Written write_gguf(const fs::path& path, const std::vector<FKV>& kv, const std::vector<FTensor>& ts) {
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
    put32(0x46554747u);   // magic
    put32(3);             // version
    put64(ts.size());
    put64(kv.size());
    for (const FKV& k : kv) {
        puts(k.key);
        append_value(b, k);
    }
    Written w;
    std::vector<uint64_t> bytes;
    uint64_t at = 0;
    for (const FTensor& t : ts) {
        puts(t.name);
        put32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(d);
        put32((uint32_t) t.type);
        put64(at);
        w.offsets.push_back(at);
        bytes.push_back(fpayload_bytes(t));
        at = (at + bytes.back() + 31) / 32 * 32;
    }
    w.data_start = (b.size() + 31) / 32 * 32;
    b.resize((size_t) w.data_start, 0);
    for (size_t i = 0; i < ts.size(); ++i) {
        b.resize((size_t) (w.data_start + w.offsets[i]), 0);
        for (uint64_t j = 0; j < bytes[i]; ++j) b.push_back(pattern(ts[i].seed, j));
    }
    w.size = b.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char*) b.data(), (std::streamsize) b.size());
    if (!f) throw std::runtime_error("chain_load fixture: cannot write " + path.string());
    return w;
}

inline FKV str(const std::string& k, const std::string& v) { FKV r; r.key = k; r.type = 8; r.s = v; return r; }
inline FKV u16(const std::string& k, uint64_t v) { FKV r; r.key = k; r.type = 2; r.u = v; return r; }
inline FKV i32(const std::string& k, uint64_t v) { FKV r; r.key = k; r.type = 5; r.u = v; return r; }

// the split keys llama.cpp's gguf-split writes (the fixture's own comment)
inline std::vector<FKV> split_keys(uint64_t no, uint64_t count, uint64_t tensors) {
    return {u16("split.no", no), u16("split.count", count), i32("split.tensors.count", tensors)};
}

// ---- the fixtures ------------------------------------------------------------------------------------

// A Qwen4-shaped single file: the HC matrices Q8_0 / F32 in the file (no BF16 hc tensor anywhere - the
// shape that gave token_chain its zero-byte buffer), one layer's routed experts contiguous (gate, up,
// down - the repack's layout), the n-gram table the largest tensor, and one tensor whose row is not whole
// blocks (a 640-row Q5_K down: 640 % 256 != 0, the reader lists it with bytes = 0).
std::vector<FTensor> qwen4_like_tensors() {
    return {
        {"token_embd.weight", {2048, 64}, ref::Q8_0, 1},
        {"output.weight", {2048, 64}, ref::Q8_0, 2},
        {"blk.0.hc_attn_norm.weight", {2048}, ref::F32, 3},
        {"blk.0.hc_attn_down.weight", {2048, 64}, ref::Q8_0, 4},
        {"blk.0.hc_attn_inject.weight", {2048}, ref::F32, 5},
        {"blk.0.hc_attn_up.weight", {64, 2048}, ref::Q8_0, 6},
        {"blk.0.ffn_gate_exps.weight", {2048, 64, 2}, ref::Q4_K, 7},
        {"blk.0.ffn_up_exps.weight", {2048, 64, 2}, ref::Q4_K, 8},
        {"blk.0.ffn_down_exps.weight", {2048, 64, 2}, ref::Q4_K, 9},
        {"blk.1.ffn_down_exps.weight", {640, 2048, 2}, ref::Q5_K, 11},   // 640 % 256 != 0: bytes = 0
        {"per_layer_token_embd.weight", {2048, 512}, ref::BF16, 10},     // the n-gram table: out of the span
    };
}

}  // namespace

int main() {
    const TempDir d;

    // ---- 1. tensor lookup by name: ModelFile over a synthetic single GGUF ----------------------------
    {
        const fs::path p = d.path / "qwen4-like.gguf";
        const std::vector<FTensor> ts = qwen4_like_tensors();
        const Written w = write_gguf(p, {str("general.architecture", "qwen4")}, ts);
        ModelFile f;
        std::string err;
        check(f.open(p.string(), err), "ModelFile::open on the synthetic file");
        if (f.map == nullptr) check(false, "ModelFile::open mapped nothing");
        const size_t page = (size_t) getpagesize();
        check(f.map_bytes == (f.file_bytes + page - 1) / page * page, "map_bytes is page-rounded");
        check(f.file_bytes == w.size, "file_bytes is the file's exact size");
        for (size_t i = 0; i < ts.size(); ++i) {
            const ModelTensor* g = f.find(ts[i].name);
            check(g != nullptr, "find() by name: " + ts[i].name);
            if (g == nullptr) continue;
            check(g->type == ts[i].type, "type of " + ts[i].name);
            check(g->shape == ts[i].shape, "shape of " + ts[i].name);
            check(g->offset == w.data_start + w.offsets[i], "file-relative offset of " + ts[i].name);
        }
        check(f.find("no.such.tensor") == nullptr, "find() on an unknown name is null (the tools' missing-tensor message)");
        // the disclosed delta: a tensor whose row is not whole blocks lists with bytes = 0
        const ModelTensor* odd = f.find("blk.1.ffn_down_exps.weight");
        check(odd && odd->bytes == 0, "a 640-row Q5_K tensor (row not whole 256 blocks) lists with bytes = 0");
        check(f.find("blk.0.ffn_gate_exps.weight")->bytes > 0, "a 2048-row Q4_K tensor lists with its bytes");
        // and the reader refuses to guess a bound for it
        {
            std::string serr;
            auto src = GgufSource::create(p, serr);
            check(src != nullptr, "GgufSource::create on the synthetic file");
            if (src) {
                std::vector<uint8_t> buf(16);
                const bool ok = src->read("blk.1.ffn_down_exps.weight", 0, buf.data(), 16);
                check(!ok, "read() of the bytes = 0 tensor fails");
                const std::string rerr = src->error();
                check(rerr.find("no known byte count") != std::string::npos,
                      "read() says why (a message, not a crash): " + rerr);
                check(src->read("blk.0.ffn_gate_exps.weight", 0, buf.data(), 16),
                      "read() of a whole-block tensor works");
            }
        }
    }

    // ---- 2. tensor lookup by name: the SPLIT model (shard 1 metadata-only, tensors in shard 2) -------
    {
        const std::vector<FTensor> ts = qwen4_like_tensors();
        const fs::path p1 = d.path / "split-00001-of-00002.gguf";
        const fs::path p2 = d.path / "split-00002-of-00002.gguf";
        // shard 1: the metadata and the split keys, no tensor at all (Unsloth's UD-Q4_K_XL's extreme case)
        std::vector<FKV> kv1 = {str("general.architecture", "qwen4")};
        for (const FKV& k : split_keys(0, 2, ts.size())) kv1.push_back(k);
        write_gguf(p1, kv1, {});
        std::vector<FKV> kv2;
        for (const FKV& k : split_keys(1, 2, ts.size())) kv2.push_back(k);
        const Written w2 = write_gguf(p2, kv2, ts);
        // ANY shard opens the model with all of its siblings
        {
            std::string serr;
            auto src = GgufSource::create(p1, serr);   // shard 1
            check(src != nullptr, "GgufSource::create from the metadata-only shard resolves the model");
            if (src) {
                check(src->shard_count() == 2, "the model has 2 shards");
                check(src->tensors().size() == ts.size(), "tensors() lists every shard's tensors");
                size_t in2 = 0;
                for (const auto& r : src->tensors())
                    if (r.file == p2.string()) ++in2;
                check(in2 == ts.size(), "every tensor's file is shard 2");
            }
        }
        {
            ModelFile f;
            std::string err;
            check(f.open(p2.string(), err), "ModelFile::open on shard 2");
            check(f.tensors.size() == ts.size(), "shard 2's view holds its tensors");
            check(f.find("blk.0.hc_attn_down.weight") != nullptr, "find() by name works on the opened shard");
            const ModelTensor* g = f.find("token_embd.weight");
            check(g && g->offset == w2.data_start, "the offset is file-relative to the OPENED shard");
        }
        {
            ModelFile f;
            std::string err;
            check(f.open(p1.string(), err), "ModelFile::open on shard 1 (metadata-only) succeeds");
            check(f.tensors.empty(),
                  "shard 1's view is empty - the one-buffer wrap can only address the opened shard (the repack is the answer)");
            check(f.find("token_embd.weight") == nullptr, "find() on the metadata-only shard is null");
        }
    }

    // ---- 3. buffer splitting: chain_span / chain_moe_rebase / chain_chunk_of --------------------------
    {
        const fs::path p = d.path / "span.gguf";
        write_gguf(p, {str("general.architecture", "qwen4")}, qwen4_like_tensors());
        ModelFile f;
        std::string err;
        check(f.open(p.string(), err), "ModelFile::open for the span checks");
        const size_t span = strata::metal_engine::chain_span(f, 1);
        // the n-gram table is the largest tensor and is OUT of the span
        const ModelTensor* ngram = f.find("per_layer_token_embd.weight");
        check(ngram && ngram->bytes > span, "the n-gram table is out of the span (the host reads it from the SSD)");
        // a layer's routed experts bound as one range: gate, up, down contiguous in the file
        const ModelTensor *g = f.find("blk.0.ffn_gate_exps.weight"), *u = f.find("blk.0.ffn_up_exps.weight"),
                        *dn = f.find("blk.0.ffn_down_exps.weight");
        const uint64_t lo = std::min({g->offset, u->offset, dn->offset});
        const uint64_t hi = std::max({g->offset + g->bytes, u->offset + u->bytes, dn->offset + dn->bytes});
        check(span >= (size_t) (hi - lo), "the span covers a layer's routed experts as one range");
        check(span >= g->bytes && span >= u->bytes, "the span covers the largest single tensor");
        // moe_rebase: chunked - the base is the first tensor's offset, the others relative to it
        uint64_t gg = g->offset, uu = u->offset, dd = dn->offset;
        const size_t base = strata::metal_engine::chain_moe_rebase(gg, uu, dd, true);
        check(base == (size_t) lo, "moe_rebase: the base is the first expert tensor's offset");
        check(gg == g->offset - lo && uu == u->offset - lo && dd == dn->offset - lo,
              "moe_rebase: the offsets become relative to the base");
        // not chunked (one buffer): no rebase, the offsets stay file-relative
        gg = g->offset, uu = u->offset, dd = dn->offset;
        check(strata::metal_engine::chain_moe_rebase(gg, uu, dd, false) == 0, "moe_rebase: 0 when the wrap is one buffer");
        check(gg == g->offset && uu == u->offset && dd == dn->offset, "moe_rebase: the offsets unchanged when not chunked");
        // the chunk index (mtl_rt.mm's BO) and the fit property the chunked wrap promises
        {
            const size_t stride = 1000, nchunks = 7;
            check(strata::metal_engine::chain_chunk_of(0, stride, nchunks) == 0, "chunk_of(0)");
            check(strata::metal_engine::chain_chunk_of(stride, stride, nchunks) == 1, "chunk_of(stride)");
            check(strata::metal_engine::chain_chunk_of(3 * stride + 5, stride, nchunks) == 3, "chunk_of(3*stride+5)");
            check(strata::metal_engine::chain_chunk_of((size_t) 100 * stride, stride, nchunks) == nchunks - 1,
                  "chunk_of past the last chunk clamps to it");
            // every range of up to span bytes that starts in a chunk fits that chunk: with the real
            // stride (= maxBufferLength - span) and the fixture's span, sweep offsets and lengths over
            // a file the chunks cover (the clamp only bites past the file's end)
            const size_t sp = span ? span : 1;
            const size_t maxlen = 2 * sp, st = maxlen - sp;
            const size_t cover = 40 * sp;
            const size_t nc = cover / st + 2;
            bool fits = true;
            for (size_t off = 0; off < cover && fits; off += sp / 7 + 1)
                for (size_t len : {sp / 8, sp / 2, sp}) {
                    const size_t k = strata::metal_engine::chain_chunk_of(off, st, nc);
                    if (off - k * st + len > maxlen) { fits = false; break; }
                }
            check(fits, "the fit property: a range of up to span bytes fits the chunk its start selects");
        }
        // the whole wrap simulated on the fixture's numbers: every tensor the GPU binds (the n-gram table
        // is not bound - the host reads it from the SSD) fits the chunk the wrap would bind it in
        {
            const size_t sp = span ? span : 1;
            const size_t maxlen = 3 * sp, st = maxlen - sp;
            const size_t nchunks = (f.file_bytes + st - 1) / st + 1;
            bool all = true;
            for (const auto& kv : f.tensors) {
                const ModelTensor& t = kv.second;
                if (t.name == strata::metal_engine::chain_ngram_tensor) continue;   // never bound
                const size_t k = strata::metal_engine::chain_chunk_of(t.offset, st, nchunks);
                if (t.offset - k * st + t.bytes > maxlen) { all = false; break; }
            }
            check(all, "every bound tensor fits the chunk the wrap would bind it in");
        }
    }

    // ---- 4. the empty tensor: the HC read's Q8_0 rule -------------------------------------------------
    {
        // which matrices get a load-time copy (window.cpp's load-time loop)
        check(strata::metal_engine::chain_hc_copy(ref::BF16, "blk.0.hc_attn_down.weight"),
              "a BF16 hc matrix is copied");
        check(!strata::metal_engine::chain_hc_copy(ref::BF16, "blk.0.hc_attn_norm.weight"),
              "an hc _norm is not copied");
        check(strata::metal_engine::chain_hc_copy(ref::Q6_K, "blk.0.hc_ffn_up.weight"),
              "a Q6_K hc matrix is copied (Gyro, through BF16 first)");
        check(strata::metal_engine::chain_hc_copy(ref::IQ4_NL, "blk.0.hc_ffn_inject.weight"),
              "an IQ4_NL hc matrix is copied (Gyro, through BF16 first)");
        check(!strata::metal_engine::chain_hc_copy(ref::Q8_0, "blk.0.hc_attn_down.weight"),
              "a Q8_0 hc matrix is NOT copied - the file's own tensor is read (Qwen4-35B-A3B's are)");
        check(!strata::metal_engine::chain_hc_copy(ref::BF16, "blk.0.attn_q.weight"),
              "a non-hc BF16 matrix is not copied");
        check(!strata::metal_engine::chain_hc_copy(ref::IQ4_XS, "blk.0.hc_attn_down.weight"),
              "an IQ4_XS hc matrix is not copied (the kernels cannot read it; the read says so)");
        // the copy's bytes and the buffer's page guard
        check(strata::metal_engine::chain_q8_copy_bytes(32) == 34, "one 32-value block copies to 34 bytes");
        check(strata::metal_engine::chain_q8_copy_bytes(64) == 68, "two blocks, 68 bytes");
        check(strata::metal_engine::chain_q8_copy_bytes(31) == 0, "a partial block rounds down (the HC matrices are whole)");
        check(strata::metal_engine::chain_q8_buf_bytes(0) == 4096,
              "the zero-copy file's buffer gets its page - NEVER zero bytes (the zero-byte buffer's fix)");
        check(strata::metal_engine::chain_q8_buf_bytes(4096) == 8192, "a full page plus the guard page");
        check(strata::metal_engine::chain_q8_buf_bytes(4097) == 12288, "one byte past a page: two pages plus the guard");
        for (size_t tot : {size_t(1), size_t(1000), size_t(100000), size_t(16711680)})
            check(strata::metal_engine::chain_q8_buf_bytes(tot) >= tot &&
                      strata::metal_engine::chain_q8_buf_bytes(tot) % 4096 == 0,
                  "the buffer is at least the copies and page-rounded");
        // where each matrix is read from
        check(strata::metal_engine::chain_hc_src(true, ref::IQ4_XS) == ChainHcSrc::Copy, "a copy wins over any type");
        check(strata::metal_engine::chain_hc_src(false, ref::Q8_0) == ChainHcSrc::File, "the file's own Q8_0");
        check(strata::metal_engine::chain_hc_src(false, ref::BF16) == ChainHcSrc::File, "the file's own BF16");
        check(strata::metal_engine::chain_hc_src(false, ref::F32) == ChainHcSrc::File,
              "the file's own F32 (Unsloth's inject rows; the q8f down kernel reads them)");
        check(strata::metal_engine::chain_hc_src(false, ref::IQ4_XS) == ChainHcSrc::Unusable,
              "IQ4_XS without a copy is Unusable - said, not bound");
        check(strata::metal_engine::chain_hc_src(false, ref::Q4_K) == ChainHcSrc::Unusable, "Q4_K without a copy is Unusable");
        check(strata::metal_engine::chain_hc_src(false, ref::Q6_K) == ChainHcSrc::Unusable,
              "Q6_K without a copy is Unusable (the copy is made when the read is on)");
        // the Qwen4-shaped file end to end: no BF16 hc tensor anywhere, so no copies - and the read is
        // still valid (every matrix from the file's own Q8_0 / F32 tensors), the buffer never zero bytes
        {
            const fs::path p = d.path / "q8hc.gguf";
            write_gguf(p, {str("general.architecture", "qwen4")}, qwen4_like_tensors());
            ModelFile f;
            std::string err;
            check(f.open(p.string(), err), "ModelFile::open for the Q8_0-HC file");
            size_t copies = 0, tot = 0;
            bool all_ok = true;
            for (const auto& kv : f.tensors) {
                const ModelTensor& t = kv.second;
                if (t.name.find("hc_") == std::string::npos || t.name.find("_norm") != std::string::npos) continue;
                if (strata::metal_engine::chain_hc_copy(t.type, t.name)) {
                    ++copies;
                    uint64_t ne = 1;
                    for (uint64_t x : t.shape) ne *= x;
                    tot += strata::metal_engine::chain_q8_copy_bytes(ne);
                } else if (strata::metal_engine::chain_hc_src(false, t.type) == ChainHcSrc::Unusable)
                    all_ok = false;
            }
            check(copies == 0, "the Qwen4-shaped file has no BF16 hc matrix: no load-time copies");
            check(all_ok, "every HC matrix of the file resolves to the file's own tensor - the read is valid");
            check(strata::metal_engine::chain_q8_buf_bytes(tot) == 4096,
                  "the buffer is one page, not zero bytes (the old formula gave (0+4095)/4096*4096 = 0)");
        }
    }

    // ---- 5. the shared kernel-wiring rules (the drift that made prompt_chain misread) -----------------
    {
        // chain_dq_unit: prompt_chain.inc's pc_unit_of, verbatim - and it must equal the dq_f16 kernel's
        // own UNIT for every type the kernel is instantiated for (quant.metal's fmt<> table; the DQ_ list
        // in dense_mm.metal): a too-small grid silently leaves units undecoded
        const int u16_types[] = {ref::Q2_0, ref::IQ2_XXS, ref::IQ2_XS, ref::IQ2_S, ref::IQ3_XXS, ref::IQ3_S,
                                 ref::BF16, ref::F32};
        for (int t : u16_types)
            check(strata::metal_engine::chain_dq_unit(t) == 16,
                  std::string("the dq unit of type ") + ref::type_name(t) + " is 16 (quant.metal's UNIT)");
        const int u32_types[] = {ref::Q4_0, ref::Q5_0, ref::Q5_1, ref::Q8_0, ref::IQ4_NL, ref::IQ4_XS,
                                 ref::Q3_K, ref::Q4_K, ref::Q5_K, ref::Q6_K};
        for (int t : u32_types)
            check(strata::metal_engine::chain_dq_unit(t) == 32,
                  std::string("the dq unit of type ") + ref::type_name(t) + " is 32 (quant.metal's UNIT)");
        check(strata::metal_engine::chain_dq_unit(ref::IQ3_XXS) == 16,
              "IQ3_XXS dequantizes at 16 - the tool's stale copy said 32 and left half of every row undecoded");
        // the v2 expert tiles and their indirect grids (window.cpp's gu2_tn / gu2_tile / dn2_tile)
        check(strata::metal_engine::gu2_tn(ref::Q4_K) == 16 && strata::metal_engine::gu2_tn(ref::Q5_K) == 16 &&
                  strata::metal_engine::gu2_tn(ref::Q6_K) == 16,
              "the K-quants' gate/up tile covers 16 FF rows (its grid is NFF / 16 at meta[11])");
        check(strata::metal_engine::gu2_tn(ref::Q8_0) == 64 && strata::metal_engine::gu2_tn(ref::IQ4_XS) == 64 &&
                  strata::metal_engine::gu2_tn(ref::IQ3_XXS) == 64,
              "the rest's gate/up tile covers 64 FF rows (its grid is NFF / 64 at meta[2])");
        check(strata::metal_engine::gu2_tile(ref::Q4_K) == "_16_16_128_2", "the K-quants' gate/up tile (the M4's best)");
        check(strata::metal_engine::gu2_tile(ref::Q8_0) == "_16_64_32_2" &&
                  strata::metal_engine::gu2_tile(ref::IQ4_XS) == "_16_64_32_2",
              "Q8_0 / IQ4_XS take their 32-value units at TK 32");
        check(strata::metal_engine::gu2_tile(ref::IQ3_XXS) == "_16_64_16_2", "the i-quants' gate/up tile at TK 16");
        check(strata::metal_engine::dn2_tile(ref::Q5_K) == "_16_64_128_2" &&
                  strata::metal_engine::dn2_tile(ref::Q6_K) == "_16_64_128_2",
              "Qwen4's K-quant down tile (UD-Q4_K_XL: Q5_K / Q6_K)");
        check(strata::metal_engine::dn2_tile(ref::IQ4_NL) == "_16_64_32_2" &&
                  strata::metal_engine::dn2_tile(ref::Q8_0) == "_16_64_32_2" &&
                  strata::metal_engine::dn2_tile(ref::IQ4_XS) == "_16_64_32_2" &&
                  strata::metal_engine::dn2_tile(ref::Q5_1) == "_16_64_32_2",
              "the 32-value-unit down tiles");
        check(strata::metal_engine::dn2_tile(ref::IQ3_XXS) == "_16_64_16_2", "the i-quants' down tile at TK 16");
        // the 16-row tile's grid must come from meta[11], not meta[2] (472c19adbd: the 64-row grid on a
        // 16-row tile computes a quarter of the rows) - the rule the tools now carry
        check(strata::metal_engine::gu2_tn(ref::Q4_K) == 16,
              "the ind_off rule keys on gu2_tn: 16-row tiles read meta[11] (NFF / 16), the rest meta[2]");
    }

    std::printf("chain_load_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}