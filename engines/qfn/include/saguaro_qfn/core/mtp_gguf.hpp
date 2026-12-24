// include/saguaro_qfn/core/mtp_gguf.hpp - the MTP drafter's runtime files built in memory from a GGUF's NextN block.
//
// `--mtp <GGUF>` (Qwen4-35B-A3B's blk.40, from the model's first shard or its own MTP GGUF) gives the
// drafter what tools/mtp_from_gguf.py writes to a folder - dense.txt / dense.bin (the projections as Q8_0, the
// hyper-connection and router weights as BF16, the norms as F32) and experts.bin (the routed experts as Q2_0 blobs) -
// without the folder: the same table, layout and rounding, made at load on the CPU's threads.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct MtpGgufShape { int64_t n_embd = 0, n_ff = 0, n_expert = 0, hc = 0, hc_lr = 0; };

struct MtpGgufRt {
    struct Entry { std::string name, kind; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    std::vector<Entry> index;          ///< dense.txt's lines
    std::string dense_txt;             ///< the same as text
    std::vector<uint8_t> dense;        ///< dense.bin
    std::vector<uint8_t> experts;      ///< experts.bin: n_expert blobs of blob_bytes
    uint64_t blob_bytes = 0;
    int block = -1;                    ///< the GGUF block it came from (blk.<block>)
};

/// Builds `rt` from the NextN block of the model whose shard (any) is `path`, for the drafter shape `sh`; false (and
/// `err`) when the file has no such block or its block is another shape.
bool mtp_rt_from_gguf(const std::string& path, const MtpGgufShape& sh, MtpGgufRt& rt, std::string& err);

}  // namespace strata::core
